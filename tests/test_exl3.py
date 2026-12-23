# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for native EXL3 support (format, trellis decode, TP slicing, MoE, CLI/deploy)
and Track 3 sm_89 multi-vec MMVQ + startup graph sizing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from safetensors.torch import save_file, safe_open

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = REPO_ROOT / "runtime-source"
for p in (str(REPO_ROOT), str(RUNTIME_ROOT), str(RUNTIME_ROOT / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

from kaillm import cli, deploy
from kaillm.catalog import HardwareProfile
from vllm_gguf_plugin import serve, serving_defaults
from vllm_gguf_plugin.exl3.format import (
    CODEBOOK_3INST,
    CODEBOOK_MCG,
    CODEBOOK_MUL1,
    exl3_dequant_cpu,
    exl3_linear_cpu,
    exl3_reconstruct_cpu,
    inspect_exl3_dir,
    is_exl3_dir,
    scan_exl3_safetensors,
    unpack_bitfield_signs,
)
from vllm_gguf_plugin.exl3.quant_config import (
    EXL3Config,
    EXL3LinearMethod,
    EXL3MoEMethod,
    _load_exl3_part_from_handles,
    _resolve_moe_expert_specs,
    _resolve_packed_subprefixes,
)


def _rand_trellis(tk: int, tn: int, k_half2: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 1 << 16, size=(tk, tn, k_half2 * 8), dtype=np.uint16).view(np.int16)
    return torch.from_numpy(arr.copy())


def _pack_signs_bitfield(signs_f16: torch.Tensor) -> torch.Tensor:
    """Inverse of unpack_bitfield_signs: -1.0 -> bit 1, +1.0 -> bit 0."""
    bits = (signs_f16 < 0).to(torch.int32).reshape(-1, 16)
    shifts = (1 << torch.arange(16, dtype=torch.int32))
    packed = (bits * shifts).sum(dim=-1).to(torch.uint16).view(torch.int16)
    return packed.contiguous()


def _write_synthetic_exl3_checkpoint(root: Path, *, num_experts: int = 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 300,
        "max_position_embeddings": 40960,
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.6.0",
            "bits": 3.5,
            "head_bits": 6,
            "codebook": "mul1",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((300, 256), dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((256,), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones((256,), dtype=torch.bfloat16),
    }

    def add_exl3(prefix: str, k_pad: int, n_pad: int, k_half2: int, cb: int, seed: int, legacy_su: bool = False):
        rng = torch.Generator().manual_seed(seed)
        suh = torch.where(torch.rand((k_pad,), generator=rng) > 0.5, 1.0, -1.0).to(torch.float16)
        svh = torch.where(torch.rand((n_pad,), generator=rng) > 0.5, 1.0, -1.0).to(torch.float16)
        tensors[f"{prefix}.trellis"] = _rand_trellis(k_pad // 16, n_pad // 16, k_half2, seed)
        if legacy_su:
            tensors[f"{prefix}.su"] = _pack_signs_bitfield(suh)
            tensors[f"{prefix}.sv"] = _pack_signs_bitfield(svh)
        else:
            tensors[f"{prefix}.suh"] = suh
            tensors[f"{prefix}.svh"] = svh
        if cb == CODEBOOK_MCG:
            tensors[f"{prefix}.mcg"] = torch.tensor(0xCBAC1FED - (1 << 32), dtype=torch.int32)
        elif cb == CODEBOOK_MUL1:
            tensors[f"{prefix}.mul1"] = torch.tensor(0x83DCD12D - (1 << 32), dtype=torch.int32)

    # Mixed bitrates + codebooks across Q/K/V and MLP!
    add_exl3("model.layers.0.self_attn.q_proj", 256, 256, 8, CODEBOOK_MUL1, 11)   # 4.0 bpw mul1
    add_exl3("model.layers.0.self_attn.k_proj", 256, 256, 7, CODEBOOK_MUL1, 12)   # 3.5 bpw mul1
    add_exl3("model.layers.0.self_attn.v_proj", 256, 256, 6, CODEBOOK_MCG, 13)    # 3.0 bpw mcg
    add_exl3("model.layers.0.self_attn.o_proj", 256, 256, 8, CODEBOOK_3INST, 14, legacy_su=True)  # 4.0 bpw 3inst + legacy su/sv
    add_exl3("model.layers.0.mlp.gate_proj", 256, 256, 7, CODEBOOK_MUL1, 15)
    add_exl3("model.layers.0.mlp.up_proj", 256, 256, 7, CODEBOOK_MUL1, 16)
    add_exl3("model.layers.0.mlp.down_proj", 256, 256, 8, CODEBOOK_MUL1, 17)
    # Non-128-multiple vocab size (300 -> padded to 384)
    add_exl3("lm_head", 256, 384, 12, CODEBOOK_MUL1, 18)  # 6.0 bpw

    # MoE experts for MoE loader/apply tests
    for e in range(num_experts):
        add_exl3(f"model.layers.0.mlp.experts.{e}.gate_proj", 256, 128, 6, CODEBOOK_MUL1, 100 + e)
        add_exl3(f"model.layers.0.mlp.experts.{e}.up_proj", 256, 128, 6, CODEBOOK_MUL1, 200 + e)
        add_exl3(f"model.layers.0.mlp.experts.{e}.down_proj", 128, 256, 7, CODEBOOK_MUL1, 300 + e)

    save_file(tensors, str(root / "model.safetensors"))
    return root


class EXL3UnitTests(unittest.TestCase):
    def test_bitfield_sign_unpack_roundtrip(self) -> None:
        signs = torch.tensor([1.0, -1.0, -1.0, 1.0] * 32, dtype=torch.float16)
        packed = _pack_signs_bitfield(signs)
        self.assertEqual(packed.shape, (8,))
        self.assertEqual(packed.dtype, torch.int16)
        unpacked = unpack_bitfield_signs(packed)
        self.assertTrue(torch.equal(unpacked, signs))

    def test_codebooks_and_half_integer_rates_reconstruct_finite(self) -> None:
        for cb in (CODEBOOK_3INST, CODEBOOK_MCG, CODEBOOK_MUL1):
            for k_half2 in (4, 5, 6, 7, 8, 12):
                trellis = _rand_trellis(8, 8, k_half2, seed=cb * 100 + k_half2)
                w_hat = exl3_reconstruct_cpu(trellis, k_half2, cb)
                self.assertEqual(tuple(w_hat.shape), (128, 128))
                self.assertEqual(w_hat.dtype, torch.float16)
                self.assertTrue(torch.isfinite(w_hat).all())
                # Standard normal-like trellis codebook should have reasonable variance
                std = float(w_hat.float().std())
                self.assertGreater(std, 0.2)
                self.assertLess(std, 2.5)

    def test_scan_detect_cli_serve_and_deploy_for_exl3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = _write_synthetic_exl3_checkpoint(Path(td) / "qwen3-exl3")
            self.assertTrue(is_exl3_dir(model_dir))

            idx = scan_exl3_safetensors(model_dir)
            self.assertEqual(idx.layers["model.layers.0.self_attn.q_proj"].k_half2, 8)
            self.assertEqual(idx.layers["model.layers.0.self_attn.k_proj"].k_half2, 7)
            self.assertEqual(idx.layers["model.layers.0.self_attn.v_proj"].codebook, CODEBOOK_MCG)
            self.assertTrue(idx.layers["model.layers.0.self_attn.o_proj"].su_is_packed)
            self.assertEqual(idx.layers["lm_head"].out_padded, 384)
            self.assertIn("model.embed_tokens.weight", idx.non_exl3_keys)
            self.assertNotIn("model.layers.0.self_attn.q_proj.trellis", idx.non_exl3_keys)

            fam = serving_defaults.inspect(model_dir)
            self.assertEqual(fam["format"], "exl3")
            self.assertTrue(fam["exl3"])
            self.assertEqual(fam["architecture"], "qwen3")

            kv_est, est_arch = cli._estimate_humming_kv_bytes(model_dir, 4096)
            self.assertIsNotNone(kv_est)
            self.assertEqual(est_arch, "qwen3")

            # Verify serve.prepare_command emits --quantization exl3 --load-format exl3
            parser = serve.parser()
            args, _ = parser.parse_known_args([str(model_dir), "--max-model-len", "4096", "--dry-run"])
            selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}}
            prep = serve.prepare_command(args, selected, family=fam)
            cmd = prep["command"]
            self.assertEqual(cmd[cmd.index("--quantization") + 1], "exl3")
            self.assertEqual(cmd[cmd.index("--load-format") + 1], "exl3")
            self.assertEqual(prep["model_format"], "exl3")

            # Verify deploy.discover_hf_gguf_candidates recognizes EXL3 safetensors repo
            hw = HardwareProfile(
                os_name="Linux", arch="x86_64", gpu_name="RTX 4090", compute_capability="8.9",
                gpu_count=1, total_vram_mib=24576, free_vram_mib=24000, host_ram_gib=64.0,
                disk_free_gib=200.0, matched_gpu_profile="RTX 4090", exact_gpu_match=True,
            )
            fake_files = [
                ("config.json", 1024),
                ("model-00001-of-00002.safetensors", 2_500_000_000),
                ("model-00002-of-00002.safetensors", 2_500_000_000),
                ("cal_trace.safetensors", 50_000_000),
            ]
            cands = deploy.discover_hf_gguf_candidates(
                "turboderp/Qwen3-8B-exl3", hw, revision="4.0bpw", files=fake_files
            )
            self.assertEqual(len(cands), 1)
            self.assertIn("EXL3 safetensors", cands[0].entry.variant_label)
            self.assertIn("@4.0bpw", cands[0].entry.variant_label)
            self.assertEqual(cands[0].kv_mode, "auto")

    def test_exl3_fused_qkv_tp_slicing_and_odd_vocab_lm_head_exactness(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = _write_synthetic_exl3_checkpoint(Path(td) / "qwen3-exl3")
            idx = scan_exl3_safetensors(model_dir)
            x = torch.randn((3, 256), dtype=torch.bfloat16)

            with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as fh:
                handles = {"model.safetensors": fh}

                # 1. Mixed-bpw fused QKV (q=4bpw mul1, k=3.5bpw mul1, v=3bpw mcg)
                specs = _resolve_packed_subprefixes(
                    "model.layers.0.self_attn.qkv_proj", idx, {}
                )
                self.assertIsNotNone(specs)
                assert specs is not None and len(specs) == 3

                qcfg = EXL3Config(bits=3.5, codebook="mul1")
                qcfg.exl3_index = idx
                qcfg.exl3_handles = handles
                qcfg.exl3_device = torch.device("cpu")

                layer = torch.nn.Module()
                layer.tp_rank = 0
                layer.tp_size = 1
                method = EXL3LinearMethod(qcfg, specs)
                method.create_weights(layer, 256, [256, 256, 256], 256, 768, torch.bfloat16)
                y_fused = method.apply(layer, x)

                ref_parts = []
                for sp in specs:
                    t = fh.get_tensor(f"{sp.prefix}.trellis")
                    suh = fh.get_tensor(sp.su_key)
                    svh = fh.get_tensor(sp.sv_key)
                    ref_parts.append(exl3_linear_cpu(x, t, suh, svh, sp.k_half2, sp.codebook, out_features=256))
                y_ref = torch.cat(ref_parts, dim=-1)
                self.assertTrue(torch.allclose(y_fused.float(), y_ref.float(), atol=1e-2, rtol=1e-2))

                # 2. Odd non-128-multiple TP=2 slicing on lm_head (vocab=300 -> [0:150], [150:300])
                lm_spec = idx.layers["lm_head"]
                part0 = _load_exl3_part_from_handles(handles, lm_spec, torch.device("cpu"), out_start=0, out_size=150)
                part1 = _load_exl3_part_from_handles(handles, lm_spec, torch.device("cpu"), out_start=150, out_size=150)
                y_tp = torch.cat([part0(x), part1(x)], dim=-1)
                y_full = exl3_linear_cpu(
                    x,
                    fh.get_tensor("lm_head.trellis"),
                    fh.get_tensor("lm_head.suh"),
                    fh.get_tensor("lm_head.svh"),
                    lm_spec.k_half2,
                    lm_spec.codebook,
                    out_features=300,
                )
                self.assertEqual(tuple(y_tp.shape), (3, 300))
                self.assertTrue(torch.allclose(y_tp.float(), y_full.float(), atol=1e-2, rtol=1e-2))

    def test_exl3_moe_method_cpu_and_negative_dummy_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = _write_synthetic_exl3_checkpoint(Path(td) / "qwen3-moe-exl3", num_experts=2)
            idx = scan_exl3_safetensors(model_dir)
            exp_specs = _resolve_moe_expert_specs("model.layers.0.mlp.experts", 2, idx)
            self.assertIsNotNone(exp_specs)
            assert exp_specs is not None

            with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as fh:
                qcfg = EXL3Config(bits=3.5, codebook="mul1")
                qcfg.exl3_index = idx
                qcfg.exl3_handles = {"model.safetensors": fh}
                qcfg.exl3_device = torch.device("cpu")

                layer = torch.nn.Module()
                layer.activation = SimpleNamespace(value="silu")
                moe_cfg = SimpleNamespace(num_experts=2, tp_rank=0, tp_size=1)
                method = EXL3MoEMethod(qcfg, moe_cfg, exp_specs)
                method.create_weights(layer, 2, 256, 128, torch.bfloat16)

                x = torch.randn((2, 256), dtype=torch.bfloat16)
                # Token 0 routes to experts [0, 1]; token 1 has masked dummy IDs [-1, -1]
                topk_ids = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32)
                topk_weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
                out = method.apply(layer, x, topk_weights, topk_ids)
                self.assertEqual(tuple(out.shape), (2, 256))
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(float(out[1].abs().max()), 0.0)

    def test_track3_multivec_mmvq_and_compact_capture_sizes(self) -> None:
        mmvq_src = (RUNTIME_ROOT / "vllm_gguf_plugin" / "csrc" / "gguf" / "mmvq.cuh").read_text(encoding="utf-8")
        self.assertIn("mul_mat_vec_q_multi", mmvq_src)
        self.assertIn("launch_mul_mat_vec_q", mmvq_src)
        compact_src = (RUNTIME_ROOT / "vllm_gguf_plugin" / "quantization" / "compact.py").read_text(encoding="utf-8")
        self.assertIn("if _dev_cap < (10, 0):", compact_src)
        # Hybrid sm_89/sm_86 dispatch: mmvq for M<=2, mmq (ggml_mul_mat_a8) for small/mid N or M<=6, dense_mma for large N & M>=7
        self.assertIn("ggml_mul_mat_a8", compact_src)
        self.assertIn("mmvq_max_m", compact_src)

        # Verify non-speculative FULL_DECODE_ONLY uses compact geometric capture sizes above 8
        parser = serve.parser()
        args, _ = parser.parse_known_args(["dummy.gguf", "--max-num-seqs", "64", "--max-model-len", "8192", "--dry-run"])
        fam = {"architecture": "llama", "speculation": "none", "cudagraph_mode": "FULL_DECODE_ONLY", "tokenizer": None}
        prep = serve.prepare_command(args, {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm89"}}, family=fam)
        self.assertEqual(prep["capture_sizes"], [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64])

    def test_long_tail_gguf_guards_and_oom_classifier(self) -> None:
        # 1. DeepSeek2 MLA skips forced TRITON_ATTN so vLLM selects native MLA backend
        parser = serve.parser()
        args, _ = parser.parse_known_args(["dummy.gguf", "--max-model-len", "8192", "--dry-run"])
        fam_ds2 = {"architecture": "deepseek2", "speculation": "none", "cudagraph_mode": "FULL_DECODE_ONLY", "tokenizer": None}
        prep_ds2 = serve.prepare_command(args, {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}}, family=fam_ds2)
        self.assertNotIn("TRITON_ATTN", " ".join(prep_ds2["command"]))

        # 2. Cohere2 tool parser does not crash when optional cohere_melody is absent
        fam_coh = {"architecture": "cohere2", "speculation": "none", "cudagraph_mode": "FULL_DECODE_ONLY", "tokenizer": None}
        prep_coh = serve.prepare_command(args, {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}}, family=fam_coh)
        self.assertIn("--quantization", prep_coh["command"])

        # 3. Granite, Cohere2, and DeepSeek2 fallback GGUF config + BPE tokenizer synthesizer
        import gguf as _gguf
        from vllm_gguf_plugin.config_parser import _synthesize_fallback_gguf_config

        def _make_tiny_gguf(path: Path, arch: str, kv: dict) -> Path:
            w = _gguf.GGUFWriter(str(path), arch)
            w.add_token_list(["<unk>", "<s>", "</s>", "hello", " world"])
            w.add_token_merges(["h e", "he l"])
            w.add_bos_token_id(1)
            w.add_eos_token_id(2)
            for k, v in kv.items():
                if isinstance(v, float):
                    w.add_float32(k, v)
                elif isinstance(v, int):
                    w.add_uint32(k, v)
                elif isinstance(v, str):
                    w.add_string(k, v)
            w.add_tensor("token_embd.weight", np.zeros((5, 16), dtype=np.float32))
            w.add_tensor("output.weight", np.zeros((5, 16), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            return path

        with tempfile.TemporaryDirectory() as td:
            g_p = _make_tiny_gguf(
                Path(td) / "granite.gguf",
                "granite",
                {
                    "granite.embedding_length": 4096,
                    "granite.block_count": 40,
                    "granite.attention.head_count": 32,
                    "granite.attention.head_count_kv": 8,
                    "granite.feed_forward_length": 12800,
                    "granite.context_length": 131072,
                    "granite.vocab_size": 49155,
                },
            )
            g_res = _synthesize_fallback_gguf_config(g_p)
            self.assertIsNotNone(g_res)
            assert g_res is not None
            self.assertEqual(g_res[0]["model_type"], "granite")
            self.assertEqual(g_res[0]["architectures"], ["GraniteForCausalLM"])

            c_p = _make_tiny_gguf(
                Path(td) / "cohere2.gguf",
                "cohere2",
                {
                    "cohere2.embedding_length": 4096,
                    "cohere2.block_count": 32,
                    "cohere2.attention.head_count": 32,
                    "cohere2.attention.head_count_kv": 8,
                    "cohere2.feed_forward_length": 14336,
                    "cohere2.context_length": 131072,
                    "cohere2.vocab_size": 255000,
                },
            )
            c_res = _synthesize_fallback_gguf_config(c_p)
            self.assertIsNotNone(c_res)
            assert c_res is not None
            self.assertEqual(c_res[0]["model_type"], "cohere2")
            self.assertEqual(c_res[0]["architectures"], ["Cohere2ForCausalLM"])

            d_p = _make_tiny_gguf(
                Path(td) / "deepseek2.gguf",
                "deepseek2",
                {
                    "deepseek2.embedding_length": 2048,
                    "deepseek2.block_count": 27,
                    "deepseek2.attention.head_count": 16,
                    "deepseek2.attention.head_count_kv": 16,
                    "deepseek2.feed_forward_length": 10944,
                    "deepseek2.expert_feed_forward_length": 1408,
                    "deepseek2.expert_count": 64,
                    "deepseek2.expert_used_count": 6,
                    "deepseek2.attention.kv_lora_rank": 512,
                    "deepseek2.attention.key_length": 192,
                    "deepseek2.attention.value_length": 128,
                    "deepseek2.rope.dimension_count": 64,
                    "deepseek2.rope.scaling.type": "yarn",
                    "deepseek2.rope.scaling.factor": 40.0,
                    "deepseek2.context_length": 163840,
                    "deepseek2.vocab_size": 102400,
                },
            )
            d_res = _synthesize_fallback_gguf_config(d_p)
            self.assertIsNotNone(d_res)
            assert d_res is not None
            self.assertEqual(d_res[0]["model_type"], "deepseek_v2")
            self.assertEqual(d_res[0]["architectures"], ["DeepseekV2ForCausalLM"])
            self.assertEqual(d_res[0]["kv_lora_rank"], 512)
            self.assertEqual(d_res[0]["qk_rope_head_dim"], 64)
            self.assertEqual(d_res[0]["rope_parameters"]["rope_type"], "yarn")

        # 4. OOM classifier does NOT false-trigger on normal vLLM startup INFO lines
        cli_src = (REPO_ROOT / "kaillm" / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn('"free memory on device"', cli_src)
        self.assertIn("is less than desired gpu memory utilization", cli_src)

        # 5. Muse Glimmer 1.5 catalog entry & serve spec wiring
        from kaillm import catalog as _cat
        hw_pro = HardwareProfile(
            os_name="Linux", arch="x86_64", gpu_name="NVIDIA RTX PRO 6000", compute_capability="12.0",
            gpu_count=1, total_vram_mib=98304, free_vram_mib=97000, host_ram_gib=256.0,
            disk_free_gib=500.0, matched_gpu_profile="RTX PRO 6000", exact_gpu_match=True,
        )
        recs = {r.entry.family_id: r for r in _cat.recommend_models(hw_pro)}
        self.assertIn("muse-glimmer-1.5-30b", recs)
        gl = recs["muse-glimmer-1.5-30b"]
        self.assertEqual(gl.entry.id, "glimmer-chimachima-iq2_m")
        self.assertEqual(gl.target_context, 262_144)
        self.assertTrue(gl.use_dflash)
        paths = deploy.download_checkpoint_bundle(gl, Path("/tmp/kaillm-glimmer-test"), dry_run=True)
        s_args, _ = deploy.build_serve_spec(gl, paths, hw=hw_pro)
        self.assertIn("--tokenizer", s_args)
        self.assertIn("meta-models/Muse-Glimmer-1.5-30B", s_args)
        self.assertIn("--speculative-config", s_args)
        self.assertIn("muse_glimmer", s_args)

    def test_hf_native_passthrough_prefix_caching_and_hf_xet_deploy(self) -> None:
        # Item #1 + #4: vLLM-native HF safetensors pass-through + auto prefix caching
        with tempfile.TemporaryDirectory() as td:
            for q_name, qcfg in (
                ("compressed-tensors", {"quant_method": "compressed-tensors", "format": "pack-quantized"}),
                ("fp8", {"quant_method": "fp8", "activation_scheme": "dynamic"}),
                ("awq", {"quant_method": "awq", "bits": 4}),
                ("gptq", {"quant_method": "gptq", "bits": 4}),
                ("modelopt", {"quant_method": "modelopt", "quant_algo": "NVFP4"}),
                ("bf16", None),
            ):
                d = Path(td) / f"hf-{q_name}"
                d.mkdir(parents=True)
                cfg = {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "hidden_size": 256,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "max_position_embeddings": 32768,
                }
                if qcfg is not None:
                    cfg["quantization_config"] = qcfg
                (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                (d / "model.safetensors").write_bytes(b"\x00" * 64)
                fam = serving_defaults.inspect(d)
                self.assertEqual(fam["format"], "hf")
                self.assertTrue(fam["hf_native"])
                self.assertEqual(fam["hf_quant_method"], q_name)
                self.assertTrue(fam["enable_prefix_caching"])

                parser = serve.parser()
                args, _ = parser.parse_known_args([str(d), "--max-model-len", "8192", "--dry-run"])
                prep = serve.prepare_command(args, {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}}, family=fam)
                cmd = prep["command"]
                self.assertEqual(prep["model_format"], "hf")
                self.assertIn("--load-format", cmd)
                self.assertEqual(cmd[cmd.index("--load-format") + 1], "auto")
                self.assertNotIn("--quantization", cmd)
                self.assertNotIn("TRITON_ATTN", " ".join(cmd))
                self.assertIn("--enable-prefix-caching", cmd)

        # Deploy discovery recognizes non-Humming / non-EXL3 HF safetensors repos
        hw = HardwareProfile(
            os_name="Linux", arch="x86_64", gpu_name="RTX 4090", compute_capability="8.9",
            gpu_count=1, total_vram_mib=24576, free_vram_mib=24000, host_ram_gib=64.0,
            disk_free_gib=200.0, matched_gpu_profile="RTX 4090", exact_gpu_match=True,
        )
        hf_files = [("config.json", 2048), ("model-00001-of-00002.safetensors", 4_500_000_000)]
        cands = deploy.discover_hf_gguf_candidates("RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8", hw, files=hf_files)
        self.assertEqual(len(cands), 1)
        self.assertIn("HF safetensors", cands[0].entry.variant_label)

        # Fast-path hf_hub download helper in deploy.py links cached file cleanly
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            cached = Path(td) / "cached.gguf"
            cached.write_bytes(b"GGUF-TEST-DATA")
            dest = Path(td) / "dest" / "model.gguf"
            fake_hub = mock.MagicMock(hf_hub_download=lambda **kw: str(cached))
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                ok = deploy._try_hf_hub_download("org/repo", "model.gguf", dest)
            self.assertTrue(ok)
            self.assertTrue(dest.is_file())
            self.assertEqual(dest.read_bytes(), b"GGUF-TEST-DATA")

    def test_fast_gguf_header_bpe_synthesis_and_mmq_v3_and_mistral5_cli(self) -> None:
        # Item #2: fast header skip-tokenizer + fast BPE synthesis for Llama3/Qwen3 + fast weight view
        import gguf as _gguf
        from vllm_gguf_plugin.config_parser import _synthesize_fallback_gguf_config
        from vllm_gguf_plugin.qwen4_metadata import read_gguf_header_fast
        from vllm_gguf_plugin.weight_utils import _fast_open_gguf_tensors

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "llama3-fast.gguf"
            w = _gguf.GGUFWriter(str(p), "llama")
            w.add_string("tokenizer.ggml.model", "gpt2")
            w.add_string("tokenizer.ggml.pre", "llama-bpe")
            w.add_bool("tokenizer.ggml.add_bos_token", True)
            w.add_token_list(["<|begin_of_text|>", "<|end_of_text|>", "hello", " world"])
            w.add_array("tokenizer.ggml.token_type", [3, 3, 1, 1])
            w.add_token_merges(["h e", "he l"])
            w.add_bos_token_id(0)
            w.add_eos_token_id(1)
            w.add_uint32("llama.embedding_length", 4096)
            w.add_uint32("llama.block_count", 32)
            w.add_uint32("llama.attention.head_count", 32)
            w.add_uint32("llama.attention.head_count_kv", 8)
            w.add_uint32("llama.feed_forward_length", 14336)
            w.add_uint32("llama.context_length", 131072)
            w.add_float32("llama.rope.freq_base", 500000.0)
            w.add_tensor("token_embd.weight", np.zeros((4, 16), dtype=np.float32))
            w.add_tensor("rope_freqs.weight", np.ones((64,), dtype=np.float32))
            w.add_tensor("output.weight", np.zeros((4, 16), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            md_skip, t_skip, _ = read_gguf_header_fast(p, include_tokenizer_arrays=False)
            self.assertEqual(md_skip.get("tokenizer.ggml.tokens.__len__"), 4)
            self.assertNotIn("tokenizer.ggml.tokens", md_skip)
            self.assertEqual(len(t_skip), 3)

            mm, fast_tensors = _fast_open_gguf_tensors(p)
            self.assertEqual([t.name for t in fast_tensors], ["token_embd.weight", "rope_freqs.weight", "output.weight"])
            self.assertEqual(tuple(fast_tensors[0].data.shape), (4, 16))
            del fast_tensors, mm

            from vllm_gguf_plugin.weight_utils import FastGGUFReader
            fr = FastGGUFReader(p)
            self.assertEqual(fr.get_field("general.architecture").contents(), "llama")
            self.assertEqual([t.name for t in fr.tensors], ["token_embd.weight", "rope_freqs.weight", "output.weight"])
            del fr

            res = _synthesize_fallback_gguf_config(p, allow_fast_bpe=True)
            self.assertIsNotNone(res)
            assert res is not None
            cfg_d, tok_j, tok_cfg, gen_cfg = res
            self.assertEqual(cfg_d["model_type"], "llama")
            self.assertEqual(cfg_d["rope_parameters"]["rope_type"], "llama3")
            self.assertEqual(tok_j["post_processor"]["type"], "Sequence")
            self.assertTrue(tok_cfg["add_bos_token"])
            self.assertEqual(gen_cfg["bos_token_id"], 0)

            # Standard llama GGUF enables prefix caching by default
            fam_l = serving_defaults.inspect(p)
            self.assertTrue(fam_l.get("enable_prefix_caching"))

            # Item #6: Mistral 5 Nano GGUF detection + dry-run plan + PRO 6000 catalog
            m5p = Path(td) / "nemochonk.gguf"
            wm = _gguf.GGUFWriter(str(m5p), "nemochonk")
            wm.add_uint32("nemochonk.context_length", 262144)
            wm.add_tensor("token_embd.weight", np.zeros((4, 16), dtype=np.float32))
            wm.write_header_to_file()
            wm.write_kv_data_to_file()
            wm.write_tensors_to_file()
            wm.close()

            from kaillm import catalog as _cat, mistral5_launcher as m5l
            self.assertTrue(m5l.is_mistral5_gguf(m5p))
            self.assertFalse(m5l.is_mistral5_gguf(p))
            fake_args = SimpleNamespace(
                host="127.0.0.1", port=8000, max_model_len=65536, max_num_seqs=8,
                tensor_parallel_size=1, served_model_name="kaillm", dry_run=True,
            )
            cmd_m5, env_m5 = m5l.prepare_mistral5_serve(
                fake_args, ["--consensus", "3", "--max-num-batched-tokens", "4096"],
                model=str(m5p), device="0", payload_root=RUNTIME_ROOT,
            )
            self.assertEqual(env_m5["KAILLM_RUNTIME_FAMILY"], "mistral5")
            self.assertEqual(env_m5["KAILLM_MISTRAL5_GGUF"], "1")

            hw_pro = HardwareProfile(
                os_name="Linux", arch="x86_64", gpu_name="NVIDIA RTX PRO 6000", compute_capability="12.0",
                gpu_count=1, total_vram_mib=98304, free_vram_mib=97000, host_ram_gib=256.0,
                disk_free_gib=500.0, matched_gpu_profile="RTX PRO 6000", exact_gpu_match=True,
            )
            recs_pro = {r.entry.family_id: r for r in _cat.recommend_models(hw_pro)}
            self.assertIn("mistral5-nano", recs_pro)
            self.assertEqual(recs_pro["mistral5-nano"].entry.id, "mistral5-nano-chimachima")

        # Item #3 + #5 + Pass-3 EXL3 v4: verify EXL3 v4 MMA kernel exports & MMQ adaptive MMQ_X=4/8/16/32
        exl3_cu = (RUNTIME_ROOT / "vllm_gguf_plugin" / "native" / "kernels" / "exl3_cuda.cu").read_text(encoding="utf-8")
        self.assertIn("exl3_reconstruct_batch_c", exl3_cu)
        self.assertIn("exl3_moe_mid_act_had_c", exl3_cu)
        self.assertIn("exl3_mma_c", exl3_cu)
        self.assertIn("exl3_mma_multi_c", exl3_cu)
        self.assertIn("exl3_moe_mma_grouped_c", exl3_cu)
        self.assertIn("exl3_moe_build_groups_c", exl3_cu)
        self.assertIn("exl3_moe_mma_decode_grouped_c", exl3_cu)
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", exl3_cu)
        mmq_src = (RUNTIME_ROOT / "vllm_gguf_plugin" / "csrc" / "gguf" / "mmq.cuh").read_text(encoding="utf-8")
        self.assertIn("launch_mmq_##NAME##_x<scalar_t, 8>", mmq_src)
        self.assertIn("launch_mmq_##NAME##_x<scalar_t, 16>", mmq_src)
        self.assertIn("launch_mmq_##NAME##_x<scalar_t, 32>", mmq_src)
        compact_src = (RUNTIME_ROOT / "vllm_gguf_plugin" / "quantization" / "compact.py").read_text(encoding="utf-8")
        self.assertIn("_cuda_gemm_kernel_available", compact_src)


if __name__ == "__main__":
    unittest.main()
