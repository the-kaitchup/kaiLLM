"""Regression tests for universal HF GGUF serving robustness (RoPE, tool parsers, KV precision, sm_89 CUDA)."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = REPO_ROOT / "runtime-source"
for p in (str(REPO_ROOT), str(RUNTIME_ROOT), str(RUNTIME_ROOT / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

import gguf
import numpy as np
import torch

from kaillm.catalog import CheckpointEntry, HardwareProfile, evaluate_checkpoint_fit
from vllm_gguf_plugin import serve, serving_defaults


def _write_minimal_gguf(
    path: Path,
    arch: str,
    *,
    name: str = "TestModel",
    chat_template: str | None = None,
    rope_dim: int | None = None,
    head_dim: int | None = None,
    rope_freqs: list[float] | None = None,
    rope_factors_short: list[float] | None = None,
    rope_factors_long: list[float] | None = None,
    orig_ctx: int | None = None,
) -> Path:
    writer = gguf.GGUFWriter(str(path), arch=arch)
    writer.add_name(name)
    writer.add_context_length(131072)
    writer.add_embedding_length(3072)
    writer.add_block_count(2)
    writer.add_head_count(24)
    writer.add_head_count_kv(8)
    writer.add_rope_freq_base(10000.0)
    if head_dim is not None:
        writer.add_key_length(head_dim)
    if rope_dim is not None:
        writer.add_rope_dimension_count(rope_dim)
    if orig_ctx is not None:
        writer.add_uint32(f"{arch}.rope.scaling.original_context_length", orig_ctx)
    if chat_template is not None:
        writer.add_chat_template(chat_template)
    writer.add_token_list(["<unk>", "<s>", "</s>", "hello"])
    if rope_freqs is not None:
        writer.add_tensor("rope_freqs.weight", np.asarray(rope_freqs, dtype=np.float32))
    if rope_factors_short is not None:
        writer.add_tensor("rope_factors_short.weight", np.asarray(rope_factors_short, dtype=np.float32))
    if rope_factors_long is not None:
        writer.add_tensor("rope_factors_long.weight", np.asarray(rope_factors_long, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


class StandardGGUFRobustnessTests(unittest.TestCase):
    def test_llama_arch_tool_parser_guard_prevents_mistral_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mistral = _write_minimal_gguf(
                td_path / "mistral.gguf",
                "llama",
                name="Mistral-Small-3.1-24B-Instruct-2503",
                chat_template="<s>[INST]{{ messages[0]['content'] }}[/INST]",
            )
            llama31 = _write_minimal_gguf(
                td_path / "llama31.gguf",
                "llama",
                name="Meta Llama 3.1 8B Instruct",
                chat_template="{{- bos_token }}<|python_tag|>",
            )
            plain = _write_minimal_gguf(
                td_path / "plain_llama.gguf",
                "llama",
                name="TinyLlama 1.1B Chat",
                chat_template="{{ messages[0]['content'] }}",
            )

            args = SimpleNamespace(tokenizer=None, enable_auto_tool_choice=None, tool_call_parser=None, reasoning_parser=None)

            fam_m = serving_defaults.inspect(mistral)
            self.assertEqual(fam_m["tool_parser_override"], "mistral")
            cmd_m = serve.chat_options(args, fam_m, [])
            self.assertIn("--tool-call-parser", cmd_m)
            self.assertEqual(cmd_m[cmd_m.index("--tool-call-parser") + 1], "mistral")

            fam_l = serving_defaults.inspect(llama31)
            self.assertEqual(fam_l["tool_parser_override"], "llama3_json")
            cmd_l = serve.chat_options(args, fam_l, [])
            self.assertEqual(cmd_l[cmd_l.index("--tool-call-parser") + 1], "llama3_json")

            fam_p = serving_defaults.inspect(plain)
            self.assertIs(fam_p["tool_parser_override"], False)
            cmd_p = serve.chat_options(args, fam_p, [])
            self.assertNotIn("--tool-call-parser", cmd_p)
            self.assertNotIn("--enable-auto-tool-choice", cmd_p)

    def test_public_hf_gguf_defaults_to_exact_bf16_kv_on_sm89_and_sm120(self) -> None:
        entry = CheckpointEntry(
            id="custom-llama31-8b",
            family_id="custom",
            family_name="Meta-Llama-3.1-8B-Instruct-GGUF",
            family_description="Custom HF GGUF",
            variant_label="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            tier="public",
            architecture="llama",
            repo_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            primary_file="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            vram_weight_bytes=int(4.9 * (1 << 30)),
            kv_bytes_per_token_bf16=131072,
            native_context_len=131072,
        )
        for cc, vram_gib in (("12.0", 16), ("8.9", 24)):
            hw = HardwareProfile(
                os_name="Linux",
                arch="x86_64",
                gpu_name=f"RTX Test {cc}",
                compute_capability=cc,
                gpu_count=1,
                total_vram_mib=vram_gib * 1024,
                free_vram_mib=int((vram_gib - 0.5) * 1024),
                host_ram_gib=64.0,
                disk_free_gib=100.0,
                matched_gpu_profile=f"RTX Test {cc}",
                exact_gpu_match=True,
            )
            fit = evaluate_checkpoint_fit(entry, hw)
            self.assertTrue(fit.fits)
            self.assertEqual(fit.kv_mode, "auto", f"Public HF GGUF on sm_{cc} must keep exact BF16 KV")

    def test_default_adapter_rope_norm_and_rope_freqs_scaling(self) -> None:
        import logging
        import types
        from unittest.mock import patch

        stub_mods: dict[str, object] = {}
        if "vllm" not in sys.modules:
            vllm_mod = types.ModuleType("vllm")
            logger_mod = types.ModuleType("vllm.logger")
            logger_mod.init_logger = lambda name: logging.getLogger(name)
            tu_mod = types.ModuleType("vllm.transformers_utils")
            ru_mod = types.ModuleType("vllm.transformers_utils.repo_utils")
            ru_mod.list_filtered_repo_files = lambda *a, **kw: []
            stub_mods = {
                "vllm": vllm_mod,
                "vllm.logger": logger_mod,
                "vllm.transformers_utils": tu_mod,
                "vllm.transformers_utils.repo_utils": ru_mod,
            }
        with patch.dict(sys.modules, stub_mods):
            from vllm_gguf_plugin.weights_adapter.base import GGUFLoadSpec
            from vllm_gguf_plugin.weights_adapter.default import (
                GGUFWeightsAdapter,
                _GGUF_NORM_ROPE_ARCHS,
            )

            self.assertIn("llama", _GGUF_NORM_ROPE_ARCHS)
            self.assertIn("mistral", _GGUF_NORM_ROPE_ARCHS)
            self.assertIn("glm4", _GGUF_NORM_ROPE_ARCHS)
            self.assertNotIn("qwen3", _GGUF_NORM_ROPE_ARCHS)
            self.assertNotIn("qwen3moe", _GGUF_NORM_ROPE_ARCHS)
            self.assertNotIn("phi3", _GGUF_NORM_ROPE_ARCHS)

            class _DummyRotary(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.is_neox_style = True
                    self.base = 500000.0
                    self.rotary_dim = 8
                    self.max_position_embeddings = 16
                    self.register_buffer("cos_sin_cache", torch.zeros((16, 8), dtype=torch.float32))

            class _DummyModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.rotary_emb = _DummyRotary()

            with tempfile.TemporaryDirectory() as td:
                gguf_path = _write_minimal_gguf(
                    Path(td) / "llama31.gguf",
                    "llama",
                    rope_freqs=[1.0, 2.0, 4.0, 8.0],
                )
                adapter = GGUFWeightsAdapter(SimpleNamespace())
                adapter.load_spec = GGUFLoadSpec(
                    weights_source=[str(gguf_path)],
                    unquantized_modules=[],
                    gguf_to_hf_name_map={},
                )
                model = _DummyModel()
                adapter.prepare_model(model)
                self.assertFalse(model.rotary_emb.is_neox_style)
                # Position 1, dim 3: inv_freq = (500000 ** (-6/8)) / 8.0
                expected_freq3 = (1.0 / (500000.0 ** (6.0 / 8.0))) / 8.0
                self.assertAlmostEqual(float(model.rotary_emb.cos_sin_cache[1, 3]), float(np.cos(expected_freq3)), places=5)
                self.assertAlmostEqual(float(model.rotary_emb.cos_sin_cache[1, 7]), float(np.sin(expected_freq3)), places=5)

    def test_plugin_wires_glm4_and_compact_allows_canonical_rounding_cuda(self) -> None:
        plugin_src = (RUNTIME_ROOT / "vllm_gguf_plugin" / "plugin.py").read_text(encoding="utf-8")
        self.assertIn("prepare_glm4_metadata", plugin_src)
        compact_src = (RUNTIME_ROOT / "vllm_gguf_plugin" / "quantization" / "compact.py").read_text(encoding="utf-8")
        idx = compact_src.index("Universal native CUDA fallback")
        snippet = compact_src[idx : idx + 600]
        self.assertNotIn("not self.canonical_rounding", snippet)

    def test_dp4a_moe_guards_negative_dummy_expert_ids(self) -> None:
        moe_vec = (RUNTIME_ROOT / "vllm_gguf_plugin" / "csrc" / "gguf" / "moe_vec.cuh").read_text(encoding="utf-8")
        self.assertIn("expert < 0", moe_vec)
        self.assertIn("(size_t)expert", moe_vec)
        iq_cuda = (RUNTIME_ROOT / "vllm_gguf_plugin" / "inkling" / "iq_cuda.py").read_text(encoding="utf-8")
        self.assertIn("clamp(0, max(E - 1, 0))", iq_cuda)
        fused_moe = (RUNTIME_ROOT / "vllm_gguf_plugin" / "quantization" / "fused_moe.py").read_text(encoding="utf-8")
        self.assertIn("check_negative_ids=True", fused_moe)

    def test_muse_glimmer_merged_dispatch_parsers_and_dflash_sizing(self) -> None:
        from kaillm import cli

        with tempfile.TemporaryDirectory() as td:
            gguf_path = _write_minimal_gguf(
                Path(td) / "glimmer.gguf",
                "muse-glimmer",
                name="Muse-Glimmer-1.5-30B",
            )
            fam = serving_defaults.inspect(gguf_path)
            self.assertEqual(fam["architecture"], "muse-glimmer")
            self.assertTrue(fam.get("enable_prefix_caching"))
            self.assertEqual(fam.get("max_num_batched_tokens"), 8192)

            args = SimpleNamespace(tokenizer=None, enable_auto_tool_choice=None, tool_call_parser=None, reasoning_parser=None)
            cmd = serve.chat_options(args, fam, [])
            self.assertIn("--enable-auto-tool-choice", cmd)
            self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "muse_glimmer")
            self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "muse_glimmer")

            # Verify muse-glimmer metadata runs BEFORE prepare_generic_gguf_metadata call in both config_parser and plugin
            for rel in ("config_parser.py", "plugin.py"):
                src = (RUNTIME_ROOT / "vllm_gguf_plugin" / rel).read_text(encoding="utf-8")
                self.assertLess(
                    src.rindex("prepare_muse_glimmer_metadata("),
                    src.rindex("prepare_generic_gguf_metadata("),
                    f"prepare_muse_glimmer_metadata must precede generic fallback in {rel}",
                )

            # Verify non-Qwen4 remote DFlash-2 assistant reserves 7.5 GiB instead of tiny Qwen4 DFlash2 sizing
            gpu = {"compute_capability": "12.0", "total_memory_MiB": 98304, "name": "RTX PRO 6000"}
            meta_base: dict = {}
            meta_df: dict = {}
            cli._auto_kv_cache_bytes(str(gguf_path), 8192, gpu, 1, [], 4 * (1 << 30), meta_out=meta_base)
            cli._auto_kv_cache_bytes(
                str(gguf_path),
                8192,
                gpu,
                1,
                [
                    "--speculative-config",
                    '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}',
                ],
                4 * (1 << 30),
                meta_out=meta_df,
            )
            delta_gib = (meta_base["available_kv_bytes"] - meta_df["available_kv_bytes"]) / (1 << 30)
            self.assertGreaterEqual(delta_gib, 7.0)
            self.assertLessEqual(delta_gib, 8.0)

    def test_smoke_robustness_includes_glimmer_and_mistral5_nano_targets(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("smoke_robustness", REPO_ROOT / "tests" / "gpu" / "smoke_robustness.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        for tid in ("glimmer-chimachima", "glimmer-dondon", "mistral5-nano-gguf", "mistral5-nano-official"):
            self.assertIn(tid, mod.ROBUSTNESS_TARGETS)
            self.assertTrue(mod.ROBUSTNESS_TARGETS[tid].get("launch_hint"))

        self.assertEqual(mod.resolve_profile("meta-models/Muse-Glimmer-1.5-30B"), "glimmer")
        self.assertEqual(mod.resolve_profile("mistralai/NemoChonk-Nano-95B-A7B-Preview"), "mistral5")

        p_glimmer = mod._build_chat_payload(
            model="meta-models/Muse-Glimmer-1.5-30B",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=256,
            profile="glimmer",
        )
        self.assertEqual(p_glimmer.get("chat_template_kwargs"), {"reasoning_effort": "low"})
        self.assertNotIn("reasoning_effort", p_glimmer)
        self.assertGreaterEqual(p_glimmer["max_tokens"], 512)

        p_m5 = mod._build_chat_payload(
            model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=256,
            profile="mistral5",
        )
        self.assertEqual(p_m5.get("reasoning_effort"), "low")
        self.assertNotIn("chat_template_kwargs", p_m5)
        self.assertGreaterEqual(p_m5["max_tokens"], 512)


if __name__ == "__main__":
    unittest.main()
