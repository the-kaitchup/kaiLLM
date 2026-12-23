# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for generic frictionless CPU+VRAM offloading across GGUF, EXL3, HF, CLI, and catalog."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

GIB = 1024 ** 3


def _gguf_str(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


class GenericCpuOffloadPlannerTest(unittest.TestCase):
    def test_plan_layer_offload_full_vram_is_noop(self):
        from vllm_gguf_plugin.cpu_offload import plan_layer_offload

        layer_bytes = {i: 300 * (1024 ** 2) for i in range(16)}  # 4.8 GiB total
        plan = plan_layer_offload(
            layer_bytes,
            non_layer_bytes=2 * GIB,
            free_vram_bytes=24 * GIB,
            total_vram_bytes=24 * GIB,
            host_avail_bytes=64 * GIB,
        )
        self.assertFalse(plan.active)
        self.assertEqual(plan.offloaded_layer_ids, ())
        self.assertEqual(len(plan.resident_layer_ids), 16)
        self.assertIsNone(plan.warning)

    def test_plan_layer_offload_partial_spill_packs_vram_first_and_warns(self):
        from vllm_gguf_plugin.cpu_offload import plan_layer_offload

        # 20 MoE layers x 1 GiB + 2 GiB non-expert = 22 GiB total on a 12 GiB GPU (+ 64 GiB RAM)
        layer_bytes = {i: 1 * GIB for i in range(20)}
        plan = plan_layer_offload(
            layer_bytes,
            non_layer_bytes=2 * GIB,
            free_vram_bytes=12 * GIB,
            total_vram_bytes=12 * GIB,
            kv_reserve_bytes=2 * GIB,
            host_avail_bytes=64 * GIB,
            kind="GGUF MoE expert",
        )
        self.assertTrue(plan.active)
        # 12 - 2 (non-expert) - 2 (KV reserve) = 8 GiB -> keeps 8 layers in VRAM, spills 12 to CPU
        self.assertEqual(plan.resident_layer_ids, tuple(range(8)))
        self.assertEqual(plan.offloaded_layer_ids, tuple(range(8, 20)))
        self.assertEqual(plan.resident_bytes, 8 * GIB)
        self.assertEqual(plan.offloaded_bytes, 12 * GIB)
        self.assertTrue(plan.fits_in_pool)
        self.assertIsNotNone(plan.warning)
        self.assertIn("12/20", plan.warning)
        self.assertIn("slower than full-VRAM", plan.warning)

    def test_plan_generic_gguf_cpu_offload_marks_arbitrary_moe_layers(self):
        from vllm_gguf_plugin import cpu_offload

        class _FakeRouted(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w13_qweight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
                self.w2_qweight = torch.nn.Parameter(torch.empty(0), requires_grad=False)

        class _FakeLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = torch.nn.Module()
                self.mlp.experts = _FakeRouted()

        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([_FakeLayer() for _ in range(10)])

        adapter = types.SimpleNamespace(
            load_spec=types.SimpleNamespace(weights_source=["/tmp/fake_qwen3_moe.gguf"]),
        )
        fake_exp = {i: 2 * GIB for i in range(10)}  # 20 GiB MoE experts
        fake_non = 2 * GIB

        with (
            mock.patch.dict(os.environ, {"KAILLM_CPU_OFFLOAD": "auto"}, clear=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(10 * GIB, 12 * GIB)),
            mock.patch.object(cpu_offload, "_scan_gguf_expert_and_non_expert_bytes", return_value=(fake_exp, fake_non)),
            mock.patch.object(cpu_offload, "available_host_ram_bytes", return_value=64 * GIB),
        ):
            plan = cpu_offload.plan_generic_gguf_cpu_offload(model, adapter)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertTrue(plan.active)
        self.assertGreater(len(plan.offloaded_layer_ids), 0)
        for idx in plan.resident_layer_ids:
            routed = model.model.layers[idx].mlp.experts
            self.assertFalse(getattr(routed.w13_qweight, "_kaillm_cpu_offload", False))
        for idx in plan.offloaded_layer_ids:
            routed = model.model.layers[idx].mlp.experts
            self.assertTrue(getattr(routed.w13_qweight, "_kaillm_cpu_offload", False))
            self.assertTrue(getattr(routed.w2_qweight, "_kaillm_cpu_offload", False))

    def test_plan_generic_exl3_cpu_offload_prefers_moe_and_supports_dense(self):
        from vllm_gguf_plugin import cpu_offload
        from vllm_gguf_plugin.exl3.format import EXL3LayerSpec, EXL3ModelIndex

        def _spec(prefix: str, tk: int, tn: int, k_half2: int = 8) -> EXL3LayerSpec:
            return EXL3LayerSpec(
                prefix=prefix, tk=tk, tn=tn, k_half2=k_half2, codebook=0,
                trellis_file="m.safetensors", su_key=f"{prefix}.suh", su_file="m.safetensors",
                su_is_packed=False, sv_key=f"{prefix}.svh", sv_file="m.safetensors", sv_is_packed=False,
            )

        # Build a synthetic EXL3 MoE index (~16 GiB experts + ~1 GiB dense on 8 GiB GPU)
        moe_layers = {}
        for lidx in range(8):
            moe_layers[f"model.layers.{lidx}.self_attn.q_proj"] = _spec(f"model.layers.{lidx}.self_attn.q_proj", 128, 128)
            for e in range(16):
                moe_layers[f"model.layers.{lidx}.mlp.experts.{e}.gate_proj"] = _spec(
                    f"model.layers.{lidx}.mlp.experts.{e}.gate_proj", 1024, 1024, k_half2=8
                )
        idx = EXL3ModelIndex(
            model_dir=Path("/tmp/exl3-moe"),
            config={"vocab_size": 32000, "hidden_size": 2048, "tie_word_embeddings": True},
            layers=moe_layers,
        )
        with (
            mock.patch.dict(os.environ, {"KAILLM_CPU_OFFLOAD": "auto"}, clear=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(8 * GIB, 8 * GIB)),
            mock.patch.object(cpu_offload, "available_host_ram_bytes", return_value=64 * GIB),
        ):
            plan, scope = cpu_offload.plan_generic_exl3_cpu_offload(idx)
        self.assertEqual(scope, "moe")
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertTrue(plan.active)
        self.assertGreater(len(plan.offloaded_layer_ids), 0)

        # Disabled via KAILLM_CPU_OFFLOAD=0
        with mock.patch.dict(os.environ, {"KAILLM_CPU_OFFLOAD": "0"}, clear=False):
            plan_off, scope_off = cpu_offload.plan_generic_exl3_cpu_offload(idx)
        self.assertIsNone(plan_off)
        self.assertEqual(scope_off, "none")

    def test_downgrade_cudagraph_mode_for_cpu_offload(self):
        from vllm_gguf_plugin.cpu_offload import downgrade_cudagraph_mode_for_cpu_offload

        class _FakeMode:
            NONE = "NONE"
            def __init__(self, name):
                self.name = name

        cfg = types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(cudagraph_mode=_FakeMode("FULL_DECODE_ONLY"))
        )
        self.assertTrue(downgrade_cudagraph_mode_for_cpu_offload(cfg, "test"))
        self.assertEqual(getattr(cfg.compilation_config.cudagraph_mode, "name", cfg.compilation_config.cudagraph_mode), "NONE")
        # Idempotent once NONE
        self.assertFalse(downgrade_cudagraph_mode_for_cpu_offload(cfg, "test"))


class GenericCliAndCatalogPoolTest(unittest.TestCase):
    def test_cli_allows_gguf_moe_exceeding_vram_with_host_ram_pool(self):
        from kaillm import cli

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "qwen3_30b_a3b.gguf"
            entries = [
                ("general.architecture", 8, _gguf_str("qwen3moe")),
                ("qwen3moe.block_count", 4, struct.pack("<I", 48)),
                ("qwen3moe.expert_count", 4, struct.pack("<I", 128)),
                ("qwen3moe.attention.head_count_kv", 4, struct.pack("<I", 4)),
                ("qwen3moe.attention.key_length", 4, struct.pack("<I", 128)),
            ]
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
            for key, kind, payload in entries:
                buf += _gguf_str(key) + struct.pack("<I", kind) + payload
            model.write_bytes(bytes(buf))
            os.truncate(model, 18 * GIB)  # 18 GiB GGUF MoE on 12 GiB GPU + 64 GiB RAM!

            gpu_12g = {"compute_capability": "8.6", "total_memory_MiB": 12288, "free_memory_MiB": 12000, "name": "RTX 3060 12GB"}
            meta = {}
            with mock.patch.object(cli, "available_host_ram_gib", return_value=64.0):
                kv, _ = cli._auto_kv_cache_bytes(
                    str(model), 16384, gpu_12g, 1, [], 2 * GIB, capability="8.6", meta_out=meta
                )
            self.assertGreater(kv, 0)
            self.assertEqual(meta.get("cpu_offload_mode"), "moe_native")
            self.assertIn("slower than full-VRAM", meta.get("cpu_offload_warning", ""))

    def test_cli_injects_vllm_cpu_offload_gb_for_hf_model_exceeding_vram(self):
        from kaillm import cli

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "hf_30b_fp8"
            d.mkdir()
            cfg = {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "num_hidden_layers": 48,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "quantization_config": {"quant_method": "fp8"},
            }
            (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            hdr = json.dumps({
                "model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "F8_E4M3", "shape": [1], "data_offsets": [0, 22 * GIB]},
            }).encode("utf-8")
            shard = d / "model-00001-of-00001.safetensors"
            with open(shard, "wb") as f:
                f.write(struct.pack("<Q", len(hdr)))
                f.write(hdr)
            os.truncate(shard, 22 * GIB + 8 + len(hdr))

            gpu_16g = {"compute_capability": "12.0", "total_memory_MiB": 16384, "free_memory_MiB": 16000, "name": "RTX 5070 Ti"}
            args, forwarded = cli.parser().parse_known_args(["serve", str(d), "--max-model-len", "16384"])
            payload = ROOT / "runtime-source"
            with (
                mock.patch.object(cli, "payload_root", return_value=payload),
                mock.patch.object(cli, "query_gpu", return_value=gpu_16g),
                mock.patch.object(cli, "check_host_compiler", return_value=None),
                mock.patch.object(cli, "available_host_ram_gib", return_value=64.0),
            ):
                cmd, _ = cli.prepare_serve(args, forwarded)
            self.assertIn("--extra-vllm-args", cmd)
            extra = json.loads(cmd[cmd.index("--extra-vllm-args") + 1])
            self.assertIn("--cpu-offload-gb", extra)
            offload_gb = int(extra[extra.index("--cpu-offload-gb") + 1])
            self.assertGreaterEqual(offload_gb, 8)

    def test_catalog_evaluate_fit_uses_vram_plus_ram_and_ranks_full_vram_first(self):
        from kaillm.catalog import CheckpointEntry, HardwareProfile, evaluate_checkpoint_fit, _variant_rank_key

        hw = HardwareProfile(
            os_name="Linux", arch="x86_64", gpu_name="RTX 3060", compute_capability="8.6",
            gpu_count=1, total_vram_mib=12288, free_vram_mib=12000, host_ram_gib=64.0,
            disk_free_gib=200.0, matched_gpu_profile="RTX 3060", exact_gpu_match=True,
        )
        big_moe = CheckpointEntry(
            id="qwen3-30b-moe-q4", family_id="qwen3moe", family_name="Qwen3 MoE",
            family_description="MoE", variant_label="Q4_K_M", tier="public",
            architecture="qwen3moe", repo_id="test/qwen3-moe", primary_file="m.gguf",
            vram_weight_bytes=18 * GIB, disk_bytes=18 * GIB,
            supported_capabilities=("8.6", "12.0"),
        )
        small_moe = CheckpointEntry(
            id="qwen3-30b-moe-q2", family_id="qwen3moe", family_name="Qwen3 MoE",
            family_description="MoE", variant_label="Q2_K", tier="public",
            architecture="qwen3moe", repo_id="test/qwen3-moe", primary_file="m2.gguf",
            vram_weight_bytes=7 * GIB, disk_bytes=7 * GIB,
            supported_capabilities=("8.6", "12.0"),
        )
        ev_big = evaluate_checkpoint_fit(big_moe, hw, max_context_cap=32768)
        ev_small = evaluate_checkpoint_fit(small_moe, hw, max_context_cap=32768)

        self.assertTrue(ev_big.fits)
        self.assertTrue(ev_big.uses_cpu_offload)
        self.assertTrue(any("slower than full-VRAM" in w for w in ev_big.warnings))
        self.assertTrue(ev_small.fits)
        self.assertFalse(ev_small.uses_cpu_offload)
        # Full-VRAM variant still ranks ahead of CPU-offloaded variant
        self.assertGreater(_variant_rank_key(ev_small), _variant_rank_key(ev_big))


if __name__ == "__main__":
    unittest.main()
