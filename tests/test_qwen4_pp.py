# SPDX-License-Identifier: Apache-2.0
"""Unit tests for multi-GPU Qwen4-35B-A3B Chimachima kaiPTQ pipeline parallelism (PP > 1)."""

from __future__ import annotations

import logging
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = ROOT / "runtime-source"
for _p in (str(RUNTIME_SRC), str(RUNTIME_SRC / "gguf-reader")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _FakePPMissingLayer(nn.Module):
    """Mimics vLLM's PPMissingLayer (no mlp / attn_hyper_connection)."""


class _FakeITQExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.itq_gate_up = None
        self.itq_down = None
        self.comp = None


class _FakeDecoderLayer(nn.Module):
    def __init__(self, experts: nn.Module):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = experts
        self.attn_hyper_connection = nn.Module()
        self.attn_hyper_connection.combine_and_mix = lambda h, b, i: (h, b, i)
        self.attn_hyper_connection.mix = lambda h: (h, h, h)


class TestQwen4PipelineParallel(unittest.TestCase):
    def test_load_qwen4_itq_and_comp_skips_pp_missing_layers(self):
        from vllm_gguf_plugin.qwen4 import moe as q4_moe

        class _StubStage:
            def __init__(self, desc, comps, device):
                self.desc = desc
                self.device = device

        class _StubComp:
            def __init__(self, parts, device):
                self.parts = parts
                self.device = device

        class _StubITQ(q4_moe.Qwen4ITQExperts):
            def __init__(self):
                nn.Module.__init__(self)
                self.itq_gate_up = None
                self.itq_down = None
                self.comp = None

        # Simulate PP=2 rank 1 owning layers [2, 3] out of 4 total layers.
        layers = nn.ModuleList([
            _FakePPMissingLayer(),
            _FakePPMissingLayer(),
            _FakeDecoderLayer(_StubITQ()),
            _FakeDecoderLayer(_StubITQ()),
        ])
        model = nn.Module()
        model.model = nn.Module()
        model.model.layers = layers
        model.gguf_paths = ["/fake/qwen4-chimachima.gguf"]
        model.config = types.SimpleNamespace(hidden_size=2048, num_hidden_layers=4)

        manifest = {}
        for il in range(4):
            manifest[f"blk.{il}.ffn_gate_up_exps.weight"] = {"codec": "itq-moe", "layer": il}
            manifest[f"blk.{il}.ffn_down_exps.weight"] = {"codec": "itq-moe", "layer": il}

        loaded_layers = []

        def _fake_load_yaqa_components(_reader, desc):
            loaded_layers.append(desc["layer"])
            return {}

        fake_gguf = types.ModuleType("gguf")
        fake_gguf.GGUFReader = lambda _p: types.SimpleNamespace(tensors=[])

        with mock.patch.dict(sys.modules, {"gguf": fake_gguf}):
            with mock.patch("vllm_gguf_plugin.yaqa_gguf.read_yaqa_manifest", return_value=manifest), \
                 mock.patch("vllm_gguf_plugin.yaqa_gguf.load_yaqa_components", side_effect=_fake_load_yaqa_components), \
                 mock.patch("vllm_gguf_plugin.weight_utils._evict_gguf_reader_pages"), \
                 mock.patch("vllm_gguf_plugin.inkling.itq_moe.ITQExpertStage", _StubStage), \
                 mock.patch("vllm_gguf_plugin.inkling.comp.LayerCompensator", _StubComp), \
                 mock.patch("vllm_gguf_plugin.inkling.comp.read_compensators", return_value={0: "c0", 1: "c1", 2: "c2", 3: "c3"}):
                n_itq, n_comp = q4_moe.load_qwen4_itq_and_comp(model, torch.device("cpu"))

        # Only rank-1 local layers (2, 3) were loaded (4 stages, 2 compensators); layers 0 & 1 skipped!
        self.assertEqual(n_itq, 4)
        self.assertEqual(n_comp, 2)
        self.assertEqual(sorted(loaded_layers), [2, 2, 3, 3])
        for il in (2, 3):
            self.assertIsNotNone(layers[il].mlp.experts.itq_gate_up)
            self.assertIsNotNone(layers[il].mlp.experts.itq_down)
            self.assertEqual(layers[il].mlp.experts.comp.parts, f"c{il}")

    def test_patch_qwen4_pp_ple_allows_pp_gt_1_without_mutating_config(self):
        from vllm_gguf_plugin.qwen4 import runtime_patches as rp

        class _FakeBaseModelState:
            def __init__(self, vllm_config, model, encoder_cache, device):
                self.seen_pp = vllm_config.parallel_config.pipeline_parallel_size
                self.model_config = vllm_config.model_config
                self.max_num_reqs = 8
                self.device = device

        class _FakeQwen4ExpModelState(_FakeBaseModelState):
            def __init__(self, vllm_config, model, encoder_cache, device):
                super().__init__(vllm_config, model, encoder_cache, device)
                if vllm_config.parallel_config.pipeline_parallel_size > 1:
                    raise RuntimeError("N-gram PLE embedding currently requires pipeline_parallel_size=1")
                self.uses_ngram_embedding = True
                self.ngram_context_len = 2

        fake_pkg_vllm = types.ModuleType("vllm")
        fake_models = types.ModuleType("vllm.models")
        fake_q4 = types.ModuleType("vllm.models.qwen4_exp")
        fake_nv = types.ModuleType("vllm.models.qwen4_exp.nvidia")
        fake_ms = types.ModuleType("vllm.models.qwen4_exp.nvidia.model_state")
        fake_ms.Qwen4ExpModelState = _FakeQwen4ExpModelState
        fake_nv.model_state = fake_ms
        fake_q4.nvidia = fake_nv
        fake_models.qwen4_exp = fake_q4
        fake_pkg_vllm.models = fake_models

        injected = {
            "vllm.models": fake_models,
            "vllm.models.qwen4_exp": fake_q4,
            "vllm.models.qwen4_exp.nvidia": fake_nv,
            "vllm.models.qwen4_exp.nvidia.model_state": fake_ms,
        }
        with mock.patch.dict(sys.modules, injected):
            rp._patch_qwen4_pp_ple()
            self.assertTrue(getattr(_FakeQwen4ExpModelState, "_kaillm_pp_ple_patched", False))

            vcfg = types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(pipeline_parallel_size=2),
                model_config=types.SimpleNamespace(
                    hf_text_config=types.SimpleNamespace(
                        ple_layer_ids=[2, 15],
                        ngram_size=3,
                        eos_token_id=151645,
                    )
                ),
            )
            ms = _FakeQwen4ExpModelState(vcfg, None, None, torch.device("cpu"))
            self.assertEqual(ms.seen_pp, 2)
            self.assertEqual(vcfg.parallel_config.pipeline_parallel_size, 2)
            self.assertTrue(ms.uses_ngram_embedding)
            self.assertEqual(ms.ngram_context_len, 2)
            self.assertEqual(tuple(ms.ngram_context.shape), (8, 2))
            self.assertEqual(tuple(ms.ple_query_start_loc.shape), (9,))

    def test_qwen4_adapter_prepare_model_filters_remote_pp_layers_and_offload_bytes(self):
        fake_vllm = types.ModuleType("vllm")
        fake_logger = types.ModuleType("vllm.logger")
        fake_logger.init_logger = logging.getLogger
        fake_me = types.ModuleType("vllm.model_executor")
        fake_ml = types.ModuleType("vllm.model_executor.model_loader")
        fake_reload = types.ModuleType("vllm.model_executor.model_loader.reload")
        fake_reload.record_metadata_for_reloading = lambda _m: None
        fake_vllm_mods = {
            "vllm": fake_vllm,
            "vllm.logger": fake_logger,
            "vllm.model_executor": fake_me,
            "vllm.model_executor.model_loader": fake_ml,
            "vllm.model_executor.model_loader.reload": fake_reload,
        }
        with mock.patch.dict(sys.modules, fake_vllm_mods):
            from vllm_gguf_plugin.weights_adapter import qwen4 as q4_adapter
            from vllm_gguf_plugin.weights_adapter.base import GGUFLoadSpec

            adapter = q4_adapter.Qwen4GGUFAdapter.__new__(q4_adapter.Qwen4GGUFAdapter)
            adapter.is_mtp = False
            adapter.mmproj = None
            adapter.config = types.SimpleNamespace(
                get_text_config=lambda: types.SimpleNamespace(hc_lowrank=32, hc_count=4)
            )
            adapter._layer_expert_bytes = {0: 1000, 1: 1000, 2: 1000, 3: 1000}
            adapter.load_spec = GGUFLoadSpec(
                weights_source=["/fake/q4.gguf"],
                unquantized_modules=[],
                gguf_to_hf_name_map={
                    "token_embd.weight": "model.embed_tokens.weight",
                    "output.weight": "lm_head.weight",
                    "blk.0.attn_norm.weight": "model.layers.0.input_layernorm.weight",
                    "blk.1.attn_norm.weight": "model.layers.1.input_layernorm.weight",
                    "blk.2.attn_norm.weight": "model.layers.2.input_layernorm.weight",
                    "blk.3.attn_norm.weight": "model.layers.3.input_layernorm.weight",
                },
                gguf_row_splits={
                    "blk.0.attn_qkv.weight": [("blk.0.attn_q.weight", 64)],
                    "blk.2.attn_qkv.weight": [("blk.2.attn_q.weight", 64)],
                },
            )

            # PP=2 rank 1 owns layers [2, 4).
            model = nn.Module()
            model.model = nn.Module()
            model.model.start_layer = 2
            model.model.end_layer = 4
            model.model.layers = nn.ModuleList([
                _FakePPMissingLayer(),
                _FakePPMissingLayer(),
                _FakeDecoderLayer(_FakeITQExperts()),
                _FakeDecoderLayer(_FakeITQExperts()),
            ])

            with mock.patch.object(adapter, "_maybe_plan_cpu_expert_offload") as mock_off:
                adapter.prepare_model(model)
                mock_off.assert_called_once_with(model)

            self.assertIn("token_embd.weight", adapter.load_spec.gguf_to_hf_name_map)
            self.assertIn("output.weight", adapter.load_spec.gguf_to_hf_name_map)
            self.assertNotIn("blk.0.attn_norm.weight", adapter.load_spec.gguf_to_hf_name_map)
            self.assertNotIn("blk.1.attn_norm.weight", adapter.load_spec.gguf_to_hf_name_map)
            self.assertIn("blk.2.attn_norm.weight", adapter.load_spec.gguf_to_hf_name_map)
            self.assertIn("blk.3.attn_norm.weight", adapter.load_spec.gguf_to_hf_name_map)
            self.assertEqual(list(adapter.load_spec.gguf_row_splits.keys()), ["blk.2.attn_qkv.weight"])

            # Verify _maybe_plan_cpu_expert_offload only sums local rank layers (4 GiB, not 12 GiB).
            adapter._layer_expert_bytes = {
                0: 4 * (1 << 30),
                1: 4 * (1 << 30),
                2: 2 * (1 << 30),
                3: 2 * (1 << 30),
            }
            with mock.patch("torch.cuda.is_available", return_value=True), \
                 mock.patch("torch.cuda.mem_get_info", return_value=(10 * (1 << 30), 16 * (1 << 30))):
                adapter._maybe_plan_cpu_expert_offload(model)
            # 4 GiB local experts + 4.5 GiB reserve = 8.5 GiB <= 10 GiB free -> NO offload!
            self.assertFalse(getattr(adapter, "_cpu_expert_offload_active", False))

    def test_catalog_and_deploy_qwen4_chimachima_pp2_vs_pp4(self):
        from kaillm import catalog, deploy

        hw2 = catalog.HardwareProfile(
            os_name="Linux", arch="x86_64",
            gpu_name="2x NVIDIA GeForce RTX 5060 Ti",
            compute_capability="12.0",
            total_vram_mib=16384, free_vram_mib=16000, gpu_count=2,
            host_ram_gib=64.0, disk_free_gib=200.0,
            matched_gpu_profile="RTX 5070 Ti", exact_gpu_match=False,
        )
        q4_chima = catalog.find_checkpoint_by_id("qwen4-chimachima-q3_k_s")
        fit2 = catalog.evaluate_checkpoint_fit(q4_chima, hw2)
        self.assertTrue(fit2.fits)
        self.assertTrue(fit2.use_dflash)
        self.assertEqual(fit2.target_context, 262_144)

        paths = {
            "model_path": "/tmp/q4-chima.gguf",
            "ple_path": None,
            "tokenizer_path": None,
            "dflash_path": "/tmp/dflash2",
            "dspark_path": None,
        }
        args2, _ = deploy.build_serve_spec(fit2, paths, device="0,1", hw=hw2)
        self.assertIn("--pipeline-parallel-size", args2)
        self.assertEqual(args2[args2.index("--pipeline-parallel-size") + 1], "2")
        self.assertNotIn("--tensor-parallel-size", args2)
        self.assertIn("--dflash", args2)

        # At PP=4 (4x 12 GB), Qwen4 Chimachima still fits via PP=4, but DFlash2 is auto-disabled
        # because aux tap layer 20 lives on rank 2 rather than last rank 3 (layers 30..39).
        hw4 = catalog.HardwareProfile(
            os_name="Linux", arch="x86_64",
            gpu_name="4x NVIDIA GeForce RTX 3060",
            compute_capability="8.6",
            total_vram_mib=12288, free_vram_mib=12000, gpu_count=4,
            host_ram_gib=64.0, disk_free_gib=200.0,
            matched_gpu_profile="RTX 3060", exact_gpu_match=True,
        )
        fit4 = catalog.evaluate_checkpoint_fit(q4_chima, hw4)
        self.assertTrue(fit4.fits)
        self.assertFalse(fit4.use_dflash)


if __name__ == "__main__":
    unittest.main()
