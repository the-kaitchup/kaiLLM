# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for generalized Strata-inspired adaptive expert caching,
incremental GGUF page-cache eviction, and Mistral 5 launcher `_C_gguf` auto-build.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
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

MIB = 1024 ** 2
GIB = 1024 ** 3


class AdaptiveExpertCachePlannerTests(unittest.TestCase):
    def test_weighted_plan_adaptive_layer_specs_gives_looped_layers_more_slots(self):
        from vllm_gguf_plugin.adaptive_expert_cache import plan_adaptive_layer_specs

        # 4 layers: layers 1 & 2 are looped (weight=3.0), layers 0 & 3 are non-looped (weight=1.0).
        layer_infos = {}
        for lid in range(4):
            layer_infos[lid] = {
                "kind": "ggml",
                "E": 128,
                "total_bytes": 128 * 4 * MIB,  # 512 MiB/layer (2048 MiB total)
                "up_bytes_per_exp": 2 * MIB,
                "dn_bytes_per_exp": 2 * MIB,
                "weight": 3.0 if lid in (1, 2) else 1.0,
            }
        with mock.patch.dict(os.environ, {"KAILLM_ADAPTIVE_EXPERT_CACHE": "auto"}, clear=False):
            specs = plan_adaptive_layer_specs(layer_infos, 800 * MIB, n_shadow_per_tier=1)
        self.assertIsNotNone(specs)
        assert specs is not None
        self.assertEqual(set(specs.keys()), {0, 1, 2, 3})
        # Looped layers (weight 3x) should receive strictly more active slots than non-looped layers.
        self.assertGreater(specs[1].total_active, specs[0].total_active)
        self.assertEqual(specs[1].total_active, specs[2].total_active)
        self.assertEqual(specs[0].total_active, specs[3].total_active)
        self.assertLessEqual(sum(s.total_bytes for s in specs.values()), 800 * MIB)

    def test_plan_generic_adaptive_slots_thresholds_and_overrides(self):
        from vllm_gguf_plugin.adaptive_expert_cache import plan_generic_adaptive_slots

        layer_bytes = {i: 256 * MIB for i in range(40)}  # 10 GiB total
        layer_E = {i: 256 for i in range(40)}            # 1 MiB/expert

        # 4 GiB budget (< 75% of 10 GiB, ~102 slots/layer) -> activates!
        with mock.patch.dict(os.environ, {"KAILLM_ADAPTIVE_EXPERT_CACHE": "auto"}, clear=False):
            slots = plan_generic_adaptive_slots(layer_bytes, layer_E, 4 * GIB)
        self.assertIsNotNone(slots)
        assert slots is not None
        self.assertEqual(len(slots), 40)
        self.assertTrue(all(90 <= v <= 110 for v in slots.values()))

        # 8 GiB budget (>= 75% of 10 GiB) -> falls back to static full-layer pinning in auto mode
        with mock.patch.dict(os.environ, {"KAILLM_ADAPTIVE_EXPERT_CACHE": "auto"}, clear=False):
            self.assertIsNone(plan_generic_adaptive_slots(layer_bytes, layer_E, 8 * GIB))

        # Forced ON -> activates even at 80% budget
        with mock.patch.dict(os.environ, {"KAILLM_ADAPTIVE_EXPERT_CACHE": "1"}, clear=False):
            forced = plan_generic_adaptive_slots(layer_bytes, layer_E, 8 * GIB)
            self.assertIsNotNone(forced)

        # Opt-out -> always None
        with mock.patch.dict(os.environ, {"KAILLM_ADAPTIVE_EXPERT_CACHE": "0"}, clear=False):
            self.assertIsNone(plan_generic_adaptive_slots(layer_bytes, layer_E, 4 * GIB))

        # Too tight (< min_active_per_layer=8 slots/layer) -> None
        with mock.patch.dict(os.environ, {"KAILLM_ADAPTIVE_EXPERT_CACHE": "auto"}, clear=False):
            self.assertIsNone(plan_generic_adaptive_slots(layer_bytes, layer_E, 100 * MIB))


class GenericAdaptiveExpertCacheExecutionTests(unittest.TestCase):
    def test_strata_slot_policy_tinylfu_blocks_one_hit_wonders(self):
        from vllm_gguf_plugin.adaptive_expert_cache import _StrataSlotPolicy

        pol = _StrataSlotPolicy(num_experts=64, n_slots=4, admit_mode="lfu")
        # Warm up 4 hot experts [0, 1, 2, 3] well past grace period (steps > 12)
        for _ in range(20):
            pol.step_decay()
            hits, misses = pol.touch_and_split([0, 1, 2, 3])
            for e in misses:
                pol.try_admit(e, set(hits))
        self.assertEqual(set(pol.resident.keys()), {0, 1, 2, 3})

        # A cold 1-hit wonder (expert 50) must be rejected by TinyLFU!
        pol.step_decay()
        hits, misses = pol.touch_and_split([0, 50])
        self.assertEqual(hits, [0])
        self.assertEqual(misses, [50])
        self.assertIsNone(pol.try_admit(50, set(hits), miss_count=1))
        self.assertNotIn(50, pol.resident)

        # Repeatedly routing expert 50 until its frequency overtakes the coldest resident admits it!
        admitted_slot = None
        for _ in range(30):
            pol.step_decay()
            hits, misses = pol.touch_and_split([0, 1, 2, 50])
            if 50 in misses:
                admitted_slot = pol.try_admit(50, set(hits), miss_count=2)
                if admitted_slot is not None:
                    break
        self.assertIsNotNone(admitted_slot)
        self.assertIn(50, pol.resident)
        # Expert 3 (the one that stopped being hit) should be the evicted victim!
        self.assertNotIn(3, pol.resident)

    def test_generic_gguf_expert_cache_exact_weights_and_prefill_priming(self):
        from vllm_gguf_plugin.adaptive_expert_cache import GenericGGUFExpertCacheLayer

        torch.manual_seed(7)
        E = 32
        w13 = torch.randint(0, 255, (E, 16, 8), dtype=torch.uint8)
        w2 = torch.randint(0, 255, (E, 8, 8), dtype=torch.uint8)
        w3 = torch.randint(0, 255, (E, 16, 8), dtype=torch.uint8)

        # Run on CPU tensor device for deterministic CI verification without requiring CUDA
        cache = GenericGGUFExpertCacheLayer(0, w13, w2, n_slots=8, device=torch.device("cpu"), w3_host=w3)
        self.assertEqual(cache.n_slots, 8)
        self.assertGreater(cache.vram_bytes, 0)

        # Initial slots [0..7] should match host tensors bit-for-bit
        for e in range(8):
            s = cache.policy.resident[e]
            self.assertTrue(torch.equal(cache.w13_vram[s], w13[e]))
            self.assertTrue(torch.equal(cache.w2_vram[s], w2[e]))
            self.assertTrue(torch.equal(cache.w3_vram[s], w3[e]))

        # Step with misses [10, 12] during warm grace -> admitted into VRAM cache slots with exact bytes!
        slot_map, cold_ids = cache.prepare_step([0, 1, 10, 12], [1, 1, 1, 1])
        self.assertEqual(cold_ids, [])
        for e in (0, 1, 10, 12):
            s = slot_map[e]
            self.assertTrue(torch.equal(cache.w13_vram[s], w13[e]))
            self.assertTrue(torch.equal(cache.w2_vram[s], w2[e]))
            self.assertTrue(torch.equal(cache.w3_vram[s], w3[e]))

        # Prefill GPU-chunk priming copies hottest prompt experts directly into cache slots!
        chunk_ids = [20, 21, 22, 23]
        primed = cache.prime_from_gpu_chunk(
            chunk_ids, [15, 12, 9, 6], w13[chunk_ids], w2[chunk_ids], w3[chunk_ids], max_prime=3
        )
        self.assertEqual(primed, 3)
        for e in (20, 21, 22):
            self.assertIn(e, cache.policy.resident)
            s = cache.policy.resident[e]
            self.assertTrue(torch.equal(cache.w13_vram[s], w13[e]))
            self.assertTrue(torch.equal(cache.w2_vram[s], w2[e]))

    def test_generic_gguf_unified_scratch_slots_and_resident_prefill_split(self):
        import ast
        from vllm_gguf_plugin.adaptive_expert_cache import GenericGGUFExpertCacheLayer

        # Extract the real `_stage_and_copy_experts` and `_apply_cpu_offloaded_gguf_moe` from
        # `fused_moe.py` without requiring GPU-only `vllm` package in host CPU unit tests.
        fm_path = RUNTIME / "vllm_gguf_plugin" / "quantization" / "fused_moe.py"
        fm_src = fm_path.read_text(encoding="utf-8")
        fm_tree = ast.parse(fm_src)
        ns = {
            "torch": torch,
            "RoutedExperts": object,
            "_OFFLOAD_STAGE": {},
            "_moe_eager_break": lambda fn: fn,
            "_split_gate_up_types": lambda lay: (lay.w13_qweight_type.weight_type, lay.w3_qweight_type.weight_type),
        }
        for node in fm_tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_stage_and_copy_experts",
                "_apply_cpu_offloaded_gguf_moe",
            ):
                mod = ast.Module(body=[node], type_ignores=[])
                exec(compile(mod, str(fm_path), "exec"), ns)
        _apply_cpu_offloaded_gguf_moe = ns["_apply_cpu_offloaded_gguf_moe"]

        torch.manual_seed(11)
        E, H = 24, 6
        w13 = torch.randn((E, H, H), dtype=torch.float32)
        w2 = torch.randn((E, H, H), dtype=torch.float32)

        cache = GenericGGUFExpertCacheLayer(0, w13, w2, n_slots=6, device=torch.device("cpu"), scratch_slots=4)
        self.assertEqual(cache.n_slots, 6)
        self.assertEqual(cache.n_scratch, 4)
        self.assertEqual(cache.w13_vram.shape[0], 10)

        # Warm up 6 hot experts [0..5] past the TinyLFU grace period so cold 1-hit wonders get rejected.
        for _ in range(20):
            cache.prepare_step_unified([0, 1, 2, 3, 4, 5], [2, 2, 2, 2, 2, 2])
        hot_before = set(cache.policy.resident.keys())
        self.assertEqual(hot_before, {0, 1, 2, 3, 4, 5})

        # Now request 2 hits + 3 cold 1-hit wonders: all 3 cold misses must fit in scratch slots [6..8]
        # with ZERO overflow AND zero eviction of hot experts!
        slot_map, overflow = cache.prepare_step_unified([0, 1, 18, 19, 20], [1, 1, 1, 1, 1])
        self.assertEqual(overflow, [])
        self.assertEqual(set(cache.policy.resident.keys()), hot_before)
        for cold_e in (18, 19, 20):
            sc = slot_map[cold_e]
            self.assertGreaterEqual(sc, cache.n_slots)
            self.assertTrue(torch.equal(cache.w13_vram[sc], w13[cold_e]))
            self.assertTrue(torch.equal(cache.w2_vram[sc], w2[cold_e]))

        # Resident-first prefill split partitions active experts cleanly with zero loss.
        res_map, miss_ids, miss_counts = cache.split_resident_and_missing([0, 2, 15, 22], [10, 8, 5, 3])
        self.assertEqual(set(res_map.keys()), {0, 2})
        self.assertEqual(miss_ids, [15, 22])
        self.assertEqual(miss_counts, [5, 3])

        # End-to-end exactness of _apply_cpu_offloaded_gguf_moe for BOTH B=1 unified scratch decode
        # and large-batch resident-first prefill against direct uncached reference!
        def _fake_moe_op(x, w13_t, w2_t, topk_w, topk_i, *_args):
            out = torch.zeros_like(x)
            for t in range(x.shape[0]):
                for j in range(topk_i.shape[1]):
                    wt = topk_w[t, j]
                    if wt == 0:
                        continue
                    e = int(topk_i[t, j].item())
                    h = x[t] @ w13_t[e].t()
                    out[t] += wt * (h @ w2_t[e].t())
            return out

        layer = types.SimpleNamespace(
            w13_qweight=w13,
            w2_qweight=w2,
            w13_qweight_type=types.SimpleNamespace(weight_type=12),
            w2_qweight_type=types.SimpleNamespace(weight_type=12),
            activation=types.SimpleNamespace(value="silu"),
            _kaillm_adaptive_cache=cache,
        )
        # B=1 decode with mix of hot + cold + overflow experts
        x1 = torch.randn((1, H), dtype=torch.float32)
        ids1 = torch.tensor([[0, 1, 14, 15, 16, 17, 21, 22]], dtype=torch.int32)
        w1 = torch.softmax(torch.randn((1, 8), dtype=torch.float32), dim=-1)
        ref1 = _fake_moe_op(x1, w13, w2, w1, ids1)
        got1 = _apply_cpu_offloaded_gguf_moe(layer, x1, w1, ids1, _fake_moe_op)
        self.assertTrue(torch.allclose(got1, ref1, atol=1e-5, rtol=1e-5))

        # Prefill path (u > chunk_e=4) splits resident VRAM + streamed misses bit-accurately
        x_pf = torch.randn((12, H), dtype=torch.float32)
        ids_pf = torch.randint(0, E, (12, 4), dtype=torch.int32)
        w_pf = torch.softmax(torch.randn((12, 4), dtype=torch.float32), dim=-1)
        ref_pf = _fake_moe_op(x_pf, w13, w2, w_pf, ids_pf)
        with mock.patch.dict(os.environ, {"KAILLM_GGUF_OFFLOAD_EXPERT_CHUNK": "4"}, clear=False):
            got_pf = _apply_cpu_offloaded_gguf_moe(layer, x_pf, w_pf, ids_pf, _fake_moe_op)
        self.assertTrue(torch.allclose(got_pf, ref_pf, atol=1e-5, rtol=1e-5))

    def test_inkling_partial_uva_miss_backend_policy(self):
        from vllm_gguf_plugin.inkling.expert_offload import OffloadedLayerController

        ctrl = object.__new__(OffloadedLayerController)
        ctrl.has_vram = True
        ctrl.E = 64
        ctrl._has_uva_host_alias = lambda: True
        ctrl._avg_expert_bytes = lambda: int(2.0 * MIB)

        # Slow PCIe x4 (RTX 3050): must stay 100% CPU (0 UVA slots)
        ctrl._pcie_gbps = 2.8
        with mock.patch.dict(os.environ, {"KAILLM_OFFLOAD_ADAPTIVE_MISS_BACKEND": "auto"}, clear=False):
            self.assertEqual(ctrl._resolve_partial_uva_slots(1, 8, 8), 0)

        # Fast PCIe Gen4 + low/throttled container vCPUs (<=6): offload all misses to GPU UVA
        ctrl._pcie_gbps = 14.0
        with mock.patch.dict(os.environ, {"KAILLM_OFFLOAD_ADAPTIVE_MISS_BACKEND": "auto"}, clear=False):
            self.assertEqual(ctrl._resolve_partial_uva_slots(1, 8, 4), 8)
            self.assertEqual(ctrl._resolve_partial_uva_slots(1, 8, 8), 6)
            self.assertEqual(ctrl._resolve_partial_uva_slots(1, 8, 16), 4)

        # Explicit overrides
        with mock.patch.dict(os.environ, {"KAILLM_OFFLOAD_ADAPTIVE_MISS_BACKEND": "cpu"}, clear=False):
            self.assertEqual(ctrl._resolve_partial_uva_slots(1, 8, 4), 0)
        with mock.patch.dict(os.environ, {"KAILLM_OFFLOAD_ADAPTIVE_MISS_BACKEND": "uva"}, clear=False):
            self.assertEqual(ctrl._resolve_partial_uva_slots(1, 8, 16), 8)
        with mock.patch.dict(os.environ, {"KAILLM_OFFLOAD_ADAPTIVE_MISS_BACKEND": "hybrid"}, clear=False):
            self.assertEqual(ctrl._resolve_partial_uva_slots(1, 8, 16), 4)

    def test_generic_exl3_expert_cache_mixed_k_half2_exactness(self):
        from vllm_gguf_plugin.adaptive_expert_cache import GenericEXL3ExpertCacheLayer

        def _part(k_half2: int, cb: int, seed: int):
            g = torch.Generator().manual_seed(seed)
            return types.SimpleNamespace(
                trellis=torch.randint(-1000, 1000, (4, 4, k_half2 * 8), dtype=torch.int16, generator=g),
                suh=torch.randn(64, dtype=torch.float16, generator=g),
                svh=torch.randn(64, dtype=torch.float16, generator=g),
                k_half2=k_half2,
                codebook=cb,
            )

        # Mix k_half2=2, 3, 4 (EXL3-KFC mixed-precision experts!)
        E = 16
        gates = [_part(2 + (e % 3), e % 2, 100 + e) for e in range(E)]
        ups = [_part(2 + (e % 3), e % 2, 200 + e) for e in range(E)]
        downs = [_part(2 + (e % 3), e % 2, 300 + e) for e in range(E)]

        cache = GenericEXL3ExpertCacheLayer(0, gates, ups, downs, n_slots=4, device=torch.device("cpu"))
        keep, g_tup, u_tup, d_tup = cache.fetch_stage_ptrs(
            [0, 5, 9, 14], gates, ups, downs, torch.device("cpu"), counts=[1, 2, 2, 2]
        )
        g_tp, g_sup, g_svp, g_kh2, g_cb = g_tup
        self.assertEqual(g_tp.shape, (4,))
        self.assertEqual(g_kh2.tolist(), [gates[e].k_half2 for e in (0, 5, 9, 14)])
        self.assertEqual(g_cb.tolist(), [gates[e].codebook for e in (0, 5, 9, 14)])
        # Verify cached slot contents match source trellis & signs bit-for-bit!
        for e in (0, 5, 9, 14):
            if e in cache.policy.resident:
                s = cache.policy.resident[e]
                g_flat = gates[e].trellis.reshape(-1)
                self.assertTrue(torch.equal(cache.g_tr[s, : g_flat.numel()], g_flat))
                self.assertTrue(torch.equal(cache.g_su[s], gates[e].suh))
                self.assertTrue(torch.equal(cache.d_sv[s], downs[e].svh))
        del keep, u_tup, d_tup


class IncrementalEvictionAndLauncherTests(unittest.TestCase):
    def test_evict_gguf_tensor_pagecache_calls_fadvise_for_large_tensors(self):
        from vllm_gguf_plugin.mistral5.offload import evict_gguf_tensor_pagecache

        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"\x00" * 4096)
            fname = tf.name
        try:
            t_big = types.SimpleNamespace(name="token_embd.weight", n_bytes=2 * MIB, data_offset=1024)
            t_lin = types.SimpleNamespace(name="blk.0.attn_q.weight", n_bytes=4 * MIB, data_offset=3 * MIB)
            t_tiny = types.SimpleNamespace(name="blk.0.attn_norm.weight", n_bytes=16 * 1024, data_offset=7 * MIB)
            part = types.SimpleNamespace(
                data=types.SimpleNamespace(filename=fname),
                data_offset=4096,
                tensors=[t_big, t_lin, t_tiny],
            )
            view = types.SimpleNamespace(reader=types.SimpleNamespace(parts=[part]))
            calls: list[tuple[int, int]] = []

            def _fake_fadvise(_fd, off, nb, advice):
                calls.append((off, nb))
                self.assertEqual(advice, os.POSIX_FADV_DONTNEED)

            with mock.patch.object(os, "posix_fadvise", side_effect=_fake_fadvise):
                ev = evict_gguf_tensor_pagecache(view, ["token_embd.weight", "blk.0.attn_norm.weight"])
                self.assertEqual(ev, 2 * MIB)
                self.assertEqual(calls, [(4096 + 1024, 2 * MIB)])
                # Second call uses cached index cleanly
                ev2 = evict_gguf_tensor_pagecache(view, ["blk.0.attn_q.weight"])
                self.assertEqual(ev2, 4 * MIB)
                self.assertEqual(len(calls), 2)
        finally:
            os.unlink(fname)

    def test_ensure_mistral5_c_gguf_skips_unwanted_and_hits_stamp_fast_path(self):
        from kaillm import gguf_extension as ge
        from kaillm import mistral5_launcher as ml

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = root / "payload"
            csrc = payload / "vllm_gguf_plugin" / "csrc"
            csrc.mkdir(parents=True)
            (csrc / "dummy.cpp").write_text("// test\n", encoding="utf-8")
            rt_dir = root / "plugin-rt"
            rt_dir.mkdir()
            py_exe = root / "python"
            py_exe.write_text("#!/bin/sh\n", encoding="utf-8")

            # Opt-out via env var
            with mock.patch.dict(os.environ, {"KAILLM_SKIP_C_GGUF_BUILD": "1"}, clear=False):
                self.assertFalse(ml.ensure_mistral5_c_gguf(py_exe, payload, rt_dir))

            # Non-wanted capability (e.g. Blackwell 12.0 uses native kernels, not _C_gguf)
            with (
                mock.patch.dict(os.environ, {"KAILLM_SKIP_C_GGUF_BUILD": "0"}, clear=False),
                mock.patch.object(ge, "gpu_capability", return_value="12.0"),
                mock.patch.object(ge, "wanted", return_value=False),
            ):
                self.assertFalse(ml.ensure_mistral5_c_gguf(py_exe, payload, rt_dir))

            # Fast stamp hit returns True without probing or compiling!
            ext = payload / "vllm_gguf_plugin" / ge.EXTENSION
            ext.write_bytes(b"fake-so")
            stamp = rt_dir / "_C_gguf.mistral5.json"
            stamp.write_text(
                json.dumps(
                    {
                        "capability": "8.6",
                        "csrc_sha256": ge.csrc_sha256(payload),
                        "python": str(py_exe.resolve()),
                        "extension_sha256": ge.file_sha256(ext),
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.dict(os.environ, {"KAILLM_SKIP_C_GGUF_BUILD": "0"}, clear=False),
                mock.patch.object(ge, "gpu_capability", return_value="8.6"),
                mock.patch.object(ge, "wanted", return_value=True),
                mock.patch.object(ml, "_probe_mistral5_c_gguf") as probe_mock,
            ):
                self.assertTrue(ml.ensure_mistral5_c_gguf(py_exe, payload, rt_dir))
                probe_mock.assert_not_called()

            # Missing nvcc returns False gracefully without crashing
            stamp.unlink()
            ext.unlink()
            with (
                mock.patch.dict(os.environ, {"KAILLM_SKIP_C_GGUF_BUILD": "0"}, clear=False),
                mock.patch.object(ge, "gpu_capability", return_value="8.6"),
                mock.patch.object(ge, "wanted", return_value=True),
                mock.patch.object(ml, "_find_mistral5_cuda_home", return_value=None),
            ):
                self.assertFalse(ml.ensure_mistral5_c_gguf(py_exe, payload, rt_dir))

    def test_find_mistral5_cuda_home_prefers_venv_over_cuda_home_with_symlinked_python(self):
        from kaillm import mistral5_launcher as ml

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ext_py = root / "uv-python" / "bin" / "python3.12"
            ext_py.parent.mkdir(parents=True)
            ext_py.write_text("#!/bin/sh\n", encoding="utf-8")

            venv_dir = root / "m5-venv"
            py_link = venv_dir / "bin" / "python"
            py_link.parent.mkdir(parents=True)
            py_link.symlink_to(ext_py)

            venv_cu13 = venv_dir / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
            (venv_cu13 / "bin").mkdir(parents=True)
            (venv_cu13 / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")

            sys_cuda = root / "sys-cuda-12.8"
            (sys_cuda / "bin").mkdir(parents=True)
            (sys_cuda / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"CUDA_HOME": str(sys_cuda)}, clear=False):
                found = ml._find_mistral5_cuda_home(py_link)
            self.assertEqual(found, venv_cu13)

    def test_mistral5_sm89_ada_indexer_vs_fp8_kv_split(self):
        from vllm_gguf_plugin.mistral5 import runtime_patches as rp

        with mock.patch.object(rp, "_device_capability", return_value=(8, 6)):
            self.assertTrue(rp.is_ampere_or_pre_fp8())
            self.assertTrue(rp.needs_non_deepgemm_indexer())

        with mock.patch.object(rp, "_device_capability", return_value=(8, 9)):
            self.assertFalse(rp.is_ampere_or_pre_fp8())
            self.assertTrue(rp.needs_non_deepgemm_indexer())

        with mock.patch.object(rp, "_device_capability", return_value=(9, 0)):
            self.assertFalse(rp.is_ampere_or_pre_fp8())
            self.assertFalse(rp.needs_non_deepgemm_indexer())

        with mock.patch.object(rp, "_device_capability", return_value=(12, 0)):
            self.assertFalse(rp.is_ampere_or_pre_fp8())
            self.assertFalse(rp.needs_non_deepgemm_indexer())

    def test_inkling_native_profiling_kv_reserve_accounts_for_max_model_len(self):
        from vllm_gguf_plugin.inkling import expert_offload as eo

        tc = types.SimpleNamespace(
            num_hidden_layers=24,
            loop_start=6,
            loop_end=18,
            loop_count=3,
            num_key_value_heads=4,
            head_dim=128,
            sliding_window=1024,
            sliding_window_pattern=[(i % 2 == 0) for i in range(24)],
        )
        vcfg_exact = types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=75776, hf_config=tc),
            cache_config=types.SimpleNamespace(
                kv_cache_memory_bytes=None,
                gpu_memory_utilization=0.90,
                cache_dtype="fp8",
            ),
            speculative_config=None,
        )
        vcfg_spec = types.SimpleNamespace(
            model_config=vcfg_exact.model_config,
            cache_config=vcfg_exact.cache_config,
            speculative_config=types.SimpleNamespace(method="dflash", num_speculative_tokens=5),
        )
        est_exact = eo._estimate_kv_cache_bytes_from_vcfg(vcfg_exact)
        est_spec = eo._estimate_kv_cache_bytes_from_vcfg(vcfg_spec)
        # 24 full-attn logical layers * 75776 * 1024 B/tok ~= 1.73 GiB (+ alignment)
        self.assertGreater(est_exact, int(1.5 * 1024 * MIB))
        self.assertGreater(est_spec, int(est_exact * 1.2))

        total_8g = int(7.67 * 1024 * MIB)
        fake_vllm_cfg = types.SimpleNamespace(get_current_vllm_config_or_none=lambda: vcfg_exact)
        with (
            mock.patch.dict(os.environ, {"KAILLM_OFFLOAD_KV_RESERVE_MIB": ""}, clear=False),
            mock.patch.dict(sys.modules, {"vllm.config": fake_vllm_cfg}),
        ):
            kv_b, spec_b = eo._resolve_kv_and_spec_reserve(total_8g)
        self.assertEqual(spec_b, 0)
        # Must include BOTH (1 - util) headroom AND estimated KV for max_model_len!
        self.assertGreater(kv_b, int(0.10 * total_8g) + int(1.5 * 1024 * MIB))

        # Explicit KAILLM_OFFLOAD_KV_RESERVE_MIB must override native estimation
        with (
            mock.patch.dict(os.environ, {"KAILLM_OFFLOAD_KV_RESERVE_MIB": "2100"}, clear=False),
            mock.patch.dict(sys.modules, {"vllm.config": fake_vllm_cfg}),
        ):
            kv_env, _ = eo._resolve_kv_and_spec_reserve(total_8g)
        self.assertEqual(kv_env, 2100 * MIB)

    def test_muse_glimmer_config_dict_handles_omitted_tokenizer_tokens(self):
        from vllm_gguf_plugin.muse_glimmer_metadata import muse_glimmer_config_dict

        # Simulate open_fast_gguf_reader(include_tokenizer_arrays=False) omitting tokenizer.ggml.tokens
        md = {
            "general.architecture": "muse-glimmer",
            "muse-glimmer.block_count": 52,
            "muse-glimmer.embedding_length": 5120,
            "muse-glimmer.feed_forward_length": 16384,
            "muse-glimmer.attention.head_count": 40,
            "muse-glimmer.attention.head_count_kv": 8,
            "muse-glimmer.attention.key_length": 128,
            "muse-glimmer.context_length": 131072,
            "muse-glimmer.attention.layer_norm_rms_epsilon": 1e-6,
        }
        cfg = muse_glimmer_config_dict(
            md, {"token_embd.weight", "output_norm.weight"}, vocab_size_hint=201088
        )
        self.assertEqual(cfg["vocab_size"], 201088)
        self.assertTrue(cfg["tie_word_embeddings"])

    def test_mistral5_find_existing_uv_checks_managed_and_cargo_dirs(self):
        from kaillm import mistral5_launcher as ml

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            managed_uv = root / "bin" / "uv"
            managed_uv.parent.mkdir(parents=True)
            managed_uv.write_text("#!/bin/sh\n", encoding="utf-8")
            managed_uv.chmod(0o755)
            with (
                mock.patch.object(ml.shutil, "which", return_value=None),
                mock.patch.object(ml, "_mistral5_data_root", return_value=root),
                mock.patch.object(Path, "home", return_value=root / "empty-home"),
            ):
                self.assertEqual(ml._find_existing_uv(), str(managed_uv))


if __name__ == "__main__":
    unittest.main()
