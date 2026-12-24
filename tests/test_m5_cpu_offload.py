# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Mistral 5 (NemoChonk) auto CPU+VRAM expert offloading."""
from __future__ import annotations

import ctypes
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vllm_gguf_plugin.inkling.expert_offload import (
    _LayerMoEDescC,
    _get_cpu_iq_tables,
    get_cpu_lib,
)
from vllm_gguf_plugin.mistral5 import experts as m5ex
from vllm_gguf_plugin.mistral5.offload import M5OffloadPlan


def test_m5_clamped_relu2_fused_cpu_kernel_matches_pytorch():
    """Verify inkling_offload_cuda.cu non-gated clamped_relu2 matches Relu2Experts on D=768, F=4096, k=10."""
    lib = get_cpu_lib()
    if lib is None:
        pytest.skip("C++ compiler unavailable for offload CPU library")

    # Small E=16 synthetic Q8_0 (type 8) expert stacks with exact M5 dimensions (L=768, F=4096)
    E, L, F = 16, 768, 4096
    # Q8_0: 34 bytes per 32 elements (2B fp16 scale + 32 x int8)
    rng = np.random.default_rng(123)

    def make_q8_stage(rows: int, cols: int):
        nblk = cols // 32
        rb = nblk * 34
        raw = np.zeros((E, rows, rb), dtype=np.uint8)
        for b in range(nblk):
            off = b * 34
            scales = rng.uniform(0.001, 0.005, size=(E, rows)).astype(np.float16)
            raw[:, :, off : off + 2] = scales.view(np.uint8).reshape(E, rows, 2)
            qs = rng.integers(-64, 64, size=(E, rows, 32), dtype=np.int8)
            raw[:, :, off + 2 : off + 34] = qs.view(np.uint8)
        from vllm_gguf_plugin.inkling.moe import ExpertStage

        return ExpertStage(8, torch.from_numpy(raw), rows, cols, None)

    up = make_q8_stage(F, L)
    dn = make_q8_stage(L, F)

    def _dequant_q8_0(stage) -> torch.Tensor:
        raw_np = stage.data.numpy()  # [E, rows, nblk * 34]
        nblk = stage.cols // 32
        blocks = raw_np.reshape(stage.E, stage.rows, nblk, 34)
        scales = np.ascontiguousarray(blocks[..., :2]).view(np.float16).astype(np.float32)
        qs = blocks[..., 2:].view(np.int8).astype(np.float32)
        return torch.from_numpy((qs * scales).reshape(stage.E, stage.rows, stage.cols))

    w_up_f32 = _dequant_q8_0(up)
    w_dn_f32 = _dequant_q8_0(dn)

    torch.manual_seed(0)
    T, k = 2, 10
    z = torch.randn(T, L, dtype=torch.bfloat16)
    ids = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 3, 5, 7, 9, 10, 11, 12, 13, 15]],
        dtype=torch.int32,
    )
    w = torch.softmax(torch.randn(T, k), dim=-1).float()
    ref = torch.zeros(T, L, dtype=torch.float32)
    z_f32 = z.float()
    for t in range(T):
        for j in range(k):
            e = int(ids[t, j])
            h = z_f32[t] @ w_up_f32[e].t()
            a = m5ex.clamped_relu2(h, 16.0, torch.bfloat16).float()
            y = a @ w_dn_f32[e].t()
            ref[t] += float(w[t, j]) * y

    iq_c, _keep = _get_cpu_iq_tables()
    cd = _LayerMoEDescC()
    for csg, st in ((cd.gu, up), (cd.dn, dn)):
        csg.kind = 0
        csg.E = st.E
        csg.rows = st.rows
        csg.cols = st.cols
        csg.ggml_type = st.type
        csg.row_bytes = st.data.shape[2] * st.data.element_size()
        csg.data = st.data.data_ptr()
        csg.scale = 0
        csg.host_slot = 0
    cd.iq = iq_c
    cd.cpu_mask = 0
    cd.D = L
    cd.F = F
    cd.beta = 16.0
    cd.lb = 0.0

    out = torch.empty(T, L, dtype=torch.float32)
    rc = lib.offload_fused_moe_cpu_sync(
        ctypes.byref(cd), z.data_ptr(), ids.data_ptr(), w.data_ptr(), out.data_ptr(), T, k, -1
    )
    assert rc == 0
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    rel_diff = (out - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
    assert cos > 0.999995, f"cos={cos}, rel_diff={rel_diff}"
    assert rel_diff < 5e-3, f"rel_diff={rel_diff}"


def test_m5_offload_plan_helper():
    plan = M5OffloadPlan(
        active=True,
        mode="cpu",
        block_vram_experts={3: list(range(512)), 4: list(range(200)), 5: []},
        block_host_experts={3: [], 4: list(range(200, 512)), 5: list(range(512))},
        block_pin_host={3: False, 4: True, 5: False},
    )
    assert not plan.is_block_offloaded(3)
    assert plan.is_block_offloaded(4)
    assert plan.is_block_offloaded(5)


def test_adaptive_cache_planner_itq_optimal_two_tier(monkeypatch):
    from vllm_gguf_plugin.adaptive_expert_cache import MIB, plan_adaptive_layer_specs

    monkeypatch.setenv("KAILLM_ADAPTIVE_EXPERT_CACHE", "auto")
    # Layer 3: 511 small V=4 experts (172032 words each) + 1 large V=2 outlier (245760 words)
    # Layer 4: 380 small V=4 experts (172032) + 132 large V=2 experts (335872)
    E = 512
    u3 = [172032] * 511 + [245760]
    d3 = [172032] * 511 + [196608]
    uc3 = [7] * 511 + [37]
    dc3 = [7] * 512

    u4 = [172032] * 380 + [335872] * 132
    d4 = [172032] * 380 + [294912] * 132
    uc4 = [7] * 380 + [38] * 132
    dc4 = [7] * 380 + [38] * 132

    layer_infos = {
        3: {
            "kind": "itq", "E": E, "total_bytes": (sum(u3) + sum(d3)) * 4,
            "up_words": u3, "dn_words": d3, "up_codes": uc3, "dn_codes": dc3,
            "meta_bytes_per_slot": 32,
        },
        4: {
            "kind": "itq", "E": E, "total_bytes": (sum(u4) + sum(d4)) * 4,
            "up_words": u4, "dn_words": d4, "up_codes": uc4, "dn_codes": dc4,
            "meta_bytes_per_slot": 32,
        },
    }
    budget = 260 * MIB  # ~130 MiB/layer
    specs = plan_adaptive_layer_specs(layer_infos, budget)
    assert specs is not None and set(specs.keys()) == {3, 4}

    # Layer 3 should pin the 1 outlier permanently (n_shadow=0 on tier 1) and pack > 80 small slots!
    sp3 = specs[3]
    assert len(sp3.tiers) == 2
    assert sp3.tiers[1].n_active == 1 and sp3.tiers[1].n_shadow == 0
    assert sp3.total_active > 80
    assert sp3.expert_cost[511] > sp3.expert_cost[0]

    # Layer 4 should use 2 tiers and stay strictly within budget
    sp4 = specs[4]
    assert len(sp4.tiers) == 2
    assert sp3.total_bytes + sp4.total_bytes <= budget


def test_adaptive_cache_planner_ggml_uniform_and_guards(monkeypatch):
    from vllm_gguf_plugin.adaptive_expert_cache import MIB, plan_adaptive_layer_specs

    monkeypatch.setenv("KAILLM_ADAPTIVE_EXPERT_CACHE", "auto")
    E = 256
    exp_b = 1 * MIB
    layer_infos = {
        i: {
            "kind": "ggml", "E": E, "total_bytes": E * 2 * exp_b,
            "up_bytes_per_exp": exp_b, "dn_bytes_per_exp": exp_b, "cpu_cost": 1.1,
        }
        for i in range(4)
    }
    # 4 layers * 512 MiB = 2048 MiB total; 400 MiB budget -> ~50 slots/layer
    specs = plan_adaptive_layer_specs(layer_infos, 400 * MIB)
    assert specs is not None and len(specs) == 4
    for sp in specs.values():
        assert len(sp.tiers) == 1
        assert sp.tiers[0].n_active == 49 and sp.tiers[0].n_shadow == 1
        assert sp.total_bytes <= 100 * MIB

    # >= 75% fits in VRAM -> returns None (static full-layer pinning wins)
    assert plan_adaptive_layer_specs(layer_infos, 1600 * MIB) is None

    # Explicit opt-out
    monkeypatch.setenv("KAILLM_ADAPTIVE_EXPERT_CACHE", "0")
    assert plan_adaptive_layer_specs(layer_infos, 400 * MIB) is None


def test_adaptive_cache_planner_skips_hybrid_nvfp4(monkeypatch):
    from vllm_gguf_plugin.adaptive_expert_cache import MIB, plan_adaptive_layer_specs

    monkeypatch.setenv("KAILLM_ADAPTIVE_EXPERT_CACHE", "1")
    layer_infos = {
        0: {
            "kind": "itq", "E": 16, "total_bytes": 64 * MIB,
            "up_words": [1000] * 16, "dn_words": [1000] * 16,
            "up_codes": [0] + [7] * 15, "dn_codes": [7] * 16,
            "meta_bytes_per_slot": 32,
        }
    }
    assert plan_adaptive_layer_specs(layer_infos, 16 * MIB) is None


def test_evict_dead_gguf_pagecache_preserves_offloaded_experts(monkeypatch):
    import os
    from vllm_gguf_plugin.mistral5.offload import M5OffloadPlan, evict_dead_gguf_pagecache

    if not hasattr(os, "posix_fadvise"):
        pytest.skip("posix_fadvise unavailable on this OS")

    calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(os, "open", lambda path, flags: 99)
    monkeypatch.setattr(os, "close", lambda fd: None)
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, length, adv: calls.append((off, length, adv)))

    t_lin = SimpleNamespace(name="blk.0.attn_q.weight", n_bytes=8 * 1024 * 1024, data_offset=0)
    t_off_exp = SimpleNamespace(name="blk.3.ffn_up_exps.weight", n_bytes=64 * 1024 * 1024, data_offset=10 * 1024 * 1024)
    t_gpu_exp = SimpleNamespace(name="blk.4.ffn_up_exps.weight", n_bytes=64 * 1024 * 1024, data_offset=80 * 1024 * 1024)
    t_tiny = SimpleNamespace(name="blk.0.attn_norm.weight", n_bytes=4096, data_offset=150 * 1024 * 1024)
    reader = SimpleNamespace(
        data=SimpleNamespace(filename="/tmp/fake.gguf"),
        data_offset=4096,
        tensors=[t_lin, t_off_exp, t_gpu_exp, t_tiny],
    )
    view = SimpleNamespace(reader=reader, manifest={})
    plan = M5OffloadPlan(
        active=True,
        mode="cpu",
        block_bytes={3: 128 * 1024 * 1024, 4: 128 * 1024 * 1024},
        block_vram_experts={3: [], 4: list(range(512))},
        block_host_experts={3: list(range(512)), 4: []},
        block_pin_host={3: False, 4: False},
    )
    evicted = evict_dead_gguf_pagecache(view, plan)
    # Must evict t_lin (8 MiB) and t_gpu_exp (64 MiB), skip t_tiny (<1 MiB) and NEVER evict t_off_exp!
    assert evicted == (8 + 64) * 1024 * 1024
    assert [(off, ln) for off, ln, _ in calls] == [
        (4096, 8 * 1024 * 1024),
        (4096 + 80 * 1024 * 1024, 64 * 1024 * 1024),
    ]


def test_breakable_piecewise_cudagraph_patch_preserves_piecewise(monkeypatch):
    import types as _types
    from vllm_gguf_plugin.mistral5 import runtime_patches as rp

    class _FakeCGMode:
        NONE = "NONE"
        PIECEWISE = "PIECEWISE"
        FULL = "FULL"
        FULL_AND_PIECEWISE = "FULL_AND_PIECEWISE"

        def __init__(self, val):
            self.val = val

        def decode_mode(self):
            return _FakeCGMode.FULL if self.val == "FULL_AND_PIECEWISE" else self.val

        def mixed_mode(self):
            return _FakeCGMode.PIECEWISE if self.val == "FULL_AND_PIECEWISE" else self.val

    class _FakeAttnCG:
        NEVER = "NEVER"
        ALWAYS = "ALWAYS"

    class _FakeCompCfg:
        def __init__(self):
            self.cudagraph_mode = _FakeCGMode("FULL_AND_PIECEWISE")
            self.use_breakable_cudagraph = True

        def resolve_cudagraph_mode_and_sizes(self, min_cg_support, min_cg_attn_backend, *args, **kwargs):
            # If caller didn't downgrade to PIECEWISE first, mimic Mistral fork's bug (drops to NONE).
            if self.cudagraph_mode != _FakeCGMode.PIECEWISE:
                self.cudagraph_mode = _FakeCGMode.NONE
            return "called"

    fake_comp_mod = _types.ModuleType("vllm.config.compilation")
    fake_comp_mod.CompilationConfig = _FakeCompCfg
    fake_comp_mod.CUDAGraphMode = _FakeCGMode
    fake_attn_mod = _types.ModuleType("vllm.v1.attention.backend")
    fake_attn_mod.AttentionCGSupport = _FakeAttnCG
    fake_idx_mod = _types.ModuleType("vllm.models.mistral.mistral_large5.nvidia.indexer")
    fake_pkg = _types.ModuleType("vllm.models.mistral.mistral_large5.nvidia")
    fake_pkg.indexer = fake_idx_mod
    monkeypatch.setitem(sys.modules, "vllm.models.mistral.mistral_large5.nvidia", fake_pkg)
    monkeypatch.setitem(sys.modules, "vllm.models.mistral.mistral_large5.nvidia.indexer", fake_idx_mod)
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", fake_comp_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend", fake_attn_mod)
    monkeypatch.setattr(rp, "_device_capability", lambda: (8, 6))
    monkeypatch.setattr(rp, "is_ampere_or_pre_fp8", lambda: True)

    rp._patch_ampere_dsa_indexer()
    cfg = _FakeCompCfg()
    cfg.resolve_cudagraph_mode_and_sizes(_FakeAttnCG.NEVER, None)
    assert cfg.cudagraph_mode == _FakeCGMode.PIECEWISE


def test_adaptive_cache_lfu_admission_blocks_one_hit_wonders():
    """Verify Strata TinyLFU admission blocks 1-hit wonders after warmup while promoting repeated misses."""
    from collections import OrderedDict
    from vllm_gguf_plugin.adaptive_expert_cache import (
        AdaptiveExpertCacheLayer,
        AdaptiveLayerSpec,
        AdaptiveTierSpec,
    )

    spec = AdaptiveLayerSpec(
        layer_id=0,
        kind="ggml",
        E=32,
        tiers=[AdaptiveTierSpec(tier_id=0, n_active=4, n_shadow=1, up_bytes_per_slot=64, dn_bytes_per_slot=64)],
        expert_tier=[0] * 32,
        expert_cost=[1.0] * 32,
    )
    lay = object.__new__(AdaptiveExpertCacheLayer)
    lay.spec = spec
    lay.kind = "ggml"
    lay.E = 32
    lay.RING_CAP = 64
    lay.LUT_RING = 4
    lay.route_ring_np = np.zeros(64, dtype=np.int32)
    lay.route_ring_head_np = np.zeros(1, dtype=np.int32)
    lay._ring_tail = 0
    lay._resident = [OrderedDict([(0, 0), (1, 1), (2, 2), (3, 3)])]
    lay._shadow_slots = [[4]]
    lay._exp_to_tier_slot = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (0, 3)}
    lay._pending = []
    lay._in_flight_experts = set()
    lay._meta_fmt_pin = torch.zeros((4, 8, 2), dtype=torch.int32)
    lay._meta_ws_pin = torch.zeros((4, 8, 2), dtype=torch.float32)
    lay._meta_cursor = 0
    lay._freq = np.zeros(32, dtype=np.float32)
    lay._freq[:4] = 5.0  # Warm resident experts
    lay._drain_steps = 20  # Past cold-start grace period
    lay._admit_mode = "lfu"
    lay.stat_hits = 0
    lay.stat_misses = 0
    lay.host_up = SimpleNamespace(rows=2, _cpu_data=torch.zeros((32, 2, 32), dtype=torch.uint8), _cpu_scale=None)
    lay.host_down = SimpleNamespace(rows=2, _cpu_data=torch.zeros((32, 2, 32), dtype=torch.uint8), _cpu_scale=None)
    lay.vram_up = SimpleNamespace(data=torch.zeros((5, 2, 32), dtype=torch.uint8), scale=None)
    lay.vram_dn = SimpleNamespace(data=torch.zeros((5, 2, 32), dtype=torch.uint8), scale=None)

    pin = torch.zeros(4096, dtype=torch.uint8)
    ops: list[tuple[int, int, int, int]] = []

    # 1. Single 1-hit wonder miss (expert 10 seen once) -> must NOT evict warm experts!
    lay.route_ring_np[0] = 10
    lay.route_ring_head_np[0] = 1
    assert lay.drain_and_collect_copy_ops(pin, 1, ops) == 0
    assert len(ops) == 0

    # 2. Hot missed expert 12 seen 6 times (beats warm victim score 5.0 * 0.85 = 4.25) -> MUST promote!
    for i in range(6):
        lay.route_ring_np[1 + i] = 12
    lay.route_ring_head_np[0] = 7
    assert lay.drain_and_collect_copy_ops(pin, 1, ops) == 1
    assert len(ops) == 2  # up + down copy ops
    assert lay._pending[0][1] == 12  # e_new == 12


def test_routed_moe_overlap_patch_enables_m5_gguf(monkeypatch):
    import types as _types
    from vllm_gguf_plugin.mistral5 import runtime_patches as rp

    class _FakePolicy:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _FakeOverlap:
        def __init__(self, qm):
            self.runner = SimpleNamespace(_quant_method=qm)
            self.checked_experts = False

        def _check_experts(self):
            raise AssertionError("orig _check_experts should not fail for M5GGUFOverlapTag")

    fake_rmo = _types.ModuleType("vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap")
    fake_rmo._policy_for = lambda cls, cfg: None
    fake_rmo._OverlapPolicy = _FakePolicy
    fake_rmo.RoutedMoEOverlap = _FakeOverlap
    fake_pkg = _types.ModuleType("vllm.models.mistral.mistral_large5.nvidia")
    fake_pkg.routed_moe_overlap = fake_rmo
    monkeypatch.setitem(sys.modules, "vllm.models.mistral.mistral_large5.nvidia", fake_pkg)
    monkeypatch.setitem(sys.modules, "vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap", fake_rmo)

    rp._patch_routed_moe_overlap()
    moe_tp1 = SimpleNamespace(tp_size=1)
    moe_tp2 = SimpleNamespace(tp_size=2)
    pol = fake_rmo._policy_for(rp.M5GGUFOverlapTag, moe_tp1)
    assert pol is not None and pol.side_all_reduce_max_tokens == 0
    assert fake_rmo._policy_for(rp.M5GGUFOverlapTag, moe_tp2) is None

    monkeypatch.setenv("KAILLM_M5_ROUTED_OVERLAP", "0")
    assert fake_rmo._policy_for(rp.M5GGUFOverlapTag, moe_tp1) is None

    ov = _FakeOverlap(SimpleNamespace(experts_cls=rp.M5GGUFOverlapTag))
    ov._check_experts()
    assert ov.checked_experts is True
    assert rp.M5GGUFOverlapTag.is_monolithic() is False


def test_mistral5_launcher_tight_vram_disables_extensible_kv(monkeypatch, tmp_path):
    from kaillm import mistral5_launcher as ml

    fake_gguf = tmp_path / "nemochonk.gguf"
    fake_gguf.write_bytes(b"GGUF")
    args = SimpleNamespace(
        dry_run=True, tensor_parallel_size=1, served_model_name=None,
        host="127.0.0.1", port=8000, max_model_len=32768, max_num_seqs=8,
    )
    # 10 GB RTX 3080 -> auto appends --no-enable-extensible-kv-cache
    monkeypatch.setattr(ml.subprocess, "check_output", lambda *a, **k: "10240\n")
    monkeypatch.setattr(ml, "ensure_mistral5_serve_dir", lambda *a, **k: tmp_path / "serve")
    out_cmds = []
    orig_dumps = ml.json.dumps

    def _cap(obj, **kw):
        out_cmds.append(obj["command"])
        return orig_dumps(obj, **kw)

    monkeypatch.setattr(ml.json, "dumps", _cap)
    ml.prepare_mistral5_serve(args, [], model=str(fake_gguf), device="0", payload_root=tmp_path)
    assert "--no-enable-extensible-kv-cache" in out_cmds[-1]

    # Explicit user flag -> never duplicated or overridden
    ml.prepare_mistral5_serve(
        args, ["--enable-extensible-kv-cache"], model=str(fake_gguf), device="0", payload_root=tmp_path
    )
    assert "--no-enable-extensible-kv-cache" not in out_cmds[-1]
    assert "--enable-extensible-kv-cache" in out_cmds[-1]

    # 24 GB RTX 3090 -> untouched
    monkeypatch.setattr(ml.subprocess, "check_output", lambda *a, **k: "24576\n")
    ml.prepare_mistral5_serve(args, [], model=str(fake_gguf), device="0", payload_root=tmp_path)
    assert "--no-enable-extensible-kv-cache" not in out_cmds[-1]
