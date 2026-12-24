# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit and numerical-parity tests for Mistral 5 TP > 1 (Blackwell + Ampere) and Ampere DSA indexer fallback.

Strictly CPU-only (CUDA_VISIBLE_DEVICES=""): exercises linear TP=1/2/4/8 sharding (ColumnParallel, MergedColumnParallel
for mistral5 + nemochonk row_index, QKVParallel with replicated KV heads, RowParallel block-aligned and unaligned
dequant-slice fallback, VocabParallelEmbedding, ParallelLMHead incl. padded vocab), routed MoE TP/EP sharding for both
GGML/nemochonk and Chimachima itq-moe v1 & v2 hybrid NVFP4, and the Ampere (sm_80/sm_86) BF16/FP32 DSA indexer fallback.
"""

from __future__ import annotations

import importlib
import math
import sys
import types
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

import gguf  # noqa: E402
from gguf import GGMLQuantizationType, quants  # noqa: E402

from vllm_gguf_plugin import yaqa_gguf as yg  # noqa: E402
from vllm_gguf_plugin.inkling import ggml_types as G  # noqa: E402
from vllm_gguf_plugin.mistral5 import ampere_indexer as amp  # noqa: E402
from vllm_gguf_plugin.mistral5 import experts as ex  # noqa: E402
from vllm_gguf_plugin.mistral5 import gguf_weights as gw  # noqa: E402
from vllm_gguf_plugin.mistral5 import linear as m5_lin  # noqa: E402
from vllm_gguf_plugin.mistral5 import nemochonk_view as nv  # noqa: E402

Capability = namedtuple("Capability", "major minor")


# ---------------------------------------------------------------------------
# Helpers: synthetic quantized GGML / NVFP4 / MXFP4 / F8_E4M3 / ITQ-MoE data
# ---------------------------------------------------------------------------
def _make_mxfp4_bytes(rows: int, cols: int, seed: int) -> np.ndarray:
    """Valid MXFP4 (type 39: block 32, 17 bytes) random blocks."""
    assert cols % 32 == 0
    rng = np.random.default_rng(seed)
    nb = rows * (cols // 32)
    raw = np.empty((nb, 17), dtype=np.uint8)
    raw[:, 0] = rng.integers(122, 130, size=nb, dtype=np.uint8)  # E8M0 exponent
    raw[:, 1:] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
    return raw.reshape(rows, (cols // 32) * 17)


def _make_nvfp4_bytes(rows: int, cols: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Valid NVFP4 (type 40: block 64, 36 bytes) random blocks + FP32 row scales."""
    assert cols % 64 == 0
    rng = np.random.default_rng(seed)
    nb = rows * (cols // 64)
    raw = np.empty((nb, 36), dtype=np.uint8)
    # Valid non-zero UE4M3 scales (avoid 0x00 and 0x7F)
    raw[:, :4] = rng.integers(0x18, 0x58, size=(nb, 4), dtype=np.uint8)
    raw[:, 4:] = rng.integers(0, 256, size=(nb, 32), dtype=np.uint8)
    scale = rng.uniform(0.25, 1.75, size=(rows,)).astype(np.float32)
    return raw.reshape(rows, (cols // 64) * 36), scale


def _make_f8_e4m3_bytes(rows: int, cols: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Valid F8_E4M3 (type 43: block 1, 1 byte) + FP32 row scales."""
    gen = torch.Generator().manual_seed(seed)
    vals = (torch.randn((rows, cols), generator=gen) * 0.5).to(torch.float8_e4m3fn)
    raw = vals.view(torch.uint8).numpy().copy()
    rng = np.random.default_rng(seed + 1)
    scale = rng.uniform(0.3, 1.5, size=(rows,)).astype(np.float32)
    return raw, scale


def _make_q4_k_bytes(rows: int, cols: int, seed: int) -> np.ndarray:
    """Valid Q4_K (type 12: block 256, 144 bytes: f16 d, f16 dmin, 12B scales, 128B qs)."""
    assert cols % 256 == 0
    rng = np.random.default_rng(seed)
    nb = rows * (cols // 256)
    raw = np.empty((nb, 144), dtype=np.uint8)
    d = rng.uniform(0.0005, 0.002, size=(nb, 1)).astype(np.float16).view(np.uint8)
    dmin = rng.uniform(0.0005, 0.002, size=(nb, 1)).astype(np.float16).view(np.uint8)
    raw[:, 0:2] = d
    raw[:, 2:4] = dmin
    raw[:, 4:16] = rng.integers(0, 64, size=(nb, 12), dtype=np.uint8)
    raw[:, 16:144] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.reshape(rows, (cols // 256) * 144)


def _make_q6_k_bytes(rows: int, cols: int, seed: int) -> np.ndarray:
    """Valid Q6_K (type 14: block 256, 210 bytes: 128B ql, 64B qh, 16B int8 scales, f16 d)."""
    assert cols % 256 == 0
    rng = np.random.default_rng(seed)
    nb = rows * (cols // 256)
    raw = np.empty((nb, 210), dtype=np.uint8)
    raw[:, 0:192] = rng.integers(0, 256, size=(nb, 192), dtype=np.uint8)
    raw[:, 192:208] = rng.integers(-16, 16, size=(nb, 16), dtype=np.int8).view(np.uint8)
    raw[:, 208:210] = rng.uniform(0.0005, 0.002, size=(nb, 1)).astype(np.float16).view(np.uint8)
    return raw.reshape(rows, (cols // 256) * 210)


def _make_gguf_matrix(qtype: int, rows: int, cols: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Build valid GGUF-encoded [rows, row_bytes_or_cols] numpy array + optional FP32 row scale."""
    rng = np.random.default_rng(seed)
    if qtype == m5_lin.F32:
        return rng.normal(0.0, 0.25, size=(rows, cols)).astype(np.float32), None
    if qtype == m5_lin.F16:
        return rng.normal(0.0, 0.25, size=(rows, cols)).astype(np.float16), None
    if qtype == m5_lin.BF16:
        gen = torch.Generator().manual_seed(seed)
        t = (torch.randn((rows, cols), generator=gen) * 0.25).to(torch.bfloat16)
        return t.view(torch.uint16).numpy().copy(), None
    if qtype == int(GGMLQuantizationType.Q4_K):
        return _make_q4_k_bytes(rows, cols, seed), None
    if qtype == int(GGMLQuantizationType.Q6_K):
        return _make_q6_k_bytes(rows, cols, seed), None
    if qtype == G.MXFP4:
        return _make_mxfp4_bytes(rows, cols, seed), None
    if qtype == G.NVFP4:
        return _make_nvfp4_bytes(rows, cols, seed)
    if qtype == G.F8_E4M3:
        return _make_f8_e4m3_bytes(rows, cols, seed)
    f32 = rng.normal(0.0, 0.25, size=(rows, cols)).astype(np.float32)
    q = quants.quantize(f32, GGMLQuantizationType(qtype))
    return np.ascontiguousarray(q.view(np.uint8).reshape(rows, -1)), None


class _FakeView:
    """Minimal GGUFRelease-like view serving real quantized matrices (optionally with nemochonk row_index)."""

    ARCH = gw.ARCH

    def __init__(self, matrices: dict[str, tuple[np.ndarray, int, int, np.ndarray | None, np.ndarray | None]]):
        # gname -> (raw, qtype, cols, scale, row_index)
        self._mats = matrices
        self.tensors = {}
        self.manifest = {}
        self.reader = SimpleNamespace(tensors=[], fields={})
        for gname, (raw, qtype, cols, _scale, _ridx) in matrices.items():
            rows = raw.shape[0]
            self.tensors[gname] = SimpleNamespace(
                name=gname,
                shape=np.array([cols, rows]),
                tensor_type=qtype,
                data=raw,
            )

    def matrix_rows(self, gname: str, g0: int, g1: int):
        raw, qtype, cols, scale, ridx = self._mats[gname]
        sel = slice(g0, g1) if ridx is None else ridx[g0:g1]
        sc = None if scale is None else np.ascontiguousarray(scale[sel])
        return np.ascontiguousarray(raw[sel]), qtype, cols, sc

    def gguf_type(self, gname: str) -> str:
        q = self._mats[gname][1]
        return GGMLQuantizationType(q).name if q in set(t.value for t in GGMLQuantizationType) else str(q)


def _make_itq_moe_fixture(
    E: int,
    m: int,
    n: int,
    formats: list[tuple[int, int]],
    nv_experts: list[int] | None = None,
    *,
    with_pis_2d: bool = True,
    with_pos: bool = True,
    with_pass_scale: bool = False,
    seed: int = 123,
):
    """Build a valid in-memory (reader, descriptor, components) for itq-moe v1 or v2 hybrid NVFP4."""
    rng = np.random.default_rng(seed)
    nv_experts = list(nv_experts or [])
    version = 2 if nv_experts or any(V == 0 for V, _ in formats) else 1
    assert len(formats) == E
    desc: dict = {
        "codec": "itq-moe",
        "version": version,
        "shape": [E, m, n],
        "L": 16,
        "V": [V for V, _ in formats],
        "bps": [bps for _, bps in formats],
        "hash": "mul",
        "layout": "tile16-rowmajor-steps-lsb",
        "rotation_in": f"block{min(n, 256)}",
        "rotation_out": f"block{min(m, 256)}",
        "components": {},
    }
    if version == 2:
        desc["nvfp4_experts"] = nv_experts

    total_stream = yg.itq_moe_offsets(desc)[-1]
    stream = rng.integers(-128, 128, size=(total_stream,), dtype=np.int8)
    su = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n,))
    sv = rng.choice(np.array([-1, 1], dtype=np.int8), size=(m,))
    wscale = rng.uniform(0.05, 0.3, size=(E,)).astype(np.float32)

    tensors = []

    def add(field: str, arr: np.ndarray, qtype: int):
        tname = f"yaqa.{seed}.{field}"
        desc["components"][field] = tname
        tensors.append(
            SimpleNamespace(
                name=tname,
                tensor_type=qtype,
                shape=np.array(list(reversed(arr.shape)), dtype=np.int64),
                data=arr,
            )
        )

    add("stream", stream, 24)
    add("su", su, 24)
    add("sv", sv, 24)
    add("wscale", wscale, 0)
    for V in sorted({v for v, _ in formats if v}):
        tbl = rng.integers(-40, 41, size=(1 << yg.ITQ_TABLE_BITS[V], V), dtype=np.int8)
        add(f"table_v{V}", tbl, 24)
    if nv_experts:
        nv_bytes, _ = _make_nvfp4_bytes(len(nv_experts) * m, n, seed + 77)
        add("nvfp4", nv_bytes.view(np.int8).reshape(-1), 24)
    if with_pos:
        add("post_output_scale", rng.uniform(0.5, 1.5, size=(E, m)).astype(np.float32), 0)
    if with_pis_2d:
        add("post_input_scale", rng.uniform(0.5, 1.5, size=(E, n)).astype(np.float32), 0)
    if with_pass_scale:
        add("pass_output_scale", rng.uniform(0.7, 1.3, size=(2, E, m)).astype(np.float32), 0)

    reader = SimpleNamespace(tensors=tensors, fields={})
    return reader, desc


# ---------------------------------------------------------------------------
# 1. Linear TP > 1 & VocabParallelEmbedding / ParallelLMHead tests
# ---------------------------------------------------------------------------
class TestLinearTPParity:
    @pytest.mark.parametrize(
        "qtype",
        [m5_lin.F32, m5_lin.BF16, int(GGMLQuantizationType.Q8_0), int(GGMLQuantizationType.Q4_K), G.MXFP4, G.NVFP4, G.F8_E4M3],
    )
    @pytest.mark.parametrize("tp_size", [2, 4])
    def test_column_parallel_tp_parity(self, monkeypatch, qtype, tp_size):
        from vllm.model_executor.layers.linear import ColumnParallelLinear
        from vllm_gguf_plugin.mistral5 import serve

        rows, cols = 128, 256
        raw, scale = _make_gguf_matrix(qtype, rows, cols, seed=100 + qtype + tp_size)
        view = _FakeView({"w.weight": (raw, qtype, cols, scale, None)})
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        serve.STATS.clear()

        def build_rank(tp_s: int, tp_r: int):
            mod = nn.Module.__new__(ColumnParallelLinear)
            nn.Module.__init__(mod)
            mod.tp_size, mod.tp_rank = tp_s, tp_r
            meth = serve.M5LinearMethod("col", fp32=False, bf16=False)
            meth.create_weights(mod, cols, [rows // tp_s], cols, rows, torch.bfloat16)
            off, ln, g0, g1 = serve._plan_linear_shard(mod, None, 0, rows)
            mod.m5_src.append((off, off + ln, "w.weight", g0, g1))
            meth.process_weights_after_loading(mod)
            return mod, meth

        gen = torch.Generator().manual_seed(7)
        x = torch.randn((5, cols), generator=gen, dtype=torch.float32)

        mod1, m1 = build_rank(1, 0)
        y1 = m1.apply(mod1, x)
        ref_nbytes = mod1.m5_d0.numel() * mod1.m5_d0.element_size()

        outs = []
        for r in range(tp_size):
            mr, mm = build_rank(tp_size, r)
            assert mr.m5_d0.numel() * mr.m5_d0.element_size() == ref_nbytes // tp_size
            outs.append(mm.apply(mr, x))
        y_tp = torch.cat(outs, dim=-1)
        assert torch.allclose(y_tp, y1, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("layout", ["mistral5", "nemochonk"])
    @pytest.mark.parametrize("tp_size", [2, 4])
    def test_merged_column_parallel_gdp_and_adopted_linears(self, monkeypatch, layout, tp_size):
        """MergedColumnParallelLinear for GDP wqkv_gate (4 shards), adopted w_decay_beta (2 shards),
        and adopted disable_tp=True wk_weights_proj — for both mistral5 split and nemochonk head_major row_index."""
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear
        from vllm_gguf_plugin.mistral5 import serve

        H, K, V, hh = 8, 32, 16, 3  # scaled-down GDP geometry (exact same structure as Nano 24, 128, 64, 3)
        cols = 64
        qd, kd, vd, gd = H * K, H * hh * K, H * hh * V, H * V
        q_raw, _ = _make_gguf_matrix(int(GGMLQuantizationType.Q8_0), qd, cols, seed=11)
        k_raw, _ = _make_gguf_matrix(int(GGMLQuantizationType.Q8_0), kd, cols, seed=12)
        v_raw, _ = _make_gguf_matrix(G.MXFP4, vd, cols, seed=13)
        g_raw, _ = _make_gguf_matrix(m5_lin.BF16, gd, cols, seed=14)
        alpha_raw, _ = _make_gguf_matrix(m5_lin.F32, H, cols, seed=15)
        beta_raw, _ = _make_gguf_matrix(int(GGMLQuantizationType.Q8_0), H * hh, cols, seed=16)
        idx_k_raw, _ = _make_gguf_matrix(m5_lin.BF16, 32, cols, seed=17)
        idx_w_raw, _ = _make_gguf_matrix(m5_lin.F32, 4, cols, seed=18)

        if layout == "nemochonk":
            # Nemochonk stores k, v, beta in update-major order and exposes head_major row_index
            mats = {
                "attn_q": (q_raw, int(GGMLQuantizationType.Q8_0), cols, None, None),
                "attn_k": (k_raw, int(GGMLQuantizationType.Q8_0), cols, None, nv.head_major(kd, H, hh)),
                "attn_v": (v_raw, G.MXFP4, cols, None, nv.head_major(vd, H, hh)),
                "attn_gate": (g_raw, m5_lin.BF16, cols, None, None),
                "ssm_alpha": (alpha_raw, m5_lin.F32, cols, None, None),
                "ssm_beta": (beta_raw, int(GGMLQuantizationType.Q8_0), cols, None, nv.head_major(H * hh, H, hh)),
                "idx_k": (idx_k_raw, m5_lin.BF16, cols, None, None),
                "idx_w": (idx_w_raw, m5_lin.F32, cols, None, None),
            }
            wqkv_sources = [("attn_q", 0, qd), ("attn_k", 0, kd), ("attn_v", 0, vd), ("attn_gate", 0, gd)]
            db_sources = [("ssm_alpha", 0, H), ("ssm_beta", 0, H * hh)]
        else:
            # Mistral5 packs attn_qkv_gate into one Q8_0 tensor and ssm_beta_alpha into one Q8_0 tensor
            packed_qkvg, _ = _make_gguf_matrix(int(GGMLQuantizationType.Q8_0), qd + kd + vd + gd, cols, seed=19)
            packed_db, _ = _make_gguf_matrix(int(GGMLQuantizationType.Q8_0), H + H * hh, cols, seed=20)
            mats = {
                "attn_qkv_gate": (packed_qkvg, int(GGMLQuantizationType.Q8_0), cols, None, None),
                "ssm_beta_alpha": (packed_db, int(GGMLQuantizationType.Q8_0), cols, None, None),
                "idx_k": (idx_k_raw, m5_lin.BF16, cols, None, None),
                "idx_w": (idx_w_raw, m5_lin.F32, cols, None, None),
            }
            wqkv_sources = [
                ("attn_qkv_gate", 0, qd),
                ("attn_qkv_gate", qd, kd),
                ("attn_qkv_gate", qd + kd, vd),
                ("attn_qkv_gate", qd + kd + vd, gd),
            ]
            db_sources = [("ssm_beta_alpha", 0, H), ("ssm_beta_alpha", H, H * hh)]

        view = _FakeView(mats)
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        serve.STATS.clear()

        def build_merged(output_sizes, sources, tp_s, tp_r, *, adopt=False):
            mod = nn.Module.__new__(MergedColumnParallelLinear)
            nn.Module.__init__(mod)
            mod.tp_size, mod.tp_rank = tp_s, tp_r
            mod.output_sizes = list(output_sizes)
            mod.input_size = cols
            part_sizes = [s // tp_s for s in output_sizes]
            if adopt:
                mod.weight = nn.Parameter(torch.empty(sum(part_sizes), cols, dtype=torch.bfloat16), requires_grad=False)
                meth = serve.M5LinearMethod.adopt(mod, "adopted", bf16=False)
            else:
                meth = serve.M5LinearMethod("merged", fp32=False, bf16=False)
                meth.create_weights(mod, cols, part_sizes, cols, sum(output_sizes), torch.bfloat16)
            for shard_id, (gname, g_off, n_rows) in enumerate(sources):
                off, ln, g0, g1 = serve._plan_linear_shard(mod, shard_id, g_off, n_rows)
                mod.m5_src.append((off, off + ln, gname, g0, g1))
            meth.process_weights_after_loading(mod)
            return mod, meth

        x = torch.randn((4, cols), generator=torch.Generator().manual_seed(99), dtype=torch.float32)

        # 1) GDP wqkv_gate
        m1, meth1 = build_merged([qd, kd, vd, gd], wqkv_sources, 1, 0)
        q1, k1, v1, g1 = meth1.apply(m1, x).split([qd, kd, vd, gd], dim=-1)
        qs, ks, vs, gs = [], [], [], []
        for r in range(tp_size):
            mr, methr = build_merged([qd, kd, vd, gd], wqkv_sources, tp_size, r)
            qr, kr, vr, gr = methr.apply(mr, x).split([qd // tp_size, kd // tp_size, vd // tp_size, gd // tp_size], dim=-1)
            qs.append(qr)
            ks.append(kr)
            vs.append(vr)
            gs.append(gr)
        for full, parts in ((q1, qs), (k1, ks), (v1, vs), (g1, gs)):
            assert torch.allclose(torch.cat(parts, dim=-1), full, atol=1e-5, rtol=1e-5)

        # 2) Adopted w_decay_beta
        d1, md1 = build_merged([H, H * hh], db_sources, 1, 0, adopt=True)
        dec1, bet1 = md1.apply(d1, x).split([H, H * hh], dim=-1)
        decs, bets = [], []
        for r in range(tp_size):
            dr, mdr = build_merged([H, H * hh], db_sources, tp_size, r, adopt=True)
            decr, betr = mdr.apply(dr, x).split([H // tp_size, (H * hh) // tp_size], dim=-1)
            decs.append(decr)
            bets.append(betr)
        assert torch.allclose(torch.cat(decs, dim=-1), dec1, atol=1e-5, rtol=1e-5)
        assert torch.allclose(torch.cat(bets, dim=-1), bet1, atol=1e-5, rtol=1e-5)

        # 3) Adopted disable_tp=True wk_weights_proj (tp_size=1, tp_rank=0 on every rank)
        w1, mw1 = build_merged([32, 4], [("idx_k", 0, 32), ("idx_w", 0, 4)], 1, 0, adopt=True)
        y_idx = mw1.apply(w1, x)
        assert y_idx.shape == (4, 36)

    @pytest.mark.parametrize("total_kv_heads,tp_size", [(1, 2), (1, 4), (2, 2), (2, 4)])
    def test_qkv_parallel_mqa_and_gqa_tp_parity(self, monkeypatch, total_kv_heads, tp_size):
        """QKVParallelLinear: Mistral 5 MQA (total_num_kv_heads=1 -> K/V replicated on all ranks) and GQA."""
        from vllm.model_executor.layers.linear import QKVParallelLinear
        from vllm_gguf_plugin.mistral5 import serve

        total_q_heads, head_dim, cols = 16, 32, 64
        q_rows = total_q_heads * head_dim
        kv_rows = total_kv_heads * head_dim
        q_raw, _ = _make_gguf_matrix(int(GGMLQuantizationType.Q8_0), q_rows, cols, seed=31)
        k_raw, _ = _make_gguf_matrix(m5_lin.BF16, kv_rows, cols, seed=32)
        v_raw, _ = _make_gguf_matrix(G.MXFP4, kv_rows, cols, seed=33)
        view = _FakeView({
            "q": (q_raw, int(GGMLQuantizationType.Q8_0), cols, None, None),
            "k": (k_raw, m5_lin.BF16, cols, None, None),
            "v": (v_raw, G.MXFP4, cols, None, None),
        })
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        serve.STATS.clear()

        def build_qkv(tp_s: int, tp_r: int):
            mod = nn.Module.__new__(QKVParallelLinear)
            nn.Module.__init__(mod)
            mod.tp_size, mod.tp_rank = tp_s, tp_r
            mod.head_size = mod.v_head_size = head_dim
            mod.total_num_heads = total_q_heads
            mod.total_num_kv_heads = total_kv_heads
            mod.num_heads = total_q_heads // tp_s
            if tp_s >= total_kv_heads:
                mod.num_kv_heads = 1
                mod.num_kv_head_replicas = tp_s // total_kv_heads
            else:
                mod.num_kv_heads = total_kv_heads // tp_s
                mod.num_kv_head_replicas = 1
            part_sizes = [mod.num_heads * head_dim, mod.num_kv_heads * head_dim, mod.num_kv_heads * head_dim]
            meth = serve.M5LinearMethod("qkv", fp32=False, bf16=False)
            meth.create_weights(mod, cols, part_sizes, cols, sum(part_sizes) * tp_s, torch.bfloat16)
            for shard_name, gname, n_rows in (("q", "q", q_rows), ("k", "k", kv_rows), ("v", "v", kv_rows)):
                off, ln, g0, g1 = serve._plan_linear_shard(mod, shard_name, 0, n_rows)
                mod.m5_src.append((off, off + ln, gname, g0, g1))
            meth.process_weights_after_loading(mod)
            return mod, meth, part_sizes

        x = torch.randn((3, cols), generator=torch.Generator().manual_seed(55), dtype=torch.float32)
        m1, meth1, ps1 = build_qkv(1, 0)
        q1, k1, v1 = meth1.apply(m1, x).split(ps1, dim=-1)

        qs = []
        for r in range(tp_size):
            mr, methr, psr = build_qkv(tp_size, r)
            qr, kr, vr = methr.apply(mr, x).split(psr, dim=-1)
            qs.append(qr)
            kv_rank = r // mr.num_kv_head_replicas
            kv_sz = mr.num_kv_heads * head_dim
            assert torch.allclose(kr, k1[:, kv_rank * kv_sz : (kv_rank + 1) * kv_sz], atol=1e-5, rtol=1e-5)
            assert torch.allclose(vr, v1[:, kv_rank * kv_sz : (kv_rank + 1) * kv_sz], atol=1e-5, rtol=1e-5)
        assert torch.allclose(torch.cat(qs, dim=-1), q1, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize(
        "qtype,cols,tp_size",
        [
            (m5_lin.F32, 512, 2),
            (m5_lin.F32, 512, 4),
            (m5_lin.BF16, 512, 4),
            (int(GGMLQuantizationType.Q8_0), 512, 2),
            (int(GGMLQuantizationType.Q8_0), 512, 4),
            (int(GGMLQuantizationType.Q4_K), 512, 2),
            (int(GGMLQuantizationType.Q6_K), 1024, 4),
            (G.MXFP4, 512, 4),
            (G.NVFP4, 512, 2),
            (G.NVFP4, 512, 4),
            (G.F8_E4M3, 512, 4),
        ],
    )
    def test_row_parallel_block_aligned_exact_parity(self, monkeypatch, qtype, cols, tp_size):
        """Block-aligned RowParallelLinear slices quantized blocks byte-exact with zero re-quantization or fallback."""
        from vllm.model_executor.layers.linear import RowParallelLinear
        from vllm_gguf_plugin.mistral5 import serve

        rows = 48
        raw, scale = _make_gguf_matrix(qtype, rows, cols, seed=200 + qtype + tp_size)
        view = _FakeView({"o_proj.weight": (raw, qtype, cols, scale, None)})
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        serve.STATS.clear()

        def build_row(tp_s: int, tp_r: int):
            mod = nn.Module.__new__(RowParallelLinear)
            nn.Module.__init__(mod)
            mod.tp_size, mod.tp_rank = tp_s, tp_r
            meth = serve.M5LinearMethod("row", fp32=False, bf16=False)
            meth.create_weights(mod, cols // tp_s, [rows], cols, rows, torch.bfloat16)
            off, ln, g0, g1 = serve._plan_linear_shard(mod, None, 0, rows)
            mod.m5_src.append((off, off + ln, "o_proj.weight", g0, g1))
            meth.process_weights_after_loading(mod)
            return mod, meth

        x = torch.randn((6, cols), generator=torch.Generator().manual_seed(77), dtype=torch.float32)
        m1, meth1 = build_row(1, 0)
        y1 = meth1.apply(m1, x)
        ref_data_bytes = m1.m5_d0.numel() * m1.m5_d0.element_size()

        y_sum = torch.zeros_like(y1)
        part = cols // tp_size
        for r in range(tp_size):
            mr, methr = build_row(tp_size, r)
            assert mr.m5_meta[0][0] == qtype  # kept original quant type (no fallback!)
            assert mr.m5_d0.numel() * mr.m5_d0.element_size() == ref_data_bytes // tp_size
            y_sum = y_sum + methr.apply(mr, x[:, r * part : (r + 1) * part])

        assert not serve.STATS.get("col_slice_dequant_fallback")
        if qtype == m5_lin.BF16:
            # BF16 float GEMM rounds each rank's partial sum to BF16 before TP sum.
            assert torch.allclose(y_sum, y1, atol=5e-2, rtol=2e-2)
        else:
            assert torch.allclose(y_sum, y1, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("qtype", [int(GGMLQuantizationType.Q4_K), int(GGMLQuantizationType.Q6_K)])
    @pytest.mark.parametrize("tp_size", [2, 4, 8])
    def test_row_parallel_gdp_oproj_1536_aligned_and_unaligned_fallback(self, monkeypatch, qtype, tp_size):
        """Real Mistral 5 Nano GDP o_proj cols=1536 with 256-wide K-quants:
        TP=2 (768) is block-aligned (zero fallback); TP=4 (384) and TP=8 (192) cleanly dequant-slice to BF16."""
        from vllm.model_executor.layers.linear import RowParallelLinear
        from vllm_gguf_plugin.mistral5 import serve

        rows, cols = 32, 1536
        raw, scale = _make_gguf_matrix(qtype, rows, cols, seed=300 + qtype + tp_size)
        view = _FakeView({"blk.0.attn_output.weight": (raw, qtype, cols, scale, None)})
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        serve.STATS.clear()

        def build_row(tp_s: int, tp_r: int):
            mod = nn.Module.__new__(RowParallelLinear)
            nn.Module.__init__(mod)
            mod.tp_size, mod.tp_rank = tp_s, tp_r
            meth = serve.M5LinearMethod("gdp.o_proj", fp32=False, bf16=False)
            meth.create_weights(mod, cols // tp_s, [rows], cols, rows, torch.bfloat16)
            off, ln, g0, g1 = serve._plan_linear_shard(mod, None, 0, rows)
            mod.m5_src.append((off, off + ln, "blk.0.attn_output.weight", g0, g1))
            meth.process_weights_after_loading(mod)
            return mod, meth

        x = torch.randn((4, cols), generator=torch.Generator().manual_seed(88), dtype=torch.bfloat16)
        m1, meth1 = build_row(1, 0)
        y1 = meth1.apply(m1, x).float()

        y_sum = torch.zeros_like(y1)
        part = cols // tp_size
        for r in range(tp_size):
            mr, methr = build_row(tp_size, r)
            if tp_size == 2:
                assert mr.m5_meta[0][0] == qtype
            else:
                assert mr.m5_meta[0][0] == m5_lin.BF16
            y_sum = y_sum + methr.apply(mr, x[:, r * part : (r + 1) * part]).float()

        rel_l2 = float((y_sum - y1).norm() / y1.norm().clamp_min(1e-6))
        if tp_size == 2:
            assert not serve.STATS.get("col_slice_dequant_fallback")
            assert rel_l2 < 5e-3, f"unexpected BF16 TP=2 drift: rel_l2={rel_l2}"
        else:
            assert len(serve.STATS.get("col_slice_dequant_fallback", [])) == tp_size
            assert rel_l2 < 1e-2, f"unexpected BF16 TP={tp_size} fallback drift: rel_l2={rel_l2}"

        # Also check fp32_fallback=True matches FP32 exact dot product to < 1e-4
        w_full = m5_lin.GGUFWeight.from_numpy(raw, qtype, rows, cols, scale, "cpu")
        x_f32 = x.float()
        y_ref = x_f32 @ w_full.dequantize_cpu().T
        y_f32_sum = torch.zeros_like(y_ref)
        for r in range(tp_size):
            w_sub, used_fb = w_full.slice_cols(r * part, (r + 1) * part, fp32_fallback=True)
            assert used_fb == (tp_size != 2)
            y_f32_sum = y_f32_sum + m5_lin.gguf_linear(x_f32[:, r * part : (r + 1) * part], w_sub, fp32=True)
        assert torch.allclose(y_f32_sum, y_ref, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("org_vocab,tp_size", [(256, 2), (256, 4), (150, 4)])
    @pytest.mark.parametrize("qtype", [m5_lin.BF16, int(GGMLQuantizationType.Q8_0)])
    def test_vocab_parallel_embedding_and_lm_head_tp_parity(self, monkeypatch, org_vocab, tp_size, qtype):
        """VocabParallelEmbedding (_host_embedding) and ParallelLMHead (M5LinearMethod fp32=True)
        for both exact power-of-2 vocab (like Nano 262144) and padded vocab (including empty tail rank)."""
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
            get_masked_input_and_mask,
            pad_vocab_size,
        )
        from vllm_gguf_plugin import host_tables
        from vllm_gguf_plugin.mistral5 import serve

        hidden = 64
        pad_size = 64
        vocab_padded = pad_vocab_size(org_vocab, pad_size)
        raw, scale = _make_gguf_matrix(qtype, org_vocab, hidden, seed=400 + org_vocab + qtype)
        view = _FakeView({
            "token_embd.weight": (raw, qtype, hidden, scale, None),
            "output.weight": (raw, qtype, hidden, scale, None),
        })
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        monkeypatch.setattr(host_tables, "host_alias", lambda words: words.clone())
        serve.STATS.clear()

        def make_embed(tp_s: int, tp_r: int):
            per_part = vocab_padded // tp_s
            si = VocabParallelEmbedding._get_indices(vocab_padded, vocab_padded, org_vocab, org_vocab, tp_r, tp_s)
            emb = SimpleNamespace(
                tp_size=tp_s,
                tp_rank=tp_r,
                shard_indices=si,
                weight=nn.Parameter(torch.empty(per_part, hidden, dtype=torch.bfloat16), requires_grad=False),
            )
            fake_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=emb))
            serve._host_embedding(fake_model, view)
            return emb, serve.STATS["host_embedding_bytes"]

        emb1, bytes1 = make_embed(1, 0)
        token_ids = torch.tensor([0, 1, org_vocab // 2, org_vocab - 1, 7], dtype=torch.long)
        ref_emb = torch.nn.functional.embedding(token_ids, emb1.weight)

        sum_emb = torch.zeros_like(ref_emb, dtype=torch.float32)
        mask_fn = getattr(get_masked_input_and_mask, "__wrapped__", get_masked_input_and_mask)
        for r in range(tp_size):
            embr, bytesr = make_embed(tp_size, r)
            assert bytesr == bytes1 // tp_size
            si = embr.shard_indices
            masked_in, mask = mask_fn(
                token_ids,
                si.org_vocab_start_index,
                si.org_vocab_end_index,
                si.num_org_vocab_padding,
                si.added_vocab_start_index,
                si.added_vocab_end_index,
            )
            out_r = torch.nn.functional.embedding(masked_in.long(), embr.weight)
            out_r.masked_fill_(mask.unsqueeze(-1), 0)
            sum_emb = sum_emb + out_r.float()
        assert torch.equal(sum_emb.to(torch.bfloat16), ref_emb)

        # ParallelLMHead FP32 logits + gather parity (including padded / empty tail shard!)
        def make_head(tp_s: int, tp_r: int):
            per_part = vocab_padded // tp_s
            si = VocabParallelEmbedding._get_indices(vocab_padded, vocab_padded, org_vocab, org_vocab, tp_r, tp_s)
            head = nn.Module.__new__(ParallelLMHead)
            nn.Module.__init__(head)
            head.tp_size, head.tp_rank = tp_s, tp_r
            head.shard_indices = si
            meth = serve.M5LinearMethod("lm_head", fp32=True, bf16=False)
            meth.create_weights(head, hidden, [per_part], hidden, vocab_padded, torch.bfloat16)
            off, ln, g0, g1 = serve._plan_linear_shard(head, None, 0, org_vocab)
            head.m5_src.append((off, off + ln, "output.weight", g0, g1))
            meth.process_weights_after_loading(head)
            return head, meth

        h = torch.randn((3, hidden), generator=torch.Generator().manual_seed(66), dtype=torch.bfloat16)
        head1, mh1 = make_head(1, 0)
        logits1 = mh1.apply(head1, h)
        assert logits1.dtype == torch.float32
        assert logits1.shape == (3, org_vocab)  # TP=1 unchanged (not padded)

        parts = []
        for r in range(tp_size):
            hr, mhr = make_head(tp_size, r)
            lr = mhr.apply(hr, h)
            assert lr.dtype == torch.float32
            assert lr.shape == (3, vocab_padded // tp_size)  # uniform shape across ranks for NCCL gather!
            parts.append(lr)
        gathered = torch.cat(parts, dim=-1)[:, :org_vocab]
        assert torch.allclose(gathered, logits1, atol=1e-5, rtol=1e-5)

    def test_tp1_bit_identical_invariants(self, monkeypatch):
        """TP=1 keeps m5_col_range=None, m5_pad_rows=0, Relu2Experts.is_sharded=False, zero fallback."""
        from vllm.model_executor.layers.linear import RowParallelLinear
        from vllm_gguf_plugin.mistral5 import serve

        rows, cols = 16, 64
        raw, _ = _make_gguf_matrix(int(GGMLQuantizationType.Q8_0), rows, cols, seed=999)
        view = _FakeView({"w.weight": (raw, int(GGMLQuantizationType.Q8_0), cols, None, None)})
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        serve.STATS.clear()

        mod = nn.Module.__new__(RowParallelLinear)
        nn.Module.__init__(mod)
        mod.tp_size, mod.tp_rank = 1, 0
        meth = serve.M5LinearMethod("tp1_row", fp32=False, bf16=False)
        meth.create_weights(mod, cols, [rows], cols, rows, torch.bfloat16)
        assert mod.m5_col_range is None
        off, ln, g0, g1 = serve._plan_linear_shard(mod, None, 0, rows)
        assert (off, ln, g0, g1) == (0, rows, 0, rows)
        mod.m5_src.append((off, off + ln, "w.weight", g0, g1))
        meth.process_weights_after_loading(mod)
        assert mod.m5_pad_rows == 0
        assert not serve.STATS.get("col_slice_dequant_fallback")

        # Relu2Experts unsharded flag
        E, L, F = 4, 32, 32
        up_arr = np.stack([_make_gguf_matrix(int(GGMLQuantizationType.Q8_0), F, L, seed=10 + e)[0] for e in range(E)])
        dn_arr = np.stack([_make_gguf_matrix(int(GGMLQuantizationType.Q8_0), L, F, seed=20 + e)[0] for e in range(E)])
        up_st = ex.ggml_stage(SimpleNamespace(shape=np.array([L, F, E]), tensor_type=8, data=up_arr), "cpu")
        dn_st = ex.ggml_stage(SimpleNamespace(shape=np.array([F, L, E]), tensor_type=8, data=dn_arr), "cpu")
        r2 = ex.Relu2Experts(up_st, dn_st)
        assert r2.is_sharded is False


# ---------------------------------------------------------------------------
# 2. Routed MoE TP > 1 & EP > 1 tests (GGML + Chimachima itq-moe v1 & v2)
# ---------------------------------------------------------------------------
class TestMoETPParity:
    @pytest.mark.parametrize("qtype", [int(GGMLQuantizationType.Q8_0), G.MXFP4, m5_lin.BF16])
    @pytest.mark.parametrize("mode", ["tp2", "tp4", "ep4_contig", "ep4_round_robin"])
    def test_ggml_moe_tp_and_ep_parity(self, monkeypatch, qtype, mode):
        from vllm_gguf_plugin.mistral5 import serve

        E, L, F = 16, 32, 64
        up_rows = [_make_gguf_matrix(qtype, F, L, seed=500 + qtype * 100 + e)[0] for e in range(E)]
        dn_rows = [_make_gguf_matrix(qtype, L, F, seed=600 + qtype * 100 + e)[0] for e in range(E)]
        up_arr = np.stack(up_rows, axis=0)
        dn_arr = np.stack(dn_rows, axis=0)

        reader = SimpleNamespace(
            tensors=[
                SimpleNamespace(name=f"blk.3.{ex.UP}", shape=np.array([L, F, E]), tensor_type=qtype, data=up_arr),
                SimpleNamespace(name=f"blk.3.{ex.DOWN}", shape=np.array([F, L, E]), tensor_type=qtype, data=dn_arr),
            ],
            fields={},
        )
        view = SimpleNamespace(reader=reader, manifest={})
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        monkeypatch.setattr(serve.M5Loader, "CLAMP", 16.0)
        serve.STATS.clear()

        def load_layer(tp_s: int, tp_r: int, ep_s: int, ep_r: int, expert_map=None):
            moe_cfg = SimpleNamespace(
                tp_size=tp_s, tp_rank=tp_r, ep_size=ep_s, ep_rank=ep_r, num_experts=E, intermediate_size=F
            )
            meth = serve.M5ExpertsMethod(moe_cfg, "blk.3.experts")
            layer = SimpleNamespace(expert_map=expert_map)
            local_e = E if ep_s == 1 else int((expert_map >= 0).sum()) if expert_map is not None else E // ep_s
            meth.create_weights(layer, local_e, L, F // tp_s, torch.bfloat16, global_num_experts=E)
            layer.m5_block = 3
            meth.process_weights_after_loading(layer)
            return layer, meth

        # Include padding slots (-1) and a token routed solely to experts on rank 3
        z = torch.randn((6, L), generator=torch.Generator().manual_seed(11), dtype=torch.bfloat16)
        ids = torch.tensor([
            [0, 5, 11, 15],
            [12, 13, 14, 15],  # all on last shard -> rank 0/1/2 get zero hits!
            [0, -1, 4, -1],    # padding slots
            [1, 2, 6, 9],
            [-1, -1, -1, -1],  # all padding
            [3, 7, 8, 10],
        ], dtype=torch.int32)
        weights = torch.tensor([
            [0.4, 0.3, 0.2, 0.1],
            [0.25, 0.25, 0.25, 0.25],
            [0.6, 0.2, 0.4, 0.9],
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.5, 0.5, 0.5],
            [0.2, 0.3, 0.1, 0.4],
        ], dtype=torch.float32)

        l1, m1 = load_layer(1, 0, 1, 0)
        y1 = m1.apply(l1, z, weights, ids)
        full_up_bytes = l1.m5_relu2.up.data.numel() * l1.m5_relu2.up.data.element_size()

        world = 2 if mode == "tp2" else 4
        y_sum = torch.zeros_like(y1, dtype=torch.float32)
        for r in range(world):
            if mode in ("tp2", "tp4"):
                lr, mr = load_layer(world, r, 1, 0)
            elif mode == "ep4_contig":
                emap = torch.full((E,), -1, dtype=torch.int32)
                e0, e1 = ex.expert_shard_range(E, r, world)
                emap[e0:e1] = torch.arange(e1 - e0, dtype=torch.int32)
                lr, mr = load_layer(1, 0, world, r, expert_map=emap)
            else:
                # Non-contiguous round-robin placement: global e -> rank e % 4
                emap = torch.full((E,), -1, dtype=torch.int32)
                local_globals = [e for e in range(E) if e % world == r]
                for loc_i, g_e in enumerate(local_globals):
                    emap[g_e] = loc_i
                lr, mr = load_layer(1, 0, world, r, expert_map=emap)

            assert lr.m5_relu2.E == E // world
            assert lr.m5_relu2.up.data.numel() * lr.m5_relu2.up.data.element_size() == full_up_bytes // world
            # Run in FP32 to sum cleanly as NCCL all_reduce does on partial sums
            y_sum = y_sum + lr.m5_relu2.run(z, ids, weights)

        assert torch.allclose(y_sum.to(z.dtype), y1, atol=1e-3, rtol=1e-3)
        assert torch.allclose(y_sum, l1.m5_relu2.run(z, ids, weights), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("tp_size", [2, 4])
    def test_chimachima_itq_moe_v1_tp_and_round_robin_ep_parity(self, monkeypatch, tp_size):
        """Chimachima itq-moe v1 (mixed V4/V2 formats + 2D post_input_scale + post_output_scale + pass_output_scale):
        TP=2, TP=4, and non-contiguous round-robin EP produce exact sum-reduced parity with TP=1."""
        from vllm_gguf_plugin.mistral5 import serve

        E, L, F = 8, 32, 64
        fmts_up = [(4, 6), (2, 4), (4, 8), (2, 5), (4, 5), (2, 3), (4, 7), (2, 6)]
        fmts_dn = [(2, 4), (4, 6), (2, 5), (4, 8), (2, 3), (4, 5), (2, 6), (4, 7)]
        r_up, d_up = _make_itq_moe_fixture(E, F, L, fmts_up, with_pis_2d=False, with_pos=True, with_pass_scale=True, seed=701)
        r_dn, d_dn = _make_itq_moe_fixture(E, L, F, fmts_dn, with_pis_2d=True, with_pos=True, with_pass_scale=True, seed=702)
        reader = SimpleNamespace(tensors=r_up.tensors + r_dn.tensors, fields={})
        manifest = {f"blk.1.{ex.UP}": d_up, f"blk.1.{ex.DOWN}": d_dn}
        view = SimpleNamespace(reader=reader, manifest=manifest)
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        monkeypatch.setattr(serve.M5Loader, "CLAMP", 16.0)

        z = torch.randn((5, L), generator=torch.Generator().manual_seed(42), dtype=torch.float32)
        ids = torch.tensor([[0, 3, 7], [1, 2, -1], [4, 5, 6], [7, 0, 2], [-1, 3, 5]], dtype=torch.int32)
        weights = torch.tensor([[0.5, 0.3, 0.2], [0.6, 0.4, 0.9], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4], [0.8, 0.5, 0.5]])

        full_experts = ex.layer_experts(reader, 1, clamp=16.0, device="cpu", manifest=manifest)
        y_full_p0 = full_experts.run(z, ids, weights, pass_index=0)
        y_full_p1 = full_experts.run(z, ids, weights, pass_index=1)
        total_up_stream = full_experts.up.words.numel()

        # Standard TP via M5ExpertsMethod
        y_tp = torch.zeros_like(y_full_p0)
        sum_stream_words = 0
        for r in range(tp_size):
            moe_cfg = SimpleNamespace(tp_size=tp_size, tp_rank=r, ep_size=1, ep_rank=0, num_experts=E, intermediate_size=F)
            meth = serve.M5ExpertsMethod(moe_cfg, "blk.1.experts")
            layer = SimpleNamespace(expert_map=None)
            meth.create_weights(layer, E, L, F // tp_size, torch.bfloat16, global_num_experts=E)
            layer.m5_block = 1
            meth.process_weights_after_loading(layer)
            assert layer.m5_relu2.E == E // tp_size
            assert layer.m5_relu2.F == F  # intact F, block rotations never split!
            sum_stream_words += layer.m5_relu2.up.words.numel()
            layer.m5_relu2.round_dtype = None  # match FP32 oracle
            y_tp = y_tp + layer.m5_relu2.run(z, ids, weights, pass_index=0)
        assert abs(sum_stream_words - total_up_stream) <= tp_size  # <= 3-byte int32 alignment pad per shard
        assert torch.allclose(y_tp, y_full_p0, atol=1e-5, rtol=1e-5)

        # Round-robin non-contiguous EP with pass_index=1
        y_ep = torch.zeros_like(y_full_p1)
        for r in range(tp_size):
            emap = torch.full((E,), -1, dtype=torch.int32)
            local_g = [e for e in range(E) if e % tp_size == r]
            for li, ge in enumerate(local_g):
                emap[ge] = li
            moe_cfg = SimpleNamespace(tp_size=1, tp_rank=0, ep_size=tp_size, ep_rank=r, num_experts=E, intermediate_size=F)
            meth = serve.M5ExpertsMethod(moe_cfg, "blk.1.experts")
            layer = SimpleNamespace(expert_map=emap)
            meth.create_weights(layer, len(local_g), L, F, torch.bfloat16, global_num_experts=E)
            layer.m5_block = 1
            meth.process_weights_after_loading(layer)
            layer.m5_relu2.round_dtype = None
            y_ep = y_ep + layer.m5_relu2.run(z, ids, weights, pass_index=1)
        assert torch.allclose(y_ep, y_full_p1, atol=1e-5, rtol=1e-5)

    def test_chimachima_itq_moe_v2_hybrid_nvfp4_tp4_all_shard_regimes(self, monkeypatch):
        """itq-moe v2 hybrid NVFP4 at TP=4 covering ALL 3 shard regimes simultaneously:
        rank 0: ALL NVFP4 (_NVFP4OnlyStage); ranks 1-2: MIXED NVFP4+ITQ; rank 3: ZERO NVFP4 (all ITQ)."""
        from vllm_gguf_plugin.mistral5 import serve

        E, L, F = 8, 64, 64
        nv_ids = [0, 1, 2, 5]
        fmts = [(0, 0) if e in nv_ids else (4, 6) for e in range(E)]
        r_up, d_up = _make_itq_moe_fixture(E, F, L, fmts, nv_experts=nv_ids, with_pis_2d=False, with_pos=True, seed=801)
        r_dn, d_dn = _make_itq_moe_fixture(E, L, F, fmts, nv_experts=nv_ids, with_pis_2d=True, with_pos=True, seed=802)
        reader = SimpleNamespace(tensors=r_up.tensors + r_dn.tensors, fields={})
        manifest = {f"blk.2.{ex.UP}": d_up, f"blk.2.{ex.DOWN}": d_dn}
        view = SimpleNamespace(reader=reader, manifest=manifest)
        monkeypatch.setattr(serve, "_TARGET_DEVICE", "cpu")
        monkeypatch.setattr(serve.M5Loader, "VIEW", view)
        monkeypatch.setattr(serve.M5Loader, "CLAMP", 16.0)

        z = torch.randn((4, L), generator=torch.Generator().manual_seed(91), dtype=torch.float32)
        ids = torch.tensor([[0, 2, 5, 7], [1, 3, 4, 6], [0, 1, -1, 7], [2, 3, 5, 6]], dtype=torch.int32)
        weights = torch.tensor([[0.25] * 4, [0.4, 0.3, 0.2, 0.1], [0.5, 0.5, 0.9, 0.2], [0.1, 0.2, 0.3, 0.4]])

        full = ex.layer_experts(reader, 2, clamp=16.0, device="cpu", manifest=manifest)
        y_full = full.run(z, ids, weights)

        y_tp4 = torch.zeros_like(y_full)
        shard_types = []
        for r in range(4):
            moe_cfg = SimpleNamespace(tp_size=4, tp_rank=r, ep_size=1, ep_rank=0, num_experts=E, intermediate_size=F)
            meth = serve.M5ExpertsMethod(moe_cfg, "blk.2.experts")
            layer = SimpleNamespace(expert_map=None)
            meth.create_weights(layer, E, L, F // 4, torch.bfloat16, global_num_experts=E)
            layer.m5_block = 2
            meth.process_weights_after_loading(layer)
            layer.m5_relu2.round_dtype = None
            shard_types.append((type(layer.m5_relu2.up).__name__, list(layer.m5_relu2.up.nv_experts)))
            y_tp4 = y_tp4 + layer.m5_relu2.run(z, ids, weights)

        assert shard_types[0] == ("_NVFP4OnlyStage", [0, 1])  # rank 0: pure NVFP4
        assert shard_types[1] == ("ITQExpertStage", [0])      # rank 1: mixed (local 0 is NVFP4)
        assert shard_types[2] == ("ITQExpertStage", [1])      # rank 2: mixed (local 1 is NVFP4)
        assert shard_types[3] == ("ITQExpertStage", [])       # rank 3: pure ITQ
        assert torch.allclose(y_tp4, y_full, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Ampere (sm_80 / sm_86) DSA indexer fallback tests
# ---------------------------------------------------------------------------
def _ref_mqa_scores_fp64(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Reference mathematical definition: sum_h w_h * relu(q_h @ k^T) in FP64."""
    # q: [Q, H, D], k: [K, D], w: [Q, H] -> [Q, K]
    dots = torch.einsum("qhd,kd->qhk", q.double(), k.double())
    return (torch.relu(dots) * w.double().unsqueeze(-1)).sum(dim=1)


def _assert_topk_exact(got_idx: torch.Tensor, ref_scores: torch.Tensor, valid_len: int, topk: int):
    """Verify selected indices match reference top-k (tie-safe via score comparison) and exact -1 padding."""
    got = got_idx.tolist()
    n_valid = min(valid_len, topk)
    valid_got = [i for i in got if i >= 0]
    pad_got = [i for i in got if i < 0]
    assert len(valid_got) == n_valid, f"expected {n_valid} valid indices, got {len(valid_got)}: {got}"
    assert all(i == -1 for i in pad_got)
    assert len(set(valid_got)) == len(valid_got), f"duplicate indices: {valid_got}"
    assert all(0 <= i < valid_len for i in valid_got)
    if n_valid > 0:
        ref_top_vals, _ = torch.topk(ref_scores[:valid_len], n_valid, largest=True)
        got_vals = ref_scores[torch.tensor(valid_got, dtype=torch.long)]
        assert torch.allclose(
            torch.sort(got_vals, descending=True).values,
            ref_top_vals,
            atol=1e-4,
            rtol=1e-4,
        )


def _build_ampere_fork_stubs(capability: Capability):
    """Stub modules matching Mistral fork's indexer, mla.indexer, sparse_mqa, fp8_scales, moe."""
    def module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    poison_hits: list[str] = []

    def poisoned(label: str):
        def _fn(*args, **kwargs):
            poison_hits.append(label)
            raise AssertionError(f"Ampere fallback must NEVER call {label}")
        return _fn

    def indexer_cache_row(config):
        head_dim = config.index_head_dim
        if getattr(config, "dsa_fp8_indexer", True):
            return head_dim + head_dim // 128 * 4, torch.uint8
        return head_dim, torch.bfloat16

    class FakeKCache:
        def __init__(self, *, head_dim, dtype, prefix, self_addressed=True):
            self.head_dim = head_dim
            self.dtype = dtype
            self.prefix = prefix
            self.self_addressed = self_addressed
            self.kv_cache = torch.zeros((8, 16, head_dim), dtype=dtype)

    class PoisonSparseAttnIndexer:
        def __init__(self, *args, **kwargs):
            poison_hits.append("SparseAttnIndexer.__init__")
            raise RuntimeError("Sparse Attention Indexer CUDA op requires DeepGEMM support")

    class StubMistralLarge5Indexer(nn.Module):
        quant_block_size = 128

        def __init__(self, *, vllm_config, config, topk_indices_buffer, prefix):
            super().__init__()
            self.n_heads = config.index_n_heads
            self.head_dim = config.index_head_dim
            self.topk_tokens = config.index_topk
            self.is_fp8 = getattr(config, "dsa_fp8_indexer", True)
            self.n_heads_padded = 32 if self.is_fp8 else self.n_heads
            self.use_fused_fp8 = bool(self.is_fp8)
            self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
            self.topk_indices_buffer = topk_indices_buffer
            cache_hd, cache_dt = indexer_mod.indexer_cache_row(config)
            self.k_cache = FakeKCache(head_dim=cache_hd, dtype=cache_dt, prefix=f"{prefix}.k_cache")
            self.indexer_op = indexer_mod.SparseAttnIndexer(
                self.k_cache, 128, "ue8m0", self.topk_tokens, self.head_dim, 4096, 4096, topk_indices_buffer
            )
            self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
            self.kw_proj = nn.Linear(config.hidden_size, self.head_dim + self.n_heads, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if self.use_fused_fp8 or self.is_fp8:
                poisoned("fp8_triton_indexer_forward")()
            q = self.q_proj(hidden_states).view(-1, self.n_heads, self.head_dim)
            k, w = self.kw_proj(hidden_states).split([self.head_dim, self.n_heads], dim=-1)
            return self.indexer_op(hidden_states, q, k, w * self.weights_scale)

    class StubSparseMQAImpl:
        def __init__(self, num_heads, head_size, scale, num_kv_heads=1, alibi_slopes=None,
                     sliding_window=None, kv_cache_dtype="auto", logits_soft_cap=None):
            self.kv_cache_dtype = kv_cache_dtype
            self.is_fp8 = kv_cache_dtype == "fp8_ds_mla"

    class StubSparseMQABackend:
        @classmethod
        def supports_compute_capability(cls, cap):
            return cap.major in (9, 10)

    class RoutedExperts:
        pass

    class ClampedReLU2RoutedExperts(RoutedExperts):
        def _get_quant_method(self, prefix, quant_config, moe_config):
            return None

    class MistralModelOptMxfp4Mxfp8RoutedExpertsConfig:
        def get_quant_method(self, layer, prefix):
            return None

    class StubAttentionCGSupport:
        NEVER = "NEVER"
        UNIFORM_BATCH = "UNIFORM_BATCH"
        ALWAYS = "ALWAYS"

    class StubIndexerMetadataBuilder:
        @classmethod
        def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
            return StubAttentionCGSupport.UNIFORM_BATCH

    class StubKimiK3IndexerMetadataBuilder(StubIndexerMetadataBuilder):
        pass

    class StubCompilationConfig:
        _attention_ops = ["vllm::unified_attention_with_output", "vllm::sparse_attn_indexer"]

        def __init__(self, splitting_ops=None):
            self.splitting_ops = splitting_ops

    nvidia = "vllm.models.mistral.mistral_large5.nvidia"
    indexer_mod = module(
        f"{nvidia}.indexer",
        indexer_cache_row=indexer_cache_row,
        SparseAttnIndexer=PoisonSparseAttnIndexer,
        MistralLarge5Indexer=StubMistralLarge5Indexer,
    )
    mla_indexer_mod = module(
        "vllm.v1.attention.backends.mla.indexer",
        has_deep_gemm=lambda: True,  # simulates vendored deep_gemm installed on Ampere!
        get_paged_mqa_logits_metadata=poisoned("get_paged_mqa_logits_metadata"),
        DeepseekV32IndexerMetadataBuilder=StubIndexerMetadataBuilder,
        KimiK3IndexerMetadataBuilder=StubKimiK3IndexerMetadataBuilder,
    )
    sparse_mqa_mod = module(
        f"{nvidia}.sparse_mqa",
        SparseMQAImpl=StubSparseMQAImpl,
        MistralSparseMQABackend=StubSparseMQABackend,
    )
    platform = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda: capability)

    modules = {
        "vllm": module("vllm"),
        "vllm.config": module("vllm.config", get_current_vllm_config_or_none=lambda: None),
        "vllm.config.compilation": module("vllm.config.compilation", CompilationConfig=StubCompilationConfig),
        "vllm.logger": module("vllm.logger", init_logger=__import__("logging").getLogger),
        "vllm.platforms": module("vllm.platforms", current_platform=platform),
        "vllm.models": module("vllm.models"),
        "vllm.models.mistral": module("vllm.models.mistral"),
        "vllm.models.mistral.mistral_large5": module("vllm.models.mistral.mistral_large5"),
        nvidia: module(nvidia),
        f"{nvidia}.fp8_scales": module(f"{nvidia}.fp8_scales", list_safetensors=lambda path="": []),
        f"{nvidia}.moe": module(f"{nvidia}.moe", ClampedReLU2RoutedExperts=ClampedReLU2RoutedExperts),
        f"{nvidia}.mxfp4_routed_experts": module(
            f"{nvidia}.mxfp4_routed_experts",
            MistralModelOptMxfp4Mxfp8RoutedExpertsConfig=MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
            MistralHopperOnlineMxfp4MoEMethod=object,
        ),
        f"{nvidia}.indexer": indexer_mod,
        f"{nvidia}.sparse_mqa": sparse_mqa_mod,
        "vllm.v1": module("vllm.v1"),
        "vllm.v1.attention": module("vllm.v1.attention"),
        "vllm.v1.attention.backend": module("vllm.v1.attention.backend", AttentionCGSupport=StubAttentionCGSupport),
        "vllm.v1.attention.backends": module("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.mla": module("vllm.v1.attention.backends.mla"),
        "vllm.v1.attention.backends.mla.indexer": mla_indexer_mod,
        "vllm.model_executor": module("vllm.model_executor"),
        "vllm.model_executor.layers": module("vllm.model_executor.layers"),
        "vllm.model_executor.layers.fused_moe": module("vllm.model_executor.layers.fused_moe", RoutedExperts=RoutedExperts),
        "vllm.model_executor.layers.quantization": module("vllm.model_executor.layers.quantization"),
        "vllm.model_executor.layers.quantization.mxfp4": module(
            "vllm.model_executor.layers.quantization.mxfp4", Mxfp4MoEMethod=object
        ),
    }
    for name, mod in modules.items():
        parent, _, child = name.rpartition(".")
        if parent in modules:
            setattr(modules[parent], child, mod)
    return modules, poison_hits


class TestAmpereDSAIndexerFallback:
    @pytest.mark.parametrize("cap", [Capability(8, 0), Capability(8, 6)])
    def test_ampere_patch_activates_and_blocks_fp8_and_deepgemm(self, cap):
        modules, poison_hits = _build_ampere_fork_stubs(cap)
        rp_name = "vllm_gguf_plugin.mistral5.runtime_patches"
        nvidia = "vllm.models.mistral.mistral_large5.nvidia"

        with patch.dict(sys.modules, modules):
            sys.modules.pop(rp_name, None)
            try:
                rp = importlib.import_module(rp_name)
                applied = rp.install(force=True)
                assert rp.is_ampere_or_pre_fp8() is True
                assert "ampere_dsa_indexer" in applied

                idx_mod = modules[f"{nvidia}.indexer"]
                mla_mod = modules["vllm.v1.attention.backends.mla.indexer"]
                smqa_mod = modules[f"{nvidia}.sparse_mqa"]
                comp_cls = modules["vllm.config.compilation"].CompilationConfig
                cg_enum = modules["vllm.v1.attention.backend"].AttentionCGSupport

                # Ampere registers splitting op & downgrades FULL -> PIECEWISE via AttentionCGSupport.NEVER
                assert amp.AMPERE_INDEXER_OP_NAME in comp_cls._attention_ops
                assert mla_mod.DeepseekV32IndexerMetadataBuilder.get_cudagraph_support(None, None) == cg_enum.NEVER
                assert mla_mod.KimiK3IndexerMetadataBuilder.get_cudagraph_support(None, None) == cg_enum.NEVER

                cfg = SimpleNamespace(
                    hidden_size=64, index_n_heads=4, index_head_dim=32, index_topk=16, dsa_fp8_indexer=True
                )
                assert idx_mod.indexer_cache_row(cfg) == (32, torch.bfloat16)

                pre_comp = comp_cls(splitting_ops=["vllm::sparse_attn_indexer"])
                buf = torch.empty((32, 16), dtype=torch.int32)
                layer = idx_mod.MistralLarge5Indexer(
                    vllm_config=SimpleNamespace(compilation_config=pre_comp),
                    config=cfg,
                    topk_indices_buffer=buf,
                    prefix="layer0.indexer",
                )
                assert amp.AMPERE_INDEXER_OP_NAME in pre_comp.splitting_ops
                assert cfg.dsa_fp8_indexer is True  # original config NOT mutated
                assert layer.is_fp8 is False
                assert layer.use_fused_fp8 is False
                assert layer.n_heads_padded == 4
                assert layer.k_cache.dtype == torch.bfloat16
                assert isinstance(layer.indexer_op, amp.AmpereSparseAttnIndexer)

                # Metadata builder must see has_deep_gemm() == False on Ampere (skips get_paged_mqa_logits_metadata)
                assert mla_mod.has_deep_gemm() is False

                # KV cache dtype validation on Ampere
                assert smqa_mod.MistralSparseMQABackend.supports_compute_capability(cap) is True
                with pytest.raises(ValueError, match="bfloat16"):
                    smqa_mod.SparseMQAImpl(16, 256, 0.0625, 1, kv_cache_dtype="fp8_ds_mla")
                ok_bf16 = smqa_mod.SparseMQAImpl(16, 256, 0.0625, 1, kv_cache_dtype="bfloat16")
                ok_auto = smqa_mod.SparseMQAImpl(16, 256, 0.0625, 1, kv_cache_dtype="auto")
                assert not ok_bf16.is_fp8 and not ok_auto.is_fp8

                # Dummy / profile forward (no attn_metadata) never touches DeepGEMM or FP8
                h_dummy = torch.randn((4, 64), dtype=torch.float32)
                out = layer(h_dummy)
                assert out is buf
                assert poison_hits == []
            finally:
                sys.modules.pop(rp_name, None)

    @pytest.mark.parametrize(
        "cap",
        [Capability(9, 0), Capability(10, 0), Capability(10, 3), Capability(12, 0), Capability(12, 1)],
    )
    def test_hopper_blackwell_completely_untouched(self, cap):
        modules, _ = _build_ampere_fork_stubs(cap)
        rp_name = "vllm_gguf_plugin.mistral5.runtime_patches"
        nvidia = "vllm.models.mistral.mistral_large5.nvidia"

        idx_mod = modules[f"{nvidia}.indexer"]
        mla_mod = modules["vllm.v1.attention.backends.mla.indexer"]
        smqa_mod = modules[f"{nvidia}.sparse_mqa"]
        orig_fns = (
            idx_mod.indexer_cache_row,
            idx_mod.SparseAttnIndexer,
            idx_mod.MistralLarge5Indexer.__init__,
            mla_mod.has_deep_gemm,
            smqa_mod.SparseMQAImpl.__init__,
        )

        with patch.dict(sys.modules, modules):
            sys.modules.pop(rp_name, None)
            try:
                rp = importlib.import_module(rp_name)
                applied = rp.install(force=True)
                assert rp.is_ampere_or_pre_fp8() is False
                assert rp.is_pre_hopper_indexer() is False
                assert "ampere_dsa_indexer" not in applied
                assert (
                    idx_mod.indexer_cache_row,
                    idx_mod.SparseAttnIndexer,
                    idx_mod.MistralLarge5Indexer.__init__,
                    mla_mod.has_deep_gemm,
                    smqa_mod.SparseMQAImpl.__init__,
                ) == orig_fns
                comp_cls = modules["vllm.config.compilation"].CompilationConfig
                cg_enum = modules["vllm.v1.attention.backend"].AttentionCGSupport
                assert amp.AMPERE_INDEXER_OP_NAME not in comp_cls._attention_ops
                assert mla_mod.KimiK3IndexerMetadataBuilder.get_cudagraph_support(None, None) == cg_enum.UNIFORM_BATCH
                cfg = SimpleNamespace(index_head_dim=128, dsa_fp8_indexer=True)
                assert idx_mod.indexer_cache_row(cfg) == (132, torch.uint8)
                assert mla_mod.has_deep_gemm() is True
            finally:
                sys.modules.pop(rp_name, None)

    def test_ada_sm89_uses_non_deepgemm_indexer_while_keeping_fp8_kv(self):
        modules, _ = _build_ampere_fork_stubs(Capability(8, 9))
        rp_name = "vllm_gguf_plugin.mistral5.runtime_patches"
        mla_mod = modules["vllm.v1.attention.backends.mla.indexer"]
        with patch.dict(sys.modules, modules):
            sys.modules.pop(rp_name, None)
            try:
                rp = importlib.import_module(rp_name)
                applied = rp.install(force=True)
                assert rp.is_ampere_or_pre_fp8() is False
                assert rp.is_pre_hopper_indexer() is True
                assert "ampere_dsa_indexer" in applied
                assert mla_mod.has_deep_gemm() is False
            finally:
                sys.modules.pop(rp_name, None)

    @pytest.mark.parametrize("strided_cache", [False, True])
    @pytest.mark.parametrize("max_logits_bytes", [4096, 64 * 1024 * 1024])
    def test_ampere_prefill_parity_with_strided_cache_and_tiled_k(self, strided_cache, max_logits_bytes):
        """Multi-request prefill with causal masking, seq_len < topk (-1 padding), seq_len > topk,
        non-contiguous BLHNC strided KV cache, skip_kv_gather reuse, and forced multi-tile K online top-k."""
        H, D, block_size, topk = 4, 32, 16, 12
        # Two requests: req0 len=25 (causal positions 0..24), req1 len=7 (all < topk -> -1 padded)
        # Req0 split across 2 query chunks (chunk0: tokens 0..10; chunk1: tokens 10..25 with skip_kv_gather=True)
        len0, len1 = 25, 7
        total_toks = len0 + len1
        num_blocks = 8

        if strided_cache:
            # Non-contiguous block-outermost layout [num_blocks, 3_layers, block_size, D] -> slice layer 1
            backing = torch.zeros((num_blocks, 3, block_size, D), dtype=torch.bfloat16)
            kv_cache = backing[:, 1, :, :]
            assert not kv_cache.is_contiguous()
        else:
            kv_cache = torch.zeros((num_blocks, block_size, D), dtype=torch.bfloat16)

        gen = torch.Generator().manual_seed(1234)
        q = torch.randn((total_toks, H, D), generator=gen, dtype=torch.bfloat16)
        k = torch.randn((total_toks, D), generator=gen, dtype=torch.bfloat16)
        w = torch.randn((total_toks, H), generator=gen, dtype=torch.float32) * 0.2

        # Non-sequential physical blocks: req0 -> [5, 2], req1 -> [7]
        bt0 = [5, 2]
        bt1 = [7, 0]
        slot_list = [bt0[i // block_size] * block_size + (i % block_size) for i in range(len0)]
        slot_list += [bt1[i // block_size] * block_size + (i % block_size) for i in range(len1)]
        slot_mapping = torch.tensor(slot_list, dtype=torch.int64)

        block_table = torch.tensor([bt0, bt1], dtype=torch.int32)
        local_cu = torch.tensor([0, len0, len0 + len1], dtype=torch.int32)

        # Chunk 0: req0 tokens [0..10)
        chunk0 = SimpleNamespace(
            token_start=0,
            token_end=10,
            local_total_seq_lens=len0 + len1,
            max_seqlen_k=max(len0, len1),
            block_table=block_table,
            local_cu_seq_lens=local_cu,
            cu_seqlen_ks=torch.zeros(10, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(1, 11, dtype=torch.int32),
            skip_kv_gather=False,
        )
        # Chunk 1: req0 tokens [10..25) + req1 tokens [25..32), reusing gathered K!
        ks1 = torch.cat([torch.zeros(15, dtype=torch.int32), torch.full((len1,), len0, dtype=torch.int32)])
        ke1 = torch.cat([torch.arange(11, 26, dtype=torch.int32), torch.arange(len0 + 1, len0 + len1 + 1, dtype=torch.int32)])
        chunk1 = SimpleNamespace(
            token_start=10,
            token_end=total_toks,
            local_total_seq_lens=len0 + len1,
            max_seqlen_k=max(len0, len1),
            block_table=block_table,
            local_cu_seq_lens=local_cu,
            cu_seqlen_ks=ks1,
            cu_seqlen_ke=ke1,
            skip_kv_gather=True,
        )

        meta = SimpleNamespace(
            slot_mapping=slot_mapping,
            prefill=SimpleNamespace(chunks=[chunk0, chunk1], shardq_gather_indices=None),
            num_decodes=0,
            num_decode_tokens=0,
            decode=None,
        )
        topk_buf = torch.full((total_toks + 4, topk), -99, dtype=torch.int32)
        h_dummy = torch.empty((total_toks, 1), dtype=torch.bfloat16)
        amp.ampere_sparse_attn_indexer_impl(
            h_dummy, "idx0", kv_cache, q, k, w, topk, topk_buf,
            attn_metadata_override={"idx0": meta},
            max_logits_bytes=max_logits_bytes,
        )

        # Verify K cache actually mutated in place even on strided cache
        for i in range(len0):
            assert torch.equal(kv_cache[bt0[i // block_size], i % block_size], k[i])
        for i in range(len1):
            assert torch.equal(kv_cache[bt1[i // block_size], i % block_size], k[len0 + i])

        # Verify exact FP64 MQA top-k parity for every single query token
        scores0 = _ref_mqa_scores_fp64(q[:len0], k[:len0], w[:len0])
        for i in range(len0):
            _assert_topk_exact(topk_buf[i], scores0[i], valid_len=i + 1, topk=topk)
        scores1 = _ref_mqa_scores_fp64(q[len0:], k[len0:], w[len0:])
        for i in range(len1):
            _assert_topk_exact(topk_buf[len0 + i], scores1[i], valid_len=i + 1, topk=topk)

    @pytest.mark.parametrize("mode", ["uniform_n1", "spec_n3", "ragged_padded"])
    @pytest.mark.parametrize("max_logits_bytes", [4096, 64 * 1024 * 1024])
    def test_ampere_paged_decode_parity(self, mode, max_logits_bytes):
        """Paged decode MQA logits + top-k parity for uniform next_n=1 (incl. seq_len=0 pad request),
        speculative decode next_n=3, and ragged requires_padding=True batches under multi-page K-tiling."""
        H, D, block_size, topk = 4, 32, 8, 10
        num_blocks = 32
        gen = torch.Generator().manual_seed(2026)
        kv_cache = torch.randn((num_blocks, block_size, D), generator=gen, dtype=torch.bfloat16)

        if mode == "uniform_n1":
            # 4 decode requests: lens 29 (> topk), 6 (< topk), 18 (> topk), 0 (padding req!)
            req_lens = [29, 6, 18, 0]
            block_table = torch.tensor([
                [3, 11, 0, 27],
                [5, 0, 0, 0],
                [19, 2, 14, 0],
                [0, 0, 0, 0],
            ], dtype=torch.int32)
            decode_lens = torch.tensor([1, 1, 1, 1], dtype=torch.int32)
            seq_lens = torch.tensor([[29], [6], [18], [0]], dtype=torch.int32)
            requires_padding = False
            num_toks = 4
            expected_per_tok = [(0, 29), (1, 6), (2, 18), (3, 0)]
        elif mode == "spec_n3":
            # 3 requests x 3 speculative tokens each = 9 decode tokens
            block_table = torch.tensor([
                [4, 9, 12, 20],
                [7, 15, 0, 0],
                [1, 6, 18, 25],
            ], dtype=torch.int32)
            decode_lens = torch.tensor([3, 3, 3], dtype=torch.int32)
            seq_lens = torch.tensor([[26, 27, 28], [7, 8, 9], [29, 30, 31]], dtype=torch.int32)
            requires_padding = False
            num_toks = 9
            expected_per_tok = [
                (0, 26), (0, 27), (0, 28),
                (1, 7), (1, 8), (1, 9),
                (2, 29), (2, 30), (2, 31),
            ]
        else:
            # Ragged batch: decode_lens = [1, 3, 2] -> 6 tokens total, requires_padding=True
            block_table = torch.tensor([
                [2, 8, 13, 0],
                [6, 10, 21, 29],
                [17, 22, 0, 0],
            ], dtype=torch.int32)
            decode_lens = torch.tensor([1, 3, 2], dtype=torch.int32)
            seq_lens = torch.tensor([[19, 0, 0], [25, 26, 27], [11, 12, 0]], dtype=torch.int32)
            requires_padding = True
            num_toks = 6
            expected_per_tok = [(0, 19), (1, 25), (1, 26), (1, 27), (2, 11), (2, 12)]

        q = torch.randn((num_toks, H, D), generator=gen, dtype=torch.bfloat16)
        w = torch.randn((num_toks, H), generator=gen, dtype=torch.float32) * 0.25
        # Write new keys for first 2 slots via slot_mapping (with a -1 padding slot too)
        k_new = torch.randn((num_toks, D), generator=gen, dtype=torch.bfloat16)
        slots = torch.full((num_toks,), -1, dtype=torch.int64)
        slots[0] = int(block_table[0, 0]) * block_size + 0

        decode_meta = SimpleNamespace(
            block_table=block_table,
            seq_lens=seq_lens,
            decode_lens=decode_lens,
            requires_padding=requires_padding,
        )
        meta = SimpleNamespace(
            slot_mapping=slots,
            prefill=None,
            num_decodes=decode_lens.shape[0],
            num_decode_tokens=num_toks,
            decode=decode_meta,
        )
        topk_buf = torch.full((num_toks + 2, topk), -77, dtype=torch.int32)
        amp.ampere_sparse_attn_indexer_impl(
            torch.empty((num_toks, 1)), "idx_dec", kv_cache, q, k_new, w, topk, topk_buf,
            attn_metadata_override={"idx_dec": meta},
            max_logits_bytes=max_logits_bytes,
        )

        # Build ground-truth dense K sequence for each request from kv_cache after write
        for t_idx, (req_b, eff_len) in enumerate(expected_per_tok):
            if eff_len == 0:
                assert topk_buf[t_idx].tolist() == [-1] * topk
                continue
            k_seq = torch.stack([
                kv_cache[int(block_table[req_b, p // block_size]), p % block_size]
                for p in range(eff_len)
            ], dim=0)
            ref_scores = _ref_mqa_scores_fp64(q[t_idx : t_idx + 1], k_seq, w[t_idx : t_idx + 1])[0]
            _assert_topk_exact(topk_buf[t_idx], ref_scores, valid_len=eff_len, topk=topk)

    def test_ampere_mixed_decode_and_prefill_plus_custom_op_registration(self):
        """Mixed decode + prefill in one step (vLLM V1 chunked prefill) AND custom op schema registration."""
        H, D, block_size, topk = 4, 32, 8, 8
        gen = torch.Generator().manual_seed(3030)
        kv_cache = torch.randn((16, block_size, D), generator=gen, dtype=torch.bfloat16)

        # Batch: 2 decode tokens (req0 len=15, req1 len=5) followed by 1 prefill req of 6 tokens (req2 len=6)
        num_dec, pre_len = 2, 6
        total_toks = num_dec + pre_len
        q = torch.randn((total_toks, H, D), generator=gen, dtype=torch.bfloat16)
        k = torch.randn((total_toks, D), generator=gen, dtype=torch.bfloat16)
        w = torch.randn((total_toks, H), generator=gen, dtype=torch.float32) * 0.3

        bt_dec = torch.tensor([[1, 4], [7, 0]], dtype=torch.int32)
        bt_pre = torch.tensor([[11]], dtype=torch.int32)
        slot_mapping = torch.tensor(
            [4 * block_size + 6, 7 * block_size + 4] + [11 * block_size + i for i in range(pre_len)],
            dtype=torch.int64,
        )
        chunk = SimpleNamespace(
            token_start=num_dec,
            token_end=total_toks,
            local_total_seq_lens=pre_len,
            max_seqlen_k=pre_len,
            block_table=bt_pre,
            local_cu_seq_lens=torch.tensor([0, pre_len], dtype=torch.int32),
            cu_seqlen_ks=torch.zeros(pre_len, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(1, pre_len + 1, dtype=torch.int32),
            skip_kv_gather=False,
        )
        decode_meta = SimpleNamespace(
            block_table=bt_dec,
            seq_lens=torch.tensor([[15], [5]], dtype=torch.int32),
            decode_lens=torch.tensor([1, 1], dtype=torch.int32),
            requires_padding=False,
        )
        meta = SimpleNamespace(
            slot_mapping=slot_mapping,
            prefill=SimpleNamespace(chunks=[chunk], shardq_gather_indices=None),
            num_decodes=2,
            num_decode_tokens=num_dec,
            decode=decode_meta,
        )
        topk_buf = torch.full((total_toks, topk), -55, dtype=torch.int32)
        amp.ampere_sparse_attn_indexer_impl(
            torch.empty((total_toks, 1)), "mix", kv_cache, q, k, w, topk, topk_buf,
            attn_metadata_override={"mix": meta},
        )

        # Verify decode rows [0, 1]
        for b, eff_len in ((0, 15), (1, 5)):
            k_seq = torch.stack([kv_cache[int(bt_dec[b, p // block_size]), p % block_size] for p in range(eff_len)])
            ref_scores = _ref_mqa_scores_fp64(q[b : b + 1], k_seq, w[b : b + 1])[0]
            _assert_topk_exact(topk_buf[b], ref_scores, valid_len=eff_len, topk=topk)
        # Verify prefill rows [2..7]
        ref_pre = _ref_mqa_scores_fp64(q[num_dec:], k[num_dec:], w[num_dec:])
        for i in range(pre_len):
            _assert_topk_exact(topk_buf[num_dec + i], ref_pre[i], valid_len=i + 1, topk=topk)

        # Verify vLLM custom op registration succeeds cleanly (torch.compile compatibility)
        op = amp._ensure_custom_op()
        assert op is not None
        assert hasattr(torch.ops.vllm, "kaillm_ampere_sparse_attn_indexer")

    def test_ampere_real_fork_cudagraph_splitting_and_breakable_decorator(self, monkeypatch):
        """Regression against the real Mistral fork: KimiK3IndexerMetadataBuilder.get_cudagraph_support returns
        AttentionCGSupport.NEVER on Ampere (unchanged on Hopper/Blackwell), CompilationConfig._attention_ops /
        set_splitting_ops_for_v1 include vllm::kaillm_ampere_sparse_attn_indexer, and _custom_op_entry is wrapped
        with @eager_break_during_capture."""
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
        from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerMetadataBuilder
        from vllm.platforms import current_platform
        from vllm.v1.attention.backend import AttentionCGSupport
        from vllm.v1.attention.backends.mla import indexer as real_mla_indexer
        from vllm_gguf_plugin.mistral5 import runtime_patches as real_rp

        # 1. Verify _custom_op_entry is decorated with @eager_break_during_capture
        assert hasattr(amp._custom_op_entry, "__wrapped__")
        assert amp._custom_op_entry.__qualname__ == "_custom_op_entry"
        # Verify BreakableCUDAGraphCapture interception hook is wired in the wrapper closure
        closure_objs = [c.cell_contents for c in (amp._custom_op_entry.__closure__ or ())]
        assert any(callable(obj) and getattr(obj, "__name__", "") == "_custom_op_entry" for obj in closure_objs)
        assert BreakableCUDAGraphCapture is not None

        # 2. Verify real fork KimiK3IndexerMetadataBuilder & CompilationConfig on mocked sm_86 vs sm_120
        from vllm.models.mistral.mistral_large5.nvidia import indexer as real_ml5_indexer
        from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as real_ml5_sparse_mqa
        orig_attn_ops = list(CompilationConfig._attention_ops)
        orig_cg = real_mla_indexer.DeepseekV32IndexerMetadataBuilder.get_cudagraph_support
        orig_has_dg = real_mla_indexer.has_deep_gemm
        orig_cache_row = real_ml5_indexer.indexer_cache_row
        orig_sparse_op = real_ml5_indexer.SparseAttnIndexer
        orig_idx_init = real_ml5_indexer.MistralLarge5Indexer.__init__
        orig_smqa_init = real_ml5_sparse_mqa.SparseMQAImpl.__init__
        orig_smqa_cc = real_ml5_sparse_mqa.MistralSparseMQABackend.supports_compute_capability
        orig_installed = real_rp._INSTALLED
        orig_applied = dict(real_rp.APPLIED)
        orig_used = dict(real_rp.USED)
        cap_holder = [Capability(8, 6)]
        try:
            monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
            monkeypatch.setattr(current_platform, "get_device_capability", lambda: cap_holder[0])
            monkeypatch.setattr(current_platform, "is_device_capability_family", lambda fam: cap_holder[0].major * 10 == fam)

            # Force clean install on sm_86
            real_rp._INSTALLED = False
            real_rp.APPLIED.clear()
            real_rp.USED.clear()
            applied = real_rp.install(force=True)
            assert "ampere_dsa_indexer" in applied

            # KimiK3IndexerMetadataBuilder inherits DeepseekV32IndexerMetadataBuilder.get_cudagraph_support
            fake_vllm_cfg = SimpleNamespace(
                speculative_config=None,
                num_speculative_tokens=0,
                model_config=SimpleNamespace(architectures=["MistralLarge5ForCausalLM"]),
            )
            assert KimiK3IndexerMetadataBuilder.get_cudagraph_support(fake_vllm_cfg, None) == AttentionCGSupport.NEVER
            assert real_mla_indexer.has_deep_gemm() is False

            # CompilationConfig._attention_ops and set_splitting_ops_for_v1 include our Ampere custom op
            assert amp.AMPERE_INDEXER_OP_NAME in CompilationConfig._attention_ops
            cc = CompilationConfig(mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=CUDAGraphMode.PIECEWISE)
            cc.set_splitting_ops_for_v1("naive")
            assert cc.splitting_ops is not None
            assert amp.AMPERE_INDEXER_OP_NAME in cc.splitting_ops

            # Already-populated splitting_ops also receives the Ampere op via register_ampere_splitting_op
            cc_existing = SimpleNamespace(splitting_ops=["vllm::sparse_attn_indexer"])
            assert amp.register_ampere_splitting_op(cc_existing) is True
            assert amp.AMPERE_INDEXER_OP_NAME in cc_existing.splitting_ops

            # Switching capability to sm_120 (Blackwell) delegates to original behavior (UNIFORM_BATCH / ALWAYS)
            cap_holder[0] = Capability(12, 0)
            assert KimiK3IndexerMetadataBuilder.get_cudagraph_support(fake_vllm_cfg, None) != AttentionCGSupport.NEVER
        finally:
            CompilationConfig._attention_ops[:] = orig_attn_ops
            real_mla_indexer.DeepseekV32IndexerMetadataBuilder.get_cudagraph_support = orig_cg
            real_mla_indexer.has_deep_gemm = orig_has_dg
            real_ml5_indexer.indexer_cache_row = orig_cache_row
            real_ml5_indexer.SparseAttnIndexer = orig_sparse_op
            real_ml5_indexer.MistralLarge5Indexer.__init__ = orig_idx_init
            real_ml5_sparse_mqa.SparseMQAImpl.__init__ = orig_smqa_init
            real_ml5_sparse_mqa.MistralSparseMQABackend.supports_compute_capability = orig_smqa_cc
            real_rp._INSTALLED = orig_installed
            real_rp.APPLIED.clear()
            real_rp.APPLIED.update(orig_applied)
            real_rp.USED.clear()
            real_rp.USED.update(orig_used)
