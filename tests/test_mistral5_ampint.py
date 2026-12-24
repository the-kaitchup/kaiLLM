# SPDX-License-Identifier: Apache-2.0
"""CPU unit & integration tests for JakeATX/llamAmpere ATX-AI4 Mistral 5 support (`ampint_view.py`).

Run safely without touching GPU:
    CUDA_VISIBLE_DEVICES="" pytest tests/test_mistral5_ampint.py
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader")]

from vllm_gguf_plugin.inkling.ggml_types import dequantize as dequantize_new  # noqa: E402
from vllm_gguf_plugin.mistral5 import ampint_view as av  # noqa: E402
from vllm_gguf_plugin.mistral5 import nemochonk_view as nv  # noqa: E402


# ====================================================================================================
# Independent scalar reference decoders (direct translation of JakeATX/llamAmpere C headers)
# ====================================================================================================


def _ref_fwht_1d(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32, copy=True)
    n = int(y.size)
    h = 1
    while h < n:
        for i in range(0, n, 2 * h):
            for j in range(i, i + h):
                a, b = float(y[j]), float(y[j + h])
                y[j] = np.float32(a + b)
                y[j + h] = np.float32(a - b)
        h <<= 1
    return y


def _ref_sign_neg(i: int) -> int:
    return (av.AI4_SIGN_BITS[i >> 5] >> (i & 31)) & 1


def _ref_unrotate_row(row: np.ndarray, rb: int | None = None) -> np.ndarray:
    k = int(row.size)
    if rb is None:
        rb = 256 if k % 256 == 0 else 128
    norm = np.float32(1.0 / 16.0) if rb == 256 else np.float32(0.08838834764831845)
    out = np.empty_like(row, dtype=np.float32)
    for b0 in range(0, k, rb):
        blk = _ref_fwht_1d(row[b0 : b0 + rb])
        for i in range(rb):
            s = -norm if _ref_sign_neg(i) else norm
            out[b0 + i] = np.float32(blk[i] * s)
    return out


def _ref_1mad_level(state: int, mult: int) -> int:
    x = (int(state) * int(mult)) & 0xFFFFFFFF
    b = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
    return ((b + 2) >> 2) - 128


def _ref_dequant_ait_u_scalar(raw: np.ndarray, M: int, K: int, k: int, mult: int) -> np.ndarray:
    ub = 32 + 256 * k
    tw = 4 * k
    nb = 128 * k
    out = np.zeros((M, K), dtype=np.float32)
    sb = (K // 128) * ub
    for g in range(M // 16):
        slab = raw[g * sb : (g + 1) * sb]
        for u in range(K // 128):
            blk = slab[u * ub : (u + 1) * ub]
            dh = blk[:32].view(np.float16).astype(np.float32)
            wd = blk[32:].view(np.uint32)
            for ct in range(16):
                tile = wd[ct * tw : (ct + 1) * tw]
                for n in range(128):
                    b0 = k * n + k - 16
                    if b0 < 0:
                        b0 += nb
                    wi, sh = b0 >> 5, b0 & 31
                    c = (int(tile[wi]) << 32) | int(tile[(wi + 1) % tw])
                    st = (c >> (48 - sh)) & 0xFFFF
                    r = n // 8
                    kk = u * 128 + ct * 8 + (n % 8)
                    out[g * 16 + r, kk] = np.float32(dh[r] * float(_ref_1mad_level(st, mult)))
        for r in range(16):
            out[g * 16 + r] = _ref_unrotate_row(out[g * 16 + r])
    return out


def _ref_dequant_ait_u2_scalar(raw: np.ndarray, M: int, K: int, k: int, units: int, mult: int) -> np.ndarray:
    bb = 32 + units * 256 * k
    tw = 4 * k
    nb = 128 * k
    bk = 128 * units
    out = np.zeros((M, K), dtype=np.float32)
    sb = (K // bk) * bb
    for g in range(M // 16):
        slab = raw[g * sb : (g + 1) * sb]
        for b in range(K // bk):
            blk = slab[b * bb : (b + 1) * bb]
            dh = blk[:32].view(np.float16).astype(np.float32)
            for u in range(units):
                wd = blk[32 + u * 256 * k : 32 + (u + 1) * 256 * k].view(np.uint32)
                for ct in range(16):
                    tile = wd[ct * tw : (ct + 1) * tw]
                    for n in range(128):
                        b0 = k * n + k - 16
                        if b0 < 0:
                            b0 += nb
                        wi, sh = b0 >> 5, b0 & 31
                        c = (int(tile[wi]) << 32) | int(tile[(wi + 1) % tw])
                        st = (c >> (48 - sh)) & 0xFFFF
                        r = n // 8
                        kk = b * bk + u * 128 + ct * 8 + (n % 8)
                        out[g * 16 + r, kk] = np.float32(dh[r] * float(_ref_1mad_level(st, mult)))
        for r in range(16):
            out[g * 16 + r] = _ref_unrotate_row(out[g * 16 + r])
    return out


def _ref_dequant_ai65nl_scalar(raw: np.ndarray, M: int, K: int) -> np.ndarray:
    out = np.zeros((M, K), dtype=np.float32)
    sb = (K // 128) * 1696
    for g in range(M // 16):
        slab = raw[g * sb : (g + 1) * sb]
        for u in range(K // 128):
            unit = slab[u * 1696 : (u + 1) * 1696]
            if u & 1:
                dh = unit[:32].view(np.float16).astype(np.float32)
                words = unit[32:1696].view(np.uint32)
            else:
                words = unit[:1664].view(np.uint32)
                dh = unit[1664:1696].view(np.float16).astype(np.float32)
            for r in range(16):
                dr = float(dh[r])
                for h in range(2):
                    for p in range(32):
                        bpos = p * 13
                        wi, sh = bpos >> 5, bpos & 31
                        code = int(words[(h * 13 + wi) * 16 + r]) >> sh
                        if sh + 13 > 32:
                            code |= int(words[(h * 13 + wi + 1) * 16 + r]) << (32 - sh)
                        code &= 0x1FFF
                        u11 = code & 0x7FF
                        if u11 < 2025:
                            m1, m0 = divmod(u11, 45)
                            a0, a1 = av.AI65NL_MAG45[m0], av.AI65NL_MAG45[m1]
                        elif u11 < 2036:
                            a0, a1 = 127, av.AI65NL_BONUS11[u11 - 2025]
                        elif u11 < 2047:
                            a0, a1 = av.AI65NL_BONUS11[u11 - 2036], 127
                        else:
                            a0, a1 = 127, 127
                        q0 = -a0 if (code & 0x800) else a0
                        q1 = -a1 if (code & 0x1000) else a1
                        out[g * 16 + r, u * 128 + h * 64 + 2 * p] = np.float32(dr * q0)
                        out[g * 16 + r, u * 128 + h * 64 + 2 * p + 1] = np.float32(dr * q1)
        for r in range(16):
            out[g * 16 + r] = _ref_unrotate_row(out[g * 16 + r])
    return out


def _ref_dequant_ai8h_scalar(raw: np.ndarray, M: int, K: int) -> np.ndarray:
    out = np.zeros((M, K), dtype=np.float32)
    sb = (K // 128) * 2112
    rb = 256 if K % 256 == 0 else 128
    ups = rb // 128
    for g in range(M // 16):
        slab = raw[g * sb : (g + 1) * sb]
        for u in range(K // 128):
            unit = slab[u * 2112 : (u + 1) * 2112]
            ds = unit[:64].view(np.uint32)
            q = unit[64:].view(np.int8)
            for r in range(16):
                d_top = float(np.uint16(ds[r] & 0xFFFF).view(np.float16))
                if d_top == 0.0:
                    continue
                for k16 in range(8):
                    j = k16 >> 1
                    m_j = int((ds[r] >> (16 + 4 * j)) & 0xF) + 1
                    d_sub = np.float32(d_top * (float(m_j) * 0.0625))
                    q_off = (k16 * 16 + r) * 16
                    for k_in in range(16):
                        out[g * 16 + r, u * 128 + k16 * 16 + k_in] = np.float32(d_sub * float(q[q_off + k_in]))
        for r in range(16):
            for b0 in range(0, K, rb):
                u_base = b0 // 128
                nz = False
                for su in range(ups):
                    ds = slab[(u_base + su) * 2112 : (u_base + su) * 2112 + 64].view(np.uint32)
                    if (int(ds[r]) & 0x7FFF) != 0:
                        nz = True
                        break
                if nz:
                    out[g * 16 + r, b0 : b0 + rb] = _ref_unrotate_row(out[g * 16 + r, b0 : b0 + rb], rb=rb)
    return out


def _ref_dequant_aif25_v3_scalar(raw: np.ndarray, M: int, K: int, span: int = 256) -> np.ndarray:
    sc_n = span // 128
    blk_b = 32 + sc_n * 640
    out = np.zeros((M, K), dtype=np.float32)
    sb = (K // span) * blk_b

    def funnel_r(lo: int, hi: int, sh: int) -> int:
        if sh == 0:
            return lo & 0xFFFFFFFF
        return ((lo >> sh) | (hi << (32 - sh))) & 0xFFFFFFFF

    for g in range(M // 16):
        slab = raw[g * sb : (g + 1) * sb]
        for sp in range(K // span):
            blk = slab[sp * blk_b : (sp + 1) * blk_b]
            dh = blk[:32].view(np.float16).astype(np.float32)
            for r in range(16):
                d = float(dh[r])
                if d == 0.0:
                    continue
                for ch in range(sc_n):
                    rp = blk[32 + ch * 640 + r * 40 : 32 + ch * 640 + (r + 1) * 40].view(np.uint32)
                    for t in range(4):
                        sh0 = 16 if (t & 1) else 0
                        wb = (t * 5) >> 1
                        wa, w1, wc, wd = int(rp[wb]), int(rp[wb + 1]), int(rp[wb + 2]), int(rp[0 if wb + 3 == 10 else wb + 3])
                        u0 = funnel_r(wa, w1, sh0)
                        u1 = funnel_r(w1, wc, sh0)
                        u2 = funnel_r(wc, wd, sh0)
                        fs = (u0, funnel_r(u0, u1, 20), funnel_r(u1, u2, 8), funnel_r(u1, u2, 28))
                        for kg in range(4):
                            fw = fs[kg]
                            for j in range(4):
                                s = (fw >> (5 * j)) & 0xFFFF
                                p = (s * av.AIF25_V3_IH3_MUL) & 0xFFFFFFFF
                                b3, b2, b1 = (p >> 24) & 0xFF, (p >> 16) & 0xFF, (p >> 8) & 0xFF
                                lv0 = (b3 & 15) + (b3 >> 4) + (b1 & 15)
                                lv1 = (b2 & 15) + (b2 >> 4) + (b1 >> 4)
                                h = j >> 1
                                q = j & 1
                                c0 = sp * span + ch * 128 + kg * 32 + h * 16 + t * 4 + q * 2
                                out[g * 16 + r, c0] = np.float32(d * (float(lv0) - 22.5))
                                out[g * 16 + r, c0 + 1] = np.float32(d * (float(lv1) - 22.5))
        for r in range(16):
            out[g * 16 + r] = _ref_unrotate_row(out[g * 16 + r], rb=span)
    return out


def _rand_valid_f16_u16(rng: np.random.Generator, n: int) -> np.ndarray:
    vals = rng.normal(0.0, 0.25, size=n).astype(np.float16)
    if n >= 1:
        vals[0] = np.float16(0.0)
    if n >= 2:
        vals[1] = np.float16(-0.0)
    if n >= 3:
        vals[2] = np.uint16(0x0001).view(np.float16)  # smallest positive subnormal
    if n >= 4:
        vals[3] = np.uint16(0x83FF).view(np.float16)  # largest negative subnormal
    return vals.view(np.uint16)


# ====================================================================================================
# Minimal binary GGUF v3 writer supporting arbitrary custom GGML tensor type IDs
# ====================================================================================================


def _write_custom_gguf(
    path: Path,
    kvs: list[tuple[str, int, object]],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    *,
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 file with arbitrary custom tensor type IDs."""
    buf = bytearray()

    def write_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    def write_val(vt: int, val: object) -> None:
        if vt == 8:
            write_str(str(val))
        elif vt == 9:
            et, items = val  # type: ignore[misc]
            buf.extend(struct.pack("<IQ", int(et), len(items)))
            for it in items:
                write_val(int(et), it)
        else:
            fmt, _ = av._GGUF_SCALAR_FMTS[vt]
            buf.extend(struct.pack(fmt, val))

    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, val in kvs:
        write_str(k)
        buf.extend(struct.pack("<I", vt))
        write_val(vt, val)

    # Compute aligned tensor payload offsets
    offsets: list[int] = []
    cur = 0
    for _, _, _, raw in tensors:
        cur = ((cur + alignment - 1) // alignment) * alignment
        offsets.append(cur)
        cur += len(raw)

    for (name, ne, qtype, _), off in zip(tensors, offsets):
        write_str(name)
        buf.extend(struct.pack("<I", len(ne)))
        for d in ne:
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", int(qtype), int(off)))

    pad0 = ((len(buf) + alignment - 1) // alignment) * alignment - len(buf)
    buf.extend(b"\x00" * pad0)
    data_start = len(buf)
    for (_, _, _, raw), off in zip(tensors, offsets):
        need = (data_start + off) - len(buf)
        if need > 0:
            buf.extend(b"\x00" * need)
        buf.extend(raw)

    path.write_bytes(bytes(buf))
    return path


def _make_mini_ampint_gguf(
    tmp_path: Path,
    *,
    filename: str = "mini_ampint.gguf",
    bad_ait_version: bool = False,
    bad_ait_mult: bool = False,
) -> tuple[Path, dict]:
    """Create a complete synthetic 3-block (2 trunk + 1 MTP) ATX-AI4 nemochonk GGUF + matching params.json.

    Block 0: GDP recurrent + dense FFN (`AIT5_U` up, `AIT4_U2_512` down, `AI65NL` attention)
    Block 1: DSA sparse attn + hot/cold MoE (`MXFP4` hot + `AIF25_V3` cold + `I16` perm, `F32` router)
    Block 2: MTP nextn layer (`blk.2.*` — must be skipped cleanly!)
    """
    rng = np.random.default_rng(2026)

    D = 512      # embedding_length (divisible by 512 for AIT4_U2_512 and 256 for AIF25_V3)
    F_dense = 512
    L = 256      # moe_latent_size (divisible by 256 for AIF25_V3)
    F_exp = 256  # expert_feed_forward_length (divisible by 256 for AIF25_V3)
    E = 8        # total experts (5 hot MXFP4 + 3 cold AIF25_V3)
    N_HOT, N_COLD = 5, 3
    V = 32       # vocab_size (divisible by 16 for AI8H output.weight)

    # GDP geometry: H=4, qk_head_dim=128 -> qd=512, kd=1536, vd=768, od=256 (all multiples of 16!)
    H_gdp = 4
    K_gdp = 128
    V_gdp = 64
    HH = 3
    qd = H_gdp * K_gdp          # 512
    kd = H_gdp * HH * K_gdp     # 1536
    vd = H_gdp * HH * V_gdp     # 768
    od = H_gdp * V_gdp          # 256

    # DSA geometry: n_heads=4, head_dim=128 -> q/out=512, kv=128
    n_heads = 4
    head_dim = 128
    idx_heads = 4
    idx_dim = 64

    params = {
        "dim": D,
        "n_layers": 4,
        "head_dim": head_dim,
        "hidden_dim": F_dense,
        "n_heads": n_heads,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": V,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "hybrid_layer_pattern": "M-*E",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "dsa": {"topk": 16, "n_heads": idx_heads, "head_dim": idx_dim, "norm_eps": 1e-6, "sharing": "off,full"},
        "gdp": {
            "n_qk_heads": H_gdp,
            "n_v_heads": H_gdp,
            "qk_head_dim": K_gdp,
            "v_head_dim": V_gdp,
            "conv_kernel_size": 4,
            "num_householder": HH,
        },
        "moe": {
            "num_experts": E,
            "num_experts_per_tok": 4,
            "routed_scale": 3.16,
            "expert_hidden_dim": F_exp,
            "expert_latent_dim": L,
            "num_shared_experts": 1,
            "router_bias_space": "score",
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    }

    kvs: list[tuple[str, int, object]] = [
        ("general.architecture", 8, "nemochonk"),
        ("nemochonk.block_count", 4, 3),            # 2 trunk + 1 MTP
        ("nemochonk.nextn_predict_layers", 4, 1),
        ("nemochonk.embedding_length", 4, D),
        ("nemochonk.vocab_size", 4, V),
        ("nemochonk.feed_forward_length", 9, (5, [F_dense, 0, 0])),
        ("nemochonk.expert_feed_forward_length", 9, (5, [0, F_exp, F_exp])),
        ("nemochonk.attention.head_count", 4, n_heads),
        ("nemochonk.attention.head_count_kv", 9, (5, [0, 1, 1])),
        ("nemochonk.attention.key_length", 4, head_dim),
        ("nemochonk.attention.value_length", 4, head_dim),
        ("nemochonk.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("nemochonk.attention.layer_norm_epsilon", 6, 1e-6),
        ("nemochonk.attention.indexer.head_count", 4, idx_heads),
        ("nemochonk.attention.indexer.key_length", 4, idx_dim),
        ("nemochonk.attention.indexer.top_k", 4, 16),
        ("nemochonk.ssm.conv_kernel", 4, 4),
        ("nemochonk.ssm.group_count", 4, H_gdp),
        ("nemochonk.ssm.state_size", 4, K_gdp),
        ("nemochonk.ssm.time_step_rank", 4, H_gdp),
        ("nemochonk.ssm.inner_size", 4, H_gdp * V_gdp),
        ("nemochonk.hyper_connection.count", 4, 3),
        ("nemochonk.expert_count", 4, E),
        ("nemochonk.expert_used_count", 4, 4),
        ("nemochonk.expert_shared_count", 4, 1),
        ("nemochonk.expert_weights_scale", 6, 3.16),
        ("nemochonk.expert_weights_norm", 7, True),
        ("nemochonk.expert_gating_func", 4, 2),
        ("nemochonk.moe_latent_size", 4, L),
        ("nemochonk.router_bias_space", 8, "score"),
        ("ait.format_version", 4, 1 if bad_ait_version else av.AIT_FORMAT_VERSION),
        ("ait.multiplier.114", 4, 0x12345678 if bad_ait_mult else av.AIT_MUL_4),
    ]

    def f32_bytes(arr: np.ndarray) -> bytes:
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()

    def bf16_bytes(rows: int, cols: int) -> bytes:
        w = torch.randn((rows, cols), dtype=torch.bfloat16)
        return w.view(torch.uint16).numpy().tobytes()

    def q8_0_bytes(rows: int, cols: int) -> bytes:
        n_blks = cols // 32
        b = np.empty((rows, n_blks, 34), dtype=np.uint8)
        sc = _rand_valid_f16_u16(rng, rows * n_blks).reshape(rows, n_blks, 1)
        b[:, :, :2] = sc.view(np.uint8)
        b[:, :, 2:] = rng.integers(-127, 128, size=(rows, n_blks, 32), dtype=np.int8).view(np.uint8)
        return b.tobytes()

    def mxfp4_bytes(n_exp: int, rows: int, cols: int) -> bytes:
        n_blks = cols // 32
        b = np.empty((n_exp, rows, n_blks, 17), dtype=np.uint8)
        b[:, :, :, 0] = rng.integers(120, 129, size=(n_exp, rows, n_blks), dtype=np.uint8)
        b[:, :, :, 1:] = rng.integers(0, 256, size=(n_exp, rows, n_blks, 16), dtype=np.uint8)
        return b.tobytes()

    def ampint_slab_bytes(qtype: int, rows: int, cols: int, n_exp: int = 1) -> bytes:
        sb = av.ampint_slab_nbytes(qtype, cols)
        raw = rng.integers(0, 256, size=(n_exp, rows // 16, sb), dtype=np.uint8)
        if qtype in av.AIT_U_PARAMS:
            ub = 32 + 256 * av.AIT_U_PARAMS[qtype][0]
            u = raw.reshape(n_exp, rows // 16, cols // 128, ub)
            u[:, :, :, :32] = _rand_valid_f16_u16(rng, n_exp * (rows // 16) * (cols // 128) * 16).reshape(
                n_exp, rows // 16, cols // 128, 16
            ).view(np.uint8)
        elif qtype in av.AIT_U2_512_PARAMS:
            rate, units, _ = av.AIT_U2_512_PARAMS[qtype]
            bb = 32 + units * 256 * rate
            b = raw.reshape(n_exp, rows // 16, cols // (128 * units), bb)
            b[:, :, :, :32] = _rand_valid_f16_u16(rng, n_exp * (rows // 16) * (cols // (128 * units)) * 16).reshape(
                n_exp, rows // 16, cols // (128 * units), 16
            ).view(np.uint8)
        elif qtype == av.GGML_TYPE_AI65NL:
            u = raw.reshape(n_exp, rows // 16, cols // 128, 1696)
            for ui in range(cols // 128):
                sc = _rand_valid_f16_u16(rng, n_exp * (rows // 16) * 16).reshape(n_exp, rows // 16, 16).view(np.uint8)
                if ui % 2 == 0:
                    u[:, :, ui, 1664:1696] = sc
                else:
                    u[:, :, ui, :32] = sc
        elif qtype == av.GGML_TYPE_AI8H:
            u = raw.reshape(n_exp, rows // 16, cols // 128, 2112)
            qp = u[:, :, :, 64:].view(np.int8)
            qp[qp == -128] = 0
            ds_u16 = u[:, :, :, :64].view(np.uint16)
            ds_u16[:, :, :, 0::2] = _rand_valid_f16_u16(rng, n_exp * (rows // 16) * (cols // 128) * 16).reshape(
                n_exp, rows // 16, cols // 128, 16
            )
        elif qtype in av.AIF25_V3_SPANS:
            span = av.AIF25_V3_SPANS[qtype]
            blk_b = 1312 if span == 256 else 672
            b = raw.reshape(n_exp, rows // 16, cols // span, blk_b)
            b[:, :, :, :32] = _rand_valid_f16_u16(rng, n_exp * (rows // 16) * (cols // span) * 16).reshape(
                n_exp, rows // 16, cols // span, 16
            ).view(np.uint8)
        return raw.tobytes()

    def hc_read() -> bytes:
        return f32_bytes(np.array([0.25, 0.5, 0.75], dtype=np.float32))

    def hc_write() -> bytes:
        return f32_bytes(np.array([0.5, 1.0, 1.5], dtype=np.float32))

    def hc_mix() -> bytes:
        return f32_bytes(np.diag(np.array([0.92, 0.95, 0.98], dtype=np.float32)))

    # Hot/cold perm for blk.1: interleave hot (0..4) and cold (0..2) across orig experts 0..7
    perm_u16 = np.array(
        [
            0,                        # e=0 -> hot 0
            av.MOE_BUCKET_COLD_BIT | 1,  # e=1 -> cold 1
            3,                        # e=2 -> hot 3
            av.MOE_BUCKET_COLD_BIT | 0,  # e=3 -> cold 0
            1,                        # e=4 -> hot 1
            4,                        # e=5 -> hot 4
            av.MOE_BUCKET_COLD_BIT | 2,  # e=6 -> cold 2
            2,                        # e=7 -> hot 2
        ],
        dtype=np.uint16,
    )

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        # Globals
        ("token_embd.weight", (D, V), av.GGML_TYPE_Q8_0, q8_0_bytes(V, D)),
        ("output_norm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("output.weight", (D, V), av.GGML_TYPE_AI8H, ampint_slab_bytes(av.GGML_TYPE_AI8H, V, D)),
        ("hc_head_read.weight", (3,), av.GGML_TYPE_F32, hc_read()),
        # Block 0: GDP + dense FFN
        ("blk.0.attn_norm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.0.hc_attn_read.weight", (3,), av.GGML_TYPE_F32, hc_read()),
        ("blk.0.hc_attn_write.weight", (3,), av.GGML_TYPE_F32, hc_write()),
        ("blk.0.hc_attn_mix.weight", (3, 3), av.GGML_TYPE_F32, hc_mix()),
        ("blk.0.attn_q.weight", (D, qd), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, qd, D)),
        ("blk.0.attn_k.weight", (D, kd), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, kd, D)),
        ("blk.0.attn_v.weight", (D, vd), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, vd, D)),
        ("blk.0.attn_gate.weight", (D, od), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, od, D)),
        ("blk.0.attn_output.weight", (od, D), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, D, od)),
        ("blk.0.ssm_alpha.weight", (D, H_gdp), av.GGML_TYPE_BF16, bf16_bytes(H_gdp, D)),
        ("blk.0.ssm_beta.weight", (D, H_gdp * HH), av.GGML_TYPE_BF16, bf16_bytes(H_gdp * HH, D)),
        ("blk.0.ssm_conv1d.weight", (4, qd + kd + vd), av.GGML_TYPE_F32, f32_bytes(rng.normal(size=(qd + kd + vd, 4)))),
        ("blk.0.ssm_a.weight", (H_gdp,), av.GGML_TYPE_F32, f32_bytes(-np.exp(np.linspace(-2.0, -0.5, H_gdp)))),
        ("blk.0.ssm_dt.bias", (H_gdp,), av.GGML_TYPE_F32, f32_bytes(np.zeros(H_gdp))),
        ("blk.0.ssm_norm.weight", (od,), av.GGML_TYPE_F32, f32_bytes(np.ones(od))),
        ("blk.0.ffn_norm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.0.hc_ffn_read.weight", (3,), av.GGML_TYPE_F32, hc_read()),
        ("blk.0.hc_ffn_write.weight", (3,), av.GGML_TYPE_F32, hc_write()),
        ("blk.0.hc_ffn_mix.weight", (3, 3), av.GGML_TYPE_F32, hc_mix()),
        ("blk.0.ffn_up.weight", (D, F_dense), av.GGML_TYPE_AIT5_U, ampint_slab_bytes(av.GGML_TYPE_AIT5_U, F_dense, D)),
        ("blk.0.ffn_down.weight", (F_dense, D), av.GGML_TYPE_AIT4_U2_512, ampint_slab_bytes(av.GGML_TYPE_AIT4_U2_512, D, F_dense)),
        # Block 1: DSA + hot/cold MoE
        ("blk.1.attn_norm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.1.hc_attn_read.weight", (3,), av.GGML_TYPE_F32, hc_read()),
        ("blk.1.hc_attn_write.weight", (3,), av.GGML_TYPE_F32, hc_write()),
        ("blk.1.hc_attn_mix.weight", (3, 3), av.GGML_TYPE_F32, hc_mix()),
        ("blk.1.attn_q.weight", (D, n_heads * head_dim), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, n_heads * head_dim, D)),
        ("blk.1.attn_k.weight", (D, head_dim), av.GGML_TYPE_BF16, bf16_bytes(head_dim, D)),
        ("blk.1.attn_v.weight", (D, head_dim), av.GGML_TYPE_BF16, bf16_bytes(head_dim, D)),
        ("blk.1.attn_output.weight", (n_heads * head_dim, D), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, D, n_heads * head_dim)),
        ("blk.1.indexer.q_norm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.1.indexer.q_norm.bias", (D,), av.GGML_TYPE_F32, f32_bytes(np.zeros(D))),
        ("blk.1.indexer.k_norm.weight", (idx_dim,), av.GGML_TYPE_F32, f32_bytes(np.ones(idx_dim))),
        ("blk.1.indexer.k_norm.bias", (idx_dim,), av.GGML_TYPE_F32, f32_bytes(np.zeros(idx_dim))),
        ("blk.1.indexer.attn_q_b.weight", (D, idx_heads * idx_dim), av.GGML_TYPE_BF16, bf16_bytes(idx_heads * idx_dim, D)),
        ("blk.1.indexer.attn_k.weight", (D, idx_dim), av.GGML_TYPE_BF16, bf16_bytes(idx_dim, D)),
        ("blk.1.indexer.proj.weight", (D, idx_heads), av.GGML_TYPE_F32, f32_bytes(rng.normal(size=(idx_heads, D)))),
        ("blk.1.ffn_norm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.1.hc_ffn_read.weight", (3,), av.GGML_TYPE_F32, hc_read()),
        ("blk.1.hc_ffn_write.weight", (3,), av.GGML_TYPE_F32, hc_write()),
        ("blk.1.hc_ffn_mix.weight", (3, 3), av.GGML_TYPE_F32, hc_mix()),
        ("blk.1.hc_moe_read.weight", (3,), av.GGML_TYPE_F32, hc_read()),
        ("blk.1.ffn_pre_exp_norm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.1.ffn_gate_inp.weight", (D, E), av.GGML_TYPE_F32, f32_bytes(rng.normal(size=(E, D)))),
        ("blk.1.exp_probs_b.bias", (E,), av.GGML_TYPE_F32, f32_bytes(np.zeros(E))),
        ("blk.1.ffn_latent_down.weight", (D, L), av.GGML_TYPE_BF16, bf16_bytes(L, D)),
        ("blk.1.ffn_routed_norm.weight", (L,), av.GGML_TYPE_F32, f32_bytes(np.ones(L))),
        ("blk.1.ffn_latent_up.weight", (L, D), av.GGML_TYPE_BF16, bf16_bytes(D, L)),
        ("blk.1.ffn_up_shexp.weight", (D, F_exp), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, F_exp, D)),
        ("blk.1.ffn_down_shexp.weight", (F_exp, D), av.GGML_TYPE_AI65NL, ampint_slab_bytes(av.GGML_TYPE_AI65NL, D, F_exp)),
        ("blk.1.ffn_exps_perm.weight", (E,), av.GGML_TYPE_I16, perm_u16.view(np.int16).tobytes()),
        ("blk.1.ffn_up_exps_hot.weight", (L, F_exp, N_HOT), av.GGML_TYPE_MXFP4, mxfp4_bytes(N_HOT, F_exp, L)),
        ("blk.1.ffn_down_exps_hot.weight", (F_exp, L, N_HOT), av.GGML_TYPE_MXFP4, mxfp4_bytes(N_HOT, L, F_exp)),
        ("blk.1.ffn_up_exps_cold.weight", (L, F_exp, N_COLD), av.GGML_TYPE_AIF25_V3, ampint_slab_bytes(av.GGML_TYPE_AIF25_V3, F_exp, L, N_COLD)),
        ("blk.1.ffn_down_exps_cold.weight", (F_exp, L, N_COLD), av.GGML_TYPE_AIF25_V3, ampint_slab_bytes(av.GGML_TYPE_AIF25_V3, L, F_exp, N_COLD)),
        # Block 2: MTP layer (must be skipped cleanly!)
        ("blk.2.nextn.enorm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.2.nextn.hnorm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.2.nextn.shared_head_norm.weight", (D,), av.GGML_TYPE_F32, f32_bytes(np.ones(D))),
        ("blk.2.nextn.eh_proj.weight", (2 * D, D), av.GGML_TYPE_Q8_0, q8_0_bytes(D, 2 * D)),
        ("blk.2.ffn_up_exps.weight", (L, F_exp, E), av.GGML_TYPE_AIF25_V3, ampint_slab_bytes(av.GGML_TYPE_AIF25_V3, F_exp, L, E)),
        ("blk.2.ffn_down_exps.weight", (F_exp, L, E), av.GGML_TYPE_AIF25_V3, ampint_slab_bytes(av.GGML_TYPE_AIF25_V3, L, F_exp, E)),
    ]

    gguf_path = _write_custom_gguf(tmp_path / filename, kvs, tensors)
    return gguf_path, params


# ====================================================================================================
# 1. Bit-exact dequantization tests across ALL 5 custom types (+ siblings + Q8_0)
# ====================================================================================================


@pytest.mark.parametrize("K", [384, 512])
def test_dequant_114_ait5_u_bit_exact(K):
    rng = np.random.default_rng(114 + K)
    M = 32
    raw = rng.integers(0, 256, size=(M // 16, K // 128, 32 + 256 * 5), dtype=np.uint8)
    raw[:, :, :32] = _rand_valid_f16_u16(rng, (M // 16) * (K // 128) * 16).reshape(M // 16, K // 128, 16).view(np.uint8)
    flat = raw.reshape(-1)
    got = av.dequantize_ampint_slabs(flat, av.GGML_TYPE_AIT5_U, M, K)
    ref = _ref_dequant_ait_u_scalar(flat, M, K, 5, av.AIT_MUL_4)
    assert float(np.abs(got - ref).max()) == 0.0
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("K", [512, 1024])
def test_dequant_130_ait4_u2_512_bit_exact(K):
    rng = np.random.default_rng(130 + K)
    M = 32
    raw = rng.integers(0, 256, size=(M // 16, K // 512, 32 + 4 * 256 * 4), dtype=np.uint8)
    raw[:, :, :32] = _rand_valid_f16_u16(rng, (M // 16) * (K // 512) * 16).reshape(M // 16, K // 512, 16).view(np.uint8)
    flat = raw.reshape(-1)
    got = av.dequantize_ampint_slabs(flat, av.GGML_TYPE_AIT4_U2_512, M, K)
    ref = _ref_dequant_ait_u2_scalar(flat, M, K, 4, 4, av.AIT_MUL_4)
    assert float(np.abs(got - ref).max()) == 0.0
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("K", [384, 512])
def test_dequant_131_ai65nl_bit_exact(K):
    rng = np.random.default_rng(131 + K)
    M = 32
    raw = rng.integers(0, 256, size=(M // 16, K // 128, 1696), dtype=np.uint8)
    for u in range(K // 128):
        sc = _rand_valid_f16_u16(rng, (M // 16) * 16).reshape(M // 16, 16).view(np.uint8)
        if u % 2 == 0:
            raw[:, u, 1664:1696] = sc
        else:
            raw[:, u, :32] = sc
    # Explicitly inject bonus u11 values (2025, 2035, 2036, 2046, 2047) with both sign bits into unit 0 & 1
    for idx, code in enumerate([0, 2024, 2025, 2035, 2036, 2046, 2047, 0x800 | 2025, 0x1800 | 2047]):
        words0 = raw[0, 0, :1664].view(np.uint32).reshape(2, 13, 16)
        words0[0, :, idx] = 0
        words0[0, 0, idx] = np.uint32(code)
    flat = raw.reshape(-1)
    got = av.dequantize_ampint_slabs(flat, av.GGML_TYPE_AI65NL, M, K)
    ref = _ref_dequant_ai65nl_scalar(flat, M, K)
    assert float(np.abs(got - ref).max()) == 0.0
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("K", [384, 512])
def test_dequant_151_ai8h_bit_exact(K):
    rng = np.random.default_rng(151 + K)
    M = 32
    raw = rng.integers(0, 256, size=(M // 16, K // 128, 2112), dtype=np.uint8)
    qp = raw[:, :, 64:].view(np.int8)
    qp[qp == -128] = 0
    ds_u16 = raw[:, :, :64].view(np.uint16)
    ds_u16[:, :, 0::2] = _rand_valid_f16_u16(rng, (M // 16) * (K // 128) * 16).reshape(M // 16, K // 128, 16)
    # Make one entire rotation block zero to test +0.0f preservation
    ds_u16[0, :, 0] = 0
    flat = raw.reshape(-1)
    got = av.dequantize_ampint_slabs(flat, av.GGML_TYPE_AI8H, M, K)
    ref = _ref_dequant_ai8h_scalar(flat, M, K)
    assert float(np.abs(got - ref).max()) == 0.0
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("qtype,span,K", [(av.GGML_TYPE_AIF25_V3, 256, 768), (av.GGML_TYPE_AIF25_V3_128, 128, 384)])
def test_dequant_155_aif25_v3_bit_exact_and_dot_equiv(qtype, span, K):
    rng = np.random.default_rng(qtype + K)
    M = 32
    blk_b = 1312 if span == 256 else 672
    raw = rng.integers(0, 256, size=(M // 16, K // span, blk_b), dtype=np.uint8)
    raw[:, :, :32] = _rand_valid_f16_u16(rng, (M // 16) * (K // span) * 16).reshape(M // 16, K // span, 16).view(np.uint8)
    flat = raw.reshape(-1)
    got = av.dequantize_ampint_slabs(flat, qtype, M, K, unrotate=True)
    ref = _ref_dequant_aif25_v3_scalar(flat, M, K, span=span)
    assert float(np.abs(got - ref).max()) == 0.0
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))

    # Orthogonality: W_orig @ x == W_rot @ R(x)
    w_rot = av.dequantize_ampint_slabs(flat, qtype, M, K, unrotate=False)
    x = rng.normal(0.0, 1.0, size=(K,)).astype(np.float32)
    x_rot = av.ai4_rotate_np(x, rb=span)
    assert float(np.abs(got @ x - w_rot @ x_rot).max()) < 1e-4


def test_chunked_multithreaded_bf16_and_q8_0_parity():
    from gguf import GGMLQuantizationType, quants

    rng = np.random.default_rng(77)
    M, K = 64, 512
    raw_131 = rng.integers(0, 256, size=(M // 16, K // 128, 1696), dtype=np.uint8)
    for u in range(K // 128):
        sc = _rand_valid_f16_u16(rng, (M // 16) * 16).reshape(M // 16, 16).view(np.uint8)
        if u % 2 == 0:
            raw_131[:, u, 1664:1696] = sc
        else:
            raw_131[:, u, :32] = sc
    w_f32 = av.dequantize_ampint_slabs(raw_131.reshape(-1), av.GGML_TYPE_AI65NL, M, K)
    w_bf16 = av.dequantize_ampint_to_bf16(raw_131.reshape(-1), av.GGML_TYPE_AI65NL, M, K, chunk_slabs=1, max_workers=4)
    assert torch.equal(w_bf16, torch.from_numpy(w_f32).to(torch.bfloat16))

    # Q8_0 exact parity against gguf-py
    raw_q8 = np.empty((16, K // 32, 34), dtype=np.uint8)
    raw_q8[:, :, :2] = _rand_valid_f16_u16(rng, 16 * (K // 32)).reshape(16, K // 32, 1).view(np.uint8)
    raw_q8[:, :, 2:] = rng.integers(-127, 128, size=(16, K // 32, 32), dtype=np.int8).view(np.uint8)
    got_q8 = av.dequantize_q8_0_rows(raw_q8.reshape(-1), 16, K)
    ref_q8 = quants.dequantize(raw_q8.reshape(16, -1), GGMLQuantizationType.Q8_0).astype(np.float32)
    assert np.array_equal(got_q8.view(np.uint32), ref_q8.view(np.uint32))


# ====================================================================================================
# 2. Hot/Cold bucket permutation validation
# ====================================================================================================


def test_decode_bucket_perm_valid_and_invalid():
    perm = np.array(
        [0, av.MOE_BUCKET_COLD_BIT | 0, 2, 1, av.MOE_BUCKET_COLD_BIT | 1],
        dtype=np.uint16,
    ).view(np.int16)
    hot_lut, cold_lut = av.decode_bucket_perm(perm, n_hot=3, n_cold=2)
    assert hot_lut.tolist() == [0, -1, 2, 1, -1]
    assert cold_lut.tolist() == [-1, 0, -1, -1, 1]

    # Duplicate hot slot -> must fail
    bad_dup = np.array([0, 0, av.MOE_BUCKET_COLD_BIT | 0], dtype=np.uint16).view(np.int16)
    with pytest.raises(ValueError, match="bijection"):
        av.decode_bucket_perm(bad_dup, n_hot=2, n_cold=1)

    # Wrong counts -> must fail
    with pytest.raises(ValueError, match="counts"):
        av.decode_bucket_perm(perm, n_hot=2, n_cold=3)


# ====================================================================================================
# 3. Synthetic ATX-AI4 GGUF View, Detection, Slicing, Row Reordering, and Hot/Cold MoE Experts
# ====================================================================================================


def test_ampint_view_detection_hparam_check_and_linears(tmp_path):
    gguf_path, params = _make_mini_ampint_gguf(tmp_path)

    # Detection positive on AmpInt GGUF, negative on stock non-AmpInt GGUF and directories
    assert av.is_ampint_gguf(gguf_path)
    assert not av.is_ampint_gguf(tmp_path)
    stock_path = _write_custom_gguf(
        tmp_path / "stock.gguf",
        [("general.architecture", 8, "nemochonk")],
        [("output_norm.weight", (16,), av.GGML_TYPE_F32, np.ones(16, dtype=np.float32).tobytes())],
    )
    assert not av.is_ampint_gguf(stock_path)

    # Validate bad AIT metadata rejection
    bad_v_path, _ = _make_mini_ampint_gguf(tmp_path, filename="bad_ver.gguf", bad_ait_version=True)
    with pytest.raises(ValueError, match="ait.format_version"):
        av.open_ampint_view(bad_v_path)
    bad_m_path, _ = _make_mini_ampint_gguf(tmp_path, filename="bad_mul.gguf", bad_ait_mult=True)
    with pytest.raises(ValueError, match="ait.multiplier.114"):
        av.open_ampint_view(bad_m_path)

    with av.open_ampint_view(gguf_path) as view:
        assert view.ARCH == "nemochonk_ampint"
        assert view.hparam_mismatches(params) == []
        bad_params = {**params, "dim": 1024}
        assert len(view.hparam_mismatches(bad_params)) >= 1

        # All blk.2.* MTP tensors skipped cleanly
        assert len(view.skipped) == 6
        assert all(s.startswith("blk.2.") for s in view.skipped)
        assert view.moe_sublayers() == [2]  # blk.0 = (0,1), blk.1 = (2,3) -> MoE at sublayer 2

        # Router stays exact F32; dense AmpInt linears decode to BF16
        router_part = view.linear_part("layers.2.gate.weight")
        assert router_part.weight.dtype == torch.float32
        assert (router_part.rows, router_part.cols) == (8, 512)
        head_part = view.linear_part("output.weight")
        assert head_part.weight.dtype == torch.bfloat16
        assert (head_part.rows, head_part.cols) == (32, 512)

        # Verify GDP row-reordered attn_k (AI65NL) full vs partial row/col slices
        full_wk = view.linear_part("layers.0.attention.wk.weight").weight
        raw_k = view.reader.raw_bytes("blk.0.attn_k.weight")
        raw_k_f32 = av.dequantize_ampint_slabs(raw_k, av.GGML_TYPE_AI65NL, 1536, 512)
        expected_wk = torch.from_numpy(raw_k_f32[nv.head_major(1536, 4, 3)]).to(torch.bfloat16)
        assert torch.equal(full_wk, expected_wk)
        sub_wk = view.linear_part("layers.0.attention.wk.weight", r0=100, r1=420, c0=64, c1=320).weight
        assert torch.equal(sub_wk, expected_wk[100:420, 64:320])

        # Verify embedding_bf16_words full & sliced
        emb_full = view.embedding_bf16_words()
        assert emb_full.shape == (32, 512) and emb_full.dtype == torch.int16
        emb_sl = view.embedding_bf16_words(row_start=5, row_end=19)
        assert torch.equal(emb_sl, emb_full[5:19])

        # Verify float weights yield all expected norms, conv1d splits, hc_* logits, A_log
        floats = dict(view.iter_float_weights())
        assert "norm.weight" in floats
        assert "wide_residual_readout.read_logit" in floats
        assert "layers.0.attention.q_conv1d.weight" in floats
        assert "layers.0.attention.k_conv1d.weight" in floats
        assert "layers.0.attention.v_conv1d.weight" in floats
        assert "layers.0.attention.decay.A_log" in floats
        assert "layers.2.router_biases" in floats

        # Type counts report custom types cleanly
        tc = view.type_counts()
        assert tc.get("AIT5_U", 0) == 1
        assert tc.get("AIT4_U2_512", 0) == 1
        assert tc.get("AI8H", 0) == 1
        assert tc.get("AIF25_V3", 0) == 2
        assert tc.get("MXFP4", 0) == 2
        assert tc.get("I16", 0) == 1


def test_hot_cold_stage_oracle_parity_and_tp_sharding(tmp_path):
    gguf_path, _ = _make_mini_ampint_gguf(tmp_path)
    torch.manual_seed(99)

    with av.open_ampint_view(gguf_path) as view:
        relu2 = view.build_experts(2, clamp=16.0, device="cpu", round_dtype=torch.bfloat16)
        assert (relu2.E, relu2.L, relu2.F) == (8, 256, 256)

        # Verify dense(e) for every expert e=0..7 matches underlying hot MXFP4 or cold AIF25_V3 tensor
        perm_u16 = view.reader.raw_bytes("blk.1.ffn_exps_perm.weight").view(np.uint16)
        hot_up_raw = view.reader.raw_bytes("blk.1.ffn_up_exps_hot.weight").reshape(5, 256, (256 // 32) * 17)
        cold_up_raw = view.reader.raw_bytes("blk.1.ffn_up_exps_cold.weight").reshape(3, (256 // 16) * 1312)
        for e in range(8):
            w1, _ = relu2.dense(e)
            entry = int(perm_u16[e])
            slot = entry & av.MOE_BUCKET_SLOT_MASK
            if entry & av.MOE_BUCKET_COLD_BIT:
                ref = torch.from_numpy(av.dequantize_aif25_v3_slabs(cold_up_raw[slot], 256, 256, span=256))
            else:
                ref = dequantize_new(torch.from_numpy(hot_up_raw[slot].copy()), av.GGML_TYPE_MXFP4, 256).reshape(256, 256)
            assert torch.allclose(w1, ref, atol=0.0, rtol=0.0)

        # Forward parity: mixed hot+cold, all-hot, all-cold, and -1 padding slots
        T, k = 6, 4
        z = torch.randn((T, 256), dtype=torch.bfloat16)
        ids = torch.tensor(
            [
                [0, 1, 2, 3],   # mixed hot + cold
                [0, 2, 4, 5],   # all hot
                [1, 3, 6, 1],   # all cold
                [0, -1, 3, -1], # padding slots
                [-1, -1, -1, -1],
                [7, 6, 4, 3],
            ],
            dtype=torch.int32,
        )
        wts = torch.rand((T, k), dtype=torch.float32)

        y_got = relu2.run(z, ids, wts)
        # Explicit reference from dense(e)
        y_ref = torch.zeros((T, 256), dtype=torch.float32)
        for t in range(T):
            for s in range(k):
                e = int(ids[t, s])
                if e < 0:
                    continue
                w1, w2 = relu2.dense(e)
                h = z[t].float() @ w1.t()
                a = torch.relu((16.0 * torch.tanh(h / 16.0)).to(torch.bfloat16).float()).square().to(torch.bfloat16).float()
                y_ref[t] += float(wts[t, s]) * (a @ w2.t())
        assert torch.allclose(y_got, y_ref, atol=1e-4, rtol=1e-4)

        # TP=2 expert sharding parity (rank 0: experts 0..3, rank 1: experts 4..7)
        s0 = view.build_experts(
            2, clamp=16.0, device="cpu", round_dtype=torch.bfloat16,
            expert_indices=range(0, 4), expert_offset=0, global_num_experts=8,
        )
        s1 = view.build_experts(
            2, clamp=16.0, device="cpu", round_dtype=torch.bfloat16,
            expert_indices=range(4, 8), expert_offset=4, global_num_experts=8,
        )
        assert torch.allclose(s0.run(z, ids, wts) + s1.run(z, ids, wts), y_got, atol=1e-5, rtol=1e-5)

        # Edge shards: hot-only shard (experts [0, 2, 4]) and cold-only shard (experts [1, 3, 6])
        hot_only_map = torch.full((8,), -1, dtype=torch.int32)
        for li, ge in enumerate([0, 2, 4, 5, 7]):
            hot_only_map[ge] = li
        cold_only_map = torch.full((8,), -1, dtype=torch.int32)
        for li, ge in enumerate([1, 3, 6]):
            cold_only_map[ge] = li
        sh_hot = view.build_experts(
            2, clamp=16.0, device="cpu", round_dtype=torch.bfloat16,
            expert_indices=[0, 2, 4, 5, 7], global_num_experts=8, expert_map=hot_only_map,
        )
        sh_cold = view.build_experts(
            2, clamp=16.0, device="cpu", round_dtype=torch.bfloat16,
            expert_indices=[1, 3, 6], global_num_experts=8, expert_map=cold_only_map,
        )
        assert sh_hot.up.cold_stage is None and sh_cold.up.hot_w is None
        assert torch.allclose(sh_hot.run(z, ids, wts) + sh_cold.run(z, ids, wts), y_got, atol=1e-5, rtol=1e-5)


def test_serve_open_checkpoint_view_and_loader_e2e(tmp_path, monkeypatch):
    """End-to-end CPU integration through `serve.open_checkpoint_view`, `make_serve_dir`, `M5Loader`,
    `M5LinearMethod`, `M5Router`, and `M5ExpertsMethod`."""
    pytest.importorskip("vllm.models.mistral.mistral_large5.nvidia.model")
    import vllm.models.mistral.common.layer_pattern as layer_pattern
    import vllm.models.mistral.mistral_large5.nvidia.model as fork_model
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm_gguf_plugin.mistral5 import serve

    gguf_path, params = _make_mini_ampint_gguf(tmp_path)
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "params.json").write_text(json.dumps(params))
    (release_dir / "tekken.json").write_text("{}")

    # open_checkpoint_view dispatches cleanly to M5AmpIntView
    view_chk = serve.open_checkpoint_view(gguf_path)
    assert isinstance(view_chk, av.M5AmpIntView)
    view_chk.close()

    serve_dir = serve.make_serve_dir(release_dir, tmp_path / "serve_dir", gguf=gguf_path)
    rec = serve.read_record(serve_dir)
    assert rec is not None and rec["gguf"] == str(gguf_path.resolve())

    # Minimal stand-in model verifying routing, stacked linears, head, float weights, and hot/cold experts
    D, F_exp, L, E, V = 512, 256, 256, 8, 32

    class _FakeRoutedExperts(RoutedExperts):
        def __init__(self):
            nn.Module.__init__(self)
            self.m5_block = None
            self.m5_relu2 = None
            self.m5_shape = (E, L, F_exp)
            self.m5_global_shape = (E, L, F_exp)

    fork_map = {
        "layers.0.attention.wq.weight": "model.layers.0.self_attn.q_proj.weight",
        "layers.0.attention.wk.weight": "model.layers.0.self_attn.k_proj.weight",
        "layers.1.ffn.ffn.w1.weight": "model.layers.1.ffn.w1.weight",
        "layers.2.gate.weight": "model.layers.2.mlp.gate.weight",
        "layers.2.experts.0.w1.weight": "model.layers.2.mlp.experts.0.w1.weight",
        "output.weight": "lm_head.weight",
        "norm.weight": "model.norm.weight",
    }

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                wide_residual_max_forget=0.1,
                activation_tanh_clamp_scale=16.0,
                hybrid_layer_pattern="M-*E",
            )
            l0 = nn.Module()
            l0.self_attn = nn.Module()
            qk = nn.Module()
            qk.output_sizes = [512, 1536]
            qk.tp_size = 1
            qk.tp_rank = 0
            qm0 = serve.M5LinearMethod("model.layers.0.self_attn.qk_proj", fp32=False, bf16=False)
            qm0.create_weights(qk, D, [512, 1536], D, 2048, torch.bfloat16)
            qk.quant_method = qm0
            l0.self_attn.qk_proj = qk

            l1 = nn.Module()
            l1.ffn = nn.Module()
            w1 = nn.Module()
            w1.tp_size = 1
            w1.tp_rank = 0
            qm1 = serve.M5LinearMethod("model.layers.1.ffn.w1", fp32=False, bf16=False)
            qm1.create_weights(w1, D, [512], D, 512, torch.bfloat16)
            w1.quant_method = qm1
            l1.ffn.w1 = w1

            l2 = nn.Module()
            l2.mlp = nn.Module()
            l2.mlp.gate = nn.Linear(D, E, bias=False)
            ex_mod = _FakeRoutedExperts()
            ex_mod.quant_method = serve.M5ExpertsMethod(None, "model.layers.2.mlp.experts")
            l2.mlp.experts = ex_mod

            self.lm_head = nn.Module()
            self.lm_head.tp_size = 1
            self.lm_head.tp_rank = 0
            qmh = serve.M5LinearMethod("lm_head", fp32=True, bf16=False)
            qmh.create_weights(self.lm_head, D, [V], D, V, torch.bfloat16)
            self.lm_head.quant_method = qmh

            self.model = nn.Module()
            self.model.layers = nn.ModuleList([l0, l1, l2])
            self.model.norm = nn.Module()
            self.model.norm.weight = nn.Parameter(torch.zeros(D))

        def _packed_weights_mapper(self):
            return SimpleNamespace(
                orig_to_new_stacked={
                    "model.layers.0.self_attn.q_proj.": ("model.layers.0.self_attn.qk_proj.", 0),
                    "model.layers.0.self_attn.k_proj.": ("model.layers.0.self_attn.qk_proj.", 1),
                }
            )

        def load_weights(self, weights):
            return {fork_map[n] for n, _ in weights if n in fork_map}

    monkeypatch.setenv(serve.ENV_GGUF, "1")
    monkeypatch.delenv(serve.ENV_BF16, raising=False)
    monkeypatch.setattr(serve, "_load_device", lambda: "cpu")
    monkeypatch.setattr(serve, "_host_embedding", lambda model, view: None)
    monkeypatch.setattr(fork_model, "map_ml5_weight_name", lambda name, sub: fork_map.get(name))
    monkeypatch.setattr(layer_pattern, "blocks_of_sublayers", lambda pattern: [])

    model = _FakeModel()
    loader = serve.M5Loader(SimpleNamespace())
    loader.load_weights(model, SimpleNamespace(model=str(serve_dir), enforce_eager=True))
    try:
        for mod in (model.model.layers[0].self_attn.qk_proj, model.model.layers[1].ffn.w1, model.lm_head):
            mod.quant_method.process_weights_after_loading(mod)
        ex = model.model.layers[2].mlp.experts
        ex.quant_method.process_weights_after_loading(ex)
    finally:
        if serve.M5Loader.VIEW is not None:
            serve.M5Loader.VIEW.close()

    x = torch.randn((3, D), dtype=torch.bfloat16)
    y_qk = model.model.layers[0].self_attn.qk_proj.quant_method.apply(model.model.layers[0].self_attn.qk_proj, x)
    assert y_qk.shape == (3, 2048) and y_qk.dtype == torch.bfloat16 and torch.isfinite(y_qk).all()

    y_ffn = model.model.layers[1].ffn.w1.quant_method.apply(model.model.layers[1].ffn.w1, x)
    assert y_ffn.shape == (3, 512) and y_ffn.dtype == torch.bfloat16 and torch.isfinite(y_ffn).all()

    logits_head = model.lm_head.quant_method.apply(model.lm_head, x)
    assert logits_head.shape == (3, V) and logits_head.dtype == torch.float32 and torch.isfinite(logits_head).all()

    router_logits, _ = model.model.layers[2].mlp.gate(x)
    assert router_logits.shape == (3, E) and router_logits.dtype == torch.float32

    z = torch.randn((3, L), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [1, 3, 6, 0]], dtype=torch.int32)
    wts = torch.full((3, 4), 0.25, dtype=torch.float32)
    y_moe = ex.quant_method.apply(ex, z, wts, ids)
    assert y_moe.shape == (3, L) and y_moe.dtype == torch.bfloat16 and torch.isfinite(y_moe).all()

    assert serve.STATS["gguf_arch"] == "nemochonk_ampint"
    assert serve.STATS["placed"]["experts"] == 1
    assert serve.STATS["placed"]["router"] == 1
    assert any(s.startswith("blk.2.") for s in serve.STATS["skipped"])
