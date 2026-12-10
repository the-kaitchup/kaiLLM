# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 paged attention in Triton: relative-position bias, per-query sink, sliding window, GQA.

Optimized with exact +sink logit shift (m_sink = +sink, eliminating bias_table GEMM in decode/verify and
skipping relative bias completely for d >= extent), base-2 hardware exp2, contiguous-KV zero-ctx prefill
with Phase-1/2 interior-block specialization (3.06x global / 2.80x SWA), and fused multi-token Tensor-Core
verify attention (reads KV cache once across all draft tokens).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from . import chima_verifier, spark_verify_router
from . import blackwell


@triton.jit
def _e4m3_soft(b):
    """E4M3FN cache bytes (uint8) -> float32, bit for bit torch's float8_e4m3fn -> float32 cast (all 256 codes,
    checked exhaustively): sign / exponent / mantissa placed into an F16 (E4M3 subnormals land on F16 subnormals),
    times 2^8; the NaN codes S.1111.111 -> the float32 NaN (sign << 31) | 0x7FF00000.  For GPUs whose Triton has no
    fp8e4nv (sm < 8.9, e.g. the RTX 3060); the kernels' BF16 operands are then the hardware conversion's."""
    x = b.to(tl.int32)
    bits = ((x & 0x80) << 8) | ((x & 0x7F) << 7)
    val = bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    nan = (((x & 0x80) << 24) | 0x7FF00000).to(tl.float32, bitcast=True)
    return tl.where((x & 0x7F) == 0x7F, nan, val)

LOG2E = 1.4426950408889634


@triton.jit
def _rel_attn_kernel(Q, CACHE, BT, SEQ, QSL, TILES, P, OUT,
                     stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt, stride_ot, stride_oh,
                     scale, window, E, first_kv_head,
                     BIAS_HEADS: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FP8_SOFT: tl.constexpr = False,
                     NO_TC: tl.constexpr = False):
    tile = tl.program_id(0)
    local_kvh = tl.program_id(1)
    kvh = first_kv_head + local_kvh
    req = tl.load(TILES + 2 * tile)
    if req < 0:
        return
    q0 = tl.load(TILES + 2 * tile + 1)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    seq_len = tl.load(SEQ + req)
    ctx = seq_len - q_len
    TQ: tl.constexpr = BLOCK_M // G
    rows = tl.arange(0, BLOCK_M)
    tq = rows // G
    hg = rows - tq * G
    tok = q0 + tq
    row_ok = (tq < TQ) & (tok < q_len)
    head = kvh * G + hg
    tglob = (q_start + tok).to(tl.int64)
    qpos = ctx + tok
    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    last_tok = tl.minimum(q0 + TQ, q_len) - 1
    k_end = ctx + last_tok + 1
    k_begin = 0
    if window > 0:
        k_begin = tl.maximum(0, ctx + q0 - window + 1)
    p_row = P + (tglob * BIAS_HEADS + local_kvh * G + hg) * (E + 1)
    bt_row = BT + req.to(tl.int64) * stride_bt
    offs_n = tl.arange(0, BLOCK_N)
    for k0 in range(k_begin, k_end, BLOCK_N):
        kpos = k0 + offs_n
        k_ok = kpos < k_end
        blk = tl.load(bt_row + kpos // PAGE, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (kpos % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if FP8_SOFT:                                       # uint8 E4M3 bytes: widened in software
            k = _e4m3_soft(k)
            v = _e4m3_soft(v)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale
        else:
            s = tl.dot(q, tl.trans(k.to(q.dtype)), out_dtype=tl.float32) * scale       # FP8 K widened exactly
        d = qpos[:, None] - kpos[None, :]
        vis = (d >= 0) & k_ok[None, :] & row_ok[:, None]
        if window > 0:
            vis = vis & (d < window)
        idx = tl.where(d < E, d, E)
        pb = tl.load(p_row[:, None] + idx, mask=vis, other=0.0)
        s = tl.where(vis, s + pb, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v.to(q.dtype), out_dtype=tl.float32)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(OUT + tglob[:, None] * stride_ot + head[:, None] * stride_oh + offs_d[None, :], out,
             mask=row_ok[:, None])


@triton.jit
def _prefill_contig_exp2_kernel(
    Q, K, V, SINK, P, QSL, TILES, OUT,
    stride_qt, stride_qh, stride_kt, stride_kh, stride_vt, stride_vh,
    stride_st, stride_ot, stride_oh,
    scale_log2, window, E, first_kv_head,
    BIAS_HEADS: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    tile = tl.program_id(0)
    local_kvh = tl.program_id(1)
    kvh = first_kv_head + local_kvh
    req = tl.load(TILES + 2 * tile)
    if req < 0:
        return
    q0 = tl.load(TILES + 2 * tile + 1)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    TQ: tl.constexpr = BLOCK_M // G
    rows = tl.arange(0, BLOCK_M)
    tq = rows // G
    hg = rows - tq * G
    tok = q0 + tq
    row_ok = (tq < TQ) & (tok < q_len)
    head = kvh * G + hg
    tglob = (q_start + tok).to(tl.int64)
    qpos = tok
    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)
    sink_v = tl.load(SINK + tglob * stride_st + head, mask=row_ok, other=0.0).to(tl.float32) * 1.4426950408889634
    m_i = sink_v
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    last_tok = tl.minimum(q0 + TQ, q_len) - 1
    k_end = last_tok + 1
    k_begin = 0
    if window > 0:
        k_begin = tl.maximum(0, q0 - window + 1)
    p_row = P + (tglob * BIAS_HEADS + local_kvh * G + hg) * E
    k_req_base = K + q_start.to(tl.int64) * stride_kt + kvh.to(tl.int64) * stride_kh
    v_req_base = V + q_start.to(tl.int64) * stride_vt + kvh.to(tl.int64) * stride_vh
    offs_n = tl.arange(0, BLOCK_N)

    # Phase 1: keys strictly before relative bias extent (global only: no masking, no bias loads)
    far_end = tl.maximum(k_begin, q0 - E + 1)
    far_end_blk = k_begin + ((far_end - k_begin) // BLOCK_N) * BLOCK_N
    for k0 in range(k_begin, far_end_blk, BLOCK_N):
        kpos64 = (k0 + offs_n).to(tl.int64)
        k = tl.load(k_req_base + kpos64[:, None] * stride_kt + offs_d[None, :])
        v = tl.load(v_req_base + kpos64[:, None] * stride_vt + offs_d[None, :])
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale_log2
        else:
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    # Phase 2: keys within relative bias extent and causal diagonal
    for k0 in range(far_end_blk, k_end, BLOCK_N):
        kpos = k0 + offs_n
        k_ok = kpos < k_end
        kpos64 = kpos.to(tl.int64)
        k = tl.load(k_req_base + kpos64[:, None] * stride_kt + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(v_req_base + kpos64[:, None] * stride_vt + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale_log2
        else:
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        d = qpos[:, None] - kpos[None, :]
        vis = (d >= 0) & k_ok[None, :] & row_ok[:, None]
        if window > 0:
            vis = vis & (d < window)
        in_e = vis & (d < E)
        pb = tl.load(p_row[:, None] + d, mask=in_e, other=0.0).to(tl.float32)
        s = tl.where(vis, s + pb, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(OUT + tglob[:, None] * stride_ot + head[:, None] * stride_oh + offs_d[None, :], out, mask=row_ok[:, None])


@triton.jit
def _prefill_paged_exp2_kernel(
    Q, SINK, P, CACHE, BT, SEQ, QSL, TILES, OUT,
    stride_qt, stride_qh, stride_st,
    stride_cb, stride_ch, stride_cn, stride_bt, stride_ot, stride_oh,
    scale_log2, window, E, first_kv_head,
    BIAS_HEADS: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    tile = tl.program_id(0)
    local_kvh = tl.program_id(1)
    kvh = first_kv_head + local_kvh
    req = tl.load(TILES + 2 * tile)
    if req < 0:
        return
    q0 = tl.load(TILES + 2 * tile + 1)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    seq_len = tl.load(SEQ + req)
    ctx = seq_len - q_len
    TQ: tl.constexpr = BLOCK_M // G
    rows = tl.arange(0, BLOCK_M)
    tq = rows // G
    hg = rows - tq * G
    tok = q0 + tq
    row_ok = (tq < TQ) & (tok < q_len)
    head = kvh * G + hg
    tglob = (q_start + tok).to(tl.int64)
    qpos = ctx + tok
    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)
    sink_v = tl.load(SINK + tglob * stride_st + head, mask=row_ok, other=0.0).to(tl.float32) * 1.4426950408889634
    m_i = sink_v
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    last_tok = tl.minimum(q0 + TQ, q_len) - 1
    k_end = ctx + last_tok + 1
    k_begin = 0
    if window > 0:
        k_begin = tl.maximum(0, ctx + q0 - window + 1)
    p_row = P + (tglob * BIAS_HEADS + local_kvh * G + hg) * E
    bt_row = BT + req.to(tl.int64) * stride_bt
    offs_n = tl.arange(0, BLOCK_N)
    q_min_pos = ctx + q0

    # Phase 1: keys with d >= E (global only: no masking, no bias loads)
    far_end = tl.maximum(k_begin, q_min_pos - E + 1)
    far_end_blk = k_begin + ((far_end - k_begin) // BLOCK_N) * BLOCK_N
    for k0 in range(k_begin, far_end_blk, BLOCK_N):
        kpos = k0 + offs_n
        blk = tl.load(bt_row + kpos // PAGE).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (kpos % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :])
        v = tl.load(base[:, None] + D + offs_d[None, :])
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale_log2
        else:
            s = tl.dot(q, tl.trans(k.to(q.dtype)), out_dtype=tl.float32) * scale_log2
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v.to(q.dtype), out_dtype=tl.float32)
        m_i = m_new

    # Phase 2: keys within d < E and causal diagonal
    for k0 in range(far_end_blk, k_end, BLOCK_N):
        kpos = k0 + offs_n
        k_ok = kpos < k_end
        blk = tl.load(bt_row + kpos // PAGE, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (kpos % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale_log2
        else:
            s = tl.dot(q, tl.trans(k.to(q.dtype)), out_dtype=tl.float32) * scale_log2
        d = qpos[:, None] - kpos[None, :]
        vis = (d >= 0) & k_ok[None, :] & row_ok[:, None]
        if window > 0:
            vis = vis & (d < window)
        in_e = vis & (d < E)
        pb = tl.load(p_row[:, None] + d, mask=in_e, other=0.0).to(tl.float32)
        s = tl.where(vis, s + pb, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v.to(q.dtype), out_dtype=tl.float32)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(OUT + tglob[:, None] * stride_ot + head[:, None] * stride_oh + offs_d[None, :], out, mask=row_ok[:, None])


@triton.jit
def _decode_exp2_split_kernel(
    Q, REL, BIAS_T_LOG2, CACHE, BT, SEQ, QSL, ML, ACC,
    stride_qt, stride_qh, stride_rt, stride_rh,
    stride_cb, stride_ch, stride_cn, stride_bt,
    scale_log2, window, E,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    S: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    req = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    if q_len <= 0:
        return
    seq_len = tl.load(SEQ + req)
    ctx = seq_len - q_len
    rows = tl.arange(0, BLOCK_M)
    row_ok = rows < G
    head = kvh * G + rows
    tglob = q_start.to(tl.int64)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob * stride_qt + head[:, None] * stride_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)
    k_end = seq_len
    k_begin = 0
    if window > 0:
        k_begin = tl.maximum(0, ctx - window + 1)
    n = tl.maximum(k_end - k_begin, 0)
    chunk = tl.cdiv(tl.cdiv(n, S), BLOCK_N) * BLOCK_N
    s_begin = k_begin + split * chunk
    s_end = tl.minimum(k_end, s_begin + chunk)
    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    bt_row = BT + req.to(tl.int64) * stride_bt
    offs_n = tl.arange(0, BLOCK_N)
    r_base = REL + tglob * stride_rt + head * stride_rh
    for k0 in range(s_begin, s_end, BLOCK_N):
        kpos = k0 + offs_n
        k_ok = kpos < s_end
        blk = tl.load(bt_row + kpos // PAGE, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (kpos % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale_log2
        else:
            s = tl.dot(q, tl.trans(k.to(q.dtype)), out_dtype=tl.float32) * scale_log2
        d = ctx - kpos
        vis = (d >= 0) & k_ok
        if window > 0:
            vis = vis & (d < window)
        vis2 = vis[None, :] & row_ok[:, None]
        if ctx - (k0 + BLOCK_N - 1) < E:
            in_e = vis & (d < E)
            d_safe = tl.where(in_e, d, 0)
            pb = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for r in tl.static_range(16):
                rel_r = tl.load(r_base + r, mask=row_ok, other=0.0).to(tl.float32)
                b_r = tl.load(BIAS_T_LOG2 + r * E + d_safe, mask=in_e, other=0.0)
                pb += rel_r[:, None] * b_r[None, :]
            s = tl.where(vis2, s + pb, float("-inf"))
        else:
            s = tl.where(vis2, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(l_i > 0.0, tl.math.exp2(m_i - m_new), 0.0)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v.to(q.dtype), out_dtype=tl.float32)
        m_i = m_new
    slot = (req.to(tl.int64) * H + head) * S + split
    tl.store(ML + 2 * slot, m_i, mask=row_ok)
    tl.store(ML + 2 * slot + 1, l_i, mask=row_ok)
    tl.store(ACC + slot[:, None] * D + offs_d[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _decode_exp2_reduce(ML, ACC, SINK, QSL, OUT, stride_st, stride_ot, stride_oh,
                        H: tl.constexpr, D: tl.constexpr, S: tl.constexpr):
    req = tl.program_id(0)
    head = tl.program_id(1)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    if q_len <= 0:
        return
    qi = q_start.to(tl.int64)
    offs_s = tl.arange(0, S)
    offs_d = tl.arange(0, D)
    slot = (req.to(tl.int64) * H + head) * S + offs_s
    m = tl.load(ML + 2 * slot)
    l = tl.load(ML + 2 * slot + 1)
    sink_v = tl.load(SINK + qi * stride_st + head).to(tl.float32) * 1.4426950408889634
    m_v = tl.where(l > 0.0, m, -1.0e30)
    big = tl.maximum(tl.max(m_v, axis=0), sink_v)
    w = tl.where(l > 0.0, tl.math.exp2(m_v - big), 0.0)
    acc = tl.load(ACC + slot[:, None] * D + offs_d[None, :])
    num = tl.sum(acc * w[:, None], axis=0)
    den = tl.math.exp2(sink_v - big) + tl.sum(l * w, axis=0)
    tl.store(OUT + qi * stride_ot + head * stride_oh + offs_d, num / den)

@triton.jit
def _verify_fused_exp2_split_kernel(
    Q, REL, BIAS_T_LOG2, CACHE, BT, SEQ, QSL, ML, ACC,
    stride_qt, stride_qh, stride_rt, stride_rh,
    stride_cb, stride_ch, stride_cn, stride_bt,
    scale_log2, window, E,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    S: tl.constexpr, WIDTH: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    req = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    if q_len <= 0:
        return
    seq_len = tl.load(SEQ + req)
    ctx0 = seq_len - q_len

    rows = tl.arange(0, BLOCK_M)
    w_idx = rows // G
    hg = rows - w_idx * G
    row_ok = (w_idx < q_len) & (rows < WIDTH * G)
    head = kvh * G + hg
    tglob = (q_start + w_idx).to(tl.int64)
    qpos = ctx0 + w_idx

    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)
    k_end = seq_len
    k_begin = 0
    if window > 0:
        k_begin = tl.maximum(0, ctx0 - window + 1)
    n = tl.maximum(k_end - k_begin, 0)
    chunk = tl.cdiv(tl.cdiv(n, S), BLOCK_N) * BLOCK_N
    s_begin = k_begin + split * chunk
    s_end = tl.minimum(k_end, s_begin + chunk)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    bt_row = BT + req.to(tl.int64) * stride_bt
    offs_n = tl.arange(0, BLOCK_N)
    r_base = REL + tglob * stride_rt + head * stride_rh

    for k0 in range(s_begin, s_end, BLOCK_N):
        kpos = k0 + offs_n
        k_ok = kpos < s_end
        blk = tl.load(bt_row + kpos // PAGE, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (kpos % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale_log2
        else:
            s = tl.dot(q, tl.trans(k.to(q.dtype)), out_dtype=tl.float32) * scale_log2
        d = qpos[:, None] - kpos[None, :]
        vis = (d >= 0) & k_ok[None, :] & row_ok[:, None]
        if window > 0:
            vis = vis & (d < window)
        if ctx0 - (k0 + BLOCK_N - 1) < E:
            in_e = vis & (d < E)
            d_safe = tl.where(in_e, d, 0)
            pb = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for r in tl.static_range(16):
                rel_r = tl.load(r_base + r, mask=row_ok, other=0.0).to(tl.float32)
                b_r = tl.load(BIAS_T_LOG2 + r * E + d_safe, mask=in_e, other=0.0)
                pb += rel_r[:, None] * b_r
            s = tl.where(vis, s + pb, float("-inf"))
        else:
            s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(l_i > 0.0, tl.math.exp2(m_i - m_new), 0.0)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v.to(q.dtype), out_dtype=tl.float32)
        m_i = m_new

    slot = (tglob * H + head) * S + split
    tl.store(ML + 2 * slot, m_i, mask=row_ok)
    tl.store(ML + 2 * slot + 1, l_i, mask=row_ok)
    tl.store(ACC + slot[:, None] * D + offs_d[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _verify_fused_exp2_reduce(ML, ACC, SINK, QSL, OUT, stride_st, stride_ot, stride_oh,
                              H: tl.constexpr, D: tl.constexpr, S: tl.constexpr, WIDTH: tl.constexpr):
    req = tl.program_id(0) // WIDTH
    pos = tl.program_id(0) % WIDTH
    head = tl.program_id(1)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    if pos >= q_len:
        return
    qi = (q_start + pos).to(tl.int64)
    offs_s = tl.arange(0, S)
    offs_d = tl.arange(0, D)
    slot = (qi * H + head) * S + offs_s
    m = tl.load(ML + 2 * slot)
    l = tl.load(ML + 2 * slot + 1)
    sink_v = tl.load(SINK + qi * stride_st + head).to(tl.float32) * 1.4426950408889634
    m_v = tl.where(l > 0.0, m, -1.0e30)
    big = tl.maximum(tl.max(m_v, axis=0), sink_v)
    w = tl.where(l > 0.0, tl.math.exp2(m_v - big), 0.0)
    acc = tl.load(ACC + slot[:, None] * D + offs_d[None, :])
    num = tl.sum(acc * w[:, None], axis=0)
    den = tl.math.exp2(sink_v - big) + tl.sum(l * w, axis=0)
    tl.store(OUT + qi * stride_ot + head * stride_oh + offs_d, num / den)


@triton.jit
def _quest_update_pages_kernel(
    CACHE, BT, SEQ, QSL, KMIN, KMAX,
    stride_cb, stride_ch, stride_cn, stride_bt, stride_mb, stride_mh,
    HKV: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
):
    p_off = tl.program_id(0)
    rk = tl.program_id(1)
    req = rk // HKV
    kvh = rk % HKV
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    if q_len <= 0:
        return
    seq_len = tl.load(SEQ + req)
    if seq_len <= 0:
        return
    first_pos = seq_len - q_len
    p = (first_pos // PAGE) + p_off
    last_p = (seq_len - 1) // PAGE
    if p > last_p:
        return
    blk = tl.load(BT + req.to(tl.int64) * stride_bt + p).to(tl.int64)
    n_valid = tl.minimum(PAGE, seq_len - p * PAGE)
    offs_n = tl.arange(0, PAGE)
    offs_d = tl.arange(0, D)
    n_mask = offs_n < n_valid
    base = CACHE + blk * stride_cb + kvh * stride_ch + offs_n[:, None] * stride_cn + offs_d[None, :]
    k_lo = tl.load(base, mask=n_mask[:, None], other=1.0e4).to(tl.float32)
    k_hi = tl.load(base, mask=n_mask[:, None], other=-1.0e4).to(tl.float32)
    kmin = tl.min(k_lo, axis=0).to(KMIN.dtype.element_ty)
    kmax = tl.max(k_hi, axis=0).to(KMAX.dtype.element_ty)
    dst = blk * stride_mb + kvh * stride_mh + offs_d
    tl.store(KMIN + dst, kmin)
    tl.store(KMAX + dst, kmax)


@triton.jit
def _quest_score_pages_kernel(
    Q, KMIN, KMAX, BT, SEQ, QSL, SCORES,
    stride_qt, stride_qh, stride_mb, stride_mh, stride_bt, stride_sr, stride_sh,
    MAX_PAGES,
    SINK_P: tl.constexpr, LOCAL_P: tl.constexpr,
    G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, S: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_P: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    req = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    seq_len = tl.load(SEQ + req)
    num_pages = tl.where((q_len > 0) & (seq_len > 0), (seq_len + PAGE - 1) // PAGE, 0)

    chunk = tl.cdiv(tl.cdiv(MAX_PAGES, S), BLOCK_P) * BLOCK_P
    p_begin = split * chunk
    p_end = tl.minimum(MAX_PAGES, p_begin + chunk)
    if p_begin >= p_end:
        return

    rows = tl.arange(0, BLOCK_M)
    row_ok = rows < G
    head = kvh * G + rows
    tglob = q_start.to(tl.int64)
    offs_d = tl.arange(0, D)
    q_raw = tl.load(Q + tglob * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                    mask=row_ok[:, None] & (q_len > 0), other=0.0)
    q_f32 = q_raw.to(tl.float32)
    if NO_TC:
        q_pos = tl.maximum(q_f32, 0.0)
        q_neg = tl.minimum(q_f32, 0.0)
    else:
        q_pos = tl.maximum(q_f32, 0.0).to(q_raw.dtype)
        q_neg = tl.minimum(q_f32, 0.0).to(q_raw.dtype)

    bt_row = BT + req.to(tl.int64) * stride_bt
    sc_row = SCORES + req.to(tl.int64) * stride_sr + kvh.to(tl.int64) * stride_sh
    offs_p = tl.arange(0, BLOCK_P)
    local_start = num_pages - LOCAL_P

    for p0 in range(p_begin, p_end, BLOCK_P):
        p = p0 + offs_p
        p_ok = p < p_end
        tile_has_mid = (p0 + BLOCK_P > SINK_P) & (p0 < local_start)
        if tile_has_mid:
            mid = p_ok & (p >= SINK_P) & (p < local_start)
            blk = tl.load(bt_row + p, mask=mid, other=0).to(tl.int64)
            base_m = blk[:, None] * stride_mb + kvh * stride_mh + offs_d[None, :]
            kmax = tl.load(KMAX + base_m, mask=mid[:, None], other=0.0)
            kmin = tl.load(KMIN + base_m, mask=mid[:, None], other=0.0)
            if NO_TC:
                ub = (tl.dot(q_pos, tl.trans(kmax.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
                      + tl.dot(q_neg, tl.trans(kmin.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32))
            else:
                ub = (tl.dot(q_pos, tl.trans(kmax.to(q_raw.dtype)), out_dtype=tl.float32)
                      + tl.dot(q_neg, tl.trans(kmin.to(q_raw.dtype)), out_dtype=tl.float32))
            sc_mid = tl.max(tl.where(row_ok[:, None], ub, -1.0e30), axis=0)
        else:
            sc_mid = tl.zeros([BLOCK_P], dtype=tl.float32)
        sc = tl.where(p >= num_pages, -1.0e30,
             tl.where((p < SINK_P) | (p >= local_start), 1.0e30, sc_mid))
        tl.store(sc_row + p, sc, mask=p_ok)


@triton.jit
def _decode_quest_exp2_split_kernel(
    Q, REL, BIAS_T_LOG2, CACHE, BT, SEL_PAGES, SEQ, QSL, ML, ACC,
    stride_qt, stride_qh, stride_rt, stride_rh,
    stride_cb, stride_ch, stride_cn, stride_bt, stride_pr, stride_ph,
    scale_log2, E, BUDGET,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    S: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    req = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    if q_len <= 0:
        return
    seq_len = tl.load(SEQ + req)
    ctx = seq_len - q_len
    rows = tl.arange(0, BLOCK_M)
    row_ok = rows < G
    head = kvh * G + rows
    tglob = q_start.to(tl.int64)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob * stride_qt + head[:, None] * stride_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)

    PAGES_PER_TILE: tl.constexpr = BLOCK_N // PAGE
    p_chunk = tl.cdiv(tl.cdiv(BUDGET, S), PAGES_PER_TILE) * PAGES_PER_TILE
    sp_begin = split * p_chunk
    sp_end = tl.minimum(BUDGET, sp_begin + p_chunk)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    bt_row = BT + req.to(tl.int64) * stride_bt
    sel_row = SEL_PAGES + req.to(tl.int64) * stride_pr + kvh.to(tl.int64) * stride_ph
    offs_n = tl.arange(0, BLOCK_N)
    r_base = REL + tglob * stride_rt + head * stride_rh

    for p0 in range(sp_begin, sp_end, PAGES_PER_TILE):
        pi = p0 + (offs_n // PAGE)
        p_ok = pi < sp_end
        page_id = tl.load(sel_row + pi, mask=p_ok, other=0)
        kpos = page_id * PAGE + (offs_n % PAGE)
        k_ok = p_ok & (kpos < seq_len)
        blk = tl.load(bt_row + page_id, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (offs_n % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale_log2
        else:
            s = tl.dot(q, tl.trans(k.to(q.dtype)), out_dtype=tl.float32) * scale_log2
        d = ctx - kpos
        vis = (d >= 0) & k_ok
        vis2 = vis[None, :] & row_ok[:, None]
        min_d = tl.min(tl.where(vis, d, E), axis=0)
        if min_d < E:
            in_e = vis & (d < E)
            d_safe = tl.where(in_e, d, 0)
            pb = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for r in tl.static_range(16):
                rel_r = tl.load(r_base + r, mask=row_ok, other=0.0).to(tl.float32)
                b_r = tl.load(BIAS_T_LOG2 + r * E + d_safe, mask=in_e, other=0.0)
                pb += rel_r[:, None] * b_r[None, :]
            s = tl.where(vis2, s + pb, float("-inf"))
        else:
            s = tl.where(vis2, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(l_i > 0.0, tl.math.exp2(m_i - m_new), 0.0)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v.to(q.dtype), out_dtype=tl.float32)
        m_i = m_new

    slot = (req.to(tl.int64) * H + head) * S + split
    tl.store(ML + 2 * slot, m_i, mask=row_ok)
    tl.store(ML + 2 * slot + 1, l_i, mask=row_ok)
    tl.store(ACC + slot[:, None] * D + offs_d[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _quest_score_verify_pages_kernel(
    Q, KMIN, KMAX, BT, SEQ, QSL, SCORES,
    stride_qt, stride_qh, stride_mb, stride_mh, stride_bt, stride_sr, stride_sh,
    MAX_PAGES,
    SINK_P: tl.constexpr, LOCAL_P: tl.constexpr,
    G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, S: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_P: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    req = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    seq_len = tl.load(SEQ + req)
    num_pages = tl.where((q_len > 0) & (seq_len > 0), (seq_len + PAGE - 1) // PAGE, 0)

    chunk = tl.cdiv(tl.cdiv(MAX_PAGES, S), BLOCK_P) * BLOCK_P
    p_begin = split * chunk
    p_end = tl.minimum(MAX_PAGES, p_begin + chunk)
    if p_begin >= p_end:
        return

    rows = tl.arange(0, BLOCK_M)
    w_idx = rows // G
    hg = rows - w_idx * G
    row_ok = (w_idx < q_len) & (rows < WIDTH * G)
    head = kvh * G + hg
    tglob = (q_start + w_idx).to(tl.int64)
    offs_d = tl.arange(0, D)
    q_raw = tl.load(Q + tglob[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                    mask=row_ok[:, None], other=0.0)
    q_f32 = q_raw.to(tl.float32)
    if NO_TC:
        q_pos = tl.maximum(q_f32, 0.0)
        q_neg = tl.minimum(q_f32, 0.0)
    else:
        q_pos = tl.maximum(q_f32, 0.0).to(q_raw.dtype)
        q_neg = tl.minimum(q_f32, 0.0).to(q_raw.dtype)

    bt_row = BT + req.to(tl.int64) * stride_bt
    sc_row = SCORES + req.to(tl.int64) * stride_sr + kvh.to(tl.int64) * stride_sh
    offs_p = tl.arange(0, BLOCK_P)
    local_start = num_pages - LOCAL_P

    for p0 in range(p_begin, p_end, BLOCK_P):
        p = p0 + offs_p
        p_ok = p < p_end
        tile_has_mid = (p0 + BLOCK_P > SINK_P) & (p0 < local_start)
        if tile_has_mid:
            mid = p_ok & (p >= SINK_P) & (p < local_start)
            blk = tl.load(bt_row + p, mask=mid, other=0).to(tl.int64)
            base_m = blk[:, None] * stride_mb + kvh * stride_mh + offs_d[None, :]
            kmax = tl.load(KMAX + base_m, mask=mid[:, None], other=0.0)
            kmin = tl.load(KMIN + base_m, mask=mid[:, None], other=0.0)
            if NO_TC:
                ub = (tl.dot(q_pos, tl.trans(kmax.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
                      + tl.dot(q_neg, tl.trans(kmin.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32))
            else:
                ub = (tl.dot(q_pos, tl.trans(kmax.to(q_raw.dtype)), out_dtype=tl.float32)
                      + tl.dot(q_neg, tl.trans(kmin.to(q_raw.dtype)), out_dtype=tl.float32))
            sc_mid = tl.max(tl.where(row_ok[:, None], ub, -1.0e30), axis=0)
        else:
            sc_mid = tl.zeros([BLOCK_P], dtype=tl.float32)
        sc = tl.where(p >= num_pages, -1.0e30,
             tl.where((p < SINK_P) | (p >= local_start), 1.0e30, sc_mid))
        tl.store(sc_row + p, sc, mask=p_ok)


@triton.jit
def _verify_quest_exp2_split_kernel(
    Q, REL, BIAS_T_LOG2, CACHE, BT, SEL_PAGES, SEQ, QSL, ML, ACC,
    stride_qt, stride_qh, stride_rt, stride_rh,
    stride_cb, stride_ch, stride_cn, stride_bt, stride_pr, stride_ph,
    scale_log2, E, BUDGET,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    S: tl.constexpr, WIDTH: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    req = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    if q_len <= 0:
        return
    seq_len = tl.load(SEQ + req)
    ctx0 = seq_len - q_len

    rows = tl.arange(0, BLOCK_M)
    w_idx = rows // G
    hg = rows - w_idx * G
    row_ok = (w_idx < q_len) & (rows < WIDTH * G)
    head = kvh * G + hg
    tglob = (q_start + w_idx).to(tl.int64)
    qpos = ctx0 + w_idx

    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)

    PAGES_PER_TILE: tl.constexpr = BLOCK_N // PAGE
    p_chunk = tl.cdiv(tl.cdiv(BUDGET, S), PAGES_PER_TILE) * PAGES_PER_TILE
    sp_begin = split * p_chunk
    sp_end = tl.minimum(BUDGET, sp_begin + p_chunk)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    bt_row = BT + req.to(tl.int64) * stride_bt
    sel_row = SEL_PAGES + req.to(tl.int64) * stride_pr + kvh.to(tl.int64) * stride_ph
    offs_n = tl.arange(0, BLOCK_N)
    r_base = REL + tglob * stride_rt + head * stride_rh

    for p0 in range(sp_begin, sp_end, PAGES_PER_TILE):
        pi = p0 + (offs_n // PAGE)
        p_ok = pi < sp_end
        page_id = tl.load(sel_row + pi, mask=p_ok, other=0)
        kpos = page_id * PAGE + (offs_n % PAGE)
        k_ok = p_ok & (kpos < seq_len)
        blk = tl.load(bt_row + page_id, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (offs_n % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale_log2
        else:
            s = tl.dot(q, tl.trans(k.to(q.dtype)), out_dtype=tl.float32) * scale_log2
        d = qpos[:, None] - kpos[None, :]
        vis = (d >= 0) & k_ok[None, :] & row_ok[:, None]
        min_d = tl.min(tl.where(vis, d, E))
        if min_d < E:
            in_e = vis & (d < E)
            d_safe = tl.where(in_e, d, 0)
            pb = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for r in tl.static_range(16):
                rel_r = tl.load(r_base + r, mask=row_ok, other=0.0).to(tl.float32)
                b_r = tl.load(BIAS_T_LOG2 + r * E + d_safe, mask=in_e, other=0.0)
                pb += rel_r[:, None] * b_r
            s = tl.where(vis, s + pb, float("-inf"))
        else:
            s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(l_i > 0.0, tl.math.exp2(m_i - m_new), 0.0)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v.to(q.dtype), out_dtype=tl.float32)
        m_i = m_new

    slot = (tglob * H + head) * S + split
    tl.store(ML + 2 * slot, m_i, mask=row_ok)
    tl.store(ML + 2 * slot + 1, l_i, mask=row_ok)
    tl.store(ACC + slot[:, None] * D + offs_d[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _rel_attn_split_kernel(Q, CACHE, BT, SEQ, QSL, P, ML, ACC,
                           stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt,
                           scale, window, E,
                           H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, S: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, WIDTH: tl.constexpr = 1,
                           FP8_SOFT: tl.constexpr = False, NO_TC: tl.constexpr = False):
    """Decode (one query token per request, 0 for padding): keys of request pid0 / KV head pid1 split in S chunks;
    chunk pid2 writes its unnormalised softmax state (m, l, acc) for the G heads; the sink enters in the reduce."""
    req = tl.program_id(0) // WIDTH
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    seq_len = tl.load(SEQ + req)
    ctx = seq_len - q_len
    slot_row = req
    if WIDTH > 1:
        pos = tl.program_id(0) % WIDTH
        if pos >= q_len:
            return
        q_start += pos
        ctx += pos
        seq_len = ctx + 1
        slot_row = q_start
    rows = tl.arange(0, BLOCK_M)
    row_ok = (rows < G) & (q_len > 0)
    head = kvh * G + rows
    tglob = q_start.to(tl.int64)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob * stride_qt + head[:, None] * stride_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)
    k_end = seq_len
    k_begin = 0
    if window > 0:
        k_begin = tl.maximum(0, ctx - window + 1)
    n = tl.maximum(k_end - k_begin, 0)
    chunk = tl.cdiv(tl.cdiv(n, S), BLOCK_N) * BLOCK_N
    s_begin = k_begin + split * chunk
    s_end = tl.minimum(k_end, s_begin + chunk)
    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    p_row = P + (tglob * H + head) * (E + 1)
    bt_row = BT + req.to(tl.int64) * stride_bt
    offs_n = tl.arange(0, BLOCK_N)
    for k0 in range(s_begin, s_end, BLOCK_N):
        kpos = k0 + offs_n
        k_ok = kpos < s_end
        blk = tl.load(bt_row + kpos // PAGE, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (kpos % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if FP8_SOFT:                                       # uint8 E4M3 bytes: widened in software
            k = _e4m3_soft(k)
            v = _e4m3_soft(v)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale
        else:
            s = tl.dot(q, tl.trans(k.to(q.dtype)), out_dtype=tl.float32) * scale
        d = ctx - kpos
        vis = (d >= 0) & k_ok
        if window > 0:
            vis = vis & (d < window)
        vis2 = vis[None, :] & row_ok[:, None]
        idx = tl.where(d < E, d, E)
        pb = tl.load(p_row[:, None] + idx[None, :], mask=vis2, other=0.0)
        s = tl.where(vis2, s + pb, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v.to(q.dtype), out_dtype=tl.float32)
        m_i = m_new
    slot = (slot_row.to(tl.int64) * H + head) * S + split
    tl.store(ML + 2 * slot, m_i, mask=rows < G)
    tl.store(ML + 2 * slot + 1, l_i, mask=rows < G)
    tl.store(ACC + slot[:, None] * D + offs_d[None, :], acc, mask=(rows < G)[:, None])


@triton.jit
def _rel_attn_split_reduce(ML, ACC, QSL, OUT, stride_ot, stride_oh,
                           H: tl.constexpr, D: tl.constexpr, S: tl.constexpr, WIDTH: tl.constexpr = 1):
    req = tl.program_id(0) // WIDTH
    head = tl.program_id(1)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    slot_row = req
    if WIDTH > 1:
        pos = tl.program_id(0) % WIDTH
        if pos >= q_len:
            return
        q_start += pos
        slot_row = q_start
    if q_len > 0:
        offs_s = tl.arange(0, S)
        offs_d = tl.arange(0, D)
        slot = (slot_row.to(tl.int64) * H + head) * S + offs_s
        m = tl.load(ML + 2 * slot)
        l = tl.load(ML + 2 * slot + 1)
        big = tl.maximum(tl.max(m, axis=0), 0.0)
        w = tl.exp(m - big)
        acc = tl.load(ACC + slot[:, None] * D + offs_d[None, :])
        num = tl.sum(acc * w[:, None], axis=0)
        den = tl.exp(0.0 - big) + tl.sum(l * w, axis=0)
        tl.store(OUT + q_start.to(tl.int64) * stride_ot + head * stride_oh + offs_d, num / den)


_LOG2E = 1.4426950408889634074
PREFILL_BIAS_BYTES_FP16 = 104 << 20


@triton.jit
def _rel_attn_fast_prefill(
    Q, CACHE, BT, SEQ, QSL, TILES, P, SINK, OUT,
    stride_qt, stride_qh, stride_cb, stride_ch, stride_cn,
    stride_bt, stride_st, stride_ot, stride_oh,
    scale2, log2e, window, E, first_kv_head,
    BIAS_HEADS: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    tile = tl.program_id(0)
    local_kvh = tl.program_id(1)
    kvh = first_kv_head + local_kvh
    req = tl.load(TILES + 2 * tile)
    if req < 0:
        return
    q0 = tl.load(TILES + 2 * tile + 1)
    q_start = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - q_start
    seq_len = tl.load(SEQ + req)
    ctx = seq_len - q_len
    TQ: tl.constexpr = BLOCK_M // G
    rows = tl.arange(0, BLOCK_M)
    tq = rows // G
    hg = rows - tq * G
    tok = q0 + tq
    row_ok = (tq < TQ) & (tok < q_len)
    head = kvh * G + hg
    tglob = (q_start + tok).to(tl.int64)
    qpos = ctx + tok
    offs_d = tl.arange(0, D)
    q = tl.load(Q + tglob[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    if NO_TC:
        q = q.to(tl.float32)
    sink_v = tl.load(SINK + tglob * stride_st + head, mask=row_ok, other=0.0).to(tl.float32)
    m_i = sink_v * log2e
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    last_tok = tl.minimum(q0 + TQ, q_len) - 1
    k_end = ctx + last_tok + 1
    k_begin = 0
    if window > 0:
        k_begin = tl.maximum(0, ctx + q0 - window + 1)
    bt_row = BT + req.to(tl.int64) * stride_bt
    offs_n = tl.arange(0, BLOCK_N)

    # Phase 1: Far unmasked tiles (all keys have d >= E and d > 0) -> zero P loads, zero masks.
    far_limit = ctx + q0 - E + 1
    far_end = k_begin
    if window == 0 and far_limit > k_begin:
        n_far = (far_limit - k_begin) // BLOCK_N
        far_end = k_begin + n_far * BLOCK_N

    for k0 in range(k_begin, far_end, BLOCK_N):
        kpos = k0 + offs_n
        blk = tl.load(bt_row + kpos // PAGE).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (kpos % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :])
        v = tl.load(base[:, None] + D + offs_d[None, :])
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale2
        else:
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale2
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    # Phase 2: Near / causal tiles (d < E possible or causal boundary).
    p_row = P + (tglob * BIAS_HEADS + local_kvh * G + hg) * E
    for k0 in range(far_end, k_end, BLOCK_N):
        kpos = k0 + offs_n
        k_ok = kpos < k_end
        blk = tl.load(bt_row + kpos // PAGE, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * stride_cb + kvh * stride_ch + (kpos % PAGE) * stride_cn
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if NO_TC:
            s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale2
        else:
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale2
        d = qpos[:, None] - kpos[None, :]
        vis = (d >= 0) & k_ok[None, :] & row_ok[:, None]
        if window > 0:
            vis = vis & (d < window)
        in_e = vis & (d < E)
        pb = tl.load(p_row[:, None] + d, mask=in_e, other=0.0).to(tl.float32)
        s = tl.where(vis, s + pb, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if NO_TC:
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(OUT + tglob[:, None] * stride_ot + head[:, None] * stride_oh + offs_d[None, :],
             out, mask=row_ok[:, None])


def _bias_fp16_log2e(bias: torch.Tensor) -> torch.Tensor:
    table = getattr(bias, "_inkling_bias_fp16_log2e", None)
    if table is None or table.device != bias.device:
        table = (bias.float() * _LOG2E).half().contiguous()
        try:
            bias._inkling_bias_fp16_log2e = table
        except AttributeError:
            pass
    return table


BLOCK_M = 64
BLOCK_N = 64
PREFILL_BIAS_BYTES = 384 << 20
SPLITS = int(os.environ.get("KAILLM_INKLING_SPLITS", "16"))
SPARK_VERIFY_ROW_BIAS = os.environ.get("KAILLM_SPARK_DSPARK5_ROW_BIAS") == "1"
FP8_QUERIES = os.environ.get("KAILLM_INKLING_FP8_QUERIES") == "1"
# FP8 E4M3 caches: Triton's fp8e4nv needs sm >= 8.9; below it (sm_80 / sm_86) the kernels read the cache bytes as uint8
# and widen them in software (_e4m3_soft, the same values).  KAILLM_INKLING_FP8_SOFT=1 forces that path on any GPU
# (A / B checks against the hardware conversion), 0 never uses it.
_FP8_SOFT_ENV = os.environ.get("KAILLM_INKLING_FP8_SOFT", "auto")
_FP8_SOFT: dict = {}


def fp8_soft(device) -> bool:
    if _FP8_SOFT_ENV in ("0", "1"):
        return _FP8_SOFT_ENV == "1"
    key = str(device)
    if key not in _FP8_SOFT:
        _FP8_SOFT[key] = torch.cuda.get_device_capability(device) < (8, 9)
    return _FP8_SOFT[key]


def _cached_bias_t_log2(bias: torch.Tensor) -> torch.Tensor:
    t = getattr(bias, "_inkling_bias_t_log2", None)
    if t is None or t.device != bias.device:
        t = (bias.float() * LOG2E).t().contiguous()
        try:
            bias._inkling_bias_t_log2 = t
        except AttributeError:
            pass
    return t


def _cached_bias_h_log2(bias: torch.Tensor) -> torch.Tensor:
    t = getattr(bias, "_inkling_bias_h_log2", None)
    if t is None or t.device != bias.device:
        t = (bias.float() * LOG2E).half().t().contiguous()
        try:
            bias._inkling_bias_h_log2 = t
        except AttributeError:
            pass
    return t


def tiles_for(md, G: int, tokens: int, block_m: int | None = None):
    fixed = getattr(md, "tiles", None)
    if fixed is not None:
        return fixed
    bm = BLOCK_M if block_m is None else int(block_m)
    cache = {}
    if md.query_start_loc.is_cuda:
        from .conv_graph import forward_plan_cache
        cache = forward_plan_cache()
    key = ("attention", id(md), G, tokens) if bm == BLOCK_M else ("attention", id(md), G, tokens, bm)
    if key in cache:
        return cache[key]
    width = bm // G
    offsets = md.query_start_loc
    requests = offsets.shape[0] - 1
    counts = (offsets[1:] - offsets[:-1] + width - 1) // width
    ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    size = triton.cdiv(tokens, width) + requests - 1
    indices = torch.arange(size, device=offsets.device, dtype=torch.int32)
    owner = torch.searchsorted(ends, indices, right=True, out_int32=True)
    safe_owner = owner.clamp_max(requests - 1).long()
    first = (indices - (ends - counts)[safe_owner]) * width
    table = torch.stack((torch.where(owner < requests, owner, -1), first), dim=1)
    cache[key] = table
    return table


def bias_table(rel, bias, sink):
    T, H, R = rel.shape
    table = getattr(bias, "_inkling_table", None)
    if table is None or table.device != bias.device:
        table = torch.cat([bias.float(), bias.new_zeros(1, bias.shape[1]).float()], dim=0)
        try:
            bias._inkling_table = table
        except AttributeError:
            pass
    P = (rel.reshape(T * H, R).float() @ table.t()).view(T, H, -1)
    return P.sub_(sink[..., None]).contiguous()


def verification_bias_table(rel, bias, sink):
    return torch.cat([bias_table(rel[i:i+1], bias, sink[i:i+1]) for i in range(rel.shape[0])], dim=0)


@triton.jit
def _cublas_attn_online_softmax_kernel(
    S_PTR, P_PTR, M_PTR, L_PTR, ALPHA_PTR,
    stride_s, stride_p,
    q0_pos, k0_pos, tk, scale, win_i, extent, TQ,
    G: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Pure elementwise online softmax + bias + causal/window mask (ZERO tl.dot -> safe on no-TC TU116)."""
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_ok = offs_n < tk
    s_row = S_PTR + row.to(tl.int64) * stride_s + offs_n
    s = tl.load(s_row, mask=n_ok, other=float("-inf")).to(tl.float32) * scale
    if HAS_MASK:
        in_kv = row % (TQ * G)
        qt = in_kv // G
        qpos = q0_pos + qt
        kpos = k0_pos + offs_n
        d = qpos - kpos
        vis = n_ok & (d >= 0)
        if win_i > 0:
            vis = vis & (d < win_i)
        if HAS_BIAS:
            in_e = vis & (d < extent)
            p_row = P_PTR + row.to(tl.int64) * stride_p
            pb = tl.load(p_row + tl.where(in_e, d, 0), mask=in_e, other=0.0)
            s = s + pb
        s = tl.where(vis, s, float("-inf"))
    else:
        s = tl.where(n_ok, s, float("-inf"))

    m_old = tl.load(M_PTR + row)
    l_old = tl.load(L_PTR + row)
    m_blk = tl.max(s, axis=0)
    m_new = tl.maximum(m_old, m_blk)
    alpha = tl.exp(m_old - m_new)
    p = tl.where(s > float("-inf"), tl.exp(s - m_new), 0.0)
    l_new = l_old * alpha + tl.sum(p, axis=0)
    tl.store(M_PTR + row, m_new)
    tl.store(L_PTR + row, l_new)
    tl.store(ALPHA_PTR + row, alpha)
    tl.store(s_row, p.to(S_PTR.dtype.element_ty), mask=n_ok)


def _rel_attention_prefill_cublas_fp32(
    q, rel, sink, bias, cache, md, scale: float, window, extent: int,
    k_contig, v_contig, out: torch.Tensor, *, use_fp16_tc: bool = False,
) -> torch.Tensor:
    """Exact tiled cuBLAS FlashAttention for Turing sm_75 (FP16 HMMA on RTX 20xx, FP32 SGEMM on GTX 16xx).

    Avoids Triton's sm_75 MMA/FP32 register-spill cliffs (10x faster on GTX 1660S, ~50x faster on RTX 2060!).
    """
    dev = q.device
    T, H, D = q.shape
    Hkv = cache.shape[1]
    G = H // Hkv
    page = cache.shape[2]
    win_i = int(window or 0)
    n_rel = rel.shape[-1]
    bt = md.block_table
    qsl_cpu = getattr(md, "query_start_loc_cpu", None)
    seq_cpu = getattr(md, "seq_lens_cpu", None)
    qsl = qsl_cpu.tolist() if isinstance(qsl_cpu, torch.Tensor) else (list(qsl_cpu) if qsl_cpu is not None else md.query_start_loc.cpu().tolist())
    sls = seq_cpu.tolist() if isinstance(seq_cpu, torch.Tensor) else (list(seq_cpu) if seq_cpu is not None else md.seq_lens.cpu().tolist())
    num_reqs = len(qsl) - 1

    bias_f = bias.float().contiguous()
    use_contig_all = (
        getattr(md, "all_zero_ctx", False) and k_contig is not None and v_contig is not None
        and k_contig.shape[0] >= T and v_contig.shape[0] >= T
    )
    TQ = 128
    TK = 1024
    k_scale = 1.0 if use_fp16_tc else float(scale)

    for r in range(num_reqs):
        q_start = int(qsl[r])
        q_len = int(qsl[r + 1]) - q_start
        if q_len <= 0:
            continue
        seq_len = int(sls[r])
        ctx = seq_len - q_len
        use_contig = use_contig_all and ctx == 0

        for q0 in range(0, q_len, TQ):
            q1 = min(q0 + TQ, q_len)
            tq = q1 - q0
            rows = Hkv * tq * G
            if use_fp16_tc:
                # Pre-scale q by 1/sqrt(D) before FP16 HMMA bmm so scores stay in [-20, 20] (zero FP16 overflow).
                q_blk = (
                    (q[q_start + q0 : q_start + q1].float() * float(scale)).to(torch.float16)
                    .view(tq, Hkv, G, D).permute(1, 0, 2, 3)
                    .reshape(Hkv, tq * G, D).contiguous()
                )
            else:
                q_blk = (
                    q[q_start + q0 : q_start + q1].float()
                    .view(tq, Hkv, G, D).permute(1, 0, 2, 3)
                    .reshape(Hkv, tq * G, D).contiguous()
                )
            m_i = (
                sink[q_start + q0 : q_start + q1].float()
                .view(tq, Hkv, G).permute(1, 0, 2)
                .reshape(rows).contiguous()
            )
            l_i = torch.ones((rows,), dtype=torch.float32, device=dev)
            alpha = torch.empty((rows,), dtype=torch.float32, device=dev)
            acc = torch.zeros((Hkv, tq * G, D), dtype=torch.float32, device=dev)

            k_end = ctx + q1
            k_begin = max(0, ctx + q0 - win_i + 1) if win_i > 0 else 0
            P_blk = None

            for k0 in range(k_begin, k_end, TK):
                k1 = min(k0 + TK, k_end)
                tk = k1 - k0
                if use_contig:
                    if use_fp16_tc:
                        k_blk = k_contig[q_start + k0 : q_start + k1].to(torch.float16).transpose(0, 1).contiguous()
                        v_blk = v_contig[q_start + k0 : q_start + k1].to(torch.float16).transpose(0, 1).contiguous()
                    else:
                        k_blk = k_contig[q_start + k0 : q_start + k1].float().transpose(0, 1).contiguous()
                        v_blk = v_contig[q_start + k0 : q_start + k1].float().transpose(0, 1).contiguous()
                else:
                    p0 = k0 // page
                    p1 = (k1 + page - 1) // page
                    k_pages = bt[r, p0:p1].long()
                    kv_flat = cache.index_select(0, k_pages).permute(1, 0, 2, 3).reshape(Hkv, (p1 - p0) * page, 2 * D)
                    off = k0 - p0 * page
                    kv_slice = kv_flat[:, off : off + tk, :]
                    if use_fp16_tc:
                        if kv_slice.dtype != torch.float16:
                            kv_slice = kv_slice.to(torch.float16)
                    else:
                        kv_slice = kv_slice.float()
                    k_blk = kv_slice[:, :, :D].contiguous()
                    v_blk = kv_slice[:, :, D:].contiguous()

                # Batched cuBLAS GEMM: 19.4 TF FP16 HMMA (FP32 accum) on RTX 20xx, 2.33 TF FP32 SGEMM on GTX 16xx!
                s = torch.bmm(q_blk, k_blk.transpose(1, 2))

                d_min = (ctx + q0) - (k1 - 1)
                d_max = (ctx + q1 - 1) - k0
                need_bias = (extent > 0) and (d_min < extent)
                need_mask = need_bias or (d_min < 0) or (win_i > 0 and d_max >= win_i)
                if need_bias and P_blk is None:
                    rel_h = (
                        rel[q_start + q0 : q_start + q1].float()
                        .view(tq, Hkv, G, n_rel).permute(1, 0, 2, 3)
                        .reshape(rows, n_rel).contiguous()
                    )
                    P_blk = torch.mm(rel_h, bias_f.t())

                bn = triton.next_power_of_2(max(16, tk))
                s2d = s.view(rows, tk)
                _cublas_attn_online_softmax_kernel[(rows,)](
                    s2d,
                    P_blk if need_bias else s2d,
                    m_i, l_i, alpha,
                    s2d.stride(0), P_blk.stride(0) if need_bias else 0,
                    ctx + q0, k0, tk, k_scale, win_i, int(extent), tq,
                    G=G, HAS_MASK=need_mask, HAS_BIAS=need_bias, BLOCK_N=bn,
                    num_warps=4,
                )
                acc.mul_(alpha.view(Hkv, tq * G, 1))
                if use_fp16_tc:
                    acc.add_(torch.bmm(s, v_blk).float())
                else:
                    acc.baddbmm_(s, v_blk)

            out[q_start + q0 : q_start + q1] = (
                (acc / l_i.view(Hkv, tq * G, 1))
                .view(Hkv, tq, G, D).permute(1, 0, 2, 3).reshape(tq, H, D)
            )
    return out


def rel_attention_triton(q, rel, sink, bias, positions, cache, md, scale: float, window, extent: int,
                         k_contig=None, v_contig=None, quest_kmin=None, quest_kmax=None, gate=None):
    """q [T, H, D], rel [T, H, n_rel], sink [T, H], bias [extent, n_rel]; cache [B, Hkv, bs, 2D] -> [T, H, D] f32.
    gate (the attention gate's logits [T, H * D], 16-bit): where the path taken can apply it and quantize the gated
    output in its own launch (attn_cuda.flash_verify_g3 on AMD RDNA), the result is that pair instead."""
    T, H, D = q.shape
    if cache.shape[2] != 16:                 # a larger block size: the kernels written for 16-token pages still apply
        from .attention import pages16
        cache, md = pages16(cache, md)
    Hkv = cache.shape[1]
    G = H // Hkv
    fp8 = cache.dtype in (torch.uint8, torch.float8_e4m3fn)
    soft = fp8 and fp8_soft(q.device)
    if fp8:
        cache = cache.view(torch.uint8 if soft else torch.float8_e4m3fn)
    if soft and FP8_QUERIES:
        raise ValueError("KAILLM_INKLING_FP8_QUERIES=1 needs Triton's fp8e4nv (sm >= 8.9)")
    bt = md.block_table
    decode = getattr(md, "tiles", None) is not None
    width = getattr(md, "verify_width", 1)
    serial_attention = decode or width > 1 and SPLITS > 1
    win_i = int(window or 0)
    fast_ok = (rel.shape[-1] == 16 and not chima_verifier.active()
               and not (SPARK_VERIFY_ROW_BIAS and width == T and spark_verify_router.active()))

    # Opt-in (--trust-me-bro): maintain exact BF16 per-page K min/max metadata on global layers
    use_quest = (quest_kmin is not None and quest_kmax is not None and win_i == 0 and cache.shape[2] == 16)
    if use_quest:
        n_reqs_u = md.tiles.shape[0] if decode else md.num_reqs
        max_new_p = 1 if decode else ((md.max_query_len + 15) // 16 + 1)
        _quest_update_pages_kernel[(max_new_p, n_reqs_u * Hkv)](
            cache, bt, md.seq_lens, md.query_start_loc, quest_kmin, quest_kmax,
            cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0),
            quest_kmin.stride(0), quest_kmin.stride(1),
            HKV=Hkv, D=D, PAGE=16, num_warps=4)

    tmb_level = blackwell.trust_me_bro_level()
    default_q_budget = "64" if tmb_level >= 3 else ("112" if tmb_level >= 2 else "256")
    default_q_sink = "4" if tmb_level >= 2 else "8"
    default_q_local = "16" if tmb_level >= 3 else ("32" if tmb_level >= 2 else "64")
    quest_budget_cfg = int(os.environ.get("KAILLM_QUEST_BUDGET", default_q_budget))
    quest_sink_cfg = int(os.environ.get("KAILLM_QUEST_SINK_PAGES", default_q_sink))
    quest_local_cfg = int(os.environ.get("KAILLM_QUEST_LOCAL_PAGES", default_q_local))
    no_tc = not blackwell.has_tensor_cores(q.device)
    # the Triton kernels' tl.dot: BF16 on matrix hardware (tensor cores, WMMA on AMD RDNA 3), else IEEE float32
    dot_f32 = not blackwell.triton_dot_tc(q.device) or os.getenv("KAILLM_INKLING_ATTN_DOT_F32") == "1"
    # one pipeline stage: with float32 dots, and on AMD RDNA 3, where a second stage doubles a tile's shared memory
    # and halves the speed of every kernel here
    rdna = blackwell.is_rocm_rdna(q.device)
    one_stage = dot_f32 or rdna
    is_turing = blackwell.is_turing(q.device)
    cuda_g3_ok = (
        blackwell.enabled(q) and H == 24 and Hkv == 8 and D == 128 and extent == 1024
        and cache.dtype in (torch.bfloat16, torch.float16) and cache.shape[2] == 16
        and not getattr(md, "one_pass_decode", False) and not chima_verifier.active()
        and fast_ok
    )
    if cuda_g3_ok and decode and width == 1 and os.getenv("KAILLM_INKLING_CUDA_ATTN_DECODE", "1") != "0":
        from .attn_cuda import flash_decode_g3, flash_quest_decode_g3, quest_score_g3
        if use_quest and bt.shape[1] > quest_budget_cfg and os.getenv("KAILLM_INKLING_CUDA_QUEST", "1") != "0":
            requests = md.tiles.shape[0]
            budget = min(quest_budget_cfg, bt.shape[1])
            scores = quest_score_g3(q, quest_kmin, quest_kmax, md, requests, 1, quest_sink_cfg, quest_local_cfg)
            sel_pages = torch.topk(scores, k=budget, dim=-1, sorted=False).indices.to(torch.int32)
            return flash_quest_decode_g3(q, rel, sink, bias, cache, sel_pages, md, float(scale), extent, budget)
        if not (use_quest and bt.shape[1] > quest_budget_cfg):
            return flash_decode_g3(q, rel, sink, bias, cache, md, float(scale), window, extent)
    ampere_3090 = blackwell.is_ampere(q.device) and blackwell.sm_count(q.device) >= 80
    if (cuda_g3_ok and not blackwell.is_gb10(q.device) and not ampere_3090
            and serial_attention and SPLITS > 1 and 2 <= width <= 8 and md.max_query_len <= 8
            and os.getenv("KAILLM_INKLING_CUDA_ATTN_VERIFY", "1") != "0"):
        from .attn_cuda import flash_verify_g3, quest_score_g3
        if use_quest and bt.shape[1] > quest_budget_cfg and os.getenv("KAILLM_INKLING_CUDA_QUEST", "1") != "0":
            if md.num_reqs <= 2:
                requests = md.num_reqs
                budget = min(quest_budget_cfg, bt.shape[1])
                scores = quest_score_g3(q, quest_kmin, quest_kmax, md, requests, width, quest_sink_cfg, quest_local_cfg)
                sel_pages = torch.topk(scores, k=budget, dim=-1, sorted=False).indices.to(torch.int32)
                return flash_verify_g3(q, rel, sink, bias, cache, md, float(scale), window, extent,
                                       width, sel_pages=sel_pages, budget=budget)
        elif not (use_quest and bt.shape[1] > quest_budget_cfg):
            # Roofline-optimal dispatch: CUDA G=3 Page-in-SMEM wins 1.75-1.87x on SWA (22/28 layers) & short ctx;
            # on Turing sm_75 (both RTX 20xx & GTX 16xx), always prefer pure-SIMT flash_verify_g3 over Triton!
            # Triton BF16 Tensor Cores win on long full-attention verify on Ampere/Blackwell.
            max_seq = int(getattr(md, "max_seq_len", 0) or 0)
            if no_tc or is_turing or win_i > 0 or (0 < max_seq <= 1536):
                return flash_verify_g3(q, rel, sink, bias, cache, md, float(scale), window, extent, width, gate=gate)

    qdt = (torch.float16 if is_turing else torch.bfloat16) if fp8 and not FP8_QUERIES else (torch.float8_e4m3fn if fp8 else cache.dtype)
    q = q.contiguous()
    if q.dtype != qdt:
        q = q.to(qdt)
    out = torch.empty(T, H, D, dtype=torch.float32, device=q.device)

    if serial_attention and SPLITS > 1 and not getattr(md, "one_pass_decode", False):
        if fast_ok and width == 1:
            requests = md.tiles.shape[0]
            bias_t_l2 = _cached_bias_t_log2(bias)
            rel_c = rel if rel.stride(-1) == 1 else rel.contiguous()
            sink_c = sink if sink.stride(-1) == 1 else sink.contiguous()
            if use_quest and bt.shape[1] > quest_budget_cfg:
                budget = min(quest_budget_cfg, bt.shape[1])
                sink_p = quest_sink_cfg
                local_p = quest_local_cfg
                scores = torch.empty((requests, Hkv, bt.shape[1]), dtype=torch.float32, device=q.device)
                score_s = 16 if requests <= 2 else (8 if requests <= 8 else 4)
                _quest_score_pages_kernel[(requests, Hkv, score_s)](
                    q, quest_kmin, quest_kmax, bt, md.seq_lens, md.query_start_loc, scores,
                    q.stride(0), q.stride(1), quest_kmin.stride(0), quest_kmin.stride(1),
                    bt.stride(0), scores.stride(0), scores.stride(1), bt.shape[1],
                    SINK_P=sink_p, LOCAL_P=local_p, G=G, D=D, PAGE=16, S=score_s,
                    BLOCK_M=max(16, triton.next_power_of_2(G)), BLOCK_P=64, NO_TC=dot_f32,
                    num_warps=4, num_stages=1 if one_stage else 2)
                sel_pages = torch.topk(scores, k=budget, dim=-1, sorted=False).indices.to(torch.int32)
                S = 16 if requests <= 2 else (8 if requests <= 8 else 4)
                ml = torch.empty(requests, H, S, 2, dtype=torch.float32, device=q.device)
                acc = torch.empty(requests, H, S, D, dtype=torch.float32, device=q.device)
                _decode_quest_exp2_split_kernel[(requests, Hkv, S)](
                    q, rel_c, bias_t_l2, cache, bt, sel_pages, md.seq_lens, md.query_start_loc, ml, acc,
                    q.stride(0), q.stride(1), rel_c.stride(0), rel_c.stride(1),
                    cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0),
                    sel_pages.stride(0), sel_pages.stride(1),
                    float(scale) * LOG2E, int(extent), budget,
                    H=H, G=G, D=D, PAGE=16, S=S, BLOCK_M=max(16, triton.next_power_of_2(G)), BLOCK_N=64,
                    NO_TC=dot_f32, num_warps=4, num_stages=1 if one_stage else 2)
                _decode_exp2_reduce[(requests, H)](
                    ml, acc, sink_c, md.query_start_loc, out, sink_c.stride(0), out.stride(0), out.stride(1),
                    H=H, D=D, S=S, num_warps=4)
                return out
            if win_i > 0:
                S = 16 if requests <= 2 else 8
                bn = 64
            else:
                S = 32 if requests <= 2 else 16
                bn = 64 if is_turing else (128 if requests <= 2 else 64)
            ml = torch.empty(requests, H, S, 2, dtype=torch.float32, device=q.device)
            acc = torch.empty(requests, H, S, D, dtype=torch.float32, device=q.device)
            _decode_exp2_split_kernel[(requests, Hkv, S)](
                q, rel_c, bias_t_l2, cache, bt, md.seq_lens, md.query_start_loc, ml, acc,
                q.stride(0), q.stride(1), rel_c.stride(0), rel_c.stride(1),
                cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0),
                float(scale) * LOG2E, win_i, int(extent),
                H=H, G=G, D=D, PAGE=cache.shape[2], S=S, BLOCK_M=max(16, triton.next_power_of_2(G)), BLOCK_N=bn,
                NO_TC=dot_f32, num_warps=4, num_stages=1 if one_stage else 2)
            _decode_exp2_reduce[(requests, H)](
                ml, acc, sink_c, md.query_start_loc, out, sink_c.stride(0), out.stride(0), out.stride(1),
                H=H, D=D, S=S, num_warps=4)
            return out

        if fast_ok and 2 <= width <= 16:
            requests = md.num_reqs
            bm_v = triton.next_power_of_2(max(16, width * G))
            bias_t_l2 = _cached_bias_t_log2(bias)
            rel_c = rel if rel.stride(-1) == 1 else rel.contiguous()
            sink_c = sink if sink.stride(-1) == 1 else sink.contiguous()
            if use_quest and bt.shape[1] > quest_budget_cfg:
                budget = min(quest_budget_cfg, bt.shape[1])
                sink_p = quest_sink_cfg
                local_p = quest_local_cfg
                scores = torch.empty((requests, Hkv, bt.shape[1]), dtype=torch.float32, device=q.device)
                score_s = 16 if requests <= 2 else (8 if requests <= 8 else 4)
                _quest_score_verify_pages_kernel[(requests, Hkv, score_s)](
                    q, quest_kmin, quest_kmax, bt, md.seq_lens, md.query_start_loc, scores,
                    q.stride(0), q.stride(1), quest_kmin.stride(0), quest_kmin.stride(1),
                    bt.stride(0), scores.stride(0), scores.stride(1), bt.shape[1],
                    SINK_P=sink_p, LOCAL_P=local_p, G=G, D=D, PAGE=16, S=score_s,
                    WIDTH=width, BLOCK_M=bm_v, BLOCK_P=64, NO_TC=dot_f32,
                    num_warps=4, num_stages=1 if one_stage else 2)
                sel_pages = torch.topk(scores, k=budget, dim=-1, sorted=False).indices.to(torch.int32)
                S = 16 if requests <= 2 else (8 if requests <= 8 else 4)
                ml = torch.empty(T, H, S, 2, dtype=torch.float32, device=q.device)
                acc = torch.empty(T, H, S, D, dtype=torch.float32, device=q.device)
                _verify_quest_exp2_split_kernel[(requests, Hkv, S)](
                    q, rel_c, bias_t_l2, cache, bt, sel_pages, md.seq_lens, md.query_start_loc, ml, acc,
                    q.stride(0), q.stride(1), rel_c.stride(0), rel_c.stride(1),
                    cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0),
                    sel_pages.stride(0), sel_pages.stride(1),
                    float(scale) * LOG2E, int(extent), budget,
                    H=H, G=G, D=D, PAGE=16, S=S, WIDTH=width, BLOCK_M=bm_v, BLOCK_N=64,
                    NO_TC=dot_f32, num_warps=4, num_stages=1 if one_stage else 2)
                _verify_fused_exp2_reduce[(requests * width, H)](
                    ml, acc, sink_c, md.query_start_loc, out, sink_c.stride(0), out.stride(0), out.stride(1),
                    H=H, D=D, S=S, WIDTH=width, num_warps=4)
                return out
            gb10 = blackwell.is_gb10(q.device)
            if ampere_3090:
                # RTX 3090 (82 SMs): Triton BF16 TC verify beats CUDA flash_verify_g3 1.9-3.9x on SWA and full
                if win_i > 0:
                    S = 16 if requests <= 2 else 8
                    nw_v = 8 if requests == 1 else 4
                else:
                    S = 32
                    nw_v = 4
            else:
                if win_i > 0:
                    S = 16 if requests <= 2 else 8
                elif gb10:
                    S = 16 if requests <= 2 else 8
                else:
                    S = 32 if requests <= 2 else 16
                nw_v = 8 if (gb10 and win_i == 0) else 4
            bn_v = 64 if is_turing else (128 if (bm_v == 16 and win_i == 0 and requests <= 2) else 64)
            ml = torch.empty(T, H, S, 2, dtype=torch.float32, device=q.device)
            acc = torch.empty(T, H, S, D, dtype=torch.float32, device=q.device)
            _verify_fused_exp2_split_kernel[(requests, Hkv, S)](
                q, rel_c, bias_t_l2, cache, bt, md.seq_lens, md.query_start_loc, ml, acc,
                q.stride(0), q.stride(1), rel_c.stride(0), rel_c.stride(1),
                cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0),
                float(scale) * LOG2E, win_i, int(extent),
                H=H, G=G, D=D, PAGE=cache.shape[2], S=S, WIDTH=width, BLOCK_M=bm_v, BLOCK_N=bn_v,
                NO_TC=dot_f32, num_warps=nw_v, num_stages=1 if one_stage else 2)
            _verify_fused_exp2_reduce[(requests * width, H)](
                ml, acc, sink_c, md.query_start_loc, out, sink_c.stride(0), out.stride(0), out.stride(1),
                H=H, D=D, S=S, WIDTH=width, num_warps=4)
            return out

        # Fallback path (e.g. chima_verifier or width > 8)
        block_m = max(16, triton.next_power_of_2(G))
        if width > 1 and 1 < T <= 6 and md.num_reqs == 1 and (
            chima_verifier.active() or (SPARK_VERIFY_ROW_BIAS and width == T and spark_verify_router.active())
        ):
            P = verification_bias_table(rel, bias, sink)
        else:
            P = bias_table(rel, bias, sink)
        requests = md.num_reqs if width > 1 else md.tiles.shape[0]
        rows = T if width > 1 else requests
        S = triton.next_power_of_2(SPLITS)
        ml = torch.empty(rows, H, S, 2, dtype=torch.float32, device=q.device)
        acc = torch.empty(rows, H, S, D, dtype=torch.float32, device=q.device)
        _rel_attn_split_kernel[(requests * width, Hkv, S)](
            q, cache, bt, md.seq_lens, md.query_start_loc, P, ml, acc,
            q.stride(0), q.stride(1), cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0),
            float(scale), win_i, int(extent),
            H=H, G=G, D=D, PAGE=cache.shape[2], S=S, BLOCK_M=block_m, BLOCK_N=BLOCK_N, WIDTH=width,
            FP8_SOFT=soft, NO_TC=dot_f32, num_warps=4, num_stages=1 if one_stage else 2)
        _rel_attn_split_reduce[(requests * width, H)](ml, acc, md.query_start_loc, out, out.stride(0), out.stride(1),
                                                      H=H, D=D, S=S, WIDTH=width, num_warps=4)
        return out

    if ((dot_f32 or is_turing) and not decode and not serial_attention and not fp8 and T >= 16
            and cache.dtype in (torch.bfloat16, torch.float16) and not chima_verifier.active()
            and not torch.cuda.is_current_stream_capturing()
            and os.getenv("KAILLM_INKLING_TURING_CUBLAS_ATTN", os.getenv("KAILLM_INKLING_NOTC_CUBLAS_ATTN", "1")) != "0"):
        return _rel_attention_prefill_cublas_fp32(
            q, rel, sink, bias, cache, md, float(scale), window, int(extent),
            k_contig, v_contig, out, use_fp16_tc=(not dot_f32),
        )

    # Fast prefill path (Blackwell/Ampere/Turing: contiguous zero-ctx or paged ctx > 0, FP16 P + exp2 + Phase-1 skip bias)
    # RTX 3090 (sm_86, 99 KB SMEM) & Turing (sm_75, 64 KB SMEM): BM=32 BN=64 w4 fits SMEM cleanly
    # AMD RDNA 3 (64 KB of shared memory per workgroup): BM=64 BN=32 w4 in one stage, the fastest of the tiles that fit
    small_smem = ampere_3090 or is_turing
    pf_bm, pf_bn, pf_nw = (64, 32, 4) if rdna else (32, 64, 4) if small_smem else (BLOCK_M, 128, 8)
    pf_stages = 1 if one_stage else 2
    pf_env = os.getenv("KAILLM_INKLING_PREFILL_ATTN_TILE")       # "block_m,block_n,warps,stages", for tuning
    if pf_env:
        pf_bm, pf_bn, pf_nw, pf_stages = (int(v) for v in pf_env.split(","))
    tiles = tiles_for(md, G, T)
    block_m = max(16, triton.next_power_of_2(G)) if serial_attention else (32 if is_turing else BLOCK_M)
    if (blackwell.enabled(q) and fast_ok and not decode and not serial_attention
            and cache.dtype in (torch.bfloat16, torch.float16)
            and os.getenv("KAILLM_INKLING_FAST_PREFILL_ATTN", "1") != "0"):
        if pf_bm != BLOCK_M:
            tiles = tiles_for(md, G, T, block_m=pf_bm)
        bias_h_l2 = _cached_bias_h_log2(bias)
        sink_c = sink if sink.stride(-1) == 1 else sink.contiguous()
        bytes_per_kv_head = max(1, T * G * extent * 2)
        total_mem = blackwell.total_memory_bytes(q.device) or torch.cuda.get_device_properties(q.device).total_memory
        bias_budget = PREFILL_BIAS_BYTES_FP16 if total_mem >= 22 * (1024 ** 3) else ((16 << 20) if total_mem <= 12 * (1024 ** 3) else (32 << 20))
        group = min(Hkv, max(1, bias_budget // bytes_per_kv_head))
        use_contig = (getattr(md, "all_zero_ctx", False) and k_contig is not None and v_contig is not None
                      and k_contig.dtype == q.dtype and v_contig.dtype == q.dtype)
        for first in range(0, Hkv, group):
            count = min(group, Hkv - first)
            qh = slice(first * G, (first + count) * G)
            P = (rel[:, qh].half().reshape(T * count * G, 16) @ bias_h_l2).view(T, count * G, extent)
            if use_contig:
                _prefill_contig_exp2_kernel[(tiles.shape[0], count)](
                    q, k_contig, v_contig, sink_c, P, md.query_start_loc, tiles, out,
                    q.stride(0), q.stride(1), k_contig.stride(0), k_contig.stride(1),
                    v_contig.stride(0), v_contig.stride(1), sink_c.stride(0), out.stride(0), out.stride(1),
                    float(scale) * LOG2E, win_i, int(extent), first,
                    BIAS_HEADS=count * G, G=G, D=D, BLOCK_M=pf_bm, BLOCK_N=pf_bn,
                    NO_TC=dot_f32, num_warps=pf_nw, num_stages=pf_stages)
            else:
                _prefill_paged_exp2_kernel[(tiles.shape[0], count)](
                    q, sink_c, P, cache, bt, md.seq_lens, md.query_start_loc, tiles, out,
                    q.stride(0), q.stride(1), sink_c.stride(0),
                    cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0), out.stride(0), out.stride(1),
                    float(scale) * LOG2E, win_i, int(extent), first,
                    BIAS_HEADS=count * G, G=G, D=D, PAGE=cache.shape[2], BLOCK_M=pf_bm, BLOCK_N=pf_bn,
                    NO_TC=dot_f32, num_warps=pf_nw, num_stages=pf_stages)
            del P
        return out
    if block_m != BLOCK_M and not serial_attention:
        tiles = tiles_for(md, G, T, block_m=block_m)
    bytes_per_kv_head = max(1, T * G * (extent + 1) * 4)
    group = Hkv if decode else min(Hkv, max(1, (64 << 20) // bytes_per_kv_head))
    for first in range(0, Hkv, group):
        count = min(group, Hkv - first)
        query_heads = slice(first * G, (first + count) * G)
        P = bias_table(rel[:, query_heads], bias, sink[:, query_heads])
        _rel_attn_kernel[(tiles.shape[0], count)](
            q, cache, bt, md.seq_lens, md.query_start_loc, tiles, P, out,
            q.stride(0), q.stride(1), cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0),
            out.stride(0), out.stride(1), float(scale), win_i, int(extent), first,
            BIAS_HEADS=count * G, G=G, D=D, PAGE=cache.shape[2], BLOCK_M=block_m, BLOCK_N=BLOCK_N,
            FP8_SOFT=soft, NO_TC=dot_f32, num_warps=4,
            num_stages=int(os.getenv("KAILLM_INKLING_REL_ATTN_STAGES", "1" if one_stage else "2")))
        del P  # The next GEMM can reuse this group's workspace on the same CUDA stream.
    return out
