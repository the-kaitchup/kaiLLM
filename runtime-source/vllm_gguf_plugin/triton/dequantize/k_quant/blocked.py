# SPDX-License-Identifier: Apache-2.0
"""K-quant dequantization (Q2_K .. Q6_K) by super-block: each program decodes NB super-blocks of 256 values as
[NB, S, L] tiles (S sub-blocks of L values, output position 16 s + l or 32 s + l), so the sub-block scales are
decoded once per sub-block instead of once per value (the per-value kernels next to this module load 6-10 bytes per
output value).

The arithmetic is the per-value kernels' and libggml's `dequantize_row_q*_K`: every product of a quant, a 4-6-bit
scale and an F16 super-block scale is exact in FP32 (at most 25 significant bits for Q6_K's (q - 32) * (sc * d),
which rounds once, as in libggml), and the K types with a min subtract one exact product from another, so each value
is rounded once, whatever the order or FMA contraction.  Results are bit-exact with libggml in FP32 and rounded to
nearest even for FP16 / BF16 (tests/gpu/test_mistral5_linear.py).

Layouts (bytes; d / dmin F16):
    Q2_K  84: scales[16] (lo: scale, hi: min), qs[64], d, dmin.  S = 16, L = 16: s = 8 g + 2 p + h, qs[32 g + 16 h + l]
          >> 2 p
    Q3_K 110: hmask[32], qs[64], scales[12] (16 x 6-bit, -32), d.  S = 16, L = 16: s = 8 n + 2 j + h, qs[32 n + 16 h
          + l] >> 2 j, high bit hmask[16 h + l] bit 4 n + j (clear: -4)
    Q4_K 144: d, dmin, scales[12] (8 x 6-bit scale / min), qs[128].  S = 8, L = 32: qs[32 (s // 2) + l], nibble s % 2
    Q5_K 176: d, dmin, scales[12], qh[32], qs[128].  As Q4_K, + 16 * bit s of qh[l]
    Q6_K 210: ql[128], qh[64], scales[16] (int8), d.  S = 16, L = 16: s = 8 h + 2 k + i, ql[64 h + 32 (k % 2) + 16 i +
          l] nibble k // 2, qh[32 h + 16 i + l] >> 2 k (2 bits), value (q - 32) * (sc * d)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...gemm.utils import load_f16_from_u8
from ..utils import load_q3_k_scale_vector, validate_dequant_args

Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 10, 11, 12, 13, 14
BLOCKS_PER_PROGRAM = 16
_SIZE = {Q2_K: 84, Q3_K: 110, Q4_K: 144, Q5_K: 176, Q6_K: 210}


@triton.jit
def _store(y_ptr, b, bm, s, l, out, L: tl.constexpr, OUT_F32: tl.constexpr):
    ptrs = y_ptr + b[:, None, None] * 256 + s[None, :, None] * L + l[None, None, :]
    m3 = bm[:, None, None]
    if OUT_F32:
        tl.store(ptrs, out, mask=m3)
    else:
        tl.store(ptrs, out.to(y_ptr.dtype.element_ty, fp_downcast_rounding="rtne"), mask=m3)


@triton.jit
def _scale_min_k4(sc_ptr, s, m2):
    """get_scale_min_k4(s, scales) for s in 0..7 (sc_ptr [NB, 1]: the block's 12 scale bytes)."""
    a = tl.load(sc_ptr + s, mask=m2, other=0)                                  # scales[s]
    b = tl.load(sc_ptr + s + 4, mask=m2, other=0)                              # scales[s + 4]
    c = tl.load(sc_ptr + tl.where(s >= 4, s - 4, s), mask=m2, other=0)         # scales[s - 4] (s >= 4)
    sc = tl.where(s < 4, a & 63, (b & 0x0F) | ((c >> 6) << 4))
    mn = tl.where(s < 4, b & 63, (b >> 4) | ((a >> 6) << 4))
    return sc, mn


@triton.jit
def q4_k_blocked_kernel(w_ptr, y_ptr, n_blocks, NB: tl.constexpr, OUT_F32: tl.constexpr):
    b = tl.program_id(axis=0).to(tl.int64) * NB + tl.arange(0, NB)
    bm = b < n_blocks
    base = w_ptr + b * 144
    s = tl.arange(0, 8)
    l = tl.arange(0, 32)
    m2 = bm[:, None]
    sc, mn = _scale_min_k4(base[:, None] + 4, s[None, :], m2)                  # [NB, 8]
    dall = load_f16_from_u8(base, bm).to(tl.float32)
    dmin = load_f16_from_u8(base + 2, bm).to(tl.float32)
    d1 = sc.to(tl.float32) * dall[:, None]
    m1 = mn.to(tl.float32) * dmin[:, None]
    qb = tl.load(base[:, None, None] + 16 + 32 * (s[None, :, None] // 2) + l[None, None, :], mask=bm[:, None, None],
                 other=0)
    q = tl.where((s % 2)[None, :, None] == 0, qb & 0x0F, qb >> 4).to(tl.float32)
    out = q * d1[:, :, None]
    out = out - m1[:, :, None]
    _store(y_ptr, b, bm, s, l, out, 32, OUT_F32)


@triton.jit
def q5_k_blocked_kernel(w_ptr, y_ptr, n_blocks, NB: tl.constexpr, OUT_F32: tl.constexpr):
    b = tl.program_id(axis=0).to(tl.int64) * NB + tl.arange(0, NB)
    bm = b < n_blocks
    base = w_ptr + b * 176
    s = tl.arange(0, 8)
    l = tl.arange(0, 32)
    m2 = bm[:, None]
    m3 = bm[:, None, None]
    sc, mn = _scale_min_k4(base[:, None] + 4, s[None, :], m2)
    dall = load_f16_from_u8(base, bm).to(tl.float32)
    dmin = load_f16_from_u8(base + 2, bm).to(tl.float32)
    d1 = sc.to(tl.float32) * dall[:, None]
    m1 = mn.to(tl.float32) * dmin[:, None]
    qb = tl.load(base[:, None, None] + 48 + 32 * (s[None, :, None] // 2) + l[None, None, :], mask=m3, other=0)
    qh = tl.load(base[:, None, None] + 16 + l[None, None, :], mask=m3, other=0)               # [NB, 1, 32]
    q = tl.where((s % 2)[None, :, None] == 0, qb & 0x0F, qb >> 4).to(tl.float32)
    q = q + 16.0 * ((qh >> s[None, :, None]) & 1).to(tl.float32)
    out = q * d1[:, :, None]
    out = out - m1[:, :, None]
    _store(y_ptr, b, bm, s, l, out, 32, OUT_F32)


@triton.jit
def q6_k_blocked_kernel(w_ptr, y_ptr, n_blocks, NB: tl.constexpr, OUT_F32: tl.constexpr):
    b = tl.program_id(axis=0).to(tl.int64) * NB + tl.arange(0, NB)
    bm = b < n_blocks
    base = w_ptr + b * 210
    s = tl.arange(0, 16)
    l = tl.arange(0, 16)
    m3 = bm[:, None, None]
    h = s // 8
    k = (s % 8) // 2
    i = s % 2
    scb = tl.load(base[:, None] + 192 + s[None, :], mask=bm[:, None], other=0)
    d = load_f16_from_u8(base + 208, bm).to(tl.float32)
    scale = tl.cast(scb, tl.int8, bitcast=True).to(tl.float32) * d[:, None]                 # [NB, 16]
    ql = tl.load(base[:, None, None] + (64 * h + 32 * (k % 2) + 16 * i)[None, :, None] + l[None, None, :], mask=m3,
                 other=0)
    qh = tl.load(base[:, None, None] + (128 + 32 * h + 16 * i)[None, :, None] + l[None, None, :], mask=m3, other=0)
    q = tl.where((k < 2)[None, :, None], ql & 0x0F, ql >> 4).to(tl.float32)
    q = q + 16.0 * ((qh >> (2 * k)[None, :, None]) & 0x03).to(tl.float32)
    out = (q - 32.0) * scale[:, :, None]
    _store(y_ptr, b, bm, s, l, out, 16, OUT_F32)


@triton.jit
def q3_k_blocked_kernel(w_ptr, y_ptr, n_blocks, NB: tl.constexpr, OUT_F32: tl.constexpr):
    b = tl.program_id(axis=0).to(tl.int64) * NB + tl.arange(0, NB)
    bm = b < n_blocks
    base = w_ptr + b * 110
    s = tl.arange(0, 16)
    l = tl.arange(0, 16)
    m2 = bm[:, None]
    m3 = bm[:, None, None]
    n = s // 8
    j = (s % 8) // 2
    h = s % 2
    sc = load_q3_k_scale_vector(base[:, None] + 96, s[None, :] + 0 * b[:, None], m2)        # [NB, 16]
    d = load_f16_from_u8(base + 108, bm).to(tl.float32)
    dl = (sc.to(tl.int16) - 32).to(tl.float32) * d[:, None]
    qs = tl.load(base[:, None, None] + (32 + 32 * n + 16 * h)[None, :, None] + l[None, None, :], mask=m3, other=0)
    hm = tl.load(base[:, None, None] + (16 * h)[None, :, None] + l[None, None, :], mask=m3, other=0)
    q = ((qs >> (2 * j)[None, :, None]) & 0x03).to(tl.int16)
    q = (q - tl.where(((hm >> (4 * n + j)[None, :, None]) & 1) != 0, 0, 4).to(tl.int16)).to(tl.float32)
    out = q * dl[:, :, None]
    _store(y_ptr, b, bm, s, l, out, 16, OUT_F32)


@triton.jit
def q2_k_blocked_kernel(w_ptr, y_ptr, n_blocks, NB: tl.constexpr, OUT_F32: tl.constexpr):
    b = tl.program_id(axis=0).to(tl.int64) * NB + tl.arange(0, NB)
    bm = b < n_blocks
    base = w_ptr + b * 84
    s = tl.arange(0, 16)
    l = tl.arange(0, 16)
    m3 = bm[:, None, None]
    g = s // 8
    p = (s % 8) // 2
    h = s % 2
    scb = tl.load(base[:, None] + s[None, :], mask=bm[:, None], other=0)
    d = load_f16_from_u8(base + 80, bm).to(tl.float32)
    dmin = load_f16_from_u8(base + 82, bm).to(tl.float32)
    scale = (scb & 0x0F).to(tl.float32) * d[:, None]
    minv = (scb >> 4).to(tl.float32) * dmin[:, None]
    qb = tl.load(base[:, None, None] + (16 + 32 * g + 16 * h)[None, :, None] + l[None, None, :], mask=m3, other=0)
    q = ((qb >> (2 * p)[None, :, None]) & 0x03).to(tl.float32)
    out = (q * scale[:, :, None]) - minv[:, :, None]
    _store(y_ptr, b, bm, s, l, out, 16, OUT_F32)


_KERNELS = {Q2_K: q2_k_blocked_kernel, Q3_K: q3_k_blocked_kernel, Q4_K: q4_k_blocked_kernel,
            Q5_K: q5_k_blocked_kernel, Q6_K: q6_k_blocked_kernel}
K_TYPES = frozenset(_KERNELS)


def ggml_dequantize_k_blocked(W: torch.Tensor, quant_type: int, m: int, n: int,
                              dtype: torch.dtype | None = None) -> torch.Tensor:
    """W uint8 K-quant blocks (flat block order, m * n values) -> [m, n] in dtype (default float16)."""
    quant_type = int(quant_type)
    W, total, dtype = validate_dequant_args(W, quant_type, m, n, dtype)
    Y = torch.empty((m, n), device=W.device, dtype=dtype)
    n_blocks = total // 256
    if n_blocks == 0:
        return Y
    _KERNELS[quant_type][(triton.cdiv(n_blocks, BLOCKS_PER_PROGRAM),)](
        W, Y, n_blocks, NB=BLOCKS_PER_PROGRAM, OUT_F32=dtype == torch.float32, num_warps=4)
    return Y
