# SPDX-License-Identifier: Apache-2.0
"""Exact STQ (SPEC1 / PAIR1), MLX 8-bit affine, Hadamard-128, and GGML Q8_0/IQ4_NL decoders for Qwen4."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch

# Verbatim `pair1-w16-v1` constants: (mult, rot, mask0, mask1) for even n = 24, 26, ..., 64.
# Pinned canonical digest: c089b4eb (beamivalice/sushi MIT).
PAIR1_TABLE: tuple[tuple[int, int, int, int], ...] = (
    (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),  # n=24
    (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),  # n=26
    (0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),  # n=28
    (0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),  # n=30
    (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),  # n=32
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=34
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=36
    (0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=38
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=40
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=42
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=44
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=46
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=48
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=50
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=52
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=54
    (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),  # n=56
    (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),  # n=58
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=60
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=62
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=64
)

# Verbatim `spec1-w15` constants: (mult, mask) for even n = 16, 18, ..., 128 (57 rows, digest 37f72431).
SPEC1_W15_PAIRS: tuple[tuple[int, int], ...] = (
    (0x84D1CF89, 0x8FE08947), (0x84C1CF49, 0x8FE48A47), (0x84D1CFE9, 0x8FE08A47), (0x84D1CFC9, 0x8FF08B67),
    (0x84C1CF49, 0x8FE08B47), (0x84C1CF99, 0x8FA08B66), (0x862C1D37, 0x8FF28C50), (0x84641FB7, 0x8FA08C40),
    (0x846C1FA7, 0x8FE08C80), (0x844C1FD7, 0x8FFE8C98), (0x846C1FA7, 0x8FFE8D10), (0x845C1F77, 0x8FFA8E10),
    (0x843C1FA7, 0x8FFE8E40), (0x843C1FA7, 0x8FFE8E40), (0x842C1FC7, 0x8FFF8F00), (0x843C1FB7, 0x8FFE8F10),
    (0x84181FB5, 0x8FE08F80), (0x84081F75, 0x8FFA8F72), (0x84081F75, 0x8FD68FD0), (0x84241F27, 0x8FFC8FC0),
    (0x84081F73, 0x8FE08F80), (0x84081F75, 0x8FBE8FF0), (0x3FED4CEF, 0x8FE08FE0), (0x3FED4CEF, 0x8FC18FF2),
    (0x3FED4CEF, 0x8FF08FF0), (0x3FED4CEF, 0x8FE28FF0), (0x3FED4CEF, 0x8FE08FE0), (0x80081B7B, 0x8FF08FC8),
    (0x80081B7B, 0x8FF48FC0), (0x400036CB, 0x8F448FFF), (0x400036CB, 0x8FE48FFF), (0x400036CB, 0x8F448FF9),
    (0x8000387B, 0x8FE08FF7), (0x8000387B, 0x8FC08FEE), (0x80003779, 0x8FE88FFE), (0x80003779, 0x8FC88FFC),
    (0x80003779, 0x8FCA8FFC), (0x80003779, 0x8FCC8FFE), (0x80003879, 0x8FFC8FEF), (0x50003851, 0x8FF98FFF),
    (0xD0003751, 0x8FF98FFF), (0x50003851, 0x8FF98FF6), (0xD0003931, 0x8FF98FFF), (0xD0003931, 0x8FF98FFA),
    (0xD0003931, 0x8FF48FFA), (0x300031B1, 0x8FFB8FFC), (0x300031B1, 0x8FFA8FFE), (0x300031B1, 0x8FFB8FFC),
    (0xC00031F1, 0x8FFE8FFA), (0x400031F1, 0x8FFE8FFE), (0x400031F1, 0x8FFE8FFE), (0x40003931, 0x8FFC8FFC),
    (0x40003931, 0x8FFC8FFC), (0x40003931, 0x8FF88FFE), (0x40003931, 0x8FF88FFC), (0x80003811, 0x8FFC8FFC),
    (0x80003811, 0x8FFC8FFC),
)

# Verbatim `spec1-w16` constants: (mult, mask) for even n = 16, 18, ..., 128 (57 rows, digest a8acacfc).
SPEC1_W16_PAIRS: tuple[tuple[int, int], ...] = (
    (0x84851707, 0x8FFE8AD0), (0x7B7F1635, 0x8FFE8BD0), (0x79A0E3C5, 0x8FFE8AC0), (0x899D2319, 0x8FFE8BD8),
    (0x862D1C19, 0x8FEE8C30), (0x862D1D37, 0x8FEE8C30), (0x862D1D37, 0x8FFE8C10), (0x842F1F37, 0x8FFC8D10),
    (0x840F1F67, 0x8FFC8D10), (0x844F1F77, 0x8FFE8D40), (0x840D1F37, 0x8FFE8E10), (0x84091F33, 0x8FE88E00),
    (0x844D1F77, 0x8FE08E00), (0x843C1FA7, 0x8FFE8E40), (0x844C1F7F, 0x8FFC8F02), (0x841C1FB9, 0x8FE88F04),
    (0x842C1FC7, 0x8FFE8FD0), (0x83FC1FA3, 0x8FFE8FD0), (0x83FC1FA3, 0x8FFE8FC1), (0x83FC1FA3, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FEE8FC0), (0x84061F77, 0x8FD08F80), (0x84081F6F, 0x8FFE8FC0), (0x84081F25, 0x8FFE8FE0),
    (0x83F81F6F, 0x8FF48FC0), (0x83F81F6F, 0x8FF68FE0), (0x83F81F6F, 0x8FEE8FE0), (0x7E2BEFF9, 0x8FE18FE6),
    (0x84081F91, 0x8FFE8FD4), (0x80081E93, 0x8FEA8FF0), (0x84081FB7, 0x8FF28FFD), (0x84069F27, 0x8FE48FD0),
    (0x80040719, 0x8FF08FF8), (0xD0001BCF, 0x8FFA8FFC), (0xD0001BCF, 0x8FF68FFC), (0xB0001BEF, 0x8FDE8FF6),
    (0x80001B61, 0x8FFE8FFD), (0x80001B9F, 0x8FFE8FF0), (0x80001BCF, 0x8FDE8FFC), (0x8000189F, 0x8FEE8FE0),
    (0xC0001B27, 0x8FF88FF4), (0xD0001A91, 0x8FFE8FF0), (0xB0001BEF, 0x8FFE8FE4), (0xD0001871, 0x8FDC8FF8),
    (0xD0001871, 0x8FFE8FF8), (0xD0001871, 0x8FFC8FFF), (0xD0001871, 0x8FFC8FFF), (0xB00018EF, 0x8FF48FFC),
    (0x30001867, 0x8FFE8FFE), (0xB00018EF, 0x8FFA8FF8), (0xB00018EF, 0x8FFE8FF8), (0xB00018EF, 0x8FFE8FF9),
    (0xB00018EF, 0x8FFC8FF8), (0xB00018EF, 0x8FFE8FF8), (0x40001809, 0x8FFE8FFC), (0xB00018BF, 0x8FFE8FFC),
    (0x80001871, 0x8FFC8FFA),
)

STD1_PAIR: tuple[int, int] = (0x840C1F37, 0x8FFE8FD0)

# Exact ggml IQ4_NL non-linear 16-entry lookup table
IQ4_NL_KVALUES = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _build_tensor_core_perm() -> np.ndarray:
    perm = np.zeros(256, dtype=np.int64)
    for th in range(32):
        r0 = (th % 4) * 2
        c0 = th // 4
        b = th * 8
        perm[b + 0] = r0 * 16 + c0
        perm[b + 1] = (r0 + 1) * 16 + c0
        perm[b + 2] = (r0 + 8) * 16 + c0
        perm[b + 3] = (r0 + 9) * 16 + c0
        perm[b + 4] = r0 * 16 + (c0 + 8)
        perm[b + 5] = (r0 + 1) * 16 + (c0 + 8)
        perm[b + 6] = (r0 + 8) * 16 + (c0 + 8)
        perm[b + 7] = (r0 + 9) * 16 + (c0 + 8)
    return perm


TENSOR_CORE_PERM = _build_tensor_core_perm()
TENSOR_CORE_INV_PERM = np.argsort(TENSOR_CORE_PERM)

_HAD_MAT_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_SPEC1_LUT_CACHE: dict[tuple[str, int, int, str], torch.Tensor] = {}
_PAIR1_LUT_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_UNPACK_META_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def get_spec1_pair(rate_n: int, table: str = "spec1-w15") -> tuple[int, int]:
    if table == "std1":
        return STD1_PAIR
    if rate_n % 2 != 0 or rate_n < 16 or rate_n > 128:
        raise ValueError(f"Unsupported SPEC1 rate n={rate_n}")
    idx = (rate_n - 16) // 2
    if table == "spec1-w15":
        return SPEC1_W15_PAIRS[idx]
    if table == "spec1-w16":
        return SPEC1_W16_PAIRS[idx]
    raise ValueError(f"Unknown SPEC1 table {table!r}")


def get_pair1_row(rate_n: int) -> tuple[int, int, int, int]:
    if rate_n % 2 != 0 or rate_n < 24 or rate_n > 64:
        raise ValueError(f"Unsupported PAIR1 rate n={rate_n}")
    return PAIR1_TABLE[(rate_n - 24) // 2]


def _half_sum_scaled_u32(masked: np.ndarray, scale: float = 4096.0) -> np.ndarray:
    lo = (masked & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = ((masked >> 16) & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    s_f16 = (lo + hi).astype(np.float16).astype(np.float32)
    return (s_f16 * np.float32(scale)).astype(np.float16)


def _get_spec1_lut(table: str, rate_n: int, window: int, device: torch.device) -> torch.Tensor:
    key = (table, rate_n, window, str(device))
    cached = _SPEC1_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    mult, mask = get_spec1_pair(rate_n, table)
    size = 1 << window
    cws = np.arange(size, dtype=np.uint64)
    prod = ((cws * np.uint64(mult)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    vals = _half_sum_scaled_u32(prod & np.uint32(mask), 4096.0)
    lut = torch.from_numpy(vals).to(device=device, dtype=torch.bfloat16)
    _SPEC1_LUT_CACHE[key] = lut
    return lut


def _get_pair1_luts(rate_n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (rate_n, str(device))
    cached = _PAIR1_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    mult, rot, mask0, mask1 = get_pair1_row(rate_n)
    cws = np.arange(65536, dtype=np.uint64)
    prod = ((cws * np.uint64(mult)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    rot_p = ((prod << np.uint32(rot)) | (prod >> np.uint32(32 - rot))) & np.uint32(0xFFFFFFFF)
    w0 = _half_sum_scaled_u32(prod & np.uint32(mask0), 4096.0)
    w1 = _half_sum_scaled_u32(rot_p & np.uint32(mask1), 4096.0)
    t0 = torch.from_numpy(w0).to(device=device, dtype=torch.bfloat16)
    t1 = torch.from_numpy(w1).to(device=device, dtype=torch.bfloat16)
    _PAIR1_LUT_CACHE[key] = (t0, t1)
    return t0, t1


def _get_unpack_meta(rate_n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (rate_n, str(device))
    cached = _UNPACK_META_CACHE.get(key)
    if cached is not None:
        return cached
    word_count = rate_n // 2
    total = 16 * rate_n
    idx0 = np.zeros(128, dtype=np.int64)
    idx1 = np.zeros(128, dtype=np.int64)
    shift = np.zeros(128, dtype=np.int64)
    fresh = np.zeros(128, dtype=np.int64)
    for th in range(128):
        e0 = ((th * 2 + 1) * rate_n) >> 4
        e1 = ((th * 2 + 2) * rate_n) >> 4
        bit0 = e0 + total - 16
        bit2 = e1 + total
        i0 = bit0 // 32
        i1 = (bit2 - 1) // 32
        idx0[th] = i0 % word_count
        idx1[th] = i1 % word_count
        shift[th] = (i1 + 1) * 32 - bit2
        fresh[th] = e1 - e0
    res = (
        torch.from_numpy(idx0).to(device),
        torch.from_numpy(idx1).to(device),
        torch.from_numpy(shift).to(device),
        torch.from_numpy(fresh).to(device),
    )
    _UNPACK_META_CACHE[key] = res
    return res


def _unpack_codewords_u16(words_u32: torch.Tensor, rate_n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack tail-biting 16-bit codewords from `words_u32` [B, rate_n//2] -> (cw_even [B,128], cw_odd [B,128]) int64."""
    idx0, idx1, shift, fresh = _get_unpack_meta(rate_n, words_u32.device)
    w64 = words_u32.to(torch.int64) & 0xFFFFFFFF
    hi = w64[:, idx0]
    lo = w64[:, idx1]
    merged = (hi << 32) | lo
    funnel = (merged >> shift.unsqueeze(0)) & 0xFFFFFFFF
    cw0 = (funnel >> fresh.unsqueeze(0)) & 0xFFFF
    cw1 = funnel & 0xFFFF
    return cw0, cw1


def _get_hadamard_matrix(block_size: int, device: torch.device) -> torch.Tensor:
    key = (block_size, str(device))
    cached = _HAD_MAT_CACHE.get(key)
    if cached is not None:
        return cached
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < block_size:
        h = np.block([[h, h], [h, -h]])
    h = h / math.sqrt(float(block_size))
    t = torch.from_numpy(h).to(device=device, dtype=torch.bfloat16).contiguous()
    _HAD_MAT_CACHE[key] = t
    return t


def fwht_sign_apply(
    x: torch.Tensor,
    *,
    block_size: int,
    apply_before: bool = False,
    sign_bits: torch.Tensor | None = None,
    vec_f16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply blockwise orthonormal FWHT + optional bitfield signs or f16 scale vector (CUDA fast path + CPU fallback)."""
    if block_size <= 1:
        y = x
        if vec_f16 is not None:
            y = y * vec_f16.to(device=y.device, dtype=y.dtype)
        return y
    if x.is_cuda:
        from ..glimmer_formats.cuda_ops import fwht_sign_bf16

        return fwht_sign_bf16(
            x,
            block_size=block_size,
            apply_before=apply_before,
            sign_bits=sign_bits,
            vec_f16=vec_f16,
        )
    # Exact CPU fallback via Sylvester Hadamard matrix
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    x2 = x.reshape(-1, dim // block_size, block_size).to(torch.bfloat16)
    svec: torch.Tensor | None = None
    if sign_bits is not None:
        sb = sign_bits.to(torch.int64)
        bits = ((sb.unsqueeze(-1) >> torch.arange(8, dtype=torch.int64)) & 1).reshape(-1)[:dim]
        svec = torch.where(bits == 1, -1.0, 1.0).to(dtype=torch.bfloat16).reshape(1, dim // block_size, block_size)
    elif vec_f16 is not None:
        svec = vec_f16.to(dtype=torch.bfloat16).reshape(1, dim // block_size, block_size)
    if apply_before and svec is not None:
        x2 = x2 * svec
    h = _get_hadamard_matrix(block_size, x2.device)
    y2 = torch.matmul(x2.float(), h.float()).to(torch.bfloat16)
    if (not apply_before) and svec is not None:
        y2 = y2 * svec
    return y2.reshape(orig_shape).contiguous()


def decode_stq_matrix_bf16(
    trellis_u16: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    codebook: str,
    rate_n: int,
    window: int = 16,
    table: str = "spec1-w15",
    pair_major: bool = False,
) -> torch.Tensor:
    """Decode one STQ (`spec1` or `pair1`) matrix to PyTorch linear weight `[N, K]` BF16 with folded Hadamard+suh/svh.

    Input shapes:
      - `pair_major=False`: `trellis_u16` has shape `[K//16, N//16, rate_n]` (Sushi `[IT, OT, n]`).
      - `pair_major=True`:  `trellis_u16` has shape `[N//32, K//16, 2, rate_n]` (Basalt pair-major).
    `suh` has shape `[K]` (f16), `svh` has shape `[N]` (f16).
    """
    dev = trellis_u16.device
    K = int(suh.shape[0])
    N = int(svh.shape[0])
    tk = K // 16
    tn = N // 16

    if codebook == "pair1" and dev.type == "cuda":
        from ..glimmer_formats.cuda_ops import basalt_stq_dequant_bf16

        if pair_major:
            tr_pm = trellis_u16.reshape(N // 32, tk, 2, rate_n).contiguous()
        else:
            tr_pm = trellis_u16.reshape(tk, N // 32, 2, rate_n).permute(1, 0, 2, 3).contiguous()
        tr_u32 = tr_pm.view(torch.int32).contiguous()
        w = basalt_stq_dequant_bf16(tr_u32, rows=N, K=K, rate_n=rate_n)
        w = fwht_sign_apply(w, block_size=128, apply_before=False, vec_f16=suh.to(dev))
        w = fwht_sign_apply(w.T.contiguous(), block_size=128, apply_before=False, vec_f16=svh.to(dev)).T.contiguous()
        return w

    # Vectorized PyTorch path (used for SPEC1 on CUDA/CPU and PAIR1 on CPU)
    # Chunk along N in 16384-row strips so huge lm_head [248320, 2048] uses <0.5 GB transient memory!
    if N > 16384 and (not pair_major):
        out_full = torch.empty((N, K), dtype=torch.bfloat16, device="cpu" if dev.type == "cuda" else dev)
        inv_perm = torch.from_numpy(TENSOR_CORE_INV_PERM).to(dev)
        step_tn = 1024  # 1024 * 16 = 16384 rows (exact multiple of 128 for FWHT-128!)
        for tn0 in range(0, tn, step_tn):
            tn1 = min(tn0 + step_tn, tn)
            rc = (tn1 - tn0) * 16
            tr_c = trellis_u16[:, tn0:tn1, :].reshape(tk * (tn1 - tn0), rate_n).contiguous()
            tr_i16 = tr_c.view(torch.int16) if tr_c.dtype == torch.uint16 else tr_c
            words_u32 = tr_i16.view(torch.int32).reshape(tk * (tn1 - tn0), rate_n // 2)
            cw0, cw1 = _unpack_codewords_u16(words_u32, rate_n)
            if codebook == "pair1":
                lut0, lut1 = _get_pair1_luts(rate_n, dev)
                v0, v1 = lut0[cw1], lut1[cw1]
            else:
                mask_w = (1 << window) - 1
                lut = _get_spec1_lut("std1" if codebook == "std1" else table, rate_n, window, dev)
                v0, v1 = lut[cw0 & mask_w], lut[cw1 & mask_w]
            flat = torch.stack([v0, v1], dim=-1).reshape(tk * (tn1 - tn0), 256)
            tiles = flat[:, inv_perm].reshape(tk, tn1 - tn0, 16, 16)
            q_nk = tiles.permute(1, 3, 0, 2).reshape(rc, K).contiguous()
            wc = fwht_sign_apply(q_nk, block_size=128, apply_before=False, vec_f16=suh.to(dev))
            sv_c = svh[tn0 * 16 : tn1 * 16].to(dev)
            wc = fwht_sign_apply(wc.T.contiguous(), block_size=128, apply_before=False, vec_f16=sv_c).T.contiguous()
            out_full[tn0 * 16 : tn1 * 16].copy_(wc.to(out_full.device))
        return out_full

    if pair_major:
        # [N//32, tk, 2, n] -> [tk, tn, n]
        tr = trellis_u16.reshape(N // 32, tk, 2, rate_n).permute(1, 0, 2, 3).reshape(tk * tn, rate_n).contiguous()
    else:
        tr = trellis_u16.reshape(tk * tn, rate_n).contiguous()

    # View uint16 pairs as little-endian uint32 words [B, rate_n//2]
    tr_u16_np_like = tr.view(torch.int16) if tr.dtype == torch.uint16 else tr
    words_u32 = tr_u16_np_like.contiguous().view(torch.int32).reshape(tk * tn, rate_n // 2)
    cw0, cw1 = _unpack_codewords_u16(words_u32, rate_n)

    if codebook == "pair1":
        lut0, lut1 = _get_pair1_luts(rate_n, dev)
        v0 = lut0[cw1]
        v1 = lut1[cw1]
    elif codebook in ("spec1", "std1"):
        mask_w = (1 << window) - 1
        lut = _get_spec1_lut("std1" if codebook == "std1" else table, rate_n, window, dev)
        v0 = lut[cw0 & mask_w]
        v1 = lut[cw1 & mask_w]
    else:
        raise ValueError(f"Unsupported STQ codebook {codebook!r}")

    # Interleave pairs [B, 128] + [B, 128] -> [B, 256] and apply inverse tensorCorePerm -> [B, 16, 16]
    flat = torch.stack([v0, v1], dim=-1).reshape(tk * tn, 256)
    inv_perm = torch.from_numpy(TENSOR_CORE_INV_PERM).to(dev)
    tiles = flat[:, inv_perm].reshape(tk, tn, 16, 16)
    # Q has shape [K, N]; transpose to linear weight [N, K]
    q_nk = tiles.permute(1, 3, 0, 2).reshape(N, K).contiguous()
    w = fwht_sign_apply(q_nk, block_size=128, apply_before=False, vec_f16=suh.to(dev))
    w = fwht_sign_apply(w.T.contiguous(), block_size=128, apply_before=False, vec_f16=svh.to(dev)).T.contiguous()
    return w


def mlx_affine_dequant_bf16(
    weight_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    *,
    bits: int = 8,
    group_size: int = 64,
) -> torch.Tensor:
    """Dequantize MLX affine-quantized linear/embedding weight to BF16 (`bits=8`, `group_size=64/128`)."""
    if bits != 8:
        raise ValueError(f"Only MLX 8-bit affine is supported, got bits={bits}")
    # View [N, K//4] uint32/int32 as [N, K] uint8 (little-endian)
    n_rows = int(weight_u32.shape[0])
    w_u8 = weight_u32.contiguous().view(torch.uint8).reshape(n_rows, -1)
    k_cols = int(w_u8.shape[1])
    gs = k_cols // int(scales.shape[1])
    q = w_u8.reshape(n_rows, k_cols // gs, gs).to(torch.float32)
    s = scales.to(torch.float32).unsqueeze(-1)
    b = biases.to(torch.float32).unsqueeze(-1)
    return (q * s + b).reshape(n_rows, k_cols).to(torch.bfloat16).contiguous()


def dequant_ggml_q8_0_rows(raw_bytes: memoryview | bytes, n_rows: int, cols: int) -> torch.Tensor:
    """Fast NumPy vectorized GGML Q8_0 dequantizer -> CPU BF16 `[n_rows, cols]`."""
    assert cols % 32 == 0
    nb = n_rows * (cols // 32)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
    qs = arr[:, 2:].view(np.int8).astype(np.float32)                # [nb, 32]
    vals = (qs * scales).reshape(n_rows, cols)
    return torch.from_numpy(vals).to(torch.bfloat16).contiguous()


def dequant_ggml_iq4_nl_rows(raw_bytes: memoryview | bytes, n_rows: int, cols: int) -> torch.Tensor:
    """Fast NumPy vectorized GGML IQ4_NL dequantizer -> CPU BF16 `[n_rows, cols]`."""
    assert cols % 32 == 0
    nb = n_rows * (cols // 32)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
    qs = arr[:, 2:]                                                 # [nb, 16]
    lo = IQ4_NL_KVALUES[qs & 0x0F]                                  # [nb, 16] -> cols 0..15
    hi = IQ4_NL_KVALUES[qs >> 4]                                    # [nb, 16] -> cols 16..31
    blk = np.concatenate([lo, hi], axis=1) * scales                 # [nb, 32]
    return torch.from_numpy(blk.reshape(n_rows, cols)).to(torch.bfloat16).contiguous()


def spec1_table_digest(table: str) -> str:
    """Compute canonical 8-hex digest matching beamivalice/sushi `digestOf` (`{n},{m:08x},{k:08x}\\n`)."""
    rows = SPEC1_W15_PAIRS if table == "spec1-w15" else SPEC1_W16_PAIRS
    payload = "".join(f"{16 + 2 * i},{m:08x},{k:08x}\n" for i, (m, k) in enumerate(rows))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def pair1_table_digest() -> str:
    """Compute canonical 8-hex digest matching beamivalice/sushi `pair1-w16-v1` (`{n},{m:08x},{r:08x},{m0:08x},{m1:08x}\\n`)."""
    payload = "".join(
        f"{24 + 2 * i},{m:08x},{r:08x},{m0:08x},{m1:08x}\n"
        for i, (m, r, m0, m1) in enumerate(PAIR1_TABLE)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
