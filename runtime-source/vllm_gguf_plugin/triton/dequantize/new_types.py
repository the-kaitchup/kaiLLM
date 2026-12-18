# SPDX-License-Identifier: Apache-2.0
"""GPU dequantization of the GGML block types new in llama.cpp master (MXFP4 39, NVFP4 40, Q1_0 41, Q2_0 42,
F8_E4M3 43): one Triton kernel per type, value for value the arithmetic of `inkling/ggml_types.dequantize` (torch,
bit-exact with ggml-quants.c), so its results are bit-exact too, in FP32 and rounded (RNE) to FP16 / BF16.

The scale formats are decoded through 256-entry FP32 tables built once per device from `ggml_types`' own torch
functions (E8M0 x 0.5 for MXFP4, UE4M3 x 0.5 for NVFP4, E4M3 for F8_E4M3), and the FP4 values through its 16-entry
table, so no exp2 / float-format conversion happens in the kernel.  The products (an FP4 value times a power of two
or a UE4M3 scale; (q - 1) times an F16 scale) are the same IEEE operations as in torch.  Tables live on the device,
so the kernels launch inside CUDA-graph capture.

Layout (flat block order, values of a block contiguous; see `ggml_types`):
    Q1_0   128 values: f16 d, 16 bytes of bits (LSB first): +d / -d
    Q2_0    64 values: f16 d, 16 bytes of 2-bit codes (LSB first): (q - 1) d
    MXFP4   32 values: E8M0 e, 16 bytes; low nibbles -> values 0..15, high -> 16..31
    NVFP4   64 values: 4 UE4M3 scales (one per 16), 32 bytes; sub-block s: bytes 4 + 8 s .. 4 + 8 s + 7, low nibbles
            -> values 16 s + 0..7, high -> 16 s + 8..15
    F8_E4M3  1 byte per value
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...inkling import ggml_types as G
from ..gemm.utils import load_f16_from_u8

BLOCK_SIZE = 1024
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TABLES: dict = {}


def _tables(device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(FP4 values [16], E8M0 x 0.5 [256], UE4M3 x 0.5 [256], E4M3 [256]) as FP32 on `device`, from ggml_types."""
    key = str(torch.device(device))
    t = _TABLES.get(key)
    if t is None:
        codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
        t = (torch.tensor(G.KVALUES_FP4, dtype=torch.float32),
             G._e8m0_half(codes),
             G._ue4m3_half(codes),
             G.f8_e4m3_to_f32(codes))
        t = _TABLES[key] = tuple(x.to(torch.float32).contiguous().to(device) for x in t)
    return t


@triton.jit
def _new_type_dequant_kernel(w_ptr, y_ptr, total, kv_ptr, e8m0_ptr, ue4m3_ptr, e4m3_ptr,
                             TYPE: tl.constexpr, OUT_F32: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    if TYPE == 43:                                               # F8_E4M3
        q = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.int32)
        out = tl.load(e4m3_ptr + q, mask=mask, other=0.0)
    elif TYPE == 41:                                             # Q1_0
        blk = w_ptr + (offs // 128) * 18
        i = offs % 128
        d = load_f16_from_u8(blk, mask).to(tl.float32)
        bit = (tl.load(blk + 2 + i // 8, mask=mask, other=0).to(tl.int32) >> (i % 8).to(tl.int32)) & 1
        out = tl.where(bit != 0, d, -d)
    elif TYPE == 42:                                             # Q2_0
        blk = w_ptr + (offs // 64) * 18
        i = offs % 64
        d = load_f16_from_u8(blk, mask).to(tl.float32)
        q = (tl.load(blk + 2 + i // 4, mask=mask, other=0).to(tl.int32) >> ((i % 4) * 2).to(tl.int32)) & 3
        out = (q.to(tl.float32) - 1.0) * d
    elif TYPE == 39:                                             # MXFP4
        blk = w_ptr + (offs // 32) * 17
        i = offs % 32
        e = tl.load(blk, mask=mask, other=0).to(tl.int32)
        d = tl.load(e8m0_ptr + e, mask=mask, other=0.0)
        b = tl.load(blk + 1 + (i % 16), mask=mask, other=0).to(tl.int32)
        n = tl.where(i < 16, b & 15, b >> 4)
        out = tl.load(kv_ptr + n, mask=mask, other=0.0) * d
    else:                                                        # NVFP4 (40)
        blk = w_ptr + (offs // 64) * 36
        i = offs % 64
        s = i // 16
        j = i % 16
        sc = tl.load(blk + s, mask=mask, other=0).to(tl.int32)
        d = tl.load(ue4m3_ptr + sc, mask=mask, other=0.0)
        b = tl.load(blk + 4 + s * 8 + (j % 8), mask=mask, other=0).to(tl.int32)
        n = tl.where(j < 8, b & 15, b >> 4)
        out = tl.load(kv_ptr + n, mask=mask, other=0.0) * d
    if OUT_F32:
        tl.store(y_ptr + offs, out, mask=mask)
    else:                                                        # FP16 / BF16: round to nearest even, as torch
        tl.store(y_ptr + offs, out.to(y_ptr.dtype.element_ty, fp_downcast_rounding="rtne"), mask=mask)


def ggml_dequantize_new_type_triton(W: torch.Tensor, quant_type: int, m: int, n: int,
                                    dtype: torch.dtype | None = None) -> torch.Tensor:
    """`ops.ggml_dequantize` for a new type on CUDA: W uint8 blocks (flat block order, m * n values) -> [m, n]."""
    quant_type = int(quant_type)
    if quant_type not in G.BLOCK:
        raise ValueError(f"not a new GGML type: {quant_type}")
    if not W.is_cuda:
        raise ValueError("Triton dequant kernels require CUDA tensors")
    dtype = dtype or torch.float16
    if dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"output dtype {dtype}: float16, bfloat16 or float32")
    qk, size = G.BLOCK[quant_type]
    total = int(m) * int(n)
    if total % qk:
        raise ValueError(f"{total} values are not whole blocks of {qk}")
    W = W.contiguous().view(torch.uint8).reshape(-1)
    if W.numel() < total // qk * size:
        raise ValueError(f"{W.numel()} bytes, {total // qk * size} needed for ({m}, {n})")
    Y = torch.empty((m, n), device=W.device, dtype=dtype)
    if total == 0:
        return Y
    kv, e8m0, ue4m3, e4m3 = _tables(W.device)
    _new_type_dequant_kernel[(triton.cdiv(total, BLOCK_SIZE),)](
        W, Y, total, kv, e8m0, ue4m3, e4m3, TYPE=quant_type, OUT_F32=dtype == torch.float32, BLOCK=BLOCK_SIZE,
        num_warps=4)
    return Y
