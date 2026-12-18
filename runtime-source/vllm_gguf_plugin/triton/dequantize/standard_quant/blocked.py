# SPDX-License-Identifier: Apache-2.0
"""Standard-type dequantization (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0) by block: each program decodes NB blocks of 32 values
as an [NB, 32] tile, loading each block's F16 scale(s) and Q5 high bits once instead of once per value.

Same arithmetic as the per-value kernels next to this module and libggml's `dequantize_row_q*`: (q - 8) d, q d + m,
(q - 16) d, q d + m, q d, with q d exact in FP32, so each value is rounded at most once: bit-exact with libggml in
FP32, rounded to nearest even for FP16 / BF16.

Layouts (bytes; d / m F16; nibbles: low -> values 0..15, high -> 16..31):
    Q4_0 18: d, qs[16]          Q4_1 20: d, m, qs[16]          Q8_0 34: d, qs[32] (int8)
    Q5_0 22: d, qh (u32: bit j -> value j's 5th bit), qs[16]     Q5_1 24: d, m, qh, qs[16]
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...gemm.utils import load_f16_from_u8, load_u32_from_u8
from ..utils import validate_dequant_args

Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 = 2, 3, 6, 7, 8
BLOCKS_PER_PROGRAM = 64
# block bytes, offset of qs, offset of qh (Q5 types)
_LAYOUT = {Q4_0: (18, 2, 0), Q4_1: (20, 4, 0), Q5_0: (22, 6, 2), Q5_1: (24, 8, 4), Q8_0: (34, 2, 0)}


@triton.jit
def _standard_blocked_kernel(w_ptr, y_ptr, n_blocks, TYPE: tl.constexpr, SIZE: tl.constexpr, QS: tl.constexpr,
                             QH: tl.constexpr, NB: tl.constexpr, OUT_F32: tl.constexpr):
    b = tl.program_id(axis=0).to(tl.int64) * NB + tl.arange(0, NB)
    bm = b < n_blocks
    base = w_ptr + b * SIZE
    v = tl.arange(0, 32)
    m2 = bm[:, None]
    d = load_f16_from_u8(base, bm).to(tl.float32)[:, None]
    if TYPE == 8:                                                        # Q8_0
        q = tl.load(base[:, None] + 2 + v[None, :], mask=m2, other=0)
        out = tl.cast(q, tl.int8, bitcast=True).to(tl.float32) * d
    else:
        packed = tl.load(base[:, None] + QS + (v % 16)[None, :], mask=m2, other=0)
        q = tl.where((v < 16)[None, :], packed & 0x0F, (packed >> 4) & 0x0F)
        if TYPE == 6 or TYPE == 7:                                       # Q5_0 / Q5_1: the 5th bit
            qh = load_u32_from_u8(base + QH, bm)
            q = q | (((qh[:, None] >> v[None, :]) & 0x01) << 4)
        if TYPE == 2:
            out = (q.to(tl.float32) - 8.0) * d
        elif TYPE == 6:
            out = (q.to(tl.float32) - 16.0) * d
        else:                                                            # Q4_1 / Q5_1
            m0 = load_f16_from_u8(base + 2, bm).to(tl.float32)[:, None]
            out = q.to(tl.float32) * d + m0
    ptrs = y_ptr + b[:, None] * 32 + v[None, :]
    if OUT_F32:
        tl.store(ptrs, out, mask=m2)
    else:
        tl.store(ptrs, out.to(y_ptr.dtype.element_ty, fp_downcast_rounding="rtne"), mask=m2)


STANDARD_TYPES = frozenset(_LAYOUT)


def ggml_dequantize_standard_blocked(W: torch.Tensor, quant_type: int, m: int, n: int,
                                     dtype: torch.dtype | None = None) -> torch.Tensor:
    """W uint8 blocks of a standard type (flat block order, m * n values) -> [m, n] in dtype (default float16)."""
    quant_type = int(quant_type)
    W, total, dtype = validate_dequant_args(W, quant_type, m, n, dtype)
    Y = torch.empty((m, n), device=W.device, dtype=dtype)
    n_blocks = total // 32
    if n_blocks == 0:
        return Y
    size, qs, qh = _LAYOUT[quant_type]
    _standard_blocked_kernel[(triton.cdiv(n_blocks, BLOCKS_PER_PROGRAM),)](
        W, Y, n_blocks, TYPE=quant_type, SIZE=size, QS=qs, QH=qh, NB=BLOCKS_PER_PROGRAM,
        OUT_F32=dtype == torch.float32, num_warps=4)
    return Y
