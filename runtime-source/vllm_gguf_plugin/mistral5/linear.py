# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 non-expert GGUF linears on kaiLLM's GGUF kernels, each tensor kept in its stored type on the GPU.

A `GGUFWeight` holds one GGUF matrix as the file stores it: the raw blocks (uint8 [rows, row_bytes]) of a quantized
type, or the F32 / F16 / BF16 values in their own dtype, plus llama.cpp-m5's per-row FP32 weight scale
(`<name>.scale`) for the scaled types (NVFP4, F8_E4M3).  Nothing is decoded or cast at load, so the GPU holds
exactly the GGUF bytes of the tensor (`GGUFWeight.nbytes`).

`gguf_linear(x, w, path)` computes x @ W.T:

  quantized, path "prefill"   kaiLLM's `_fused_mul_mat_gguf` dispatch for a prompt batch, at any batch size:
                              `ggml_dequantize` (exact: FP32 arithmetic, bit-exact with libggml) to the activation
                              dtype and a cuBLAS GEMM, for the IQ types, the new types MXFP4 / NVFP4 / Q1_0 / Q2_0 /
                              F8_E4M3 and, since (b), the standard and K types (MMQ on q8_1 activations only with
                              KAILLM_MMQ_DEQUANT=0)
  quantized, path "decode"    MMVQ on q8_1 activations (`ggml_mul_mat_vec_a8`) for the MMVQ types; the other types
                              have no decode kernel and run their prefill path at every batch size.  MMVQ computes
                              each output row of each token on its own, so one call over many tokens equals the
                              same call per token
  scaled types                the dequant path with an FP32 result, times the FP32 row scale, then the activation
                              dtype (the dequantized NVFP4 / F8_E4M3 values are exact in BF16; the row scale is not)
  F32 / F16 / BF16            a cuBLAS GEMM in the stored dtype (the activations converted to it; FP32 accumulation
                              in cuBLAS's default mode; F32 at "highest" precision, as vLLM workers set it), never a
                              cast of the weight: `_fused_mul_mat_gguf` would cast F32 / F16 weights to BF16
  path "auto"                 `_fused_mul_mat_gguf` itself, what serving runs: MMVQ up to its `mmvq_safe` rows; for
                              the standard and K types MMQ on q8_1 above that and the prefill path's dequant + GEMM
                              from `mmq_dequant_min_m(type, weight rows)` tokens on (the measured crossover, by
                              type and row group)

`fp32=True` (the router, which the fork computes in FP32, and the head, for FP32 logits) runs the same kernels on
FP32 activations (their values are the BF16 activations', exactly) and returns FP32: q8_1 activations are the same,
the dequant path dequantizes to FP32, and float weights run an FP32 GEMM.  Otherwise the result has x's dtype.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch

F32, F16, BF16 = 0, 1, 30
FLOAT_DTYPES = {F32: torch.float32, F16: torch.float16, BF16: torch.bfloat16}
NVFP4, F8_E4M3 = 40, 43
SCALED = frozenset({NVFP4, F8_E4M3})            # llama.cpp-m5: `<name>.scale` FP32 [rows] multiplies each row
PATHS = ("prefill", "decode", "auto")


@dataclass
class GGUFWeight:
    """One GGUF matrix as stored: `data` uint8 [rows, row_bytes] (quantized) or [rows, cols] in its float dtype."""

    data: torch.Tensor
    qtype: int
    rows: int
    cols: int
    scale: torch.Tensor | None = None             # FP32 [rows]: SCALED types only

    def __post_init__(self):
        self.qtype = int(self.qtype)
        if self.qtype in FLOAT_DTYPES:
            if tuple(self.data.shape) != (self.rows, self.cols) or self.data.dtype != FLOAT_DTYPES[self.qtype]:
                raise ValueError(f"float GGUF weight: {tuple(self.data.shape)} {self.data.dtype}, expected "
                                 f"({self.rows}, {self.cols}) {FLOAT_DTYPES[self.qtype]}")
        else:
            bs, ts = _quant_size(self.qtype)
            if self.cols % bs or tuple(self.data.shape) != (self.rows, self.cols // bs * ts) \
                    or self.data.dtype != torch.uint8:
                raise ValueError(f"type {self.qtype}: {tuple(self.data.shape)} {self.data.dtype}, expected "
                                 f"({self.rows}, {self.cols // bs * ts}) uint8")
        if (self.scale is not None) != (self.qtype in SCALED):
            raise ValueError(f"type {self.qtype}: a row scale is {'required' if self.qtype in SCALED else 'unused'}")
        if self.scale is not None and (self.scale.dtype != torch.float32 or self.scale.numel() != self.rows):
            raise ValueError("row scale: FP32 [rows] expected")

    @property
    def nbytes(self) -> int:
        """Bytes the GPU holds for this tensor (the GGUF bytes, + the row scale)."""
        n = self.data.numel() * self.data.element_size()
        return n + (0 if self.scale is None else self.scale.numel() * 4)

    def to(self, device) -> "GGUFWeight":
        return GGUFWeight(self.data.to(device), self.qtype, self.rows, self.cols,
                          None if self.scale is None else self.scale.to(device))

    def dequantize_cpu(self) -> torch.Tensor:
        """Exact FP32 matrix [rows, cols] on CPU (folding per-row scale for SCALED types)."""
        val = _dequantize_cpu(self.data, self.qtype, self.rows, self.cols)
        if self.scale is not None:
            val = val * self.scale.detach().cpu().float()[:, None]
        return val

    def slice_cols(self, c0: int, c1: int, *, fp32_fallback: bool = False) -> tuple["GGUFWeight", bool]:
        """Input-column slice ``[:, c0:c1]`` for RowParallelLinear TP sharding.

        Returns ``(weight, used_dequant_fallback)``. Float weights and block-aligned quantized weights
        (``c0 % block_size == 0`` and ``(c1 - c0) % block_size == 0``) are sliced byte-exact with zero
        re-quantization (preserving per-row scales for SCALED types). When a quantized tensor's block size
        does not divide the TP shard boundaries (e.g. 256-wide K/IQ blocks on GDP ``o_proj`` cols=1536 at
        TP=4/8), dequantizes exactly on CPU (folding any row scale), slices ``[:, c0:c1]``, and stores the
        shard as BF16 (or F32 when ``fp32_fallback=True``).
        """
        c0, c1 = int(c0), int(c1)
        if not (0 <= c0 < c1 <= self.cols):
            raise ValueError(f"column slice [{c0}, {c1}) out of bounds for cols={self.cols}")
        if c0 == 0 and c1 == self.cols:
            return self, False
        new_cols = c1 - c0
        if self.qtype in FLOAT_DTYPES:
            return GGUFWeight(self.data[:, c0:c1].contiguous(), self.qtype, self.rows, new_cols, None), False
        bs, ts = _quant_size(self.qtype)
        if c0 % bs == 0 and new_cols % bs == 0:
            b0, b1 = (c0 // bs) * ts, (c1 // bs) * ts
            scale = None if self.scale is None else self.scale.contiguous()
            return GGUFWeight(self.data[:, b0:b1].contiguous(), self.qtype, self.rows, new_cols, scale), False
        sub = self.dequantize_cpu()[:, c0:c1].contiguous()
        out_qtype = F32 if fp32_fallback else BF16
        out_data = sub if fp32_fallback else sub.to(torch.bfloat16)
        if self.data.device.type != "cpu":
            out_data = out_data.to(self.data.device)
        return GGUFWeight(out_data, out_qtype, self.rows, new_cols, None), True

    @classmethod
    def from_numpy(cls, raw, qtype: int, rows: int, cols: int, scale=None, device="cpu") -> "GGUFWeight":
        """From a GGUF reader's tensor data (numpy: uint8 blocks, or float values) and its optional row scale."""
        import numpy as np

        qtype = int(qtype)
        arr = np.ascontiguousarray(np.asarray(raw))
        if qtype in FLOAT_DTYPES:
            if qtype == BF16:
                t = torch.from_numpy(arr.view(np.uint16).reshape(rows, cols).astype(np.int16)).view(torch.bfloat16)
            else:
                t = torch.from_numpy(arr.view(np.float32 if qtype == F32 else np.float16).reshape(rows, cols))
        else:
            t = torch.from_numpy(arr.view(np.uint8).reshape(rows, -1))
        s = None if scale is None else torch.from_numpy(np.asarray(scale, dtype=np.float32).reshape(-1))
        return cls(t, qtype, rows, cols, s).to(device)


def _quant_size(qtype: int) -> tuple[int, int]:
    from ..inkling.ggml_types import BLOCK

    q = int(qtype)
    if q in BLOCK:
        return BLOCK[q]
    import gguf

    return gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(q)]


def _dequantize_cpu(data: torch.Tensor, qtype: int, rows: int, cols: int) -> torch.Tensor:
    """Exact CPU dequantization of stored GGUF data (without SCALED row scale) -> FP32 [rows, cols]."""
    from ..inkling.ggml_types import NEW_TYPES, dequantize as dequantize_new

    q = int(qtype)
    if q in FLOAT_DTYPES:
        return data.detach().cpu().float().reshape(rows, cols)
    if q in NEW_TYPES:
        return dequantize_new(data.detach().cpu(), q, cols).reshape(rows, cols).float()
    import gguf
    from gguf import quants

    arr = quants.dequantize(data.detach().cpu().numpy(), gguf.GGMLQuantizationType(q))
    return torch.from_numpy(arr.astype("float32", copy=False)).reshape(rows, cols)


def _sets():
    from ..quantization.utils import IMATRIX_QUANT_TYPES, MMQ_QUANT_TYPES, MMVQ_QUANT_TYPES

    return ({int(t) for t in MMVQ_QUANT_TYPES}, {int(t) for t in MMQ_QUANT_TYPES},
            {int(t) for t in IMATRIX_QUANT_TYPES})


def kernel_types() -> frozenset[int]:
    """GGML types kaiLLM can run as a linear: float, MMVQ / MMQ / dequant (`_fused_mul_mat_gguf`), new types."""
    from ..inkling.ggml_types import NEW_TYPES

    mmvq, mmq, imx = _sets()
    return frozenset(FLOAT_DTYPES) | mmvq | mmq | imx | {int(t) for t in NEW_TYPES}


def paths(qtype: int) -> tuple[str, ...]:
    """The kernel paths kaiLLM runs for a type: ("prefill", "decode") for the MMVQ types, ("prefill",) otherwise."""
    mmvq, _, _ = _sets()
    return ("prefill", "decode") if int(qtype) in mmvq else ("prefill",)


def mmvq_safe(qtype: int, rows: int) -> int:
    """`_fused_mul_mat_gguf`'s largest MMVQ batch for a type and row count."""
    _, _, imx = _sets()
    if int(qtype) in imx:
        return 8 if rows > 5120 else 16
    return 2 if rows > 5120 else 6


@contextlib.contextmanager
def _fp32_highest():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _dequant_mm_fp32(x: torch.Tensor, w: GGUFWeight) -> torch.Tensor:
    """Scaled types: dequantize to x's dtype (exact for NVFP4 / F8_E4M3 values), GEMM with an FP32 result, times the
    row scale in FP32 (row chunks of 8192 from 32768 rows, as `_fused_mul_mat_gguf` chunks its dequant)."""
    from .. import ops

    n, k = w.rows, w.cols
    out = torch.empty(x.shape[0], n, dtype=torch.float32, device=x.device)
    step = 8192 if n >= 32768 else n
    with _fp32_highest():
        for r0 in range(0, n, step):
            r1 = min(n, r0 + step)
            Wc = ops.ggml_dequantize(w.data[r0:r1].contiguous(), w.qtype, r1 - r0, k, x.dtype)
            if x.dtype == torch.float32:
                out[:, r0:r1] = x @ Wc.T
            else:
                out[:, r0:r1] = torch.mm(x, Wc.T, out_dtype=torch.float32)
    return out * w.scale


def gguf_linear(x: torch.Tensor, w: GGUFWeight, path: str = "auto", fp32: bool = False) -> torch.Tensor:
    """x [..., cols] @ W.T -> [..., rows] (see the module docstring)."""
    from .. import ops
    from ..quantization.linear import _fused_mul_mat_gguf, mmq_dequant_min_m

    if path not in PATHS:
        raise ValueError(f"path {path!r}")
    if x.shape[-1] != w.cols:
        raise ValueError(f"x has {x.shape[-1]} features, the weight {w.cols} columns")
    lead = x.shape[:-1]
    out_dtype = torch.float32 if fp32 else x.dtype
    x2 = x.reshape(-1, w.cols)
    xin = x2.float() if fp32 else x2
    if xin.shape[0] == 0:
        return torch.empty(*lead, w.rows, dtype=out_dtype, device=x.device)
    if w.qtype in FLOAT_DTYPES:
        wd = FLOAT_DTYPES[w.qtype]
        if not fp32:
            with _fp32_highest():
                y = x2.to(wd) @ w.data.T
        elif wd == torch.bfloat16 and x2.dtype == torch.bfloat16 and x.is_cuda:
            y = torch.mm(x2, w.data.T, out_dtype=torch.float32)          # exact products, FP32 sums and result
        else:                                                           # FP32 GEMM, row chunks of a large matrix
            y = torch.empty(xin.shape[0], w.rows, dtype=torch.float32, device=x.device)
            step = 8192 if w.rows >= 32768 else w.rows
            with _fp32_highest():
                for r0 in range(0, w.rows, step):
                    r1 = min(w.rows, r0 + step)
                    y[:, r0:r1] = xin @ w.data[r0:r1].float().T
    elif not x.is_cuda:
        y = xin.float() @ w.dequantize_cpu().T
    elif w.qtype in SCALED:
        y = _dequant_mm_fp32(xin, w)
    else:
        mmvq, mmq, _ = _sets()
        M = xin.shape[0]
        safe = mmvq_safe(w.qtype, w.rows)
        dq_min = mmq_dequant_min_m(w.qtype, w.rows)   # standard / K types: dequant + GEMM from here on; else None
        if path == "decode" and w.qtype in mmvq:
            y = ops.ggml_mul_mat_vec_a8(w.data, xin, w.qtype, w.rows)
        elif path == "auto" or w.qtype not in mmvq or (M > safe and (dq_min is None or M >= dq_min)):
            with _fp32_highest():
                y = _fused_mul_mat_gguf(xin, w.data, w.qtype)
        elif w.qtype in mmq and dq_min is None:      # MMQ on q8_1 at every batch size (KAILLM_MMQ_DEQUANT=0)
            y = ops.ggml_mul_mat_a8(w.data, xin, w.qtype, w.rows)
        else:                                       # the dispatch's dequant branch, on fewer rows than it takes it from
            y = _dequant_gemm(xin, w)
    return y.to(out_dtype).reshape(*lead, w.rows)


def _dequant_gemm(xin: torch.Tensor, w: GGUFWeight) -> torch.Tensor:
    """`_fused_mul_mat_gguf`'s dequant branch: exact dequantization to xin's dtype and a cuBLAS GEMM (row chunks of
    8192 from 32768 rows)."""
    from .. import ops

    y = torch.empty(xin.shape[0], w.rows, dtype=xin.dtype, device=xin.device)
    step = 8192 if w.rows >= 32768 else w.rows
    with _fp32_highest():
        for r0 in range(0, w.rows, step):
            r1 = min(w.rows, r0 + step)
            Wc = ops.ggml_dequantize(w.data[r0:r1].contiguous(), w.qtype, r1 - r0, w.cols, xin.dtype)
            y[:, r0:r1] = xin @ Wc.T
    return y
