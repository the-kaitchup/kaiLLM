# SPDX-License-Identifier: Apache-2.0
"""Zero-shadow on-the-fly L2-chunked GGUF dense prefill Tensor Core GEMM.

Strictly preserves unchanged packed GGUF wire bytes on GPU (ZERO stored weight
modification, ZERO persistent weight shadow tensors, ZERO target pruning).

When `KAILLM_ACT_QUANT_DENSE_PREFILL_TC` is enabled (`fp8|int8|bf16|mxfp4|auto`)
and batch token count `M >= KAILLM_ACT_QUANT_DENSE_PREFILL_MIN_M` (default 256):
  1. Quantizes shared prefill activations `X [M, K]` ONCE per merged projection.
  2. Iterates over each GGUF shard in ephemeral L2-resident output-row chunks
     (`<= N_CHUNK` rows, 4-16 MB transient):
     - Single-pass Triton kernel decodes raw GGUF wire bytes directly into
       ephemeral FP8-E4M3 / INT8 / BF16 (reusing `compact_decode.load_gguf`,
       supporting all 19 GGML/IQ formats including Q5_K/Q8_0/Q4_K/Q6_K/IQ3_XXS).
     - Dispatches native Tensor Core GEMM:
       * `fp8`  (`sm_89+`, RTX 5090 ~800+ TF): `torch._scaled_mm` directly to BF16/FP16.
       * `int8` (`sm_80+`, RTX 3090 284 TOPS): `torch._int_mm` + 1-kernel fused Triton
         scale+cast+slice-store epilogue.
       * `bf16` (`sm_80+`, lossless): `torch.mm` cuBLAS BF16/FP16 TC.
       * `mxfp4` (`sm_120+`, opt-in): `flashinfer.mxfp4_quantize` + `flashinfer.mm_fp4`
         (`block_size=32, use_nvfp4=False, backend="auto"`), falling back cleanly to `fp8`
         on unaligned shapes or if unavailable.
  3. Transient chunk buffers are immediately released (zero persistent weight bytes).
"""

from __future__ import annotations

import logging
import os
from typing import Sequence

import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - standalone CPU test env
    logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    try:
        from vllm.triton_utils import tldevice
    except Exception:
        from triton.language.extra.cuda import libdevice as tldevice

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only envs without Triton
    triton = None
    tl = None
    tldevice = None
    HAS_TRITON = False

try:
    from ..quantization.compact_decode import load_gguf as _load_gguf_triton
except Exception:  # pragma: no cover - env without gguf package
    _load_gguf_triton = None

HAS_TRITON_GGUF = bool(HAS_TRITON and _load_gguf_triton is not None)

# All GGML / IQ formats supported by `compact_decode.load_gguf` and `native_fused.MMQ_TYPES`.
SUPPORTED_TC_GGUF_TYPES: frozenset[int] = frozenset(
    {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}
)
_IQ_GRID_NAMES: dict[int, str] = {
    16: "iq2xxs_grid",
    17: "iq2xs_grid",
    18: "iq3xxs_grid",
    19: "iq1s_grid",
    21: "iq3s_grid",
    22: "iq2s_grid",
    29: "iq1s_grid",
}
_VALID_MODES: frozenset[str] = frozenset({"fp8", "int8", "bf16", "mxfp4", "nvfp4", "auto"})
_MXFP4_WARNED = False


def resolve_dense_prefill_tc_mode(device: torch.device | None = None) -> str:
    """Resolve active `KAILLM_ACT_QUANT_DENSE_PREFILL_TC` mode for `device`, or '' if off."""
    raw = os.environ.get("KAILLM_ACT_QUANT_DENSE_PREFILL_TC", "").strip().lower()
    if not raw or raw in ("0", "off", "false", "no", "none"):
        return ""
    if raw in ("1", "on", "true", "yes"):
        raw = "auto"
    if raw not in _VALID_MODES:
        return ""
    cap = (
        torch.cuda.get_device_capability(device)
        if (device is not None and device.type == "cuda")
        else (12, 0)
    )
    if cap < (8, 0):
        return ""
    if raw == "auto":
        return "fp8" if cap >= (8, 9) else "int8"
    if raw == "fp8" and cap < (8, 9):
        return "int8"
    if raw in ("mxfp4", "nvfp4"):
        if cap >= (10, 0):
            return raw
        return "fp8" if cap >= (8, 9) else "int8"
    return raw


def resolve_dense_prefill_tc_min_m() -> int:
    raw = os.environ.get("KAILLM_ACT_QUANT_DENSE_PREFILL_MIN_M", "256").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 256
    return max(32, val)


def resolve_dense_prefill_tc_n_chunk(mode: str, device: torch.device | None = None) -> int:
    raw = os.environ.get("KAILLM_ACT_QUANT_DENSE_PREFILL_N_CHUNK", "").strip()
    if raw:
        try:
            val = max(256, int(raw))
            return ((val + 127) // 128) * 128
        except ValueError:
            pass
    cap = (
        torch.cuda.get_device_capability(device)
        if (device is not None and device.type == "cuda")
        else (12, 0)
    )
    if mode == "int8":
        return 2048
    if mode in ("fp8", "mxfp4", "nvfp4"):
        return 8192 if cap >= (10, 0) else 4096
    return 4096


def _ceil_align(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _get_iq_tables_for_qtype(
    qtype: int, dummy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if qtype in _IQ_GRID_NAMES or qtype in (20, 23):
        from ..triton.gemm.iq_quant.iq_tables import get_iq_table_tensors

        tables = get_iq_table_tensors(dummy.device)
        grid = tables.get(_IQ_GRID_NAMES.get(qtype, ""), dummy)
        signs = tables["ksigns_iq2xs"]
        values = tables["kvalues_iq4nl"]
        return grid, signs, values
    return dummy, dummy, dummy


if HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "M_pad", "K"])
    def _quantize_x_pad_1pass_kernel(
        x_ptr,
        stride_xm,
        stride_xk,
        out_ptr,
        scale_ptr,
        M,
        M_pad,
        K,
        BLOCK_K: tl.constexpr,
        MODE: tl.constexpr,  # 0=fp8, 1=int8
    ) -> None:
        row = tl.program_id(0)
        if row >= M_pad:
            return
        row_i64 = row.to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        if row >= M:
            if MODE == 0:
                tl.store(out_ptr + row_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=tl.float8e4nv), mask=mask)
            else:
                tl.store(out_ptr + row_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=tl.int8), mask=mask)
            tl.store(scale_ptr + row, 1.0)
            return
        xv = tl.load(x_ptr + row_i64 * stride_xm + offs.to(tl.int64) * stride_xk, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(xv), axis=0)
        if MODE == 0:
            sc = tl.maximum(amax * (1.0 / 448.0), 1.0e-8)
            q = tl.minimum(tl.maximum(xv * (1.0 / sc), -448.0), 448.0).to(tl.float8e4nv)
        else:
            sc = tl.maximum(amax * (1.0 / 127.0), 1.0e-8)
            q = tl.minimum(tl.maximum(tldevice.rint(xv * (1.0 / sc)), -127.0), 127.0).to(tl.int8)
        tl.store(out_ptr + row_i64 * K + offs, q, mask=mask)
        tl.store(scale_ptr + row, sc)

    @triton.jit(do_not_specialize=["M", "M_pad", "K"])
    def _quantize_x_pad_2pass_kernel(
        x_ptr,
        stride_xm,
        stride_xk,
        out_ptr,
        scale_ptr,
        M,
        M_pad,
        K,
        BLOCK_K: tl.constexpr,
        MODE: tl.constexpr,  # 0=fp8, 1=int8
    ) -> None:
        row = tl.program_id(0)
        if row >= M_pad:
            return
        row_i64 = row.to(tl.int64)
        if row >= M:
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                if MODE == 0:
                    tl.store(out_ptr + row_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=tl.float8e4nv), mask=mask)
                else:
                    tl.store(out_ptr + row_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=tl.int8), mask=mask)
            tl.store(scale_ptr + row, 1.0)
            return
        amax = tl.full((), 0.0, dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(x_ptr + row_i64 * stride_xm + offs.to(tl.int64) * stride_xk, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(xv), axis=0))
        if MODE == 0:
            sc = tl.maximum(amax * (1.0 / 448.0), 1.0e-8)
        else:
            sc = tl.maximum(amax * (1.0 / 127.0), 1.0e-8)
        inv = 1.0 / sc
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(x_ptr + row_i64 * stride_xm + offs.to(tl.int64) * stride_xk, mask=mask, other=0.0).to(tl.float32)
            if MODE == 0:
                q = tl.minimum(tl.maximum(xv * inv, -448.0), 448.0).to(tl.float8e4nv)
            else:
                q = tl.minimum(tl.maximum(tldevice.rint(xv * inv), -127.0), 127.0).to(tl.int8)
            tl.store(out_ptr + row_i64 * K + offs, q, mask=mask)
        tl.store(scale_ptr + row, sc)


if HAS_TRITON_GGUF:

    @triton.jit(do_not_specialize=["row0", "n_valid", "n_pad", "K"])
    def _gguf_dequant_quant_1pass_kernel(
        w_ptr,
        grid_ptr,
        sign_ptr,
        values_ptr,
        out_ptr,
        scale_ptr,
        row0,
        n_valid,
        n_pad,
        K,
        QTYPE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        MODE: tl.constexpr,  # 0=fp8, 1=int8, 2=bf16/fp16
    ) -> None:
        r = tl.program_id(0)
        if r >= n_pad:
            return
        r_i64 = r.to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        if r >= n_valid:
            if MODE == 0:
                tl.store(out_ptr + r_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=tl.float8e4nv), mask=mask)
                tl.store(scale_ptr + r, 1.0)
            elif MODE == 1:
                tl.store(out_ptr + r_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=tl.int8), mask=mask)
                tl.store(scale_ptr + r, 1.0)
            else:
                tl.store(out_ptr + r_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=out_ptr.dtype.element_ty), mask=mask)
            return
        elem_offs = (row0 + r).to(tl.int64) * K + offs.to(tl.int64)
        w = _load_gguf_triton(w_ptr, elem_offs, mask, grid_ptr, sign_ptr, values_ptr, QTYPE)
        if MODE == 2:
            tl.store(out_ptr + r_i64 * K + offs, w.to(out_ptr.dtype.element_ty), mask=mask)
            return
        amax = tl.max(tl.abs(w), axis=0)
        if MODE == 0:
            sc = tl.maximum(amax * (1.0 / 448.0), 1.0e-8)
            q = tl.minimum(tl.maximum(w * (1.0 / sc), -448.0), 448.0).to(tl.float8e4nv)
        else:
            sc = tl.maximum(amax * (1.0 / 127.0), 1.0e-8)
            q = tl.minimum(tl.maximum(tldevice.rint(w * (1.0 / sc)), -127.0), 127.0).to(tl.int8)
        tl.store(out_ptr + r_i64 * K + offs, q, mask=mask)
        tl.store(scale_ptr + r, sc)

    @triton.jit(do_not_specialize=["row0", "n_valid", "n_pad", "K"])
    def _gguf_dequant_quant_2pass_kernel(
        w_ptr,
        grid_ptr,
        sign_ptr,
        values_ptr,
        out_ptr,
        scale_ptr,
        row0,
        n_valid,
        n_pad,
        K,
        QTYPE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        MODE: tl.constexpr,  # 0=fp8, 1=int8, 2=bf16/fp16
    ) -> None:
        r = tl.program_id(0)
        if r >= n_pad:
            return
        r_i64 = r.to(tl.int64)
        if r >= n_valid:
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                if MODE == 0:
                    tl.store(out_ptr + r_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=tl.float8e4nv), mask=mask)
                elif MODE == 1:
                    tl.store(out_ptr + r_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=tl.int8), mask=mask)
                else:
                    tl.store(out_ptr + r_i64 * K + offs, tl.zeros((BLOCK_K,), dtype=out_ptr.dtype.element_ty), mask=mask)
            if MODE != 2:
                tl.store(scale_ptr + r, 1.0)
            return
        row_base = (row0 + r).to(tl.int64) * K
        if MODE == 2:
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                w = _load_gguf_triton(w_ptr, row_base + offs.to(tl.int64), mask, grid_ptr, sign_ptr, values_ptr, QTYPE)
                tl.store(out_ptr + r_i64 * K + offs, w.to(out_ptr.dtype.element_ty), mask=mask)
            return
        amax = tl.full((), 0.0, dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            w = _load_gguf_triton(w_ptr, row_base + offs.to(tl.int64), mask, grid_ptr, sign_ptr, values_ptr, QTYPE)
            amax = tl.maximum(amax, tl.max(tl.abs(w), axis=0))
        if MODE == 0:
            sc = tl.maximum(amax * (1.0 / 448.0), 1.0e-8)
        else:
            sc = tl.maximum(amax * (1.0 / 127.0), 1.0e-8)
        inv = 1.0 / sc
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            w = _load_gguf_triton(w_ptr, row_base + offs.to(tl.int64), mask, grid_ptr, sign_ptr, values_ptr, QTYPE)
            if MODE == 0:
                q = tl.minimum(tl.maximum(w * inv, -448.0), 448.0).to(tl.float8e4nv)
            else:
                q = tl.minimum(tl.maximum(tldevice.rint(w * inv), -127.0), 127.0).to(tl.int8)
            tl.store(out_ptr + r_i64 * K + offs, q, mask=mask)
        tl.store(scale_ptr + r, sc)


if HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "N_valid", "col0"])
    def _i32_scale_cast_store_kernel(
        y_i32_ptr,
        stride_ym,
        x_scale_ptr,
        w_scale_ptr,
        out_ptr,
        stride_om,
        M,
        N_valid,
        col0,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        m_offs = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N_valid
        mask = m_mask[:, None] & n_mask[None, :]
        y = tl.load(
            y_i32_ptr + m_offs[:, None].to(tl.int64) * stride_ym + n_offs[None, :],
            mask=mask,
            other=0,
        ).to(tl.float32)
        xs = tl.load(x_scale_ptr + m_offs, mask=m_mask, other=0.0)
        ws = tl.load(w_scale_ptr + n_offs, mask=n_mask, other=0.0)
        val = (y * xs[:, None] * ws[None, :]).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + m_offs[:, None].to(tl.int64) * stride_om + (col0 + n_offs[None, :]),
            val,
            mask=mask,
        )


def _quantize_x_padded(
    x2: torch.Tensor,
    *,
    mode: str,
    align_m: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` activation to `(xq [M_pad, K], xs [M_pad, 1])` in 1 kernel."""
    m, k = int(x2.shape[0]), int(x2.shape[1])
    m_pad = _ceil_align(m, align_m)
    dev = x2.device
    is_fp8 = mode == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    q_mode = 0 if is_fp8 else 1
    xq = torch.empty((m_pad, k), dtype=q_dtype, device=dev)
    xs = torch.empty((m_pad, 1), dtype=torch.float32, device=dev)

    if HAS_TRITON and x2.is_cuda:
        if k <= 4096:
            bk = max(64, triton.next_power_of_2(k))
            _quantize_x_pad_1pass_kernel[(m_pad,)](
                x2,
                x2.stride(0),
                x2.stride(1),
                xq,
                xs,
                m,
                m_pad,
                k,
                BLOCK_K=bk,
                MODE=q_mode,
                num_warps=4 if bk <= 2048 else 8,
            )
        else:
            _quantize_x_pad_2pass_kernel[(m_pad,)](
                x2,
                x2.stride(0),
                x2.stride(1),
                xq,
                xs,
                m,
                m_pad,
                k,
                BLOCK_K=2048,
                MODE=q_mode,
                num_warps=8,
            )
        return xq, xs

    # Exact CPU reference path
    xf = x2.float()
    qmax = 448.0 if is_fp8 else 127.0
    sc = (xf.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1.0e-8)
    if is_fp8:
        q = (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        q = torch.round(xf / sc).clamp(-127.0, 127.0).to(torch.int8)
    xq[:m].copy_(q)
    xs[:m].copy_(sc)
    if m_pad > m:
        xq[m:].zero_()
        xs[m:].fill_(1.0)
    return xq, xs


def _dequant_gguf_chunk_ephemeral(
    weight: torch.Tensor,
    qtype: int,
    row0: int,
    n_valid: int,
    n_pad: int,
    k: int,
    *,
    mode: str,
    act_dtype: torch.dtype,
    w_buf: torch.Tensor,
    s_buf: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode GGUF rows `[row0 : row0 + n_valid]` into ephemeral `w_buf[:n_pad]` & `s_buf[:n_pad]`."""
    out_w = w_buf[:n_pad]
    out_s = s_buf[:n_pad] if s_buf is not None else None
    if HAS_TRITON_GGUF and weight.is_cuda:
        grid, signs, values = _get_iq_tables_for_qtype(qtype, weight.reshape(-1)[:1])
        q_mode = 0 if mode == "fp8" else (1 if mode == "int8" else 2)
        s_arg = out_s if out_s is not None else out_w
        if k <= 4096:
            bk = max(64, triton.next_power_of_2(k))
            _gguf_dequant_quant_1pass_kernel[(n_pad,)](
                weight,
                grid,
                signs,
                values,
                out_w,
                s_arg,
                row0,
                n_valid,
                n_pad,
                k,
                QTYPE=int(qtype),
                BLOCK_K=bk,
                MODE=q_mode,
                num_warps=4 if bk <= 2048 else 8,
            )
        else:
            _gguf_dequant_quant_2pass_kernel[(n_pad,)](
                weight,
                grid,
                signs,
                values,
                out_w,
                s_arg,
                row0,
                n_valid,
                n_pad,
                k,
                QTYPE=int(qtype),
                BLOCK_K=2048,
                MODE=q_mode,
                num_warps=8,
            )
        return out_w, out_s

    # Exact CPU reference path (reuses gguf_repack / ops.ggml_dequantize)
    from ..quantization.gguf_repack import FORMATS, repack_gguf
    from ..quantization.humming import _reconstruct_packed_f32

    if int(qtype) in FORMATS:
        packed = repack_gguf(weight[row0 : row0 + n_valid].detach().cpu().numpy(), int(qtype))
        w_f32 = torch.from_numpy(_reconstruct_packed_f32(packed)).to(device=weight.device)
    else:
        from .. import ops as gguf_ops

        w_f32 = gguf_ops.ggml_dequantize(
            weight[row0 : row0 + n_valid].contiguous(), int(qtype), n_valid, k, torch.float32
        )
    if mode == "bf16":
        out_w[:n_valid].copy_(w_f32.to(act_dtype))
        if n_pad > n_valid:
            out_w[n_valid:].zero_()
        return out_w, None
    qmax = 448.0 if mode == "fp8" else 127.0
    sc = (w_f32.abs().amax(dim=-1) / qmax).clamp_min(1.0e-8)
    if mode == "fp8":
        q = (w_f32 / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        q = torch.round(w_f32 / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    out_w[:n_valid].copy_(q)
    assert out_s is not None
    out_s[:n_valid].copy_(sc)
    if n_pad > n_valid:
        out_w[n_valid:].zero_()
        out_s[n_valid:].fill_(1.0)
    return out_w, out_s


def _try_run_fp4_prefill(
    x2: torch.Tensor,
    weights: Sequence[torch.Tensor],
    types: Sequence[int],
    rows_out: Sequence[int],
    *,
    mode: str,
    n_chunk: int,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Optional Blackwell SM120 MXFP4/NVFP4 zero-shadow TC GEMM via FlashInfer."""
    global _MXFP4_WARNED
    m, k = int(x2.shape[0]), int(x2.shape[1])
    if (m % 128) != 0 or (k % 64) != 0 or not x2.is_cuda:
        return None
    if any((int(n) % 128) != 0 for n in rows_out):
        return None
    try:
        import flashinfer
    except Exception:
        return None
    use_nvfp4 = mode == "nvfp4"
    q_fn_name = "nvfp4_quantize" if use_nvfp4 else "mxfp4_quantize"
    if not (hasattr(flashinfer, q_fn_name) and hasattr(flashinfer, "mm_fp4")):
        return None

    dev = x2.device
    total_n = sum(int(n) for n in rows_out)
    max_chunk = min(max(int(n) for n in rows_out), _ceil_align(n_chunk, 128))
    try:
        if use_nvfp4:
            a_gs = (448.0 * 6.0) / x2.float().abs().amax().clamp_min(1.0e-8)
            a_fp4, a_sf = flashinfer.nvfp4_quantize(x2, a_gs, do_shuffle=False)
        else:
            a_gs = None
            a_fp4, a_sf = flashinfer.mxfp4_quantize(x2)
        w_bf16_buf = torch.empty((max_chunk, k), dtype=x2.dtype, device=dev)
        out = torch.empty((m, total_n), dtype=out_dtype, device=dev)
        col = 0
        for w, qt, n_tot in zip(weights, types, rows_out):
            n_tot_i = int(n_tot)
            for row0 in range(0, n_tot_i, max_chunk):
                nc = min(max_chunk, n_tot_i - row0)
                w_bf16, _ = _dequant_gguf_chunk_ephemeral(
                    w, int(qt), row0, nc, nc, k, mode="bf16", act_dtype=x2.dtype, w_buf=w_bf16_buf, s_buf=None
                )
                if use_nvfp4:
                    b_gs = (448.0 * 6.0) / w_bf16.float().abs().amax().clamp_min(1.0e-8)
                    b_fp4, b_sf = flashinfer.nvfp4_quantize(w_bf16, b_gs, do_shuffle=False)
                    alpha = (1.0 / (a_gs * b_gs)).to(torch.float32)
                else:
                    b_fp4, b_sf = flashinfer.mxfp4_quantize(w_bf16)
                    alpha = None
                y_c = flashinfer.mm_fp4(
                    a_fp4,
                    b_fp4.T,
                    a_sf,
                    b_sf.T,
                    alpha=alpha,
                    out_dtype=out_dtype,
                    block_size=16 if use_nvfp4 else 32,
                    use_nvfp4=use_nvfp4,
                    backend="auto",
                )
                out[:, col : col + nc].copy_(y_c)
                col += nc
        return out
    except Exception as exc:
        if not _MXFP4_WARNED:
            _MXFP4_WARNED = True
            logger.warning(
                "kaiLLM dense_prefill_tc %s unavailable on this shape/runtime (%s); falling back to fp8.",
                mode,
                exc,
            )
        return None


def run_dense_prefill_tc_group(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    types: Sequence[int],
    rows_out: Sequence[int],
    *,
    out_f32: bool = False,
    out_dtype: torch.dtype | None = None,
    mode_override: str | None = None,
    min_m_override: int | None = None,
    n_chunk_override: int | None = None,
) -> torch.Tensor | None:
    """Zero-shadow chunked TC GEMM for a merged GGUF projection during prefill, or `None` to fall back."""
    if out_f32 or not weights or x.ndim != 2:
        return None
    if x.dtype not in (torch.bfloat16, torch.float16):
        return None
    eff_out_dtype = x.dtype if out_dtype is None else out_dtype
    if eff_out_dtype not in (torch.bfloat16, torch.float16):
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    min_m = int(min_m_override) if min_m_override is not None else resolve_dense_prefill_tc_min_m()
    if m < min_m or k < 32 or (k % 32) != 0:
        return None

    mode = (
        mode_override.strip().lower()
        if mode_override is not None
        else resolve_dense_prefill_tc_mode(x.device)
    )
    if not mode:
        return None
    if mode not in ("fp8", "int8", "bf16", "mxfp4", "nvfp4"):
        mode = resolve_dense_prefill_tc_mode(x.device)
        if not mode:
            return None

    # Verify every shard uses a supported packed GGUF wire format (never mutates stored weights).
    for w, qt, n in zip(weights, types, rows_out):
        if (
            int(qt) not in SUPPORTED_TC_GGUF_TYPES
            or not torch.is_tensor(w)
            or w.ndim != 2
            or w.dtype != torch.uint8
            or not w.is_contiguous()
            or int(w.shape[0]) != int(n)
            or int(n) <= 0
        ):
            return None

    n_chunk = (
        max(128, _ceil_align(int(n_chunk_override), 128))
        if n_chunk_override is not None
        else resolve_dense_prefill_tc_n_chunk(mode, x.device)
    )

    # Optional SM120 MXFP4/NVFP4 fast path with seamless FP8 fallback
    if mode in ("mxfp4", "nvfp4"):
        res = _try_run_fp4_prefill(
            x, weights, types, rows_out, mode=mode, n_chunk=n_chunk, out_dtype=eff_out_dtype
        )
        if res is not None:
            return res
        mode = "fp8" if (not x.is_cuda or torch.cuda.get_device_capability(x.device) >= (8, 9)) else "int8"

    dev = x.device
    total_n = sum(int(n) for n in rows_out)
    max_part_n = max(int(n) for n in rows_out)
    align_n = 16 if mode == "fp8" else (8 if mode == "int8" else 1)
    max_chunk_pad = _ceil_align(min(max_part_n, n_chunk), align_n)

    if mode == "bf16":
        w_buf = torch.empty((max_chunk_pad, k), dtype=x.dtype, device=dev)
        if len(weights) == 1 and int(rows_out[0]) <= n_chunk:
            w_d, _ = _dequant_gguf_chunk_ephemeral(
                weights[0], int(types[0]), 0, int(rows_out[0]), int(rows_out[0]), k,
                mode="bf16", act_dtype=x.dtype, w_buf=w_buf, s_buf=None,
            )
            y = torch.mm(x, w_d.t())
            return y if y.dtype == eff_out_dtype else y.to(eff_out_dtype)
        out = torch.empty((m, total_n), dtype=eff_out_dtype, device=dev)
        col = 0
        for w, qt, n_tot in zip(weights, types, rows_out):
            n_tot_i = int(n_tot)
            for row0 in range(0, n_tot_i, n_chunk):
                nc = min(n_chunk, n_tot_i - row0)
                w_d, _ = _dequant_gguf_chunk_ephemeral(
                    w, int(qt), row0, nc, nc, k, mode="bf16", act_dtype=x.dtype, w_buf=w_buf, s_buf=None,
                )
                y_c = torch.mm(x, w_d.t())
                out[:, col : col + nc].copy_(y_c if y_c.dtype == eff_out_dtype else y_c.to(eff_out_dtype))
                col += nc
        return out

    if mode == "fp8":
        xq, xs = _quantize_x_padded(x, mode="fp8", align_m=16)
        w_buf = torch.empty((max_chunk_pad, k), dtype=torch.float8_e4m3fn, device=dev)
        s_buf = torch.empty((max_chunk_pad,), dtype=torch.float32, device=dev)
        single_direct = (
            len(weights) == 1
            and int(rows_out[0]) <= n_chunk
            and (m % 16) == 0
            and (int(rows_out[0]) % 16) == 0
        )
        if single_direct:
            n0 = int(rows_out[0])
            wq, ws = _dequant_gguf_chunk_ephemeral(
                weights[0], int(types[0]), 0, n0, n0, k, mode="fp8", act_dtype=x.dtype, w_buf=w_buf, s_buf=s_buf,
            )
            assert ws is not None
            if x.is_cuda:
                return torch._scaled_mm(
                    xq, wq.t(), scale_a=xs, scale_b=ws.view(1, -1), out_dtype=eff_out_dtype
                )
            return ((xq.float() @ wq.float().t()) * xs * ws.view(1, -1)).to(eff_out_dtype)

        out = torch.empty((m, total_n), dtype=eff_out_dtype, device=dev)
        col = 0
        for w, qt, n_tot in zip(weights, types, rows_out):
            n_tot_i = int(n_tot)
            for row0 in range(0, n_tot_i, n_chunk):
                nc = min(n_chunk, n_tot_i - row0)
                nc_pad = _ceil_align(nc, 16)
                wq, ws = _dequant_gguf_chunk_ephemeral(
                    w, int(qt), row0, nc, nc_pad, k, mode="fp8", act_dtype=x.dtype, w_buf=w_buf, s_buf=s_buf,
                )
                assert ws is not None
                if x.is_cuda:
                    y_c = torch._scaled_mm(
                        xq, wq.t(), scale_a=xs, scale_b=ws.view(1, -1), out_dtype=eff_out_dtype
                    )
                else:
                    y_c = ((xq.float() @ wq.float().t()) * xs * ws.view(1, -1)).to(eff_out_dtype)
                out[:, col : col + nc].copy_(y_c[:m, :nc])
                col += nc
        return out

    # mode == "int8": sm_80+ (RTX 3090 284 TOPS INT8 Tensor Core + fused Triton epilogue!)
    xq, xs = _quantize_x_padded(x, mode="int8", align_m=16)
    xs_1d = xs.view(-1)
    w_buf = torch.empty((max_chunk_pad, k), dtype=torch.int8, device=dev)
    s_buf = torch.empty((max_chunk_pad,), dtype=torch.float32, device=dev)
    out = torch.empty((m, total_n), dtype=eff_out_dtype, device=dev)
    col = 0
    for w, qt, n_tot in zip(weights, types, rows_out):
        n_tot_i = int(n_tot)
        for row0 in range(0, n_tot_i, n_chunk):
            nc = min(n_chunk, n_tot_i - row0)
            nc_pad = _ceil_align(nc, 8)
            wq, ws = _dequant_gguf_chunk_ephemeral(
                w, int(qt), row0, nc, nc_pad, k, mode="int8", act_dtype=x.dtype, w_buf=w_buf, s_buf=s_buf,
            )
            assert ws is not None
            if x.is_cuda:
                y_i32 = torch._int_mm(xq, wq.t())
                if HAS_TRITON:
                    grid = (triton.cdiv(m, 32), triton.cdiv(nc, 64))
                    _i32_scale_cast_store_kernel[grid](
                        y_i32,
                        y_i32.stride(0),
                        xs_1d,
                        ws,
                        out,
                        out.stride(0),
                        m,
                        nc,
                        col,
                        BLOCK_M=32,
                        BLOCK_N=64,
                        num_warps=4,
                    )
                else:
                    out[:, col : col + nc].copy_(
                        (y_i32[:m, :nc].float() * xs[:m] * ws[:nc].view(1, -1)).to(eff_out_dtype)
                    )
            else:
                y_i32 = xq[:m].to(torch.int32) @ wq[:nc].to(torch.int32).t()
                out[:, col : col + nc].copy_(
                    (y_i32.float() * xs[:m] * ws[:nc].view(1, -1)).to(eff_out_dtype)
                )
            col += nc
    return out
