# SPDX-License-Identifier: Apache-2.0
"""Relocation-safe CUDA shared-library builder & runtime dispatch for native EXL3 kernels."""

from __future__ import annotations

import ctypes
from pathlib import Path
import threading

import torch

from .format import exl3_linear_cpu

_LIB = None
_LIB_ERR: Exception | None = None
_LIB_LOCK = threading.Lock()

_KERNEL_SRC = Path(__file__).resolve().parents[1] / "native" / "kernels" / "exl3_cuda.cu"
_CONTRACT = "kaillm-exl3-cuda-v2"
_STEM = "kaillm_exl3_cuda"


def _bind_lib(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int

    lib.exl3_had_128_c.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.exl3_had_128_c.restype = c_i

    lib.exl3_had_128_f32_out_c.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    lib.exl3_had_128_f32_out_c.restype = c_i

    lib.exl3_reconstruct_c.argtypes = [c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.exl3_reconstruct_c.restype = c_i

    lib.exl3_gemv_c.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.exl3_gemv_c.restype = c_i

    lib.exl3_moe_proj_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_proj_c.restype = c_i
    return lib


def _load_exl3_lib(architecture: str | None = None) -> ctypes.CDLL | None:
    global _LIB, _LIB_ERR
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        if architecture is None and not torch.cuda.is_available():
            return None
        try:
            from ..quantization.yaqa_cuda import build_cuda_library

            arch = architecture
            if arch is None:
                cap = torch.cuda.get_device_capability()
                arch = f"{cap[0]}.{cap[1]}"
            ident = build_cuda_library(_KERNEL_SRC, _CONTRACT, _STEM, architecture=arch)
            _LIB = _bind_lib(ident["library"])
            return _LIB
        except Exception as exc:
            _LIB_ERR = exc
            return None


def prebuild_exl3_library(architecture: str | None = None) -> dict | None:
    """Compile the EXL3 CUDA `.so` into the persistent relocation-safe cache."""
    from ..quantization.yaqa_cuda import build_cuda_library

    arch = architecture
    if arch is None and torch.cuda.is_available():
        cap = torch.cuda.get_device_capability()
        arch = f"{cap[0]}.{cap[1]}"
    if not arch:
        return None
    return build_cuda_library(_KERNEL_SRC, _CONTRACT, _STEM, architecture=arch)


def _cuda_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _exl3_linear_eager(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    k_half2: int,
    codebook: int,
    out_features: int,
    bias: torch.Tensor | None,
    gemv_max_m: int,
    reconstruct_slice_n: int,
) -> torch.Tensor:
    """Eager implementation of EXL3 linear `(((x * suh) @ H_128) @ W_hat) @ H_128 * svh + bias`."""
    orig_shape = x.shape
    in_dim = orig_shape[-1]
    k_pad = int(trellis.shape[0]) * 16
    n_pad = int(trellis.shape[1]) * 16
    out_dim = n_pad if out_features <= 0 else int(out_features)
    rows = x.numel() // in_dim if in_dim > 0 else 0
    if rows == 0:
        return torch.empty((*orig_shape[:-1], out_dim), dtype=x.dtype, device=x.device)

    if not x.is_cuda or not trellis.is_cuda:
        return exl3_linear_cpu(
            x, trellis, suh, svh, k_half2, codebook, out_features=out_dim, bias=bias
        )

    lib = _load_exl3_lib()
    if lib is None:
        return exl3_linear_cpu(
            x, trellis, suh, svh, k_half2, codebook, out_features=out_dim, bias=bias
        )

    x2 = x.reshape(rows, in_dim).contiguous()
    if x2.dtype not in (torch.float16, torch.bfloat16):
        work_dtype = torch.bfloat16
        x2_work = x2.to(work_dtype)
    else:
        work_dtype = x2.dtype
        x2_work = x2
    is_bf16 = 1 if work_dtype == torch.bfloat16 else 0
    stream = _cuda_stream_ptr(x.device)

    bias_work = None
    if bias is not None:
        bias_work = (bias.to(work_dtype) if bias.dtype != work_dtype else bias).contiguous()

    # Step 1: x_h = (pad(x) * suh) @ H_128 -> [rows, k_pad]
    x_h = torch.empty((rows, k_pad), dtype=work_dtype, device=x.device)
    err = lib.exl3_had_128_c(
        x2_work.data_ptr(), x_h.data_ptr(),
        suh.data_ptr(), 0, 0,
        rows, in_dim, k_pad, k_pad, is_bf16, stream,
    )
    if err != 0:
        raise RuntimeError(f"exl3_had_128_c (in) failed with CUDA error {err}")

    tk_count = int(trellis.shape[0])
    tn_total = int(trellis.shape[1])

    # Step 2 + 3: decode GEMV (M<=16, split-K FP32 accum -> fused Hadamard out) or chunked reconstruct + cuBLAS GEMM (M>16)
    if rows <= gemv_max_m:
        y_f32 = torch.empty((rows, n_pad), dtype=torch.float32, device=x.device)
        err = lib.exl3_gemv_c(
            x_h.data_ptr(), trellis.data_ptr(), y_f32.data_ptr(),
            rows, tk_count, tn_total, int(k_half2), int(codebook), is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_gemv_c failed with CUDA error {err}")
        y = torch.empty((rows, out_dim), dtype=work_dtype, device=x.device)
        err = lib.exl3_had_128_f32_out_c(
            y_f32.data_ptr(), y.data_ptr(),
            svh.data_ptr(), bias_work.data_ptr() if bias_work is not None else 0,
            rows, n_pad, out_dim, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_had_128_f32_out_c failed with CUDA error {err}")
    else:
        slice_tiles = max(8, ((reconstruct_slice_n + 127) // 128) * 8)
        if tn_total <= slice_tiles:
            w_hat = torch.empty((k_pad, n_pad), dtype=work_dtype, device=x.device)
            err = lib.exl3_reconstruct_c(
                trellis.data_ptr(), w_hat.data_ptr(),
                tk_count, tn_total, 0, tn_total, int(k_half2), int(codebook), is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_reconstruct_c failed with CUDA error {err}")
            y_h = torch.mm(x_h, w_hat)
            y = torch.empty((rows, out_dim), dtype=work_dtype, device=x.device)
            err = lib.exl3_had_128_c(
                y_h.data_ptr(), y.data_ptr(),
                0, svh.data_ptr(), bias_work.data_ptr() if bias_work is not None else 0,
                rows, n_pad, n_pad, out_dim, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_had_128_c (out) failed with CUDA error {err}")
        else:
            y = torch.empty((rows, out_dim), dtype=work_dtype, device=x.device)
            w_buf = torch.empty((k_pad, slice_tiles * 16), dtype=work_dtype, device=x.device)
            for tn0 in range(0, tn_total, slice_tiles):
                tn_cur = min(slice_tiles, tn_total - tn0)
                col0 = tn0 * 16
                col_pad = tn_cur * 16
                col_out = min(col_pad, max(0, out_dim - col0))
                if col_out <= 0:
                    break
                w_slice = w_buf[:, :col_pad] if tn_cur == slice_tiles else torch.empty(
                    (k_pad, col_pad), dtype=work_dtype, device=x.device
                )
                err = lib.exl3_reconstruct_c(
                    trellis.data_ptr(), w_slice.data_ptr(),
                    tk_count, tn_total, tn0, tn_cur, int(k_half2), int(codebook), is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_reconstruct_c slice failed with CUDA error {err}")
                y_h_slice = torch.mm(x_h, w_slice)
                y_slice = torch.empty((rows, col_out), dtype=work_dtype, device=x.device)
                svh_slice = svh[col0 : col0 + col_pad]
                b_slice = bias_work[col0 : col0 + col_out] if bias_work is not None else None
                err = lib.exl3_had_128_c(
                    y_h_slice.data_ptr(), y_slice.data_ptr(),
                    0, svh_slice.data_ptr(), b_slice.data_ptr() if b_slice is not None else 0,
                    rows, col_pad, col_pad, col_out, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_had_128_c slice out failed with CUDA error {err}")
                y[:, col0 : col0 + col_out] = y_slice

    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y.reshape(*orig_shape[:-1], out_dim)


def _exl3_linear_fake(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    k_half2: int,
    codebook: int,
    out_features: int,
    bias: torch.Tensor | None,
    gemv_max_m: int,
    reconstruct_slice_n: int,
) -> torch.Tensor:
    del suh, svh, k_half2, codebook, bias, gemv_max_m, reconstruct_slice_n
    out_dim = int(trellis.shape[1]) * 16 if out_features <= 0 else int(out_features)
    return torch.empty((*x.shape[:-1], out_dim), dtype=x.dtype, device=x.device)


def _exl3_moe_proj_eager(
    x: torch.Tensor,
    trellis_ptrs: torch.Tensor,
    suh_ptrs: torch.Tensor,
    svh_ptrs: torch.Tensor,
    k_half2_arr: torch.Tensor,
    cb_arr: torch.Tensor,
    topk_ids: torch.Tensor,
    tk_count: int,
    tn_count: int,
    out_dim: int,
    share_input: bool,
) -> torch.Tensor:
    """Eager CUDA-graph-safe routed EXL3 MoE projection returning `[M * top_k, out_dim]`."""
    lib = _load_exl3_lib()
    if lib is None or not x.is_cuda:
        raise RuntimeError(f"EXL3 CUDA library unavailable for MoE: {_LIB_ERR}")
    xc = x.contiguous()
    if xc.dtype not in (torch.float16, torch.bfloat16):
        work_dtype = torch.bfloat16
        xc_work = xc.to(work_dtype)
    else:
        work_dtype = xc.dtype
        xc_work = xc
    ids_c = topk_ids.to(torch.int32).contiguous()
    top_k = int(ids_c.shape[1])
    num_pairs = int(ids_c.numel())
    num_experts = int(trellis_ptrs.shape[0])
    in_dim = int(xc_work.shape[-1])
    k_pad = int(tk_count) * 16
    n_pad = int(tn_count) * 16
    is_bf16 = 1 if work_dtype == torch.bfloat16 else 0
    stream = _cuda_stream_ptr(x.device)

    x_h = torch.empty((num_pairs, k_pad), dtype=work_dtype, device=x.device)
    y_f32 = torch.empty((num_pairs, n_pad), dtype=torch.float32, device=x.device)
    y_out = torch.empty((num_pairs, int(out_dim)), dtype=work_dtype, device=x.device)
    if num_pairs == 0:
        return y_out.to(x.dtype)
    err = lib.exl3_moe_proj_c(
        xc_work.data_ptr(), x_h.data_ptr(), y_f32.data_ptr(), y_out.data_ptr(),
        trellis_ptrs.data_ptr(), suh_ptrs.data_ptr(), svh_ptrs.data_ptr(),
        k_half2_arr.data_ptr(), cb_arr.data_ptr(), ids_c.data_ptr(),
        num_pairs, top_k, num_experts, in_dim, int(tk_count), int(tn_count), int(out_dim),
        1 if share_input else 0, is_bf16, stream,
    )
    if err != 0:
        raise RuntimeError(f"exl3_moe_proj_c failed with CUDA error {err}")
    return y_out if y_out.dtype == x.dtype else y_out.to(x.dtype)


def _exl3_moe_proj_fake(
    x: torch.Tensor,
    trellis_ptrs: torch.Tensor,
    suh_ptrs: torch.Tensor,
    svh_ptrs: torch.Tensor,
    k_half2_arr: torch.Tensor,
    cb_arr: torch.Tensor,
    topk_ids: torch.Tensor,
    tk_count: int,
    tn_count: int,
    out_dim: int,
    share_input: bool,
) -> torch.Tensor:
    del trellis_ptrs, suh_ptrs, svh_ptrs, k_half2_arr, cb_arr, tk_count, tn_count, share_input
    return torch.empty((topk_ids.numel(), int(out_dim)), dtype=x.dtype, device=x.device)


_OP_EXL3_LINEAR = None
_OP_EXL3_MOE_PROJ = None
try:
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="_kaillm_exl3_linear",
        op_func=_exl3_linear_eager,
        fake_impl=_exl3_linear_fake,
    )
    direct_register_custom_op(
        op_name="_kaillm_exl3_moe_proj",
        op_func=_exl3_moe_proj_eager,
        fake_impl=_exl3_moe_proj_fake,
    )
    _OP_EXL3_LINEAR = torch.ops.vllm._kaillm_exl3_linear
    _OP_EXL3_MOE_PROJ = torch.ops.vllm._kaillm_exl3_moe_proj
except Exception:
    _OP_EXL3_LINEAR = None
    _OP_EXL3_MOE_PROJ = None


def exl3_linear(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    k_half2: int,
    codebook: int,
    *,
    out_features: int | None = None,
    bias: torch.Tensor | None = None,
    gemv_max_m: int = 16,
    reconstruct_slice_n: int = 8192,
) -> torch.Tensor:
    """Compute EXL3 linear `(((x * suh) @ H_128) @ W_hat) @ H_128 * svh + bias` (torch.compile safe)."""
    out_dim = int(trellis.shape[1]) * 16 if out_features is None else int(out_features)
    if _OP_EXL3_LINEAR is not None and x.is_cuda and trellis.is_cuda:
        return _OP_EXL3_LINEAR(
            x, trellis, suh, svh, int(k_half2), int(codebook),
            out_dim, bias, int(gemv_max_m), int(reconstruct_slice_n),
        )
    return _exl3_linear_eager(
        x, trellis, suh, svh, int(k_half2), int(codebook),
        out_dim, bias, int(gemv_max_m), int(reconstruct_slice_n),
    )


def exl3_moe_proj(
    x: torch.Tensor,
    trellis_ptrs: torch.Tensor,
    suh_ptrs: torch.Tensor,
    svh_ptrs: torch.Tensor,
    k_half2_arr: torch.Tensor,
    cb_arr: torch.Tensor,
    topk_ids: torch.Tensor,
    tk_count: int,
    tn_count: int,
    out_dim: int,
    *,
    share_input: bool,
) -> torch.Tensor:
    """CUDA-graph & torch.compile safe routed EXL3 MoE projection returning `[M * top_k, out_dim]`."""
    if _OP_EXL3_MOE_PROJ is not None and x.is_cuda:
        return _OP_EXL3_MOE_PROJ(
            x, trellis_ptrs, suh_ptrs, svh_ptrs, k_half2_arr, cb_arr,
            topk_ids, int(tk_count), int(tn_count), int(out_dim), bool(share_input),
        )
    return _exl3_moe_proj_eager(
        x, trellis_ptrs, suh_ptrs, svh_ptrs, k_half2_arr, cb_arr,
        topk_ids, int(tk_count), int(tn_count), int(out_dim), bool(share_input),
    )
