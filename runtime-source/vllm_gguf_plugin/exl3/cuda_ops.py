# SPDX-License-Identifier: Apache-2.0
"""Relocation-safe CUDA shared-library builder & runtime dispatch for native EXL3 v4 kernels."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import threading

import torch

from .format import exl3_linear_cpu

_LIB = None
_LIB_ERR: Exception | None = None
_LIB_LOCK = threading.Lock()
_MMA_CAP_CACHE: dict[int, bool] = {}

_KERNEL_SRC = Path(__file__).resolve().parents[1] / "native" / "kernels" / "exl3_cuda.cu"
_CONTRACT = "kaillm-exl3-cuda-v4b"
_STEM = "kaillm_exl3_cuda"


def _can_use_mma(device: torch.device) -> bool:
    if os.getenv("KAILLM_EXL3_DISABLE_MMA", "0") == "1":
        return False
    idx = int(device.index or 0)
    cached = _MMA_CAP_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        ok = torch.cuda.get_device_capability(device) >= (8, 0)
    except Exception:
        ok = False
    _MMA_CAP_CACHE[idx] = ok
    return ok


def _bind_lib(path: str) -> ctypes.CDLL:
    from ..native.platform_compat import load_shared_library

    lib = load_shared_library(path)
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int

    lib.exl3_had_128_c.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.exl3_had_128_c.restype = c_i

    lib.exl3_had_128_f32_out_c.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.exl3_had_128_f32_out_c.restype = c_i

    lib.exl3_reconstruct_c.argtypes = [c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.exl3_reconstruct_c.restype = c_i

    lib.exl3_reconstruct_batch_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_reconstruct_batch_c.restype = c_i

    lib.exl3_gemv_c.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.exl3_gemv_c.restype = c_i

    lib.exl3_moe_had_in_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_had_in_c.restype = c_i

    lib.exl3_moe_gemv_f32_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_gemv_f32_c.restype = c_i

    lib.exl3_moe_mid_act_had_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_mid_act_had_c.restype = c_i

    lib.exl3_moe_had_out_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_had_out_c.restype = c_i

    lib.exl3_moe_proj_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_proj_c.restype = c_i

    lib.exl3_mma_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_mma_c.restype = c_i

    lib.exl3_mma_multi_c.argtypes = [
        c_vp, c_vp, c_vp, c_i,
        c_vp, c_vp, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_i, c_i, c_i, c_i, c_i,
        c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_mma_multi_c.restype = c_i

    lib.exl3_moe_mma_grouped_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_mma_grouped_c.restype = c_i

    lib.exl3_moe_build_groups_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_build_groups_c.restype = c_i

    lib.exl3_moe_mma_decode_grouped_c.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i, c_vp,
    ]
    lib.exl3_moe_mma_decode_grouped_c.restype = c_i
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


def exl3_reconstruct_bf16(
    trellis: torch.Tensor,
    k_half2: int,
    codebook: int,
    *,
    slice_tiles: int = 1024,
) -> torch.Tensor:
    """Reconstruct an entire EXL3 trellis matrix `[tk, tn, words]` once to BF16 `[k_pad, n_pad]`."""
    lib = _load_exl3_lib()
    if lib is None or not trellis.is_cuda:
        raise RuntimeError("exl3_reconstruct_bf16 requires CUDA and compiled EXL3 library")
    tk_count = int(trellis.shape[0])
    tn_total = int(trellis.shape[1])
    k_pad = tk_count * 16
    n_pad = tn_total * 16
    stream = _cuda_stream_ptr(trellis.device)
    if tn_total <= slice_tiles:
        w_hat = torch.empty((k_pad, n_pad), dtype=torch.bfloat16, device=trellis.device)
        err = lib.exl3_reconstruct_c(
            trellis.data_ptr(), w_hat.data_ptr(),
            tk_count, tn_total, 0, tn_total, int(k_half2), int(codebook), 1, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_reconstruct_c failed with CUDA error {err}")
        return w_hat
    w_hat = torch.empty((k_pad, n_pad), dtype=torch.bfloat16, device=trellis.device)
    w_buf = torch.empty((k_pad, slice_tiles * 16), dtype=torch.bfloat16, device=trellis.device)
    for tn0 in range(0, tn_total, slice_tiles):
        tn_cur = min(slice_tiles, tn_total - tn0)
        col0 = tn0 * 16
        col_pad = tn_cur * 16
        w_slice = w_buf[:, :col_pad] if tn_cur == slice_tiles else torch.empty(
            (k_pad, col_pad), dtype=torch.bfloat16, device=trellis.device
        )
        err = lib.exl3_reconstruct_c(
            trellis.data_ptr(), w_slice.data_ptr(),
            tk_count, tn_total, tn0, tn_cur, int(k_half2), int(codebook), 1, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_reconstruct_c slice failed with CUDA error {err}")
        w_hat[:, col0 : col0 + col_pad].copy_(w_slice)
    return w_hat


def exl3_linear_cached_bf16(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    out_features: int = 0,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact cached-BF16 EXL3 linear: `(((x * suh) @ H_128) @ w_bf16) @ H_128 * svh + bias`."""
    orig_shape = x.shape
    in_dim = orig_shape[-1]
    k_pad, n_pad = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    out_dim = n_pad if out_features <= 0 else int(out_features)
    rows = x.numel() // in_dim if in_dim > 0 else 0
    if rows == 0:
        return torch.empty((*orig_shape[:-1], out_dim), dtype=x.dtype, device=x.device)
    lib = _load_exl3_lib()
    assert lib is not None
    x2 = x.reshape(rows, in_dim).to(torch.bfloat16).contiguous()
    stream = _cuda_stream_ptr(x2.device)
    x_h = torch.empty((rows, k_pad), dtype=torch.bfloat16, device=x2.device)
    err = lib.exl3_had_128_c(
        x2.data_ptr(), x_h.data_ptr(),
        suh.data_ptr(), 0, 0,
        rows, in_dim, k_pad, k_pad, k_pad, 1, stream,
    )
    if err != 0:
        raise RuntimeError(f"exl3_had_128_c (in) failed with CUDA error {err}")
    y_h = torch.mm(x_h, w_bf16)
    bias_work = bias.to(torch.bfloat16).contiguous() if bias is not None else None
    y = torch.empty((rows, out_dim), dtype=torch.bfloat16, device=x2.device)
    err = lib.exl3_had_128_c(
        y_h.data_ptr(), y.data_ptr(),
        0, svh.data_ptr(), bias_work.data_ptr() if bias_work is not None else 0,
        rows, n_pad, n_pad, out_dim, out_dim, 1, stream,
    )
    if err != 0:
        raise RuntimeError(f"exl3_had_128_c (out) failed with CUDA error {err}")
    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y.reshape(*orig_shape[:-1], out_dim)


def _cuda_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _exl3_linear_into(
    x2_work: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    k_half2: int,
    codebook: int,
    out_dim: int,
    bias_work: torch.Tensor | None,
    gemv_max_m: int,
    reconstruct_slice_n: int,
    *,
    lib: ctypes.CDLL,
    y_dst: torch.Tensor,
    out_col_offset: int,
    out_stride: int,
    x_h_precomputed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one EXL3 linear writing directly into `y_dst[:, out_col_offset : out_col_offset + out_dim]`."""
    rows, in_dim = x2_work.shape
    work_dtype = x2_work.dtype
    is_bf16 = 1 if work_dtype == torch.bfloat16 else 0
    elem_bytes = 2
    stream = _cuda_stream_ptr(x2_work.device)
    tk_count = int(trellis.shape[0])
    tn_total = int(trellis.shape[1])
    k_pad = tk_count * 16
    n_pad = tn_total * 16

    if x_h_precomputed is not None:
        x_h = x_h_precomputed
    else:
        x_h = torch.empty((rows, k_pad), dtype=work_dtype, device=x2_work.device)
        err = lib.exl3_had_128_c(
            x2_work.data_ptr(), x_h.data_ptr(),
            suh.data_ptr(), 0, 0,
            rows, in_dim, k_pad, k_pad, k_pad, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_had_128_c (in) failed with CUDA error {err}")

    y_ptr = y_dst.data_ptr() + int(out_col_offset) * elem_bytes

    mma_min_m = int(os.getenv("KAILLM_EXL3_MMA_MIN_M", "1"))
    mma_max_m = int(os.getenv("KAILLM_EXL3_MMA_MAX_M", "64"))
    if mma_min_m <= rows <= mma_max_m and _can_use_mma(x2_work.device):
        # Decode / mid-batch regime (M=1..64): zero-barrier BN=16, KW=8 L1-__ldg Tensor-Core MMA!
        # Auto split_k (split_k=0) fills all SMs even on narrow o_proj/k_proj/v_proj.
        # For M > 64 (long prefill), falls through to reconstruct + cuBLAS for full BF16 Tensor-Core TFLOPS.
        y_f32 = torch.empty((rows, n_pad), dtype=torch.float32, device=x2_work.device)
        err = lib.exl3_mma_c(
            x_h.data_ptr(), trellis.data_ptr(), y_f32.data_ptr(),
            0, 0,
            rows, tk_count, tn_total, int(k_half2), int(codebook),
            out_dim, n_pad, 0, 0, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_mma_c (kw8) failed with CUDA error {err}")
        err = lib.exl3_had_128_f32_out_c(
            y_f32.data_ptr(), y_ptr,
            svh.data_ptr(), bias_work.data_ptr() if bias_work is not None else 0,
            rows, n_pad, out_dim, out_stride, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_had_128_f32_out_c (after mma kw8) failed with CUDA error {err}")
        return x_h

    if rows <= gemv_max_m:
        y_f32 = torch.empty((rows, n_pad), dtype=torch.float32, device=x2_work.device)
        err = lib.exl3_gemv_c(
            x_h.data_ptr(), trellis.data_ptr(), y_f32.data_ptr(),
            rows, tk_count, tn_total, int(k_half2), int(codebook), is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_gemv_c failed with CUDA error {err}")
        err = lib.exl3_had_128_f32_out_c(
            y_f32.data_ptr(), y_ptr,
            svh.data_ptr(), bias_work.data_ptr() if bias_work is not None else 0,
            rows, n_pad, out_dim, out_stride, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_had_128_f32_out_c failed with CUDA error {err}")
    else:
        slice_tiles = max(8, ((reconstruct_slice_n + 127) // 128) * 8)
        if tn_total <= slice_tiles:
            w_hat = torch.empty((k_pad, n_pad), dtype=work_dtype, device=x2_work.device)
            err = lib.exl3_reconstruct_c(
                trellis.data_ptr(), w_hat.data_ptr(),
                tk_count, tn_total, 0, tn_total, int(k_half2), int(codebook), is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_reconstruct_c failed with CUDA error {err}")
            y_h = torch.mm(x_h, w_hat)
            err = lib.exl3_had_128_c(
                y_h.data_ptr(), y_ptr,
                0, svh.data_ptr(), bias_work.data_ptr() if bias_work is not None else 0,
                rows, n_pad, n_pad, out_dim, out_stride, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_had_128_c (out) failed with CUDA error {err}")
        else:
            w_buf = torch.empty((k_pad, slice_tiles * 16), dtype=work_dtype, device=x2_work.device)
            for tn0 in range(0, tn_total, slice_tiles):
                tn_cur = min(slice_tiles, tn_total - tn0)
                col0 = tn0 * 16
                col_pad = tn_cur * 16
                col_out = min(col_pad, max(0, out_dim - col0))
                if col_out <= 0:
                    break
                w_slice = w_buf[:, :col_pad] if tn_cur == slice_tiles else torch.empty(
                    (k_pad, col_pad), dtype=work_dtype, device=x2_work.device
                )
                err = lib.exl3_reconstruct_c(
                    trellis.data_ptr(), w_slice.data_ptr(),
                    tk_count, tn_total, tn0, tn_cur, int(k_half2), int(codebook), is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_reconstruct_c slice failed with CUDA error {err}")
                y_h_slice = torch.mm(x_h, w_slice)
                svh_slice = svh[col0 : col0 + col_pad]
                b_slice = bias_work[col0 : col0 + col_out] if bias_work is not None else None
                err = lib.exl3_had_128_c(
                    y_h_slice.data_ptr(), y_ptr + col0 * elem_bytes,
                    0, svh_slice.data_ptr(), b_slice.data_ptr() if b_slice is not None else 0,
                    rows, col_pad, col_pad, col_out, out_stride, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_had_128_c slice out failed with CUDA error {err}")
    return x_h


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

    bias_work = None
    if bias is not None:
        bias_work = (bias.to(work_dtype) if bias.dtype != work_dtype else bias).contiguous()

    y = torch.empty((rows, out_dim), dtype=work_dtype, device=x.device)
    _exl3_linear_into(
        x2_work, trellis, suh, svh, k_half2, codebook, out_dim, bias_work,
        gemv_max_m, reconstruct_slice_n,
        lib=lib, y_dst=y, out_col_offset=0, out_stride=out_dim,
    )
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


def _exl3_linear_multi_eager(
    x: torch.Tensor,
    trellises: list[torch.Tensor],
    suhs: list[torch.Tensor],
    svhs: list[torch.Tensor],
    k_half2s: list[int],
    codebooks: list[int],
    out_dims: list[int],
    shared_suh: bool,
    gemv_max_m: int,
    reconstruct_slice_n: int,
) -> torch.Tensor:
    """Zero-cat multi-projection EXL3 linear (QKV / gate_up) writing directly into one output buffer."""
    orig_shape = x.shape
    in_dim = orig_shape[-1]
    total_out = sum(int(d) for d in out_dims)
    rows = x.numel() // in_dim if in_dim > 0 else 0
    if rows == 0:
        return torch.empty((*orig_shape[:-1], total_out), dtype=x.dtype, device=x.device)

    lib = _load_exl3_lib()
    if lib is None or not x.is_cuda:
        outs = [
            exl3_linear_cpu(x, t, su, sv, kh, cb, out_features=od)
            for t, su, sv, kh, cb, od in zip(trellises, suhs, svhs, k_half2s, codebooks, out_dims)
        ]
        return torch.cat(outs, dim=-1)

    x2 = x.reshape(rows, in_dim).contiguous()
    if x2.dtype not in (torch.float16, torch.bfloat16):
        work_dtype = torch.bfloat16
        x2_work = x2.to(work_dtype)
    else:
        work_dtype = x2.dtype
        x2_work = x2

    y = torch.empty((rows, total_out), dtype=work_dtype, device=x.device)
    mma_min_m = int(os.getenv("KAILLM_EXL3_MMA_MIN_M", "1"))
    mma_max_m = int(os.getenv("KAILLM_EXL3_MMA_MAX_M", "64"))
    num_parts = len(trellises)
    if (
        mma_min_m <= rows <= mma_max_m
        and shared_suh
        and 2 <= num_parts <= 3
        and _can_use_mma(x2_work.device)
        and all((int(t.shape[1]) & 7) == 0 and int(t.shape[0]) == int(trellises[0].shape[0]) for t in trellises)
    ):
        tk_count = int(trellises[0].shape[0])
        k_pad = tk_count * 16
        is_bf16 = 1 if work_dtype == torch.bfloat16 else 0
        stream = _cuda_stream_ptr(x2_work.device)
        x_h = torch.empty((rows, k_pad), dtype=work_dtype, device=x2_work.device)
        err = lib.exl3_had_128_c(
            x2_work.data_ptr(), x_h.data_ptr(),
            suhs[0].data_ptr(), 0, 0,
            rows, in_dim, k_pad, k_pad, k_pad, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_had_128_c (multi in) failed with CUDA error {err}")
        total_n_pad = sum(int(t.shape[1]) * 16 for t in trellises)
        y_f32_multi = torch.empty((rows, total_n_pad), dtype=torch.float32, device=x2_work.device)
        c0 = 0
        c1 = int(out_dims[0])
        c2 = c1 + int(out_dims[1])
        err = lib.exl3_mma_multi_c(
            x_h.data_ptr(), y.data_ptr(),
            y_f32_multi.data_ptr(),
            num_parts,
            trellises[0].data_ptr(), svhs[0].data_ptr(), int(k_half2s[0]), int(codebooks[0]), int(trellises[0].shape[1]), int(out_dims[0]), c0,
            trellises[1].data_ptr(), svhs[1].data_ptr(), int(k_half2s[1]), int(codebooks[1]), int(trellises[1].shape[1]), int(out_dims[1]), c1,
            trellises[2].data_ptr() if num_parts > 2 else 0,
            svhs[2].data_ptr() if num_parts > 2 else 0,
            int(k_half2s[2]) if num_parts > 2 else 0,
            int(codebooks[2]) if num_parts > 2 else 0,
            int(trellises[2].shape[1]) if num_parts > 2 else 0,
            int(out_dims[2]) if num_parts > 2 else 0,
            c2,
            rows, tk_count, total_out, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_mma_multi_c failed with CUDA error {err}")
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return y.reshape(*orig_shape[:-1], total_out)

    cached_xh: torch.Tensor | None = None
    col_off = 0
    for t, su, sv, kh, cb, od in zip(trellises, suhs, svhs, k_half2s, codebooks, out_dims):
        xh_out = _exl3_linear_into(
            x2_work, t, su, sv, int(kh), int(cb), int(od), None,
            gemv_max_m, reconstruct_slice_n,
            lib=lib, y_dst=y, out_col_offset=col_off, out_stride=total_out,
            x_h_precomputed=cached_xh if shared_suh else None,
        )
        if shared_suh and cached_xh is None:
            cached_xh = xh_out
        col_off += int(od)

    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y.reshape(*orig_shape[:-1], total_out)


def _exl3_linear_multi_fake(
    x: torch.Tensor,
    trellises: list[torch.Tensor],
    suhs: list[torch.Tensor],
    svhs: list[torch.Tensor],
    k_half2s: list[int],
    codebooks: list[int],
    out_dims: list[int],
    shared_suh: bool,
    gemv_max_m: int,
    reconstruct_slice_n: int,
) -> torch.Tensor:
    del trellises, suhs, svhs, k_half2s, codebooks, shared_suh, gemv_max_m, reconstruct_slice_n
    return torch.empty((*x.shape[:-1], sum(int(d) for d in out_dims)), dtype=x.dtype, device=x.device)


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


def exl3_moe_decode_fused(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    g_trellis_ptrs: torch.Tensor,
    g_suh_ptrs: torch.Tensor,
    g_svh_ptrs: torch.Tensor,
    g_k_half2: torch.Tensor,
    g_cb: torch.Tensor,
    u_trellis_ptrs: torch.Tensor,
    u_suh_ptrs: torch.Tensor,
    u_svh_ptrs: torch.Tensor,
    u_k_half2: torch.Tensor,
    u_cb: torch.Tensor,
    d_trellis_ptrs: torch.Tensor,
    d_suh_ptrs: torch.Tensor,
    d_svh_ptrs: torch.Tensor,
    d_k_half2: torch.Tensor,
    d_cb: torch.Tensor,
    gu_tk: int,
    gu_tn: int,
    d_tk: int,
    d_tn: int,
    inter_dim: int,
    hidden_dim: int,
    uniform_cb_g: int,
    uniform_cb_u: int,
    uniform_cb_d: int,
    act_kind: int,
) -> torch.Tensor:
    """Fused CUDA-graph-safe EXL3 MoE decode (M<=16): templated CB + fused Gate/Up->Act->HadIn + weighted HadOut."""
    lib = _load_exl3_lib()
    if lib is None or not x.is_cuda:
        raise RuntimeError(f"EXL3 CUDA library unavailable for MoE decode: {_LIB_ERR}")
    num_tokens, in_dim = x.shape
    work_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    xc = (x if x.dtype == work_dtype else x.to(work_dtype)).contiguous()
    ids_c = topk_ids.to(torch.int32).contiguous()
    w_f32 = topk_weights.to(torch.float32).contiguous()
    top_k = int(ids_c.shape[1])
    num_pairs = int(ids_c.numel())
    num_experts = int(g_trellis_ptrs.shape[0])
    k_pad = gu_tk * 16
    inter_pad = gu_tn * 16
    d_n_pad = d_tn * 16
    is_bf16 = 1 if work_dtype == torch.bfloat16 else 0
    stream = _cuda_stream_ptr(x.device)

    use_grouped_mma = (
        num_tokens >= int(os.getenv("KAILLM_EXL3_MOE_MMA_MIN_M", "2"))
        and num_pairs <= 128
        and _can_use_mma(x.device)
    )
    if use_grouped_mma:
        grp_expert = torch.empty((num_pairs,), dtype=torch.int32, device=x.device)
        grp_count = torch.empty((num_pairs,), dtype=torch.int32, device=x.device)
        grp_pairs = torch.empty((num_pairs, 16), dtype=torch.int32, device=x.device)
        err = lib.exl3_moe_build_groups_c(
            ids_c.data_ptr(), grp_expert.data_ptr(), grp_count.data_ptr(), grp_pairs.data_ptr(),
            num_pairs, num_experts, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_build_groups_c failed: {err}")

    # 1. Gate & Up input Hadamard + grouped Tensor-Core MMA (M>=3) or templated GEMV (M<=2) -> FP32
    x_hg = torch.empty((num_pairs, k_pad), dtype=work_dtype, device=x.device)
    err = lib.exl3_moe_had_in_c(
        xc.data_ptr(), x_hg.data_ptr(), g_suh_ptrs.data_ptr(), ids_c.data_ptr(),
        num_pairs, top_k, num_experts, in_dim, k_pad, 1, is_bf16, stream,
    )
    if err != 0:
        raise RuntimeError(f"exl3_moe_had_in_c (gate) failed: {err}")
    g_f32 = torch.empty((num_pairs, inter_pad), dtype=torch.float32, device=x.device)
    if use_grouped_mma:
        err = lib.exl3_moe_mma_decode_grouped_c(
            x_hg.data_ptr(), g_trellis_ptrs.data_ptr(), g_k_half2.data_ptr(), g_cb.data_ptr(),
            grp_expert.data_ptr(), grp_count.data_ptr(), grp_pairs.data_ptr(), g_f32.data_ptr(),
            num_pairs, gu_tk, gu_tn, uniform_cb_g, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_mma_decode_grouped_c (gate) failed: {err}")
    else:
        err = lib.exl3_moe_gemv_f32_c(
            x_hg.data_ptr(), g_trellis_ptrs.data_ptr(), g_k_half2.data_ptr(), g_cb.data_ptr(),
            ids_c.data_ptr(), g_f32.data_ptr(),
            num_pairs, num_experts, gu_tk, gu_tn, uniform_cb_g, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_gemv_f32_c (gate) failed: {err}")

    # Reuse x_hg buffer for x_hu (saves allocation!)
    err = lib.exl3_moe_had_in_c(
        xc.data_ptr(), x_hg.data_ptr(), u_suh_ptrs.data_ptr(), ids_c.data_ptr(),
        num_pairs, top_k, num_experts, in_dim, k_pad, 1, is_bf16, stream,
    )
    if err != 0:
        raise RuntimeError(f"exl3_moe_had_in_c (up) failed: {err}")
    u_f32 = torch.empty((num_pairs, inter_pad), dtype=torch.float32, device=x.device)
    if use_grouped_mma:
        err = lib.exl3_moe_mma_decode_grouped_c(
            x_hg.data_ptr(), u_trellis_ptrs.data_ptr(), u_k_half2.data_ptr(), u_cb.data_ptr(),
            grp_expert.data_ptr(), grp_count.data_ptr(), grp_pairs.data_ptr(), u_f32.data_ptr(),
            num_pairs, gu_tk, gu_tn, uniform_cb_u, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_mma_decode_grouped_c (up) failed: {err}")
    else:
        err = lib.exl3_moe_gemv_f32_c(
            x_hg.data_ptr(), u_trellis_ptrs.data_ptr(), u_k_half2.data_ptr(), u_cb.data_ptr(),
            ids_c.data_ptr(), u_f32.data_ptr(),
            num_pairs, num_experts, gu_tk, gu_tn, uniform_cb_u, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_gemv_f32_c (up) failed: {err}")

    # 2. SINGLE fused mid-stage kernel: HadOut(g)*svh_g, HadOut(u)*svh_u, Act(g,u), *suh_d, HadIn -> mid_h
    mid_h = torch.empty((num_pairs, d_tk * 16), dtype=work_dtype, device=x.device)
    err = lib.exl3_moe_mid_act_had_c(
        g_f32.data_ptr(), u_f32.data_ptr(), mid_h.data_ptr(),
        g_svh_ptrs.data_ptr(), u_svh_ptrs.data_ptr(), d_suh_ptrs.data_ptr(),
        ids_c.data_ptr(), num_pairs, num_experts, inter_pad, inter_dim, act_kind, 1, is_bf16, stream,
    )
    if err != 0:
        raise RuntimeError(f"exl3_moe_mid_act_had_c failed: {err}")

    # 3. Down grouped MMA / GEMV + fused weighted HadOut (masks invalid e < 0 to 0 directly in kernel)
    d_f32 = torch.empty((num_pairs, d_n_pad), dtype=torch.float32, device=x.device)
    if use_grouped_mma:
        err = lib.exl3_moe_mma_decode_grouped_c(
            mid_h.data_ptr(), d_trellis_ptrs.data_ptr(), d_k_half2.data_ptr(), d_cb.data_ptr(),
            grp_expert.data_ptr(), grp_count.data_ptr(), grp_pairs.data_ptr(), d_f32.data_ptr(),
            num_pairs, d_tk, d_tn, uniform_cb_d, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_mma_decode_grouped_c (down) failed: {err}")
    else:
        err = lib.exl3_moe_gemv_f32_c(
            mid_h.data_ptr(), d_trellis_ptrs.data_ptr(), d_k_half2.data_ptr(), d_cb.data_ptr(),
            ids_c.data_ptr(), d_f32.data_ptr(),
            num_pairs, num_experts, d_tk, d_tn, uniform_cb_d, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_gemv_f32_c (down) failed: {err}")

    d_weighted = torch.empty((num_pairs, hidden_dim), dtype=work_dtype, device=x.device)
    err = lib.exl3_moe_had_out_c(
        d_f32.data_ptr(), d_weighted.data_ptr(),
        d_svh_ptrs.data_ptr(), w_f32.data_ptr(), ids_c.data_ptr(),
        num_pairs, num_experts, d_n_pad, hidden_dim, 1, is_bf16, stream,
    )
    if err != 0:
        raise RuntimeError(f"exl3_moe_had_out_c (down) failed: {err}")

    out = d_weighted.view(num_tokens, top_k, hidden_dim).sum(dim=1)
    return out if out.dtype == x.dtype else out.to(x.dtype)


def exl3_moe_prefill_batched(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    g_trellis_ptrs: torch.Tensor,
    g_suh_ptrs: torch.Tensor,
    g_svh_ptrs: torch.Tensor,
    g_k_half2: torch.Tensor,
    g_cb: torch.Tensor,
    u_trellis_ptrs: torch.Tensor,
    u_suh_ptrs: torch.Tensor,
    u_svh_ptrs: torch.Tensor,
    u_k_half2: torch.Tensor,
    u_cb: torch.Tensor,
    d_trellis_ptrs: torch.Tensor,
    d_suh_ptrs: torch.Tensor,
    d_svh_ptrs: torch.Tensor,
    d_k_half2: torch.Tensor,
    d_cb: torch.Tensor,
    gu_tk: int,
    gu_tn: int,
    d_tk: int,
    d_tn: int,
    inter_dim: int,
    hidden_dim: int,
    uniform_cb_g: int,
    uniform_cb_u: int,
    uniform_cb_d: int,
    act_kind: int,
    apply_router_weight_on_input: bool = False,
    expert_chunk: int = 16,
) -> torch.Tensor:
    """Batched Tensor-Core EXL3 MoE prefill: chunked batch-reconstruct + cuBLAS GEMM + fused mid-Had + weighted HadOut."""
    lib = _load_exl3_lib()
    if lib is None or not x.is_cuda:
        raise RuntimeError(f"EXL3 CUDA library unavailable for MoE prefill: {_LIB_ERR}")
    num_tokens, in_dim = x.shape
    num_experts = int(g_trellis_ptrs.shape[0])
    top_k = int(topk_ids.shape[1])
    work_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    xc = (x if x.dtype == work_dtype else x.to(work_dtype)).contiguous()
    is_bf16 = 1 if work_dtype == torch.bfloat16 else 0
    stream = _cuda_stream_ptr(x.device)

    out = torch.zeros((num_tokens, hidden_dim), dtype=work_dtype, device=x.device)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).to(torch.float32)
    tok_idx = torch.arange(num_tokens, device=x.device).repeat_interleave(top_k)
    valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
    if not bool(valid_mask.any()):
        return out if out.dtype == x.dtype else out.to(x.dtype)

    v_ids = flat_ids[valid_mask].to(torch.int32)
    v_tok = tok_idx[valid_mask]
    v_w = flat_w[valid_mask]

    order = torch.argsort(v_ids)
    s_ids = v_ids[order].contiguous()
    s_tok = v_tok[order].contiguous()
    s_w = v_w[order].contiguous()
    uniq, counts = torch.unique_consecutive(s_ids, return_counts=True)
    num_active = int(uniq.numel())
    counts_cpu = counts.tolist()

    # Prefix sums of sorted token spans per active expert
    offsets = [0]
    for c in counts_cpu:
        offsets.append(offsets[-1] + c)

    k_pad = gu_tk * 16
    inter_pad = gu_tn * 16
    d_k_pad = d_tk * 16
    d_n_pad = d_tn * 16

    x_sorted = xc.index_select(0, s_tok)
    if apply_router_weight_on_input:
        x_sorted = x_sorted * s_w.to(work_dtype).unsqueeze(-1)
    x_sorted = x_sorted.contiguous()

    total_pairs = int(s_ids.numel())

    # EXL3 v4.1 fast path (sm_80+): zero-barrier BN=16, KW=8, BM=32 grouped MoE MMA!
    if _can_use_mma(x.device):
        uniq_cpu = uniq.tolist()
        chunk_e = num_active if total_pairs <= 32768 else max(1, min(32, num_active))
        for c0 in range(0, num_active, chunk_e):
            c1 = min(c0 + chunk_e, num_active)
            p0 = offsets[c0]
            p1 = offsets[c1]
            n_p = p1 - p0
            if n_p <= 0:
                continue
            ids_chunk = s_ids[p0:p1].contiguous()
            x_chunk = x_sorted[p0:p1].contiguous()
            tok_chunk = s_tok[p0:p1]
            w_chunk = None if apply_router_weight_on_input else s_w[p0:p1].contiguous()

            tiles_flat: list[int] = []
            for slot_i in range(c0, c1):
                e_id = int(uniq_cpu[slot_i])
                lo = offsets[slot_i] - p0
                hi = offsets[slot_i + 1] - p0
                for r0 in range(lo, hi, 32):
                    tiles_flat.extend((e_id, r0, min(hi, r0 + 32)))
            tile_meta = torch.tensor(tiles_flat, dtype=torch.int32, device=x.device).view(-1, 3)
            num_m_tiles = int(tile_meta.shape[0])

            x_h_chunk = torch.empty((n_p, k_pad), dtype=work_dtype, device=x.device)
            err = lib.exl3_moe_had_in_c(
                x_chunk.data_ptr(), x_h_chunk.data_ptr(), g_suh_ptrs.data_ptr(), ids_chunk.data_ptr(),
                n_p, 1, num_experts, in_dim, k_pad, 0, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_had_in_c (mma prefill gate) failed: {err}")
            g_h = torch.empty((n_p, inter_pad), dtype=work_dtype, device=x.device)
            err = lib.exl3_moe_mma_grouped_c(
                x_h_chunk.data_ptr(), g_trellis_ptrs.data_ptr(), g_k_half2.data_ptr(), g_cb.data_ptr(),
                tile_meta.data_ptr(), g_h.data_ptr(),
                num_m_tiles, gu_tk, gu_tn, uniform_cb_g, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_mma_grouped_c (gate) failed: {err}")

            err = lib.exl3_moe_had_in_c(
                x_chunk.data_ptr(), x_h_chunk.data_ptr(), u_suh_ptrs.data_ptr(), ids_chunk.data_ptr(),
                n_p, 1, num_experts, in_dim, k_pad, 0, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_had_in_c (mma prefill up) failed: {err}")
            u_h = torch.empty((n_p, inter_pad), dtype=work_dtype, device=x.device)
            err = lib.exl3_moe_mma_grouped_c(
                x_h_chunk.data_ptr(), u_trellis_ptrs.data_ptr(), u_k_half2.data_ptr(), u_cb.data_ptr(),
                tile_meta.data_ptr(), u_h.data_ptr(),
                num_m_tiles, gu_tk, gu_tn, uniform_cb_u, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_mma_grouped_c (up) failed: {err}")

            mid_h = torch.empty((n_p, d_k_pad), dtype=work_dtype, device=x.device)
            err = lib.exl3_moe_mid_act_had_c(
                g_h.data_ptr(), u_h.data_ptr(), mid_h.data_ptr(),
                g_svh_ptrs.data_ptr(), u_svh_ptrs.data_ptr(), d_suh_ptrs.data_ptr(),
                ids_chunk.data_ptr(), n_p, num_experts, inter_pad, inter_dim, act_kind, 0, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_mid_act_had_c (mma prefill) failed: {err}")

            d_h = torch.empty((n_p, d_n_pad), dtype=work_dtype, device=x.device)
            err = lib.exl3_moe_mma_grouped_c(
                mid_h.data_ptr(), d_trellis_ptrs.data_ptr(), d_k_half2.data_ptr(), d_cb.data_ptr(),
                tile_meta.data_ptr(), d_h.data_ptr(),
                num_m_tiles, d_tk, d_tn, uniform_cb_d, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_mma_grouped_c (down) failed: {err}")

            d_out = torch.empty((n_p, hidden_dim), dtype=work_dtype, device=x.device)
            err = lib.exl3_moe_had_out_c(
                d_h.data_ptr(), d_out.data_ptr(),
                d_svh_ptrs.data_ptr(), w_chunk.data_ptr() if w_chunk is not None else 0,
                ids_chunk.data_ptr(), n_p, num_experts, d_n_pad, hidden_dim, 0, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_had_out_c (mma prefill down) failed: {err}")
            out.index_add_(0, tok_chunk, d_out)
        return out if out.dtype == x.dtype else out.to(x.dtype)

    # Fallback (sm_75 or non-128-aligned): chunked batch-reconstruct + cuBLAS GEMM
    eff_chunk = max(1, min(int(expert_chunk), num_active))
    w_gu_buf = torch.empty((eff_chunk, k_pad, inter_pad), dtype=work_dtype, device=x.device)
    w_d_buf = torch.empty((eff_chunk, d_k_pad, d_n_pad), dtype=work_dtype, device=x.device)

    for c0 in range(0, num_active, eff_chunk):
        c1 = min(c0 + eff_chunk, num_active)
        n_e = c1 - c0
        p0 = offsets[c0]
        p1 = offsets[c1]
        n_p = p1 - p0
        if n_p <= 0:
            continue

        e_chunk = uniq[c0:c1].to(torch.int32).contiguous()
        ids_chunk = s_ids[p0:p1].contiguous()
        x_chunk = x_sorted[p0:p1].contiguous()
        tok_chunk = s_tok[p0:p1]
        w_chunk = None if apply_router_weight_on_input else s_w[p0:p1].contiguous()

        # 1. Batched Gate: HadIn -> BatchReconstruct -> per-expert cuBLAS GEMM
        x_h_chunk = torch.empty((n_p, k_pad), dtype=work_dtype, device=x.device)
        err = lib.exl3_moe_had_in_c(
            x_chunk.data_ptr(), x_h_chunk.data_ptr(), g_suh_ptrs.data_ptr(), ids_chunk.data_ptr(),
            n_p, 1, num_experts, in_dim, k_pad, 0, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_had_in_c (prefill gate) failed: {err}")
        err = lib.exl3_reconstruct_batch_c(
            g_trellis_ptrs.data_ptr(), g_k_half2.data_ptr(), g_cb.data_ptr(), e_chunk.data_ptr(),
            w_gu_buf.data_ptr(), n_e, gu_tk, gu_tn, uniform_cb_g, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_reconstruct_batch_c (gate) failed: {err}")
        g_h = torch.empty((n_p, inter_pad), dtype=work_dtype, device=x.device)
        for slot in range(n_e):
            lo = offsets[c0 + slot] - p0
            hi = offsets[c0 + slot + 1] - p0
            torch.mm(x_h_chunk[lo:hi], w_gu_buf[slot], out=g_h[lo:hi])

        # 2. Batched Up: HadIn (reusing x_h_chunk) -> BatchReconstruct (reusing w_gu_buf) -> cuBLAS GEMM
        err = lib.exl3_moe_had_in_c(
            x_chunk.data_ptr(), x_h_chunk.data_ptr(), u_suh_ptrs.data_ptr(), ids_chunk.data_ptr(),
            n_p, 1, num_experts, in_dim, k_pad, 0, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_had_in_c (prefill up) failed: {err}")
        err = lib.exl3_reconstruct_batch_c(
            u_trellis_ptrs.data_ptr(), u_k_half2.data_ptr(), u_cb.data_ptr(), e_chunk.data_ptr(),
            w_gu_buf.data_ptr(), n_e, gu_tk, gu_tn, uniform_cb_u, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_reconstruct_batch_c (up) failed: {err}")
        u_h = torch.empty((n_p, inter_pad), dtype=work_dtype, device=x.device)
        for slot in range(n_e):
            lo = offsets[c0 + slot] - p0
            hi = offsets[c0 + slot + 1] - p0
            torch.mm(x_h_chunk[lo:hi], w_gu_buf[slot], out=u_h[lo:hi])

        # 3. SINGLE fused mid-stage kernel for the entire chunk!
        mid_h = torch.empty((n_p, d_k_pad), dtype=work_dtype, device=x.device)
        err = lib.exl3_moe_mid_act_had_c(
            g_h.data_ptr(), u_h.data_ptr(), mid_h.data_ptr(),
            g_svh_ptrs.data_ptr(), u_svh_ptrs.data_ptr(), d_suh_ptrs.data_ptr(),
            ids_chunk.data_ptr(), n_p, num_experts, inter_pad, inter_dim, act_kind, 0, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_mid_act_had_c (prefill) failed: {err}")

        # 4. Batched Down: BatchReconstruct -> cuBLAS GEMM -> fused weighted HadOut -> index_add_
        err = lib.exl3_reconstruct_batch_c(
            d_trellis_ptrs.data_ptr(), d_k_half2.data_ptr(), d_cb.data_ptr(), e_chunk.data_ptr(),
            w_d_buf.data_ptr(), n_e, d_tk, d_tn, uniform_cb_d, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_reconstruct_batch_c (down) failed: {err}")
        d_h = torch.empty((n_p, d_n_pad), dtype=work_dtype, device=x.device)
        for slot in range(n_e):
            lo = offsets[c0 + slot] - p0
            hi = offsets[c0 + slot + 1] - p0
            torch.mm(mid_h[lo:hi], w_d_buf[slot], out=d_h[lo:hi])

        d_out = torch.empty((n_p, hidden_dim), dtype=work_dtype, device=x.device)
        err = lib.exl3_moe_had_out_c(
            d_h.data_ptr(), d_out.data_ptr(),
            d_svh_ptrs.data_ptr(), w_chunk.data_ptr() if w_chunk is not None else 0,
            ids_chunk.data_ptr(), n_p, num_experts, d_n_pad, hidden_dim, 0, is_bf16, stream,
        )
        if err != 0:
            raise RuntimeError(f"exl3_moe_had_out_c (prefill down) failed: {err}")
        out.index_add_(0, tok_chunk, d_out)

    return out if out.dtype == x.dtype else out.to(x.dtype)


_OP_EXL3_LINEAR = None
_OP_EXL3_LINEAR_MULTI = None
_OP_EXL3_MOE_PROJ = None
try:
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="_kaillm_exl3_linear",
        op_func=_exl3_linear_eager,
        fake_impl=_exl3_linear_fake,
    )
    direct_register_custom_op(
        op_name="_kaillm_exl3_linear_multi",
        op_func=_exl3_linear_multi_eager,
        fake_impl=_exl3_linear_multi_fake,
    )
    direct_register_custom_op(
        op_name="_kaillm_exl3_moe_proj",
        op_func=_exl3_moe_proj_eager,
        fake_impl=_exl3_moe_proj_fake,
    )
    _OP_EXL3_LINEAR = torch.ops.vllm._kaillm_exl3_linear
    _OP_EXL3_LINEAR_MULTI = torch.ops.vllm._kaillm_exl3_linear_multi
    _OP_EXL3_MOE_PROJ = torch.ops.vllm._kaillm_exl3_moe_proj
except Exception:
    _OP_EXL3_LINEAR = None
    _OP_EXL3_LINEAR_MULTI = None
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


def exl3_linear_multi(
    x: torch.Tensor,
    trellises: list[torch.Tensor],
    suhs: list[torch.Tensor],
    svhs: list[torch.Tensor],
    k_half2s: list[int],
    codebooks: list[int],
    out_dims: list[int],
    *,
    shared_suh: bool = False,
    gemv_max_m: int = 16,
    reconstruct_slice_n: int = 8192,
) -> torch.Tensor:
    """Compute fused multi-projection EXL3 linear (QKV / gate_up) with zero `torch.cat` copy."""
    if _OP_EXL3_LINEAR_MULTI is not None and x.is_cuda and trellises and trellises[0].is_cuda:
        return _OP_EXL3_LINEAR_MULTI(
            x, trellises, suhs, svhs, k_half2s, codebooks, out_dims,
            bool(shared_suh), int(gemv_max_m), int(reconstruct_slice_n),
        )
    return _exl3_linear_multi_eager(
        x, trellises, suhs, svhs, k_half2s, codebooks, out_dims,
        bool(shared_suh), int(gemv_max_m), int(reconstruct_slice_n),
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
    share_input: bool = True,
) -> torch.Tensor:
    """Compute routed EXL3 MoE projection (torch.compile & CUDA-graph safe)."""
    if _OP_EXL3_MOE_PROJ is not None and x.is_cuda:
        return _OP_EXL3_MOE_PROJ(
            x, trellis_ptrs, suh_ptrs, svh_ptrs, k_half2_arr, cb_arr, topk_ids,
            int(tk_count), int(tn_count), int(out_dim), bool(share_input),
        )
    return _exl3_moe_proj_eager(
        x, trellis_ptrs, suh_ptrs, svh_ptrs, k_half2_arr, cb_arr, topk_ids,
        int(tk_count), int(tn_count), int(out_dim), bool(share_input),
    )
