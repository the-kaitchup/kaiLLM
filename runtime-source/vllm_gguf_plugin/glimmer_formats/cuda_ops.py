# SPDX-License-Identifier: Apache-2.0
"""Lazy CUDA shared-library builder & runtime ops for Muse-Glimmer multi-format dense serving."""

from __future__ import annotations

import ctypes
from pathlib import Path
import threading

import torch
import torch.nn.functional as F

_LIB: ctypes.CDLL | None = None
_LIB_LOCK = threading.Lock()

_KERNEL_SRC = Path(__file__).resolve().parents[1] / "native" / "kernels" / "glimmer_formats_cuda.cu"
_CONTRACT = "kaillm-glimmer-formats-v1"
_STEM = "kaillm_glimmer_formats_cuda"

FITQ_CODE_TO_ID: dict[str, int] = {
    "t2": 0,
    "t2p5": 1,
    "t3": 2,
    "t3p5": 3,
    "t4": 4,
    "t5": 5,
    "t6": 6,
}


def _bind_lib(path: str) -> ctypes.CDLL:
    from ..native.platform_compat import load_shared_library

    lib = load_shared_library(path)
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    lib.meta_int4_dequant_bf16_c.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]
    lib.meta_int4_dequant_bf16_c.restype = ci

    lib.fitq10_dequant_bf16_c.argtypes = [vp, vp, vp, ci, ci, ci, cf, vp]
    lib.fitq10_dequant_bf16_c.restype = ci

    lib.basalt_stq_dequant_bf16_c.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.basalt_stq_dequant_bf16_c.restype = ci

    lib.honey_e8_dequant_bf16_c.argtypes = [vp, vp, vp, vp, vp, ci, ci, vp]
    lib.honey_e8_dequant_bf16_c.restype = ci

    lib.fwht_sign_bf16_c.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.fwht_sign_bf16_c.restype = ci
    return lib


def get_glimmer_formats_lib(architecture: str | None = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        from ..quantization.yaqa_cuda import build_cuda_library

        arch = architecture
        if arch is None:
            cap = torch.cuda.get_device_capability()
            arch = f"{cap[0]}.{cap[1]}"
        ident = build_cuda_library(_KERNEL_SRC, _CONTRACT, _STEM, architecture=arch)
        _LIB = _bind_lib(ident["library"])
        return _LIB


def _stream(dev: torch.device) -> int:
    return int(torch.cuda.current_stream(dev).cuda_stream)


def fwht_sign_bf16(
    x: torch.Tensor,
    *,
    block_size: int,
    apply_before: bool,
    sign_bits: torch.Tensor | None = None,
    vec_f16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply blockwise orthonormal Walsh-Hadamard transform with optional bitfield sign or fp16 vector."""
    if block_size <= 1:
        if sign_bits is None and vec_f16 is None:
            return x
        y = x
        if vec_f16 is not None:
            y = y * vec_f16.to(y.dtype)
        return y
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    rows = x.numel() // dim if dim > 0 else 0
    if rows == 0:
        return x
    x2 = x.reshape(rows, dim).to(torch.bfloat16).contiguous()
    y2 = torch.empty_like(x2)
    lib = get_glimmer_formats_lib()
    err = lib.fwht_sign_bf16_c(
        x2.data_ptr(),
        y2.data_ptr(),
        sign_bits.data_ptr() if sign_bits is not None else 0,
        vec_f16.data_ptr() if vec_f16 is not None else 0,
        rows,
        dim,
        int(block_size),
        1 if apply_before else 0,
        _stream(x2.device),
    )
    if err != 0:
        raise RuntimeError(f"fwht_sign_bf16_c failed with CUDA error {err}")
    return y2.to(x.dtype).reshape(orig_shape)


def meta_int4_dequant_bf16(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor, *, group_size: int = 256
) -> torch.Tensor:
    N = int(packed.shape[0])
    K = int(packed.shape[1]) * 2
    out = torch.empty((N, K), dtype=torch.bfloat16, device=packed.device)
    lib = get_glimmer_formats_lib()
    err = lib.meta_int4_dequant_bf16_c(
        packed.data_ptr(), scale.data_ptr(), offset.data_ptr(), out.data_ptr(),
        N, K, int(group_size), _stream(packed.device),
    )
    if err != 0:
        raise RuntimeError(f"meta_int4_dequant_bf16_c failed with CUDA error {err}")
    return out


def fitq10_dequant_bf16(
    streams: torch.Tensor, s_row: torch.Tensor, *, N: int, K: int, code_id: int, unit_val: float
) -> torch.Tensor:
    out = torch.empty((N, K), dtype=torch.bfloat16, device=streams.device)
    lib = get_glimmer_formats_lib()
    err = lib.fitq10_dequant_bf16_c(
        streams.data_ptr(), s_row.data_ptr(), out.data_ptr(),
        int(N), int(K), int(code_id), float(unit_val), _stream(streams.device),
    )
    if err != 0:
        raise RuntimeError(f"fitq10_dequant_bf16_c failed with CUDA error {err}")
    return out


def basalt_stq_dequant_bf16(
    trellis_u32: torch.Tensor, *, rows: int, K: int, rate_n: int
) -> torch.Tensor:
    out = torch.empty((rows, K), dtype=torch.bfloat16, device=trellis_u32.device)
    lib = get_glimmer_formats_lib()
    err = lib.basalt_stq_dequant_bf16_c(
        trellis_u32.data_ptr(), out.data_ptr(), int(rows), int(K), int(rate_n), _stream(trellis_u32.device),
    )
    if err != 0:
        raise RuntimeError(f"basalt_stq_dequant_bf16_c failed with CUDA error {err}")
    return out


def honey_e8_dequant_bf16(
    q: torch.Tensor, g: torch.Tensor, row_s: torch.Tensor, centroids: torch.Tensor
) -> torch.Tensor:
    rows, cols = int(q.shape[0]), int(q.shape[1])
    out = torch.empty((rows, cols), dtype=torch.bfloat16, device=q.device)
    lib = get_glimmer_formats_lib()
    err = lib.honey_e8_dequant_bf16_c(
        q.data_ptr(), g.data_ptr(), row_s.data_ptr(), centroids.data_ptr(),
        out.data_ptr(), rows, cols, _stream(q.device),
    )
    if err != 0:
        raise RuntimeError(f"honey_e8_dequant_bf16_c failed with CUDA error {err}")
    return out
