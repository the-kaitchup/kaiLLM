# SPDX-License-Identifier: Apache-2.0
"""Inkling decode-fused kernels for AMD RDNA 3 GPUs (native/kernels/inkling_decode_fused_rdna.cu):
attn_rms_2304 fused with ggml q8_1 quantization so the attention projections read q8_1 directly without
separate quantize_q8_1 launches."""

from __future__ import annotations

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from . import blackwell

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_decode_fused_rdna.cu"
BUILD_CONTRACT = "sm86-inkling-decode-fused-rdna-v1"

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_Q8_1_2304_COLS = 720  # (2304 + 511) // 512 * 512 // 32 * 9


def enabled(device) -> bool:
    """An AMD RDNA GPU on ROCm, unless KAILLM_INKLING_FUSED_Q8_1=0."""
    return blackwell.is_rocm_rdna(device) and os.getenv("KAILLM_INKLING_FUSED_Q8_1", "1") != "0"


def mix_enabled(device) -> bool:
    """Single-launch RDNA depth mix (2304), unless KAILLM_INKLING_MIX_RDNA=0."""
    return blackwell.is_rocm_rdna(device) and os.getenv("KAILLM_INKLING_MIX_RDNA", "1") != "0"


def pre_attn_split_enabled(device) -> bool:
    """decode_pre_attn_fused with a KV head's K and V in two workgroups (RDNA), unless
    KAILLM_INKLING_PRE_ATTN_SPLIT_RDNA=0."""
    return blackwell.is_rocm_rdna(device) and os.getenv("KAILLM_INKLING_PRE_ATTN_SPLIT_RDNA", "1") != "0"


@lru_cache(maxsize=4)
def _build(architecture=None):
    from ..quantization.yaqa_cuda import build_cuda_library

    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_decode_fused_rdna", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    from ..native.cuda_architecture import bind_library_architecture, device_architecture

    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None or not torch.version.hip:
        raise RuntimeError("inkling_decode_fused_rdna kernels require an AMD GPU on ROCm")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        for fn_name in ("inkling_attn_rms_2304_q8_1_rdna", "inkling_attn_rms_2304_q8_1_rdna_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                i, p, p, p, i, i, i, p, p, p, p, p, p, p, p, p, f, i, p,
            ]
            fn.restype = i
        ll = ctypes.c_longlong
        for fn_name in ("inkling_decode_pre_attn_split_rdna", "inkling_decode_pre_attn_split_rdna_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i, p, i, p, i, p, i, p, i, p, i,   # q, kp, vp, rel, dk, dv (pointer, row stride)
                p, p, p, p, p,                        # k_conv, v_conv, q_clip, rel_clip, tau
                p, i, ll, ll, ll,                     # st, st_is_16, its strides
                p, i, i,                              # sidx, its stride, sidx_is_i64
                p, ll, ll, ll,                        # cache, its strides
                p,                                    # slot_map
                p, p,                                 # q_out, rel_out
                f, f, f,                              # qk_clip, rel_clip_thr, eps
                i, i, i, p,                           # has_dyn, is_full, T, stream
            ]
            fn.restype = i
        for fn_name in ("inkling_verify_pre_attn_split_rdna", "inkling_verify_pre_attn_split_rdna_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i, p, i, p, i, p, i, p, i, p, i,   # q, kp, vp, rel, dk, dv (pointer, row stride)
                p, p, p, p, p,                        # k_conv, v_conv, q_clip, rel_clip, tau
                p, i, ll, ll, ll, i,                  # st, st_is_16, its strides, width
                p, i, i,                              # slots, their stride, slots_is_i64
                p, p, p, p,                           # offsets, seq, accepted, verify
                p, ll, ll, ll,                        # cache, its strides
                p,                                    # slot_map
                p, p,                                 # q_out, rel_out
                f, f, f,                              # qk_clip, rel_clip_thr, eps
                i, i, i, i, p,                        # has_dyn, is_full, T, num_reqs, stream
            ]
            fn.restype = i
        lib.inkling_mix_rdna_2304.argtypes = [p, p, i, p, i, p, i, p]
        lib.inkling_mix_rdna_2304.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _check(code: int, what: str):
    if code:
        raise RuntimeError(f"inkling_decode_fused_rdna {what} failed with HIP error {code}")


def attn_rms_1_q8_1(
    x: torch.Tensor, w: torch.Tensor, eps: float, out_dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, torch.Tensor]:
    T = x.shape[0]
    dev = x.device
    x0 = x if (x.dtype == torch.float32 and x.stride(-1) == 1) else x.float().contiguous()
    w0 = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
    is_f16 = out_dtype == torch.float16
    o0 = torch.empty((T, 2304), dtype=torch.float16 if is_f16 else torch.bfloat16, device=dev)
    q0 = torch.empty((T, _Q8_1_2304_COLS), dtype=torch.int32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_attn_rms_2304_q8_1_rdna_f16 if is_f16 else lib.inkling_attn_rms_2304_q8_1_rdna
    _check(fn(
        1, x0.data_ptr(), None, None, int(x0.stride(0)), 0, 0,
        w0.data_ptr(), None, None, o0.data_ptr(), None, None,
        q0.data_ptr(), None, None, float(eps), T, stream,
    ), "attn_rms_1_q8_1")
    return o0, q0


def attn_rms_3_q8_1(
    xs: list[torch.Tensor], ws: tuple[torch.Tensor, torch.Tensor, torch.Tensor], eps: float,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    T = xs[0].shape[0]
    dev = xs[0].device
    x0 = xs[0] if (xs[0].dtype == torch.float32 and xs[0].stride(-1) == 1) else xs[0].float().contiguous()
    x1 = xs[1] if (xs[1].dtype == torch.float32 and xs[1].stride(-1) == 1) else xs[1].float().contiguous()
    x2 = xs[2] if (xs[2].dtype == torch.float32 and xs[2].stride(-1) == 1) else xs[2].float().contiguous()
    w0 = ws[0] if (ws[0].dtype == torch.float32 and ws[0].is_contiguous()) else ws[0].float().contiguous()
    w1 = ws[1] if (ws[1].dtype == torch.float32 and ws[1].is_contiguous()) else ws[1].float().contiguous()
    w2 = ws[2] if (ws[2].dtype == torch.float32 and ws[2].is_contiguous()) else ws[2].float().contiguous()
    is_f16 = out_dtype == torch.float16
    odt = torch.float16 if is_f16 else torch.bfloat16
    o0 = torch.empty((T, 2304), dtype=odt, device=dev)
    o1 = torch.empty((T, 2304), dtype=odt, device=dev)
    o2 = torch.empty((T, 2304), dtype=odt, device=dev)
    q0 = torch.empty((T, _Q8_1_2304_COLS), dtype=torch.int32, device=dev)
    q1 = torch.empty((T, _Q8_1_2304_COLS), dtype=torch.int32, device=dev)
    q2 = torch.empty((T, _Q8_1_2304_COLS), dtype=torch.int32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_attn_rms_2304_q8_1_rdna_f16 if is_f16 else lib.inkling_attn_rms_2304_q8_1_rdna
    _check(fn(
        3, x0.data_ptr(), x1.data_ptr(), x2.data_ptr(), int(x0.stride(0)), int(x1.stride(0)), int(x2.stride(0)),
        w0.data_ptr(), w1.data_ptr(), w2.data_ptr(), o0.data_ptr(), o1.data_ptr(), o2.data_ptr(),
        q0.data_ptr(), q1.data_ptr(), q2.data_ptr(), float(eps), T, stream,
    ), "attn_rms_3_q8_1")
    return [o0, o1, o2], [q0, q1, q2]


def mix_rdna(blocks: list[torch.Tensor], cur: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Single-launch depth mix for D=2304, 1<=S<=8, 1<=nq<=4, any T>=1 on RDNA."""
    states = [b if (b.dtype == torch.float32 and b.stride(-1) == 1) else b.float().contiguous() for b in blocks]
    c = cur if (cur.dtype == torch.float32 and cur.stride(-1) == 1) else cur.float().contiguous()
    states.append(c)
    S = len(states)
    T = c.shape[0]
    q = query if (query.dtype == torch.float32 and query.is_contiguous()) else query.float().contiguous()
    nq = q.shape[0]
    dev = c.device
    out = torch.empty((T, nq, 2304), dtype=torch.float32, device=dev)
    if T == 0:
        return out
    ptrs = (ctypes.c_void_p * S)(*(s.data_ptr() for s in states))
    strides = (ctypes.c_int * S)(*(int(s.stride(0)) for s in states))
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_mix_rdna_2304(
        ptrs, strides, S, q.data_ptr(), nq, out.data_ptr(), T, stream,
    ), "mix_rdna_2304")
    return out
