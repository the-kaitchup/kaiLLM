# SPDX-License-Identifier: Apache-2.0
"""Ampere (sm_80/sm_86/sm_89) native INT4 Tensor-Core (mma.m16n8k64.s4.s4) grouped MoE kernels.

Supports BOTH Chimachima ITQ (`KAILLM_ITQ_PREFILL_MODE=int4_row`) AND GSQ-RCO GGUF
(`KAILLM_ACT_QUANT_MOE=int4_row`) on RTX 3090 (`sm_86`) with 2x INT8 / 4x BF16 TOPS
and ZERO persistent shadow weight tensors (ephemeral gs=64 s4 chunk packing only).
"""

from __future__ import annotations

import ctypes
import json
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..native.platform_compat import load_shared_library
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/kai_moe_i4.cu"
BUILD_CONTRACT = "sm86-kai-moe-i4-gs64-v2-fwht256"

_LIBRARIES: dict[str, ctypes.CDLL] = {}


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "kai_moe_i4", architecture=architecture)


def supports_int4_mma(device: torch.device) -> bool:
    """Return True on Ampere/Ada GPUs (sm_80..sm_89) that execute native mma.m16n8k64.s4.s4."""
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability(device)
    return (8, 0) <= cap < (9, 0)


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("kai_moe_i4 kernels require a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = load_shared_library(identity["library"])
        p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.kai_quant_i4_gs64.argtypes = [p, i, p, p, i, i, i, p]
        lib.kai_quant_i4_gs64.restype = i
        lib.kai_swiglu_quant_i4_gs64_f32.argtypes = [p, p, p, i, i, i, p]
        lib.kai_swiglu_quant_i4_gs64_f32.restype = i
        lib.kai_moe_gemm_i4_gs64.argtypes = [
            p, p, p, p, p, p, p, p, p, p, p,
            i, i, i, i, i, i, i, i, i, i, i, i, f, p,
        ]
        lib.kai_moe_gemm_i4_gs64.restype = i
        lib.kai_moe_gemm_i4_gs64_fwht256_combine.argtypes = [
            p, p, p, p, p, p, p, p, p, p, p,
            i, i, i, i, i, i, i, i, p,
        ]
        lib.kai_moe_gemm_i4_gs64_fwht256_combine.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def quantize_i4_gs64(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `(..., K)` tensor (fp32/bf16/fp16/int8) into symmetric gs=64 signed INT4 ([-7, 7]).

    Returns `(q_u32[..., K // 8], sc_f32[..., K // 64])` where each `int32` (bit-packed uint32)
    stores 8 consecutive two's-complement 4-bit nibbles (elem 0 in bits [3:0]).
    """
    lead_shape = x.shape[:-1]
    K = int(x.shape[-1])
    if K % 64 != 0:
        raise ValueError(f"INT4 gs=64 requires K % 64 == 0, got K={K}")
    rows = x.numel() // K
    x2d = x.reshape(rows, K).contiguous()
    if x2d.is_cuda:
        if x2d.dtype == torch.float32:
            dt_code = 0
        elif x2d.dtype == torch.bfloat16:
            dt_code = 1
        elif x2d.dtype == torch.float16:
            dt_code = 2
        elif x2d.dtype == torch.int8:
            dt_code = 3
        else:
            x2d = x2d.float().contiguous()
            dt_code = 0
        q = torch.empty((rows, K // 8), dtype=torch.int32, device=x2d.device)
        sc = torch.empty((rows, K // 64), dtype=torch.float32, device=x2d.device)
        if rows > 0:
            stream = torch.cuda.current_stream(x2d.device).cuda_stream
            rc = library(x2d.device).kai_quant_i4_gs64(
                x2d.data_ptr(), dt_code, q.data_ptr(), sc.data_ptr(),
                rows, K, x2d.stride(0), stream,
            )
            if rc != 0:
                raise RuntimeError(f"kai_quant_i4_gs64 failed: cuda error {rc}")
        return q.view(*lead_shape, K // 8), sc.view(*lead_shape, K // 64)

    # Exact CPU reference path for unit tests.
    xf = x2d.float().view(rows, K // 64, 64)
    amax = xf.abs().amax(dim=-1)
    sc = amax * (1.0 / 7.0)
    inv_sc = torch.where(amax > 0.0, 7.0 / amax.clamp_min(1.0e-38), torch.zeros_like(amax))
    q_i32 = torch.round(xf * inv_sc.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int32)
    q_nib = (q_i32 & 0xF).view(rows, K // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=x2d.device)
    packed = torch.zeros((rows, K // 8), dtype=torch.int32, device=x2d.device)
    for j in range(8):
        packed = packed | (q_nib[:, :, j] << int(shifts[j].item()))
    return (
        packed.reshape(*lead_shape, K // 8).contiguous(),
        sc.reshape(*lead_shape, K // 64).contiguous(),
    )


def dequantize_i4_gs64(q_i32: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """Exact FP32 dequantizer for packed gs=64 signed INT4 (for CPU testing)."""
    lead_shape = q_i32.shape[:-1]
    k_words = int(q_i32.shape[-1])
    K = k_words * 8
    parts = []
    for j in range(8):
        nib = (q_i32 >> (4 * j)) & 0xF
        # Sign-extend 4-bit two's complement to signed int32
        signed = torch.where(nib >= 8, nib - 16, nib)
        parts.append(signed)
    vals = torch.stack(parts, dim=-1).reshape(*lead_shape, K // 64, 64).float()
    return (vals * sc.unsqueeze(-1)).reshape(*lead_shape, K)


def swiglu_and_quant_i4_gs64_f32(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SwiGLU + gs=64 INT4 quantize: `h[R, 2*I]` FP32 -> `(q[R, I//8], sc[R, I//64])`."""
    R, two_i = h.shape
    inter = two_i // 2
    if inter % 64 != 0:
        raise ValueError(f"INT4 gs=64 SwiGLU requires inter % 64 == 0, got {inter}")
    h_c = h if (h.dtype == torch.float32 and h.is_contiguous()) else h.float().contiguous()
    if h_c.is_cuda:
        q = torch.empty((R, inter // 8), dtype=torch.int32, device=h_c.device)
        sc = torch.empty((R, inter // 64), dtype=torch.float32, device=h_c.device)
        if R > 0:
            stream = torch.cuda.current_stream(h_c.device).cuda_stream
            rc = library(h_c.device).kai_swiglu_quant_i4_gs64_f32(
                h_c.data_ptr(), q.data_ptr(), sc.data_ptr(), R, inter, h_c.stride(0), stream,
            )
            if rc != 0:
                raise RuntimeError(f"kai_swiglu_quant_i4_gs64_f32 failed: cuda error {rc}")
        return q, sc
    v = torch.nn.functional.silu(h_c[:, :inter]) * h_c[:, inter:]
    return quantize_i4_gs64(v)


def moe_dense_i4_gs64_itq(
    x_q: torch.Tensor,
    x_sc: torch.Tensor,
    w_q: torch.Tensor,
    w_sc: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    *,
    block_m: int = 64,
    out: torch.Tensor | None = None,
    e_start: int = 0,
) -> torch.Tensor:
    """Ampere INT4 Tensor-Core grouped MoE GEMM for Chimachima ITQ (`moe_align_block_size` layout)."""
    from .itq_moe_prefill import _prep_sorted

    dev = x_q.device
    K = int(x_q.shape[1]) * 8
    e_count = int(w_q.shape[0])
    if out is None:
        out = torch.empty((R, rows), dtype=torch.float32, device=dev)
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = library(dev).kai_moe_gemm_i4_gs64(
        x_q.data_ptr(), x_sc.data_ptr(), w_q.data_ptr(), w_sc.data_ptr(),
        w_scale.data_ptr(), None, out.data_ptr(),
        sorted_token_ids.data_ptr(), expert_ids.data_ptr(), None, None,
        R, top_k, rows, K, num_m_blocks, block_m, 0, 0,
        e_start, e_count, 0, 0, 1.0, stream,
    )
    if rc != 0:
        raise RuntimeError(f"kai_moe_gemm_i4_gs64(itq) failed: cuda error {rc}")
    return out


def moe_dense_i4_gs64_fwht256_combine(
    x_q: torch.Tensor,
    x_sc: torch.Tensor,
    w_q: torch.Tensor,
    w_sc: torch.Tensor,
    w_scale: torch.Tensor,
    sv: torch.Tensor,
    pos: torch.Tensor | None,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    k_slots: int,
    R: int,
    out: torch.Tensor,
    *,
    block_m: int = 64,
    e_start: int = 0,
) -> torch.Tensor:
    """Zero-staging Ampere INT4 down-stage: GEMM + in-register FWHT256 + sv + pos + atomicAdd."""
    from .itq_moe_prefill import _prep_sorted

    dev = x_q.device
    K = int(x_q.shape[1]) * 8
    e_count = int(w_q.shape[0])
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    pos_ptr = None if pos is None else pos.data_ptr()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = library(dev).kai_moe_gemm_i4_gs64_fwht256_combine(
        x_q.data_ptr(), x_sc.data_ptr(), w_q.data_ptr(), w_sc.data_ptr(),
        w_scale.data_ptr(), sv.data_ptr(), pos_ptr, topk_weights.data_ptr(),
        out.data_ptr(), sorted_token_ids.data_ptr(), expert_ids.data_ptr(),
        R, k_slots, rows, K, num_m_blocks, block_m, e_start, e_count, stream,
    )
    if rc != 0:
        raise RuntimeError(f"kai_moe_gemm_i4_gs64_fwht256_combine failed: cuda error {rc}")
    return out


def grouped_moe_cuda_i4_gs64(
    x_q: torch.Tensor,
    x_sc: torch.Tensor,
    w_q: torch.Tensor,
    w_sc: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scalar_scale: float = 1.0,
    bm: int = 64,
    out: torch.Tensor,
    topk_weights: torch.Tensor | None = None,
    atomic_reduce: bool = False,
) -> torch.Tensor:
    """Ampere INT4 Tensor-Core grouped MoE GEMM for GSQ-RCO GGUF (`iq_cuda` tile layout)."""
    dev = x_q.device
    R = int(perm32.shape[0])
    e_count, N, k_words = int(w_q.shape[0]), int(w_q.shape[1]), int(w_q.shape[2])
    K = k_words * 8
    num_m_blocks = int(tile_expert.shape[0])
    eff_topk = top_k if (shared_x or atomic_reduce) else 1
    tw_ptr = topk_weights.data_ptr() if (atomic_reduce and topk_weights is not None) else None
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = library(dev).kai_moe_gemm_i4_gs64(
        x_q.data_ptr(), x_sc.data_ptr(), w_q.data_ptr(), w_sc.data_ptr(),
        None, tw_ptr, out.data_ptr(),
        perm32.data_ptr(), tile_expert.data_ptr(), tile_row0.data_ptr(), tile_row_end.data_ptr(),
        R, eff_topk, N, K, num_m_blocks, bm, 1, 1 if atomic_reduce else 0,
        0, e_count, 1 if x_is_sorted else 0, 1 if scatter_y else 0, float(scalar_scale), stream,
    )
    if rc != 0:
        raise RuntimeError(f"kai_moe_gemm_i4_gs64(gguf) failed: cuda error {rc}")
    return out
