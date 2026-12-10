# SPDX-License-Identifier: Apache-2.0

import os

import torch

from .triton.dequantize.interface import ggml_dequantize_triton
from .triton.fused_moe.interface import ggml_moe_a8_triton
from .triton.fused_moe.utils import get_triton_moe_block_m
from .triton.gemm.interface import ggml_mul_mat_a8_triton
from .triton.gemm.utils import (
    GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ1_S,
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ2_XS,
    GGML_TYPE_IQ2_XXS,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
)

try:
    from torch.library import register_fake
except ImportError:
    from torch.library import impl_abstract as register_fake

# Backend selection: use CUDA kernels by default, unless explicitly disabled.
_USE_CUDA = os.environ.get("VLLM_GGUF_USE_CUDA", "1") == "1"

# Try importing CUDA extension
try:
    from . import _C_gguf  # noqa: F401

    _CUDA_AVAILABLE = True
except ImportError:
    _C_gguf = None
    _CUDA_AVAILABLE = False


# Effective CUDA usage: only when enabled AND available.
_CUDA_ENABLED = _USE_CUDA and _CUDA_AVAILABLE

_CUDA_GEMV_QUANT_TYPES = frozenset(
    {
        GGML_TYPE_Q4_0,
        GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0,
        GGML_TYPE_Q5_1,
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q3_K,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ4_NL,
        GGML_TYPE_IQ3_S,
        GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ1_M,
    }
)
_CUDA_GEMM_QUANT_TYPES = frozenset(
    {
        GGML_TYPE_Q4_0,
        GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0,
        GGML_TYPE_Q5_1,
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q3_K,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
    }
)


def _cuda_kernel_available(op_name: str, quant_type: int | None = None) -> bool:
    if not _CUDA_ENABLED:
        return False
    namespace = getattr(torch.ops, "_C_gguf", None)
    if namespace is None or not hasattr(namespace, op_name):
        return False
    if quant_type is None:
        return True
    return int(quant_type) in _CUDA_GEMV_QUANT_TYPES


def _cuda_gemm_kernel_available(op_name: str, quant_type: int) -> bool:
    return _cuda_kernel_available(op_name) and int(quant_type) in _CUDA_GEMM_QUANT_TYPES


# --- Fake implementations for CUDA custom ops (needed for torch.compile) ---

if (
    _CUDA_AVAILABLE
    and hasattr(torch.ops, "_C_gguf")
    and hasattr(torch.ops._C_gguf, "ggml_dequantize")
):

    @register_fake("_C_gguf::ggml_dequantize")
    def _ggml_dequantize_fake(
        W: torch.Tensor,
        quant_type: int,
        m: torch.SymInt,
        n: torch.SymInt,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return torch.empty((m, n), dtype=dtype or torch.float16, device=W.device)

    @register_fake("_C_gguf::ggml_mul_mat_vec_a8")
    def _ggml_mul_mat_vec_a8_fake(
        W: torch.Tensor,
        X: torch.Tensor,
        quant_type: int,
        row: torch.SymInt,
    ) -> torch.Tensor:
        return torch.empty((X.shape[0], row), dtype=X.dtype, device=W.device)

    if hasattr(torch.ops._C_gguf, "ggml_mul_mat_vec_a8_pre"):

        @register_fake("_C_gguf::ggml_quantize_q8_1")
        def _ggml_quantize_q8_1_fake(X: torch.Tensor) -> torch.Tensor:
            return torch.empty((X.shape[0], (X.shape[1] + 511) // 512 * 512 // 32 * 9), dtype=torch.int32, device=X.device)

        @register_fake("_C_gguf::ggml_mul_mat_vec_a8_pre")
        def _ggml_mul_mat_vec_a8_pre_fake(
            W: torch.Tensor,
            X: torch.Tensor,
            quant_X: torch.Tensor,
            quant_type: int,
            row: torch.SymInt,
        ) -> torch.Tensor:
            return torch.empty((X.shape[0], row), dtype=X.dtype, device=W.device)

    @register_fake("_C_gguf::ggml_mul_mat_a8")
    def _ggml_mul_mat_a8_fake(
        W: torch.Tensor,
        X: torch.Tensor,
        quant_type: int,
        row: torch.SymInt,
    ) -> torch.Tensor:
        return torch.empty((X.size(0), row), dtype=X.dtype, device=W.device)

    @register_fake("_C_gguf::ggml_moe_a8")
    def _ggml_moe_a8_fake(
        X: torch.Tensor,
        W: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        quant_type: int,
        row: torch.SymInt,
        top_k: torch.SymInt,
        tokens: torch.SymInt,
    ) -> torch.Tensor:
        return torch.empty((X.size(0) * top_k, row), dtype=X.dtype, device=W.device)


if (
    _CUDA_AVAILABLE
    and hasattr(torch.ops, "_C_gguf")
    and hasattr(torch.ops._C_gguf, "ggml_moe_a8_vec")
):

    @register_fake("_C_gguf::ggml_moe_a8_vec")
    def _ggml_moe_a8_vec_fake(
        X: torch.Tensor,
        W: torch.Tensor,
        topk_ids: torch.Tensor,
        top_k: int,
        quant_type: int,
        row: torch.SymInt,
        tokens: torch.SymInt,
    ) -> torch.Tensor:
        return torch.empty((X.size(0) * top_k, row), dtype=X.dtype, device=W.device)


# --- Public API ---


def ggml_dequantize(
    W: torch.Tensor, quant_type: int, m: int, n: int, dtype: torch.dtype | None
) -> torch.Tensor:
    from .inkling.ggml_types import NEW_TYPES, dequantize as dequantize_new_type
    if quant_type in NEW_TYPES:      # MXFP4 / NVFP4 / Q1_0 / Q2_0 / F8_E4M3 (llama.cpp master): torch, exact
        # flat block order (callers pass (rows, cols) or, for embeddings, (cols, rows) of a contiguous buffer)
        return dequantize_new_type(W.reshape(-1), quant_type).reshape(m, n).to(dtype or torch.float16)
    if _cuda_kernel_available("ggml_dequantize", quant_type):
        return torch.ops._C_gguf.ggml_dequantize(W, quant_type, m, n, dtype)
    return ggml_dequantize_triton(W, quant_type, m, n, dtype)


def ggml_iq_codes(W: torch.Tensor, quant_type: int, m: int, n: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Exact int8 codes [m, n] and float32 sub-block scales [m, n / group] of IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S
    rows (csrc/gguf/dequantize_codes.cuh; group 32 for IQ1_S / IQ2_XXS, 16 for the others): code * scale ==
    ggml_dequantize's float value.  None when the build lacks the op or the type has no codes."""
    namespace = getattr(torch.ops, "_C_gguf", None)
    group = {16: 32, 19: 32, 17: 16, 22: 16, 29: 16}.get(int(quant_type))
    if namespace is None or not hasattr(namespace, "ggml_iq_codes") or group is None:
        return None
    buf = namespace.ggml_iq_codes(W, quant_type, m, n)
    codes = buf[:m * n].view(torch.int8).view(m, n)
    scales = buf[m * n:].view(torch.float32).view(m, n // group)
    return codes, scales


def ggml_quantize_q8_1(X: torch.Tensor) -> torch.Tensor | None:
    """X in the q8_1 layout of the matvec kernels, for ggml_mul_mat_vec_a8(..., quant_X): several projections of one
    input then share one quantization.  None when the build lacks the op."""
    if X.dim() != 2 or not _cuda_kernel_available("ggml_mul_mat_vec_a8_pre"):
        return None
    return torch.ops._C_gguf.ggml_quantize_q8_1(X)


def ggml_mul_mat_vec_a8(
    W: torch.Tensor,
    X: torch.Tensor,
    quant_type: int,
    row: int,
    quant_X: torch.Tensor | None = None,
) -> torch.Tensor:
    if _cuda_kernel_available("ggml_mul_mat_vec_a8", quant_type):
        if quant_X is not None:
            return torch.ops._C_gguf.ggml_mul_mat_vec_a8_pre(W, X, quant_X, quant_type, row)
        return torch.ops._C_gguf.ggml_mul_mat_vec_a8(W, X, quant_type, row)
    return ggml_mul_mat_a8_triton(W, X, quant_type, row)


def ggml_mul_mat_a8(
    W: torch.Tensor,
    X: torch.Tensor,
    quant_type: int,
    row: int,
) -> torch.Tensor:
    if _cuda_gemm_kernel_available("ggml_mul_mat_a8", quant_type):
        return torch.ops._C_gguf.ggml_mul_mat_a8(W, X, quant_type, row)
    return ggml_mul_mat_a8_triton(W, X, quant_type, row)


def ggml_moe_a8(
    X: torch.Tensor,
    W: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    quant_type: int,
    row: int,
    top_k: int,
    tokens: int,
) -> torch.Tensor:
    if _cuda_gemm_kernel_available("ggml_moe_a8", quant_type):
        return torch.ops._C_gguf.ggml_moe_a8(
            X,
            W,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            quant_type,
            row,
            top_k,
            tokens,
        )
    return ggml_moe_a8_triton(
        X,
        W,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        quant_type,
        row,
        top_k,
        tokens,
    )


def ggml_moe_a8_vec(
    X: torch.Tensor,
    W: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    quant_type: int,
    row: int,
    tokens: int,
) -> torch.Tensor:
    if _cuda_kernel_available("ggml_moe_a8_vec", quant_type):
        return torch.ops._C_gguf.ggml_moe_a8_vec(
            X, W, topk_ids, top_k, quant_type, row, tokens
        )
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    E = W.shape[0]
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, get_triton_moe_block_m(quant_type), E
    )
    return ggml_moe_a8_triton(
        X,
        W,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        quant_type,
        row,
        top_k,
        tokens,
    )


def ggml_moe_get_block_size(quant_type: int) -> int:
    if _cuda_gemm_kernel_available("ggml_moe_get_block_size", quant_type):
        return torch.ops._C_gguf.ggml_moe_get_block_size(quant_type)
    return get_triton_moe_block_m(quant_type)


def moe_sum(input: torch.Tensor, output: torch.Tensor) -> None:
    torch.ops._moe_C.moe_sum(input, output)
