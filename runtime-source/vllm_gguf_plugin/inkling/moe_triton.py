# SPDX-License-Identifier: Apache-2.0
"""High-throughput Blackwell Triton grouped MoE kernels (int8->bf16->fp32 & fp16->fp32)."""

from __future__ import annotations

import ctypes
from ..native.platform_compat import load_shared_library
from functools import lru_cache
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _load_cublas_gemm_ex():
    """Bind cublasGemmEx + cublasSetStream_v2 from the already-loaded libcublas (for FP16xFP16->FP32 GEMM)."""
    candidates = [None]
    try:
        import nvidia.cublas as _nc  # type: ignore
        for p in getattr(_nc, "__path__", ()):
            lib_dir = Path(p) / "lib"
            if lib_dir.is_dir():
                candidates.extend(str(c) for c in sorted(lib_dir.glob("libcublas.so*")))
    except Exception:
        pass
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.is_dir():
        candidates.extend(str(c) for c in sorted(torch_lib.glob("libcublas.so*")))
    candidates.extend(("libcublas.so.13", "libcublas.so.12", "libcublas.so"))
    c_vp, c_i = ctypes.c_void_p, ctypes.c_int
    for cand in candidates:
        try:
            lib = load_shared_library(cand)
            gemm_ex = lib.cublasGemmEx
            set_stream = lib.cublasSetStream_v2
        except Exception:
            continue
        gemm_ex.argtypes = [
            c_vp, c_i, c_i, c_i, c_i, c_i,
            c_vp,
            c_vp, c_i, c_i,
            c_vp, c_i, c_i,
            c_vp,
            c_vp, c_i, c_i,
            c_i, c_i,
        ]
        gemm_ex.restype = c_i
        set_stream.argtypes = [c_vp, c_vp]
        set_stream.restype = c_i
        return gemm_ex, set_stream
    return None


def cublas_fp16_mm_f32(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Compute exact out[M, N] (float32) = alpha * x[M, K] (fp16) @ w[N, K]^T (fp16) with FP32 accumulation.

    Uses cuBLAS GemmEx (CUDA_R_16F x CUDA_R_16F -> CUDA_R_32F, CUBLAS_COMPUTE_32F): automatically runs
    FP16 Tensor Cores on RTX 20xx/Ampere/Blackwell and pure FP16/FP32 CUDA cores on GTX 16xx (zero MMA).
    """
    M, K = x.shape
    N = w.shape[0]
    if M == 0 or N == 0:
        return out
    from . import blackwell
    # On non-TC Turing (GTX 16xx TU116), cuBLAS 16F->32F falls back to a 0.49 TF kernel whereas
    # FP32 SGEMM hits 2.33 TF (4.8x faster!) with exact FP32 accumulation.
    if not blackwell.has_tensor_cores(x.device) and M >= 8:
        xf = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.float()
        wf = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float()
        if out.dtype == torch.float32 and out.is_contiguous():
            torch.mm(xf, wf.t(), out=out)
            if alpha != 1.0:
                out.mul_(alpha)
            return out
        y = torch.mm(xf, wf.t())
        if alpha != 1.0:
            y.mul_(alpha)
        out.copy_(y)
        return out
    xc = x if (x.dtype == torch.float16 and x.is_contiguous()) else x.to(torch.float16).contiguous()
    wc = w if (w.dtype == torch.float16 and w.is_contiguous()) else w.to(torch.float16).contiguous()
    bound = _load_cublas_gemm_ex()
    if bound is not None and out.is_contiguous() and out.dtype == torch.float32:
        gemm_ex, set_stream = bound
        handle = int(torch.cuda.current_blas_handle())
        stream = int(torch.cuda.current_stream(xc.device).cuda_stream)
        set_stream(ctypes.c_void_p(handle), ctypes.c_void_p(stream))
        a_val = ctypes.c_float(float(alpha))
        b_val = ctypes.c_float(0.0)
        # Row-major Y[M,N] = X[M,K] @ W[N,K]^T  <=>  Col-major Y^T[N,M] = (W_col[K,N])^T @ X_col[K,M]
        rc = gemm_ex(
            ctypes.c_void_p(handle),
            1, 0,              # CUBLAS_OP_T, CUBLAS_OP_N
            int(N), int(M), int(K),
            ctypes.byref(a_val),
            ctypes.c_void_p(wc.data_ptr()), 2, int(K),   # CUDA_R_16F = 2
            ctypes.c_void_p(xc.data_ptr()), 2, int(K),   # CUDA_R_16F = 2
            ctypes.byref(b_val),
            ctypes.c_void_p(out.data_ptr()), 0, int(N),  # CUDA_R_32F = 0
            68, -1,            # CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT = -1
        )
        if rc == 0:
            return out
    y = torch.mm(xc.float(), wc.float().t())
    if alpha != 1.0:
        y.mul_(alpha)
    out.copy_(y)
    return out


def grouped_moe_cublas_fp16(
    x: torch.Tensor,
    w: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scale_per_expert: torch.Tensor | None = None,
    scalar_scale: float = 1.0,
    out: torch.Tensor | None = None,
    offs: torch.Tensor | None = None,
    e_start: int = 0,
) -> torch.Tensor:
    """cuBLAS FP16->FP32 grouped MoE GEMM (zero Triton tl.dot -> safe on no-TC Turing GTX 16xx)."""
    R = perm32.shape[0]
    E, N, K = w.shape
    dev = x.device
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=dev)
    if R == 0 or E == 0:
        return out

    # Collect per-local-expert contiguous sorted spans (le, r0, r1)
    spans: list[tuple[int, int, int]] = []
    if offs is not None:
        lo = e_start - 1
        hi = e_start + E
        if lo >= 0:
            vals = offs[lo:hi].tolist()
        else:
            vals = [0] + offs[:hi].tolist()
        for le in range(E):
            r0, r1 = int(vals[le]), int(vals[le + 1])
            if r1 > r0:
                spans.append((le, r0, r1))
    else:
        te_list = tile_expert.tolist()
        r0_list = tile_row0.tolist()
        r1_list = tile_row_end.tolist()
        cur_e, cur_r0, cur_r1 = -1, 0, 0
        for e_i, a_i, b_i in zip(te_list, r0_list, r1_list):
            if e_i < 0:
                break
            if e_i == cur_e and a_i == cur_r1:
                cur_r1 = b_i
            else:
                if cur_e >= 0 and cur_r1 > cur_r0:
                    spans.append((cur_e, cur_r0, cur_r1))
                cur_e, cur_r0, cur_r1 = int(e_i), int(a_i), int(b_i)
        if cur_e >= 0 and cur_r1 > cur_r0:
            spans.append((cur_e, cur_r0, cur_r1))

    if not spans:
        return out

    scales_cpu = scale_per_expert.float().tolist() if scale_per_expert is not None else None
    max_cnt = max(r1 - r0 for _, r0, r1 in spans)
    y_scratch = torch.empty((max_cnt, N), dtype=torch.float32, device=dev) if scatter_y else None
    perm_long = perm32.long() if (not x_is_sorted or scatter_y) else None
    x_fp16 = x if (x.dtype == torch.float16 and x.is_contiguous()) else x.to(torch.float16).contiguous()

    for le, r0, r1 in spans:
        cnt = r1 - r0
        if x_is_sorted:
            x_e = x_fp16[r0:r1]
            slots = perm_long[r0:r1] if scatter_y else None
        else:
            slots = perm_long[r0:r1]
            x_idx = torch.div(slots, top_k, rounding_mode="floor") if shared_x else slots
            x_e = x_fp16.index_select(0, x_idx)
        w_e = w[le]
        if w_e.dtype != torch.float16:
            w_e = w_e.to(torch.float16)
        alpha = float(scalar_scale) * (float(scales_cpu[le]) if scales_cpu is not None else 1.0)
        y_dst = y_scratch[:cnt] if scatter_y else out[r0:r1]
        cublas_fp16_mm_f32(x_e, w_e, y_dst, alpha=alpha)
        if scatter_y:
            out.index_copy_(0, slots, y_dst)
    return out


@triton.jit(do_not_specialize=["R"])
def _grouped_moe_kernel(
    X, W, Y, PERM, TILE_ROW0, TILE_ROW_END, TILE_EXPERT,
    SCALE_PTR, SCALAR_SCALE,
    R, N, K, stride_xm, stride_ym,
    TOP_K: tl.constexpr,
    SHARED_X: tl.constexpr,
    X_IS_SORTED: tl.constexpr,
    SCATTER_Y: tl.constexpr,
    HAS_EXPERT_SCALE: tl.constexpr,
    HAS_SCALAR_SCALE: tl.constexpr,
    K_EVEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NO_TC: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_m = tl.num_programs(0) // num_pid_n
    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(TILE_EXPERT + pid_m)
    if e < 0:
        return

    row0 = tl.load(TILE_ROW0 + pid_m)
    row_end = tl.load(TILE_ROW_END + pid_m)
    offs_m = row0 + tl.arange(0, BM)
    m_mask = offs_m < row_end
    row_safe = tl.where(m_mask, offs_m, 0)

    if X_IS_SORTED:
        x_row = row_safe.to(tl.int64)
        if SCATTER_Y:
            slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        else:
            slot = row_safe.to(tl.int64)
    else:
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        if SHARED_X:
            x_row = slot // TOP_K
        else:
            x_row = slot

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    w_base = W + e.to(tl.int64) * (N * K) + offs_n[:, None].to(tl.int64) * K
    x_base = X + x_row[:, None] * stride_xm
    offs_k = tl.arange(0, BK)

    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        if K_EVEN:
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None], other=0)
        else:
            k_mask = kk < K
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0)
        if NO_TC:
            acc = tl.dot(x_tile.to(tl.float32), tl.trans(w_tile.to(tl.float32)), acc=acc, input_precision="ieee")
        else:
            acc = tl.dot(x_tile, tl.trans(w_tile.to(x_tile.dtype)), acc=acc)

    if HAS_EXPERT_SCALE:
        sc = tl.load(SCALE_PTR + e)
        acc = acc * sc
    if HAS_SCALAR_SCALE:
        acc = acc * SCALAR_SCALE

    y_row = slot if SCATTER_Y else row_safe.to(tl.int64)
    tl.store(Y + y_row[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


def grouped_moe_triton(
    x: torch.Tensor,
    w: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scale_per_expert: torch.Tensor | None = None,
    scalar_scale: float = 1.0,
    bm: int = 64,
    out: torch.Tensor | None = None,
    offs: torch.Tensor | None = None,
    e_start: int = 0,
) -> torch.Tensor:
    """Grouped MoE GEMM -> exact float32 [R, N]."""
    from . import blackwell
    cublas_env = os.environ.get("KAILLM_MOE_CUBLAS")
    no_tc = not blackwell.has_tensor_cores(x.device)
    # On GTX 16xx (no TC), Triton NO_TC IEEE (BN=128, BK=8, w=4, s=2) hits 2.23 TF (7.9x faster than cuBLAS 16F!).
    # On RTX 20xx Turing TC, cuBLAS HMMA hits 24.6ms (3.5-7.1 TF) across BOTH gate_up & down, beating Triton's
    # sm_75 MMA spill cliff (85-2625ms) by 3.5x-107x!
    use_cublas = (
        cublas_env == "1"
        or (not no_tc and blackwell.is_turing(x.device) and cublas_env != "0")
    )
    if use_cublas:
        return grouped_moe_cublas_fp16(
            x, w, perm32, tile_row0, tile_row_end, tile_expert,
            top_k=top_k, shared_x=shared_x, x_is_sorted=x_is_sorted, scatter_y=scatter_y,
            scale_per_expert=scale_per_expert, scalar_scale=scalar_scale, out=out,
            offs=offs, e_start=e_start,
        )
    R = perm32.shape[0]
    E, N, K = w.shape
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=x.device)
    num_pid_m = tile_expert.shape[0]
    BN = 128
    ampere_3090 = blackwell.is_ampere(x.device) and blackwell.sm_count(x.device) >= 80
    is_turing = blackwell.is_turing(x.device)
    if no_tc:
        # Measured peak on TU116 (GTX 1660 Super): BK=8 for FP16 weights (2 KB/stage, 2.23 TF), BK=16 for int8 (2.55 TF).
        BK = 16 if w.element_size() == 1 else 8
        num_stages = 2
    else:
        BK = 32 if (ampere_3090 or is_turing) else 64
        if is_turing:
            num_stages = 2  # Turing 64 KB SMEM cap: BM=64, BN=128, BK=32, stages=2 -> 24 KB SMEM
        elif ampere_3090:
            num_stages = 2 if bm >= 128 else 3
        else:
            num_stages = 3
    num_pid_n = triton.cdiv(N, BN)
    grid = (num_pid_m * num_pid_n,)
    has_exp_sc = scale_per_expert is not None
    has_sc = (scalar_scale != 1.0)
    _grouped_moe_kernel[grid](
        x, w, out, perm32, tile_row0, tile_row_end, tile_expert,
        scale_per_expert if has_exp_sc else out,
        float(scalar_scale),
        R, N, K, x.stride(0), out.stride(0),
        TOP_K=top_k,
        SHARED_X=shared_x,
        X_IS_SORTED=x_is_sorted,
        SCATTER_Y=scatter_y,
        HAS_EXPERT_SCALE=has_exp_sc,
        HAS_SCALAR_SCALE=has_sc,
        K_EVEN=(K % BK == 0),
        BM=bm,
        BN=BN,
        BK=BK,
        NO_TC=no_tc,
        num_warps=4,
        num_stages=num_stages,
    )
    return out


@triton.jit
def _quant_fp8_rowwise_kernel(X, OUT, SCALE, K, stride_x, stride_o, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(X + row * stride_x + kk, mask=kk < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    tl.store(SCALE + row, sc)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(X + row * stride_x + kk, mask=kk < K, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(OUT + row * stride_o + kk, q, mask=kk < K)


@triton.jit(do_not_specialize=["R"])
def _grouped_moe_fp8_kernel(
    X, X_SCALE, W, Y, PERM, TILE_ROW0, TILE_ROW_END, TILE_EXPERT,
    SCALE_PTR, TOPK_WEIGHTS, SCALAR_SCALE,
    R, N, K, stride_xm, stride_ym,
    TOP_K: tl.constexpr,
    SHARED_X: tl.constexpr,
    X_IS_SORTED: tl.constexpr,
    SCATTER_Y: tl.constexpr,
    HAS_EXPERT_SCALE: tl.constexpr,
    HAS_SCALAR_SCALE: tl.constexpr,
    K_EVEN: tl.constexpr,
    W_IS_FP8: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ATOMIC_REDUCE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_m = tl.num_programs(0) // num_pid_n
    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(TILE_EXPERT + pid_m)
    if e < 0:
        return

    row0 = tl.load(TILE_ROW0 + pid_m)
    row_end = tl.load(TILE_ROW_END + pid_m)
    offs_m = row0 + tl.arange(0, BM)
    m_mask = offs_m < row_end
    row_safe = tl.where(m_mask, offs_m, 0)

    if X_IS_SORTED:
        x_row = row_safe.to(tl.int64)
        if SCATTER_Y or ATOMIC_REDUCE:
            slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        else:
            slot = row_safe.to(tl.int64)
    else:
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        if SHARED_X:
            x_row = slot // TOP_K
        else:
            x_row = slot

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    w_base = W + e.to(tl.int64) * (N * K) + offs_n[:, None].to(tl.int64) * K
    x_base = X + x_row[:, None] * stride_xm
    offs_k = tl.arange(0, BK)

    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        if K_EVEN:
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None], other=0.0 if W_IS_FP8 else 0)
        else:
            k_mask = kk < K
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0 if W_IS_FP8 else 0)
        w_fp8 = w_tile if W_IS_FP8 else w_tile.to(tl.float16).to(tl.float8e4nv)
        acc = tl.dot(x_tile, tl.trans(w_fp8), acc=acc, out_dtype=tl.float32)

    x_sc = tl.load(X_SCALE + x_row, mask=m_mask, other=0.0)
    acc = acc * x_sc[:, None]
    if HAS_EXPERT_SCALE:
        sc = tl.load(SCALE_PTR + e)
        acc = acc * sc
    if HAS_SCALAR_SCALE:
        acc = acc * SCALAR_SCALE

    if ATOMIC_REDUCE:
        tw = tl.load(TOPK_WEIGHTS + slot, mask=m_mask, other=0.0).to(tl.float32)
        acc = acc * tw[:, None]
        tok = slot // TOP_K
        tl.atomic_add(Y + tok[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])
    else:
        y_row = slot if SCATTER_Y else row_safe.to(tl.int64)
        tl.store(Y + y_row[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


def quantize_fp8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M_x, K = x.shape
    x_fp8 = torch.empty((M_x, K), dtype=torch.float8_e4m3fn, device=x.device)
    x_scale = torch.empty((M_x,), dtype=torch.float32, device=x.device)
    _quant_fp8_rowwise_kernel[(M_x,)](x, x_fp8, x_scale, K, x.stride(0), x_fp8.stride(0), BLOCK_K=512, num_warps=4)
    return x_fp8, x_scale


def grouped_moe_triton_fp8(
    x: torch.Tensor,
    w: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scale_per_expert: torch.Tensor | None = None,
    scalar_scale: float = 1.0,
    bm: int = 64,
    out: torch.Tensor | None = None,
    x_fp8: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    atomic_reduce: bool = False,
) -> torch.Tensor:
    """Opt-in (--trust-me-bro) FP8 Tensor-Core grouped MoE GEMM (e4m3fn/int8 x e4m3fn -> fp32)."""
    if x_fp8 is None or x_scale is None:
        x_fp8, x_scale = quantize_fp8_rowwise(x)
    M_x, K = x_fp8.shape
    R = perm32.shape[0]
    E, N, _ = w.shape
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=x_fp8.device)
    num_pid_m = tile_expert.shape[0]
    BN = 128
    BK = 128
    num_pid_n = triton.cdiv(N, BN)
    grid = (num_pid_m * num_pid_n,)
    has_exp_sc = scale_per_expert is not None
    has_sc = (scalar_scale != 1.0)
    w_is_fp8 = (w.dtype == torch.float8_e4m3fn)
    _grouped_moe_fp8_kernel[grid](
        x_fp8, x_scale, w, out, perm32, tile_row0, tile_row_end, tile_expert,
        scale_per_expert if has_exp_sc else out,
        topk_weights if (atomic_reduce and topk_weights is not None) else out,
        float(scalar_scale),
        R, N, K, x_fp8.stride(0), out.stride(0),
        TOP_K=top_k,
        SHARED_X=shared_x,
        X_IS_SORTED=x_is_sorted,
        SCATTER_Y=scatter_y,
        HAS_EXPERT_SCALE=has_exp_sc,
        HAS_SCALAR_SCALE=has_sc,
        K_EVEN=(K % BK == 0),
        W_IS_FP8=w_is_fp8,
        BM=bm,
        BN=BN,
        BK=BK,
        ATOMIC_REDUCE=atomic_reduce,
        num_warps=4,
        num_stages=3,
    )
    return out


@triton.jit
def _quant_i8_rowwise_kernel(X, OUT, SCALE, K, stride_x, stride_o, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(X + row * stride_x + kk, mask=kk < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 127.0)
    inv_sc = 1.0 / sc
    tl.store(SCALE + row, sc)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(X + row * stride_x + kk, mask=kk < K, other=0.0).to(tl.float32)
        qf = tl.clamp(v * inv_sc, -127.0, 127.0)
        q = tl.where(qf >= 0.0, qf + 0.5, qf - 0.5).to(tl.int32).to(tl.int8)
        tl.store(OUT + row * stride_o + kk, q, mask=kk < K)


@triton.jit(do_not_specialize=["R"])
def _grouped_moe_i8_kernel(
    X, X_SCALE, W, W_INV_SCALE, Y, PERM, TILE_ROW0, TILE_ROW_END, TILE_EXPERT,
    SCALE_PTR, TOPK_WEIGHTS, SCALAR_SCALE,
    R, N, K, stride_xm, stride_ym,
    TOP_K: tl.constexpr,
    SHARED_X: tl.constexpr,
    X_IS_SORTED: tl.constexpr,
    SCATTER_Y: tl.constexpr,
    HAS_EXPERT_SCALE: tl.constexpr,
    HAS_SCALAR_SCALE: tl.constexpr,
    K_EVEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ATOMIC_REDUCE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_m = tl.num_programs(0) // num_pid_n
    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(TILE_EXPERT + pid_m)
    if e < 0:
        return

    row0 = tl.load(TILE_ROW0 + pid_m)
    row_end = tl.load(TILE_ROW_END + pid_m)
    offs_m = row0 + tl.arange(0, BM)
    m_mask = offs_m < row_end
    row_safe = tl.where(m_mask, offs_m, 0)

    if X_IS_SORTED:
        x_row = row_safe.to(tl.int64)
        if SCATTER_Y or ATOMIC_REDUCE:
            slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        else:
            slot = row_safe.to(tl.int64)
    else:
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        if SHARED_X:
            x_row = slot // TOP_K
        else:
            x_row = slot

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.int32)

    w_base = W + e.to(tl.int64) * (N * K) + offs_n[:, None].to(tl.int64) * K
    x_base = X + x_row[:, None] * stride_xm
    offs_k = tl.arange(0, BK)

    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        if K_EVEN:
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None], other=0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None], other=0)
        else:
            k_mask = kk < K
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0)
        acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.int32)

    x_sc = tl.load(X_SCALE + x_row, mask=m_mask, other=0.0)
    w_inv_sc = tl.load(W_INV_SCALE + e.to(tl.int64) * N + offs_n, mask=n_mask, other=1.0)
    out_f = acc.to(tl.float32) * (x_sc[:, None] * (1.0 / w_inv_sc[None, :]))
    if HAS_EXPERT_SCALE:
        sc = tl.load(SCALE_PTR + e)
        out_f = out_f * sc
    if HAS_SCALAR_SCALE:
        out_f = out_f * SCALAR_SCALE

    if ATOMIC_REDUCE:
        tw = tl.load(TOPK_WEIGHTS + slot, mask=m_mask, other=0.0).to(tl.float32)
        out_f = out_f * tw[:, None]
        tok = slot // TOP_K
        tl.atomic_add(Y + tok[:, None] * stride_ym + offs_n[None, :], out_f, mask=m_mask[:, None] & n_mask[None, :])
    else:
        y_row = slot if SCATTER_Y else row_safe.to(tl.int64)
        tl.store(Y + y_row[:, None] * stride_ym + offs_n[None, :], out_f, mask=m_mask[:, None] & n_mask[None, :])


def quantize_i8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M_x, K = x.shape
    x_i8 = torch.empty((M_x, K), dtype=torch.int8, device=x.device)
    x_scale = torch.empty((M_x,), dtype=torch.float32, device=x.device)
    _quant_i8_rowwise_kernel[(M_x,)](x, x_i8, x_scale, K, x.stride(0), x_i8.stride(0), BLOCK_K=512, num_warps=4)
    return x_i8, x_scale


def grouped_moe_triton_i8(
    x: torch.Tensor,
    w: torch.Tensor,
    w_inv_scale: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scale_per_expert: torch.Tensor | None = None,
    scalar_scale: float = 1.0,
    bm: int = 64,
    out: torch.Tensor | None = None,
    x_i8: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    atomic_reduce: bool = False,
) -> torch.Tensor:
    """Opt-in (--trust-me-bro) Ampere INT8 Tensor-Core grouped MoE GEMM (int8 x int8 -> int32 -> fp32)."""
    if x_i8 is None or x_scale is None:
        x_i8, x_scale = quantize_i8_rowwise(x)
    M_x, K = x_i8.shape
    R = perm32.shape[0]
    E, N, _ = w.shape
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=x_i8.device)
    num_pid_m = tile_expert.shape[0]
    BN = 128
    BK = 128
    num_pid_n = triton.cdiv(N, BN)
    grid = (num_pid_m * num_pid_n,)
    has_exp_sc = scale_per_expert is not None
    has_sc = (scalar_scale != 1.0)
    num_stages = 3
    _grouped_moe_i8_kernel[grid](
        x_i8, x_scale, w, w_inv_scale, out, perm32, tile_row0, tile_row_end, tile_expert,
        scale_per_expert if has_exp_sc else out,
        topk_weights if (atomic_reduce and topk_weights is not None) else out,
        float(scalar_scale),
        R, N, K, x_i8.stride(0), out.stride(0),
        TOP_K=top_k,
        SHARED_X=shared_x,
        X_IS_SORTED=x_is_sorted,
        SCATTER_Y=scatter_y,
        HAS_EXPERT_SCALE=has_exp_sc,
        HAS_SCALAR_SCALE=has_sc,
        K_EVEN=(K % BK == 0),
        BM=bm,
        BN=BN,
        BK=BK,
        ATOMIC_REDUCE=atomic_reduce,
        num_warps=4,
        num_stages=num_stages,
    )
    return out


# ============================================================================
# Track B: Per-128-K Group Dynamic INT8 & FP8-E4M3 Grouped MoE Kernels
# (Cross-architecture: INT8 blk128 for Ampere/Hopper/Blackwell; FP8 blk128 for Hopper/Blackwell)
# ============================================================================

@triton.jit
def _quant_i8_blk128_kernel(X, OUT, SCALE, K, stride_x, stride_o, stride_s, N_BLK: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs_b = tl.arange(0, N_BLK)[:, None]
    offs_k = tl.arange(0, BLOCK_K)[None, :]
    kk = offs_b * BLOCK_K + offs_k
    mask = kk < K
    v = tl.load(X + row * stride_x + kk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=1)
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 127.0)
    inv_sc = 1.0 / sc
    qf = tl.clamp(v * inv_sc[:, None], -127.0, 127.0)
    q = tl.where(qf >= 0.0, qf + 0.5, qf - 0.5).to(tl.int32).to(tl.int8)
    tl.store(OUT + row * stride_o + kk, q, mask=mask)
    tl.store(SCALE + row * stride_s + tl.arange(0, N_BLK), sc, mask=(tl.arange(0, N_BLK) * BLOCK_K) < K)


@triton.jit
def _quant_i8_blk128_2d_kernel(X, OUT, SCALE, K, stride_x, stride_o, stride_s, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    kk = blk * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = kk < K
    v = tl.load(X + row * stride_x + kk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 127.0)
    inv_sc = 1.0 / sc
    qf = tl.clamp(v * inv_sc, -127.0, 127.0)
    q = tl.where(qf >= 0.0, qf + 0.5, qf - 0.5).to(tl.int32).to(tl.int8)
    tl.store(OUT + row * stride_o + kk, q, mask=mask)
    tl.store(SCALE + row * stride_s + blk, sc)


def quantize_i8_blk128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M_x, K = x.shape
    n_blk = (K + 127) // 128
    n_blk_pow2 = triton.next_power_of_2(n_blk)
    x_i8 = torch.empty((M_x, K), dtype=torch.int8, device=x.device)
    x_scale = torch.empty((M_x, n_blk), dtype=torch.float32, device=x.device)
    if n_blk_pow2 <= 32:
        _quant_i8_blk128_kernel[(M_x,)](
            x, x_i8, x_scale, K, x.stride(0), x_i8.stride(0), x_scale.stride(0),
            N_BLK=n_blk_pow2, BLOCK_K=128, num_warps=4 if n_blk_pow2 >= 16 else 2,
        )
    else:
        _quant_i8_blk128_2d_kernel[(M_x, n_blk)](
            x, x_i8, x_scale, K, x.stride(0), x_i8.stride(0), x_scale.stride(0), BLOCK_K=128, num_warps=4,
        )
    return x_i8, x_scale


@triton.jit(do_not_specialize=["R"])
def _grouped_moe_i8_blk128_kernel(
    X, X_SCALE, W, W_INV_SCALE, Y, PERM, TILE_ROW0, TILE_ROW_END, TILE_EXPERT,
    SCALE_PTR, TOPK_WEIGHTS, SCALAR_SCALE,
    R, N, K, stride_xm, stride_xsm, stride_ym,
    TOP_K: tl.constexpr,
    SHARED_X: tl.constexpr,
    X_IS_SORTED: tl.constexpr,
    SCATTER_Y: tl.constexpr,
    HAS_EXPERT_SCALE: tl.constexpr,
    HAS_SCALAR_SCALE: tl.constexpr,
    K_EVEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ATOMIC_REDUCE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_m = tl.num_programs(0) // num_pid_n
    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(TILE_EXPERT + pid_m)
    if e < 0:
        return

    row0 = tl.load(TILE_ROW0 + pid_m)
    row_end = tl.load(TILE_ROW_END + pid_m)
    offs_m = row0 + tl.arange(0, BM)
    m_mask = offs_m < row_end
    row_safe = tl.where(m_mask, offs_m, 0)

    if X_IS_SORTED:
        x_row = row_safe.to(tl.int64)
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64) if (SCATTER_Y or ATOMIC_REDUCE) else row_safe.to(tl.int64)
    else:
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        x_row = (slot // TOP_K) if SHARED_X else slot

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    w_base = W + e.to(tl.int64) * (N * K) + offs_n[:, None].to(tl.int64) * K
    x_base = X + x_row[:, None] * stride_xm
    xs_base = X_SCALE + x_row * stride_xsm
    offs_k = tl.arange(0, BK)

    n_k_iters = tl.cdiv(K, BK)
    for ki in range(0, n_k_iters):
        kk = ki * BK + offs_k
        if K_EVEN:
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None], other=0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None], other=0)
        else:
            k_mask = kk < K
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0)
        part = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.int32)
        x_sc = tl.load(xs_base + ki, mask=m_mask, other=0.0)
        acc += part.to(tl.float32) * x_sc[:, None]

    w_inv_sc = tl.load(W_INV_SCALE + e.to(tl.int64) * N + offs_n, mask=n_mask, other=1.0)
    out_f = acc * (1.0 / w_inv_sc[None, :])
    if HAS_EXPERT_SCALE:
        out_f = out_f * tl.load(SCALE_PTR + e)
    if HAS_SCALAR_SCALE:
        out_f = out_f * SCALAR_SCALE

    if ATOMIC_REDUCE:
        tw = tl.load(TOPK_WEIGHTS + slot, mask=m_mask, other=0.0).to(tl.float32)
        out_f = out_f * tw[:, None]
        tok = slot // TOP_K
        tl.atomic_add(Y + tok[:, None] * stride_ym + offs_n[None, :], out_f, mask=m_mask[:, None] & n_mask[None, :])
    else:
        y_row = slot if SCATTER_Y else row_safe.to(tl.int64)
        tl.store(Y + y_row[:, None] * stride_ym + offs_n[None, :], out_f, mask=m_mask[:, None] & n_mask[None, :])


def grouped_moe_triton_i8_blk128(
    x: torch.Tensor,
    w: torch.Tensor,
    w_inv_scale: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scale_per_expert: torch.Tensor | None = None,
    scalar_scale: float = 1.0,
    bm: int = 64,
    out: torch.Tensor | None = None,
    x_i8: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    atomic_reduce: bool = False,
) -> torch.Tensor:
    """Cross-arch (Ampere/Hopper/Blackwell) per-128-K group dynamic INT8 Tensor-Core grouped MoE GEMM."""
    if x_i8 is None or x_scale is None:
        x_i8, x_scale = quantize_i8_blk128(x)
    M_x, K = x_i8.shape
    R = perm32.shape[0]
    E, N, _ = w.shape
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=x_i8.device)
    num_pid_m = tile_expert.shape[0]
    BN = 128
    BK = 128
    num_pid_n = triton.cdiv(N, BN)
    grid = (num_pid_m * num_pid_n,)
    has_exp_sc = scale_per_expert is not None
    has_sc = (scalar_scale != 1.0)
    _grouped_moe_i8_blk128_kernel[grid](
        x_i8, x_scale, w, w_inv_scale, out, perm32, tile_row0, tile_row_end, tile_expert,
        scale_per_expert if has_exp_sc else out,
        topk_weights if (atomic_reduce and topk_weights is not None) else out,
        float(scalar_scale),
        R, N, K, x_i8.stride(0), x_scale.stride(0), out.stride(0),
        TOP_K=top_k,
        SHARED_X=shared_x,
        X_IS_SORTED=x_is_sorted,
        SCATTER_Y=scatter_y,
        HAS_EXPERT_SCALE=has_exp_sc,
        HAS_SCALAR_SCALE=has_sc,
        K_EVEN=(K % BK == 0),
        BM=bm,
        BN=BN,
        BK=BK,
        ATOMIC_REDUCE=atomic_reduce,
        num_warps=4,
        num_stages=3,
    )
    return out


@triton.jit
def _quant_fp8_blk128_kernel(X, OUT, SCALE, K, stride_x, stride_o, stride_s, N_BLK: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs_b = tl.arange(0, N_BLK)[:, None]
    offs_k = tl.arange(0, BLOCK_K)[None, :]
    kk = offs_b * BLOCK_K + offs_k
    mask = kk < K
    v = tl.load(X + row * stride_x + kk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=1)
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    q = tl.clamp(v * inv_sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT + row * stride_o + kk, q, mask=mask)
    tl.store(SCALE + row * stride_s + tl.arange(0, N_BLK), sc, mask=(tl.arange(0, N_BLK) * BLOCK_K) < K)


@triton.jit
def _quant_fp8_blk128_2d_kernel(X, OUT, SCALE, K, stride_x, stride_o, stride_s, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    kk = blk * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = kk < K
    v = tl.load(X + row * stride_x + kk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    q = tl.clamp(v * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT + row * stride_o + kk, q, mask=mask)
    tl.store(SCALE + row * stride_s + blk, sc)


def quantize_fp8_blk128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M_x, K = x.shape
    n_blk = (K + 127) // 128
    n_blk_pow2 = triton.next_power_of_2(n_blk)
    x_fp8 = torch.empty((M_x, K), dtype=torch.float8_e4m3fn, device=x.device)
    x_scale = torch.empty((M_x, n_blk), dtype=torch.float32, device=x.device)
    if n_blk_pow2 <= 32:
        _quant_fp8_blk128_kernel[(M_x,)](
            x, x_fp8, x_scale, K, x.stride(0), x_fp8.stride(0), x_scale.stride(0),
            N_BLK=n_blk_pow2, BLOCK_K=128, num_warps=4 if n_blk_pow2 >= 16 else 2,
        )
    else:
        _quant_fp8_blk128_2d_kernel[(M_x, n_blk)](
            x, x_fp8, x_scale, K, x.stride(0), x_fp8.stride(0), x_scale.stride(0), BLOCK_K=128, num_warps=4,
        )
    return x_fp8, x_scale


@triton.jit(do_not_specialize=["R"])
def _grouped_moe_fp8_blk128_kernel(
    X, X_SCALE, W, Y, PERM, TILE_ROW0, TILE_ROW_END, TILE_EXPERT,
    SCALE_PTR, TOPK_WEIGHTS, SCALAR_SCALE,
    R, N, K, stride_xm, stride_xsm, stride_ym,
    TOP_K: tl.constexpr,
    SHARED_X: tl.constexpr,
    X_IS_SORTED: tl.constexpr,
    SCATTER_Y: tl.constexpr,
    HAS_EXPERT_SCALE: tl.constexpr,
    HAS_SCALAR_SCALE: tl.constexpr,
    K_EVEN: tl.constexpr,
    W_IS_FP8: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ATOMIC_REDUCE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_m = tl.num_programs(0) // num_pid_n
    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(TILE_EXPERT + pid_m)
    if e < 0:
        return

    row0 = tl.load(TILE_ROW0 + pid_m)
    row_end = tl.load(TILE_ROW_END + pid_m)
    offs_m = row0 + tl.arange(0, BM)
    m_mask = offs_m < row_end
    row_safe = tl.where(m_mask, offs_m, 0)

    if X_IS_SORTED:
        x_row = row_safe.to(tl.int64)
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64) if (SCATTER_Y or ATOMIC_REDUCE) else row_safe.to(tl.int64)
    else:
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        x_row = (slot // TOP_K) if SHARED_X else slot

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    w_base = W + e.to(tl.int64) * (N * K) + offs_n[:, None].to(tl.int64) * K
    x_base = X + x_row[:, None] * stride_xm
    xs_base = X_SCALE + x_row * stride_xsm
    offs_k = tl.arange(0, BK)

    n_k_iters = tl.cdiv(K, BK)
    for ki in range(0, n_k_iters):
        kk = ki * BK + offs_k
        if K_EVEN:
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None], other=0.0 if W_IS_FP8 else 0)
        else:
            k_mask = kk < K
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0 if W_IS_FP8 else 0)
        w_fp8 = w_tile if W_IS_FP8 else w_tile.to(tl.float16).to(tl.float8e4nv)
        part = tl.dot(x_tile, tl.trans(w_fp8), out_dtype=tl.float32)
        x_sc = tl.load(xs_base + ki, mask=m_mask, other=0.0)
        acc += part * x_sc[:, None]

    if HAS_EXPERT_SCALE:
        acc = acc * tl.load(SCALE_PTR + e)
    if HAS_SCALAR_SCALE:
        acc = acc * SCALAR_SCALE

    if ATOMIC_REDUCE:
        tw = tl.load(TOPK_WEIGHTS + slot, mask=m_mask, other=0.0).to(tl.float32)
        acc = acc * tw[:, None]
        tok = slot // TOP_K
        tl.atomic_add(Y + tok[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])
    else:
        y_row = slot if SCATTER_Y else row_safe.to(tl.int64)
        tl.store(Y + y_row[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


def grouped_moe_triton_fp8_blk128(
    x: torch.Tensor,
    w: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scale_per_expert: torch.Tensor | None = None,
    scalar_scale: float = 1.0,
    bm: int = 64,
    out: torch.Tensor | None = None,
    x_fp8: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    atomic_reduce: bool = False,
) -> torch.Tensor:
    """Hopper/Blackwell per-128-K group dynamic FP8-E4M3 Tensor-Core grouped MoE GEMM."""
    if x_fp8 is None or x_scale is None:
        x_fp8, x_scale = quantize_fp8_blk128(x)
    M_x, K = x_fp8.shape
    R = perm32.shape[0]
    E, N, _ = w.shape
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=x_fp8.device)
    num_pid_m = tile_expert.shape[0]
    BN = 128
    BK = 128
    num_pid_n = triton.cdiv(N, BN)
    grid = (num_pid_m * num_pid_n,)
    has_exp_sc = scale_per_expert is not None
    has_sc = (scalar_scale != 1.0)
    w_is_fp8 = (w.dtype == torch.float8_e4m3fn)
    _grouped_moe_fp8_blk128_kernel[grid](
        x_fp8, x_scale, w, out, perm32, tile_row0, tile_row_end, tile_expert,
        scale_per_expert if has_exp_sc else out,
        topk_weights if (atomic_reduce and topk_weights is not None) else out,
        float(scalar_scale),
        R, N, K, x_fp8.stride(0), x_scale.stride(0), out.stride(0),
        TOP_K=top_k,
        SHARED_X=shared_x,
        X_IS_SORTED=x_is_sorted,
        SCATTER_Y=scatter_y,
        HAS_EXPERT_SCALE=has_exp_sc,
        HAS_SCALAR_SCALE=has_sc,
        K_EVEN=(K % BK == 0),
        W_IS_FP8=w_is_fp8,
        BM=bm,
        BN=BN,
        BK=BK,
        ATOMIC_REDUCE=atomic_reduce,
        num_warps=4,
        num_stages=3,
    )
    return out


# ============================================================================
# Track B Wave 2: Single-Pass Fused SwiGLU + Dynamic INT8 / FP8 Quantization
# Eliminates FP32->BF16->SwiGLU->BF16->INT8/FP8 staging (~670 MB/layer saved!)
# ============================================================================

@triton.jit
def _swiglu_quant_i8_row_kernel(H, OUT, SCALE, INTER, stride_h, stride_o, BLOCK_I: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_I)
    mask = offs < INTER
    base = H + row * stride_h
    g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    v = (g * tl.sigmoid(g)) * u
    amax = tl.max(tl.abs(v), axis=0)
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 127.0)
    inv_sc = 1.0 / sc
    qf = tl.clamp(v * inv_sc, -127.0, 127.0)
    q = tl.where(qf >= 0.0, qf + 0.5, qf - 0.5).to(tl.int32).to(tl.int8)
    tl.store(OUT + row * stride_o + offs, q, mask=mask)
    tl.store(SCALE + row, sc)


@triton.jit
def _swiglu_quant_fp8_row_kernel(H, OUT, SCALE, INTER, stride_h, stride_o, BLOCK_I: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_I)
    mask = offs < INTER
    base = H + row * stride_h
    g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    v = (g * tl.sigmoid(g)) * u
    amax = tl.max(tl.abs(v), axis=0)
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    q = tl.clamp(v * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT + row * stride_o + offs, q, mask=mask)
    tl.store(SCALE + row, sc)


@triton.jit
def _swiglu_quant_i8_blk128_kernel(H, OUT, SCALE, INTER, stride_h, stride_o, stride_s, N_BLK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs_b = tl.arange(0, N_BLK)[:, None]
    offs_k = tl.arange(0, 128)[None, :]
    kk = offs_b * 128 + offs_k
    mask = kk < INTER
    base = H + row * stride_h
    g = tl.load(base + kk, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + INTER + kk, mask=mask, other=0.0).to(tl.float32)
    v = (g * tl.sigmoid(g)) * u
    amax = tl.max(tl.abs(v), axis=1)
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 127.0)
    inv_sc = 1.0 / sc
    qf = tl.clamp(v * inv_sc[:, None], -127.0, 127.0)
    q = tl.where(qf >= 0.0, qf + 0.5, qf - 0.5).to(tl.int32).to(tl.int8)
    tl.store(OUT + row * stride_o + kk, q, mask=mask)
    tl.store(SCALE + row * stride_s + tl.arange(0, N_BLK), sc, mask=(tl.arange(0, N_BLK) * 128) < INTER)


@triton.jit
def _swiglu_quant_fp8_blk128_kernel(H, OUT, SCALE, INTER, stride_h, stride_o, stride_s, N_BLK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs_b = tl.arange(0, N_BLK)[:, None]
    offs_k = tl.arange(0, 128)[None, :]
    kk = offs_b * 128 + offs_k
    mask = kk < INTER
    base = H + row * stride_h
    g = tl.load(base + kk, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + INTER + kk, mask=mask, other=0.0).to(tl.float32)
    v = (g * tl.sigmoid(g)) * u
    amax = tl.max(tl.abs(v), axis=1)
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    q = tl.clamp(v * inv_sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT + row * stride_o + kk, q, mask=mask)
    tl.store(SCALE + row * stride_s + tl.arange(0, N_BLK), sc, mask=(tl.arange(0, N_BLK) * 128) < INTER)


def swiglu_and_quant_i8_row(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SwiGLU + per-row dynamic INT8 quantization: h [R, 2*I] -> (int8 [R, I], f32 [R])."""
    R, two_i = h.shape
    inter = two_i // 2
    if inter <= 2048:
        out = torch.empty((R, inter), dtype=torch.int8, device=h.device)
        sc = torch.empty((R,), dtype=torch.float32, device=h.device)
        bi = triton.next_power_of_2(inter)
        _swiglu_quant_i8_row_kernel[(R,)](h, out, sc, inter, h.stride(0), out.stride(0), BLOCK_I=bi, num_warps=4 if bi <= 1024 else 8)
        return out, sc
    v = torch.nn.functional.silu(h[:, :inter].float()) * h[:, inter:].float()
    return quantize_i8_rowwise(v)


def swiglu_and_quant_fp8_row(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SwiGLU + per-row dynamic FP8-E4M3 quantization: h [R, 2*I] -> (fp8 [R, I], f32 [R])."""
    R, two_i = h.shape
    inter = two_i // 2
    if inter <= 2048:
        out = torch.empty((R, inter), dtype=torch.float8_e4m3fn, device=h.device)
        sc = torch.empty((R,), dtype=torch.float32, device=h.device)
        bi = triton.next_power_of_2(inter)
        _swiglu_quant_fp8_row_kernel[(R,)](h, out, sc, inter, h.stride(0), out.stride(0), BLOCK_I=bi, num_warps=4 if bi <= 1024 else 8)
        return out, sc
    v = torch.nn.functional.silu(h[:, :inter].float()) * h[:, inter:].float()
    return quantize_fp8_rowwise(v)


def swiglu_and_quant_i8_blk128(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SwiGLU + per-128-K group INT8 quantization: h [R, 2*I] -> (int8 [R, I], f32 [R, ceil(I/128)])."""
    R, two_i = h.shape
    inter = two_i // 2
    n_blk = (inter + 127) // 128
    n_blk_pow2 = triton.next_power_of_2(n_blk)
    if n_blk_pow2 <= 16:
        out = torch.empty((R, inter), dtype=torch.int8, device=h.device)
        sc = torch.empty((R, n_blk), dtype=torch.float32, device=h.device)
        _swiglu_quant_i8_blk128_kernel[(R,)](
            h, out, sc, inter, h.stride(0), out.stride(0), sc.stride(0),
            N_BLK=n_blk_pow2, num_warps=4 if n_blk_pow2 >= 4 else 2,
        )
        return out, sc
    v = torch.nn.functional.silu(h[:, :inter].float()) * h[:, inter:].float()
    return quantize_i8_blk128(v)


def swiglu_and_quant_fp8_blk128(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SwiGLU + per-128-K group FP8 quantization: h [R, 2*I] -> (fp8 [R, I], f32 [R, ceil(I/128)])."""
    R, two_i = h.shape
    inter = two_i // 2
    n_blk = (inter + 127) // 128
    n_blk_pow2 = triton.next_power_of_2(n_blk)
    if n_blk_pow2 <= 16:
        out = torch.empty((R, inter), dtype=torch.float8_e4m3fn, device=h.device)
        sc = torch.empty((R, n_blk), dtype=torch.float32, device=h.device)
        _swiglu_quant_fp8_blk128_kernel[(R,)](
            h, out, sc, inter, h.stride(0), out.stride(0), sc.stride(0),
            N_BLK=n_blk_pow2, num_warps=4 if n_blk_pow2 >= 4 else 2,
        )
        return out, sc
    v = torch.nn.functional.silu(h[:, :inter].float()) * h[:, inter:].float()
    return quantize_fp8_blk128(v)


# ============================================================================
# Blackwell (sm_100/sm_120) OCP MXFP4 (E2M1 + UE8M0 gs=32) grouped MoE & fused
# SwiGLU+MXFP4 kernels for GSQ-RCO GGUF `run_iq_moe_pair_fused` (`mxfp4_row`).
# ============================================================================

@triton.jit
def _swiglu_quant_mxfp4_gs32_kernel(
    H,
    OUT_Q,          # uint8 [R, inter // 2]
    OUT_SC,         # uint8 [R, inter // 32]
    INTER,
    stride_h,
    stride_q,
    stride_s,
    BLOCK_G: tl.constexpr,  # groups of 32 (16 => 512 elements)
):
    row = tl.program_id(0)
    g_blk = tl.program_id(1)
    g_offs = g_blk * BLOCK_G + tl.arange(0, BLOCK_G)
    num_g = INTER // 32
    g_mask = g_offs < num_g
    lane = tl.arange(0, 32)
    k_offs = g_offs[:, None] * 32 + lane[None, :]
    base = H + row.to(tl.int64) * stride_h
    g = tl.load(base + k_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
    u = tl.load(base + INTER + k_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
    v = (g * tl.sigmoid(g)) * u

    amax = tl.max(tl.abs(v), axis=1)
    raw = tl.maximum(amax * (1.0 / 6.0), 1.17549435e-38).to(tl.float32)
    raw_bits = raw.to(tl.int32, bitcast=True)
    exp_i = ((raw_bits + 0x007FFFFF) >> 23)
    exp_i = tl.minimum(tl.maximum(exp_i, 1), 253).to(tl.int32)
    exp_u8 = tl.where(amax > 0.0, exp_i, 127).to(tl.uint8)
    inv_bits = ((254 - exp_i) << 23).to(tl.int32)
    inv_scale = tl.where(amax > 0.0, inv_bits.to(tl.float32, bitcast=True), 0.0).to(tl.float32)

    sv = v * inv_scale[:, None]
    sign_bit = tl.where(sv < 0.0, 8, 0).to(tl.uint8)
    av = tl.abs(sv)
    mag = tl.where(
        av <= 0.25, 0,
        tl.where(
            av < 0.75, 1,
            tl.where(
                av <= 1.25, 2,
                tl.where(
                    av < 1.75, 3,
                    tl.where(
                        av <= 2.5, 4,
                        tl.where(
                            av < 3.5, 5,
                            tl.where(av <= 5.0, 6, 7),
                        ),
                    ),
                ),
            ),
        ),
    ).to(tl.uint8)
    nib = sign_bit | mag
    nib2 = tl.reshape(nib, (BLOCK_G, 16, 2))
    lo, hi = tl.split(nib2)
    packed = (lo & 0x0F) | (hi << 4)

    p_offs = g_offs[:, None] * 16 + tl.arange(0, 16)[None, :]
    tl.store(OUT_Q + row.to(tl.int64) * stride_q + p_offs, packed, mask=g_mask[:, None])
    tl.store(OUT_SC + row.to(tl.int64) * stride_s + g_offs, exp_u8, mask=g_mask)


def swiglu_and_quant_mxfp4_gs32(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SwiGLU + OCP MXFP4 (E2M1 + UE8M0 gs=32): `h[R, 2*I]` -> `(q_u8[R, I//2], sc_u8[R, I//32])`."""
    from .itq_moe_prefill import quantize_mxfp4_gs32

    R, two_i = h.shape
    inter = two_i // 2
    if inter % 32 != 0:
        raise ValueError(f"MXFP4 gs=32 SwiGLU requires inter % 32 == 0, got {inter}")
    if h.is_cuda:
        out_q = torch.empty((R, inter // 2), dtype=torch.uint8, device=h.device)
        out_sc = torch.empty((R, inter // 32), dtype=torch.uint8, device=h.device)
        if R > 0:
            block_g = 16
            grid = (R, triton.cdiv(inter // 32, block_g))
            _swiglu_quant_mxfp4_gs32_kernel[grid](
                h, out_q, out_sc, inter, h.stride(0), out_q.stride(0), out_sc.stride(0),
                BLOCK_G=block_g, num_warps=4,
            )
        return out_q, out_sc
    v = torch.nn.functional.silu(h[:, :inter].float()) * h[:, inter:].float()
    return quantize_mxfp4_gs32(v)


@triton.jit(do_not_specialize=["R"])
def _grouped_moe_mxfp4_kernel(
    X_Q, X_SC, W_Q, W_SC, Y, PERM, TILE_ROW0, TILE_ROW_END, TILE_EXPERT,
    TOPK_WEIGHTS, SCALAR_SCALE,
    R, N, K, stride_xm, stride_xsm, stride_ym,
    TOP_K: tl.constexpr,
    SHARED_X: tl.constexpr,
    X_IS_SORTED: tl.constexpr,
    SCATTER_Y: tl.constexpr,
    HAS_SCALAR_SCALE: tl.constexpr,
    K_EVEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ATOMIC_REDUCE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_m = tl.num_programs(0) // num_pid_n
    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(TILE_EXPERT + pid_m)
    if e < 0:
        return

    row0 = tl.load(TILE_ROW0 + pid_m)
    row_end = tl.load(TILE_ROW_END + pid_m)
    offs_m = row0 + tl.arange(0, BM)
    m_mask = offs_m < row_end
    row_safe = tl.where(m_mask, offs_m, 0)

    if X_IS_SORTED:
        x_row = row_safe.to(tl.int64)
        if SCATTER_Y or ATOMIC_REDUCE:
            slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        else:
            slot = row_safe.to(tl.int64)
    else:
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        if SHARED_X:
            x_row = slot // TOP_K
        else:
            x_row = slot

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    k_half = K // 2
    k_g = K // 32
    w_base = W_Q + e.to(tl.int64) * (N * k_half) + offs_n[:, None].to(tl.int64) * k_half
    ws_base = W_SC + e.to(tl.int64) * (N * k_g) + offs_n[:, None].to(tl.int64) * k_g
    x_base = X_Q + x_row[:, None] * stride_xm
    xs_base = X_SC + x_row[:, None] * stride_xsm
    offs_kp = tl.arange(0, BK // 2)
    offs_ks = tl.arange(0, BK // 32)

    for k0 in range(0, K, BK):
        kp = (k0 // 2) + offs_kp
        ks = (k0 // 32) + offs_ks
        if K_EVEN:
            x_tile = tl.load(x_base + kp[None, :], mask=m_mask[:, None], other=0)
            xs_tile = tl.load(xs_base + ks[None, :], mask=m_mask[:, None], other=127)
            w_tile = tl.load(w_base + kp[None, :], mask=n_mask[:, None], other=0)
            ws_tile = tl.load(ws_base + ks[None, :], mask=n_mask[:, None], other=127)
        else:
            kp_mask = kp < k_half
            ks_mask = ks < k_g
            x_tile = tl.load(x_base + kp[None, :], mask=m_mask[:, None] & kp_mask[None, :], other=0)
            xs_tile = tl.load(xs_base + ks[None, :], mask=m_mask[:, None] & ks_mask[None, :], other=127)
            w_tile = tl.load(w_base + kp[None, :], mask=n_mask[:, None] & kp_mask[None, :], other=0)
            ws_tile = tl.load(ws_base + ks[None, :], mask=n_mask[:, None] & ks_mask[None, :], other=127)
        acc = tl.dot_scaled(x_tile, xs_tile, "e2m1", tl.trans(w_tile), ws_tile, "e2m1", acc=acc)

    if HAS_SCALAR_SCALE:
        acc = acc * SCALAR_SCALE

    if ATOMIC_REDUCE:
        tw = tl.load(TOPK_WEIGHTS + slot, mask=m_mask, other=0.0).to(tl.float32)
        acc = acc * tw[:, None]
        tok = slot // TOP_K
        tl.atomic_add(Y + tok[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])
    else:
        y_row = slot if SCATTER_Y else row_safe.to(tl.int64)
        tl.store(Y + y_row[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


def grouped_moe_triton_mxfp4(
    x_fp4: torch.Tensor,
    x_sc: torch.Tensor,
    w_fp4: torch.Tensor,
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
    out: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    atomic_reduce: bool = False,
) -> torch.Tensor:
    """Blackwell MXFP4xMXFP4 Tensor-Core grouped MoE GEMM (`mma.m16n8k64.kind::mxf4nvf4`)."""
    K = int(x_fp4.shape[1]) * 2
    R = int(perm32.shape[0])
    _, N, _ = w_fp4.shape
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=x_fp4.device)
    num_pid_m = int(tile_expert.shape[0])
    BN = 128
    BK = 128
    num_pid_n = triton.cdiv(N, BN)
    grid = (num_pid_m * num_pid_n,)
    has_sc = (scalar_scale != 1.0)
    _grouped_moe_mxfp4_kernel[grid](
        x_fp4, x_sc, w_fp4, w_sc, out, perm32, tile_row0, tile_row_end, tile_expert,
        topk_weights if (atomic_reduce and topk_weights is not None) else out,
        float(scalar_scale),
        R, N, K, x_fp4.stride(0), x_sc.stride(0), out.stride(0),
        TOP_K=top_k,
        SHARED_X=shared_x,
        X_IS_SORTED=x_is_sorted,
        SCATTER_Y=scatter_y,
        HAS_SCALAR_SCALE=has_sc,
        K_EVEN=(K % BK == 0),
        BM=bm,
        BN=BN,
        BK=BK,
        ATOMIC_REDUCE=atomic_reduce,
        num_warps=4,
        num_stages=3,
    )
    return out


# ----------------------------------------------------------------------------
# Model-agnostic fused MoE epilogues (FP32/BF16/FP16 -> BF16/FP16):
#   1. fused_silu_mul_f32_to_dtype / fused_gelu_tanh_mul_f32_to_dtype:
#      eliminates `.to(x.dtype)` copy + extra HBM round-trip between w13 and act.
#   2. fused_moe_weighted_sum_f32:
#      fuses `.to(x.dtype)` + `topk_weights.to(...)` + `mul_` / `where` + `moe_sum`
#      into a single exact-FP32 reduction kernel (4 fewer launches/layer).
# ----------------------------------------------------------------------------

@triton.jit(do_not_specialize=["R"])
def _fused_gated_act_f32_kernel(
    H,
    OUT,
    R,
    INTER: tl.constexpr,
    stride_h,
    stride_o,
    IS_GELU_TANH: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = col < INTER
    base = row.to(tl.int64) * stride_h
    g = tl.load(H + base + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(H + base + INTER + col, mask=mask, other=0.0).to(tl.float32)
    if IS_GELU_TANH:
        # 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))) == g * sigmoid(2 * sqrt(2/pi) * (g + 0.044715 * g^3))
        z2 = 1.5957691216057308 * (g + 0.044715 * g * g * g)
        act_g = g * tl.sigmoid(z2)
    else:
        act_g = g * tl.sigmoid(g)
    y = act_g * u
    tl.store(OUT + row.to(tl.int64) * stride_o + col, y.to(OUT.dtype.element_ty), mask=mask)


def fused_silu_mul_f32_to_dtype(h: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused FP32-accum SiLU-and-mul directly to `out_dtype` (`[R, 2*I]` -> `[R, I]`)."""
    R, two_i = h.shape
    inter = two_i // 2
    out = torch.empty((R, inter), dtype=out_dtype, device=h.device)
    if R == 0 or inter == 0:
        return out
    if h.is_cuda:
        hc = h if h.stride(-1) == 1 else h.contiguous()
        block_i = 512 if inter >= 512 else 256
        grid = (R, triton.cdiv(inter, block_i))
        _fused_gated_act_f32_kernel[grid](
            hc, out, R, INTER=inter, stride_h=hc.stride(0), stride_o=out.stride(0),
            IS_GELU_TANH=False, BLOCK_I=block_i, num_warps=4,
        )
        return out
    g = h[:, :inter].float()
    u = h[:, inter:].float()
    out.copy_((torch.nn.functional.silu(g) * u).to(out_dtype))
    return out


def fused_gelu_tanh_mul_f32_to_dtype(h: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused FP32-accum GELU(approximate='tanh')-and-mul directly to `out_dtype` (`[R, 2*I]` -> `[R, I]`)."""
    R, two_i = h.shape
    inter = two_i // 2
    out = torch.empty((R, inter), dtype=out_dtype, device=h.device)
    if R == 0 or inter == 0:
        return out
    if h.is_cuda:
        hc = h if h.stride(-1) == 1 else h.contiguous()
        block_i = 512 if inter >= 512 else 256
        grid = (R, triton.cdiv(inter, block_i))
        _fused_gated_act_f32_kernel[grid](
            hc, out, R, INTER=inter, stride_h=hc.stride(0), stride_o=out.stride(0),
            IS_GELU_TANH=True, BLOCK_I=block_i, num_warps=4,
        )
        return out
    g = h[:, :inter].float()
    u = h[:, inter:].float()
    out.copy_((torch.nn.functional.gelu(g, approximate="tanh") * u).to(out_dtype))
    return out


@triton.jit(do_not_specialize=["T"])
def _fused_moe_weighted_sum_f32_kernel(
    Y_PTR,
    W_PTR,
    ID_PTR,
    OUT_PTR,
    T,
    H: tl.constexpr,
    stride_y,
    stride_w,
    stride_id,
    stride_o,
    TOP_K: tl.constexpr,
    CHECK_NEG: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = col < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    w_base = t.to(tl.int64) * stride_w
    id_base = t.to(tl.int64) * stride_id
    y_tok = t.to(tl.int64) * TOP_K
    for ki in tl.static_range(TOP_K):
        w = tl.load(W_PTR + w_base + ki).to(tl.float32)
        if CHECK_NEG:
            eid = tl.load(ID_PTR + id_base + ki)
            if eid >= 0:
                yv = tl.load(Y_PTR + (y_tok + ki) * stride_y + col, mask=mask, other=0.0).to(tl.float32)
                acc += yv * w
        else:
            yv = tl.load(Y_PTR + (y_tok + ki) * stride_y + col, mask=mask, other=0.0).to(tl.float32)
            acc += yv * w
    tl.store(OUT_PTR + t.to(tl.int64) * stride_o + col, acc.to(OUT_PTR.dtype.element_ty), mask=mask)


def fused_moe_weighted_sum_f32(
    y: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out_hidden_states: torch.Tensor,
    *,
    check_negative_ids: bool = False,
) -> torch.Tensor:
    """Single-kernel FP32 weighted MoE reduce: `y[T*K, H]` + `topk_weights[T, K]` -> `out[T, H]`."""
    T, top_k = topk_ids.shape
    H = int(out_hidden_states.shape[-1])
    if T == 0 or H == 0:
        return out_hidden_states
    if y.is_cuda and out_hidden_states.is_cuda and 1 <= top_k <= 16:
        yc = y if (y.ndim == 2 and y.stride(-1) == 1) else y.reshape(T * top_k, H).contiguous()
        wc = topk_weights if (topk_weights.ndim == 2 and topk_weights.stride(-1) == 1) else topk_weights.reshape(T, top_k).contiguous()
        idc = topk_ids if (topk_ids.ndim == 2 and topk_ids.stride(-1) == 1) else topk_ids.reshape(T, top_k).contiguous()
        block_h = 512 if H >= 512 else 256
        grid = (T, triton.cdiv(H, block_h))
        _fused_moe_weighted_sum_f32_kernel[grid](
            yc, wc, idc, out_hidden_states,
            T, H=H,
            stride_y=yc.stride(0), stride_w=wc.stride(0), stride_id=idc.stride(0),
            stride_o=out_hidden_states.stride(0),
            TOP_K=top_k, CHECK_NEG=bool(check_negative_ids),
            BLOCK_H=block_h, num_warps=4,
        )
        return out_hidden_states
    y_3d = y.reshape(T, top_k, H).float()
    w_3d = topk_weights.reshape(T, top_k, 1).float()
    if check_negative_ids:
        y_3d = torch.where(topk_ids.reshape(T, top_k, 1) >= 0, y_3d * w_3d, 0.0)
    else:
        y_3d = y_3d * w_3d
    out_hidden_states.copy_(y_3d.sum(dim=1).to(out_hidden_states.dtype))
    return out_hidden_states
