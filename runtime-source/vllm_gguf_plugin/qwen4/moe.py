# SPDX-License-Identifier: Apache-2.0
"""CUDA & CPU MoE execution for Qwen4-Exp ITQ (`itq-moe`) experts and BF16 dense MLP compensators.

Supports Qwen4-35B-A3B (`E=256, K=8, D=2048, I=512`) Chimachima kaiPTQ checkpoints:
  - Blackwell / Ampere BF16 fused SwiGLU ITQ dispatch (`itq_moe_qwen4_post_swiglu_prep` +
    `itq_moe_qwen4_post_combine`) with L2-aware chunked prefill & split-K decode GEMV.
  - Portable fallback (`ITQExpertStage.run` + SwiGLU) for Turing FP16 / non-fused / CPU.
  - Dense BF16 low-rank MoE compensators (`kaillm.inkling.comp` v1: `blk.<il>.ffn_comp_{a,b}.weight`)
    via `inkling.comp.LayerCompensator`, usable on both `Qwen4ITQExperts` and stock `RoutedExperts`.
"""

from __future__ import annotations

import os
import re
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from ..inkling import blackwell
from ..inkling.iq_cuda import build_grouped_tiles_small
from ..inkling.itq_moe import DECODE_ROWS, ITQExpertStage, _check, _default_prefill_mode, _lib
from .runtime_patches import _consolidate_router_logits_batch_top_e, _is_true_decode_pass


_DEV_CAP_CACHE: dict[int, tuple[int, int]] = {}


def _resolve_itq_prefill_mode(dev: torch.device) -> str:
    """Resolve and normalize the effective ITQ MoE prefill kernel mode for `dev`."""
    mode = _default_prefill_mode(dev).strip().lower()
    if mode in ("mxfp4", "fp4", "fp4_row", "nvfp4", "nvfp4_row"):
        mode = "mxfp4_row"
    elif mode in ("int4", "i4", "i4_row"):
        mode = "int4_row"
    idx = dev.index if dev.index is not None else -1
    cap = _DEV_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(dev)
        _DEV_CAP_CACHE[idx] = cap
    if mode == "mxfp4_row" and cap < (10, 0):
        mode = "fp8_row" if cap >= (8, 9) else ("int4_row" if cap >= (8, 0) else "int8_row")
    elif mode == "int4_row":
        if cap >= (10, 0):
            mode = "mxfp4_row"
        elif cap < (8, 0) or cap >= (9, 0):
            mode = "int8_row"
    if mode in ("fp8_128", "fp8_row") and cap < (8, 9):
        mode = "int8_row" if mode == "fp8_row" else "int8_128"
    return mode


def _qwen4_itq_gemv(
    st: ITQExpertStage,
    xq: torch.Tensor,
    xs: torch.Tensor,
    rows_act: int,
    ids32: torch.Tensor,
    R: int,
    act_div: int,
    dev: torch.device,
    stream: int,
    grouped_tiles: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Tuned ITQ GEMV dispatcher for Qwen4-Exp shapes."""
    from ..inkling import itq_moe_fast

    flib = itq_moe_fast.library(dev)
    y = torch.empty((R, st.m), dtype=torch.float32, device=dev)
    t4, t2 = st.tables.get(4), st.tables.get(2)
    t4p = None if t4 is None else t4.data_ptr()
    t2p = None if t2 is None else t2.data_ptr()

    if grouped_tiles is not None:
        bm_g, perm32, t0, t1, te = grouped_tiles
        if bm_g == 16:
            fn_g = flib.itq_moe_gemv_grouped_mma
            fn_nm = "gemv_grouped_mma"
        elif bm_g == 8:
            fn_g = flib.itq_moe_gemv_grouped_bm8
            fn_nm = "gemv_grouped_bm8"
        else:
            fn_g = flib.itq_moe_gemv_grouped
            fn_nm = "gemv_grouped"
        _check(
            fn_g(
                st.words.data_ptr(), st.woff.data_ptr(), st.fmt.data_ptr(), st.wscale.data_ptr(),
                perm32.data_ptr(), t0.data_ptr(), t1.data_ptr(), te.data_ptr(), int(te.shape[0]), act_div,
                t4p, t2p, xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), st.m, st.n, stream,
            ),
            fn_nm,
        )
        return y

    if R <= 8 and st.n >= 1024:
        _check(
            flib.itq_moe_gemv_sk4(
                st.words.data_ptr(), st.woff.data_ptr(), st.fmt.data_ptr(),
                st.wscale.data_ptr(), ids32.data_ptr(), R, act_div, t4p, t2p,
                xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), st.m, st.n, stream,
            ),
            "gemv_sk4",
        )
        return y
    if R <= 32:
        _check(
            flib.itq_moe_gemv_sk2(
                st.words.data_ptr(), st.woff.data_ptr(), st.fmt.data_ptr(),
                st.wscale.data_ptr(), ids32.data_ptr(), R, act_div, t4p, t2p,
                xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), st.m, st.n, stream,
            ),
            "gemv_sk2",
        )
        return y

    # Higher-bit (V2-heavy, >=2.5 bpw) stages benefit from grouped BM=8 at R >= 256.
    v2_heavy = getattr(st, "_qwen4_v2_heavy", None)
    if v2_heavy is None:
        v2_heavy = sum(1 for v in st.V_host if v == 2) * 2 >= len(st.V_host)
        st._qwen4_v2_heavy = v2_heavy
    if (v2_heavy or os.environ.get("KAILLM_ITQ_V4_BM8", "0") == "1") and R >= 256 and st.E <= 256:
        perm32, t0, t1, te = build_grouped_tiles_small(ids32, R, st.E, 8)
        _check(
            flib.itq_moe_gemv_grouped_bm8(
                st.words.data_ptr(), st.woff.data_ptr(), st.fmt.data_ptr(), st.wscale.data_ptr(),
                perm32.data_ptr(), t0.data_ptr(), t1.data_ptr(), te.data_ptr(), int(te.shape[0]), act_div,
                t4p, t2p, xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), st.m, st.n, stream,
            ),
            "gemv_grouped_bm8",
        )
        return y

    _check(
        flib.itq_moe_gemv_all_fast(
            st.words.data_ptr(), st.woff.data_ptr(), st.fmt.data_ptr(),
            st.wscale.data_ptr(), ids32.data_ptr(), R, act_div, t4p, t2p,
            xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), st.m, st.n, 4, stream,
        ),
        "gemv_all_fast",
    )
    return y


def _qwen4_itq_prefill(
    st: ITQExpertStage,
    q_or_xr: torch.Tensor,
    xs: torch.Tensor | None,
    ids: torch.Tensor,
    shared: bool,
    mode: str,
    aligned: tuple[torch.Tensor, torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """L2-aware chunked prefill (zero torch.where allocs for int8_row/fp8_row + shared moe_align)."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
    from ..inkling.itq_moe_prefill import (
        moe_dense_bf16_fast,
        moe_dense_fp8_blk128,
        moe_dense_fp8_row,
        moe_dense_i8_blk128,
        moe_dense_i8_row,
        moe_dense_mxfp4_row,
        quantize_mxfp4_gs32,
    )

    dev = q_or_xr.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    T, k = ids.shape
    R = T * k
    if aligned is not None:
        sorted_ids, expert_ids, block_m = aligned
    else:
        route = (ids if shared else ids.reshape(-1, 1)).to(torch.int32)
        block_m = 64 if R > 4096 else (16 if R <= 512 else 32)
        sorted_ids, expert_ids, _ = moe_align_block_size(route, block_m, st.E)
    l2_mb = blackwell.l2_cache_bytes(dev) / (1024 ** 2)
    base_chunk = 64 if l2_mb >= 90.0 else (32 if l2_mb >= 40.0 else 16)
    # 4-bit decoded weight chunks are ~2x smaller than int8 w8_c -> double default chunk for 2x fewer loops!
    default_chunk = str(min(st.E, base_chunk * 2) if mode in ("mxfp4_row", "int4_row") else base_chunk)
    e_chunk = int(os.environ.get("KAILLM_ITQ_PREFILL_E_CHUNK", default_chunk))
    out = torch.empty((R, st.m), device=dev, dtype=torch.float32)
    for e0 in range(0, st.E, e_chunk):
        e1 = min(st.E, e0 + e_chunk)
        if mode == "mxfp4_row":
            w_fp4, w_mxs = st._decode_chunk_mxfp4(dev, stream, e0, e1)
            moe_dense_mxfp4_row(
                q_or_xr, xs, w_fp4, w_mxs, st.wscale[e0:e1], sorted_ids, expert_ids,
                st.m, k if shared else 1, R, block_m=block_m, out=out, e_start=e0,
            )
            continue
        if mode == "int4_row":
            from ..inkling.moe_i4_cuda import moe_dense_i4_gs64_itq

            w_i4, w_i4s = st._decode_chunk_i4_gs64(dev, stream, e0, e1)
            moe_dense_i4_gs64_itq(
                q_or_xr, xs, w_i4, w_i4s, st.wscale[e0:e1], sorted_ids, expert_ids,
                st.m, k if shared else 1, R, block_m=block_m, out=out, e_start=e0,
            )
            continue
        w8_c = st._decode_chunk_i8(dev, stream, e0, e1)
        if mode == "int8_row":
            moe_dense_i8_row(
                q_or_xr, xs, w8_c, st.wscale[e0:e1], sorted_ids, expert_ids,
                st.m, k if shared else 1, R, block_m=block_m, out=out, e_start=e0,
            )
            continue
        if mode == "fp8_row":
            moe_dense_fp8_row(
                q_or_xr, xs, w8_c, st.wscale[e0:e1], sorted_ids, expert_ids,
                st.m, k if shared else 1, R, block_m=block_m, out=out, e_start=e0,
            )
            continue
        eids_c = torch.where(
            (expert_ids >= e0) & (expert_ids < e1),
            expert_ids - e0,
            torch.full_like(expert_ids, -1),
        )
        if mode == "int8_128":
            moe_dense_i8_blk128(
                q_or_xr, xs, w8_c, st.wscale[e0:e1], sorted_ids, eids_c,
                st.m, k if shared else 1, R, block_m=block_m, out=out,
            )
        elif mode == "fp8_128":
            moe_dense_fp8_blk128(
                q_or_xr, xs, w8_c, st.wscale[e0:e1], sorted_ids, eids_c,
                st.m, k if shared else 1, R, block_m=block_m, out=out,
            )
        else:
            moe_dense_bf16_fast(
                q_or_xr, w8_c, st.wscale[e0:e1], sorted_ids, eids_c,
                st.m, k if shared else 1, R, block_m=block_m, out=out,
            )
    return out


def _qwen4_itq_prefill_combine(
    st: ITQExpertStage,
    q_or_xr: torch.Tensor,
    xs: torch.Tensor,
    ids: torch.Tensor,
    w32: torch.Tensor,
    mode: str,
    aligned: tuple[torch.Tensor, torch.Tensor, int],
) -> torch.Tensor:
    """Zero-staging down-stage: fused INT8/FP8 TC GEMM + in-register FWHT256 + sv + pos + atomic_add."""
    from ..inkling.itq_moe_prefill import (
        moe_dense_fp8_row_fwht256_combine,
        moe_dense_i8_row_fwht256_combine,
        moe_dense_mxfp4_row_fwht256_combine,
        quantize_mxfp4_gs32,
    )

    dev = q_or_xr.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    T, k = ids.shape
    R = T * k
    sorted_ids, expert_ids, block_m = aligned
    l2_mb = blackwell.l2_cache_bytes(dev) / (1024 ** 2)
    base_chunk = 64 if l2_mb >= 90.0 else (32 if l2_mb >= 40.0 else 16)
    default_chunk = str(min(st.E, base_chunk * 2) if mode in ("mxfp4_row", "int4_row") else base_chunk)
    e_chunk = int(os.environ.get("KAILLM_ITQ_PREFILL_E_CHUNK", default_chunk))
    out = torch.zeros((T, st.m), device=dev, dtype=torch.float32)
    w32_flat = w32.reshape(-1)
    if mode == "mxfp4_row":
        for e0 in range(0, st.E, e_chunk):
            e1 = min(st.E, e0 + e_chunk)
            w_fp4, w_mxs = st._decode_chunk_mxfp4(dev, stream, e0, e1)
            pos_c = None if st.pos is None else st.pos[e0:e1]
            moe_dense_mxfp4_row_fwht256_combine(
                q_or_xr, xs, w_fp4, w_mxs, st.wscale[e0:e1], st.sv, pos_c, w32_flat,
                sorted_ids, expert_ids, st.m, k, R, out=out, block_m=block_m, e_start=e0,
            )
        return out
    if mode == "int4_row":
        from ..inkling.moe_i4_cuda import moe_dense_i4_gs64_fwht256_combine

        for e0 in range(0, st.E, e_chunk):
            e1 = min(st.E, e0 + e_chunk)
            w_i4, w_i4s = st._decode_chunk_i4_gs64(dev, stream, e0, e1)
            pos_c = None if st.pos is None else st.pos[e0:e1]
            moe_dense_i4_gs64_fwht256_combine(
                q_or_xr, xs, w_i4, w_i4s, st.wscale[e0:e1], st.sv, pos_c, w32_flat,
                sorted_ids, expert_ids, st.m, k, R, out=out, block_m=block_m, e_start=e0,
            )
        return out
    fn = moe_dense_i8_row_fwht256_combine if mode == "int8_row" else moe_dense_fp8_row_fwht256_combine
    for e0 in range(0, st.E, e_chunk):
        e1 = min(st.E, e0 + e_chunk)
        w8_c = st._decode_chunk_i8(dev, stream, e0, e1)
        pos_c = None if st.pos is None else st.pos[e0:e1]
        fn(
            q_or_xr, xs, w8_c, st.wscale[e0:e1], st.sv, pos_c, w32_flat,
            sorted_ids, expert_ids, st.m, k, R, out=out, block_m=block_m, e_start=e0,
        )
    return out


def can_fuse_qwen4_itq_pair(gu, dn, k: int, dtype: torch.dtype = torch.bfloat16) -> bool:
    return (
        dtype == torch.bfloat16
        and isinstance(gu, ITQExpertStage)
        and isinstance(dn, ITQExpertStage)
        and bool(gu.present)
        and bool(dn.present)
        and not gu.nv_experts
        and not dn.nv_experts
        and 1 <= k <= 8
        and gu.m == 1024
        and gu.block_in in (128, 256)
        and gu.n % 128 == 0
        and gu.block_out == 256
        and gu.pis is None
        and gu.pass_scale is None
        and (gu.pos is None or (gu.pos.dim() == 2 and gu.pos.shape[1] == 1024 and gu.pos.is_contiguous()))
        and dn.n == 512
        and dn.block_in == 256
        and dn.m == 2048
        and dn.block_out == 256
        and dn.pis is None
        and dn.pass_scale is None
        and (dn.pos is None or (dn.pos.dim() == 2 and dn.pos.shape[1] == 2048 and dn.pos.is_contiguous()))
    )


def _should_use_grouped_tiles(R: int, batch_top_e: int, num_experts: int) -> bool:
    """Use grouped empty-expert-skipping tiles only when tokens actually share experts.

    Requires `R >= max(24, batch_top_e + (batch_top_e >> 1))` (>=1.5 rows/active-expert and
    past small-R split-K regimes) so B=1 decode (`R <= batch_top_e`, e.g. S1/S2) stays on
    fast `gemv_sk2`/`gemv_all_fast` without wasted tile-build + un-split-K GEMV overhead.
    """
    return (
        batch_top_e > 0
        and num_experts <= 256
        and R >= max(24, batch_top_e + (batch_top_e >> 1))
    )


def run_fused_qwen4_itq_pair(
    gu: ITQExpertStage,
    dn: ITQExpertStage,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    batch_top_e: int = 0,
) -> torch.Tensor:
    """Fused Qwen4 ITQ: gate_up -> (FWHT256+sv+pos+SwiGLU+su+FWHT256+quant) -> down -> (FWHT256+sv+pos+combine)."""
    from ..inkling import itq_moe_fast

    dev = x.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    lib = _lib(dev)
    flib = itq_moe_fast.library(dev)
    T, k = ids.shape
    R = T * k
    ids32 = ids.reshape(-1).to(torch.int32).contiguous()
    w32 = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.float().contiguous()
    pos_gu_ptr = None if gu.pos is None else gu.pos.data_ptr()
    pos_dn_ptr = None if dn.pos is None else dn.pos.data_ptr()

    # Stay on fused packed-weight grouped-BM8 GEMV up to R=2048 (covers B=8 K=31 top_k=8!)
    # on BOTH sm_86 and sm_120 across all prefill modes (mxfp4_row/int4_row/int8_row/fp8_row):
    # live sm_120 H7 (#451) proved all-256-expert mxfp4_row TC jumps B=8 from ~56ms to 86.6ms
    # at R=1,216 vs grouped-BM8 (51.0ms at R=960), while 4-bit TC stays dedicated to true
    # Prefill (R > 2048 -> +10..24% PP8k). Explicit `KAILLM_ITQ_PREFILL_MIN_R` or
    # `KAILLM_ITQ_MOE_DECODE_ROWS` still overrides.
    raw_min_r = os.environ.get("KAILLM_ITQ_PREFILL_MIN_R", "").strip()
    raw_dec_r = os.environ.get("KAILLM_ITQ_MOE_DECODE_ROWS", "").strip()
    prefill_mode: str | None = None
    if raw_min_r and batch_top_e <= 0:
        decode_cap = max(0, int(raw_min_r) - 1)
    elif raw_dec_r and batch_top_e <= 0:
        decode_cap = max(0, int(raw_dec_r))
    elif gu.E <= 256:
        decode_cap = max(DECODE_ROWS, 2048)
    else:
        decode_cap = max(DECODE_ROWS, 2048) if batch_top_e > 0 else DECODE_ROWS
    if R <= decode_cap:
        grouped_tiles = None
        use_itq_mma = (
            os.environ.get("KAILLM_ITQ_MMA_MOE", "1") != "0"
            and torch.cuda.get_device_capability(dev) >= (8, 0)
            and gu.E <= 256
            and R >= int(os.environ.get("KAILLM_ITQ_MMA_MIN_R", "1024"))
        )
        if use_itq_mma:
            perm32, t0, t1, te = build_grouped_tiles_small(
                ids32, R, gu.E, 16,
                max_active_experts=(batch_top_e if batch_top_e > 0 else None),
            )
            grouped_tiles = (16, perm32, t0, t1, te)
        elif _should_use_grouped_tiles(R, batch_top_e, gu.E):
            bm_g = 8 if (R >= batch_top_e * 3 or R >= 64) else 4
            perm32, t0, t1, te = build_grouped_tiles_small(
                ids32, R, gu.E, bm_g, max_active_experts=batch_top_e
            )
            grouped_tiles = (bm_g, perm32, t0, t1, te)
        else:
            grouped_min_r = int(os.environ.get("KAILLM_ITQ_GROUPED_MIN_R", "128") or "128")
            if grouped_min_r > 0 and R >= grouped_min_r and gu.E <= 256:
                perm32, t0, t1, te = build_grouped_tiles_small(ids32, R, gu.E, 8)
                grouped_tiles = (8, perm32, t0, t1, te)
        xin = x.contiguous()
        bf16 = 1 if xin.dtype == torch.bfloat16 else 0
        if xin.dtype not in (torch.bfloat16, torch.float32):
            xin, bf16 = xin.float(), 0
        xq_gu = torch.empty(T * gu.n // 4, dtype=torch.int32, device=dev)
        xs_gu = torch.empty(T * gu.n // 32, dtype=torch.float32, device=dev)
        _check(
            lib.itq_prep_rows_fast(
                xin.data_ptr(), bf16, None, gu.su.data_ptr(), xq_gu.data_ptr(),
                xs_gu.data_ptr(), T, gu.n, xin.stride(0), gu.block_in, T, stream,
            ),
            "prep_rows_fast",
        )
        y_gu = _qwen4_itq_gemv(gu, xq_gu, xs_gu, T, ids32, R, k, dev, stream, grouped_tiles=grouped_tiles)
        del xq_gu, xs_gu

        xq_dn = torch.empty(R * dn.n // 4, dtype=torch.int32, device=dev)
        xs_dn = torch.empty(R * dn.n // 32, dtype=torch.float32, device=dev)
        _check(
            flib.itq_moe_qwen4_post_swiglu_prep(
                y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(),
                dn.su.data_ptr(), xq_dn.data_ptr(), xs_dn.data_ptr(), R, 0, stream,
            ),
            "qwen4_post_swiglu_prep_dec",
        )
        del y_gu
        y_dn = _qwen4_itq_gemv(dn, xq_dn, xs_dn, R, ids32, R, 1, dev, stream, grouped_tiles=grouped_tiles)
        del xq_dn, xs_dn
    else:
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

        mode = prefill_mode if prefill_mode is not None else _resolve_itq_prefill_mode(dev)
        block_m = 64 if R > 4096 else (16 if R <= 512 else 32)
        sorted_ids, expert_ids, _ = moe_align_block_size(ids.to(torch.int32), block_m, gu.E)
        aligned = (sorted_ids, expert_ids, block_m)
        xin = x.contiguous()
        bf16 = 1 if xin.dtype == torch.bfloat16 else 0
        if xin.dtype not in (torch.bfloat16, torch.float32):
            xin, bf16 = xin.float(), 0
        if mode == "mxfp4_row":
            from ..inkling.itq_moe_prefill import quantize_mxfp4_gs32

            xr_gu = torch.empty((T, gu.n), dtype=torch.bfloat16, device=dev)
            _check(
                lib.itq_prep_fast_bf16(
                    xin.data_ptr(), bf16, None, gu.su.data_ptr(), xr_gu.data_ptr(),
                    T, gu.n, xin.stride(0), gu.block_in, stream,
                ),
                "prep_fast_bf16_mxfp4",
            )
            xq_gu, xs_gu = quantize_mxfp4_gs32(xr_gu)
            del xr_gu
            y_gu = _qwen4_itq_prefill(gu, xq_gu, xs_gu, ids, True, "mxfp4_row", aligned=aligned)
            del xq_gu, xs_gu
            # Single-pass SwiGLU + FWHT256 + MXFP4 gs=32 (out_mode=5, zero xr_dn BF16 staging!)
            xq_dn = torch.empty((R, dn.n // 2), dtype=torch.uint8, device=dev)
            xs_dn = torch.empty((R, dn.n // 32), dtype=torch.uint8, device=dev)
            _check(
                flib.itq_moe_qwen4_post_swiglu_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(),
                    dn.su.data_ptr(), xq_dn.data_ptr(), xs_dn.data_ptr(), R, 5, stream,
                ),
                "qwen4_post_swiglu_prep_mxfp4",
            )
            del y_gu
            if os.environ.get("KAILLM_ITQ_FUSED_COMBINE", "0") == "1" and dn.block_out == 256 and dn.m % 256 == 0:
                out = _qwen4_itq_prefill_combine(dn, xq_dn, xs_dn, ids, w32, "mxfp4_row", aligned)
                del xq_dn, xs_dn
                return out
            y_dn = _qwen4_itq_prefill(dn, xq_dn, xs_dn, ids, False, "mxfp4_row", aligned=aligned)
            del xq_dn, xs_dn
        elif mode == "int4_row":
            from ..inkling.moe_i4_cuda import quantize_i4_gs64

            xr_gu = torch.empty((T, gu.n), dtype=torch.bfloat16, device=dev)
            _check(
                lib.itq_prep_fast_bf16(
                    xin.data_ptr(), bf16, None, gu.su.data_ptr(), xr_gu.data_ptr(),
                    T, gu.n, xin.stride(0), gu.block_in, stream,
                ),
                "prep_fast_bf16_int4",
            )
            xq_gu, xs_gu = quantize_i4_gs64(xr_gu)
            del xr_gu
            y_gu = _qwen4_itq_prefill(gu, xq_gu, xs_gu, ids, True, "int4_row", aligned=aligned)
            del xq_gu, xs_gu
            # Single-pass SwiGLU + FWHT256 + INT4 gs=64 (out_mode=4, zero xr_dn BF16 staging!)
            xq_dn = torch.empty((R, dn.n // 8), dtype=torch.int32, device=dev)
            xs_dn = torch.empty((R, dn.n // 64), dtype=torch.float32, device=dev)
            _check(
                flib.itq_moe_qwen4_post_swiglu_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(),
                    dn.su.data_ptr(), xq_dn.data_ptr(), xs_dn.data_ptr(), R, 4, stream,
                ),
                "qwen4_post_swiglu_prep_int4",
            )
            del y_gu
            if os.environ.get("KAILLM_ITQ_FUSED_COMBINE", "0") == "1" and dn.block_out == 256 and dn.m % 256 == 0:
                out = _qwen4_itq_prefill_combine(dn, xq_dn, xs_dn, ids, w32, "int4_row", aligned)
                del xq_dn, xs_dn
                return out
            y_dn = _qwen4_itq_prefill(dn, xq_dn, xs_dn, ids, False, "int4_row", aligned=aligned)
            del xq_dn, xs_dn
        elif mode == "int8_128":
            xq_gu = torch.empty((T, gu.n), dtype=torch.int8, device=dev)
            xs_gu = torch.empty((T, gu.n // 128), dtype=torch.float32, device=dev)
            _check(
                lib.itq_prep_blk128_i8(
                    xin.data_ptr(), bf16, None, gu.su.data_ptr(), xq_gu.data_ptr(),
                    xs_gu.data_ptr(), T, gu.n, xin.stride(0), gu.block_in, stream,
                ),
                "prep_blk128_i8",
            )
            y_gu = _qwen4_itq_prefill(gu, xq_gu, xs_gu, ids, True, "int8_128", aligned=aligned)
            del xq_gu, xs_gu
            xq_dn = torch.empty((R, dn.n), dtype=torch.int8, device=dev)
            xs_dn = torch.empty((R, dn.n // 128), dtype=torch.float32, device=dev)
            _check(
                flib.itq_moe_qwen4_post_swiglu_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(),
                    dn.su.data_ptr(), xq_dn.data_ptr(), xs_dn.data_ptr(), R, 1, stream,
                ),
                "qwen4_post_swiglu_prep_i8",
            )
            del y_gu
            y_dn = _qwen4_itq_prefill(dn, xq_dn, xs_dn, ids, False, "int8_128", aligned=aligned)
            del xq_dn, xs_dn
        elif mode == "int8_row":
            from ..inkling.moe_triton import quantize_i8_rowwise

            xr_gu = torch.empty((T, gu.n), dtype=torch.bfloat16, device=dev)
            _check(
                lib.itq_prep_fast_bf16(
                    xin.data_ptr(), bf16, None, gu.su.data_ptr(), xr_gu.data_ptr(),
                    T, gu.n, xin.stride(0), gu.block_in, stream,
                ),
                "prep_fast_bf16_i8row",
            )
            xq_gu, xs_gu = quantize_i8_rowwise(xr_gu)
            del xr_gu
            y_gu = _qwen4_itq_prefill(gu, xq_gu, xs_gu, ids, True, "int8_row", aligned=aligned)
            del xq_gu, xs_gu
            # Fused single-pass FWHT256 + SwiGLU + FWHT256 + per-row INT8 (zero 64 MiB BF16 staging!)
            xq_dn = torch.empty((R, dn.n), dtype=torch.int8, device=dev)
            xs_dn = torch.empty((R,), dtype=torch.float32, device=dev)
            _check(
                flib.itq_moe_qwen4_post_swiglu_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(),
                    dn.su.data_ptr(), xq_dn.data_ptr(), xs_dn.data_ptr(), R, 3, stream,
                ),
                "qwen4_post_swiglu_prep_i8row",
            )
            del y_gu
            if os.environ.get("KAILLM_ITQ_FUSED_COMBINE", "0") == "1" and dn.block_out == 256 and dn.m % 256 == 0:
                out = _qwen4_itq_prefill_combine(dn, xq_dn, xs_dn, ids, w32, "int8_row", aligned)
                del xq_dn, xs_dn
                return out
            y_dn = _qwen4_itq_prefill(dn, xq_dn, xs_dn, ids, False, "int8_row", aligned=aligned)
            del xq_dn, xs_dn
        elif mode in ("fp8_128", "fp8_row"):
            from ..inkling.moe_triton import quantize_fp8_blk128, quantize_fp8_rowwise

            qfn = quantize_fp8_rowwise if mode == "fp8_row" else quantize_fp8_blk128
            xr_gu = torch.empty((T, gu.n), dtype=torch.bfloat16, device=dev)
            _check(
                lib.itq_prep_fast_bf16(
                    xin.data_ptr(), bf16, None, gu.su.data_ptr(), xr_gu.data_ptr(),
                    T, gu.n, xin.stride(0), gu.block_in, stream,
                ),
                "prep_fast_bf16_fp8",
            )
            xq_gu, xs_gu = qfn(xr_gu)
            del xr_gu
            y_gu = _qwen4_itq_prefill(gu, xq_gu, xs_gu, ids, True, mode, aligned=aligned)
            del xq_gu, xs_gu
            xr_dn = torch.empty((R, dn.n), dtype=torch.bfloat16, device=dev)
            _check(
                flib.itq_moe_qwen4_post_swiglu_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(),
                    dn.su.data_ptr(), xr_dn.data_ptr(), None, R, 2, stream,
                ),
                "qwen4_post_swiglu_prep_bf16_fp8",
            )
            del y_gu
            xq_dn, xs_dn = qfn(xr_dn)
            del xr_dn
            if mode == "fp8_row" and os.environ.get("KAILLM_ITQ_FUSED_COMBINE", "0") == "1" and dn.block_out == 256 and dn.m % 256 == 0:
                out = _qwen4_itq_prefill_combine(dn, xq_dn, xs_dn, ids, w32, "fp8_row", aligned)
                del xq_dn, xs_dn
                return out
            y_dn = _qwen4_itq_prefill(dn, xq_dn, xs_dn, ids, False, mode, aligned=aligned)
            del xq_dn, xs_dn
        else:
            xr_gu = torch.empty((T, gu.n), dtype=torch.bfloat16, device=dev)
            _check(
                lib.itq_prep_fast_bf16(
                    xin.data_ptr(), bf16, None, gu.su.data_ptr(), xr_gu.data_ptr(),
                    T, gu.n, xin.stride(0), gu.block_in, stream,
                ),
                "prep_fast_bf16",
            )
            y_gu = _qwen4_itq_prefill(gu, xr_gu, None, ids, True, "bf16", aligned=aligned)
            del xr_gu
            xr_dn = torch.empty((R, dn.n), dtype=torch.bfloat16, device=dev)
            _check(
                flib.itq_moe_qwen4_post_swiglu_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(),
                    dn.su.data_ptr(), xr_dn.data_ptr(), None, R, 2, stream,
                ),
                "qwen4_post_swiglu_prep_bf16",
            )
            del y_gu
            y_dn = _qwen4_itq_prefill(dn, xr_dn, None, ids, False, "bf16", aligned=aligned)
            del xr_dn

    out = torch.empty((T, dn.m), dtype=torch.float32, device=dev)
    _check(
        flib.itq_moe_qwen4_post_combine(
            y_dn.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, ids32.data_ptr(),
            w32.data_ptr(), out.data_ptr(), T, k, stream,
        ),
        "qwen4_post_combine",
    )
    return out


def _apply_swiglu(h: torch.Tensor, inter: int, out_dtype: torch.dtype) -> torch.Tensor:
    if (
        h.is_cuda
        and h.shape[-1] == 2 * inter
        and h.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "silu_and_mul")
    ):
        h = h.contiguous()
        out = torch.empty((h.shape[0], inter), dtype=h.dtype, device=h.device)
        torch.ops._C.silu_and_mul(out, h)
        return out if out.dtype == out_dtype else out.to(out_dtype)
    g = h[:, :inter]
    u = h[:, inter:]
    return (F.silu(g) * u).to(out_dtype)


class Qwen4ITQExperts(nn.Module):
    """Routed experts block for Qwen4-Exp ITQ (`itq-moe`) + optional BF16 compensators."""

    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        gate: nn.Module,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.E = int(num_experts)
        self.top_k = int(top_k)
        self.D = int(hidden_size)
        self.I = int(intermediate_size)
        self.renormalize = bool(renormalize)
        self.gate = gate
        self.prefix = prefix
        self.moe_config = SimpleNamespace(skip_final_all_reduce=False)

        self.itq_gate_up: ITQExpertStage | None = None
        self.itq_down: ITQExpertStage | None = None
        self.comp = None
        # Optional decode-only dynamic expert pruning & batch top-E consolidation hooks
        self._kaillm_prune_fn = None
        self._kaillm_prune_max_tokens: int = 0
        self._kaillm_skip_decode_max_tokens: int = 0
        self._kaillm_batch_top_e: int = 0
        self._kaillm_batch_top_e_max_tokens: int = 0

    def _route_logits(
        self, logits: torch.Tensor, active_batch_top_e: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if active_batch_top_e > 0:
            logits = _consolidate_router_logits_batch_top_e(
                logits, active_batch_top_e, self.top_k
            )
        if (
            logits.is_cuda
            and logits.ndim == 2
            and logits.shape[1] == self.E
            and (self.E & (self.E - 1)) == 0
            and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and hasattr(torch.ops, "_moe_C")
            and hasattr(torch.ops._moe_C, "topk_softmax")
        ):
            T = logits.shape[0]
            dev = logits.device
            topk_weights = torch.empty((T, self.top_k), dtype=torch.float32, device=dev)
            topk_ids = torch.empty((T, self.top_k), dtype=torch.int32, device=dev)
            token_expert_indices = torch.empty((T, self.top_k), dtype=torch.int32, device=dev)
            torch.ops._moe_C.topk_softmax(
                topk_weights, topk_ids, token_expert_indices,
                logits.contiguous(), self.renormalize, None, None,
            )
            return topk_weights, topk_ids
        probs = torch.softmax(logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(probs, self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_weights.contiguous(), topk_ids.to(torch.int32).contiguous()

    def _route(
        self, hidden_states: torch.Tensor, active_batch_top_e: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.gate(hidden_states)
        logits = out[0] if isinstance(out, tuple) else out
        return self._route_logits(logits, active_batch_top_e=active_batch_top_e)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return torch.empty_like(hidden_states)
        skip_max = int(getattr(self, "_kaillm_skip_decode_max_tokens", 0) or 0)
        if skip_max > 0 and _is_true_decode_pass(hidden_states.shape[0], skip_max):
            out = torch.zeros_like(hidden_states)
            if self.comp is not None:
                out = self.comp(out.float(), hidden_states.float(), 0).to(hidden_states.dtype)
            return out
        bte_req = int(getattr(self, "_kaillm_batch_top_e", 0) or 0)
        bte_max = int(getattr(self, "_kaillm_batch_top_e_max_tokens", 0) or 0)
        active_bte = (
            max(int(self.top_k), bte_req)
            if (bte_req > 0 and _is_true_decode_pass(hidden_states.shape[0], bte_max))
            else 0
        )
        if router_logits is None:
            topk_weights, topk_ids = self._route(hidden_states, active_batch_top_e=active_bte)
        elif router_logits.shape[-1] == self.E and self.E != self.D:
            topk_weights, topk_ids = self._route_logits(router_logits, active_batch_top_e=active_bte)
        else:
            topk_weights, topk_ids = self._route(router_logits, active_batch_top_e=active_bte)
        prune_fn = getattr(self, "_kaillm_prune_fn", None)
        prune_max = int(getattr(self, "_kaillm_prune_max_tokens", 0) or 0)
        if (
            prune_fn is not None
            and prune_max > 0
            and _is_true_decode_pass(hidden_states.shape[0], prune_max)
            and hidden_states.shape[0] * int(topk_ids.shape[1]) <= DECODE_ROWS
        ):
            topk_weights, topk_ids = prune_fn(topk_weights, topk_ids)
        gu = self.itq_gate_up
        dn = self.itq_down
        if gu is None or dn is None:
            raise RuntimeError(f"{self.prefix}: ITQ expert stages were not loaded")
        if (
            hidden_states.is_cuda
            and not blackwell.is_turing(hidden_states)
            and blackwell.enabled(hidden_states)
            and can_fuse_qwen4_itq_pair(gu, dn, int(topk_ids.shape[1]), hidden_states.dtype)
        ):
            out = run_fused_qwen4_itq_pair(
                gu, dn, hidden_states, topk_ids, topk_weights, batch_top_e=active_bte
            )
        else:
            T = hidden_states.shape[0]
            k_act = int(topk_ids.shape[1])
            safe_ids = topk_ids.clamp(min=0)
            h = gu.run(hidden_states, safe_ids, shared=True)
            act = _apply_swiglu(h, self.I, hidden_states.dtype)
            y = dn.run(act, safe_ids, shared=False)
            w_eff = torch.where(topk_ids >= 0, topk_weights, torch.zeros_like(topk_weights))
            out = (y.view(T, k_act, self.D) * w_eff.unsqueeze(-1)).sum(dim=1)
        if self.comp is not None:
            out = self.comp(out, hidden_states.float(), 0)
        return out.to(hidden_states.dtype)


def _attach_routed_compensator(experts_mod: nn.Module, comp) -> None:
    """Wrap a non-ITQ `RoutedExperts` / `FusedMoE` module to add dense MLP compensator output."""
    if isinstance(experts_mod, Qwen4ITQExperts):
        experts_mod.comp = comp
        return
    experts_mod._kaillm_comp = comp
    if getattr(experts_mod, "_kaillm_comp_wrapped", False):
        return
    orig_forward = experts_mod.forward

    def _forward_with_comp(hidden_states: torch.Tensor, *args, **kwargs):
        out = orig_forward(hidden_states, *args, **kwargs)
        c = getattr(experts_mod, "_kaillm_comp", None)
        if c is not None and hidden_states.shape[0] > 0:
            if isinstance(out, tuple):
                routed = out[1]
                if routed is not None:
                    routed = c(routed.float(), hidden_states.float(), 0).to(routed.dtype)
                    out = (out[0], routed, *out[2:])
            else:
                out = c(out.float(), hidden_states.float(), 0).to(out.dtype)
        return out

    experts_mod.forward = _forward_with_comp
    experts_mod._kaillm_comp_wrapped = True


def load_qwen4_itq_and_comp(model: nn.Module, device: torch.device) -> tuple[int, int]:
    """Attach ITQExpertStage (from yaqa.manifest) and optional BF16 compensators to Qwen4 layers."""
    import gguf

    from ..inkling.comp import LayerCompensator, read_compensators
    from ..inkling.itq_moe import ITQExpertStage
    from ..weight_utils import _evict_gguf_reader_pages
    from ..yaqa_gguf import load_yaqa_components, read_yaqa_manifest

    paths = getattr(model, "gguf_paths", []) or []
    if not paths:
        return 0, 0

    layers = model.model.layers
    from ..weight_utils import open_fast_gguf_reader

    n_itq = 0
    for path in paths:
        reader = open_fast_gguf_reader(path)
        try:
            manifest = read_yaqa_manifest(reader)
            for name, desc in manifest.items():
                if desc.get("codec") != "itq-moe":
                    continue
                m = re.match(r"blk\.(\d+)\.ffn_(gate_up|down)_exps\.weight$", name)
                if m is None:
                    raise ValueError(f"Unsupported Qwen4 itq-moe tensor name: {name}")
                layer_idx = int(m.group(1))
                if layer_idx >= len(layers):
                    continue
                mlp_mod = getattr(layers[layer_idx], "mlp", None)
                if mlp_mod is None or not hasattr(mlp_mod, "experts"):
                    # Pipeline-parallel non-local rank (PPMissingLayer): skip without loading.
                    continue
                ex = mlp_mod.experts
                if not isinstance(ex, Qwen4ITQExperts):
                    raise RuntimeError(
                        f"Layer {layer_idx} has itq-moe weights but mlp.experts is {type(ex).__name__}"
                    )
                part = m.group(2)
                stage = ITQExpertStage(desc, load_yaqa_components(reader, desc), device)
                if part == "gate_up":
                    ex.itq_gate_up = stage
                else:
                    ex.itq_down = stage
                n_itq += 1
        finally:
            _evict_gguf_reader_pages(reader, str(path))
            del reader

    # Validate every Qwen4ITQExperts layer received both stages.
    for idx, layer in enumerate(layers):
        ex = getattr(getattr(layer, "mlp", None), "experts", None)
        if isinstance(ex, Qwen4ITQExperts) and (ex.itq_gate_up is None or ex.itq_down is None):
            raise ValueError(f"Qwen4 layer {idx} is missing ITQ expert stages")

    c = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    comp_parts = read_compensators(paths, int(c.hidden_size), int(c.num_hidden_layers), 0, 0, 1)
    n_comp = 0
    if comp_parts:
        for il, parts in comp_parts.items():
            if il < len(layers):
                mlp_mod = getattr(layers[il], "mlp", None)
                if mlp_mod is None or not hasattr(mlp_mod, "experts"):
                    continue
                _attach_routed_compensator(mlp_mod.experts, LayerCompensator(parts, device))
                n_comp += 1

    return n_itq, n_comp
