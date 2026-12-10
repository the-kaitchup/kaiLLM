# SPDX-License-Identifier: Apache-2.0
"""Prompt-path and multi-row Triton/Inductor warmup for Inkling 2 Mini.

When ``--kv-cache-memory-bytes`` is given explicitly, vLLM skips memory profiling
and only captures decode CUDA/HIP graphs (T <= max_num_seqs). Without warming the
prefill, checkpoint, attention, MoE epilogue, and grouped-MoE Triton kernels plus
dynamic T > 1 / T > 64 Inductor shapes, the first prompt or first multi-request
batch stalls mid-request compiling kernels.
"""

from __future__ import annotations

import logging
import math
import os
from types import SimpleNamespace

import torch

logger = logging.getLogger(__name__)


def _warm_conv_prefill(
    device: torch.device,
    act_dtype: torch.dtype,
    hidden: int,
    hkv: int,
    hd: int,
) -> None:
    from . import triton_conv as tc
    try:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        dim_first = is_conv_state_dim_first()
    except Exception:
        dim_first = False

    n_conv = 4
    kvd = hkv * hd
    total_c = 2 * kvd + 2 * hidden
    if dim_first:
        states = torch.zeros((4, total_c, n_conv - 1), dtype=act_dtype, device=device)
    else:
        # Match vLLM's CUDA short-conv cache layout: [slots, n_conv - 1, channels] transposed -> stride_sc == 1.
        states = torch.zeros((4, n_conv - 1, total_c), dtype=act_dtype, device=device).transpose(-1, -2)

    for T in (16, 17):
        start = torch.tensor([0], dtype=torch.int64, device=device)
        qlen = torch.tensor([T], dtype=torch.int64, device=device)
        sidx = torch.tensor([1], dtype=torch.int64, device=device)
        init = torch.tensor([False], dtype=torch.bool, device=device)
        tok_lp = torch.arange(T, dtype=torch.int32, device=device)
        tok_sidx = torch.ones((T,), dtype=torch.int64, device=device)
        tok_init = torch.zeros((T,), dtype=torch.bool, device=device)

        # K/V dynamic short-convs (C=Hkv*hd, CH=hd, HAS_DYN=True, HAS_RES=False)
        x_kv = torch.zeros((T, kvd), dtype=act_dtype, device=device)
        w_kv = torch.zeros((kvd, n_conv), dtype=torch.float32, device=device)
        dyn_kv = torch.zeros((T, hkv * n_conv), dtype=act_dtype, device=device)
        for off in (0, kvd):
            for odt in (act_dtype, torch.float32):
                tc.conv_prefill(
                    states, x_kv, w_kv, off, start, qlen, sidx, init,
                    tok_lp, tok_sidx, tok_init, T,
                    dynamic=dyn_kv, n_heads=hkv, out_dtype=odt, residual=None,
                )

        # Attention-output and FFN-output short-convs (C=hidden, CH=hidden, HAS_DYN=False)
        x_h = torch.zeros((T, hidden), dtype=act_dtype, device=device)
        w_h = torch.zeros((hidden, n_conv), dtype=torch.float32, device=device)
        res_h = torch.zeros((T, hidden), dtype=torch.float32, device=device)
        for use_res, odt in ((False, act_dtype), (False, torch.float32), (True, torch.float32)):
            tc.conv_prefill(
                states, x_h, w_h, 2 * kvd, start, qlen, sidx, init,
                tok_lp, tok_sidx, tok_init, T,
                dynamic=None, n_heads=1, out_dtype=odt,
                residual=res_h if use_res else None,
            )

    # Prefix-cache in-step checkpoint and reserved-state kernels
    T = 16
    x_kv = torch.zeros((T, kvd), dtype=act_dtype, device=device)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=device)
    offs = torch.tensor([16], dtype=torch.int32, device=device)
    dst = torch.tensor([1], dtype=torch.int32, device=device)
    rows = torch.tensor([0], dtype=torch.int32, device=device)
    for req_rows in (None, rows):
        ckpt = SimpleNamespace(
            checkpoint_offsets=offs, state_indices=dst, request_rows=req_rows,
        )
        tc.conv_checkpoint(states, x_kv, 0, ckpt, qsl)

    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([T], dtype=torch.int32, device=device)
    tc.conv_reserved_states(states, x_kv, 0, bt, qsl, seq_lens, 16, 1)


def _warm_triton_epilogue(
    device: torch.device,
    act_dtype: torch.dtype,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
) -> None:
    from . import blackwell, triton_glue

    if not blackwell.enabled(torch.empty(1, device=device)):
        return
    scale = torch.ones((num_experts,), dtype=torch.float32, device=device)
    # Cover both T/R divisible by 16 and not divisible by 16 (Triton divisibility specialization).
    for T in (3, 4, 16):
        R = T * top_k
        ids = torch.zeros((T, top_k), dtype=torch.int32, device=device)
        weights = torch.ones((T, top_k), dtype=torch.float32, device=device)
        gu = torch.zeros((R, 2 * inter), dtype=torch.float32, device=device)
        for sc in (None, scale):
            for lb in (0.0, 0.05):
                for odt in (act_dtype, torch.float32):
                    triton_glue.gate_up_epilogue_fused(gu, sc, ids, inter, 1.0, lb, odt)
        dn = torch.zeros((R, hidden), dtype=torch.float32, device=device)
        for sc in (None, scale):
            for odt in (torch.float32, act_dtype):
                triton_glue.combine_fused(dn, weights, sc, ids, odt)


def _warm_prefill_attention(
    device: torch.device,
    act_dtype: torch.dtype,
    h: int,
    hkv: int,
    hd: int,
) -> None:
    from . import blackwell, triton_attention as ta

    if act_dtype not in (torch.bfloat16, torch.float16):
        return
    probe = torch.empty(1, device=device)
    if not blackwell.enabled(probe) or os.getenv("KAILLM_INKLING_FAST_PREFILL_ATTN", "1") == "0":
        return
    rdna = blackwell.is_rocm_rdna(device)
    ampere_3090 = blackwell.is_ampere(device) and blackwell.sm_count(device) >= 80
    is_turing = blackwell.is_turing(device)
    dot_f32 = not blackwell.triton_dot_tc(device)
    one_stage = rdna or is_turing or (os.getenv("KAILLM_INKLING_REL_ATTN_STAGES") == "1")
    small_smem = ampere_3090 or is_turing
    pf_bm, pf_bn, pf_nw = (64, 32, 4) if rdna else (32, 64, 4) if small_smem else (ta.BLOCK_M, 128, 8)
    pf_stages = 1 if one_stage else 2
    pf_env = os.getenv("KAILLM_INKLING_PREFILL_ATTN_TILE")
    if pf_env:
        pf_bm, pf_bn, pf_nw, pf_stages = (int(v) for v in pf_env.split(","))

    page, extent = 16, 1024
    G = max(1, h // max(hkv, 1))
    cache = torch.zeros((4, 2 * hkv, page, hd), dtype=act_dtype, device=device)
    # Match real block_table stride (% 16 == 0, e.g. 512 pages for 8192 context).
    bt = torch.zeros((1, 512), dtype=torch.int32, device=device)
    tiles = torch.tensor([[0, 0]], dtype=torch.int32, device=device)
    scale_l2 = (1.0 / math.sqrt(hd)) * ta.LOG2E

    counts = sorted({c for c in (1, 2, 4, hkv) if 1 <= c <= hkv})
    for T in (16, 17):
        q = torch.zeros((T, h, hd), dtype=act_dtype, device=device)
        k = torch.zeros((T, hkv, hd), dtype=act_dtype, device=device)
        v = torch.zeros((T, hkv, hd), dtype=act_dtype, device=device)
        sink = torch.zeros((T, h), dtype=torch.float32, device=device)
        out = torch.empty((T, h, hd), dtype=act_dtype, device=device)
        seq_lens = torch.tensor([T], dtype=torch.int32, device=device)
        qsl = torch.tensor([0, T], dtype=torch.int32, device=device)
        for count in counts:
            P = torch.zeros((T, count * G, extent), dtype=torch.float16, device=device)
            first_vals = (0,) if count == hkv else (0, count)
            for first in first_vals:
                for win_i in (-1, 512):
                    ta._prefill_paged_exp2_kernel[(1, count)](
                        q, sink, P, cache, bt, seq_lens, qsl, tiles, out,
                        q.stride(0), q.stride(1), sink.stride(0),
                        cache.stride(0), cache.stride(1), cache.stride(2), bt.stride(0), out.stride(0), out.stride(1),
                        scale_l2, win_i, extent, first,
                        BIAS_HEADS=count * G, G=G, D=hd, PAGE=page, BLOCK_M=pf_bm, BLOCK_N=pf_bn,
                        NO_TC=dot_f32, num_warps=pf_nw, num_stages=pf_stages,
                    )
                    ta._prefill_contig_exp2_kernel[(1, count)](
                        q, k, v, sink, P, qsl, tiles, out,
                        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                        v.stride(0), v.stride(1), sink.stride(0), out.stride(0), out.stride(1),
                        scale_l2, win_i, extent, first,
                        BIAS_HEADS=count * G, G=G, D=hd, BLOCK_M=pf_bm, BLOCK_N=pf_bn,
                        NO_TC=dot_f32, num_warps=pf_nw, num_stages=pf_stages,
                    )


def _warm_moe_prefill(device: torch.device, act_dtype: torch.dtype, num_experts: int, top_k: int) -> None:
    from . import itq_moe_prefill, itq_moe_rdna, moe_triton

    if itq_moe_rdna.enabled(device):
        lib = itq_moe_rdna.library(device)
        for R_seg in (16 * top_k, 17 * top_k):
            route = torch.zeros((R_seg,), dtype=torch.int32, device=device)
            itq_moe_rdna.moe_segments(route, num_experts, lib.segment_rows)

    E, N, K = 2, 128, 128
    w = torch.zeros((E, N, K), dtype=act_dtype, device=device)
    exp_scale = torch.ones((E,), dtype=torch.float32, device=device)
    for R in (16, 24):
        x_shared = torch.zeros((max(1, R // top_k), K), dtype=act_dtype, device=device)
        x_routed = torch.zeros((R, K), dtype=act_dtype, device=device)
        perm32 = torch.arange(R, dtype=torch.int32, device=device)
        tile_row0 = torch.tensor([0], dtype=torch.int32, device=device)
        tile_row_end = torch.tensor([R], dtype=torch.int32, device=device)
        tile_expert = torch.tensor([0], dtype=torch.int32, device=device)
        for bm in (64, 128):
            for shared_x, xin in ((True, x_shared), (False, x_routed)):
                for scatter_y in (False, True):
                    for scale in (exp_scale, None):
                        moe_triton.grouped_moe_triton(
                            xin, w, perm32, tile_row0, tile_row_end, tile_expert,
                            top_k=top_k, shared_x=shared_x, x_is_sorted=False, scatter_y=scatter_y,
                            scale_per_expert=scale, bm=bm,
                        )

    # ITQ BF16 dense grouped GEMM (dense_moe_bf16_kernel): cover R % 16 == 0 and != 0,
    # top_k == 1 (down) and top_k > 1 (gate_up), and num_m_blocks > 1.
    w_i8 = torch.zeros((E, N, K), dtype=torch.int8, device=device)
    for R in (16, 24):
        x_routed = torch.zeros((R, K), dtype=act_dtype, device=device)
        for bm in (64, 128):
            sorted_ids = torch.full((2 * bm,), R, dtype=torch.int32, device=device)
            sorted_ids[:R] = torch.arange(R, dtype=torch.int32, device=device)
            expert_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
            for tk in (1, top_k):
                itq_moe_prefill.moe_dense_bf16_fast(
                    x_routed, w_i8, exp_scale, sorted_ids, expert_ids,
                    N, tk, R, block_m=bm,
                )


def _warm_glue(
    device: torch.device,
    act_dtype: torch.dtype,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    head_configs: tuple[tuple[int, int, int, int], ...],
) -> None:
    from . import glue

    if not glue.ENABLED:
        return
    # Warm dynamic T > 1 decode shape (T=4) and prefill shape (T=72 > MIX_MAX_T=64 / CONTROL_MAX_T=32).
    x4 = torch.zeros((4, hidden), dtype=torch.float32, device=device)
    w_rms = torch.ones((hidden,), dtype=torch.float32, device=device)
    glue.rms(x4, w_rms, 1e-6)
    glue.rms(x4, w_rms, 1e-6, out_dtype=act_dtype)
    glue.rms_pair(x4, w_rms, 1e-6, act_dtype)

    for h, hkv, hd, nrel in head_configs:
        att = torch.zeros((4, h, hd), dtype=torch.float32, device=device)
        gate = torch.zeros((4, h * hd), dtype=act_dtype, device=device)
        glue.gate_attn(att, gate, act_dtype)

        q = torch.zeros((4, h * hd), dtype=act_dtype, device=device)
        k = torch.zeros((4, hkv * hd), dtype=act_dtype, device=device)
        v = torch.zeros((4, hkv * hd), dtype=act_dtype, device=device)
        rel = torch.zeros((4, h * nrel), dtype=act_dtype, device=device)
        q_clip = torch.ones((h, hd), dtype=torch.float32, device=device)
        rel_clip = torch.ones((h, nrel), dtype=torch.float32, device=device)
        tau = torch.ones((4,), dtype=torch.float32, device=device)
        for full in (False, True):
            glue.post_projection(q, k, v, rel, q_clip, rel_clip, tau, 1e4, 1e4, 1e-6, h, hkv, hd, nrel, full)

    router = torch.zeros((num_experts, hidden), dtype=torch.float32, device=device)
    bias = torch.zeros((num_experts,), dtype=torch.float32, device=device)
    ids, weights = glue.route(x4, router, bias, top_k, float(top_k))
    gu = torch.zeros((4 * top_k, 2 * inter), dtype=torch.float32, device=device)
    glue.gate_up_epilogue(gu, None, ids, inter, 1.0, 0.0, act_dtype)
    dn = torch.zeros((4 * top_k, hidden), dtype=torch.float32, device=device)
    glue.combine(dn, weights, None, ids, torch.float32)

    out_itq = torch.zeros((4 * top_k, inter), dtype=act_dtype, device=device)
    pos = torch.ones((num_experts, inter), dtype=torch.float32, device=device)
    flat = ids.reshape(-1).clamp_min(0)
    glue.itq_scales(out_itq, pos, None, flat)
    glue.itq_scales(out_itq, pos, pos, flat)

    T_pf = max(glue.MIX_MAX_T, glue.CONTROL_MAX_T) + 8
    cur_pf = torch.zeros((T_pf, hidden), dtype=torch.float32, device=device)
    msg_pf = torch.zeros((T_pf, hidden), dtype=torch.float32, device=device)
    down = torch.zeros((64, 2 * hidden), dtype=torch.float32, device=device)
    gain = torch.zeros((hidden, 64), dtype=torch.float32, device=device)
    forget = torch.zeros((hidden, 64), dtype=torch.float32, device=device)
    glue.control(cur_pf, msg_pf, down, gain, forget)
    q1 = torch.zeros((1, hidden), dtype=torch.float32, device=device)
    q3 = torch.zeros((3, hidden), dtype=torch.float32, device=device)
    for n_blocks in (1, 2, 3, 4, 5):
        blocks = [cur_pf] * n_blocks
        glue.mix(blocks, cur_pf, q1)
        glue.mix(blocks, cur_pf, q3)


def warmup_inkling_kernels(
    device: torch.device,
    act_dtype: torch.dtype,
    *,
    hidden: int = 2304,
    inter: int = 1024,
    num_experts: int = 128,
    top_k: int = 8,
    head_configs: tuple[tuple[int, int, int, int], ...] = ((24, 8, 128, 16),),
) -> None:
    """Warm prompt-path and multi-row Inkling Triton/Inductor kernels ahead of serving."""
    if os.environ.get("KAILLM_INKLING_WARMUP", "1") == "0":
        return
    if device.type != "cuda":
        return
    tasks = [
        ("triton_epilogue", lambda: _warm_triton_epilogue(device, act_dtype, hidden, inter, num_experts, top_k)),
        ("moe_prefill", lambda: _warm_moe_prefill(device, act_dtype, num_experts, top_k)),
        ("glue", lambda: _warm_glue(device, act_dtype, hidden, inter, num_experts, top_k, head_configs)),
    ]
    for h, hkv, hd, _nrel in head_configs:
        tasks.append((f"conv_prefill_{hkv}x{hd}", lambda hkv=hkv, hd=hd: _warm_conv_prefill(device, act_dtype, hidden, hkv, hd)))
        tasks.append((f"prefill_attn_{h}_{hkv}x{hd}", lambda h=h, hkv=hkv, hd=hd: _warm_prefill_attention(device, act_dtype, h, hkv, hd)))
    for name, fn in tasks:
        try:
            with torch.inference_mode():
                fn()
        except Exception as exc:
            logger.warning("Inkling warmup skipped %s: %s", name, exc)
    torch.cuda.synchronize(device)


class _InklingWarmupKernel:
    """Minimal JitWarmupRegistry provider for Inkling prompt-path kernels."""

    def get_warmup_keys(self, device, act_dtype, hidden, inter, num_experts, top_k, head_configs):
        return [(device, act_dtype, hidden, inter, num_experts, top_k, head_configs)]

    def compile_many(self, compile_keys):
        for device, act_dtype, hidden, inter, num_experts, top_k, head_configs in compile_keys:
            warmup_inkling_kernels(
                device, act_dtype,
                hidden=hidden, inter=inter, num_experts=num_experts, top_k=top_k,
                head_configs=head_configs,
            )


_WARMUP_PROVIDER = _InklingWarmupKernel()


def register_inkling_warmup(model, device: torch.device) -> None:
    """Register Inkling prompt-path warmup with vLLM's active JitWarmupRegistry."""
    if os.environ.get("KAILLM_INKLING_WARMUP", "1") == "0" or device.type != "cuda":
        return
    try:
        from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    except Exception:
        return
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not layers:
        return
    layer0 = layers[0]
    act_dtype = getattr(layer0, "act_dtype", torch.bfloat16)
    ex = getattr(layer0, "experts", None)
    hidden = int(getattr(ex, "D", 2304))
    inter = int(getattr(ex, "F", 1024))
    num_experts = int(getattr(ex, "E", 128))
    top_k = int(getattr(ex, "top_k", 8))
    head_configs = tuple(sorted({
        (
            int(getattr(layer, "H", 24)),
            int(getattr(layer, "Hkv", 8)),
            int(getattr(layer, "hd", 128)),
            int(getattr(layer, "nrel", 16)),
        )
        for layer in layers
    }))
    JitWarmupRegistry.register(
        _WARMUP_PROVIDER, device, act_dtype, hidden, inter, num_experts, top_k, head_configs,
    )
