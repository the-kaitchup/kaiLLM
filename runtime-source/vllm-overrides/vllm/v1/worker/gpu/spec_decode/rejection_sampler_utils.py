# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
import os
import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.spec_decode.fly import compute_fly_entropy
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_block_argmax,
    spec_step_seed,
    tl_rand32,
)
from vllm.v1.worker.gpu.sample.watermark import philox_gumbel_block_argmax

# Persistent per-(device, max_num_reqs) rolling 128-token history ring buffers
# used ONLY when LOSSY_MODE=True (--trust-me-bro 2/3) to prevent n-gram loops.
_LOSSY_HIST_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_lossy_hist(device: torch.device, max_num_reqs: int) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, int(max_num_reqs))
    buf = _LOSSY_HIST_CACHE.get(key)
    if buf is None:
        hist = torch.full((max_num_reqs, 128), -1, dtype=torch.int32, device=device)
        last_pos = torch.full((max_num_reqs,), -1, dtype=torch.int64, device=device)
        buf = (hist, last_pos)
        _LOSSY_HIST_CACHE[key] = buf
    return buf


@triton.jit
def _compute_max_and_sumexp(logits):
    max = tl.max(logits, axis=0)
    sumexp = tl.where(
        max > float("-inf"),
        tl.sum(tl.exp(logits - max)),
        0.0,
    )
    return max, sumexp


@triton.jit
def _compute_global_logsumexp(
    local_max_ptr,
    local_max_stride,
    local_sumexp_ptr,
    local_sumexp_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    maxes = tl.load(
        local_max_ptr + logit_idx * local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    sumexps = tl.load(
        local_sumexp_ptr + logit_idx * local_sumexp_stride + blocks,
        mask=blocks_mask,
        other=0.0,
    )
    global_max = tl.max(maxes, axis=0)
    global_lse = global_max + tl.log(tl.sum(sumexps * tl.exp(maxes - global_max)))
    return global_lse


@triton.jit
def _compute_global_residual_mass(
    local_residual_mass_ptr,
    local_residual_mass_stride,
    prefix_joint_ratio,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_token,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    if HAS_DRAFT_LOGITS:
        blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
        mask = blocks < vocab_num_blocks
        partials = tl.load(
            local_residual_mass_ptr + logit_idx * local_residual_mass_stride + blocks,
            mask=mask,
            other=0.0,
        )
        return tl.sum(partials, axis=0)
    else:
        # One-hot draft. M_s is a point mass at this draft token
        # so the residual mass reduces to the closed form:
        #   p * (1 - M_b(draft_token)).
        target_lse = _compute_global_logsumexp(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            logit_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        target_logit = tl.load(
            target_logits_ptr + logit_idx * target_logits_stride + draft_token,
        ).to(tl.float32)
        m_b = tl.exp(target_logit - target_lse)
        return prefix_joint_ratio * (1.0 - m_b)


@triton.jit
def _compute_global_target_max(
    target_local_max_ptr,
    target_local_max_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    local_max = tl.load(
        target_local_max_ptr + logit_idx * target_local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    local_max = tl.where(local_max != local_max, float("-inf"), local_max)
    return tl.max(local_max, axis=0)


@triton.jit
def _compute_global_target_argmax(
    target_local_max_ptr,
    target_local_max_stride,
    target_local_argmax_ptr,
    target_local_argmax_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    local_max = tl.load(
        target_local_max_ptr + logit_idx * target_local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    # See _insert_resampled_kernel: NaN breaks tl.argmax index bounds.
    local_max = tl.where(local_max != local_max, float("-inf"), local_max)
    max_block_idx = tl.argmax(local_max, axis=0)
    return tl.load(
        target_local_argmax_ptr + logit_idx * target_local_argmax_stride + max_block_idx
    ).to(tl.int64)


@triton.jit
def _compute_global_logprobs_and_logsumexp(
    token,
    mask,
    logit_idx,
    req_state_idx,
    draft_step,
    temp,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    target_logit = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + token,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)
    target_lse = _compute_global_logsumexp(
        target_local_max_ptr,
        target_local_max_stride,
        target_local_sumexp_ptr,
        target_local_sumexp_stride,
        logit_idx,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS,
    )
    target_log_prob = target_logit - target_lse
    if HAS_DRAFT_LOGITS:
        # draft_logits is stored pre-temperature, so apply scale first.
        draft_logit = (
            tl.load(
                draft_logits_ptr
                + req_state_idx * draft_logits_stride_0
                + draft_step * draft_logits_stride_1
                + token,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            / temp
        )
        draft_lse = _compute_global_logsumexp(
            draft_local_max_ptr,
            draft_local_max_stride,
            draft_local_sumexp_ptr,
            draft_local_sumexp_stride,
            logit_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        draft_log_prob = draft_logit - draft_lse
    else:
        # One-hot draft: q(token) = 1, log_q = 0.
        draft_log_prob = 0.0
        draft_lse = 0.0
    return target_log_prob, draft_log_prob, target_lse, draft_lse


@triton.jit
def _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):
    next_local_pos = tl.load(
        expanded_local_pos_ptr + logit_idx + 1,
        mask=logit_idx + 1 < num_logits,
        other=0,
    )
    return next_local_pos == 0


@triton.jit
def _compute_local_logits_stats_kernel(
    # [num_logits, num_blocks]
    target_local_argmax_ptr,
    target_local_argmax_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    expanded_local_pos_ptr,
    # [max_num_reqs]
    temp_ptr,
    vocab_size,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)

    if _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):
        # Max/argmax and summed exponentials are not needed.
        return

    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)

    block_idx = tl.program_id(1)
    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < vocab_size

    if temp == 0.0:
        # Greedy sampling. Only the target max/argmax are needed.
        target_logits = tl.load(
            target_logits_ptr + logit_idx * target_logits_stride + block_offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        value, idx = tl.max(target_logits, axis=0, return_indices=True)
        token_id = block_idx * BLOCK_SIZE + idx
        tl.store(
            target_local_argmax_ptr
            + logit_idx * target_local_argmax_stride
            + block_idx,
            token_id,
        )
        tl.store(
            target_local_max_ptr + logit_idx * target_local_max_stride + block_idx,
            value,
        )
    else:
        # Get local target max and summed exponentials.
        target_logits = tl.load(
            target_logits_ptr + logit_idx * target_logits_stride + block_offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        target_max, target_sumexp = _compute_max_and_sumexp(target_logits)
        tl.store(
            target_local_max_ptr + logit_idx * target_local_max_stride + block_idx,
            target_max,
        )
        tl.store(
            target_local_sumexp_ptr
            + logit_idx * target_local_sumexp_stride
            + block_idx,
            target_sumexp,
        )
        if HAS_DRAFT_LOGITS:
            # Get local draft max and summed exponentials. draft_logits is
            # stored pre-temperature, so apply scale first.
            draft_logits = (
                tl.load(
                    draft_logits_ptr
                    + req_state_idx * draft_logits_stride_0
                    + draft_step_idx * draft_logits_stride_1
                    + block_offsets,
                    mask=mask,
                    other=float("-inf"),
                ).to(tl.float32)
                / temp
            )
            draft_max, draft_sumexp = _compute_max_and_sumexp(draft_logits)
            tl.store(
                draft_local_max_ptr + logit_idx * draft_local_max_stride + block_idx,
                draft_max,
            )
            tl.store(
                draft_local_sumexp_ptr
                + logit_idx * draft_local_sumexp_stride
                + block_idx,
                draft_sumexp,
            )


@triton.jit
def _compute_cumulative_log_p_kernel(
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp == 0.0:
        return

    log_p = tl.zeros((), tl.float32)
    for step in range(num_draft_tokens):
        logit_idx = start_idx + step
        draft_token = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        # -1 placeholder tokens can never be accepted. Skip their reductions
        # and carry the last valid cumulative value.
        if draft_token >= 0:
            target_logprob, draft_logprob, _, _ = (
                _compute_global_logprobs_and_logsumexp(
                    draft_token,
                    True,  # mask
                    logit_idx,
                    req_state_idx,
                    step,
                    temp,
                    target_logits_ptr,
                    target_logits_stride,
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    draft_logits_ptr,
                    draft_logits_stride_0,
                    draft_logits_stride_1,
                    draft_local_max_ptr,
                    draft_local_max_stride,
                    draft_local_sumexp_ptr,
                    draft_local_sumexp_stride,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                    HAS_DRAFT_LOGITS,
                )
            )
            log_p = tl.minimum(log_p + (target_logprob - draft_logprob), 0.0)
        tl.store(cumulative_log_p_ptr + logit_idx, log_p)


@triton.jit
def _compute_local_residual_mass_kernel(
    # [num_logits, num_blocks]
    local_residual_mass_ptr,
    local_residual_mass_stride,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    expanded_local_pos_ptr,
    # [max_num_reqs]
    temp_ptr,
    vocab_size,
    num_logits,
    vocab_num_blocks,
    BLOCK_SIZE: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)
    # Adaptive verification can end before num_speculative_steps.
    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)
    if draft_step_idx == 0 or _is_bonus_logit(
        expanded_local_pos_ptr, logit_idx, num_logits
    ):
        # The acceptance threshold, h, looks one position ahead and sums
        # over: max(p_i * M_b(x|x_{<i}) - M_s(x|x_{<i}), 0). Tokens at the
        # first and last (bonus) positions aren't needed for this computation.
        return

    if tl.load(draft_sampled_ptr + logit_idx + 1) < 0:
        # -1 placeholder token. The rejection kernel treats the preceding token
        # as the end of the block, so this position's residual mass is unused.
        return

    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp == 0.0:
        return

    block_idx = tl.program_id(1)
    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < vocab_size
    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(
        block_offsets,
        mask,
        logit_idx,
        req_state_idx,
        draft_step_idx,
        temp,
        target_logits_ptr,
        target_logits_stride,
        target_local_max_ptr,
        target_local_max_stride,
        target_local_sumexp_ptr,
        target_local_sumexp_stride,
        draft_logits_ptr,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_local_max_ptr,
        draft_local_max_stride,
        draft_local_sumexp_ptr,
        draft_local_sumexp_stride,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS,
        True,  # HAS_DRAFT_LOGITS
    )

    # Compute the residual mass: max(p_i * M_b(x|x_{<i}) - M_s(x|x_{<i}), 0)
    p = tl.exp(tl.load(cumulative_log_p_ptr + logit_idx - 1).to(tl.float32))
    m_b = tl.exp(target_log_probs)
    m_s = tl.exp(draft_log_probs)
    partial = tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0)
    tl.store(
        local_residual_mass_ptr + logit_idx * local_residual_mass_stride + block_idx,
        partial,
    )


@triton.jit
def _rejection_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    rejected_steps_ptr,
    # [num_reqs]
    target_rejected_logsumexp_ptr,
    # [num_reqs]
    draft_rejected_logsumexp_ptr,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_argmax_ptr,
    target_local_argmax_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    # [max_num_reqs]
    seed_ptr,
    # [num_logits]
    pos_ptr,
    # [num_speculative_steps]
    synthetic_conditional_rates_ptr,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, num_blocks]
    local_residual_mass_ptr,
    local_residual_mass_stride,
    # [num_logits]
    fly_entropy_ptr,
    fly_entropy_threshold,
    lossy_log_beta,
    lossy_log_min_p,
    lossy_max_gap,
    lossy_tight_gap,
    lossy_log_conf_thr,
    lossy_greedy_gap,
    lossy_exact_period,
    # [max_num_reqs, 128] int32 rolling token history (LOSSY_MODE only)
    lossy_hist_ptr,
    # [max_num_reqs] int64 last verified pos (LOSSY_MODE only)
    lossy_last_pos_ptr,
    # [num_reqs] int64 banned loop token for _resample_kernel (LOSSY_MODE only)
    lossy_ban_tok_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    FLY_WINDOW_SIZE: tl.constexpr,
    LOSSY_MODE: tl.constexpr,
    NO_BI_GUARD: tl.constexpr,
    TRUST_DRAFT_ALL: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0

    ban_tok = tl.full((), -1, tl.int64)
    if LOSSY_MODE:
        pos0 = tl.load(pos_ptr + start_idx).to(tl.int64)
        anchor_tok0 = tl.load(draft_sampled_ptr + start_idx).to(tl.int32)
        last_p = tl.load(lossy_last_pos_ptr + req_state_idx)
        hist_base = lossy_hist_ptr + req_state_idx * 128
        hist_at_pos0 = tl.load(hist_base + (pos0 & 127))
        is_new_req = (
            (last_p < 0)
            | (pos0 < last_p)
            | (pos0 > last_p + 64)
            | ((pos0 == last_p) & (hist_at_pos0 != anchor_tok0))
        )
        idx128 = tl.arange(0, 128)
        if is_new_req:
            tl.store(hist_base + idx128, tl.full((128,), -1, tl.int32))
        s0 = (pos0 - 127 + idx128) & 127
        s1 = (pos0 - 128 + idx128) & 127
        s2 = (pos0 - 129 + idx128) & 127
        s3 = (pos0 - 130 + idx128) & 127
        s4 = (pos0 - 131 + idx128) & 127
        hist_t0 = tl.where(is_new_req, -1, tl.load(hist_base + s0))
        hist_t1 = tl.where(is_new_req, -1, tl.load(hist_base + s1))
        hist_t2 = tl.where(is_new_req, -1, tl.load(hist_base + s2))
        hist_t3 = tl.where(is_new_req, -1, tl.load(hist_base + s3))
        hist_t4 = tl.where(is_new_req, -1, tl.load(hist_base + s4))
        hist_pm1 = tl.where(is_new_req, -1, tl.load(hist_base + ((pos0 - 1) & 127))).to(tl.int64)
        hist_pm2 = tl.where(is_new_req, -1, tl.load(hist_base + ((pos0 - 2) & 127))).to(tl.int64)
        hist_pm3 = tl.where(is_new_req, -1, tl.load(hist_base + ((pos0 - 3) & 127))).to(tl.int64)

    accepted_length = tl.zeros((), tl.int64)
    # Freeze the accepted prefix and recovery stats until the window is confirmed.
    pending_rejection = tl.full((), -1, tl.int64)
    rejected_argmax = tl.full((), 0, tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        # -1 is used for placeholder draft token ids that should be rejected.
        is_valid_draft = draft_sampled >= 0
        # Avoid possible OOB ptr access.
        draft_sampled = tl.maximum(0, draft_sampled)
        if not is_greedy and FLY_WINDOW_SIZE == 0:
            # A -1 placeholder ends verification. Greedy is excluded because it
            # stores the target argmax upon first rejection, so it rejects the
            # placeholder via `accepted` instead.
            verifying &= is_valid_draft
        if verifying:
            target_argmax = tl.full((), 0, tl.int64)
            can_defer = False
            accepted = False
            pos = tl.load(pos_ptr + logit_idx)
            step_seed = spec_step_seed(seed, i) if USE_BLOCK_VERIFICATION else seed
            u = tl_rand32(step_seed, pos, includes_zero=False)
            if is_greedy:
                # Greedy sampling. Accept IFF draft matches target argmax.
                # NOTE: Target argmax is stored directly so that resampling
                # can be skipped upon rejection.
                target_argmax = _compute_global_target_argmax(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_argmax_ptr,
                    target_local_argmax_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                elif LOSSY_MODE:
                    prev_token = tl.load(draft_sampled_ptr + logit_idx).to(tl.int64)
                    prev2_token = tl.where(
                        i == 0,
                        hist_pm1,
                        tl.load(
                            draft_sampled_ptr + tl.maximum(0, logit_idx - 1),
                            mask=i > 0,
                            other=-1,
                        ).to(tl.int64),
                    )
                    prev3_token = tl.where(
                        i == 0,
                        hist_pm2,
                        tl.where(
                            i == 1,
                            hist_pm1,
                            tl.load(
                                draft_sampled_ptr + tl.maximum(0, logit_idx - 2),
                                mask=i > 1,
                                other=-1,
                            ).to(tl.int64),
                        ),
                    )
                    prev4_token = tl.where(
                        i == 0,
                        hist_pm3,
                        tl.where(
                            i == 1,
                            hist_pm2,
                            tl.where(
                                i == 2,
                                hist_pm1,
                                tl.load(
                                    draft_sampled_ptr + tl.maximum(0, logit_idx - 3),
                                    mask=i > 2,
                                    other=-1,
                                ).to(tl.int64),
                            ),
                        ),
                    )
                    c32 = draft_sampled.to(tl.int32)
                    p1_32 = prev_token.to(tl.int32)
                    p2_32 = prev2_token.to(tl.int32)
                    p3_32 = prev3_token.to(tl.int32)
                    p4_32 = prev4_token.to(tl.int32)
                    bi_rep = False if NO_BI_GUARD else (
                        tl.sum(
                            ((idx128 >= 104) & (hist_t1 == p1_32) & (hist_t0 == c32)).to(tl.int32)
                        ) > 0
                    )
                    tri_rep = tl.sum(
                        (
                            (idx128 >= 2)
                            & (hist_t2 == p2_32)
                            & (hist_t1 == p1_32)
                            & (hist_t0 == c32)
                        ).to(tl.int32)
                    ) > 0
                    gram5_rep = tl.sum(
                        (
                            (idx128 >= 4)
                            & (hist_t4 == p4_32)
                            & (hist_t3 == p3_32)
                            & (hist_t2 == p2_32)
                            & (hist_t1 == p1_32)
                            & (hist_t0 == c32)
                        ).to(tl.int32)
                    ) > 0
                    rep4_same = (
                        (draft_sampled == prev_token)
                        & (draft_sampled == prev2_token)
                        & (draft_sampled == prev3_token)
                    )
                    pingpong5 = (
                        (draft_sampled == prev2_token)
                        & (prev_token == prev3_token)
                        & (draft_sampled == prev4_token)
                    )
                    if TRUST_DRAFT_ALL:
                        in_loop = gram5_rep | rep4_same | pingpong5
                        allow_relax = (~in_loop) & (
                            (lossy_exact_period <= 0) | ((pos % lossy_exact_period) != 0)
                        )
                        accepted = (target_argmax == draft_sampled) | allow_relax
                        hit_g5 = in_loop & is_valid_draft
                    else:
                        if NO_BI_GUARD:
                            in_loop = gram5_rep | rep4_same | pingpong5
                        else:
                            in_loop = (
                                (draft_sampled == prev_token)
                                | (draft_sampled == prev2_token)
                                | bi_rep
                                | tri_rep
                            )
                        allow_relax = (~in_loop) & (~is_new_req) & (
                            (lossy_exact_period <= 0) | ((pos % lossy_exact_period) != 0)
                        )
                        target_logit = tl.load(
                            target_logits_ptr
                            + logit_idx * target_logits_stride
                            + draft_sampled,
                            mask=is_valid_draft,
                            other=float("-inf"),
                        ).to(tl.float32)
                        target_max_logit = _compute_global_target_max(
                            target_local_max_ptr,
                            target_local_max_stride,
                            logit_idx,
                            vocab_num_blocks,
                            PADDED_VOCAB_NUM_BLOCKS,
                        )
                        accepted = (target_argmax == draft_sampled) | (
                            allow_relax
                            & (lossy_greedy_gap > 0.0)
                            & (target_logit >= target_max_logit - lossy_greedy_gap)
                        )
                        hit_g5 = gram5_rep & is_valid_draft
                    accepted = tl.where(hit_g5, False, accepted)
                    ban_tok = tl.where(hit_g5, draft_sampled, ban_tok)
                else:
                    accepted = target_argmax == draft_sampled
                accepted &= is_valid_draft
                if FLY_WINDOW_SIZE > 0:
                    target_logit = tl.load(
                        target_logits_ptr
                        + logit_idx * target_logits_stride
                        + draft_sampled,
                        mask=is_valid_draft,
                        other=float("-inf"),
                    ).to(tl.float32)
                    can_defer = is_valid_draft and target_logit > float("-inf")
            elif USE_BLOCK_VERIFICATION:
                # Block verification (Sun et al., 2024): https://arxiv.org/abs/2403.10444
                prefix_joint_ratio = tl.exp(
                    tl.load(cumulative_log_p_ptr + logit_idx).to(tl.float32)
                )
                next_draft_token = tl.load(
                    draft_sampled_ptr + logit_idx + 2,
                    mask=i < num_draft_tokens - 1,
                    other=-1,
                ).to(tl.int64)
                if next_draft_token >= 0:
                    residual_mass = _compute_global_residual_mass(
                        local_residual_mass_ptr,
                        local_residual_mass_stride,
                        prefix_joint_ratio,
                        target_logits_ptr,
                        target_logits_stride,
                        target_local_max_ptr,
                        target_local_max_stride,
                        target_local_sumexp_ptr,
                        target_local_sumexp_stride,
                        next_draft_token,
                        logit_idx + 1,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                        HAS_DRAFT_LOGITS,
                    )
                    denom = residual_mass + 1.0 - prefix_joint_ratio
                    h = tl.where(denom > 0.0, residual_mass / denom, 1.0)
                else:
                    h = prefix_joint_ratio
                accepted_length = tl.where(u <= h, i + 1, accepted_length)
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
            else:
                # Speculative decoding (Leviathan et al., 2023): https://arxiv.org/abs/2211.17192
                target_logprob, draft_logprob, step_target_lse, step_draft_lse = (
                    _compute_global_logprobs_and_logsumexp(
                        draft_sampled,
                        is_valid_draft,
                        logit_idx,
                        req_state_idx,
                        i,
                        temp,
                        target_logits_ptr,
                        target_logits_stride,
                        target_local_max_ptr,
                        target_local_max_stride,
                        target_local_sumexp_ptr,
                        target_local_sumexp_stride,
                        draft_logits_ptr,
                        draft_logits_stride_0,
                        draft_logits_stride_1,
                        draft_local_max_ptr,
                        draft_local_max_stride,
                        draft_local_sumexp_ptr,
                        draft_local_sumexp_stride,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                        HAS_DRAFT_LOGITS,
                    )
                )
                if FLY_WINDOW_SIZE == 0 or pending_rejection < 0:
                    target_lse = step_target_lse
                    draft_lse = step_draft_lse
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                elif LOSSY_MODE:
                    prev_token = tl.load(draft_sampled_ptr + logit_idx).to(tl.int64)
                    prev2_token = tl.where(
                        i == 0,
                        hist_pm1,
                        tl.load(
                            draft_sampled_ptr + tl.maximum(0, logit_idx - 1),
                            mask=i > 0,
                            other=-1,
                        ).to(tl.int64),
                    )
                    prev3_token = tl.where(
                        i == 0,
                        hist_pm2,
                        tl.where(
                            i == 1,
                            hist_pm1,
                            tl.load(
                                draft_sampled_ptr + tl.maximum(0, logit_idx - 2),
                                mask=i > 1,
                                other=-1,
                            ).to(tl.int64),
                        ),
                    )
                    prev4_token = tl.where(
                        i == 0,
                        hist_pm3,
                        tl.where(
                            i == 1,
                            hist_pm2,
                            tl.where(
                                i == 2,
                                hist_pm1,
                                tl.load(
                                    draft_sampled_ptr + tl.maximum(0, logit_idx - 3),
                                    mask=i > 2,
                                    other=-1,
                                ).to(tl.int64),
                            ),
                        ),
                    )
                    c32 = draft_sampled.to(tl.int32)
                    p1_32 = prev_token.to(tl.int32)
                    p2_32 = prev2_token.to(tl.int32)
                    p3_32 = prev3_token.to(tl.int32)
                    p4_32 = prev4_token.to(tl.int32)
                    bi_rep = False if NO_BI_GUARD else (
                        tl.sum(
                            ((idx128 >= 104) & (hist_t1 == p1_32) & (hist_t0 == c32)).to(tl.int32)
                        ) > 0
                    )
                    tri_rep = tl.sum(
                        (
                            (idx128 >= 2)
                            & (hist_t2 == p2_32)
                            & (hist_t1 == p1_32)
                            & (hist_t0 == c32)
                        ).to(tl.int32)
                    ) > 0
                    gram5_rep = tl.sum(
                        (
                            (idx128 >= 4)
                            & (hist_t4 == p4_32)
                            & (hist_t3 == p3_32)
                            & (hist_t2 == p2_32)
                            & (hist_t1 == p1_32)
                            & (hist_t0 == c32)
                        ).to(tl.int32)
                    ) > 0
                    rep4_same = (
                        (draft_sampled == prev_token)
                        & (draft_sampled == prev2_token)
                        & (draft_sampled == prev3_token)
                    )
                    pingpong5 = (
                        (draft_sampled == prev2_token)
                        & (prev_token == prev3_token)
                        & (draft_sampled == prev4_token)
                    )
                    exact_accept = target_logprob > tl.log(u) + draft_logprob
                    if TRUST_DRAFT_ALL:
                        # Accept valid non-looping drafts even when target top-p/top-k masked
                        # target_logprob to -inf; guard strictly with 5-gram / 4x-repeat / ping-pong.
                        in_loop = gram5_rep | rep4_same | pingpong5
                        allow_relax = (~in_loop) & (
                            (lossy_exact_period <= 0) | ((pos % lossy_exact_period) != 0)
                        )
                        accepted = (exact_accept | allow_relax) & is_valid_draft
                        hit_g5 = in_loop & is_valid_draft
                    else:
                        if NO_BI_GUARD:
                            in_loop = gram5_rep | rep4_same | pingpong5
                        else:
                            in_loop = (
                                (draft_sampled == prev_token)
                                | (draft_sampled == prev2_token)
                                | bi_rep
                                | tri_rep
                            )
                        allow_relax = (~in_loop) & (~is_new_req) & (
                            (lossy_exact_period <= 0) | ((pos % lossy_exact_period) != 0)
                        )
                        target_max_logit = _compute_global_target_max(
                            target_local_max_ptr,
                            target_local_max_stride,
                            logit_idx,
                            vocab_num_blocks,
                            PADDED_VOCAB_NUM_BLOCKS,
                        )
                        target_max_logprob = target_max_logit - step_target_lse
                        is_high_conf = target_max_logprob >= lossy_log_conf_thr
                        eff_gap = tl.where(is_high_conf, lossy_tight_gap, lossy_max_gap)
                        eff_log_beta = tl.where(is_high_conf, 0.5 * lossy_log_beta, lossy_log_beta)
                        relaxed_accept = (
                            (target_logprob + eff_log_beta > tl.log(u) + draft_logprob)
                            | ((~is_high_conf) & (target_logprob >= lossy_log_min_p))
                            | (
                                (eff_gap >= 0.0)
                                & (target_logprob >= target_max_logprob - eff_gap)
                            )
                        )
                        accepted = (exact_accept | (allow_relax & relaxed_accept)) & (
                            target_logprob > float("-inf")
                        )
                        hit_g5 = gram5_rep & is_valid_draft & (target_logprob < -0.05)
                    accepted = tl.where(hit_g5, False, accepted)
                    ban_tok = tl.where(hit_g5, draft_sampled, ban_tok)
                else:
                    # Probability ratio test: p(x) > u * q(x)
                    # Equivalent log form: log_p(x) > log(u) + log_q(x)
                    accepted = target_logprob > tl.log(u) + draft_logprob
                if FLY_WINDOW_SIZE > 0:
                    accepted &= is_valid_draft
                    can_defer = (
                        is_valid_draft
                        and target_logprob > float("-inf")
                        and draft_logprob > float("-inf")
                    )

            if not USE_BLOCK_VERIFICATION or is_greedy:
                if FLY_WINDOW_SIZE > 0:
                    if pending_rejection >= 0:
                        # Only native acceptance can confirm a pending window.
                        verifying = accepted
                        if accepted and i - pending_rejection == FLY_WINDOW_SIZE:
                            accepted_length = i + 1
                            pending_rejection = tl.full((), -1, tl.int64)
                    elif accepted:
                        accepted_length = i + 1
                    else:
                        rejected_argmax = target_argmax
                        entropy = tl.load(fly_entropy_ptr + logit_idx)
                        verifying = (
                            can_defer
                            and i + FLY_WINDOW_SIZE < num_draft_tokens
                            and entropy >= fly_entropy_threshold
                        )
                        if verifying:
                            pending_rejection = i
                    tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
                else:
                    verifying = accepted
                    accepted_length += accepted
                    tl.store(
                        sampled_ptr + req_idx * sampled_stride + i,
                        target_argmax if is_greedy and not accepted else draft_sampled,
                    )
    if FLY_WINDOW_SIZE > 0 and is_greedy and accepted_length < num_draft_tokens:
        tl.store(
            sampled_ptr + req_idx * sampled_stride + accepted_length,
            rejected_argmax,
        )

    tl.store(rejected_steps_ptr + req_idx, accepted_length)
    if USE_BLOCK_VERIFICATION and not is_greedy and accepted_length < num_draft_tokens:
        # Compute the target and draft log exponential sums for the
        # rejected token.
        rejected_idx = start_idx + accepted_length
        target_lse = _compute_global_logsumexp(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            rejected_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        if HAS_DRAFT_LOGITS:
            draft_lse = _compute_global_logsumexp(
                draft_local_max_ptr,
                draft_local_max_stride,
                draft_local_sumexp_ptr,
                draft_local_sumexp_stride,
                rejected_idx,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
    tl.store(target_rejected_logsumexp_ptr + req_idx, target_lse)
    tl.store(draft_rejected_logsumexp_ptr + req_idx, draft_lse)
    if LOSSY_MODE:
        tl.store(lossy_ban_tok_ptr + req_idx, ban_tok)


@triton.jit
def _seeded_resample_argmax(
    residual_logits,
    block,
    mask,
    resample_token_idx,
    expanded_idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    vocab_size,
    USE_FP64: tl.constexpr,
):
    return gumbel_block_argmax(
        residual_logits,
        block,
        mask,
        resample_token_idx,
        expanded_idx_mapping_ptr,
        temp_ptr,
        seed_ptr,
        pos_ptr,
        None,  # logits_cache_ptr
        0,  # logits_cache_stride_0
        0,  # logits_cache_stride_1
        None,  # logits_cache_col_ptr
        None,  # logits_cache_source_ptr
        0,  # logits_cache_source_stride
        vocab_size,
        IS_DRAFTING=False,
        APPLY_TEMPERATURE=False,
        USE_FP64=USE_FP64,
    )


@triton.jit(do_not_specialize=["watermark_key_0", "watermark_key_1"])
def _resample_kernel(
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_reqs]
    target_rejected_logsumexp_ptr,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_reqs]
    draft_rejected_logsumexp_ptr,
    # [num_reqs]
    rejected_step_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs]
    temp_ptr,
    # [max_num_reqs]
    seed_ptr,
    # [num_logits]
    pos_ptr,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, CONTEXT_WIDTH]
    contexts_ptr,
    contexts_stride,
    # [max_num_reqs], uint8 view of a bool tensor
    watermarking_ptr,
    watermarking_skip_mask_ptr,
    watermark_key_0,
    watermark_key_1,
    lossy_log_beta,
    # [num_reqs] int64 banned loop token (LOSSY_MODE only)
    lossy_ban_tok_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_FP64: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    CONTEXT_WIDTH: tl.constexpr,
    WATERMARK: tl.constexpr,
    DEDUPLICATE_CONTEXTS: tl.constexpr,
    LOSSY_MODE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    ban_tok = tl.load(lossy_ban_tok_ptr + req_idx) if LOSSY_MODE else tl.full((), -1, tl.int64)
    has_ban = LOSSY_MODE and (ban_tok >= 0) and (not is_bonus)
    if temp == 0.0 and not is_bonus and not has_ban:
        # Greedy + non-bonus token. No resampling needed because
        # the target argmax is already in the sampled tensor.
        return

    rejected_draft_token = tl.load(
        draft_sampled_ptr + resample_token_idx + 1,
        mask=not is_bonus,
        other=0,
    )
    is_valid_rejected_draft = rejected_draft_token >= 0

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    target_logits = tl.load(
        target_logits_ptr + resample_token_idx * target_logits_stride + block,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)

    # Compute the residual logits to resample the rejected token from.
    is_watermarked = False
    if WATERMARK:
        is_watermarked = (
            tl.load(
                watermarking_ptr + req_state_idx,
                mask=req_state_idx >= 0,
                other=0,
            )
            != 0
        )

    skip_watermarking = False
    if DEDUPLICATE_CONTEXTS:
        skip_watermarking = (
            (tl.load(watermarking_skip_mask_ptr + resample_token_idx) != 0)
            & is_watermarked
            & (temp != 0.0)
        )

    if has_ban:
        # Hard 5-gram loop break: sample cleanly from target excluding the repeating token.
        residual_logits = tl.where(
            block != ban_tok,
            target_logits,
            float("-inf"),
        ).to(tl.float32)
    elif is_bonus or not is_valid_rejected_draft:
        # Bonus token (no rejections) or -1 placeholder token. In either case,
        # directly use the target logits.
        residual_logits = target_logits
    elif HAS_DRAFT_LOGITS:
        # draft_logits is stored pre-temperature, so apply scale first.
        draft_logits = (
            tl.load(
                draft_logits_ptr
                + req_state_idx * draft_logits_stride_0
                + resample_idx * draft_logits_stride_1
                + block,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            / temp
        )
        target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx)
        draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx)
        target_log_probs = target_logits - target_lse
        if USE_BLOCK_VERIFICATION:
            # Block residual is:
            #   max(p_tau * M_b(x) - M_s(x), 0) / Z.
            # Scale the target logprobs by log(p_tau). p_0 = 1, so skip
            # shifting when nothing was accepted (tau == 0).
            log_p_tau = 0.0
            if resample_idx > 0:
                log_p_tau = tl.load(cumulative_log_p_ptr + resample_token_idx - 1).to(
                    tl.float32
                )
            target_log_probs += log_p_tau
        draft_log_probs = draft_logits - draft_lse
        # Compute the residual:
        #   r(x) = max(p(x) - q(x), 0)
        # Gumbel sampling needs logits, so we compute it in log space:
        #   log(r(x)) = log(max(exp(log_p(x)) - exp(log_q(x)), 0))
        # The more numerically stable form is:
        #   log(max(exp(a) - exp(b), 0)) = a + log(max(1 - exp(b - a), 0))
        if LOSSY_MODE:
            # Keep exact residual max(p - q, 0) on rejection so over-proposed draft tokens
            # (e.g. repetition loops where q > p) get zero mass when rejected.
            ratio = tl.exp(draft_log_probs - target_log_probs)
        else:
            ratio = tl.exp(draft_log_probs - target_log_probs)
        residual_logits = tl.where(
            ratio < 1.0,
            target_log_probs + tldevice.log1p(-ratio),
            float("-inf"),
        ).to(tl.float32)
    else:
        # One-hot draft. The residual is just the target distribution with
        # the rejected draft token probability zeroed out.
        # NOTE: During block verification, the residual becomes:
        #   0                   if x == rejected_draft_token
        #   p_tau * M_b(x) / Z  otherwise
        # Therefore p_tau is a constant that cancels under normalization,
        # and does not need to be applied.
        residual_logits = tl.where(
            block != rejected_draft_token,
            target_logits,
            float("-inf"),
        ).to(tl.float32)

    # Resample the rejected/bonus token.
    if WATERMARK:
        # Padded and greedy rows retain the stock draw.
        if is_watermarked & (temp != 0.0) & ~skip_watermarking:
            watermark_value, idx = philox_gumbel_block_argmax(
                residual_logits,
                mask,
                block_idx,
                contexts_ptr + resample_token_idx * contexts_stride,
                watermark_key_0.to(tl.uint32),
                watermark_key_1.to(tl.uint32),
                CONTEXT_WIDTH,
                BLOCK_SIZE,
            )
            # Detector compatibility fixes the keyed draw at fp32.
            value = watermark_value.to(tl.float64) if USE_FP64 else watermark_value
        else:
            value, idx = _seeded_resample_argmax(
                residual_logits,
                block,
                mask,
                resample_token_idx,
                expanded_idx_mapping_ptr,
                temp_ptr,
                seed_ptr,
                pos_ptr,
                vocab_size,
                USE_FP64=USE_FP64,
            )
    else:
        value, idx = _seeded_resample_argmax(
            residual_logits,
            block,
            mask,
            resample_token_idx,
            expanded_idx_mapping_ptr,
            temp_ptr,
            seed_ptr,
            pos_ptr,
            vocab_size,
            USE_FP64=USE_FP64,
        )
    token_id = block_idx * BLOCK_SIZE + idx
    tl.store(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + block_idx,
        token_id,
    )
    tl.store(
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
        value,
    )


@triton.jit
def _insert_resampled_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
    resample_num_blocks,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    # [num_logits] (LOSSY_MODE only)
    draft_sampled_ptr,
    # [num_logits] (LOSSY_MODE only)
    pos_ptr,
    # [max_num_reqs, 128] int32 (LOSSY_MODE only)
    lossy_hist_ptr,
    # [max_num_reqs] int64 (LOSSY_MODE only)
    lossy_last_pos_ptr,
    # [num_reqs] int64 (LOSSY_MODE only)
    lossy_ban_tok_ptr,
    PADDED_RESAMPLE_NUM_BLOCKS: tl.constexpr,
    LOSSY_MODE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    resample_token_idx = start_idx + num_sampled
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    # Increment the number of sampled tokens.
    tl.store(num_sampled_ptr + req_idx, num_sampled + 1)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    ban_tok = tl.load(lossy_ban_tok_ptr + req_idx) if LOSSY_MODE else tl.full((), -1, tl.int64)
    has_ban = LOSSY_MODE and (ban_tok >= 0) and (not is_bonus)
    if not (temp == 0.0 and not is_bonus and not has_ban):
        # Insert the resampled token.
        block = tl.arange(0, PADDED_RESAMPLE_NUM_BLOCKS)
        mask = block < resample_num_blocks
        resampled_local_max = tl.load(
            resampled_local_max_ptr + req_idx * resampled_local_max_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        # NaN max values (from NaN target logits) make tl.argmax return an
        # out-of-range block index (into the padded region), causing an OOB read
        # of resampled_local_argmax. Map NaN to -inf so argmax stays in range.
        resampled_local_max = tl.where(
            resampled_local_max != resampled_local_max,
            float("-inf"),
            resampled_local_max,
        )
        resampled_max_block_idx = tl.argmax(resampled_local_max, axis=0)
        resampled = tl.load(
            resampled_local_argmax_ptr
            + req_idx * resampled_local_argmax_stride
            + resampled_max_block_idx,
        )
        tl.store(
            sampled_ptr + req_idx * sampled_stride + num_sampled,
            resampled,
        )

    if LOSSY_MODE:
        pos0 = tl.load(pos_ptr + start_idx).to(tl.int64)
        anchor_tok = tl.load(draft_sampled_ptr + start_idx).to(tl.int32)
        hist_base = lossy_hist_ptr + req_state_idx * 128
        tl.store(hist_base + (pos0 & 127), anchor_tok)
        n_emit = num_sampled + 1
        for k in range(n_emit):
            tok = tl.load(sampled_ptr + req_idx * sampled_stride + k).to(tl.int32)
            tl.store(hist_base + ((pos0 + 1 + k) & 127), tok)
        tl.store(lossy_last_pos_ptr + req_state_idx, pos0 + n_emit)


def rejection_sample(
    # [num_logits, V]
    target_logits: torch.Tensor,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits: torch.Tensor | None,
    # [num_logits]
    draft_sampled: torch.Tensor,
    # [num_reqs + 1]
    cu_num_logits: torch.Tensor,
    # [num_logits]
    pos: torch.Tensor,
    # [num_reqs]
    idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_local_pos: torch.Tensor,
    # [max_num_reqs]
    temperature: torch.Tensor,
    # [max_num_reqs]
    seed: torch.Tensor,
    num_speculative_steps: int,
    # [num_speculative_steps]
    synthetic_conditional_rates: torch.Tensor | None = None,
    use_fp64: bool = False,
    use_block_verification: bool = False,
    contexts: torch.Tensor | None = None,
    watermarking: torch.Tensor | None = None,
    watermarking_skip_mask: torch.Tensor | None = None,
    watermark_key: int | None = None,
    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    assert draft_logits is None or (
        draft_logits.ndim == 3 and draft_logits.stride(-1) == 1
    )
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape

    watermark = contexts is not None
    assert watermark == (watermarking is not None) == (watermark_key is not None), (
        "contexts, watermarking and watermark_key must be set together."
    )
    assert watermarking_skip_mask is None or watermark, (
        "watermarking_skip_mask requires watermarking."
    )
    contexts_stride = 0
    context_width = 1
    watermarking_bytes: torch.Tensor | None = None
    watermarking_skip_mask_bytes: torch.Tensor | None = None
    watermark_key_0 = 0
    watermark_key_1 = 0
    if contexts is not None:
        assert watermarking is not None and watermark_key is not None
        assert contexts.ndim == 2 and contexts.shape[0] == num_logits
        # Context words are hashed as uint32, so int32 (the request-state token
        # dtype) and int64 both land on the same PRF stream, -1 included.
        assert contexts.dtype in (torch.int32, torch.int64)
        if contexts.stride(-1) != 1:
            contexts = contexts.contiguous()
        assert watermarking.ndim == 1 and watermarking.dtype == torch.bool
        contexts_stride = contexts.stride(0)
        context_width = contexts.shape[-1]
        watermarking_bytes = watermarking.view(torch.uint8)
        if watermarking_skip_mask is not None:
            assert watermarking_skip_mask.shape == (num_logits,)
            assert watermarking_skip_mask.dtype == torch.bool
            if not watermarking_skip_mask.is_contiguous():
                watermarking_skip_mask = watermarking_skip_mask.contiguous()
            watermarking_skip_mask_bytes = watermarking_skip_mask.view(torch.uint8)
        watermark_key_0 = watermark_key & 0xFFFFFFFF
        watermark_key_1 = watermark_key >> 32
    draft_logits_stride_0 = 0
    draft_logits_stride_1 = 0
    if has_draft_logits := draft_logits is not None:
        draft_logits_stride_0 = draft_logits.stride(0)
        draft_logits_stride_1 = draft_logits.stride(1)
        # In some cases (e.g. MiMo v2.5 Pro + DFlash) the target model's
        # vocab size is larger than the draft's due to padding.
        vocab_size = min(vocab_size, draft_logits.size(-1))

    fly_entropy = None
    if fly_window_size > 0:
        assert synthetic_conditional_rates is None and not use_block_verification
        fly_entropy = compute_fly_entropy(
            target_logits[:, :vocab_size], fly_entropy_top_k, from_logits=True
        )

    # Compute the per-vocab-block logits stats, such as target argmax
    # (for greedy requests), and target max + softmax exponential
    # (for non-greedy requests).
    VOCAB_BLOCK_SIZE = 8192
    vocab_num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    padded_vocab_num_blocks = triton.next_power_of_2(vocab_num_blocks)
    target_local_argmax = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.int64
    )
    target_local_max = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    target_local_sumexp = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    draft_local_max = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    draft_local_sumexp = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    _compute_local_logits_stats_kernel[(num_logits, vocab_num_blocks)](
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        draft_local_max,
        draft_local_max.stride(0),
        draft_local_sumexp,
        draft_local_sumexp.stride(0),
        target_logits,
        target_logits.stride(0),
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        vocab_size,
        num_logits,
        BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=has_draft_logits,
    )

    # Precompute the running joint ratio and residual mass for block
    # verification.
    if use_block_verification:
        assert synthetic_conditional_rates is None, (
            "Block verification is incompatible with synthetic acceptance rates."
        )

        # Compute the log of the running joint ratio, p_i.
        # cumulative_log_p[start + i] = log(p_{i+1}), the cumulative ratio after
        # the (i+1)-th draft token.
        cumulative_log_p = target_logits.new_empty(num_logits, dtype=torch.float32)
        _compute_cumulative_log_p_kernel[(num_reqs,)](
            cumulative_log_p,
            target_logits,
            target_logits.stride(0),
            target_local_max,
            target_local_max.stride(0),
            target_local_sumexp,
            target_local_sumexp.stride(0),
            draft_sampled,
            draft_logits,
            draft_logits_stride_0,
            draft_logits_stride_1,
            draft_local_max,
            draft_local_max.stride(0),
            draft_local_sumexp,
            draft_local_sumexp.stride(0),
            cu_num_logits,
            idx_mapping,
            temperature,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            HAS_DRAFT_LOGITS=has_draft_logits,
            num_warps=1,
        )

        # Compute the per-vocab-block partials of the residual mass, later reduced
        # to the total by _compute_global_residual_mass. Only launched for full
        # draft logits distributions. One-hot drafts used a closed-form residual
        # mass instead.
        if has_draft_logits:
            local_residual_mass = target_logits.new_empty(
                num_logits, vocab_num_blocks, dtype=torch.float32
            )
            _compute_local_residual_mass_kernel[(num_logits, vocab_num_blocks)](
                local_residual_mass,
                local_residual_mass.stride(0),
                cumulative_log_p,
                target_logits,
                target_logits.stride(0),
                target_local_max,
                target_local_max.stride(0),
                target_local_sumexp,
                target_local_sumexp.stride(0),
                draft_logits,
                draft_logits_stride_0,
                draft_logits_stride_1,
                draft_local_max,
                draft_local_max.stride(0),
                draft_local_sumexp,
                draft_local_sumexp.stride(0),
                draft_sampled,
                expanded_idx_mapping,
                expanded_local_pos,
                temperature,
                vocab_size,
                num_logits,
                vocab_num_blocks,
                BLOCK_SIZE=VOCAB_BLOCK_SIZE,
                PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            )
        else:
            local_residual_mass = None
    else:
        cumulative_log_p = None
        local_residual_mass = None

    # Opt-in (--trust-me-bro) relaxed speculative acceptance:
    #   Level 1: exact by default (KAILLM_T2_LOSSY_SPEC=0); opt-in KAILLM_T2_LOSSY_SPEC=1 uses mild beta=1.35.
    #   Level 2: calibrated anti-looping entropy-gated lossy spec enabled by default.
    #   Level 3: wild anti-looping entropy-gated lossy spec enabled by default.
    _tmb_raw = os.environ.get("KAILLM_TRUST_ME_BRO", "0").strip().lower()
    if _tmb_raw in ("true", "yes", "on"):
        tmb_level = 1
    else:
        try:
            tmb_level = max(0, min(3, int(_tmb_raw)))
        except ValueError:
            tmb_level = 0
    default_lossy = "1" if tmb_level >= 2 else "0"
    lossy_env = os.environ.get("KAILLM_T2_LOSSY_SPEC", "").strip().lower()
    explicit_lossy = lossy_env in ("1", "true", "yes", "on")
    trust_draft_all = os.environ.get("KAILLM_T2_LOSSY_ACCEPT_ALL", "0").strip().lower() in ("1", "true", "yes", "on")
    no_bi_guard = (
        trust_draft_all
        or os.environ.get("KAILLM_T2_SPEC_NO_BI_GUARD", "0").strip().lower() in ("1", "true", "yes", "on")
    )
    lossy_requested = (
        trust_draft_all
        or explicit_lossy
        or (tmb_level >= 1 and (lossy_env if lossy_env else default_lossy) == "1")
    )
    lossy_mode = (
        lossy_requested
        and not use_block_verification
        and synthetic_conditional_rates is None
        and fly_window_size == 0
    )
    if lossy_mode:
        if tmb_level >= 3:
            def_beta, def_min_p, def_gap, def_tight, def_conf, def_ggap, def_per = (
                "3.0", "0.02", "2.2", "0.40", "0.85", "0.75", "12"
            )
        elif tmb_level == 2:
            def_beta, def_min_p, def_gap, def_tight, def_conf, def_ggap, def_per = (
                "1.6", "0.0", "1.0", "0.20", "0.80", "0.25", "16"
            )
        else:
            def_beta, def_min_p, def_gap, def_tight, def_conf, def_ggap, def_per = (
                "1.35", "0.0", "-1.0", "-1.0", "1.0", "0.10", "0"
            )
        if trust_draft_all:
            def_per = "0"
        lossy_beta = max(1.0, float(os.environ.get("KAILLM_T2_SPEC_BETA", def_beta)))
        lossy_log_beta = math.log(lossy_beta)
        min_p = float(os.environ.get("KAILLM_T2_SPEC_MIN_P", def_min_p))
        lossy_log_min_p = math.log(min_p) if 0.0 < min_p <= 1.0 else 1.0
        lossy_max_gap = float(os.environ.get("KAILLM_T2_SPEC_MAX_GAP", def_gap))
        lossy_tight_gap = float(os.environ.get("KAILLM_T2_SPEC_TIGHT_GAP", def_tight))
        conf_thr = float(os.environ.get("KAILLM_T2_SPEC_CONF_THR", def_conf))
        lossy_log_conf_thr = math.log(conf_thr) if 0.0 < conf_thr < 1.0 else 1.0
        lossy_greedy_gap = float(os.environ.get("KAILLM_T2_SPEC_GREEDY_GAP", def_ggap))
        lossy_exact_period = int(os.environ.get("KAILLM_T2_SPEC_EXACT_PERIOD", def_per))
        lossy_hist, lossy_last_pos = _get_lossy_hist(target_logits.device, temperature.shape[0])
        lossy_ban_tok = draft_sampled.new_empty(num_reqs, dtype=torch.int64)
    else:
        lossy_log_beta = 0.0
        lossy_log_min_p = 1.0
        lossy_max_gap = -1.0
        lossy_tight_gap = -1.0
        lossy_log_conf_thr = 1.0
        lossy_greedy_gap = 0.0
        lossy_exact_period = 0
        lossy_hist = None
        lossy_last_pos = None
        lossy_ban_tok = None

    # Sample up until the first rejected/bonus token, and store
    # the step.
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    target_rejected_logsumexp = target_logits.new_empty(num_reqs, dtype=torch.float32)
    draft_rejected_logsumexp = target_logits.new_empty(num_reqs, dtype=torch.float32)
    _rejection_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_rejected_logsumexp,
        draft_rejected_logsumexp,
        target_logits,
        target_logits.stride(0),
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        draft_sampled,
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_local_max,
        draft_local_max.stride(0),
        draft_local_sumexp,
        draft_local_sumexp.stride(0),
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        synthetic_conditional_rates,
        cumulative_log_p,
        local_residual_mass,
        local_residual_mass.stride(0) if local_residual_mass is not None else 0,
        fly_entropy,
        fly_entropy_threshold,
        lossy_log_beta,
        lossy_log_min_p,
        lossy_max_gap,
        lossy_tight_gap,
        lossy_log_conf_thr,
        lossy_greedy_gap,
        lossy_exact_period,
        lossy_hist,
        lossy_last_pos,
        lossy_ban_tok,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
        HAS_DRAFT_LOGITS=has_draft_logits,
        SYNTHETIC_MODE=synthetic_conditional_rates is not None,
        USE_BLOCK_VERIFICATION=use_block_verification,
        FLY_WINDOW_SIZE=fly_window_size,
        LOSSY_MODE=lossy_mode,
        NO_BI_GUARD=no_bi_guard,
        TRUST_DRAFT_ALL=trust_draft_all,
        num_warps=1,
    )

    # Resample the rejected/bonus tokens.
    RESAMPLE_BLOCK_SIZE = 1024
    resample_num_blocks = triton.cdiv(vocab_size, RESAMPLE_BLOCK_SIZE)
    padded_resample_num_blocks = triton.next_power_of_2(resample_num_blocks)
    resampled_local_argmax = target_logits.new_empty(
        num_reqs, resample_num_blocks, dtype=torch.int64
    )
    resampled_local_max = target_logits.new_empty(
        num_reqs,
        resample_num_blocks,
        dtype=torch.float64 if use_fp64 else torch.float32,
    )
    _resample_kernel[(num_reqs, resample_num_blocks)](
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        target_logits,
        target_logits.stride(0),
        target_rejected_logsumexp,
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_rejected_logsumexp,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        seed,
        pos,
        cumulative_log_p,
        contexts,
        contexts_stride,
        watermarking_bytes,
        watermarking_skip_mask_bytes,
        watermark_key_0,
        watermark_key_1,
        lossy_log_beta,
        lossy_ban_tok,
        vocab_size,
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=has_draft_logits,
        USE_FP64=use_fp64,
        USE_BLOCK_VERIFICATION=use_block_verification,
        CONTEXT_WIDTH=context_width,
        WATERMARK=watermark,
        DEDUPLICATE_CONTEXTS=watermarking_skip_mask is not None,
        LOSSY_MODE=lossy_mode,
    )

    # Insert the resampled tokens into the output sampled.
    _insert_resampled_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        resample_num_blocks,
        cu_num_logits,
        expanded_idx_mapping,
        temperature,
        draft_sampled,
        pos,
        lossy_hist,
        lossy_last_pos,
        lossy_ban_tok,
        PADDED_RESAMPLE_NUM_BLOCKS=padded_resample_num_blocks,
        LOSSY_MODE=lossy_mode,
    )
    return sampled, num_sampled
