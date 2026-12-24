# SPDX-License-Identifier: Apache-2.0
"""Ampere (sm_80 / sm_86) BF16/FP32 DSA lightning indexer fallback for Mistral 5.

On compute capability < 8.9 (Ampere sm_80/sm_86), DeepGEMM (`fp8_fp4_mqa_logits`,
`fp8_fp4_paged_mqa_logits`, `get_paged_mqa_logits_metadata`) and Triton FP8 E4M3FN
(`tl.float8e4nv`) kernels are unsupported. This module provides an exact BF16 K-cache
and FP32 MQA-logits + top-k fallback:

    s(i, j) = sum_{h=0}^{H-1} w_{i,h} * relu(q_{i,h} @ k_j^T)

Memory is strictly bounded on long contexts via query chunking and tiled-K online
top-k merging (mathematically identical to full logits + top-k). Zero FP8 ops and
zero DeepGEMM calls are imported or invoked.
"""

import os
from typing import Any, Optional

import torch
from torch import nn

_DEFAULT_MAX_LOGITS_MB = 64
_OP_REGISTERED = False
AMPERE_INDEXER_OP_NAME = "vllm::kaillm_ampere_sparse_attn_indexer"

try:
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
except ImportError:  # pragma: no cover - minimal non-vLLM environments
    def eager_break_during_capture(fn):  # type: ignore[misc]
        return fn


def register_ampere_splitting_op(compilation_config: Any = None) -> bool:
    """Idempotently register ``vllm::kaillm_ampere_sparse_attn_indexer`` as a piecewise CUDA graph splitting op.

    Adds it to ``CompilationConfig._attention_ops`` so ``set_splitting_ops_for_v1`` splits piecewise CUDA graphs
    around the Ampere indexer identically to ``vllm::sparse_attn_indexer``, and also appends it to an already
    populated ``compilation_config.splitting_ops`` list when present.
    """
    registered = False
    try:
        from vllm.config.compilation import CompilationConfig

        attn_ops = getattr(CompilationConfig, "_attention_ops", None)
        if isinstance(attn_ops, list):
            if AMPERE_INDEXER_OP_NAME not in attn_ops:
                attn_ops.append(AMPERE_INDEXER_OP_NAME)
            registered = True
    except ImportError:
        pass

    if compilation_config is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            cfg = get_current_vllm_config_or_none()
            compilation_config = None if cfg is None else getattr(cfg, "compilation_config", None)
        except Exception:
            compilation_config = None

    if compilation_config is not None:
        splitting_ops = getattr(compilation_config, "splitting_ops", None)
        if isinstance(splitting_ops, list) and splitting_ops:
            if AMPERE_INDEXER_OP_NAME not in splitting_ops:
                splitting_ops.append(AMPERE_INDEXER_OP_NAME)
            registered = True
    return registered


def _max_logits_bytes(override: int | None = None) -> int:
    if override is not None:
        return max(4096, int(override))
    mb = int(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", str(_DEFAULT_MAX_LOGITS_MB)) or _DEFAULT_MAX_LOGITS_MB)
    return max(1, mb) * 1024 * 1024


def _try_triton_bf16_k_cache_write(k: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor) -> bool:
    """Zero-sync CUDA-graph-safe BF16/FP16 K-cache scatter on Ampere (uses no FP8 / tl.float8e4nv)."""
    if not k.is_cuda:
        return False
    try:
        from vllm.triton_utils import tl, triton
    except Exception:
        return False

    kernel = _get_bf16_scatter_kernel(triton, tl)
    num_tokens = min(int(k.shape[0]), int(slot_mapping.shape[0]))
    if num_tokens == 0 or kv_cache.numel() == 0:
        return True
    head_dim = int(kv_cache.shape[-1])
    block_size = int(kv_cache.shape[1])
    block_d = 1
    while block_d < head_dim:
        block_d <<= 1
    k_c = k[:num_tokens].contiguous()
    slots = slot_mapping[:num_tokens].contiguous()
    kernel[(num_tokens,)](
        k_c,
        k_c.stride(0),
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        slots,
        block_size,
        head_dim,
        BLOCK_D=block_d,
        num_warps=1 if block_d <= 256 else 4,
    )
    return True


_SCATTER_KERNEL = None


def _get_bf16_scatter_kernel(triton, tl):
    global _SCATTER_KERNEL
    if _SCATTER_KERNEL is not None:
        return _SCATTER_KERNEL

    @triton.jit
    def _ampere_write_k_cache_kernel(
        k_ptr,
        k_stride,
        cache_ptr,
        cache_block_stride,
        cache_slot_stride,
        slot_mapping_ptr,
        block_size,
        head_dim,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
        if slot < 0:
            return
        blk = slot // block_size
        off = slot % block_size
        cols = tl.arange(0, BLOCK_D)
        mask = cols < head_dim
        vals = tl.load(k_ptr + tok * k_stride + cols, mask=mask, other=0.0)
        dst = cache_ptr + blk * cache_block_stride + off * cache_slot_stride + cols
        tl.store(dst, vals.to(cache_ptr.dtype.element_ty), mask=mask)

    _SCATTER_KERNEL = _ampere_write_k_cache_kernel
    return _SCATTER_KERNEL


def ampere_write_k_cache(k: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    """Write BF16/FP16 indexer keys ``k [T, D]`` into paged ``kv_cache [B, block_size, D]``.

    Indexes by ``(slot // block_size, slot % block_size)`` so non-contiguous / strided
    block-outermost KV caches (e.g. ``SelfAddressedMLASpec`` / ``BLHNC``) are mutated in place.
    """
    num_tokens = min(int(k.shape[0]), int(slot_mapping.shape[0]))
    if num_tokens == 0 or kv_cache.numel() == 0:
        return
    if _try_triton_bf16_k_cache_write(k, kv_cache, slot_mapping):
        return
    block_size = int(kv_cache.shape[1])
    slots = slot_mapping[:num_tokens].long()
    valid = slots >= 0
    if bool(valid.any()):
        v_slots = slots[valid]
        kv_cache[v_slots // block_size, v_slots % block_size] = k[:num_tokens][valid].to(kv_cache.dtype)


def _merge_topk(
    best_vals: torch.Tensor | None,
    best_idx: torch.Tensor | None,
    tile_vals: torch.Tensor,
    tile_idx: torch.Tensor,
    k_limit: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge a K-tile's top-k candidates with the running top-k (dim=-1)."""
    if best_vals is None or best_idx is None:
        return tile_vals, tile_idx
    comb_vals = torch.cat([best_vals, tile_vals], dim=-1)
    comb_idx = torch.cat([best_idx, tile_idx], dim=-1)
    if comb_vals.shape[-1] <= k_limit:
        return comb_vals, comb_idx
    new_vals, loc = torch.topk(comb_vals, k_limit, dim=-1, largest=True, sorted=False)
    new_idx = comb_idx.gather(-1, loc)
    return new_vals, new_idx


def ampere_gather_paged_k(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    local_cu_seq_lens: torch.Tensor,
    total_seq_lens: int,
) -> torch.Tensor:
    """Gather paged BF16 keys for a prefill chunk into contiguous ``[total_seq_lens, D]``."""
    head_dim = int(kv_cache.shape[-1])
    if total_seq_lens <= 0:
        return kv_cache.new_empty((0, head_dim))
    cu = local_cu_seq_lens.long()
    seq_lens = cu[1:] - cu[:-1]
    block_size = int(kv_cache.shape[1])
    req_ids = torch.repeat_interleave(
        torch.arange(seq_lens.shape[0], device=kv_cache.device, dtype=torch.long),
        seq_lens,
        output_size=int(total_seq_lens),
    )
    pos = torch.arange(int(total_seq_lens), device=kv_cache.device, dtype=torch.long) - cu[req_ids]
    blk = block_table.long()[req_ids, pos // block_size]
    off = pos % block_size
    return kv_cache[blk, off]


def ampere_prefill_mqa_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    prefill_metadata: Any,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    *,
    max_logits_bytes: int | None = None,
) -> None:
    """Compute exact BF16/FP32 MQA logits and top-k indices for all prefill chunks."""
    budget = _max_logits_bytes(max_logits_bytes)
    indices = getattr(prefill_metadata, "shardq_gather_indices", None)
    prefill_q, prefill_weights = q, weights
    if indices is not None and q.shape[0] != indices.shape[0]:
        prefill_q, prefill_weights = q[indices], weights[indices]

    cached_k_flat: torch.Tensor | None = None
    num_heads = int(prefill_q.shape[1])

    for chunk in prefill_metadata.chunks:
        row_start, row_end = int(chunk.token_start), int(chunk.token_end)
        topk_out = topk_indices_buffer[row_start:row_end, :topk_tokens]
        total_k = int(getattr(chunk, "local_total_seq_lens", getattr(chunk, "total_seq_lens", 0)))
        q_total = row_end - row_start
        if total_k <= 0 or q_total <= 0:
            topk_out.fill_(-1)
            continue

        if not getattr(chunk, "skip_kv_gather", False) or cached_k_flat is None:
            local_cu = getattr(chunk, "local_cu_seq_lens", None)
            if local_cu is None:
                local_cu = chunk.cu_seq_lens
            cached_k_flat = ampere_gather_paged_k(kv_cache, chunk.block_table, local_cu, total_k)

        q_chunk = prefill_q[row_start:row_end]
        w_chunk = prefill_weights[row_start:row_end].float()
        ks_all = chunk.cu_seqlen_ks.long()
        ke_all = chunk.cu_seqlen_ke.long()

        # Bound per-step logits tensor [q_len, k_tile] fp32 <= budget.
        max_k_span = max(1, int(getattr(chunk, "max_seqlen_k", total_k)))
        q_step = max(1, min(q_total, max(1, budget // (4 * min(max_k_span, max(topk_tokens, 256))))))
        q_step = min(q_step, 1024)

        for sub0 in range(0, q_total, q_step):
            sub1 = min(q_total, sub0 + q_step)
            q_len = sub1 - sub0
            ks_s = ks_all[sub0:sub1]
            ke_s = ke_all[sub0:sub1]
            k_min = int(ks_s.min().item())
            k_max = int(ke_s.max().item())
            if k_max <= k_min:
                topk_out[sub0:sub1].fill_(-1)
                continue

            q_s = q_chunk[sub0:sub1].float()       # [q_len, H, D]
            w_s = w_chunk[sub0:sub1]               # [q_len, H]
            k_tile = max(1, budget // (4 * q_len * max(num_heads, 1)))
            best_vals: torch.Tensor | None = None
            best_idx: torch.Tensor | None = None

            q_flat = q_s.reshape(q_len * num_heads, -1)
            w_bmm = w_s.unsqueeze(1)               # [q_len, 1, H]
            for t0 in range(k_min, k_max, k_tile):
                t1 = min(k_max, t0 + k_tile)
                tile_len = t1 - t0
                kt = cached_k_flat[t0:t1].float()  # [tile_len, D]
                dot = torch.mm(q_flat, kt.t())     # [q_len * H, tile_len]
                torch.relu_(dot)
                logits = torch.bmm(w_bmm, dot.view(q_len, num_heads, tile_len)).squeeze(1)

                pos = torch.arange(t0, t1, device=q.device, dtype=torch.long)[None, :]
                valid = (pos >= ks_s[:, None]) & (pos < ke_s[:, None])
                logits.masked_fill_(~valid, float("-inf"))
                rel_pos = torch.where(
                    valid,
                    pos - ks_s[:, None],
                    torch.full((q_len, tile_len), -1, dtype=torch.long, device=q.device),
                )
                k_take = min(topk_tokens, tile_len)
                t_vals, t_loc = torch.topk(logits, k_take, dim=-1, largest=True, sorted=False)
                t_idx = rel_pos.gather(1, t_loc)
                best_vals, best_idx = _merge_topk(best_vals, best_idx, t_vals, t_idx, topk_tokens)

            assert best_idx is not None
            k_final = int(best_idx.shape[-1])
            topk_out[sub0:sub1, :k_final] = best_idx.to(torch.int32)
            if k_final < topk_tokens:
                topk_out[sub0:sub1, k_final:] = -1


def _batched_paged_mqa_topk(
    q_b: torch.Tensor,
    w_b: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    eff_seq_lens: torch.Tensor,
    topk_tokens: int,
    budget: int,
) -> torch.Tensor:
    """Core page-tiled BF16/FP32 MQA logits + online top-k for ``[B, N, H, D]`` -> int32 ``[B, N, topk]``."""
    B, N, H, D = q_b.shape
    device = q_b.device
    out = torch.full((B, N, topk_tokens), -1, dtype=torch.int32, device=device)
    if B == 0 or N == 0:
        return out
    max_k = int(eff_seq_lens.max().item())
    if max_k <= 0:
        return out

    # Exact short-context fast path: when every sequence fits within topk_tokens, every valid
    # position [0, eff_seq_lens) is guaranteed to be selected regardless of score.
    if max_k <= topk_tokens:
        pos = torch.arange(max_k, device=device, dtype=torch.int32)[None, None, :]
        valid = pos < eff_seq_lens[:, :, None]
        out[:, :, :max_k] = torch.where(valid, pos.expand(B, N, max_k), -1)
        return out

    block_size = int(kv_cache.shape[1])
    max_pages = (max_k + block_size - 1) // block_size
    pages_per_tile = max(1, budget // max(1, 4 * B * N * H * block_size))
    pages_per_tile = min(pages_per_tile, max_pages)

    best_vals: torch.Tensor | None = None
    best_idx: torch.Tensor | None = None
    q_flat = q_b.reshape(B, N * H, D)
    w_bmm = w_b.reshape(B * N, 1, H)

    for p0 in range(0, max_pages, pages_per_tile):
        p1 = min(max_pages, p0 + pages_per_tile)
        t0 = p0 * block_size
        t1 = min(max_k, p1 * block_size)
        tile_len = t1 - t0
        blk_ids = block_table[:B, p0:p1].clamp_min(0).long()                 # [B, pages]
        kt = kv_cache[blk_ids].reshape(B, (p1 - p0) * block_size, D)[:, :tile_len, :].float()

        kt_t = kt.transpose(1, 2)                                            # [B, D, tile_len]
        dot = torch.bmm(q_flat, kt_t)                                        # [B, N*H, tile_len]
        torch.relu_(dot)
        logits = torch.bmm(w_bmm, dot.view(B * N, H, tile_len)).view(B, N, tile_len)

        pos = torch.arange(t0, t1, device=device, dtype=torch.long)[None, None, :]
        valid = pos < eff_seq_lens[:, :, None]
        logits.masked_fill_(~valid, float("-inf"))
        rel_pos = torch.where(
            valid,
            pos.expand(B, N, tile_len),
            torch.full((B, N, tile_len), -1, dtype=torch.long, device=device),
        )
        k_take = min(topk_tokens, tile_len)
        t_vals, t_loc = torch.topk(logits, k_take, dim=-1, largest=True, sorted=False)
        t_idx = rel_pos.gather(-1, t_loc)
        best_vals, best_idx = _merge_topk(best_vals, best_idx, t_vals, t_idx, topk_tokens)

    assert best_idx is not None
    k_final = int(best_idx.shape[-1])
    out[:, :, :k_final] = best_idx.to(torch.int32)
    return out


def ampere_decode_mqa_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    decode_metadata: Any,
    num_decode_tokens: int,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    *,
    max_logits_bytes: int | None = None,
) -> None:
    """Compute exact BF16/FP32 paged MQA logits and top-k indices for uniform and ragged/MTP decode."""
    if num_decode_tokens <= 0:
        return
    budget = _max_logits_bytes(max_logits_bytes)
    decode_lens = decode_metadata.decode_lens
    block_table = decode_metadata.block_table
    seq_lens = decode_metadata.seq_lens
    B = int(decode_lens.shape[0])
    if B == 0:
        topk_indices_buffer[:num_decode_tokens, :topk_tokens].fill_(-1)
        return

    H, D = int(q.shape[1]), int(q.shape[2])
    needs_padded = bool(getattr(decode_metadata, "requires_padding", False)) or (num_decode_tokens % B != 0)

    if not needs_padded:
        next_n = num_decode_tokens // B
        q_b = q[:num_decode_tokens].float().reshape(B, next_n, H, D)
        w_b = weights[:num_decode_tokens].float().reshape(B, next_n, H)
        if seq_lens.ndim == 2 and seq_lens.shape[1] == next_n:
            eff = seq_lens[:B].long()
        elif seq_lens.ndim == 2 and seq_lens.shape[1] == 1:
            if next_n == 1:
                eff = seq_lens[:B, :1].long()
            else:
                offs = torch.arange(next_n, device=q.device, dtype=torch.long)[None, :]
                eff = (seq_lens[:B, :1].long() - next_n + 1 + offs).clamp_min(0)
        else:
            offs = torch.arange(next_n, device=q.device, dtype=torch.long)[None, :]
            eff = (seq_lens[:B, None].long() - next_n + 1 + offs).clamp_min(0)

        out = _batched_paged_mqa_topk(q_b, w_b, kv_cache, block_table, eff, topk_tokens, budget)
        topk_indices_buffer[:num_decode_tokens, :topk_tokens] = out.reshape(num_decode_tokens, topk_tokens)
        return

    # Ragged / padded decode (e.g. mixed decode_lens under spec decode / short chunked prefill).
    lens_list = [int(x) for x in decode_lens.tolist()]
    tok = 0
    for b, req_len in enumerate(lens_list):
        if req_len <= 0:
            continue
        q_req = q[tok : tok + req_len].float().unsqueeze(0)                  # [1, req_len, H, D]
        w_req = weights[tok : tok + req_len].float().unsqueeze(0)            # [1, req_len, H]
        if seq_lens.ndim == 2 and seq_lens.shape[1] >= req_len:
            eff_b = seq_lens[b, :req_len].long().unsqueeze(0)
        elif seq_lens.ndim == 2:
            offs = torch.arange(req_len, device=q.device, dtype=torch.long)
            eff_b = (seq_lens[b, 0].long() - req_len + 1 + offs).clamp_min(0).unsqueeze(0)
        else:
            offs = torch.arange(req_len, device=q.device, dtype=torch.long)
            eff_b = (seq_lens[b].long() - req_len + 1 + offs).clamp_min(0).unsqueeze(0)
        out_b = _batched_paged_mqa_topk(
            q_req, w_req, kv_cache, block_table[b : b + 1], eff_b, topk_tokens, budget
        )
        topk_indices_buffer[tok : tok + req_len, :topk_tokens] = out_b[0]
        tok += req_len


def ampere_sparse_attn_indexer_impl(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    *,
    attn_metadata_override: Any = None,
    max_logits_bytes: int | None = None,
) -> torch.Tensor:
    """Execute BF16/FP32 Ampere DSA indexer step (cache write + prefill + paged decode)."""
    if attn_metadata_override is not None:
        attn_metadata = attn_metadata_override
    else:
        try:
            from vllm.forward_context import get_forward_context
            attn_metadata = get_forward_context().attn_metadata
        except Exception:
            attn_metadata = None

    if not isinstance(attn_metadata, dict) or k_cache_prefix not in attn_metadata:
        # Dummy / profile run: do not touch DeepGEMM or allocate FP8 workspaces.
        return topk_indices_buffer

    meta = attn_metadata[k_cache_prefix]
    slot_mapping = meta.slot_mapping
    if k is not None and slot_mapping is not None:
        ampere_write_k_cache(k, kv_cache, slot_mapping)

    num_tokens = int(hidden_states.shape[0])
    topk_indices_buffer[:num_tokens, :topk_tokens].fill_(-1)

    prefill_metadata = getattr(meta, "prefill", None)
    if prefill_metadata is not None and getattr(prefill_metadata, "chunks", None):
        ampere_prefill_mqa_topk(
            q, weights, kv_cache, prefill_metadata, topk_tokens, topk_indices_buffer,
            max_logits_bytes=max_logits_bytes,
        )

    if int(getattr(meta, "num_decodes", 0)) > 0 and getattr(meta, "decode", None) is not None:
        ampere_decode_mqa_topk(
            q, weights, kv_cache, meta.decode, int(meta.num_decode_tokens),
            topk_tokens, topk_indices_buffer, max_logits_bytes=max_logits_bytes,
        )

    return topk_indices_buffer


@eager_break_during_capture
def _custom_op_entry(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    weights: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    return ampere_sparse_attn_indexer_impl(
        hidden_states, k_cache_prefix, kv_cache, q, k, weights, topk_tokens, topk_indices_buffer
    )


def _custom_op_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    weights: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    return topk_indices_buffer


def _ensure_custom_op():
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return getattr(torch.ops.vllm, "kaillm_ampere_sparse_attn_indexer", None)
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
        if not hasattr(torch.ops.vllm, "kaillm_ampere_sparse_attn_indexer"):
            direct_register_custom_op(
                op_name="kaillm_ampere_sparse_attn_indexer",
                op_func=_custom_op_entry,
                mutates_args=["kv_cache", "topk_indices_buffer"],
                fake_impl=_custom_op_fake,
            )
        _OP_REGISTERED = True
        return torch.ops.vllm.kaillm_ampere_sparse_attn_indexer
    except Exception:
        return None


class AmpereSparseAttnIndexer(nn.Module):
    """Drop-in Ampere replacement for vLLM's ``SparseAttnIndexer`` (zero DeepGEMM / zero FP8)."""

    def __init__(
        self,
        k_cache: Any,
        quant_block_size: int,
        scale_fmt: str | None,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        compress_ratio: int = 1,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        cache_layout: str | None = None,
        skip_topk_buffer_clear: bool = False,
    ) -> None:
        super().__init__()
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = int(topk_tokens)
        self.head_dim = int(head_dim)
        self.max_model_len = int(max_model_len)
        self.max_total_seq_len = int(max_total_seq_len)
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = bool(skip_k_cache_insert)
        self.skip_topk_buffer_clear = bool(skip_topk_buffer_clear)
        self.use_fp4_cache = False
        self.compress_ratio = int(compress_ratio)
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = int(candidate_block_size)
        self.candidate_write = bool(candidate_write)
        self.cache_layout = cache_layout
        register_ampere_splitting_op()
        self._op = _ensure_custom_op()

    def forward(
        self,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor | None,
        weights: torch.Tensor,
        q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del q_scale
        kv_cache = self.k_cache.kv_cache
        prefix = str(self.k_cache.prefix)
        if self._op is not None and hidden_states.is_cuda:
            return self._op(
                hidden_states, prefix, kv_cache, q, k, weights, self.topk_tokens, self.topk_indices_buffer
            )
        return ampere_sparse_attn_indexer_impl(
            hidden_states, prefix, kv_cache, q, k, weights, self.topk_tokens, self.topk_indices_buffer
        )
