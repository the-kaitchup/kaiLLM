# SPDX-License-Identifier: Apache-2.0
"""Short-convolution metadata for full, mixed-shape Inkling CUDA graphs."""

from dataclasses import dataclass
from functools import lru_cache
import weakref

import torch


_CONV_SLOT_KERNEL = None


def _conv_slot_triton():
    global _CONV_SLOT_KERNEL
    if _CONV_SLOT_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _conv_slot_kernel(BT, SEQ, OUT, n, stride_bt, block_size, BLOCK: tl.constexpr):
            r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            ok = r < n
            s = tl.load(SEQ + r, mask=ok, other=1)
            col = tl.maximum(s - 1, 0) // block_size
            val = tl.load(BT + r.to(tl.int64) * stride_bt + col.to(tl.int64), mask=ok, other=0)
            tl.store(OUT + r, val, mask=ok)

        _CONV_SLOT_KERNEL = _conv_slot_kernel
    return _CONV_SLOT_KERNEL


class _SharedSpecState:
    __slots__ = ("cfg_ref", "accepted", "verify", "pin", "seen", "last_n", "last_acc_ptr", "last_nd_ptr")

    def __init__(self, vllm_config, device, requests: int):
        self.cfg_ref = weakref.ref(vllm_config)
        self.accepted = torch.ones(requests, dtype=torch.int32, device=device)
        self.verify = torch.zeros(requests, dtype=torch.bool, device=device)
        self.pin = torch.device(device).type == "cuda" and torch.cuda.is_available()
        self.seen: set[int] = set()
        self.last_n = -1
        self.last_acc_ptr = 0
        self.last_nd_ptr = 0


_SHARED_SPEC: dict[tuple, _SharedSpecState] = {}


def _shared_spec_state(vllm_config, device, name: str, requests: int) -> _SharedSpecState:
    key = (id(vllm_config), str(torch.device(device)), name, requests)
    st = _SHARED_SPEC.get(key)
    if st is None or st.cfg_ref() is not vllm_config:
        st = _SHARED_SPEC[key] = _SharedSpecState(vllm_config, device, requests)
    return st


@dataclass
class ConvGraphMetadata:
    offsets: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    block_size: int | None
    accepted: torch.Tensor | None = None
    verify: torch.Tensor | None = None
    checkpoint: object = None        # vLLM's MambaPrefillCheckpointMetadata of the step, if it has one (align mode)
    reserved_columns: int = 0        # block columns a query of this step can span, when it may hold reserved states

    def slots(self):
        if self.block_size is None:
            return self.block_table[:, 0]
        kept = self.__dict__.get("_slots")       # once per step's metadata: every convolution of every layer asks
        if kept is None:
            bt, seq = self.block_table, self.seq_lens
            plans = forward_plan_cache() if bt.is_cuda else None
            skey = ("conv_slots", bt.data_ptr(), tuple(bt.shape), bt.stride(0), bt.stride(1),
                    seq.data_ptr(), seq.shape[0], self.block_size)
            if plans is not None and skey in plans:
                kept = plans[skey]
            elif bt.is_cuda and bt.dim() == 2 and bt.stride(1) == 1 and seq.is_contiguous():
                import triton
                n = seq.shape[0]
                out = torch.empty(n, dtype=bt.dtype, device=bt.device)
                _conv_slot_triton()[(triton.cdiv(n, 64),)](
                    bt, seq, out, n, bt.stride(0), self.block_size, BLOCK=64, num_warps=1)
                kept = out
                if plans is not None:
                    plans[skey] = kept
            else:
                ckey = ("conv_col", seq.data_ptr(), seq.shape[0], self.block_size)
                if plans is not None and ckey in plans:
                    column = plans[ckey]
                else:
                    column = ((seq - 1).clamp_min(0) // self.block_size).long()
                    if plans is not None:
                        plans[ckey] = column
                kept = bt.gather(1, column[:, None]).flatten()
                if plans is not None:
                    plans[skey] = kept
            self.__dict__["_slots"] = kept
        return kept


@lru_cache(maxsize=2)
def conv_graph_backend(name="INKLING_SHORT_CONV"):
    from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
    from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionBackend, ShortConvAttentionMetadataBuilder

    # The hybrid runner delivers accepted counts to recognised Mamba builder types.
    # Address-stable buffers are refreshed on every step, including padded requests.
    class Builder(ShortConvAttentionMetadataBuilder):
        _cudagraph_support = AttentionCGSupport.ALWAYS
        supports_update_block_table = False
        needs_causal_conv1d_metadata = False
        reorder_batch_threshold = None

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            AttentionMetadataBuilder.__init__(self, kv_cache_spec, layer_names, vllm_config, device)
            self.spec_tokens = vllm_config.num_speculative_tokens
            self._shared_spec = None
            if self.spec_tokens:
                requests = vllm_config.scheduler_config.max_num_seqs
                self._shared_spec = _shared_spec_state(vllm_config, device, name, requests)
                self.accepted = self._shared_spec.accepted
                self.verify = self._shared_spec.verify
            mode = vllm_config.cache_config.mamba_cache_mode
            if mode not in ("none", "align"):
                raise ValueError(f"Unsupported Inkling convolution cache mode {mode}")
            self.block_size = kv_cache_spec.block_size if mode == "align" else None
            self.checkpoints = None
            if mode == "align" and getattr(kv_cache_spec, "num_prefill_checkpoint_blocks", 0):
                from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
                self.checkpoints = MambaPrefillCheckpointBuilder(vllm_config, kv_cache_spec)

        def _metadata(self, m):
            n = m.num_reqs
            return ConvGraphMetadata(m.query_start_loc, m.seq_lens, m.block_table_tensor, self.block_size,
                                     self.accepted[:n] if self.spec_tokens else None,
                                     self.verify[:n] if self.spec_tokens else None)

        def build_for_cudagraph_capture(self, common_attn_metadata):
            if self.spec_tokens:
                st = self._shared_spec
                st.seen.clear()
                st.last_n = -1
                self.accepted.fill_(1)
                self.verify.zero_()
            return self._metadata(common_attn_metadata)

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False, *,
                  num_accepted_tokens=None, num_decode_draft_tokens_cpu=None):
            m = common_attn_metadata
            if self.spec_tokens:
                if num_accepted_tokens is None or num_decode_draft_tokens_cpu is None:
                    raise ValueError("Inkling speculative convolution requires live accepted counts and request kinds")
                n = m.num_reqs
                st = self._shared_spec
                bid = id(self)
                acc_ptr = num_accepted_tokens.data_ptr()
                nd_ptr = num_decode_draft_tokens_cpu.data_ptr()
                # Every KV-cache group of a step passes the same accepted counts and request kinds, and the groups
                # share these buffers: the first group built in a step copies them, the rest reuse the copy.
                if (bid in st.seen or not st.seen or st.last_n != n
                        or st.last_acc_ptr != acc_ptr or st.last_nd_ptr != nd_ptr):
                    st.seen.clear()
                    st.last_n = n
                    st.last_acc_ptr = acc_ptr
                    st.last_nd_ptr = nd_ptr
                    self.accepted[:n].copy_(num_accepted_tokens[:n], non_blocking=True)
                    # a new page-locked block every step: the host allocator does not hand it out again before
                    # this asynchronous copy has run, so the next step cannot overwrite what it reads
                    kinds = num_decode_draft_tokens_cpu[:n] >= 0
                    self.verify[:n].copy_(kinds.pin_memory() if st.pin else kinds, non_blocking=True)
                st.seen.add(bid)
            md = self._metadata(m)
            if self.checkpoints is not None and m.max_query_len > self.block_size:   # a checkpoint: a longer query
                md.checkpoint = self.checkpoints.build(m, list(range(m.num_reqs)))
                md.reserved_columns = reserved_columns(m.max_query_len, self.block_size)
            return md

    class Backend(ShortConvAttentionBackend):
        @staticmethod
        def get_name():
            return name

        @classmethod
        def supports_device_cpu_query_lens_mismatch(cls) -> bool:
            return True

        @staticmethod
        def get_builder_cls():
            return Builder

    return Backend


def reserved_columns(max_query_len: int, block_size: int) -> int:
    """The most block columns between a query's initial-state column and its running-state column."""
    return (max_query_len + block_size - 1) // block_size + 1


@lru_cache(maxsize=2)
def conv_checkpoint_backend(name="INKLING_SHORT_CONV_CHECKPOINTS"):
    """vLLM's short-conv backend with each step's prefill checkpoint locations on its metadata (`checkpoint`, vLLM's
    MambaPrefillCheckpointMetadata, and `checkpoint_starts`, the requests' query offsets): vLLM's own short-conv builder
    leaves them out, and a convolution that declares checkpoint blocks must write them (conv.write_checkpoints)."""
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
    from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionBackend, ShortConvAttentionMetadataBuilder

    class Builder(ShortConvAttentionMetadataBuilder):
        # every KV cache group builds its own metadata: another group's, re-pointed at this group's block table,
        # would carry that group's checkpoint blocks (and loses the attributes added here)
        supports_update_block_table = False

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            self.checkpoints = MambaPrefillCheckpointBuilder(vllm_config, kv_cache_spec)

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
            md = super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
            m = common_attn_metadata
            md.checkpoint = self.checkpoints.build(m, list(range(m.num_reqs))) if md.num_prefills else None
            md.checkpoint_starts = m.query_start_loc
            md.reserved_columns = 0
            if md.num_prefills and m.max_query_len > self.kv_cache_spec.block_size:
                md.reserved_columns = reserved_columns(m.max_query_len, self.kv_cache_spec.block_size)
                md.reserved_block_table = m.block_table_tensor
                md.reserved_seq_lens = m.seq_lens
                md.reserved_block_size = self.kv_cache_spec.block_size
            return md

    class Backend(ShortConvAttentionBackend):
        @staticmethod
        def get_name():
            return name

        @staticmethod
        def get_builder_cls():
            return Builder

    return Backend


def forward_plan_cache():
    """One cache per forward. The runner reuses metadata across warmup and capture."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return {}
    context = get_forward_context()
    cache = getattr(context, "_inkling_plans", None)
    if cache is None:
        context._inkling_plans = cache = {}
    return cache


def gather_plan(md, tokens, taps):
    """Return fixed-shape gathers for real tokens and a mask for padded tokens."""
    key = ("convolution", id(md), tokens, taps)
    cache = forward_plan_cache() if md.offsets.is_cuda else {}
    if key in cache:
        return cache[key]
    starts, ends = md.offsets[:-1], md.offsets[1:]
    lens = ends - starts
    requests = starts.shape[0]
    history = taps - 1
    indices = torch.arange(tokens, device=starts.device, dtype=starts.dtype)
    owners = torch.searchsorted(ends.contiguous(), indices, right=True).clamp_max(requests - 1)
    local = indices - starts[owners]
    prior = torch.arange(taps, device=starts.device) - history
    slot_rows = torch.arange(requests, device=starts.device)[:, None] * history
    window_rows = torch.where(local[:, None] + prior >= 0, requests * history + indices[:, None] + prior,
                              owners[:, None] * history + local[:, None] + prior + history)
    end_local = lens[:, None] + prior[:-1]
    history_rows = torch.where(end_local >= 0, requests * history + starts[:, None] + end_local,
                               slot_rows + history + end_local)
    slots = md.slots()
    valid = indices < ends[-1]
    starts_with_history = (md.seq_lens > lens) & (slots > 0)
    plan = slots, starts_with_history, lens, valid, window_rows, history_rows
    cache[key] = plan
    return plan


def spec_graph_plan(md, tokens: int, skip_verify: bool = True):
    """Cached per-step metadata for single-pass Triton ConvGraphMetadata conv (zero host sync)."""
    key = ("conv_triton_graph", id(md), tokens, skip_verify)
    cache = forward_plan_cache() if md.offsets.is_cuda else {}
    if key in cache:
        return cache[key]
    starts, ends = md.offsets[:-1], md.offsets[1:]
    lens = ends - starts
    requests = starts.shape[0]
    slots = md.slots().to(torch.int64).contiguous()
    init = ((md.seq_lens > lens) & (slots > 0)).contiguous()
    indices = torch.arange(tokens, device=starts.device, dtype=starts.dtype)
    owners = torch.searchsorted(ends.contiguous(), indices, right=True).clamp_max(requests - 1)
    tok_lp = (indices - starts[owners]).to(torch.int32).contiguous()
    tok_valid = (indices < ends[-1]).contiguous()
    tok_sidx = slots[owners].contiguous()
    tok_init = init[owners].contiguous()
    if skip_verify and md.verify is not None:
        tok_pf = (tok_valid & (~md.verify[owners])).contiguous()
    else:
        tok_pf = tok_valid
    plan = (slots, tok_lp, tok_sidx, tok_init, tok_pf, tok_valid)
    cache[key] = plan
    return plan


def conv_mixed(state, x, weight, offset, md, dynamic, heads, out_dtype, *, prefill_only=False, residual=None):
    """Execute convolution using only device data for request boundaries and state."""
    if x.is_cuda:
        from .triton_conv import conv_prefill_graph
        out = torch.empty_like(x, dtype=out_dtype)
        plan = spec_graph_plan(md, x.shape[0], skip_verify=prefill_only)
        conv_prefill_graph(state.states(), x, weight, offset, md, *plan, out, dynamic, heads,
                           residual=residual, skip_verify=prefill_only)
        return out
    import math
    from .triton_conv import store_conv_history

    tokens, channels = x.shape
    taps = state.n_conv
    history = taps - 1
    slots, init, lengths, valid, win, new = gather_plan(md, tokens, taps)
    states = state.states()
    prior = states[slots.long(), offset:offset + channels, :history].transpose(1, 2).float()
    prior = torch.where(init[:, None, None], prior, 0.)
    values = x.float()
    buffer = torch.cat((prior.reshape(-1, channels), values), dim=0)
    window = buffer[win]
    output = (window * weight.float().t()[None]).sum(1)
    if dynamic is not None:
        lagged = window.flip(1).reshape(tokens, taps, heads, channels // heads)
        dynamic_taps = dynamic.float().reshape(tokens, heads, taps).transpose(1, 2)
        output = output + (lagged * dynamic_taps[..., None]).sum(1).reshape(tokens, channels)
    scale = 1. / math.sqrt((2 if dynamic is not None else 1) * taps + 1)
    result = torch.where(valid[:, None], (values + output) * scale, 0.).to(out_dtype)
    if history:
        if prefill_only:
            lengths = torch.where(md.verify, 0, lengths)
        store_conv_history(states, offset, slots, lengths, buffer[new])
    return result if residual is None else (residual + result)


def conv_spec_mixed(state, x, weight, offset, md, dynamic, heads, out_dtype, residual=None):
    """Prefill commits its entire chunk. Verification retains each candidate state."""
    from .triton_conv import conv_verify_graph

    out = conv_mixed(state, x, weight, offset, md, dynamic, heads, out_dtype, prefill_only=True, residual=residual)
    conv_verify_graph(state.states(), x, weight, offset, md, out, dynamic, heads, residual=residual)
    return out
