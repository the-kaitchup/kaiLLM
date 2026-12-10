# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 attention for kaiLLM: one paged KV cache per layer visit (48 cache slots for 24 physical layers),
relative-position bias + per-query sink (llama.cpp semantics, see ref.attention), sliding window on the SWA layers.

Full-attention slots are FullAttentionSpec layers, sliding ones SlidingWindowSpec layers (vLLM frees the blocks
below the window; the kernels never read them). Decode-only batches replay as full CUDA graphs. The cache view is
vLLM's logical [blocks, kv_heads, block_size, K | V] page (strides set by the KV layout).

Implementations (KAILLM_INKLING_ATTN = auto | torch | triton): torch = gather + softmax per request (reference,
CPU and GPU); triton = paged kernel with the bias computed on the fly (inkling/triton_attention.py).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from . import blackwell

IMPL = os.environ.get("KAILLM_INKLING_ATTN", "auto")


# ----------------------------------------------------------------------------------------------------------------
# torch reference over the paged cache

_UNIT_SCALE: dict = {}


def write_kv(cache: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    """cache [B, Hkv, bs, 2D] (logical view), k / v [T, Hkv, D], slot_mapping [>= T] (-1 = padding).

    CUDA: vLLM's reshape_and_cache_flash on the K and V halves of the page (strided heads, padded slots skipped, no
    host synchronisation: CUDA-graph safe); FP8 caches take float32 rows (one E4M3 rounding, saturating)."""
    T = k.shape[0]
    D = k.shape[-1]
    if cache.is_cuda and slot_mapping.dtype == torch.int64:
        from vllm import _custom_ops as ops
        page = cache.transpose(1, 2)                                   # [B, bs, Hkv, 2D]
        fp8 = cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        src_dtype = torch.float32 if fp8 else cache.dtype
        one = _UNIT_SCALE.get(cache.device)
        if one is None:
            one = _UNIT_SCALE[cache.device] = torch.ones(1, dtype=torch.float32, device=cache.device)
        kc = k if (k.dtype == src_dtype and k.is_contiguous()) else k.to(src_dtype).contiguous()
        vc = v if (v.dtype == src_dtype and v.is_contiguous()) else v.to(src_dtype).contiguous()
        ops.reshape_and_cache_flash(kc, vc, page[..., :D],
                                    page[..., D:], slot_mapping[:T], "fp8_e4m3" if fp8 else "auto", one, one)
        return kc, vc
    bs = cache.shape[2]
    s = slot_mapping[:T].long()
    ok = s >= 0
    if not bool(ok.all()):
        s, k, v = s[ok], k[ok], v[ok]
    blk, off = s // bs, s % bs
    cache[blk, :, off, :D] = k.to(cache.dtype)
    cache[blk, :, off, D:] = v.to(cache.dtype)


def read_kv(cache: torch.Tensor, block_row: torch.Tensor, start: int, end: int, D: int):
    """Keys / values [end - start, Hkv, D] at positions [start, end) of one request (block_row: its block table)."""
    bs = cache.shape[2]
    pos = torch.arange(start, end, device=cache.device)
    blk = block_row[pos // bs].long()
    kv = cache[blk, :, pos % bs, :]                       # [P, Hkv, 2D]
    return kv[..., :D], kv[..., D:]


# ----------------------------------------------------------------------------------------------------------------
# the cache as 16-token pages

def pages16_enabled(device) -> bool:
    """KAILLM_INKLING_PAGES16 = 1 / 0; by default on AMD RDNA GPUs (ROCm)."""
    env = os.getenv("KAILLM_INKLING_PAGES16")
    return env != "0" if env is not None else blackwell.is_rocm_rdna(device)


def _pages16_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def table(BT, OUT, cols, stride_bt, M, r, RP: tl.constexpr, BLOCK: tl.constexpr):
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        j = tl.arange(0, RP)
        blk = tl.load(BT + tl.program_id(0) * stride_bt + c, mask=c < cols, other=0).to(tl.int32)
        tl.store(OUT + tl.program_id(0) * cols * r + c[:, None] * r + j[None, :], blk[:, None] * M + j[None, :],
                 mask=(c < cols)[:, None] & (j < r)[None, :])

    @triton.jit
    def slots(SLOT, OUT, n, bs, M, BLOCK: tl.constexpr):
        t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        s = tl.load(SLOT + t, mask=t < n, other=-1)
        blk = s // bs
        off = s - blk * bs
        tl.store(OUT + t, tl.where(s >= 0, (blk * M + off // 16) * 16 + off % 16, s), mask=t < n)

    @triton.jit
    def table_and_slots(BT, OUT, SLOT, SLOT_OUT, cols, stride_bt, slot_n, bs, M, r,
                        RP: tl.constexpr, BLOCK: tl.constexpr):
        p0 = tl.program_id(0)
        p1 = tl.program_id(1)
        c = p1 * BLOCK + tl.arange(0, BLOCK)
        j = tl.arange(0, RP)
        blk = tl.load(BT + p0 * stride_bt + c, mask=c < cols, other=0).to(tl.int32)
        tl.store(OUT + p0 * cols * r + c[:, None] * r + j[None, :], blk[:, None] * M + j[None, :],
                 mask=(c < cols)[:, None] & (j < r)[None, :])
        if p0 == 0 and p1 == 0:
            for s0 in range(0, slot_n, BLOCK):
                t = s0 + tl.arange(0, BLOCK)
                s = tl.load(SLOT + t, mask=t < slot_n, other=-1)
                sb = s // bs
                so = s - sb * bs
                tl.store(SLOT_OUT + t, tl.where(s >= 0, (sb * M + so // 16) * 16 + so % 16, s), mask=t < slot_n)

    return table, slots, table_and_slots


_PAGES16: list = []


def pages16(cache: torch.Tensor, md):
    """(cache, md) with the KV cache addressed as 16-token pages, for the kernels written for that page size.

    vLLM raises the attention block size of a hybrid model to a multiple of 16 when the convolution state of a
    request (which grows with the draft tokens) no longer fits one 16-token page.  A block still holds its tokens in
    order, so page p of block b is block b * M + p of a view whose block stride is 16 tokens (M = pages per block
    stride), with the same head and token strides: the block table and the slot mapping are rewritten for that view
    (two launches per forward, shared by every layer), the memory is the same.  Returned unchanged when it does not
    apply."""
    bs = cache.shape[2] if cache.dim() == 4 else 16
    s0, s2 = (cache.stride(0), cache.stride(2)) if cache.dim() == 4 else (0, 1)
    if (bs == 16 or bs % 16 or md is None or not cache.is_cuda or s0 % (16 * s2) or cache.shape[0] < 1
            or md.block_table.dim() != 2 or md.slot_mapping.dtype != torch.int64 or not pages16_enabled(cache.device)):
        return cache, md
    import triton
    from dataclasses import replace
    from .conv_graph import forward_plan_cache
    r, M = bs // 16, s0 // (16 * s2)
    view = torch.as_strided(cache, ((cache.shape[0] - 1) * M + r, cache.shape[1], 16, cache.shape[3]),
                            (16 * s2, cache.stride(1), s2, cache.stride(3)))
    bt, slot = md.block_table, md.slot_mapping
    bt_key = ("pages16_bt", bt.data_ptr(), tuple(bt.shape), bt.stride(0), bs, M)
    slot_key = ("pages16_slot", slot.data_ptr(), slot.shape[0], bs, M)
    plans = forward_plan_cache()
    bt16 = plans.get(bt_key)
    slot16 = plans.get(slot_key)
    if bt16 is None or slot16 is None:
        if not _PAGES16:
            _PAGES16.extend(_pages16_kernels())
        table, slots, table_and_slots = _PAGES16
        n, cols = bt.shape
        if bt16 is None and slot16 is None and n > 0 and cols > 0 and slot.shape[0] <= 256:
            bt16 = torch.empty(n, cols * r, dtype=torch.int32, device=bt.device)
            slot16 = torch.empty_like(slot)
            if bt.stride(1) != 1 or bt.dtype != torch.int32:
                bt = bt.to(torch.int32).contiguous()
            table_and_slots[(n, triton.cdiv(cols, 64))](
                bt, bt16, slot.contiguous(), slot16, cols, bt.stride(0), slot.shape[0], bs, M, r,
                RP=triton.next_power_of_2(r), BLOCK=64, num_warps=1)
            plans[bt_key] = bt16
            plans[slot_key] = slot16
        else:
            if bt16 is None:
                bt16 = torch.empty(n, cols * r, dtype=torch.int32, device=bt.device)
                if bt.stride(1) != 1 or bt.dtype != torch.int32:
                    bt = bt.to(torch.int32).contiguous()
                table[(n, triton.cdiv(cols, 64))](bt, bt16, cols, bt.stride(0), M, r, RP=triton.next_power_of_2(r),
                                                   BLOCK=64, num_warps=1)
                plans[bt_key] = bt16
            if slot16 is None:
                slot16 = torch.empty_like(slot)
                slots[(triton.cdiv(slot.shape[0], 256),)](slot.contiguous(), slot16, slot.shape[0], bs, M, BLOCK=256,
                                                          num_warps=1)
                plans[slot_key] = slot16
    return view, replace(md, block_table=bt16, slot_mapping=slot16)


def rel_attention_torch(q, rel, sink, bias, positions, cache, md, scale: float, window: int | None, extent: int):
    """q [T, H, D], rel [T, H, n_rel], sink [T, H], bias [extent, n_rel] -> [T, H, D] (float32 math)."""
    from .ref import attention
    T, H, D = q.shape
    out = q.new_empty(T, H, D)
    qsl = md.query_start_loc_cpu.tolist()
    seq = (md.seq_lens_cpu if md.seq_lens_cpu is not None else md.seq_lens.cpu()).tolist()
    for r in range(md.num_reqs):
        a, b = qsl[r], qsl[r + 1]
        if b <= a:
            continue
        L = seq[r]
        qpos = positions[a:b]
        first = 0 if window is None else max(0, int(qpos[0]) - window + 1)
        k, v = read_kv(cache, md.block_table[r], first, L, D)
        kpos = torch.arange(first, L, device=q.device)
        out[a:b] = attention(q[a:b], k, v, rel[a:b], bias, sink[a:b], qpos, kpos, scale, window,
                             extent).to(out.dtype)
    return out


# ----------------------------------------------------------------------------------------------------------------
# vLLM backend (metadata only: the model calls the kernels itself)

@dataclass
class InklingAttnMetadata:
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor | None
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    tiles: torch.Tensor | None = None        # decode-only batches: persistent (request, 0) tiles (CUDA graphs)
    verify_width: int = 1
    one_pass_decode: bool = False
    all_zero_ctx: bool = False


def _backend_classes():
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import (AttentionBackend, AttentionCGSupport, AttentionImplBase,
                                           AttentionMetadataBuilder, CommonAttentionMetadata)
    from vllm.v1.kv_cache_interface import AttentionSpec

    class InklingAttnMetadataBuilder(AttentionMetadataBuilder[InklingAttnMetadata]):
        # The torch reference reads metadata on the host. The Triton path computes
        # prefill tiles during replay from the runner's persistent query offsets.
        _cudagraph_support: ClassVar[AttentionCGSupport] = (
            AttentionCGSupport.ALWAYS if IMPL in ("auto", "triton") else AttentionCGSupport.NEVER
        )

        def __init__(self, kv_cache_spec: AttentionSpec, layer_names, vllm_config: VllmConfig, device):
            self.kv_cache_spec = kv_cache_spec
            self._vllm_config = vllm_config
            self.max_verify_width = vllm_config.num_speculative_tokens + 1
            self.adaptive_verification = bool(
                vllm_config.speculative_config is not None
                and getattr(vllm_config.speculative_config, "enable_adaptive_verification", False)
            )
            n = max(int(vllm_config.scheduler_config.max_num_seqs), 1)
            self.decode_tiles = torch.stack([torch.arange(n, dtype=torch.int32), torch.zeros(n, dtype=torch.int32)],
                                            dim=1).to(device)

        def build(self, common_prefix_len, common_attn_metadata: CommonAttentionMetadata, fast_build=False):
            m = common_attn_metadata
            seq_cpu = getattr(m, "seq_lens_cpu_upper_bound", None)
            if seq_cpu is None and IMPL == "torch":
                seq_cpu = m.seq_lens.cpu()
            tiles = None
            if m.max_query_len <= 1 and m.num_reqs <= self.decode_tiles.shape[0]:
                tiles = self.decode_tiles[:max(m.num_reqs, 1)]
            all_zero_ctx = False
            if tiles is None and m.max_query_len > 1:
                if m.num_reqs == 1:
                    all_zero_ctx = (m.max_seq_len == m.max_query_len)
                elif seq_cpu is not None and m.query_start_loc_cpu is not None:
                    q_lens_cpu = m.query_start_loc_cpu[1:m.num_reqs + 1] - m.query_start_loc_cpu[:m.num_reqs]
                    all_zero_ctx = bool((seq_cpu[:m.num_reqs] == q_lens_cpu).all())
            vw = m.max_query_len if 1 < m.max_query_len <= self.max_verify_width else 1
            if self.adaptive_verification and 1 < m.max_query_len <= self.max_verify_width:
                vw = self.max_verify_width
            return InklingAttnMetadata(
                num_reqs=m.num_reqs, num_actual_tokens=m.num_actual_tokens, max_query_len=m.max_query_len,
                max_seq_len=m.max_seq_len, query_start_loc=m.query_start_loc,
                query_start_loc_cpu=m.query_start_loc_cpu, seq_lens=m.seq_lens, seq_lens_cpu=seq_cpu,
                block_table=m.block_table_tensor, slot_mapping=m.slot_mapping, tiles=tiles,
                verify_width=vw, all_zero_ctx=all_zero_ctx)

        def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata):
            # Ensure Quest sparse-attention buffers exist BEFORE CUDA graph capture enters stream-capture mode
            # so FULL verify graphs (--trust-me-bro --dspark) capture Quest-in-Verify instead of dense attention.
            if not torch.cuda.is_current_stream_capturing():
                ctx = self._vllm_config.compilation_config.static_forward_context
                for layer in ctx.values():
                    if isinstance(layer, InklingKVCache):
                        layer.ensure_quest_buffers()
            md = self.build(0, common_attn_metadata)
            md.all_zero_ctx = False
            if self.adaptive_verification:
                t_act = int(common_attn_metadata.num_actual_tokens)
                if t_act == 1:
                    md.tiles = self.decode_tiles[:1]
                    md.verify_width = 1
                elif 1 < t_act < md.verify_width:
                    md.verify_width = t_act
            return md

    class InklingAttnImpl(AttentionImplBase):
        def __init__(self, *args, **kwargs):
            pass

    class InklingAttnBackend(AttentionBackend):
        supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16, torch.float32]
        supported_kv_cache_dtypes: ClassVar[list] = ["auto", "float16", "bfloat16", "float32", "fp8", "fp8_e4m3"]

        @staticmethod
        def get_name() -> str:
            return "INKLING_REL"

        @classmethod
        def supports_device_cpu_query_lens_mismatch(cls) -> bool:
            return True

        @staticmethod
        def get_builder_cls():
            return InklingAttnMetadataBuilder

        @staticmethod
        def get_impl_cls():
            return InklingAttnImpl

        @classmethod
        def get_supported_head_sizes(cls) -> list[int]:
            return []

        @classmethod
        def supports_head_size(cls, head_size: int) -> bool:
            return True

        @classmethod
        def supports_compute_capability(cls, capability) -> bool:
            return True

        @classmethod
        def supports_sink(cls) -> bool:
            return True

    return InklingAttnBackend


_BACKEND = None


def inkling_attn_backend():
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _backend_classes()
    return _BACKEND


class InklingKVCache(nn.Module):
    """KV cache owner of one layer visit (vLLM AttentionLayerBase; name model.slots.<slot>.attn)."""

    def __init__(self, num_kv_heads: int, head_dim: int, dtype: torch.dtype, prefix: str, cache_config,
                 window: int | None = None):
        super().__init__()
        self.window = window if (window and os.getenv("KAILLM_INKLING_SWA_CACHE", "1") != "0") else None
        from vllm.config import get_current_vllm_config
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
        if AttentionLayerBase not in type(self).__mro__:
            raise TypeError("use make_kv_cache()")
        self.kv_cache = torch.tensor([])
        self.quest_kmin: torch.Tensor | None = None
        self.quest_kmax: torch.Tensor | None = None
        self.num_kv_heads, self.head_dim, self.dtype = num_kv_heads, head_dim, dtype
        self.prefix, self.cache_config = prefix, cache_config
        ctx = get_current_vllm_config().compilation_config.static_forward_context
        if prefix in ctx:
            raise ValueError(f"Duplicate layer name: {prefix}")
        ctx[prefix] = self

    def get_kv_cache_spec(self, vllm_config):
        """Sliding layers: a SlidingWindowSpec (vLLM releases blocks below the window; the kernels never read them)."""
        from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
        if self.window:
            return SlidingWindowSpec(block_size=self.cache_config.block_size, num_kv_heads=self.num_kv_heads,
                                     head_size=self.head_dim, dtype=self.dtype, sliding_window=self.window)
        return FullAttentionSpec(block_size=self.cache_config.block_size, num_kv_heads=self.num_kv_heads,
                                 head_size=self.head_dim, dtype=self.dtype)

    def get_attn_backend(self):
        return inkling_attn_backend()

    def metadata(self):
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata
        return None if md is None else (md[self.prefix] if isinstance(md, dict) else md)

    def ensure_quest_buffers(self):
        """Lazily allocate BF16 per-page K min/max metadata for Quest sparse global attention."""
        if self.window is not None:
            return None, None
        if blackwell.trust_me_bro_level() < 1 or os.environ.get("KAILLM_T2_QUEST", "1") == "0":
            return None, None
        c = self.kv_cache
        if not c.is_cuda or c.numel() == 0 or c.dtype not in (torch.bfloat16, torch.float16) or c.shape[2] != 16:
            return None, None
        num_blocks, hkv = c.shape[0], c.shape[1]
        d = self.head_dim
        if (self.quest_kmin is None or self.quest_kmin.shape != (num_blocks, hkv, d)
                or self.quest_kmin.device != c.device or self.quest_kmin.dtype != c.dtype):
            if torch.cuda.is_current_stream_capturing():
                return None, None
            self.quest_kmin = torch.zeros((num_blocks, hkv, d), dtype=c.dtype, device=c.device)
            self.quest_kmax = torch.zeros((num_blocks, hkv, d), dtype=c.dtype, device=c.device)
        return self.quest_kmin, self.quest_kmax


_KV_CLS = None


def make_kv_cache(*args, **kwargs) -> InklingKVCache:
    global _KV_CLS
    if _KV_CLS is None:
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
        _KV_CLS = type("InklingKVCacheLayer", (InklingKVCache, AttentionLayerBase), {})
    return _KV_CLS(*args, **kwargs)


def attend(cache_layer: InklingKVCache, q, k, v, rel, sink, bias, positions, scale, window, extent):
    """Write k / v of the scheduled tokens into the slot's cache, then attend.  Without metadata (vLLM's profile
    run) the call attends within the batch as one sequence (the result is unused)."""
    md = cache_layer.metadata()
    if md is None:
        if q.is_cuda and q.shape[0] > 512 and blackwell.enabled(q):   # Blackwell: no T x T reference to profile
            return torch.zeros_like(q)
        from .ref import attention
        pos = torch.arange(q.shape[0], device=q.device)
        return attention(q, k, v, rel, bias, sink, pos, pos, scale, window, extent).to(q.dtype)
    kv_written = write_kv(cache_layer.kv_cache, k, v, md.slot_mapping)
    use_triton = q.is_cuda and IMPL in ("auto", "triton")
    if use_triton:
        from .triton_attention import rel_attention_triton
        kc, vc = kv_written if isinstance(kv_written, tuple) else (None, None)
        qkmin, qkmax = cache_layer.ensure_quest_buffers()
        return rel_attention_triton(q, rel, sink, bias, positions, cache_layer.kv_cache, md, scale, window, extent,
                                    k_contig=kc, v_contig=vc, quest_kmin=qkmin, quest_kmax=qkmax)
    return rel_attention_torch(q, rel, sink, bias, positions, cache_layer.kv_cache, md, scale, window, extent)


def attend_prepped(cache_layer: InklingKVCache, q, rel, sink, bias, positions, scale, window, extent,
                   k_contig=None, v_contig=None, gate=None):
    """Attend when k/v have already been written into cache_layer.kv_cache by post_proj_write_kv_cuda.  gate: see
    rel_attention_triton (the result may then be the gated 16-bit output and its q8_1)."""
    md = cache_layer.metadata()
    if md is None:
        return torch.zeros_like(q, dtype=torch.float32)
    from .triton_attention import rel_attention_triton
    qkmin, qkmax = cache_layer.ensure_quest_buffers()
    return rel_attention_triton(q, rel, sink, bias, positions, cache_layer.kv_cache, md, scale, window, extent,
                                k_contig=k_contig, v_contig=v_contig, quest_kmin=qkmin, quest_kmax=qkmax, gate=gate)


def triton_available() -> bool:
    try:
        from . import triton_attention  # noqa: F401
        return True
    except Exception:
        return False


__all__ = ["attend", "attend_prepped", "make_kv_cache", "inkling_attn_backend", "write_kv", "read_kv", "rel_attention_torch",
           "InklingAttnMetadata", "math"]
