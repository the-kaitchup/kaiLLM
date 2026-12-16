# SPDX-License-Identifier: Apache-2.0
"""Fused GDN decode for long speculative verifications (KAILLM_GDN_SPEC_TRITON=0 disables).

vLLM's fused GDN spec-decode path (gated delta-rule update + gated RMSNorm reading q/k/v and a/b in place, after the
causal conv) runs the CUDA op fused_gdn_decode_post_conv_mtp, which takes at most MAX_FUSED_GDN_MTP_TOKENS = 8
tokens per request.  A 16-token DSpine verification falls back to the unfused path (sigmoid-gated delta-rule kernel,
separate gated RMSNorm, copies of b / a and the core output).  vLLM ships a Triton port of the same fused kernel
(written for ROCm; any number of tokens, same state reads and writes, outputs rounded like the unfused path).  This
raises the limit to 32 and sends requests of more than 8 tokens to the Triton port; up to 8 keep the CUDA op.
KAILLM_GDN_DEFERRED=1: verifications above the CUDA limit (8) run gdn_deferred instead, storing one state per step and
layer instead of one per token (bit-identical outputs); up to 8 tokens the CUDA op stays faster for B=1.
KAILLM_GDN_SINGLE_SLOT=1 (implies the deferred kernel for every verification length; requires mamba_cache_mode='none',
and V2 model runner when --max-num-seqs > 1): vLLM allocates ONE state block per GDN/PLE layer and request instead of
1 + num_speculative_tokens (MambaSpec num_speculative_blocks = 0), the verification's state indices name that block in
every column, and gdn_deferred recomputes each request's accepted state in place (keyed per MRV2 req_index for
multi-sequence batches and mixed prefill+spec-decode).  Same bit-exact outputs; frees 5x-32x GDN KV blocks and
eliminates K redundant FP32 state writes per layer per step.
"""
from __future__ import annotations

import os

import torch

MAX_TOKENS = 32
DEFAULT_MAX_SINGLE_SLOT_SEQS = 64

_STEP_STATE: dict[str, object] = {"req_idx": None, "in_capture": False}


def _patch_mamba_spec_single_slot(layer_cls) -> None:
    if getattr(layer_cls, "_kai_single_slot_spec", False):
        return
    from dataclasses import replace

    from vllm.v1.kv_cache_interface import MambaSpec

    original_spec = layer_cls.get_kv_cache_spec

    def get_kv_cache_spec(self, vllm_config):
        spec = original_spec(self, vllm_config)
        if (
            isinstance(spec, MambaSpec)
            and spec.num_speculative_blocks
            and getattr(spec, "mamba_cache_mode", "none") != "align"
        ):
            spec = replace(spec, num_speculative_blocks=0)
        return spec

    layer_cls.get_kv_cache_spec = get_kv_cache_spec
    layer_cls._kai_single_slot_spec = True


def _install_qwen4_ple_single_slot() -> None:
    """Also set num_speculative_blocks=0 on Qwen4ExpPLELayer so MambaHybridModelState's
    uniform MambaSpec check passes (PLE short_conv only ever reads column 0 of the block table)."""
    for mod_path in (
        "vllm.models.qwen4_exp.nvidia.ple_layer",
        "vllm.models.qwen4_exp.amd.ple_layer",
    ):
        try:
            mod = __import__(mod_path, fromlist=["Qwen4ExpPLELayer"])
            ple_cls = getattr(mod, "Qwen4ExpPLELayer", None)
            if ple_cls is not None:
                _patch_mamba_spec_single_slot(ple_cls)
        except Exception:
            continue


def _install_req_tracking(gdn_deferred) -> None:
    """Hook MRV2 MambaHybridModelState to track per-request slot indices and per-slot epochs."""
    try:
        from vllm.v1.worker.gpu.model_states import mamba_hybrid
    except ImportError:
        return
    cls = getattr(mamba_hybrid, "MambaHybridModelState", None)
    if cls is None or getattr(cls, "_kai_gdn_req_tracking", False):
        return

    orig_add = cls.add_request
    orig_prepare = cls.prepare_attn

    def add_request(self, req_index: int, new_req_data):
        out = orig_add(self, req_index, new_req_data)
        gdn_deferred.invalidate(int(req_index))
        return out

    def prepare_attn(self, input_batch, *args, **kwargs):
        for_capture = bool(kwargs.get("for_capture", args[5] if len(args) > 5 else False))
        prev_req = _STEP_STATE["req_idx"]
        prev_cap = _STEP_STATE["in_capture"]
        if for_capture:
            _STEP_STATE["req_idx"] = None
            _STEP_STATE["in_capture"] = True
        else:
            is_prefill = getattr(input_batch, "is_prefilling_np", None)
            if is_prefill is not None:
                runs_as_dec = getattr(input_batch, "prefill_runs_as_decode_np", None)
                if runs_as_dec is not None:
                    is_prefill = is_prefill & ~runs_as_dec
                if bool(is_prefill.any()):
                    idx_np = getattr(input_batch, "idx_mapping_np", None)
                    if idx_np is not None:
                        gdn_deferred.invalidate(idx_np[is_prefill])
            _STEP_STATE["req_idx"] = getattr(input_batch, "idx_mapping", None)
            _STEP_STATE["in_capture"] = False
        try:
            return orig_prepare(self, input_batch, *args, **kwargs)
        finally:
            _STEP_STATE["req_idx"] = prev_req
            _STEP_STATE["in_capture"] = prev_cap

    cls.add_request = add_request
    cls.prepare_attn = prepare_attn
    cls._kai_gdn_req_tracking = True


def _install_builder_hooks(single: bool) -> None:
    """Hook GDNAttentionMetadataBuilder to widen single-slot state indices and stage per-request slot IDs."""
    from dataclasses import replace

    from vllm.v1.attention.backends import gdn_attn

    builder = gdn_attn.GDNAttentionMetadataBuilder
    if getattr(builder, "_kai_gdn_deferred_hooks", False):
        return
    original_build = builder.build
    original_update = builder.update_block_table
    original_capture = builder.build_for_cudagraph_capture

    def widen(self, md):
        if not single:
            return md
        idx = md.spec_state_indices_tensor
        width = self.num_spec + 1
        if idx is not None and idx.dim() == 2 and idx.shape[1] < width:
            md = replace(md, spec_state_indices_tensor=idx[:, :1].expand(-1, width))
        return md

    def attach_req_idx(self, md):
        if md.spec_sequence_masks is None:
            return md
        max_seqs = int(getattr(getattr(self.vllm_config, "scheduler_config", None), "max_num_seqs", 1) or 1)
        if max_seqs <= 1:
            return md
        idx_t = md.spec_state_indices_tensor
        if idx_t is None:
            return md
        staged = idx_t.data_ptr() == self.spec_state_indices_tensor.data_ptr()
        buf = getattr(self, "_kai_spec_req_idx", None)
        if buf is None or buf.shape[0] < self.decode_cudagraph_max_bs or buf.device != idx_t.device:
            buf = torch.full(
                (max(self.decode_cudagraph_max_bs, idx_t.shape[0]),),
                -1,
                dtype=torch.int32,
                device=idx_t.device,
            )
            self._kai_spec_req_idx = buf
        if _STEP_STATE["in_capture"]:
            bs = int(idx_t.shape[0])
            buf[:bs].fill_(-1)
            md._kai_spec_req_idx = buf[:bs]
            return md
        req_idx = _STEP_STATE["req_idx"]
        if req_idx is None:
            raise RuntimeError(
                "KAILLM_GDN_SINGLE_SLOT/DEFERRED with --max-num-seqs > 1 requires MRV2 MambaHybridModelState"
            )
        if md.num_prefills == 0 and md.num_decodes == 0:
            spec_r = req_idx[: md.num_spec_decodes].to(torch.int32)
        else:
            mask = md.spec_sequence_masks[: req_idx.shape[0]]
            spec_r = req_idx[mask].to(torch.int32)
        if staged:
            bs = int(idx_t.shape[0])
            buf[: md.num_spec_decodes].copy_(spec_r, non_blocking=True)
            if md.num_spec_decodes < bs:
                buf[md.num_spec_decodes : bs].fill_(-1)
            md._kai_spec_req_idx = buf[:bs]
        else:
            md._kai_spec_req_idx = spec_r.contiguous()
        return md

    def build(self, *args, **kwargs):
        md = widen(self, original_build(self, *args, **kwargs))
        return attach_req_idx(self, md)

    def update_block_table(self, metadata, blk_table, *args, **kwargs):
        if single and torch.is_tensor(blk_table) and blk_table.dim() == 2 and blk_table.shape[1] > 1:
            blk_table = blk_table[:, :1]
        md = widen(self, original_update(self, metadata, blk_table, *args, **kwargs))
        if hasattr(metadata, "_kai_spec_req_idx"):
            md._kai_spec_req_idx = metadata._kai_spec_req_idx
        return md

    def build_for_cudagraph_capture(self, *args, **kwargs):
        prev_cap = _STEP_STATE["in_capture"]
        _STEP_STATE["in_capture"] = True
        try:
            return original_capture(self, *args, **kwargs)
        finally:
            _STEP_STATE["in_capture"] = prev_cap

    builder.build = build
    builder.update_block_table = update_block_table
    builder.build_for_cudagraph_capture = build_for_cudagraph_capture
    builder._kai_gdn_deferred_hooks = True


def _install_single_slot(layer_cls) -> None:
    """One GDN/PLE state block per request: no per-token state blocks in the KV-cache plan."""
    _patch_mamba_spec_single_slot(layer_cls)
    _install_qwen4_ple_single_slot()


def _run_mixed_prefill_and_deferred_spec(
    layer,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    output_gate: torch.Tensor,
    core_attn_out: torch.Tensor,
    md,
    current,
    current_md,
) -> None:
    """Execute a mixed prefill + spec-decode batch without corrupting single-slot GDN states."""
    from dataclasses import replace

    from vllm.forward_context import get_forward_context

    num_actual = int(md.num_actual_tokens)
    spec_tok = md.spec_token_indx.long()
    non_spec_tok = md.non_spec_token_indx.long()
    mq = mixed_qkv[:num_actual]
    b_act = b[:num_actual]
    a_act = a[:num_actual]
    g_act = output_gate[:num_actual]

    # 1. Spec-decode rows: causal_conv1d_update + gdn_deferred (already applies gated RMSNorm).
    mq_spec = mq.index_select(0, spec_tok).contiguous()
    b_spec = b_act.index_select(0, spec_tok).contiguous()
    a_spec = a_act.index_select(0, spec_tok).contiguous()
    g_spec = g_act.index_select(0, spec_tok).contiguous()
    out_spec = torch.zeros(
        (mq_spec.shape[0], core_attn_out.shape[1], core_attn_out.shape[2]),
        dtype=core_attn_out.dtype,
        device=core_attn_out.device,
    )
    md_spec = replace(
        md,
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_actual_tokens=int(mq_spec.shape[0]),
    )
    if hasattr(md, "_kai_spec_req_idx"):
        md_spec._kai_spec_req_idx = md._kai_spec_req_idx
    current[0], current_md[0] = layer, md_spec
    try:
        layer._forward_core_decode_spec_fused_norm(
            mixed_qkv=mq_spec,
            b=b_spec,
            a=a_spec,
            output_gate=g_spec,
            core_attn_out=out_spec,
            attn_metadata=md_spec,
        )
    finally:
        current[0], current_md[0] = None, None

    # 2. Prefill rows: stock _forward_core (conv1d_fn + chunk_gated_delta_rule) + gated RMSNorm.
    mq_ns = mq.index_select(0, non_spec_tok).contiguous()
    b_ns = b_act.index_select(0, non_spec_tok).contiguous()
    a_ns = a_act.index_select(0, non_spec_tok).contiguous()
    g_ns = g_act.index_select(0, non_spec_tok).contiguous()
    out_ns = torch.zeros(
        (mq_ns.shape[0], core_attn_out.shape[1], core_attn_out.shape[2]),
        dtype=core_attn_out.dtype,
        device=core_attn_out.device,
    )
    md_ns = replace(
        md,
        spec_sequence_masks=None,
        spec_sequence_masks_cpu=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
        spec_query_start_loc=None,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=int(mq_ns.shape[0]),
    )
    raw = get_forward_context().attn_metadata
    saved = raw[layer.prefix]
    raw[layer.prefix] = md_ns
    try:
        layer._forward_core(
            mixed_qkv=mq_ns,
            b=b_ns,
            a=a_ns,
            core_attn_out=out_ns,
        )
    finally:
        raw[layer.prefix] = saved
    layer._rms_norm_gated_cuda(out_ns, g_ns, out_ns)

    # 3. Merge into caller's output buffer.
    core_attn_out.index_copy_(0, spec_tok, out_spec)
    core_attn_out.index_copy_(0, non_spec_tok, out_ns)


def install() -> bool:
    if os.getenv("KAILLM_GDN_SPEC_TRITON", "1") != "1":
        return False
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
        from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
            fused_gdn_decode_post_conv_mtp_triton,
        )
    except ImportError:
        return False
    if getattr(gdn, "_kai_gdn_spec", False) or not hasattr(gdn, "MAX_FUSED_GDN_MTP_TOKENS"):
        return False
    cuda_limit = gdn.MAX_FUSED_GDN_MTP_TOKENS
    original_impl = gdn.fused_mtp_decode_impl
    single = os.getenv("KAILLM_GDN_SINGLE_SLOT", "0") == "1"
    deferred = single or os.getenv("KAILLM_GDN_DEFERRED", "0") == "1"
    current = [None]                                  # the GDN layer whose fused core is running
    current_md = [None]                               # its active GDNAttentionMetadata
    if deferred:
        from . import gdn_deferred

        cls = gdn.QwenGatedDeltaNetAttention
        original_init, original_fused_norm = cls.__init__, cls._forward_core_fused_norm
        max_allowed_seqs = max(1, int(os.getenv("KAILLM_GDN_SINGLE_SLOT_MAX_SEQS", str(DEFAULT_MAX_SINGLE_SLOT_SEQS))))

        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            from vllm.config import get_current_vllm_config_or_none

            cfg = get_current_vllm_config_or_none()
            max_seqs = int(getattr(getattr(cfg, "scheduler_config", None), "max_num_seqs", 1) or 1)
            mamba_mode = getattr(getattr(cfg, "cache_config", None), "mamba_cache_mode", "none")
            use_v2 = bool(getattr(cfg, "use_v2_model_runner", False))
            maxt = int(getattr(self, "num_spec", 0) or 0) + 1
            self._kai_deferred = None
            if single and maxt > 1:
                if mamba_mode == "align":
                    raise RuntimeError(
                        "KAILLM_GDN_SINGLE_SLOT=1 requires mamba_cache_mode='none' (--no-enable-prefix-caching)"
                    )
                if max_seqs > 1 and not use_v2:
                    raise RuntimeError(
                        "KAILLM_GDN_SINGLE_SLOT=1 with --max-num-seqs > 1 requires V2 model runner"
                    )
                if max_seqs > max_allowed_seqs:
                    raise RuntimeError(
                        f"KAILLM_GDN_SINGLE_SLOT=1 supports --max-num-seqs <= {max_allowed_seqs} (got {max_seqs})"
                    )
                if maxt > MAX_TOKENS:
                    raise RuntimeError(f"KAILLM_GDN_SINGLE_SLOT=1 supports up to {MAX_TOKENS} verification tokens")
            lo = 1 if single else cuda_limit
            can_batched = (max_seqs == 1) or (use_v2 and max_seqs <= max_allowed_seqs and mamba_mode != "align")
            if can_batched and lo < maxt <= MAX_TOKENS and torch.cuda.is_available():
                dtype = cfg.model_config.dtype if cfg is not None else torch.bfloat16
                self._kai_deferred = gdn_deferred.make_context(
                    self.num_k_heads // self.tp_size, self.head_k_dim, self.num_v_heads // self.tp_size,
                    self.head_v_dim, maxt, dtype, torch.device("cuda", torch.cuda.current_device()),
                    single_slot=single, max_reqs=max_seqs,
                )

        def fused_norm(self, mixed_qkv, b, a, output_gate, core_attn_out):
            from vllm.forward_context import get_forward_context

            raw = get_forward_context().attn_metadata
            md = raw.get(self.prefix) if isinstance(raw, dict) else None
            ctx = getattr(self, "_kai_deferred", None)
            if md is not None and not (self._can_use_fused_gdn_mtp_decode(md) and md.num_prefills == 0):
                if single and ctx is not None and md.num_spec_decodes:
                    if md.num_prefills > 0 and self._can_use_fused_gdn_mtp_decode(md):
                        return _run_mixed_prefill_and_deferred_spec(
                            self, mixed_qkv, b, a, output_gate, core_attn_out, md, current, current_md
                        )
                    # the per-token reference kernels would overwrite the single slot with unaccepted states
                    raise RuntimeError("KAILLM_GDN_SINGLE_SLOT: a verification left the fused GDN path")
                if ctx is None or int(ctx.get("max_reqs", 1)) == 1:
                    gdn_deferred.invalidate()    # legacy single-seq: prefill / plain decode invalidates side buffers
                elif md.num_decodes > 0 and md.num_prefills == 0:
                    gdn_deferred.invalidate()    # defensive guard if a non-spec decode runs without prepare_attn hook
            current[0], current_md[0] = self, md
            try:
                return original_fused_norm(self, mixed_qkv, b, a, output_gate, core_attn_out)
            finally:
                current[0], current_md[0] = None, None

        cls.__init__, cls._forward_core_fused_norm = init, fused_norm
        _install_req_tracking(gdn_deferred)
        _install_builder_hooks(single=single)
        if single:
            _install_single_slot(cls)

    def dispatch(**kwargs):
        ctx = getattr(current[0], "_kai_deferred", None) if deferred else None
        md = current_md[0] if deferred else None
        req_indices = getattr(md, "_kai_spec_req_idx", None) if (md is not None and ctx is not None and int(ctx.get("max_reqs", 1)) > 1) else None
        if single and ctx is not None:
            if not gdn_deferred.supports(
                    ctx, kwargs["mixed_qkv"], kwargs["a"], kwargs["b"], kwargs["state"], kwargs["state_indices"],
                    kwargs["cu_seqlens"], kwargs["out"], req_indices=req_indices):
                raise RuntimeError("KAILLM_GDN_SINGLE_SLOT: verification shape not supported by gdn_deferred")
            return gdn_deferred.fused_gdn_decode_deferred(ctx, req_indices=req_indices, **kwargs)
        if kwargs["state_indices"].shape[1] > cuda_limit:
            if ctx is not None and gdn_deferred.supports(
                    ctx, kwargs["mixed_qkv"], kwargs["a"], kwargs["b"], kwargs["state"], kwargs["state_indices"],
                    kwargs["cu_seqlens"], kwargs["out"], req_indices=req_indices):
                return gdn_deferred.fused_gdn_decode_deferred(ctx, req_indices=req_indices, **kwargs)
            return fused_gdn_decode_post_conv_mtp_triton(**kwargs)
        return original_impl()(**kwargs)

    gdn.fused_mtp_decode_impl = lambda: dispatch
    gdn.MAX_FUSED_GDN_MTP_TOKENS = max(cuda_limit, MAX_TOKENS)
    gdn._kai_gdn_spec = True
    return True
