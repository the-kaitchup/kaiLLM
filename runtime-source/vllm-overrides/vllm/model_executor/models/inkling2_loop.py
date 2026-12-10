# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini (`inkling2_loop`, text model) for kaiLLM GGUF serving.

Semantics: llama.cpp master src/models/inkling2{,-loop}.cpp, mirrored op for op by vllm_gguf_plugin/inkling/ref.py
(checked against llama.cpp on toy GGUFs). 24 physical layers; layers [loop_start, loop_end) run loop_count passes
with shared weights, every pass restarting from the prelude output and, after the first, blending messages from the
previous pass into the q / k / v / ffn inputs. Each layer visit owns a KV cache (`model.slots.<slot>.attn`) and a
conv state (`model.slots.<slot>.conv`): 48 slots, numbered like llama.cpp's cache slots.

The residual stream, mixes, norms, controllers, convs, router and attention softmax run in float32 (as llama.cpp);
linears and experts take the model dtype: the norms in front of them write it directly, and their outputs are
widened inside the next op (no separate cast kernels). Tensor / pipeline parallelism: not supported.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.interfaces import EagleModelMixin, HasInnerState, IsHybrid, SupportsEagle3
from vllm.sequence import IntermediateTensors

from vllm_gguf_plugin.inkling import glue as G
from vllm_gguf_plugin.inkling import ref as R
from vllm_gguf_plugin.inkling.attention import attend, attend_prepped, make_kv_cache, pages16
from vllm_gguf_plugin.inkling.conv import conv_step, make_conv_state, write_checkpoints
from vllm_gguf_plugin.inkling.moe import InklingExperts, route
from vllm_gguf_plugin.inkling import chima_verifier, fused_proj, projection_streams, spark_verify_router
from vllm_gguf_plugin.inkling import attn_cuda, blackwell, decode_fused, decode_fused_rdna, glue_cuda, glue_rdna
from vllm_gguf_plugin.quantization.linear import share_q8_1

CTRL = ("q", "k", "v", "ffn")
ROW_DYNAMIC_CONV = os.getenv("KAILLM_SPARK_DSPARK5_ROW_DYNAMIC_CONV") == "1"
SPARK_ROW_SINK = os.environ.get("KAILLM_SPARK_DSPARK5_ROW_SINK") == "1"


def _param(*shape):
    return nn.Parameter(torch.empty(*shape, dtype=torch.float32), requires_grad=False)


class InklingLayer(nn.Module):
    """One physical decoder layer (weights shared by its visits)."""

    # dense MoE compensators (vllm_gguf_plugin/inkling/comp.py): set on the instance by the loader for a GGUF that
    # carries them (kaillm.inkling.comp.version); None = the forward below is the one without them
    comp = None

    def __init__(self, config, layer: int, quant_config, prefix: str):
        super().__init__()
        c = config
        self.layer = layer
        self.swa = bool(c.sliding_window_pattern[layer])
        self.looped = c.loop_start <= layer < c.loop_end
        D, H, Hkv, hd, nrel, nconv = (c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim,
                                      c.relative_length, c.conv_L_cache)
        self.D, self.H, self.Hkv, self.hd, self.nrel = D, H, Hkv, hd, nrel
        kvd = hd * Hkv

        def lin(name, n_in, n_out):
            return ReplicatedLinear(n_in, n_out, bias=False, quant_config=quant_config, prefix=f"{prefix}.attn.{name}")

        self.attn = nn.Module()
        a = self.attn
        a.q_proj, a.k_proj, a.v_proj = lin("q_proj", D, H * hd), lin("k_proj", D, kvd), lin("v_proj", D, kvd)
        a.o_proj, a.gate_proj = lin("o_proj", H * hd, D), lin("gate_proj", D, H * hd)
        a.rel_proj, a.sink_proj = lin("rel_proj", D, nrel * H), lin("sink_proj", D, H)
        if not self.swa:
            a.k_conv_proj, a.v_conv_proj = lin("k_conv_proj", D, nconv * Hkv), lin("v_conv_proj", D, nconv * Hkv)
        self.projection_streams = projection_streams.prepare(a)
        # The 5080's qualified two-slot allocation releases intermediates at their last consumer.
        self.release_projection_inputs = bool(self.projection_streams and self.projection_streams[0] == 2
                                              and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5080")
        a.q_clip, a.rel_clip = _param(H, hd), _param(H, nrel)
        self.extent = c.sliding_window if self.swa else c.relative_extent
        a.rel_bias = _param(self.extent, nrel)
        a.k_conv, a.v_conv, a.post_conv = _param(kvd, nconv), _param(kvd, nconv), _param(D, nconv)
        self.ffn_post_conv = _param(D, nconv)
        if self.swa:
            self.attn_norm = _param(D)
        else:
            self.q_norm, self.k_norm, self.v_norm = _param(D), _param(D), _param(D)
        self.attn_res_query = _param(1 if self.swa else 3, D) if layer > 0 else None
        self.ffn_res_query = _param(1, D)
        self.ffn_norm = _param(D)
        self.router = _param(c.num_experts, D)
        self.router_bias = _param(c.num_experts)
        self.experts = InklingExperts(c.num_experts, D, c.moe_intermediate_size, c.num_experts_per_tok, c.situ_beta,
                                      c.situ_linear_beta, c.expert_weights_scale)
        if self.looped:
            self.msg_query = _param(4, D)
            r = c.loop_gate_rank
            for cc in CTRL:
                setattr(self, f"ctrl_{cc}_down", _param(r, 2 * D))
                setattr(self, f"ctrl_{cc}_gain", _param(D, r))
                setattr(self, f"ctrl_{cc}_forget", _param(D, r))
        self.eps = c.rms_norm_eps
        self.loop_count = c.loop_count
        self.qk_clip, self.rel_clip_thr = c.qk_clip, c.relative_clip
        self.window = c.sliding_window if self.swa else None
        self.block = c.attn_res_block_size
        self.kvd = kvd
        self.act_dtype = torch.get_default_dtype()       # the model dtype while vLLM builds the model

    def _lin(self, m, x):
        """Projection of a model-dtype input; the output stays in the model dtype (consumers widen it)."""
        y = m(x if x.dtype == self.act_dtype else x.to(self.act_dtype))
        return y[0] if isinstance(y, tuple) else y

    def _lin_dynamic(self, projection, x):
        if chima_verifier.active() or (ROW_DYNAMIC_CONV and spark_verify_router.active()):
            return torch.cat([self._lin(projection, row) for row in x.split(1)], dim=0)
        return self._lin(projection, x)

    def _forward_fast(self, x, blocks: list, positions, tau, kv, conv, messages=None, pass_index: int = 0):
        """forward() with the Blackwell kernels (inkling/blackwell.py: compute capability 12.0 by default)."""
        a = self.attn
        T, D = x.shape
        inp_sa = x
        inputs = [x, x, x]
        if self.attn_res_query is not None:
            if (x.is_cuda and 1 <= T <= 64 and D == 2304 and 3 <= len(blocks) + 1 <= 8
                    and not chima_verifier.active() and os.getenv("KAILLM_INKLING_FUSED_MIX", "1") != "0"):
                mixed = decode_fused.mix_2pass(blocks, x, self.attn_res_query)
            elif (x.is_cuda and T > 64 and D == 2304 and 2 <= len(blocks) + 1 <= 8
                    and not chima_verifier.active() and os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0"):
                mixed = glue_cuda.mix_fused(blocks, x, self.attn_res_query)
            else:
                mixed = G.mix(blocks, x, self.attn_res_query)
            inputs = [mixed[:, 0 if self.swa else j] for j in range(3)]
        if messages is not None:
            if (x.is_cuda and T >= 1 and D == 2304 and not chima_verifier.active()
                    and (T <= 32 or os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0")
                    and os.getenv("KAILLM_INKLING_CUDA_CTRL", "1") != "0"):
                inputs = glue_cuda.ctrl_fused_qkv(inputs, messages, self, self.eps)
            else:
                inputs = [G.control(inputs[j], messages[:, j], getattr(self, f"ctrl_{CTRL[j]}_down"),
                                    getattr(self, f"ctrl_{CTRL[j]}_gain"), getattr(self, f"ctrl_{CTRL[j]}_forget"))
                          for j in range(3)]
        dt, f32 = self.act_dtype, torch.float32
        q8_ready = False
        if (x.is_cuda and T >= 1 and D == 2304 and dt in (torch.bfloat16, torch.float16)
                and (T <= 16 or os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0")
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_FUSED_ATTN_RMS", "1") != "0"):
            fuse_q8 = T <= 16 and decode_fused_rdna.enabled(x.device)
            if self.swa:
                if messages is not None:
                    if fuse_q8:
                        inputs, q8s = decode_fused_rdna.attn_rms_3_q8_1(
                            inputs, (self.attn_norm, self.attn_norm, self.attn_norm), self.eps, out_dtype=dt)
                        share_q8_1(inputs, q8s)
                        q8_ready = True
                    else:
                        inputs = decode_fused.attn_rms_3(inputs, (self.attn_norm, self.attn_norm, self.attn_norm), self.eps, out_dtype=dt)
                else:
                    if fuse_q8:
                        o0, q0 = decode_fused_rdna.attn_rms_1_q8_1(inputs[0], self.attn_norm, self.eps, out_dtype=dt)
                        inputs = [o0, o0, o0]
                        share_q8_1((o0,), (q0,))
                        q8_ready = True
                    else:
                        inputs = [decode_fused.attn_rms_1(inputs[0], self.attn_norm, self.eps, out_dtype=dt)] * 3
            else:
                if fuse_q8:
                    inputs, q8s = decode_fused_rdna.attn_rms_3_q8_1(
                        inputs, (self.q_norm, self.k_norm, self.v_norm), self.eps, out_dtype=dt)
                    share_q8_1(inputs, q8s)
                    q8_ready = True
                else:
                    inputs = decode_fused.attn_rms_3(inputs, (self.q_norm, self.k_norm, self.v_norm), self.eps, out_dtype=dt)
        elif self.swa:
            if messages is not None:
                inputs = [G.attention_rms(t, self.attn_norm, self.eps, dt, chima_rows=j < 2)
                          for j, t in enumerate(inputs)]
            else:
                inputs = [G.attention_rms(inputs[0], self.attn_norm, self.eps, dt, chima_rows=True)] * 3
        else:
            inputs = [G.attention_rms(t, norm, self.eps, dt, chima_rows=True)
                      for t, norm in zip(inputs, (self.q_norm, self.k_norm, self.v_norm), strict=True)]
        plan = self.projection_streams
        has_fused = (hasattr(a, "_fused_plan") and inputs[0].is_cuda
                     and inputs[0].dtype in (torch.bfloat16, torch.float16) and not chima_verifier.active())
        parallel = (plan[1] if plan and (1 <= T <= plan[0] if len(plan) > 2 and plan[2] else T == plan[0])
                    and inputs[0].is_cuda and inputs[0].dtype in (torch.bfloat16, torch.float16) and not chima_verifier.active()
                    else None)
        release = self.release_projection_inputs
        if has_fused:
            proj_streams = (T <= 32) and os.getenv("KAILLM_INKLING_FUSED_PROJ_STREAMS", "1") != "0"
            values = fused_proj.run_fused_projections(self, inputs, self._lin, self._lin_dynamic,
                                                      use_streams=proj_streams)
            take = values.pop if release else values.get
            q, kp, vp = take('q_proj'), take('k_proj'), take('v_proj')
            dk, dv = take('k_conv_proj', None), take('v_conv_proj', None)
        elif parallel:
            values = projection_streams.project(parallel, self._lin, inputs)
            take = values.pop if release else values.get
            q, kp, vp = take('q_proj'), take('k_proj'), take('v_proj')
            dk, dv = take('k_conv_proj', None), take('v_conv_proj', None)
        else:
            # one stream: the projections of one input (q / gate / rel / sink, k / k_conv, v / v_conv) share its
            # quantization for the GGUF matvec kernels
            if not q8_ready:
                share_q8_1(inputs if T <= 16 else ())
            q = self._lin(a.q_proj, inputs[0])
            kp = self._lin(a.k_proj, inputs[1])
            vp = self._lin(a.v_proj, inputs[2])
            dk = None if self.swa else self._lin_dynamic(a.k_conv_proj, inputs[1])
            dv = None if self.swa else self._lin_dynamic(a.v_conv_proj, inputs[2])
        use_precomputed = has_fused or (parallel is not None)
        query_input = inputs[0]
        if release:
            del inputs
        conv_info = (decode_fused.can_fuse_conv_decode(conv, T)
                     if (x.is_cuda and 1 <= T <= 64 and D == 2304 and self.H == 24 and self.Hkv == 8
                         and self.hd == 128 and self.nrel == 16 and not chima_verifier.active())
                     else None)
        verify_info = (decode_fused.can_fuse_conv_verify(conv, T)
                       if (conv_info is None and x.is_cuda and 1 <= T <= 64 and D == 2304
                           and self.H == 24 and self.Hkv == 8 and self.hd == 128 and self.nrel == 16
                           and not chima_verifier.active()
                           and not (ROW_DYNAMIC_CONV and spark_verify_router.active()))
                       else None)
        kv_md = kv.metadata() if (conv_info is not None or verify_info is not None) else None
        kv_cache = (kv.kv_cache if (kv_md is not None and isinstance(kv.kv_cache, torch.Tensor)
                                    and kv.kv_cache.numel() > 0) else None)
        if kv_cache is not None and kv_cache.ndim == 4 and kv_cache.shape[2] != 16:
            kv_cache, kv_md = pages16(kv_cache, kv_md)   # the fused kernels below address 16-token pages
        can_pre_attn = (
            conv_info is not None and kv_cache is not None
            and getattr(kv_md, "tiles", None) is not None
            and kv_cache.ndim == 4 and kv_cache.dtype in (torch.bfloat16, torch.float16) and kv_cache.shape[2] == 16
            and getattr(kv_md, "verify_width", 1) == 1 and not getattr(kv_md, "one_pass_decode", False)
            and kv_md.slot_mapping.dtype == torch.int64 and self.extent == 1024
            and os.getenv("KAILLM_INKLING_FUSED_PRE_ATTN", "1") != "0"
        )
        can_verify_pre_attn = (
            not can_pre_attn and verify_info is not None and kv_cache is not None
            and kv_cache.ndim == 4 and kv_cache.dtype in (torch.bfloat16, torch.float16) and kv_cache.shape[2] == 16
            and not getattr(kv_md, "one_pass_decode", False)
            and kv_md.slot_mapping.dtype == torch.int64 and self.extent == 1024
            and os.getenv("KAILLM_INKLING_FUSED_VERIFY_ATTN", "1") != "0"
        )
        gate = gated = None
        if can_pre_attn:
            st_conv, sidx_conv = conv_info
            rel = take('rel_proj') if use_precomputed else self._lin(a.rel_proj, query_input)
            q, rel = decode_fused.decode_pre_attn_fused(
                q, kp, vp, rel, dk, dv, a.k_conv, a.v_conv, a.q_clip, a.rel_clip, tau,
                st_conv, sidx_conv, kv_cache, kv_md.slot_mapping,
                self.qk_clip, self.rel_clip_thr, self.eps, not self.swa,
            )
            if release:
                del kp, dk, vp, dv
            if chima_verifier.active() or (SPARK_ROW_SINK and 2 <= T <= 6 and spark_verify_router.active()):
                sink = torch.cat([self._lin(a.sink_proj, row) for row in query_input.split(1, dim=0)], dim=0)
            else:
                sink = take('sink_proj') if use_precomputed else self._lin(a.sink_proj, query_input)
            if (not self.swa and blackwell.trust_me_bro_level() >= 1
                    and os.environ.get("KAILLM_T2_QUEST", "1") != "0"):
                att = attend_prepped(kv, q, rel, sink, a.rel_bias, positions, 1.0 / math.sqrt(self.hd),
                                     self.window, self.extent)
            else:
                if (T <= 16 and dt in (torch.bfloat16, torch.float16) and not chima_verifier.active()
                        and os.getenv("KAILLM_INKLING_CUDA_GATE_ATTN", "1") != "0"
                        and glue_rdna.fused_q8_1_enabled(q.device)
                        and attn_cuda.gate_reduce_splits(q.device, kv_md.tiles.shape[0], self.window)):
                    # AMD: the attention gate and the gated output's q8_1 in the attention's split reduce
                    gate = take('gate_proj') if use_precomputed else self._lin(a.gate_proj, query_input)
                    gated = attn_cuda.flash_decode_g3_gate(q, rel, sink, a.rel_bias, kv_cache, kv_md,
                                                           1.0 / math.sqrt(self.hd), self.window, self.extent, gate)
                if gated is None:
                    att = attn_cuda.flash_decode_g3(q, rel, sink, a.rel_bias, kv_cache, kv_md,
                                                    1.0 / math.sqrt(self.hd), self.window, self.extent)
            if release:
                del q, rel, sink
        elif can_verify_pre_attn:
            write_checkpoints(conv, kp, 0)                 # a prefill chunk's in-step prefix-cache checkpoints
            write_checkpoints(conv, vp, self.kvd)
            rel = take('rel_proj') if use_precomputed else self._lin(a.rel_proj, query_input)
            q, rel = decode_fused.verify_pre_attn_fused(
                q, kp, vp, rel, dk, dv, a.k_conv, a.v_conv, a.q_clip, a.rel_clip, tau,
                *verify_info, kv_cache, kv_md.slot_mapping,
                self.qk_clip, self.rel_clip_thr, self.eps, not self.swa,
            )
            if release:
                del kp, dk, vp, dv
            if chima_verifier.active() or (SPARK_ROW_SINK and 2 <= T <= 6 and spark_verify_router.active()):
                sink = torch.cat([self._lin(a.sink_proj, row) for row in query_input.split(1, dim=0)], dim=0)
            else:
                sink = take('sink_proj') if use_precomputed else self._lin(a.sink_proj, query_input)
            if (T <= 16 and dt in (torch.bfloat16, torch.float16) and not chima_verifier.active()
                    and os.getenv("KAILLM_INKLING_CUDA_GATE_ATTN", "1") != "0"
                    and glue_rdna.fused_q8_1_enabled(q.device) and attn_cuda.gate_reduce_enabled(q.device)):
                # AMD: the gate goes to the attention, whose split reduce applies it where that path is taken
                gate = take('gate_proj') if use_precomputed else self._lin(a.gate_proj, query_input)
            att = attend_prepped(kv, q, rel, sink, a.rel_bias, positions, 1.0 / math.sqrt(self.hd),
                                 self.window, self.extent,
                                 gate=gate if (gate is not None and gate.shape[-1] == 3072) else None)
            if isinstance(att, tuple):
                gated = att
            if release:
                del q, rel, sink
        else:
            k = conv_step(conv, kp, a.k_conv, 0, dk, self.Hkv, f32)
            if release:
                del kp, dk
            v = conv_step(conv, vp, a.v_conv, self.kvd, dv, self.Hkv, f32)
            if release:
                del vp, dv
            rel = take('rel_proj') if use_precomputed else self._lin(a.rel_proj, query_input)
            q, k, v, rel = G.post_projection(q, k, v, rel, a.q_clip, a.rel_clip, tau, self.qk_clip, self.rel_clip_thr,
                                             self.eps, self.H, self.Hkv, self.hd, self.nrel, not self.swa)
            if chima_verifier.active() or (SPARK_ROW_SINK and 2 <= T <= 6 and spark_verify_router.active()):
                sink = torch.cat([self._lin(a.sink_proj, row) for row in query_input.split(1, dim=0)], dim=0)
            else:
                sink = take('sink_proj') if use_precomputed else self._lin(a.sink_proj, query_input)
            att = attend(kv, q, k, v, rel, sink, a.rel_bias, positions, 1.0 / math.sqrt(self.hd), self.window,
                         self.extent)
            if release:
                del q, k, v, rel, sink
        if gate is None:
            gate = take('gate_proj') if use_precomputed else self._lin(a.gate_proj, query_input)
        if gated is not None:
            att, att_q8 = gated
            share_q8_1((att,), (att_q8,))
        elif (att.is_cuda and T >= 1 and dt in (torch.bfloat16, torch.float16) and gate.shape[-1] == 3072
                and (T <= 16 or os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0")
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_CUDA_GATE_ATTN", "1") != "0"):
            if T <= 16 and glue_rdna.fused_q8_1_enabled(att.device):
                att, att_q8 = glue_rdna.gate_attn_q8_1(att, gate)
                share_q8_1((att,), (att_q8,))
            else:
                att = glue_cuda.gate_attn_cuda(att, gate)
        else:
            att = G.gate_attn(att, gate, dt)
        if release:
            del query_input, gate
        o_out = self._lin(a.o_proj, att)
        if conv_info is not None and os.getenv("KAILLM_INKLING_FUSED_CONV_ADD", "1") != "0":
            st_conv, sidx_conv = conv_info
            if self.layer % self.block == 0:
                blocks.append(inp_sa)
                x = decode_fused.conv_add_2304(o_out, a.post_conv, st_conv, sidx_conv, 2 * self.kvd, None)
            else:
                x = decode_fused.conv_add_2304(o_out, a.post_conv, st_conv, sidx_conv, 2 * self.kvd, inp_sa)
        elif verify_info is not None and os.getenv("KAILLM_INKLING_FUSED_CONV_ADD", "1") != "0":
            write_checkpoints(conv, o_out, 2 * self.kvd)
            if self.layer % self.block == 0:
                blocks.append(inp_sa)
                x = decode_fused.verify_conv_add_2304(o_out, a.post_conv, *verify_info, 2 * self.kvd, None)
            else:
                x = decode_fused.verify_conv_add_2304(o_out, a.post_conv, *verify_info, 2 * self.kvd, inp_sa)
        else:
            if self.layer % self.block == 0:
                blocks.append(inp_sa)
                x = conv_step(conv, o_out, a.post_conv, 2 * self.kvd, None, 1, f32)
            else:
                x = conv_step(conv, o_out, a.post_conv, 2 * self.kvd, None, 1, f32, residual=inp_sa)
        ffn_inp = x
        if (x.is_cuda and 1 <= T <= 64 and D == 2304 and 3 <= len(blocks) + 1 <= 8
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_FUSED_MIX", "1") != "0"):
            h = decode_fused.mix_2pass(blocks, x, self.ffn_res_query)[:, 0]
        elif (x.is_cuda and T > 64 and D == 2304 and 2 <= len(blocks) + 1 <= 8
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0"):
            h = glue_cuda.mix_fused(blocks, x, self.ffn_res_query)[:, 0]
        else:
            h = G.mix(blocks, x, self.ffn_res_query)[:, 0]
        if messages is not None:
            if (x.is_cuda and T >= 1 and D == 2304 and not chima_verifier.active()
                    and (T <= 32 or os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0")
                    and os.getenv("KAILLM_INKLING_CUDA_CTRL", "1") != "0"):
                h = glue_cuda.ctrl_fused_ffn(h, messages, self, self.eps)
            else:
                h = G.control(h, messages[:, 3], self.ctrl_ffn_down, self.ctrl_ffn_gain, self.ctrl_ffn_forget)
        tmb_level = blackwell.trust_me_bro_level()
        if tmb_level >= 1:
            is_inner_loop = self.looped and pass_index < (self.loop_count - 1)
            if tmb_level >= 3:
                def_k = 4 if is_inner_loop else 5
            elif tmb_level == 2:
                def_k = 5 if is_inner_loop else 6
            else:
                def_k = self.experts.k
            env_k = os.environ.get("KAILLM_T2_LOOP_TOP_K") if is_inner_loop else None
            if env_k is None:
                env_k = os.environ.get("KAILLM_T2_TOP_K")
            k_eff = max(1, min(self.experts.k, int(env_k) if env_k is not None else def_k))
            prune_ratio = float(os.environ.get("KAILLM_T2_PRUNE_RATIO", "0.0"))
            k_min = max(1, min(k_eff, int(os.environ.get("KAILLM_T2_K_MIN", str(k_eff)))))
        else:
            k_eff = self.experts.k
            prune_ratio = 0.0
            k_min = k_eff
        # hn: the float32 ffn_norm output, the compensators' input (the fused routes write it into hn when given)
        if (h.is_cuda and 1 <= T <= 24 and D == 2304 and dt in (torch.bfloat16, torch.float16)
                and self.router.shape[0] == 128 and self.experts.k == 8
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_CUDA_ROUTE", "1") != "0"):
            hn = None if self.comp is None else torch.empty(T, D, dtype=torch.float32, device=h.device)
            h_dt, ids, w = glue_cuda.rms_pair_route(h, self.ffn_norm, self.eps, self.router, self.router_bias,
                                                    self.experts.w_scale,
                                                    k_eff=k_eff, prune_ratio=prune_ratio, k_min=k_min,
                                                    h_f32=hn, out_dtype=dt,
                                                    prep_stage=getattr(self.experts, "itq_gate_up", None))
        elif (h.is_cuda and T > 24 and D == 2304 and dt in (torch.bfloat16, torch.float16)
                and self.router.shape[0] == 128 and self.experts.k == 8
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0"
                and os.getenv("KAILLM_INKLING_CUDA_ROUTE", "1") != "0"):
            hn = None if self.comp is None else torch.empty(T, D, dtype=torch.float32, device=h.device)
            h_dt, ids, w = glue_cuda.rms_pair_route_prefill(h, self.ffn_norm, self.eps, self.router,
                                                            self.router_bias, self.experts.w_scale,
                                                            k_eff=k_eff, prune_ratio=prune_ratio, k_min=k_min,
                                                            h_f32=hn, out_dtype=dt)
        else:
            h, h_dt = chima_verifier.ffn_pair(G.rms_pair, h, self.ffn_norm, self.eps, dt)
            ids, w = G.route(h, self.router, self.router_bias, k_eff, self.experts.w_scale,
                             prune_ratio=prune_ratio, k_min=k_min)
            hn = h
        post_conv = None
        if (conv_info is not None and self.comp is None and h_dt.is_cuda and torch.version.hip
                and os.getenv("KAILLM_INKLING_FUSED_CONV_ADD", "1") != "0"):
            # AMD RDNA: the experts' combine launch also runs ffn_post_conv + the residual (itq_moe.offer_post_conv)
            from vllm_gguf_plugin.inkling import itq_moe as _itq_moe
            post_conv = {"w": self.ffn_post_conv, "st": conv_info[0], "sidx": conv_info[1],
                         "offset": 2 * self.kvd + D, "res": ffn_inp, "done": False}
            _itq_moe.offer_post_conv(h_dt, post_conv)
        try:
            y = self.experts(h_dt, ids, w, pass_index, f32)
        finally:
            if post_conv is not None:                    # never leave the offer behind (an error in the experts)
                _itq_moe.withdraw_post_conv()
        if post_conv is not None and post_conv["done"]:
            return y
        if self.comp is not None:            # y += B silu(A h) + PB_p (PA_p h): float32, before ffn_post_conv
            y = self.comp(y, hn, pass_index)
        if conv_info is not None and os.getenv("KAILLM_INKLING_FUSED_CONV_ADD", "1") != "0":
            st_conv, sidx_conv = conv_info
            return decode_fused.conv_add_2304(y, self.ffn_post_conv, st_conv, sidx_conv, 2 * self.kvd + D, ffn_inp)
        if verify_info is not None and os.getenv("KAILLM_INKLING_FUSED_CONV_ADD", "1") != "0":
            write_checkpoints(conv, y, 2 * self.kvd + D)
            return decode_fused.verify_conv_add_2304(y, self.ffn_post_conv, *verify_info, 2 * self.kvd + D, ffn_inp)
        return conv_step(conv, y, self.ffn_post_conv, 2 * self.kvd + D, None, 1, f32, residual=ffn_inp)

    def forward(self, x, blocks: list, positions, tau, kv, conv, messages=None, pass_index: int = 0):
        if blackwell.enabled(x):
            return self._forward_fast(x, blocks, positions, tau, kv, conv, messages, pass_index)
        a = self.attn
        T, D = x.shape
        inp_sa = x
        inputs = [x, x, x]
        if self.attn_res_query is not None:
            mixed = G.mix(blocks, x, self.attn_res_query)
            inputs = [mixed[:, 0 if self.swa else j] for j in range(3)]
        if messages is not None:
            inputs = [G.control(inputs[j], messages[:, j], getattr(self, f"ctrl_{CTRL[j]}_down"),
                                getattr(self, f"ctrl_{CTRL[j]}_gain"), getattr(self, f"ctrl_{CTRL[j]}_forget"))
                      for j in range(3)]
        dt, f32 = self.act_dtype, torch.float32
        if self.swa:
            if messages is not None:
                inputs = [G.attention_rms(t, self.attn_norm, self.eps, dt, chima_rows=j < 2)
                          for j, t in enumerate(inputs)]
            else:
                inputs = [G.attention_rms(inputs[0], self.attn_norm, self.eps, dt, chima_rows=True)] * 3
        else:
            inputs = [G.attention_rms(t, norm, self.eps, dt, chima_rows=True)
                      for t, norm in zip(inputs, (self.q_norm, self.k_norm, self.v_norm), strict=True)]
        plan = self.projection_streams
        parallel = (plan[1] if plan and T == plan[0] and inputs[0].is_cuda
                    and inputs[0].dtype in (torch.bfloat16, torch.float16)
                    and not chima_verifier.active() else None)
        release = self.release_projection_inputs
        if parallel:
            values = projection_streams.project(parallel, self._lin, inputs)
            take = values.pop if release else values.get
            q, kp, vp = take('q_proj'), take('k_proj'), take('v_proj')
            dk, dv = take('k_conv_proj', None), take('v_conv_proj', None)
        else:
            q = self._lin(a.q_proj, inputs[0])
            kp = self._lin(a.k_proj, inputs[1])
            vp = self._lin(a.v_proj, inputs[2])
            dk = None if self.swa else self._lin_dynamic(a.k_conv_proj, inputs[1])
            dv = None if self.swa else self._lin_dynamic(a.v_conv_proj, inputs[2])
        query_input = inputs[0]
        if release:
            del inputs
        k = conv_step(conv, kp, a.k_conv, 0, dk, self.Hkv, f32)
        if release:
            del kp, dk
        v = conv_step(conv, vp, a.v_conv, self.kvd, dv, self.Hkv, f32)
        if release:
            del vp, dv
        rel = take('rel_proj') if parallel else self._lin(a.rel_proj, query_input)
        q, k, v, rel = G.post_projection(q, k, v, rel, a.q_clip, a.rel_clip, tau, self.qk_clip, self.rel_clip_thr,
                                         self.eps, self.H, self.Hkv, self.hd, self.nrel, not self.swa)
        if chima_verifier.active() or (SPARK_ROW_SINK and 2 <= T <= 6 and spark_verify_router.active()):
            sink = torch.cat([self._lin(a.sink_proj, row) for row in query_input.split(1, dim=0)], dim=0)
        else:
            sink = take('sink_proj') if parallel else self._lin(a.sink_proj, query_input)
        att = attend(kv, q, k, v, rel, sink, a.rel_bias, positions, 1.0 / math.sqrt(self.hd), self.window,
                     self.extent)
        if release:
            del q, k, v, rel, sink
        gate = take('gate_proj') if parallel else self._lin(a.gate_proj, query_input)
        att = G.gate_attn(att, gate, dt)
        if release:
            del query_input, gate
        out = conv_step(conv, self._lin(a.o_proj, att), a.post_conv, 2 * self.kvd, None, 1, f32)
        if self.layer % self.block == 0:
            blocks.append(inp_sa)
            x = out
        else:
            x = inp_sa + out
        ffn_inp = x
        h = G.mix(blocks, x, self.ffn_res_query)[:, 0]
        if messages is not None:
            h = G.control(h, messages[:, 3], self.ctrl_ffn_down, self.ctrl_ffn_gain, self.ctrl_ffn_forget)
        h, h_dt = chima_verifier.ffn_pair(G.rms_pair, h, self.ffn_norm, self.eps, dt)
        ids, w = G.route(h, self.router, self.router_bias, self.experts.k, self.experts.w_scale)
        y = self.experts(h_dt, ids, w, pass_index, f32)
        if self.comp is not None:            # y += B silu(A h) + PB_p (PA_p h): float32, before ffn_post_conv
            y = self.comp(y, h, pass_index)
        y = conv_step(conv, y, self.ffn_post_conv, 2 * self.kvd + D, None, 1, f32)
        return ffn_inp + y


class InklingModel(nn.Module, EagleModelMixin):
    start_layer = 0

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__()
        c = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config
        self.config = c
        self.embed_tokens = VocabParallelEmbedding(c.vocab_size, c.hidden_size, quant_config=quant_config,
                                                   prefix=f"{prefix}.embed_tokens")
        self.embed_norm = _param(c.hidden_size)
        self.layers = nn.ModuleList([InklingLayer(c, i, quant_config, f"{prefix}.layers.{i}")
                                     for i in range(c.num_hidden_layers)])
        dtype = vllm_config.model_config.dtype
        kv_dtype = str(getattr(cache_config, "cache_dtype", "auto") or "auto")
        if kv_dtype.startswith("fp8"):
            # keys are clipped (L2 <= qk_clip) and values RMS-normalized: E4M3 without scales holds both
            dtype = torch.float8_e4m3fn
        elif kv_dtype in ("bfloat16", "float16", "float32"):
            dtype = getattr(torch, kv_dtype)
        self.slots = nn.ModuleList()
        for s in range(c.num_slots):
            slot = nn.Module()
            phys = s if s < c.num_hidden_layers else c.loop_start + (s - c.num_hidden_layers) % (c.loop_end - c.loop_start)
            window = c.sliding_window if c.sliding_window_pattern[phys] else None
            slot.attn = make_kv_cache(c.num_key_value_heads, c.head_dim, dtype, f"{prefix}.slots.{s}.attn",
                                      cache_config, window=window)
            slot.conv = make_conv_state(c.conv_channels, c.conv_L_cache, f"{prefix}.slots.{s}.conv",
                                        vllm_config.model_config, cache_config)
            self.slots.append(slot)
        self.norm = _param(c.hidden_size)
        self.output_res_query = _param(1, c.hidden_size)
        self.model_dtype = vllm_config.model_config.dtype

    def _forward_fast(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        """forward() with the Blackwell kernels (inkling/blackwell.py: compute capability 12.0 by default)."""
        c = self.config
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        x = G.embedding_rms(x, self.embed_norm, c.rms_norm_eps)
        tau = R.log_tau(positions, c.log_scale_floor, c.log_scale_alpha).float()
        blocks: list = []
        aux = []
        visit_index = 0

        def visit(layer, pass_index, x, blocks, messages=None):
            nonlocal visit_index
            if visit_index in self.aux_hidden_state_layers:
                aux.append(x.to(self.model_dtype))
            visit_index += 1
            s = c.slot(layer, pass_index)
            return self.layers[layer](x, blocks, positions, tau, self.slots[s].attn, self.slots[s].conv, messages,
                                      pass_index)

        for il in range(c.loop_start):
            x = visit(il, 0, x, blocks)
        prelude, prelude_blocks = x, list(blocks)
        bank = bank_out = None
        skip_pass_raw = os.environ.get("KAILLM_T2_SKIP_PASS", "").strip() if blackwell.trust_me_bro_level() >= 3 else ""
        skip_pass = int(skip_pass_raw) if skip_pass_raw.isdigit() else -1
        for p in range(c.loop_count):
            if p == skip_pass and 0 < p < c.loop_count - 1:
                for ip in range(c.loop_start, c.loop_end):
                    if visit_index in self.aux_hidden_state_layers:
                        aux.append(x.to(self.model_dtype))
                    visit_index += 1
                continue
            if p > 0:
                bank, bank_out = blocks[len(prelude_blocks) + 1:], x
                x, blocks = prelude, list(prelude_blocks)
            for ip in range(c.loop_start, c.loop_end):
                if p > 0:
                    if (x.is_cuda and 1 <= x.shape[0] <= 64 and x.shape[1] == 2304 and 3 <= len(bank) + 1 <= 8
                            and not chima_verifier.active() and os.getenv("KAILLM_INKLING_FUSED_MIX", "1") != "0"):
                        msgs = decode_fused.mix_2pass(bank, bank_out, self.layers[ip].msg_query)
                    elif (x.is_cuda and x.shape[0] > 64 and x.shape[1] == 2304 and 2 <= len(bank) + 1 <= 8
                            and not chima_verifier.active() and os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0"):
                        msgs = glue_cuda.mix_fused(bank, bank_out, self.layers[ip].msg_query)
                    else:
                        msgs = G.mix(bank, bank_out, self.layers[ip].msg_query)
                else:
                    msgs = None
                x = visit(ip, p, x, blocks, msgs)
        for il in range(c.loop_end, c.num_hidden_layers):
            x = visit(il, 0, x, blocks)
        if (x.is_cuda and 1 <= x.shape[0] <= 64 and x.shape[1] == 2304 and 3 <= len(blocks) + 1 <= 8
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_FUSED_MIX", "1") != "0"):
            h = decode_fused.mix_2pass(blocks, x, self.output_res_query)[:, 0]
        elif (x.is_cuda and x.shape[0] > 64 and x.shape[1] == 2304 and 2 <= len(blocks) + 1 <= 8
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0"):
            h = glue_cuda.mix_fused(blocks, x, self.output_res_query)[:, 0]
        else:
            h = G.mix(blocks, x, self.output_res_query)[:, 0]
        if (h.is_cuda and h.shape[0] >= 1 and h.shape[1] == 2304
                and self.model_dtype in (torch.bfloat16, torch.float16)
                and (h.shape[0] <= 16 or os.getenv("KAILLM_INKLING_PREFILL_GLUE", "1") != "0")
                and not chima_verifier.active() and os.getenv("KAILLM_INKLING_FUSED_ATTN_RMS", "1") != "0"):
            hidden = decode_fused.attn_rms_1(h, self.norm, c.rms_norm_eps, out_dtype=self.model_dtype)
        else:
            hidden = G.attention_rms(h, self.norm, c.rms_norm_eps, self.model_dtype)
        if c.num_slots in self.aux_hidden_state_layers:
            aux.append(hidden)
        return (hidden, aux) if aux else hidden

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if blackwell.enabled(positions):
            return self._forward_fast(input_ids, positions, intermediate_tensors, inputs_embeds)
        c = self.config
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        x = G.embedding_rms(x, self.embed_norm, c.rms_norm_eps)
        tau = R.log_tau(positions, c.log_scale_floor, c.log_scale_alpha).float()
        blocks: list = []
        aux = []
        visit_index = 0

        def visit(layer, pass_index, x, blocks, messages=None):
            nonlocal visit_index
            if visit_index in self.aux_hidden_state_layers:
                aux.append(x.to(self.model_dtype))
            visit_index += 1
            s = c.slot(layer, pass_index)
            return self.layers[layer](x, blocks, positions, tau, self.slots[s].attn, self.slots[s].conv, messages,
                                      pass_index)

        for il in range(c.loop_start):
            x = visit(il, 0, x, blocks)
        prelude, prelude_blocks = x, list(blocks)
        bank = bank_out = None
        for p in range(c.loop_count):
            if p > 0:
                bank, bank_out = blocks[len(prelude_blocks) + 1:], x
                x, blocks = prelude, list(prelude_blocks)
            for ip in range(c.loop_start, c.loop_end):
                msgs = G.mix(bank, bank_out, self.layers[ip].msg_query) if p > 0 else None
                x = visit(ip, p, x, blocks, msgs)
        for il in range(c.loop_end, c.num_hidden_layers):
            x = visit(il, 0, x, blocks)
        h = G.mix(blocks, x, self.output_res_query)[:, 0]
        hidden = G.attention_rms(h, self.norm, c.rms_norm_eps, self.model_dtype)
        if c.num_slots in self.aux_hidden_state_layers:
            aux.append(hidden)
        return (hidden, aux) if aux else hidden


class Inkling2LoopForCausalLM(nn.Module, HasInnerState, IsHybrid, SupportsEagle3):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        if torch.cuda.is_available() and blackwell.is_turing(torch.device("cuda")):
            # Track 1 exact FP16 on Turing (sm_75): ensure cuBLAS FP16 GEMMs accumulate in exact FP32!
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        c = vllm_config.model_config.hf_text_config
        self.config = c
        self.model = InklingModel(vllm_config=vllm_config, prefix="model")
        self.lm_head = ParallelLMHead(c.vocab_size, c.hidden_size, quant_config=vllm_config.quant_config,
                                      prefix="lm_head")
        self.logits_processor = LogitsProcessor(c.vocab_size, soft_cap=c.final_logit_softcapping or None)
        from vllm_gguf_plugin.gguf_utils import check_gguf_file
        from vllm_gguf_plugin.qwen35_metadata import resolve_gguf_shards
        self.gguf_paths = []
        mc = vllm_config.model_config
        for ref in (getattr(mc, "model_weights", None), mc.model):     # the plugin keeps the GGUF in model_weights
            try:
                # a local GGUF by name or by content: a file without the .gguf suffix (e.g. a Hugging Face
                # cache blob) still carries the ITQ experts and compensators (issue #3)
                if ref and (str(ref).endswith(".gguf") or check_gguf_file(str(ref))):
                    self.gguf_paths = [str(p) for p in resolve_gguf_shards(ref)]
                    break
            except Exception:              # not a local GGUF (no ITQ experts to load)
                continue

    # hybrid cache planning: one short-conv state per layer visit
    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        if any(i < 0 or i > self.config.num_slots for i in layers):
            raise ValueError("Inkling drafter tap is outside the unrolled target")
        self.model._set_aux_hidden_state_layers(layers)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
        return MambaStateDtypeCalculator.short_conv_state_dtype(vllm_config.model_config.dtype,
                                                                vllm_config.cache_config.mamba_cache_dtype)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
        c = vllm_config.model_config.hf_text_config
        return MambaStateShapeCalculator.short_conv_state_shape(tp_world_size=1, intermediate_size=c.conv_channels,
                                                               conv_kernel=c.conv_L_cache,
                                                               num_spec=vllm_config.num_speculative_tokens)

    @classmethod
    def get_mamba_state_copy_func(cls):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors: IntermediateTensors | None = None,
                inputs_embeds=None):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is not None and self.config.vocab_size_unpadded < logits.shape[-1]:
            logits[..., self.config.vocab_size_unpadded:] = float("-inf")
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        from vllm_gguf_plugin.inkling.loading import load_inkling_weights
        return load_inkling_weights(self, weights)
