# SPDX-License-Identifier: Apache-2.0
"""EXL3 safetensors weight loader for `Inkling2LoopForCausalLM` (`inkling2_loop`).

Supports all standard Hugging Face EXL3 Inkling-2-Mini checkpoint layouts:
  - EXL3 trellis attention/unembed/expert projections (`*.trellis` + `*.suh`/`*.svh` + optional `mul1`/`mcg`)
  - EXL3 trellis-coded token embeddings (`model.llm.embed.{trellis,signs}`)
  - MLX 8-bit affine token embeddings / unembed (`*.{weight,scales,biases}`)
  - Unquantized BF16/FP16 attention/embed projections

Dequantizes EXL3 weights to BF16 (`W = diag(svh) H_128 W_hat^T H_128 diag(suh)`) on the target
device using the bit-exact EXL3 CUDA reconstructor and streams them in `Inkling2LoopForCausalLM`
parameter order (matching `vllm_gguf_plugin/inkling/loading.py` and llama.cpp `inkling2_loop`).
"""

from __future__ import annotations

import re
from contextlib import ExitStack
from typing import Any, Iterator

import torch
from safetensors import safe_open

from ..qwen4_formats.stq_tables import fwht_sign_apply, mlx_affine_dequant_bf16
from .cuda_ops import exl3_reconstruct_bf16
from .format import (
    EXL3LayerSpec,
    EXL3ModelIndex,
    exl3_dequant_cpu,
    unpack_bitfield_signs,
)

_ATTN_LINEAR_MAP = {
    "wq_du": "q_proj",
    "wk_dv": "k_proj",
    "wv_dv": "v_proj",
    "wo_ud": "o_proj",
    "gate_attn": "gate_proj",
    "wr_du": "rel_proj",
    "attn_sink_proj": "sink_proj",
}

_CTRL_BRANCH_MAP = {
    "attn": "q",
    "k": "k",
    "v": "v",
    "mlp": "ffn",
}


def _hadamard_fp32_sign(
    w_nk: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
) -> torch.Tensor:
    """Apply `diag(sv) @ H_128 @ w_nk @ H_128 @ diag(su)` in full FP32 -> single BF16 rounding."""
    from ..qwen4_formats.stq_tables import _get_hadamard_matrix

    dev = w_nk.device
    n_pad, k_pad = int(w_nk.shape[0]), int(w_nk.shape[1])
    h = _get_hadamard_matrix(128, dev).float()
    su_f = su.to(device=dev, dtype=torch.float32)
    sv_f = sv.to(device=dev, dtype=torch.float32)

    # Chunk along N in 16384-row strips (exact multiple of 128) so large unembed stays <0.6 GB peak
    step_n = 16384
    if n_pad <= step_n:
        x = w_nk.float().reshape(n_pad, k_pad // 128, 128)
        x = torch.matmul(x, h).reshape(n_pad, k_pad) * su_f.unsqueeze(0)
        x = x.reshape(n_pad // 128, 128, k_pad)
        x = torch.einsum("ij,bjk->bik", h, x).reshape(n_pad, k_pad) * sv_f.unsqueeze(1)
        return x.to(torch.bfloat16).contiguous()

    out = torch.empty((n_pad, k_pad), dtype=torch.bfloat16, device="cpu")
    for n0 in range(0, n_pad, step_n):
        n1 = min(n0 + step_n, n_pad)
        nc = n1 - n0
        x = w_nk[n0:n1].float().reshape(nc, k_pad // 128, 128)
        x = torch.matmul(x, h).reshape(nc, k_pad) * su_f.unsqueeze(0)
        x = x.reshape(nc // 128, 128, k_pad)
        x = torch.einsum("ij,bjk->bik", h, x).reshape(nc, k_pad) * sv_f[n0:n1].unsqueeze(1)
        out[n0:n1].copy_(x.to(torch.bfloat16).cpu())
    return out


def _fit_vocab_rows(w: torch.Tensor, vocab_size: int) -> torch.Tensor:
    if w.shape[0] == vocab_size:
        return w.contiguous()
    if w.shape[0] > vocab_size:
        return w[:vocab_size].contiguous()
    out = torch.zeros((vocab_size, w.shape[1]), dtype=w.dtype, device=w.device)
    out[: w.shape[0]].copy_(w)
    return out


def decode_exl3_weight_bf16(
    spec: EXL3LayerSpec,
    handles: dict[str, Any],
    device: torch.device,
    *,
    out_features: int | None = None,
    in_features: int | None = None,
) -> torch.Tensor:
    """Decode one EXL3 linear projection to PyTorch linear weight `[out_features, in_features]` BF16."""
    trellis = handles[spec.trellis_file].get_tensor(f"{spec.prefix}.trellis")
    su_raw = handles[spec.su_file].get_tensor(spec.su_key)
    sv_raw = handles[spec.sv_file].get_tensor(spec.sv_key)

    if device.type == "cuda":
        tr_gpu = trellis.to(device=device, non_blocking=False)
        su = (unpack_bitfield_signs(su_raw.to(device)) if spec.su_is_packed else su_raw.to(device))
        sv = (unpack_bitfield_signs(sv_raw.to(device)) if spec.sv_is_packed else sv_raw.to(device))
        # exl3_reconstruct_bf16 returns W_hat [K_pad, N_pad]; transpose to [N_pad, K_pad] and apply
        # full-FP32 Hadamard + suh/svh so W^T = diag(svh) H W_hat^T H diag(suh).
        w_kn = exl3_reconstruct_bf16(tr_gpu, spec.k_half2, spec.codebook)
        w_nk = w_kn.T.contiguous()
        del w_kn, tr_gpu
        w_nk = _hadamard_fp32_sign(w_nk, su, sv)
    else:
        su = unpack_bitfield_signs(su_raw) if spec.su_is_packed else su_raw
        sv = unpack_bitfield_signs(sv_raw) if spec.sv_is_packed else sv_raw
        w_nk = exl3_dequant_cpu(trellis, su, sv, spec.k_half2, spec.codebook).T.contiguous().to(torch.bfloat16)

    if out_features is not None and w_nk.shape[0] != out_features:
        w_nk = _fit_vocab_rows(w_nk, out_features)
    if in_features is not None and w_nk.shape[1] != in_features:
        w_nk = w_nk[:, :in_features]
    return w_nk.contiguous()


def _strip_llm_prefix(name: str) -> str:
    if name.startswith("model.llm."):
        return name[len("model.llm.") :]
    if name.startswith("model.language_model."):
        return name[len("model.language_model.") :]
    if name.startswith("model."):
        return name[len("model.") :]
    return name


def _is_ignored_inkling_key(name: str) -> bool:
    if any(p in name for p in ("visual.", "vision_tower.", "mtp.", "markov_head", "nextn_predict")):
        return True
    # Standalone MTP draft keys at root level (e.g. `layers.0.self_attn.*`, `fuse_weight`, `mask_embed`, `norm.weight`)
    if not name.startswith("model."):
        return True
    return False


def _affine_bits_and_gs(config: dict[str, Any]) -> tuple[int, int]:
    for key in ("quantization", "quantization_config"):
        q = config.get(key)
        if isinstance(q, dict) and q.get("mode") == "affine":
            return int(q.get("bits", 8)), int(q.get("group_size", 64))
    return 8, 64


def iter_inkling_exl3_weights(
    index: EXL3ModelIndex,
    device: torch.device,
    config: Any,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream all `Inkling2LoopForCausalLM` weights from an EXL3 safetensors directory."""
    from .loader import _decode_exl3_trellis_embedding

    num_layers = int(config.num_hidden_layers)
    num_experts = int(config.num_experts)
    hidden = int(config.hidden_size)
    ff = int(config.moe_intermediate_size)
    vocab_size = int(config.vocab_size)
    n_heads = int(config.num_attention_heads)
    n_kv = int(config.num_key_value_heads)
    head_dim = int(config.head_dim)
    n_rel = int(config.relative_length)
    loop_start = int(config.loop_start)
    loop_end = int(config.loop_end)
    aff_bits, aff_gs = _affine_bits_and_gs(index.config)

    attn_out_dims = {
        "q_proj": n_heads * head_dim,
        "k_proj": n_kv * head_dim,
        "v_proj": n_kv * head_dim,
        "o_proj": hidden,
        "gate_proj": n_heads * head_dim,
        "rel_proj": n_heads * n_rel,
        "sink_proj": n_heads,
    }
    attn_in_dims = {
        "q_proj": hidden,
        "k_proj": hidden,
        "v_proj": hidden,
        "o_proj": n_heads * head_dim,
        "gate_proj": hidden,
        "rel_proj": hidden,
        "sink_proj": hidden,
    }

    # Index EXL3 layers by normalized llm suffix
    exl3_by_norm: dict[str, EXL3LayerSpec] = {}
    for pfx, spec in index.layers.items():
        if _is_ignored_inkling_key(pfx):
            continue
        exl3_by_norm[_strip_llm_prefix(pfx)] = spec

    # Index non-EXL3 tensors by normalized llm suffix
    non_exl3_by_norm: dict[str, tuple[str, str]] = {}
    for k, fn in index.non_exl3_keys.items():
        if _is_ignored_inkling_key(k):
            continue
        non_exl3_by_norm[_strip_llm_prefix(k)] = (k, fn)

    needed_files = set()
    for spec in exl3_by_norm.values():
        needed_files.update((spec.trellis_file, spec.su_file, spec.sv_file))
        if spec.bias_file:
            needed_files.add(spec.bias_file)
    for _, fn in non_exl3_by_norm.values():
        needed_files.add(fn)

    with ExitStack() as stack:
        handles = {
            fn: stack.enter_context(safe_open(str(index.model_dir / fn), framework="pt", device="cpu"))
            for fn in sorted(needed_files)
        }

        def get_raw(norm_key: str) -> torch.Tensor:
            orig_k, fn = non_exl3_by_norm[norm_key]
            return handles[fn].get_tensor(orig_k)

        # ---- 1. Embeddings & LM Head ----
        if "embed.trellis" in non_exl3_by_norm and "embed.signs" in non_exl3_by_norm:
            w_emb = _decode_exl3_trellis_embedding(
                get_raw("embed.trellis"), get_raw("embed.signs"), hidden_size=hidden, out_dtype=torch.bfloat16
            )
            yield "model.embed_tokens.weight", _fit_vocab_rows(w_emb, vocab_size)
        elif "embed.weight" in non_exl3_by_norm and "embed.scales" in non_exl3_by_norm:
            w_emb = mlx_affine_dequant_bf16(
                get_raw("embed.weight"), get_raw("embed.scales"), get_raw("embed.biases"),
                bits=aff_bits, group_size=aff_gs,
            )
            yield "model.embed_tokens.weight", _fit_vocab_rows(w_emb, vocab_size)
        elif "embed.weight" in non_exl3_by_norm:
            yield "model.embed_tokens.weight", _fit_vocab_rows(get_raw("embed.weight").to(torch.bfloat16), vocab_size)
        elif "embed_tokens.weight" in non_exl3_by_norm:
            yield "model.embed_tokens.weight", _fit_vocab_rows(get_raw("embed_tokens.weight").to(torch.bfloat16), vocab_size)
        else:
            raise KeyError("Inkling EXL3 checkpoint missing token embedding tensor")

        if "unembed" in exl3_by_norm:
            w_lm = decode_exl3_weight_bf16(
                exl3_by_norm["unembed"], handles, device, out_features=vocab_size, in_features=hidden
            )
            yield "lm_head.weight", _fit_vocab_rows(w_lm.cpu(), vocab_size)
        elif "unembed.weight" in non_exl3_by_norm and "unembed.scales" in non_exl3_by_norm:
            w_lm = mlx_affine_dequant_bf16(
                get_raw("unembed.weight"), get_raw("unembed.scales"), get_raw("unembed.biases"),
                bits=aff_bits, group_size=aff_gs,
            )
            yield "lm_head.weight", _fit_vocab_rows(w_lm, vocab_size)
        elif "unembed.weight" in non_exl3_by_norm:
            yield "lm_head.weight", _fit_vocab_rows(get_raw("unembed.weight").to(torch.bfloat16), vocab_size)
        else:
            raise KeyError("Inkling EXL3 checkpoint missing unembed / lm_head tensor")

        # ---- 2. Global norms & attn_res queries ----
        yield "model.embed_norm", get_raw("embed_norm.weight")
        yield "model.norm", get_raw("norm.weight")
        if "attn_res.output_query" in non_exl3_by_norm:
            yield "model.output_res_query", get_raw("attn_res.output_query")
        elif "final_input.query" in non_exl3_by_norm:
            yield "model.output_res_query", get_raw("final_input.query")

        # Cross-pass message queries (core layers [loop_start, loop_end))
        q_key = (
            "middle_cycle_cross_pass_queries"
            if "middle_cycle_cross_pass_queries" in non_exl3_by_norm
            else "cross_pass_messages.queries"
        )
        kv_key = (
            "middle_cycle_cross_pass_kv_queries"
            if "middle_cycle_cross_pass_kv_queries" in non_exl3_by_norm
            else "cross_pass_messages.kv_queries"
        )
        q_cp = get_raw(q_key).float()
        kv_cp = get_raw(kv_key).float()
        n_core = loop_end - loop_start
        for i in range(n_core):
            msg_q = torch.stack([q_cp[2 * i], kv_cp[2 * i], kv_cp[2 * i + 1], q_cp[2 * i + 1]], dim=0)
            yield f"model.layers.{loop_start + i}.msg_query", msg_q

        # ---- 3. Per-layer weights ----
        for l_idx in range(num_layers):
            lp = f"layers.{l_idx}"
            out_p = f"model.layers.{l_idx}"

            # AttnRes queries: attn_queries.{i} feeds layer i + 1 (layer 0 has no attn_res_query)
            if l_idx > 0:
                aq_k = f"attn_res.attn_queries.{l_idx - 1}"
                if aq_k in non_exl3_by_norm:
                    yield f"{out_p}.attn_res_query", get_raw(aq_k)
            mq_k = f"attn_res.mlp_queries.{l_idx}"
            if mq_k in non_exl3_by_norm:
                yield f"{out_p}.ffn_res_query", get_raw(mq_k)

            # Attention linears (EXL3 or unquantized BF16/FP16)
            for hf_name, vllm_name in _ATTN_LINEAR_MAP.items():
                norm_k = f"{lp}.attn.{hf_name}"
                if norm_k in exl3_by_norm:
                    w = decode_exl3_weight_bf16(
                        exl3_by_norm[norm_k], handles, device,
                        out_features=attn_out_dims[vllm_name],
                        in_features=attn_in_dims[vllm_name],
                    )
                    yield f"{out_p}.attn.{vllm_name}.weight", w
                elif f"{norm_k}.weight" in non_exl3_by_norm:
                    yield f"{out_p}.attn.{vllm_name}.weight", get_raw(f"{norm_k}.weight").to(torch.bfloat16)

            # Attention clips, rel bias, and short convolutions
            yield f"{out_p}.attn.q_clip", get_raw(f"{lp}.attn.q_l2_clip.scale")
            yield f"{out_p}.attn.rel_clip", get_raw(f"{lp}.attn.rel_l2_clip.scale")
            yield f"{out_p}.attn.rel_bias", get_raw(f"{lp}.attn.rel_logits_proj.proj").T.contiguous()

            for cv in ("k", "v"):
                st_k = f"{lp}.attn.{cv}_sconv.static_w"
                wt_k = f"{lp}.attn.{cv}_sconv.weight"
                wp_k = f"{lp}.attn.{cv}_sconv.weight_proj"
                if st_k in non_exl3_by_norm:
                    # Global attention dynamic short-conv: static_w [4, kvd] -> flip(0).T -> [kvd, 4]
                    yield f"{out_p}.attn.{cv}_conv", get_raw(st_k).flip(0).T.contiguous()
                    if wp_k in exl3_by_norm:
                        w = decode_exl3_weight_bf16(exl3_by_norm[wp_k], handles, device)
                        yield f"{out_p}.attn.{cv}_conv_proj.weight", w
                    else:
                        yield f"{out_p}.attn.{cv}_conv_proj.weight", get_raw(wp_k).to(torch.bfloat16)
                elif wt_k in non_exl3_by_norm:
                    t = get_raw(wt_k)
                    yield f"{out_p}.attn.{cv}_conv", (t.squeeze(1) if t.ndim == 3 else t).contiguous()

            t_as = get_raw(f"{lp}.attn_sconv.weight")
            yield f"{out_p}.attn.post_conv", (t_as.squeeze(1) if t_as.ndim == 3 else t_as).contiguous()
            t_ms = get_raw(f"{lp}.mlp_sconv.weight")
            yield f"{out_p}.ffn_post_conv", (t_ms.squeeze(1) if t_ms.ndim == 3 else t_ms).contiguous()

            # Norms (SWA has attn_norm; global has q/k/v_input_norm)
            if f"{lp}.attn_norm.weight" in non_exl3_by_norm:
                yield f"{out_p}.attn_norm", get_raw(f"{lp}.attn_norm.weight")
            else:
                for qkv in ("q", "k", "v"):
                    k_in = (
                        f"{lp}.{qkv}_input_norm.weight"
                        if f"{lp}.{qkv}_input_norm.weight" in non_exl3_by_norm
                        else f"{lp}.{qkv}_input_layernorm.weight"
                    )
                    yield f"{out_p}.{qkv}_norm", get_raw(k_in)
            yield f"{out_p}.ffn_norm", get_raw(f"{lp}.mlp_norm.weight")

            # Router
            yield f"{out_p}.router", get_raw(f"{lp}.mlp.gate.weight")
            yield f"{out_p}.router_bias", get_raw(f"{lp}.mlp.gate.bias")

            # Loop controllers (physical core layers)
            if loop_start <= l_idx < loop_end:
                for hf_b, vllm_b in _CTRL_BRANCH_MAP.items():
                    for op in ("down", "gain", "forget"):
                        ck = f"{lp}.controllers.{hf_b}.{op}_weight"
                        yield f"{out_p}.ctrl_{vllm_b}_{op}", get_raw(ck)

            # Routed MoE experts: decode each expert to BF16 and stack into InklingExperts layout
            gate_up_stack = torch.empty((num_experts, 2 * ff, hidden), dtype=torch.bfloat16, device="cpu")
            down_stack = torch.empty((num_experts, hidden, ff), dtype=torch.bfloat16, device="cpu")
            for e in range(num_experts):
                gp_k = f"{lp}.mlp.experts.{e}.gate_proj"
                up_k = f"{lp}.mlp.experts.{e}.up_proj"
                dn_k = f"{lp}.mlp.experts.{e}.down_proj"
                if gp_k in exl3_by_norm:
                    wg = decode_exl3_weight_bf16(exl3_by_norm[gp_k], handles, device, out_features=ff, in_features=hidden)
                else:
                    wg = get_raw(f"{gp_k}.weight").to(torch.bfloat16)
                if up_k in exl3_by_norm:
                    wu = decode_exl3_weight_bf16(exl3_by_norm[up_k], handles, device, out_features=ff, in_features=hidden)
                else:
                    wu = get_raw(f"{up_k}.weight").to(torch.bfloat16)
                if dn_k in exl3_by_norm:
                    wd = decode_exl3_weight_bf16(exl3_by_norm[dn_k], handles, device, out_features=hidden, in_features=ff)
                else:
                    wd = get_raw(f"{dn_k}.weight").to(torch.bfloat16)
                gate_up_stack[e, :ff].copy_(wg.cpu())
                gate_up_stack[e, ff:].copy_(wu.cpu())
                down_stack[e].copy_(wd.cpu())
            yield f"{out_p}.experts.gate_up.weight", gate_up_stack
            yield f"{out_p}.experts.down.weight", down_stack
