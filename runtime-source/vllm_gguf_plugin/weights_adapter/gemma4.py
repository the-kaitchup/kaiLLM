# SPDX-License-Identifier: Apache-2.0
"""Native Gemma 4 GGUF weights adapter (E2B, E4B, 26B-A4B MoE, 31B dense)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import logging

import gguf
import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - standalone CPU unit-test env
    logger = logging.getLogger(__name__)

from ..qwen35_metadata import resolve_gguf_shards
from ..weight_utils import SCALAR_GGUF_TYPES, gguf_quant_weights_iterator_multi
from .base import BaseGGUFWeightsAdapter, GGUFLoadSpec

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def gemma4_name_map(
    num_layers: int,
    *,
    num_kv_shared_layers: int = 0,
    enable_moe_block: bool = False,
    has_ple: bool = False,
) -> dict[str, str]:
    """Build exact GGUF -> vLLM `Gemma4ForCausalLM` parameter/buffer name map."""
    mapping: dict[str, str] = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }
    if has_ple:
        mapping.update({
            "per_layer_token_embd.weight": "model.embed_tokens_per_layer.weight",
            "per_layer_model_proj.weight": "model.per_layer_model_projection.weight",
            "per_layer_proj_norm.weight": "model.per_layer_projection_norm.weight",
        })

    first_kv_shared = max(0, int(num_layers) - int(num_kv_shared_layers or 0))
    for i in range(num_layers):
        g_pref = f"blk.{i}."
        h_pref = f"model.layers.{i}."
        mapping[g_pref + "attn_norm.weight"] = h_pref + "input_layernorm.weight"
        mapping[g_pref + "post_attention_norm.weight"] = h_pref + "post_attention_layernorm.weight"
        mapping[g_pref + "attn_q.weight"] = h_pref + "self_attn.q_proj.weight"
        mapping[g_pref + "attn_output.weight"] = h_pref + "self_attn.o_proj.weight"
        mapping[g_pref + "attn_q_norm.weight"] = h_pref + "self_attn.q_norm.weight"
        if i < first_kv_shared:
            mapping[g_pref + "attn_k.weight"] = h_pref + "self_attn.k_proj.weight"
            mapping[g_pref + "attn_v.weight"] = h_pref + "self_attn.v_proj.weight"
            mapping[g_pref + "attn_k_norm.weight"] = h_pref + "self_attn.k_norm.weight"
        mapping[g_pref + "ffn_norm.weight"] = h_pref + "pre_feedforward_layernorm.weight"
        mapping[g_pref + "post_ffw_norm.weight"] = h_pref + "post_feedforward_layernorm.weight"
        mapping[g_pref + "ffn_gate.weight"] = h_pref + "mlp.gate_proj.weight"
        mapping[g_pref + "ffn_up.weight"] = h_pref + "mlp.up_proj.weight"
        mapping[g_pref + "ffn_down.weight"] = h_pref + "mlp.down_proj.weight"
        mapping[g_pref + "layer_output_scale.weight"] = h_pref + "layer_scalar"

        if has_ple:
            mapping[g_pref + "inp_gate.weight"] = h_pref + "per_layer_input_gate.weight"
            mapping[g_pref + "proj.weight"] = h_pref + "per_layer_projection.weight"
            mapping[g_pref + "post_norm.weight"] = h_pref + "post_per_layer_input_norm.weight"

        if enable_moe_block:
            mapping[g_pref + "pre_ffw_norm_2.weight"] = h_pref + "pre_feedforward_layernorm_2.weight"
            mapping[g_pref + "post_ffw_norm_1.weight"] = h_pref + "post_feedforward_layernorm_1.weight"
            mapping[g_pref + "post_ffw_norm_2.weight"] = h_pref + "post_feedforward_layernorm_2.weight"
            mapping[g_pref + "ffn_gate_inp.weight"] = h_pref + "router.proj.weight"
            mapping[g_pref + "ffn_gate_inp.scale"] = h_pref + "router.scale"
            mapping[g_pref + "ffn_down_exps.scale"] = h_pref + "router.per_expert_scale"
            mapping[g_pref + "ffn_gate_up_exps.weight"] = h_pref + "experts.0.gate_up_proj.weight"
            mapping[g_pref + "ffn_gate_exps.weight"] = h_pref + "experts.0.gate_proj.weight"
            mapping[g_pref + "ffn_up_exps.weight"] = h_pref + "experts.0.up_proj.weight"
            mapping[g_pref + "ffn_down_exps.weight"] = h_pref + "experts.0.down_proj.weight"

    return mapping


def _expand_gemma4_weight(
    name: str,
    weight: torch.Tensor,
    *,
    param_dtypes: dict[str, torch.dtype] | None = None,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Expand Gemma 4 fused/3D MoE tensors & align floating dtypes without modifying packed bytes."""
    # Fused 3D [E, 2*inter, K_or_bytes] gate_up_proj -> per-expert gate_proj & up_proj.
    if ".experts.0.gate_up_proj." in name:
        if name.endswith(".qweight_type"):
            yield name.replace(".gate_up_proj.", ".gate_proj."), weight
            yield name.replace(".gate_up_proj.", ".up_proj."), weight
            return
        if weight.ndim == 3:
            gate_3d, up_3d = weight.chunk(2, dim=1)
            for expert_id in range(int(weight.shape[0])):
                g_w = gate_3d[expert_id].contiguous()
                u_w = up_3d[expert_id].contiguous()
                yield (
                    name.replace(".experts.0.gate_up_proj.", f".experts.{expert_id}.gate_proj."),
                    g_w,
                )
                yield (
                    name.replace(".experts.0.gate_up_proj.", f".experts.{expert_id}.up_proj."),
                    u_w,
                )
            return

    if weight.ndim == 3 and ".experts.0." in name:
        for expert_id, expert_weight in enumerate(weight.unbind(0)):
            yield (
                name.replace(".experts.0.", f".experts.{expert_id}."),
                expert_weight.contiguous(),
            )
        return

    if param_dtypes and weight.is_floating_point():
        target_dtype = param_dtypes.get(name)
        if target_dtype is not None and target_dtype.is_floating_point:
            weight = weight.to(dtype=target_dtype)

    yield name, weight


class Gemma4GGUFAdapter(BaseGGUFWeightsAdapter):
    """Weights adapter for native Gemma 4 GGUFs (dense, PLE, KV-shared, and MoE)."""

    load_spec: GGUFLoadSpec | None = None

    @classmethod
    def matches(cls, config) -> bool:
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        return getattr(text_cfg, "model_type", None) in ("gemma4", "gemma4_text")

    def prepare_model(self, model: torch.nn.Module) -> None:
        dtypes: dict[str, torch.dtype] = {}
        for name, param in model.named_parameters():
            dtypes[name] = param.data.dtype
        for name, buf in model.named_buffers():
            dtypes[name] = buf.data.dtype
        self._parameter_dtypes = dtypes

    def prepare_loading(
        self,
        model_path: str,
        model_config: ModelConfig,
    ) -> GGUFLoadSpec:
        text_config = model_config.hf_config.get_text_config()
        from ..weight_utils import open_fast_gguf_reader

        paths = resolve_gguf_shards(model_path)
        readers = [open_fast_gguf_reader(shard) for shard in paths]
        tensors = {t.name: t for reader in readers for t in reader.tensors}

        num_layers = int(text_config.num_hidden_layers)
        num_kv_shared = int(getattr(text_config, "num_kv_shared_layers", 0) or 0)
        enable_moe = bool(
            getattr(text_config, "enable_moe_block", False)
            or getattr(text_config, "num_experts", None)
        )
        has_ple = int(getattr(text_config, "hidden_size_per_layer_input", 0) or 0) > 0

        full_map = gemma4_name_map(
            num_layers,
            num_kv_shared_layers=num_kv_shared,
            enable_moe_block=enable_moe,
            has_ple=has_ple,
        )
        # Filter map to tensors actually present in the GGUF (handles optional output.weight,
        # attention_k_eq_v omitted attn_v.weight, and fused vs split MoE expert tensors).
        mapping = {g_name: hf_name for g_name, hf_name in full_map.items() if g_name in tensors}

        unquantized: list[str] = []
        moe_unquant_counts: dict[str, int] = {}
        moe_total_counts: dict[str, int] = {}
        for g_name, hf_name in mapping.items():
            if not g_name.endswith(".weight"):
                continue
            t_type = tensors[g_name].tensor_type.name
            is_unquant = t_type in SCALAR_GGUF_TYPES
            if ".experts.0." in hf_name:
                mod_prefix = hf_name.split(".experts.0.", 1)[0] + ".experts"
                moe_total_counts[mod_prefix] = moe_total_counts.get(mod_prefix, 0) + 1
                if is_unquant:
                    moe_unquant_counts[mod_prefix] = moe_unquant_counts.get(mod_prefix, 0) + 1
            elif is_unquant and hf_name.endswith(".weight"):
                mod_name = hf_name.removesuffix(".weight")
                unquantized.append(mod_name)
                if (
                    bool(getattr(text_config, "attention_k_eq_v", False))
                    and mod_name.endswith(".self_attn.k_proj")
                    and (g_name.replace("attn_k.weight", "attn_v.weight") not in tensors)
                ):
                    unquantized.append(mod_name.replace(".self_attn.k_proj", ".self_attn.v_proj"))

        for mod_prefix, total in moe_total_counts.items():
            if moe_unquant_counts.get(mod_prefix, 0) == total:
                unquantized.append(mod_prefix)

        # Keep tie_word_embeddings synced with actual output.weight presence.
        tied = "output.weight" not in tensors
        if hasattr(text_config, "tie_word_embeddings"):
            text_config.tie_word_embeddings = tied
        if hasattr(model_config.hf_config, "tie_word_embeddings"):
            model_config.hf_config.tie_word_embeddings = tied

        self.load_spec = GGUFLoadSpec(
            weights_source=[str(p) for p in paths],
            unquantized_modules=sorted(set(unquantized)),
            gguf_to_hf_name_map=mapping,
        )
        return self.load_spec

    def prepare_weights(
        self,
        model_config: ModelConfig,
    ) -> Iterable[tuple[str, torch.Tensor]]:
        del model_config
        assert self.load_spec is not None
        param_dtypes = getattr(self, "_parameter_dtypes", None)
        for name, weight in gguf_quant_weights_iterator_multi(
            self.load_spec.weights_source,
            self.load_spec.gguf_to_hf_name_map,
        ):
            yield from _expand_gemma4_weight(name, weight, param_dtypes=param_dtypes)
