# SPDX-License-Identifier: Apache-2.0
"""Nanbeige GGUF tensor mappings and weight loading (BF16, stock GGML, and ITQ/chimachima)."""

from __future__ import annotations

import gguf

from ..nanbeige_metadata import nanbeige_config_dict
from ..qwen35_metadata import read_gguf_metadata, resolve_gguf_shards
from ..weight_utils import SCALAR_GGUF_TYPES, gguf_quant_weights_iterator_multi
from ..yaqa_gguf import read_yaqa_profile
from .base import BaseGGUFWeightsAdapter, GGUFLoadSpec


def nanbeige_name_map(num_physical_layers: int) -> dict[str, str]:
    mapping = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }
    suffixes = {
        "attn_norm.weight": "input_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    for layer in range(num_physical_layers):
        for source, target in suffixes.items():
            mapping[f"blk.{layer}.{source}"] = f"model.layers.{layer}.{target}"
    return mapping


class NanbeigeGGUFAdapter(BaseGGUFWeightsAdapter):
    @classmethod
    def matches(cls, config) -> bool:
        return config.get_text_config().model_type == "nanbeige"

    def prepare_loading(self, model_path, model_config):
        from ..weight_utils import open_fast_gguf_reader

        paths = resolve_gguf_shards(model_path)
        readers = [open_fast_gguf_reader(p) for p in paths]
        tensors, logical, components = {}, {}, set()
        has_profile = False
        for reader in readers:
            profile = read_yaqa_profile(reader)
            has_profile |= profile is not None
            descriptors = {} if profile is None else profile["tensors"]
            if logical.keys() & descriptors.keys():
                raise ValueError("Duplicate logical YAQA weights across GGUF shards")
            logical.update(descriptors)
            for descriptor in descriptors.values():
                components.update(descriptor["components"].values())
            for tensor in reader.tensors:
                if tensor.name in tensors:
                    raise ValueError(f"Duplicate GGUF tensor: {tensor.name}")
                tensors[tensor.name] = tensor

        names = set(tensors) | set(logical)
        config_dict = nanbeige_config_dict(
            read_gguf_metadata(readers[0]), names, yaqa=has_profile
        )
        config = model_config.hf_config.get_text_config()
        for key in (
            "num_physical_layers",
            "num_loops",
            "num_hidden_layers",
            "skip_loop_final_norm",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
        ):
            if getattr(config, key) != config_dict[key]:
                raise ValueError(
                    f"HF config {key}={getattr(config, key)!r} disagrees with "
                    f"Nanbeige GGUF metadata {config_dict[key]!r}"
                )
        config.tie_word_embeddings = config_dict["tie_word_embeddings"]
        config.rope_is_neox_style = config_dict["rope_is_neox_style"]
        config.gguf_yaqa_profile = config_dict["gguf_yaqa_profile"]

        mapping = nanbeige_name_map(config.num_physical_layers)
        expected = {"token_embd.weight", "output_norm.weight"}
        for name in mapping:
            if name.startswith("blk."):
                expected.add(name)
        if not config.tie_word_embeddings:
            expected.add("output.weight")
        if missing := sorted(expected - names):
            raise ValueError(f"Missing Nanbeige GGUF tensors: {missing}")
        ignored = {n for n in names if n.startswith("itq.table.")} | {"rope_freqs.weight"}
        if unexpected := sorted(
            names - mapping.keys() - components - ignored
        ):
            raise ValueError(f"Unmapped Nanbeige GGUF tensors: {unexpected}")

        mapping = {k: v for k, v in mapping.items() if k in names}
        unquantized = [
            mapping[name].removesuffix(".weight")
            for name, tensor in tensors.items()
            if name in mapping
            and name not in logical
            and tensor.tensor_type.name in SCALAR_GGUF_TYPES
        ]
        self.load_spec = GGUFLoadSpec([str(p) for p in paths], unquantized, mapping)
        return self.load_spec

    def prepare_model(self, model):
        self._parameter_dtypes = {n: p.dtype for n, p in model.named_parameters()}

    def prepare_weights(self, model_config):
        del model_config
        for name, weight in gguf_quant_weights_iterator_multi(
            self.load_spec.weights_source, self.load_spec.gguf_to_hf_name_map
        ):
            dtype = self._parameter_dtypes.get(name)
            if dtype is not None and weight.is_floating_point():
                weight = weight.to(dtype)
            yield name, weight
