# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

import gguf
import regex
import torch
from transformers import AutoModelForCausalLM
from vllm.logger import init_logger

from ..gguf_utils import maybe_patch_hf_config_from_gguf
from ..qwen35_metadata import resolve_gguf_shards
from ..weight_utils import (
    SCALAR_GGUF_TYPES,
    get_gguf_extra_tensor_names,
    get_gguf_weight_type_map,
    gguf_quant_weights_iterator_multi,
)
from .base import BaseGGUFWeightsAdapter, GGUFLoadSpec

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import ModelConfig

logger = init_logger(__name__)

# Architectures whose llama.cpp GGUF converter stores attn_q/attn_k in interleaved
# (LLAMA_ROPE_TYPE_NORM, is_neox_style=False) order rather than HF NeoX half-split order.
# Matches llama.cpp `llama_model_rope_type()` verbatim so vLLM's LlamaForCausalLM (and other
# HF models that default to is_neox_style=True) apply the exact matching RoPE pairing.
_GGUF_NORM_ROPE_ARCHS = frozenset({
    "llama",
    "llama4",
    "mistral",
    "mistral3",
    "granite",
    "granitemoe",
    "granitemoehybrid",
    "deepseek",
    "deepseek2",
    "command-r",
    "cohere",
    "cohere2",
    "baichuan",
    "internlm2",
    "minicpm",
    "olmo",
    "arctic",
    "smollm3",
    "arcee",
    "ernie4_5",
    "ernie4_5_moe",
    "bailingmoe",
    "glm4",
    "chatglm",
})


class GGUFWeightsAdapter(BaseGGUFWeightsAdapter):
    """Default adapter for GGUF models."""

    load_spec = None

    @classmethod
    def matches(cls, config) -> bool:
        del config
        return True

    def patch_hf_config(self, model_path: str, hf_config: PretrainedConfig):
        return maybe_patch_hf_config_from_gguf(model_path, hf_config)

    def build_name_map(self, model_config: ModelConfig) -> dict[str, str]:
        config = model_config.hf_config
        text_config = config.get_text_config()
        model_type = config.model_type
        is_multimodal = (
            hasattr(config, "vision_config") and config.vision_config is not None
        )

        gguf_to_hf_name_map: dict[str, str] = {}
        sideload_params: list[re.Pattern] = []

        if model_type == "cohere":
            model_type = "command-r"
        if model_type == "cohere2":
            gguf_to_hf_name_map["output.weight"] = "lm_head.weight"
        if model_type == "gemma3_text":
            model_type = "gemma3"
        if model_type == "gemma4_text":
            model_type = "gemma4"
        if model_type in ("deepseek_v3", "deepseek_v2"):
            model_type = "deepseek2"
            for idx in range(config.num_hidden_layers):
                gguf_to_hf_name_map[f"blk.{idx}.exp_probs_b.bias"] = (
                    f"model.layers.{idx}.mlp.gate.e_score_correction_bias"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_down_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.down_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_gate_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.gate_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_up_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.up_proj.weight"
                )
                sideload_params.extend(
                    [
                        regex.compile(
                            f"model\\.layers\\.{idx}"
                            r"\.mlp\.experts\.[0-9]+\.(gate|up|down)_proj\.weight"
                        ),
                        regex.compile(
                            f"model\\.layers\\.{idx}"
                            r"\.mlp\.experts\.(gate_up_proj|down_proj)"
                        ),
                    ]
                )
        if model_type in ("qwen2_moe", "qwen3_moe"):
            model_type = model_type.replace("_", "")
            for idx in range(config.num_hidden_layers):
                gguf_to_hf_name_map[f"blk.{idx}.ffn_down_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.down_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_gate_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.gate_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_up_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.up_proj.weight"
                )
                sideload_params.extend(
                    [
                        regex.compile(
                            f"model\\.layers\\.{idx}"
                            r"\.mlp\.experts\.[0-9]+\.(gate|up|down)_proj\.weight"
                        ),
                        regex.compile(
                            f"model\\.layers\\.{idx}"
                            r"\.mlp\.experts\.(gate_up_proj|down_proj)"
                        ),
                    ]
                )
        if model_type == "olmoe":
            for idx in range(config.num_hidden_layers):
                gguf_to_hf_name_map[f"blk.{idx}.ffn_down_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.down_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_gate_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.gate_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_up_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.up_proj.weight"
                )
                sideload_params.extend(
                    [
                        regex.compile(
                            f"model\\.layers\\.{idx}"
                            r"\.mlp\.experts\.[0-9]+\.(gate|up|down)_proj\.weight"
                        ),
                        regex.compile(
                            f"model\\.layers\\.{idx}"
                            r"\.mlp\.experts\.(gate_up_proj|down_proj)"
                        ),
                    ]
                )
        if model_type == "minimax_m2":
            model_type = "minimax-m2"
            for idx in range(config.num_hidden_layers):
                gguf_to_hf_name_map[f"blk.{idx}.exp_probs_b.bias"] = (
                    f"model.layers.{idx}.block_sparse_moe.e_score_correction_bias"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_down_exps.weight"] = (
                    f"model.layers.{idx}.block_sparse_moe.experts.0.w2.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_gate_exps.weight"] = (
                    f"model.layers.{idx}.block_sparse_moe.experts.0.w1.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_up_exps.weight"] = (
                    f"model.layers.{idx}.block_sparse_moe.experts.0.w3.weight"
                )
                sideload_params.append(
                    regex.compile(
                        f"model\\.layers\\.{idx}"
                        r"\.block_sparse_moe\.experts\.(gate_up_proj|down_proj)"
                    )
                )

        arch = None
        for key, value in gguf.MODEL_ARCH_NAMES.items():
            if value == model_type:
                arch = key
                break
        if arch is None:
            raise RuntimeError(f"Unknown gguf model_type: {model_type}")

        text_name_map = gguf.get_tensor_name_map(arch, text_config.num_hidden_layers)

        if is_multimodal:
            mm_proj_arch = gguf.MODEL_ARCH.MMPROJ
            vision_name_map = gguf.get_tensor_name_map(
                mm_proj_arch, config.vision_config.num_hidden_layers
            )
        else:
            vision_name_map = None

        with torch.device("meta"):
            dummy_model = AutoModelForCausalLM.from_config(
                config, trust_remote_code=model_config.trust_remote_code
            )

        state_dict = dummy_model.state_dict()
        if hf_checkpoint_map := getattr(
            dummy_model, "_checkpoint_conversion_mapping", None
        ):

            def revert_hf_rename(name: str) -> str:
                for original_name, hf_name in hf_checkpoint_map.items():
                    if hf_name in name:
                        name = name.replace(hf_name, original_name).lstrip("^")
                return name

            state_dict = {
                revert_hf_rename(name): tensor for name, tensor in state_dict.items()
            }

        if model_type == "minimax-m2" and not hf_checkpoint_map:
            state_dict = {
                name.replace(".mlp.", ".block_sparse_moe."): tensor
                for name, tensor in state_dict.items()
            }

        def find_hf_name_in_tensor_map(hf_name: str) -> str | None:
            if is_multimodal and hf_name.startswith("model."):
                hf_name = hf_name[6:]
            if hf_name.startswith("language_model."):
                hf_name = hf_name[15:]
                if is_multimodal:
                    hf_name = "model." + hf_name
            if hf_name.endswith((".weight", ".bias")):
                base_name, suffix = hf_name.rsplit(".", 1)
            else:
                base_name, suffix = hf_name, ""
                if base_name.endswith("_weight"):
                    base_name = base_name[:-7]
                    suffix = "weight"
            gguf_name = None
            if vision_name_map is not None:
                gguf_name = vision_name_map.get_name(base_name)
            if gguf_name is None:
                gguf_name = text_name_map.get_name(base_name)
            if gguf_name is None:
                return None
            return gguf_name + "." + suffix

        unmapped_params = []
        for hf_name in state_dict:
            gguf_name_with_suffix = find_hf_name_in_tensor_map(hf_name)
            if gguf_name_with_suffix is not None:
                gguf_to_hf_name_map[gguf_name_with_suffix] = hf_name
                logger.debug("Mapped GGUF %s → HF %s", gguf_name_with_suffix, hf_name)
            elif hf_name not in gguf_to_hf_name_map.values():
                unmapped_params.append(hf_name)

        if unmapped_params:
            unmapped_params = [
                x
                for x in unmapped_params
                if not any(regex.fullmatch(p, x) for p in sideload_params)
            ]
        if unmapped_params:
            raise RuntimeError(
                f"Failed to map GGUF parameters "
                f"({len(unmapped_params)}): {unmapped_params}"
            )
        return gguf_to_hf_name_map

    def map_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for hf_name, weight in weights:
            weight = self.transform_weight(hf_name, weight)
            if weight.ndim == 3 and ".experts.0." in hf_name:
                for expert_id, expert_weight in enumerate(weight.unbind()):
                    expert_name = hf_name.replace(
                        ".experts.0.", f".experts.{expert_id}."
                    )
                    yield expert_name, expert_weight
            else:
                yield hf_name, weight

    @staticmethod
    def _get_all_gguf_files(model_path: str) -> list[str]:
        return [str(path) for path in resolve_gguf_shards(model_path)]

    def update_tie_word_embeddings(
        self,
        model_path: str,
        hf_config: PretrainedConfig,
        gguf_to_hf_name_map: dict[str, str],
    ) -> None:
        if "lm_head.weight" not in gguf_to_hf_name_map.values():
            return

        missing_names = set(gguf_to_hf_name_map.values())
        for gguf_file in self._get_all_gguf_files(model_path):
            missing_names.intersection_update(
                get_gguf_extra_tensor_names(gguf_file, gguf_to_hf_name_map)
            )
        hf_config.update({"tie_word_embeddings": "lm_head.weight" in missing_names})

    def get_weight_type_map(
        self,
        model_path: str,
        gguf_to_hf_name_map: dict[str, str],
    ) -> dict[str, str]:
        weight_type_map = {}
        for gguf_file in self._get_all_gguf_files(model_path):
            weight_type_map.update(
                get_gguf_weight_type_map(gguf_file, gguf_to_hf_name_map)
            )
        return weight_type_map

    @staticmethod
    def get_unquantized_modules(weight_type_map: dict[str, str]) -> list[str]:
        return [
            name.removesuffix(".weight")
            for name, weight_type in weight_type_map.items()
            if weight_type in SCALAR_GGUF_TYPES and name.endswith(".weight")
        ]

    def prepare_loading(
        self,
        model_path: str,
        model_config: ModelConfig,
    ) -> GGUFLoadSpec:
        model_config.hf_config = self.patch_hf_config(
            model_path, model_config.hf_config
        )
        gguf_to_hf_name_map = self.build_name_map(model_config)
        self.update_tie_word_embeddings(
            model_path, model_config.hf_config, gguf_to_hf_name_map
        )
        weight_type_map = self.get_weight_type_map(model_path, gguf_to_hf_name_map)
        unquantized_modules = self.get_unquantized_modules(weight_type_map)
        # MLA attention absorbs `kv_b_proj` into dense W_UK_T/W_UV during process_weights_after_loading;
        # keep kv_b_proj unquantized (auto-dequantized on load) so vLLM's MLA absorption works on GGUFs.
        if getattr(model_config.hf_config.get_text_config(), "kv_lora_rank", None) is not None:
            for hf_name in gguf_to_hf_name_map.values():
                if hf_name.endswith(".kv_b_proj.weight"):
                    mod_prefix = hf_name.removesuffix(".weight")
                    if mod_prefix not in unquantized_modules:
                        unquantized_modules.append(mod_prefix)
        self.load_spec = GGUFLoadSpec(
            weights_source=self._get_all_gguf_files(model_path),
            gguf_to_hf_name_map=gguf_to_hf_name_map,
            unquantized_modules=unquantized_modules,
        )
        return self.load_spec

    def prepare_model(self, model: torch.nn.Module) -> None:
        """Match llama.cpp RoPE pairing (NORM vs NeoX), `rope_freqs.weight`, and unquantized embedding targets."""
        self._unquantized_embed_targets: dict[str, tuple[int, torch.dtype]] = {}
        for mod_name, mod in model.named_modules():
            if (
                hasattr(mod, "weight")
                and not hasattr(mod, "qweight")
                and getattr(mod, "weight", None) is not None
                and isinstance(mod.weight, torch.Tensor)
                and mod.weight.ndim == 2
                and (
                    "embed_tokens" in mod_name
                    or mod_name == "lm_head"
                    or mod_name.endswith(".kv_b_proj")
                )
            ):
                self._unquantized_embed_targets[mod_name] = (
                    int(mod.weight.shape[1]),
                    mod.weight.dtype,
                )
        if not self.load_spec or not self.load_spec.weights_source:
            return
        first_shard = self.load_spec.weights_source[0]
        try:
            from ..weight_utils import FastGGUFReader

            reader = FastGGUFReader(str(first_shard))
        except Exception:
            try:
                reader = gguf.GGUFReader(str(first_shard))
            except Exception:
                return
        arch_field = reader.get_field("general.architecture")
        arch = str(arch_field.contents()) if arch_field is not None else ""

        rope_freqs = None
        for tensor in reader.tensors:
            if tensor.name == "rope_freqs.weight":
                import numpy as np

                arr = np.asarray(tensor.data, dtype=np.float32).reshape(-1)
                if arr.size > 0 and not np.allclose(arr, 1.0):
                    rope_freqs = torch.from_numpy(arr.copy()).to(dtype=torch.float64)
                break

        use_norm_rope = arch in _GGUF_NORM_ROPE_ARCHS
        if not use_norm_rope and rope_freqs is None:
            return

        patched_neox: set[int] = set()
        patched_cache: set[int] = set()
        for mod in model.modules():
            if not hasattr(mod, "cos_sin_cache"):
                continue
            mid = id(mod)
            if use_norm_rope and hasattr(mod, "is_neox_style") and mid not in patched_neox:
                mod.is_neox_style = False
                patched_neox.add(mid)
            if (
                rope_freqs is not None
                and mid not in patched_cache
                and hasattr(mod, "base")
                and hasattr(mod, "rotary_dim")
                and not hasattr(mod, "short_factor")
                and int(mod.rotary_dim) // 2 == int(rope_freqs.numel())
                and mod.cos_sin_cache.ndim == 2
                and int(mod.cos_sin_cache.shape[1]) == int(mod.rotary_dim)
            ):
                n_pos = int(mod.cos_sin_cache.shape[0])
                inv_freq = 1.0 / (
                    float(mod.base)
                    ** (
                        torch.arange(0, int(mod.rotary_dim), 2, dtype=torch.float64)
                        / float(mod.rotary_dim)
                    )
                )
                inv_freq = (inv_freq / rope_freqs).to(torch.float32)
                t_pos = torch.arange(n_pos, dtype=torch.float32)
                freqs = torch.einsum("i,j->ij", t_pos, inv_freq)
                cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(
                    dtype=mod.cos_sin_cache.dtype,
                    device=mod.cos_sin_cache.device,
                )
                mod.cos_sin_cache.copy_(cache)
                patched_cache.add(mid)
        if patched_neox:
            logger.info(
                "GGUF %s: switched %d RotaryEmbedding module(s) to interleaved RoPE (is_neox_style=False).",
                arch,
                len(patched_neox),
            )
        if patched_cache:
            logger.info(
                "GGUF %s: applied rope_freqs.weight (%d dims) to %d RotaryEmbedding cache(s).",
                arch,
                int(rope_freqs.numel()),
                len(patched_cache),
            )

    def prepare_weights(
        self,
        model_config: ModelConfig,
    ) -> Iterable[tuple[str, torch.Tensor]]:
        del model_config
        weights = gguf_quant_weights_iterator_multi(
            self.load_spec.weights_source,
            self.load_spec.gguf_to_hf_name_map,
        )
        unquant_embeds = getattr(self, "_unquantized_embed_targets", None) or {}
        if not unquant_embeds:
            yield from self.map_weights(weights)
            return

        pending_qtypes: dict[str, int] = {}
        from gguf import GGMLQuantizationType as WeightType
        from .. import ops

        def _filtered():
            for name, weight in weights:
                if name.endswith(".qweight_type"):
                    prefix = name[:-len(".qweight_type")]
                    if prefix in unquant_embeds:
                        pending_qtypes[prefix] = int(weight.item())
                        continue
                if name.endswith(".qweight"):
                    prefix = name[:-len(".qweight")]
                    if prefix in unquant_embeds and prefix in pending_qtypes:
                        qtype = pending_qtypes.pop(prefix)
                        hidden, target_dtype = unquant_embeds[prefix]
                        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
                        row_bytes = (hidden // block_size) * type_size
                        q_2d = weight.reshape(-1, row_bytes)
                        nrows = int(q_2d.shape[0])
                        out = torch.empty((nrows, hidden), dtype=target_dtype, device="cpu")
                        use_triton = qtype in (WeightType.Q4_K, WeightType.Q5_K, WeightType.Q6_K)
                        if use_triton:
                            from ..triton.dequantize.interface import ggml_dequantize_triton
                        chunk = 16384
                        for s in range(0, nrows, chunk):
                            e = min(s + chunk, nrows)
                            q_gpu = q_2d[s:e].contiguous().cuda()
                            if use_triton:
                                deq = ggml_dequantize_triton(q_gpu, qtype, e - s, hidden, target_dtype)
                            else:
                                deq = ops.ggml_dequantize(q_gpu, qtype, e - s, hidden, target_dtype)
                            out[s:e].copy_(deq.reshape(e - s, hidden).cpu())
                            del q_gpu, deq
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        logger.info(
                            "Dequantized unquantized embedding target %s (%s, %dx%d) -> %s.",
                            prefix,
                            WeightType(qtype).name,
                            nrows,
                            hidden,
                            target_dtype,
                        )
                        yield f"{prefix}.weight", out
                        continue
                yield name, weight

        yield from self.map_weights(_filtered())
