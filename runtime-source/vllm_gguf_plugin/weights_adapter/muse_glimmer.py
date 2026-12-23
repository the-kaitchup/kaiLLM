# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer GGUF tensor mappings and weight loading (BF16, stock GGML, and ITQ/YAQA)."""

from __future__ import annotations

import logging
import os

import gguf
import torch

from ..deepseek41.embedding import CPUPinnedBF16Embedding
from ..muse_glimmer_metadata import _read_qk_scale_factor, muse_glimmer_config_dict
from ..qwen35_metadata import read_gguf_metadata, resolve_gguf_shards
from ..weight_utils import SCALAR_GGUF_TYPES, gguf_quant_weights_iterator_multi
from ..yaqa_gguf import read_yaqa_profile
from .base import BaseGGUFWeightsAdapter, GGUFLoadSpec

logger = logging.getLogger(__name__)


class MuseGlimmerCPUPinnedBF16Embedding(CPUPinnedBF16Embedding):
    """CPU-pinned untouched BF16 `token_embd.weight` (`0 B` GPU VRAM, zero-copy CUDA UVA)
    preserving any weightless `embed_norm` attached to the original embedding module."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        embed_norm: torch.nn.Module | None = None,
        pin_memory: bool = True,
    ) -> None:
        super().__init__(num_embeddings, embedding_dim, pin_memory=pin_memory)
        self.embed_norm = embed_norm

    def forward(
        self, input_ids: torch.Tensor, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        out = super().forward(input_ids, out_dtype=out_dtype)
        if self.embed_norm is not None:
            out = self.embed_norm(out)
        return out


def _glimmer_cpu_embed_enabled() -> bool:
    raw = os.environ.get("KAILLM_GLIMMER_CPU_EMBED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")

# Only the 4 per-layer sandwich norms are centered (+1 baked into GGUF at conversion time).
# Final `model.norm.weight` (`output_norm.weight`) is a standard uncentered RMSNorm!
_CENTERED_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".pre_feedforward_layernorm.weight",
    ".post_feedforward_layernorm.weight",
)


def muse_glimmer_name_map(num_hidden_layers: int) -> dict[str, str]:
    mapping = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }
    suffixes = {
        "attn_norm.weight": "input_layernorm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "pre_feedforward_layernorm.weight",
        "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_gate.weight": "self_attn.output_gate_proj.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    for layer in range(num_hidden_layers):
        for source, target in suffixes.items():
            mapping[f"blk.{layer}.{source}"] = f"model.layers.{layer}.{target}"
    return mapping


class MuseGlimmerGGUFAdapter(BaseGGUFWeightsAdapter):
    @classmethod
    def matches(cls, config) -> bool:
        return config.get_text_config().model_type in (
            "muse_glimmer",
            "muse_glimmer_text",
        )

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
        qk_scale = _read_qk_scale_factor(readers[0])
        config_dict = muse_glimmer_config_dict(
            read_gguf_metadata(readers[0]),
            names,
            yaqa=has_profile,
            qk_scale_factor=qk_scale,
        )
        config = model_config.hf_config.get_text_config()
        for key in (
            "num_hidden_layers",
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
                    f"Muse-Glimmer GGUF metadata {config_dict[key]!r}"
                )
        config.tie_word_embeddings = config_dict["tie_word_embeddings"]
        config.rope_is_neox_style = config_dict["rope_is_neox_style"]
        config.gguf_yaqa_profile = config_dict["gguf_yaqa_profile"]
        config.qk_scale_factor = config_dict["qk_scale_factor"]

        mapping = muse_glimmer_name_map(config.num_hidden_layers)
        expected = {"token_embd.weight", "output_norm.weight"}
        for name in mapping:
            if name.startswith("blk."):
                expected.add(name)
        if not config.tie_word_embeddings:
            expected.add("output.weight")
        if missing := sorted(expected - names):
            raise ValueError(f"Missing Muse-Glimmer GGUF tensors: {missing}")

        # Ignore synthesized constant QK-norm tensors (qk_scale_factor is native in vLLM),
        # shared ITQ trellis tables, and any optional rope_freqs tensors.
        ignored = (
            {n for n in names if n.startswith("itq.table.")}
            | {
                n
                for n in names
                if n.endswith(".attn_q_norm.weight") or n.endswith(".attn_k_norm.weight")
            }
            | {"rope_freqs.weight"}
        )
        if unexpected := sorted(names - mapping.keys() - components - ignored):
            raise ValueError(f"Unmapped Muse-Glimmer GGUF tensors: {unexpected}")

        mapping = {k: v for k, v in mapping.items() if k in names}
        unquantized = [
            mapping[name].removesuffix(".weight")
            for name, tensor in tensors.items()
            if name in mapping
            and name not in logical
            and tensor.tensor_type.name in SCALAR_GGUF_TYPES
        ]
        if "token_embd.weight" in tensors and "model.embed_tokens" not in unquantized:
            unquantized.append("model.embed_tokens")
        self._hidden_size = int(config.hidden_size)
        self._cpu_pinned_bf16_embed = bool(
            _glimmer_cpu_embed_enabled()
            and not config.tie_word_embeddings
            and "token_embd.weight" in tensors
        )
        compact_override = (
            True if os.getenv("VLLM_GGUF_BACKEND") == "compact" else False
        )
        self.load_spec = GGUFLoadSpec(
            [str(p) for p in paths],
            unquantized,
            mapping,
            compact_gguf=compact_override,
        )
        return self.load_spec

    def prepare_model(self, model):
        """Install CPU-pinned BF16 `token_embd` (0 B VRAM) and patch RoPE to GGUF NORM layout."""
        from vllm.model_executor.layers.rotary_embedding import get_rope

        if getattr(self, "_cpu_pinned_bf16_embed", False):
            lm = getattr(model, "language_model", model)
            inner = getattr(lm, "model", None)
            existing = getattr(inner, "embed_tokens", None) if inner is not None else None
            if (
                inner is not None
                and existing is not None
                and type(existing).__name__ != "PPMissingLayer"
                and not isinstance(existing, MuseGlimmerCPUPinnedBF16Embedding)
            ):
                cfg = getattr(lm, "config", None) or getattr(model, "config", None)
                if cfg is not None and hasattr(cfg, "get_text_config"):
                    cfg = cfg.get_text_config()
                num_emb = int(getattr(cfg, "vocab_size"))
                emb_dim = int(getattr(cfg, "hidden_size"))
                embed_norm = getattr(existing, "embed_norm", None)
                cpu_emb = MuseGlimmerCPUPinnedBF16Embedding(
                    num_emb, emb_dim, embed_norm=embed_norm
                )
                uva_ok = (not torch.cuda.is_available()) or (
                    cpu_emb._use_pin and cpu_emb.maybe_register_uva()
                )
                if not uva_ok:
                    logger.warning(
                        "Muse-Glimmer CPU-pinned BF16 embedding UVA unavailable "
                        "(container memlock/cuMemHostAlloc limit); keeping embed_tokens "
                        "on GPU to preserve FULL_DECODE_ONLY CUDA graphs."
                    )
                    del cpu_emb
                    self._cpu_pinned_bf16_embed = False
                else:
                    inner.embed_tokens = cpu_emb
                    del existing
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    logger.info(
                        "Installed Muse-Glimmer CPU-pinned BF16 token_embd.weight "
                        "(%dx%d, %.2f GB host RAM, 0 B GPU VRAM).",
                        num_emb,
                        emb_dim,
                        cpu_emb.host_bytes / 1e9,
                    )

        self._parameter_dtypes = {n: p.dtype for n, p in model.named_parameters()}
        for module in model.modules():
            rotary = getattr(module, "rotary_emb", None)
            if (
                rotary is not None
                and hasattr(module, "qk_norm")
                and hasattr(module, "output_gate_proj")
                and getattr(rotary, "is_neox_style", True)
            ):
                cfg = module.config
                ref_param = next(module.parameters(), None)
                device = ref_param.device if ref_param is not None else None
                dtype = ref_param.dtype if ref_param is not None else torch.bfloat16
                new_rope = get_rope(
                    module.head_dim,
                    max_position=cfg.max_position_embeddings,
                    rope_parameters=cfg.rope_parameters,
                    is_neox_style=False,
                )
                if device is not None:
                    new_rope = new_rope.to(device=device)
                # Keep cos_sin_cache dtype aligned with existing rotary module
                if hasattr(rotary, "cos_sin_cache") and hasattr(new_rope, "cos_sin_cache"):
                    new_rope.cos_sin_cache = new_rope.cos_sin_cache.to(
                        device=rotary.cos_sin_cache.device,
                        dtype=rotary.cos_sin_cache.dtype,
                    )
                else:
                    del dtype
                module.rotary_emb = new_rope

        import types as _types

        def _itq_mlp(mlp):
            if os.getenv("KAILLM_ITQ_FUSED_MLP", "1") != "1":
                return False
            gu, down = mlp.gate_up_proj, mlp.down_proj
            if getattr(gu, "_itq_shared_input", None) is not True or getattr(down, "_itq_shared_input", None) is None:
                return False
            if getattr(down, "_kai_input_gather", None) is not None:
                return False
            from ..quantization.itq import mlp_parts
            return mlp_parts(gu.yaqa_parts, down.yaqa_parts) or False

        def _itq_rows(x):
            from ..quantization.itq import max_gemv_rows
            return max_gemv_rows(x.device.index if x.device.index is not None else torch.cuda.current_device())

        def _mlp_forward(mlp, x):
            fused = mlp.__dict__.get("_itq_mlp")
            if fused is None:
                fused = mlp.__dict__["_itq_mlp"] = _itq_mlp(mlp)
            if fused and x.is_cuda and 0 < x.numel() // x.shape[-1] <= _itq_rows(x):
                from ..quantization.itq import forward_mlp
                return forward_mlp(fused[0], fused[1], x, raw=mlp.__dict__.get("_itq_raw_out", False))
            gate_up, _ = mlp.gate_up_proj(x)
            method = getattr(mlp.down_proj, "quant_method", None)
            if hasattr(method, "apply_swiglu"):
                return method.apply_swiglu(mlp.down_proj, gate_up, mlp.act_fn)
            out, _ = mlp.down_proj(mlp.act_fn(gate_up))
            return out

        for module_name, module in model.named_modules():
            if (
                module_name.endswith(".mlp")
                and all(hasattr(module, a) for a in ("gate_up_proj", "down_proj", "act_fn"))
                and getattr(module, "expert_gate", None) is None
            ):
                module.forward = _types.MethodType(_mlp_forward, module)

    def prepare_weights(self, model_config):
        del model_config
        pending_embed_qtype: int | None = None
        for name, weight in gguf_quant_weights_iterator_multi(
            self.load_spec.weights_source, self.load_spec.gguf_to_hf_name_map
        ):
            if name == "model.embed_tokens.qweight_type":
                pending_embed_qtype = int(weight.item())
                continue
            if name == "model.embed_tokens.qweight" and pending_embed_qtype is not None:
                from gguf import GGMLQuantizationType as WeightType
                from .. import ops

                qtype = pending_embed_qtype
                pending_embed_qtype = None
                hidden = int(self._hidden_size)
                block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
                row_bytes = (hidden // block_size) * type_size
                q_2d = weight.reshape(-1, row_bytes)
                nrows = int(q_2d.shape[0])
                target_dtype = self._parameter_dtypes.get(
                    "model.embed_tokens.weight", torch.bfloat16
                )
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
                    "Dequantized Muse-Glimmer token_embd.weight (%s, %dx%d) -> %s.",
                    WeightType(qtype).name,
                    nrows,
                    hidden,
                    target_dtype,
                )
                yield "model.embed_tokens.weight", out
                continue
            if weight.ndim > 1 and all(d == 1 for d in weight.shape[:-1]):
                weight = weight.reshape(weight.shape[-1])
            elif weight.ndim > 2 and all(d == 1 for d in weight.shape[:-2]):
                weight = weight.reshape(weight.shape[-2], weight.shape[-1])
            if name.endswith(_CENTERED_NORM_SUFFIXES):
                weight = weight.float() - 1.0
            dtype = self._parameter_dtypes.get(name)
            if dtype is not None and weight.is_floating_point():
                weight = weight.to(dtype)
            yield name, weight
