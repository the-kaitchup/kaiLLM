# SPDX-License-Identifier: Apache-2.0
"""ModelOpt W4A16/W4A4 NVFP4 VocabParallelEmbedding support (e.g. Meta Muse-Glimmer-1.5-30B-NVFP4)."""

from __future__ import annotations

from functools import wraps
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )
    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False
    UnquantizedEmbeddingMethod = object  # type: ignore[assignment,misc]
    VocabParallelEmbedding = object  # type: ignore[assignment,misc]
    ParallelLMHead = object  # type: ignore[assignment,misc]

_E2M1_VALS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def dequant_nvfp4_rows(
    packed_u8: torch.Tensor,
    scale_fp8: torch.Tensor,
    scale_2: torch.Tensor,
    lut_f32: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize gathered NVFP4 rows (`[..., K/2]` uint8 + `[..., K/16]` fp8_e4m3fn + `[1]` fp32)."""
    lead = packed_u8.shape[:-1]
    hidden = int(packed_u8.shape[-1]) * 2
    lo = lut_f32[(packed_u8 & 0x0F).to(torch.int64)]
    hi = lut_f32[(packed_u8 >> 4).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*lead, hidden // 16, 16)
    scales = scale_fp8.float() * scale_2.float()
    return (vals * scales.unsqueeze(-1)).reshape(*lead, hidden).to(out_dtype)


def dequant_mxfp4_rows(
    packed_u8: torch.Tensor,
    scale_ue8m0: torch.Tensor,
    lut_f32: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize gathered OCP MXFP4 rows (`[..., K/2]` uint8 E2M1 + `[..., K/32]` uint8 UE8M0)."""
    lead = packed_u8.shape[:-1]
    hidden = int(packed_u8.shape[-1]) * 2
    lo = lut_f32[(packed_u8 & 0x0F).to(torch.int64)]
    hi = lut_f32[(packed_u8 >> 4).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*lead, hidden // group_size, group_size)
    scales = torch.exp2(scale_ue8m0.to(torch.float32) - 127.0)
    return (vals * scales.unsqueeze(-1)).reshape(*lead, hidden).to(out_dtype)


class CompressedTensorsMxfp4EmbeddingMethod(UnquantizedEmbeddingMethod):
    """On-the-fly compressed-tensors MXFP4 (E2M1 + block-32 UE8M0) VocabParallelEmbedding."""

    def __init__(self, group_size: int = 32) -> None:
        super().__init__()
        self.group_size = int(group_size)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, extra_weight_attrs
        hidden = int(input_size_per_partition)
        num_emb = int(sum(output_partition_sizes))
        assert hidden % self.group_size == 0, f"MXFP4 embedding dim {hidden} not divisible by {self.group_size}"

        weight_packed = nn.Parameter(torch.empty((num_emb, hidden // 2), dtype=torch.uint8), requires_grad=False)
        weight_scale = nn.Parameter(
            torch.empty((num_emb, hidden // self.group_size), dtype=torch.uint8),
            requires_grad=False,
        )

        def _row_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
            si = getattr(layer, "shard_indices", None)
            if si is not None:
                start = int(si.org_vocab_start_index)
                end = int(si.org_vocab_end_index)
                shard = loaded_weight[start:end]
            else:
                shard = loaded_weight
            n = int(shard.shape[0])
            param.data[:n].copy_(shard.to(dtype=param.dtype))
            if n < int(param.shape[0]):
                param.data[n:].zero_()

        weight_packed.weight_loader = _row_weight_loader  # type: ignore[attr-defined]
        weight_scale.weight_loader = _row_weight_loader  # type: ignore[attr-defined]

        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_buffer("_mxfp4_e2m1_lut", torch.tensor(_E2M1_VALS, dtype=torch.float32), persistent=False)
        layer._mxfp4_out_dtype = params_dtype
        layer._mxfp4_group_size = self.group_size

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        packed = F.embedding(input_, layer.weight_packed)
        scales_u8 = F.embedding(input_, layer.weight_scale)
        return dequant_mxfp4_rows(
            packed,
            scales_u8,
            layer._mxfp4_e2m1_lut,
            layer._mxfp4_out_dtype,
            group_size=layer._mxfp4_group_size,
        )


class ModelOptNvFp4EmbeddingMethod(UnquantizedEmbeddingMethod):
    """On-the-fly NVFP4 (E2M1 + block-16 FP8 E4M3FN + FP32 tensor scale) VocabParallelEmbedding."""

    def __init__(self, group_size: int = 16) -> None:
        super().__init__()
        self.group_size = int(group_size)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, extra_weight_attrs
        hidden = int(input_size_per_partition)
        num_emb = int(sum(output_partition_sizes))
        assert hidden % self.group_size == 0, f"NVFP4 embedding dim {hidden} not divisible by {self.group_size}"

        weight = nn.Parameter(torch.empty((num_emb, hidden // 2), dtype=torch.uint8), requires_grad=False)
        weight_scale = nn.Parameter(
            torch.empty((num_emb, hidden // self.group_size), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        weight_scale_2 = nn.Parameter(torch.ones((1,), dtype=torch.float32), requires_grad=False)

        def _row_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
            si = getattr(layer, "shard_indices", None)
            if si is not None:
                start = int(si.org_vocab_start_index)
                end = int(si.org_vocab_end_index)
                shard = loaded_weight[start:end]
            else:
                shard = loaded_weight
            n = int(shard.shape[0])
            param.data[:n].copy_(shard.to(dtype=param.dtype))
            if n < int(param.shape[0]):
                param.data[n:].zero_()

        def _scalar_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
            param.data.copy_(loaded_weight.reshape(param.shape).to(dtype=param.dtype))

        weight.weight_loader = _row_weight_loader  # type: ignore[attr-defined]
        weight_scale.weight_loader = _row_weight_loader  # type: ignore[attr-defined]
        weight_scale_2.weight_loader = _scalar_loader  # type: ignore[attr-defined]

        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_scale_2", weight_scale_2)
        layer.register_buffer("_nvfp4_e2m1_lut", torch.tensor(_E2M1_VALS, dtype=torch.float32), persistent=False)
        layer._nvfp4_out_dtype = params_dtype

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        packed = F.embedding(input_, layer.weight)
        # Gather fp8 scales via uint8 view so F.embedding works cleanly across all PyTorch builds & CUDA graphs
        scales_u8 = F.embedding(input_, layer.weight_scale.view(torch.uint8))
        scales_fp8 = scales_u8.view(torch.float8_e4m3fn)
        return dequant_nvfp4_rows(
            packed,
            scales_fp8,
            layer.weight_scale_2,
            layer._nvfp4_e2m1_lut,
            layer._nvfp4_out_dtype,
        )


def install_modelopt_nvfp4_embedding() -> None:
    """Patch vLLM ModelOpt quant configs to support NVFP4-quantized VocabParallelEmbedding."""
    if not _HAS_VLLM:
        return
    try:
        from vllm.model_executor.layers.quantization.modelopt import (
            ModelOptMixedPrecisionConfig,
            ModelOptNvFp4Config,
        )
    except Exception:
        return

    if not getattr(ModelOptMixedPrecisionConfig, "_kaillm_nvfp4_embed_patched", False):
        orig_mixed = ModelOptMixedPrecisionConfig.get_quant_method

        @wraps(orig_mixed)
        def _mixed_get_quant_method(self, layer: torch.nn.Module, prefix: str):
            res = orig_mixed(self, layer, prefix)
            if (
                res is None
                and isinstance(layer, VocabParallelEmbedding)
                and not isinstance(layer, ParallelLMHead)
            ):
                algo = self._resolve_quant_algo(prefix)
                if algo in ("NVFP4", "W4A16_NVFP4"):
                    gs = int(getattr(self.w4a16_nvfp4_config, "group_size", 16) or 16)
                    return ModelOptNvFp4EmbeddingMethod(group_size=gs)
            return res

        ModelOptMixedPrecisionConfig.get_quant_method = _mixed_get_quant_method  # type: ignore[method-assign]
        ModelOptMixedPrecisionConfig._kaillm_nvfp4_embed_patched = True

    if not getattr(ModelOptNvFp4Config, "_kaillm_nvfp4_embed_patched", False):
        orig_nv = ModelOptNvFp4Config.get_quant_method

        @wraps(orig_nv)
        def _nv_get_quant_method(self, layer: torch.nn.Module, prefix: str):
            res = orig_nv(self, layer, prefix)
            if (
                res is None
                and isinstance(layer, VocabParallelEmbedding)
                and not isinstance(layer, ParallelLMHead)
                and not self.is_layer_excluded(prefix)
            ):
                # Only use when checkpoint explicitly leaves embed_tokens unexcluded AND quantized
                ql = getattr(self, "quantized_layers", None)
                if isinstance(ql, dict) and prefix in ql:
                    gs = int(getattr(self, "group_size", 16) or 16)
                    return ModelOptNvFp4EmbeddingMethod(group_size=gs)
            return res

        ModelOptNvFp4Config.get_quant_method = _nv_get_quant_method  # type: ignore[method-assign]
        ModelOptNvFp4Config._kaillm_nvfp4_embed_patched = True

    # Patch CompressedTensorsConfig for W4A16 MXFP4 VocabParallelEmbedding (e.g. Intel AutoRound MXFP4)
    ct_cls = None
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )
        ct_cls = CompressedTensorsConfig
    except Exception:
        ct_cls = None

    if ct_cls is not None and not getattr(ct_cls, "_kaillm_mxfp4_embed_patched", False):
        orig_ct = ct_cls.get_quant_method

        @wraps(orig_ct)
        def _ct_get_quant_method(self, layer: torch.nn.Module, prefix: str):
            if isinstance(layer, VocabParallelEmbedding) and not isinstance(layer, ParallelLMHead):
                scheme_dict = self.get_scheme_dict(layer, layer_name=prefix)
                if scheme_dict is None and prefix.startswith("model.") and not prefix.startswith("model.language_model."):
                    alt_pref = "model.language_model." + prefix[len("model."):]
                    scheme_dict = self.get_scheme_dict(layer, layer_name=alt_pref)
                wq = scheme_dict.get("weights") if scheme_dict else None
                if (
                    wq is not None
                    and getattr(wq, "num_bits", None) == 4
                    and str(getattr(wq, "type", "")).lower().endswith("float")
                    and int(getattr(wq, "group_size", 0) or 0) == 32
                ):
                    return CompressedTensorsMxfp4EmbeddingMethod(group_size=32)
            return orig_ct(self, layer, prefix)

        ct_cls.get_quant_method = _ct_get_quant_method  # type: ignore[method-assign]
        ct_cls._kaillm_mxfp4_embed_patched = True

    # MuseGlimmerModel.__init__ constructs VocabParallelEmbedding without forwarding
    # quant_config/prefix; replace embed_tokens when ModelOpt NVFP4 or CompressedTensors MXFP4 quantizes it.
    try:
        from vllm.model_executor.models.muse_glimmer import MuseGlimmerModel
    except Exception:
        return

    if not getattr(MuseGlimmerModel, "_kaillm_nvfp4_embed_init_patched", False):
        orig_init = MuseGlimmerModel.__init__

        @wraps(orig_init)
        def _patched_init(self, *args, vllm_config=None, prefix: str = "", **kwargs):
            orig_init(self, *args, vllm_config=vllm_config, prefix=prefix, **kwargs)
            qcfg = getattr(self, "quant_config", None)
            emb_pref = f"{prefix}.embed_tokens" if prefix else "embed_tokens"
            need_quant_emb = False
            if isinstance(qcfg, (ModelOptMixedPrecisionConfig, ModelOptNvFp4Config)):
                algo = (
                    qcfg._resolve_quant_algo(emb_pref)
                    if hasattr(qcfg, "_resolve_quant_algo")
                    else None
                )
                need_quant_emb = algo in ("NVFP4", "W4A16_NVFP4")
            elif ct_cls is not None and isinstance(qcfg, ct_cls):
                old_emb_chk = getattr(self, "embed_tokens", None)
                if old_emb_chk is not None:
                    try:
                        sd = qcfg.get_scheme_dict(old_emb_chk, layer_name=emb_pref)
                        if sd is None and emb_pref.startswith("model.") and not emb_pref.startswith("model.language_model."):
                            sd = qcfg.get_scheme_dict(
                                old_emb_chk,
                                layer_name="model.language_model." + emb_pref[len("model."):],
                            )
                        wq = sd.get("weights") if sd else None
                        need_quant_emb = wq is not None
                    except Exception:
                        need_quant_emb = False
            if need_quant_emb:
                cfg = self.config
                old_emb = getattr(self, "embed_tokens", None)
                ref_p = next(old_emb.parameters(), None) if old_emb is not None else None
                dev = ref_p.device if ref_p is not None else torch.device("cpu")
                dtype = ref_p.dtype if ref_p is not None else torch.bfloat16
                if old_emb is not None:
                    for p in old_emb.parameters(recurse=False):
                        p.data = p.data.new_empty(0)
                    del old_emb
                with dev:
                    self.embed_tokens = VocabParallelEmbedding(
                        cfg.vocab_size,
                        cfg.hidden_size,
                        quant_config=qcfg,
                        prefix=emb_pref,
                        params_dtype=dtype,
                    )

        MuseGlimmerModel.__init__ = _patched_init  # type: ignore[method-assign]
        MuseGlimmerModel._kaillm_nvfp4_embed_init_patched = True
