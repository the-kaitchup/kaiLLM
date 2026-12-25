# SPDX-License-Identifier: Apache-2.0
"""vLLM BaseModelLoader for Muse-Glimmer extended dense formats (INT4/FITQ/Basalt-STQ/Honey-E8)."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import torch
import torch.nn as nn
from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.utils import (
    initialize_model,
    process_weights_after_loading,
)
from vllm.utils.torch_utils import set_default_torch_dtype

from ..weights_adapter.muse_glimmer import (
    MuseGlimmerCPUPinnedBF16Embedding,
    _glimmer_cpu_embed_enabled,
)
from .quant_config import GlimmerExtConfig
from .readers import open_glimmer_ext_source

logger = init_logger(__name__)


class GlimmerExtModelLoader(BaseModelLoader):
    """Loads Meta INT4, FITQ 1.0, Basalt Dense STQ, and Honey E8xE8 directly into MuseGlimmerForCausalLM."""

    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)

    def download_model(self, model_config: ModelConfig) -> None:
        del model_config

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        del model, model_config

    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        ref = str(model_config.model_weights or model_config.model)
        source = open_glimmer_ext_source(ref)
        target_device = torch.device(vllm_config.device_config.device)

        qcfg = vllm_config.quant_config
        if not isinstance(qcfg, GlimmerExtConfig):
            qcfg = GlimmerExtConfig(fmt=source.format_name, source_path=ref)
            vllm_config.quant_config = qcfg

        qcfg.source = source
        qcfg.device = target_device
        try:
            with set_default_torch_dtype(model_config.dtype):
                with target_device:
                    model = initialize_model(
                        vllm_config=vllm_config,
                        model_config=model_config,
                        prefix=prefix,
                    )

            # Install CPU-pinned BF16 embed_tokens (`0 B` GPU VRAM) with automatic GPU fallback if UVA unavailable.
            lm = getattr(model, "language_model", model)
            inner = getattr(lm, "model", None)
            existing = getattr(inner, "embed_tokens", None) if inner is not None else None
            embed_bf16 = source.load_embed_tokens_bf16_cpu()

            if _glimmer_cpu_embed_enabled() and inner is not None and existing is not None:
                embed_norm = getattr(existing, "embed_norm", None)
                num_emb, emb_dim = int(embed_bf16.shape[0]), int(embed_bf16.shape[1])
                cpu_emb = MuseGlimmerCPUPinnedBF16Embedding(num_emb, emb_dim, embed_norm=embed_norm)
                uva_ok = (not torch.cuda.is_available()) or (
                    cpu_emb._use_pin and cpu_emb.maybe_register_uva()
                )
                if uva_ok:
                    inner.embed_tokens = cpu_emb
                    for p in existing.parameters(recurse=False):
                        p.data = p.data.new_empty(0)
                    del existing
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    logger.info(
                        "glimmer_ext (%s): installed CPU-pinned BF16 embed_tokens (%.2f GB host RAM, 0 B VRAM).",
                        source.format_name,
                        cpu_emb.host_bytes / 1e9,
                    )
                else:
                    del cpu_emb

            def _weights_iter():
                yield "model.language_model.embed_tokens.weight", embed_bf16
                yield from source.iter_unquantized_weights()

            model.load_weights(_weights_iter())
            del embed_bf16
            gc.collect()
            process_weights_after_loading(model, model_config, target_device)
            return model.eval()
        finally:
            qcfg.source = None
            source.close()
