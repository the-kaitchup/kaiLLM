# SPDX-License-Identifier: Apache-2.0
"""vLLM BaseModelLoader for native EXL3 safetensors checkpoints (local or Hugging Face)."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
from safetensors import safe_open
from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.utils import (
    initialize_model,
    process_weights_after_loading,
)
from vllm.utils.torch_utils import set_default_torch_dtype

from .format import EXL3ModelIndex, scan_exl3_safetensors
from .quant_config import EXL3Config

logger = init_logger(__name__)


def _resolve_exl3_model_dir(model_config: ModelConfig, load_config: LoadConfig) -> Path:
    ref = str(model_config.model_weights or model_config.model)
    p = Path(ref).expanduser()
    if p.is_dir():
        return p
    # Remote Hugging Face repo (optional `repo_id@revision` syntax supported)
    revision = model_config.revision
    repo_id = ref
    if "@" in repo_id and not Path(repo_id).exists():
        repo_id, rev_part = repo_id.rsplit("@", 1)
        if not revision:
            revision = rev_part
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=str(revision) if revision is not None else None,
        cache_dir=load_config.download_dir,
        ignore_patterns=load_config.ignore_patterns or ["cal_trace*"],
    )
    return Path(local_dir)


def _iter_non_exl3_weights(index: EXL3ModelIndex) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream all non-EXL3 tensors (embeddings, norms, routers, unquantized linears)."""
    by_file: dict[str, list[str]] = {}
    for name, fname in index.non_exl3_keys.items():
        by_file.setdefault(fname, []).append(name)
    for fname in sorted(by_file):
        fpath = index.model_dir / fname
        with safe_open(str(fpath), framework="pt", device="cpu") as fh:
            for name in by_file[fname]:
                yield name, fh.get_tensor(name)


class EXL3ModelLoader(BaseModelLoader):
    """Loads EXL3 safetensors checkpoints directly into vLLM models (Dense & MoE)."""

    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)

    def download_model(self, model_config: ModelConfig) -> None:
        _resolve_exl3_model_dir(model_config, self.load_config)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        model_dir = _resolve_exl3_model_dir(model_config, self.load_config)
        index = scan_exl3_safetensors(model_dir)
        model.load_weights(_iter_non_exl3_weights(index))

    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        model_dir = _resolve_exl3_model_dir(model_config, self.load_config)
        index = scan_exl3_safetensors(model_dir)
        if not index.layers:
            raise ValueError(f"No EXL3 `.trellis` layers found in {model_dir}")
        logger.info(
            "EXL3 loader: indexed %d EXL3 layers and %d unquantized tensors across %d safetensors shard(s) in %s",
            len(index.layers),
            len(index.non_exl3_keys),
            len(index.safetensors_files),
            model_dir,
        )

        target_device = torch.device(vllm_config.device_config.device)
        qcfg = vllm_config.quant_config
        if not isinstance(qcfg, EXL3Config):
            qcfg = EXL3Config.from_config(index.config.get("quantization_config") or {})
            vllm_config.quant_config = qcfg

        qcfg.exl3_index = index
        qcfg.exl3_device = target_device

        with ExitStack() as stack:
            handles = {
                fname: stack.enter_context(
                    safe_open(str(model_dir / fname), framework="pt", device="cpu")
                )
                for fname in index.safetensors_files
            }
            qcfg.exl3_handles = handles
            try:
                with set_default_torch_dtype(model_config.dtype):
                    with target_device:
                        model = initialize_model(vllm_config=vllm_config, prefix=prefix)
            finally:
                qcfg.exl3_handles = None

        # Load remaining unquantized tensors (embed_tokens, norms, routers, unquantized heads)
        model.load_weights(_iter_non_exl3_weights(index))
        process_weights_after_loading(model, model_config, target_device)
        return model.eval()
