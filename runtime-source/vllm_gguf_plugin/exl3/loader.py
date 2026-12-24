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
from .ngram_trellis import EXL3HostEngramTable, load_exl3_ngram_aux_tensors, scan_exl3_ngram_file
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


def _is_vision_tensor_name(name: str) -> bool:
    return (
        name.startswith(("model.visual.", "visual.", "model.vision_", "vision_"))
        or ".vision_tower." in name
        or ".vision_encoder." in name
        or ".vision_adapter." in name
        or ".vision_projection." in name
        or ".perception_emb_norm." in name
    )


def _iter_non_exl3_weights(
    index: EXL3ModelIndex,
    *,
    skip_vision: bool = False,
    skip_mtp: bool = False,
    skip_ngram: bool = False,
    only_mtp: bool = False,
    skip_keys: set[str] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream all non-EXL3 tensors (embeddings, norms, routers, unquantized linears)."""
    by_file: dict[str, list[str]] = {}
    for name, fname in index.non_exl3_keys.items():
        if skip_keys and name in skip_keys:
            continue
        if skip_vision and _is_vision_tensor_name(name):
            continue
        is_mtp_key = name.startswith("mtp.") or ".mtp." in name
        if only_mtp:
            if not (is_mtp_key or name.endswith("embed_tokens.weight") or name.startswith("lm_head.")):
                continue
        elif skip_mtp and is_mtp_key:
            continue
        if skip_ngram and ".ngram_embedding." in name:
            continue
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

        hf_cfg_chk = getattr(model_config, "hf_config", None)
        archs_chk = [str(a) for a in (getattr(hf_cfg_chk, "architectures", None) or [])]
        is_mtp_draft = any("MTP" in a for a in archs_chk) or str(prefix or "").startswith("mtp")

        # Attach zero-VRAM host-mmap `exl3_ngram_trellis` PLE/Engram table if present
        # (e.g. `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-*`'s `ngram_embedding.safetensors`).
        ngram_spec = None if is_mtp_draft else scan_exl3_ngram_file(model_dir)
        if ngram_spec is not None:
            aux = load_exl3_ngram_aux_tensors(ngram_spec)
            engram_table = EXL3HostEngramTable(
                ngram_spec,
                head_bias=aux.get("head_bias"),
            )
            hf_cfg = getattr(model_config, "hf_config", None)
            hf_text_cfg = getattr(model_config, "hf_text_config", None) or hf_cfg
            for cfg_obj in (hf_cfg, hf_text_cfg):
                if cfg_obj is None:
                    continue
                setattr(cfg_obj, "qwen4_engram_table", engram_table)
                if "layer_multipliers" in aux:
                    setattr(cfg_obj, "gguf_ple_layer_multipliers", aux["layer_multipliers"].tolist())
                if "head_offsets" in aux:
                    setattr(cfg_obj, "gguf_ple_head_offsets", aux["head_offsets"].tolist())
                if "head_vocab_sizes" in aux:
                    setattr(cfg_obj, "gguf_ple_head_vocab_sizes", aux["head_vocab_sizes"].tolist())
            logger.info(
                "EXL3 loader: attached host-mmap %s PLE table (%d rows x %d dim, %.2f GiB on disk, 0 MiB VRAM)",
                engram_table.type,
                engram_table.rows,
                engram_table.dim,
                engram_table.nbytes / (1 << 30),
            )

        mm_cfg = getattr(model_config, "multimodal_config", None)
        skip_vision = is_mtp_draft or bool(getattr(mm_cfg, "language_model_only", False)) or (
            not hasattr(getattr(model_config, "hf_config", None), "vision_config")
        )
        skip_mtp = not is_mtp_draft

        # Build a fresh EXL3Config for MTP draft loads without mutating target's `vllm_config`.
        init_vllm_config = vllm_config
        if is_mtp_draft:
            from dataclasses import replace as _dc_replace

            qcfg = EXL3Config.from_config(index.config.get("quantization_config") or {})
            init_vllm_config = _dc_replace(vllm_config, quant_config=qcfg)
            init_vllm_config.quant_config = qcfg

        qcfg.exl3_index = index
        qcfg.exl3_device = target_device
        qcfg.exl3_consumed_unquant_keys = set()
        from ..cpu_offload import maybe_evict_file_cache, plan_generic_exl3_cpu_offload

        if is_mtp_draft:
            offload_plan, offload_scope = None, "none"
        else:
            offload_plan, offload_scope = plan_generic_exl3_cpu_offload(index, vllm_config)
        qcfg.exl3_offload_moe_layers = (
            set(offload_plan.offloaded_layer_ids)
            if (offload_plan is not None and offload_plan.active and offload_scope == "moe")
            else set()
        )
        qcfg.exl3_offload_dense_layers = (
            set(offload_plan.offloaded_layer_ids)
            if (offload_plan is not None and offload_plan.active and offload_scope == "dense")
            else set()
        )

        # Avoid opening pure-vision (or non-MTP when loading draft) safetensors shards.
        needed_shards: set[str] = set()
        for spec in index.layers.values():
            if skip_vision and _is_vision_tensor_name(spec.prefix):
                continue
            if is_mtp_draft and not (spec.prefix.startswith("mtp.") or spec.prefix == "lm_head"):
                continue
            needed_shards.add(spec.trellis_file)
            needed_shards.add(spec.su_file)
            needed_shards.add(spec.sv_file)
            if spec.bias_file:
                needed_shards.add(spec.bias_file)
        if is_mtp_draft:
            for k, fn in index.non_exl3_keys.items():
                if k.startswith("mtp.") or k.endswith("embed_tokens.weight") or k.startswith("lm_head."):
                    needed_shards.add(fn)
        shards_to_open = [f for f in index.safetensors_files if (not needed_shards or f in needed_shards)]

        with ExitStack() as stack:
            handles = {
                fname: stack.enter_context(
                    safe_open(str(model_dir / fname), framework="pt", device="cpu")
                )
                for fname in shards_to_open
            }
            qcfg.exl3_handles = handles
            try:
                with set_default_torch_dtype(model_config.dtype):
                    with target_device:
                        model = initialize_model(
                            vllm_config=init_vllm_config,
                            model_config=model_config,
                            prefix=prefix,
                        )
            finally:
                qcfg.exl3_handles = None

        # Load remaining unquantized tensors (embed_tokens, norms, routers, unquantized heads)
        model.load_weights(
            _iter_non_exl3_weights(
                index,
                skip_vision=skip_vision,
                skip_mtp=skip_mtp,
                skip_ngram=ngram_spec is not None,
                only_mtp=is_mtp_draft,
                skip_keys=qcfg.exl3_consumed_unquant_keys,
            )
        )
        if offload_plan is not None and offload_plan.active:
            maybe_evict_file_cache([model_dir / f for f in shards_to_open])
        process_weights_after_loading(model, model_config, target_device)
        if offload_plan is not None and offload_plan.active and offload_scope == "moe":
            from ..cpu_offload import attach_generic_exl3_adaptive_caches

            attach_generic_exl3_adaptive_caches(model, target_device, offload_plan)
        return model.eval()
