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


def _decode_exl3_trellis_embedding(
    trellis: torch.Tensor,
    signs: torch.Tensor,
    hidden_size: int | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact ExLlamaV3 ngram_codec decoder for `<prefix>.trellis + <prefix>.signs` embeddings."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    vocab_size, row_words = int(trellis.shape[0]), int(trellis.shape[1])
    groups = int(signs.shape[0])
    group_dim = int(signs.shape[1])
    assert group_dim == 256, f"Unexpected EXL3 embedding group_dim={group_dim}"
    words_per_group = row_words // groups
    K = (words_per_group - 1) // 16
    assert row_words == groups * (1 + 16 * K), f"Bad EXL3 embed row_words={row_words} groups={groups} K={K}"
    eff_hidden = int(hidden_size) if (hidden_size and int(hidden_size) <= groups * group_dim) else (groups * group_dim)

    # Bit-exact mul1 codebook (ExLlamaV3 ngram_codec.mul1_codebook)
    s = torch.arange(65536, dtype=torch.int64, device=dev)
    prod = (s * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    h = (1024 + bsum).float()
    k_inv = torch.tensor([0x1EEE], dtype=torch.uint16).view(torch.float16).float().item()
    k_bias = torch.tensor([0xC931], dtype=torch.uint16).view(torch.float16).float().item()
    codebook = (h * k_inv + k_bias).to(torch.float16).float()

    signs_f = signs.to(device=dev, dtype=torch.float32)
    bit = torch.arange(group_dim, dtype=torch.int64, device=dev) * K
    w_idx0 = bit >> 4
    w_idx1 = (w_idx0 + 1) % (words_per_group - 1)
    shift = bit & 15
    sym_mask = (1 << K) - 1
    n_rolls = (15 + K) // K
    inv_sqrt_d = group_dim ** -0.5

    out_full = torch.empty((vocab_size, eff_hidden), dtype=out_dtype, device="cpu")
    chunk = 4096
    for i in range(0, vocab_size, chunk):
        j = min(vocab_size, i + chunk)
        u = j - i
        rings = trellis[i:j].to(dev).reshape(u * groups, words_per_group)
        scales = rings[:, 0].contiguous().view(torch.float16).float()
        stream = rings[:, 1:].contiguous().view(torch.uint16).to(torch.int64)
        window = stream[:, w_idx0] | (stream[:, w_idx1] << 16)
        symbols = (window >> shift) & sym_mask
        states = torch.zeros_like(symbols)
        for r in range(n_rolls):
            states |= torch.roll(symbols, r, dims=1) << (r * K)
        states &= 0xFFFF
        x = codebook[states] * scales.unsqueeze(1)
        # Orthonormal Walsh-Hadamard transform over 256
        step = 1
        while step < group_dim:
            xv = x.view(-1, group_dim // (2 * step), 2, step)
            x = torch.stack((xv[:, :, 0] + xv[:, :, 1], xv[:, :, 0] - xv[:, :, 1]), dim=2).reshape(-1, group_dim)
            step *= 2
        x = (x * inv_sqrt_d).view(u, groups, group_dim) * signs_f.unsqueeze(0)
        out_full[i:j] = x.reshape(u, groups * group_dim)[:, :eff_hidden].to(out_dtype).cpu()
    return out_full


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
    # Detect EXL3 trellis-quantized embeddings (`<prefix>.trellis` + `<prefix>.signs`)
    trellis_embeds: dict[str, tuple[str, str]] = {}
    for name in list(index.non_exl3_keys.keys()):
        if name.endswith(".trellis"):
            pfx = name[: -len(".trellis")]
            signs_k = f"{pfx}.signs"
            if signs_k in index.non_exl3_keys:
                trellis_embeds[pfx] = (name, signs_k)
    consumed_embed_keys: set[str] = {k for pair in trellis_embeds.values() for k in pair}

    by_file: dict[str, list[str]] = {}
    for name, fname in index.non_exl3_keys.items():
        if name in consumed_embed_keys:
            continue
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

    if trellis_embeds:
        tcfg = index.config.get("text_config") or index.config
        hidden_size = tcfg.get("hidden_size") if isinstance(tcfg, dict) else None
        for pfx, (tk, sk) in sorted(trellis_embeds.items()):
            w_name = f"{pfx}.weight"
            if skip_vision and _is_vision_tensor_name(w_name):
                continue
            is_mtp_key = w_name.startswith("mtp.") or ".mtp." in w_name
            if only_mtp and not (is_mtp_key or w_name.endswith("embed_tokens.weight")):
                continue
            if (not only_mtp) and skip_mtp and is_mtp_key:
                continue
            with safe_open(str(index.model_dir / index.non_exl3_keys[tk]), framework="pt", device="cpu") as fht:
                trellis_t = fht.get_tensor(tk)
            with safe_open(str(index.model_dir / index.non_exl3_keys[sk]), framework="pt", device="cpu") as fhs:
                signs_t = fhs.get_tensor(sk)
            logger.info(
                "EXL3 loader: decoding trellis-quantized embedding %s (trellis=%s, signs=%s)",
                w_name,
                tuple(trellis_t.shape),
                tuple(signs_t.shape),
            )
            yield w_name, _decode_exl3_trellis_embedding(trellis_t, signs_t, hidden_size=hidden_size)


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
        hf_text_chk = getattr(model_config, "hf_text_config", None) or hf_cfg_chk
        archs_chk = [str(a) for a in (getattr(hf_cfg_chk, "architectures", None) or [])]
        is_mtp_draft = any("MTP" in a for a in archs_chk) or str(prefix or "").startswith("mtp")

        # Specialized path for `inkling2_loop` (`Inkling2LoopForCausalLM`): dequantize EXL3
        # projections & routed experts cleanly to BF16 and feed `Inkling2LoopForCausalLM.load_weights`.
        if (not is_mtp_draft) and getattr(hf_text_chk, "model_type", None) == "inkling2_loop":
            from dataclasses import replace as _dc_replace
            from .inkling_loader import iter_inkling_exl3_weights

            init_vllm_config = _dc_replace(vllm_config, quant_config=None)
            init_vllm_config.quant_config = None
            with set_default_torch_dtype(model_config.dtype):
                with target_device:
                    model = initialize_model(
                        vllm_config=init_vllm_config,
                        model_config=model_config,
                        prefix=prefix,
                    )
            model.load_weights(iter_inkling_exl3_weights(index, target_device, hf_text_chk))
            process_weights_after_loading(model, model_config, target_device)
            return model.eval()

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
