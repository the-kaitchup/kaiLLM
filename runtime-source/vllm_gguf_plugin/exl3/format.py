# SPDX-License-Identifier: Apache-2.0
"""Metadata-only EXL3 safetensors scanner, format detector, and bit-exact CPU reference.

EXL3 (ExLlamaV3 / QTIP trellis) format:
  - Stored in Hugging Face `safetensors` shards alongside `config.json`.
  - Quantized linear layers carry:
      `<prefix>.trellis`: int16 [K_pad // 16, N_pad // 16, 16 * bpw] (K_pad, N_pad multiples of 128)
      `<prefix>.suh` (fp16 [K_pad]) or legacy `<prefix>.su` (int16 bitfield [K_pad // 16])
      `<prefix>.svh` (fp16 [N_pad]) or legacy `<prefix>.sv` (int16 bitfield [N_pad // 16])
      Optional `<prefix>.mcg` (codebook 1) or `<prefix>.mul1` (codebook 2); neither => 3inst (codebook 0)
      Optional `<prefix>.bias`
  - Linear math: `y = (((x * suh) @ H_128) @ W_hat) @ H_128 * svh + bias`
    where `H_128 = Sylvester(128) / sqrt(128)` is applied per 128-element block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch

CODEBOOK_3INST = 0
CODEBOOK_MCG = 1
CODEBOOK_MUL1 = 2
CODEBOOK_NAMES = {
    CODEBOOK_3INST: "3inst",
    CODEBOOK_MCG: "mcg",
    CODEBOOK_MUL1: "mul1",
}

_EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1")


@dataclass(frozen=True)
class EXL3LayerSpec:
    """Metadata for one EXL3-quantized linear projection discovered from safetensors headers."""

    prefix: str
    tk: int
    tn: int
    k_half2: int          # round(2 * bpw), e.g. 8 for 4.0 bpw, 7 for 3.5 bpw
    codebook: int         # 0=3inst, 1=mcg, 2=mul1
    trellis_file: str
    su_key: str           # `<prefix>.suh` or `<prefix>.su`
    su_file: str
    su_is_packed: bool
    sv_key: str           # `<prefix>.svh` or `<prefix>.sv`
    sv_file: str
    sv_is_packed: bool
    bias_key: str | None = None
    bias_file: str | None = None

    @property
    def in_padded(self) -> int:
        return self.tk * 16

    @property
    def out_padded(self) -> int:
        return self.tn * 16

    @property
    def bpw(self) -> float:
        return self.k_half2 / 2.0


@dataclass
class EXL3ModelIndex:
    """Complete header-only tensor inventory of an EXL3 safetensors directory."""

    model_dir: Path
    config: dict[str, Any]
    layers: dict[str, EXL3LayerSpec] = field(default_factory=dict)
    non_exl3_keys: dict[str, str] = field(default_factory=dict)  # tensor_name -> filename
    safetensors_files: list[str] = field(default_factory=list)


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr_bytes = fh.read(hdr_len)
    data = json.loads(hdr_bytes.decode("utf-8"))
    data.pop("__metadata__", None)
    return data


def _is_exl3_ngram_sidecar(path: Path) -> bool:
    name = path.name.lower()
    if name == "ngram_embedding.safetensors":
        return True
    if "ngram" in name:
        try:
            with open(path, "rb") as fh:
                raw_len = fh.read(8)
                if len(raw_len) == 8:
                    hdr_len = struct.unpack("<Q", raw_len)[0]
                    if 2 <= hdr_len <= 64 * 1024 * 1024:
                        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
                        meta = hdr.get("__metadata__") or {}
                        if meta.get("format") == "exl3_ngram_trellis":
                            return True
        except (OSError, ValueError, struct.error):
            pass
    return False


def _list_safetensors_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            files = sorted({
                model_dir / fname
                for fname in wmap.values()
                if (model_dir / fname).is_file() and not _is_exl3_ngram_sidecar(model_dir / fname)
            })
            if files:
                return files
        except (OSError, ValueError):
            pass
    return sorted(
        p for p in model_dir.glob("*.safetensors")
        if p.is_file() and not p.name.startswith("cal_trace") and not _is_exl3_ngram_sidecar(p)
    )


def scan_exl3_safetensors(model_dir: str | Path) -> EXL3ModelIndex:
    """Scan safetensors JSON headers only (no tensor bytes read) to index EXL3 layers."""
    root = Path(model_dir)
    cfg_path = root / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    sf_files = _list_safetensors_files(root)

    # Map tensor_name -> (filename, shape, dtype)
    all_tensors: dict[str, tuple[str, list[int], str]] = {}
    for sf in sf_files:
        hdr = _read_safetensors_header(sf)
        for name, meta in hdr.items():
            if isinstance(meta, dict) and "shape" in meta:
                all_tensors[name] = (sf.name, list(meta["shape"]), str(meta.get("dtype", "")))

    trellis_prefixes = sorted(
        name[:-len(".trellis")] for name in all_tensors if name.endswith(".trellis")
    )
    layers: dict[str, EXL3LayerSpec] = {}
    consumed: set[str] = set()

    for prefix in trellis_prefixes:
        t_key = f"{prefix}.trellis"
        t_file, t_shape, _ = all_tensors[t_key]
        if len(t_shape) != 3:
            continue
        tk, tn, tile_u16 = int(t_shape[0]), int(t_shape[1]), int(t_shape[2])
        if tile_u16 <= 0 or tile_u16 % 8 != 0:
            continue
        k_half2 = tile_u16 // 8  # 16*K u16 -> 8*(2*K) -> k_half2 = tile_u16 // 8

        if f"{prefix}.suh" in all_tensors:
            su_key, su_packed = f"{prefix}.suh", False
        elif f"{prefix}.su" in all_tensors:
            su_key, su_packed = f"{prefix}.su", True
        else:
            continue

        if f"{prefix}.svh" in all_tensors:
            sv_key, sv_packed = f"{prefix}.svh", False
        elif f"{prefix}.sv" in all_tensors:
            sv_key, sv_packed = f"{prefix}.sv", True
        else:
            continue

        if f"{prefix}.mul1" in all_tensors:
            cb = CODEBOOK_MUL1
            consumed.add(f"{prefix}.mul1")
        elif f"{prefix}.mcg" in all_tensors:
            cb = CODEBOOK_MCG
            consumed.add(f"{prefix}.mcg")
        else:
            cb = CODEBOOK_3INST

        bias_key = f"{prefix}.bias" if f"{prefix}.bias" in all_tensors else None
        bias_file = all_tensors[bias_key][0] if bias_key else None

        layers[prefix] = EXL3LayerSpec(
            prefix=prefix,
            tk=tk,
            tn=tn,
            k_half2=k_half2,
            codebook=cb,
            trellis_file=t_file,
            su_key=su_key,
            su_file=all_tensors[su_key][0],
            su_is_packed=su_packed,
            sv_key=sv_key,
            sv_file=all_tensors[sv_key][0],
            sv_is_packed=sv_packed,
            bias_key=bias_key,
            bias_file=bias_file,
        )
        consumed.update((t_key, su_key, sv_key))
        if bias_key:
            consumed.add(bias_key)

    non_exl3 = {name: info[0] for name, info in all_tensors.items() if name not in consumed}
    return EXL3ModelIndex(
        model_dir=root,
        config=cfg,
        layers=layers,
        non_exl3_keys=non_exl3,
        safetensors_files=[f.name for f in sf_files],
    )


def is_exl3_dir(path: str | Path) -> bool:
    """Fast check whether a local directory is an EXL3 safetensors checkpoint."""
    root = Path(path)
    if not root.is_dir():
        return False
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    qcfg = cfg.get("quantization_config") or {}
    if str(qcfg.get("quant_method") or "").lower() == "exl3":
        return True
    if "exl3_dense" in qcfg:
        return True
    # Fallback: check safetensors index / first shard header for `.trellis` keys
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            if any(k.endswith(".trellis") for k in wmap):
                return True
        except (OSError, ValueError):
            pass
    for sf in _list_safetensors_files(root)[:1]:
        try:
            hdr = _read_safetensors_header(sf)
            if any(k.endswith(".trellis") for k in hdr):
                return True
        except (OSError, ValueError):
            pass
    return False


_MODEL_TYPE_TO_SERVE_ARCH = {
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3moe",
    "qwen2": "qwen2",
    "qwen2_moe": "qwen2moe",
    "llama": "llama",
    "mistral": "mistral",
    "mistral3": "mistral3",
    "phi3": "phi3",
    "glm4": "glm4",
    "glm4_moe": "glm4moe",
    "gemma2": "gemma2",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "deepseek_v41": "deepseek41",
    "qwen3_5": "qwen35",
    "qwen3_5_text": "qwen35",
    "qwen4_exp": "qwen4exp",
    "qwen4_exp_text": "qwen4exp",
    "qwen4_moe": "qwen4exp",
    "qwen4_moe_text": "qwen4exp",
    "muse_glimmer": "muse-glimmer",
    "muse_glimmer_text": "muse-glimmer",
    "granite": "granite",
    "cohere2": "cohere2",
    "cohere": "command-r",
    "internlm2": "internlm2",
}


def inspect_exl3_dir(path: str | Path) -> dict[str, Any] | None:
    """Return a `serving_defaults`-compatible family dictionary for a local EXL3 directory."""
    root = Path(path)
    if not is_exl3_dir(root):
        return None
    try:
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    text_cfg = cfg.get("text_config") or cfg
    model_type = str(text_cfg.get("model_type") or cfg.get("model_type") or "").lower()
    arch = _MODEL_TYPE_TO_SERVE_ARCH.get(model_type, model_type or "exl3")
    qcfg = cfg.get("quantization_config") or {}
    has_tokenizer = any(
        (root / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "tiktoken.model")
    )
    is_vl = "vision_config" in cfg and "text_config" in cfg
    # Muse-Glimmer EXL3-KFC ships EXL3 vision weights that vLLM's unquantized MuseGlimmerVisionEncoder
    # does not consume; prepare_exl3_compat_dir flattens it to text-only `muse_glimmer_text`.
    has_exl3_vision_only_lm = (
        arch == "muse-glimmer"
        and is_vl
        and ((root / "model-vision-exl3.safetensors").is_file() or _has_exl3_vision_keys(root))
    )
    has_exl3_ngram = (root / "ngram_embedding.safetensors").is_file()
    mtp_layers = 0
    if arch == "qwen4exp" and _has_exl3_mtp_weights(root, text_cfg):
        mtp_layers = int(text_cfg.get("mtp_num_hidden_layers") or text_cfg.get("num_nextn_predict_layers") or 1)
    recurrent_archs = {"lfm2", "lfm3", "qwen35", "qwen35moe", "qwen4exp", "nemotron"}
    return {
        "architecture": arch,
        "format": "exl3",
        "exl3": True,
        "humming": False,
        "mtp_layers": mtp_layers,
        "speculation": "mtp" if mtp_layers > 0 else "none",
        "tokenizer": None if has_tokenizer else None,
        "environment": {},
        "itq": False,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "enable_prefix_caching": arch not in recurrent_archs,
        "language_model_only": is_vl and not has_exl3_vision_only_lm,
        "has_exl3_ngram": has_exl3_ngram,
        "exl3_bits": qcfg.get("bits") or qcfg.get("avg_bits") or qcfg.get("bpw"),
        "exl3_codebook": qcfg.get("codebook"),
    }


def _has_exl3_mtp_weights(root: Path, text_cfg: dict[str, Any]) -> bool:
    if int(text_cfg.get("mtp_num_hidden_layers") or text_cfg.get("num_nextn_predict_layers") or 0) <= 0:
        return False
    idx_path = root / "model.safetensors.index.json"
    if not idx_path.is_file():
        return False
    try:
        wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        return any(k.startswith("mtp.layers.0.") for k in wmap)
    except (OSError, ValueError):
        return False


def _has_exl3_vision_keys(root: Path) -> bool:
    idx_path = root / "model.safetensors.index.json"
    if not idx_path.is_file():
        return False
    try:
        wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        return any(
            k.endswith(".trellis") and ("vision_tower" in k or "vision_encoder" in k or "visual." in k)
            for k in wmap
        )
    except (OSError, ValueError):
        return False


def _normalize_exl3_compat_config(
    cfg: dict[str, Any],
    root: Path,
    *,
    language_model_only: bool = True,
) -> dict[str, Any] | None:
    """Return a vLLM-compatible normalized config dict if needed, else None.

    Handles two EXL3-KFC (`spiritbuun`) compatibility bridges without mutating HF cache:
      1. `qwen4_moe` / `Qwen4MoeForConditionalGeneration` -> `qwen4_exp` / `Qwen4ExpForConditionalGeneration`
         (transformers/vLLM registers the Qwen4 MoE+QSA+PLE architecture under `qwen4_exp`).
      2. `muse_glimmer` with EXL3-quantized vision tower when serving language-model-only ->
         flatten `text_config` to `model_type: "muse_glimmer_text"` (`MuseGlimmerForCausalLM`),
         because vLLM's `MuseGlimmerVisionEncoder` uses unquantized `nn.Linear` layers and
         auto-instantiates vision whenever `MuseGlimmerConfig` (instead of `MuseGlimmerTextConfig`) is used.
    """
    model_type = str(cfg.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]

    # Bridge 1: qwen4_moe -> qwen4_exp (only when qwen4_moe isn't already registered in transformers)
    is_qwen4_moe = (
        model_type in ("qwen4_moe", "qwen4_moe_text")
        or any(a in ("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM") for a in archs)
    )
    if is_qwen4_moe:
        # Always normalize `qwen4_moe` -> `qwen4_exp` when vLLM exposes `Qwen4ExpForConditionalGeneration`
        # (ensures compatibility with both compatible-vllm and kaiLLM's zero-VRAM ng8 PLE + EXL3 lm_head hooks).
        needs_qwen4_bridge = True
        try:
            from vllm.model_executor.models.registry import ModelRegistry

            supported = set(ModelRegistry.get_supported_archs())
            if "Qwen4ExpForConditionalGeneration" not in supported and all(a in supported for a in archs if a):
                needs_qwen4_bridge = False
        except Exception:
            pass
        if needs_qwen4_bridge:
            out = json.loads(json.dumps(cfg))
            if str(out.get("model_type") or "").lower() == "qwen4_moe":
                out["model_type"] = "qwen4_exp"
            elif str(out.get("model_type") or "").lower() == "qwen4_moe_text":
                out["model_type"] = "qwen4_exp_text"
            if isinstance(out.get("text_config"), dict):
                if str(out["text_config"].get("model_type") or "").lower() == "qwen4_moe_text":
                    out["text_config"]["model_type"] = "qwen4_exp_text"
            if isinstance(out.get("vision_config"), dict):
                if str(out["vision_config"].get("model_type") or "").lower() == "qwen4_moe_vision":
                    out["vision_config"]["model_type"] = "qwen4_exp_vision"
            new_archs = []
            for a in (out.get("architectures") or []):
                if a == "Qwen4MoeForConditionalGeneration":
                    new_archs.append("Qwen4ExpForConditionalGeneration")
                elif a == "Qwen4MoeForCausalLM":
                    new_archs.append("Qwen4ExpForCausalLM")
                else:
                    new_archs.append(a)
            if new_archs:
                out["architectures"] = new_archs
            return out

    # Bridge 2: muse_glimmer VLM with EXL3 vision -> text-only muse_glimmer_text
    if (
        language_model_only
        and model_type == "muse_glimmer"
        and isinstance(cfg.get("text_config"), dict)
        and isinstance(cfg.get("vision_config"), dict)
        and ((root / "model-vision-exl3.safetensors").is_file() or _has_exl3_vision_keys(root))
    ):
        out = json.loads(json.dumps(cfg["text_config"]))
        out["model_type"] = "muse_glimmer_text"
        out["architectures"] = ["MuseGlimmerForCausalLM"]
        for top_key in (
            "quantization_config",
            "tie_word_embeddings",
            "eos_token_id",
            "bos_token_id",
            "pad_token_id",
            "torch_dtype",
            "dtype",
            "transformers_version",
        ):
            if top_key in cfg and top_key not in out:
                out[top_key] = json.loads(json.dumps(cfg[top_key]))
        return out

    # Bridge 3: inkling2_loop HF VLM/nested text_config -> Inkling2LoopConfig (Inkling2LoopForCausalLM)
    if (
        language_model_only
        and model_type in ("inkling2_loop", "inkling2_loop_text")
        and (
            isinstance(cfg.get("text_config"), dict)
            or any(a == "Inkling2LoopForConditionalGeneration" for a in archs)
        )
    ):
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        n_layers = int(tc["num_hidden_layers"])
        local_ids = set(tc.get("local_layer_ids") or [])
        if local_ids:
            swa_pat = [i in local_ids for i in range(n_layers)]
        elif isinstance(tc.get("layer_types"), list) and len(tc["layer_types"]) == n_layers:
            swa_pat = [str(t) == "hybrid_sliding" for t in tc["layer_types"]]
        else:
            swa_pat = [i % 6 != 5 for i in range(n_layers)]
        loop = tc.get("loop_config") or {}
        out = {
            "architectures": ["Inkling2LoopForCausalLM"],
            "model_type": "inkling2_loop",
            "vocab_size": int(tc.get("vocab_size", 201024)),
            "vocab_size_unpadded": int(tc.get("unpadded_vocab_size", 200058)),
            "hidden_size": int(tc.get("hidden_size", 2304)),
            "num_hidden_layers": n_layers,
            "num_attention_heads": int(tc.get("num_attention_heads", 24)),
            "num_key_value_heads": int(tc.get("num_key_value_heads", 8)),
            "head_dim": int(tc.get("head_dim", 128)),
            "num_experts": int(tc.get("n_routed_experts", tc.get("num_experts", 128))),
            "num_experts_per_tok": int(tc.get("num_experts_per_tok", 8)),
            "moe_intermediate_size": int(tc.get("moe_intermediate_size", tc.get("intermediate_size", 1152))),
            "intermediate_size": int(tc.get("intermediate_size", 1152)),
            "sliding_window": int(tc.get("sliding_window_size", tc.get("sliding_window", 1024))),
            "sliding_window_pattern": swa_pat,
            "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
            "max_position_embeddings": int(tc.get("model_max_length", tc.get("max_position_embeddings", 1048576))),
            "relative_length": int(tc.get("d_rel", 16)),
            "relative_extent": int(tc.get("rel_extent", 1024)),
            "relative_clip": float(tc.get("rel_l2_clip_threshold", 8.0)),
            "qk_clip": float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            "log_scale_floor": int(tc.get("log_scaling_n_floor", 8192)),
            "log_scale_alpha": float(tc.get("log_scaling_alpha", 0.1)),
            "conv_L_cache": int(tc.get("sconv_kernel_size", 4)),
            "attn_res_block_size": int(tc.get("n_layers_per_attn_res_block", 6)),
            "situ_beta": float(tc.get("mlp_gate_softcap", 4.0)),
            "situ_linear_beta": float(tc.get("mlp_up_softcap", 25.0)),
            "expert_weights_scale": float(tc.get("route_scale", 8.0)),
            "final_logit_softcapping": float(tc.get("final_logit_softcapping", 30.0)),
            "loop_start": int(loop.get("core_start", tc.get("loop_start", 6))),
            "loop_end": int(loop.get("core_end", tc.get("loop_end", 18))),
            "loop_count": int(loop.get("num_passes", tc.get("loop_count", 3))),
            "loop_gate_rank": int(loop.get("gate_rank", tc.get("loop_gate_rank", 64))),
            "tie_word_embeddings": False,
            "eos_token_id": cfg.get("eos_token_id", 200006),
            "torch_dtype": "bfloat16",
            "dtype": "bfloat16",
        }
        qcfg_file = root / "quantization_config.json"
        if qcfg_file.is_file():
            try:
                qc_disk = json.loads(qcfg_file.read_text(encoding="utf-8"))
                if isinstance(qc_disk, dict) and qc_disk.get("quant_method") == "exl3":
                    out["quantization_config"] = {"quant_method": "exl3"}
            except (OSError, ValueError):
                pass
        elif isinstance(cfg.get("quantization_config"), dict) and cfg["quantization_config"].get("quant_method") == "exl3":
            out["quantization_config"] = {"quant_method": "exl3"}
        else:
            out["quantization_config"] = {"quant_method": "exl3"}
        if isinstance(cfg.get("quantization"), dict):
            out["quantization"] = json.loads(json.dumps(cfg["quantization"]))
        return out

    return None


def prepare_exl3_compat_dir(
    model_dir: str | Path,
    *,
    language_model_only: bool = True,
    dry_run: bool = False,
) -> Path:
    """Materialize a lightweight symlink overlay directory with normalized `config.json` when needed.

    Leaves the source checkpoint directory (e.g. HF cache) 100% untouched. Returns `model_dir`
    unchanged if no config bridge is required (or when `dry_run=True`).
    """
    import hashlib
    import os

    root = Path(model_dir).expanduser()
    if not root.is_dir():
        return root
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return root
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return root
    normalized = _normalize_exl3_compat_config(cfg, root, language_model_only=language_model_only)
    if normalized is None or dry_run:
        return root

    resolved = root.resolve()
    payload = json.dumps(normalized, sort_keys=True, indent=2)
    digest = hashlib.sha256(f"{resolved}\n{payload}".encode("utf-8")).hexdigest()[:16]
    cache_base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kaillm" / "exl3_compat"
    overlay = cache_base / f"{resolved.name}-{digest}"
    overlay.mkdir(parents=True, exist_ok=True)

    # Write normalized config.json atomically if changed
    dst_cfg = overlay / "config.json"
    if not dst_cfg.is_file() or dst_cfg.read_text(encoding="utf-8") != payload:
        tmp = overlay / ".config.json.tmp"
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(dst_cfg)

    # Symlink every sibling entry except config.json (skipping stale symlinks if source moved)
    for entry in resolved.iterdir():
        if entry.name == "config.json":
            continue
        link = overlay / entry.name
        if link.is_symlink():
            try:
                if link.resolve() == entry.resolve():
                    continue
            except OSError:
                pass
            link.unlink()
        elif link.exists():
            continue
        try:
            link.symlink_to(entry)
        except OSError:
            # Windows fallback without symlink privilege: copy small metadata files only
            import shutil

            if entry.is_file() and entry.stat().st_size <= 64 * 1024 * 1024:
                shutil.copy2(entry, link)
    return overlay


def unpack_bitfield_signs(bitfield: torch.Tensor) -> torch.Tensor:
    """Unpack legacy EXL3 int16 sign bitfield (`su` / `sv`) into FP16 {-1.0, +1.0} vector."""
    device = bitfield.device
    u16 = bitfield.contiguous().view(torch.uint16).to(torch.int32)
    masks = (1 << torch.arange(16, device=device, dtype=torch.int32))
    bits = ((u16.unsqueeze(-1) & masks) != 0).reshape(-1)
    return (1.0 - bits.to(torch.float16) * 2.0).contiguous()


# ---------------------------------------------------------------------------
# Bit-exact CPU reference for unit tests and non-CUDA validation
# ---------------------------------------------------------------------------

def _tile_perm() -> np.ndarray:
    perm = np.zeros(256, dtype=np.int64)
    for t in range(32):
        for j in range(8):
            r = (t % 4) * 2 + (j & 1) + (8 if j & 2 else 0)
            c = (t // 4) + (8 if j & 4 else 0)
            perm[t * 8 + j] = r * 16 + c
    return perm


_TILE_PERM = _tile_perm()


def _decode_codebook_np(idx: np.ndarray, codebook: int) -> np.ndarray:
    x = (np.asarray(idx, dtype=np.int64) & 0xFFFF).astype(np.uint64)
    mask32 = np.uint64(0xFFFFFFFF)
    if codebook in (CODEBOOK_3INST, CODEBOOK_MCG):
        if codebook == CODEBOOK_3INST:
            x = (x * np.uint64(89226354) + np.uint64(64248484)) & mask32
        else:
            x = (x * np.uint64(0xCBAC1FED)) & mask32
        x = (x & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
        lo = (x & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
        hi = (x >> np.uint64(16)).astype(np.uint16).view(np.float16).astype(np.float64)
        return (lo + hi).astype(np.float16)
    if codebook == CODEBOOK_MUL1:
        x = (x * np.uint64(0x83DCD12D)) & mask32
        bsum = sum((x >> np.uint64(s)) & np.uint64(0xFF) for s in (0, 8, 16, 24)).astype(np.int64)
        h = (1024 + bsum).astype(np.float64)
        k_inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
        k_bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
        return (h * k_inv + k_bias).astype(np.float16)
    raise ValueError(f"Unknown EXL3 codebook id: {codebook}")


def _sylvester_128() -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / (128.0 ** 0.5)


_H128_F64: torch.Tensor | None = None


def _get_h128() -> torch.Tensor:
    global _H128_F64
    if _H128_F64 is None:
        _H128_F64 = _sylvester_128()
    return _H128_F64


def exl3_reconstruct_cpu(trellis: torch.Tensor, k_half2: int, codebook: int) -> torch.Tensor:
    """Bit-exact CPU reconstruct of rotated weight W_hat [K_pad, N_pad] (float16)."""
    t = trellis.detach().cpu().numpy()
    tk, tn, w_u16 = t.shape
    assert w_u16 == k_half2 * 8, f"Expected tile width {k_half2 * 8}, got {w_u16}"
    flat = np.ascontiguousarray(t.reshape(tk * tn, w_u16)).view(np.uint16).astype(np.uint32)
    u32 = flat[:, 0::2] | (flat[:, 1::2] << 16)
    be = u32.astype(">u4").view(np.uint8).reshape(tk * tn, w_u16 * 2)
    bits = np.unpackbits(be, axis=1)

    ka = k_half2 >> 1
    p1 = np.arange(1, 257, dtype=np.int64)
    s_ends = (p1 * ka + (p1 >> 1)) if (k_half2 & 1) else (p1 * ka)
    ring_bits = int(s_ends[-1])
    pos = (s_ends[:, None] - 16 + np.arange(16, dtype=np.int64)[None, :]) % ring_bits
    weights = (1 << np.arange(15, -1, -1, dtype=np.int64)).astype(np.uint32)
    windows = (bits[:, pos].astype(np.uint32) * weights).sum(axis=-1).astype(np.uint16)

    vals = _decode_codebook_np(windows, codebook)
    tiles = np.empty_like(vals)
    tiles[:, _TILE_PERM] = vals
    mat = tiles.reshape(tk, tn, 16, 16).transpose(0, 2, 1, 3).reshape(tk * 16, tn * 16)
    return torch.from_numpy(mat.copy())


def exl3_dequant_cpu(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    k_half2: int,
    codebook: int,
) -> torch.Tensor:
    """Exact CPU float64 dequantized weight `W = diag(suh) H W_hat H diag(svh)` [K_pad, N_pad]."""
    w = exl3_reconstruct_cpu(trellis, k_half2, codebook).to(torch.float64)
    k_pad, n_pad = w.shape
    h = _get_h128()
    w = torch.einsum("ij,bjn->bin", h, w.view(k_pad // 128, 128, n_pad)).reshape(k_pad, n_pad)
    w = torch.einsum("kbi,ij->kbj", w.view(k_pad, n_pad // 128, 128), h).reshape(k_pad, n_pad)
    return w * suh.detach().cpu().to(torch.float64)[:, None] * svh.detach().cpu().to(torch.float64)[None, :]


def exl3_linear_cpu(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    k_half2: int,
    codebook: int,
    *,
    out_features: int | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference CPU EXL3 linear `x @ W + bias` with input padding and output trimming."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    in_dim = orig_shape[-1]
    k_pad = trellis.shape[0] * 16
    n_pad = trellis.shape[1] * 16
    out_dim = n_pad if out_features is None else int(out_features)
    x2 = x.reshape(-1, in_dim).detach().cpu().to(torch.float64)
    if in_dim < k_pad:
        x2 = torch.nn.functional.pad(x2, (0, k_pad - in_dim))
    w = exl3_dequant_cpu(trellis, suh, svh, k_half2, codebook)
    y = (x2 @ w)[:, :out_dim]
    if bias is not None:
        y = y + bias.detach().cpu().to(torch.float64)[:out_dim]
    return y.to(orig_dtype).to(x.device).reshape(*orig_shape[:-1], out_dim)
