# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 (NemoChonk / ``MistralLarge5``) serving family for kaiLLM.

Mistral 5 Nano/Flash checkpoints are native Mistral-format safetensors
(``params.json`` + ``consolidated-*.safetensors`` + ``tekken.json``) with MXFP4
routed experts and an MXFP8 trunk. They run on Mistral's vLLM fork, whose
model code targets SM90/SM100 only. kaiLLM keeps that fork as the engine core
and applies the idempotent runtime patches in :mod:`.runtime_patches` so the
same model runs on consumer/workstation Blackwell (``sm_120``/``sm_121``).

This module is import-light: it is read by the launcher and by tests without
importing vLLM or torch.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

#: Environment switch set by the kaiLLM launcher. When it equals ``mistral5``,
#: ``vllm_gguf_plugin.register`` installs only the Mistral 5 runtime patches and
#: none of the GGUF integrations, which target a different vLLM core.
RUNTIME_FAMILY_ENV = "KAILLM_RUNTIME_FAMILY"
FAMILY = "mistral5"

#: Mistral's fork that ships ``vllm.models.mistral.mistral_large5``.
FORK_REPOSITORY = "https://github.com/mistral/Mistral5-NemoChonk-Preview"
FORK_COMMIT = "16916ca8d"
FORK_PRECOMPILED_WHEEL_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"

#: Publisher serving flags (model card, December 17, 2026).
PUBLISHER_FLAGS = (
    "--tokenizer-mode", "mistral",
    "--config-format", "mistral",
    "--load-format", "mistral",
    "--reasoning-parser", "mistral",
    "--tool-call-parser", "mistral",
    "--enable-auto-tool-choice",
)
#: Publisher sampling (model card): reasoning_effort must be set per request.
RECOMMENDED_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
REASONING_EFFORTS = ("low", "high", "max")
DEFAULT_MTP_TOKENS = 3


#: Mistral 5 GGUF serving (:mod:`.serve`): ``1`` serves the GGUF a serve dir records
#: (``serve.make_serve_dir(..., gguf=...)``), a path serves that GGUF. When set
#: (and not 0/false/no/off), ``vllm_gguf_plugin.register`` takes the Mistral 5
#: branch and also registers the ``mistral5_gguf`` quantization config and
#: model loader, in every vLLM process.
GGUF_ENV = "KAILLM_MISTRAL5_GGUF"
_OFF = ("", "0", "false", "no", "off")


def runtime_enabled(environ: dict[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(RUNTIME_FAMILY_ENV, "").strip().lower() == FAMILY


def gguf_serving_enabled(environ: dict[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(GGUF_ENV, "").strip().lower() not in _OFF


def read_params(model: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Return ``params.json`` of a local Mistral 5 checkpoint, else ``None``."""
    root = Path(model).expanduser()
    params = root / "params.json"
    if not root.is_dir() or not params.is_file():
        return None
    try:
        data = json.loads(params.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def is_mistral5_params(params: dict[str, Any] | None) -> bool:
    """Mistral 5 hybrid layout: GDP linear attention + DSA sparse MQA + latent MoE."""
    if not params:
        return False
    pattern = params.get("hybrid_layer_pattern")
    return (
        isinstance(pattern, str)
        and "M" in pattern
        and "*" in pattern
        and isinstance(params.get("gdp"), dict)
        and isinstance(params.get("dsa"), dict)
        and isinstance(params.get("moe"), dict)
    )


def is_mistral5_checkpoint(model: str | os.PathLike[str]) -> bool:
    root = Path(model).expanduser()
    if not any(root.glob("consolidated*.safetensors")) or not (root / "tekken.json").is_file():
        return False
    return is_mistral5_params(read_params(root))


def describe(params: dict[str, Any]) -> dict[str, Any]:
    """Serving-relevant geometry derived from ``params.json``."""
    pattern = params["hybrid_layer_pattern"]
    dsa = params.get("dsa") or {}
    gdp = params.get("gdp") or {}
    moe = params.get("moe") or {}
    mtp = params.get("mtp") or {}
    return {
        "architecture": FAMILY,
        "sublayers": len(pattern),
        "gdp_layers": pattern.count("M"),
        "moe_layers": pattern.count("E"),
        "attention_layers": pattern.count("*"),
        "dense_ffn_layers": pattern.count("-"),
        "dim": params.get("dim"),
        "n_heads": params.get("n_heads"),
        "n_kv_heads": params.get("n_kv_heads"),
        "head_dim": params.get("head_dim"),
        "vocab_size": params.get("vocab_size"),
        "max_position_embeddings": params.get("max_position_embeddings"),
        "dsa_topk": dsa.get("topk"),
        "dsa_index_heads": dsa.get("n_heads"),
        "dsa_index_head_dim": dsa.get("head_dim"),
        "fp8_kv_cache": bool(dsa.get("fp8_kv_cache")),
        "fp8_indexer": bool(dsa.get("fp8_indexer")),
        "gdp_heads": gdp.get("n_v_heads"),
        "gdp_qk_head_dim": gdp.get("qk_head_dim"),
        "gdp_v_head_dim": gdp.get("v_head_dim"),
        "gdp_householder": gdp.get("num_householder"),
        "num_experts": moe.get("num_experts"),
        "experts_per_token": moe.get("num_experts_per_tok"),
        "routed_expert_format": moe.get("experts_fake_quant"),
        "mtp_layers": mtp.get("n_layers"),
        "mtp_depth": mtp.get("depth"),
        "vision": isinstance(params.get("vision_encoder"), dict),
    }
