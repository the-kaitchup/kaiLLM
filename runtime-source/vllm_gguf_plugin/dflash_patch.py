# SPDX-License-Identifier: Apache-2.0
"""Runtime patch for loading non-GGUF DFlash / DFlash-2 drafters alongside GGUF targets.

Keeps `vllm-overrides` untouched by applying a minimal, idempotent patch to
`vllm.v1.worker.gpu.spec_decode.dflash.utils.load_dflash_model` at plugin
registration time:
1. When the target model is loaded from GGUF (`load_format="gguf"` or
   `quantization="gguf"`) and the DFlash drafter is not a `.gguf` file (e.g.
   BF16 safetensors such as `meta-models/Muse-Glimmer-1.5-30B-assistant`),
   switches the draft loader to `load_format="auto"` with `quant_config=None`.
2. Handles models such as `MuseGlimmerForCausalLM` whose `get_language_model()`
   already returns the inner module directly (without a nested `.model`).
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)
_INSTALLED = False


def _load_dflash_model_gguf_aware(target_model, vllm_config):
    from vllm.compilation.backends import set_model_tag
    from vllm.config import replace
    from vllm.model_executor.model_loader import get_model
    from vllm.model_executor.model_loader.utils import get_draft_load_config
    from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        _should_share,
        get_target_lm_head,
        maybe_share_target_embed,
    )
    from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config

    draft_load_config = get_pp_safe_draft_load_config(
        get_draft_load_config(vllm_config)
    )
    draft_quant_config = vllm_config.quant_config
    draft_model_ref = str(draft_model_config.model)
    target_is_gguf = (
        getattr(draft_load_config, "load_format", None) == "gguf"
        or getattr(draft_quant_config, "get_name", lambda: None)() == "gguf"
        or getattr(draft_model_config, "quantization", None) == "gguf"
    )
    if target_is_gguf and not draft_model_ref.lower().endswith(".gguf"):
        draft_load_config = replace(draft_load_config, load_format="auto")
        draft_quant_config = None
        if getattr(draft_model_config, "quantization", None) == "gguf":
            draft_model_config = replace(draft_model_config, quantization=None)

    draft_vllm_config = replace(
        vllm_config,
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=speculative_config.attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
        load_config=draft_load_config,
        quant_config=draft_quant_config,
    )
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head

    return dflash_model


def install() -> bool:
    """Install the GGUF-aware DFlash drafter loader patch (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        import vllm.v1.worker.gpu.spec_decode.dflash.utils as dflash_utils
    except ImportError:
        return False

    if getattr(dflash_utils, "_kaillm_gguf_dflash_patched", False):
        _INSTALLED = True
        return True

    dflash_utils._kaillm_orig_load_dflash_model = dflash_utils.load_dflash_model
    dflash_utils.load_dflash_model = _load_dflash_model_gguf_aware
    dflash_utils._kaillm_gguf_dflash_patched = True

    spec_mod = sys.modules.get("vllm.v1.worker.gpu.spec_decode.dflash.speculator")
    if spec_mod is not None and hasattr(spec_mod, "load_dflash_model"):
        spec_mod.load_dflash_model = _load_dflash_model_gguf_aware

    _INSTALLED = True
    logger.debug("Installed kaiLLM GGUF-aware DFlash drafter loader patch.")
    return True
