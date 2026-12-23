# SPDX-License-Identifier: Apache-2.0
"""Runtime patch for loading non-GGUF DFlash / DFlash-2 drafters alongside GGUF targets.

Keeps `vllm-overrides` untouched by applying a minimal, idempotent patch to
`vllm.v1.worker.gpu.spec_decode.dflash.utils.load_dflash_model` at plugin
registration time:
1. When the target model is loaded from GGUF (`load_format="gguf"` or
   `quantization="gguf"`) and the DFlash drafter is not a `.gguf` file (e.g.
   BF16 or ModelOpt NVFP4 safetensors such as
   `meta-models/Muse-Glimmer-1.5-30B-assistant` or
   `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`), switches the draft
   loader to `load_format="auto"` with `quant_config=None` so the draft's own
   quantization config (if any) is resolved cleanly.
2. Bridges flat ModelOpt `quantization_config.exclude_modules` to vLLM's
   `ignore` key so official W4A16_NVFP4 drafters load without manual
   `config.json` edits.
3. Caps unscaled (`default` RoPE) draft `max_position_embeddings` to the
   configured `max_model_len` so 1M-position RoPE tables do not waste
   ~512 MiB VRAM on tighter contexts.
4. Defers allocation of `embed_tokens` and `lm_head` on DFlash drafters that
   will share the target's embeddings and LM head (eliminating a ~5 GiB
   load-time VRAM spike on large-vocab models like Muse Glimmer, while still
   lazily materializing them if a checkpoint actually ships its own weights).
5. Handles models such as `MuseGlimmerForCausalLM` whose `get_language_model()`
   already returns the inner module directly (without a nested `.model`).
"""

from __future__ import annotations

from contextlib import contextmanager
import gc
import logging
import sys

import torch

logger = logging.getLogger(__name__)
_INSTALLED = False


def _iter_hf_configs(hf_config):
    """Yield `hf_config` and any wrapped `.model` config (e.g. EAGLEConfig)."""
    seen: set[int] = set()
    for cfg in (hf_config, getattr(hf_config, "model", None)):
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        yield cfg


def _normalize_draft_quant_config(hf_config) -> bool:
    """Copy flat ModelOpt `exclude_modules` to `ignore` when `ignore` is absent."""
    updated = False
    for cfg in _iter_hf_configs(hf_config):
        qcfg = getattr(cfg, "quantization_config", None)
        if (
            isinstance(qcfg, dict)
            and "quantization" not in qcfg
            and "exclude_modules" in qcfg
            and "ignore" not in qcfg
            and isinstance(qcfg["exclude_modules"], list)
        ):
            qcfg["ignore"] = list(qcfg["exclude_modules"])
            updated = True
    if updated:
        logger.info(
            "DFlash draft config: bridged flat ModelOpt `exclude_modules` to `ignore`."
        )
    return updated


def _is_unscaled_rope(cfg) -> bool:
    for attr in ("rope_parameters", "rope_scaling"):
        rp = getattr(cfg, attr, None)
        if not isinstance(rp, dict):
            continue
        rope_type = str(rp.get("rope_type") or rp.get("type") or "default").lower()
        if rope_type != "default":
            return False
        if rp.get("factor") not in (None, 1, 1.0):
            return False
    return True


def _cap_draft_max_position_embeddings(hf_config, max_model_len: int | None) -> bool:
    """Cap unscaled draft `max_position_embeddings` to `max_model_len` to save RoPE VRAM."""
    if not isinstance(max_model_len, int) or max_model_len <= 0:
        return False
    capped = False
    for cfg in _iter_hf_configs(hf_config):
        cur = getattr(cfg, "max_position_embeddings", None)
        if isinstance(cur, int) and cur > max_model_len and _is_unscaled_rope(cfg):
            cfg.max_position_embeddings = max_model_len
            capped = True
    if capped:
        logger.info(
            "DFlash draft config: capped unscaled max_position_embeddings to %d.",
            max_model_len,
        )
    return capped


def _wrap_deferred_vocab_ctor(orig_cls, target_device: torch.device):
    """Wrap VocabParallelEmbedding / ParallelLMHead to allocate 0 B until loaded."""

    def _deferred_ctor(*args, **kwargs):
        with torch.device("meta"):
            module = orig_cls(*args, **kwargs)
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.nn.Parameter) and weight.is_meta:
            expected_shape = tuple(weight.shape)
            expected_dtype = weight.dtype
            orig_attrs = dict(weight.__dict__)
            orig_loader = orig_attrs.get("weight_loader")
            # Replace the meta Parameter with a 0-element Parameter on
            # target_device so vLLM's post-load device helpers never fail on
            # meta tensors and 0 bytes of GPU VRAM are allocated unless the
            # checkpoint actually ships this tensor.
            new_weight = torch.nn.Parameter(
                torch.empty((0,), dtype=expected_dtype, device=target_device),
                requires_grad=False,
            )
            for k, v in orig_attrs.items():
                setattr(new_weight, k, v)
            if callable(orig_loader):
                def _lazy_weight_loader(param, loaded_weight, *wargs, **wkwargs):
                    if param.numel() == 0:
                        param.data = torch.empty(
                            expected_shape,
                            dtype=expected_dtype,
                            device=target_device,
                        )
                    return orig_loader(param, loaded_weight, *wargs, **wkwargs)

                new_weight.weight_loader = _lazy_weight_loader
            module.register_parameter("weight", new_weight)
        # Materialize any remaining tiny meta parameters/buffers (e.g. optional bias)
        # so no stray meta tensors survive post-load hooks.
        for pname, param in list(module.named_parameters(recurse=False)):
            if pname != "weight" and param.is_meta:
                p_attrs = dict(param.__dict__)
                new_p = torch.nn.Parameter(
                    torch.zeros(param.shape, dtype=param.dtype, device=target_device),
                    requires_grad=param.requires_grad,
                )
                for k, v in p_attrs.items():
                    setattr(new_p, k, v)
                module.register_parameter(pname, new_p)
        for bname, buf in list(module.named_buffers(recurse=False)):
            if buf.is_meta:
                module.register_buffer(
                    bname,
                    torch.zeros(buf.shape, dtype=buf.dtype, device=target_device),
                )
        return module

    return _deferred_ctor


@contextmanager
def _defer_shared_vocab_alloc(
    *,
    target_device: torch.device,
    defer_embed: bool,
    defer_lm_head: bool,
):
    """Skip ~5 GiB upfront allocation of DFlash embed_tokens/lm_head when shared."""
    if not (defer_embed or defer_lm_head):
        yield
        return
    try:
        from vllm.model_executor.models import qwen3_dflash
    except ImportError:
        yield
        return

    orig_embed = getattr(qwen3_dflash, "VocabParallelEmbedding", None)
    orig_lm_head = getattr(qwen3_dflash, "ParallelLMHead", None)
    patched_embed = False
    patched_lm_head = False
    try:
        if defer_embed and orig_embed is not None:
            qwen3_dflash.VocabParallelEmbedding = _wrap_deferred_vocab_ctor(
                orig_embed, target_device
            )
            patched_embed = True
        if defer_lm_head and orig_lm_head is not None:
            qwen3_dflash.ParallelLMHead = _wrap_deferred_vocab_ctor(
                orig_lm_head, target_device
            )
            patched_lm_head = True
        yield
    finally:
        if patched_embed:
            qwen3_dflash.VocabParallelEmbedding = orig_embed
        if patched_lm_head:
            qwen3_dflash.ParallelLMHead = orig_lm_head


def _release_module_cuda_storage(module) -> None:
    if module is None:
        return
    for param in module.parameters():
        if param.is_cuda:
            param.data = param.data.new_empty(0)
    for buf in module.buffers():
        if buf.is_cuda:
            buf.data = buf.data.new_empty(0)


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

    _normalize_draft_quant_config(draft_model_config.hf_config)
    target_max_model_len = getattr(vllm_config.model_config, "max_model_len", None)
    _cap_draft_max_position_embeddings(
        draft_model_config.hf_config, target_max_model_len
    )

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
            speculative_config = replace(
                speculative_config, draft_model_config=draft_model_config
            )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = getattr(target_language_model, "model", target_language_model)
    target_embed = getattr(target_inner, "embed_tokens", None) or getattr(
        target_inner, "embedding", None
    )
    target_lm_head = get_target_lm_head(target_model, target_language_model)

    draft_hf = draft_model_config.hf_config
    target_vocab_size = None
    if hasattr(vllm_config.model_config, "get_vocab_size"):
        try:
            target_vocab_size = int(vllm_config.model_config.get_vocab_size())
        except Exception:
            target_vocab_size = None
    draft_vocab_size = getattr(draft_hf, "draft_vocab_size", None)
    if draft_vocab_size is None:
        draft_vocab_size = getattr(draft_hf, "vocab_size", None)

    defer_embed = (
        target_embed is not None
        and not getattr(draft_hf, "has_own_embed_tokens", False)
    )
    defer_lm_head = (
        target_lm_head is not None
        and not getattr(draft_hf, "has_own_lm_head", False)
        and (
            target_vocab_size is None
            or draft_vocab_size is None
            or int(draft_vocab_size) == int(target_vocab_size)
        )
    )

    target_device = getattr(
        getattr(vllm_config, "device_config", None), "device", None
    )
    if target_device is None:
        target_device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
    elif isinstance(target_device, str):
        target_device = torch.device(target_device)

    draft_vllm_config = replace(
        vllm_config,
        speculative_config=speculative_config,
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
    with (
        set_model_tag("dflash_head"),
        _defer_shared_vocab_alloc(
            target_device=target_device,
            defer_embed=defer_embed,
            defer_lm_head=defer_lm_head,
        ),
    ):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    draft_inner = dflash_model.model
    old_draft_embed = getattr(draft_inner, "embed_tokens", None)
    maybe_share_target_embed(dflash_model, draft_inner, target_inner)
    if (
        old_draft_embed is not None
        and getattr(draft_inner, "embed_tokens", None) is not old_draft_embed
    ):
        _release_module_cuda_storage(old_draft_embed)
        del old_draft_embed

    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            _release_module_cuda_storage(draft_lm_head)
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
