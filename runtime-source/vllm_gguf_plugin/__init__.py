# SPDX-License-Identifier: Apache-2.0

from importlib import import_module


def _register_environment_variables():
    import os
    from functools import partial

    from vllm import envs

    for name in (
        "VLLM_GGUF_Q6_PRECISION",
        "VLLM_GGUF_Q6_PRECISION_CACHE_BYTES",
        "VLLM_GGUF_Q6_PRECISION_HEAD_LIBRARY",
        "VLLM_GGUF_NATIVE_Q6_MMA_DEPENDENCY_DIR",
        "VLLM_GGUF_NATIVE_SM120_B2",
        "VLLM_GGUF_BACKEND",
        "VLLM_GGUF_BODY_PREFILL_CACHE",
        "VLLM_GGUF_BODY_PREFILL_CACHE_TOTAL_BYTES",
        "VLLM_GGUF_ENV",
        "VLLM_GGUF_LFM3_DUAL_RMS",
        "VLLM_GGUF_LFM3_HEAD",
        "VLLM_GGUF_LFM3_HEAD_VALIDATE_B1",
        "VLLM_GGUF_NATIVE_BF16_ADAPTER",
        "VLLM_GGUF_NATIVE_BF16_PADDING_CAST",
        "VLLM_GGUF_NATIVE_BF16_Q3_HEAD",
        "VLLM_GGUF_NATIVE_BF16_Q3_HEAD_ROWS",
        "VLLM_GGUF_NATIVE_BF16_Q8Q6_POWER2",
        "VLLM_GGUF_NATIVE_BODY",
        "VLLM_GGUF_NATIVE_BODY_HALF_POWER2",
        "VLLM_GGUF_NATIVE_HEAD_LIBRARY",
        "VLLM_GGUF_NATIVE_HEAD_MMA_LIBRARY",
        "VLLM_GGUF_NATIVE_MANIFEST",
        "VLLM_GGUF_NATIVE_Q3_HEAD_LIBRARY",
        "VLLM_GGUF_NATIVE_Q3_HEAD_SM120_LIBRARY",
        "VLLM_GGUF_NATIVE_Q3_HEAD_SM120_METADATA_SHA256",
        "VLLM_GGUF_NATIVE_Q3_HEAD_SM120_SHA256",
        "VLLM_GGUF_NATIVE_Q6_MMA_ROWS",
        "VLLM_GGUF_NATIVE_Q6_MMA_LIBRARY",
        "VLLM_GGUF_NATIVE_BODY_LIBRARY",
        "VLLM_GGUF_NATIVE_SM120_B1",
        "VLLM_GGUF_NATIVE_SM120_LIBRARY",
        "VLLM_GGUF_SM120_GEMV_POLICY",
        "VLLM_GGUF_SM120_VERIFY_POLICY",
        "VLLM_GGUF_VLLM_SOURCE",
        "VLLM_GGUF_YAQA_CUDA_ARCH",
        "VLLM_GGUF_YAQA_GEMM",
        "VLLM_GGUF_YAQA_FACTOR_STORAGE",
        "VLLM_GGUF_YAQA_RAW_FACTOR_POST",
        "VLLM_GGUF_YAQA_RAW_FACTOR_POST_K3_LIBRARY",
        "VLLM_GGUF_YAQA_RAW_FACTOR_POST_K4_LIBRARY",
        "VLLM_GGUF_YAQA_HIN_HIGH_LOW",
        "VLLM_GGUF_YAQA_HIN_HIGH_LOW_LIBRARY",
        "VLLM_GGUF_YAQA_HIN_HIGH_LOW_METADATA",
        "VLLM_GGUF_YAQA_REGISTER_PRECISION",
        "VLLM_GGUF_YAQA_REGISTER_EPILOGUE",
        "VLLM_GGUF_YAQA_REGISTER_EPILOGUE_LIBRARY",
        "VLLM_GGUF_YAQA_REGISTER_EPILOGUE_METADATA",
        "VLLM_GGUF_YAQA_GEMV",
        "VLLM_GGUF_YAQA_HADAMARD",
        "VLLM_GGUF_YAQA_POWER_INPUT_RESOURCE",
        "VLLM_GGUF_YAQA_POWER_INPUT_RESOURCE_LIBRARY",
        "VLLM_GGUF_YAQA_POWER_INPUT_RESOURCE_METADATA",
        "VLLM_GGUF_YAQA_GROUPED_POWER_INPUT_RESOURCE",
        "VLLM_GGUF_YAQA_GROUPED_POWER_INPUT_RESOURCE_LIBRARY",
        "VLLM_GGUF_YAQA_GROUPED_POWER_INPUT_RESOURCE_METADATA",
        "VLLM_GGUF_YAQA_GROUPED_HIN",
        "VLLM_GGUF_YAQA_INDEX40_CACHE",
        "VLLM_GGUF_YAQA_INDEX40_CACHE_BYTES",
        "VLLM_GGUF_YAQA_K1_POST_FUSION",
        "VLLM_GGUF_YAQA_OPAQUE",
        "VLLM_GGUF_YAQA_GROUPED",
        "VLLM_GGUF_YAQA_GROUPED_K234",
        "VLLM_GGUF_YAQA_GROUPED_CORE_LIBRARY",
        "VLLM_GGUF_YAQA_GROUPED_HIN_LIBRARY",
        "VLLM_GGUF_YAQA_RESIDENT_SMALL_DECODE",
        "VLLM_GGUF_YAQA_PREFILL",
        "VLLM_GGUF_YAQA_SM120_LONG_K_DECODE",
        "VLLM_GGUF_YAQA_SM120_LONG_K_SPLITK",
        "VLLM_GGUF_YAQA_PREFILL_CACHE",
        "VLLM_GGUF_YAQA_PREFILL_CACHE_BYTES",
        "VLLM_GGUF_YAQA_PREFILL_CACHE_MERGED_OUT",
        "VLLM_GGUF_YAQA_PREFILL_CACHE_ROWS",
        "VLLM_GGUF_YAQA_PREFILL_CPU_CACHE",
        "VLLM_GGUF_YAQA_PREFILL_CPU_CACHE_BYTES",
        "VLLM_GGUF_YAQA_PREFILL_CPU_CACHE_DIR",
        "VLLM_GGUF_YAQA_QKV_CACHE_MERGE",
        "VLLM_GGUF_YAQA_SCALAR",
        "VLLM_GGUF_YAQA_VALIDATE_B1",
    ):
        envs.environment_variables.setdefault(name, partial(os.getenv, name))


def _patch_qwen35_text_only_mtp():
    """Allow text-only Qwen3.5/Qwen3.8 GGUFs with embedded MTP to build decoder layers.

    vLLM's SpeculativeConfig sets `hf_config.model_type = "qwen3_5_mtp"` on flat text-only
    `qwen3_5_text` / `qwen3_5_moe_text` configs, overwriting `hf_text_config.model_type`
    and causing `Qwen3_5DecoderLayer.__init__` to raise `Invalid model_type qwen3_5_mtp`.
    """
    from vllm.model_executor.models import qwen3_5_mtp

    cls = qwen3_5_mtp.Qwen3_5MultiTokenPredictor
    if getattr(cls, "_kaillm_text_mtp_patched", False):
        return
    orig_init = cls.__init__

    def _patched_init(self, *args, **kwargs):
        vllm_config = kwargs.get("vllm_config")
        if vllm_config is None and args:
            vllm_config = args[0]
        cfg = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
        prev_mt = getattr(cfg, "model_type", None)
        restored = False
        if cfg is not None and prev_mt == "qwen3_5_mtp":
            hf_cfg = getattr(vllm_config.model_config, "hf_config", None)
            archs = getattr(hf_cfg, "architectures", None) or []
            is_moe = any("Moe" in str(a) for a in archs) or bool(getattr(cfg, "num_experts", 0))
            cfg.model_type = "qwen3_5_moe_text" if is_moe else "qwen3_5_text"
            restored = True
        try:
            return orig_init(self, *args, **kwargs)
        finally:
            if restored and cfg is not None:
                cfg.model_type = prev_mt

    cls.__init__ = _patched_init
    cls._kaillm_text_mtp_patched = True


def _patch_global_spec_verify():
    """Register model-agnostic critical-token ConfGate mask & TRUST_DRAFT fast-verify for ALL architectures."""
    import os

    accept_nc = os.environ.get("KAILLM_T2_SPEC_ACCEPT_NONCRIT", "0").strip().lower() in ("1", "true", "yes", "on")
    protect_crit = os.environ.get("KAILLM_T2_SPEC_PROTECT_CRITICAL", "").strip().lower() in ("1", "true", "yes", "on")
    trust_all = os.environ.get("KAILLM_T2_LOSSY_ACCEPT_ALL", "0").strip().lower() in ("1", "true", "yes", "on")
    if not (accept_nc or protect_crit or trust_all):
        return
    try:
        from functools import wraps
        from vllm.v1.worker.gpu import model_runner as mr_mod
        from .qwen4.runtime_patches import (
            _maybe_register_critical_token_mask,
            _patch_trust_draft_fast_verify,
        )

        runner_cls = mr_mod.GPUModelRunner
        if (accept_nc or protect_crit) and not getattr(runner_cls, "_kaillm_global_crit_mask_patched", False):
            orig_load = runner_cls.load_model

            @wraps(orig_load)
            def _load_with_global_crit_mask(self, *args, **kwargs):
                res = orig_load(self, *args, **kwargs)
                try:
                    _maybe_register_critical_token_mask(self.vllm_config)
                except Exception:
                    pass
                return res

            runner_cls.load_model = _load_with_global_crit_mask
            runner_cls._kaillm_global_crit_mask_patched = True
        if trust_all:
            _patch_trust_draft_fast_verify()
    except Exception:
        pass


def register():
    import os

    from .mistral5 import gguf_serving_enabled as _mistral5_gguf
    from .mistral5 import runtime_enabled as _mistral5_runtime

    if _mistral5_runtime() or _mistral5_gguf():
        # Mistral 5 runs on Mistral's vLLM fork; the GGUF integrations target
        # kaiLLM's own vLLM core and are not installed in this process.
        from .mistral5.runtime_patches import install as install_mistral5

        applied = install_mistral5()
        if _mistral5_gguf():
            # Mistral 5 GGUFs: the mistral5_gguf quantization config and model
            # loader, registered in every process (the CLI parser's included).
            from .mistral5.serve import register as register_mistral5_gguf

            register_mistral5_gguf()
        return applied
    _register_environment_variables()
    from .plugin import register as register_plugin

    result = register_plugin()
    from .dspine import register_dspine

    register_dspine()
    try:
        from .config_parser import _ensure_transformers_gguf_available

        _ensure_transformers_gguf_available()
    except Exception:
        pass
    try:
        _patch_qwen35_text_only_mtp()
    except Exception:
        pass
    try:
        _patch_global_spec_verify()
    except Exception:
        pass
    if os.environ.get("KAILLM_ACT_QUANT_DENSE_PREFILL_TC", "").strip():
        try:
            from .qwen4.runtime_patches import _patch_dense_prefill_tc

            _patch_dense_prefill_tc()
        except Exception:
            pass
    return result


def __getattr__(name):
    modules = {
        "GGUFConfigParser": ".config_parser",
        "GGUFModelLoader": ".loader",
        "OOTGGUFConfig": ".plugin",
        "OOTGGUFModelLoader": ".plugin",
        "DiffusionGGUFConfig": ".quantization",
        "GGUFConfig": ".quantization",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(modules[name], __name__), name)


__all__ = [
    "DiffusionGGUFConfig",
    "GGUFConfig",
    "GGUFConfigParser",
    "GGUFModelLoader",
    "OOTGGUFConfig",
    "OOTGGUFModelLoader",
    "register",
]
