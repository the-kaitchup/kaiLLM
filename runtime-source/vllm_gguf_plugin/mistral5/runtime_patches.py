# SPDX-License-Identifier: Apache-2.0
"""Idempotent runtime patches that run Mistral 5 on consumer/workstation Blackwell.

Mistral's vLLM fork (``vllm.models.mistral.mistral_large5``) builds its MXFP4
routed experts with an SM100-only FlashInfer CuTe DSL kernel, so on
``sm_120``/``sm_121`` the stock fork stops while building the model
("ML5 MXFP4 CuTe experts: kernel does not support current device"). These
patches keep every model computation of the fork and only change routing:

1. ``fp8_scales.list_safetensors`` lists local checkpoints without the optional
   Run:ai streamer (the model card says single-GPU installs can omit
   ``[runai]``, but the fork still imports it for local directories).
2. On 12.x, routed MXFP4 experts use the fork's Hopper route
   (``moe_backend=humming`` and ``Mxfp4MoEMethod`` for packed checkpoints, the
   Hopper online method for BF16 trainer checkpoints) instead of the SM100-only
   CuTe DSL kernel. Humming ships native ``sm_120`` block-scaled MMA kernels and
   is the fork's only W4A16 MXFP4 backend with the clamped ReLU^2 activation.

The sparse-MQA attention needs no patch: the fork passes
``MistralSparseMQABackend`` to its attention layers directly, so the backend's
SM90/SM100 capability list is never consulted, and its Triton kernels run on
12.x as they do on Hopper.

Each patch is applied once and recorded in :data:`APPLIED`. Mistral's fork
configures vLLM logging only after general plugins load, so install-time INFO
lines never reach the server log; instead each wrapper logs one
``kaiLLM mistral5 route ...`` line (recorded in :data:`USED`) the first time it
changes routing, which happens while the model is built. Those lines are the
serving proof of what changed. Nothing is rerouted on SM90/SM100.
"""

from __future__ import annotations

import glob
import logging
import os
from functools import wraps

try:
    from vllm.logger import init_logger

    # Under the "vllm" logger hierarchy so the patch log reaches the server log.
    logger = init_logger("vllm.kaillm.mistral5")
except ImportError:  # pragma: no cover - exercised only without vLLM
    logger = logging.getLogger("vllm.kaillm.mistral5")

APPLIED: dict[str, str] = {}
USED: dict[str, str] = {}
_INSTALLED = False

#: Escape hatch for kernel experiments: humming (default) or any moe_backend
#: string the fork accepts (e.g. "marlin", "triton").
MOE_BACKEND_ENV = "KAILLM_MISTRAL5_MOE_BACKEND"
_SM12X_MAJOR = 12
_MIN_FP8_CAPABILITY = (8, 9)
_MIN_DEEPGEMM_CAPABILITY = (9, 0)


def _device_capability() -> tuple[int, int] | None:
    try:
        from vllm.platforms import current_platform

        if not current_platform.is_cuda():
            return None
        capability = current_platform.get_device_capability()
    except Exception:  # pragma: no cover - platform probe failures
        return None
    if capability is None:
        return None
    major = getattr(capability, "major", None)
    minor = getattr(capability, "minor", None)
    if major is None or minor is None:
        try:
            major, minor = int(capability[0]), int(capability[1])
        except Exception:
            return None
    return int(major), int(minor)


def _device_major() -> int | None:
    cap = _device_capability()
    return None if cap is None else cap[0]


def is_sm12x() -> bool:
    return _device_major() == _SM12X_MAJOR


def is_ampere_or_pre_fp8() -> bool:
    """True on CUDA GPUs without hardware FP8 E4M3 support (Ampere sm_80/sm_86, < 8.9)."""
    cap = _device_capability()
    return cap is not None and cap < _MIN_FP8_CAPABILITY


def needs_non_deepgemm_indexer() -> bool:
    """True on CUDA GPUs without Hopper+ DeepGEMM WGMMA support (Ampere sm_80/sm_86 and Ada sm_89, < 9.0)."""
    cap = _device_capability()
    return cap is not None and cap < _MIN_DEEPGEMM_CAPABILITY


def _mark(name: str, detail: str) -> None:
    if name not in APPLIED:
        APPLIED[name] = detail
        logger.debug("kaiLLM mistral5 patch %s: %s", name, detail)


def _mark_used(name: str, detail: str) -> None:
    """Log, once per process, that a patch changed routing (see module docstring)."""
    if name not in USED:
        USED[name] = detail
        logger.info("kaiLLM mistral5 route %s: %s", name, detail)


def _local_safetensors(path: str) -> list[str] | None:
    if path and os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.safetensors")))
    return None


def _patch_local_safetensors_listing() -> None:
    from vllm.models.mistral.mistral_large5.nvidia import fp8_scales

    original = fp8_scales.list_safetensors
    if getattr(original, "_kaillm_mistral5", False):
        return

    @wraps(original)
    def list_safetensors(path: str = "") -> list[str]:
        local = _local_safetensors(path)
        if local is not None:
            _mark_used("local_safetensors_listing", f"listed {len(local)} local safetensors without runai_model_streamer")
            return local
        return original(path=path)

    list_safetensors._kaillm_mistral5 = True  # type: ignore[attr-defined]
    fp8_scales.list_safetensors = list_safetensors
    _mark("local_safetensors_listing", "fp8_scales lists local checkpoints without runai_model_streamer")


def _patch_routed_experts_route() -> None:
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.models.mistral.mistral_large5.nvidia import moe as ml5_moe
    from vllm.models.mistral.mistral_large5.nvidia import mxfp4_routed_experts as ml5_mx

    routed = ml5_moe.ClampedReLU2RoutedExperts
    original_get = routed._get_quant_method
    if not getattr(original_get, "_kaillm_mistral5", False):

        @wraps(original_get)
        def _get_quant_method(self, prefix, quant_config, moe_config):
            if quant_config is not None and getattr(moe_config, "moe_backend", None) == "auto" and is_sm12x():
                moe_config.moe_backend = os.environ.get(MOE_BACKEND_ENV, "humming") or "humming"
                _mark_used("routed_experts_moe_backend", f"routed experts moe_backend auto -> {moe_config.moe_backend} on sm_12x")
            return original_get(self, prefix, quant_config, moe_config)

        _get_quant_method._kaillm_mistral5 = True  # type: ignore[attr-defined]
        routed._get_quant_method = _get_quant_method

    config_cls = ml5_mx.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
    original_method = config_cls.get_quant_method
    if not getattr(original_method, "_kaillm_mistral5", False):

        @wraps(original_method)
        def get_quant_method(self, layer, prefix):
            if is_sm12x() and isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
                if self.packed_routed_experts:
                    _mark_used("routed_experts_sm12x", "packed MXFP4 routed experts -> Mxfp4MoEMethod (fork Hopper route) on sm_12x")
                    return Mxfp4MoEMethod(moe=layer.moe_config)
                _mark_used("routed_experts_sm12x", "BF16 routed experts -> MistralHopperOnlineMxfp4MoEMethod on sm_12x")
                return ml5_mx.MistralHopperOnlineMxfp4MoEMethod(moe=layer.moe_config)
            return original_method(self, layer, prefix)

        get_quant_method._kaillm_mistral5 = True  # type: ignore[attr-defined]
        config_cls.get_quant_method = get_quant_method
    _mark(
        "routed_experts_sm12x",
        "MXFP4 routed experts use the fork's Hopper route (moe_backend=humming; "
        "Mxfp4MoEMethod for packed experts) instead of SM100-only CuTe DSL",
    )


class _AmpereConfigProxy:
    """Read-only proxy over a HF/Mistral config forcing ``dsa_fp8_indexer=False`` on Ampere without mutating config."""

    def __init__(self, config):
        object.__setattr__(self, "_config", config)

    def __getattr__(self, name: str):
        if name == "dsa_fp8_indexer":
            return False
        if name == "index_kv_dtype":
            return "bf16"
        return getattr(object.__getattribute__(self, "_config"), name)


def _patch_ampere_dsa_indexer() -> None:
    """Install pre-Hopper (sm_80 / sm_86 / sm_89, cap < 9.0) BF16/FP32 DSA indexer fallback and Ampere KV guard.

    DeepGEMM (`fp8_fp4_mqa_logits`) requires Hopper (sm_90+) WGMMA, so both Ampere (< 8.9) and Ada (8.9)
    route the DSA indexer through our vectorized BF16/FP32 `AmpereSparseAttnIndexer` + Breakable PIECEWISE
    CUDA graphs, while Ada (8.9) keeps native `fp8_ds_mla` SparseMQA KV cache. On Hopper/Blackwell (>= 9.0),
    skips installation completely with zero runtime overhead.
    """
    cap = _device_capability()
    if cap is not None and cap >= _MIN_DEEPGEMM_CAPABILITY:
        return
    try:
        from vllm.models.mistral.mistral_large5.nvidia import indexer as ml5_indexer
    except ImportError:
        return

    import torch

    from .ampere_indexer import AmpereSparseAttnIndexer, register_ampere_splitting_op

    # 0. Register pre-Hopper custom op in CompilationConfig._attention_ops / splitting_ops when < 9.0
    #    (never mutate CompilationConfig._attention_ops on >= 9.0 or unknown capability).
    if needs_non_deepgemm_indexer():
        register_ampere_splitting_op()

    # 1. BF16 indexer K cache row layout (instead of FP8 uint8 + 4-byte scale) on pre-Hopper (< 9.0).
    orig_cache_row = getattr(ml5_indexer, "indexer_cache_row", None)
    if orig_cache_row is not None and not getattr(orig_cache_row, "_kaillm_mistral5", False):

        @wraps(orig_cache_row)
        def indexer_cache_row(config):
            if needs_non_deepgemm_indexer():
                _mark_used(
                    "ampere_dsa_indexer",
                    "Pre-Hopper (< sm_90): DSA indexer uses BF16 K cache and FP32 MQA logits (no DeepGEMM)",
                )
                return config.index_head_dim, torch.bfloat16
            return orig_cache_row(config)

        indexer_cache_row._kaillm_mistral5 = True  # type: ignore[attr-defined]
        ml5_indexer.indexer_cache_row = indexer_cache_row

    # 2. Swap SparseAttnIndexer factory -> AmpereSparseAttnIndexer on pre-Hopper (< 9.0).
    orig_sparse_op = getattr(ml5_indexer, "SparseAttnIndexer", None)
    if orig_sparse_op is not None and not getattr(orig_sparse_op, "_kaillm_mistral5", False):

        def _sparse_attn_indexer_factory(*args, **kwargs):
            if needs_non_deepgemm_indexer():
                _mark_used(
                    "ampere_dsa_indexer",
                    "Pre-Hopper (< sm_90): DSA indexer uses BF16 K cache and FP32 MQA logits (no DeepGEMM)",
                )
                return AmpereSparseAttnIndexer(*args, **kwargs)
            return orig_sparse_op(*args, **kwargs)

        _sparse_attn_indexer_factory._kaillm_mistral5 = True  # type: ignore[attr-defined]
        _sparse_attn_indexer_factory._kaillm_orig = orig_sparse_op  # type: ignore[attr-defined]
        ml5_indexer.SparseAttnIndexer = _sparse_attn_indexer_factory

    # 3. Force dsa_fp8_indexer=False when constructing MistralLarge5Indexer on pre-Hopper (< 9.0).
    indexer_cls = getattr(ml5_indexer, "MistralLarge5Indexer", None)
    if indexer_cls is not None:
        orig_init = indexer_cls.__init__
        if not getattr(orig_init, "_kaillm_mistral5", False):

            @wraps(orig_init)
            def _ampere_indexer_init(self, *args, **kwargs):
                if needs_non_deepgemm_indexer():
                    vllm_cfg = kwargs.get("vllm_config") if "vllm_config" in kwargs else (args[0] if args else None)
                    register_ampere_splitting_op(getattr(vllm_cfg, "compilation_config", None))
                    if "config" in kwargs and kwargs["config"] is not None:
                        kwargs = {**kwargs, "config": _AmpereConfigProxy(kwargs["config"])}
                    elif len(args) >= 2 and args[1] is not None:
                        args = (args[0], _AmpereConfigProxy(args[1]), *args[2:])
                    _mark_used(
                        "ampere_dsa_indexer",
                        "Pre-Hopper (< sm_90): DSA indexer uses BF16 K cache and FP32 MQA logits (no DeepGEMM)",
                    )
                return orig_init(self, *args, **kwargs)

            _ampere_indexer_init._kaillm_mistral5 = True  # type: ignore[attr-defined]
            indexer_cls.__init__ = _ampere_indexer_init

    # 4. Prevent DeepseekV32IndexerMetadataBuilder from calling DeepGEMM get_paged_mqa_logits_metadata on < 9.0.
    try:
        from vllm.v1.attention.backends.mla import indexer as mla_indexer
    except ImportError:
        mla_indexer = None

    if mla_indexer is not None:
        orig_has_dg = getattr(mla_indexer, "has_deep_gemm", None)
        if orig_has_dg is not None and not getattr(orig_has_dg, "_kaillm_mistral5", False):

            @wraps(orig_has_dg)
            def _has_deep_gemm_ampere_safe(*args, **kwargs):
                if needs_non_deepgemm_indexer():
                    _mark_used(
                        "ampere_dsa_metadata",
                        "Pre-Hopper (< sm_90): disabled DeepGEMM paged MQA schedule metadata in indexer metadata builder",
                    )
                    return False
                return orig_has_dg(*args, **kwargs)

            _has_deep_gemm_ampere_safe._kaillm_mistral5 = True  # type: ignore[attr-defined]
            mla_indexer.has_deep_gemm = _has_deep_gemm_ampere_safe

        # Downgrade FULL CUDA graph capture -> PIECEWISE on < 9.0 (KimiK3IndexerMetadataBuilder inherits this).
        builder_cls = getattr(mla_indexer, "DeepseekV32IndexerMetadataBuilder", None)
        if builder_cls is not None:
            orig_cg = getattr(builder_cls, "get_cudagraph_support", None)
            raw_cg = getattr(orig_cg, "__func__", orig_cg)
            if orig_cg is not None and not getattr(raw_cg, "_kaillm_mistral5", False):
                try:
                    from vllm.v1.attention.backend import AttentionCGSupport
                except ImportError:
                    AttentionCGSupport = None

                if AttentionCGSupport is not None:

                    def _ampere_get_cudagraph_support(cls, vllm_config, kv_cache_spec):
                        if needs_non_deepgemm_indexer():
                            _mark_used(
                                "ampere_dsa_cudagraph",
                                "Pre-Hopper (< sm_90): indexer metadata builder returns AttentionCGSupport.NEVER "
                                "(downgrades FULL_AND_PIECEWISE -> PIECEWISE)",
                            )
                            return AttentionCGSupport.NEVER
                        return raw_cg(cls, vllm_config, kv_cache_spec)

                    _ampere_get_cudagraph_support._kaillm_mistral5 = True  # type: ignore[attr-defined]
                    builder_cls.get_cudagraph_support = classmethod(_ampere_get_cudagraph_support)

    # 4b. Preserve PIECEWISE breakable CUDA graphs when downgrading FULL_AND_PIECEWISE on < 9.0.
    #     Mistral's fork enables VLLM_USE_BREAKABLE_CUDAGRAPH=1 with mode=NONE, but
    #     CompilationConfig.resolve_cudagraph_mode_and_sizes only checked mode==VLLM_COMPILE
    #     when downgrading AttentionCGSupport.NEVER -> PIECEWISE, accidentally dropping to NONE.
    try:
        from vllm.config.compilation import CompilationConfig as _CompCfg, CUDAGraphMode as _CGMode
        from vllm.v1.attention.backend import AttentionCGSupport as _AttnCG
    except ImportError:
        _CompCfg = None  # type: ignore[assignment]
        _CGMode = None  # type: ignore[assignment]
        _AttnCG = None  # type: ignore[assignment]

    if _CompCfg is not None and _CGMode is not None and _AttnCG is not None:
        orig_resolve_cg = getattr(_CompCfg, "resolve_cudagraph_mode_and_sizes", None)
        if orig_resolve_cg is not None and not getattr(orig_resolve_cg, "_kaillm_mistral5", False):

            @wraps(orig_resolve_cg)
            def _ampere_resolve_cudagraph_mode_and_sizes(
                self,
                min_cg_support,
                min_cg_attn_backend,
                *args,
                **kwargs,
            ):
                if (
                    needs_non_deepgemm_indexer()
                    and min_cg_support == _AttnCG.NEVER
                    and getattr(self, "use_breakable_cudagraph", False)
                    and kwargs.get("piecewise_capture_available", True)
                    and self.cudagraph_mode is not None
                    and self.cudagraph_mode.decode_mode() == _CGMode.FULL
                    and self.cudagraph_mode.mixed_mode() != _CGMode.FULL
                ):
                    _mark_used(
                        "ampere_breakable_piecewise_cg",
                        "Pre-Hopper (< sm_90): preserving Breakable PIECEWISE CUDA graphs instead of NONE",
                    )
                    self.cudagraph_mode = _CGMode.PIECEWISE
                return orig_resolve_cg(self, min_cg_support, min_cg_attn_backend, *args, **kwargs)

            _ampere_resolve_cudagraph_mode_and_sizes._kaillm_mistral5 = True  # type: ignore[attr-defined]
            _CompCfg.resolve_cudagraph_mode_and_sizes = _ampere_resolve_cudagraph_mode_and_sizes

    # 5. Validate KV cache dtype on Ampere (block fp8_ds_mla which emits tl.float8e4nv) and allow SM8x/SM12x capability.
    try:
        from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as ml5_sparse_mqa
    except ImportError:
        ml5_sparse_mqa = None

    if ml5_sparse_mqa is not None:
        impl_cls = getattr(ml5_sparse_mqa, "SparseMQAImpl", None)
        if impl_cls is not None:
            orig_impl_init = impl_cls.__init__
            if not getattr(orig_impl_init, "_kaillm_mistral5", False):

                @wraps(orig_impl_init)
                def _ampere_sparse_mqa_init(self, *args, **kwargs):
                    if is_ampere_or_pre_fp8():
                        kv_dtype = kwargs.get("kv_cache_dtype")
                        if kv_dtype is None and len(args) >= 7:
                            kv_dtype = args[6]
                        if kv_dtype == "fp8_ds_mla":
                            raise ValueError(
                                "Mistral 5 SparseMQA kv_cache_dtype='fp8_ds_mla' requires compute capability >= 8.9 "
                                "(uses Triton tl.float8e4nv); on Ampere (sm_80/sm_86), pass "
                                "--kv-cache-dtype bfloat16 (or auto)."
                            )
                    return orig_impl_init(self, *args, **kwargs)

                _ampere_sparse_mqa_init._kaillm_mistral5 = True  # type: ignore[attr-defined]
                impl_cls.__init__ = _ampere_sparse_mqa_init

        backend_cls = getattr(ml5_sparse_mqa, "MistralSparseMQABackend", None)
        if backend_cls is not None:
            orig_supports = getattr(backend_cls, "supports_compute_capability", None)
            raw_func = getattr(orig_supports, "__func__", orig_supports)
            if orig_supports is not None and not getattr(raw_func, "_kaillm_mistral5", False):

                def _supports_cc(cls, capability):
                    major = getattr(capability, "major", None)
                    if major is None:
                        try:
                            major = int(capability[0])
                        except Exception:
                            major = None
                    if major in (8, 12):
                        return True
                    return raw_func(cls, capability)

                _supports_cc._kaillm_mistral5 = True  # type: ignore[attr-defined]
                backend_cls.supports_compute_capability = classmethod(_supports_cc)

    _mark(
        "ampere_dsa_indexer",
        "Ampere (< sm_89) BF16/FP32 DSA indexer fallback (no DeepGEMM / tl.float8e4nv) and fp8_ds_mla KV cache guard",
    )


class M5GGUFOverlapTag:
    """Marker class for `M5ExpertsMethod.experts_cls` enabling side-stream routed/shared MoE overlap."""

    @staticmethod
    def is_monolithic() -> bool:
        return False


def _patch_routed_moe_overlap() -> None:
    """Enable Mistral 5's built-in `RoutedMoEOverlap` side stream for kaiLLM's `M5ExpertsMethod`.

    Mistral 5's shortcut MoE reads the pre-attention residual stream, making routed experts
    mathematically independent of `shared_experts` (and of `self_attn` during eager/prefill).
    Unlike FlashInfer CuTe-DSL experts, kaiLLM's GGUF/ITQ/CPU-offload experts use disjoint
    scratch buffers and have no swap-AB idle-warp hazard, so overlapping routed MoE on the
    side stream hides `shared_experts` (and attention in eager/prefill) behind CPU+VRAM MoE!
    """
    try:
        from vllm.models.mistral.mistral_large5.nvidia import routed_moe_overlap as rmo
    except ImportError:
        return

    orig_policy_for = getattr(rmo, "_policy_for", None)
    policy_cls = getattr(rmo, "_OverlapPolicy", None)
    overlap_cls = getattr(rmo, "RoutedMoEOverlap", None)
    if orig_policy_for is None or policy_cls is None or overlap_cls is None:
        return

    if not getattr(orig_policy_for, "_kaillm_mistral5", False):
        @wraps(orig_policy_for)
        def _kaillm_policy_for(experts_cls, moe_config):
            if (
                experts_cls is M5GGUFOverlapTag
                and os.environ.get("KAILLM_M5_ROUTED_OVERLAP", "1").strip().lower() not in ("0", "false", "no", "off")
                and int(getattr(moe_config, "tp_size", 1) or 1) == 1
            ):
                _mark_used(
                    "routed_moe_overlap_gguf",
                    "kaiLLM M5ExpertsMethod: enabled RoutedMoEOverlap side stream (overlaps shared_experts + mixer)",
                )
                return policy_cls(
                    side_all_reduce_max_tokens=0,
                    green_min_tokens=10**9,
                    clc_min_tokens=10**9,
                )
            return orig_policy_for(experts_cls, moe_config)

        _kaillm_policy_for._kaillm_mistral5 = True  # type: ignore[attr-defined]
        rmo._policy_for = _kaillm_policy_for

    orig_check = getattr(overlap_cls, "_check_experts", None)
    if orig_check is not None and not getattr(orig_check, "_kaillm_mistral5", False):
        @wraps(orig_check)
        def _kaillm_check_experts(self):
            quant_method = getattr(getattr(self, "runner", None), "_quant_method", None)
            if getattr(quant_method, "experts_cls", None) is M5GGUFOverlapTag:
                self.checked_experts = True
                return
            return orig_check(self)

        _kaillm_check_experts._kaillm_mistral5 = True  # type: ignore[attr-defined]
        overlap_cls._check_experts = _kaillm_check_experts

    # During large eager prefill (T > 32, GPU Tensor Cores + PCIe saturated), running routed MoE
    # and self_attn simultaneously on two streams creates SM/L2 contention; keep decode & CUDA
    # graphs overlapped on side_stream, and run large eager prefill single-stream on current_stream().
    orig_launch = getattr(overlap_cls, "_launch", None)
    if orig_launch is not None and not getattr(orig_launch, "_kaillm_mistral5", False):
        @wraps(orig_launch)
        def _kaillm_launch(self, shortcut, side_prologue, side_epilogue):
            import torch

            quant_method = getattr(getattr(self, "runner", None), "_quant_method", None)
            if (
                getattr(quant_method, "experts_cls", None) is M5GGUFOverlapTag
                and not torch.cuda.is_current_stream_capturing()
                and shortcut.shape[0] > 32
            ):
                orig_fs = self.fork_stream
                self.fork_stream = torch.cuda.current_stream(shortcut.device)
                try:
                    return orig_launch(self, shortcut, side_prologue, side_epilogue)
                finally:
                    self.fork_stream = orig_fs
            return orig_launch(self, shortcut, side_prologue, side_epilogue)

        _kaillm_launch._kaillm_mistral5 = True  # type: ignore[attr-defined]
        overlap_cls._launch = _kaillm_launch

    _mark(
        "routed_moe_overlap_gguf",
        "Mistral 5 GGUF routed experts overlap shared_experts (and eager/prefill mixer) via RoutedMoEOverlap side stream",
    )


PATCHES = (
    ("local_safetensors_listing", _patch_local_safetensors_listing, False),
    ("routed_experts_sm12x", _patch_routed_experts_route, True),
    ("ampere_dsa_indexer", _patch_ampere_dsa_indexer, False),
    ("routed_moe_overlap_gguf", _patch_routed_moe_overlap, False),
)


def install(force: bool = False) -> dict[str, str]:
    """Apply the Mistral 5 patches once per process; return what was applied.

    Patches marked as SM12x-only install their wrappers on every platform, but
    the wrappers change routing only when the current device is ``sm_12x``.
    """
    global _INSTALLED
    if _INSTALLED and not force:
        return dict(APPLIED)
    try:
        import vllm.models.mistral.mistral_large5  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "kaiLLM mistral5 needs Mistral's vLLM fork (vllm.models.mistral.mistral_large5); "
            f"install the pinned core first: {error}"
        ) from error
    for _name, patch, _sm12x_only in PATCHES:
        patch()
    _INSTALLED = True
    return dict(APPLIED)
