# SPDX-License-Identifier: Apache-2.0
"""Idempotent runtime patches that run Mistral 5 on consumer/workstation Blackwell.

Mistral's vLLM fork (``vllm.models.mistral.mistral_large5``) gates its kernels to
SM90 (Hopper) and SM100 (datacenter Blackwell). On ``sm_120``/``sm_121`` the
stock fork fails while building the model. These patches keep every model
computation of the fork and only change kernel *routing* on the 12.x family:

1. ``fp8_scales._read_tensor_names`` lists local checkpoints without the
   optional Run:ai streamer (the model card says single-GPU installs can omit
   ``[runai]``, but the fork still imports it for local directories).
2. Routed MXFP4 experts use the fork's Hopper route (``moe_backend=humming`` and
   ``Mxfp4MoEMethod`` for packed checkpoints, the Hopper online method for BF16
   trainer checkpoints) instead of the SM100-only FlashInfer CuTe DSL kernel.
   Humming ships native ``sm_120`` block-scaled MMA kernels.
3. ``MISTRAL_SPARSE_MQA`` accepts compute capability 12.x and therefore runs the
   fork's Triton sparse-MQA kernels (the same ones Hopper uses).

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
from typing import Any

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


def _device_major() -> int | None:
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
    if major is None:
        try:
            major = int(capability[0])
        except Exception:
            return None
    return int(major)


def is_sm12x() -> bool:
    return _device_major() == _SM12X_MAJOR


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


def _patch_sparse_mqa_capability() -> None:
    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa

    backend = sparse_mqa.MistralSparseMQABackend
    current = backend.__dict__.get("supports_compute_capability")
    if getattr(getattr(current, "__func__", None), "_kaillm_mistral5", False):
        return
    original = backend.supports_compute_capability

    def supports_compute_capability(cls, capability: Any) -> bool:
        if getattr(capability, "major", None) == _SM12X_MAJOR:
            minor = getattr(capability, "minor", "x")
            _mark_used("sparse_mqa_sm12x", f"MISTRAL_SPARSE_MQA admitted on sm_{_SM12X_MAJOR}{minor} (Triton sparse-MQA kernels)")
            return True
        return original(capability)

    supports_compute_capability._kaillm_mistral5 = True  # type: ignore[attr-defined]
    backend.supports_compute_capability = classmethod(supports_compute_capability)
    _mark("sparse_mqa_sm12x", "MISTRAL_SPARSE_MQA admits compute capability 12.x (Triton sparse-MQA kernels)")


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


PATCHES = (
    ("local_safetensors_listing", _patch_local_safetensors_listing, False),
    ("sparse_mqa_sm12x", _patch_sparse_mqa_capability, True),
    ("routed_experts_sm12x", _patch_routed_experts_route, True),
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
