# SPDX-License-Identifier: Apache-2.0
"""Architecture identities for the explicitly enabled native YAQA backends.

This module does not allocate or initialize CUDA. Parent-process auto discovery
uses vLLM's platform capability query; workers validate the actual tensor device.

AMD GPUs (ROCm): the target is the GPU's gfx name (e.g. "gfx1100"), not a compute
capability; the same kernel sources build with hipcc (native/hip_toolchain.py).
RDNA 3 and later (gfx11xx, gfx12xx: 32-lane wavefronts, int8 dot products) are
supported; gfx1100 (Radeon RX 7900 XTX) is the tested one.  Auto discovery in a
process without a HIP context reads the amdgpu KFD topology.  Workers validate
their current device: the callers' compute capability does not name a ROCm
device, and vLLM places a single-GPU model on the current one.
"""

import os
import re

ENVIRONMENT = "VLLM_GGUF_YAQA_CUDA_ARCH"
SUPPORTED = ((7, 5), (8, 6), (12, 0), (12, 1))
_ROCM_TARGET = re.compile(r"gfx1[12][0-9a-f]{2}")
_LIBRARY_ARCHITECTURES = {}


def is_rocm_target(value):
    return isinstance(value, str) and _ROCM_TARGET.fullmatch(value) is not None


def _rocm_properties(device=None):
    """HIP's properties of a ROCm device (the current one by default), or None off ROCm."""
    import torch

    if not torch.version.hip:
        return None
    return torch.cuda.get_device_properties(torch.cuda.current_device() if device is None else device)


def rocm_device_target(device=None):
    """The gfx name of a ROCm device (feature suffixes such as ":xnack-" removed), or None off ROCm."""
    props = _rocm_properties(device)
    return None if props is None else props.gcnArchName.split(":", 1)[0]


def _rocm_auto_target():
    """Auto discovery on ROCm.  A process without a HIP context (the parent) reads the amdgpu KFD topology, as
    serving_policy.discover_capability does: the first device HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES selects by
    index, or device 0; ROCR_VISIBLE_DEVICES, when set, first picks and orders the KFD GPUs that HIP then numbers
    (indices; its UUID form is answered from a HIP context).  A process that has a context answers from its current
    device."""
    import torch

    if not torch.cuda.is_initialized():
        from . import rocm

        visible = os.getenv("HIP_VISIBLE_DEVICES") or os.getenv("CUDA_VISIBLE_DEVICES") or "0"
        first = visible.split(",", 1)[0].strip()
        index = int(first) if first.isdigit() else None
        rocr = os.getenv("ROCR_VISIBLE_DEVICES")
        if rocr and index is not None:
            physical = [p.strip() for p in rocr.split(",") if p.strip()]
            index = int(physical[index]) if all(p.isdigit() for p in physical) and index < len(physical) else None
        try:
            target = rocm.device_target(index) if index is not None else None
        except ValueError:
            target = None
        if target is not None:
            return target
    return rocm_device_target()


def parse_architecture(value):
    if is_rocm_target(value):
        return value
    if isinstance(value, str):
        normalized = value.lower().removeprefix("sm_").removeprefix("sm")
        values = {"75": (7, 5), "7.5": (7, 5), "86": (8, 6), "8.6": (8, 6),
                  "120": (12, 0), "12.0": (12, 0), "121": (12, 1), "12.1": (12, 1)}
        result = values.get(normalized)
    elif isinstance(value, (tuple, list)):
        result = tuple(value)
    else:
        result = None
    if result not in SUPPORTED:
        raise ValueError("Native YAQA requires an explicit SM75, SM86, SM120 or SM121 target "
                         "(or an RDNA gfx11xx / gfx12xx target on ROCm)")
    return result


def resolve_architecture(value=None):
    """Resolve a build target; explicit values support GPU-free compilation."""
    if value is not None:
        return parse_architecture(value)
    requested = os.getenv(ENVIRONMENT, "auto")
    if requested != "auto":
        return parse_architecture(requested)
    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        return parse_architecture(_rocm_auto_target())
    capability = current_platform.get_device_capability()
    if capability is None:
        raise RuntimeError(
            "Cannot discover native YAQA CUDA target; set "
            f"{ENVIRONMENT}=sm75, sm86, sm120 or sm121 for GPU-free build/configuration"
        )
    return parse_architecture(tuple(capability))


def _check_current_rocm_device(props, capability):
    """ROCm: the target is read from the current device (the capability tuple cannot name a gfx target: gfx1100
    reports 11.0), so a tensor's capability must be the current device's.  vLLM's workers make their own GPU current;
    a tensor on another, different GPU would otherwise get the current one's kernels."""
    if capability is not None and tuple(capability) != (props.major, props.minor):
        raise ValueError(f"ROCm: the tensor's device (capability {tuple(capability)}) is not the current device "
                         f"({props.gcnArchName}, {props.major}.{props.minor}); make it current first")


def device_architecture(capability):
    """Return the supported worker target; reject a conflicting explicit build."""
    props = _rocm_properties()
    if props is not None:   # ROCm reports gfx11xx as capability 11.x: the gfx name is the target
        if tuple(capability) != (props.major, props.minor):
            return None     # not the current device (the target comes from it), or a probe for another GPU
        rocm = props.gcnArchName.split(":", 1)[0]
        if not is_rocm_target(rocm):
            return None
        if getattr(props, "warp_size", 32) != 32:
            # the kernels are written for 32-lane warps: refuse a 64-lane device instead of computing garbage
            raise RuntimeError(f"kaiLLM's native kernels need 32-lane wavefronts; {rocm} runs "
                               f"{props.warp_size}-lane ones")
        requested = os.getenv(ENVIRONMENT, "auto")
        if requested != "auto" and parse_architecture(requested) != rocm:
            raise ValueError("Native build target differs from the ROCm device")
        return rocm
    actual = tuple(capability)
    if actual not in SUPPORTED:
        return None
    requested = os.getenv(ENVIRONMENT, "auto")
    if requested != "auto" and parse_architecture(requested) != actual:
        raise ValueError("Native YAQA build target differs from tensor GPU capability")
    return actual


def architecture_identity(value=None):
    target = resolve_architecture(value)
    if is_rocm_target(target):
        return {
            "compute_capability": None,
            "target": target,
            "offload_arch": f"--offload-arch={target}",
            "architecture_contract": "rdna-wave32-native-hip-v1",
        }
    major, minor = target
    number = f"{major}{minor}"
    return {
        "compute_capability": [major, minor],
        "target": "sm_" + number,
        "gencode": f"-gencode=arch=compute_{number},code=sm_{number}",
        "architecture_contract": (
            "sm75-native-YAQA-v1" if (major, minor) == (7, 5)
            else ("sm121-native-YAQA-v1" if (major, minor) == (12, 1)
                  else "explicit-sm86-sm120-native-YAQA-v1")
        ),
    }


def bind_library_architecture(key, architecture):
    target = parse_architecture(architecture)
    previous = _LIBRARY_ARCHITECTURES.setdefault(key, target)
    if previous != target:
        raise ValueError(
            "Native YAQA library key is already bound to another GPU target"
        )


def validate_library_device(key, capability):
    target = _LIBRARY_ARCHITECTURES.get(key)
    if target is None:
        raise RuntimeError("Native YAQA library must load before graph capture")
    if is_rocm_target(target):
        props = _rocm_properties()
        _check_current_rocm_device(props, capability)
        actual = props.gcnArchName.split(":", 1)[0]
    else:
        actual = tuple(capability)
    if actual != target:
        raise ValueError(
            "Native YAQA library target differs from tensor GPU capability"
        )
