# SPDX-License-Identifier: Apache-2.0
"""The expert compensators' one-launch kernel with Qwen4's MoE block output in its last stage, for AMD RDNA GPUs
(native/kernels/inkling_comp_rdna.cu).

Qwen4's MoE block at one token ends with: the routed experts' float32 output y, the compensators (comp.py's K12:
y + c, reading a float32 copy of the hidden state), then out = bf16(y + c) + sigmoid(gate) * shared in BF16.
fused_shexp() runs K12 on the BF16 hidden state itself and writes that BF16 output from its last stage: the same bits,
one copy and one launch fewer a layer.  KAILLM_QWEN4_COMP_SHEXP_RDNA=0 keeps the separate launches.
"""

from __future__ import annotations

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from . import blackwell, comp

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_comp_rdna.cu"
BUILD_CONTRACT = "sm86-inkling-comp-rdna-v1"

_LIBRARIES: dict[str, ctypes.CDLL] = {}


def enabled(device) -> bool:
    return blackwell.is_rocm_rdna(device) and os.getenv("KAILLM_QWEN4_COMP_SHEXP_RDNA", "1") != "0"


@lru_cache(maxsize=4)
def _build(architecture=None):
    from ..quantization.yaqa_cuda import build_cuda_library

    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_comp_rdna", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    from ..native.cuda_architecture import bind_library_architecture, device_architecture

    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None or not torch.version.hip:
        raise RuntimeError("inkling_comp_rdna kernels require an AMD GPU on ROCm")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        p, i, q = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        lib.inkling_comp_fused_shexp_rdna.argtypes = [p, q, p, q, p, p, i, i, i, i, p, i, i, p, i, p, q, p, q, p, p]
        lib.inkling_comp_fused_shexp_rdna.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def fused_shexp(c: "comp.LayerCompensator", y: torch.Tensor, h: torch.Tensor, pass_index: int, gate: torch.Tensor,
                shared: torch.Tensor) -> torch.Tensor | None:
    """bf16(y + compensators(h)) + sigmoid(gate) * shared for one token: y [1, D] float32 (the routed experts'
    output), h [1, D] BF16 (the block's input), gate [1, 1] and shared [1, D] BF16 -> [1, D] BF16.  None when the
    kernel does not take these tensors or its grid does not fit the device (the caller then runs the compensators and
    the epilogue as before)."""
    T, D = y.shape
    if (T != 1 or not comp.KERNEL or not comp.FUSED or c._kernels is False or D != c.D or h.shape != y.shape
            or y.dtype != torch.float32 or h.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16
            or shared.dtype != torch.bfloat16 or shared.shape != y.shape or gate.numel() != 1
            or h.stride(1) != 1 or y.stride(1) != 1 or shared.stride(1) != 1
            or D % 8 or c.r % 8 or c.rp % 8 or c.w2.shape[1] % 8 or h.data_ptr() % 16):
        return None
    dev = y.device
    z = torch.empty(1, c.r + c.rp, dtype=torch.float32, device=dev)
    out = torch.empty(1, D, dtype=torch.bfloat16, device=dev)
    code = library(dev).inkling_comp_fused_shexp_rdna(
        h.data_ptr(), h.stride(0), y.data_ptr(), y.stride(0), c.w1.data_ptr(), c.w2.data_ptr(), c.w2.shape[1], c.r,
        c.rp, pass_index * c.rp, z.data_ptr(), 1, D, c.barrier.data_ptr(), comp.FUSED_MAX_BLOCKS,
        gate.data_ptr(), gate.stride(0), shared.data_ptr(), shared.stride(0), out.data_ptr(),
        torch.cuda.current_stream(dev).cuda_stream)
    if code == -1:
        return None
    if code:
        raise RuntimeError(f"inkling_comp_fused_shexp_rdna failed with HIP error {code}")
    return out
