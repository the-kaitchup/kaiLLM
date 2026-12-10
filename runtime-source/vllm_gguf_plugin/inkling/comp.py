# SPDX-License-Identifier: Apache-2.0
"""Dense MoE compensators of an Inkling GGUF (`kaillm.inkling.comp.version` = 1, docs/p5v2-kaillm.md).

Small trained tensors added to the routed experts' output of a layer visit, before ffn_post_conv (definition:
itq-forge research-D/itqd/s6c.py, class Comp):

    shared residual, every layer L:              y += B_L silu(A_L h)          A_L [r, D], B_L [D, r]
    pass adapters, loop layers L, loop pass p:   y += PB_Lp (PA_Lp h)          PA_Lp [rp, D], PB_Lp [D, rp]

h = the float32 ffn_norm output (the router's input, not its model-dtype rounding); y = the experts' float32 output
(after the routing weights); float32 math on the BF16 values of the file.  The pass index of a layer outside the
loop is 0 and it has no pass adapters.

Run time: the BF16 values stay BF16 on the device (the file's bytes, concatenated per layer: no float32 copy).  Up
to KERNEL_MAX_T tokens per call (decode) the kernels of native/kernels/inkling_comp.cu: K1 = [A; PA_p] h with SiLU
on the shared rows, then K2 = y + [B | PB_p] z (opt-in, KAILLM_INKLING_COMP_FUSED=1: ONE launch per layer visit, K12,
the two stages around a device-side barrier, the same bits as K1 then K2); above it (prefill) and on the CPU two
float32 matmuls on the widened values.  Same sum, float32 summation order differs between the kernels and the matmuls.
The model (models/inkling2_loop.py) adds the compensators to the experts' output: y = comp(y, h, pass_index).

GGUF (PyTorch [out, in] order; GGUF ne reversed), all BF16:
    blk.{L}.ffn_comp_a.weight [r, D], blk.{L}.ffn_comp_b.weight [D, r]            every layer (when rank > 0)
    blk.{L}.ffn_pass_a.weight [P, rp, D], blk.{L}.ffn_pass_b.weight [P, D, rp]    loop layers (when pass_rank > 0)
metadata (UINT32): kaillm.inkling.comp.version = 1, kaillm.inkling.comp.rank = r, kaillm.inkling.comp.pass_rank = rp.
A file without the version key has no compensators: no tensor is read, nothing is attached to the layers and the
forward is the one of a build without this module.  A file whose tensors and metadata disagree does not load.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F

VERSION = 1
KEY_VERSION = "kaillm.inkling.comp.version"
KEY_RANK = "kaillm.inkling.comp.rank"
KEY_PASS_RANK = "kaillm.inkling.comp.pass_rank"
_NAME = re.compile(r"blk\.(\d+)\.ffn_(comp|pass)_(a|b)\.weight$")
BF16 = 30                                   # GGML type


def is_comp_tensor(name: str) -> bool:
    return _NAME.match(name) is not None


def tensor_names(n_layer: int, loop_start: int, loop_end: int, rank: int, pass_rank: int) -> list:
    """The compensator tensors of a file, in file order: per layer comp_a, comp_b, then (loop layers) pass_a, pass_b."""
    out = []
    for il in range(n_layer):
        if rank > 0:
            out += [f"blk.{il}.ffn_comp_a.weight", f"blk.{il}.ffn_comp_b.weight"]
        if pass_rank > 0 and loop_start <= il < loop_end:
            out += [f"blk.{il}.ffn_pass_a.weight", f"blk.{il}.ffn_pass_b.weight"]
    return out


def expected_shapes(hidden: int, n_layer: int, loop_start: int, loop_end: int, passes: int, rank: int,
                    pass_rank: int) -> dict:
    """name -> shape (PyTorch order) of every compensator tensor the metadata announces."""
    out = {}
    for name in tensor_names(n_layer, loop_start, loop_end, rank, pass_rank):
        kind, side = _NAME.match(name).group(2, 3)
        if kind == "comp":
            out[name] = (rank, hidden) if side == "a" else (hidden, rank)
        else:
            out[name] = (passes, pass_rank, hidden) if side == "a" else (passes, hidden, pass_rank)
    return out


def _u32(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    v = f.contents()
    try:
        ok = not isinstance(v, (bool, str, bytes, float)) and int(v) == v and int(v) >= 0
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"{key} must be an unsigned integer")
    return int(v)


def read_compensators(paths, hidden: int, n_layer: int, loop_start: int, loop_end: int, passes: int):
    """{layer: {"a", "b", "pa", "pb"}} (CPU BF16 tensors, PyTorch order; absent families missing) of the GGUF shards,
    or None for a file without compensators.  Raises on any mismatch between the metadata and the tensors."""
    import numpy as np
    from ..weight_utils import open_gguf_reader

    readers = [open_gguf_reader(p) for p in paths]
    found = {t.name: t for r in readers for t in r.tensors if is_comp_tensor(t.name)}
    version = next((v for v in (_u32(r, KEY_VERSION) for r in readers) if v is not None), None)
    if version is None:
        if found:
            raise ValueError(f"compensator tensors without {KEY_VERSION}: {sorted(found)[:4]}")
        return None
    if version != VERSION:
        raise ValueError(f"unsupported {KEY_VERSION} {version} (this build reads version {VERSION})")
    rank = next((v for v in (_u32(r, KEY_RANK) for r in readers) if v is not None), None)
    pass_rank = next((v for v in (_u32(r, KEY_PASS_RANK) for r in readers) if v is not None), None)
    if rank is None or pass_rank is None:
        raise ValueError(f"{KEY_VERSION} needs {KEY_RANK} and {KEY_PASS_RANK}")
    want = expected_shapes(hidden, n_layer, loop_start, loop_end, passes, rank, pass_rank)
    if set(want) != set(found):
        missing, extra = sorted(set(want) - set(found)), sorted(set(found) - set(want))
        raise ValueError(f"compensator tensors do not match rank {rank} / pass_rank {pass_rank}: missing "
                         f"{missing[:4]} ({len(missing)}), unexpected {extra[:4]} ({len(extra)})")
    out: dict = {}
    for name, shape in want.items():
        t = found[name]
        if int(t.tensor_type) != BF16:
            raise ValueError(f"{name}: compensators are stored BF16, not GGML type {int(t.tensor_type)}")
        got = tuple(reversed([int(x) for x in t.shape]))
        if got != shape:
            raise ValueError(f"{name}: shape {got}, expected {shape}")
        raw = np.array(t.data, copy=True).view(np.uint16).reshape(shape)
        value = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)
        if not bool(torch.isfinite(value.float()).all()):
            raise ValueError(f"{name}: non-finite values")
        il, kind, side = _NAME.match(name).group(1, 2, 3)
        out.setdefault(int(il), {})[("" if kind == "comp" else "p") + side] = value
    return out


# decode-size batches run the CUDA kernels of native/kernels/inkling_comp.cu; above KERNEL_MAX_T tokens (prefill) and
# on the CPU the same sum runs as torch matmuls (cuBLAS).  KAILLM_INKLING_COMP_KERNEL=0: the matmul path for every size.
KERNEL = os.environ.get("KAILLM_INKLING_COMP_KERNEL", "1") == "1"
KERNEL_MAX_T = int(os.environ.get("KAILLM_INKLING_COMP_KERNEL_T", "64"))
KERNEL_ROWS = int(os.environ.get("KAILLM_INKLING_COMP_ROWS", "0"))       # K1 rows per warp (0: the kernel's choice)
# The default is K1 then K2 (the runtime the acceptance tests ran).  Opt-in, KAILLM_INKLING_COMP_FUSED=1: one launch
# per visit (K12: both stages + a device-side barrier, same bits) for batches of at most KAILLM_INKLING_COMP_FUSED_T
# tokens (default 1: in the model K12 costs 4.7 us per visit at 1 token against 6.8 for K1 + K2, but 12.5 against
# 10.7 at 8 tokens; docs/p5v2-kaillm.md) while its grid fits the device's SMs.  KAILLM_INKLING_COMP_FUSED_BLOCKS: a
# lower cap on the grid (0: none).
# AMD ROCm: K12 by default (Qwen4 on the 7900 XTX: 76.8 -> 77.4 tok/s at one request, the same bits).
FUSED = os.environ.get("KAILLM_INKLING_COMP_FUSED", "1" if torch.version.hip else "0") == "1"
FUSED_MAX_T = int(os.environ.get("KAILLM_INKLING_COMP_FUSED_T", "1"))
FUSED_MAX_BLOCKS = int(os.environ.get("KAILLM_INKLING_COMP_FUSED_BLOCKS", "0"))
# Overlap mode (KAILLM_INKLING_COMP_OVERLAP; branch inkling-p5v2): the two stages are launched inside the experts'
# kernel sequence, z = act(W1 h) right after the gate_up GEMV and c = W2 z right after the down GEMV, and the experts'
# output gets one float32 add (y + c); with the GEMV's dependent-launch trigger on, both stages run WHILE the GEMVs run.
# The sums and their order are the kernels' (same bits as K1 + K2 and K12).  This build's expert paths have no
# compensator hooks and its ITQ GEMVs no trigger, so the model never calls around() / overlap(): the switch has no
# effect at run time (load_compensators says so).  _Visit, overlap() and the early kernels stay for the kernel tests
# (tests/gpu/test_inkling_comp_kernels.py) and for a later port to the expert paths.
OVERLAP = os.environ.get("KAILLM_INKLING_COMP_OVERLAP", "0") == "1"
# the early first stage's blocks: 0 = one token per block, no shared memory (fits an SM beside the GEMV's blocks);
# 1 = the standard kernel's blocks (up to 8 tokens per block, h rows in shared memory)
EARLY_TILING = int(os.environ.get("KAILLM_INKLING_COMP_EARLY_TILING", "0"))
SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_comp.cu"
BUILD_CONTRACT = "sm86-inkling-comp-v2-in-out-fused-early2-bf16-f32"
_LIBRARIES: dict = {}


def build(architecture=None):
    """Build (or find in the content-addressed cache) the compensator kernel library; no CUDA context needed."""
    from ..quantization.yaqa_cuda import build_cuda_library
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_comp", architecture=architecture)


def library(device):
    """The kernel library for a CUDA device (built on first use, one handle per device)."""
    lib = _LIBRARIES.get(device)
    if lib is None:
        import ctypes
        import json

        from ..native.cuda_architecture import bind_library_architecture, device_architecture
        architecture = device_architecture(torch.cuda.get_device_capability(device))
        if architecture is None:
            raise RuntimeError("the compensator kernels need a supported CUDA architecture")
        identity = build(architecture)
        bind_library_architecture(json.dumps(identity, sort_keys=True), architecture)
        lib = ctypes.CDLL(identity["library"])
        p, i, q = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        lib.inkling_comp_in.argtypes = [p, q, i, i, p, i, i, i, p, i, p]
        lib.inkling_comp_in.restype = i
        lib.inkling_comp_out.argtypes = [p, q, p, p, i, i, i, i, p, q, i, i, p]
        lib.inkling_comp_out.restype = i
        lib.inkling_comp_fused.argtypes = [p, q, p, q, p, p, i, i, i, i, p, p, q, i, i, p, i, p]
        lib.inkling_comp_fused.restype = i
        lib.inkling_comp_in_early.argtypes = [p, q, i, i, p, i, i, i, p, i, p]
        lib.inkling_comp_in_early.restype = i
        lib.inkling_comp_out_early.argtypes = [p, p, i, i, i, i, p, q, i, i, p]
        lib.inkling_comp_out_early.restype = i
        _LIBRARIES[device] = lib
    return lib


class _Visit:
    """One layer visit in overlap mode: the experts call after_gate_up() / after_down() right after the launch of each
    ITQ decode GEMV (inkling/moe.py, inkling/itq_moe.py); finish(y) returns the experts' output plus the compensators.
    A hook that is not called (experts that are not ITQ, a path without the decode GEMV) leaves its stage to finish()."""

    __slots__ = ("comp", "h", "pass_index", "z", "c", "stage")

    def __init__(self, comp, h, pass_index):
        self.comp, self.h, self.pass_index = comp, h, pass_index
        # allocated BEFORE the experts launch anything: no buffer of their kernel sequence can alias these two, so the
        # early kernels may write them while an expert GEMV is still running
        self.z = torch.empty(h.shape[0], comp.r + comp.rp, dtype=torch.float32, device=h.device)
        self.c = torch.empty(h.shape[0], comp.D, dtype=torch.float32, device=h.device)
        self.stage = 0                         # 1: z launched (K1 early); 2: c launched too (K2 early)

    def _args(self):
        comp, h = self.comp, self.h
        return comp, h, library(h.device), torch.cuda.current_stream(h.device).cuda_stream, self.pass_index * comp.rp

    def after_gate_up(self):
        if self.stage != 0:
            return
        comp, h, lib, stream, poff = self._args()
        code = lib.inkling_comp_in_early(h.data_ptr(), h.stride(0), h.shape[0], comp.D, comp.w1.data_ptr(), comp.r,
                                         comp.rp, poff, self.z.data_ptr(), EARLY_TILING, stream)
        if code == 0:
            self.stage = 1
        elif code != -1:
            raise RuntimeError(f"inkling_comp_in_early launch failed with CUDA error {code}")

    def after_down(self):
        if self.stage != 1:
            return
        comp, h, lib, stream, poff = self._args()
        code = lib.inkling_comp_out_early(self.z.data_ptr(), comp.w2.data_ptr(), comp.w2.shape[1], comp.r, comp.rp, poff,
                                          self.c.data_ptr(), comp.D, h.shape[0], comp.D, stream)
        if code == 0:
            self.stage = 2
        elif code != -1:
            raise RuntimeError(f"inkling_comp_out_early launch failed with CUDA error {code}")

    def finish(self, y: torch.Tensor) -> torch.Tensor:
        if self.stage == 0:                    # no hook was called: the standard path, on the experts' own output
            return self.comp(y, self.h, self.pass_index)
        comp, h, lib, stream, poff = self._args()
        if y.dtype != torch.float32 or y.shape != h.shape or y.stride(1) != 1:
            y = y.float().contiguous()
        if self.stage == 2:
            return y + self.c                  # float32: K2's out = y + (shared + pass)
        if self.stage == 1:                    # z is there, the second stage was not launched: K2 (it waits first)
            out = torch.empty_like(self.c)
            code = lib.inkling_comp_out(y.data_ptr(), y.stride(0), self.z.data_ptr(), comp.w2.data_ptr(),
                                        comp.w2.shape[1], comp.r, comp.rp, poff, out.data_ptr(), comp.D, h.shape[0],
                                        comp.D, stream)
            if code == -1:                     # K2 does not take these tensors: the standard path from scratch
                return comp(y, h, self.pass_index)
            if code:
                raise RuntimeError(f"inkling_comp_out launch failed with CUDA error {code}")
            return out
        raise RuntimeError(f"compensator visit in stage {self.stage}")


class LayerCompensator:
    """The compensators of one physical layer.  On the device the file's BF16 values, nothing else (no float32 copy):
        w1 [r + P rp, D] = [A; PA_0; ...; PA_{P-1}]        w2 [D, r + P rp] = [B | PB_0 | ... | PB_{P-1}]
    (P rp = 0 for a layer without pass adapters)."""

    def __init__(self, parts: dict, device):
        a, b, pa, pb = parts.get("a"), parts.get("b"), parts.get("pa"), parts.get("pb")
        if (a is None) != (b is None) or (pa is None) != (pb is None) or (a is None and pa is None):
            raise ValueError("a compensator needs both of its factors")
        self.D = int((a if a is not None else pa).shape[-1])
        self.r = 0 if a is None else int(a.shape[0])
        self.P, self.rp = (0, 0) if pa is None else (int(pa.shape[0]), int(pa.shape[1]))
        w1, w2 = [], []
        if a is not None:
            w1.append(a)
            w2.append(b)
        if pa is not None:
            w1.append(pa.reshape(self.P * self.rp, self.D))
            w2.append(pb.permute(1, 0, 2).reshape(self.D, self.P * self.rp))
        self.w1 = torch.cat(w1, 0).to(torch.bfloat16).contiguous().to(device)
        self.w2 = torch.cat(w2, 1).to(torch.bfloat16).contiguous().to(device)
        self.keep = None                       # [P, P rp] float32: 1 on the columns of pass p (the matmul path)
        if self.P > 1:
            keep = torch.zeros(self.P, self.P * self.rp)
            for p in range(self.P):
                keep[p, p * self.rp:(p + 1) * self.rp] = 1.0
            self.keep = keep.to(device)
        self._kernels = None                   # None: not tried yet; False: the kernels refused these shapes
        self.barrier = torch.zeros(1, dtype=torch.int32, device=device)      # K12's barrier word (device side only)

    # the file's tensors as views of the device layout (tests, checks)
    @property
    def a(self):
        return self.w1[:self.r] if self.r else None

    @property
    def b(self):
        return self.w2[:, :self.r] if self.r else None

    @property
    def pa(self):
        return self.w1[self.r:].reshape(self.P, self.rp, self.D) if self.rp else None

    @property
    def pb(self):
        return self.w2[:, self.r:].reshape(self.D, self.P, self.rp).permute(1, 0, 2) if self.rp else None

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.w1, self.w2, self.keep) if t is not None)

    def _z(self, h: torch.Tensor, pass_index: int) -> torch.Tensor:
        """[T, r + P rp] float32: SiLU(A h) | PA_p h in the columns of pass p, zeros in the other passes' columns."""
        z = torch.mm(h.float(), self.w1.float().t())
        if self.r:
            F.silu(z[:, :self.r], inplace=True)
        if self.keep is not None:
            z[:, self.r:].mul_(self.keep[pass_index])
        return z

    def delta(self, h: torch.Tensor, pass_index: int) -> torch.Tensor:
        """B silu(A h) + PB_p (PA_p h) for h [T, D] -> float32 [T, D] (the matmul path: two float32 products on the
        exactly widened BF16 values)."""
        return torch.mm(self._z(h, pass_index), self.w2.float().t())

    def _run_kernels(self, y, h, pass_index):
        """The kernels (K12, or K1 then K2); None when they do not take these tensors (the caller then runs the
        matmul path)."""
        T, D = h.shape
        if (h.dtype != torch.float32 or y.dtype != torch.float32 or D != self.D or h.stride(1) != 1 or y.stride(1) != 1
                or y.shape != h.shape or D % 8 or self.r % 8 or self.rp % 8 or self.w2.shape[1] % 8):
            return None                      # the kernels read 8 BF16 values per load
        lib = library(h.device)
        stream = torch.cuda.current_stream(h.device).cuda_stream
        z = torch.empty(T, self.r + self.rp, dtype=torch.float32, device=h.device)
        out = torch.empty(T, D, dtype=torch.float32, device=h.device)
        poff = pass_index * self.rp
        if FUSED and T <= FUSED_MAX_T:         # one launch; -1: the grid does not fit this device (then K1 + K2)
            code = lib.inkling_comp_fused(h.data_ptr(), h.stride(0), y.data_ptr(), y.stride(0), self.w1.data_ptr(),
                                          self.w2.data_ptr(), self.w2.shape[1], self.r, self.rp, poff, z.data_ptr(),
                                          out.data_ptr(), D, T, D, self.barrier.data_ptr(), FUSED_MAX_BLOCKS, stream)
            if code == 0:
                return out
            if code != -1:
                raise RuntimeError(f"inkling_comp_fused launch failed with CUDA error {code}")
        code = lib.inkling_comp_in(h.data_ptr(), h.stride(0), T, D, self.w1.data_ptr(), self.r, self.rp, poff,
                                   z.data_ptr(), KERNEL_ROWS, stream)
        if code == -1:
            return None
        if code:
            raise RuntimeError(f"inkling_comp_in launch failed with CUDA error {code}")
        code = lib.inkling_comp_out(y.data_ptr(), y.stride(0), z.data_ptr(), self.w2.data_ptr(), self.w2.shape[1],
                                    self.r, self.rp, poff, out.data_ptr(), D, T, D, stream)
        if code == -1:
            return None
        if code:
            raise RuntimeError(f"inkling_comp_out launch failed with CUDA error {code}")
        return out

    def __call__(self, y: torch.Tensor, h: torch.Tensor, pass_index: int) -> torch.Tensor:
        """The experts' output y [T, D] (float32) plus the compensators of this visit."""
        if h.is_cuda and KERNEL and self._kernels is not False and h.shape[0] <= KERNEL_MAX_T:
            out = self._run_kernels(y, h, pass_index)
            if out is not None:
                return out
            self._kernels = False
        return torch.addmm(y.float(), self._z(h, pass_index), self.w2.float().t())

    def overlap(self, h: torch.Tensor, pass_index: int):
        """The visit object of the overlap mode (hooks for the experts + finish), or None when the mode is off or the
        kernels do not take this call (then: experts first, __call__ after)."""
        T, D = h.shape
        if not (OVERLAP and KERNEL and h.is_cuda and self._kernels is not False and T <= KERNEL_MAX_T):
            return None
        if (h.dtype != torch.float32 or D != self.D or h.stride(1) != 1 or D % 8 or self.r % 8 or self.rp % 8
                or self.w2.shape[1] % 8):
            return None
        return _Visit(self, h, pass_index)

    def around(self, experts, x, ids, weights, pass_index, out_dtype, h: torch.Tensor) -> torch.Tensor:
        """experts(x, ids, weights, pass_index, out_dtype) plus this visit's compensators (h: the float32 ffn_norm
        output).  The overlap mode's entry point (branch inkling-p5v2's layer calls it; experts that take hooks=).
        This build's layer calls the experts, then __call__."""
        visit = self.overlap(h, pass_index)
        if visit is None:
            return self(experts(x, ids, weights, pass_index, out_dtype), h, pass_index)
        return visit.finish(experts(x, ids, weights, pass_index, out_dtype, hooks=visit))


def load_compensators(model, device) -> int:
    """Attach a LayerCompensator to every layer of a model whose GGUF has compensators (layer.comp, None otherwise).
    Returns the number of layers with one."""
    c = model.config
    parts = read_compensators(getattr(model, "gguf_paths", []), c.hidden_size, c.num_hidden_layers, c.loop_start,
                              c.loop_end, c.loop_count)
    if not parts:
        return 0
    if os.environ.get("KAILLM_INKLING_COMP_DISABLE") == "1":
        # measurements only (the speed of the same file with and without its compensators): the file is validated
        # as usual, then runs WITHOUT them; its outputs are then not the model's
        import logging
        logging.getLogger(__name__).warning("KAILLM_INKLING_COMP_DISABLE=1: the file's %d compensators are ignored",
                                            len(parts))
        return 0
    layers = model.model.layers
    for il, p in parts.items():
        if ("pa" in p) and not (c.loop_start <= il < c.loop_end):
            raise ValueError(f"layer {il}: pass adapters outside the loop layers")
        layers[il].comp = LayerCompensator(p, device)
    if OVERLAP:
        import logging
        logging.getLogger(__name__).warning(
            "KAILLM_INKLING_COMP_OVERLAP=1 has no effect in this build: the compensators run after the experts (K1 "
            "then K2; the overlap mode's expert hooks and GEMV trigger exist on branch inkling-p5v2 only)")
    return len(parts)


def reference_delta(h: torch.Tensor, a, b, pa, pb, pass_index: int, dtype=torch.float64) -> torch.Tensor:
    """The same sum from the definition, in `dtype` (tests): B silu(A h) + PB_p (PA_p h)."""
    x = h.to(dtype)
    y = torch.zeros(x.shape[0], x.shape[1], dtype=dtype, device=x.device)
    if a is not None:
        z = x @ a.to(dtype).t()
        y = y + (z * torch.sigmoid(z)) @ b.to(dtype).t()
    if pa is not None:
        y = y + (x @ pa[pass_index].to(dtype).t()) @ pb[pass_index].to(dtype).t()
    return y
