# SPDX-License-Identifier: Apache-2.0
"""ITQ MoE kernels for AMD RDNA 3 GPUs (native/kernels/inkling_itq_moe_rdna.cu, built with hipcc).

Prompts: the routed experts' GEMM fused with the trellis decode on WMMA (itq_moe_wmma), for the BF16 prefill mode.
The rows routed to one expert are grouped into segments by two Triton launches (moe_segments).
Decode: the split-K GEMV with the codebooks read from global memory (itq_moe_gemv_rdna)."""

from __future__ import annotations

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from . import blackwell

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_itq_moe_rdna.cu"
BUILD_CONTRACT = "sm86-inkling-itq-moe-rdna-v2"

_LIBRARIES: dict[str, ctypes.CDLL] = {}


def enabled(device) -> bool:
    """An AMD RDNA GPU on ROCm, unless KAILLM_ITQ_RDNA=0."""
    return blackwell.is_rocm_rdna(device) and os.getenv("KAILLM_ITQ_RDNA", "1") != "0"


@lru_cache(maxsize=4)
def _build(architecture=None):
    from ..quantization.yaqa_cuda import build_cuda_library

    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_itq_moe_rdna", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    from ..native.cuda_architecture import bind_library_architecture, device_architecture

    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None or not torch.version.hip:
        raise RuntimeError("inkling_itq_moe_rdna kernels require an AMD GPU on ROCm")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.itq_moe_wmma.argtypes = [p, p, p, p, p, p, p, i, i, p, p, i, p, i, i, p]
        lib.itq_moe_wmma.restype = i
        lib.itq_moe_wmma_segment_rows.argtypes = []
        lib.itq_moe_wmma_segment_rows.restype = i
        lib.segment_rows = int(lib.itq_moe_wmma_segment_rows())
        lib.itq_moe_wmma_small.argtypes = [p, p, p, p, p, p, p, i, i, p, p, i, p, i, i, p]
        lib.itq_moe_wmma_small.restype = i
        lib.itq_moe_wmma_small_segment_rows.argtypes = []
        lib.itq_moe_wmma_small_segment_rows.restype = i
        lib.small_segment_rows = int(lib.itq_moe_wmma_small_segment_rows())
        lib.itq_moe_gemv_rdna.argtypes = [p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, i, i, i, p]
        lib.itq_moe_gemv_rdna.restype = i
        lib.itq_moe_gemv_rdna_lds.argtypes = [p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, i, i, i, p]
        lib.itq_moe_gemv_rdna_persist.argtypes = [p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, i, i, i, p]
        lib.itq_moe_gemv_rdna_persist.restype = i
        lib.itq_moe_gemv_rdna_lds.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _split_k(R: int, n: int) -> int:
    """Waves per work item of the decode GEMV: the layouts inkling_itq_moe_fast picks on NVIDIA GPUs at each row count
    (sk4 / sk2 up to 8 routed rows, one wave per item above), so the sums and their order are the same.
    KAILLM_ITQ_RDNA_SK ("gate_up,down" or one value) overrides it for measurements."""
    env = os.getenv("KAILLM_ITQ_RDNA_SK")
    if env:
        parts = [int(v) for v in env.split(",")]
        return parts[0] if n >= 2304 or len(parts) == 1 else parts[1]
    if R <= 8:
        return 4 if (R <= 6 and n >= 1152) else 2
    return 1


def _lds_gemv_enabled() -> bool:
    """Single-table 8-wave LDS decode GEMV on RDNA 3: KAILLM_ITQ_RDNA_LDS=1 (off by default: on the 7900 XTX it was
    slower than the global-table 4-wave GEMV, 87.5 -> 86.5 tok/s plain and +0.7 ms a token with one draft)."""
    return os.getenv("KAILLM_ITQ_RDNA_LDS", "0") != "0"


def _direct_tile_loads() -> int:
    """How a lane gets the tile words its row needs (KAILLM_ITQ_RDNA_DIRECT), the same bits in every mode.  6 (the
    default): V4 experts gather them from other lanes through shuffles, V2 experts load them themselves and look their
    steps up in a shared-memory copy of the V2 codebook (2-8 % faster a call than 1 on the 7900 XTX).  1: every lane
    loads its own words, with that shared-memory codebook unless KAILLM_ITQ_RDNA_T2LDS=0 or a prefetch depth is set.
    0: shuffles, codebooks in global memory.  For measurements: 3 (shuffles + the shared-memory codebook), 4 / 5 (the
    pair layout with 4 / 2 pairs loaded ahead)."""
    direct = os.getenv("KAILLM_ITQ_RDNA_DIRECT", "6")
    if direct == "0":
        return 0
    if direct in ("3", "4", "5", "6"):
        if direct == "6" and (os.getenv("KAILLM_ITQ_RDNA_T2LDS", "1") == "0" or _prefetch() != 0):
            return 1   # the switches of mode 1 keep their meaning
        return int(direct)
    return 2 if (os.getenv("KAILLM_ITQ_RDNA_T2LDS", "1") != "0" and _prefetch() == 0) else 1


def _prefetch() -> int:
    """Column-tile pairs a wave loads ahead in the direct GEMV: KAILLM_ITQ_RDNA_PF=1|2|4 for measurements, 0 (the
    default): 4 for one wave a work item on n >= 2304, else 2."""
    v = os.getenv("KAILLM_ITQ_RDNA_PF", "0")
    return int(v) if v in ("1", "2", "4") else 0


def _persist_wgs() -> int:
    """Workgroups a compute unit for the persistent-grid GEMV with the codebooks in shared memory
    (KAILLM_ITQ_RDNA_PERSIST=1, workgroups a CU KAILLM_ITQ_RDNA_PERSIST_WGS=1|2); 0: off."""
    if os.getenv("KAILLM_ITQ_RDNA_PERSIST", "0") == "0":
        return 0
    v = os.getenv("KAILLM_ITQ_RDNA_PERSIST_WGS", "1")
    return int(v) if v in ("1", "2", "3", "4") else 1


def decode_gemv(stage, xq, xs, rows_act: int, ids32, R: int, act_div: int, y, stream) -> None:
    """The routed rows' y = wscale W x' (the quantized input) into y [R, m] float32: itq_moe_gemv_rdna[_lds]."""
    t4, t2 = stage.tables.get(4), stage.tables.get(2)
    lib = library(xq.device)
    wgs = _persist_wgs()
    if wgs:
        code = lib.itq_moe_gemv_rdna_persist(
            stage.words.data_ptr(), stage.woff.data_ptr(), stage.fmt.data_ptr(), stage.wscale.data_ptr(),
            ids32.data_ptr(), R, act_div, None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
            xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), stage.m, stage.n, _split_k(R, stage.n),
            _prefetch(), wgs, stream)
        if code:
            raise RuntimeError(f"itq_moe_gemv_rdna_persist failed with HIP error {code}")
        return
    fn = lib.itq_moe_gemv_rdna_lds if _lds_gemv_enabled() else lib.itq_moe_gemv_rdna
    code = fn(
        stage.words.data_ptr(), stage.woff.data_ptr(), stage.fmt.data_ptr(), stage.wscale.data_ptr(),
        ids32.data_ptr(), R, act_div, None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
        xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), stage.m, stage.n, _split_k(R, stage.n),
        _direct_tile_loads(), _prefetch(), stream)
    if code:
        raise RuntimeError(f"itq_moe_gemv_rdna failed with HIP error {code}")


# ---- the routed rows grouped by expert, in two launches ---------------------------------------------------------------
# order (int32 [R]): the routed rows sorted by expert, rows of one expert in their own order; segs (int32 [S, 3]):
# expert or -1, first position in order, rows <= per.  S = experts + ceil(R / per) is known on the host.  Rows routed
# to no trellis-coded expert (a negative id) are in no segment.

@triton.jit
def _seg_hist(ROUTE, HIST, R, EXPERTS, E: tl.constexpr, BR: tl.constexpr):
    b = tl.program_id(0)
    r = b * BR + tl.arange(0, BR)
    e_ar = tl.arange(0, E)
    ex = tl.load(ROUTE + r, mask=r < R, other=E).to(tl.int32)
    ex = tl.where((ex >= 0) & (ex < EXPERTS), ex, E)                          # in no segment
    tl.store(HIST + b * E + e_ar, tl.sum((ex[:, None] == e_ar[None, :]).to(tl.int32), axis=0))


@triton.jit
def _seg_place(ROUTE, HIST, ORDER, SEGS, R, S, NB, EXPERTS, E: tl.constexpr, PER: tl.constexpr, BR: tl.constexpr,
               CB: tl.constexpr, BS: tl.constexpr):
    b = tl.program_id(0)
    e_ar = tl.arange(0, E)
    totals = tl.zeros([E], dtype=tl.int32)
    before = tl.zeros([E], dtype=tl.int32)
    for c0 in range(0, NB, CB):
        c = c0 + tl.arange(0, CB)
        h = tl.load(HIST + c[:, None] * E + e_ar[None, :], mask=(c < NB)[:, None], other=0)
        totals += tl.sum(h, axis=0)
        before += tl.sum(tl.where((c < b)[:, None], h, 0), axis=0)
    starts = tl.cumsum(totals, 0) - totals
    r = b * BR + tl.arange(0, BR)
    ex = tl.load(ROUTE + r, mask=r < R, other=E).to(tl.int32)
    ex = tl.where((ex >= 0) & (ex < EXPERTS), ex, E)
    onehot = (ex[:, None] == e_ar[None, :]).to(tl.int32)                      # [BR, E]
    rank = tl.sum(tl.cumsum(onehot, 0) * onehot, axis=1) - 1                   # rows of the same expert before it
    pos = tl.sum(onehot * (starts + before)[None, :], axis=1) + rank
    tl.store(ORDER + pos, r, mask=(r < R) & (ex < E))
    if b == 0:
        nseg = (totals + PER - 1) // PER
        seg_end = tl.cumsum(nseg, 0)
        seg_first = seg_end - nseg
        for s0 in range(0, S, BS):
            s = s0 + tl.arange(0, BS)
            e = tl.sum((seg_end[None, :] <= s[:, None]).to(tl.int32), axis=1)  # searchsorted(seg_end, s, right)
            ec = tl.minimum(e, E - 1)
            sel = ec[:, None] == e_ar[None, :]
            j = s - tl.sum(tl.where(sel, seg_first[None, :], 0), axis=1)
            first = tl.sum(tl.where(sel, starts[None, :], 0), axis=1) + j * PER
            rows = tl.minimum(tl.sum(tl.where(sel, totals[None, :], 0), axis=1) - j * PER, PER)
            sm = s < S
            tl.store(SEGS + s * 3, tl.where(e < E, ec, -1), mask=sm)
            tl.store(SEGS + s * 3 + 1, first, mask=sm)
            tl.store(SEGS + s * 3 + 2, rows, mask=sm)


def segments_reference(route_flat: torch.Tensor, experts: int, per: int, table_experts: int | None = None):
    """moe_segments with torch operations (the definition; the GPU test compares the two).  table_experts: the
    expert count the segment table is sized for (moe_segments rounds it up to a power of two)."""
    table_experts = experts if table_experts is None else table_experts
    route = route_flat.reshape(-1).long()
    valid = (route >= 0) & (route < experts)
    key = torch.where(valid, route, torch.full_like(route, table_experts))
    order = torch.argsort(key, stable=True).to(torch.int32)
    counts = torch.bincount(key, minlength=table_experts + 1)[:table_experts]
    nseg = (counts + per - 1) // per
    seg_end = torch.cumsum(nseg, 0)
    cstart = torch.cumsum(counts, 0) - counts
    s = torch.arange(table_experts + (route.numel() + per - 1) // per, device=route.device)
    e = torch.searchsorted(seg_end, s, right=True)
    ec = e.clamp_max(table_experts - 1)
    j = s - (seg_end[ec] - nseg[ec])
    segs = torch.stack([torch.where(e < table_experts, ec, torch.full_like(ec, -1)), cstart[ec] + j * per,
                        torch.clamp(counts[ec] - j * per, max=per)], 1)
    return order, segs.to(torch.int32).contiguous()


def moe_segments(route_flat: torch.Tensor, experts: int, per: int):
    """(order int32 [R], segs int32 [S, 3]) for the routed rows route_flat (int32 / int64 expert ids; a negative id or
    one >= experts: in no segment).  Positions of order past the number of rows in segments are not written."""
    R = route_flat.numel()
    table = triton.next_power_of_2(experts)
    if not (route_flat.is_cuda and route_flat.dim() == 1 and route_flat.is_contiguous() and R > 0 and table <= 256
            and route_flat.dtype in (torch.int32, torch.int64)):
        return segments_reference(route_flat, experts, per)
    BR = 64
    S = table + (R + per - 1) // per
    NB = triton.cdiv(R, BR)
    dev = route_flat.device
    hist = torch.empty(NB, table, dtype=torch.int32, device=dev)
    order = torch.empty(R, dtype=torch.int32, device=dev)
    segs = torch.empty(S, 3, dtype=torch.int32, device=dev)
    _seg_hist[(NB,)](route_flat, hist, R, experts, E=table, BR=BR, num_warps=4)
    _seg_place[(NB,)](route_flat, hist, order, segs, R, S, NB, experts, E=table, PER=per, BR=BR, CB=32, BS=64,
                      num_warps=4)
    return order, segs


def _segments_for(ids: torch.Tensor, experts: int, per: int):
    """moe_segments for a routing, kept on its ids tensor: the gate_up and the down stage of one layer visit route the
    same rows from the same tensor, which nothing writes in place."""
    key = (experts, per, ids.numel())
    kept = getattr(ids, "_itq_rdna_segments", None)
    if kept is not None and kept[0] == key:
        return kept[1]
    route_flat = ids.reshape(-1)
    got = moe_segments(route_flat if route_flat.is_contiguous() else route_flat.contiguous(), experts, per)
    ids._itq_rdna_segments = (key, got)
    return got


def _wmma_small_max_r() -> int:
    """Max routed rows R = T * k routed to the small-R no-LDS <1, 4> WMMA kernel (0 disables it)."""
    raw = os.getenv("KAILLM_ITQ_WMMA_SMALL_MAX_R")
    return 1024 if raw is None else int(raw)


def prefill_wmma(stage, xr: torch.Tensor, ids: torch.Tensor, shared: bool):
    """y float32 [T * k, m] = wscale[e] x W_e^T for the rows routed to trellis-coded experts (the other rows of y are
    not written, as in the grouped GEMM this replaces), or None when this path does not apply.  xr: the stage's
    rotated BF16 input, one row per token (shared) or per routed row."""
    dev = xr.device
    if not (enabled(dev) and xr.dtype == torch.bfloat16 and xr.dim() == 2 and xr.is_contiguous()
            and stage.m % 16 == 0 and stage.n % 32 == 0 and xr.shape[1] == stage.n and ids.dim() == 2):
        return None
    lib = library(dev)
    T, k = ids.shape
    use_small = (T * k) <= _wmma_small_max_r()
    per = lib.small_segment_rows if use_small else lib.segment_rows
    order, segs = _segments_for(ids, stage.E, per)
    y = torch.empty(T * k, stage.m, dtype=torch.float32, device=dev)
    t4, t2 = stage.tables.get(4), stage.tables.get(2)
    fn = lib.itq_moe_wmma_small if use_small else lib.itq_moe_wmma
    code = fn(stage.words.data_ptr(), stage.woff.data_ptr(), stage.fmt.data_ptr(),
              None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
              stage.wscale.data_ptr(), xr.data_ptr(), xr.stride(0), k if shared else 1,
              order.data_ptr(), segs.data_ptr(), segs.shape[0], y.data_ptr(), stage.m, stage.n,
              torch.cuda.current_stream(dev).cuda_stream)
    if code:
        raise RuntimeError(f"itq_moe_wmma failed with HIP error {code}")
    return y
