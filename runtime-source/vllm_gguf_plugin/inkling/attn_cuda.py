# SPDX-License-Identifier: Apache-2.0
"""Custom Blackwell (sm_120 / sm_121) G=3 FlashDecoding, FlashVerify, and Quest CUDA wrapper for Inkling-2-Mini."""

from __future__ import annotations

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from . import blackwell
from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_attn_cuda.cu"
SOURCE_RDNA = Path(__file__).parents[1] / "native/kernels/inkling_attn_rdna.cu"
BUILD_CONTRACT = "sm86-inkling-attn-cuda-v3"
BUILD_CONTRACT_RDNA = "sm86-inkling-attn-rdna-v1"

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _rdna_reduce_enabled(device: torch.device) -> bool:
    return blackwell.is_rocm_rdna(device) and os.getenv("KAILLM_ATTN_RDNA_REDUCE", "1") != "0"


def _rdna_fused_reduce_enabled(device: torch.device) -> bool:
    """Decode attention with its split reduce in the same launch on RDNA (KAILLM_ATTN_RDNA_FUSED_REDUCE=1).  Off: on
    the 7900 XTX the last split's serial reduce of its three heads costs more than the launch it saves (plain decode
    90.4 tok/s with it, 92.6 without)."""
    return _rdna_reduce_enabled(device) and os.getenv("KAILLM_ATTN_RDNA_FUSED_REDUCE", "0") == "1"


_DONE: dict[int, torch.Tensor] = {}


def _done_counters(device: torch.device, requests: int) -> torch.Tensor:
    """int32 [requests * 8] completion counters of the fused decode attention, 0 between launches."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cur = _DONE.get(idx)
    if cur is None or cur.numel() < requests * 8:   # sized once for 1024 requests: graphs keep its address
        cur = torch.zeros(max(requests, 1024) * 8, dtype=torch.int32, device=device)
        _DONE[idx] = cur
    return cur


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_attn_cuda", architecture=architecture)


@lru_cache(maxsize=4)
def _build_rdna(architecture=None):
    return build_cuda_library(SOURCE_RDNA, BUILD_CONTRACT_RDNA, "inkling_attn_rdna", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("inkling_attn_cuda requires a supported CUDA architecture")
    use_rdna = blackwell.is_rocm_rdna(dev)
    identity = _build_rdna(architecture) if use_rdna else _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        p, i, ll, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
        for fn_name in ("inkling_flash_decode_g3", "inkling_flash_decode_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i,        # Q, q_is_16
                p,           # CACHE
                p, p, p,     # BT, SEQ, QSL
                p, p, i, p,  # REL, SINK, sink_is_16, BIAS
                p, p, p,     # ML, ACC, OUT
                i, i, i,     # requests, page_size, splits
                i, i,        # stride_qt, stride_qh
                ll, ll, ll,  # stride_cb, stride_ch, stride_cn
                i, i, i,     # stride_bt, stride_rel_t, stride_rel_h
                i, i, i,     # stride_sink_t, stride_ot, stride_oh
                f, i, i, p,  # scale, window, E, stream
            ]
            fn.restype = i
        for fn_name in ("inkling_flash_quest_decode_g3", "inkling_flash_quest_decode_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i,           # Q, q_is_16
                p,              # CACHE
                p, p, p, p,     # BT, SEL_PAGES, SEQ, QSL
                p, p, i, p,     # REL, SINK, sink_is_16, BIAS
                p, p, p,        # ML, ACC, OUT
                i, i, i, i,     # requests, page_size, splits, budget
                i, i,           # stride_qt, stride_qh
                ll, ll, ll,     # stride_cb, stride_ch, stride_cn
                i, i, i,        # stride_bt, stride_sel_r, stride_sel_h
                i, i,           # stride_rel_t, stride_rel_h
                i, i, i,        # stride_sink_t, stride_ot, stride_oh
                f, i, p,        # scale, E, stream
            ]
            fn.restype = i
        for fn_name in ("inkling_flash_verify_g3", "inkling_flash_verify_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i,                 # Q, q_is_16
                p,                    # CACHE
                p, p, p, p,           # BT, SEL_PAGES, SEQ, QSL
                p, p, i, p,           # REL, SINK, sink_is_16, BIAS
                p, p, p,              # ML, ACC, OUT
                i, i, i, i, i, i,     # requests, max_v, page_size, splits, is_quest, budget
                i, i,                 # stride_qt, stride_qh
                ll, ll, ll,           # stride_cb, stride_ch, stride_cn
                i, i, i,              # stride_bt, stride_sel_r, stride_sel_h
                i, i,                 # stride_rel_t, stride_rel_h
                i, i, i,              # stride_sink_t, stride_ot, stride_oh
                f, i, i, p,           # scale, window, E, stream
            ]
            fn.restype = i
        for fn_name in ("inkling_quest_score_g3", "inkling_quest_score_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i,           # Q, q_is_16
                p, p,           # KMIN, KMAX
                p, p, p,        # BT, SEQ, QSL
                p,              # SCORES
                i, i, i, i, i,  # requests, max_v, max_pages, sink_p, local_p
                i, i,           # stride_qt, stride_qh
                ll, ll,         # stride_kb, stride_kh
                i, i, i,        # stride_bt, stride_sc_r, stride_sc_h
                p,              # stream
            ]
            fn.restype = i
        if use_rdna:
            for fn_name in ("inkling_flash_decode_g3_rdna", "inkling_flash_decode_g3_rdna_f16"):
                fn = getattr(lib, fn_name)
                fn.argtypes = lib.inkling_flash_decode_g3.argtypes
                fn.restype = i
            for fn_name in ("inkling_flash_quest_decode_g3_rdna", "inkling_flash_quest_decode_g3_rdna_f16"):
                fn = getattr(lib, fn_name)
                fn.argtypes = lib.inkling_flash_quest_decode_g3.argtypes
                fn.restype = i
            for fn_name in ("inkling_flash_verify_g3_rdna", "inkling_flash_verify_g3_rdna_f16"):
                fn = getattr(lib, fn_name)
                fn.argtypes = lib.inkling_flash_verify_g3.argtypes
                fn.restype = i
            for fn_name in ("inkling_flash_decode_g3_gate_rdna", "inkling_flash_decode_g3_gate_rdna_f16"):
                fn = getattr(lib, fn_name)
                a = list(lib.inkling_flash_decode_g3.argtypes)
                # GATE, OUT16, QOUT in OUT's place; no output strides
                fn.argtypes = a[:12] + [p, p, p] + a[13:25] + a[27:]
                fn.restype = i
            for fn_name in ("inkling_flash_verify_g3_gate_rdna", "inkling_flash_verify_g3_gate_rdna_f16"):
                fn = getattr(lib, fn_name)
                a = list(lib.inkling_flash_verify_g3.argtypes)
                fn.argtypes = a[:13] + [p, p, p] + a[14:31] + a[33:]   # as the decode gate entry
                fn.restype = i
            for fn_name in ("inkling_flash_decode_g3_fused_rdna", "inkling_flash_decode_g3_fused_rdna_f16"):
                fn = getattr(lib, fn_name)
                a = list(lib.inkling_flash_decode_g3.argtypes)
                fn.argtypes = a[:13] + [p] + a[13:]   # DONE after OUT
                fn.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _get_scratch(device: torch.device, rows_v: int, splits: int):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    need_ml = rows_v * 24 * splits * 2
    need_acc = rows_v * 24 * splits * 128
    cur = _SCRATCH.get(idx)
    if cur is None or cur[0].numel() < need_ml or cur[1].numel() < need_acc:
        cap_rs = max(rows_v * splits, 512)
        ml = torch.empty(cap_rs * 24 * 2, dtype=torch.float32, device=device)
        acc = torch.empty(cap_rs * 24 * 128, dtype=torch.float32, device=device)
        _SCRATCH[idx] = (ml, acc)
        return ml, acc
    return cur


def pick_splits(requests: int, window: int | None, device: torch.device | None = None) -> int:
    """Pick CUDA-graph-safe fixed split count per (requests, window, architecture)."""
    if device is not None and blackwell.is_rocm_rdna(device):
        # RDNA 3 (e.g. 96 CUs): avoid the 170-SM 64-split default (which leaves most splits empty at short/medium
        # context and inflates reduce latency) while still keeping >= 128 workgroups across all CUs at B=1.
        if window and window > 0:
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "16"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "8"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "8"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            if requests <= 16:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "4"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B32", "1"))
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "16"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "8"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "8"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "4"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "4"))
    if device is not None and blackwell.is_gb10(device):
        # GB10 (48 SMs, 24 MiB L2, 273 GB/s): avoid wave quantization at B>=32 (S=4 beats S=1 by 11%!)
        # and lower reduce overhead at B=1 global (S=16 beats S=32 by 14% at 57k!).
        if window and window > 0:
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "8"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "4"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            if requests <= 16:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "1"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B32", "4"))
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "16"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "8"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "8"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "1"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "4"))
    is_amp = device is not None and blackwell.is_ampere(device)
    small_sm = is_amp or (device is not None and blackwell.is_turing(device))
    ampere_3090 = is_amp and blackwell.sm_count(device) >= 80
    ampere_wide = is_amp and blackwell.sm_count(device) >= 48
    if window and window > 0:
        if ampere_3090:
            # RTX 3090 (sm_86, 82 SMs, 6 MiB L2, 936 GB/s GDDR6X): S=4 at B>=16 beats S=1 by +24%-63%!
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "16"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "8"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            if requests <= 16:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "4"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B32", "4"))
        if ampere_wide:
            # RTX 3080 (sm_86, 68 SMs, 5 MiB L2, 760 GB/s GDDR6X): warm CUDA-graph measured splits
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "16"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "8"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "1"))
        if small_sm:
            if requests <= 1:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "16"))
            if requests <= 2:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "8"))
            if requests <= 4:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "8"))
            if requests <= 8:
                return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "4"))
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "1"))
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "32"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "16"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "8"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "4"))
        return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B32", "4"))
    if ampere_3090:
        # RTX 3090 (82 SMs): B4/B8 S=32 (+25-35% @8k), B16 S=16 (+16%), B32 S=4
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "32"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "32"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "16"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "4"))
    if ampere_wide:
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "8"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "4"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "4"))
    if small_sm:
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "16"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "8"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "8"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "4"))
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "1"))
    if requests <= 1:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "64"))
    if requests <= 2:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "32"))
    if requests <= 4:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "16"))
    if requests <= 8:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "16"))
    if requests <= 16:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "8"))
    return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "8"))


def pick_verify_splits(requests: int, window: int | None, is_quest: bool, budget: int, device: torch.device) -> int:
    # RDNA 3 keeps the large-GPU verify splits: halving them (16 -> 8 SWA, 32 -> 16 full at one request) made the
    # 7900 XTX's verify attention 40 % slower
    small_sm = blackwell.is_gb10(device) or blackwell.is_ampere(device) or blackwell.is_turing(device)
    if is_quest:
        if small_sm:
            if requests <= 1:
                return 4 if budget <= 64 else 8
            if requests <= 4:
                return 4
            return 1
        if requests <= 1:
            return 8 if budget <= 64 else 16
        if requests <= 2:
            return 8
        if requests <= 8:
            return 4
        return 1
    if window and window > 0:
        if blackwell.is_ampere(device) and blackwell.sm_count(device) >= 48:
            # RTX 3080/3090 (68-82 SMs): SWA verify V=6 wins 1.48x-2.5x at B1=16, B2=16, B4=8
            if requests <= 2:
                return 16
            if requests <= 4:
                return 8
            return 4
        if small_sm:
            if requests <= 1:
                return 8
            if requests <= 4:
                return 4
            return 1
        if requests <= 1:
            return 16
        if requests <= 2:
            return 8
        if requests <= 4:
            return 4
        return 1
    if small_sm:
        if requests <= 1:
            return 16
        if requests <= 4:
            return 8
        return 4
    if requests <= 1:
        return 32
    if requests <= 4:
        return 16
    return 8


def flash_decode_g3(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    bias: torch.Tensor,
    cache: torch.Tensor,
    md,
    scale: float,
    window: int | None,
    extent: int,
    splits: int | None = None,
) -> torch.Tensor:
    """Fast G=3, D=128, n_rel=16, PAGE=16 BF16-KV FlashDecoding (zero P table, zero bias SGEMM)."""
    T, H, D = q.shape
    dev = q.device
    requests = md.tiles.shape[0]
    win = int(window or 0)
    S = splits if splits is not None else pick_splits(requests, win, dev)

    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    relin = rel if (rel.dtype == torch.float32 and rel.stride(-1) == 1) else rel.float().contiguous()
    sinkin = sink if (sink.dtype in (target_dt, torch.float32) and sink.stride(-1) == 1) else sink.float().contiguous()
    biasin = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    ml, acc = _get_scratch(dev, requests, S)

    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    if S in (4, 8, 16, 32) and _rdna_fused_reduce_enabled(dev):
        fn = lib.inkling_flash_decode_g3_fused_rdna_f16 if is_f16 else lib.inkling_flash_decode_g3_fused_rdna
        code = fn(
            qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
            cache.data_ptr(),
            md.block_table.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
            relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
            biasin.data_ptr(),
            ml.data_ptr(), acc.data_ptr(), out.data_ptr(), _done_counters(dev, requests).data_ptr(),
            int(requests), int(cache.shape[2]), int(S),
            int(qin.stride(0)), int(qin.stride(1)),
            int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
            int(md.block_table.stride(0)), int(relin.stride(0)), int(relin.stride(1)),
            int(sinkin.stride(0)), int(out.stride(0)), int(out.stride(1)),
            float(scale), win, int(extent), stream,
        )
        if code:
            raise RuntimeError(f"inkling_flash_decode_g3_fused_rdna failed with HIP error {code}")
        return out
    if _rdna_reduce_enabled(dev):
        fn = lib.inkling_flash_decode_g3_rdna_f16 if is_f16 else lib.inkling_flash_decode_g3_rdna
    else:
        fn = lib.inkling_flash_decode_g3_f16 if is_f16 else lib.inkling_flash_decode_g3
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        cache.data_ptr(),
        md.block_table.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
        biasin.data_ptr(),
        ml.data_ptr(), acc.data_ptr(), out.data_ptr(),
        int(requests), int(cache.shape[2]), int(S),
        int(qin.stride(0)), int(qin.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        int(md.block_table.stride(0)), int(relin.stride(0)), int(relin.stride(1)),
        int(sinkin.stride(0)), int(out.stride(0)), int(out.stride(1)),
        float(scale), win, int(extent), stream,
    )
    if code:
        raise RuntimeError(f"inkling_flash_decode_g3 failed with CUDA error {code}")
    return out


_GATE_REDUCE_SPLITS = (4, 8, 12, 16, 24, 32)


def gate_reduce_enabled(device: torch.device) -> bool:
    """The split reduce can take the attention gate (AMD RDNA; KAILLM_ATTN_RDNA_GATE_REDUCE=0 turns it off)."""
    return _rdna_reduce_enabled(device) and os.getenv("KAILLM_ATTN_RDNA_GATE_REDUCE", "1") != "0"


def gate_reduce_splits(device: torch.device, requests: int, window: int | None) -> int:
    """The split count if decode attention on this device can apply the attention gate and quantize the gated output
    in its split reduce (AMD RDNA, KAILLM_ATTN_RDNA_GATE_REDUCE=0 turns it off), else 0."""
    if not gate_reduce_enabled(device):
        return 0
    S = pick_splits(requests, int(window or 0), device)
    return S if S in _GATE_REDUCE_SPLITS else 0


def flash_decode_g3_gate(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    bias: torch.Tensor,
    cache: torch.Tensor,
    md,
    scale: float,
    window: int | None,
    extent: int,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """flash_decode_g3, then glue_rdna.gate_attn_q8_1 on its output, with the gate and the quantization in the split
    reduce's launch: (gated attention [T, 3072] in the cache's 16-bit type, its ggml q8_1 [T, 864] int32), the same
    bits as the two calls.  None when this device, split count or gate layout does not take that path."""
    T, H, D = q.shape
    dev = q.device
    requests = md.tiles.shape[0]
    win = int(window or 0)
    S = gate_reduce_splits(dev, requests, win)
    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    if (not S or H * D != 3072 or gate.dtype != target_dt or gate.shape != (T, 3072) or not gate.is_contiguous()):
        return None
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    relin = rel if (rel.dtype == torch.float32 and rel.stride(-1) == 1) else rel.float().contiguous()
    sinkin = sink if (sink.dtype in (target_dt, torch.float32) and sink.stride(-1) == 1) else sink.float().contiguous()
    biasin = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    out = torch.empty((T, 3072), dtype=target_dt, device=dev)
    q8 = torch.empty((T, 864), dtype=torch.int32, device=dev)
    ml, acc = _get_scratch(dev, requests, S)
    lib = library(dev)
    fn = lib.inkling_flash_decode_g3_gate_rdna_f16 if is_f16 else lib.inkling_flash_decode_g3_gate_rdna
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        cache.data_ptr(),
        md.block_table.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
        biasin.data_ptr(),
        ml.data_ptr(), acc.data_ptr(), gate.data_ptr(), out.data_ptr(), q8.data_ptr(),
        int(requests), int(cache.shape[2]), int(S),
        int(qin.stride(0)), int(qin.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        int(md.block_table.stride(0)), int(relin.stride(0)), int(relin.stride(1)),
        int(sinkin.stride(0)),
        float(scale), win, int(extent), torch.cuda.current_stream(dev).cuda_stream,
    )
    if code:
        raise RuntimeError(f"inkling_flash_decode_g3_gate_rdna failed with HIP error {code}")
    return out, q8


def quest_score_g3(
    q: torch.Tensor,
    kmin: torch.Tensor,
    kmax: torch.Tensor,
    md,
    requests: int,
    max_v: int,
    sink_p: int,
    local_p: int,
) -> torch.Tensor:
    """Fast CUDA Quest upper-bound page scorer -> [requests, 8, max_pages] float32."""
    dev = q.device
    bt = md.block_table
    max_pages = bt.shape[1]
    is_f16 = kmin.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    scores = torch.empty((requests, 8, max_pages), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_quest_score_g3_f16 if is_f16 else lib.inkling_quest_score_g3
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        kmin.data_ptr(), kmax.data_ptr(),
        bt.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        scores.data_ptr(),
        int(requests), int(max_v), int(max_pages), int(sink_p), int(local_p),
        int(qin.stride(0)), int(qin.stride(1)),
        int(kmin.stride(0)), int(kmin.stride(1)),
        int(bt.stride(0)), int(scores.stride(0)), int(scores.stride(1)),
        stream,
    )
    if code:
        raise RuntimeError(f"inkling_quest_score_g3 failed with CUDA error {code}")
    return scores


def flash_quest_decode_g3(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    bias: torch.Tensor,
    cache: torch.Tensor,
    sel_pages: torch.Tensor,
    md,
    scale: float,
    extent: int,
    budget: int,
    splits: int | None = None,
) -> torch.Tensor:
    """Fast G=3 CUDA Quest sparse decode over selected BF16/FP16 KV pages."""
    T, H, D = q.shape
    dev = q.device
    requests = md.tiles.shape[0]
    S = splits if splits is not None else pick_verify_splits(requests, None, True, budget, dev)

    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    relin = rel if (rel.dtype == torch.float32 and rel.stride(-1) == 1) else rel.float().contiguous()
    sinkin = sink if (sink.dtype in (target_dt, torch.float32) and sink.stride(-1) == 1) else sink.float().contiguous()
    biasin = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    sel = sel_pages if (sel_pages.dtype == torch.int32 and sel_pages.is_contiguous()) else sel_pages.to(torch.int32).contiguous()
    out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    ml, acc = _get_scratch(dev, requests, S)

    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    if _rdna_reduce_enabled(dev):
        fn = lib.inkling_flash_quest_decode_g3_rdna_f16 if is_f16 else lib.inkling_flash_quest_decode_g3_rdna
    else:
        fn = lib.inkling_flash_quest_decode_g3_f16 if is_f16 else lib.inkling_flash_quest_decode_g3
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        cache.data_ptr(),
        md.block_table.data_ptr(), sel.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
        biasin.data_ptr(),
        ml.data_ptr(), acc.data_ptr(), out.data_ptr(),
        int(requests), int(cache.shape[2]), int(S), int(budget),
        int(qin.stride(0)), int(qin.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        int(md.block_table.stride(0)), int(sel.stride(0)), int(sel.stride(1)),
        int(relin.stride(0)), int(relin.stride(1)),
        int(sinkin.stride(0)), int(out.stride(0)), int(out.stride(1)),
        float(scale), int(extent), stream,
    )
    if code:
        raise RuntimeError(f"inkling_flash_quest_decode_g3 failed with CUDA error {code}")
    return out


def flash_verify_g3(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    bias: torch.Tensor,
    cache: torch.Tensor,
    md,
    scale: float,
    window: int | None,
    extent: int,
    verify_width: int,
    sel_pages: torch.Tensor | None = None,
    budget: int = 0,
    splits: int | None = None,
    gate: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Page-in-SMEM Multi-Query (V=2..8) exact OR Quest-sparse BF16/FP16 FlashVerify.

    With gate [T, 3072] on AMD RDNA (see flash_decode_g3_gate) and a split count its reduce takes, the attention gate
    and the gated output's q8_1 ride in the split reduce and the result is the pair (gated attention [T, 3072] in the
    cache's 16-bit type, its q8_1 [T, 864] int32); otherwise the float32 attention output, the gate left to the
    caller."""
    T, H, D = q.shape
    dev = q.device
    requests = md.num_reqs
    win = int(window or 0)
    is_quest = sel_pages is not None and budget > 0
    max_v = 4 if verify_width <= 4 else 8
    S = splits if splits is not None else pick_verify_splits(requests, win, is_quest, budget, dev)

    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qin = q if (q.dtype in (target_dt, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    relin = rel if (rel.dtype == torch.float32 and rel.stride(-1) == 1) else rel.float().contiguous()
    sinkin = sink if (sink.dtype in (target_dt, torch.float32) and sink.stride(-1) == 1) else sink.float().contiguous()
    biasin = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    sel = (
        sel_pages if (sel_pages.dtype == torch.int32 and sel_pages.is_contiguous()) else sel_pages.to(torch.int32).contiguous()
    ) if is_quest else None
    ml, acc = _get_scratch(dev, requests * max_v, S)

    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    if (gate is not None and S in (4, 8, 16, 32) and H * D == 3072 and _rdna_reduce_enabled(dev)
            and os.getenv("KAILLM_ATTN_RDNA_GATE_REDUCE", "1") != "0"
            and gate.dtype == target_dt and gate.shape == (T, 3072) and gate.is_contiguous()):
        out16 = torch.empty((T, 3072), dtype=target_dt, device=dev)
        q8 = torch.empty((T, 864), dtype=torch.int32, device=dev)
        fn = lib.inkling_flash_verify_g3_gate_rdna_f16 if is_f16 else lib.inkling_flash_verify_g3_gate_rdna
        code = fn(
            qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
            cache.data_ptr(),
            md.block_table.data_ptr(), sel.data_ptr() if is_quest else 0,
            md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
            relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
            biasin.data_ptr(),
            ml.data_ptr(), acc.data_ptr(), gate.data_ptr(), out16.data_ptr(), q8.data_ptr(),
            int(requests), int(max_v), int(cache.shape[2]), int(S), 1 if is_quest else 0, int(budget),
            int(qin.stride(0)), int(qin.stride(1)),
            int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
            int(md.block_table.stride(0)), int(sel.stride(0)) if is_quest else 0,
            int(sel.stride(1)) if is_quest else 0,
            int(relin.stride(0)), int(relin.stride(1)),
            int(sinkin.stride(0)),
            float(scale), win, int(extent), stream,
        )
        if code:
            raise RuntimeError(f"inkling_flash_verify_g3_gate_rdna failed with HIP error {code}")
        return out16, q8
    out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    if _rdna_reduce_enabled(dev):
        fn = lib.inkling_flash_verify_g3_rdna_f16 if is_f16 else lib.inkling_flash_verify_g3_rdna
    else:
        fn = lib.inkling_flash_verify_g3_f16 if is_f16 else lib.inkling_flash_verify_g3
    code = fn(
        qin.data_ptr(), 1 if qin.dtype == target_dt else 0,
        cache.data_ptr(),
        md.block_table.data_ptr(), sel.data_ptr() if is_quest else 0,
        md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == target_dt else 0,
        biasin.data_ptr(),
        ml.data_ptr(), acc.data_ptr(), out.data_ptr(),
        int(requests), int(max_v), int(cache.shape[2]), int(S), 1 if is_quest else 0, int(budget),
        int(qin.stride(0)), int(qin.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        int(md.block_table.stride(0)), int(sel.stride(0)) if is_quest else 0, int(sel.stride(1)) if is_quest else 0,
        int(relin.stride(0)), int(relin.stride(1)),
        int(sinkin.stride(0)), int(out.stride(0)), int(out.stride(1)),
        float(scale), win, int(extent), stream,
    )
    if code:
        raise RuntimeError(f"inkling_flash_verify_g3 failed with CUDA error {code}")
    return out
