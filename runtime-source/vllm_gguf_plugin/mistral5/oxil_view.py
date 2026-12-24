# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano checkpoint view and runtime stages for OXIL-Q3 and OXIL-Q2.5-FITQ packs.

Supports both official OXIL Mistral 5 safetensors packs from https://github.com/zach0028/oxil:
  * **OXIL-Q3** (`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`):
    - Trunk linears + ``output.weight``: OCP MXFP8 (``U8``/``F8_E4M3`` E4M3FN + ``U8`` UE8M0 block-32)
      or native BF16/F16/F32 dense weights.
    - Routed MoE experts (``layers.{sub}.experts.{e}.{w1,w2}``): 3-bit LSB-first affine
      (``qweight`` U8 ``[rows, cols*3/8]``, ``scales``/``biases`` BF16/F16 ``[rows, cols/group_size]``,
      default ``group_size=64``; ``w = q * scale + bias``).
  * **OXIL-Q2.5-FITQ** (`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP`):
    - Same MXFP8 / BF16 trunk.
    - Routed MoE experts in FITQ v1.0 / ``oQh`` v2 pre-repacked column-group trellis layout
      (``tq_words`` U32 ``[rows, cols*W/256]``, ``tq_rscale`` F32 ``[rows]``, ``tq_isign`` U32,
      ``tq_osign`` U32, optional ``omlx_oqh.json`` version 2 metadata).
    - Supports all 8 FITQ trellis codes (``t2=0, t2p5=1, t3=2, t3p5=3, t4=4, t5=5, t6=6, t1p5=7``),
      both uniform and heterogeneous per-expert code assignments, and shared or per-expert input signs.

``vision_encoder.*`` and ``mtp_*`` tensors are skipped cleanly so text-only Mistral 5 serving loads
only the active trunk + routed experts. Both CPU exact oracles and native CUDA kernels
(``native/kernels/m5_oxil_moe.cu``) are provided.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import ctypes
import json
from functools import lru_cache
import math
import mmap
import os
from pathlib import Path
import re
import struct
import threading
from typing import Any

import numpy as np
import torch
from torch import nn

from . import is_mistral5_params, read_params
from .experts import CLAMP, Relu2Experts, _normalize_expert_indices

ARCH = "mistral5_oxil"
MXFP8_BLOCK_SIZE = 32
Q3_DEFAULT_GROUP_SIZE = 64
KERNEL_COL_GROUP_TILES = 32

# FITQ v1.0 / oQh v2 canonical trellis code definitions (matching oxil fitq/code.rs).
FITQ_CODE_NAME_TO_ID: dict[str, int] = {
    "t2": 0,
    "t2p5": 1,
    "t3": 2,
    "t3p5": 3,
    "t4": 4,
    "t5": 5,
    "t6": 6,
    "t1p5": 7,
}
FITQ_CODE_ID_TO_NAME: dict[int, str] = {v: k for k, v in FITQ_CODE_NAME_TO_ID.items()}
FITQ_TILE_WORDS: dict[int, int] = {
    0: 16,  # t2
    1: 20,  # t2p5
    2: 24,  # t3
    3: 28,  # t3p5
    4: 32,  # t4
    5: 40,  # t5
    6: 48,  # t6
    7: 12,  # t1p5
}
FITQ_TILE_WORDS_TO_CODE_ID: dict[int, int] = {w: cid for cid, w in FITQ_TILE_WORDS.items()}
FITQ_COARSE_TILE_WORDS: dict[int, int] = {
    0: 16, 1: 20, 2: 24, 3: 12, 4: 16, 5: 16, 6: 16, 7: 12,
}
FITQ_COARSE_STEP_BITS: dict[int, int] = {
    0: 8, 1: 10, 2: 12, 3: 6, 4: 8, 5: 8, 6: 8, 7: 6,
}
FITQ_WINDOW_BITS: dict[int, int] = {
    0: 32, 1: 32, 2: 32, 3: 24, 4: 32, 5: 32, 6: 32, 7: 24,
}
FITQ_FINE_BITS: dict[int, int] = {
    0: 0, 1: 0, 2: 0, 3: 2, 4: 2, 5: 3, 6: 4, 7: 0,
}
FITQ_CENTRE: dict[int, float] = {
    0: 32347.0 / 256.0,
    1: 32347.0 / 256.0,
    2: 32347.0 / 256.0,
    3: 21.0,
    4: 28.5,
    5: 114.5,
    6: 112.5,
    7: 32347.0 / 256.0,
}
FITQ_SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
FITQ_STEP_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_STEP_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

# Intra-tile permutation repacked_idx -> canonical_fitq_idx (fitq/code.rs).
FITQ_TILE_WORD_ORDER: dict[int, tuple[int, ...]] = {
    7: (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    0: (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    1: (0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 4, 9, 14, 19),
    2: (0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 4, 5, 10, 11, 16, 17, 22, 23),
    3: (
        12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    ),
    4: (
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ),
    5: (
        16, 17, 18, 19, 22, 23, 24, 25, 28, 29, 30, 31, 34, 35, 36, 37,
        20, 21, 0, 1, 2, 3, 26, 27, 4, 5, 6, 7, 32, 33, 8, 9, 10, 11, 38, 39, 12, 13, 14, 15,
    ),
    6: (
        16, 17, 18, 19, 24, 25, 26, 27, 32, 33, 34, 35, 40, 41, 42, 43,
        20, 21, 22, 23, 0, 1, 2, 3, 28, 29, 30, 31, 4, 5, 6, 7,
        36, 37, 38, 39, 8, 9, 10, 11, 44, 45, 46, 47, 12, 13, 14, 15,
    ),
}

_VALID_ROT_IN = frozenset((1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096))
_VALID_ROT_OUT = frozenset((1, 16, 32, 64, 128))
_FLOAT_DTYPE_NAMES = frozenset(("BF16", "F16", "F32"))
_MXFP8_DTYPE_NAMES = frozenset(("U8", "F8_E4M3"))

_EXPERT_KEY_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.([A-Za-z0-9_]+)$")

_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "vision_language_adapter.",
    "pre_mm_projector_norm.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)


def _is_skipped_key(key: str) -> bool:
    if key.startswith("mtp_"):
        return True
    if key.startswith(_VISION_PREFIXES) or ".image_tokens_fake_quantizer" in key:
        return True
    return False


def _is_conv1d_weight_key(key: str) -> bool:
    return key.endswith("_conv1d.weight") or key.endswith(".conv1d.weight")


# ====================================================================================================
# CUDA library builder & ctypes bindings (lazy; never touches CUDA on CPU paths)
# ====================================================================================================

_CUDA_SOURCE = Path(__file__).resolve().parents[1] / "native" / "kernels" / "m5_oxil_moe.cu"
_CUDA_CONTRACT = "sm86-m5-oxil-moe-v1"
_CUDA_STEM = "kaillm_m5_oxil_moe"
_CUDA_LIBS: dict[str, ctypes.CDLL] = {}
_CUDA_LOCK = threading.Lock()


@lru_cache(maxsize=8)
def _build_oxil_cuda_lib(architecture: str | None = None) -> dict[str, Any]:
    from ..quantization.yaqa_cuda import build_cuda_library

    return build_cuda_library(_CUDA_SOURCE, _CUDA_CONTRACT, _CUDA_STEM, architecture=architecture)


def _bind_oxil_cuda_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, c64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64

    for fn in ("mxfp8_dequant_bf16", "mxfp8_dequant_f16", "mxfp8_dequant_fp32"):
        getattr(lib, fn).argtypes = [vp, vp, vp, ci, ci, vp]
        getattr(lib, fn).restype = ci

    for fn in ("mxfp8_gemv_bf16", "mxfp8_gemv_f16"):
        getattr(lib, fn).argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci
    lib.mxfp8_gemv_fp32.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]
    lib.mxfp8_gemv_fp32.restype = ci

    for fn in ("oxil_q3_moe_gemv_bf16", "oxil_q3_moe_gemv_f16", "oxil_q3_moe_gemv_f32"):
        getattr(lib, fn).argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci

    for fn in ("oxil_q3_moe_dequant_bf16", "oxil_q3_moe_dequant_f16"):
        getattr(lib, fn).argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci

    for fn in (
        "oxil_fitq_rotate_in_bf16_to_bf16",
        "oxil_fitq_rotate_in_f16_to_f16",
        "oxil_fitq_rotate_in_f32_to_f32",
    ):
        getattr(lib, fn).argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci

    lib.oxil_fitq_rotate_out_f32.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.oxil_fitq_rotate_out_f32.restype = ci

    for fn in ("oxil_fitq_moe_gemv_bf16", "oxil_fitq_moe_gemv_f16", "oxil_fitq_moe_gemv_f32"):
        getattr(lib, fn).argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, vp,
        ]
        getattr(lib, fn).restype = ci

    for fn in ("oxil_fitq_moe_dequant_bf16", "oxil_fitq_moe_dequant_f16", "oxil_fitq_moe_dequant_f32"):
        getattr(lib, fn).argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci

    del c64
    return lib


def _get_oxil_cuda_lib(device: torch.device) -> ctypes.CDLL:
    from ..native.cuda_architecture import bind_library_architecture, device_architecture
    from ..native.platform_compat import load_shared_library

    arch = device_architecture(torch.cuda.get_device_capability(device))
    if arch is None:
        raise RuntimeError(f"m5_oxil_moe CUDA kernels do not support device capability on {device}")
    identity = _build_oxil_cuda_lib(arch)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, arch)
    cached = _CUDA_LIBS.get(key)
    if cached is not None:
        return cached
    with _CUDA_LOCK:
        cached = _CUDA_LIBS.get(key)
        if cached is not None:
            return cached
        lib = _bind_oxil_cuda_lib(load_shared_library(identity["library"]))
        _CUDA_LIBS[key] = lib
        return lib


def _check_cuda_rc(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op} CUDA kernel failed with cudaError={rc}")


# ====================================================================================================
# Exact CPU math: OCP MXFP8, OXIL-Q3 affine, and OXIL FITQ v1.0 trellis + FWHT
# ====================================================================================================

def _build_fp8_e4m3fn_lut() -> torch.Tensor:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            lut[b] = 0.0  # NaN guard matching oxil oracle & shaders
        elif e == 0:
            lut[b] = np.float32(s * (m / 512.0))
        else:
            bits = ((b & 0x80) << 24) | ((e + 120) << 23) | (m << 20)
            lut[b] = np.uint32(bits).view(np.float32)
    return torch.from_numpy(lut)


def _build_ue8m0_lut() -> torch.Tensor:
    lut = np.empty(256, dtype=np.float32)
    lut[0] = 0.0
    for e in range(1, 255):
        lut[e] = np.uint32(e << 23).view(np.float32)
    lut[255] = 0.0
    return torch.from_numpy(lut)


_FP8_E4M3FN_LUT: torch.Tensor = _build_fp8_e4m3fn_lut()
_UE8M0_LUT: torch.Tensor = _build_ue8m0_lut()


def dequantize_mxfp8_cpu(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Exact OCP MXFP8 dequantization (FP8 E4M3FN * UE8M0 block-32) -> float32 [rows, cols] on CPU."""
    w = weight.detach().cpu()
    if w.dtype == torch.float8_e4m3fn:
        w = w.view(torch.uint8)
    if w.dtype != torch.uint8 or w.ndim != 2:
        raise ValueError(f"MXFP8 weight must be 2D uint8/float8_e4m3fn, got {tuple(w.shape)} {w.dtype}")
    s = weight_scale.detach().cpu()
    if s.dtype != torch.uint8 or s.ndim != 2:
        raise ValueError(f"MXFP8 weight_scale must be 2D uint8, got {tuple(s.shape)} {s.dtype}")
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if cols % MXFP8_BLOCK_SIZE != 0 or tuple(s.shape) != (rows, cols // MXFP8_BLOCK_SIZE):
        raise ValueError(
            f"MXFP8 shape mismatch: weight {(rows, cols)}, scale {tuple(s.shape)} "
            f"(expected {(rows, cols // MXFP8_BLOCK_SIZE)})"
        )
    if rows == 0 or cols == 0:
        return torch.empty((rows, cols), dtype=torch.float32)
    vals = _FP8_E4M3FN_LUT[w.to(torch.long)]
    scales = _UE8M0_LUT[s.to(torch.long)]
    return (vals.view(rows, cols // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE) * scales.unsqueeze(-1)).reshape(rows, cols)


def quantize_mxfp8_cpu(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize float tensor [rows, cols] (cols % 32 == 0) to OXIL OCP MXFP8 (weight_u8, scale_u8)."""
    wf = w.detach().cpu().float().contiguous()
    if wf.ndim != 2 or wf.shape[1] % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 quantization expects 2D [rows, cols] with cols % 32 == 0, got {tuple(wf.shape)}")
    rows, cols = int(wf.shape[0]), int(wf.shape[1])
    n_blks = cols // MXFP8_BLOCK_SIZE
    blocks = wf.view(rows, n_blks, MXFP8_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=-1)
    raw_sc = (amax / 448.0).numpy()
    bits = raw_sc.view(np.uint32)
    exp = (bits >> np.uint32(23)) & np.uint32(0xFF)
    has_mant = (bits & np.uint32(0x007FFFFF)) != 0
    exp = np.where(has_mant & (exp < 254), exp + np.uint32(1), exp)
    exp = np.minimum(exp, np.uint32(254))
    e8 = np.where((~np.isfinite(raw_sc)) | (raw_sc <= 0.0), np.uint32(0), exp).astype(np.uint8)
    s_u8 = torch.from_numpy(e8)
    sc_f32 = _UE8M0_LUT[s_u8.to(torch.long)]
    inv = torch.where(sc_f32 > 0, 1.0 / sc_f32, torch.zeros_like(sc_f32))
    scaled = (blocks * inv.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(rows, cols)
    w_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return w_u8, s_u8.contiguous()


def unpack_oxil_q3_cpu(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    *,
    cols: int | None = None,
    group_size: int | None = None,
) -> torch.Tensor:
    """Exact CPU unpack/dequant of OXIL-Q3 3-bit LSB-first affine tensor -> float32 [..., rows, cols].

    Each 3 bytes packs 8 unsigned 3-bit integers ``q[j] = (u24 >> (3 * j)) & 7``, with
    ``w = float(q) * float(scale) + float(bias)``.
    """
    qw = qweight.detach().cpu()
    if qw.dtype in (torch.uint32, torch.int32):
        qw = qw.contiguous().view(torch.uint8)
    if qw.dtype != torch.uint8 or qw.ndim not in (2, 3):
        raise ValueError(f"OXIL-Q3 qweight must be 2D/3D uint8, got {tuple(qw.shape)} {qw.dtype}")
    sc = scales.detach().cpu().float()
    bi = biases.detach().cpu().float()
    if sc.shape != bi.shape or sc.ndim != qw.ndim or sc.shape[:-1] != qw.shape[:-1]:
        raise ValueError(f"OXIL-Q3 scales/biases shape mismatch: q={tuple(qw.shape)}, s={tuple(sc.shape)}, b={tuple(bi.shape)}")
    qbytes = int(qw.shape[-1])
    if qbytes % 3 != 0:
        raise ValueError(f"OXIL-Q3 qweight last dim {qbytes} is not divisible by 3")
    inferred_cols = (qbytes // 3) * 8
    if cols is not None and int(cols) != inferred_cols:
        raise ValueError(f"OXIL-Q3 cols={cols} mismatches qweight bytes {qbytes} (implies {inferred_cols})")
    cols = inferred_cols
    n_groups = int(sc.shape[-1])
    if n_groups <= 0 or cols % n_groups != 0:
        raise ValueError(f"OXIL-Q3 cols={cols} not divisible by n_groups={n_groups}")
    gs = cols // n_groups
    if group_size is not None and int(group_size) != gs:
        raise ValueError(f"OXIL-Q3 group_size={group_size} mismatches scales n_groups={n_groups} (implies {gs})")

    lead = qw.shape[:-1]
    n_triplets = qbytes // 3
    triplets = qw.contiguous().reshape(*lead, n_triplets, 3).to(torch.int32)
    u24 = triplets[..., 0] | (triplets[..., 1] << 8) | (triplets[..., 2] << 16)
    shifts = torch.arange(0, 24, 3, dtype=torch.int32)
    q = ((u24.unsqueeze(-1) >> shifts) & 7).reshape(*lead, n_groups, gs).float()
    return (q * sc.unsqueeze(-1) + bi.unsqueeze(-1)).reshape(*lead, cols)


def pack_oxil_q3_cpu(
    w: torch.Tensor,
    *,
    group_size: int = Q3_DEFAULT_GROUP_SIZE,
    sb_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a float weight [..., rows, cols] into OXIL-Q3 (qweight_u8, scales, biases)."""
    wf = w.detach().cpu().float().contiguous()
    if wf.ndim not in (2, 3):
        raise ValueError(f"pack_oxil_q3_cpu expects 2D or 3D weight, got {tuple(wf.shape)}")
    cols = int(wf.shape[-1])
    if cols <= 0 or cols % group_size != 0 or group_size % 8 != 0:
        raise ValueError(f"pack_oxil_q3_cpu requires cols % {group_size} == 0 and group_size % 8 == 0")
    lead = wf.shape[:-1]
    n_groups = cols // group_size
    g = wf.view(*lead, n_groups, group_size)
    lo = g.amin(dim=-1)
    hi = g.amax(dim=-1)
    raw_sc = ((hi - lo) / 7.0).to(sb_dtype)
    raw_bi = lo.to(sb_dtype)
    scf = raw_sc.float()
    bif = raw_bi.float()
    inv = torch.where(scf > 0, 1.0 / scf, torch.zeros_like(scf))
    q = torch.round((g - bif.unsqueeze(-1)) * inv.unsqueeze(-1)).clamp(0, 7).to(torch.int32)
    q8 = q.reshape(*lead, cols // 8, 8)
    shifts = torch.arange(0, 24, 3, dtype=torch.int32)
    u24 = (q8 << shifts).sum(dim=-1)
    b0 = (u24 & 0xFF).to(torch.uint8)
    b1 = ((u24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((u24 >> 16) & 0xFF).to(torch.uint8)
    qw = torch.stack((b0, b1, b2), dim=-1).reshape(*lead, (cols // 8) * 3).contiguous()
    return qw, raw_sc.contiguous(), raw_bi.contiguous()


def fitq_code_id(code: str | int) -> int:
    if isinstance(code, int):
        if code not in FITQ_TILE_WORDS:
            raise ValueError(f"unsupported FITQ code_id {code}")
        return code
    key = str(code).strip().lower()
    if key not in FITQ_CODE_NAME_TO_ID:
        raise ValueError(f"unsupported FITQ code {code!r}")
    return FITQ_CODE_NAME_TO_ID[key]


def repack_fitq_tile_words(canonical: np.ndarray, rows: int, cols: int, code: str | int) -> np.ndarray:
    """Repack canonical FITQ tile-major uint32 words ``[rows/16, cols/16, W]`` (or flat) into
    ``oQh`` v2 Metal/CUDA column-group tile order (exact match to ``fitq::code::repack_tile_words``)."""
    cid = fitq_code_id(code)
    w = FITQ_TILE_WORDS[cid]
    if rows <= 0 or cols <= 0 or rows % 16 != 0 or cols % 16 != 0:
        raise ValueError(f"FITQ matrix shape [{rows}, {cols}] must be positive multiples of 16")
    tr_count = rows // 16
    k_tiles = cols // 16
    src = np.asarray(canonical, dtype=np.uint32).reshape(tr_count, k_tiles, w)
    order = np.asarray(FITQ_TILE_WORD_ORDER[cid], dtype=np.intp)
    q_groups = w // 4
    out = np.empty((tr_count, k_tiles * w), dtype=np.uint32)
    permuted = src[:, :, order].reshape(tr_count, k_tiles, q_groups, 4)
    tile_off = 0
    while tile_off < k_tiles:
        gw = min(KERNEL_COL_GROUP_TILES, k_tiles - tile_off)
        # [tr_count, gw, q_groups, 4] -> [tr_count, q_groups, gw, 4] -> [tr_count, gw * w]
        blk = permuted[:, tile_off : tile_off + gw, :, :].transpose(0, 2, 1, 3).reshape(tr_count, gw * w)
        out[:, tile_off * w : (tile_off + gw) * w] = blk
        tile_off += gw
    return out.reshape(-1)


def unrepack_fitq_tile_words(repacked: np.ndarray, rows: int, cols: int, code: str | int) -> np.ndarray:
    """Inverse of ``repack_fitq_tile_words``: converts ``oQh`` v2 repacked uint32 words back to
    canonical ``[rows/16, cols/16, W]`` uint32 tile order."""
    cid = fitq_code_id(code)
    w = FITQ_TILE_WORDS[cid]
    if rows <= 0 or cols <= 0 or rows % 16 != 0 or cols % 16 != 0:
        raise ValueError(f"FITQ matrix shape [{rows}, {cols}] must be positive multiples of 16")
    tr_count = rows // 16
    k_tiles = cols // 16
    expected = tr_count * k_tiles * w
    src = np.asarray(repacked, dtype=np.uint32).reshape(-1)
    if src.size != expected:
        raise ValueError(f"unrepack_fitq_tile_words expects {expected} words, got {src.size}")
    src2 = src.reshape(tr_count, k_tiles * w)
    order = np.asarray(FITQ_TILE_WORD_ORDER[cid], dtype=np.intp)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(w, dtype=np.intp)
    q_groups = w // 4
    permuted = np.empty((tr_count, k_tiles, w), dtype=np.uint32)
    tile_off = 0
    while tile_off < k_tiles:
        gw = min(KERNEL_COL_GROUP_TILES, k_tiles - tile_off)
        blk = src2[:, tile_off * w : (tile_off + gw) * w].reshape(tr_count, q_groups, gw, 4)
        permuted[:, tile_off : tile_off + gw, :] = blk.transpose(0, 2, 1, 3).reshape(tr_count, gw, w)
        tile_off += gw
    return permuted[:, :, inv_order].copy()


def _extract_ring_windows_np(coarse: np.ndarray, n_vals: int, cid: int) -> np.ndarray:
    """Vectorized MSB-first tail-biting window extractor for ``coarse`` of shape ``[..., w_c]`` uint32.
    Returns ``[..., n_steps]`` uint32 windows."""
    n_steps = n_vals // 4
    ks_c = FITQ_COARSE_STEP_BITS[cid]
    l_bits = FITQ_WINDOW_BITS[cid]
    b_bits = n_steps * ks_c
    w_c = coarse.shape[-1]
    lead = coarse.shape[:-1]
    cw = coarse.reshape(-1, w_c)
    out = np.empty((cw.shape[0], n_steps), dtype=np.uint32)

    if b_bits == 32 * w_c:
        for t in range(n_steps):
            end = (t + 1) * ks_c
            start = (end + b_bits - l_bits) % b_bits
            wi = start >> 5
            sh = start & 31
            if sh == 0:
                raw = cw[:, wi]
            else:
                nxt = 0 if (wi + 1 == w_c) else (wi + 1)
                raw = (cw[:, wi] << np.uint32(sh)) | (cw[:, nxt] >> np.uint32(32 - sh))
            out[:, t] = raw if l_bits == 32 else (raw >> np.uint32(32 - l_bits))
    else:
        for t in range(n_steps):
            end = (t + 1) * ks_c
            acc = np.zeros(cw.shape[0], dtype=np.uint32)
            for j in range(l_bits - 1, -1, -1):
                pos = (end + b_bits - 1 - j) % b_bits
                bit = (cw[:, pos >> 5] >> np.uint32(31 - (pos & 31))) & np.uint32(1)
                acc = (acc << np.uint32(1)) | bit
            out[:, t] = acc
    return out.reshape(*lead, n_steps)


def _decode_ring_batch_np(words_u32: np.ndarray, n_vals: int, cid: int) -> np.ndarray:
    """Decode batch of canonical FITQ rings ``[..., ring_words]`` uint32 -> ``[..., n_vals]`` uint8."""
    if n_vals <= 0 or n_vals % 32 != 0:
        raise ValueError(f"FITQ ring length {n_vals} must be a positive multiple of 32")
    n_steps = n_vals // 4
    ks_c = FITQ_COARSE_STEP_BITS[cid]
    f_bits = FITQ_FINE_BITS[cid]
    w_c = (n_steps * ks_c + 31) // 32
    w_f = (n_steps * f_bits) // 8
    total_w = w_c + w_f
    arr = np.asarray(words_u32, dtype=np.uint32)
    if arr.shape[-1] != total_w:
        raise ValueError(f"FITQ {FITQ_CODE_ID_TO_NAME[cid]} n={n_vals} expects {total_w} words, got {arr.shape[-1]}")

    lead = arr.shape[:-1]
    flat = arr.reshape(-1, total_w)
    m = flat.shape[0]
    coarse = flat[:, :w_c]
    fine = flat[:, w_c:]
    wins = _extract_ring_windows_np(coarse, n_vals, cid)  # [m, n_steps]

    out_u32 = np.empty((m, n_steps), dtype=np.uint32)
    with np.errstate(over="ignore"):
        if f_bits == 0:
            # Monolithic SyAv family: t1p5, t2, t2p5, t3
            k_arr = np.asarray(FITQ_SYAV_K, dtype=np.uint32)
            for p in range(4):
                sl = wins[:, p::4]
                r1 = sl * k_arr[p]
                y = r1 & np.uint32(0x87878787)
                out_u32[:, p::4] = (y + (y << np.uint32(4))) + r1
        else:
            # Split-trellis family: t3p5 (Q2+2b), t4 (Q3+2b), t5 (Q3+3b), t6 (Q3+4b)
            k0_arr = np.asarray(FITQ_STEP_K0, dtype=np.uint32)
            k1_arr = np.asarray(FITQ_STEP_K1, dtype=np.uint32)
            cv = np.empty((m, n_steps), dtype=np.uint32)
            for p in range(4):
                sl = wins[:, p::4]
                a = sl * k0_arr[p]
                c = (a & np.uint32(0x0F0F0F0F)) + ((a >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
                if cid != 3:  # Q3 codes: t4, t5, t6
                    b = sl * k1_arr[p]
                    c = c + (b & np.uint32(0x0F0F0F0F))
                cv[:, p::4] = c

            fv = np.empty((m, n_steps), dtype=np.uint32)
            if f_bits == 2:
                for t in range(n_steps):
                    fv[:, t] = (fine[:, t >> 2] >> np.uint32(2 * (t & 3))) & np.uint32(0x03030303)
                out_u32 = cv + (fv << np.uint32(2))
            elif f_bits == 4:
                for t in range(n_steps):
                    fv[:, t] = (fine[:, t >> 1] >> np.uint32(4 * (t & 1))) & np.uint32(0x0F0F0F0F)
                out_u32 = (cv << np.uint32(2)) + fv + (fv << np.uint32(1))
            else:  # f_bits == 3 (t5)
                for t in range(n_steps):
                    g = t >> 3
                    u0 = fine[:, 3 * g]
                    u1 = fine[:, 3 * g + 1]
                    u2 = fine[:, 3 * g + 2]
                    rem = t & 7
                    if rem == 0:
                        f_t = u0 & np.uint32(0x07070707)
                    elif rem == 1:
                        f_t = (u0 >> np.uint32(3)) & np.uint32(0x07070707)
                    elif rem == 2:
                        f_t = u1 & np.uint32(0x07070707)
                    elif rem == 3:
                        f_t = (u1 >> np.uint32(3)) & np.uint32(0x07070707)
                    elif rem == 4:
                        f_t = u2 & np.uint32(0x07070707)
                    elif rem == 5:
                        f_t = (u2 >> np.uint32(3)) & np.uint32(0x07070707)
                    elif rem == 6:
                        f_t = ((u0 >> np.uint32(6)) & np.uint32(0x03030303)) | (
                            (u1 >> np.uint32(4)) & np.uint32(0x04040404)
                        )
                    else:
                        f_t = ((u1 >> np.uint32(7)) & np.uint32(0x01010101)) | (
                            (u2 >> np.uint32(5)) & np.uint32(0x06060606)
                        )
                    fv[:, t] = f_t
                out_u32 = (cv << np.uint32(2)) + ((fv << np.uint32(3)) - fv)

    # Little-endian 4 bytes per uint32 step
    out_bytes = np.ascontiguousarray(out_u32, dtype="<u4").view(np.uint8).reshape(*lead, n_vals)
    return out_bytes


def decode_fitq_ring_np(words_u32: np.ndarray, n_vals: int, code: str | int) -> np.ndarray:
    """Decode one canonical FITQ ring of ``n_vals`` values -> 1D uint8 array of length ``n_vals``."""
    return _decode_ring_batch_np(np.asarray(words_u32, dtype=np.uint32), n_vals, fitq_code_id(code))


def decode_fitq_tiles_repacked_np(
    words_repacked: np.ndarray, rows: int, cols: int, code: str | int
) -> np.ndarray:
    """Decode ``oQh`` v2 pre-repacked uint32 tile words -> uint8 ``[rows, cols]``."""
    cid = fitq_code_id(code)
    canonical = unrepack_fitq_tile_words(words_repacked, rows, cols, cid)  # [n_tiles, k_tiles, W]
    q_tiles = _decode_ring_batch_np(canonical, 256, cid)  # [n_tiles, k_tiles, 256]
    n_tiles, k_tiles = rows // 16, cols // 16
    return q_tiles.reshape(n_tiles, k_tiles, 16, 16).transpose(0, 2, 1, 3).reshape(rows, cols)


def unpack_fitq_signs(words: np.ndarray | torch.Tensor, n: int) -> np.ndarray:
    """Unpack ``n`` LSB-first sign bits from uint32/int32 words -> float32 ``[n]`` (+1.0 for 0, -1.0 for 1)."""
    if isinstance(words, torch.Tensor):
        w_np = words.detach().cpu().contiguous().numpy().view(np.uint32).reshape(-1)
    else:
        w_np = np.asarray(words).view(np.uint32).reshape(-1)
    expected = (n + 31) // 32
    if w_np.size != expected:
        raise ValueError(f"FITQ sign vector n={n} expects {expected} uint32 words, got {w_np.size}")
    rem = n % 32
    if rem != 0 and int(w_np[-1] >> np.uint32(rem)) != 0:
        raise ValueError(f"non-zero unused high sign bits in final word for n={n}")
    bits = ((w_np[:, None] >> np.arange(32, dtype=np.uint32)[None, :]) & np.uint32(1)).reshape(-1)[:n]
    return np.where(bits != 0, -1.0, 1.0).astype(np.float32)


def pack_fitq_signs(signs: np.ndarray | torch.Tensor) -> np.ndarray:
    """Pack sign values (``< 0`` or bool/int ``1`` -> bit 1, else bit 0) LSB-first into uint32 words."""
    if isinstance(signs, torch.Tensor):
        arr = signs.detach().cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(signs).reshape(-1)
    n = arr.size
    if arr.dtype.kind == "f":
        neg = (arr < 0).astype(np.uint32)
    else:
        neg = (arr != 0).astype(np.uint32)
    n_words = (n + 31) // 32
    padded = np.zeros(n_words * 32, dtype=np.uint32)
    padded[:n] = neg
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    return np.bitwise_or.reduce(padded.reshape(n_words, 32) << shifts, axis=1).astype(np.uint32)


def fwht_block(x: torch.Tensor, block: int) -> torch.Tensor:
    """Normalized block Sylvester Walsh-Hadamard transform ``H_block`` along the last dimension."""
    if block <= 0 or (block & (block - 1)) != 0 or x.shape[-1] % block != 0:
        raise ValueError(f"FWHT block={block} must be a power of 2 dividing {x.shape[-1]}")
    if block == 1:
        return x.clone()
    orig_shape = x.shape
    y = x.reshape(*orig_shape[:-1], orig_shape[-1] // block, block)
    h = 1
    while h < block:
        y = y.reshape(*orig_shape[:-1], orig_shape[-1] // block, block // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    y = y.reshape(orig_shape)
    return y * (1.0 / math.sqrt(float(block)))


def dequantize_fitq_matrix_cpu(
    words_repacked: np.ndarray | torch.Tensor,
    rscale: np.ndarray | torch.Tensor,
    isign: np.ndarray | torch.Tensor | None,
    osign: np.ndarray | torch.Tensor | None,
    rows: int,
    cols: int,
    code: str | int,
    rot_in: int,
    rot_out: int,
) -> torch.Tensor:
    """Exact CPU FITQ v1.0 / oQh v2 matrix dequantization -> float32 ``[rows, cols]``.

    Matches ``oxil_models::fitq::oqh::dequantize_oqh_v2_dense_cpu``:
    ``W = diag(osign) @ H_{rot_out} @ W_tilde @ H_{rot_in} @ diag(isign)`` in float64, rounded once to float32.
    """
    cid = fitq_code_id(code)
    if isinstance(words_repacked, torch.Tensor):
        w_np = words_repacked.detach().cpu().contiguous().numpy().view(np.uint32)
    else:
        w_np = np.asarray(words_repacked).view(np.uint32)
    rs = torch.as_tensor(rscale, dtype=torch.float32, device="cpu").reshape(rows)
    q = decode_fitq_tiles_repacked_np(w_np, rows, cols, cid)
    centre = FITQ_CENTRE[cid]
    w_tilde = (torch.from_numpy(q.astype(np.float32)) - centre) * rs[:, None]
    work = w_tilde.double()
    if rot_in > 1:
        work = fwht_block(work, rot_in)
        if isign is not None:
            sin = torch.from_numpy(unpack_fitq_signs(isign, cols)).double()
            work = work * sin[None, :]
    if rot_out > 1:
        work = fwht_block(work.t().contiguous(), rot_out).t().contiguous()
        if osign is not None:
            sout = torch.from_numpy(unpack_fitq_signs(osign, rows)).double()
            work = work * sout[:, None]
    return work.float()


# ====================================================================================================
# LinearPart modules: M5DenseLinearPart & M5MXFP8LinearPart
# ====================================================================================================

@contextlib.contextmanager
def _fp32_highest():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


class M5DenseLinearPart(nn.Module):
    """Dense BF16 / F16 / F32 linear weight shard implementing the Mistral 5 LinearPart contract."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"M5DenseLinearPart expects 2D BF16/F16/F32 weight, got {tuple(weight.shape)} {weight.dtype}")
        self.register_buffer("weight", weight.contiguous(), persistent=False)
        self._rows = int(weight.shape[0])
        self._cols = int(weight.shape[1])

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def nbytes(self) -> int:
        return int(self.weight.numel() * self.weight.element_size())

    @property
    def qtype_name(self) -> str:
        return {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}[self.weight.dtype]

    @property
    def dtype_label(self) -> str:
        return self.qtype_name

    def dequantize_cpu(self) -> torch.Tensor:
        return self.weight.detach().cpu().float().contiguous()

    def slice_rows(self, r0: int, r1: int) -> "M5DenseLinearPart":
        r0, r1 = int(r0), int(r1)
        if not (0 <= r0 < r1 <= self._rows):
            raise ValueError(f"row slice [{r0}, {r1}) out of bounds for rows={self._rows}")
        return M5DenseLinearPart(self.weight[r0:r1].contiguous())

    def slice_cols(self, c0: int, c1: int, *, fp32_fallback: bool = False) -> "M5DenseLinearPart":
        del fp32_fallback
        c0, c1 = int(c0), int(c1)
        if not (0 <= c0 < c1 <= self._cols):
            raise ValueError(f"col slice [{c0}, {c1}) out of bounds for cols={self._cols}")
        return M5DenseLinearPart(self.weight[:, c0:c1].contiguous())

    def forward(self, x: torch.Tensor, fp32: bool = False) -> torch.Tensor:
        if x.shape[-1] != self._cols:
            raise ValueError(f"x has {x.shape[-1]} features, weight expects {self._cols}")
        lead = x.shape[:-1]
        out_dtype = torch.float32 if fp32 else x.dtype
        x2 = x.reshape(-1, self._cols)
        if x2.shape[0] == 0:
            return torch.empty(*lead, self._rows, dtype=out_dtype, device=x.device)
        if not fp32:
            with _fp32_highest():
                y = x2.to(self.weight.dtype) @ self.weight.t()
        elif self.weight.dtype == torch.bfloat16 and x2.dtype == torch.bfloat16 and x2.is_cuda:
            y = torch.mm(x2, self.weight.t(), out_dtype=torch.float32)
        else:
            xin = x2.float()
            y = torch.empty((xin.shape[0], self._rows), dtype=torch.float32, device=x.device)
            step = 8192 if self._rows >= 32768 else self._rows
            with _fp32_highest():
                for r0 in range(0, self._rows, step):
                    r1 = min(self._rows, r0 + step)
                    y[:, r0:r1] = xin @ self.weight[r0:r1].float().t()
        return y.to(out_dtype).reshape(*lead, self._rows)


class M5MXFP8LinearPart(nn.Module):
    """OCP MXFP8 (FP8 E4M3FN + UE8M0 block-32) linear weight shard implementing LinearPart."""

    qtype_name: str = "MXFP8"
    dtype_label: str = "MXFP8"

    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor):
        super().__init__()
        w = weight.view(torch.uint8) if weight.dtype == torch.float8_e4m3fn else weight
        if w.dtype != torch.uint8 or w.ndim != 2:
            raise ValueError(f"M5MXFP8LinearPart weight must be 2D uint8/float8_e4m3fn, got {tuple(w.shape)} {w.dtype}")
        if weight_scale.dtype != torch.uint8 or weight_scale.ndim != 2:
            raise ValueError(
                f"M5MXFP8LinearPart weight_scale must be 2D uint8, got {tuple(weight_scale.shape)} {weight_scale.dtype}"
            )
        rows, cols = int(w.shape[0]), int(w.shape[1])
        if cols <= 0 or cols % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(f"M5MXFP8LinearPart cols={cols} must be a positive multiple of {MXFP8_BLOCK_SIZE}")
        if tuple(weight_scale.shape) != (rows, cols // MXFP8_BLOCK_SIZE):
            raise ValueError(
                f"M5MXFP8LinearPart scale shape {tuple(weight_scale.shape)} != {(rows, cols // MXFP8_BLOCK_SIZE)}"
            )
        self.register_buffer("weight", w.contiguous(), persistent=False)
        self.register_buffer("weight_scale", weight_scale.contiguous(), persistent=False)
        self._rows = rows
        self._cols = cols

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def nbytes(self) -> int:
        return int(self.weight.numel() + self.weight_scale.numel())

    def dequantize_cpu(self) -> torch.Tensor:
        return dequantize_mxfp8_cpu(self.weight, self.weight_scale)

    def slice_rows(self, r0: int, r1: int) -> "M5MXFP8LinearPart":
        r0, r1 = int(r0), int(r1)
        if not (0 <= r0 < r1 <= self._rows):
            raise ValueError(f"row slice [{r0}, {r1}) out of bounds for rows={self._rows}")
        return M5MXFP8LinearPart(self.weight[r0:r1].contiguous(), self.weight_scale[r0:r1].contiguous())

    def slice_cols(
        self, c0: int, c1: int, *, fp32_fallback: bool = False
    ) -> "M5MXFP8LinearPart | M5DenseLinearPart":
        c0, c1 = int(c0), int(c1)
        if not (0 <= c0 < c1 <= self._cols):
            raise ValueError(f"col slice [{c0}, {c1}) out of bounds for cols={self._cols}")
        if c0 == 0 and c1 == self._cols:
            return self
        new_cols = c1 - c0
        if c0 % MXFP8_BLOCK_SIZE == 0 and new_cols % MXFP8_BLOCK_SIZE == 0:
            s0, s1 = c0 // MXFP8_BLOCK_SIZE, c1 // MXFP8_BLOCK_SIZE
            return M5MXFP8LinearPart(
                self.weight[:, c0:c1].contiguous(),
                self.weight_scale[:, s0:s1].contiguous(),
            )
        sub = self.dequantize_cpu()[:, c0:c1].contiguous()
        out_w = sub if fp32_fallback else sub.to(torch.bfloat16)
        if self.weight.device.type != "cpu":
            out_w = out_w.to(self.weight.device)
        return M5DenseLinearPart(out_w)

    def _dequant_chunk_cuda(
        self, r0: int, r1: int, out_dtype: torch.dtype, lib: ctypes.CDLL | None
    ) -> torch.Tensor:
        nrows = r1 - r0
        w_sub = self.weight[r0:r1].contiguous()
        s_sub = self.weight_scale[r0:r1].contiguous()
        if lib is not None:
            out = torch.empty((nrows, self._cols), dtype=out_dtype, device=w_sub.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(w_sub.device).cuda_stream)
            if out_dtype == torch.bfloat16:
                rc = lib.mxfp8_dequant_bf16(w_sub.data_ptr(), s_sub.data_ptr(), out.data_ptr(), nrows, self._cols, stream)
            elif out_dtype == torch.float16:
                rc = lib.mxfp8_dequant_f16(w_sub.data_ptr(), s_sub.data_ptr(), out.data_ptr(), nrows, self._cols, stream)
            else:
                rc = lib.mxfp8_dequant_fp32(w_sub.data_ptr(), s_sub.data_ptr(), out.data_ptr(), nrows, self._cols, stream)
            _check_cuda_rc(rc, "mxfp8_dequant")
            return out
        # Pure-PyTorch fallback if nvcc unavailable
        vals = torch.nan_to_num(w_sub.view(torch.float8_e4m3fn).float(), nan=0.0)
        s_i32 = s_sub.to(torch.int32)
        sc = torch.where(
            (s_i32 == 0) | (s_i32 == 255),
            torch.zeros(s_i32.shape, dtype=torch.float32, device=w_sub.device),
            (s_i32 << 23).view(torch.float32),
        )
        res = (vals.view(nrows, self._cols // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE) * sc.unsqueeze(-1)).reshape(
            nrows, self._cols
        )
        return res.to(out_dtype)

    def forward(self, x: torch.Tensor, fp32: bool = False) -> torch.Tensor:
        if x.shape[-1] != self._cols:
            raise ValueError(f"x has {x.shape[-1]} features, MXFP8 weight expects {self._cols}")
        lead = x.shape[:-1]
        out_dtype = torch.float32 if fp32 else x.dtype
        x2 = x.reshape(-1, self._cols)
        M = int(x2.shape[0])
        if M == 0:
            return torch.empty(*lead, self._rows, dtype=out_dtype, device=x.device)
        if not x2.is_cuda:
            w_f32 = self.dequantize_cpu()
            y = x2.float() @ w_f32.t()
            return y.to(out_dtype).reshape(*lead, self._rows)

        x2c = x2.contiguous()
        try:
            lib = _get_oxil_cuda_lib(x2c.device)
        except Exception:
            lib = None

        # Fast decode GEMV directly from MXFP8 bytes (no weight materialization!)
        if lib is not None and M <= 8 and x2c.dtype in (torch.bfloat16, torch.float16, torch.float32):
            y = torch.empty((M, self._rows), dtype=out_dtype, device=x2c.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(x2c.device).cuda_stream)
            if x2c.dtype == torch.bfloat16:
                rc = lib.mxfp8_gemv_bf16(
                    x2c.data_ptr(), self.weight.data_ptr(), self.weight_scale.data_ptr(),
                    y.data_ptr(), M, self._rows, self._cols, int(fp32), stream,
                )
            elif x2c.dtype == torch.float16:
                rc = lib.mxfp8_gemv_f16(
                    x2c.data_ptr(), self.weight.data_ptr(), self.weight_scale.data_ptr(),
                    y.data_ptr(), M, self._rows, self._cols, int(fp32), stream,
                )
            else:
                rc = lib.mxfp8_gemv_fp32(
                    x2c.data_ptr(), self.weight.data_ptr(), self.weight_scale.data_ptr(),
                    y.data_ptr(), M, self._rows, self._cols, stream,
                )
            _check_cuda_rc(rc, "mxfp8_gemv")
            return y.reshape(*lead, self._rows)

        # Prefill / batched path: chunked dequant + cuBLAS GEMM
        mm_dtype = torch.float32 if x2c.dtype == torch.float32 else x2c.dtype
        y = torch.empty((M, self._rows), dtype=out_dtype, device=x2c.device)
        step = 8192 if self._rows >= 32768 else self._rows
        with _fp32_highest():
            for r0 in range(0, self._rows, step):
                r1 = min(self._rows, r0 + step)
                wc = self._dequant_chunk_cuda(r0, r1, mm_dtype, lib)
                if mm_dtype == torch.float32:
                    y[:, r0:r1] = x2c @ wc.t()
                elif fp32:
                    y[:, r0:r1] = torch.mm(x2c, wc.t(), out_dtype=torch.float32)
                else:
                    y[:, r0:r1] = torch.mm(x2c, wc.t())
        return y.reshape(*lead, self._rows)


# ====================================================================================================
# Routed MoE Expert Stages: OxilAffineExpertStage (Q3) & OxilFITQExpertStage (FITQ v1.0 / oQh v2)
# ====================================================================================================

class OxilAffineExpertStage:
    """OXIL-Q3 3-bit affine MoE stage satisfying the ``Relu2Experts`` stage contract."""

    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        biases: torch.Tensor,
        rows: int,
        cols: int,
        group_size: int = Q3_DEFAULT_GROUP_SIZE,
    ):
        qw = qweight.view(torch.uint8) if qweight.dtype in (torch.uint32, torch.int32) else qweight
        if qw.dtype != torch.uint8 or qw.ndim != 3:
            raise ValueError(f"OxilAffineExpertStage qweight must be 3D uint8, got {tuple(qw.shape)} {qw.dtype}")
        E = int(qw.shape[0])
        rows, cols, group_size = int(rows), int(cols), int(group_size)
        if cols <= 0 or cols % 8 != 0 or cols % group_size != 0 or group_size % 8 != 0:
            raise ValueError(f"Invalid OXIL-Q3 geometry rows={rows}, cols={cols}, group_size={group_size}")
        expected_qbytes = (cols // 8) * 3
        expected_groups = cols // group_size
        if tuple(qw.shape) != (E, rows, expected_qbytes):
            raise ValueError(f"qweight shape {tuple(qw.shape)} != {(E, rows, expected_qbytes)}")
        if tuple(scales.shape) != (E, rows, expected_groups) or tuple(biases.shape) != (E, rows, expected_groups):
            raise ValueError(
                f"scales/biases shapes {tuple(scales.shape)}/{tuple(biases.shape)} != {(E, rows, expected_groups)}"
            )
        if scales.dtype != biases.dtype or scales.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"scales/biases must match and be BF16 or F16, got {scales.dtype}/{biases.dtype}")

        self.E = E
        self.rows = rows
        self.cols = cols
        self.group_size = group_size
        self.qweight = qw.contiguous()
        self.scales = scales.contiguous()
        self.biases = biases.contiguous()
        self.device = self.qweight.device

    @property
    def nbytes(self) -> int:
        return int(
            self.qweight.numel() * self.qweight.element_size()
            + self.scales.numel() * self.scales.element_size()
            + self.biases.numel() * self.biases.element_size()
        )

    def to(self, device: str | torch.device) -> "OxilAffineExpertStage":
        dev = torch.device(device)
        self.qweight = self.qweight.to(dev)
        self.scales = self.scales.to(dev)
        self.biases = self.biases.to(dev)
        self.device = dev
        return self

    def dense(self, e: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        e = int(e)
        if not (0 <= e < self.E):
            raise IndexError(f"expert {e} out of bounds for E={self.E}")
        w = unpack_oxil_q3_cpu(
            self.qweight[e], self.scales[e], self.biases[e], cols=self.cols, group_size=self.group_size
        )
        return w.to(dtype)

    def run(
        self, x: torch.Tensor, ids: torch.Tensor, shared: bool, pass_index=None
    ) -> torch.Tensor:
        del pass_index
        T, k = int(ids.shape[0]), int(ids.shape[1])
        R = T * k
        if R == 0:
            return torch.empty((0, self.rows), dtype=torch.float32, device=x.device)

        flat_ids = ids.reshape(-1)
        if not x.is_cuda:
            out = torch.zeros((R, self.rows), dtype=torch.float32, device=x.device)
            xin = x.float()
            for e in flat_ids.unique().tolist():
                if e < 0:
                    continue
                sel = (flat_ids == e).nonzero(as_tuple=True)[0]
                rows_in = xin[sel // k] if shared else xin[sel]
                out[sel] = rows_in @ self.dense(e, torch.float32).t()
            return out

        if R > 32768 and not torch.cuda.is_current_stream_capturing():
            t_step = max(1, 32768 // max(k, 1))
            chunks = []
            for t0 in range(0, T, t_step):
                t1 = min(T, t0 + t_step)
                x_sub = x[t0:t1] if shared else x[t0 * k : t1 * k]
                chunks.append(self.run(x_sub, ids[t0:t1], shared))
            return torch.cat(chunks, dim=0)

        lib = _get_oxil_cuda_lib(x.device)
        ids_i32 = flat_ids.to(device=x.device, dtype=torch.int32).contiguous()
        act_div = k if shared else 1
        sb_is_f16 = int(self.scales.dtype == torch.float16)
        xc = x.contiguous()
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        prefill_min_r = int(os.getenv("KAILLM_OXIL_Q3_PREFILL_MIN_R", "2048"))

        if R <= prefill_min_r:
            out = torch.empty((R, self.rows), dtype=torch.float32, device=x.device)
            if xc.dtype == torch.bfloat16:
                rc = lib.oxil_q3_moe_gemv_bf16(
                    xc.data_ptr(), self.qweight.data_ptr(), self.scales.data_ptr(), self.biases.data_ptr(),
                    ids_i32.data_ptr(), out.data_ptr(), R, act_div, self.rows, self.cols,
                    self.group_size, sb_is_f16, stream,
                )
            elif xc.dtype == torch.float16:
                rc = lib.oxil_q3_moe_gemv_f16(
                    xc.data_ptr(), self.qweight.data_ptr(), self.scales.data_ptr(), self.biases.data_ptr(),
                    ids_i32.data_ptr(), out.data_ptr(), R, act_div, self.rows, self.cols,
                    self.group_size, sb_is_f16, stream,
                )
            else:
                xf = xc.float().contiguous()
                rc = lib.oxil_q3_moe_gemv_f32(
                    xf.data_ptr(), self.qweight.data_ptr(), self.scales.data_ptr(), self.biases.data_ptr(),
                    ids_i32.data_ptr(), out.data_ptr(), R, act_div, self.rows, self.cols,
                    self.group_size, sb_is_f16, stream,
                )
            _check_cuda_rc(rc, "oxil_q3_moe_gemv")
            return out

        # Zero-host-sync CUDA-graph-safe batched decode & prefill: chunked dequant + grouped_moe_triton Tensor Cores.
        from ..inkling.iq_cuda import (
            build_expert_tiles_chunk_gpu,
            default_expert_chunk,
            get_bf16_workspace,
            get_fp16_workspace,
            sort_tokens_by_expert,
        )
        from ..inkling.moe_triton import grouped_moe_triton

        dev = x.device
        mm_dtype = torch.float16 if xc.dtype == torch.float16 else torch.bfloat16
        xm = xc if xc.dtype == mm_dtype else xc.to(mm_dtype).contiguous()
        out = torch.zeros((R, self.rows), dtype=torch.float32, device=dev)
        perm, offs = sort_tokens_by_expert(ids_i32, self.E)
        perm32 = perm.to(torch.int32).contiguous()
        total_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
        e_chunk = min(256, self.E, max(64 if total_gb >= 40.0 else 1, default_expert_chunk(dev, self.E, rows=self.rows, cols=self.cols, use_fp8=False)))
        bm = 16 if R < 4096 else (32 if R < 16384 else 64)
        q_buf_full = (
            get_fp16_workspace(dev, e_chunk, self.rows, self.cols)
            if mm_dtype == torch.float16
            else get_bf16_workspace(dev, e_chunk, self.rows, self.cols)
        )
        deq_fn = lib.oxil_q3_moe_dequant_f16 if mm_dtype == torch.float16 else lib.oxil_q3_moe_dequant_bf16
        e_all = getattr(self, "_e_arange_cuda", None)
        if e_all is None or e_all.device != dev:
            e_all = torch.arange(self.E, dtype=torch.int32, device=dev)
            self._e_arange_cuda = e_all
        for e_start in range(0, self.E, e_chunk):
            e_count = min(e_chunk, self.E - e_start)
            buf = q_buf_full[:e_count]
            sub_e = e_all[e_start : e_start + e_count]
            t0, t1, te = build_expert_tiles_chunk_gpu(offs, R, e_start, e_count, bm)
            rc = deq_fn(
                self.qweight.data_ptr(), self.scales.data_ptr(), self.biases.data_ptr(),
                sub_e.data_ptr(), buf.data_ptr(), e_count, self.rows, self.cols,
                self.group_size, sb_is_f16, stream,
            )
            _check_cuda_rc(rc, "oxil_q3_moe_dequant")
            grouped_moe_triton(
                xm, buf, perm32, t0, t1, te,
                top_k=k, shared_x=shared, x_is_sorted=False, scatter_y=True,
                scalar_scale=1.0, bm=bm, out=out, offs=offs, e_start=e_start,
            )
        return out


class OxilFITQExpertStage:
    """OXIL FITQ v1.0 / ``oQh`` v2 trellis MoE stage satisfying the ``Relu2Experts`` stage contract.

    Stores pre-repacked column-group ``words`` in a flat 1D slab indexed by ``word_offsets [E+1]``
    and per-expert ``expert_codes [E]`` so both homogeneous and heterogeneous mixed-code layers
    execute cleanly on CPU and CUDA.
    """

    def __init__(
        self,
        words: torch.Tensor,
        rscale: torch.Tensor,
        isign: torch.Tensor | None,
        osign: torch.Tensor | None,
        expert_codes: torch.Tensor,
        word_offsets: torch.Tensor,
        rows: int,
        cols: int,
        rot_in: int,
        rot_out: int,
        shared_isign: bool = False,
    ):
        rows, cols = int(rows), int(cols)
        rot_in, rot_out = int(rot_in), int(rot_out)
        if rows <= 0 or cols <= 0 or rows % 16 != 0 or cols % 16 != 0:
            raise ValueError(f"FITQ stage shape ({rows}, {cols}) must be positive multiples of 16")
        if rot_in not in _VALID_ROT_IN or cols % rot_in != 0:
            raise ValueError(f"Invalid FITQ rot_in={rot_in} for cols={cols}")
        if rot_out not in _VALID_ROT_OUT or rows % rot_out != 0:
            raise ValueError(f"Invalid FITQ rot_out={rot_out} for rows={rows}")
        if rscale.ndim != 2 or rscale.dtype != torch.float32 or int(rscale.shape[1]) != rows:
            raise ValueError(f"FITQ rscale must be float32 [E, {rows}], got {tuple(rscale.shape)} {rscale.dtype}")
        E = int(rscale.shape[0])
        if expert_codes.dtype != torch.uint8 or tuple(expert_codes.shape) != (E,):
            raise ValueError(f"FITQ expert_codes must be uint8 [{E}], got {tuple(expert_codes.shape)} {expert_codes.dtype}")
        if word_offsets.dtype != torch.int64 or tuple(word_offsets.shape) != (E + 1,):
            raise ValueError(f"FITQ word_offsets must be int64 [{E + 1}], got {tuple(word_offsets.shape)} {word_offsets.dtype}")

        # Keep raw 32-bit unsigned bit patterns as contiguous int32 for universal PyTorch CPU/CUDA op support.
        w_i32 = words.contiguous().view(torch.int32).reshape(-1)
        n_tiles = (rows // 16) * (cols // 16)
        codes_list = expert_codes.detach().cpu().tolist()
        offs_list = word_offsets.detach().cpu().tolist()
        for e in range(E):
            cid = int(codes_list[e])
            if cid not in FITQ_TILE_WORDS:
                raise ValueError(f"expert {e}: invalid FITQ code_id {cid}")
            need = n_tiles * FITQ_TILE_WORDS[cid]
            if offs_list[e] < 0 or offs_list[e + 1] - offs_list[e] != need or offs_list[e + 1] > int(w_i32.numel()):
                raise ValueError(
                    f"expert {e}: word_offsets [{offs_list[e]}, {offs_list[e + 1]}) invalid for code_id={cid} "
                    f"(expected {need} words, total={int(w_i32.numel())})"
                )

        isign_words_per = (cols + 31) // 32
        osign_words_per = (rows + 31) // 32
        is_t: torch.Tensor | None = None
        if isign is not None and rot_in > 1:
            is_flat = isign.contiguous().view(torch.int32)
            expected_is = (1 if shared_isign else E) * isign_words_per
            if int(is_flat.numel()) != expected_is:
                raise ValueError(f"FITQ isign numel {int(is_flat.numel())} != expected {expected_is}")
            is_t = is_flat.reshape(1 if shared_isign else E, isign_words_per).contiguous()
        os_t: torch.Tensor | None = None
        if osign is not None and rot_out > 1:
            os_flat = osign.contiguous().view(torch.int32)
            expected_os = E * osign_words_per
            if int(os_flat.numel()) != expected_os:
                raise ValueError(f"FITQ osign numel {int(os_flat.numel())} != expected {expected_os}")
            os_t = os_flat.reshape(E, osign_words_per).contiguous()

        self.E = E
        self.rows = rows
        self.cols = cols
        self.rot_in = rot_in
        self.rot_out = rot_out
        self.shared_isign = bool(shared_isign) or (is_t is None)
        self.words = w_i32
        self.rscale = rscale.contiguous()
        self.isign = is_t
        self.osign = os_t
        self.expert_codes = expert_codes.contiguous()
        self.word_offsets = word_offsets.contiguous()
        self.uniform_code = int(codes_list[0]) if (E > 0 and len(set(codes_list)) == 1) else -1
        self._offs_cpu: list[int] = [int(v) for v in offs_list]
        self._codes_cpu: list[int] = [int(v) for v in codes_list]
        self.device = self.words.device

    @property
    def nbytes(self) -> int:
        total = (
            self.words.numel() * 4
            + self.rscale.numel() * 4
            + self.expert_codes.numel()
            + self.word_offsets.numel() * 8
        )
        if self.isign is not None:
            total += self.isign.numel() * 4
        if self.osign is not None:
            total += self.osign.numel() * 4
        return int(total)

    def to(self, device: str | torch.device) -> "OxilFITQExpertStage":
        dev = torch.device(device)
        self.words = self.words.to(dev)
        self.rscale = self.rscale.to(dev)
        self.expert_codes = self.expert_codes.to(dev)
        self.word_offsets = self.word_offsets.to(dev)
        if self.isign is not None:
            self.isign = self.isign.to(dev)
        if self.osign is not None:
            self.osign = self.osign.to(dev)
        self.device = dev
        return self

    def expert_code(self, e: int) -> int:
        return self._codes_cpu[int(e)]

    def _expert_w_tilde_cpu(self, e: int) -> torch.Tensor:
        w0, w1 = self._offs_cpu[e], self._offs_cpu[e + 1]
        cid = self._codes_cpu[e]
        w_np = self.words[w0:w1].detach().cpu().numpy().view(np.uint32)
        q = decode_fitq_tiles_repacked_np(w_np, self.rows, self.cols, cid)
        rs = self.rscale[e].detach().cpu().float()
        return (torch.from_numpy(q.astype(np.float32)) - FITQ_CENTRE[cid]) * rs[:, None]

    def dense(self, e: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        e = int(e)
        if not (0 <= e < self.E):
            raise IndexError(f"expert {e} out of bounds for E={self.E}")
        w0, w1 = self._offs_cpu[e], self._offs_cpu[e + 1]
        cid = self._codes_cpu[e]
        isig = None if self.isign is None else self.isign[0 if self.shared_isign else e]
        osig = None if self.osign is None else self.osign[e]
        w = dequantize_fitq_matrix_cpu(
            self.words[w0:w1], self.rscale[e], isig, osig,
            self.rows, self.cols, cid, self.rot_in, self.rot_out,
        )
        return w.to(dtype)

    def _run_cpu(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        T, k = int(ids.shape[0]), int(ids.shape[1])
        R = T * k
        flat_ids = ids.reshape(-1)
        out = torch.zeros((R, self.rows), dtype=torch.float32, device=x.device)
        xin = x.float()

        # Pre-rotate shared x once when shared_isign & shared
        x_rot_shared: torch.Tensor | None = None
        if shared and (self.rot_in == 1 or self.isign is None or self.shared_isign):
            xr = xin
            if self.rot_in > 1:
                if self.isign is not None:
                    sin = torch.from_numpy(unpack_fitq_signs(self.isign[0], self.cols))
                    xr = xr * sin[None, :]
                xr = fwht_block(xr, self.rot_in)
            x_rot_shared = xr

        for e in flat_ids.unique().tolist():
            if e < 0:
                continue
            sel = (flat_ids == e).nonzero(as_tuple=True)[0]
            if x_rot_shared is not None:
                xr = x_rot_shared[sel // k]
            else:
                xr = xin[sel // k] if shared else xin[sel]
                if self.rot_in > 1:
                    if self.isign is not None:
                        sin = torch.from_numpy(unpack_fitq_signs(self.isign[0 if self.shared_isign else e], self.cols))
                        xr = xr * sin[None, :]
                    xr = fwht_block(xr, self.rot_in)
            w_tilde = self._expert_w_tilde_cpu(e)
            yt = xr @ w_tilde.t()
            if self.rot_out > 1:
                yt = fwht_block(yt, self.rot_out)
                if self.osign is not None:
                    sout = torch.from_numpy(unpack_fitq_signs(self.osign[e], self.rows))
                    yt = yt * sout[None, :]
            out[sel] = yt
        return out

    def run(
        self, x: torch.Tensor, ids: torch.Tensor, shared: bool, pass_index=None
    ) -> torch.Tensor:
        del pass_index
        T, k = int(ids.shape[0]), int(ids.shape[1])
        R = T * k
        if R == 0:
            return torch.empty((0, self.rows), dtype=torch.float32, device=x.device)
        if not x.is_cuda:
            return self._run_cpu(x, ids, shared)
        if R > 32768 and not torch.cuda.is_current_stream_capturing():
            t_step = max(1, 32768 // max(k, 1))
            chunks = []
            for t0 in range(0, T, t_step):
                t1 = min(T, t0 + t_step)
                x_sub = x[t0:t1] if shared else x[t0 * k : t1 * k]
                chunks.append(self.run(x_sub, ids[t0:t1], shared))
            return torch.cat(chunks, dim=0)

        lib = _get_oxil_cuda_lib(x.device)
        ids_i32 = ids.reshape(-1).to(device=x.device, dtype=torch.int32).contiguous()
        act_div = k if shared else 1
        xc = x.contiguous()
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        has_isign = int(self.isign is not None and self.rot_in > 1)
        has_osign = int(self.osign is not None and self.rot_out > 1)
        is_ptr = self.isign.data_ptr() if has_isign else 0
        os_ptr = self.osign.data_ptr() if has_osign else 0
        eff_shared = int(self.shared_isign or self.rot_in <= 1 or not has_isign)
        n_rot_rows = (R // act_div) if (eff_shared and act_div > 1) else R

        prefill_min_r = int(os.getenv("KAILLM_OXIL_FITQ_PREFILL_MIN_R", "2048"))
        if R <= prefill_min_r:
            x_rot = torch.empty((n_rot_rows, self.cols), dtype=torch.float32, device=x.device)
            out = torch.empty((R, self.rows), dtype=torch.float32, device=x.device)
            if xc.dtype == torch.bfloat16:
                fn = lib.oxil_fitq_moe_gemv_bf16
                xin = xc
            elif xc.dtype == torch.float16:
                fn = lib.oxil_fitq_moe_gemv_f16
                xin = xc
            else:
                fn = lib.oxil_fitq_moe_gemv_f32
                xin = xc.float().contiguous()
            rc = fn(
                xin.data_ptr(), self.words.data_ptr(), self.rscale.data_ptr(),
                is_ptr, os_ptr, self.expert_codes.data_ptr(), self.word_offsets.data_ptr(),
                ids_i32.data_ptr(), x_rot.data_ptr(), out.data_ptr(),
                R, act_div, self.rows, self.cols, self.uniform_code,
                self.rot_in, self.rot_out, eff_shared, has_isign, has_osign, stream,
            )
            _check_cuda_rc(rc, "oxil_fitq_moe_gemv")
            return out

        # Prefill / large-R path: rotate input -> chunked W_tilde dequant + grouped_moe_triton (zero host sync) -> rotate output
        mm_dtype = torch.float16 if xc.dtype == torch.float16 else (
            torch.float32 if xc.dtype == torch.float32 else torch.bfloat16
        )
        xm = xc if xc.dtype == mm_dtype else xc.to(mm_dtype)
        x_rot = torch.empty((n_rot_rows, self.cols), dtype=mm_dtype, device=x.device)
        rot_in_act_div = 1 if (eff_shared and act_div > 1) else act_div
        if mm_dtype == torch.bfloat16:
            rot_in_fn = lib.oxil_fitq_rotate_in_bf16_to_bf16
            deq_fn = lib.oxil_fitq_moe_dequant_bf16
        elif mm_dtype == torch.float16:
            rot_in_fn = lib.oxil_fitq_rotate_in_f16_to_f16
            deq_fn = lib.oxil_fitq_moe_dequant_f16
        else:
            rot_in_fn = lib.oxil_fitq_rotate_in_f32_to_f32
            deq_fn = lib.oxil_fitq_moe_dequant_f32

        rc = rot_in_fn(
            xm.data_ptr(), is_ptr, ids_i32.data_ptr(), x_rot.data_ptr(),
            n_rot_rows, rot_in_act_div, self.cols, self.rot_in, eff_shared, has_isign, stream,
        )
        _check_cuda_rc(rc, "oxil_fitq_rotate_in")

        dev = x.device
        y_tilde = torch.zeros((R, self.rows), dtype=torch.float32, device=dev)
        use_div = eff_shared and act_div > 1
        if mm_dtype in (torch.bfloat16, torch.float16):
            from ..inkling.iq_cuda import (
                build_expert_tiles_chunk_gpu,
                default_expert_chunk,
                get_bf16_workspace,
                get_fp16_workspace,
                sort_tokens_by_expert,
            )
            from ..inkling.moe_triton import grouped_moe_triton

            perm, offs = sort_tokens_by_expert(ids_i32, self.E)
            perm32 = perm.to(torch.int32).contiguous()
            total_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
            e_chunk = min(256, self.E, max(64 if total_gb >= 40.0 else 1, default_expert_chunk(dev, self.E, rows=self.rows, cols=self.cols, use_fp8=False)))
            bm = 16 if R < 4096 else (32 if R < 16384 else 64)
            q_buf_full = (
                get_fp16_workspace(dev, e_chunk, self.rows, self.cols)
                if mm_dtype == torch.float16
                else get_bf16_workspace(dev, e_chunk, self.rows, self.cols)
            )
            e_all = getattr(self, "_e_arange_cuda", None)
            if e_all is None or e_all.device != dev:
                e_all = torch.arange(self.E, dtype=torch.int32, device=dev)
                self._e_arange_cuda = e_all
            for e_start in range(0, self.E, e_chunk):
                e_count = min(e_chunk, self.E - e_start)
                buf = q_buf_full[:e_count]
                sub_e = e_all[e_start : e_start + e_count]
                t0, t1, te = build_expert_tiles_chunk_gpu(offs, R, e_start, e_count, bm)
                rc = deq_fn(
                    self.words.data_ptr(), self.rscale.data_ptr(),
                    self.expert_codes.data_ptr(), self.word_offsets.data_ptr(),
                    sub_e.data_ptr(), buf.data_ptr(), e_count, self.rows, self.cols,
                    self.uniform_code, stream,
                )
                _check_cuda_rc(rc, "oxil_fitq_moe_dequant")
                grouped_moe_triton(
                    x_rot, buf, perm32, t0, t1, te,
                    top_k=k if use_div else 1, shared_x=use_div, x_is_sorted=False, scatter_y=True,
                    scalar_scale=1.0, bm=bm, out=y_tilde, offs=offs, e_start=e_start,
                )
        else:
            valid_mask = ids_i32 >= 0
            if not bool(valid_mask.any()):
                return y_tilde
            uniq_e = torch.unique(ids_i32[valid_mask]).to(torch.int32).contiguous()
            chunk_sz = 32
            deq_buf = torch.empty(
                (min(chunk_sz, int(uniq_e.numel())), self.rows, self.cols), dtype=mm_dtype, device=dev
            )
            for start in range(0, int(uniq_e.numel()), chunk_sz):
                sub_e = uniq_e[start : start + chunk_sz].contiguous()
                n_act = int(sub_e.numel())
                buf = deq_buf[:n_act]
                rc = deq_fn(
                    self.words.data_ptr(), self.rscale.data_ptr(),
                    self.expert_codes.data_ptr(), self.word_offsets.data_ptr(),
                    sub_e.data_ptr(), buf.data_ptr(), n_act, self.rows, self.cols,
                    self.uniform_code, stream,
                )
                _check_cuda_rc(rc, "oxil_fitq_moe_dequant")
                for idx_in_chunk, e_val in enumerate(sub_e.tolist()):
                    sel = (ids_i32 == e_val).nonzero(as_tuple=True)[0]
                    rows_in = x_rot[sel // k] if use_div else x_rot[sel]
                    y_tilde[sel] = torch.mm(rows_in, buf[idx_in_chunk].t())

        if self.rot_out <= 1:
            return y_tilde
        y_out = torch.empty_like(y_tilde)
        rc = lib.oxil_fitq_rotate_out_f32(
            y_tilde.data_ptr(), os_ptr, ids_i32.data_ptr(), y_out.data_ptr(),
            R, self.rows, self.rot_out, has_osign, stream,
        )
        _check_cuda_rc(rc, "oxil_fitq_rotate_out_f32")
        return y_out


# ====================================================================================================
# Safetensors header inspection & OXIL directory detection
# ====================================================================================================

def _read_safetensors_header(path: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Read tensor (dtype, shape) metadata from a safetensors header without mapping payload bytes."""
    with path.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"{path}: truncated safetensors JSON header")
    doc = json.loads(hdr_raw.decode("utf-8"))
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for k, v in doc.items():
        if k == "__metadata__":
            continue
        out[k] = (str(v["dtype"]), tuple(int(d) for d in v["shape"]))
    return out


def _resolve_shard_files(root: Path) -> tuple[list[Path], dict[str, Path] | None]:
    index_path = root / "consolidated.safetensors.index.json"
    if index_path.is_file():
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        wm = doc.get("weight_map")
        if isinstance(wm, dict) and wm:
            shards: list[Path] = []
            seen: set[str] = set()
            key_to_shard: dict[str, Path] = {}
            for k, rel in wm.items():
                sp = root / rel
                key_to_shard[k] = sp
                if rel not in seen:
                    seen.add(rel)
                    shards.append(sp)
            return sorted(shards), key_to_shard
    shards = sorted(root.glob("consolidated*.safetensors"))
    return shards, None


def _parse_oqh_json(path: Path) -> dict[str, int]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: omlx_oqh.json must be a JSON object")
    version = doc.get("version")
    if version != 2:
        raise ValueError(f"{path}: unsupported oQh version {version!r} (only version 2 is supported)")
    tensors = doc.get("tensors") or {}
    if not isinstance(tensors, dict):
        raise ValueError(f"{path}: omlx_oqh.tensors must be a JSON object")
    out: dict[str, int] = {}
    for prefix, entry in tensors.items():
        if not isinstance(entry, dict) or "code" not in entry:
            raise ValueError(f"{path}: entry {prefix!r} missing 'code'")
        out[str(prefix)] = fitq_code_id(entry["code"])
    return out


def is_mistral5_oxil_dir(path: str | Path) -> bool:
    """Return ``True`` if ``path`` is a local Mistral 5 OXIL-Q3 or OXIL-FITQ checkpoint directory."""
    root = Path(path).expanduser()
    if not root.is_dir():
        return False
    params = read_params(root)
    if not is_mistral5_params(params):
        return False
    try:
        shards, key_to_shard = _resolve_shard_files(root)
    except (OSError, ValueError):
        return False
    if not shards or not all(p.is_file() for p in shards):
        return False

    # Check omlx_oqh.json first (reject legacy v1 cleanly)
    oqh_path = root / "omlx_oqh.json"
    if oqh_path.is_file():
        try:
            doc = json.loads(oqh_path.read_text(encoding="utf-8"))
            return isinstance(doc, dict) and doc.get("version") == 2
        except (OSError, ValueError):
            return False

    # Inspect keys (fast path via index.json, else shard headers)
    if key_to_shard is not None:
        keys = list(key_to_shard.keys())
    else:
        keys = []
        for sp in shards:
            try:
                keys.extend(_read_safetensors_header(sp).keys())
            except (OSError, ValueError):
                return False

    has_tq_words = False
    has_exp_qweight = False
    has_exp_biases = False
    for k in keys:
        if k == "oqh_signs" or k.endswith(".oqh_signs"):
            return False
        m = _EXPERT_KEY_RE.match(k)
        if m is not None:
            leaf = m.group(4)
            if leaf == "tq_words":
                has_tq_words = True
            elif leaf == "qweight":
                has_exp_qweight = True
            elif leaf == "biases":
                has_exp_biases = True

    if has_tq_words or (has_exp_qweight and has_exp_biases):
        return True

    oxil_q = (params or {}).get("oxil_quant")
    if isinstance(oxil_q, dict):
        fmt = str(oxil_q.get("experts_format", "")).lower()
        if fmt.startswith(("affine_q3", "fitq")):
            return True
    return False


# ====================================================================================================
# Unified M5CheckpointView implementation: M5OxilView
# ====================================================================================================

_ST_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.uint16,
    "I32": torch.int32,
    "U32": torch.uint32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}


class _AlignedSafetensorsHandle:
    """Zero-copy mmap fallback for safetensors shards with 16-byte inter-tensor alignment padding.

    Some exporters (e.g. OXIL-Q3-MTP) pad tensor offsets to 16-byte boundaries, which Rust's
    strict ``safetensors.safe_open`` rejects with ``SafetensorError: invalid offset`` even
    though every ``[start, end)`` slice is strictly in-bounds and non-overlapping.
    """

    def __init__(self, path: Path) -> None:
        self._fp = path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self._mm) < 8:
            self.close()
            raise ValueError(f"{path}: truncated safetensors file")
        (hlen,) = struct.unpack_from("<Q", self._mm, 0)
        self._data_base = 8 + int(hlen)
        if self._data_base > len(self._mm):
            self.close()
            raise ValueError(f"{path}: header length {hlen} exceeds file size {len(self._mm)}")
        raw = json.loads(bytes(self._mm[8 : self._data_base]).decode("utf-8"))
        self._entries: dict[str, tuple[torch.dtype, tuple[int, ...], int, int]] = {}
        data_len = len(self._mm) - self._data_base
        for k, v in raw.items():
            if k == "__metadata__":
                continue
            dt = _ST_DTYPES[str(v["dtype"])]
            sh = tuple(int(d) for d in v["shape"])
            a, b = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            if a < 0 or b < a or b > data_len:
                self.close()
                raise ValueError(f"{path}: tensor {k} offsets [{a}, {b}) out of bounds [0, {data_len}]")
            self._entries[k] = (dt, sh, a, b)

    def _view(self, key: str) -> torch.Tensor:
        dt, sh, a, b = self._entries[key]
        if a == b:
            return torch.empty(sh, dtype=dt)
        mv = memoryview(self._mm)[self._data_base + a : self._data_base + b]
        return torch.frombuffer(mv, dtype=dt).reshape(sh)

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._view(key).clone()

    def get_slice(self, key: str):
        view = self._view(key)

        class _SliceProxy:
            def __getitem__(self, idx):
                return view[idx].clone()

        return _SliceProxy()

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mm = None
        fp = getattr(self, "_fp", None)
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
            self._fp = None


class M5OxilView:
    """Unified ``M5CheckpointView`` over a local Mistral 5 OXIL-Q3 or OXIL-Q2.5-FITQ directory."""

    ARCH: str = ARCH

    def __init__(self, model_dir: str | Path):
        self.root = Path(model_dir).expanduser().resolve()
        params = read_params(self.root)
        if not is_mistral5_params(params):
            raise ValueError(f"{self.root}: missing or invalid Mistral 5 params.json")
        self._params: dict[str, Any] = dict(params)  # type: ignore[arg-type]

        shards, _ = _resolve_shard_files(self.root)
        if not shards:
            raise FileNotFoundError(f"{self.root}: no consolidated*.safetensors shards found")
        for sp in shards:
            if not sp.is_file():
                raise FileNotFoundError(f"{self.root}: missing safetensors shard {sp}")
        self.shard_paths: list[Path] = shards

        # Parse all shard headers once (metadata only, no payload reads).
        self._meta: dict[str, tuple[Path, str, tuple[int, ...]]] = {}
        for sp in self.shard_paths:
            for k, (dt, shp) in _read_safetensors_header(sp).items():
                if k == "oqh_signs" or k.endswith(".oqh_signs"):
                    raise ValueError(f"{self.root}: legacy oQh v1 key {k!r} is unsupported")
                self._meta[k] = (sp, dt, shp)

        oqh_path = self.root / "omlx_oqh.json"
        self._oqh_codes: dict[str, int] = _parse_oqh_json(oqh_path) if oqh_path.is_file() else {}
        self._open_handles: dict[Path, Any] = {}

        # Classify every tensor in the checkpoint.
        self.skipped: list[str] = []
        self._linears: dict[str, tuple[str, str | None, int, int]] = {}
        self._float_keys: list[str] = []
        self._moe_experts: dict[int, set[int]] = {}
        self._embedding_key: str | None = None
        self._embedding_shape: tuple[int, int] | None = None
        self._embedding_type: str = ""

        has_fitq = False
        has_q3 = False
        consumed_scales: set[str] = set()

        # Pass 1: find embeddings, experts, skipped keys, and MXFP8 weight_scale companions.
        for key in sorted(self._meta):
            if _is_skipped_key(key):
                self.skipped.append(key)
                continue
            if key in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
                _, dt, shp = self._meta[key]
                if len(shp) != 2:
                    raise ValueError(f"{key}: expected 2D embedding weight, got {shp}")
                self._embedding_key = key
                self._embedding_shape = (int(shp[0]), int(shp[1]))
                self._embedding_type = dt
                continue
            m = _EXPERT_KEY_RE.match(key)
            if m is not None:
                sub = int(m.group(1))
                eid = int(m.group(2))
                leaf = m.group(4)
                self._moe_experts.setdefault(sub, set()).add(eid)
                if leaf == "tq_words":
                    has_fitq = True
                elif leaf == "qweight":
                    has_q3 = True
                continue
            if key.endswith(".weight") and not _is_conv1d_weight_key(key):
                _, dt, shp = self._meta[key]
                if len(shp) == 2:
                    prefix = key[: -len(".weight")]
                    scale_key = f"{prefix}.weight_scale"
                    if scale_key in self._meta and dt in _MXFP8_DTYPE_NAMES:
                        self._linears[key] = ("mxfp8", scale_key, int(shp[0]), int(shp[1]))
                        consumed_scales.add(scale_key)
                    elif dt in _FLOAT_DTYPE_NAMES:
                        self._linears[key] = ("dense", dt, int(shp[0]), int(shp[1]))
                    else:
                        raise ValueError(f"{key}: unsupported trunk linear dtype {dt} shape {shp}")

        # Pass 2: collect float parameters (everything else not consumed/skipped/expert/linear/embedding).
        for key in sorted(self._meta):
            if _is_skipped_key(key):
                continue
            if key == self._embedding_key or key in self._linears or key in consumed_scales:
                continue
            if _EXPERT_KEY_RE.match(key) is not None:
                continue
            if key.endswith(".qscale_weight"):
                self.skipped.append(key)
                continue
            self._float_keys.append(key)

        if has_fitq and has_q3:
            raise ValueError(f"{self.root}: checkpoint mixes FITQ and OXIL-Q3 routed experts")
        if has_fitq:
            self.format_name = "oxil-fitq"
        elif has_q3:
            self.format_name = "oxil-q3"
        else:
            raise ValueError(f"{self.root}: no OXIL-Q3 (.qweight/.biases) or OXIL-FITQ (.tq_words) experts found")

        self._moe_sublayers: list[int] = sorted(self._moe_experts)

    def close(self) -> None:
        for h in self._open_handles.values():
            if hasattr(h, "close"):
                h.close()
        self._open_handles.clear()

    def __enter__(self) -> "M5OxilView":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _handle(self, shard_path: Path):
        h = self._open_handles.get(shard_path)
        if h is None:
            from safetensors import SafetensorError, safe_open

            try:
                h = safe_open(str(shard_path), framework="pt", device="cpu")
            except SafetensorError as exc:
                if "invalid offset" not in str(exc).lower():
                    raise
                h = _AlignedSafetensorsHandle(shard_path)
            self._open_handles[shard_path] = h
        return h

    def _read_tensor(self, key: str) -> torch.Tensor:
        sp, _, _ = self._meta[key]
        return self._handle(sp).get_tensor(key)

    def _read_slice(self, key: str, row_slice: slice, col_slice: slice | None = None) -> torch.Tensor:
        sp, _, _ = self._meta[key]
        sl = self._handle(sp).get_slice(key)
        if col_slice is None:
            return sl[row_slice].contiguous()
        return sl[row_slice, col_slice].contiguous()

    # ---- M5CheckpointView protocol -----------------------------------------------------------------

    def params_dict(self) -> dict[str, Any]:
        return dict(self._params)

    def tekken_path(self) -> Path | None:
        p = self.root / "tekken.json"
        return p if p.is_file() else None

    def iter_float_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        for key in self._float_keys:
            yield key, self._read_tensor(key)

    def float_release_names(self) -> list[str]:
        return list(self._float_keys)

    def linear_release_names(self) -> list[str]:
        return list(self._linears.keys())

    def linear_rows(self, name: str) -> int:
        return self._linears[name][2]

    def linear_cols(self, name: str) -> int:
        return self._linears[name][3]

    def linear_part(
        self,
        name: str,
        r0: int | None = None,
        r1: int | None = None,
        c0: int | None = None,
        c1: int | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> M5MXFP8LinearPart | M5DenseLinearPart:
        kind, aux, rows, cols = self._linears[name]
        rr0 = 0 if r0 is None else int(r0)
        rr1 = rows if r1 is None else int(r1)
        cc0 = 0 if c0 is None else int(c0)
        cc1 = cols if c1 is None else int(c1)
        if not (0 <= rr0 < rr1 <= rows):
            raise ValueError(f"{name}: row slice [{rr0}, {rr1}) out of bounds for rows={rows}")
        if not (0 <= cc0 < cc1 <= cols):
            raise ValueError(f"{name}: col slice [{cc0}, {cc1}) out of bounds for cols={cols}")

        dev = torch.device(device)
        if kind == "dense":
            col_sl = None if (cc0 == 0 and cc1 == cols) else slice(cc0, cc1)
            w = self._read_slice(name, slice(rr0, rr1), col_sl)
            part: M5MXFP8LinearPart | M5DenseLinearPart = M5DenseLinearPart(w)
            return part.to(dev) if dev.type != "cpu" else part

        assert aux is not None
        if cc0 % MXFP8_BLOCK_SIZE == 0 and (cc1 - cc0) % MXFP8_BLOCK_SIZE == 0:
            w_col = None if (cc0 == 0 and cc1 == cols) else slice(cc0, cc1)
            s_col = (
                None
                if (cc0 == 0 and cc1 == cols)
                else slice(cc0 // MXFP8_BLOCK_SIZE, cc1 // MXFP8_BLOCK_SIZE)
            )
            w = self._read_slice(name, slice(rr0, rr1), w_col)
            s = self._read_slice(aux, slice(rr0, rr1), s_col)
            part = M5MXFP8LinearPart(w, s)
            return part.to(dev) if dev.type != "cpu" else part

        # Unaligned column slice: read row slice, then exact CPU dequant-slice fallback
        w = self._read_slice(name, slice(rr0, rr1), None)
        s = self._read_slice(aux, slice(rr0, rr1), None)
        part = M5MXFP8LinearPart(w, s).slice_cols(cc0, cc1)
        return part.to(dev) if dev.type != "cpu" else part

    def embedding_shape(self) -> tuple[int, int]:
        if self._embedding_shape is None:
            raise KeyError(f"{self.root}: tok_embeddings.weight missing")
        return self._embedding_shape

    @property
    def embedding_type(self) -> str:
        if not self._embedding_type:
            raise KeyError(f"{self.root}: tok_embeddings.weight missing")
        return self._embedding_type

    def embedding_bf16_words(self, row_start: int = 0, row_end: int | None = None) -> torch.Tensor:
        if self._embedding_key is None or self._embedding_shape is None:
            raise KeyError(f"{self.root}: tok_embeddings.weight missing")
        vocab, hidden = self._embedding_shape
        r0 = int(row_start)
        r1 = vocab if row_end is None else int(row_end)
        if not (0 <= r0 <= r1 <= vocab):
            raise ValueError(f"embedding row slice [{r0}, {r1}) out of bounds for vocab={vocab}")
        if r0 == r1:
            return torch.empty((0, hidden), dtype=torch.int16)
        raw = self._read_slice(self._embedding_key, slice(r0, r1))
        if raw.dtype == torch.bfloat16:
            return raw.contiguous().view(torch.int16)
        return raw.float().to(torch.bfloat16).contiguous().view(torch.int16)

    def moe_sublayers(self) -> list[int]:
        return list(self._moe_sublayers)

    def type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for _, (kind, aux, _, _) in self._linears.items():
            label = "MXFP8" if kind == "mxfp8" else str(aux)
            counts[label] = counts.get(label, 0) + 1
        for key in self._float_keys:
            dt = self._meta[key][1]
            counts[dt] = counts.get(dt, 0) + 1
        if self._embedding_type:
            counts[self._embedding_type] = counts.get(self._embedding_type, 0) + 1
        exp_label = "OXIL_FITQ" if self.format_name == "oxil-fitq" else "OXIL_Q3"
        counts[exp_label] = len(self._moe_sublayers) * 2
        return counts

    def _build_q3_stage(
        self, sublayer: int, proj: str, indices: list[int], device: str | torch.device
    ) -> OxilAffineExpertStage:
        e0 = indices[0]
        p0 = f"layers.{sublayer}.experts.{e0}.{proj}"
        _, _, qw_shp = self._meta[f"{p0}.qweight"]
        _, s_dt, s_shp = self._meta[f"{p0}.scales"]
        rows = int(qw_shp[0])
        qbytes = int(qw_shp[1])
        if qbytes % 3 != 0:
            raise ValueError(f"{p0}.qweight: last dim {qbytes} not divisible by 3")
        cols = (qbytes // 3) * 8
        n_groups = int(s_shp[1])
        if cols % n_groups != 0:
            raise ValueError(f"{p0}.scales: cols={cols} not divisible by n_groups={n_groups}")
        group_size = cols // n_groups
        sb_dtype = torch.float16 if s_dt == "F16" else torch.bfloat16

        E = len(indices)
        qw_buf = torch.empty((E, rows, qbytes), dtype=torch.uint8)
        sc_buf = torch.empty((E, rows, n_groups), dtype=sb_dtype)
        bi_buf = torch.empty((E, rows, n_groups), dtype=sb_dtype)
        for i, e in enumerate(indices):
            p = f"layers.{sublayer}.experts.{e}.{proj}"
            qw = self._read_tensor(f"{p}.qweight")
            if qw.dtype in (torch.uint32, torch.int32):
                qw = qw.contiguous().view(torch.uint8)
            qw_buf[i] = qw
            sc_buf[i] = self._read_tensor(f"{p}.scales").to(sb_dtype)
            bi_buf[i] = self._read_tensor(f"{p}.biases").to(sb_dtype)

        stage = OxilAffineExpertStage(qw_buf, sc_buf, bi_buf, rows, cols, group_size=group_size)
        if torch.device(device).type != "cpu":
            stage.to(device)
        return stage

    def _deduce_fitq_expert_meta(self, prefix: str) -> tuple[int, int, int, int, int]:
        """Return ``(code_id, rows, cols, rot_in, rot_out)`` deduced & validated from safetensors shapes + omlx_oqh."""
        _, w_dt, w_shp = self._meta[f"{prefix}.tq_words"]
        _, r_dt, r_shp = self._meta[f"{prefix}.tq_rscale"]
        if w_dt != "U32" or len(w_shp) != 2:
            raise ValueError(f"{prefix}.tq_words: expected 2D U32, got {w_dt} {w_shp}")
        if r_dt != "F32" or len(r_shp) != 1 or r_shp[0] != w_shp[0]:
            raise ValueError(f"{prefix}.tq_rscale: expected F32 [{w_shp[0]}], got {r_dt} {r_shp}")
        rows, wcols = int(w_shp[0]), int(w_shp[1])

        is_key = f"{prefix}.tq_isign"
        os_key = f"{prefix}.tq_osign"
        if is_key in self._meta:
            _, is_dt, is_shp = self._meta[is_key]
            if is_dt != "U32" or len(is_shp) != 2:
                raise ValueError(f"{is_key}: expected 2D U32, got {is_dt} {is_shp}")
            rot_in = int(is_shp[1]) * 32
            cols = int(is_shp[0]) * rot_in
        else:
            rot_in = 1
            declared = self._oqh_codes.get(prefix)
            if declared is None:
                raise ValueError(f"{prefix}: missing tq_isign and no declared code in omlx_oqh.json")
            cols = (wcols * 256) // FITQ_TILE_WORDS[declared]

        if os_key in self._meta:
            _, os_dt, os_shp = self._meta[os_key]
            if os_dt != "U32" or len(os_shp) != 2:
                raise ValueError(f"{os_key}: expected 2D U32, got {os_dt} {os_shp}")
            rot_out = int(os_shp[1]) * 32
            if int(os_shp[0]) * rot_out != rows:
                raise ValueError(f"{os_key}: covers {int(os_shp[0]) * rot_out} rows != {rows}")
        else:
            rot_out = 1

        numer = wcols * 256
        if cols <= 0 or numer % cols != 0:
            raise ValueError(f"{prefix}: wcols={wcols} * 256 not divisible by cols={cols}")
        tile_w = numer // cols
        if tile_w not in FITQ_TILE_WORDS_TO_CODE_ID:
            raise ValueError(f"{prefix}: deduced tile_words={tile_w} matches no FITQ code")
        cid = FITQ_TILE_WORDS_TO_CODE_ID[tile_w]
        declared = self._oqh_codes.get(prefix)
        if declared is not None and declared != cid:
            raise ValueError(
                f"{prefix}: omlx_oqh.json declares {FITQ_CODE_ID_TO_NAME[declared]} "
                f"but tq_words shape implies {FITQ_CODE_ID_TO_NAME[cid]}"
            )
        return cid, rows, cols, rot_in, rot_out

    def _build_fitq_stage(
        self, sublayer: int, proj: str, indices: list[int], device: str | torch.device
    ) -> OxilFITQExpertStage:
        E = len(indices)
        first_prefix = f"layers.{sublayer}.experts.{indices[0]}.{proj}"
        _, rows, cols, rot_in, rot_out = self._deduce_fitq_expert_meta(first_prefix)
        n_tiles = (rows // 16) * (cols // 16)

        codes = torch.empty((E,), dtype=torch.uint8)
        offsets = torch.empty((E + 1,), dtype=torch.int64)
        cur = 0
        for i, e in enumerate(indices):
            p = f"layers.{sublayer}.experts.{e}.{proj}"
            cid, r_e, c_e, ri_e, ro_e = self._deduce_fitq_expert_meta(p)
            if (r_e, c_e, ri_e, ro_e) != (rows, cols, rot_in, rot_out):
                raise ValueError(
                    f"{p}: inconsistent FITQ geometry {(r_e, c_e, ri_e, ro_e)} vs {(rows, cols, rot_in, rot_out)}"
                )
            codes[i] = cid
            offsets[i] = cur
            cur += n_tiles * FITQ_TILE_WORDS[cid]
        offsets[E] = cur

        words_slab = torch.empty((cur,), dtype=torch.int32)
        rscale_buf = torch.empty((E, rows), dtype=torch.float32)

        has_isign = rot_in > 1 and f"{first_prefix}.tq_isign" in self._meta
        has_osign = rot_out > 1 and f"{first_prefix}.tq_osign" in self._meta
        is_words = (cols + 31) // 32
        os_words = (rows + 31) // 32

        isign_first: torch.Tensor | None = None
        isign_all: torch.Tensor | None = None
        shared_isign = True
        osign_buf = torch.empty((E, os_words), dtype=torch.int32) if has_osign else None

        for i, e in enumerate(indices):
            p = f"layers.{sublayer}.experts.{e}.{proj}"
            w0, w1 = int(offsets[i]), int(offsets[i + 1])
            words_slab[w0:w1] = self._read_tensor(f"{p}.tq_words").contiguous().view(torch.int32).reshape(-1)
            rscale_buf[i] = self._read_tensor(f"{p}.tq_rscale").float().reshape(rows)
            if has_isign:
                cur_is = self._read_tensor(f"{p}.tq_isign").contiguous().view(torch.int32).reshape(is_words)
                if i == 0:
                    isign_first = cur_is.clone()
                elif shared_isign:
                    if not torch.equal(cur_is, isign_first):
                        shared_isign = False
                        isign_all = torch.empty((E, is_words), dtype=torch.int32)
                        isign_all[:i] = isign_first.unsqueeze(0)
                        isign_all[i] = cur_is
                else:
                    assert isign_all is not None
                    isign_all[i] = cur_is
            if osign_buf is not None:
                osign_buf[i] = self._read_tensor(f"{p}.tq_osign").contiguous().view(torch.int32).reshape(os_words)

        if not has_isign:
            isign_final = None
            shared_isign = True
        elif shared_isign:
            assert isign_first is not None
            isign_final = isign_first.unsqueeze(0).contiguous()
        else:
            isign_final = isign_all

        stage = OxilFITQExpertStage(
            words=words_slab,
            rscale=rscale_buf,
            isign=isign_final,
            osign=osign_buf,
            expert_codes=codes,
            word_offsets=offsets,
            rows=rows,
            cols=cols,
            rot_in=rot_in,
            rot_out=rot_out,
            shared_isign=shared_isign,
        )
        if torch.device(device).type != "cpu":
            stage.to(device)
        return stage

    def build_experts(
        self,
        sublayer: int,
        clamp: float | None = None,
        device: str | torch.device = "cpu",
        round_dtype: torch.dtype | None = None,
        expert_indices: Sequence[int] | slice | torch.Tensor | None = None,
        expert_offset: int = 0,
        global_num_experts: int | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> Relu2Experts:
        """Build ``Relu2Experts`` (w1 + w2) for MoE checkpoint sublayer ``sublayer``."""
        sub = int(sublayer)
        if sub not in self._moe_experts:
            raise KeyError(f"sublayer {sub} has no routed experts (available: {self._moe_sublayers})")
        present = sorted(self._moe_experts[sub])
        total_experts = len(present)
        if present != list(range(total_experts)):
            raise ValueError(f"sublayer {sub}: non-contiguous expert indices (found {total_experts})")
        if expert_indices is None:
            indices = list(range(total_experts))
        else:
            indices = _normalize_expert_indices(expert_indices, total_experts)
        if not indices:
            raise ValueError("expert_indices cannot be empty")

        dev = torch.device(device)
        eff_clamp = (
            float(self._params.get("squared_relu_tanh_clamp_scale", CLAMP))
            if clamp is None
            else float(clamp)
        )
        if self.format_name == "oxil-fitq":
            up = self._build_fitq_stage(sub, "w1", indices, dev)
            down = self._build_fitq_stage(sub, "w2", indices, dev)
        else:
            up = self._build_q3_stage(sub, "w1", indices, dev)
            down = self._build_q3_stage(sub, "w2", indices, dev)
        emap = expert_map.to(device=dev, dtype=torch.int32) if expert_map is not None else None
        return Relu2Experts(
            up=up,
            down=down,
            clamp=eff_clamp,
            round_dtype=round_dtype,
            expert_offset=int(expert_offset),
            global_num_experts=global_num_experts,
            expert_map=emap,
        )


def open_oxil_view(path: str | Path) -> M5OxilView:
    """Open a local Mistral 5 OXIL-Q3 or OXIL-FITQ directory as an ``M5OxilView``."""
    return M5OxilView(path)


__all__ = [
    "ARCH",
    "FITQ_CENTRE",
    "FITQ_CODE_ID_TO_NAME",
    "FITQ_CODE_NAME_TO_ID",
    "FITQ_TILE_WORDS",
    "FITQ_TILE_WORD_ORDER",
    "M5DenseLinearPart",
    "M5MXFP8LinearPart",
    "M5OxilView",
    "MXFP8_BLOCK_SIZE",
    "OxilAffineExpertStage",
    "OxilFITQExpertStage",
    "Q3_DEFAULT_GROUP_SIZE",
    "decode_fitq_ring_np",
    "decode_fitq_tiles_repacked_np",
    "dequantize_fitq_matrix_cpu",
    "dequantize_mxfp8_cpu",
    "fwht_block",
    "is_mistral5_oxil_dir",
    "open_oxil_view",
    "pack_fitq_signs",
    "pack_oxil_q3_cpu",
    "quantize_mxfp8_cpu",
    "repack_fitq_tile_words",
    "unpack_fitq_signs",
    "unpack_oxil_q3_cpu",
    "unrepack_fitq_tile_words",
]
