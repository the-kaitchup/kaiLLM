# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 / NemoChonk checkpoint view and runtime stages for JakeATX/llamAmpere ATX-AI4 GGUFs.

Supports `nemochonk` GGUFs quantized with JakeATX/llamAmpere custom Hadamard-rotated slab types and
static 2-bucket hot/cold routed MoE experts (e.g. ``jakeatx/Mistral-5-Nano-95B-A7B-ATX-AI4-GGUF``,
``Mistral-5-Nano-95B-A7B-ATX-AI4-3.56bpw.gguf``):

  * **Custom GGML slab types** (all 16-row slabs with AI+ sign-flipped Sylvester FWHT rotation
    ``R = (1/sqrt(rb)) H_rb diag(sign)`` along K, bit-exact with ``JakeATX/llamAmpere`` C):
      - ``114`` (`GGML_TYPE_AIT5_U`, 5.125 bpw, 16x128 unit = 1,312 B, 1MAD mul ``0xAA73876B``)
      - ``115/116/117`` (`GGML_TYPE_AIT{2,3,4}_U`, 16x128 units, format-2 per-tier multipliers)
      - ``128/129/130`` (`GGML_TYPE_AIT{2,3,4}_U2_512`, 16x512 blocks, 4.03125 bpw for type 130)
      - ``131`` (`GGML_TYPE_AI65NL`, 6.625 bpw, 16x128 mirrored unit = 1,696 B, Base-45+Bonus2D)
      - ``151`` (`GGML_TYPE_AI8H`, 8.250 bpw, 16x128 unit = 2,112 B, INT8 + 4-bit /32 micro-scales)
      - ``155`` (`GGML_TYPE_AIF25_V3`, 2.5625 bpw, 16x256 span = 1,312 B, IH3-4b 46-level trellis)
      - ``156`` (`GGML_TYPE_AIF25_V3_128`, 2.6250 bpw, 16x128 span = 672 B, IH3-4b H128 sibling)
  * **Dense projections & output head**: dequantized once at load to BF16 (preserving native F32 on
    F32 router / indexer projections and native BF16/F16 on float linears), with exact NemoChonk
    update-major -> head-major row reordering for GDP ``attn_k``, ``attn_v``, ``ssm_beta``, and
    ``ssm_conv1d``.
  * **Token embeddings** (e.g. ``Q8_0``): decoded in chunks to pinned host BF16 words.
  * **Hot/Cold split routed MoE experts** (`blk.L.ffn_exps_perm.weight` I16 `[E]` where bit 15 is
    the bucket selector ``0=hot, 1=cold`` and bits 0..14 are the local bucket slot; hot bucket in
    ``MXFP4`` type 39, cold bucket in ``AIF25_V3`` type 155):
      - Zero-host-sync, 100% CUDA-graph-safe `AmpIntHotColdStage` dispatching hot routes to
        ``inkling.iq_cuda.run_iq_moe_cuda`` (MXFP4) and cold routes to native CUDA kernels in
        ``native/kernels/m5_ampint_moe.cu`` (warp-FWHT activation rotation + decode GEMV +
        grouped BM=4 GEMV + active-expert rotated-basis dequant + ``grouped_moe_triton`` prefill).
  * **MTP layers** (``blk.b.*`` for ``b >= block_count - nextn_predict_layers``, e.g. ``blk.40.*``):
    skipped cleanly and recorded in ``self.skipped``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
import contextlib
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import json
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

from . import gguf_weights as gw
from . import nemochonk_view as nv
from .experts import CLAMP, Relu2Experts, _normalize_expert_indices

ARCH = "nemochonk_ampint"
FORMAT_NAME = "llamampere-ampint"

# Standard GGML type IDs encountered in ATX-AI4 GGUFs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_I16 = 25
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39

# Custom JakeATX/llamAmpere GGML type IDs
GGML_TYPE_AIT5_U = 114
GGML_TYPE_AIT2_U = 115
GGML_TYPE_AIT3_U = 116
GGML_TYPE_AIT4_U = 117
GGML_TYPE_AIT2_U2_512 = 128
GGML_TYPE_AIT3_U2_512 = 129
GGML_TYPE_AIT4_U2_512 = 130
GGML_TYPE_AI65NL = 131
GGML_TYPE_AI8H = 151
GGML_TYPE_AIF25_V3 = 155
GGML_TYPE_AIF25_V3_128 = 156

# Format-2 per-tier 1MAD trellis multipliers (ggml/src/ggml-ait.h & ggml/src/ggml.c)
AIT_FORMAT_VERSION = 2
AIT_MUL_2 = 0xC3CCD12D
AIT_MUL_3 = 0x87D8D12D
AIT_MUL_4 = 0xAA73876B

AIT_U_PARAMS: dict[int, tuple[int, int]] = {
    GGML_TYPE_AIT2_U: (2, AIT_MUL_2),
    GGML_TYPE_AIT3_U: (3, AIT_MUL_3),
    GGML_TYPE_AIT4_U: (4, AIT_MUL_4),
    GGML_TYPE_AIT5_U: (5, AIT_MUL_4),
}
AIT_U2_512_PARAMS: dict[int, tuple[int, int, int]] = {
    GGML_TYPE_AIT2_U2_512: (2, 4, AIT_MUL_2),
    GGML_TYPE_AIT3_U2_512: (3, 4, AIT_MUL_3),
    GGML_TYPE_AIT4_U2_512: (4, 4, AIT_MUL_4),
}
AIF25_V3_SPANS: dict[int, int] = {
    GGML_TYPE_AIF25_V3: 256,
    GGML_TYPE_AIF25_V3_128: 128,
}

AMPINT_CUSTOM_TYPES: frozenset[int] = frozenset(
    (
        *AIT_U_PARAMS.keys(),
        *AIT_U2_512_PARAMS.keys(),
        GGML_TYPE_AI65NL,
        GGML_TYPE_AI8H,
        *AIF25_V3_SPANS.keys(),
    )
)

AMPINT_TYPE_NAMES: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_I16: "I16",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_MXFP4: "MXFP4",
    GGML_TYPE_AIT5_U: "AIT5_U",
    GGML_TYPE_AIT2_U: "AIT2_U",
    GGML_TYPE_AIT3_U: "AIT3_U",
    GGML_TYPE_AIT4_U: "AIT4_U",
    GGML_TYPE_AIT2_U2_512: "AIT2_U2_512",
    GGML_TYPE_AIT3_U2_512: "AIT3_U2_512",
    GGML_TYPE_AIT4_U2_512: "AIT4_U2_512",
    GGML_TYPE_AI65NL: "AI65NL",
    GGML_TYPE_AI8H: "AI8H",
    GGML_TYPE_AIF25_V3: "AIF25_V3",
    GGML_TYPE_AIF25_V3_128: "AIF25_V3_128",
}

# (block_size, type_size) for standard + custom GGML types (bytes = (ne0 // block_size) * type_size * prod(ne[1:]))
_GGML_TYPE_LAYOUT: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),   # Q2_0
    GGML_TYPE_AIT5_U: (128, 82),
    GGML_TYPE_AIT2_U: (128, 34),
    GGML_TYPE_AIT3_U: (128, 50),
    GGML_TYPE_AIT4_U: (128, 66),
    GGML_TYPE_AIT2_U2_512: (512, 130),
    GGML_TYPE_AIT3_U2_512: (512, 194),
    GGML_TYPE_AIT4_U2_512: (512, 258),
    GGML_TYPE_AI65NL: (128, 106),
    GGML_TYPE_AI8H: (128, 132),
    GGML_TYPE_AIF25_V3: (256, 82),
    GGML_TYPE_AIF25_V3_128: (128, 42),
}

# Bucket permutation bit masks (src/llama-moe-bucket.h)
MOE_BUCKET_COLD_BIT = 0x8000
MOE_BUCKET_SLOT_MASK = 0x7FFF

# AI+ 256-bit sign vector (ggml/src/ggml-ai4.h & ggml/src/ggml-aif25v3.c)
AI4_SIGN_BITS: tuple[int, ...] = (
    0x9E3779B9,
    0x7F4A7C15,
    0xF39CC060,
    0x5CED2A1B,
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
)
_AI4_SIGN_256 = np.array(
    [-1.0 if ((AI4_SIGN_BITS[i >> 5] >> (i & 31)) & 1) else 1.0 for i in range(256)],
    dtype=np.float32,
)
_AI4_SIGN_256.setflags(write=False)

_AI4_NORM_256 = np.float32(1.0 / 16.0)
_AI4_NORM_128 = np.float32(0.08838834764831845)

# AI65NL magnitude codebooks (ggml/src/ggml-ai65nl.h)
AI65NL_MAG45: tuple[int, ...] = (
    1, 3, 5, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
    30, 32, 34, 36, 38, 40, 42, 44, 47, 49, 51, 54, 56, 59, 61,
    64, 67, 70, 73, 76, 79, 82, 86, 90, 94, 98, 103, 108, 114, 121,
)
AI65NL_BONUS11: tuple[int, ...] = (4, 11, 19, 27, 35, 43, 55, 62, 75, 88, 105)
AI65NL_BONUS_HI = 127

AIF25_V3_IH3_MUL = 0x87D8D12D
AIF25_V3_IH3_BIAS = np.float32(22.5)

_AIF25_P = np.arange(64, dtype=np.int64)
_AIF25_COLPAIR = (
    ((_AIF25_P >> 2) & 3) * 16
    + ((_AIF25_P >> 1) & 1) * 8
    + (_AIF25_P >> 4) * 2
    + (_AIF25_P & 1)
)
_AIF25_INV_COLPAIR = np.argsort(_AIF25_COLPAIR)
_AIF25_BIT0 = 5 * _AIF25_P
_AIF25_W0 = _AIF25_BIT0 >> 5
_AIF25_W1 = (_AIF25_W0 + 1) % 10
_AIF25_SH = (_AIF25_BIT0 & 31).astype(np.uint64)

_AI65NL_P = np.arange(32, dtype=np.int64)
_AI65NL_BPOS = _AI65NL_P * 13
_AI65NL_WI = _AI65NL_BPOS >> 5
_AI65NL_SH = (_AI65NL_BPOS & 31).astype(np.uint32)
_AI65NL_WI_NEXT = np.minimum(_AI65NL_WI + 1, 12)
_AI65NL_NEED_HI = (_AI65NL_SH + np.uint32(13)) > np.uint32(32)
_AI65NL_INV_SH = (np.uint32(32) - _AI65NL_SH).astype(np.uint32)

_HOT_COLD_SUFFIXES = (
    ".ffn_up_exps_hot.weight",
    ".ffn_down_exps_hot.weight",
    ".ffn_up_exps_cold.weight",
    ".ffn_down_exps_cold.weight",
    ".ffn_exps_perm.weight",
)


# ====================================================================================================
# Cached Decode Lookup Tables
# ====================================================================================================


@lru_cache(maxsize=8)
def _get_1mad_lut(mult: int) -> np.ndarray:
    """Exact 65536-entry 1MAD level LUT matching `aik_level_c(state, mult)` in `ggml-ai4.h`."""
    st = np.arange(65536, dtype=np.uint32)
    with np.errstate(over="ignore"):
        x = st * np.uint32(mult)
    b = (x & np.uint32(255)) + ((x >> np.uint32(8)) & np.uint32(255)) + (
        (x >> np.uint32(16)) & np.uint32(255)
    ) + (x >> np.uint32(24))
    lut = (((b.astype(np.int32) + 2) >> 2) - 128).astype(np.float32)
    lut.setflags(write=False)
    return lut


@lru_cache(maxsize=8)
def _get_ait_bit_params(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.arange(128, dtype=np.int64)
    b0 = (k * n + k - 16) % (128 * k)
    w0 = b0 >> 5
    w1 = (w0 + 1) % (4 * k)
    sh = (48 - (b0 & 31)).astype(np.uint64)
    return w0, w1, sh


@lru_cache(maxsize=1)
def _get_ai65nl_lut() -> np.ndarray:
    """Exact 8192 x 2 float32 LUT mapping 13-bit AI65NL code -> signed `(q0, q1)`."""
    lut = np.empty((8192, 2), dtype=np.float32)
    for code in range(8192):
        u11 = code & 0x7FF
        if u11 < 2025:
            m1, m0 = divmod(u11, 45)
            a0, a1 = AI65NL_MAG45[m0], AI65NL_MAG45[m1]
        elif u11 < 2036:
            a0, a1 = AI65NL_BONUS_HI, AI65NL_BONUS11[u11 - 2025]
        elif u11 < 2047:
            a0, a1 = AI65NL_BONUS11[u11 - 2036], AI65NL_BONUS_HI
        else:
            a0, a1 = AI65NL_BONUS_HI, AI65NL_BONUS_HI
        lut[code, 0] = -float(a0) if (code & 0x800) else float(a0)
        lut[code, 1] = -float(a1) if (code & 0x1000) else float(a1)
    lut.setflags(write=False)
    return lut


@lru_cache(maxsize=1)
def _get_aif25_v3_lut() -> np.ndarray:
    """Exact 65536 x 2 float32 LUT mapping 16-bit AIF25_V3 state -> `(u0 - 22.5, u1 - 22.5)`."""
    st = np.arange(65536, dtype=np.uint32)
    with np.errstate(over="ignore"):
        p = st * np.uint32(AIF25_V3_IH3_MUL)
    b3 = (p >> np.uint32(24)) & np.uint32(0xFF)
    b2 = (p >> np.uint32(16)) & np.uint32(0xFF)
    b1 = (p >> np.uint32(8)) & np.uint32(0xFF)
    u0 = ((b3 & np.uint32(15)) + (b3 >> np.uint32(4)) + (b1 & np.uint32(15))).astype(np.float32) - AIF25_V3_IH3_BIAS
    u1 = ((b2 & np.uint32(15)) + (b2 >> np.uint32(4)) + (b1 >> np.uint32(4))).astype(np.float32) - AIF25_V3_IH3_BIAS
    lut = np.ascontiguousarray(np.stack([u0, u1], axis=-1), dtype=np.float32)
    lut.setflags(write=False)
    return lut


# ====================================================================================================
# Exact CPU Math: AI+ Hadamard Rotation + Bit-Exact Dequantizers for Types 114, 130, 131, 151, 155
# ====================================================================================================


def ai4_rot_size(cols: int) -> int:
    """Rotation block size `rb` matching `ai4u_rot_size(K)` in `ggml-ai4.h`."""
    return 256 if (int(cols) % 256 == 0) else 128


def ai4_rotate_np(x: np.ndarray, rb: int | None = None) -> np.ndarray:
    """Forward AI+ rotation `x_rot = (1/sqrt(rb)) H_rb diag(sign) x` along the last axis."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    k = int(arr.shape[-1])
    if rb is None:
        rb = ai4_rot_size(k)
    if rb not in (128, 256) or k <= 0 or (k % rb) != 0:
        raise ValueError(f"ai4_rotate_np requires rb in (128, 256) dividing K={k}, got rb={rb}")
    norm = _AI4_NORM_256 if rb == 256 else _AI4_NORM_128
    orig_shape = arr.shape
    y = (arr.reshape(-1, rb) * _AI4_SIGN_256[:rb]).copy()
    h = 1
    while h < rb:
        v = y.reshape(-1, rb // (2 * h), 2, h)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        a_new = a + b
        b_new = a - b
        v[:, :, 0, :] = a_new
        v[:, :, 1, :] = b_new
        h <<= 1
    y *= norm
    return y.reshape(orig_shape)


def ai4_unrotate_np(w_rot: np.ndarray, rb: int | None = None) -> np.ndarray:
    """Inverse AI+ rotation `w_orig = (1/sqrt(rb)) diag(sign) H_rb w_rot` along the last axis."""
    arr = np.ascontiguousarray(w_rot, dtype=np.float32)
    k = int(arr.shape[-1])
    if rb is None:
        rb = ai4_rot_size(k)
    if rb not in (128, 256) or k <= 0 or (k % rb) != 0:
        raise ValueError(f"ai4_unrotate_np requires rb in (128, 256) dividing K={k}, got rb={rb}")
    norm = _AI4_NORM_256 if rb == 256 else _AI4_NORM_128
    orig_shape = arr.shape
    y = arr.reshape(-1, rb).copy()
    h = 1
    while h < rb:
        v = y.reshape(-1, rb // (2 * h), 2, h)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        a_new = a + b
        b_new = a - b
        v[:, :, 0, :] = a_new
        v[:, :, 1, :] = b_new
        h <<= 1
    y *= _AI4_SIGN_256[:rb] * norm
    return y.reshape(orig_shape)


def ampint_slab_nbytes(qtype: int, cols: int) -> int:
    """Byte size of one 16-row slab for a custom AmpInt type (`cols` = K)."""
    qt, k = int(qtype), int(cols)
    if k <= 0:
        raise ValueError(f"cols must be positive, got {cols}")
    if qt in AIT_U_PARAMS:
        rate, _ = AIT_U_PARAMS[qt]
        if k % 128 != 0:
            raise ValueError(f"type {qt} requires cols % 128 == 0, got {k}")
        return (k // 128) * (32 + 256 * rate)
    if qt in AIT_U2_512_PARAMS:
        rate, units, _ = AIT_U2_512_PARAMS[qt]
        bk = 128 * units
        if k % bk != 0:
            raise ValueError(f"type {qt} requires cols % {bk} == 0, got {k}")
        return (k // bk) * (32 + units * 256 * rate)
    if qt == GGML_TYPE_AI65NL:
        if k % 128 != 0:
            raise ValueError(f"type {qt} requires cols % 128 == 0, got {k}")
        return (k // 128) * 1696
    if qt == GGML_TYPE_AI8H:
        if k % 128 != 0:
            raise ValueError(f"type {qt} requires cols % 128 == 0, got {k}")
        return (k // 128) * 2112
    if qt in AIF25_V3_SPANS:
        span = AIF25_V3_SPANS[qt]
        if k % span != 0:
            raise ValueError(f"type {qt} requires cols % {span} == 0, got {k}")
        blk_b = 1312 if span == 256 else 672
        return (k // span) * blk_b
    raise ValueError(f"not a custom AmpInt slab type: {qtype}")


def dequantize_ait_u_slabs(
    raw: np.ndarray,
    rows: int,
    cols: int,
    *,
    k: int = 5,
    mult: int = AIT_MUL_4,
    unrotate: bool = True,
) -> np.ndarray:
    """Bit-exact CPU dequantizer for `GGML_TYPE_AIT{2,3,4,5}_U` (e.g. type 114 `AIT5_U`)."""
    rows, cols = int(rows), int(cols)
    if rows == 0:
        return np.empty((0, cols), dtype=np.float32)
    if rows % 16 != 0 or cols % 128 != 0:
        raise ValueError(f"AIT{k}_U requires rows % 16 == 0 and cols % 128 == 0, got ({rows}, {cols})")
    n_slabs, n_units = rows // 16, cols // 128
    ub = 32 + 256 * k
    u = np.ascontiguousarray(raw, dtype=np.uint8).reshape(n_slabs, n_units, ub)
    dh = np.ascontiguousarray(u[:, :, :32]).view(np.float16).astype(np.float32)
    wd = np.ascontiguousarray(u[:, :, 32:]).view(np.uint32).reshape(n_slabs, n_units, 16, 4 * k)
    w0, w1, sh = _get_ait_bit_params(k)
    c = (wd[..., w0].astype(np.uint64) << np.uint64(32)) | wd[..., w1].astype(np.uint64)
    st = ((c >> sh) & np.uint64(0xFFFF)).astype(np.intp)
    lv = _get_1mad_lut(mult)[st].reshape(n_slabs, n_units, 16, 16, 8)
    w_rot = (lv.transpose(0, 3, 1, 2, 4) * dh.transpose(0, 2, 1)[..., None, None]).reshape(rows, cols)
    return ai4_unrotate_np(w_rot) if unrotate else np.ascontiguousarray(w_rot, dtype=np.float32)


def dequantize_ait_u2_slabs(
    raw: np.ndarray,
    rows: int,
    cols: int,
    *,
    k: int = 4,
    units: int = 4,
    mult: int = AIT_MUL_4,
    unrotate: bool = True,
) -> np.ndarray:
    """Bit-exact CPU dequantizer for `GGML_TYPE_AIT{2,3,4}_U2_512` (e.g. type 130 `AIT4_U2_512`)."""
    rows, cols = int(rows), int(cols)
    bk = 128 * units
    if rows == 0:
        return np.empty((0, cols), dtype=np.float32)
    if rows % 16 != 0 or cols % bk != 0:
        raise ValueError(f"AIT{k}_U2 requires rows % 16 == 0 and cols % {bk} == 0, got ({rows}, {cols})")
    n_slabs, n_blks = rows // 16, cols // bk
    bb = 32 + units * 256 * k
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(n_slabs, n_blks, bb)
    dh = np.ascontiguousarray(b[:, :, :32]).view(np.float16).astype(np.float32)
    wd = np.ascontiguousarray(b[:, :, 32:]).view(np.uint32).reshape(n_slabs, n_blks, units, 16, 4 * k)
    w0, w1, sh = _get_ait_bit_params(k)
    c = (wd[..., w0].astype(np.uint64) << np.uint64(32)) | wd[..., w1].astype(np.uint64)
    st = ((c >> sh) & np.uint64(0xFFFF)).astype(np.intp)
    lv = _get_1mad_lut(mult)[st].reshape(n_slabs, n_blks, units, 16, 16, 8)
    w_rot = (lv.transpose(0, 4, 1, 2, 3, 5) * dh.transpose(0, 2, 1)[..., None, None, None]).reshape(rows, cols)
    return ai4_unrotate_np(w_rot) if unrotate else np.ascontiguousarray(w_rot, dtype=np.float32)


def dequantize_ai65nl_slabs(
    raw: np.ndarray,
    rows: int,
    cols: int,
    *,
    unrotate: bool = True,
) -> np.ndarray:
    """Bit-exact CPU dequantizer for `GGML_TYPE_AI65NL` (type 131, mirrored even/odd 16x128 units)."""
    rows, cols = int(rows), int(cols)
    if rows == 0:
        return np.empty((0, cols), dtype=np.float32)
    if rows % 16 != 0 or cols % 128 != 0:
        raise ValueError(f"AI65NL requires rows % 16 == 0 and cols % 128 == 0, got ({rows}, {cols})")
    n_slabs, n_units = rows // 16, cols // 128
    u = np.ascontiguousarray(raw, dtype=np.uint8).reshape(n_slabs, n_units, 1696)
    dh_u16 = np.empty((n_slabs, n_units, 16), dtype=np.uint16)
    words = np.empty((n_slabs, n_units, 2, 13, 16), dtype=np.uint32)
    ev = np.arange(0, n_units, 2)
    od = np.arange(1, n_units, 2)
    if ev.size:
        dh_u16[:, ev, :] = np.ascontiguousarray(u[:, ev, 1664:1696]).view(np.uint16)
        words[:, ev, :, :, :] = np.ascontiguousarray(u[:, ev, :1664]).view(np.uint32).reshape(
            n_slabs, ev.size, 2, 13, 16
        )
    if od.size:
        dh_u16[:, od, :] = np.ascontiguousarray(u[:, od, :32]).view(np.uint16)
        words[:, od, :, :, :] = np.ascontiguousarray(u[:, od, 32:1696]).view(np.uint32).reshape(
            n_slabs, od.size, 2, 13, 16
        )
    dr = dh_u16.view(np.float16).astype(np.float32)
    wt = words.transpose(0, 1, 4, 2, 3)  # [n_slabs, n_units, 16, 2, 13]
    lo = wt[..., _AI65NL_WI] >> _AI65NL_SH
    hi = np.where(_AI65NL_NEED_HI, wt[..., _AI65NL_WI_NEXT] << _AI65NL_INV_SH, np.uint32(0))
    code = ((lo | hi) & np.uint32(0x1FFF)).astype(np.intp)
    q = _get_ai65nl_lut()[code].reshape(n_slabs, n_units, 16, 128)
    w_rot = (q * dr[..., None]).transpose(0, 2, 1, 3).reshape(rows, cols)
    return ai4_unrotate_np(w_rot) if unrotate else np.ascontiguousarray(w_rot, dtype=np.float32)


def dequantize_ai8h_slabs(
    raw: np.ndarray,
    rows: int,
    cols: int,
    *,
    unrotate: bool = True,
) -> np.ndarray:
    """Bit-exact CPU dequantizer for `GGML_TYPE_AI8H` (type 151, INT8 + 4-bit /32 micro-scales)."""
    rows, cols = int(rows), int(cols)
    if rows == 0:
        return np.empty((0, cols), dtype=np.float32)
    if rows % 16 != 0 or cols % 128 != 0:
        raise ValueError(f"AI8H requires rows % 16 == 0 and cols % 128 == 0, got ({rows}, {cols})")
    n_slabs, n_units = rows // 16, cols // 128
    u = np.ascontiguousarray(raw, dtype=np.uint8).reshape(n_slabs, n_units, 2112)
    ds = np.ascontiguousarray(u[:, :, :64]).view(np.uint32)
    d_top = (ds & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    m = np.stack(
        [((ds >> np.uint32(16 + 4 * j)) & np.uint32(0xF)) + np.uint32(1) for j in range(4)],
        axis=-1,
    ).astype(np.float32)
    d_sub = d_top[..., None] * (m * np.float32(0.0625))
    q = u[:, :, 64:].view(np.int8).reshape(n_slabs, n_units, 8, 16, 16)
    qt = q.transpose(0, 1, 3, 2, 4).reshape(n_slabs, n_units, 16, 4, 32).astype(np.float32)
    w_rot = np.where((d_top == 0.0)[..., None, None], np.float32(0.0), qt * d_sub[..., None])
    w_rot = w_rot.reshape(n_slabs, n_units, 16, 128).transpose(0, 2, 1, 3).reshape(rows, cols)
    if not unrotate:
        return np.ascontiguousarray(w_rot, dtype=np.float32)
    out = ai4_unrotate_np(w_rot)
    # Match C `ai8h_dequantize_slab_f32`: zero rotation blocks stay exact +0.0f
    rb = ai4_rot_size(cols)
    ups = rb // 128
    nonzero_blk = (
        ((ds & np.uint32(0x7FFF)) != 0)
        .reshape(n_slabs, cols // rb, ups, 16)
        .any(axis=2)
        .transpose(0, 2, 1)
        .reshape(rows, cols // rb)
    )
    if not bool(nonzero_blk.all()):
        out = np.where(nonzero_blk[..., None], out.reshape(rows, cols // rb, rb), np.float32(0.0)).reshape(rows, cols)
    return out


def dequantize_aif25_v3_slabs(
    raw: np.ndarray,
    rows: int,
    cols: int,
    *,
    span: int = 256,
    unrotate: bool = True,
) -> np.ndarray:
    """Bit-exact CPU dequantizer for `GGML_TYPE_AIF25_V3` (type 155, span=256) and `156` (span=128)."""
    rows, cols, span = int(rows), int(cols), int(span)
    if rows == 0:
        return np.empty((0, cols), dtype=np.float32)
    if span not in (128, 256):
        raise ValueError(f"AIF25_V3 span must be 128 or 256, got {span}")
    if rows % 16 != 0 or cols % span != 0:
        raise ValueError(f"AIF25_V3(span={span}) requires rows%16==0 and cols%{span}==0, got ({rows}, {cols})")
    sc_n = span // 128
    blk_bytes = 32 + sc_n * 640
    n_slabs, n_spans = rows // 16, cols // span
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(n_slabs, n_spans, blk_bytes)
    d = np.ascontiguousarray(b[:, :, :32]).view(np.float16).astype(np.float32)
    rp = np.ascontiguousarray(b[:, :, 32:]).view(np.uint32).reshape(n_slabs, n_spans, sc_n, 16, 10)
    comb = rp[..., _AIF25_W0].astype(np.uint64) | (rp[..., _AIF25_W1].astype(np.uint64) << np.uint64(32))
    st = ((comb >> _AIF25_SH) & np.uint64(0xFFFF)).astype(np.intp)[..., _AIF25_INV_COLPAIR]
    lv = _get_aif25_v3_lut()[st].reshape(n_slabs, n_spans, sc_n, 16, 128)
    w_rot = np.where((d == 0.0)[:, :, None, :, None], np.float32(0.0), lv * d[:, :, None, :, None])
    w_rot = w_rot.transpose(0, 3, 1, 2, 4).reshape(rows, cols)
    return ai4_unrotate_np(w_rot, rb=span) if unrotate else np.ascontiguousarray(w_rot, dtype=np.float32)


def dequantize_q8_0_rows(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Fast vectorized bit-exact `Q8_0` (type 8) dequantizer -> `float32 [rows, cols]`."""
    rows, cols = int(rows), int(cols)
    if rows == 0:
        return np.empty((0, cols), dtype=np.float32)
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 requires cols % 32 == 0, got {cols}")
    n_blks = cols // 32
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(rows, n_blks, 34)
    d = np.ascontiguousarray(b[:, :, :2]).view(np.float16).astype(np.float32)
    qs = b[:, :, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(rows, cols)


def dequantize_ampint_slabs(
    raw: np.ndarray,
    qtype: int,
    rows: int,
    cols: int,
    *,
    mult_override: int | None = None,
    unrotate: bool = True,
) -> np.ndarray:
    """Dispatch exact CPU slab dequantization for any custom llamAmpere type -> `float32 [rows, cols]`."""
    qt = int(qtype)
    if qt in AIT_U_PARAMS:
        rate, default_mul = AIT_U_PARAMS[qt]
        mul = default_mul if mult_override is None else int(mult_override)
        return dequantize_ait_u_slabs(raw, rows, cols, k=rate, mult=mul, unrotate=unrotate)
    if qt in AIT_U2_512_PARAMS:
        rate, units, default_mul = AIT_U2_512_PARAMS[qt]
        mul = default_mul if mult_override is None else int(mult_override)
        return dequantize_ait_u2_slabs(raw, rows, cols, k=rate, units=units, mult=mul, unrotate=unrotate)
    if qt == GGML_TYPE_AI65NL:
        return dequantize_ai65nl_slabs(raw, rows, cols, unrotate=unrotate)
    if qt == GGML_TYPE_AI8H:
        return dequantize_ai8h_slabs(raw, rows, cols, unrotate=unrotate)
    if qt in AIF25_V3_SPANS:
        return dequantize_aif25_v3_slabs(raw, rows, cols, span=AIF25_V3_SPANS[qt], unrotate=unrotate)
    raise ValueError(f"unsupported AmpInt custom type {qtype}")


def dequantize_ampint_to_bf16(
    raw: np.ndarray,
    qtype: int,
    rows: int,
    cols: int,
    *,
    mult_override: int | None = None,
    chunk_slabs: int = 256,
    max_workers: int | None = None,
) -> torch.Tensor:
    """Decode custom AmpInt 16-row slabs directly into `torch.bfloat16 [rows, cols]` with bounded RAM.

    For large matrices (>= 512 slabs, e.g. `output.weight` [262144, 3072]), decodes chunks in parallel
    across CPU worker threads (NumPy releases the GIL) for fast load times.
    """
    rows, cols = int(rows), int(cols)
    if rows == 0:
        return torch.empty((0, cols), dtype=torch.bfloat16)
    if rows % 16 != 0:
        raise ValueError(f"AmpInt slab tensor rows={rows} must be a multiple of 16")
    n_slabs = rows // 16
    sb = ampint_slab_nbytes(qtype, cols)
    slabs = np.asarray(raw, dtype=np.uint8).reshape(n_slabs, sb)
    out = torch.empty((rows, cols), dtype=torch.bfloat16)

    def _decode_range(g0: int, g1: int) -> None:
        chunk_raw = np.ascontiguousarray(slabs[g0:g1])
        w_f32 = dequantize_ampint_slabs(
            chunk_raw, qtype, (g1 - g0) * 16, cols, mult_override=mult_override, unrotate=True
        )
        out[g0 * 16 : g1 * 16] = torch.from_numpy(w_f32).to(torch.bfloat16)

    ranges = [(g0, min(n_slabs, g0 + chunk_slabs)) for g0 in range(0, n_slabs, chunk_slabs)]
    if max_workers is None:
        max_workers = min(8, os.cpu_count() or 1)
    if len(ranges) >= 2 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(ranges))) as pool:
            futs = [pool.submit(_decode_range, g0, g1) for g0, g1 in ranges]
            for fut in futs:
                fut.result()
    else:
        for g0, g1 in ranges:
            _decode_range(g0, g1)
    return out


# ====================================================================================================
# Self-Contained Fast GGUF Header & mmap Reader (handles custom type IDs without gguf-py rejection)
# ====================================================================================================

_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def ggml_tensor_nbytes(ne: Sequence[int], qtype: int) -> int:
    """Exact byte length of a GGML tensor given its `ne` dimensions (innermost-first) and `qtype`."""
    qt = int(qtype)
    if qt not in _GGML_TYPE_LAYOUT:
        raise ValueError(f"unsupported GGML tensor type {qt}")
    bs, ts = _GGML_TYPE_LAYOUT[qt]
    if not ne:
        return 0
    ne0 = int(ne[0])
    if ne0 % bs != 0:
        raise ValueError(f"GGML type {qt} requires ne[0]={ne0} divisible by block_size={bs}")
    outer = 1
    for d in ne[1:]:
        outer *= int(d)
    return (ne0 // bs) * ts * outer


@dataclass(frozen=True)
class _GGUFTensorInfo:
    name: str
    ne: tuple[int, ...]
    qtype: int
    offset: int
    nbytes: int
    part_idx: int


def _parse_gguf_header_file(
    path: Path,
    *,
    skip_tokenizer_arrays: bool = True,
) -> tuple[dict[str, Any], list[tuple[str, tuple[int, ...], int, int]], int]:
    """Read GGUF KV metadata and tensor table from `path` without loading payload bytes."""
    with path.open("rb") as f:
        hdr = f.read(24)
        if len(hdr) < 24 or hdr[:4] != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", hdr, 4)
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")

        def read_exact(n: int) -> bytes:
            b = f.read(n)
            if len(b) != n:
                raise ValueError(f"{path}: truncated GGUF header")
            return b

        def read_str() -> str:
            (slen,) = struct.unpack("<Q", read_exact(8))
            return read_exact(slen).decode("utf-8", errors="replace")

        def read_val(vtype: int, key: str = "") -> Any:
            if vtype == 8:
                return read_str()
            if vtype == 9:
                et, cnt = struct.unpack("<IQ", read_exact(12))
                if et in _GGUF_SCALAR_FMTS:
                    fmt, sz = _GGUF_SCALAR_FMTS[et]
                    if skip_tokenizer_arrays and key.startswith("tokenizer.") and cnt > 64:
                        f.seek(cnt * sz, os.SEEK_CUR)
                        return None
                    raw = read_exact(cnt * sz)
                    return list(struct.unpack(f"<{cnt}{fmt[1]}", raw))
                if skip_tokenizer_arrays and key.startswith("tokenizer.") and et == 8 and cnt > 64:
                    for _ in range(cnt):
                        (slen,) = struct.unpack("<Q", read_exact(8))
                        f.seek(slen, os.SEEK_CUR)
                    return None
                return [read_val(et) for _ in range(cnt)]
            if vtype not in _GGUF_SCALAR_FMTS:
                raise ValueError(f"{path}: unknown GGUF KV value type {vtype}")
            fmt, sz = _GGUF_SCALAR_FMTS[vtype]
            return struct.unpack(fmt, read_exact(sz))[0]

        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            k = read_str()
            (vt,) = struct.unpack("<I", read_exact(4))
            val = read_val(vt, k)
            if not (skip_tokenizer_arrays and k.startswith("tokenizer.")):
                kv[k] = val

        tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            tname = read_str()
            (nd,) = struct.unpack("<I", read_exact(4))
            dims = struct.unpack(f"<{nd}Q", read_exact(8 * nd))
            qtype, off = struct.unpack("<IQ", read_exact(12))
            tensors.append((tname, tuple(int(d) for d in dims), int(qtype), int(off)))

        pos = f.tell()
        align = int(kv.get("general.alignment", 32) or 32)
        data_start = ((pos + align - 1) // align) * align
    return kv, tensors, data_start


def is_ampint_gguf(path: str | os.PathLike) -> bool:
    """Fast header-only check: True if `path` is a llamAmpere / ATX-AI4 `nemochonk` GGUF."""
    p = Path(path).expanduser()
    if not p.is_file():
        return False
    try:
        with p.open("rb") as f:
            if f.read(4) != b"GGUF":
                return False
        parts = gw.gguf_parts(str(p))
        kv0, tensors0, _ = _parse_gguf_header_file(Path(parts[0]), skip_tokenizer_arrays=True)
    except Exception:
        return False

    if str(kv0.get("general.architecture") or "").strip().lower() != nv.ARCH:
        return False
    if "ait.format_version" in kv0:
        return True

    def _has_ampint_tensors(tlist: list[tuple[str, tuple[int, ...], int, int]]) -> bool:
        for name, _, qtype, _ in tlist:
            if qtype in AMPINT_CUSTOM_TYPES or name.endswith(_HOT_COLD_SUFFIXES):
                return True
        return False

    if _has_ampint_tensors(tensors0):
        return True
    for part in parts[1:]:
        try:
            _, tlist, _ = _parse_gguf_header_file(Path(part), skip_tokenizer_arrays=True)
            if _has_ampint_tensors(tlist):
                return True
        except Exception:
            return False
    return False


class _AmpIntGGUFReader:
    """Minimal zero-copy mmap reader over a single or split llamAmpere GGUF."""

    def __init__(self, path: str | os.PathLike):
        self.paths: list[str] = gw.gguf_parts(str(Path(path).expanduser()))
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, _GGUFTensorInfo] = {}
        self._fds: list[int] = []
        self._mmaps: list[mmap.mmap] = []
        self._data_starts: list[int] = []

        parts_kv: list[dict[str, Any]] = []
        parts_names: list[list[str]] = []
        try:
            for idx, pstr in enumerate(self.paths):
                pp = Path(pstr)
                kv_i, tlist_i, data_start = _parse_gguf_header_file(pp, skip_tokenizer_arrays=True)
                if idx == 0:
                    self.kv = kv_i
                parts_kv.append({k: kv_i[k] for k in gw.SPLIT_KEYS if k in kv_i})
                parts_names.append([t[0] for t in tlist_i])

                fd = os.open(pstr, os.O_RDONLY)
                self._fds.append(fd)
                fsize = os.fstat(fd).st_size
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                self._mmaps.append(mm)
                self._data_starts.append(data_start)

                for name, ne, qtype, off in tlist_i:
                    nbytes = ggml_tensor_nbytes(ne, qtype)
                    abs_off = data_start + off
                    if abs_off + nbytes > fsize:
                        raise ValueError(
                            f"{pstr}: tensor {name} [{abs_off}:{abs_off + nbytes}] exceeds file size {fsize}"
                        )
                    self.tensors[name] = _GGUFTensorInfo(
                        name=name, ne=ne, qtype=qtype, offset=abs_off, nbytes=nbytes, part_idx=idx
                    )
            gw.check_split(parts_kv, parts_names)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for mm in self._mmaps:
            try:
                mm.close()
            except Exception:
                pass
        self._mmaps.clear()
        for fd in self._fds:
            try:
                os.close(fd)
            except Exception:
                pass
        self._fds.clear()

    def raw_bytes(self, name: str) -> np.ndarray:
        """Zero-copy 1D uint8 NumPy view over tensor `name`'s payload bytes."""
        info = self.tensors[name]
        mm = self._mmaps[info.part_idx]
        return np.frombuffer(mm, dtype=np.uint8, count=info.nbytes, offset=info.offset)


# ====================================================================================================
# CUDA Library Builder & C ABI Bindings (`native/kernels/m5_ampint_moe.cu`)
# ====================================================================================================

_CUDA_SOURCE = Path(__file__).resolve().parents[1] / "native" / "kernels" / "m5_ampint_moe.cu"
_CUDA_CONTRACT = "sm75-m5-ampint-moe-v1"
_CUDA_STEM = "kaillm_m5_ampint_moe"
_CUDA_LIBS: dict[str, ctypes.CDLL] = {}
_CUDA_LOCK = threading.Lock()


@lru_cache(maxsize=8)
def _build_ampint_cuda_lib(architecture: str | None = None) -> dict[str, Any]:
    from ..quantization.yaqa_cuda import build_cuda_library

    return build_cuda_library(_CUDA_SOURCE, _CUDA_CONTRACT, _CUDA_STEM, architecture=architecture)


def _bind_ampint_cuda_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci = ctypes.c_void_p, ctypes.c_int

    for fn in (
        "ampint_155_rotate_x_bf16_to_bf16",
        "ampint_155_rotate_x_f16_to_f16",
        "ampint_155_rotate_x_f32_to_f32",
    ):
        getattr(lib, fn).argtypes = [vp, vp, vp, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci

    for fn in (
        "ampint_155_moe_gemv_bf16",
        "ampint_155_moe_gemv_f16",
        "ampint_155_moe_gemv_f32",
    ):
        getattr(lib, fn).argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci

    for fn in (
        "ampint_155_moe_gemv_grouped_bf16",
        "ampint_155_moe_gemv_grouped_f16",
        "ampint_155_moe_gemv_grouped_f32",
    ):
        getattr(lib, fn).argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci

    for fn in (
        "ampint_155_moe_dequant_bf16",
        "ampint_155_moe_dequant_f16",
        "ampint_155_moe_dequant_f32",
    ):
        getattr(lib, fn).argtypes = [vp, vp, vp, ci, ci, ci, ci, ci, vp]
        getattr(lib, fn).restype = ci

    return lib


def _get_ampint_cuda_lib(device: torch.device) -> ctypes.CDLL:
    from ..native.cuda_architecture import bind_library_architecture, device_architecture
    from ..native.platform_compat import load_shared_library

    arch = device_architecture(torch.cuda.get_device_capability(device))
    if arch is None:
        raise RuntimeError(f"m5_ampint_moe CUDA kernels do not support device capability on {device}")
    identity = _build_ampint_cuda_lib(arch)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, arch)
    cached = _CUDA_LIBS.get(key)
    if cached is not None:
        return cached
    with _CUDA_LOCK:
        cached = _CUDA_LIBS.get(key)
        if cached is not None:
            return cached
        lib = _bind_ampint_cuda_lib(load_shared_library(identity["library"]))
        _CUDA_LIBS[key] = lib
        return lib


def _check_cuda_rc(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op} CUDA kernel failed with cudaError={rc}")


# ====================================================================================================
# Dense Linear Part (BF16 / F16 / F32, matches M5LinearMethod / M5Router LinearPart contract)
# ====================================================================================================


@contextlib.contextmanager
def _fp32_highest():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


class M5AmpIntDenseLinearPart(nn.Module):
    """Dense BF16 / F16 / F32 linear shard implementing the Mistral 5 `LinearPart` contract."""

    def __init__(self, weight: torch.Tensor, *, source_type: str | None = None):
        super().__init__()
        if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                f"M5AmpIntDenseLinearPart expects 2D BF16/F16/F32 weight, got {tuple(weight.shape)} {weight.dtype}"
            )
        self.register_buffer("weight", weight.contiguous(), persistent=False)
        self._rows = int(weight.shape[0])
        self._cols = int(weight.shape[1])
        self._source_type = source_type or {
            torch.bfloat16: "BF16",
            torch.float16: "F16",
            torch.float32: "F32",
        }[weight.dtype]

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
        return self._source_type

    @property
    def dtype_label(self) -> str:
        return self._source_type

    def dequantize_cpu(self) -> torch.Tensor:
        return self.weight.detach().cpu().float().contiguous()

    def slice_rows(self, r0: int, r1: int) -> "M5AmpIntDenseLinearPart":
        r0, r1 = int(r0), int(r1)
        if not (0 <= r0 < r1 <= self._rows):
            raise ValueError(f"row slice [{r0}, {r1}) out of bounds for rows={self._rows}")
        return M5AmpIntDenseLinearPart(self.weight[r0:r1].contiguous(), source_type=self._source_type)

    def slice_cols(self, c0: int, c1: int, *, fp32_fallback: bool = False) -> "M5AmpIntDenseLinearPart":
        del fp32_fallback
        c0, c1 = int(c0), int(c1)
        if not (0 <= c0 < c1 <= self._cols):
            raise ValueError(f"col slice [{c0}, {c1}) out of bounds for cols={self._cols}")
        return M5AmpIntDenseLinearPart(self.weight[:, c0:c1].contiguous(), source_type=self._source_type)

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


# ====================================================================================================
# Expert Stages: AmpIntAIF25ColdStage (type 155/156) & AmpIntHotColdStage (MXFP4 hot + AIF25_V3 cold)
# ====================================================================================================


def decode_bucket_perm(perm_i16: np.ndarray, n_hot: int, n_cold: int) -> tuple[np.ndarray, np.ndarray]:
    """Validate `blk.L.ffn_exps_perm.weight` (`I16 [E]` -> `uint16`) and build `(hot_lut, cold_lut)` int32 `[E]`.

    Matches `llama_moe_bucket_validate_perm` / `llama_moe_bucket_expand_maps` in `src/llama-moe-bucket.h`:
      - bit 15 (`0x8000`) == 0 -> hot bucket, local slot = `entry & 0x7FFF` in `[0, n_hot)`
      - bit 15 (`0x8000`) == 1 -> cold bucket, local slot = `entry & 0x7FFF` in `[0, n_cold)`
    """
    u16 = np.asarray(perm_i16).view(np.uint16).reshape(-1)
    n_expert = int(u16.size)
    if n_expert <= 0 or n_hot < 0 or n_cold < 0 or (n_hot + n_cold != n_expert):
        raise ValueError(
            f"invalid hot/cold bucket counts: n_hot={n_hot}, n_cold={n_cold}, n_expert={n_expert}"
        )
    if n_hot > MOE_BUCKET_SLOT_MASK or n_cold > MOE_BUCKET_SLOT_MASK:
        raise ValueError(f"bucket size exceeds 15-bit slot encoding limit: n_hot={n_hot}, n_cold={n_cold}")

    is_cold = (u16 & np.uint16(MOE_BUCKET_COLD_BIT)) != 0
    slots = (u16 & np.uint16(MOE_BUCKET_SLOT_MASK)).astype(np.int32)

    hot_slots = slots[~is_cold]
    cold_slots = slots[is_cold]
    if hot_slots.size != n_hot or cold_slots.size != n_cold:
        raise ValueError(
            f"perm bucket counts ({hot_slots.size} hot, {cold_slots.size} cold) != "
            f"tensor shapes ({n_hot} hot, {n_cold} cold)"
        )
    if n_hot > 0:
        if int(hot_slots.min()) < 0 or int(hot_slots.max()) >= n_hot or np.unique(hot_slots).size != n_hot:
            raise ValueError(f"perm hot slots are not a bijection onto [0, {n_hot})")
    if n_cold > 0:
        if int(cold_slots.min()) < 0 or int(cold_slots.max()) >= n_cold or np.unique(cold_slots).size != n_cold:
            raise ValueError(f"perm cold slots are not a bijection onto [0, {n_cold})")

    hot_lut = np.where(~is_cold, slots, np.int32(-1)).astype(np.int32)
    cold_lut = np.where(is_cold, slots, np.int32(-1)).astype(np.int32)
    return hot_lut, cold_lut


class AmpIntAIF25ColdStage:
    """Routed expert stage for `GGML_TYPE_AIF25_V3` (type 155, SPAN=256) / `156` (SPAN=128).

    Satisfies the `Relu2Experts` stage contract:
      - `.E`, `.rows`, `.cols`, `.dense(e, dtype) -> [rows, cols]`
      - `.run(x, ids, shared, pass_index=None) -> float32 [T * k, rows]`
    Handles negative expert IDs (`ids < 0`) cleanly with `0.0` output and zero host syncs.
    """

    def __init__(
        self,
        data: torch.Tensor,
        rows: int,
        cols: int,
        *,
        qtype: int = GGML_TYPE_AIF25_V3,
    ):
        qt = int(qtype)
        if qt not in AIF25_V3_SPANS:
            raise ValueError(f"AmpIntAIF25ColdStage expects type 155 or 156, got {qt}")
        span = AIF25_V3_SPANS[qt]
        rows, cols = int(rows), int(cols)
        if rows <= 0 or cols <= 0 or (rows % 16) != 0 or (cols % span) != 0:
            raise ValueError(
                f"AIF25_V3(span={span}) requires rows%16==0 and cols%{span}==0, got ({rows}, {cols})"
            )
        exp_bytes = (rows // 16) * ampint_slab_nbytes(qt, cols)
        d = data.contiguous().view(torch.uint8)
        if d.ndim == 1:
            if d.numel() % exp_bytes != 0:
                raise ValueError(f"AIF25_V3 flat buffer {d.numel()} not divisible by exp_bytes={exp_bytes}")
            d = d.reshape(d.numel() // exp_bytes, exp_bytes)
        elif d.ndim == 2:
            if int(d.shape[1]) != exp_bytes:
                raise ValueError(f"AIF25_V3 data row bytes {d.shape[1]} != expected {exp_bytes}")
        else:
            d = d.reshape(int(d.shape[0]), -1)
            if int(d.shape[1]) != exp_bytes:
                raise ValueError(f"AIF25_V3 data expert bytes {d.shape[1]} != expected {exp_bytes}")

        self.qtype = qt
        self.span = span
        self.E = int(d.shape[0])
        self.rows = rows
        self.cols = cols
        self.exp_bytes = exp_bytes
        self.data = d.contiguous()
        self.device = self.data.device

    @property
    def nbytes(self) -> int:
        return int(self.data.numel())

    def to(self, device: str | torch.device) -> "AmpIntAIF25ColdStage":
        dev = torch.device(device)
        self.data = self.data.to(dev)
        self.device = dev
        return self

    def dense(self, e: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        e = int(e)
        if not (0 <= e < self.E):
            raise IndexError(f"cold expert {e} out of bounds for E={self.E}")
        raw_e = self.data[e].detach().cpu().numpy()
        w = dequantize_aif25_v3_slabs(raw_e, self.rows, self.cols, span=self.span, unrotate=True)
        return torch.from_numpy(w).to(dtype)

    def _run_cpu(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        T, k = int(ids.shape[0]), int(ids.shape[1])
        R = T * k
        flat = ids.reshape(-1)
        out = torch.zeros((R, self.rows), dtype=torch.float32, device=x.device)
        if R == 0 or self.E == 0:
            return out
        xin = x.float()
        for e in flat.unique().tolist():
            if e < 0:
                continue
            sel = (flat == e).nonzero(as_tuple=True)[0]
            rows_in = xin[sel // k] if shared else xin[sel]
            out[sel] = rows_in @ self.dense(e, torch.float32).t()
        return out

    def _run_cuda(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        T, k = int(ids.shape[0]), int(ids.shape[1])
        R = T * k
        dev = x.device
        if R == 0 or self.E == 0:
            return torch.zeros((R, self.rows), dtype=torch.float32, device=dev)

        lib = _get_ampint_cuda_lib(dev)
        ids_i32 = ids.reshape(-1).to(device=dev, dtype=torch.int32).contiguous()
        act_div = k if shared else 1
        xc = x.contiguous()
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        n_rot_rows = T if shared else R

        prefill_min_r = int(os.getenv("KAILLM_AMPINT_PREFILL_MIN_R", "2048"))
        if R <= prefill_min_r:
            x_rot = torch.empty((n_rot_rows, self.cols), dtype=torch.float32, device=dev)
            if xc.dtype == torch.bfloat16:
                sfx = "bf16"
                xin = xc
            elif xc.dtype == torch.float16:
                sfx = "f16"
                xin = xc
            else:
                sfx = "f32"
                xin = xc.float().contiguous()

            grouped_min_r = int(os.getenv("KAILLM_AMPINT_GROUPED_MIN_R", "64"))
            if grouped_min_r > 0 and R >= grouped_min_r:
                from ..inkling.iq_cuda import (
                    build_expert_tiles_chunk_gpu,
                    build_grouped_tiles_small,
                    sort_tokens_by_expert,
                )

                out = torch.zeros((R, self.rows), dtype=torch.float32, device=dev)
                fn_g = getattr(lib, f"ampint_155_moe_gemv_grouped_{sfx}")
                if self.E <= 256:
                    perm32, t0, t1, te = build_grouped_tiles_small(ids_i32, R, self.E, 4)
                    tile_chunks = [(t0, t1, te)]
                else:
                    perm, offs = sort_tokens_by_expert(ids_i32, self.E)
                    perm32 = perm.to(torch.int32).contiguous()
                    tile_chunks = []
                    for e_start in range(0, self.E, 256):
                        e_count = min(256, self.E - e_start)
                        t0, t1, te = build_expert_tiles_chunk_gpu(offs, R, e_start, e_count, 4)
                        if e_start > 0:
                            te = torch.where(te >= 0, te + e_start, te)
                        tile_chunks.append((t0, t1, te))
                for t0, t1, te in tile_chunks:
                    rc = fn_g(
                        xin.data_ptr(),
                        self.data.data_ptr(),
                        ids_i32.data_ptr(),
                        perm32.data_ptr(),
                        t0.data_ptr(),
                        t1.data_ptr(),
                        te.data_ptr(),
                        x_rot.data_ptr(),
                        out.data_ptr(),
                        R,
                        int(te.shape[0]),
                        act_div,
                        self.rows,
                        self.cols,
                        self.span,
                        stream,
                    )
                    _check_cuda_rc(rc, "ampint_155_moe_gemv_grouped")
                return out

            out = torch.empty((R, self.rows), dtype=torch.float32, device=dev)
            fn = getattr(lib, f"ampint_155_moe_gemv_{sfx}")
            rc = fn(
                xin.data_ptr(),
                self.data.data_ptr(),
                ids_i32.data_ptr(),
                x_rot.data_ptr(),
                out.data_ptr(),
                R,
                act_div,
                self.rows,
                self.cols,
                self.span,
                stream,
            )
            _check_cuda_rc(rc, "ampint_155_moe_gemv")
            return out

        # Prefill / large-R path: rotate x once -> active-expert rotated-basis dequant + grouped_moe_triton
        mm_dtype = (
            torch.float16
            if xc.dtype == torch.float16
            else (torch.float32 if xc.dtype == torch.float32 else torch.bfloat16)
        )
        xm = xc if xc.dtype == mm_dtype else xc.to(mm_dtype)
        x_rot = torch.empty((n_rot_rows, self.cols), dtype=mm_dtype, device=dev)
        rot_ids_ptr = 0 if shared else ids_i32.data_ptr()
        if mm_dtype == torch.bfloat16:
            rot_fn = lib.ampint_155_rotate_x_bf16_to_bf16
            deq_fn = lib.ampint_155_moe_dequant_bf16
        elif mm_dtype == torch.float16:
            rot_fn = lib.ampint_155_rotate_x_f16_to_f16
            deq_fn = lib.ampint_155_moe_dequant_f16
        else:
            rot_fn = lib.ampint_155_rotate_x_f32_to_f32
            deq_fn = lib.ampint_155_moe_dequant_f32

        rc = rot_fn(xm.data_ptr(), rot_ids_ptr, x_rot.data_ptr(), n_rot_rows, self.cols, self.span, stream)
        _check_cuda_rc(rc, "ampint_155_rotate_x")

        out = torch.zeros((R, self.rows), dtype=torch.float32, device=dev)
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
            e_chunk = min(
                256,
                self.E,
                max(
                    64 if total_gb >= 40.0 else 1,
                    default_expert_chunk(dev, self.E, rows=self.rows, cols=self.cols, use_fp8=False),
                ),
            )
            bm = 16 if R < 4096 else (32 if R < 16384 else 64)
            w_buf_full = (
                get_fp16_workspace(dev, e_chunk, self.rows, self.cols)
                if mm_dtype == torch.float16
                else get_bf16_workspace(dev, e_chunk, self.rows, self.cols)
            )
            for e_start in range(0, self.E, e_chunk):
                e_count = min(e_chunk, self.E - e_start)
                w_chunk = w_buf_full[:e_count]
                t0, t1, te = build_expert_tiles_chunk_gpu(offs, R, e_start, e_count, bm)
                rc = deq_fn(
                    self.data.data_ptr(),
                    offs.data_ptr(),
                    w_chunk.data_ptr(),
                    e_start,
                    e_count,
                    self.rows,
                    self.cols,
                    self.span,
                    stream,
                )
                _check_cuda_rc(rc, "ampint_155_moe_dequant")
                grouped_moe_triton(
                    x_rot,
                    w_chunk,
                    perm32,
                    t0,
                    t1,
                    te,
                    top_k=k if shared else 1,
                    shared_x=shared,
                    x_is_sorted=False,
                    scatter_y=True,
                    scalar_scale=1.0,
                    bm=bm,
                    out=out,
                    offs=offs,
                    e_start=e_start,
                )
            return out

        # FP32 prefill fallback (eager-only diagnostic path)
        valid_mask = ids_i32 >= 0
        if not bool(valid_mask.any()):
            return out
        uniq_e = torch.unique(ids_i32[valid_mask]).to(torch.int32).contiguous()
        chunk_sz = 32
        deq_buf = torch.empty((min(chunk_sz, int(uniq_e.numel())), self.rows, self.cols), dtype=torch.float32, device=dev)
        for start in range(0, int(uniq_e.numel()), chunk_sz):
            sub_e = uniq_e[start : start + chunk_sz].tolist()
            for idx_in_chunk, e_val in enumerate(sub_e):
                rc = deq_fn(
                    self.data.data_ptr(),
                    0,
                    deq_buf[idx_in_chunk : idx_in_chunk + 1].data_ptr(),
                    int(e_val),
                    1,
                    self.rows,
                    self.cols,
                    self.span,
                    stream,
                )
                _check_cuda_rc(rc, "ampint_155_moe_dequant_f32")
                sel = (ids_i32 == e_val).nonzero(as_tuple=True)[0]
                rows_in = x_rot[sel // k] if shared else x_rot[sel]
                out[sel] = torch.mm(rows_in, deq_buf[idx_in_chunk].t())
        return out

    def run(self, x: torch.Tensor, ids: torch.Tensor, shared: bool, pass_index=None) -> torch.Tensor:
        del pass_index
        T, k = int(ids.shape[0]), int(ids.shape[1])
        R = T * k
        if R == 0:
            return torch.empty((0, self.rows), dtype=torch.float32, device=x.device)
        if not x.is_cuda or self.device.type != "cuda":
            return self._run_cpu(x, ids, shared)
        if R > 32768 and not torch.cuda.is_current_stream_capturing():
            t_step = max(1, 32768 // max(k, 1))
            chunks = []
            for t0 in range(0, T, t_step):
                t1 = min(T, t0 + t_step)
                x_sub = x[t0:t1] if shared else x[t0 * k : t1 * k]
                chunks.append(self._run_cuda(x_sub, ids[t0:t1], shared))
            return torch.cat(chunks, dim=0)
        return self._run_cuda(x, ids, shared)


class AmpIntHotColdStage:
    """Zero-host-sync, CUDA-graph-safe hot/cold split MoE stage (`MXFP4` hot + `AIF25_V3` cold).

    Satisfies the `Relu2Experts` stage contract:
      - `.E`, `.rows`, `.cols`, `.dense(e, dtype) -> [rows, cols]`
      - `.run(x, ids, shared, pass_index=None) -> float32 [T * k, rows]`
    Computes `y_hot` and `y_cold` into disjoint buffers (so `iq_cuda.run_iq_moe_cuda` zeroing `y_hot`
    when `E_hot > 256` can never clobber `y_cold`) and combines via `torch.where`.
    """

    def __init__(
        self,
        hot_lut: torch.Tensor,
        cold_lut: torch.Tensor,
        hot_w: torch.Tensor | None,
        cold_stage: AmpIntAIF25ColdStage | None,
        rows: int,
        cols: int,
        *,
        hot_qtype: int = GGML_TYPE_MXFP4,
    ):
        hl = hot_lut.to(dtype=torch.int32).reshape(-1).contiguous()
        cl = cold_lut.to(dtype=torch.int32).reshape(-1).contiguous()
        if hl.shape != cl.shape:
            raise ValueError(f"hot_lut {tuple(hl.shape)} != cold_lut {tuple(cl.shape)}")
        self.E = int(hl.numel())
        self.rows = int(rows)
        self.cols = int(cols)
        self.hot_qtype = int(hot_qtype)
        self.hot_lut = hl
        self.cold_lut = cl
        self._hot_lut_cpu = hl.detach().cpu().tolist()
        self._cold_lut_cpu = cl.detach().cpu().tolist()
        self.hot_w = None if (hot_w is None or int(hot_w.shape[0]) == 0) else hot_w.contiguous()
        self.cold_stage = None if (cold_stage is None or cold_stage.E == 0) else cold_stage
        self.device = (
            self.hot_w.device
            if self.hot_w is not None
            else (self.cold_stage.device if self.cold_stage is not None else hl.device)
        )

    @property
    def nbytes(self) -> int:
        total = int(self.hot_lut.numel() * 4 + self.cold_lut.numel() * 4)
        if self.hot_w is not None:
            total += int(self.hot_w.numel() * self.hot_w.element_size())
        if self.cold_stage is not None:
            total += self.cold_stage.nbytes
        return total

    def to(self, device: str | torch.device) -> "AmpIntHotColdStage":
        dev = torch.device(device)
        self.hot_lut = self.hot_lut.to(dev)
        self.cold_lut = self.cold_lut.to(dev)
        if self.hot_w is not None:
            self.hot_w = self.hot_w.to(dev)
        if self.cold_stage is not None:
            self.cold_stage.to(dev)
        self.device = dev
        return self

    def _dense_hot(self, slot: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        from ..inkling.ggml_types import dequantize as dequantize_new

        assert self.hot_w is not None
        raw = self.hot_w[int(slot)].detach().cpu().contiguous()
        w = dequantize_new(raw, self.hot_qtype, self.cols).reshape(self.rows, self.cols)
        return w.to(dtype)

    def dense(self, e: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        e = int(e)
        if not (0 <= e < self.E):
            raise IndexError(f"expert {e} out of bounds for E={self.E}")
        h_slot = self._hot_lut_cpu[e]
        if h_slot >= 0:
            return self._dense_hot(h_slot, dtype)
        c_slot = self._cold_lut_cpu[e]
        if c_slot >= 0 and self.cold_stage is not None:
            return self.cold_stage.dense(c_slot, dtype)
        raise RuntimeError(f"expert {e} mapped to neither hot nor cold bucket")

    def _run_hot_cpu(self, x: torch.Tensor, hot_ids: torch.Tensor, shared: bool) -> torch.Tensor:
        T, k = int(hot_ids.shape[0]), int(hot_ids.shape[1])
        R = T * k
        flat = hot_ids.reshape(-1)
        out = torch.zeros((R, self.rows), dtype=torch.float32, device=x.device)
        if self.hot_w is None or R == 0:
            return out
        xin = x.float()
        for h_slot in flat.unique().tolist():
            if h_slot < 0:
                continue
            sel = (flat == h_slot).nonzero(as_tuple=True)[0]
            rows_in = xin[sel // k] if shared else xin[sel]
            out[sel] = rows_in @ self._dense_hot(h_slot, torch.float32).t()
        return out

    def _run_impl(self, x: torch.Tensor, ids: torch.Tensor, shared: bool, pass_index=None) -> torch.Tensor:
        T, k = int(ids.shape[0]), int(ids.shape[1])
        R = T * k
        dev = x.device
        if R == 0 or self.E == 0:
            return torch.zeros((R, self.rows), dtype=torch.float32, device=dev)

        ids_i32 = ids.to(device=dev, dtype=torch.int32)
        valid = (ids_i32 >= 0) & (ids_i32 < self.E)
        safe = ids_i32.clamp(0, max(self.E - 1, 0)).long()
        neg_one = torch.full_like(ids_i32, -1)
        if self.hot_lut.device != dev:
            self.hot_lut = self.hot_lut.to(dev)
            self.cold_lut = self.cold_lut.to(dev)
        hot_ids = torch.where(valid, self.hot_lut[safe], neg_one)
        cold_ids = torch.where(valid, self.cold_lut[safe], neg_one)

        if self.hot_w is None:
            if self.cold_stage is None:
                return torch.zeros((R, self.rows), dtype=torch.float32, device=dev)
            return self.cold_stage.run(x, cold_ids, shared, pass_index)

        if not x.is_cuda or self.device.type != "cuda":
            y_hot = self._run_hot_cpu(x, hot_ids, shared)
            if self.cold_stage is None:
                return y_hot
            y_cold = self.cold_stage.run(x, cold_ids, shared, pass_index)
            is_hot = (hot_ids.reshape(-1) >= 0)[:, None]
            return torch.where(is_hot, y_hot, y_cold)

        from ..inkling import iq_cuda

        y_hot = torch.zeros((R, self.rows), dtype=torch.float32, device=dev)
        iq_cuda.run_iq_moe_cuda(
            x,
            self.hot_w,
            hot_ids,
            self.hot_qtype,
            self.rows,
            self.cols,
            shared,
            out=y_hot,
        )
        if self.cold_stage is None:
            return torch.where((hot_ids.reshape(-1) >= 0)[:, None], y_hot, torch.zeros_like(y_hot))
        y_cold = self.cold_stage.run(x, cold_ids, shared, pass_index)
        is_hot = (hot_ids.reshape(-1) >= 0)[:, None]
        return torch.where(is_hot, y_hot, y_cold)

    def run(self, x: torch.Tensor, ids: torch.Tensor, shared: bool, pass_index=None) -> torch.Tensor:
        T, k = int(ids.shape[0]), int(ids.shape[1])
        R = T * k
        if R == 0:
            return torch.empty((0, self.rows), dtype=torch.float32, device=x.device)
        if R > 32768 and x.is_cuda and not torch.cuda.is_current_stream_capturing():
            t_step = max(1, 32768 // max(k, 1))
            chunks = []
            for t0 in range(0, T, t_step):
                t1 = min(T, t0 + t_step)
                x_sub = x[t0:t1] if shared else x[t0 * k : t1 * k]
                chunks.append(self._run_impl(x_sub, ids[t0:t1], shared, pass_index))
            return torch.cat(chunks, dim=0)
        return self._run_impl(x, ids, shared, pass_index)


# ====================================================================================================
# Unified M5CheckpointView Implementation: M5AmpIntView
# ====================================================================================================


def _trim_trunk_kv(kv: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Return `(trunk_kv, n_trunk)` with trailing `nextn_predict_layers` MTP entries stripped."""
    a = nv.ARCH
    n_all = int(kv[f"{a}.block_count"])
    n_nextn = int(kv.get(f"{a}.nextn_predict_layers", 0) or 0)
    if n_nextn < 0 or n_nextn >= n_all:
        raise ValueError(f"invalid block_count={n_all}, nextn_predict_layers={n_nextn}")
    n_trunk = n_all - n_nextn
    if n_nextn == 0:
        return dict(kv), n_trunk

    trimmed = dict(kv)
    trimmed[f"{a}.block_count"] = n_trunk
    for key in (
        f"{a}.feed_forward_length",
        f"{a}.attention.head_count_kv",
        f"{a}.expert_feed_forward_length",
    ):
        v = kv.get(key)
        if isinstance(v, (list, tuple)) and len(v) == n_all:
            trimmed[key] = list(v[:n_trunk])
    return trimmed, n_trunk


def _validate_ait_metadata(kv: dict[str, Any], used_types: set[int]) -> dict[int, int]:
    """Validate `ait.format_version == 2` and `ait.multiplier.<t>` per `src/llama-ait-format.h`."""
    ait_used = {t for t in used_types if 110 <= t <= 117}
    mults: dict[int, int] = {}
    if not ait_used:
        return mults
    fmt_ver = kv.get("ait.format_version")
    if fmt_ver is None or int(fmt_ver) != AIT_FORMAT_VERSION:
        raise ValueError(
            f"AIT weights {sorted(ait_used)} require ait.format_version={AIT_FORMAT_VERSION}, got {fmt_ver!r}"
        )
    for t in sorted(ait_used):
        expected = AIT_U_PARAMS[t][1] if t in AIT_U_PARAMS else None
        if expected is None:
            continue
        mkey = f"ait.multiplier.{t}"
        got = kv.get(mkey)
        if got is None or int(got) != expected:
            raise ValueError(f"{mkey}: expected {expected} (0x{expected:08x}), got {got!r}")
        mults[t] = int(got)
    return mults


class M5AmpIntView:
    """Unified `M5CheckpointView` over a JakeATX/llamAmpere ATX-AI4 `nemochonk` GGUF."""

    ARCH: str = ARCH
    format_name: str = FORMAT_NAME

    def __init__(self, path: str | os.PathLike, *, max_forget: float | None = None):
        self.path = str(Path(path).expanduser().resolve())
        self.max_forget = float(gw.RELEASE_MAX_FORGET if max_forget is None else max_forget)
        self.stats: dict[str, Any] = {"snap": {}}
        self.reader = _AmpIntGGUFReader(self.path)
        self.safetensors_files: list[str] = list(self.reader.paths)
        self.kv: dict[str, Any] = self.reader.kv

        arch = str(self.kv.get("general.architecture") or "").strip().lower()
        if arch != nv.ARCH:
            self.reader.close()
            raise ValueError(f"{self.path}: expected general.architecture={nv.ARCH!r}, got {arch!r}")

        self._trunk_kv, self._n_trunk = _trim_trunk_kv(self.kv)
        self.layout: gw.Layout = nv.layout_from_kv(self._trunk_kv, self.max_forget)
        gw.gguf_math_check(self.layout)

        # Inspect only trunk + global tensors for AIT metadata validation
        used_types = set()
        for tname, info in self.reader.tensors.items():
            m = re.match(r"^blk\.(\d+)\.", tname)
            if m is not None and int(m.group(1)) >= self._n_trunk:
                continue
            used_types.add(info.qtype)
        self._ait_multipliers: dict[int, int] = _validate_ait_metadata(self.kv, used_types)

        base_map = nv.name_map(self.layout)
        self._linears: dict[str, tuple[str, np.ndarray | None, int, int, int]] = {}
        self._float_entries: list[tuple[str, tuple]] = []
        self._moe_sublayer_info: dict[int, dict[str, Any]] = {}
        self._embedding_info: _GGUFTensorInfo | None = None
        self.skipped: list[str] = []

        consumed: set[str] = set()

        # 1. Token embeddings
        if "token_embd.weight" in self.reader.tensors:
            self._embedding_info = self.reader.tensors["token_embd.weight"]
            consumed.add("token_embd.weight")

        # 2. MoE expert blocks (hot/cold split OR monolithic)
        for b, (ms, _) in enumerate(self.layout.sublayers):
            if self.layout.ffn_kind(b) != "moe":
                continue
            p = f"blk.{b}"
            perm_name = f"{p}.ffn_exps_perm.weight"
            up_hot = f"{p}.ffn_up_exps_hot.weight"
            dn_hot = f"{p}.ffn_down_exps_hot.weight"
            up_cold = f"{p}.ffn_up_exps_cold.weight"
            dn_cold = f"{p}.ffn_down_exps_cold.weight"
            up_mono = f"{p}.ffn_up_exps.weight"
            dn_mono = f"{p}.ffn_down_exps.weight"

            if perm_name in self.reader.tensors:
                for req in (up_hot, dn_hot, up_cold, dn_cold):
                    if req not in self.reader.tensors:
                        raise KeyError(f"{self.path}: {perm_name} present without {req}")
                self._moe_sublayer_info[ms] = {
                    "block": b,
                    "mode": "hot_cold",
                    "perm": perm_name,
                    "up_hot": up_hot,
                    "down_hot": dn_hot,
                    "up_cold": up_cold,
                    "down_cold": dn_cold,
                }
                consumed.update((perm_name, up_hot, dn_hot, up_cold, dn_cold))
            elif up_mono in self.reader.tensors and dn_mono in self.reader.tensors:
                self._moe_sublayer_info[ms] = {
                    "block": b,
                    "mode": "monolithic",
                    "up": up_mono,
                    "down": dn_mono,
                }
                consumed.update((up_mono, dn_mono))
            else:
                raise KeyError(f"{self.path}: block {b} missing routed expert tensors")

        # 3. Non-expert tensors from nemochonk name_map
        for gname, entry in base_map.items():
            kind = entry[0]
            if gname == "token_embd.weight" or kind == "experts":
                continue
            if gname not in self.reader.tensors:
                if gw.OPTIONAL_PREFIX in gname:
                    continue
                raise KeyError(f"{self.path}: required tensor {gname} missing from GGUF")
            consumed.add(gname)
            info = self.reader.tensors[gname]
            ne = [d for d in info.ne]
            while len(ne) > 1 and ne[-1] == 1:
                ne.pop()
            if kind == "rows":
                rname, row_idx = entry[1], entry[2]
                if len(ne) != 2 or int(ne[1]) != int(row_idx.size):
                    raise ValueError(f"{gname}: expected 2D [{ne[0]}, {row_idx.size}], got ne={ne}")
                self._linears[rname] = (gname, row_idx, int(ne[1]), int(ne[0]), info.qtype)
            elif kind == "copy" and len(ne) == 2:
                rname = entry[1]
                self._linears[rname] = (gname, None, int(ne[1]), int(ne[0]), info.qtype)
            else:
                self._float_entries.append((gname, entry))

        # 4. Verify all remaining tensors belong strictly to skipped MTP blocks (>= n_trunk)
        for tname in self.reader.tensors:
            if tname in consumed:
                continue
            m = re.match(r"^blk\.(\d+)\.", tname)
            if m is not None and int(m.group(1)) >= self._n_trunk:
                self.skipped.append(tname)
                continue
            raise KeyError(f"{self.path}: unrecognized tensor {tname} in trunk")

        self._moe_sublayers: list[int] = sorted(self._moe_sublayer_info)

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "M5AmpIntView":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def hparam_mismatches(self, params: dict) -> list[str]:
        return nv.hparam_mismatches(self._trunk_kv, params)

    # ---- M5CheckpointView protocol -----------------------------------------------------------------

    def moe_sublayers(self) -> list[int]:
        return list(self._moe_sublayers)

    def linear_release_names(self) -> list[str]:
        return list(self._linears.keys())

    def linear_rows(self, name: str) -> int:
        return self._linears[name][2]

    def linear_cols(self, name: str) -> int:
        return self._linears[name][3]

    def _decode_tensor_f32(self, gname: str) -> torch.Tensor:
        info = self.reader.tensors[gname]
        ne = list(info.ne)
        while len(ne) > 1 and ne[-1] == 1:
            ne.pop()
        shape = tuple(reversed(ne))
        raw = self.reader.raw_bytes(gname)
        qt = info.qtype
        if qt == GGML_TYPE_F32:
            arr = np.ascontiguousarray(raw.view(np.float32)).reshape(shape)
            return torch.from_numpy(arr.copy())
        if qt == GGML_TYPE_F16:
            arr = np.ascontiguousarray(raw.view(np.float16)).astype(np.float32).reshape(shape)
            return torch.from_numpy(arr)
        if qt == GGML_TYPE_BF16:
            t = torch.from_numpy(np.ascontiguousarray(raw.view(np.int16)).copy()).view(torch.bfloat16)
            return t.reshape(shape).float()
        if qt == GGML_TYPE_Q8_0:
            rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
            cols = int(shape[-1])
            return torch.from_numpy(dequantize_q8_0_rows(raw, rows, cols).reshape(shape))
        if qt in AMPINT_CUSTOM_TYPES:
            rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
            cols = int(shape[-1])
            w = dequantize_ampint_slabs(
                raw, qt, rows, cols, mult_override=self._ait_multipliers.get(qt), unrotate=True
            )
            return torch.from_numpy(w.reshape(shape))
        from gguf import GGMLQuantizationType, quants

        arr = quants.dequantize(np.ascontiguousarray(raw), GGMLQuantizationType(qt)).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr.reshape(shape)))

    def iter_float_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        for gname, entry in self._float_entries:
            val = self._decode_tensor_f32(gname)
            yield from nv.transform(entry, val, self.layout, self.stats["snap"])

    def linear_part(
        self,
        name: str,
        r0: int | None = None,
        r1: int | None = None,
        c0: int | None = None,
        c1: int | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> M5AmpIntDenseLinearPart:
        gname, row_idx, rows, cols, qt = self._linears[name]
        rr0 = 0 if r0 is None else int(r0)
        rr1 = rows if r1 is None else int(r1)
        cc0 = 0 if c0 is None else int(c0)
        cc1 = cols if c1 is None else int(c1)
        if not (0 <= rr0 < rr1 <= rows):
            raise ValueError(f"{name}: row slice [{rr0}, {rr1}) out of bounds for rows={rows}")
        if not (0 <= cc0 < cc1 <= cols):
            raise ValueError(f"{name}: col slice [{cc0}, {cc1}) out of bounds for cols={cols}")

        raw = self.reader.raw_bytes(gname)
        sel_rows = None if row_idx is None else row_idx[rr0:rr1]
        col_slice = slice(cc0, cc1) if (cc0 != 0 or cc1 != cols) else None

        if qt == GGML_TYPE_F32:
            mat = raw.view(np.float32).reshape(rows, cols)
            sub = mat[sel_rows] if sel_rows is not None else mat[rr0:rr1]
            if col_slice is not None:
                sub = sub[:, col_slice]
            w = torch.from_numpy(np.ascontiguousarray(sub).copy())
        elif qt == GGML_TYPE_F16:
            mat = raw.view(np.float16).reshape(rows, cols)
            sub = mat[sel_rows] if sel_rows is not None else mat[rr0:rr1]
            if col_slice is not None:
                sub = sub[:, col_slice]
            w = torch.from_numpy(np.ascontiguousarray(sub).copy())
        elif qt == GGML_TYPE_BF16:
            mat = raw.view(np.int16).reshape(rows, cols)
            sub = mat[sel_rows] if sel_rows is not None else mat[rr0:rr1]
            if col_slice is not None:
                sub = sub[:, col_slice]
            w = torch.from_numpy(np.ascontiguousarray(sub).copy()).view(torch.bfloat16)
        elif qt == GGML_TYPE_Q8_0:
            row_bytes = (cols // 32) * 34
            mat = raw.reshape(rows, row_bytes)
            sub = mat[sel_rows] if sel_rows is not None else mat[rr0:rr1]
            w_f32 = dequantize_q8_0_rows(sub, sub.shape[0], cols)
            if col_slice is not None:
                w_f32 = np.ascontiguousarray(w_f32[:, col_slice])
            w = torch.from_numpy(w_f32).to(torch.bfloat16)
        elif qt in AMPINT_CUSTOM_TYPES:
            sb = ampint_slab_nbytes(qt, cols)
            slabs = raw.reshape(rows // 16, sb)
            if sel_rows is None:
                g0 = rr0 // 16
                g1 = (rr1 + 15) // 16
                w_slab = dequantize_ampint_to_bf16(
                    slabs[g0:g1],
                    qt,
                    (g1 - g0) * 16,
                    cols,
                    mult_override=self._ait_multipliers.get(qt),
                )
                w = w_slab[rr0 - g0 * 16 : rr1 - g0 * 16]
            else:
                # Decode only the unique 16-row slabs touched by sel_rows
                needed_slabs = np.unique(sel_rows >> 4)
                w_needed = dequantize_ampint_to_bf16(
                    np.ascontiguousarray(slabs[needed_slabs]),
                    qt,
                    int(needed_slabs.size) * 16,
                    cols,
                    mult_override=self._ait_multipliers.get(qt),
                )
                pos_in_needed = np.searchsorted(needed_slabs, sel_rows >> 4)
                local_rows = (pos_in_needed << 4) | (sel_rows & 15)
                w = w_needed[torch.from_numpy(local_rows.astype(np.int64))]
            if col_slice is not None:
                w = w[:, col_slice].contiguous()
            else:
                w = w.contiguous()
        else:
            w_full = self._decode_tensor_f32(gname)
            w_sub = w_full[torch.from_numpy(sel_rows.astype(np.int64))] if sel_rows is not None else w_full[rr0:rr1]
            if col_slice is not None:
                w_sub = w_sub[:, col_slice]
            w = w_sub.to(torch.bfloat16).contiguous()

        dev = torch.device(device)
        src_label = AMPINT_TYPE_NAMES.get(qt, str(qt))
        part = M5AmpIntDenseLinearPart(w, source_type=src_label)
        return part.to(dev) if dev.type != "cpu" else part

    def embedding_shape(self) -> tuple[int, int]:
        if self._embedding_info is None:
            raise KeyError(f"{self.path}: token_embd.weight missing")
        return int(self._embedding_info.ne[1]), int(self._embedding_info.ne[0])

    @property
    def embedding_type(self) -> str:
        if self._embedding_info is None:
            raise KeyError(f"{self.path}: token_embd.weight missing")
        return AMPINT_TYPE_NAMES.get(self._embedding_info.qtype, str(self._embedding_info.qtype))

    def embedding_bf16_words(self, row_start: int = 0, row_end: int | None = None) -> torch.Tensor:
        if self._embedding_info is None:
            raise KeyError(f"{self.path}: token_embd.weight missing")
        vocab, hidden = self.embedding_shape()
        r0 = int(row_start)
        r1 = vocab if row_end is None else int(row_end)
        if not (0 <= r0 <= r1 <= vocab):
            raise ValueError(f"embedding row slice [{r0}, {r1}) out of bounds for vocab={vocab}")
        n_rows = r1 - r0
        if n_rows == 0:
            return torch.empty((0, hidden), dtype=torch.int16)

        info = self._embedding_info
        raw = self.reader.raw_bytes("token_embd.weight")
        qt = info.qtype
        if qt == GGML_TYPE_BF16:
            arr = raw.view(np.int16).reshape(vocab, hidden)[r0:r1]
            return torch.from_numpy(np.ascontiguousarray(arr).copy())
        if qt == GGML_TYPE_F32:
            arr = raw.view(np.float32).reshape(vocab, hidden)[r0:r1]
            return torch.from_numpy(np.ascontiguousarray(arr)).to(torch.bfloat16).view(torch.int16)
        if qt == GGML_TYPE_F16:
            arr = raw.view(np.float16).reshape(vocab, hidden)[r0:r1]
            return torch.from_numpy(np.ascontiguousarray(arr).astype(np.float32)).to(torch.bfloat16).view(torch.int16)
        if qt == GGML_TYPE_Q8_0:
            row_bytes = (hidden // 32) * 34
            mat = raw.reshape(vocab, row_bytes)[r0:r1]
            out = torch.empty((n_rows, hidden), dtype=torch.int16)
            step = 16384
            for off in range(0, n_rows, step):
                end = min(n_rows, off + step)
                v = dequantize_q8_0_rows(mat[off:end], end - off, hidden)
                out[off:end] = torch.from_numpy(v).to(torch.bfloat16).view(torch.int16)
            return out
        if qt in AMPINT_CUSTOM_TYPES:
            g0 = r0 // 16
            g1 = (r1 + 15) // 16
            sb = ampint_slab_nbytes(qt, hidden)
            slabs = raw.reshape(vocab // 16, sb)[g0:g1]
            w_bf16 = dequantize_ampint_to_bf16(
                slabs, qt, (g1 - g0) * 16, hidden, mult_override=self._ait_multipliers.get(qt)
            )
            return w_bf16[r0 - g0 * 16 : r1 - g0 * 16].contiguous().view(torch.int16)
        return gw.decode_bf16_words(raw, qt, vocab, hidden, row_start=r0, row_end=r1)

    def type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for _, (_, _, _, _, qt) in self._linears.items():
            label = AMPINT_TYPE_NAMES.get(qt, str(qt))
            counts[label] = counts.get(label, 0) + 1
        for gname, _ in self._float_entries:
            qt = self.reader.tensors[gname].qtype
            label = AMPINT_TYPE_NAMES.get(qt, str(qt))
            counts[label] = counts.get(label, 0) + 1
        if self._embedding_info is not None:
            label = AMPINT_TYPE_NAMES.get(self._embedding_info.qtype, str(self._embedding_info.qtype))
            counts[label] = counts.get(label, 0) + 1
        for info in self._moe_sublayer_info.values():
            if info["mode"] == "hot_cold":
                for k in ("up_hot", "down_hot", "up_cold", "down_cold", "perm"):
                    qt = self.reader.tensors[info[k]].qtype
                    label = AMPINT_TYPE_NAMES.get(qt, str(qt))
                    counts[label] = counts.get(label, 0) + 1
            else:
                for k in ("up", "down"):
                    qt = self.reader.tensors[info[k]].qtype
                    label = AMPINT_TYPE_NAMES.get(qt, str(qt))
                    counts[label] = counts.get(label, 0) + 1
        return counts

    def _build_hot_cold_stage(
        self,
        hot_name: str,
        cold_name: str,
        hot_lut_full: np.ndarray,
        cold_lut_full: np.ndarray,
        indices: list[int],
        dev: torch.device,
    ) -> AmpIntHotColdStage:
        hot_info = self.reader.tensors[hot_name]
        cold_info = self.reader.tensors[cold_name]
        if hot_info.qtype != GGML_TYPE_MXFP4:
            raise ValueError(f"{hot_name}: expected MXFP4 (39), got type {hot_info.qtype}")
        if cold_info.qtype not in AIF25_V3_SPANS:
            raise ValueError(f"{cold_name}: expected AIF25_V3 (155/156), got type {cold_info.qtype}")

        cols = int(hot_info.ne[0])
        rows = int(hot_info.ne[1])
        n_hot_full = int(hot_info.ne[2])
        n_cold_full = int(cold_info.ne[2])
        if (int(cold_info.ne[0]), int(cold_info.ne[1])) != (cols, rows):
            raise ValueError(
                f"{hot_name} ({cols}, {rows}) mismatches {cold_name} ({cold_info.ne[0]}, {cold_info.ne[1]})"
            )

        # Compact local hot/cold buckets for this shard (`indices` may be all E or a TP/EP subset)
        E_local = len(indices)
        hot_src_slots: list[int] = []
        cold_src_slots: list[int] = []
        local_hot_lut = np.full((E_local,), -1, dtype=np.int32)
        local_cold_lut = np.full((E_local,), -1, dtype=np.int32)
        for local_i, orig_e in enumerate(indices):
            hs = int(hot_lut_full[orig_e])
            if hs >= 0:
                local_hot_lut[local_i] = len(hot_src_slots)
                hot_src_slots.append(hs)
            else:
                cs = int(cold_lut_full[orig_e])
                local_cold_lut[local_i] = len(cold_src_slots)
                cold_src_slots.append(cs)

        hot_row_bytes = (cols // 32) * 17
        hot_raw = self.reader.raw_bytes(hot_name).reshape(n_hot_full, rows, hot_row_bytes)
        if hot_src_slots:
            if hot_src_slots == list(range(n_hot_full)):
                hot_np = np.ascontiguousarray(hot_raw)
            else:
                hot_np = np.ascontiguousarray(hot_raw[hot_src_slots])
            hot_w = torch.from_numpy(hot_np.copy())
        else:
            hot_w = None

        cold_exp_bytes = (rows // 16) * ampint_slab_nbytes(cold_info.qtype, cols)
        cold_raw = self.reader.raw_bytes(cold_name).reshape(n_cold_full, cold_exp_bytes)
        if cold_src_slots:
            if cold_src_slots == list(range(n_cold_full)):
                cold_np = np.ascontiguousarray(cold_raw)
            else:
                cold_np = np.ascontiguousarray(cold_raw[cold_src_slots])
            cold_stage = AmpIntAIF25ColdStage(
                torch.from_numpy(cold_np.copy()), rows, cols, qtype=cold_info.qtype
            )
        else:
            cold_stage = None

        stage = AmpIntHotColdStage(
            hot_lut=torch.from_numpy(local_hot_lut),
            cold_lut=torch.from_numpy(local_cold_lut),
            hot_w=hot_w,
            cold_stage=cold_stage,
            rows=rows,
            cols=cols,
            hot_qtype=hot_info.qtype,
        )
        if dev.type != "cpu":
            stage.to(dev)
        return stage

    def _build_monolithic_stage(
        self,
        tname: str,
        indices: list[int],
        dev: torch.device,
    ):
        info = self.reader.tensors[tname]
        cols, rows, n_exp = int(info.ne[0]), int(info.ne[1]), int(info.ne[2])
        if info.qtype in AIF25_V3_SPANS:
            exp_bytes = (rows // 16) * ampint_slab_nbytes(info.qtype, cols)
            raw = self.reader.raw_bytes(tname).reshape(n_exp, exp_bytes)
            sub = raw if indices == list(range(n_exp)) else np.ascontiguousarray(raw[indices])
            stage = AmpIntAIF25ColdStage(torch.from_numpy(np.ascontiguousarray(sub).copy()), rows, cols, qtype=info.qtype)
            if dev.type != "cpu":
                stage.to(dev)
            return stage
        if info.qtype == GGML_TYPE_MXFP4:
            from ..inkling.moe import ExpertStage

            rb = (cols // 32) * 17
            raw = self.reader.raw_bytes(tname).reshape(n_exp, rows, rb)
            sub = raw if indices == list(range(n_exp)) else np.ascontiguousarray(raw[indices])
            stage = ExpertStage(GGML_TYPE_MXFP4, torch.from_numpy(np.ascontiguousarray(sub).copy()), rows, cols, None)
            if dev.type != "cpu":
                stage = stage.to(dev)
            return stage
        raise ValueError(f"{tname}: unsupported monolithic expert type {info.qtype}")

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
        sub = int(sublayer)
        if sub not in self._moe_sublayer_info:
            raise KeyError(f"sublayer {sub} has no routed experts (available: {self._moe_sublayers})")
        spec = self._moe_sublayer_info[sub]
        total_experts = int(self.layout.n_experts)
        if expert_indices is None:
            indices = list(range(total_experts))
        else:
            indices = _normalize_expert_indices(expert_indices, total_experts)
        if not indices:
            raise ValueError("expert_indices cannot be empty")

        dev = torch.device(device)
        eff_clamp = float(CLAMP if clamp is None else clamp)

        if spec["mode"] == "hot_cold":
            perm_info = self.reader.tensors[spec["perm"]]
            if perm_info.qtype != GGML_TYPE_I16 or int(perm_info.ne[0]) != total_experts:
                raise ValueError(
                    f"{spec['perm']}: expected I16 [{total_experts}], got type={perm_info.qtype} ne={perm_info.ne}"
                )
            perm_i16 = self.reader.raw_bytes(spec["perm"]).view(np.int16)
            n_hot = int(self.reader.tensors[spec["up_hot"]].ne[2])
            n_cold = int(self.reader.tensors[spec["up_cold"]].ne[2])
            if (
                int(self.reader.tensors[spec["down_hot"]].ne[2]) != n_hot
                or int(self.reader.tensors[spec["down_cold"]].ne[2]) != n_cold
            ):
                raise ValueError(f"sublayer {sub}: up/down hot/cold expert counts disagree")
            hot_lut_full, cold_lut_full = decode_bucket_perm(perm_i16, n_hot, n_cold)
            up = self._build_hot_cold_stage(
                spec["up_hot"], spec["up_cold"], hot_lut_full, cold_lut_full, indices, dev
            )
            down = self._build_hot_cold_stage(
                spec["down_hot"], spec["down_cold"], hot_lut_full, cold_lut_full, indices, dev
            )
        else:
            up = self._build_monolithic_stage(spec["up"], indices, dev)
            down = self._build_monolithic_stage(spec["down"], indices, dev)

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


def open_ampint_view(path: str | os.PathLike, *, max_forget: float | None = None) -> M5AmpIntView:
    """Open a JakeATX/llamAmpere ATX-AI4 `nemochonk` GGUF as an `M5AmpIntView`."""
    return M5AmpIntView(path, max_forget=max_forget)


__all__ = [
    "AI4_SIGN_BITS",
    "AI65NL_BONUS11",
    "AI65NL_MAG45",
    "AIF25_V3_IH3_BIAS",
    "AIF25_V3_IH3_MUL",
    "AIF25_V3_SPANS",
    "AIT_FORMAT_VERSION",
    "AIT_MUL_2",
    "AIT_MUL_3",
    "AIT_MUL_4",
    "AMPINT_CUSTOM_TYPES",
    "AMPINT_TYPE_NAMES",
    "ARCH",
    "AmpIntAIF25ColdStage",
    "AmpIntHotColdStage",
    "FORMAT_NAME",
    "GGML_TYPE_AI65NL",
    "GGML_TYPE_AI8H",
    "GGML_TYPE_AIF25_V3",
    "GGML_TYPE_AIF25_V3_128",
    "GGML_TYPE_AIT2_U",
    "GGML_TYPE_AIT2_U2_512",
    "GGML_TYPE_AIT3_U",
    "GGML_TYPE_AIT3_U2_512",
    "GGML_TYPE_AIT4_U",
    "GGML_TYPE_AIT4_U2_512",
    "GGML_TYPE_AIT5_U",
    "GGML_TYPE_BF16",
    "GGML_TYPE_F16",
    "GGML_TYPE_F32",
    "GGML_TYPE_I16",
    "GGML_TYPE_MXFP4",
    "GGML_TYPE_Q8_0",
    "M5AmpIntDenseLinearPart",
    "M5AmpIntView",
    "MOE_BUCKET_COLD_BIT",
    "MOE_BUCKET_SLOT_MASK",
    "ai4_rot_size",
    "ai4_rotate_np",
    "ai4_unrotate_np",
    "ampint_slab_nbytes",
    "decode_bucket_perm",
    "dequantize_ai65nl_slabs",
    "dequantize_ai8h_slabs",
    "dequantize_aif25_v3_slabs",
    "dequantize_ampint_slabs",
    "dequantize_ampint_to_bf16",
    "dequantize_ait_u2_slabs",
    "dequantize_ait_u_slabs",
    "dequantize_q8_0_rows",
    "ggml_tensor_nbytes",
    "is_ampint_gguf",
    "open_ampint_view",
]
