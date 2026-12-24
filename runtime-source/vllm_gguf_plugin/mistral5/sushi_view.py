# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 / NemoChonk Sushi-STQ safetensors view (`beamivalice/sushi` format).

Reads local Mistral 5 Sushi-STQ checkpoints in place (both ``Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-1.75bpw``
and ``beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw``, plus compatible custom packs) and exposes the
unified ``M5CheckpointView`` protocol in Mistral's native consolidated release naming, with zero re-quantization:

  * **Trunk linears** (``FAST6-G1`` / ``FAST6-V2-G1-EBCH12-C2K``): ``w: int32 [N, words_for_k(K)]`` +
    ``scales: float32 [1, N]`` (or ``[N]``), pre-rotated along ``K`` by ``sm64_fwht128_v1`` (SplitMix64 sign flip
    followed by 128-pt normalized Sylvester Walsh-Hadamard transform ``H_128``). Wrapped by ``M5Fast6G1LinearPart``
    with exact 128-aligned TP column slicing (tracking global ``col_offset`` for ``sm64_sign``) and unaligned CPU
    dequant fallback.
  * **Output head & embeddings** (``FAST8`` in 1.75bpw, ``FAST6-G1`` in 2.75bpw, or dense BF16/F16/F32):
    ``FAST8`` stores ``w: int8 [N, K]`` + ``scales: float16 [K // G, N]`` (``G in {64, 128}``), pre-rotated along ``K``
    by ``sm64_fwht128_v1``, wrapped by ``M5Fast8LinearPart``. ``embedding_bf16_words`` streams chunks directly from
    safetensors and unrotates to BF16 bit patterns (``int16 [n_rows, dim]``).
  * **Exact BF16/FP32 linears** (``gate.weight``, ``indexer.wk.weight``, ``indexer.weights_proj.weight``): kept in
    their stored float dtype inside ``M5DenseLinearPart``.
  * **Routed MoE experts** (``PAIR1`` STQ trellis, ``pair1-w16-v1``, ``window=16``, ``tile_order=pair_major``):
    stored in contiguous rate/width buckets ``layers.{s}.experts.g{0..G-1}.w{1,2}.{trellis_pm,suh,svh}`` indexed by
    ``layers.{s}.experts.pair1_meta`` (``U32 [G, 4]`` = ``(count, hidden_h, n1, n2)``; router rows ``gate.weight`` and
    ``router_biases`` are already permuted on disk to match group order ``g0..g{G-1}``). Wrapped by
    ``SushiPair1ExpertStage`` plugged directly into ``mistral5.experts.Relu2Experts``, supporting arbitrary mixed rates
    ``n in {24, 26, ..., 64}``, pruned per-expert intermediate widths ``h_e <= expert_hidden_dim``, exact CPU oracle,
    native CUDA decode/prefill kernels (``native/kernels/m5_sushi_kernels.cu``), and TP/EP expert sharding.
  * **Float parameters** (norms, wide-residual logits, GDP ``{q,k,v}_conv1d.weight``, ``decay.A_log``,
    ``decay.dt_bias``, ``router_biases``): yielded directly via ``iter_float_weights()``.
  * **Vision encoder & MTP draft tensors** (``vision_encoder.*``, ``patch_merger.*``, ``vision_language_adapter.*``,
    ``pre_mm_projector_norm.*``, ``mtp_*``): skipped cleanly and recorded in ``self.skipped``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import threading
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import experts as _experts

ARCH = "mistral5_sushi"
FORMAT_NAME = "sushi-stq"
HAD_SCALE = 0.08838834764831845  # 1.0 / sqrt(128.0)

# ---------------------------------------------------------------------------
# Verbatim Sushi FAST6-G1 & PAIR1 constant tables (beamivalice/sushi, MIT)
# ---------------------------------------------------------------------------

# Verbatim F_128 Gold-trace eBCH(128, 12, 56) quadratic basis masks.
EBCH128_Q_U16: tuple[int, ...] = (
    0x96AA, 0x96AA, 0xA566, 0xA566, 0xAA96, 0x5569, 0x995A, 0x66A5,
    0x5AF0, 0x69C3, 0x5500, 0x99CC, 0x96C3, 0xA5F0, 0x9933, 0x55FF,
    0x0CC0, 0x0C3F, 0x6556, 0x65A9, 0x596A, 0x5995, 0xCF03, 0xCFFC,
    0x6060, 0x3A3A, 0xF906, 0xA35C, 0x6F6F, 0xCACA, 0x09F6, 0xAC53,
)

# Verbatim 2 KiB pre-signed N(0,1)-calibrated FAST6-G1 lookup table.
BOOK_G1C_SIGNED_I8: np.ndarray = np.array(
    [
           1,    1,    3,    4,    5,    7,    8,   10,   12,   13,   15,   17,   18,   20,   22,   24,
          25,   27,   29,   31,   33,   35,   37,   39,   41,   43,   46,   48,   51,   55,   60,   68,
          -1,   -2,   -3,   -5,   -6,   -8,   -9,  -11,  -12,  -14,  -16,  -17,  -19,  -21,  -23,  -24,
         -26,  -28,  -30,  -32,  -34,  -36,  -38,  -40,  -42,  -44,  -47,  -50,  -53,  -58,  -64,  -76,
           1,    2,    3,    5,    6,    8,    9,   11,   12,   14,   16,   17,   19,   21,   23,   24,
          26,   28,   30,   32,   34,   36,   38,   40,   42,   44,   47,   50,   53,   58,   64,   76,
          -1,   -1,   -3,   -4,   -5,   -7,   -8,  -10,  -12,  -13,  -15,  -17,  -18,  -20,  -22,  -24,
         -25,  -27,  -29,  -31,  -33,  -35,  -37,  -39,  -41,  -43,  -46,  -48,  -51,  -55,  -60,  -68,
           1,    2,    3,    5,    6,    8,   10,   12,   14,   16,   18,   20,   22,   24,   26,   28,
          30,   32,   34,   37,   39,   41,   44,   46,   49,   51,   54,   57,   61,   66,   72,   81,
          -1,   -2,   -4,   -5,   -7,   -9,  -11,  -13,  -15,  -17,  -19,  -21,  -23,  -25,  -27,  -29,
         -31,  -33,  -36,  -38,  -40,  -42,  -45,  -47,  -50,  -53,  -56,  -59,  -63,  -68,  -76,  -90,
           1,    2,    4,    5,    7,    9,   11,   13,   15,   17,   19,   21,   23,   25,   27,   29,
          31,   33,   36,   38,   40,   42,   45,   47,   50,   53,   56,   59,   63,   68,   76,   90,
          -1,   -2,   -3,   -5,   -6,   -8,  -10,  -12,  -14,  -16,  -18,  -20,  -22,  -24,  -26,  -28,
         -30,  -32,  -34,  -37,  -39,  -41,  -44,  -46,  -49,  -51,  -54,  -57,  -61,  -66,  -72,  -81,
           1,    2,    4,    6,    8,   10,   12,   14,   16,   19,   21,   23,   26,   28,   31,   33,
          36,   38,   41,   44,   46,   49,   52,   55,   58,   61,   65,   68,   73,   78,   85,   96,
          -1,   -3,   -5,   -7,   -9,  -11,  -13,  -15,  -17,  -20,  -22,  -25,  -27,  -29,  -32,  -35,
         -37,  -40,  -42,  -45,  -48,  -50,  -53,  -56,  -59,  -63,  -66,  -70,  -75,  -81,  -90, -107,
           1,    3,    5,    7,    9,   11,   13,   15,   17,   20,   22,   25,   27,   29,   32,   35,
          37,   40,   42,   45,   48,   50,   53,   56,   59,   63,   66,   70,   75,   81,   90,  107,
          -1,   -2,   -4,   -6,   -8,  -10,  -12,  -14,  -16,  -19,  -21,  -23,  -26,  -28,  -31,  -33,
         -36,  -38,  -41,  -44,  -46,  -49,  -52,  -55,  -58,  -61,  -65,  -68,  -73,  -78,  -85,  -96,
           1,    2,    4,    7,    9,   11,   14,   17,   19,   22,   25,   28,   31,   34,   37,   40,
          43,   46,   49,   52,   55,   58,   62,   65,   69,   73,   77,   81,   87,   93,  101,  115,
          -1,   -3,   -5,   -8,  -10,  -13,  -15,  -18,  -21,  -24,  -26,  -29,  -32,  -35,  -38,  -41,
         -44,  -47,  -50,  -54,  -57,  -60,  -63,  -67,  -71,  -75,  -79,  -84,  -90,  -97, -107, -127,
           1,    3,    5,    8,   10,   13,   15,   18,   21,   24,   26,   29,   32,   35,   38,   41,
          44,   47,   50,   54,   57,   60,   63,   67,   71,   75,   79,   84,   90,   97,  107,  127,
          -1,   -2,   -4,   -7,   -9,  -11,  -14,  -17,  -19,  -22,  -25,  -28,  -31,  -34,  -37,  -40,
         -43,  -46,  -49,  -52,  -55,  -58,  -62,  -65,  -69,  -73,  -77,  -81,  -87,  -93, -101, -115,
           0,    0,    1,    2,    2,    3,    4,    5,    6,    6,    7,    8,    9,   10,   11,   12,
          12,   13,   14,   15,   16,   17,   18,   19,   20,   21,   23,   24,   25,   27,   30,   34,
           0,   -1,   -1,   -2,   -3,   -4,   -4,   -5,   -6,   -7,   -8,   -8,   -9,  -10,  -11,  -12,
         -13,  -14,  -15,  -16,  -17,  -18,  -19,  -20,  -21,  -22,  -23,  -25,  -26,  -29,  -32,  -38,
           0,    1,    1,    2,    3,    4,    4,    5,    6,    7,    8,    8,    9,   10,   11,   12,
          13,   14,   15,   16,   17,   18,   19,   20,   21,   22,   23,   25,   26,   29,   32,   38,
           0,    0,   -1,   -2,   -2,   -3,   -4,   -5,   -6,   -6,   -7,   -8,   -9,  -10,  -11,  -12,
         -12,  -13,  -14,  -15,  -16,  -17,  -18,  -19,  -20,  -21,  -23,  -24,  -25,  -27,  -30,  -34,
           0,    1,    1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,   13,   14,
          15,   16,   17,   18,   19,   20,   22,   23,   24,   25,   27,   28,   30,   33,   36,   40,
           0,   -1,   -2,   -2,   -3,   -4,   -5,   -6,   -7,   -8,   -9,  -10,  -11,  -12,  -13,  -14,
         -15,  -16,  -18,  -19,  -20,  -21,  -22,  -23,  -25,  -26,  -28,  -29,  -31,  -34,  -38,  -45,
           0,    1,    2,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,   13,   14,
          15,   16,   18,   19,   20,   21,   22,   23,   25,   26,   28,   29,   31,   34,   38,   45,
           0,   -1,   -1,   -2,   -3,   -4,   -5,   -6,   -7,   -8,   -9,  -10,  -11,  -12,  -13,  -14,
         -15,  -16,  -17,  -18,  -19,  -20,  -22,  -23,  -24,  -25,  -27,  -28,  -30,  -33,  -36,  -40,
           0,    1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   13,   14,   15,   16,
          18,   19,   20,   22,   23,   24,   26,   27,   29,   30,   32,   34,   36,   39,   42,   48,
           0,   -1,   -2,   -3,   -4,   -5,   -6,   -7,   -8,  -10,  -11,  -12,  -13,  -14,  -16,  -17,
         -18,  -20,  -21,  -22,  -24,  -25,  -26,  -28,  -29,  -31,  -33,  -35,  -37,  -40,  -45,  -53,
           0,    1,    2,    3,    4,    5,    6,    7,    8,   10,   11,   12,   13,   14,   16,   17,
          18,   20,   21,   22,   24,   25,   26,   28,   29,   31,   33,   35,   37,   40,   45,   53,
           0,   -1,   -2,   -3,   -4,   -5,   -6,   -7,   -8,   -9,  -10,  -11,  -13,  -14,  -15,  -16,
         -18,  -19,  -20,  -22,  -23,  -24,  -26,  -27,  -29,  -30,  -32,  -34,  -36,  -39,  -42,  -48,
           0,    1,    2,    3,    4,    5,    7,    8,    9,   11,   12,   14,   15,   17,   18,   20,
          21,   23,   24,   26,   27,   29,   31,   32,   34,   36,   38,   40,   43,   46,   50,   57,
           0,   -1,   -2,   -4,   -5,   -6,   -7,   -9,  -10,  -12,  -13,  -14,  -16,  -17,  -19,  -20,
         -22,  -23,  -25,  -27,  -28,  -30,  -31,  -33,  -35,  -37,  -39,  -42,  -45,  -48,  -53,  -63,
           0,    1,    2,    4,    5,    6,    7,    9,   10,   12,   13,   14,   16,   17,   19,   20,
          22,   23,   25,   27,   28,   30,   31,   33,   35,   37,   39,   42,   45,   48,   53,   63,
           0,   -1,   -2,   -3,   -4,   -5,   -7,   -8,   -9,  -11,  -12,  -14,  -15,  -17,  -18,  -20,
         -21,  -23,  -24,  -26,  -27,  -29,  -31,  -32,  -34,  -36,  -38,  -40,  -43,  -46,  -50,  -57,
           0,    0,    0,    1,    1,    1,    2,    2,    3,    3,    3,    4,    4,    5,    5,    6,
           6,    6,    7,    7,    8,    8,    9,    9,   10,   10,   11,   12,   12,   13,   15,   17,
           0,    0,    0,   -1,   -1,   -2,   -2,   -2,   -3,   -3,   -4,   -4,   -4,   -5,   -5,   -6,
          -6,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -10,  -11,  -11,  -12,  -13,  -14,  -16,  -19,
           0,    0,    0,    1,    1,    2,    2,    2,    3,    3,    4,    4,    4,    5,    5,    6,
           6,    7,    7,    8,    8,    9,    9,   10,   10,   11,   11,   12,   13,   14,   16,   19,
           0,    0,    0,   -1,   -1,   -1,   -2,   -2,   -3,   -3,   -3,   -4,   -4,   -5,   -5,   -6,
          -6,   -6,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -10,  -11,  -12,  -12,  -13,  -15,  -17,
           0,    0,    0,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,    6,    6,    7,
           7,    8,    8,    9,    9,   10,   11,   11,   12,   12,   13,   14,   15,   16,   18,   20,
           0,    0,   -1,   -1,   -1,   -2,   -2,   -3,   -3,   -4,   -4,   -5,   -5,   -6,   -6,   -7,
          -7,   -8,   -9,   -9,  -10,  -10,  -11,  -11,  -12,  -13,  -14,  -14,  -15,  -17,  -19,  -22,
           0,    0,    1,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,    6,    6,    7,
           7,    8,    9,    9,   10,   10,   11,   11,   12,   13,   14,   14,   15,   17,   19,   22,
           0,    0,    0,   -1,   -1,   -2,   -2,   -3,   -3,   -4,   -4,   -5,   -5,   -6,   -6,   -7,
          -7,   -8,   -8,   -9,   -9,  -10,  -11,  -11,  -12,  -12,  -13,  -14,  -15,  -16,  -18,  -20,
           0,    0,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,    6,    7,    7,    8,
           9,    9,   10,   11,   11,   12,   13,   13,   14,   15,   16,   17,   18,   19,   21,   24,
           0,    0,   -1,   -1,   -2,   -2,   -3,   -3,   -4,   -5,   -5,   -6,   -6,   -7,   -8,   -8,
          -9,  -10,  -10,  -11,  -12,  -12,  -13,  -14,  -14,  -15,  -16,  -17,  -18,  -20,  -22,  -26,
           0,    0,    1,    1,    2,    2,    3,    3,    4,    5,    5,    6,    6,    7,    8,    8,
           9,   10,   10,   11,   12,   12,   13,   14,   14,   15,   16,   17,   18,   20,   22,   26,
           0,    0,   -1,   -1,   -2,   -2,   -3,   -3,   -4,   -4,   -5,   -5,   -6,   -7,   -7,   -8,
          -9,   -9,  -10,  -11,  -11,  -12,  -13,  -13,  -14,  -15,  -16,  -17,  -18,  -19,  -21,  -24,
           0,    0,    1,    1,    2,    2,    3,    4,    4,    5,    6,    7,    7,    8,    9,   10,
          10,   11,   12,   13,   13,   14,   15,   16,   17,   18,   19,   20,   21,   23,   25,   28,
           0,    0,   -1,   -2,   -2,   -3,   -3,   -4,   -5,   -6,   -6,   -7,   -8,   -8,   -9,  -10,
         -11,  -11,  -12,  -13,  -14,  -15,  -15,  -16,  -17,  -18,  -19,  -21,  -22,  -24,  -26,  -31,
           0,    0,    1,    2,    2,    3,    3,    4,    5,    6,    6,    7,    8,    8,    9,   10,
          11,   11,   12,   13,   14,   15,   15,   16,   17,   18,   19,   21,   22,   24,   26,   31,
           0,    0,   -1,   -1,   -2,   -2,   -3,   -4,   -4,   -5,   -6,   -7,   -7,   -8,   -9,  -10,
         -10,  -11,  -12,  -13,  -13,  -14,  -15,  -16,  -17,  -18,  -19,  -20,  -21,  -23,  -25,  -28,
           0,    0,    0,    0,    0,    0,    1,    1,    1,    1,    1,    2,    2,    2,    2,    3,
           3,    3,    3,    3,    4,    4,    4,    4,    5,    5,    5,    6,    6,    6,    7,    8,
           0,    0,    0,    0,    0,   -1,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -2,   -3,
          -3,   -3,   -3,   -4,   -4,   -4,   -4,   -5,   -5,   -5,   -5,   -6,   -6,   -7,   -8,   -9,
           0,    0,    0,    0,    0,    1,    1,    1,    1,    1,    2,    2,    2,    2,    2,    3,
           3,    3,    3,    4,    4,    4,    4,    5,    5,    5,    5,    6,    6,    7,    8,    9,
           0,    0,    0,    0,    0,    0,   -1,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -3,
          -3,   -3,   -3,   -3,   -4,   -4,   -4,   -4,   -5,   -5,   -5,   -6,   -6,   -6,   -7,   -8,
           0,    0,    0,    0,    0,    1,    1,    1,    1,    2,    2,    2,    2,    3,    3,    3,
           3,    4,    4,    4,    4,    5,    5,    5,    6,    6,    6,    7,    7,    8,    9,   10,
           0,    0,    0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -3,   -3,   -3,
          -3,   -4,   -4,   -4,   -5,   -5,   -5,   -5,   -6,   -6,   -7,   -7,   -7,   -8,   -9,  -11,
           0,    0,    0,    0,    0,    1,    1,    1,    1,    2,    2,    2,    2,    3,    3,    3,
           3,    4,    4,    4,    5,    5,    5,    5,    6,    6,    7,    7,    7,    8,    9,   11,
           0,    0,    0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -3,   -3,   -3,
          -3,   -4,   -4,   -4,   -4,   -5,   -5,   -5,   -6,   -6,   -6,   -7,   -7,   -8,   -9,  -10,
           0,    0,    0,    0,    1,    1,    1,    1,    2,    2,    2,    2,    3,    3,    3,    4,
           4,    4,    5,    5,    5,    6,    6,    6,    7,    7,    8,    8,    9,    9,   10,   12,
           0,    0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -3,   -3,   -3,   -4,   -4,
          -4,   -5,   -5,   -5,   -6,   -6,   -6,   -7,   -7,   -7,   -8,   -8,   -9,  -10,  -11,  -13,
           0,    0,    0,    0,    1,    1,    1,    1,    2,    2,    2,    3,    3,    3,    4,    4,
           4,    5,    5,    5,    6,    6,    6,    7,    7,    7,    8,    8,    9,   10,   11,   13,
           0,    0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -3,   -3,   -3,   -4,
          -4,   -4,   -5,   -5,   -5,   -6,   -6,   -6,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -12,
           0,    0,    0,    0,    1,    1,    1,    2,    2,    2,    3,    3,    3,    4,    4,    5,
           5,    5,    6,    6,    6,    7,    7,    8,    8,    9,    9,   10,   10,   11,   12,   14,
           0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -3,   -3,   -3,   -4,   -4,   -4,   -5,
          -5,   -5,   -6,   -6,   -7,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -11,  -12,  -13,  -15,
           0,    0,    0,    1,    1,    1,    1,    2,    2,    3,    3,    3,    4,    4,    4,    5,
           5,    5,    6,    6,    7,    7,    7,    8,    8,    9,    9,   10,   11,   12,   13,   15,
           0,    0,    0,    0,   -1,   -1,   -1,   -2,   -2,   -2,   -3,   -3,   -3,   -4,   -4,   -5,
          -5,   -5,   -6,   -6,   -6,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -10,  -11,  -12,  -14,
    ],
    dtype=np.int8,
)
BOOK_G1C_SIGNED_I8.setflags(write=False)

# Verbatim pair1-w16-v1 constants: (mult, rot, mask0, mask1) for even rates n = 24, 26, ..., 64.
PAIR1_TABLE: tuple[tuple[int, int, int, int], ...] = (
    (0x58F41BF3,  3, 0x8ED78C13, 0x8EEE8C03),  # n=24
    (0x58F41BF3,  3, 0x8ED78C13, 0x8EEE8C03),  # n=26
    (0x7AA2BE15,  3, 0x8ED78C13, 0x8ECE8C03),  # n=28
    (0x7B229E11,  3, 0x8ED78C13, 0x8ECE8C03),  # n=30
    (0x3B22BE15,  3, 0x8ED78C13, 0x8ECE8C03),  # n=32
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=34
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=36
    (0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=38
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=40
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=42
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=44
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=46
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=48
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=50
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=52
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=54
    (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),  # n=56
    (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),  # n=58
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=60
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=62
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=64
)
PAIR1_RATES: tuple[int, ...] = tuple(range(24, 66, 2))
PAIR1_CANONICAL_DIGEST: str = "c089b4eb"

# Precomputed PAIR1 tensorCorePerm indices for j in 0..127.
_PAIR1_J = np.arange(128, dtype=np.int32)
_PAIR1_T = _PAIR1_J >> 2
_PAIR1_Q = _PAIR1_J & 3
_PAIR1_COL_OF_J = (_PAIR1_T >> 2) + np.where(_PAIR1_Q < 2, 0, 8)
_PAIR1_ROW_BASE_OF_J = (_PAIR1_T & 3) * 2 + np.where((_PAIR1_Q & 1) == 0, 0, 8)

_EBCH128_MASK_LUT: np.ndarray | None = None
_PAIR1_WIN_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

# Skip prefixes (vision tower, multimodal projectors, inline MTP drafter).
_SKIP_PREFIXES: tuple[str, ...] = (
    "vision_encoder.",
    "patch_merger.",
    "vision_language_adapter.",
    "pre_mm_projector_norm.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
    "mtp_layers.",
    "mtp_linear.",
    "mtp_norm.",
    "mtp_norm_e.",
    "mtp_norm_h.",
)
_CONV1D_SUFFIXES: tuple[str, ...] = (
    ".q_conv1d.weight",
    ".k_conv1d.weight",
    ".v_conv1d.weight",
)
_PARAMS_DROP_KEYS: tuple[str, ...] = (
    "quantization",
    "converted",
    "vision_encoder",
    "sushi_mistral5_pack",
    "multimodal",
)
_FLOAT_DTYPE_NAMES = frozenset({"BF16", "F16", "F32"})
_PAIR1_META_RE = re.compile(r"^layers\.(\d+)\.experts\.pair1_meta$")
_PAIR1_GROUP_RE = re.compile(
    r"^layers\.(\d+)\.experts\.g(\d+)\.(w[12])\.(trellis_pm|suh|svh)$"
)
_EXPERT_PREFIX_RE = re.compile(r"^layers\.(\d+)\.experts\.")


# ---------------------------------------------------------------------------
# Reference Math & Exact CPU Decoders
# ---------------------------------------------------------------------------


def words_for_k(k: int) -> int:
    """Number of ``int32`` words per row for ``FAST6-G1`` (``K % 128 == 0``, 8-byte aligned)."""
    k = int(k)
    if k <= 0 or (k & 127) != 0:
        raise ValueError(f"FAST6-G1 requires K > 0 and K % 128 == 0, got {k}")
    g = k // 128
    return 24 * g + ((g + 3) // 4) * 2


def k_from_words(k_words: int) -> int | None:
    """Exact bijective inverse of ``words_for_k``: recovers ``K``, or ``None`` if invalid."""
    kw = int(k_words)
    if kw < 26:
        return None
    d = kw - 26
    q, rem = divmod(d, 98)
    if rem % 24 != 0:
        return None
    r = rem // 24 + 1
    if r > 4:
        return None
    return (4 * q + r) * 128


def sm64_sign_scalar(k: int) -> float:
    """Exact SplitMix64 sign for global column index ``k`` (``+1.0`` or ``-1.0``)."""
    mask = 0xFFFFFFFFFFFFFFFF
    z = (int(k) + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    z ^= z >> 31
    return -1.0 if (z & 1) else 1.0


def sm64_signs_np(cols: int, col_offset: int = 0) -> np.ndarray:
    """Vectorized ``sm64_sign`` array ``float32 [cols]`` for global columns ``[col_offset, col_offset + cols)``."""
    with np.errstate(over="ignore"):
        z = np.arange(int(col_offset), int(col_offset) + int(cols), dtype=np.uint64)
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return np.where((z & np.uint64(1)) != 0, -1.0, 1.0).astype(np.float32)


def fwht128_np(x: np.ndarray) -> np.ndarray:
    """Normalized 128-point Sylvester Walsh-Hadamard transform ``H_128`` along the last axis."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] == 0 or (arr.shape[-1] & 127) != 0:
        raise ValueError(f"fwht128 requires last dim > 0 and divisible by 128, got {arr.shape}")
    orig_shape = arr.shape
    y = arr.reshape(-1, arr.shape[-1] // 128, 128).copy()
    h = 1
    while h < 128:
        v = y.reshape(-1, 128 // (2 * h), 2, h)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        a_new = a + b
        b_new = a - b
        v[:, :, 0, :] = a_new
        v[:, :, 1, :] = b_new
        h <<= 1
    y *= np.float32(HAD_SCALE)
    return y.reshape(orig_shape)


def fwht128_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized 128-point Sylvester Walsh-Hadamard transform ``H_128`` along the last axis (PyTorch)."""
    if x.shape[-1] == 0 or (x.shape[-1] & 127) != 0:
        raise ValueError(f"fwht128 requires last dim > 0 and divisible by 128, got {tuple(x.shape)}")
    orig_shape = x.shape
    y = x.reshape(-1, x.shape[-1] // 128, 128)
    h = 1
    while h < 128:
        v = y.reshape(-1, 128 // (2 * h), 2, h)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
        h <<= 1
    return (y * HAD_SCALE).reshape(orig_shape)


def sm64_fwht128_torch(x: torch.Tensor, col_offset: int = 0) -> torch.Tensor:
    """Apply ``sm64_fwht128_v1`` activation rotation: ``H_128(x * sm64_sign(col_offset + col))``."""
    signs = torch.from_numpy(sm64_signs_np(int(x.shape[-1]), col_offset)).to(
        device=x.device, dtype=x.dtype
    )
    return fwht128_torch(x * signs)


def ebch128_sub16_mask(code12: int, sub16: int) -> int:
    """Exact 16-bit slice of F_128 Gold-trace eBCH(128, 12, 56) for ``code12`` in ``0..4095``, ``sub16`` in ``0..7``."""
    f7 = code12 & 127
    inv = (code12 >> 7) & 1
    inv_eff = inv ^ (int((f7 >> 4) & sub16).bit_count() & 1)
    m = 0xFFFF if inv_eff else 0
    if f7 & 1:
        m ^= 0xAAAA
    if f7 & 2:
        m ^= 0xCCCC
    if f7 & 4:
        m ^= 0xF0F0
    if f7 & 8:
        m ^= 0xFF00
    c = code12 >> 8
    if c & 1:
        m ^= EBCH128_Q_U16[sub16]
    if c & 2:
        m ^= EBCH128_Q_U16[8 + sub16]
    if c & 4:
        m ^= EBCH128_Q_U16[16 + sub16]
    if c & 8:
        m ^= EBCH128_Q_U16[24 + sub16]
    return m & 0xFFFF


def _get_ebch128_mask_lut() -> np.ndarray:
    """Precomputed ``uint16 [4096, 8]`` table of ``ebch128_sub16_mask(code12, sub16)``."""
    global _EBCH128_MASK_LUT
    if _EBCH128_MASK_LUT is None:
        lut = np.empty((4096, 8), dtype=np.uint16)
        for code12 in range(4096):
            for sub16 in range(8):
                lut[code12, sub16] = ebch128_sub16_mask(code12, sub16)
        lut.setflags(write=False)
        _EBCH128_MASK_LUT = lut
    return _EBCH128_MASK_LUT


def fast6_g1_decode_q_cpu(
    w_i32: torch.Tensor | np.ndarray,
    cols: int | None = None,
) -> np.ndarray:
    """Decode packed ``FAST6-G1`` ``int32 [N, K_words]`` -> rotated ``int8 [N, K]`` (bit-exact with Sushi)."""
    if isinstance(w_i32, torch.Tensor):
        w_u32 = np.ascontiguousarray(w_i32.detach().cpu().numpy()).view(np.uint32)
    else:
        w_u32 = np.ascontiguousarray(w_i32).view(np.uint32)
    if w_u32.ndim != 2:
        raise ValueError(f"FAST6-G1 weight must be 2D, got {w_u32.shape}")
    n_rows, k_words = int(w_u32.shape[0]), int(w_u32.shape[1])
    k_inferred = k_from_words(k_words)
    if k_inferred is None:
        raise ValueError(f"Invalid FAST6-G1 k_words={k_words}")
    k = k_inferred if cols is None else int(cols)
    if k != k_inferred:
        raise ValueError(f"FAST6-G1 cols={k} disagrees with k_words={k_words} (expected K={k_inferred})")
    if n_rows == 0:
        return np.empty((0, k), dtype=np.int8)

    g_cnt = k // 128
    blocks = w_u32[:, : 24 * g_cnt].reshape(n_rows, g_cnt, 24)
    meta_u16 = np.ascontiguousarray(w_u32[:, 24 * g_cnt :]).view(np.uint16)[:, :g_cnt]

    lut_base = ((meta_u16.astype(np.int32) & 15) << 7)[:, :, None, None]  # [N, G, 1, 1]
    code12 = (meta_u16 >> np.uint16(4)).astype(np.int32)                  # [N, G]
    masks = _get_ebch128_mask_lut()[code12].astype(np.int32)              # [N, G, 8]

    # High 4-bit nibbles q4: blocks[:, :, 0:16] -> [N, G, 8, 2] -> 16 nibbles per sub16
    h_words = blocks[:, :, :16].reshape(n_rows, g_cnt, 8, 2)
    nib_shifts = np.arange(0, 32, 4, dtype=np.uint32)
    q4 = ((h_words[..., None] >> nib_shifts) & np.uint32(15)).reshape(n_rows, g_cnt, 8, 16).astype(np.int32)

    # Low 2-bit pairs l2: blocks[:, :, 16:24] -> [N, G, 8] -> 16 pairs per sub16
    l_words = blocks[:, :, 16:24]
    l2_shifts = np.arange(0, 32, 2, dtype=np.uint32)
    l2 = ((l_words[..., None] >> l2_shifts) & np.uint32(3)).astype(np.int32)

    # Parity bits p: 16 bits of eBCH mask per sub16
    bit_shifts = np.arange(16, dtype=np.int32)
    p = (masks[..., None] >> bit_shifts) & 1

    idx = lut_base | (p << 6) | (l2 << 4) | q4
    return BOOK_G1C_SIGNED_I8[idx].reshape(n_rows, k)


def fast6_g1_dequant_cpu(
    w_i32: torch.Tensor | np.ndarray,
    scales_f32: torch.Tensor | np.ndarray,
    cols: int | None = None,
    col_offset: int = 0,
) -> torch.Tensor:
    """Exact CPU ``FAST6-G1`` dequantization -> unrotated ``float32 [N, K]``: ``H_128(q_i8 * sc) * sm64_sign``."""
    q_i8 = fast6_g1_decode_q_cpu(w_i32, cols)
    n_rows, k = q_i8.shape
    sc = (
        scales_f32.detach().cpu().float().numpy()
        if isinstance(scales_f32, torch.Tensor)
        else np.asarray(scales_f32, dtype=np.float32)
    ).reshape(-1)
    if sc.size != n_rows:
        raise ValueError(f"FAST6-G1 scales size {sc.size} != rows {n_rows}")
    if n_rows == 0:
        return torch.empty((0, k), dtype=torch.float32)
    w_rot = q_i8.astype(np.float32) * sc[:, None]
    w_unrot = fwht128_np(w_rot) * sm64_signs_np(k, col_offset)[None, :]
    return torch.from_numpy(np.ascontiguousarray(w_unrot, dtype=np.float32))


def fast6_g1_slice_cols_words(
    w_i32: torch.Tensor,
    cols: int,
    c0: int,
    c1: int,
) -> torch.Tensor:
    """Exact 128-aligned column slice of packed ``FAST6-G1`` ``int32`` blocks + ``uint16`` metadata tail."""
    c0, c1, cols = int(c0), int(c1), int(cols)
    new_cols = c1 - c0
    if not (0 <= c0 < c1 <= cols) or (c0 & 127) != 0 or (new_cols & 127) != 0:
        raise ValueError(f"fast6_g1_slice_cols_words requires 128-aligned [{c0}, {c1}) within cols={cols}")
    g_total = cols // 128
    g0, g1 = c0 // 128, c1 // 128
    g_new = g1 - g0
    dev = w_i32.device
    w_u32 = np.ascontiguousarray(w_i32.detach().cpu().numpy()).view(np.uint32)
    n_rows = int(w_u32.shape[0])

    blk_part = w_u32[:, g0 * 24 : g1 * 24]  # [N, 24 * g_new]
    meta_u16 = np.ascontiguousarray(w_u32[:, g_total * 24 :]).view(np.uint16)[:, g0:g1]
    meta_u32_len = ((g_new + 3) // 4) * 2
    meta_padded_u16 = np.zeros((n_rows, meta_u32_len * 2), dtype=np.uint16)
    meta_padded_u16[:, :g_new] = meta_u16
    meta_part = meta_padded_u16.view(np.uint32)

    out_u32 = np.ascontiguousarray(np.concatenate([blk_part, meta_part], axis=1))
    out_t = torch.from_numpy(out_u32.view(np.int32).copy())
    return out_t.to(dev) if dev.type != "cpu" else out_t


def fast8_dequant_cpu(
    w_i8: torch.Tensor | np.ndarray,
    scales_f16: torch.Tensor | np.ndarray,
    col_offset: int = 0,
) -> torch.Tensor:
    """Exact CPU ``FAST8`` dequantization -> unrotated ``float32 [N, K]``: ``H_128(q_i8 * sc) * sm64_sign``."""
    w_np = (
        w_i8.detach().cpu().numpy()
        if isinstance(w_i8, torch.Tensor)
        else np.asarray(w_i8)
    ).astype(np.int8, copy=False)
    sc_np = (
        scales_f16.detach().cpu().float().numpy()
        if isinstance(scales_f16, torch.Tensor)
        else np.asarray(scales_f16, dtype=np.float32)
    )
    if w_np.ndim != 2 or sc_np.ndim != 2:
        raise ValueError(f"FAST8 requires 2D weight & scales, got {w_np.shape}, {sc_np.shape}")
    n_rows, k = int(w_np.shape[0]), int(w_np.shape[1])
    if (k & 127) != 0 or int(sc_np.shape[1]) != n_rows or int(sc_np.shape[0]) <= 0:
        raise ValueError(f"FAST8 shape mismatch: weight={w_np.shape}, scales={sc_np.shape}")
    n_groups = int(sc_np.shape[0])
    if k % n_groups != 0 or (k // n_groups) not in (64, 128):
        raise ValueError(f"FAST8 requires group_size in (64, 128), got K={k}, n_groups={n_groups}")
    if n_rows == 0:
        return torch.empty((0, k), dtype=torch.float32)
    group_size = k // n_groups
    sc_nk = np.repeat(sc_np.T, group_size, axis=1)  # [N, K]
    w_rot = w_np.astype(np.float32) * sc_nk
    w_unrot = fwht128_np(w_rot) * sm64_signs_np(k, col_offset)[None, :]
    return torch.from_numpy(np.ascontiguousarray(w_unrot, dtype=np.float32))


def pair1_table_digest() -> str:
    """First 8 hex digits of SHA-256 over canonical ``pair1-w16-v1`` rows (exact match: ``'c089b4eb'``)."""
    h = hashlib.sha256()
    for n, (mult, rot, mask0, mask1) in zip(PAIR1_RATES, PAIR1_TABLE):
        h.update(f"{n},{mult:08x},{rot:08x},{mask0:08x},{mask1:08x}\n".encode("ascii"))
    return h.hexdigest()[:8]


def pair1_rate_params(rate_n: int) -> tuple[int, int, int, int]:
    """Return ``(mult, rot, mask0, mask1)`` for even PAIR1 rate ``n`` in ``24..64``."""
    n = int(rate_n)
    if n < 24 or n > 64 or (n & 1) != 0:
        raise ValueError(f"Unsupported PAIR1 rate n={n} (expected even integer in 24..64)")
    return PAIR1_TABLE[(n - 24) // 2]


def _pair1_window_indices(rate_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cached = _PAIR1_WIN_CACHE.get(rate_n)
    if cached is not None:
        return cached
    w_cnt = rate_n // 2
    j = np.arange(128, dtype=np.int64)
    end = ((j + 1) * rate_n) >> 3
    last = (end - 1) >> 5
    prev = np.where(last == 0, w_cnt - 1, last - 1)
    shift = ((-end) & 31).astype(np.uint64)
    res = (last.astype(np.int64), prev.astype(np.int64), shift)
    _PAIR1_WIN_CACHE[rate_n] = res
    return res


def pair1_decode_pair_scalar(cw16: int, rate_n: int) -> tuple[float, float]:
    """Exact scalar PAIR1 16-bit codeword decode -> ``(w0, w1)`` matching Sushi ``halfSumScaled8``."""
    mult, rot, mask0, mask1 = pair1_rate_params(rate_n)
    prod = (int(cw16) * mult) & 0xFFFFFFFF
    q = ((prod << rot) | (prod >> (32 - rot))) & 0xFFFFFFFF

    def _half_sum_scaled(u32_val: int) -> float:
        lo_u16 = np.uint16(u32_val & 0xFFFF).view(np.float16)
        hi_u16 = np.uint16((u32_val >> 16) & 0xFFFF).view(np.float16)
        s_f16 = np.float16(np.float32(lo_u16) + np.float32(hi_u16))
        return float(np.float16(np.float32(s_f16) * np.float32(4096.0)))

    return _half_sum_scaled(prod & mask0), _half_sum_scaled(q & mask1)


def pair1_decode_inner_cpu(
    trellis_pm: torch.Tensor | np.ndarray,
    in_dim: int,
    out_dim: int,
    rate_n: int,
) -> np.ndarray:
    """Decode one expert's ``trellis_pm`` ``uint16 [OT//2, IT, 2, n]`` (or flat u16/u32) -> inner ``float32 [out_dim, in_dim]``."""
    in_dim, out_dim, rate_n = int(in_dim), int(out_dim), int(rate_n)
    if in_dim <= 0 or out_dim <= 0 or (in_dim & 15) != 0 or (out_dim & 31) != 0:
        raise ValueError(f"PAIR1 requires in_dim%16==0, out_dim%32==0; got in_dim={in_dim}, out_dim={out_dim}")
    mult, rot, mask0, mask1 = pair1_rate_params(rate_n)
    ot = out_dim // 16
    it = in_dim // 16
    w_cnt = rate_n // 2
    expected_u32 = (ot // 2) * it * 2 * w_cnt

    if isinstance(trellis_pm, torch.Tensor):
        raw = np.ascontiguousarray(trellis_pm.detach().cpu().numpy()).view(np.uint32).reshape(-1)
    else:
        raw = np.ascontiguousarray(trellis_pm).view(np.uint32).reshape(-1)
    if raw.size != expected_u32:
        raise ValueError(f"PAIR1 trellis_pm has {raw.size} u32 words, expected {expected_u32} for ({out_dim}, {in_dim}, n={rate_n})")

    tiles_u32 = raw.reshape(-1, w_cnt)  # [num_tiles, W]
    num_tiles = int(tiles_u32.shape[0])
    last_idx, prev_idx, shift = _pair1_window_indices(rate_n)

    lo = tiles_u32[:, last_idx].astype(np.uint64)
    hi = tiles_u32[:, prev_idx].astype(np.uint64)
    cw16 = ((((hi << np.uint64(32)) | lo) >> shift[None, :]) & np.uint64(0xFFFF)).astype(np.uint32)

    with np.errstate(over="ignore"):
        prod = cw16 * np.uint32(mult)
    rot_u = np.uint32(rot)
    q = (prod << rot_u) | (prod >> np.uint32(32 - rot))

    # Bit-exact with Sushi `halfSumScaled8` (fp16 add, then exact * 4096.0).
    p0 = prod & np.uint32(mask0)
    p1 = q & np.uint32(mask1)
    h0_lo = (p0 & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    h0_hi = (p0 >> np.uint32(16)).astype(np.uint16).view(np.float16)
    h1_lo = (p1 & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    h1_hi = (p1 >> np.uint32(16)).astype(np.uint16).view(np.float16)
    s0 = (h0_lo.astype(np.float32) + h0_hi.astype(np.float32)).astype(np.float16)
    s1 = (h1_lo.astype(np.float32) + h1_hi.astype(np.float32)).astype(np.float16)
    w0 = (s0.astype(np.float32) * np.float32(4096.0)).astype(np.float16).astype(np.float32)
    w1 = (s1.astype(np.float32) * np.float32(4096.0)).astype(np.float16).astype(np.float32)

    tiles_q = np.empty((num_tiles, 16, 16), dtype=np.float32)
    tiles_q[:, _PAIR1_COL_OF_J, _PAIR1_ROW_BASE_OF_J] = w0
    tiles_q[:, _PAIR1_COL_OF_J, _PAIR1_ROW_BASE_OF_J + 1] = w1

    # [OT//2, IT, 2, 16 (out), 16 (in)] -> [OT//2, 2, 16, IT, 16] -> [out_dim, in_dim]
    return np.ascontiguousarray(
        tiles_q.reshape(ot // 2, it, 2, 16, 16).transpose(0, 2, 3, 1, 4).reshape(out_dim, in_dim)
    )


def pair1_dequant_cpu(
    trellis_pm: torch.Tensor | np.ndarray,
    suh: torch.Tensor | np.ndarray,
    svh: torch.Tensor | np.ndarray,
    in_dim: int,
    out_dim: int,
    rate_n: int,
) -> torch.Tensor:
    """Exact dense equivalent of one PAIR1 expert matrix ``W = diag(svh) @ H_128 @ Q @ H_128 @ diag(suh)`` -> ``float32 [out_dim, in_dim]``."""
    q_mat = pair1_decode_inner_cpu(trellis_pm, in_dim, out_dim, rate_n)
    su = (
        suh.detach().cpu().float().numpy()
        if isinstance(suh, torch.Tensor)
        else np.asarray(suh, dtype=np.float32)
    ).reshape(-1)
    sv = (
        svh.detach().cpu().float().numpy()
        if isinstance(svh, torch.Tensor)
        else np.asarray(svh, dtype=np.float32)
    ).reshape(-1)
    if su.size != in_dim or sv.size != out_dim:
        raise ValueError(f"PAIR1 sign dims ({su.size}, {sv.size}) != (in_dim={in_dim}, out_dim={out_dim})")
    # Right-multiply by H_128 * diag(suh), then left-multiply by diag(svh) * H_128.
    w = fwht128_np(q_mat) * su[None, :]
    w = fwht128_np(w.T).T * sv[:, None]
    return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))


# ---------------------------------------------------------------------------
# Lazy CUDA shared-library builder & C ABI bindings (m5_sushi_kernels.cu)
# ---------------------------------------------------------------------------

_CUDA_LIB: ctypes.CDLL | None = None
_CUDA_LIB_ERR: Exception | None = None
_CUDA_LIB_LOCK = threading.Lock()
_KERNEL_SRC = Path(__file__).resolve().parents[1] / "native" / "kernels" / "m5_sushi_kernels.cu"
_CUDA_CONTRACT = "kaillm-m5-sushi-cuda-v1"
_CUDA_STEM = "kaillm_m5_sushi_cuda"


def _bind_sushi_lib(path: str) -> ctypes.CDLL:
    from ..native.platform_compat import load_shared_library

    lib = load_shared_library(path)
    vp = ctypes.c_void_p
    ci = ctypes.c_int

    sigs: dict[str, list[Any]] = {
        "sushi_sm64_fwht128_bf16": [vp, vp, ci, ci, ci, vp],
        "sushi_sm64_fwht128_f32": [vp, vp, ci, ci, ci, vp],
        "sushi_fast6_g1_dequant_bf16": [vp, vp, vp, ci, ci, ci, ci, vp],
        "sushi_fast6_g1_dequant_rot_bf16": [vp, vp, ci, ci, ci, vp],
        "sushi_fast6_g1_gemv_bf16": [vp, vp, vp, vp, ci, ci, ci, ci, ci, vp],
        "sushi_fast6_g1_gemv_f32": [vp, vp, vp, vp, ci, ci, ci, ci, vp],
        "sushi_fast8_dequant_bf16": [vp, vp, vp, ci, ci, ci, ci, vp],
        "sushi_fast8_dequant_rot_bf16": [vp, vp, vp, ci, ci, ci, vp],
        "sushi_fast8_gemv_bf16": [vp, vp, vp, vp, ci, ci, ci, ci, ci, vp],
        "sushi_fast8_gemv_f32": [vp, vp, vp, vp, ci, ci, ci, ci, vp],
        "sushi_pair1_moe_had_in_bf16": [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp],
        "sushi_pair1_moe_had_in_f32": [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp],
        "sushi_pair1_moe_had_out_f32": [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp],
        "sushi_pair1_moe_gemv_core": [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp],
        "sushi_pair1_moe_gemv_bf16": [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp,
        ],
        "sushi_pair1_moe_gemv_f32": [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp,
        ],
        "sushi_pair1_moe_dequant_bf16": [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp],
        "sushi_pair1_moe_dequant_f16": [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp],
    }
    for name, argtypes in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ci
    return lib


def _load_sushi_cuda(device: torch.device | None = None, architecture: str | None = None) -> ctypes.CDLL:
    global _CUDA_LIB, _CUDA_LIB_ERR
    if _CUDA_LIB is not None:
        return _CUDA_LIB
    with _CUDA_LIB_LOCK:
        if _CUDA_LIB is not None:
            return _CUDA_LIB
        if _CUDA_LIB_ERR is not None:
            raise RuntimeError(f"Sushi CUDA library failed to build earlier: {_CUDA_LIB_ERR}") from _CUDA_LIB_ERR
        try:
            from ..quantization.yaqa_cuda import build_cuda_library

            arch = architecture
            if arch is None:
                cap = torch.cuda.get_device_capability(device)
                arch = f"{cap[0]}.{cap[1]}"
            ident = build_cuda_library(_KERNEL_SRC, _CUDA_CONTRACT, _CUDA_STEM, architecture=arch)
            _CUDA_LIB = _bind_sushi_lib(ident["library"])
            return _CUDA_LIB
        except Exception as exc:
            _CUDA_LIB_ERR = exc
            raise


def prebuild_sushi_library(architecture: str | None = None) -> dict | None:
    """Ahead-of-time compile ``m5_sushi_kernels.cu`` into kaiLLM's relocation-safe cache."""
    from ..quantization.yaqa_cuda import build_cuda_library

    arch = architecture
    if arch is None and torch.cuda.is_available():
        cap = torch.cuda.get_device_capability()
        arch = f"{cap[0]}.{cap[1]}"
    if not arch:
        return None
    return build_cuda_library(_KERNEL_SRC, _CUDA_CONTRACT, _CUDA_STEM, architecture=arch)


def _cuda_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


@contextlib.contextmanager
def _fp32_highest():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


# ---------------------------------------------------------------------------
# Linear Parts (FAST6-G1, FAST8, and dense float fallback)
# ---------------------------------------------------------------------------


class M5DenseLinearPart(nn.Module):
    """Unquantized float Mistral 5 linear sub-projection (``BF16`` / ``F16`` / ``F32``)."""

    def __init__(self, weight: torch.Tensor, *, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        if weight.ndim != 2:
            raise ValueError(f"M5DenseLinearPart expects 2D weight, got {tuple(weight.shape)}")
        w = weight.contiguous()
        self.register_buffer("weight", w)
        if bias is not None:
            b = bias.reshape(-1).contiguous()
            if int(b.shape[0]) != int(w.shape[0]):
                raise ValueError(f"M5DenseLinearPart bias len {b.shape[0]} != rows {w.shape[0]}")
            self.register_buffer("bias", b)
        else:
            self.bias = None
        self.rows = int(w.shape[0])
        self.cols = int(w.shape[1])
        self.dtype_label = {
            torch.float32: "F32",
            torch.float16: "F16",
            torch.bfloat16: "BF16",
        }.get(w.dtype, str(w.dtype))

    @property
    def nbytes(self) -> int:
        total = self.weight.numel() * self.weight.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    def dequantize_cpu(self) -> torch.Tensor:
        return self.weight.detach().cpu().float().contiguous()

    def slice_rows(self, r0: int, r1: int) -> "M5DenseLinearPart":
        r0, r1 = int(r0), int(r1)
        if not (0 <= r0 < r1 <= self.rows):
            raise ValueError(f"row slice [{r0}, {r1}) out of bounds for rows={self.rows}")
        if r0 == 0 and r1 == self.rows:
            return self
        b = None if self.bias is None else self.bias[r0:r1].contiguous()
        return M5DenseLinearPart(self.weight[r0:r1].contiguous(), bias=b)

    def slice_cols(self, c0: int, c1: int, *, fp32_fallback: bool = False) -> "M5DenseLinearPart":
        del fp32_fallback
        c0, c1 = int(c0), int(c1)
        if not (0 <= c0 < c1 <= self.cols):
            raise ValueError(f"col slice [{c0}, {c1}) out of bounds for cols={self.cols}")
        if c0 == 0 and c1 == self.cols:
            return self
        b = self.bias.contiguous() if (self.bias is not None and c0 == 0) else None
        return M5DenseLinearPart(self.weight[:, c0:c1].contiguous(), bias=b)

    def forward(self, x: torch.Tensor, fp32: bool = False) -> torch.Tensor:
        if int(x.shape[-1]) != self.cols:
            raise ValueError(f"M5DenseLinearPart: x has {x.shape[-1]} features, expected {self.cols}")
        out_dtype = torch.float32 if fp32 else x.dtype
        if x.numel() == 0:
            return torch.empty((*x.shape[:-1], self.rows), dtype=out_dtype, device=x.device)
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.cols)
        dev = x2.device
        w = self.weight if self.weight.device == dev else self.weight.to(dev)
        b = self.bias if (self.bias is None or self.bias.device == dev) else self.bias.to(dev)

        if fp32:
            if x2.is_cuda and x2.dtype == torch.bfloat16 and w.dtype == torch.bfloat16:
                y = torch.mm(x2, w.T, out_dtype=torch.float32)
            else:
                xf = x2.float()
                with _fp32_highest():
                    if self.rows >= 32768:
                        y = torch.empty((xf.shape[0], self.rows), dtype=torch.float32, device=dev)
                        for r0 in range(0, self.rows, 8192):
                            r1 = min(self.rows, r0 + 8192)
                            y[:, r0:r1] = xf @ w[r0:r1].float().T
                    else:
                        y = xf @ w.float().T
            if b is not None:
                y = y + b.float()
            return y.reshape(*lead, self.rows)

        with _fp32_highest():
            y = F.linear(x2.to(w.dtype), w, b.to(w.dtype) if b is not None else None)
        return y.to(out_dtype).reshape(*lead, self.rows)


class M5Fast6G1LinearPart(nn.Module):
    """Mistral 5 ``FAST6-G1`` (``FAST6-V2-G1-EBCH12-C2K``) linear sub-projection.

    Stores packed ``weight: int32 [rows, words_for_k(cols)]`` and ``scales: float32 [rows]``
    with optional ``col_offset`` (multiple of 128) for exact TP column slicing under ``sm64_fwht128_v1``.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
        *,
        cols: int | None = None,
        col_offset: int = 0,
    ) -> None:
        super().__init__()
        if weight.ndim != 2 or weight.dtype not in (torch.int32, torch.uint32):
            raise ValueError(
                f"M5Fast6G1LinearPart requires 2D int32/uint32 weight, got {tuple(weight.shape)} {weight.dtype}"
            )
        w = weight.contiguous()
        if w.dtype == torch.uint32:
            w = w.view(torch.int32)
        rows, k_words = int(w.shape[0]), int(w.shape[1])
        k_inferred = k_from_words(k_words)
        if k_inferred is None:
            raise ValueError(f"M5Fast6G1LinearPart: invalid k_words={k_words}")
        k = k_inferred if cols is None else int(cols)
        if k != k_inferred:
            raise ValueError(f"M5Fast6G1LinearPart: cols={k} != inferred {k_inferred} from k_words={k_words}")
        sc = scales.reshape(-1).to(torch.float32).contiguous()
        if int(sc.shape[0]) != rows:
            raise ValueError(f"M5Fast6G1LinearPart: scales len {sc.shape[0]} != rows {rows}")
        col_offset = int(col_offset)
        if col_offset < 0 or (col_offset & 127) != 0:
            raise ValueError(f"M5Fast6G1LinearPart: col_offset={col_offset} must be non-negative multiple of 128")

        self.register_buffer("weight", w)
        self.register_buffer("scales", sc)
        self.rows = rows
        self.cols = k
        self.k_words = k_words
        self.col_offset = col_offset
        self.dtype_label = "FAST6_G1"

    @property
    def nbytes(self) -> int:
        return int(self.weight.numel() * 4 + self.scales.numel() * 4)

    def dequantize_cpu(self) -> torch.Tensor:
        return fast6_g1_dequant_cpu(self.weight, self.scales, self.cols, self.col_offset)

    def slice_rows(self, r0: int, r1: int) -> "M5Fast6G1LinearPart":
        r0, r1 = int(r0), int(r1)
        if not (0 <= r0 < r1 <= self.rows):
            raise ValueError(f"row slice [{r0}, {r1}) out of bounds for rows={self.rows}")
        if r0 == 0 and r1 == self.rows:
            return self
        return M5Fast6G1LinearPart(
            self.weight[r0:r1].contiguous(),
            self.scales[r0:r1].contiguous(),
            cols=self.cols,
            col_offset=self.col_offset,
        )

    def slice_cols(
        self,
        c0: int,
        c1: int,
        *,
        fp32_fallback: bool = False,
    ) -> "M5Fast6G1LinearPart | M5DenseLinearPart":
        c0, c1 = int(c0), int(c1)
        if not (0 <= c0 < c1 <= self.cols):
            raise ValueError(f"col slice [{c0}, {c1}) out of bounds for cols={self.cols}")
        if c0 == 0 and c1 == self.cols:
            return self
        new_cols = c1 - c0
        if (c0 & 127) == 0 and (new_cols & 127) == 0:
            w_sl = fast6_g1_slice_cols_words(self.weight, self.cols, c0, c1)
            return M5Fast6G1LinearPart(
                w_sl,
                self.scales.contiguous(),
                cols=new_cols,
                col_offset=self.col_offset + c0,
            )
        sub = self.dequantize_cpu()[:, c0:c1].contiguous()
        out_w = sub if fp32_fallback else sub.to(torch.bfloat16)
        if self.weight.device.type != "cpu":
            out_w = out_w.to(self.weight.device)
        return M5DenseLinearPart(out_w)

    def forward(self, x: torch.Tensor, fp32: bool = False) -> torch.Tensor:
        if int(x.shape[-1]) != self.cols:
            raise ValueError(f"M5Fast6G1LinearPart: x has {x.shape[-1]} features, expected {self.cols}")
        out_dtype = torch.float32 if fp32 else x.dtype
        if x.numel() == 0:
            return torch.empty((*x.shape[:-1], self.rows), dtype=out_dtype, device=x.device)

        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.cols).contiguous()
        m_rows = int(x2.shape[0])

        if not x2.is_cuda or not self.weight.is_cuda:
            # Exact orthogonal identity: x @ (H_128(q_rot) * sm64_sign * sc).T == (H_128(x * sm64_sign) @ q_rot.T) * sc
            x_rot = sm64_fwht128_torch(x2.detach().cpu().float(), self.col_offset)
            q_f32 = torch.from_numpy(fast6_g1_decode_q_cpu(self.weight, self.cols).astype(np.float32))
            sc = self.scales.detach().cpu().float()
            y = (x_rot @ q_f32.T) * sc[None, :]
            return y.to(device=x.device, dtype=out_dtype).reshape(*lead, self.rows)

        dev = x2.device
        lib = _load_sushi_cuda(dev)
        stream = _cuda_stream_ptr(dev)
        use_f32_act = bool(fp32 or x2.dtype == torch.float32)
        if use_f32_act:
            x_in = x2.float().contiguous()
            x_rot = torch.empty_like(x_in)
            err = lib.sushi_sm64_fwht128_f32(x_in.data_ptr(), x_rot.data_ptr(), m_rows, self.cols, self.col_offset, stream)
            if err != 0:
                raise RuntimeError(f"sushi_sm64_fwht128_f32 failed with CUDA error {err}")
        else:
            x_in = x2.to(torch.bfloat16).contiguous()
            x_rot = torch.empty_like(x_in)
            err = lib.sushi_sm64_fwht128_bf16(x_in.data_ptr(), x_rot.data_ptr(), m_rows, self.cols, self.col_offset, stream)
            if err != 0:
                raise RuntimeError(f"sushi_sm64_fwht128_bf16 failed with CUDA error {err}")

        gemv_max_m = int(os.getenv("KAILLM_SUSHI_FAST6_GEMV_MAX_M", "16"))
        if m_rows <= gemv_max_m:
            y = torch.empty((m_rows, self.rows), dtype=torch.float32 if (use_f32_act or fp32) else torch.bfloat16, device=dev)
            if use_f32_act:
                err = lib.sushi_fast6_g1_gemv_f32(
                    x_rot.data_ptr(), self.weight.data_ptr(), self.scales.data_ptr(), y.data_ptr(),
                    m_rows, self.rows, self.k_words, self.cols, stream,
                )
            else:
                err = lib.sushi_fast6_g1_gemv_bf16(
                    x_rot.data_ptr(), self.weight.data_ptr(), self.scales.data_ptr(), y.data_ptr(),
                    m_rows, self.rows, self.k_words, self.cols, 1 if fp32 else 0, stream,
                )
            if err != 0:
                raise RuntimeError(f"sushi_fast6_g1_gemv failed with CUDA error {err}")
            return y.to(out_dtype).reshape(*lead, self.rows)

        # Prefill / large-M cuBLAS GEMM in rotated space (integer book values in [-127, 127] are exact in BF16).
        step = 8192 if self.rows >= 32768 else self.rows
        y_f32 = torch.empty((m_rows, self.rows), dtype=torch.float32, device=dev)
        w_buf = torch.empty((step, self.cols), dtype=torch.bfloat16, device=dev)
        with _fp32_highest():
            for r0 in range(0, self.rows, step):
                r1 = min(self.rows, r0 + step)
                nr = r1 - r0
                w_chunk = w_buf[:nr]
                w_src = self.weight[r0:r1].contiguous()
                err = lib.sushi_fast6_g1_dequant_rot_bf16(
                    w_src.data_ptr(), w_chunk.data_ptr(), nr, self.k_words, self.cols, stream
                )
                if err != 0:
                    raise RuntimeError(f"sushi_fast6_g1_dequant_rot_bf16 failed with CUDA error {err}")
                if use_f32_act:
                    y_f32[:, r0:r1] = x_rot @ w_chunk.float().T
                else:
                    y_f32[:, r0:r1] = torch.mm(x_rot, w_chunk.T, out_dtype=torch.float32)
        y_f32.mul_(self.scales[None, :])
        return y_f32.to(out_dtype).reshape(*lead, self.rows)


class M5Fast8LinearPart(nn.Module):
    """Mistral 5 ``FAST8`` (``I8-H128-B128H`` / ``B64``) linear sub-projection.

    Stores ``weight: int8 [rows, cols]`` and ``scales: float16 [cols // group_size, rows]``
    with optional ``col_offset`` (multiple of 128) for exact TP column slicing under ``sm64_fwht128_v1``.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
        *,
        col_offset: int = 0,
    ) -> None:
        super().__init__()
        if weight.ndim != 2 or weight.dtype != torch.int8:
            raise ValueError(
                f"M5Fast8LinearPart requires 2D int8 weight, got {tuple(weight.shape)} {weight.dtype}"
            )
        if scales.ndim != 2:
            raise ValueError(f"M5Fast8LinearPart requires 2D scales [K/G, N], got {tuple(scales.shape)}")
        w = weight.contiguous()
        sc = scales.to(torch.float16).contiguous()
        rows, cols = int(w.shape[0]), int(w.shape[1])
        if (cols & 127) != 0 or int(sc.shape[1]) != rows or int(sc.shape[0]) <= 0:
            raise ValueError(f"M5Fast8LinearPart shape mismatch: weight={tuple(w.shape)}, scales={tuple(sc.shape)}")
        n_groups = int(sc.shape[0])
        if cols % n_groups != 0 or (cols // n_groups) not in (64, 128):
            raise ValueError(f"M5Fast8LinearPart: unsupported group_size for cols={cols}, n_groups={n_groups}")
        col_offset = int(col_offset)
        if col_offset < 0 or (col_offset & 127) != 0:
            raise ValueError(f"M5Fast8LinearPart: col_offset={col_offset} must be non-negative multiple of 128")

        self.register_buffer("weight", w)
        self.register_buffer("scales", sc)
        self.rows = rows
        self.cols = cols
        self.group_size = cols // n_groups
        self.col_offset = col_offset
        self.dtype_label = f"FAST8_G{self.group_size}"

    @property
    def nbytes(self) -> int:
        return int(self.weight.numel() + self.scales.numel() * 2)

    def dequantize_cpu(self) -> torch.Tensor:
        return fast8_dequant_cpu(self.weight, self.scales, self.col_offset)

    def slice_rows(self, r0: int, r1: int) -> "M5Fast8LinearPart":
        r0, r1 = int(r0), int(r1)
        if not (0 <= r0 < r1 <= self.rows):
            raise ValueError(f"row slice [{r0}, {r1}) out of bounds for rows={self.rows}")
        if r0 == 0 and r1 == self.rows:
            return self
        return M5Fast8LinearPart(
            self.weight[r0:r1].contiguous(),
            self.scales[:, r0:r1].contiguous(),
            col_offset=self.col_offset,
        )

    def slice_cols(
        self,
        c0: int,
        c1: int,
        *,
        fp32_fallback: bool = False,
    ) -> "M5Fast8LinearPart | M5DenseLinearPart":
        c0, c1 = int(c0), int(c1)
        if not (0 <= c0 < c1 <= self.cols):
            raise ValueError(f"col slice [{c0}, {c1}) out of bounds for cols={self.cols}")
        if c0 == 0 and c1 == self.cols:
            return self
        new_cols = c1 - c0
        if (c0 & 127) == 0 and (new_cols & 127) == 0:
            g0 = c0 // self.group_size
            g1 = c1 // self.group_size
            return M5Fast8LinearPart(
                self.weight[:, c0:c1].contiguous(),
                self.scales[g0:g1, :].contiguous(),
                col_offset=self.col_offset + c0,
            )
        sub = self.dequantize_cpu()[:, c0:c1].contiguous()
        out_w = sub if fp32_fallback else sub.to(torch.bfloat16)
        if self.weight.device.type != "cpu":
            out_w = out_w.to(self.weight.device)
        return M5DenseLinearPart(out_w)

    def forward(self, x: torch.Tensor, fp32: bool = False) -> torch.Tensor:
        if int(x.shape[-1]) != self.cols:
            raise ValueError(f"M5Fast8LinearPart: x has {x.shape[-1]} features, expected {self.cols}")
        out_dtype = torch.float32 if fp32 else x.dtype
        if x.numel() == 0:
            return torch.empty((*x.shape[:-1], self.rows), dtype=out_dtype, device=x.device)

        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.cols).contiguous()
        m_rows = int(x2.shape[0])

        if not x2.is_cuda or not self.weight.is_cuda:
            x_rot = sm64_fwht128_torch(x2.detach().cpu().float(), self.col_offset)
            sc_nk = self.scales.detach().cpu().float().T.repeat_interleave(self.group_size, dim=1)
            w_rot = self.weight.detach().cpu().float() * sc_nk
            y = x_rot @ w_rot.T
            return y.to(device=x.device, dtype=out_dtype).reshape(*lead, self.rows)

        dev = x2.device
        lib = _load_sushi_cuda(dev)
        stream = _cuda_stream_ptr(dev)
        use_f32_act = bool(fp32 or x2.dtype == torch.float32)
        if use_f32_act:
            x_in = x2.float().contiguous()
            x_rot = torch.empty_like(x_in)
            err = lib.sushi_sm64_fwht128_f32(x_in.data_ptr(), x_rot.data_ptr(), m_rows, self.cols, self.col_offset, stream)
            if err != 0:
                raise RuntimeError(f"sushi_sm64_fwht128_f32 failed with CUDA error {err}")
        else:
            x_in = x2.to(torch.bfloat16).contiguous()
            x_rot = torch.empty_like(x_in)
            err = lib.sushi_sm64_fwht128_bf16(x_in.data_ptr(), x_rot.data_ptr(), m_rows, self.cols, self.col_offset, stream)
            if err != 0:
                raise RuntimeError(f"sushi_sm64_fwht128_bf16 failed with CUDA error {err}")

        gemv_max_m = int(os.getenv("KAILLM_SUSHI_FAST8_GEMV_MAX_M", "16"))
        if m_rows <= gemv_max_m:
            y = torch.empty((m_rows, self.rows), dtype=torch.float32 if (use_f32_act or fp32) else torch.bfloat16, device=dev)
            if use_f32_act:
                err = lib.sushi_fast8_gemv_f32(
                    x_rot.data_ptr(), self.weight.data_ptr(), self.scales.data_ptr(), y.data_ptr(),
                    m_rows, self.rows, self.cols, self.group_size, stream,
                )
            else:
                err = lib.sushi_fast8_gemv_bf16(
                    x_rot.data_ptr(), self.weight.data_ptr(), self.scales.data_ptr(), y.data_ptr(),
                    m_rows, self.rows, self.cols, self.group_size, 1 if fp32 else 0, stream,
                )
            if err != 0:
                raise RuntimeError(f"sushi_fast8_gemv failed with CUDA error {err}")
            return y.to(out_dtype).reshape(*lead, self.rows)

        step = 8192 if self.rows >= 32768 else self.rows
        y_f32 = torch.empty((m_rows, self.rows), dtype=torch.float32, device=dev)
        w_buf = torch.empty((step, self.cols), dtype=torch.bfloat16, device=dev)
        with _fp32_highest():
            for r0 in range(0, self.rows, step):
                r1 = min(self.rows, r0 + step)
                nr = r1 - r0
                w_chunk = w_buf[:nr]
                w_src = self.weight[r0:r1].contiguous()
                sc_src = self.scales[:, r0:r1].contiguous()
                err = lib.sushi_fast8_dequant_rot_bf16(
                    w_src.data_ptr(), sc_src.data_ptr(), w_chunk.data_ptr(),
                    nr, self.cols, self.group_size, stream,
                )
                if err != 0:
                    raise RuntimeError(f"sushi_fast8_dequant_rot_bf16 failed with CUDA error {err}")
                if use_f32_act:
                    y_f32[:, r0:r1] = x_rot @ w_chunk.float().T
                else:
                    y_f32[:, r0:r1] = torch.mm(x_rot, w_chunk.T, out_dtype=torch.float32)
        return y_f32.to(out_dtype).reshape(*lead, self.rows)


# ---------------------------------------------------------------------------
# PAIR1 STQ Trellis MoE Expert Stage (Relu2Experts contract)
# ---------------------------------------------------------------------------


class SushiPair1ExpertStage:
    """One PAIR1 STQ routed-expert projection (``w1`` or ``w2``) implementing ``Relu2Experts``'s stage contract.

    Stores all local experts in flat contiguous buffers matching ``m5_sushi_kernels.cu`` directly:
      * ``trellis_u32`` (``int32`` flat little-endian ``uint32`` words across experts)
      * ``suh_flat`` (``float16`` flat input signs), ``svh_flat`` (``float16`` flat output signs)
      * Per-expert metadata arrays: ``trellis_u32_offs`` (``int64``), ``suh_offs`` (``int64``),
        ``svh_offs`` (``int64``), ``expert_in_dim`` (``int32``), ``expert_out_dim`` (``int32``),
        ``expert_rate_n`` (``int32``).

    Supports arbitrary mixed rates ``n in {24, 26, ..., 64}`` and pruned per-expert hidden widths
    ``h_e <= expert_hidden_dim`` while exposing nominal ``(rows, cols)`` to ``Relu2Experts``:
    pruned output channels are zeroed cleanly and pruned input channels are ignored.

    Note: intentionally defines NO ``.data`` attribute so ``Relu2Experts._run()`` always invokes
    ``self.run(x, ids, shared, pass_index)`` on both CPU and CUDA.
    """

    def __init__(
        self,
        trellis_u32: torch.Tensor,
        suh_flat: torch.Tensor,
        svh_flat: torch.Tensor,
        trellis_u32_offs: Sequence[int],
        suh_offs: Sequence[int],
        svh_offs: Sequence[int],
        expert_in_dim: Sequence[int],
        expert_out_dim: Sequence[int],
        expert_rate_n: Sequence[int],
        *,
        rows: int,
        cols: int,
        device: str | torch.device = "cpu",
    ) -> None:
        n_exp = len(expert_in_dim)
        if not (
            len(trellis_u32_offs) == len(suh_offs) == len(svh_offs)
            == len(expert_out_dim) == len(expert_rate_n) == n_exp
        ):
            raise ValueError("SushiPair1ExpertStage: mismatched per-expert metadata lengths")
        self.E = int(n_exp)
        self.rows = int(rows)
        self.cols = int(cols)
        if (self.rows & 127) != 0 or (self.cols & 127) != 0:
            raise ValueError(f"SushiPair1ExpertStage requires rows/cols multiples of 128, got ({self.rows}, {self.cols})")

        self._trellis_u32_offs = tuple(int(v) for v in trellis_u32_offs)
        self._suh_offs = tuple(int(v) for v in suh_offs)
        self._svh_offs = tuple(int(v) for v in svh_offs)
        self._in_dims = tuple(int(v) for v in expert_in_dim)
        self._out_dims = tuple(int(v) for v in expert_out_dim)
        self._rates_n = tuple(int(v) for v in expert_rate_n)

        for e in range(self.E):
            k_e, n_e, rate = self._in_dims[e], self._out_dims[e], self._rates_n[e]
            if k_e < 0 or k_e > self.cols or (k_e & 127) != 0:
                raise ValueError(f"Expert {e}: invalid in_dim={k_e} for nominal cols={self.cols}")
            if n_e < 0 or n_e > self.rows or (n_e & 127) != 0:
                raise ValueError(f"Expert {e}: invalid out_dim={n_e} for nominal rows={self.rows}")
            pair1_rate_params(rate)

        t_u32 = trellis_u32.contiguous()
        if t_u32.dtype != torch.int32:
            t_u32 = t_u32.view(torch.uint8).view(torch.int32).contiguous()
        self.trellis_u32: torch.Tensor = t_u32.reshape(-1)
        self.suh_flat: torch.Tensor = suh_flat.to(torch.float16).contiguous().reshape(-1)
        self.svh_flat: torch.Tensor = svh_flat.to(torch.float16).contiguous().reshape(-1)

        self.trellis_u32_offs: torch.Tensor = torch.tensor(self._trellis_u32_offs, dtype=torch.int64)
        self.suh_offs: torch.Tensor = torch.tensor(self._suh_offs, dtype=torch.int64)
        self.svh_offs: torch.Tensor = torch.tensor(self._svh_offs, dtype=torch.int64)
        self.expert_in_dim: torch.Tensor = torch.tensor(self._in_dims, dtype=torch.int32)
        self.expert_out_dim: torch.Tensor = torch.tensor(self._out_dims, dtype=torch.int32)
        self.expert_rate_n: torch.Tensor = torch.tensor(self._rates_n, dtype=torch.int32)

        self.device = torch.device("cpu")
        target = torch.device(device)
        if target.type != "cpu":
            self.to(target)

    @classmethod
    def from_experts(
        cls,
        trellises: Sequence[torch.Tensor],
        suhs: Sequence[torch.Tensor],
        svhs: Sequence[torch.Tensor],
        in_dims: Sequence[int],
        out_dims: Sequence[int],
        rates_n: Sequence[int],
        *,
        rows: int,
        cols: int,
        device: str | torch.device = "cpu",
    ) -> "SushiPair1ExpertStage":
        """Pack a sequence of per-expert ``(trellis_pm, suh, svh)`` tensors into one flat stage."""
        n_exp = len(trellises)
        t_parts: list[torch.Tensor] = []
        su_parts: list[torch.Tensor] = []
        sv_parts: list[torch.Tensor] = []
        t_offs: list[int] = []
        su_offs: list[int] = []
        sv_offs: list[int] = []
        t_cur = su_cur = sv_cur = 0

        for e in range(n_exp):
            k_e, n_e, rate = int(in_dims[e]), int(out_dims[e]), int(rates_n[e])
            t_raw = trellises[e].contiguous().view(torch.uint8).view(torch.int32).reshape(-1)
            expected_u32 = (n_e // 16) * (k_e // 16) * (rate // 2)
            if int(t_raw.numel()) != expected_u32:
                raise ValueError(
                    f"Expert {e}: trellis has {t_raw.numel()} u32 words, expected {expected_u32} "
                    f"for (out={n_e}, in={k_e}, n={rate})"
                )
            su = suhs[e].to(torch.float16).contiguous().reshape(-1)
            sv = svhs[e].to(torch.float16).contiguous().reshape(-1)
            if int(su.numel()) != k_e or int(sv.numel()) != n_e:
                raise ValueError(
                    f"Expert {e}: sign lengths ({su.numel()}, {sv.numel()}) != (in={k_e}, out={n_e})"
                )
            t_offs.append(t_cur)
            su_offs.append(su_cur)
            sv_offs.append(sv_cur)
            t_parts.append(t_raw)
            su_parts.append(su)
            sv_parts.append(sv)
            t_cur += int(t_raw.numel())
            su_cur += k_e
            sv_cur += n_e

        trellis_flat = torch.cat(t_parts).contiguous() if t_parts else torch.empty((0,), dtype=torch.int32)
        suh_flat = torch.cat(su_parts).contiguous() if su_parts else torch.empty((0,), dtype=torch.float16)
        svh_flat = torch.cat(sv_parts).contiguous() if sv_parts else torch.empty((0,), dtype=torch.float16)
        return cls(
            trellis_flat,
            suh_flat,
            svh_flat,
            t_offs,
            su_offs,
            sv_offs,
            in_dims,
            out_dims,
            rates_n,
            rows=rows,
            cols=cols,
            device=device,
        )

    @property
    def nbytes(self) -> int:
        total = 0
        for t in (
            self.trellis_u32,
            self.suh_flat,
            self.svh_flat,
            self.trellis_u32_offs,
            self.suh_offs,
            self.svh_offs,
            self.expert_in_dim,
            self.expert_out_dim,
            self.expert_rate_n,
        ):
            total += t.numel() * t.element_size()
        return int(total)

    def to(self, device: str | torch.device) -> "SushiPair1ExpertStage":
        dev = torch.device(device)
        self.trellis_u32 = self.trellis_u32.to(dev)
        self.suh_flat = self.suh_flat.to(dev)
        self.svh_flat = self.svh_flat.to(dev)
        self.trellis_u32_offs = self.trellis_u32_offs.to(dev)
        self.suh_offs = self.suh_offs.to(dev)
        self.svh_offs = self.svh_offs.to(dev)
        self.expert_in_dim = self.expert_in_dim.to(dev)
        self.expert_out_dim = self.expert_out_dim.to(dev)
        self.expert_rate_n = self.expert_rate_n.to(dev)
        self.device = dev
        return self

    def _expert_slices_cpu(self, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
        if not (0 <= e < self.E):
            raise IndexError(f"expert index {e} out of range for E={self.E}")
        k_e = self._in_dims[e]
        n_e = self._out_dims[e]
        rate = self._rates_n[e]
        u32_len = (n_e // 16) * (k_e // 16) * (rate // 2)
        t0 = self._trellis_u32_offs[e]
        su0 = self._suh_offs[e]
        sv0 = self._svh_offs[e]
        return (
            self.trellis_u32[t0 : t0 + u32_len].detach().cpu(),
            self.suh_flat[su0 : su0 + k_e].detach().cpu(),
            self.svh_flat[sv0 : sv0 + n_e].detach().cpu(),
            k_e,
            n_e,
            rate,
        )

    def slice_experts(self, expert_indices: Sequence[int] | slice | torch.Tensor) -> "SushiPair1ExpertStage":
        """Exact zero-re-quantization subset slice of experts (for TP/EP sharding)."""
        sel = _experts._normalize_expert_indices(expert_indices, self.E)
        if len(sel) == self.E and sel == list(range(self.E)):
            return self
        t_parts: list[torch.Tensor] = []
        su_parts: list[torch.Tensor] = []
        sv_parts: list[torch.Tensor] = []
        in_dims: list[int] = []
        out_dims: list[int] = []
        rates: list[int] = []
        for e in sel:
            t_e, su_e, sv_e, k_e, n_e, rate = self._expert_slices_cpu(e)
            t_parts.append(t_e)
            su_parts.append(su_e)
            sv_parts.append(sv_e)
            in_dims.append(k_e)
            out_dims.append(n_e)
            rates.append(rate)
        return SushiPair1ExpertStage.from_experts(
            t_parts, su_parts, sv_parts, in_dims, out_dims, rates,
            rows=self.rows, cols=self.cols, device=self.device,
        )

    def dense(self, e: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Exact dense matrix ``[self.rows, self.cols]`` for expert ``e`` on CPU (pruned dims zero-padded)."""
        t_e, su_e, sv_e, k_e, n_e, rate = self._expert_slices_cpu(int(e))
        out = torch.zeros((self.rows, self.cols), dtype=torch.float32)
        if k_e > 0 and n_e > 0:
            out[:n_e, :k_e] = pair1_dequant_cpu(t_e, su_e, sv_e, k_e, n_e, rate)
        return out.to(dtype)

    def _run_cpu(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        t_tokens, top_k = int(ids.shape[0]), int(ids.shape[1])
        r_total = t_tokens * top_k
        out = torch.zeros((r_total, self.rows), dtype=torch.float32)
        if r_total == 0 or self.E == 0:
            return out
        x_np = x.detach().cpu().float().reshape(-1, self.cols).numpy()
        flat_ids = ids.detach().cpu().reshape(-1)
        for e in flat_ids.unique().tolist():
            ei = int(e)
            if ei < 0 or ei >= self.E:
                continue
            k_e = self._in_dims[ei]
            n_e = self._out_dims[ei]
            if k_e <= 0 or n_e <= 0:
                continue
            sel = (flat_ids == ei).nonzero(as_tuple=True)[0]
            sel_np = sel.numpy()
            src_rows = (sel_np // top_k) if shared else sel_np
            x_e = x_np[src_rows, :k_e]

            t_e, su_e, sv_e, _, _, rate = self._expert_slices_cpu(ei)
            su_np = su_e.float().numpy()
            sv_np = sv_e.float().numpy()

            x_rot = fwht128_np(x_e * su_np[None, :])
            q_e = pair1_decode_inner_cpu(t_e, k_e, n_e, rate)  # [N_e, K_e]
            y_rot = x_rot @ q_e.T
            y_e = fwht128_np(y_rot) * sv_np[None, :]
            out[sel, :n_e] = torch.from_numpy(np.ascontiguousarray(y_e, dtype=np.float32))
        return out.to(device=x.device)

    def _run_cuda(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        t_tokens, top_k = int(ids.shape[0]), int(ids.shape[1])
        r_total = t_tokens * top_k
        dev = x.device
        if r_total == 0 or self.E == 0:
            return torch.zeros((r_total, self.rows), dtype=torch.float32, device=dev)

        lib = _load_sushi_cuda(dev)
        stream = _cuda_stream_ptr(dev)
        ids_i32 = ids.reshape(-1).to(device=dev, dtype=torch.int32).contiguous()
        act_div = top_k if shared else 1

        use_bf16_in = x.dtype == torch.bfloat16
        x_in = x.reshape(-1, self.cols).contiguous() if (use_bf16_in or x.dtype == torch.float32) else x.reshape(-1, self.cols).float().contiguous()
        if x_in.dtype == torch.float32:
            use_bf16_in = False

        prefill_min_r = int(os.getenv("KAILLM_SUSHI_PAIR1_PREFILL_MIN_R", "2400"))
        x_rot = torch.empty((r_total, self.cols), dtype=torch.float32, device=dev)
        y_rot = torch.empty((r_total, self.rows), dtype=torch.float32, device=dev)
        y_out = torch.empty((r_total, self.rows), dtype=torch.float32, device=dev)

        if r_total <= prefill_min_r:
            fn = lib.sushi_pair1_moe_gemv_bf16 if use_bf16_in else lib.sushi_pair1_moe_gemv_f32
            err = fn(
                x_in.data_ptr(),
                self.trellis_u32.data_ptr(),
                self.suh_flat.data_ptr(),
                self.svh_flat.data_ptr(),
                ids_i32.data_ptr(),
                self.trellis_u32_offs.data_ptr(),
                self.suh_offs.data_ptr(),
                self.svh_offs.data_ptr(),
                self.expert_in_dim.data_ptr(),
                self.expert_out_dim.data_ptr(),
                self.expert_rate_n.data_ptr(),
                x_rot.data_ptr(),
                y_rot.data_ptr(),
                y_out.data_ptr(),
                r_total,
                act_div,
                self.cols,
                self.rows,
                self.E,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"sushi_pair1_moe_gemv failed with CUDA error {err}")
            return y_out

        # Prefill / large-R path: fused input WHT -> chunked active-expert FP16/BF16 dequant + cuBLAS GEMM -> fused output WHT.
        had_in_fn = lib.sushi_pair1_moe_had_in_bf16 if use_bf16_in else lib.sushi_pair1_moe_had_in_f32
        err = had_in_fn(
            x_in.data_ptr(),
            ids_i32.data_ptr(),
            self.suh_flat.data_ptr(),
            self.suh_offs.data_ptr(),
            self.expert_in_dim.data_ptr(),
            x_rot.data_ptr(),
            r_total,
            act_div,
            self.cols,
            self.E,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"sushi_pair1_moe_had_in failed with CUDA error {err}")

        # Zero-host-sync CUDA-graph-safe batched decode & prefill: chunked dequant + grouped_moe_triton Tensor Cores!
        from ..inkling.iq_cuda import (
            build_expert_tiles_chunk_gpu,
            default_expert_chunk,
            get_bf16_workspace,
            get_fp16_workspace,
            sort_tokens_by_expert,
        )
        from ..inkling.moe_triton import grouped_moe_triton

        y_rot.zero_()
        perm, offs = sort_tokens_by_expert(ids_i32, self.E)
        perm32 = perm.to(torch.int32).contiguous()
        use_bf16_dq = os.getenv("KAILLM_SUSHI_PAIR1_PREFILL_DTYPE", "bf16").lower() == "bf16"
        dq_dtype = torch.bfloat16 if use_bf16_dq else torch.float16
        dq_fn = lib.sushi_pair1_moe_dequant_bf16 if use_bf16_dq else lib.sushi_pair1_moe_dequant_f16
        total_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
        e_chunk = min(256, self.E, max(64 if total_gb >= 40.0 else 1, default_expert_chunk(dev, self.E, rows=self.rows, cols=self.cols, use_fp8=False)))
        bm = 16 if r_total < 4096 else (32 if r_total < 16384 else 64)
        q_buf_full = (
            get_bf16_workspace(dev, e_chunk, self.rows, self.cols)
            if use_bf16_dq
            else get_fp16_workspace(dev, e_chunk, self.rows, self.cols)
        )
        e_all = getattr(self, "_e_arange_cuda", None)
        if e_all is None or e_all.device != dev:
            e_all = torch.arange(self.E, dtype=torch.int32, device=dev)
            self._e_arange_cuda = e_all
        x_rot_cast = x_rot.to(dq_dtype).contiguous()
        for e_start in range(0, self.E, e_chunk):
            e_count = min(e_chunk, self.E - e_start)
            q_chunk = q_buf_full[:e_count]
            act_ids = e_all[e_start : e_start + e_count]
            t0, t1, te = build_expert_tiles_chunk_gpu(offs, r_total, e_start, e_count, bm)
            err = dq_fn(
                self.trellis_u32.data_ptr(),
                act_ids.data_ptr(),
                self.trellis_u32_offs.data_ptr(),
                self.expert_in_dim.data_ptr(),
                self.expert_out_dim.data_ptr(),
                self.expert_rate_n.data_ptr(),
                q_chunk.data_ptr(),
                e_count,
                self.rows,
                self.cols,
                self.E,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"sushi_pair1_moe_dequant failed with CUDA error {err}")
            grouped_moe_triton(
                x_rot_cast, q_chunk, perm32, t0, t1, te,
                top_k=1, shared_x=False, x_is_sorted=False, scatter_y=True,
                scalar_scale=1.0, bm=bm, out=y_rot, offs=offs, e_start=e_start,
            )

        err = lib.sushi_pair1_moe_had_out_f32(
            y_rot.data_ptr(),
            ids_i32.data_ptr(),
            self.svh_flat.data_ptr(),
            self.svh_offs.data_ptr(),
            self.expert_out_dim.data_ptr(),
            y_out.data_ptr(),
            r_total,
            self.rows,
            self.E,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"sushi_pair1_moe_had_out_f32 failed with CUDA error {err}")
        return y_out

    def run(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        shared: bool,
        pass_index: int | None = None,
    ) -> torch.Tensor:
        """Compute routed expert stage output ``float32 [T * k, self.rows]``."""
        del pass_index
        if not x.is_cuda or self.device.type != "cuda":
            return self._run_cpu(x, ids, shared)
        t_tokens, top_k = int(ids.shape[0]), int(ids.shape[1])
        if t_tokens * top_k > 32768 and not torch.cuda.is_current_stream_capturing():
            t_step = max(1, 32768 // max(top_k, 1))
            chunks = []
            for t0 in range(0, t_tokens, t_step):
                t1 = min(t_tokens, t0 + t_step)
                x_sub = x[t0:t1] if shared else x[t0 * top_k : t1 * top_k]
                chunks.append(self._run_cuda(x_sub, ids[t0:t1], shared))
            return torch.cat(chunks, dim=0)
        return self._run_cuda(x, ids, shared)


# ---------------------------------------------------------------------------
# Safetensors header & Sushi directory detection
# ---------------------------------------------------------------------------


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a safetensors file's JSON header only -> ``(tensors_meta, __metadata__)``."""
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"{path}: truncated safetensors header")
    hdr = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"{path}: invalid safetensors JSON header")
    metadata = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else {}
    tensors = {
        k: v for k, v in hdr.items()
        if k != "__metadata__" and isinstance(v, dict) and "shape" in v
    }
    return tensors, metadata


def _list_sushi_safetensors(root: Path) -> list[Path]:
    """List safetensors shards in ``root`` (using ``consolidated.safetensors.index.json`` when present)."""
    idx_path = root / "consolidated.safetensors.index.json"
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = idx.get("weight_map")
            if isinstance(wm, dict) and wm:
                files = sorted({str(v) for v in wm.values()})
                paths = [root / fn for fn in files]
                if all(p.is_file() for p in paths):
                    return paths
        except (OSError, ValueError):
            pass
    consolidated = sorted(root.glob("consolidated*.safetensors"))
    if consolidated:
        return consolidated
    return sorted(root.glob("*.safetensors"))


def is_mistral5_sushi_dir(path: str | Path) -> bool:
    """Return ``True`` if ``path`` is a local Mistral 5 Sushi-STQ checkpoint directory.

    Detects both ``Xylolabs/...-Sushi-STQ-1.75bpw`` (``FAST8`` embed/output + ``FAST6-G1`` trunk +
    ``PAIR1`` experts + ``MANIFEST``) and ``beamster/...-Sushi-STQ-2.75bpw`` (``FAST6-G1`` embed/output
    + ``.mistral5-stq`` + ``__metadata__.sushi_m5_provenance``), as well as custom Sushi-STQ packs,
    without false-positiving on stock MXFP8/MXFP4 Mistral 5, OXIL, or EXL3 checkpoints.
    """
    root = Path(path).expanduser()
    if not root.is_dir():
        return False
    params_path = root / "params.json"
    if not params_path.is_file():
        return False
    try:
        params = json.loads(params_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(params, dict):
        return False
    if "hybrid_layer_pattern" not in params and not ("gdp" in params and "moe" in params):
        return False

    sf_files = _list_sushi_safetensors(root)
    if not sf_files:
        return False

    pack = params.get("sushi_mistral5_pack")
    if isinstance(pack, dict) and (
        pack.get("format") == "mistral5_stq_v1"
        or pack.get("expert_format") == "pair1"
        or pack.get("trunk_codec") in ("fast6_g1", "fast8")
    ):
        return True

    if (root / ".mistral5-stq").is_file():
        return True

    # Fast check via consolidated.safetensors.index.json weight_map before reading shard headers.
    idx_path = root / "consolidated.safetensors.index.json"
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = idx.get("weight_map")
            if isinstance(wm, dict):
                if any(k.endswith(".trellis_pm") or k.endswith(".pair1_meta") for k in wm):
                    return True
        except (OSError, ValueError):
            pass

    # Fallback: inspect safetensors headers for PAIR1 / Sushi metadata / FAST6-G1 signature.
    has_trellis_pm = False
    has_fast6_g1 = False
    for sf in sf_files:
        try:
            tensors, meta = _read_safetensors_header(sf)
        except (OSError, ValueError):
            return False
        if "sushi_m5_provenance" in meta or "stq_tensors" in meta:
            return True
        for name, info in tensors.items():
            if name.endswith(".trellis_pm") or name.endswith(".pair1_meta"):
                has_trellis_pm = True
                break
            if name.endswith(".weight") and info.get("dtype") == "I32":
                sc_key = name[: -len(".weight")] + ".scales"
                sc_info = tensors.get(sc_key)
                if sc_info is not None and sc_info.get("dtype") == "F32":
                    has_fast6_g1 = True
        if has_trellis_pm:
            return True
    return has_fast6_g1


# ---------------------------------------------------------------------------
# Internal Checkpoint Descriptors & M5SushiView
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LinearEntry:
    release_name: str
    kind: str  # "fast6_g1" | "fast8" | "dense"
    weight_key: str
    weight_file: str
    rows: int
    cols: int
    scale_key: str | None = None
    scale_file: str | None = None
    scale_shape: tuple[int, ...] = ()
    bias_key: str | None = None
    bias_file: str | None = None
    dtype_name: str = ""
    group_size: int = 0  # FAST8 only (64 or 128)


@dataclass(frozen=True)
class _Pair1GroupSpec:
    group_idx: int
    expert_start: int
    count: int
    hidden_dim: int
    rate_n1: int
    rate_n2: int


@dataclass(frozen=True)
class _MoESublayerSpec:
    sublayer: int
    groups: tuple[_Pair1GroupSpec, ...]
    total_experts: int


def _is_skipped_key(name: str) -> bool:
    return name.startswith(_SKIP_PREFIXES)


def _is_conv1d_weight_key(name: str) -> bool:
    return name.endswith(_CONV1D_SUFFIXES)


class M5SushiView:
    """Unified ``M5CheckpointView`` over a local Mistral 5 Sushi-STQ safetensors directory."""

    ARCH = ARCH
    format_name = FORMAT_NAME

    def __init__(self, model_dir: str | Path) -> None:
        self.root = Path(model_dir).expanduser()
        self.model_dir = self.root
        if not self.root.is_dir():
            raise FileNotFoundError(f"Mistral 5 Sushi-STQ directory not found: {self.root}")

        params_path = self.root / "params.json"
        if not params_path.is_file():
            raise FileNotFoundError(f"params.json not found in {self.root}")
        raw_params = json.loads(params_path.read_text(encoding="utf-8"))
        if not isinstance(raw_params, dict):
            raise ValueError(f"{params_path}: expected JSON object")
        self._raw_params: dict[str, Any] = raw_params
        self.pack_config: dict[str, Any] = (
            dict(raw_params["sushi_mistral5_pack"])
            if isinstance(raw_params.get("sushi_mistral5_pack"), dict)
            else {}
        )

        # Clean text-only release params dict for vLLM fork (`--config-format mistral`).
        clean_params = {k: v for k, v in raw_params.items() if k not in _PARAMS_DROP_KEYS}
        self._params: dict[str, Any] = clean_params

        moe_cfg = raw_params.get("moe") if isinstance(raw_params.get("moe"), dict) else {}
        self.hidden_size: int = int(raw_params["dim"])
        self.vocab_size: int = int(raw_params["vocab_size"])
        self.num_experts: int = int(moe_cfg.get("num_experts", 512))
        self.expert_hidden_dim: int = int(moe_cfg.get("expert_hidden_dim", 4096))
        self.expert_latent_dim: int = int(moe_cfg.get("expert_latent_dim", 768))
        self.clamp: float = float(raw_params.get("squared_relu_tanh_clamp_scale", _experts.CLAMP))

        sf_files = _list_sushi_safetensors(self.root)
        if not sf_files:
            raise FileNotFoundError(f"No safetensors shards found in {self.root}")
        self.safetensors_files: list[str] = [p.name for p in sf_files]

        # Single-pass header scan across all shards.
        self._meta: dict[str, tuple[str, str, tuple[int, ...]]] = {}
        self.safetensors_metadata: dict[str, str] = {}
        for sf in sf_files:
            tensors, hdr_meta = _read_safetensors_header(sf)
            for mk, mv in hdr_meta.items():
                if isinstance(mv, str):
                    self.safetensors_metadata.setdefault(mk, mv)
            for name, info in tensors.items():
                self._meta[name] = (
                    sf.name,
                    str(info.get("dtype", "")),
                    tuple(int(d) for d in info["shape"]),
                )

        self._handles: dict[str, Any] = {}
        self._linears: dict[str, _LinearEntry] = {}
        self._float_keys: list[str] = []
        self._moe_specs: dict[int, _MoESublayerSpec] = {}
        self._embedding_entry: _LinearEntry | None = None
        self.skipped: list[str] = []

        self._index_tensors()

    # ---- Handle management ----

    def _get_handle(self, filename: str):
        fh = self._handles.get(filename)
        if fh is None:
            from safetensors import safe_open

            fh = safe_open(str(self.root / filename), framework="pt", device="cpu")
            self._handles[filename] = fh
        return fh

    def close(self) -> None:
        for fh in self._handles.values():
            try:
                if hasattr(fh, "__exit__"):
                    fh.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self) -> "M5SushiView":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _read_tensor(self, key: str) -> torch.Tensor:
        fname = self._meta[key][0]
        return self._get_handle(fname).get_tensor(key)

    def _read_slice(self, key: str, *slices: slice | int) -> torch.Tensor:
        fname = self._meta[key][0]
        sl = self._get_handle(fname).get_slice(key)
        if len(slices) == 1:
            return sl[slices[0]].contiguous()
        return sl[slices].contiguous()

    # ---- Tensor classification ----

    def _classify_linear_key(self, weight_key: str, release_name: str, consumed: set[str]) -> _LinearEntry:
        w_file, w_dt, w_shp = self._meta[weight_key]
        if len(w_shp) != 2:
            raise ValueError(f"{weight_key}: expected 2D weight, got {w_dt} {w_shp}")
        rows = int(w_shp[0])
        prefix = weight_key[: -len(".weight")]
        sc_key = f"{prefix}.scales"
        b_key = f"{prefix}.bias" if f"{prefix}.bias" in self._meta else None

        if w_dt in ("I32", "U32"):
            if sc_key not in self._meta:
                raise KeyError(f"{weight_key}: FAST6-G1 weight missing required {sc_key}")
            s_file, s_dt, s_shp = self._meta[sc_key]
            if s_dt != "F32":
                raise ValueError(f"{sc_key}: FAST6-G1 requires F32 scales, got {s_dt} {s_shp}")
            if s_shp not in ((1, rows), (rows,)):
                raise ValueError(f"{sc_key}: FAST6-G1 scale shape {s_shp} incompatible with rows={rows}")
            cols = k_from_words(int(w_shp[1]))
            if cols is None:
                raise ValueError(f"{weight_key}: invalid FAST6-G1 k_words={w_shp[1]}")
            consumed.add(weight_key)
            consumed.add(sc_key)
            return _LinearEntry(
                release_name=release_name,
                kind="fast6_g1",
                weight_key=weight_key,
                weight_file=w_file,
                rows=rows,
                cols=cols,
                scale_key=sc_key,
                scale_file=s_file,
                scale_shape=s_shp,
                dtype_name="FAST6_G1",
            )

        if w_dt == "I8":
            if sc_key not in self._meta:
                raise KeyError(f"{weight_key}: FAST8 weight missing required {sc_key}")
            s_file, s_dt, s_shp = self._meta[sc_key]
            cols = int(w_shp[1])
            if s_dt != "F16" or len(s_shp) != 2 or int(s_shp[1]) != rows or int(s_shp[0]) <= 0:
                raise ValueError(f"{sc_key}: invalid FAST8 scales {s_dt} {s_shp} for weight {w_shp}")
            if (cols & 127) != 0 or cols % int(s_shp[0]) != 0 or (cols // int(s_shp[0])) not in (64, 128):
                raise ValueError(f"{sc_key}: invalid FAST8 group size for cols={cols}, scales={s_shp}")
            group_size = cols // int(s_shp[0])
            consumed.add(weight_key)
            consumed.add(sc_key)
            return _LinearEntry(
                release_name=release_name,
                kind="fast8",
                weight_key=weight_key,
                weight_file=w_file,
                rows=rows,
                cols=cols,
                scale_key=sc_key,
                scale_file=s_file,
                scale_shape=s_shp,
                dtype_name=f"FAST8_G{group_size}",
                group_size=group_size,
            )

        if w_dt in _FLOAT_DTYPE_NAMES:
            consumed.add(weight_key)
            b_file = None
            if b_key is not None:
                b_file = self._meta[b_key][0]
                consumed.add(b_key)
            return _LinearEntry(
                release_name=release_name,
                kind="dense",
                weight_key=weight_key,
                weight_file=w_file,
                rows=rows,
                cols=int(w_shp[1]),
                bias_key=b_key,
                bias_file=b_file,
                dtype_name=w_dt,
            )

        raise ValueError(f"{weight_key}: unsupported linear dtype {w_dt} shape {w_shp}")

    def _index_pair1_moe(self, consumed: set[str]) -> None:
        # Discover all MoE sublayers carrying PAIR1 groups.
        moe_sublayers_found: set[int] = set()
        group_indices_by_sub: dict[int, set[int]] = {}
        for key in self._meta:
            if _is_skipped_key(key):
                continue
            m_meta = _PAIR1_META_RE.match(key)
            if m_meta is not None:
                moe_sublayers_found.add(int(m_meta.group(1)))
                continue
            m_grp = _PAIR1_GROUP_RE.match(key)
            if m_grp is not None:
                sub = int(m_grp.group(1))
                g_idx = int(m_grp.group(2))
                moe_sublayers_found.add(sub)
                group_indices_by_sub.setdefault(sub, set()).add(g_idx)

        for sub in sorted(moe_sublayers_found):
            meta_key = f"layers.{sub}.experts.pair1_meta"
            groups: list[_Pair1GroupSpec] = []
            expert_cursor = 0

            if meta_key in self._meta:
                _, m_dt, m_shp = self._meta[meta_key]
                if m_dt not in ("U32", "I32") or len(m_shp) != 2 or m_shp[1] not in (3, 4):
                    raise ValueError(f"{meta_key}: expected [G, 3|4] U32/I32, got {m_dt} {m_shp}")
                meta_arr = self._read_tensor(meta_key).detach().cpu().numpy().astype(np.int64)
                consumed.add(meta_key)
                num_g = int(meta_arr.shape[0])
                stride = int(meta_arr.shape[1])
                for g in range(num_g):
                    cnt = int(meta_arr[g, 0])
                    h_dim = int(meta_arr[g, 1])
                    n1 = int(meta_arr[g, 2])
                    n2 = int(meta_arr[g, 3]) if stride == 4 else n1
                    groups.append(
                        _Pair1GroupSpec(
                            group_idx=g,
                            expert_start=expert_cursor,
                            count=cnt,
                            hidden_dim=h_dim,
                            rate_n1=n1,
                            rate_n2=n2,
                        )
                    )
                    expert_cursor += cnt
            else:
                # Infer groups directly from g0..g{G-1} tensor shapes if pair1_meta is omitted.
                g_ids = sorted(group_indices_by_sub.get(sub, ()))
                if g_ids != list(range(len(g_ids))):
                    raise KeyError(f"layers.{sub}.experts: non-contiguous group indices {g_ids}")
                for g in g_ids:
                    t1_key = f"layers.{sub}.experts.g{g}.w1.trellis_pm"
                    t2_key = f"layers.{sub}.experts.g{g}.w2.trellis_pm"
                    if t1_key not in self._meta or t2_key not in self._meta:
                        raise KeyError(f"layers.{sub}.experts.g{g}: missing w1/w2 trellis_pm")
                    _, _, s1 = self._meta[t1_key]
                    _, _, s2 = self._meta[t2_key]
                    if len(s1) != 5 or len(s2) != 5 or s1[0] != s2[0]:
                        raise ValueError(f"layers.{sub}.experts.g{g}: unexpected trellis_pm shapes {s1}, {s2}")
                    cnt = int(s1[0])
                    h_dim = int(s1[1]) * 32
                    n1 = int(s1[4])
                    n2 = int(s2[4])
                    groups.append(
                        _Pair1GroupSpec(
                            group_idx=g,
                            expert_start=expert_cursor,
                            count=cnt,
                            hidden_dim=h_dim,
                            rate_n1=n1,
                            rate_n2=n2,
                        )
                    )
                    expert_cursor += cnt

            if expert_cursor != self.num_experts:
                raise ValueError(
                    f"layers.{sub}.experts: PAIR1 groups sum to {expert_cursor} experts, "
                    f"expected params.moe.num_experts={self.num_experts}"
                )

            # Validate every group's w1/w2 trellis_pm, suh, svh shapes & mark consumed.
            for gs in groups:
                g = gs.group_idx
                cnt, h_dim, l_dim = gs.count, gs.hidden_dim, self.expert_latent_dim
                if cnt <= 0 or h_dim <= 0 or (h_dim & 127) != 0 or h_dim > self.expert_hidden_dim:
                    raise ValueError(
                        f"layers.{sub}.experts.g{g}: invalid (count={cnt}, hidden={h_dim}) "
                        f"for expert_hidden_dim={self.expert_hidden_dim}"
                    )
                pair1_rate_params(gs.rate_n1)
                pair1_rate_params(gs.rate_n2)
                checks = (
                    ("w1", l_dim, h_dim, gs.rate_n1),
                    ("w2", h_dim, l_dim, gs.rate_n2),
                )
                for proj, in_d, out_d, rate in checks:
                    base = f"layers.{sub}.experts.g{g}.{proj}"
                    k_t, k_su, k_sv = f"{base}.trellis_pm", f"{base}.suh", f"{base}.svh"
                    for k_req in (k_t, k_su, k_sv):
                        if k_req not in self._meta:
                            raise KeyError(f"Missing PAIR1 expert tensor {k_req}")
                    _, dt_t, shp_t = self._meta[k_t]
                    _, dt_su, shp_su = self._meta[k_su]
                    _, dt_sv, shp_sv = self._meta[k_sv]
                    exp_t = (cnt, out_d // 32, in_d // 16, 2, rate)
                    if dt_t not in ("U16", "I16") or shp_t != exp_t:
                        raise ValueError(f"{k_t}: got {dt_t} {shp_t}, expected U16 {exp_t}")
                    if dt_su not in ("F16", "BF16", "F32") or shp_su != (cnt, in_d):
                        raise ValueError(f"{k_su}: got {dt_su} {shp_su}, expected F16 {(cnt, in_d)}")
                    if dt_sv not in ("F16", "BF16", "F32") or shp_sv != (cnt, out_d):
                        raise ValueError(f"{k_sv}: got {dt_sv} {shp_sv}, expected F16 {(cnt, out_d)}")
                    consumed.update((k_t, k_su, k_sv))

            self._moe_specs[sub] = _MoESublayerSpec(
                sublayer=sub,
                groups=tuple(groups),
                total_experts=expert_cursor,
            )

    def _index_tensors(self) -> None:
        consumed: set[str] = set()

        # 1. Index PAIR1 MoE expert groups first.
        self._index_pair1_moe(consumed)

        # 2. Token embeddings (`tok_embeddings.weight` or `mm_embeddings.tok_embeddings.weight`).
        for emb_key in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
            if emb_key in self._meta:
                entry = self._classify_linear_key(emb_key, "tok_embeddings.weight", consumed)
                if (entry.rows, entry.cols) != (self.vocab_size, self.hidden_size):
                    raise ValueError(
                        f"{emb_key}: shape {(entry.rows, entry.cols)} != "
                        f"params.json {(self.vocab_size, self.hidden_size)}"
                    )
                self._embedding_entry = entry
                break

        # 3. Non-expert 2D linears (FAST6-G1, FAST8, or dense float), excluding conv1d filters.
        for key in sorted(self._meta):
            if key in consumed or _is_skipped_key(key):
                continue
            if _EXPERT_PREFIX_RE.match(key) is not None:
                continue
            if key.endswith(".weight") and not _is_conv1d_weight_key(key):
                _, _, shp = self._meta[key]
                if len(shp) == 2:
                    entry = self._classify_linear_key(key, key, consumed)
                    self._linears[key] = entry

        # 4. Remaining text tensors -> float parameters (1D norms/logits/biases + 2D conv1d).
        unexpected: list[str] = []
        for key in sorted(self._meta):
            if key in consumed:
                continue
            if _is_skipped_key(key):
                self.skipped.append(key)
                continue
            if _EXPERT_PREFIX_RE.match(key) is not None:
                unexpected.append(key)
                continue
            _, dt, shp = self._meta[key]
            if dt in _FLOAT_DTYPE_NAMES and (len(shp) <= 1 or _is_conv1d_weight_key(key)):
                self._float_keys.append(key)
                consumed.add(key)
                continue
            unexpected.append(key)

        if unexpected:
            raise KeyError(
                f"Unrecognized Mistral 5 Sushi-STQ tensor(s) ({len(unexpected)}): {unexpected[:8]}"
            )

    # ---- M5CheckpointView protocol ----

    def params_dict(self) -> dict[str, Any]:
        """Text-only Mistral release ``params.json`` dict (without quantization/vision/pack metadata)."""
        return dict(self._params)

    def tekken_path(self) -> Path | None:
        p = self.root / "tekken.json"
        return p if p.is_file() else None

    def iter_float_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream all non-linear text float parameters (norms, wide-residual logits, conv1d, A_log, dt_bias, router_biases)."""
        by_file: dict[str, list[str]] = {}
        for key in self._float_keys:
            by_file.setdefault(self._meta[key][0], []).append(key)
        for fname in sorted(by_file):
            fh = self._get_handle(fname)
            for key in by_file[fname]:
                yield key, fh.get_tensor(key).contiguous()

    def linear_release_names(self) -> list[str]:
        """All non-expert Mistral release linear weight names."""
        return list(self._linears.keys())

    def linear_rows(self, name: str) -> int:
        return self._linears[name].rows

    def linear_cols(self, name: str) -> int:
        return self._linears[name].cols

    def linear_part(
        self,
        name: str,
        r0: int | None = None,
        r1: int | None = None,
        c0: int | None = None,
        c1: int | None = None,
        *,
        device: str | torch.device = "cpu",
        fp32_fallback: bool = False,
    ) -> M5Fast6G1LinearPart | M5Fast8LinearPart | M5DenseLinearPart:
        """Load one release linear (or exact ``[r0:r1, c0:c1]`` TP shard)."""
        entry = self._linears[name]
        rr0 = 0 if r0 is None else int(r0)
        rr1 = entry.rows if r1 is None else int(r1)
        cc0 = 0 if c0 is None else int(c0)
        cc1 = entry.cols if c1 is None else int(c1)
        if not (0 <= rr0 < rr1 <= entry.rows):
            raise ValueError(f"{name}: row slice [{rr0}, {rr1}) out of bounds for rows={entry.rows}")
        if not (0 <= cc0 < cc1 <= entry.cols):
            raise ValueError(f"{name}: col slice [{cc0}, {cc1}) out of bounds for cols={entry.cols}")

        dev = torch.device(device)
        if entry.kind == "dense":
            w = self._read_slice(entry.weight_key, slice(rr0, rr1), slice(cc0, cc1))
            b = None
            if entry.bias_key is not None and cc0 == 0:
                b = self._read_slice(entry.bias_key, slice(rr0, rr1))
            part: M5Fast6G1LinearPart | M5Fast8LinearPart | M5DenseLinearPart = M5DenseLinearPart(w, bias=b)
            return part.to(dev) if dev.type != "cpu" else part

        if entry.kind == "fast6_g1":
            assert entry.scale_key is not None
            w_rows = self._read_slice(entry.weight_key, slice(rr0, rr1))
            if len(entry.scale_shape) == 2:
                sc_rows = self._read_slice(entry.scale_key, 0, slice(rr0, rr1))
            else:
                sc_rows = self._read_slice(entry.scale_key, slice(rr0, rr1))
            part = M5Fast6G1LinearPart(w_rows, sc_rows, cols=entry.cols, col_offset=0)
            if cc0 != 0 or cc1 != entry.cols:
                part = part.slice_cols(cc0, cc1, fp32_fallback=fp32_fallback)
            return part.to(dev) if dev.type != "cpu" else part

        if entry.kind == "fast8":
            assert entry.scale_key is not None
            new_cols = cc1 - cc0
            if (cc0 & 127) == 0 and (new_cols & 127) == 0:
                w_sl = self._read_slice(entry.weight_key, slice(rr0, rr1), slice(cc0, cc1))
                g0 = cc0 // entry.group_size
                g1 = cc1 // entry.group_size
                sc_sl = self._read_slice(entry.scale_key, slice(g0, g1), slice(rr0, rr1))
                part = M5Fast8LinearPart(w_sl, sc_sl, col_offset=cc0)
            else:
                w_rows = self._read_slice(entry.weight_key, slice(rr0, rr1))
                sc_rows = self._read_slice(entry.scale_key, slice(None), slice(rr0, rr1))
                part = M5Fast8LinearPart(w_rows, sc_rows, col_offset=0).slice_cols(
                    cc0, cc1, fp32_fallback=fp32_fallback
                )
            return part.to(dev) if dev.type != "cpu" else part

        raise ValueError(f"{name}: unsupported linear kind {entry.kind!r}")

    def embedding_shape(self) -> tuple[int, int]:
        if self._embedding_entry is None:
            raise KeyError(f"{self.root}: tok_embeddings.weight missing")
        return (self._embedding_entry.rows, self._embedding_entry.cols)

    @property
    def embedding_type(self) -> str:
        if self._embedding_entry is None:
            raise KeyError(f"{self.root}: tok_embeddings.weight missing")
        return self._embedding_entry.dtype_name

    def embedding_bf16_words(
        self,
        row_start: int = 0,
        row_end: int | None = None,
        *,
        rows_per_chunk: int = 4096,
    ) -> torch.Tensor:
        """Decode ``tok_embeddings`` rows ``[row_start:row_end]`` to BF16 bit patterns (``int16 [n_rows, dim]``)."""
        if self._embedding_entry is None:
            raise KeyError(f"{self.root}: tok_embeddings.weight missing")
        entry = self._embedding_entry
        r0 = int(row_start)
        r1 = entry.rows if row_end is None else int(row_end)
        if not (0 <= r0 <= r1 <= entry.rows):
            raise ValueError(f"embedding row slice [{r0}, {r1}) out of bounds for vocab={entry.rows}")
        n_rows = r1 - r0
        if n_rows == 0:
            return torch.empty((0, entry.cols), dtype=torch.int16)

        if entry.kind == "dense":
            raw = self._read_slice(entry.weight_key, slice(r0, r1))
            if raw.dtype != torch.bfloat16:
                raw = raw.float().to(torch.bfloat16)
            return raw.contiguous().view(torch.int16)

        out = torch.empty((n_rows, entry.cols), dtype=torch.int16)
        step = max(1, int(rows_per_chunk))
        assert entry.scale_key is not None
        for off in range(0, n_rows, step):
            end = min(n_rows, off + step)
            s_r0, s_r1 = r0 + off, r0 + end
            w_chunk = self._read_slice(entry.weight_key, slice(s_r0, s_r1))
            if entry.kind == "fast6_g1":
                if len(entry.scale_shape) == 2:
                    sc_chunk = self._read_slice(entry.scale_key, 0, slice(s_r0, s_r1))
                else:
                    sc_chunk = self._read_slice(entry.scale_key, slice(s_r0, s_r1))
                dec = fast6_g1_dequant_cpu(w_chunk, sc_chunk, entry.cols, col_offset=0)
            elif entry.kind == "fast8":
                sc_chunk = self._read_slice(entry.scale_key, slice(None), slice(s_r0, s_r1))
                dec = fast8_dequant_cpu(w_chunk, sc_chunk, col_offset=0)
            else:
                raise ValueError(f"Unsupported embedding kind {entry.kind!r}")
            out[off:end] = dec.to(torch.bfloat16).view(torch.int16)
        return out

    def moe_sublayers(self) -> list[int]:
        """Sorted Mistral release sublayer indices that carry PAIR1 routed MoE experts."""
        return sorted(self._moe_specs.keys())

    def moe_group_specs(self, sublayer: int) -> tuple[_Pair1GroupSpec, ...]:
        """Group bucket descriptors ``g0..g{G-1}`` for MoE ``sublayer``."""
        return self._moe_specs[int(sublayer)].groups

    def _build_pair1_stage(
        self,
        spec: _MoESublayerSpec,
        proj: str,
        sel: list[int],
        device: torch.device,
    ) -> SushiPair1ExpertStage:
        sub = spec.sublayer
        is_w1 = proj == "w1"
        nominal_rows = self.expert_hidden_dim if is_w1 else self.expert_latent_dim
        nominal_cols = self.expert_latent_dim if is_w1 else self.expert_hidden_dim

        # Map each global expert id -> (group_spec, slot_within_group)
        e_to_group: list[tuple[_Pair1GroupSpec, int]] = []
        for gs in spec.groups:
            for slot in range(gs.count):
                e_to_group.append((gs, slot))

        # Group requested local indices by disk group so each safetensors tensor is touched at most once.
        by_group: dict[int, list[tuple[int, int]]] = {}
        for local_i, glob_e in enumerate(sel):
            gs, slot = e_to_group[glob_e]
            by_group.setdefault(gs.group_idx, []).append((local_i, slot))

        n_loc = len(sel)
        trellises: list[torch.Tensor | None] = [None] * n_loc
        suhs: list[torch.Tensor | None] = [None] * n_loc
        svhs: list[torch.Tensor | None] = [None] * n_loc
        in_dims = [0] * n_loc
        out_dims = [0] * n_loc
        rates = [0] * n_loc

        for g_idx in sorted(by_group):
            gs = spec.groups[g_idx]
            items = by_group[g_idx]
            k_e = self.expert_latent_dim if is_w1 else gs.hidden_dim
            n_e = gs.hidden_dim if is_w1 else self.expert_latent_dim
            rate = gs.rate_n1 if is_w1 else gs.rate_n2

            base = f"layers.{sub}.experts.g{g_idx}.{proj}"
            slots = [slot for _, slot in items]
            # Fast contiguous range slice when all requested slots in this group are contiguous.
            s_min, s_max = min(slots), max(slots)
            if len(slots) == gs.count and slots == list(range(gs.count)):
                t_grp = self._read_tensor(f"{base}.trellis_pm")
                su_grp = self._read_tensor(f"{base}.suh")
                sv_grp = self._read_tensor(f"{base}.svh")
                base_slot = 0
            else:
                t_grp = self._read_slice(f"{base}.trellis_pm", slice(s_min, s_max + 1))
                su_grp = self._read_slice(f"{base}.suh", slice(s_min, s_max + 1))
                sv_grp = self._read_slice(f"{base}.svh", slice(s_min, s_max + 1))
                base_slot = s_min

            for local_i, slot in items:
                rel = slot - base_slot
                trellises[local_i] = t_grp[rel]
                suhs[local_i] = su_grp[rel]
                svhs[local_i] = sv_grp[rel]
                in_dims[local_i] = k_e
                out_dims[local_i] = n_e
                rates[local_i] = rate

        return SushiPair1ExpertStage.from_experts(
            trellises,  # type: ignore[arg-type]
            suhs,       # type: ignore[arg-type]
            svhs,       # type: ignore[arg-type]
            in_dims,
            out_dims,
            rates,
            rows=nominal_rows,
            cols=nominal_cols,
            device=device,
        )

    def build_experts(
        self,
        sublayer: int,
        clamp: float | None = None,
        device: str | torch.device = "cpu",
        round_dtype: torch.dtype | None = torch.bfloat16,
        expert_indices: Sequence[int] | slice | torch.Tensor | None = None,
        expert_offset: int = 0,
        global_num_experts: int | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> _experts.Relu2Experts:
        """Build ``Relu2Experts`` over ``SushiPair1ExpertStage`` (``w1``, ``w2``) for MoE ``sublayer``."""
        sub = int(sublayer)
        if sub not in self._moe_specs:
            raise KeyError(f"Release sublayer {sub} has no PAIR1 routed experts (valid: {self.moe_sublayers()})")
        spec = self._moe_specs[sub]
        sel = (
            list(range(spec.total_experts))
            if expert_indices is None
            else _experts._normalize_expert_indices(expert_indices, spec.total_experts)
        )
        dev = torch.device(device)
        up = self._build_pair1_stage(spec, "w1", sel, dev)
        down = self._build_pair1_stage(spec, "w2", sel, dev)
        emap = None if expert_map is None else expert_map.to(device=dev, dtype=torch.int32)
        eff_clamp = self.clamp if clamp is None else float(clamp)
        return _experts.Relu2Experts(
            up=up,
            down=down,
            clamp=eff_clamp,
            round_dtype=round_dtype,
            expert_offset=int(expert_offset),
            global_num_experts=global_num_experts,
            expert_map=emap,
        )

    def type_counts(self) -> dict[str, int]:
        """Summary counts of stored quantization/dtype formats across served tensors."""
        counts: dict[str, int] = {}
        for entry in self._linears.values():
            counts[entry.dtype_name] = counts.get(entry.dtype_name, 0) + 1
        for key in self._float_keys:
            dt = self._meta[key][1]
            counts[dt] = counts.get(dt, 0) + 1
        if self._embedding_entry is not None:
            et = self._embedding_entry.dtype_name
            counts[et] = counts.get(et, 0) + 1
        for spec in self._moe_specs.values():
            for gs in spec.groups:
                k1 = f"PAIR1_N{gs.rate_n1}"
                k2 = f"PAIR1_N{gs.rate_n2}"
                counts[k1] = counts.get(k1, 0) + gs.count
                counts[k2] = counts.get(k2, 0) + gs.count
        return counts


def open_sushi_view(path: str | Path) -> M5SushiView:
    """Open a local Mistral 5 Sushi-STQ directory as an ``M5SushiView``."""
    return M5SushiView(path)


__all__ = [
    "ARCH",
    "BOOK_G1C_SIGNED_I8",
    "EBCH128_Q_U16",
    "FORMAT_NAME",
    "HAD_SCALE",
    "M5DenseLinearPart",
    "M5Fast6G1LinearPart",
    "M5Fast8LinearPart",
    "M5SushiView",
    "PAIR1_CANONICAL_DIGEST",
    "PAIR1_RATES",
    "PAIR1_TABLE",
    "SushiPair1ExpertStage",
    "ebch128_sub16_mask",
    "fast6_g1_decode_q_cpu",
    "fast6_g1_dequant_cpu",
    "fast6_g1_slice_cols_words",
    "fast8_dequant_cpu",
    "fwht128_np",
    "fwht128_torch",
    "is_mistral5_sushi_dir",
    "k_from_words",
    "open_sushi_view",
    "pair1_decode_inner_cpu",
    "pair1_decode_pair_scalar",
    "pair1_dequant_cpu",
    "pair1_rate_params",
    "pair1_table_digest",
    "prebuild_sushi_library",
    "sm64_fwht128_torch",
    "sm64_sign_scalar",
    "sm64_signs_np",
    "words_for_k",
]
