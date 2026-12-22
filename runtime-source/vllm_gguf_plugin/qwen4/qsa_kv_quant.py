# SPDX-License-Identifier: Apache-2.0
"""Quantized paged KV cache for Qwen4-Exp QSA (BF16, FP8, K8V8, K8V4, TurboQuant 4/3.5/3/2.5).

Design invariants:
  1. QSA sparse indexer caches (`raw_key_cache`, `compressed_key_cache`) are NEVER
     quantized here — sparse top-k block selection stays exact BF16/FP16.
  2. GDN recurrent states are NEVER touched here (remain FP32 unless the caller
     explicitly selects `--mamba-cache-dtype bfloat16`).
  3. All custom packed modes (`k8v8`, `k8v4`, `tq4`, `tq35`, `tq3`, `k4v2`, `tq25`)
     store self-contained 16-byte-aligned slots in vLLM's `uint8` paged `kv_cache`
     (`FullAttentionSpec` with `state_content_bytes = slot_bytes`), achieving true
     physical VRAM reduction and full compatibility with vLLM prefix caching, block
     copying, block zeroing, and CUDA graphs on BOTH `sm_120` (RTX 5090) and
     `sm_86` (RTX 3090).
  4. Fast orthogonal rotation uses a randomized Walsh-Hadamard Transform (`FWHT_256`
     with deterministic per-layer Rademacher `±1` signs) executed in registers with
     8 butterfly stages — zero dense rotation matrix memory/GEMM. Query rotation
     happens once per query token, and inverse V rotation happens once on the final
     merged attention output (`O(H_q * D log D)`).
  5. `tq35` and `tq25` implement TurboQuant_prod (ICLR 2026) on K using an
     independent FJLT 1-bit QJL residual projection with the exact unbiased
     orthogonal estimator scale `sqrt(pi / (2 * D)) * ||r||_2`.
  6. Optional exact-BF16 sink (`KAILLM_QWEN4_KV_SINK_TOKENS`) and recent
     (`KAILLM_QWEN4_KV_RECENT_TOKENS`) protection uses a fixed-size, CUDA-graph-safe,
     physical-slot + 32-bit fingerprint verified shadow table in rotated BF16 space,
     immune to batch-row swapping, request preemption, block copy-on-write, and
     prefix-cache hits.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from typing import Any

logger = logging.getLogger(__name__)
_LOW_SMEM_CACHE: dict[int, bool] = {}


def _is_low_smem_cuda(device: Any) -> bool:
    """True on CUDA GPUs with < 96 KiB opt-in shared memory per block (e.g. sm_75 Turing)."""
    try:
        import torch as _torch

        if not _torch.cuda.is_available() or getattr(device, "type", None) != "cuda":
            return False
        idx = int(device.index if getattr(device, "index", None) is not None else _torch.cuda.current_device())
        cached = _LOW_SMEM_CACHE.get(idx)
        if cached is not None:
            return cached
        props = _torch.cuda.get_device_properties(idx)
        optin = getattr(props, "shared_memory_per_block_optin", 0) or getattr(
            props, "shared_memory_per_block", 0
        )
        res = 0 < int(optin) < 98_304
        _LOW_SMEM_CACHE[idx] = res
        return res
    except Exception:
        return False

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only envs without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

# ---------------------------------------------------------------------------
# Exact N(0, 1) Lloyd-Max optimal Gaussian quantizer constants
# (Max 1960 / TurboQuant ICLR 2026; symmetric around 0 -> stored as sign + mag)
# ---------------------------------------------------------------------------

# 2-bit (4 levels, MSE = 0.117482, SNR = 9.30 dB)
_LM2_POS_CENTROIDS = (0.45278003, 1.51041761)
_LM2_POS_BOUNDS = (0.98159882,)

# 3-bit (8 levels, MSE = 0.034548, SNR = 14.62 dB)
_LM3_POS_CENTROIDS = (0.24509418, 0.75600528, 1.34390928, 2.15194570)
_LM3_POS_BOUNDS = (0.50054973, 1.04995728, 1.74792749)

# 4-bit (16 levels, MSE = 0.009501, SNR = 20.22 dB)
_LM4_POS_CENTROIDS = (
    0.12839503,
    0.38804830,
    0.65675912,
    0.94234046,
    1.25623121,
    1.61804640,
    2.06901724,
    2.73258958,
)
_LM4_POS_BOUNDS = (
    0.25822167,
    0.52240371,
    0.79954979,
    1.09928584,
    1.43713880,
    1.84353182,
    2.40080341,
)

# Mode IDs compiled into Triton kernels as tl.constexpr
MODE_BF16 = 0
MODE_FP8 = 1
MODE_K8V8 = 2
MODE_K8V4 = 3
MODE_TQ4 = 4
MODE_TQ35 = 5
MODE_TQ3 = 6
MODE_K4V2 = 7
MODE_TQ25 = 8

CANONICAL_MODES = (
    "bf16",
    "fp8",
    "k8v8",
    "k8v4",
    "tq4",
    "tq35",
    "tq3",
    "k4v2",
    "tq25",
)

CUSTOM_PACKED_MODES = frozenset(("k8v8", "k8v4", "tq4", "tq35", "tq3", "k4v2", "tq25"))

_MODE_ALIASES: dict[str, str] = {
    "": "bf16",
    "auto": "bf16",
    "none": "bf16",
    "off": "bf16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "bf16",
    "float16": "bf16",
    "half": "bf16",
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "fp8_e4m3fn": "fp8",
    "e4m3": "fp8",
    "qsa_fp8": "fp8",
    "k8v8": "k8v8",
    "qsa_k8v8": "k8v8",
    "int8": "k8v8",
    "i8": "k8v8",
    "kv8": "k8v8",
    "q8_0": "k8v8",
    "k8v4": "k8v4",
    "qsa_k8v4": "k8v4",
    "turboquant_k8v4": "k8v4",
    "tq_k8v4": "k8v4",
    "tq4": "tq4",
    "qsa_tq4": "tq4",
    "turboquant_4": "tq4",
    "turboquant_4bit": "tq4",
    "turboquant_4bit_nc": "tq4",
    "turbo4": "tq4",
    "k4v4": "tq4",
    "tq35": "tq35",
    "qsa_tq35": "tq35",
    "tq3.5": "tq35",
    "turboquant_35": "tq35",
    "turboquant_35bit": "tq35",
    "turboquant_3.5": "tq35",
    "turbo35": "tq35",
    "k4_qjl_v3": "tq35",
    "tq3": "tq3",
    "qsa_tq3": "tq3",
    "turboquant_3": "tq3",
    "turboquant_3bit": "tq3",
    "turboquant_3bit_nc": "tq3",
    "turbo3": "tq3",
    "k3v3": "tq3",
    "k4v2": "k4v2",
    "qsa_k4v2": "k4v2",
    "asym_k4v2": "k4v2",
    "tq25": "tq25",
    "qsa_tq25": "tq25",
    "tq2.5": "tq25",
    "turboquant_25": "tq25",
    "turboquant_25bit": "tq25",
    "turboquant_2.5": "tq25",
    "turbo25": "tq25",
    "k3v2": "tq25",
}

_MODE_SPECS: dict[str, tuple[int, int, int, bool]] = {
    # mode: (mode_id, k_bits, v_bits, has_qjl)
    "bf16": (MODE_BF16, 16, 16, False),
    "fp8": (MODE_FP8, 8, 8, False),
    "k8v8": (MODE_K8V8, 8, 8, False),
    "k8v4": (MODE_K8V4, 8, 4, False),
    "tq4": (MODE_TQ4, 4, 4, False),
    "tq35": (MODE_TQ35, 3, 3, True),
    "tq3": (MODE_TQ3, 3, 3, False),
    "k4v2": (MODE_K4V2, 4, 2, False),
    "tq25": (MODE_TQ25, 2, 2, True),
}


def normalize_qsa_kv_mode(raw: str | None) -> str:
    """Normalize a mode string or alias into one of `CANONICAL_MODES`."""
    if raw is None:
        return "bf16"
    key = raw.strip().lower().replace("-", "_")
    if key in _MODE_ALIASES:
        return _MODE_ALIASES[key]
    raise ValueError(
        f"Unsupported Qwen4 QSA KV mode {raw!r}; expected one of {CANONICAL_MODES}"
    )


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _parse_nonneg_int_env(name: str, default: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    val = int(raw)
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


@dataclass(frozen=True)
class QSAKVQuantConfig:
    """Physical layout and quantization parameters for one QSA KV mode."""

    mode: str
    mode_id: int
    head_dim: int
    k_bits: int
    v_bits: int
    has_qjl: bool
    k_mse_bytes: int
    k_qjl_bytes: int
    v_bytes: int
    meta_bytes: int
    sink_tokens: int = 0
    recent_tokens: int = 0

    @property
    def k_bytes(self) -> int:
        return self.k_mse_bytes + self.k_qjl_bytes

    @property
    def slot_bytes(self) -> int:
        return self.k_bytes + self.v_bytes + self.meta_bytes

    @property
    def k_qjl_offset(self) -> int:
        return self.k_mse_bytes

    @property
    def v_offset(self) -> int:
        return self.k_bytes

    @property
    def meta_offset(self) -> int:
        return self.k_bytes + self.v_bytes

    @property
    def meta_word_offset(self) -> int:
        return self.meta_offset // 4

    @property
    def is_bf16(self) -> bool:
        return self.mode == "bf16"

    @property
    def is_fp8(self) -> bool:
        return self.mode == "fp8"

    @property
    def is_custom_packed(self) -> bool:
        return self.mode in CUSTOM_PACKED_MODES

    @property
    def compression_ratio(self) -> float:
        bf16_bytes = 2 * self.head_dim * 2
        return bf16_bytes / float(self.slot_bytes)

    @property
    def uses_shadow_cache(self) -> bool:
        return self.is_custom_packed and (self.sink_tokens > 0 or self.recent_tokens > 0)


def build_qsa_kv_config(
    mode: str | None = None,
    *,
    head_dim: int = 256,
    sink_tokens: int | None = None,
    recent_tokens: int | None = None,
) -> QSAKVQuantConfig:
    """Construct a `QSAKVQuantConfig` for `mode` and `head_dim`."""
    if head_dim < 64 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"QSA KV quant requires power-of-2 head_dim >= 64, got {head_dim}")
    canon = normalize_qsa_kv_mode(mode)
    mode_id, k_bits, v_bits, has_qjl = _MODE_SPECS[canon]

    if canon == "bf16":
        k_mse_bytes = head_dim * 2
        k_qjl_bytes = 0
        v_bytes = head_dim * 2
        meta_bytes = 0
    elif canon == "fp8":
        k_mse_bytes = head_dim
        k_qjl_bytes = 0
        v_bytes = head_dim
        meta_bytes = 0
    else:
        k_mse_bytes = (head_dim * k_bits) // 8
        k_qjl_bytes = (head_dim // 8) if has_qjl else 0
        v_bytes = (head_dim * v_bits) // 8
        meta_bytes = 16  # 4 x float32: (k_scale, v_scale, qjl_scale, pad)

    slot_bytes = k_mse_bytes + k_qjl_bytes + v_bytes + meta_bytes
    if slot_bytes % 16 != 0:
        raise ValueError(
            f"Packed slot_bytes ({slot_bytes}) must be 16-byte aligned for mode={canon}, head_dim={head_dim}"
        )

    s_tok = _parse_nonneg_int_env("KAILLM_QWEN4_KV_SINK_TOKENS", 0) if sink_tokens is None else int(sink_tokens)
    r_tok = _parse_nonneg_int_env("KAILLM_QWEN4_KV_RECENT_TOKENS", 0) if recent_tokens is None else int(recent_tokens)
    if s_tok < 0 or r_tok < 0:
        raise ValueError(f"sink_tokens ({s_tok}) and recent_tokens ({r_tok}) must be >= 0")

    return QSAKVQuantConfig(
        mode=canon,
        mode_id=mode_id,
        head_dim=head_dim,
        k_bits=k_bits,
        v_bits=v_bits,
        has_qjl=has_qjl,
        k_mse_bytes=k_mse_bytes,
        k_qjl_bytes=k_qjl_bytes,
        v_bytes=v_bytes,
        meta_bytes=meta_bytes,
        sink_tokens=s_tok,
        recent_tokens=r_tok,
    )


def qsa_kv_config_from_env(
    *,
    cache_dtype: str | None = None,
    head_dim: int = 256,
) -> QSAKVQuantConfig:
    """Resolve active QSA KV config from `KAILLM_QWEN4_KV_MODE` (or fallback `cache_dtype`)."""
    env_mode = os.environ.get("KAILLM_QWEN4_KV_MODE", "").strip()
    raw = env_mode if env_mode else (cache_dtype or "bf16")
    return build_qsa_kv_config(raw, head_dim=head_dim)


_QSA_LAYER_TYPE_NAMES = ("qwen_sparse_attention", "indexed_attention", "full_attention")


def qsa_edge_layer_ids(config: Any, edge_layers: int = 1) -> frozenset[int]:
    """Return the first `edge_layers` and last `edge_layers` backbone QSA layer indices.

    Identifies QSA attention layers from `config.layer_types` (matching `Qwen4Exp`
    `_QSA_LAYER_TYPES`), falling back to `full_attention_interval` / `num_hidden_layers`.
    """
    n_edge = int(edge_layers)
    if n_edge <= 0:
        return frozenset()
    layer_types = getattr(config, "layer_types", None) if config is not None else None
    if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        qsa_ids = [idx for idx, lt in enumerate(layer_types) if lt in _QSA_LAYER_TYPE_NAMES]
        if not qsa_ids:
            qsa_ids = [idx for idx, lt in enumerate(layer_types) if str(lt) != "linear_attention"]
    else:
        num_layers = (
            int(getattr(config, "num_hidden_layers", 40) or 40) if config is not None else 40
        )
        interval = max(
            1,
            int(getattr(config, "full_attention_interval", 4) or 4) if config is not None else 4,
        )
        qsa_ids = [idx for idx in range(num_layers) if (idx + 1) % interval == 0]
    if not qsa_ids:
        return frozenset()
    if n_edge * 2 >= len(qsa_ids):
        return frozenset(qsa_ids)
    return frozenset(qsa_ids[:n_edge] + qsa_ids[-n_edge:])


def qsa_kv_config_for_layer(
    config: Any = None,
    *,
    layer_id: int | None = None,
    prefix: str = "",
    cache_dtype: str | None = None,
    head_dim: int = 256,
) -> QSAKVQuantConfig:
    """Resolve per-layer QSA KV config supporting layer-adaptive mixed precision (PM-KVQ/KVTuner).

    Env controls:
      - `KAILLM_QWEN4_KV_MODE`: base QSA KV mode for all QSA layers (fallback: `cache_dtype`).
      - `KAILLM_QWEN4_KV_EDGE_MODE`: optional higher-precision KV mode (e.g. `k4v2`, `tq4`,
        `k8v4`, `bf16`) for the first & last backbone QSA layers.
      - `KAILLM_QWEN4_KV_EDGE_LAYERS`: leading & trailing QSA layer count protected by
        `KAILLM_QWEN4_KV_EDGE_MODE` (default `1` -> layers `3` & `39` on 40L Qwen4).
      - `KAILLM_QWEN4_MTP_KV_MODE`: optional KV mode override for MTP's QSA layer.
    """
    is_mtp = bool(prefix) and (prefix.startswith("mtp.") or ".mtp." in prefix)
    if is_mtp:
        mtp_mode = os.environ.get("KAILLM_QWEN4_MTP_KV_MODE", "").strip()
        if mtp_mode:
            return build_qsa_kv_config(mtp_mode, head_dim=head_dim)
        return qsa_kv_config_from_env(cache_dtype=cache_dtype, head_dim=head_dim)

    edge_mode = os.environ.get("KAILLM_QWEN4_KV_EDGE_MODE", "").strip()
    if edge_mode and layer_id is not None:
        edge_layers = _parse_nonneg_int_env("KAILLM_QWEN4_KV_EDGE_LAYERS", 1)
        if edge_layers > 0 and int(layer_id) in qsa_edge_layer_ids(config, edge_layers):
            return build_qsa_kv_config(edge_mode, head_dim=head_dim)
    return qsa_kv_config_from_env(cache_dtype=cache_dtype, head_dim=head_dim)


def qsa_kv_slot_bytes(mode: str, head_dim: int = 256) -> int:
    """Return packed bytes per `(token, kv_head)` slot for VRAM budgeting."""
    return build_qsa_kv_config(mode, head_dim=head_dim, sink_tokens=0, recent_tokens=0).slot_bytes


# ---------------------------------------------------------------------------
# Per-layer deterministic rotation signs & optional shadow BF16 cache
# ---------------------------------------------------------------------------


def make_rademacher_signs(head_dim: int, seed: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Deterministic `±1.0` float32 Rademacher sign vector of shape `(head_dim,)`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)
    bits = torch.randint(0, 2, (head_dim,), generator=gen, dtype=torch.int8, device="cpu")
    signs = bits.to(torch.float32) * 2.0 - 1.0
    return signs.to(device=device)


class QSAKVShadowCache:
    """CUDA-graph-safe tag-verified rotated-BF16 shadow cache for sink & recent tokens.

    Partitioned into:
      - `[0, sink_cap)`: sink tokens (`logical_pos < sink_tokens`), never evicted by recent writes
      - `[sink_cap, sink_cap + recent_cap)`: recent tokens (`logical_pos >= seq_len - recent_tokens`)

    Every lookup checks BOTH `(physical_slot == slot_tags[kv_head, bucket])` AND
    `(cur_fp == fp_tags[kv_head, bucket])` where `cur_fp = k_meta_i32 ^ v_meta_i32`.
    If a block is evicted, reallocated, copied, or prefix-reused, any tag mismatch
    silently falls back to the valid quantized KV stored in `kv_cache`.
    """

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        sink_tokens: int,
        recent_tokens: int,
        max_num_seqs: int,
        device: torch.device,
    ) -> None:
        eff_seqs = max(1, min(int(max_num_seqs), 32))
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)
        self.sink_cap = _next_pow2(max(eff_seqs * self.sink_tokens * 2, 64)) if self.sink_tokens > 0 else 0
        self.recent_cap = _next_pow2(max(eff_seqs * self.recent_tokens * 2, 64)) if self.recent_tokens > 0 else 0
        self.total_cap = self.sink_cap + self.recent_cap
        self.slot_tags = torch.full((self.num_kv_heads, self.total_cap), -1, dtype=torch.int64, device=device)
        self.fp_tags = torch.zeros((self.num_kv_heads, self.total_cap), dtype=torch.int32, device=device)
        self.bucket_locks = torch.zeros((self.num_kv_heads, self.total_cap), dtype=torch.int32, device=device)
        self.k_rot = torch.zeros((self.num_kv_heads, self.total_cap, self.head_dim), dtype=torch.bfloat16, device=device)
        self.v_rot = torch.zeros((self.num_kv_heads, self.total_cap, self.head_dim), dtype=torch.bfloat16, device=device)

    def reset(self) -> None:
        self.slot_tags.fill_(-1)
        self.fp_tags.zero_()
        self.bucket_locks.zero_()


class QSAKVLayerState:
    """Per-QSA-layer quantization state (rotation signs + optional shadow cache)."""

    def __init__(
        self,
        config: QSAKVQuantConfig,
        layer_id: int,
        num_kv_heads: int,
        max_num_seqs: int = 8,
        device: torch.device | str | None = None,
    ) -> None:
        self.config = config
        self.layer_id = int(layer_id)
        self.num_kv_heads = int(num_kv_heads)
        self.max_num_seqs = int(max_num_seqs)
        self._s_rot_cpu = make_rademacher_signs(config.head_dim, 0x51A4_0001 + self.layer_id * 9973)
        self._s_qjl_cpu = (
            make_rademacher_signs(config.head_dim, 0x51A4_7777 + self.layer_id * 16381)
            if config.has_qjl
            else None
        )
        self._device: torch.device | None = None
        self.s_rot: torch.Tensor | None = None
        self.s_qjl: torch.Tensor | None = None
        self.shadow: QSAKVShadowCache | None = None
        if device is not None:
            self.ensure_device(torch.device(device))

    def ensure_device(self, device: torch.device) -> None:
        if self._device == device and self.s_rot is not None:
            return
        self._device = device
        self.s_rot = self._s_rot_cpu.to(device=device, non_blocking=(device.type == "cuda"))
        self.s_qjl = (
            self._s_qjl_cpu.to(device=device, non_blocking=(device.type == "cuda"))
            if self._s_qjl_cpu is not None
            else None
        )
        if self.config.uses_shadow_cache:
            self.shadow = QSAKVShadowCache(
                num_kv_heads=self.num_kv_heads,
                head_dim=self.config.head_dim,
                sink_tokens=self.config.sink_tokens,
                recent_tokens=self.config.recent_tokens,
                max_num_seqs=self.max_num_seqs,
                device=device,
            )
        else:
            self.shadow = None


# ---------------------------------------------------------------------------
# Pure-PyTorch reference implementation (exact bit-for-bit match with Triton)
# ---------------------------------------------------------------------------


def fwht_ortho_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal natural-order Walsh-Hadamard transform along last dim (`D = 2^k`)."""
    d = x.shape[-1]
    if d < 2 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dim, got {d}")
    steps = d.bit_length() - 1
    y = x.reshape(-1, d).to(torch.float32)
    half = d // 2
    for _ in range(steps):
        p = y.reshape(-1, half, 2)
        a = p[..., 0]
        b = p[..., 1]
        y = torch.cat((a + b, a - b), dim=-1)
    return (y * (d ** -0.5)).reshape(x.shape)


def _pack_bitplane_torch(bits: torch.Tensor) -> torch.Tensor:
    """Pack `[..., D]` binary `{0, 1}` tensor into `[..., D // 8]` uint8 bitplane."""
    d = bits.shape[-1]
    nbytes = d // 8
    b8 = bits.to(torch.int32).reshape(*bits.shape[:-1], 8, nbytes)
    shifts = torch.arange(8, device=bits.device, dtype=torch.int32).view(*([1] * (bits.ndim - 1)), 8, 1)
    return (b8 << shifts).sum(dim=-2).to(torch.uint8)


def _unpack_bitplane_torch(packed: torch.Tensor) -> torch.Tensor:
    """Unpack `[..., D // 8]` uint8 bitplane into `[..., D]` int32 `{0, 1}` tensor."""
    nbytes = packed.shape[-1]
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32).view(*([1] * (packed.ndim - 1)), 8, 1)
    bits = (packed.to(torch.int32).unsqueeze(-2) >> shifts) & 1
    return bits.reshape(*packed.shape[:-1], nbytes * 8)


def _quant_lloyd_max_torch(u: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize unit-variance `u` into `(code, recon)` using exact N(0, 1) Lloyd-Max centroids."""
    sign = (u >= 0.0).to(torch.int32)
    a = u.abs()
    if bits == 2:
        mag = (a >= _LM2_POS_BOUNDS[0]).to(torch.int32)
        c_pos = torch.where(mag != 0, _LM2_POS_CENTROIDS[1], _LM2_POS_CENTROIDS[0])
        code = (sign << 1) | mag
    elif bits == 3:
        mag = (
            (a >= _LM3_POS_BOUNDS[0]).to(torch.int32)
            + (a >= _LM3_POS_BOUNDS[1]).to(torch.int32)
            + (a >= _LM3_POS_BOUNDS[2]).to(torch.int32)
        )
        c_table = u.new_tensor(_LM3_POS_CENTROIDS)
        c_pos = c_table[mag]
        code = (sign << 2) | mag
    elif bits == 4:
        mag = torch.zeros_like(sign)
        for b in _LM4_POS_BOUNDS:
            mag = mag + (a >= b).to(torch.int32)
        c_table = u.new_tensor(_LM4_POS_CENTROIDS)
        c_pos = c_table[mag]
        code = (sign << 3) | mag
    else:
        raise ValueError(f"Unsupported Lloyd-Max bitwidth: {bits}")
    recon = torch.where(sign != 0, c_pos, -c_pos)
    return code, recon


def _dequant_lloyd_max_torch(code: torch.Tensor, bits: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize signed-magnitude Lloyd-Max codes back to unit-variance centroids."""
    sign = (code >> (bits - 1)) & 1
    mag = code & ((1 << (bits - 1)) - 1)
    if bits == 2:
        c_table = torch.tensor(_LM2_POS_CENTROIDS, device=code.device, dtype=dtype)
    elif bits == 3:
        c_table = torch.tensor(_LM3_POS_CENTROIDS, device=code.device, dtype=dtype)
    elif bits == 4:
        c_table = torch.tensor(_LM4_POS_CENTROIDS, device=code.device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported Lloyd-Max bitwidth: {bits}")
    c_pos = c_table[mag.long()]
    return torch.where(sign != 0, c_pos, -c_pos)


def _pack_vector_torch(x_rot: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and pack rotated vector `x_rot` `[..., D]` -> `(packed_u8, scale_f32, recon_rot_f32)`."""
    d = x_rot.shape[-1]
    if bits == 8:
        absmax = x_rot.abs().amax(dim=-1)
        scale = torch.where(absmax > 0.0, absmax / 127.0, torch.zeros_like(absmax))
        inv = torch.where(scale > 0.0, 1.0 / scale.clamp_min(1e-30), torch.zeros_like(scale))
        q = torch.floor(x_rot * inv.unsqueeze(-1) + 0.5).clamp(-127.0, 127.0)
        packed = (q.to(torch.int32) + 128).to(torch.uint8)
        recon = q * scale.unsqueeze(-1)
        return packed, scale, recon

    rms = torch.sqrt(x_rot.square().mean(dim=-1))
    scale = torch.where(rms > 0.0, rms, torch.zeros_like(rms))
    inv = torch.where(scale > 0.0, 1.0 / scale.clamp_min(1e-30), torch.zeros_like(scale))
    u = x_rot * inv.unsqueeze(-1)
    code, c_recon = _quant_lloyd_max_torch(u, bits)
    recon = c_recon * scale.unsqueeze(-1)
    if bits == 4:
        half = d // 2
        lo = code[..., :half] & 0x0F
        hi = code[..., half:] & 0x0F
        packed = (lo | (hi << 4)).to(torch.uint8)
    elif bits in (2, 3):
        planes = [_pack_bitplane_torch((code >> b) & 1) for b in range(bits)]
        packed = torch.cat(planes, dim=-1)
    else:
        raise ValueError(f"Unsupported bits: {bits}")
    return packed, scale, recon


def _unpack_vector_torch(packed: torch.Tensor, bits: int, head_dim: int) -> torch.Tensor:
    """Unpack `[..., bytes]` uint8 payload into unscaled `[..., D]` float32 values."""
    if bits == 8:
        return packed.to(torch.float32) - 128.0
    if bits == 4:
        lo = (packed & 0x0F).to(torch.int32)
        hi = ((packed >> 4) & 0x0F).to(torch.int32)
        code = torch.cat((lo, hi), dim=-1)
        return _dequant_lloyd_max_torch(code, 4, dtype=torch.float32)
    if bits in (2, 3):
        nbytes = head_dim // 8
        code = torch.zeros((*packed.shape[:-1], head_dim), device=packed.device, dtype=torch.int32)
        for b in range(bits):
            plane = packed[..., b * nbytes : (b + 1) * nbytes]
            code = code | (_unpack_bitplane_torch(plane) << b)
        return _dequant_lloyd_max_torch(code, bits, dtype=torch.float32)
    raise ValueError(f"Unsupported bits: {bits}")


def _float32_to_int32_bits_torch(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().to(torch.float32).view(torch.int32)


def qsa_kv_quant_store_ref(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    state: QSAKVLayerState,
    *,
    logical_positions: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
) -> None:
    """Pure-PyTorch reference store into paged `uint8` `kv_cache` `[B, H_kv, N, slot_bytes]`."""
    cfg = state.config
    state.ensure_device(key.device)
    assert state.s_rot is not None
    num_tokens = min(int(key.shape[0]), int(slot_mapping.shape[0]))
    if num_tokens == 0:
        return

    # [B, N, H_kv, slot_bytes]
    cache_view = kv_cache.transpose(1, 2)
    num_blocks, page_size, num_kv_heads, slot_bytes = cache_view.shape
    if slot_bytes != cfg.slot_bytes:
        raise ValueError(f"kv_cache slot_bytes={slot_bytes} != expected {cfg.slot_bytes}")
    total_slots = num_blocks * page_size

    slots = slot_mapping[:num_tokens].to(torch.int64)
    valid_mask = (slots >= 0) & (slots < total_slots)
    if not bool(valid_mask.any()):
        return

    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    v_slots = slots[valid_idx]
    blocks = torch.div(v_slots, page_size, rounding_mode="floor")
    offsets = v_slots.remainder(page_size)

    k_in = key[valid_idx].to(torch.float32)  # [M, H_kv, D]
    v_in = value[valid_idx].to(torch.float32)
    s_rot = state.s_rot.view(1, 1, cfg.head_dim)
    k_rot = fwht_ortho_torch(k_in * s_rot)
    v_rot = fwht_ortho_torch(v_in * s_rot)

    k_packed, k_scale, k_recon = _pack_vector_torch(k_rot, cfg.k_bits)
    v_packed, v_scale, _ = _pack_vector_torch(v_rot, cfg.v_bits)

    if cfg.has_qjl:
        assert state.s_qjl is not None
        res = k_rot - k_recon
        res_norm = torch.linalg.vector_norm(res, dim=-1)
        qjl_scale = res_norm * math.sqrt(math.pi / (2.0 * cfg.head_dim))
        z = fwht_ortho_torch(res * state.s_qjl.view(1, 1, cfg.head_dim))
        qjl_packed = _pack_bitplane_torch(z >= 0.0)
    else:
        qjl_scale = torch.zeros_like(k_scale)
        qjl_packed = None

    meta_f32 = torch.stack((k_scale, v_scale, qjl_scale, torch.zeros_like(k_scale)), dim=-1).contiguous()
    meta_u8 = meta_f32.view(torch.uint8)

    if qjl_packed is not None:
        packed_slot = torch.cat((k_packed, qjl_packed, v_packed, meta_u8), dim=-1)
    else:
        packed_slot = torch.cat((k_packed, v_packed, meta_u8), dim=-1)
    cache_view[blocks, offsets] = packed_slot

    # Optional shadow exact-BF16 write / stale invalidation.
    shadow = state.shadow
    if shadow is not None and logical_positions is not None:
        lpos = logical_positions[valid_idx].to(torch.int64)
        if token_to_req is not None and seq_lens is not None and seq_lens.numel() > 0:
            reqs = token_to_req[valid_idx].to(torch.int64).clamp(0, seq_lens.shape[0] - 1)
            rlen = seq_lens[reqs].to(torch.int64)
        else:
            rlen = lpos + 1

        k_bits_i32 = _float32_to_int32_bits_torch(k_scale)
        v_bits_i32 = _float32_to_int32_bits_torch(v_scale)
        cur_fp = k_bits_i32 ^ v_bits_i32  # [M, H_kv]
        k_rot_bf16 = k_rot.to(torch.bfloat16)
        v_rot_bf16 = v_rot.to(torch.bfloat16)

        for i in range(v_slots.shape[0]):
            s_id = int(v_slots[i].item())
            lp = int(lpos[i].item())
            rl = int(rlen[i].item())
            is_sink = shadow.sink_cap > 0 and 0 <= lp < shadow.sink_tokens
            is_recent = shadow.recent_cap > 0 and (not is_sink) and lp >= 0 and lp >= rl - shadow.recent_tokens
            for h in range(num_kv_heads):
                if is_sink:
                    b = s_id & (shadow.sink_cap - 1)
                    shadow.slot_tags[h, b] = s_id
                    shadow.fp_tags[h, b] = cur_fp[i, h]
                    shadow.k_rot[h, b] = k_rot_bf16[i, h]
                    shadow.v_rot[h, b] = v_rot_bf16[i, h]
                elif is_recent:
                    b = shadow.sink_cap + (s_id & (shadow.recent_cap - 1))
                    shadow.slot_tags[h, b] = s_id
                    shadow.fp_tags[h, b] = cur_fp[i, h]
                    shadow.k_rot[h, b] = k_rot_bf16[i, h]
                    shadow.v_rot[h, b] = v_rot_bf16[i, h]
                else:
                    if shadow.sink_cap > 0:
                        bs = s_id & (shadow.sink_cap - 1)
                        if int(shadow.slot_tags[h, bs].item()) == s_id:
                            shadow.slot_tags[h, bs] = -1
                    if shadow.recent_cap > 0:
                        br = shadow.sink_cap + (s_id & (shadow.recent_cap - 1))
                        if int(shadow.slot_tags[h, br].item()) == s_id:
                            shadow.slot_tags[h, br] = -1


def qsa_kv_quant_attention_ref(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    state: QSAKVLayerState,
    *,
    output: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    query_pre_rotated: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch reference sparse paged GQA over quantized `uint8` `kv_cache`."""
    cfg = state.config
    state.ensure_device(query.device)
    assert state.s_rot is not None
    if output is None:
        output = torch.empty_like(query)
    num_rows, num_q_heads, head_dim = query.shape
    if num_rows == 0:
        return output

    cache_view = kv_cache.transpose(1, 2)  # [B, N, H_kv, slot_bytes]
    num_blocks, page_size, num_kv_heads, slot_bytes = cache_view.shape
    if slot_bytes != cfg.slot_bytes or head_dim != cfg.head_dim:
        raise ValueError(
            f"Shape mismatch: head_dim={head_dim} (cfg {cfg.head_dim}), slot_bytes={slot_bytes} (cfg {cfg.slot_bytes})"
        )
    group_size = num_q_heads // num_kv_heads
    selection_width = logical_indices.shape[1] - 1
    scale_attn = head_dim ** -0.5

    s_rot = state.s_rot
    if query_pre_rotated:
        q_rot = query.to(torch.float32)
    else:
        q_rot = fwht_ortho_torch(query.to(torch.float32) * s_rot.view(1, 1, head_dim))
    q_qjl = (
        fwht_ortho_torch(q_rot * state.s_qjl.view(1, 1, head_dim))
        if (cfg.has_qjl and state.s_qjl is not None)
        else None
    )

    shadow = state.shadow
    num_reqs, table_width = block_table.shape
    out_rot = torch.zeros((num_rows, num_q_heads, head_dim), dtype=torch.float32, device=query.device)

    for r in range(num_rows):
        req = int(token_to_req[r].item())
        valid_count = min(int(logical_indices[r, selection_width].item()), selection_width)
        if req < 0 or req >= num_reqs or valid_count <= 0:
            continue
        ltok = logical_indices[r, :valid_count].to(torch.int64)
        lpage = torch.div(ltok.clamp_min(0), page_size, rounding_mode="floor")
        poff = ltok.clamp_min(0).remainder(page_size)
        valid = (ltok >= 0) & (lpage < table_width)
        if not bool(valid.any()):
            continue
        safe_lpage = lpage.clamp(0, table_width - 1)
        ppage = block_table[req, safe_lpage].to(torch.int64)
        valid = valid & (ppage >= 0) & (ppage < num_blocks)
        if not bool(valid.any()):
            continue

        ltok_v = ltok[valid]
        ppage_v = ppage[valid]
        poff_v = poff[valid]
        slots_v = ppage_v * page_size + poff_v

        raw_slots = cache_view[ppage_v, poff_v]  # [K, H_kv, slot_bytes]
        meta_f32 = raw_slots[..., cfg.meta_offset : cfg.meta_offset + 16].contiguous().view(torch.float32)
        k_scale = meta_f32[..., 0]  # [K, H_kv]
        v_scale = meta_f32[..., 1]
        qjl_scale = meta_f32[..., 2]
        cur_fp = _float32_to_int32_bits_torch(k_scale) ^ _float32_to_int32_bits_torch(v_scale)

        k_hat = _unpack_vector_torch(raw_slots[..., : cfg.k_mse_bytes], cfg.k_bits, head_dim)
        v_hat = _unpack_vector_torch(
            raw_slots[..., cfg.v_offset : cfg.v_offset + cfg.v_bytes], cfg.v_bits, head_dim
        )
        k_deq = k_hat * k_scale.unsqueeze(-1)
        v_deq = v_hat * v_scale.unsqueeze(-1)

        if cfg.has_qjl:
            qjl_bits = _unpack_bitplane_torch(
                raw_slots[..., cfg.k_qjl_offset : cfg.k_qjl_offset + cfg.k_qjl_bytes]
            )
            qjl_sign = qjl_bits.to(torch.float32) * 2.0 - 1.0  # [K, H_kv, D]
        else:
            qjl_sign = None

        for kv_h in range(num_kv_heads):
            h0 = kv_h * group_size
            h1 = h0 + group_size
            qh_rot = q_rot[r, h0:h1]  # [G, D]
            kh = k_deq[:, kv_h]  # [K, D]
            vh = v_deq[:, kv_h]  # [K, D]
            scores = torch.matmul(qh_rot, kh.transpose(0, 1))  # [G, K]

            if qjl_sign is not None and q_qjl is not None:
                qh_qjl = q_qjl[r, h0:h1]
                qjl_corr = torch.matmul(qh_qjl, qjl_sign[:, kv_h].transpose(0, 1)) * qjl_scale[:, kv_h].unsqueeze(0)
                scores = scores + qjl_corr

            if shadow is not None:
                in_sink = (shadow.sink_cap > 0) & (ltok_v < shadow.sink_tokens)
                use_rec = (shadow.recent_cap > 0) & (~in_sink)
                can_hit = in_sink | use_rec
                if bool(can_hit.any()):
                    bucket = torch.where(
                        in_sink,
                        slots_v & max(shadow.sink_cap - 1, 0),
                        shadow.sink_cap + (slots_v & max(shadow.recent_cap - 1, 0)),
                    )
                    hit = can_hit & (shadow.slot_tags[kv_h, bucket] == slots_v) & (
                        shadow.fp_tags[kv_h, bucket] == cur_fp[:, kv_h]
                    )
                    if bool(hit.any()):
                        hit_idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
                        hb = bucket[hit_idx]
                        k_ex = shadow.k_rot[kv_h, hb].to(torch.float32)
                        v_ex = shadow.v_rot[kv_h, hb].to(torch.float32)
                        scores[:, hit_idx] = torch.matmul(qh_rot, k_ex.transpose(0, 1))
                        vh = vh.clone()
                        vh[hit_idx] = v_ex

            probs = torch.softmax(scores * scale_attn, dim=-1)
            out_rot[r, h0:h1] = torch.matmul(probs, vh)

    out_f32 = fwht_ortho_torch(out_rot) * s_rot.view(1, 1, head_dim)
    out_rounded = out_f32.to(output.dtype)
    if output_gate is not None:
        gate_f32 = output_gate.view_as(output).to(torch.float32)
        out_final = (out_rounded.to(torch.float32) * torch.sigmoid(gate_f32)).to(output.dtype)
    else:
        out_final = out_rounded
    output.copy_(out_final)
    return output


# ---------------------------------------------------------------------------
# Fast Triton kernels (works on BOTH sm_120 RTX 5090 AND sm_86 RTX 3090)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _fwht_1d(x, HEAD_DIM: tl.constexpr, LOG2_D: tl.constexpr, INV_SQRT_D: tl.constexpr):
        HALF: tl.constexpr = HEAD_DIM // 2
        for _ in tl.static_range(LOG2_D):
            a, b = tl.split(tl.reshape(x, (HALF, 2)))
            x = tl.reshape(tl.trans(tl.join(a + b, a - b)), (HEAD_DIM,))
        return x * INV_SQRT_D

    @triton.jit
    def _fwht_2d(
        x,
        ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        LOG2_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
    ):
        HALF: tl.constexpr = HEAD_DIM // 2
        for _ in tl.static_range(LOG2_D):
            a, b = tl.split(tl.reshape(x, (ROWS, HALF, 2)))
            x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (ROWS, HEAD_DIM))
        return x * INV_SQRT_D

    @triton.jit
    def _store_bitplane_1d(dst_ptr, bits_i32, offset: tl.constexpr, HEAD_DIM: tl.constexpr):
        NBYTES: tl.constexpr = HEAD_DIM // 8
        b8 = tl.reshape(bits_i32, (8, NBYTES))
        shifts = tl.arange(0, 8)[:, None]
        packed = tl.sum(b8 << shifts, axis=0).to(tl.uint8)
        tl.store(dst_ptr + offset + tl.arange(0, NBYTES), packed)

    @triton.jit
    def _load_bitplane_2d(
        row_ptrs,
        valid_mask,
        offset: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        NBYTES: tl.constexpr = HEAD_DIM // 8
        b_col = tl.arange(0, NBYTES)
        raw = tl.load(
            row_ptrs[:, None] + offset + b_col[None, :],
            mask=valid_mask[:, None],
            other=0,
        ).to(tl.int32)
        shifts = tl.arange(0, 8)[None, :, None]
        bits = (raw[:, None, :] >> shifts) & 1
        return tl.reshape(bits, (BLOCK_N, HEAD_DIM))

    @triton.jit
    def _quant_lm2_1d(u):
        sign = (u >= 0.0).to(tl.int32)
        a = tl.abs(u)
        mag = (a >= 0.98159882).to(tl.int32)
        c_pos = tl.where(mag != 0, 1.51041761, 0.45278003)
        recon = tl.where(sign != 0, c_pos, -c_pos)
        code = (sign << 1) | mag
        return code, recon

    @triton.jit
    def _dequant_lm2_from_planes(p0, p1):
        c_pos = tl.where(p0 != 0, 1.51041761, 0.45278003)
        return tl.where(p1 != 0, c_pos, -c_pos)

    @triton.jit
    def _quant_lm3_1d(u):
        sign = (u >= 0.0).to(tl.int32)
        a = tl.abs(u)
        mag = (
            (a >= 0.50054973).to(tl.int32)
            + (a >= 1.04995728).to(tl.int32)
            + (a >= 1.74792749).to(tl.int32)
        )
        m0 = tl.where((mag & 1) != 0, 0.75600528, 0.24509418)
        m1 = tl.where((mag & 1) != 0, 2.15194570, 1.34390928)
        c_pos = tl.where((mag & 2) != 0, m1, m0)
        recon = tl.where(sign != 0, c_pos, -c_pos)
        code = (sign << 2) | mag
        return code, recon

    @triton.jit
    def _dequant_lm3_from_planes(p0, p1, p2):
        m0 = tl.where(p0 != 0, 0.75600528, 0.24509418)
        m1 = tl.where(p0 != 0, 2.15194570, 1.34390928)
        c_pos = tl.where(p1 != 0, m1, m0)
        return tl.where(p2 != 0, c_pos, -c_pos)

    @triton.jit
    def _quant_lm4_1d(u):
        sign = (u >= 0.0).to(tl.int32)
        a = tl.abs(u)
        mag = (
            (a >= 0.25822167).to(tl.int32)
            + (a >= 0.52240371).to(tl.int32)
            + (a >= 0.79954979).to(tl.int32)
            + (a >= 1.09928584).to(tl.int32)
            + (a >= 1.43713880).to(tl.int32)
            + (a >= 1.84353182).to(tl.int32)
            + (a >= 2.40080341).to(tl.int32)
        )
        b0 = (mag & 1) != 0
        b1 = (mag & 2) != 0
        b2 = (mag & 4) != 0
        p0 = tl.where(b0, 0.38804830, 0.12839503)
        p1 = tl.where(b0, 0.94234046, 0.65675912)
        p2 = tl.where(b0, 1.61804640, 1.25623121)
        p3 = tl.where(b0, 2.73258958, 2.06901724)
        q0 = tl.where(b1, p1, p0)
        q1 = tl.where(b1, p3, p2)
        c_pos = tl.where(b2, q1, q0)
        recon = tl.where(sign != 0, c_pos, -c_pos)
        code = (sign << 3) | mag
        return code, recon

    @triton.jit
    def _dequant_lm4_from_code(code):
        b0 = (code & 1) != 0
        b1 = (code & 2) != 0
        b2 = (code & 4) != 0
        b3 = (code & 8) != 0
        p0 = tl.where(b0, 0.38804830, 0.12839503)
        p1 = tl.where(b0, 0.94234046, 0.65675912)
        p2 = tl.where(b0, 1.61804640, 1.25623121)
        p3 = tl.where(b0, 2.73258958, 2.06901724)
        q0 = tl.where(b1, p1, p0)
        q1 = tl.where(b1, p3, p2)
        c_pos = tl.where(b2, q1, q0)
        return tl.where(b3, c_pos, -c_pos)

    @triton.jit
    def _store_nibbles_1d(dst_ptr, code_i32, offset: tl.constexpr, HEAD_DIM: tl.constexpr):
        HALF: tl.constexpr = HEAD_DIM // 2
        # code_i32 [256] -> reshape [2, 128] -> permute [128, 2] -> split (lo, hi)
        lo, hi = tl.split(tl.trans(tl.reshape(code_i32, (2, HALF))))
        packed = ((lo & 0x0F) | ((hi & 0x0F) << 4)).to(tl.uint8)
        tl.store(dst_ptr + offset + tl.arange(0, HALF), packed)

    @triton.jit
    def _load_nibbles_2d(
        row_ptrs,
        valid_mask,
        offset: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        HALF: tl.constexpr = HEAD_DIM // 2
        b_col = tl.arange(0, HALF)
        raw = tl.load(
            row_ptrs[:, None] + offset + b_col[None, :],
            mask=valid_mask[:, None],
            other=0,
        ).to(tl.int32)
        lo = raw & 0x0F
        hi = (raw >> 4) & 0x0F
        return tl.reshape(tl.permute(tl.join(lo, hi), (0, 2, 1)), (BLOCK_N, HEAD_DIM))

    @triton.jit
    def _unpack_field_2d(
        row_ptrs,
        valid_mask,
        offset: tl.constexpr,
        BITS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        NBYTES: tl.constexpr = HEAD_DIM // 8
        if BITS == 8:
            dims = tl.arange(0, HEAD_DIM)
            raw = tl.load(
                row_ptrs[:, None] + offset + dims[None, :],
                mask=valid_mask[:, None],
                other=128,
            )
            return (raw.to(tl.float32) - 128.0).to(tl.float16)
        elif BITS == 4:
            code = _load_nibbles_2d(row_ptrs, valid_mask, offset, BLOCK_N, HEAD_DIM)
            return _dequant_lm4_from_code(code).to(tl.float16)
        elif BITS == 3:
            p0 = _load_bitplane_2d(row_ptrs, valid_mask, offset, BLOCK_N, HEAD_DIM)
            p1 = _load_bitplane_2d(row_ptrs, valid_mask, offset + NBYTES, BLOCK_N, HEAD_DIM)
            p2 = _load_bitplane_2d(row_ptrs, valid_mask, offset + 2 * NBYTES, BLOCK_N, HEAD_DIM)
            return _dequant_lm3_from_planes(p0, p1, p2).to(tl.float16)
        else:  # BITS == 2
            p0 = _load_bitplane_2d(row_ptrs, valid_mask, offset, BLOCK_N, HEAD_DIM)
            p1 = _load_bitplane_2d(row_ptrs, valid_mask, offset + NBYTES, BLOCK_N, HEAD_DIM)
            return _dequant_lm2_from_planes(p0, p1).to(tl.float16)

    @triton.jit
    def _quant_store_kv_1d(
        k_in,
        v_in,
        tok,
        kv_h,
        slot,
        kv_u8_ptr,
        kv_f32_ptr,
        s_rot_ptr,
        s_qjl_ptr,
        lpos_ptr,
        t2r_ptr,
        seq_lens_ptr,
        sh_slot_ptr,
        sh_fp_ptr,
        sh_lock_ptr,
        sh_k_ptr,
        sh_v_ptr,
        stride_c_block,
        stride_c_tok,
        stride_c_head,
        stride_cf_block,
        stride_cf_tok,
        stride_cf_head,
        stride_sh_tag_h,
        stride_sh_kv_h,
        stride_sh_kv_b,
        num_reqs,
        PAGE_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        LOG2_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        QJL_CONST: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        HAS_QJL: tl.constexpr,
        K_QJL_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        META_WORD_OFF: tl.constexpr,
        USE_SHADOW: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        RECENT_TOKENS: tl.constexpr,
        SINK_CAP: tl.constexpr,
        RECENT_CAP: tl.constexpr,
    ):
        block = slot // PAGE_SIZE
        poff = slot % PAGE_SIZE
        dims = tl.arange(0, HEAD_DIM)
        s_rot = tl.load(s_rot_ptr + dims).to(tl.float32)

        k_rot = _fwht_1d(k_in * s_rot, HEAD_DIM, LOG2_D, INV_SQRT_D)
        v_rot = _fwht_1d(v_in * s_rot, HEAD_DIM, LOG2_D, INV_SQRT_D)

        dst_u8 = kv_u8_ptr + block * stride_c_block + poff * stride_c_tok + kv_h * stride_c_head
        dst_f32 = kv_f32_ptr + block * stride_cf_block + poff * stride_cf_tok + kv_h * stride_cf_head
        NBYTES: tl.constexpr = HEAD_DIM // 8

        # --- Quantize & pack K ---
        if K_BITS == 8:
            k_abs = tl.max(tl.abs(k_rot), axis=0)
            k_scale = tl.where(k_abs > 0.0, k_abs / 127.0, 0.0)
            k_inv = tl.where(k_scale > 0.0, 1.0 / tl.maximum(k_scale, 1.0e-30), 0.0)
            k_q = tl.minimum(tl.maximum(tl.floor(k_rot * k_inv + 0.5), -127.0), 127.0)
            tl.store(dst_u8 + dims, (k_q.to(tl.int32) + 128).to(tl.uint8))
            k_recon = k_q * k_scale
        elif K_BITS == 4:
            k_rms = tl.sqrt(tl.sum(k_rot * k_rot, axis=0) / HEAD_DIM)
            k_scale = k_rms
            k_inv = tl.where(k_scale > 0.0, 1.0 / tl.maximum(k_scale, 1.0e-30), 0.0)
            k_code, k_c = _quant_lm4_1d(k_rot * k_inv)
            _store_nibbles_1d(dst_u8, k_code, 0, HEAD_DIM)
            k_recon = k_c * k_scale
        elif K_BITS == 3:
            k_rms = tl.sqrt(tl.sum(k_rot * k_rot, axis=0) / HEAD_DIM)
            k_scale = k_rms
            k_inv = tl.where(k_scale > 0.0, 1.0 / tl.maximum(k_scale, 1.0e-30), 0.0)
            k_code, k_c = _quant_lm3_1d(k_rot * k_inv)
            _store_bitplane_1d(dst_u8, k_code & 1, 0, HEAD_DIM)
            _store_bitplane_1d(dst_u8, (k_code >> 1) & 1, NBYTES, HEAD_DIM)
            _store_bitplane_1d(dst_u8, (k_code >> 2) & 1, 2 * NBYTES, HEAD_DIM)
            k_recon = k_c * k_scale
        else:  # K_BITS == 2
            k_rms = tl.sqrt(tl.sum(k_rot * k_rot, axis=0) / HEAD_DIM)
            k_scale = k_rms
            k_inv = tl.where(k_scale > 0.0, 1.0 / tl.maximum(k_scale, 1.0e-30), 0.0)
            k_code, k_c = _quant_lm2_1d(k_rot * k_inv)
            _store_bitplane_1d(dst_u8, k_code & 1, 0, HEAD_DIM)
            _store_bitplane_1d(dst_u8, (k_code >> 1) & 1, NBYTES, HEAD_DIM)
            k_recon = k_c * k_scale

        # --- Optional 1-bit QJL residual on K ---
        if HAS_QJL:
            s_qjl = tl.load(s_qjl_ptr + dims).to(tl.float32)
            res = k_rot - k_recon
            res_norm = tl.sqrt(tl.sum(res * res, axis=0))
            qjl_scale = (res_norm * QJL_CONST).to(tl.float32)
            z = _fwht_1d(res * s_qjl, HEAD_DIM, LOG2_D, INV_SQRT_D)
            _store_bitplane_1d(dst_u8, (z >= 0.0).to(tl.int32), K_QJL_OFF, HEAD_DIM)
        else:
            qjl_scale = tl.full((), 0.0, dtype=tl.float32)

        # --- Quantize & pack V ---
        if V_BITS == 8:
            v_abs = tl.max(tl.abs(v_rot), axis=0)
            v_scale = tl.where(v_abs > 0.0, v_abs / 127.0, 0.0)
            v_inv = tl.where(v_scale > 0.0, 1.0 / tl.maximum(v_scale, 1.0e-30), 0.0)
            v_q = tl.minimum(tl.maximum(tl.floor(v_rot * v_inv + 0.5), -127.0), 127.0)
            tl.store(dst_u8 + V_OFF + dims, (v_q.to(tl.int32) + 128).to(tl.uint8))
        elif V_BITS == 4:
            v_rms = tl.sqrt(tl.sum(v_rot * v_rot, axis=0) / HEAD_DIM)
            v_scale = v_rms
            v_inv = tl.where(v_scale > 0.0, 1.0 / tl.maximum(v_scale, 1.0e-30), 0.0)
            v_code, _ = _quant_lm4_1d(v_rot * v_inv)
            _store_nibbles_1d(dst_u8, v_code, V_OFF, HEAD_DIM)
        elif V_BITS == 3:
            v_rms = tl.sqrt(tl.sum(v_rot * v_rot, axis=0) / HEAD_DIM)
            v_scale = v_rms
            v_inv = tl.where(v_scale > 0.0, 1.0 / tl.maximum(v_scale, 1.0e-30), 0.0)
            v_code, _ = _quant_lm3_1d(v_rot * v_inv)
            _store_bitplane_1d(dst_u8, v_code & 1, V_OFF, HEAD_DIM)
            _store_bitplane_1d(dst_u8, (v_code >> 1) & 1, V_OFF + NBYTES, HEAD_DIM)
            _store_bitplane_1d(dst_u8, (v_code >> 2) & 1, V_OFF + 2 * NBYTES, HEAD_DIM)
        else:  # V_BITS == 2
            v_rms = tl.sqrt(tl.sum(v_rot * v_rot, axis=0) / HEAD_DIM)
            v_scale = v_rms
            v_inv = tl.where(v_scale > 0.0, 1.0 / tl.maximum(v_scale, 1.0e-30), 0.0)
            v_code, _ = _quant_lm2_1d(v_rot * v_inv)
            _store_bitplane_1d(dst_u8, v_code & 1, V_OFF, HEAD_DIM)
            _store_bitplane_1d(dst_u8, (v_code >> 1) & 1, V_OFF + NBYTES, HEAD_DIM)

        # --- Store 16-byte metadata header ---
        tl.store(dst_f32 + META_WORD_OFF + 0, k_scale.to(tl.float32))
        tl.store(dst_f32 + META_WORD_OFF + 1, v_scale.to(tl.float32))
        tl.store(dst_f32 + META_WORD_OFF + 2, qjl_scale)
        tl.store(dst_f32 + META_WORD_OFF + 3, tl.full((), 0.0, dtype=tl.float32))

        # --- Optional tag-verified rotated-BF16 shadow write / invalidation ---
        if USE_SHADOW:
            lpos = tl.load(lpos_ptr + tok).to(tl.int64)
            req = tl.load(t2r_ptr + tok).to(tl.int32)
            safe_req = tl.minimum(tl.maximum(req, 0), num_reqs - 1)
            rlen = tl.load(seq_lens_ptr + safe_req).to(tl.int64)
            k_i32 = k_scale.to(tl.float32).to(tl.int32, bitcast=True)
            v_i32 = v_scale.to(tl.float32).to(tl.int32, bitcast=True)
            cur_fp = k_i32 ^ v_i32
            tag_base = kv_h * stride_sh_tag_h
            kv_base = kv_h * stride_sh_kv_h
            neg_one = tl.full((), -1, dtype=tl.int64)
            zero_i32 = tl.full((), 0, dtype=tl.int32)
            one_i32 = tl.full((), 1, dtype=tl.int32)

            if SINK_CAP > 0:
                SINK_MASK: tl.constexpr = SINK_CAP - 1
                bs = (slot & SINK_MASK).to(tl.int64)
                lock_ptr = sh_lock_ptr + tag_base + bs
                if (lpos >= 0) & (lpos < SINK_TOKENS):
                    if tl.atomic_cas(lock_ptr, zero_i32, one_i32, sem="acquire") == 0:
                        tl.store(sh_slot_ptr + tag_base + bs, neg_one)
                        tl.store(sh_fp_ptr + tag_base + bs, cur_fp)
                        tl.store(sh_k_ptr + kv_base + bs * stride_sh_kv_b + dims, k_rot.to(tl.bfloat16))
                        tl.store(sh_v_ptr + kv_base + bs * stride_sh_kv_b + dims, v_rot.to(tl.bfloat16))
                        tl.store(sh_slot_ptr + tag_base + bs, slot)
                        tl.debug_barrier()
                        tl.atomic_xchg(lock_ptr, zero_i32, sem="release")
                else:
                    if tl.load(sh_slot_ptr + tag_base + bs) == slot:
                        if tl.atomic_cas(lock_ptr, zero_i32, one_i32, sem="acquire") == 0:
                            if tl.load(sh_slot_ptr + tag_base + bs) == slot:
                                tl.store(sh_slot_ptr + tag_base + bs, neg_one)
                            tl.debug_barrier()
                            tl.atomic_xchg(lock_ptr, zero_i32, sem="release")

            if RECENT_CAP > 0:
                RECENT_MASK: tl.constexpr = RECENT_CAP - 1
                br = (SINK_CAP + (slot & RECENT_MASK)).to(tl.int64)
                lock_ptr = sh_lock_ptr + tag_base + br
                if SINK_CAP > 0:
                    rec_cond = (lpos >= SINK_TOKENS) & (lpos >= rlen - RECENT_TOKENS)
                else:
                    rec_cond = (lpos >= 0) & (lpos >= rlen - RECENT_TOKENS)
                if rec_cond:
                    if tl.atomic_cas(lock_ptr, zero_i32, one_i32, sem="acquire") == 0:
                        tl.store(sh_slot_ptr + tag_base + br, neg_one)
                        tl.store(sh_fp_ptr + tag_base + br, cur_fp)
                        tl.store(sh_k_ptr + kv_base + br * stride_sh_kv_b + dims, k_rot.to(tl.bfloat16))
                        tl.store(sh_v_ptr + kv_base + br * stride_sh_kv_b + dims, v_rot.to(tl.bfloat16))
                        tl.store(sh_slot_ptr + tag_base + br, slot)
                        tl.debug_barrier()
                        tl.atomic_xchg(lock_ptr, zero_i32, sem="release")
                else:
                    if tl.load(sh_slot_ptr + tag_base + br) == slot:
                        if tl.atomic_cas(lock_ptr, zero_i32, one_i32, sem="acquire") == 0:
                            if tl.load(sh_slot_ptr + tag_base + br) == slot:
                                tl.store(sh_slot_ptr + tag_base + br, neg_one)
                            tl.debug_barrier()
                            tl.atomic_xchg(lock_ptr, zero_i32, sem="release")

    @triton.jit(do_not_specialize=["num_tokens", "num_blocks", "num_reqs"])
    def _qsa_kv_quant_store_kernel(
        key_ptr,
        val_ptr,
        kv_u8_ptr,
        kv_f32_ptr,
        slot_mapping_ptr,
        s_rot_ptr,
        s_qjl_ptr,
        lpos_ptr,
        t2r_ptr,
        seq_lens_ptr,
        sh_slot_ptr,
        sh_fp_ptr,
        sh_lock_ptr,
        sh_k_ptr,
        sh_v_ptr,
        stride_k_tok,
        stride_k_head,
        stride_v_tok,
        stride_v_head,
        stride_c_block,
        stride_c_tok,
        stride_c_head,
        stride_cf_block,
        stride_cf_tok,
        stride_cf_head,
        stride_sh_tag_h,
        stride_sh_kv_h,
        stride_sh_kv_b,
        num_tokens,
        num_blocks,
        num_reqs,
        PAGE_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        LOG2_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        QJL_CONST: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        HAS_QJL: tl.constexpr,
        K_QJL_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        META_WORD_OFF: tl.constexpr,
        USE_SHADOW: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        RECENT_TOKENS: tl.constexpr,
        SINK_CAP: tl.constexpr,
        RECENT_CAP: tl.constexpr,
    ) -> None:
        tok = tl.program_id(0).to(tl.int64)
        kv_h = tl.program_id(1).to(tl.int64)
        if tok >= num_tokens:
            return
        slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
        total_slots = num_blocks.to(tl.int64) * PAGE_SIZE
        if slot < 0 or slot >= total_slots:
            return

        dims = tl.arange(0, HEAD_DIM)
        k_in = tl.load(key_ptr + tok * stride_k_tok + kv_h * stride_k_head + dims).to(tl.float32)
        v_in = tl.load(val_ptr + tok * stride_v_tok + kv_h * stride_v_head + dims).to(tl.float32)
        _quant_store_kv_1d(
            k_in,
            v_in,
            tok,
            kv_h,
            slot,
            kv_u8_ptr,
            kv_f32_ptr,
            s_rot_ptr,
            s_qjl_ptr,
            lpos_ptr,
            t2r_ptr,
            seq_lens_ptr,
            sh_slot_ptr,
            sh_fp_ptr,
            sh_lock_ptr,
            sh_k_ptr,
            sh_v_ptr,
            stride_c_block,
            stride_c_tok,
            stride_c_head,
            stride_cf_block,
            stride_cf_tok,
            stride_cf_head,
            stride_sh_tag_h,
            stride_sh_kv_h,
            stride_sh_kv_b,
            num_reqs,
            PAGE_SIZE=PAGE_SIZE,
            HEAD_DIM=HEAD_DIM,
            LOG2_D=LOG2_D,
            INV_SQRT_D=INV_SQRT_D,
            QJL_CONST=QJL_CONST,
            K_BITS=K_BITS,
            V_BITS=V_BITS,
            HAS_QJL=HAS_QJL,
            K_QJL_OFF=K_QJL_OFF,
            V_OFF=V_OFF,
            META_WORD_OFF=META_WORD_OFF,
            USE_SHADOW=USE_SHADOW,
            SINK_TOKENS=SINK_TOKENS,
            RECENT_TOKENS=RECENT_TOKENS,
            SINK_CAP=SINK_CAP,
            RECENT_CAP=RECENT_CAP,
        )

    @triton.jit
    def _qsa_idx_norm_rope(
        x,
        pos_t,
        pos_h,
        pos_w,
        cos_sin_ptr,
        cos_sin_stride,
        norm_weight_ptr,
        eps,
        IS_MROPE: tl.constexpr,
        MROPE_H: tl.constexpr,
        MROPE_W: tl.constexpr,
    ):
        """Exact Gemma RMSNorm + NeoX RoPE for QSA indexer heads (mirrors vLLM qsa_prepare)."""
        TILE_T: tl.constexpr = x.shape[0]
        TILE_H: tl.constexpr = x.shape[1]
        D: tl.constexpr = x.shape[2]
        ROWS: tl.constexpr = TILE_T * TILE_H
        HALF: tl.constexpr = D // 2
        QUARTER: tl.constexpr = D // 4
        pairs = tl.arange(0, QUARTER)
        if IS_MROPE:
            h_mask = ((pairs % 3) == 1) & (pairs <= 3 * MROPE_H)
            w_mask = ((pairs % 3) == 2) & (pairs <= 3 * MROPE_W)
            t_mask = ~(h_mask | w_mask)
            base = cos_sin_ptr + pairs[None, :]
            pos_rows = (pos_t, pos_h, pos_w)
            axis_masks = (t_mask, h_mask, w_mask)
            cos = tl.zeros((TILE_T, QUARTER), dtype=cos_sin_ptr.dtype.element_ty)
            sin = tl.zeros((TILE_T, QUARTER), dtype=cos_sin_ptr.dtype.element_ty)
            for axis in tl.static_range(3):
                cos += tl.load(
                    base + pos_rows[axis][:, None] * cos_sin_stride,
                    mask=axis_masks[axis][None, :],
                    other=0,
                )
                sin += tl.load(
                    base + pos_rows[axis][:, None] * cos_sin_stride + QUARTER,
                    mask=axis_masks[axis][None, :],
                    other=0,
                )
        else:
            cos = tl.load(cos_sin_ptr + pos_t[:, None] * cos_sin_stride + pairs[None, :])
            sin = tl.load(
                cos_sin_ptr + pos_t[:, None] * cos_sin_stride + QUARTER + pairs[None, :]
            )
        cos = tl.reshape(
            tl.broadcast_to(cos[:, None, :], (TILE_T, TILE_H, QUARTER)),
            (ROWS, QUARTER),
        )
        sin = tl.reshape(
            tl.broadcast_to(sin[:, None, :], (TILE_T, TILE_H, QUARTER)),
            (ROWS, QUARTER),
        )
        x = tl.reshape(x, (ROWS, D)).to(tl.float32)
        weight = tl.load(norm_weight_ptr + tl.arange(0, D)).to(tl.float32) + 1.0
        rrms = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
        y = (x * rrms[:, None] * weight[None, :]).to(cos.dtype)
        rotated, passthrough = tl.split(
            tl.permute(tl.reshape(y, (ROWS, 2, HALF)), (0, 2, 1))
        )
        r0, r1 = tl.split(tl.permute(tl.reshape(rotated, (ROWS, 2, QUARTER)), (0, 2, 1)))
        out0 = r0 * cos - r1 * sin
        out1 = r1 * cos + r0 * sin
        rotated = tl.reshape(tl.permute(tl.join(out0, out1), (0, 2, 1)), (ROWS, HALF))
        result = tl.reshape(tl.permute(tl.join(rotated, passthrough), (0, 2, 1)), (ROWS, D))
        return tl.reshape(result, (TILE_T, TILE_H, D))

    @triton.jit(
        do_not_specialize=[
            "num_tokens",
            "num_state_blocks",
            "num_compressed_blocks",
            "num_k_work",
            "num_main_blocks",
            "num_reqs",
            "fresh_start_tok",
        ]
    )
    def _qsa_prepare_quant_kernel(
        # --- Indexer args (bit-exact with vLLM qsa_prepare) ---
        q_ptr,
        q_stride_token,
        k_ptr,
        k_stride_token,
        pos_ptr,
        pos_stride_axis,
        pos_stride_token,
        cos_sin_ptr,
        q_norm_weight_ptr,
        k_norm_weight_ptr,
        eps,
        q_out_ptr,
        q_out_stride_token,
        q_out_stride_head,
        state_cache_ptr,
        state_cache_stride_block,
        state_cache_stride_token,
        state_slots_ptr,
        state_table_ptr,
        state_table_stride_req,
        query_start_loc_ptr,
        logical_positions_ptr,
        compressed_slots_ptr,
        k_work_metadata_ptr,
        compressed_cache_ptr,
        compressed_cache_stride_block,
        compressed_cache_stride_token,
        num_tokens,
        num_state_blocks,
        num_compressed_blocks,
        num_k_work,
        # --- Main attention & quantized KV cache args ---
        main_qkv_ptr,
        main_qkv_stride_token,
        main_q_norm_weight_ptr,
        main_k_norm_weight_ptr,
        main_eps,
        main_q_out_ptr,
        main_gate_out_ptr,
        main_kv_u8_ptr,
        main_kv_f32_ptr,
        stride_c_block,
        stride_c_tok,
        stride_c_head,
        stride_cf_block,
        stride_cf_tok,
        stride_cf_head,
        main_slots_ptr,
        num_main_blocks,
        s_rot_ptr,
        s_qjl_ptr,
        t2r_ptr,
        seq_lens_ptr,
        sh_slot_ptr,
        sh_fp_ptr,
        sh_lock_ptr,
        sh_k_ptr,
        sh_v_ptr,
        stride_sh_tag_h,
        stride_sh_kv_h,
        stride_sh_kv_b,
        num_reqs,
        fresh_k_out_ptr,
        fresh_start_tok,
        # --- Constexpr specialization ---
        HQ: tl.constexpr,
        D: tl.constexpr,
        TILE_T_Q: tl.constexpr,
        TILE_H_Q: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        STATE_SIZE: tl.constexpr,
        COMP_PAGE_SIZE: tl.constexpr,
        IS_2D_POSITIONS: tl.constexpr,
        IS_K_MROPE: tl.constexpr,
        CACHE_HAS_ROPE_POS: tl.constexpr,
        MROPE_H: tl.constexpr,
        MROPE_W: tl.constexpr,
        MAIN_HQ: tl.constexpr,
        MAIN_HK: tl.constexpr,
        MAIN_D: tl.constexpr,
        MAIN_PAGE_SIZE: tl.constexpr,
        LOG2_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        QJL_CONST: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        HAS_QJL: tl.constexpr,
        K_QJL_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        META_WORD_OFF: tl.constexpr,
        USE_SHADOW: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        RECENT_TOKENS: tl.constexpr,
        SINK_CAP: tl.constexpr,
        RECENT_CAP: tl.constexpr,
        PRE_ROTATE_Q: tl.constexpr,
        SAVE_FRESH_K: tl.constexpr,
        SKIP_INDEXER: tl.constexpr = False,
    ) -> None:
        pid = tl.program_id(0)
        if SKIP_INDEXER:
            run_main = True
            main_pid = pid
        else:
            num_index_work = num_k_work + tl.cdiv(num_tokens, TILE_T_Q) * tl.cdiv(HQ, TILE_H_Q)
            run_main = pid >= num_index_work
            main_pid = pid - num_index_work
        if run_main:
            token = (main_pid // (MAIN_HQ + MAIN_HK)).to(tl.int64)
            head = main_pid % (MAIN_HQ + MAIN_HK)
            HALF: tl.constexpr = D // 4
            ROT_DIM: tl.constexpr = D // 2
            m_dims = tl.arange(0, MAIN_D)
            row = main_qkv_ptr + token * main_qkv_stride_token
            is_k = head >= MAIN_HQ
            kv_head = (head - MAIN_HQ).to(tl.int64)
            if is_k:
                src = row + (2 * MAIN_HQ + kv_head) * MAIN_D
                weight_ptr = main_k_norm_weight_ptr
            else:
                src = row + 2 * head * MAIN_D
                weight_ptr = main_q_norm_weight_ptr

            x = tl.load(src + m_dims).to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / MAIN_D + main_eps)
            w = tl.load(weight_ptr + m_dims).to(tl.float32) + 1.0
            y_bf16 = (x * inv_rms * w).to(tl.bfloat16).to(tl.float32)

            in_rot = m_dims < ROT_DIM
            pair_idx = m_dims % HALF
            partner_dims = tl.where(m_dims < HALF, m_dims + HALF, m_dims - HALF)
            safe_partner = tl.where(in_rot, partner_dims, 0)
            xp = tl.load(src + safe_partner, mask=in_rot, other=0.0).to(tl.float32)
            wp = tl.load(weight_ptr + safe_partner, mask=in_rot, other=0.0).to(tl.float32) + 1.0
            yp = (xp * inv_rms * wp).to(tl.bfloat16).to(tl.float32)

            pos = tl.load(pos_ptr + token * pos_stride_token).to(tl.int64)
            if IS_2D_POSITIONS:
                pos_h = tl.load(pos_ptr + pos_stride_axis + token * pos_stride_token).to(tl.int64)
                pos_w = tl.load(pos_ptr + 2 * pos_stride_axis + token * pos_stride_token).to(tl.int64)
                is_h = (pair_idx % 3 == 1) & (pair_idx < 3 * MROPE_H)
                is_w = (pair_idx % 3 == 2) & (pair_idx < 3 * MROPE_W)
                pos_full = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos))
            else:
                pos_full = tl.full((MAIN_D,), 0, dtype=tl.int64) + pos

            cos_v = tl.load(cos_sin_ptr + pos_full * ROT_DIM + pair_idx, mask=in_rot, other=1.0).to(tl.float32)
            sin_v = tl.load(cos_sin_ptr + pos_full * ROT_DIM + HALF + pair_idx, mask=in_rot, other=0.0).to(tl.float32)
            signed_sin = tl.where(m_dims < HALF, -sin_v, sin_v)
            rot_val = (y_bf16 * cos_v + yp * signed_sin).to(tl.bfloat16).to(tl.float32)
            vec = tl.where(in_rot, rot_val, y_bf16)

            if is_k:
                if SAVE_FRESH_K:
                    if token >= fresh_start_tok:
                        k_out_off = ((token - fresh_start_tok) * MAIN_HK + kv_head) * MAIN_D
                        tl.store(
                            fresh_k_out_ptr + k_out_off + m_dims,
                            vec.to(fresh_k_out_ptr.dtype.element_ty),
                        )
                slot = tl.load(main_slots_ptr + token).to(tl.int64)
                total_main_slots = num_main_blocks.to(tl.int64) * MAIN_PAGE_SIZE
                if slot >= 0 and slot < total_main_slots:
                    v_in = tl.load(src + MAIN_HK * MAIN_D + m_dims).to(tl.bfloat16).to(tl.float32)
                    _quant_store_kv_1d(
                        vec,
                        v_in,
                        token,
                        kv_head,
                        slot,
                        main_kv_u8_ptr,
                        main_kv_f32_ptr,
                        s_rot_ptr,
                        s_qjl_ptr,
                        logical_positions_ptr,
                        t2r_ptr,
                        seq_lens_ptr,
                        sh_slot_ptr,
                        sh_fp_ptr,
                        sh_lock_ptr,
                        sh_k_ptr,
                        sh_v_ptr,
                        stride_c_block,
                        stride_c_tok,
                        stride_c_head,
                        stride_cf_block,
                        stride_cf_tok,
                        stride_cf_head,
                        stride_sh_tag_h,
                        stride_sh_kv_h,
                        stride_sh_kv_b,
                        num_reqs,
                        PAGE_SIZE=MAIN_PAGE_SIZE,
                        HEAD_DIM=MAIN_D,
                        LOG2_D=LOG2_D,
                        INV_SQRT_D=INV_SQRT_D,
                        QJL_CONST=QJL_CONST,
                        K_BITS=K_BITS,
                        V_BITS=V_BITS,
                        HAS_QJL=HAS_QJL,
                        K_QJL_OFF=K_QJL_OFF,
                        V_OFF=V_OFF,
                        META_WORD_OFF=META_WORD_OFF,
                        USE_SHADOW=USE_SHADOW,
                        SINK_TOKENS=SINK_TOKENS,
                        RECENT_TOKENS=RECENT_TOKENS,
                        SINK_CAP=SINK_CAP,
                        RECENT_CAP=RECENT_CAP,
                    )
            else:
                out = (token * MAIN_HQ + head) * MAIN_D
                if PRE_ROTATE_Q:
                    if SAVE_FRESH_K:
                        if token < fresh_start_tok:
                            s_rot = tl.load(s_rot_ptr + m_dims).to(tl.float32)
                            q_out_vec = _fwht_1d(vec * s_rot, MAIN_D, LOG2_D, INV_SQRT_D)
                            tl.store(main_q_out_ptr + out + m_dims, q_out_vec.to(main_q_out_ptr.dtype.element_ty))
                        else:
                            tl.store(main_q_out_ptr + out + m_dims, vec.to(main_q_out_ptr.dtype.element_ty))
                    else:
                        s_rot = tl.load(s_rot_ptr + m_dims).to(tl.float32)
                        q_out_vec = _fwht_1d(vec * s_rot, MAIN_D, LOG2_D, INV_SQRT_D)
                        tl.store(main_q_out_ptr + out + m_dims, q_out_vec.to(main_q_out_ptr.dtype.element_ty))
                else:
                    tl.store(main_q_out_ptr + out + m_dims, vec.to(main_q_out_ptr.dtype.element_ty))
                gate = tl.load(src + MAIN_D + m_dims)
                tl.store(main_gate_out_ptr + out + m_dims, gate)
            return

        if SKIP_INDEXER:
            return

        if pid >= num_k_work:
            q_pid = pid - num_k_work
            num_head_tiles: tl.constexpr = tl.cdiv(HQ, TILE_H_Q)
            token_tile = q_pid // num_head_tiles
            head_tile = q_pid % num_head_tiles
            tokens = (token_tile * TILE_T_Q + tl.arange(0, TILE_T_Q)).to(tl.int64)
            heads = head_tile * TILE_H_Q + tl.arange(0, TILE_H_Q)
            valid_tokens = tokens < num_tokens
            valid_heads = heads < HQ
            dims = tl.arange(0, D)
            mask = valid_tokens[:, None, None] & valid_heads[None, :, None]
            x = tl.load(
                q_ptr
                + tokens[:, None, None] * q_stride_token
                + heads[None, :, None] * D
                + dims[None, None, :],
                mask=mask,
                other=0.0,
            )
            pos_t = tl.load(pos_ptr + tokens * pos_stride_token, mask=valid_tokens, other=0)
            if IS_2D_POSITIONS:
                pos_h = tl.load(
                    pos_ptr + pos_stride_axis + tokens * pos_stride_token,
                    mask=valid_tokens,
                    other=0,
                )
                pos_w = tl.load(
                    pos_ptr + 2 * pos_stride_axis + tokens * pos_stride_token,
                    mask=valid_tokens,
                    other=0,
                )
            else:
                pos_h = pos_t
                pos_w = pos_t
            y = _qsa_idx_norm_rope(
                x,
                pos_t,
                pos_h,
                pos_w,
                cos_sin_ptr,
                D // 2,
                q_norm_weight_ptr,
                eps,
                IS_2D_POSITIONS,
                MROPE_H,
                MROPE_W,
            )
            tl.store(
                q_out_ptr
                + tokens[:, None, None] * q_out_stride_token
                + heads[None, :, None] * q_out_stride_head
                + dims[None, None, :],
                y,
                mask=mask,
            )
            return

        # Indexer K compression + circular raw-K ring update (pid < num_k_work)
        work_metadata = tl.load(k_work_metadata_ptr + pid * 2 + tl.arange(0, 2))
        request, work_in_request = tl.split(work_metadata)
        if request < 0:
            return

        query_start = tl.load(query_start_loc_ptr + request)
        query_end = tl.load(query_start_loc_ptr + request + 1)
        query_len = query_end - query_start
        chunk_end = tl.load(logical_positions_ptr + query_end - 1)
        chunk_start = chunk_end - query_len + 1
        num_groups = (chunk_end + 1) // COMPRESS_RATIO - chunk_start // COMPRESS_RATIO
        dims = tl.arange(0, D)

        if work_in_request < num_groups:
            first_boundary = (
                (chunk_start + COMPRESS_RATIO) // COMPRESS_RATIO
            ) * COMPRESS_RATIO - 1
            end_position = first_boundary + work_in_request * COMPRESS_RATIO
            boundary_token = query_start + end_position - chunk_start
            valid_token = (
                (boundary_token >= query_start)
                & (boundary_token < query_end)
                & (boundary_token < num_tokens)
            )
            compressed_slot = tl.load(
                compressed_slots_ptr + boundary_token,
                mask=valid_token,
                other=-1,
            )
            valid = (
                valid_token
                & (compressed_slot >= 0)
                & (compressed_slot < num_compressed_blocks * COMP_PAGE_SIZE)
            )
            state_block = tl.load(state_table_ptr + request * state_table_stride_req)
            state_block_valid = (state_block >= 0) & (state_block < num_state_blocks)
            safe_state_block = tl.maximum(state_block, 0).to(tl.int64)
            group_offsets = tl.arange(0, COMPRESS_RATIO)
            source_positions = end_position - (COMPRESS_RATIO - 1) + group_offsets
            source_in_chunk = source_positions >= chunk_start
            source_tokens = query_start + source_positions - chunk_start
            source_tokens_valid = (
                (source_tokens >= query_start)
                & (source_tokens < query_end)
                & (source_tokens < num_tokens)
            )
            current_base = (
                k_ptr
                + tl.maximum(source_tokens, 0).to(tl.int64)[:, None] * k_stride_token
            )
            cached_base = (
                state_cache_ptr
                + safe_state_block * state_cache_stride_block
                + (source_positions % STATE_SIZE)[:, None] * state_cache_stride_token
            )
            source_base = tl.where(source_in_chunk[:, None], current_base, cached_base)
            source_base = tl.multiple_of(source_base, (8, 8))
            source_valid = tl.where(
                source_in_chunk, source_tokens_valid, state_block_valid
            )
            source = tl.load(
                source_base + dims[None, :],
                mask=valid & source_valid[:, None],
                other=0.0,
            ).to(tl.float32)
            pooled = (
                (tl.sum(source, axis=0) / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
            )

            first_position = end_position - (COMPRESS_RATIO - 1)
            if CACHE_HAS_ROPE_POS:
                first_in_chunk = first_position >= chunk_start
                first_token = query_start + first_position - chunk_start
                first_token_valid = (
                    (first_token >= query_start)
                    & (first_token < query_end)
                    & (first_token < num_tokens)
                )
                safe_first_token = tl.maximum(first_token, 0)
                load_current_position = first_in_chunk & first_token_valid
                first_pos_t = tl.load(
                    pos_ptr + safe_first_token * pos_stride_token,
                    mask=load_current_position,
                    other=0,
                )
                if IS_2D_POSITIONS:
                    first_pos_h = tl.load(
                        pos_ptr + pos_stride_axis + safe_first_token * pos_stride_token,
                        mask=load_current_position,
                        other=0,
                    )
                    first_pos_w = tl.load(
                        pos_ptr + 2 * pos_stride_axis + safe_first_token * pos_stride_token,
                        mask=load_current_position,
                        other=0,
                    )
                else:
                    first_pos_h = first_pos_t
                    first_pos_w = first_pos_t
                tail = (
                    state_cache_ptr
                    + safe_state_block * state_cache_stride_block
                    + (first_position % STATE_SIZE) * state_cache_stride_token
                    + D
                ).to(tl.pointer_type(tl.int64))
                load_cached_position = ~first_in_chunk & state_block_valid
                cached_pos_t = tl.load(tail, mask=load_cached_position, other=0)
                cached_pos_h = tl.load(tail + 1, mask=load_cached_position, other=0)
                cached_pos_w = tl.load(tail + 2, mask=load_cached_position, other=0)
                pos_t = tl.where(first_in_chunk, first_pos_t.to(tl.int64), cached_pos_t)
                pos_h = tl.where(first_in_chunk, first_pos_h.to(tl.int64), cached_pos_h)
                pos_w = tl.where(first_in_chunk, first_pos_w.to(tl.int64), cached_pos_w)
            else:
                pos_t = first_position
                pos_h = first_position
                pos_w = first_position
            y = _qsa_idx_norm_rope(
                tl.reshape(pooled, (1, 1, D)),
                pos_t + tl.arange(0, 1),
                pos_h + tl.arange(0, 1),
                pos_w + tl.arange(0, 1),
                cos_sin_ptr,
                D // 2,
                k_norm_weight_ptr,
                eps,
                IS_K_MROPE,
                MROPE_H,
                MROPE_W,
            )
            compressed_block = (compressed_slot // COMP_PAGE_SIZE).to(tl.int64)
            compressed_row = compressed_slot % COMP_PAGE_SIZE
            tl.store(
                compressed_cache_ptr
                + compressed_block * compressed_cache_stride_block
                + compressed_row * compressed_cache_stride_token
                + dims,
                tl.reshape(y, (D,)),
                mask=valid,
            )

        if work_in_request == 0:
            tl.debug_barrier()
            num_state_rows = tl.minimum(query_len, STATE_SIZE)
            for state_offset in tl.range(0, num_state_rows):
                token = (query_end - num_state_rows + state_offset).to(tl.int64)
                valid_token = (
                    (token >= query_start) & (token < query_end) & (token < num_tokens)
                )
                slot = tl.load(state_slots_ptr + token, mask=valid_token, other=-1)
                valid_slot = (
                    valid_token & (slot >= 0) & (slot < num_state_blocks * STATE_SIZE)
                )
                safe_slot = tl.maximum(slot, 0)
                state_row = (
                    state_cache_ptr
                    + (safe_slot // STATE_SIZE).to(tl.int64) * state_cache_stride_block
                    + (safe_slot % STATE_SIZE) * state_cache_stride_token
                )
                k = tl.load(
                    k_ptr + tl.maximum(token, 0) * k_stride_token + dims,
                    mask=valid_slot,
                    other=0.0,
                )
                tl.store(state_row + dims, k, mask=valid_slot)
                if CACHE_HAS_ROPE_POS:
                    pos_t = tl.load(
                        pos_ptr + tl.maximum(token, 0) * pos_stride_token,
                        mask=valid_slot,
                        other=0,
                    )
                    if IS_2D_POSITIONS:
                        pos_h = tl.load(
                            pos_ptr + pos_stride_axis + tl.maximum(token, 0) * pos_stride_token,
                            mask=valid_slot,
                            other=0,
                        )
                        pos_w = tl.load(
                            pos_ptr + 2 * pos_stride_axis + tl.maximum(token, 0) * pos_stride_token,
                            mask=valid_slot,
                            other=0,
                        )
                    else:
                        pos_h = pos_t
                        pos_w = pos_t
                    tail = (state_row + D).to(tl.pointer_type(tl.int64))
                    tl.store(tail, pos_t.to(tl.int64), mask=valid_slot)
                    tl.store(tail + 1, pos_h.to(tl.int64), mask=valid_slot)
                    tl.store(tail + 2, pos_w.to(tl.int64), mask=valid_slot)

    @triton.jit(do_not_specialize=["num_rows", "num_cache_blocks", "num_requests"])
    def _qsa_kv_quant_gqa_splitk_kernel(
        q_ptr,
        kv_u8_ptr,
        kv_f32_ptr,
        indices_ptr,
        block_table_ptr,
        token_to_req_ptr,
        s_rot_ptr,
        s_qjl_ptr,
        sh_slot_ptr,
        sh_fp_ptr,
        sh_k_ptr,
        sh_v_ptr,
        partial_output_ptr,
        partial_lse_ptr,
        output_ptr,
        output_gate_ptr,
        softmax_scale,
        stride_q_row,
        stride_q_head,
        stride_c_block,
        stride_c_tok,
        stride_c_head,
        stride_cf_block,
        stride_cf_tok,
        stride_cf_head,
        stride_indices_row,
        stride_table_req,
        stride_sh_tag_h,
        stride_sh_kv_h,
        stride_sh_kv_b,
        stride_output_row,
        stride_output_head,
        stride_output_gate_row,
        stride_output_gate_head,
        num_rows,
        num_cache_blocks,
        num_requests,
        TOPK: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        PAGE_TABLE_WIDTH: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        LOG2_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        NUM_QUERY_HEADS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        NUM_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        HAS_QJL: tl.constexpr,
        K_QJL_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        META_WORD_OFF: tl.constexpr,
        USE_SHADOW: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        SINK_CAP: tl.constexpr,
        RECENT_CAP: tl.constexpr,
        HAS_GATE: tl.constexpr,
        QUERY_PRE_ROTATED: tl.constexpr,
    ) -> None:
        row = tl.program_id(0).to(tl.int64)
        kv_head = tl.program_id(1).to(tl.int64)
        split_id = tl.program_id(2)

        valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)
        tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

        head_offsets = tl.arange(0, BLOCK_M)
        first_head = kv_head * GROUP_SIZE
        if NUM_SPLITS > 1:
            if split_id >= tile_end:
                partial_row = split_id.to(tl.int64) * num_rows.to(tl.int64) + row
                tl.store(
                    partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
                    tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32),
                    mask=head_offsets < GROUP_SIZE,
                )
                return

        request = tl.load(token_to_req_ptr + row)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
        dim_offsets = tl.arange(0, HEAD_DIM)
        col_offsets = tl.arange(0, BLOCK_N)
        q_mask = head_offsets[:, None] < GROUP_SIZE

        q_in = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + dim_offsets[None, :],
            mask=q_mask,
            other=0.0,
        ).to(tl.float32)
        if QUERY_PRE_ROTATED:
            q_rot_f32 = q_in
        else:
            s_rot = tl.load(s_rot_ptr + dim_offsets).to(tl.float32)
            q_rot_f32 = _fwht_2d(q_in * s_rot[None, :], BLOCK_M, HEAD_DIM, LOG2_D, INV_SQRT_D)
        q_absmax = tl.maximum(tl.max(tl.abs(q_rot_f32), axis=1), 1.0e-6)
        q_rot_fp16 = (q_rot_f32 / q_absmax[:, None]).to(tl.float16)

        if HAS_QJL:
            s_qjl = tl.load(s_qjl_ptr + dim_offsets).to(tl.float32)
            q_qjl_f32 = _fwht_2d(q_rot_f32 * s_qjl[None, :], BLOCK_M, HEAD_DIM, LOG2_D, INV_SQRT_D)
            q_qjl_absmax = tl.maximum(tl.max(tl.abs(q_qjl_f32), axis=1), 1.0e-6)
            q_qjl_fp16 = (q_qjl_f32 / q_qjl_absmax[:, None]).to(tl.float16)

        max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        score_scale = softmax_scale * 1.4426950408889634

        tag_base = kv_head * stride_sh_tag_h
        kv_sh_base = kv_head * stride_sh_kv_h

        for tile in range(split_id, tile_end, NUM_SPLITS):
            columns = tile * BLOCK_N + col_offsets
            logical_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
            safe_token = tl.maximum(logical_token, 0)
            logical_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid = (
                (request >= 0)
                & (request < num_requests)
                & (logical_token >= 0)
                & (logical_page < PAGE_TABLE_WIDTH)
            )
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
            valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
            slot = safe_page * PAGE_SIZE + page_offset.to(tl.int64)

            row_u8_ptrs = (
                kv_u8_ptr
                + safe_page * stride_c_block
                + page_offset.to(tl.int64) * stride_c_tok
                + kv_head * stride_c_head
            )
            row_f32_ptrs = (
                kv_f32_ptr
                + safe_page * stride_cf_block
                + page_offset.to(tl.int64) * stride_cf_tok
                + kv_head * stride_cf_head
            )
            k_scale = tl.load(row_f32_ptrs + META_WORD_OFF + 0, mask=valid, other=0.0)
            v_scale = tl.load(row_f32_ptrs + META_WORD_OFF + 1, mask=valid, other=0.0)

            k_hat = _unpack_field_2d(row_u8_ptrs, valid, 0, K_BITS, BLOCK_N, HEAD_DIM)
            scores = tl.dot(q_rot_fp16, tl.trans(k_hat)) * (q_absmax[:, None] * k_scale[None, :])

            if HAS_QJL:
                qjl_scale = tl.load(row_f32_ptrs + META_WORD_OFF + 2, mask=valid, other=0.0)
                qjl_bits = _load_bitplane_2d(row_u8_ptrs, valid, K_QJL_OFF, BLOCK_N, HEAD_DIM)
                qjl_sign = qjl_bits.to(tl.float16) * 2.0 - 1.0
                scores += tl.dot(q_qjl_fp16, tl.trans(qjl_sign)) * (q_qjl_absmax[:, None] * qjl_scale[None, :])

            v_hat = _unpack_field_2d(row_u8_ptrs, valid, V_OFF, V_BITS, BLOCK_N, HEAD_DIM)
            eff_v_scale = v_scale

            if USE_SHADOW:
                cur_fp = k_scale.to(tl.int32, bitcast=True) ^ v_scale.to(tl.int32, bitcast=True)
                if SINK_CAP > 0 and RECENT_CAP > 0:
                    in_sink = logical_token < SINK_TOKENS
                    can_hit = valid
                    bucket = tl.where(
                        in_sink,
                        slot & (SINK_CAP - 1),
                        SINK_CAP + (slot & (RECENT_CAP - 1)),
                    )
                    need_check = True
                elif SINK_CAP > 0:
                    can_hit = valid & (logical_token < SINK_TOKENS)
                    bucket = slot & (SINK_CAP - 1)
                    need_check = tl.sum(can_hit.to(tl.int32), axis=0) > 0
                else:
                    can_hit = valid
                    bucket = slot & (RECENT_CAP - 1)
                    need_check = True
                if need_check:
                    t_slot = tl.load(sh_slot_ptr + tag_base + bucket, mask=can_hit, other=-2)
                    t_fp = tl.load(sh_fp_ptr + tag_base + bucket, mask=can_hit, other=0)
                    hit = can_hit & (t_slot == slot) & (t_fp == cur_fp)
                    if tl.sum(hit.to(tl.int32), axis=0) > 0:
                        k_ex = tl.load(
                            sh_k_ptr + kv_sh_base + bucket[:, None] * stride_sh_kv_b + dim_offsets[None, :],
                            mask=hit[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        v_ex = tl.load(
                            sh_v_ptr + kv_sh_base + bucket[:, None] * stride_sh_kv_b + dim_offsets[None, :],
                            mask=hit[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        scores_ex = tl.dot(q_rot_fp16, tl.trans(k_ex)) * q_absmax[:, None]
                        scores = tl.where(hit[None, :], scores_ex, scores)
                        v_hat = tl.where(hit[:, None], v_ex, v_hat)
                        eff_v_scale = tl.where(hit, 1.0, eff_v_scale)

            scores = tl.where(valid[None, :], scores * score_scale, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)

            p_v = probabilities * eff_v_scale[None, :]
            pv_max = tl.maximum(tl.max(p_v, axis=1), 1.0e-12)
            p_v_fp16 = (p_v / pv_max[:, None]).to(tl.float16)
            pv_tile = tl.dot(p_v_fp16, v_hat) * pv_max[:, None]
            accumulator = accumulator * alpha[:, None] + pv_tile
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

        has_values = normalizer > 0.0
        inv_norm = 1.0 / tl.maximum(normalizer, 1.0e-20)
        normalized_rot = tl.where(has_values[:, None], accumulator * inv_norm[:, None], 0.0)

        if NUM_SPLITS == 1:
            s_rot_out = tl.load(s_rot_ptr + dim_offsets).to(tl.float32)
            out_f32 = _fwht_2d(normalized_rot, BLOCK_M, HEAD_DIM, LOG2_D, INV_SQRT_D) * s_rot_out[None, :]
            out_val = out_f32.to(output_ptr.dtype.element_ty)
            if HAS_GATE:
                gate = tl.load(
                    output_gate_ptr
                    + row * stride_output_gate_row
                    + (first_head + head_offsets[:, None]) * stride_output_gate_head
                    + dim_offsets[None, :],
                    mask=q_mask,
                    other=0.0,
                ).to(tl.float32)
                out_val = (out_val.to(tl.float32) * tl.sigmoid(gate)).to(output_ptr.dtype.element_ty)
            tl.store(
                output_ptr
                + row * stride_output_row
                + (first_head + head_offsets[:, None]) * stride_output_head
                + dim_offsets[None, :],
                out_val,
                mask=q_mask,
            )
        else:
            partial_lse = tl.where(
                has_values,
                max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
                -float("inf"),
            )
            partial_row = split_id.to(tl.int64) * num_rows.to(tl.int64) + row
            tl.store(
                partial_output_ptr
                + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM
                + dim_offsets[None, :],
                normalized_rot,
                mask=q_mask,
            )
            tl.store(
                partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
                partial_lse,
                mask=head_offsets < GROUP_SIZE,
            )

    @triton.jit(do_not_specialize=["num_rows"])
    def _qsa_kv_quant_merge_splitk_kernel(
        partial_output_ptr,
        partial_lse_ptr,
        s_rot_ptr,
        output_ptr,
        output_gate_ptr,
        stride_output_row,
        stride_output_head,
        stride_output_gate_row,
        stride_output_gate_head,
        num_rows,
        HEAD_DIM: tl.constexpr,
        LOG2_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        NUM_QUERY_HEADS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_SPLITS: tl.constexpr,
        HAS_GATE: tl.constexpr,
    ) -> None:
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        split_offsets = tl.arange(0, BLOCK_SPLITS)
        dim_offsets = tl.arange(0, HEAD_DIM)
        split_mask = split_offsets < NUM_SPLITS

        lse = tl.load(
            partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
            mask=split_mask,
            other=-float("inf"),
        )
        lse_max = tl.max(lse, axis=0)
        has_values = lse_max > -float("inf")
        valid_split = split_mask & (lse > -float("inf"))
        shifted = tl.where(valid_split & has_values, lse - lse_max, -float("inf"))
        weights = tl.math.exp2(shifted)
        denom = tl.sum(weights, axis=0)

        split_rows = split_offsets.to(tl.int64) * num_rows + row
        partial_output = tl.load(
            partial_output_ptr
            + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
            + dim_offsets[None, :],
            mask=valid_split[:, None],
            other=0.0,
        )
        merged_rot = tl.sum(partial_output * weights[:, None], axis=0)
        merged_rot = tl.where(denom > 0.0, merged_rot / denom, 0.0)

        # Single inverse FWHT after split-K merge (linearity of H_inv)
        s_rot = tl.load(s_rot_ptr + dim_offsets).to(tl.float32)
        merged = _fwht_1d(merged_rot, HEAD_DIM, LOG2_D, INV_SQRT_D) * s_rot
        merged_out = merged.to(output_ptr.dtype.element_ty)
        if HAS_GATE:
            gate = tl.load(
                output_gate_ptr
                + row * stride_output_gate_row
                + head * stride_output_gate_head
                + dim_offsets
            ).to(tl.float32)
            merged_out = (merged_out.to(tl.float32) * tl.sigmoid(gate)).to(output_ptr.dtype.element_ty)
        tl.store(
            output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
            merged_out,
        )


def _select_quant_launch_config(
    num_rows: int,
    num_kv_heads: int,
    use_prefill_config: bool,
    selection_width: int,
    has_qjl: bool,
    device: torch.device,
    *,
    use_shadow: bool = False,
) -> tuple[int, int, int, int, int]:
    """Select `(block_n, num_warps, num_stages, num_tiles, num_splits)` for sm_86 & sm_120."""
    base_programs = num_rows * num_kv_heads
    major = torch.cuda.get_device_capability(device)[0] if device.type == "cuda" else 8
    # On Blackwell (sm_120), BLOCK_N=64 for non-QJL, non-shadow halves tile iterations and
    # split-K overhead at <=43 KB SMEM (2-6 CTAs/SM); keep BLOCK_N=32 for QJL/shadow/sm_86.
    block_n = 64 if (major >= 10 and not has_qjl and not use_shadow) else 32
    num_warps = 4
    num_stages = 1 if (has_qjl or block_n >= 64 or _is_low_smem_cuda(device)) else 2

    num_tiles = (selection_width + block_n - 1) // block_n
    if base_programs > 1024 or num_tiles <= 6:
        target_splits = 1
    elif base_programs <= 24:
        target_splits = 32
    elif base_programs <= 64:
        target_splits = 8
    elif base_programs <= 256:
        target_splits = 4
    else:
        target_splits = 2

    num_splits = max(1, min(target_splits, num_tiles))
    return block_n, num_warps, num_stages, num_tiles, num_splits


def _dummy_shadow_args(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Tiny static dummy tensors when USE_SHADOW=False (compiled out by Triton tl.constexpr).
    key = ("_qsa_kv_dummy_shadow", device)
    cached = _DUMMY_CACHE.get(key)
    if cached is None:
        cached = (
            torch.empty((1,), dtype=torch.int64, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.bfloat16, device=device),
            torch.empty((1,), dtype=torch.bfloat16, device=device),
        )
        _DUMMY_CACHE[key] = cached
    return cached


_DUMMY_CACHE: dict[Any, Any] = {}


def qsa_kv_quant_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    state: QSAKVLayerState,
    *,
    logical_positions: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
) -> None:
    """Quantize and write `(key, value)` into paged `uint8` `kv_cache`."""
    if not (HAS_TRITON and key.is_cuda and kv_cache.is_cuda):
        qsa_kv_quant_store_ref(
            key,
            value,
            kv_cache,
            slot_mapping,
            state,
            logical_positions=logical_positions,
            token_to_req=token_to_req,
            seq_lens=seq_lens,
        )
        return

    cfg = state.config
    state.ensure_device(key.device)
    assert state.s_rot is not None

    num_tokens = min(int(key.shape[0]), int(slot_mapping.shape[0]))
    if num_tokens == 0:
        return

    cache_u8 = kv_cache.transpose(1, 2)  # [B, N, H_kv, slot_bytes]
    num_blocks, page_size, num_kv_heads, slot_bytes = cache_u8.shape
    if slot_bytes != cfg.slot_bytes:
        raise ValueError(f"kv_cache slot_bytes={slot_bytes} != expected {cfg.slot_bytes}")
    cache_f32 = cache_u8.view(torch.float32)

    use_shadow = bool(
        state.shadow is not None
        and logical_positions is not None
        and token_to_req is not None
        and seq_lens is not None
        and seq_lens.numel() > 0
    )
    if use_shadow:
        sh = state.shadow
        assert sh is not None
        sh_slot, sh_fp, sh_lock, sh_k, sh_v = (
            sh.slot_tags,
            sh.fp_tags,
            sh.bucket_locks,
            sh.k_rot,
            sh.v_rot,
        )
        stride_sh_tag_h = sh_slot.stride(0)
        stride_sh_kv_h = sh_k.stride(0)
        stride_sh_kv_b = sh_k.stride(1)
        sink_cap, recent_cap = sh.sink_cap, sh.recent_cap
        lpos_arg, t2r_arg, slen_arg = logical_positions, token_to_req, seq_lens
        num_reqs = int(seq_lens.shape[0])
    else:
        sh_slot, sh_fp, sh_k, sh_v = _dummy_shadow_args(key.device)
        sh_lock = sh_fp
        stride_sh_tag_h = stride_sh_kv_h = stride_sh_kv_b = 1
        sink_cap = recent_cap = 0
        lpos_arg, t2r_arg, slen_arg = sh_slot, sh_fp, sh_fp
        num_reqs = 1

    s_qjl_arg = state.s_qjl if state.s_qjl is not None else state.s_rot
    grid = (num_tokens, num_kv_heads)
    _qsa_kv_quant_store_kernel[grid](
        key,
        value,
        cache_u8,
        cache_f32,
        slot_mapping,
        state.s_rot,
        s_qjl_arg,
        lpos_arg,
        t2r_arg,
        slen_arg,
        sh_slot,
        sh_fp,
        sh_lock,
        sh_k,
        sh_v,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        cache_u8.stride(0),
        cache_u8.stride(1),
        cache_u8.stride(2),
        cache_f32.stride(0),
        cache_f32.stride(1),
        cache_f32.stride(2),
        stride_sh_tag_h,
        stride_sh_kv_h,
        stride_sh_kv_b,
        num_tokens,
        num_blocks,
        num_reqs,
        PAGE_SIZE=page_size,
        HEAD_DIM=cfg.head_dim,
        LOG2_D=cfg.head_dim.bit_length() - 1,
        INV_SQRT_D=cfg.head_dim ** -0.5,
        QJL_CONST=math.sqrt(math.pi / (2.0 * cfg.head_dim)),
        K_BITS=cfg.k_bits,
        V_BITS=cfg.v_bits,
        HAS_QJL=cfg.has_qjl,
        K_QJL_OFF=cfg.k_qjl_offset,
        V_OFF=cfg.v_offset,
        META_WORD_OFF=cfg.meta_word_offset,
        USE_SHADOW=use_shadow,
        SINK_TOKENS=cfg.sink_tokens,
        RECENT_TOKENS=cfg.recent_tokens,
        SINK_CAP=sink_cap,
        RECENT_CAP=recent_cap,
        num_warps=4,
    )


def qsa_prepare_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    q_out: torch.Tensor,
    state_cache: torch.Tensor,
    state_slots: torch.Tensor,
    state_block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor,
    *,
    compress_ratio: int,
    mrope_section: tuple[int, int, int] | None,
    rope_pos_offset: int | None,
    main_qkv: torch.Tensor,
    main_q_norm_weight: torch.Tensor,
    main_k_norm_weight: torch.Tensor,
    main_eps: float,
    main_kv_cache: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    state: QSAKVLayerState,
    token_to_req: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    pre_rotate_q: bool = True,
    fresh_k_out: torch.Tensor | None = None,
    fresh_start_tok: int = 0,
    skip_indexer: bool = False,
    _tile_h_q_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused QSA indexer prepare + main QK-norm/RoPE/gate + quantized KV store.

    Drop-in replacement for `vllm.models.qwen4_exp.nvidia.ops.qsa_prepare.qsa_prepare`
    when custom packed QSA KV quantization (`k8v8, k8v4, tq4, tq35, tq3, k4v2, tq25`)
    is active. Eliminates ~10 separate unfused kernel launches per QSA layer and optionally
    pre-rotates `main_q_out` with `FWHT(s_rot * q)` once so split-K attention skips all
    redundant query rotations.
    """
    cfg = state.config
    num_tokens = int(main_qkv.shape[0])
    main_head_dim = cfg.head_dim
    num_main_kv_heads = int(main_kv_cache.shape[2])
    num_main_q_heads = int(main_qkv.shape[1]) // (2 * main_head_dim) - num_main_kv_heads
    main_q_out = main_qkv.new_empty(num_tokens, num_main_q_heads, main_head_dim)
    main_gate_out = torch.empty_like(main_q_out)
    if num_tokens == 0:
        return main_q_out, main_gate_out

    state.ensure_device(main_qkv.device)
    assert state.s_rot is not None
    if int(main_kv_cache.shape[-1]) != cfg.slot_bytes:
        raise ValueError(
            f"main_kv_cache slot_bytes={main_kv_cache.shape[-1]} != expected {cfg.slot_bytes}"
        )
    if skip_indexer:
        head_dim = int(cos_sin_cache.shape[-1]) * 2
        num_q_heads = 1
        q_out_arg = main_q_out
        q_arg = main_qkv
        k_arg = main_qkv
        st_cache_arg = state_cache if (state_cache is not None and state_cache.ndim == 3) else main_q_out
        comp_cache_arg = compressed_cache if (compressed_cache is not None and compressed_cache.ndim == 3) else main_q_out
        st_slots_arg = state_slots if state_slots is not None else main_slot_mapping
        st_bt_arg = state_block_table if (state_block_table is not None and state_block_table.ndim == 2) else main_slot_mapping.view(-1, 1)
        qsl_arg = query_start_loc if query_start_loc is not None else main_slot_mapping
        comp_slots_arg = compressed_slots if compressed_slots is not None else main_slot_mapping
        k_work_arg = k_work_metadata if k_work_metadata is not None else main_slot_mapping
        num_k_work = 0
    else:
        num_q_heads, head_dim = int(q_out.shape[1]), int(q_out.shape[2])
        assert cos_sin_cache.shape[-1] * 2 == head_dim
        assert q.shape == (num_tokens, num_q_heads * head_dim)
        assert k.shape == (num_tokens, head_dim)
        assert q.stride(-1) == 1 and k.stride(-1) == 1 and q_out.stride(-1) == 1
        assert state_cache.stride(-1) == 1 and compressed_cache.stride(-1) == 1
        assert k_work_metadata.ndim == 2 and k_work_metadata.shape[1] == 2
        q_out_arg = q_out
        q_arg = q
        k_arg = k
        st_cache_arg = state_cache
        comp_cache_arg = compressed_cache
        st_slots_arg = state_slots
        st_bt_arg = state_block_table
        qsl_arg = query_start_loc
        comp_slots_arg = compressed_slots
        k_work_arg = k_work_metadata
        num_k_work = int(k_work_metadata.shape[0])
    assert cos_sin_cache.is_contiguous()
    assert main_qkv.stride(-1) == 1 and main_slot_mapping.shape == (num_tokens,)

    is_2d_positions = positions.ndim == 2
    is_k_mrope = bool(mrope_section)
    cache_has_rope_pos = rope_pos_offset is not None
    if is_2d_positions:
        pos_stride_axis, pos_stride_token = positions.stride()
    else:
        pos_stride_axis, pos_stride_token = 0, positions.stride(0)
    section = mrope_section if mrope_section is not None else (0, 0, 0)

    cache_u8 = main_kv_cache
    cache_f32 = cache_u8.view(torch.float32)

    use_shadow = bool(
        state.shadow is not None
        and token_to_req is not None
        and seq_lens is not None
        and seq_lens.numel() > 0
    )
    if use_shadow:
        sh = state.shadow
        assert sh is not None
        sh_slot, sh_fp, sh_lock, sh_k, sh_v = (
            sh.slot_tags,
            sh.fp_tags,
            sh.bucket_locks,
            sh.k_rot,
            sh.v_rot,
        )
        stride_sh_tag_h = sh_slot.stride(0)
        stride_sh_kv_h = sh_k.stride(0)
        stride_sh_kv_b = sh_k.stride(1)
        sink_cap, recent_cap = sh.sink_cap, sh.recent_cap
        t2r_arg, slen_arg = token_to_req, seq_lens
        num_reqs = int(seq_lens.shape[0])
    else:
        sh_slot, sh_fp, sh_k, sh_v = _dummy_shadow_args(main_qkv.device)
        sh_lock = sh_fp
        stride_sh_tag_h = stride_sh_kv_h = stride_sh_kv_b = 1
        sink_cap = recent_cap = 0
        t2r_arg, slen_arg = sh_fp, sh_fp
        num_reqs = 1

    s_qjl_arg = state.s_qjl if state.s_qjl is not None else state.s_rot
    if _tile_h_q_override is not None:
        TILE_T_Q, TILE_H_Q = 2, int(_tile_h_q_override)
    elif num_tokens <= 4096:
        TILE_T_Q, TILE_H_Q = 2, 2
    else:
        TILE_T_Q, TILE_H_Q = 2, 4
    num_q_work = triton.cdiv(num_tokens, TILE_T_Q) * triton.cdiv(num_q_heads, TILE_H_Q)
    num_main_work = num_tokens * (num_main_q_heads + num_main_kv_heads)
    grid_n = num_main_work if skip_indexer else (num_k_work + num_q_work + num_main_work)

    _qsa_prepare_quant_kernel[(grid_n,)](
        q_arg,
        q_arg.stride(0),
        k_arg,
        k_arg.stride(0),
        positions,
        pos_stride_axis,
        pos_stride_token,
        cos_sin_cache,
        q_norm_weight if q_norm_weight is not None else main_q_norm_weight,
        k_norm_weight if k_norm_weight is not None else main_k_norm_weight,
        eps,
        q_out_arg,
        q_out_arg.stride(0),
        q_out_arg.stride(1),
        st_cache_arg,
        st_cache_arg.stride(0),
        st_cache_arg.stride(1),
        st_slots_arg,
        st_bt_arg,
        st_bt_arg.stride(0),
        qsl_arg,
        logical_positions,
        comp_slots_arg,
        k_work_arg,
        comp_cache_arg,
        comp_cache_arg.stride(0),
        comp_cache_arg.stride(1),
        num_tokens,
        st_cache_arg.shape[0],
        comp_cache_arg.shape[0],
        num_k_work,
        main_qkv,
        main_qkv.stride(0),
        main_q_norm_weight,
        main_k_norm_weight,
        main_eps,
        main_q_out,
        main_gate_out,
        cache_u8,
        cache_f32,
        cache_u8.stride(0),
        cache_u8.stride(1),
        cache_u8.stride(2),
        cache_f32.stride(0),
        cache_f32.stride(1),
        cache_f32.stride(2),
        main_slot_mapping,
        cache_u8.shape[0],
        state.s_rot,
        s_qjl_arg,
        t2r_arg,
        slen_arg,
        sh_slot,
        sh_fp,
        sh_lock,
        sh_k,
        sh_v,
        stride_sh_tag_h,
        stride_sh_kv_h,
        stride_sh_kv_b,
        num_reqs,
        fresh_k_out if fresh_k_out is not None else main_q_out,
        int(fresh_start_tok),
        HQ=num_q_heads,
        D=head_dim,
        TILE_T_Q=TILE_T_Q,
        TILE_H_Q=TILE_H_Q,
        COMPRESS_RATIO=compress_ratio,
        STATE_SIZE=1 if skip_indexer else st_cache_arg.shape[1],
        COMP_PAGE_SIZE=1 if skip_indexer else comp_cache_arg.shape[1],
        IS_2D_POSITIONS=is_2d_positions,
        IS_K_MROPE=is_k_mrope,
        CACHE_HAS_ROPE_POS=cache_has_rope_pos,
        MROPE_H=section[1],
        MROPE_W=section[2],
        MAIN_HQ=num_main_q_heads,
        MAIN_HK=num_main_kv_heads,
        MAIN_D=main_head_dim,
        MAIN_PAGE_SIZE=cache_u8.shape[1],
        LOG2_D=main_head_dim.bit_length() - 1,
        INV_SQRT_D=main_head_dim ** -0.5,
        QJL_CONST=math.sqrt(math.pi / (2.0 * main_head_dim)),
        K_BITS=cfg.k_bits,
        V_BITS=cfg.v_bits,
        HAS_QJL=cfg.has_qjl,
        K_QJL_OFF=cfg.k_qjl_offset,
        V_OFF=cfg.v_offset,
        META_WORD_OFF=cfg.meta_word_offset,
        USE_SHADOW=use_shadow,
        SINK_TOKENS=cfg.sink_tokens,
        RECENT_TOKENS=cfg.recent_tokens,
        SINK_CAP=sink_cap,
        RECENT_CAP=recent_cap,
        PRE_ROTATE_Q=pre_rotate_q,
        SAVE_FRESH_K=(fresh_k_out is not None),
        SKIP_INDEXER=bool(skip_indexer),
        num_warps=4,
    )
    return main_q_out, main_gate_out


def qsa_kv_quant_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    state: QSAKVLayerState,
    *,
    output: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    query_pre_rotated: bool = False,
) -> torch.Tensor:
    """Run sparse paged GQA directly over quantized `uint8` `kv_cache`."""
    if not (HAS_TRITON and query.is_cuda and kv_cache.is_cuda):
        return qsa_kv_quant_attention_ref(
            query,
            kv_cache,
            logical_indices,
            block_table,
            token_to_req,
            state,
            output=output,
            output_gate=output_gate,
            query_pre_rotated=query_pre_rotated,
        )

    cfg = state.config
    state.ensure_device(query.device)
    assert state.s_rot is not None
    if output is None:
        output = torch.empty_like(query)
    num_rows, num_q_heads, head_dim = query.shape
    if num_rows == 0:
        return output

    cache_u8 = kv_cache.transpose(1, 2)  # [B, N, H_kv, slot_bytes]
    num_blocks, page_size, num_kv_heads, slot_bytes = cache_u8.shape
    if slot_bytes != cfg.slot_bytes or head_dim != cfg.head_dim:
        raise ValueError(
            f"Shape mismatch: head_dim={head_dim} (cfg {cfg.head_dim}), slot_bytes={slot_bytes} (cfg {cfg.slot_bytes})"
        )
    cache_f32 = cache_u8.view(torch.float32)

    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    selection_width = int(logical_indices.shape[1]) - 1
    use_shadow = (state.shadow is not None) and (not use_prefill_config)
    block_n, partial_warps, partial_stages, num_tiles, num_splits = _select_quant_launch_config(
        num_rows,
        num_kv_heads,
        use_prefill_config,
        selection_width,
        cfg.has_qjl,
        query.device,
        use_shadow=use_shadow,
    )

    if num_splits == 1:
        partial_output = output
        partial_lse = output
    else:
        partial_output = torch.empty(
            (num_splits, num_rows, num_q_heads, head_dim), dtype=torch.float32, device=query.device
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, num_q_heads), dtype=torch.float32, device=query.device
        )

    if use_shadow:
        sh = state.shadow
        assert sh is not None
        sh_slot, sh_fp, sh_k, sh_v = sh.slot_tags, sh.fp_tags, sh.k_rot, sh.v_rot
        stride_sh_tag_h = sh_slot.stride(0)
        stride_sh_kv_h = sh_k.stride(0)
        stride_sh_kv_b = sh_k.stride(1)
        sink_cap, recent_cap = sh.sink_cap, sh.recent_cap
    else:
        sh_slot, sh_fp, sh_k, sh_v = _dummy_shadow_args(query.device)
        stride_sh_tag_h = stride_sh_kv_h = stride_sh_kv_b = 1
        sink_cap = recent_cap = 0

    has_gate = output_gate is not None
    gate_view = output_gate.view_as(output) if has_gate else output
    s_qjl_arg = state.s_qjl if state.s_qjl is not None else state.s_rot
    softmax_scale = head_dim ** -0.5

    partial_grid = (num_rows, num_kv_heads, num_splits)
    _qsa_kv_quant_gqa_splitk_kernel[partial_grid](
        query,
        cache_u8,
        cache_f32,
        logical_indices,
        block_table,
        token_to_req,
        state.s_rot,
        s_qjl_arg,
        sh_slot,
        sh_fp,
        sh_k,
        sh_v,
        partial_output,
        partial_lse,
        output,
        gate_view,
        softmax_scale,
        query.stride(0),
        query.stride(1),
        cache_u8.stride(0),
        cache_u8.stride(1),
        cache_u8.stride(2),
        cache_f32.stride(0),
        cache_f32.stride(1),
        cache_f32.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        stride_sh_tag_h,
        stride_sh_kv_h,
        stride_sh_kv_b,
        output.stride(0),
        output.stride(1),
        gate_view.stride(0),
        gate_view.stride(1),
        num_rows,
        num_blocks,
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        LOG2_D=head_dim.bit_length() - 1,
        INV_SQRT_D=head_dim ** -0.5,
        NUM_QUERY_HEADS=num_q_heads,
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        K_BITS=cfg.k_bits,
        V_BITS=cfg.v_bits,
        HAS_QJL=cfg.has_qjl,
        K_QJL_OFF=cfg.k_qjl_offset,
        V_OFF=cfg.v_offset,
        META_WORD_OFF=cfg.meta_word_offset,
        USE_SHADOW=use_shadow,
        SINK_TOKENS=cfg.sink_tokens,
        SINK_CAP=sink_cap,
        RECENT_CAP=recent_cap,
        HAS_GATE=has_gate,
        QUERY_PRE_ROTATED=query_pre_rotated,
        num_warps=partial_warps,
        num_stages=partial_stages,
    )
    if num_splits == 1:
        return output

    _qsa_kv_quant_merge_splitk_kernel[(num_rows, num_q_heads)](
        partial_output,
        partial_lse,
        state.s_rot,
        output,
        gate_view,
        output.stride(0),
        output.stride(1),
        gate_view.stride(0),
        gate_view.stride(1),
        num_rows,
        HEAD_DIM=head_dim,
        LOG2_D=head_dim.bit_length() - 1,
        INV_SQRT_D=head_dim ** -0.5,
        NUM_QUERY_HEADS=num_q_heads,
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        HAS_GATE=has_gate,
        num_warps=2,
        num_stages=1,
    )
    return output


def warmup_qsa_kv_quant(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    states: QSAKVLayerState | list[QSAKVLayerState],
    *,
    num_query_heads: int,
    selection_width: int,
    index_n_heads: int = 8,
    index_head_dim: int = 128,
    compress_ratio: int = 4,
    state_ring_size: int = 8,
    comp_page_size: int = 16,
    mrope_section: tuple[int, int, int] | None = None,
    rope_pos_offset: int | None = None,
    state_row_width: int | None = None,
    pre_rotate_modes: tuple[bool, ...] = (True, False),
    indexer_dtype: torch.dtype = torch.bfloat16,
) -> tuple[tuple[str, int, int], ...]:
    """Ensure all layer states are GPU-resident and JIT-compile all reachable store/prepare/split-K/merge kernels."""
    state_list = [states] if isinstance(states, QSAKVLayerState) else list(states)
    if not state_list:
        return ()
    dev = kv_cache.device
    for st in state_list:
        st.ensure_device(dev)
    _dummy_shadow_args(dev)
    if not (HAS_TRITON and kv_cache.is_cuda):
        return ()

    state = state_list[0]
    cfg = state.config
    num_kv_heads = int(kv_cache.shape[1])
    k = torch.zeros((1, num_kv_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
    v = torch.zeros((1, num_kv_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
    slots = torch.full((1,), -1, dtype=torch.int64, device=dev)
    lpos = torch.zeros((1,), dtype=torch.int64, device=dev)
    t2r_1 = torch.zeros((1,), dtype=torch.int32, device=dev)
    slens = torch.ones((max(1, int(block_table.shape[0])),), dtype=torch.int32, device=dev)

    # Warm BOTH USE_SHADOW=False and (when enabled) USE_SHADOW=True store paths.
    qsa_kv_quant_store(k, v, kv_cache, slots, state)
    if state.shadow is not None:
        qsa_kv_quant_store(k, v, kv_cache, slots, state, logical_positions=lpos, token_to_req=t2r_1, seq_lens=slens)

    # Warm fused single-launch qsa_prepare_quant for BOTH decode (TILE_H_Q=2) and
    # long-prefill (>4096 tokens, TILE_H_Q=4) specializations with the exact runtime ring/page sizes.
    try:
        idx_q = torch.zeros((1, index_n_heads * index_head_dim), dtype=torch.bfloat16, device=dev)
        idx_k = torch.zeros((1, index_head_dim), dtype=torch.bfloat16, device=dev)
        idx_pos = torch.zeros((1,), dtype=torch.int64, device=dev)
        cos_sin = torch.zeros((16, index_head_dim // 2), dtype=torch.bfloat16, device=dev)
        idx_qn = torch.zeros((index_head_dim,), dtype=torch.bfloat16, device=dev)
        idx_kn = torch.zeros((index_head_dim,), dtype=torch.bfloat16, device=dev)
        idx_q_out = torch.empty((1, index_n_heads, index_head_dim), dtype=indexer_dtype, device=dev)
        st_width = (
            int(state_row_width)
            if state_row_width is not None
            else (index_head_dim + (12 if rope_pos_offset is not None else 0))
        )
        st_cache = torch.zeros((1, state_ring_size, st_width), dtype=torch.bfloat16, device=dev)
        st_slots = torch.full((1,), -1, dtype=torch.int64, device=dev)
        st_bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
        qsl = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        lpos_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        comp_cache = torch.zeros((1, comp_page_size, index_head_dim), dtype=indexer_dtype, device=dev)
        comp_slots = torch.full((1,), -1, dtype=torch.int64, device=dev)
        k_work = torch.full((1, 2), -1, dtype=torch.int32, device=dev)
        main_qkv = torch.zeros((1, 2 * (num_query_heads + num_kv_heads) * cfg.head_dim), dtype=torch.bfloat16, device=dev)
        main_qn = torch.zeros((cfg.head_dim,), dtype=torch.bfloat16, device=dev)
        main_kn = torch.zeros((cfg.head_dim,), dtype=torch.bfloat16, device=dev)
        main_kv = kv_cache.transpose(1, 2)
        fresh_k_warm = torch.empty((1, num_kv_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
        for tile_h_q in (2, 4):
            for use_sh in (False, True) if state.shadow is not None else (False,):
                for pre_r, fk in ((True, None), (True, fresh_k_warm)):
                    qsa_prepare_quant(
                        idx_q, idx_k, idx_pos, cos_sin, idx_qn, idx_kn, 1e-6,
                        idx_q_out, st_cache, st_slots, st_bt, qsl, lpos_i32,
                        comp_cache, comp_slots, k_work,
                        compress_ratio=compress_ratio,
                        mrope_section=mrope_section,
                        rope_pos_offset=rope_pos_offset,
                        main_qkv=main_qkv, main_q_norm_weight=main_qn, main_k_norm_weight=main_kn,
                        main_eps=1e-6, main_kv_cache=main_kv, main_slot_mapping=slots,
                        state=state,
                        token_to_req=t2r_1 if use_sh else None,
                        seq_lens=slens if use_sh else None,
                        pre_rotate_q=pre_r,
                        fresh_k_out=fk,
                        fresh_start_tok=0,
                        _tile_h_q_override=tile_h_q,
                    )
        # Warm SKIP_INDEXER=True MTP decode main-only prepare path (zero runtime JIT!).
        for use_sh in (False, True) if state.shadow is not None else (False,):
            qsa_prepare_quant(
                idx_q, idx_k, idx_pos, cos_sin, idx_qn, idx_kn, 1e-6,
                idx_q_out, st_cache, st_slots, st_bt, qsl, lpos_i32,
                comp_cache, comp_slots, k_work,
                compress_ratio=compress_ratio,
                mrope_section=mrope_section,
                rope_pos_offset=rope_pos_offset,
                main_qkv=main_qkv, main_q_norm_weight=main_qn, main_k_norm_weight=main_kn,
                main_eps=1e-6, main_kv_cache=main_kv, main_slot_mapping=slots,
                state=state,
                token_to_req=t2r_1 if use_sh else None,
                seq_lens=slens if use_sh else None,
                pre_rotate_q=True,
                fresh_k_out=None,
                fresh_start_tok=0,
                skip_indexer=True,
                _tile_h_q_override=2,
            )
        # Warm fresh-BF16 block-shared & exact prefill Triton kernels (zero PP1/B2 cold JIT!).
        q_w = torch.zeros((1, num_query_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
        g_w = torch.zeros_like(q_w)
        o_w = torch.empty_like(q_w)
        v_w = main_qkv[:, (2 * num_query_heads + num_kv_heads) * cfg.head_dim :].view(
            1, num_kv_heads, cfg.head_dim
        )
        z1 = torch.zeros((1,), dtype=torch.int32, device=dev)
        o1 = torch.ones((1,), dtype=torch.int32, device=dev)
        blk_topk_w = max(1, (selection_width - max(0, compress_ratio - 1)) // max(1, compress_ratio))
        k_far_w = max(4, blk_topk_w - 4)
        gb1 = torch.full((1, k_far_w), -1, dtype=torch.int32, device=dev)
        qsa_bf16_grouped_fresh_prefill(
            q_w, fresh_k_warm, v_w, z1, o1, z1, z1, z1, gb1,
            output=o_w, output_gate=g_w, compress_ratio=compress_ratio,
        )
        li1 = torch.full((1, selection_width + 1), -1, dtype=torch.int32, device=dev)
        li1[:, -1] = 0
        qsa_bf16_exact_fresh_prefill(
            q_w, fresh_k_warm, v_w, li1, z1, z1, z1,
            output=o_w, output_gate=g_w,
        )
        bi_w = torch.full((1, blk_topk_w), -1, dtype=torch.int32, device=dev)
        qsa_scatter_grouped_blocks(z1, z1, z1, z1, gb1, bi_w, bi_w, blk_topk_w)
    except Exception as exc:
        logger.warning("qsa_prepare_quant warmup skipped: %s", exc)

    # Warm EVERY reachable (block_n, num_warps, num_stages, num_splits, query_pre_rotated, use_shadow)
    # specialization of split-K & merge across decode and prefill batch regimes (matching stock QSA warmup).
    hkv = max(1, num_kv_heads)
    base_rows = [
        1,
        max(1, (16 + hkv - 1) // hkv),
        max(1, (48 + hkv - 1) // hkv),
        max(1, (128 + hkv - 1) // hkv),
        max(1, (512 + hkv - 1) // hkv),
        (1024 // hkv) + 1,
    ]
    probe_cases: list[tuple[int, bool]] = [(r, False) for r in base_rows]
    if state.shadow is not None:
        # Prefill passes flip `use_shadow=False` (changing USE_SHADOW and sm_120 BLOCK_N 32->64);
        # warm all split regimes with `use_prefill=True` too so chunked/mixed B=8 never JIT-stalls!
        probe_cases.extend((r, True) for r in base_rows)
    else:
        probe_cases.append(((1024 // hkv) + 1, True))
    seen_specs: set[tuple[int, int, int, int, bool, bool]] = set()
    warmed: list[tuple[str, int, int]] = []
    max_probe_rows = max(r for r, _ in probe_cases)
    q_buf = torch.zeros((max_probe_rows, num_query_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
    gate_buf = torch.zeros_like(q_buf)
    out_buf = torch.empty_like(q_buf)
    t2r_buf = torch.zeros((max_probe_rows,), dtype=torch.int32, device=dev)
    indices_buf = torch.full((max_probe_rows, selection_width + 1), -1, dtype=torch.int32, device=dev)
    indices_buf[:, selection_width] = 0

    for pre_rot in pre_rotate_modes:
        for n_rows, use_prefill in probe_cases:
            eff_shadow = (state.shadow is not None) and (not use_prefill)
            block_n, warps, stages, _tiles, num_splits = _select_quant_launch_config(
                n_rows,
                num_kv_heads,
                use_prefill,
                selection_width,
                cfg.has_qjl,
                dev,
                use_shadow=eff_shadow,
            )
            key = (block_n, warps, stages, num_splits, pre_rot, eff_shadow)
            if key in seen_specs:
                continue
            seen_specs.add(key)
            qsa_kv_quant_attention(
                q_buf[:n_rows],
                kv_cache,
                indices_buf[:n_rows],
                block_table,
                t2r_buf[:n_rows],
                use_prefill,
                state,
                output=out_buf[:n_rows],
                output_gate=gate_buf[:n_rows],
                query_pre_rotated=pre_rot,
            )
            if pre_rot and not use_prefill:
                warmed.append((cfg.mode, cfg.slot_bytes, num_splits))
    return tuple(warmed)


if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_reqs", "num_tokens", "max_num_work"])
    def _update_qsa_draft_decode_metadata_kernel(
        query_start_loc_ptr,
        seq_lens_ptr,
        common_slot_mapping_ptr,
        block_table_ptr,
        token_to_req_ptr,
        logical_positions_ptr,
        visible_blocks_ptr,
        slot_mapping_ptr,
        k_work_metadata_ptr,
        block_table_stride_0: tl.constexpr,
        block_table_stride_1: tl.constexpr,
        num_reqs,
        num_tokens,
        max_num_work,
        storage_block_size: tl.constexpr,
        compress_ratio: tl.constexpr,
        circular_buffer_size: tl.constexpr,
        num_block_table_columns: tl.constexpr,
        HAS_K_WORK: tl.constexpr,
        UPDATE_SLOT_MAPPING: tl.constexpr,
        CHECK_COMMON_SLOT: tl.constexpr,
        TOKEN_BLOCK_SIZE: tl.constexpr,
        WORK_BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        # Live active request count on GPU from query_start_loc[num_reqs]
        # (handles padded FULL CUDA graphs without any host-device sync!).
        num_mapped_tokens = tl.load(query_start_loc_ptr + num_reqs)

        token_idx = pid * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
        store_mask = token_idx < num_tokens
        active = (token_idx < num_mapped_tokens) & (token_idx < num_reqs)

        # In uniform 1-token draft decode, active token_idx == req_idx (query_len == 1).
        safe_req = tl.where(active, token_idx, 0)
        seq_len = tl.load(seq_lens_ptr + safe_req, mask=active, other=0)
        logical_position = tl.where(active, seq_len - 1, -1)

        tl.store(
            token_to_req_ptr + token_idx,
            tl.where(active, token_idx, 0).to(tl.int32),
            mask=store_mask,
        )
        tl.store(
            logical_positions_ptr + token_idx,
            logical_position.to(tl.int64),
            mask=store_mask,
        )
        visible_blocks = tl.where(
            active,
            tl.maximum(
                0,
                tl.minimum(
                    (logical_position + 1) // compress_ratio,
                    seq_len // compress_ratio,
                ),
            ),
            0,
        ).to(tl.int32)
        tl.store(visible_blocks_ptr + token_idx, visible_blocks, mask=store_mask)

        if UPDATE_SLOT_MAPPING:
            if circular_buffer_size > 0:
                valid = active & (logical_position >= 0) & (num_block_table_columns > 0)
                physical_block = tl.load(
                    block_table_ptr + safe_req.to(tl.int64) * block_table_stride_0,
                    mask=valid,
                    other=-1,
                ).to(tl.int64)
                valid &= physical_block > 0
                slot = physical_block * circular_buffer_size + (
                    logical_position.to(tl.int64) % circular_buffer_size
                )
            else:
                compressed_position = (
                    tl.maximum(logical_position, 0).to(tl.int64) // compress_ratio
                )
                logical_block = compressed_position // storage_block_size
                valid = (
                    active
                    & (logical_position >= 0)
                    & ((logical_position + 1) % compress_ratio == 0)
                    & (logical_block < num_block_table_columns)
                )
                physical_block = tl.load(
                    block_table_ptr
                    + safe_req.to(tl.int64) * block_table_stride_0
                    + logical_block * block_table_stride_1,
                    mask=valid,
                    other=-1,
                ).to(tl.int64)
                valid &= physical_block >= 0
                if CHECK_COMMON_SLOT:
                    valid &= (
                        tl.load(common_slot_mapping_ptr + token_idx, mask=active, other=-1)
                        >= 0
                    )
                slot = physical_block * storage_block_size + (
                    compressed_position % storage_block_size
                )
            tl.store(
                slot_mapping_ptr + token_idx,
                tl.where(valid, slot, -1).to(tl.int64),
                mask=store_mask,
            )

        if HAS_K_WORK:
            work = pid * WORK_BLOCK_SIZE + tl.arange(0, WORK_BLOCK_SIZE)
            in_bounds = work < max_num_work
            # Every active 1-token decode request has work_counts[r] == max(num_groups, 1) == 1,
            # so work item w maps 1:1 to (request=w, work_in_request=0) for w < num_mapped_tokens.
            w_active = in_bounds & (work < num_mapped_tokens) & (work < num_reqs)
            tl.store(
                k_work_metadata_ptr + work * 2,
                tl.where(w_active, work, -1).to(tl.int32),
                mask=in_bounds,
            )
            tl.store(
                k_work_metadata_ptr + work * 2 + 1,
                tl.where(w_active, 0, -1).to(tl.int32),
                mask=in_bounds,
            )


def update_qsa_draft_decode_metadata(
    metadata,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int,
    common_slot_mapping: torch.Tensor | None = None,
) -> None:
    """In-place CUDA-graph-capturable refresh of `QSAForwardMetadata` between draft decode steps.

    Matches `QSAMetadataBuilder.build()` bit-for-bit for uniform 1-token draft decode (including
    padded FULL CUDA graphs) with zero host-device syncs, unlocking vLLM's fused multi-step
    draft CUDA graph (`_generate_fused_drafts`) for `QWEN4_EXP_EXP_QSA_STATE`.
    """
    num_tokens = int(metadata.num_actual_tokens)
    num_reqs = int(metadata.query_start_loc.shape[0]) - 1
    if num_reqs <= 0:
        return
    k_work = metadata.k_work_metadata
    has_k_work = bool(
        circular_buffer_size == 0
        and compress_ratio != 1
        and k_work is not None
        and k_work.ndim == 2
        and k_work.shape[0] > 0
    )
    max_num_work = int(k_work.shape[0]) if has_k_work else 0
    update_slot = bool(circular_buffer_size > 0 or compress_ratio != 1)
    block_table = metadata.block_table

    if HAS_TRITON and metadata.seq_lens.is_cuda:
        num_token_blocks = (num_tokens + 127) // 128
        num_work_blocks = (max_num_work + 255) // 256 if has_k_work else 0
        grid = (max(num_token_blocks, num_work_blocks, 1),)
        csm_arg = common_slot_mapping if common_slot_mapping is not None else metadata.slot_mapping
        k_work_arg = k_work if has_k_work else metadata.token_to_req
        _update_qsa_draft_decode_metadata_kernel[grid](
            metadata.query_start_loc,
            metadata.seq_lens,
            csm_arg,
            block_table,
            metadata.token_to_req,
            metadata.logical_positions,
            metadata.visible_blocks,
            metadata.slot_mapping,
            k_work_arg,
            block_table.stride(0),
            block_table.stride(1),
            num_reqs,
            num_tokens,
            max_num_work,
            storage_block_size=int(storage_block_size),
            compress_ratio=int(compress_ratio),
            circular_buffer_size=int(circular_buffer_size),
            num_block_table_columns=int(block_table.shape[1]),
            HAS_K_WORK=has_k_work,
            UPDATE_SLOT_MAPPING=update_slot,
            CHECK_COMMON_SLOT=(common_slot_mapping is not None),
            TOKEN_BLOCK_SIZE=128,
            WORK_BLOCK_SIZE=256,
            num_warps=4,
        )
        return

    # CPU / non-Triton exact reference implementation (also unit-tested against _build_qsa_metadata_torch).
    dev = metadata.seq_lens.device
    num_mapped = int(metadata.query_start_loc[num_reqs].item())
    tok = torch.arange(num_tokens, dtype=torch.int64, device=dev)
    active = (tok < num_mapped) & (tok < num_reqs)
    safe_req = torch.where(active, tok, torch.zeros_like(tok))
    seq_len = metadata.seq_lens.index_select(0, safe_req).to(torch.int64)
    lpos = torch.where(active, seq_len - 1, torch.full_like(seq_len, -1))
    metadata.token_to_req.copy_(torch.where(active, tok, torch.zeros_like(tok)).to(torch.int32))
    metadata.logical_positions.copy_(lpos)
    vis = torch.where(
        active,
        torch.minimum((lpos + 1) // compress_ratio, seq_len // compress_ratio).clamp_min(0),
        torch.zeros_like(lpos),
    ).to(torch.int32)
    metadata.visible_blocks.copy_(vis)
    if update_slot:
        ncols = int(block_table.shape[1])
        if circular_buffer_size > 0:
            valid = active & (lpos >= 0) & (ncols > 0)
            pblk = (
                block_table[safe_req, 0].to(torch.int64)
                if ncols > 0
                else torch.full_like(lpos, -1)
            )
            valid = valid & (pblk > 0)
            slots = pblk * circular_buffer_size + lpos.clamp_min(0).remainder(circular_buffer_size)
        else:
            cpos = lpos.clamp_min(0) // compress_ratio
            lblk = cpos // storage_block_size
            valid = (
                active
                & (lpos >= 0)
                & ((lpos + 1).remainder(compress_ratio) == 0)
                & (lblk < ncols)
            )
            safe_lblk = lblk.clamp(0, max(ncols - 1, 0))
            pblk = (
                block_table[safe_req, safe_lblk].to(torch.int64)
                if ncols > 0
                else torch.full_like(lpos, -1)
            )
            valid = valid & (pblk >= 0)
            if common_slot_mapping is not None:
                valid = valid & (common_slot_mapping[:num_tokens] >= 0)
            slots = pblk * storage_block_size + cpos.remainder(storage_block_size)
        metadata.slot_mapping.copy_(torch.where(valid, slots, torch.full_like(slots, -1)))
    if has_k_work:
        w = torch.arange(max_num_work, dtype=torch.int64, device=dev)
        w_active = (w < num_mapped) & (w < num_reqs)
        k_work[:, 0].copy_(torch.where(w_active, w, torch.full_like(w, -1)).to(torch.int32))
        k_work[:, 1].copy_(torch.where(w_active, torch.zeros_like(w), torch.full_like(w, -1)).to(torch.int32))


if HAS_TRITON:

    @triton.jit
    def _apply_draft_repeat_penalty_kernel(
        logits_ptr,
        logits_stride,
        idx_mapping_ptr,
        draft_step_ptr,
        recent_buf_ptr,
        vocab_size,
        penalty,
        WINDOW: tl.constexpr,
    ) -> None:
        tok_idx = tl.program_id(0)
        req_state_idx = tl.load(idx_mapping_ptr + tok_idx).to(tl.int64)
        if req_state_idx < 0:
            return
        step = tl.load(draft_step_ptr).to(tl.int64)
        buf_base = recent_buf_ptr + req_state_idx * WINDOW
        if step <= 0:
            for j in tl.static_range(WINDOW):
                tl.store(buf_base + j, tl.full((), -1, tl.int64))
            return
        prev_slot = (step - 1) % WINDOW
        row_ptr = logits_ptr + tok_idx.to(tl.int64) * logits_stride
        for j in tl.static_range(WINDOW):
            prev_tok = tl.load(buf_base + j)
            if (prev_tok >= 0) & (prev_tok < vocab_size):
                pen = tl.where(j == prev_slot, penalty * 1.5, penalty)
                cur_val = tl.load(row_ptr + prev_tok).to(tl.float32)
                tl.store(row_ptr + prev_tok, (cur_val - pen).to(logits_ptr.dtype.element_ty))

    @triton.jit
    def _record_draft_recent_token_kernel(
        sampled_local_ptr,
        idx_mapping_ptr,
        draft_step_ptr,
        recent_buf_ptr,
        WINDOW: tl.constexpr,
    ) -> None:
        tok_idx = tl.program_id(0)
        req_state_idx = tl.load(idx_mapping_ptr + tok_idx).to(tl.int64)
        if req_state_idx < 0:
            return
        step = tl.load(draft_step_ptr).to(tl.int64)
        tok = tl.load(sampled_local_ptr + tok_idx).to(tl.int64)
        slot = step % WINDOW
        tl.store(recent_buf_ptr + req_state_idx * WINDOW + slot, tok)


def _normalize_draft_repeat_window(window: int) -> int:
    w = int(window)
    if w <= 4:
        return 4
    if w <= 8:
        return 8
    return 16


def apply_draft_repeat_penalty(
    logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    draft_step: torch.Tensor,
    recent_buf: torch.Tensor,
    penalty: float,
) -> None:
    """In-place CUDA-graph-safe anti-repeat logit penalty over the last `W` draft tokens."""
    if penalty <= 0.0 or logits.shape[0] == 0:
        return
    num_tokens, vocab_size = logits.shape
    window = _normalize_draft_repeat_window(int(recent_buf.shape[1]))
    if HAS_TRITON and logits.is_cuda:
        _apply_draft_repeat_penalty_kernel[(num_tokens,)](
            logits,
            logits.stride(0),
            idx_mapping,
            draft_step,
            recent_buf,
            vocab_size,
            float(penalty),
            WINDOW=window,
            num_warps=1,
        )
        return
    step = int(draft_step.item())
    for t in range(num_tokens):
        rs = int(idx_mapping[t].item())
        if rs < 0:
            continue
        if step <= 0:
            recent_buf[rs, :window].fill_(-1)
            continue
        prev_slot = (step - 1) % window
        for j in range(window):
            tok = int(recent_buf[rs, j].item())
            if 0 <= tok < vocab_size:
                pen = float(penalty) * 1.5 if j == prev_slot else float(penalty)
                logits[t, tok] = logits[t, tok] - pen


def record_draft_recent_token(
    sampled_local: torch.Tensor,
    idx_mapping: torch.Tensor,
    draft_step: torch.Tensor,
    recent_buf: torch.Tensor,
) -> None:
    """CUDA-graph-safe ring-buffer record of the newly drafted local token index."""
    num_tokens = sampled_local.shape[0]
    if num_tokens == 0:
        return
    window = _normalize_draft_repeat_window(int(recent_buf.shape[1]))
    if HAS_TRITON and sampled_local.is_cuda:
        _record_draft_recent_token_kernel[(num_tokens,)](
            sampled_local,
            idx_mapping,
            draft_step,
            recent_buf,
            WINDOW=window,
            num_warps=1,
        )
        return
    step = int(draft_step.item())
    slot = step % window
    for t in range(num_tokens):
        rs = int(idx_mapping[t].item())
        if rs < 0:
            continue
        recent_buf[rs, slot] = int(sampled_local[t].item())


# ---------------------------------------------------------------------------
# Breakthrough A (#493): Indexer-Guided Block-Shared Fresh-BF16 QSA Prefill
# ---------------------------------------------------------------------------
# Accelerates QSA prefill WITHOUT blinding LongCtx (zero target weight mod / zero pruning):
#   1. `_qsa_scatter_grouped_blocks_kernel`: broadcasts group-level Lightning-Indexer top-k
#      distant blocks (< vis_lo) + exact causal intra-group local blocks ([vis_lo, v_t))
#      into `block_indices[N, block_topk]` with zero duplicates and zero -1 holes.
#   2. `_qsa_bf16_grouped_prefill_kernel`: BF16 Tensor-Core sparse prefill sharing one
#      contiguous K/V load across BLOCK_Q=16 queries (16x less HBM traffic, 0 tq25 dequant).
#   3. `_qsa_bf16_exact_prefill_kernel`: BF16 Tensor-Core exact sparse prefill for exact-tail
#      tokens (and G=1 fresh prefill), eliminating quantized-KV dequant on fresh prompts.

if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_rows", "k_far", "eff_block_topk", "block_topk"])
    def _qsa_scatter_grouped_blocks_kernel(
        row_is_tail_ptr,
        row_src_idx_ptr,
        row_vis_lo_ptr,
        visible_blocks_ptr,
        grp_blocks_ptr,
        tail_blocks_ptr,
        block_indices_ptr,
        eff_visible_ptr,
        stride_gb,
        stride_tb,
        stride_out,
        num_rows,
        k_far,
        eff_block_topk,
        block_topk,
        BLOCK_C: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        if row >= num_rows:
            return
        is_tail = tl.load(row_is_tail_ptr + row)
        src = tl.load(row_src_idx_ptr + row).to(tl.int64)
        v_t = tl.load(visible_blocks_ptr + row)
        cols = tl.arange(0, BLOCK_C)
        in_out = cols < block_topk
        if is_tail != 0:
            in_eff = cols < eff_block_topk
            val = tl.load(
                tail_blocks_ptr + src * stride_tb + tl.minimum(cols, eff_block_topk - 1),
                mask=in_eff,
                other=-1,
            )
            val = tl.where(in_eff, val, -1)
            tl.store(block_indices_ptr + row.to(tl.int64) * stride_out + cols, val, mask=in_out)
            tl.store(eff_visible_ptr + row, tl.minimum(v_t, eff_block_topk))
        else:
            if v_t <= eff_block_topk:
                val = tl.where(cols < v_t, cols, -1)
                tl.store(block_indices_ptr + row.to(tl.int64) * stride_out + cols, val, mask=in_out)
                tl.store(eff_visible_ptr + row, v_t)
            else:
                v_lo = tl.load(row_vis_lo_ptr + row)
                n_local = tl.minimum(
                    tl.maximum(0, v_t - v_lo),
                    tl.maximum(0, eff_block_topk - k_far),
                )
                far_mask = cols < k_far
                far_val = tl.load(
                    grp_blocks_ptr + src * stride_gb + tl.minimum(cols, tl.maximum(1, k_far) - 1),
                    mask=far_mask,
                    other=-1,
                )
                loc_val = v_lo + (cols - k_far)
                val = tl.where(
                    far_mask,
                    far_val,
                    tl.where(cols < k_far + n_local, loc_val, -1),
                )
                tl.store(block_indices_ptr + row.to(tl.int64) * stride_out + cols, val, mask=in_out)
                tl.store(eff_visible_ptr + row, tl.minimum(v_t, k_far + n_local))

    @triton.jit(do_not_specialize=["k_far", "num_sub"])
    def _qsa_bf16_grouped_prefill_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        gate_ptr,
        out_ptr,
        grp_lo_ptr,
        grp_hi_ptr,
        grp_req_base_ptr,
        grp_vis_lo_ptr,
        grp_parent_ptr,
        grp_blocks_ptr,
        softmax_scale,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_gt,
        stride_gh,
        stride_ot,
        stride_oh,
        stride_gb,
        k_far,
        num_sub,
        BLOCK_Q: tl.constexpr,
        BLOCK_N: tl.constexpr,
        LOCAL_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HAS_GATE: tl.constexpr,
    ) -> None:
        sub_id = tl.program_id(0)
        hq = tl.program_id(1)
        if sub_id >= num_sub:
            return
        hkv = hq // GROUP_SIZE
        g_lo = tl.load(grp_lo_ptr + sub_id)
        g_hi = tl.load(grp_hi_ptr + sub_id)
        req_base = tl.load(grp_req_base_ptr + sub_id)
        vis_lo = tl.load(grp_vis_lo_ptr + sub_id)
        parent_g = tl.load(grp_parent_ptr + sub_id).to(tl.int64)

        offs_q = tl.arange(0, BLOCK_Q)
        offs_d = tl.arange(0, HEAD_DIM)
        q_global = g_lo + offs_q
        q_valid = q_global < g_hi
        q_local_pos = q_global - req_base
        safe_qg = tl.where(q_valid, q_global, 0).to(tl.int64)

        q_tile = tl.load(
            q_ptr + safe_qg[:, None] * stride_qt + hq.to(tl.int64) * stride_qh + offs_d[None, :],
            mask=q_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        m_i = tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_Q, HEAD_DIM), dtype=tl.float32)

        # Phase 1: Shared distant Lightning-Indexer blocks (< vis_lo, strictly causal for all queries)
        BLOCKS_PER_TILE: tl.constexpr = BLOCK_N // COMPRESS_RATIO
        offs_n = tl.arange(0, BLOCK_N)
        blk_lane = offs_n // COMPRESS_RATIO
        sub_lane = offs_n % COMPRESS_RATIO
        num_far = tl.minimum(vis_lo, k_far)
        is_dense_far = vis_lo <= k_far
        for b0 in range(0, num_far, BLOCKS_PER_TILE):
            b_col = b0 + blk_lane
            b_in = b_col < num_far
            blk_id = tl.where(
                is_dense_far,
                b_col,
                tl.load(
                    grp_blocks_ptr + parent_g * stride_gb + tl.minimum(b_col, tl.maximum(1, k_far) - 1),
                    mask=b_in & (~is_dense_far),
                    other=-1,
                ),
            )
            tok_local = blk_id * COMPRESS_RATIO + sub_lane
            tok_valid = b_in & (blk_id >= 0) & (blk_id < vis_lo)
            tok_global = tl.where(tok_valid, req_base + tok_local, 0).to(tl.int64)
            k_tile = tl.load(
                k_ptr + tok_global[:, None] * stride_kt + hkv.to(tl.int64) * stride_kh + offs_d[None, :],
                mask=tok_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * softmax_scale
            ok = q_valid[:, None] & tok_valid[None, :] & (tok_local[None, :] <= q_local_pos[:, None])
            qk = tl.where(ok, qk, -float("inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            has_any = m_new > -1.0e20
            alpha = tl.where(has_any & (m_i > -1.0e20), tl.exp(m_i - m_new), 0.0)
            p = tl.where(ok, tl.exp(qk - m_new[:, None]), 0.0)
            v_tile = tl.load(
                v_ptr + tok_global[:, None] * stride_vt + hkv.to(tl.int64) * stride_vh + offs_d[None, :],
                mask=tok_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        # Phase 2: Exact contiguous causal intra-group tokens [vis_lo * COMPRESS_RATIO, g_hi - req_base)
        local_start = vis_lo * COMPRESS_RATIO
        local_end = g_hi - req_base
        offs_loc = tl.arange(0, LOCAL_N)
        for loc0 in range(local_start, local_end, LOCAL_N):
            loc_pos = loc0 + offs_loc
            loc_valid = loc_pos < local_end
            loc_global = tl.where(loc_valid, req_base + loc_pos, 0).to(tl.int64)
            k_loc = tl.load(
                k_ptr + loc_global[:, None] * stride_kt + hkv.to(tl.int64) * stride_kh + offs_d[None, :],
                mask=loc_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            qk = tl.dot(q_tile, tl.trans(k_loc), out_dtype=tl.float32) * softmax_scale
            ok = q_valid[:, None] & loc_valid[None, :] & (loc_pos[None, :] <= q_local_pos[:, None])
            qk = tl.where(ok, qk, -float("inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            has_any = m_new > -1.0e20
            alpha = tl.where(has_any & (m_i > -1.0e20), tl.exp(m_i - m_new), 0.0)
            p = tl.where(ok, tl.exp(qk - m_new[:, None]), 0.0)
            v_loc = tl.load(
                v_ptr + loc_global[:, None] * stride_vt + hkv.to(tl.int64) * stride_vh + offs_d[None, :],
                mask=loc_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_loc, out_dtype=tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        if HAS_GATE:
            out = out.to(out_ptr.dtype.element_ty).to(tl.float32)
            g_val = tl.load(
                gate_ptr + safe_qg[:, None] * stride_gt + hq.to(tl.int64) * stride_gh + offs_d[None, :],
                mask=q_valid[:, None],
                other=0.0,
            ).to(tl.float32)
            out = out * tl.sigmoid(g_val)
        tl.store(
            out_ptr + safe_qg[:, None] * stride_ot + hq.to(tl.int64) * stride_oh + offs_d[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=q_valid[:, None],
        )

    @triton.jit(do_not_specialize=["k_far", "num_sub", "num_cache_blocks", "page_table_width"])
    def _qsa_paged_grouped_prefill_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_table_ptr,
        gate_ptr,
        out_ptr,
        grp_lo_ptr,
        grp_hi_ptr,
        grp_req_ptr,
        grp_lpos_base_ptr,
        grp_vis_lo_ptr,
        grp_parent_ptr,
        grp_blocks_ptr,
        softmax_scale,
        v_out_scale,
        stride_qt,
        stride_qh,
        stride_kb,
        stride_kp,
        stride_kh,
        stride_vb,
        stride_vp,
        stride_vh,
        stride_bt,
        stride_gt,
        stride_gh,
        stride_ot,
        stride_oh,
        stride_gb,
        k_far,
        num_sub,
        num_cache_blocks,
        page_table_width,
        PAGE_SIZE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_N: tl.constexpr,
        LOCAL_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HAS_GATE: tl.constexpr,
    ) -> None:
        sub_id = tl.program_id(0)
        hq = tl.program_id(1)
        if sub_id >= num_sub:
            return
        hkv = hq // GROUP_SIZE
        g_lo = tl.load(grp_lo_ptr + sub_id)
        g_hi = tl.load(grp_hi_ptr + sub_id)
        req_id = tl.load(grp_req_ptr + sub_id).to(tl.int64)
        lpos_base = tl.load(grp_lpos_base_ptr + sub_id)
        vis_lo = tl.load(grp_vis_lo_ptr + sub_id)
        parent_g = tl.load(grp_parent_ptr + sub_id).to(tl.int64)

        offs_q = tl.arange(0, BLOCK_Q)
        offs_d = tl.arange(0, HEAD_DIM)
        q_global = g_lo + offs_q
        q_valid = q_global < g_hi
        q_lpos = lpos_base + offs_q
        safe_qg = tl.where(q_valid, q_global, 0).to(tl.int64)

        q_tile = tl.load(
            q_ptr + safe_qg[:, None] * stride_qt + hq.to(tl.int64) * stride_qh + offs_d[None, :],
            mask=q_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        m_i = tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_Q, HEAD_DIM), dtype=tl.float32)

        # Phase 1: Shared distant Lightning-Indexer blocks (< vis_lo) from paged BF16/FP8 KV cache
        BLOCKS_PER_TILE: tl.constexpr = BLOCK_N // COMPRESS_RATIO
        offs_n = tl.arange(0, BLOCK_N)
        blk_lane = offs_n // COMPRESS_RATIO
        sub_lane = offs_n % COMPRESS_RATIO
        num_far = tl.minimum(vis_lo, k_far)
        is_dense_far = vis_lo <= k_far
        bt_row = block_table_ptr + req_id * stride_bt
        for b0 in range(0, num_far, BLOCKS_PER_TILE):
            b_col = b0 + blk_lane
            b_in = b_col < num_far
            blk_id = tl.where(
                is_dense_far,
                b_col,
                tl.load(
                    grp_blocks_ptr + parent_g * stride_gb + tl.minimum(b_col, tl.maximum(1, k_far) - 1),
                    mask=b_in & (~is_dense_far),
                    other=-1,
                ),
            )
            tok_lpos = blk_id * COMPRESS_RATIO + sub_lane
            tok_valid = b_in & (blk_id >= 0) & (blk_id < vis_lo) & (tok_lpos >= 0)
            safe_tlpos = tl.where(tok_valid, tok_lpos, 0)
            l_page = safe_tlpos // PAGE_SIZE
            p_off = (safe_tlpos % PAGE_SIZE).to(tl.int64)
            tok_valid = tok_valid & (l_page < page_table_width)
            p_page = tl.load(
                bt_row + tl.minimum(l_page, tl.maximum(1, page_table_width) - 1),
                mask=tok_valid,
                other=-1,
            )
            tok_valid = tok_valid & (p_page >= 0) & (p_page < num_cache_blocks)
            safe_pp = tl.where(tok_valid, p_page, 0).to(tl.int64)
            k_tile = tl.load(
                k_cache_ptr
                + safe_pp[:, None] * stride_kb
                + p_off[:, None] * stride_kp
                + hkv.to(tl.int64) * stride_kh
                + offs_d[None, :],
                mask=tok_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * softmax_scale
            ok = q_valid[:, None] & tok_valid[None, :] & (tok_lpos[None, :] <= q_lpos[:, None])
            qk = tl.where(ok, qk, -float("inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            has_any = m_new > -1.0e20
            alpha = tl.where(has_any & (m_i > -1.0e20), tl.exp(m_i - m_new), 0.0)
            p = tl.where(ok, tl.exp(qk - m_new[:, None]), 0.0)
            v_tile = tl.load(
                v_cache_ptr
                + safe_pp[:, None] * stride_vb
                + p_off[:, None] * stride_vp
                + hkv.to(tl.int64) * stride_vh
                + offs_d[None, :],
                mask=tok_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        # Phase 2: Exact causal intra-group tokens [vis_lo * COMPRESS_RATIO, lpos_base + (g_hi - g_lo))
        local_start = vis_lo * COMPRESS_RATIO
        local_end = lpos_base + (g_hi - g_lo)
        offs_loc = tl.arange(0, LOCAL_N)
        for loc0 in range(local_start, local_end, LOCAL_N):
            loc_pos = loc0 + offs_loc
            loc_valid = (loc_pos >= 0) & (loc_pos < local_end)
            safe_loc = tl.where(loc_valid, loc_pos, 0)
            l_page = safe_loc // PAGE_SIZE
            p_off = (safe_loc % PAGE_SIZE).to(tl.int64)
            loc_valid = loc_valid & (l_page < page_table_width)
            p_page = tl.load(
                bt_row + tl.minimum(l_page, tl.maximum(1, page_table_width) - 1),
                mask=loc_valid,
                other=-1,
            )
            loc_valid = loc_valid & (p_page >= 0) & (p_page < num_cache_blocks)
            safe_pp = tl.where(loc_valid, p_page, 0).to(tl.int64)
            k_loc = tl.load(
                k_cache_ptr
                + safe_pp[:, None] * stride_kb
                + p_off[:, None] * stride_kp
                + hkv.to(tl.int64) * stride_kh
                + offs_d[None, :],
                mask=loc_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            qk = tl.dot(q_tile, tl.trans(k_loc), out_dtype=tl.float32) * softmax_scale
            ok = q_valid[:, None] & loc_valid[None, :] & (loc_pos[None, :] <= q_lpos[:, None])
            qk = tl.where(ok, qk, -float("inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            has_any = m_new > -1.0e20
            alpha = tl.where(has_any & (m_i > -1.0e20), tl.exp(m_i - m_new), 0.0)
            p = tl.where(ok, tl.exp(qk - m_new[:, None]), 0.0)
            v_loc = tl.load(
                v_cache_ptr
                + safe_pp[:, None] * stride_vb
                + p_off[:, None] * stride_vp
                + hkv.to(tl.int64) * stride_vh
                + offs_d[None, :],
                mask=loc_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_loc, out_dtype=tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, v_out_scale / l_i, 0.0)
        out = acc * inv_l[:, None]
        if HAS_GATE:
            out = out.to(out_ptr.dtype.element_ty).to(tl.float32)
            g_val = tl.load(
                gate_ptr + safe_qg[:, None] * stride_gt + hq.to(tl.int64) * stride_gh + offs_d[None, :],
                mask=q_valid[:, None],
                other=0.0,
            ).to(tl.float32)
            out = out * tl.sigmoid(g_val)
        tl.store(
            out_ptr + safe_qg[:, None] * stride_ot + hq.to(tl.int64) * stride_oh + offs_d[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=q_valid[:, None],
        )

    @triton.jit(do_not_specialize=["num_exact", "selection_width"])
    def _qsa_bf16_exact_prefill_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        gate_ptr,
        out_ptr,
        logical_indices_ptr,
        row_ids_ptr,
        token_to_req_ptr,
        req_base_ptr,
        softmax_scale,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_gt,
        stride_gh,
        stride_ot,
        stride_oh,
        stride_li,
        num_exact,
        selection_width,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HAS_GATE: tl.constexpr,
    ) -> None:
        idx = tl.program_id(0)
        hkv = tl.program_id(1)
        if idx >= num_exact:
            return
        row = tl.load(row_ids_ptr + idx).to(tl.int64)
        req = tl.load(token_to_req_ptr + row)
        req_base = tl.load(req_base_ptr + req)
        valid_cnt = tl.load(logical_indices_ptr + row * stride_li + selection_width)

        offs_h = tl.arange(0, BLOCK_M)
        h_valid = offs_h < GROUP_SIZE
        hq = hkv * GROUP_SIZE + tl.where(h_valid, offs_h, 0)
        offs_d = tl.arange(0, HEAD_DIM)
        q_tile = tl.load(
            q_ptr + row * stride_qt + hq[:, None].to(tl.int64) * stride_qh + offs_d[None, :],
            mask=h_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        offs_n = tl.arange(0, BLOCK_N)
        for c0 in range(0, valid_cnt, BLOCK_N):
            c_idx = c0 + offs_n
            c_in = c_idx < valid_cnt
            tok_local = tl.load(
                logical_indices_ptr + row * stride_li + tl.minimum(c_idx, tl.maximum(1, selection_width) - 1),
                mask=c_in,
                other=-1,
            )
            tok_valid = c_in & (tok_local >= 0)
            tok_global = tl.where(tok_valid, req_base + tok_local, 0).to(tl.int64)
            k_tile = tl.load(
                k_ptr + tok_global[:, None] * stride_kt + hkv.to(tl.int64) * stride_kh + offs_d[None, :],
                mask=tok_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * softmax_scale
            ok = h_valid[:, None] & tok_valid[None, :]
            qk = tl.where(ok, qk, -float("inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            has_any = m_new > -1.0e20
            alpha = tl.where(has_any & (m_i > -1.0e20), tl.exp(m_i - m_new), 0.0)
            p = tl.where(ok, tl.exp(qk - m_new[:, None]), 0.0)
            v_tile = tl.load(
                v_ptr + tok_global[:, None] * stride_vt + hkv.to(tl.int64) * stride_vh + offs_d[None, :],
                mask=tok_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        if HAS_GATE:
            out = out.to(out_ptr.dtype.element_ty).to(tl.float32)
            g_val = tl.load(
                gate_ptr + row * stride_gt + hq[:, None].to(tl.int64) * stride_gh + offs_d[None, :],
                mask=h_valid[:, None],
                other=0.0,
            ).to(tl.float32)
            out = out * tl.sigmoid(g_val)
        tl.store(
            out_ptr + row * stride_ot + hq[:, None].to(tl.int64) * stride_oh + offs_d[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=h_valid[:, None],
        )


def qsa_scatter_grouped_blocks(
    row_is_tail: torch.Tensor,
    row_src_idx: torch.Tensor,
    row_vis_lo: torch.Tensor,
    visible_blocks: torch.Tensor,
    grp_blocks: torch.Tensor,
    tail_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    eff_block_topk: int,
) -> torch.Tensor:
    """Scatter grouped distant blocks + exact causal local blocks into `block_indices`; return `eff_visible`."""
    num_rows, block_topk = int(block_indices.shape[0]), int(block_indices.shape[1])
    eff_visible = torch.empty((num_rows,), dtype=visible_blocks.dtype, device=block_indices.device)
    if num_rows == 0:
        return eff_visible
    k_far = int(grp_blocks.shape[1]) if grp_blocks.ndim == 2 else 0
    if HAS_TRITON and block_indices.is_cuda:
        block_c = max(16, triton.next_power_of_2(block_topk))
        _qsa_scatter_grouped_blocks_kernel[(num_rows,)](
            row_is_tail,
            row_src_idx,
            row_vis_lo,
            visible_blocks,
            grp_blocks,
            tail_blocks,
            block_indices,
            eff_visible,
            grp_blocks.stride(0) if grp_blocks.numel() > 0 else 1,
            tail_blocks.stride(0) if tail_blocks.numel() > 0 else 1,
            block_indices.stride(0),
            num_rows,
            k_far,
            int(eff_block_topk),
            block_topk,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return eff_visible

    # Exact CPU reference path
    block_indices.fill_(-1)
    for r in range(num_rows):
        v_t = int(visible_blocks[r].item())
        src = int(row_src_idx[r].item())
        if int(row_is_tail[r].item()) != 0:
            block_indices[r, :eff_block_topk] = tail_blocks[src, :eff_block_topk]
            eff_visible[r] = min(v_t, eff_block_topk)
        elif v_t <= eff_block_topk:
            if v_t > 0:
                block_indices[r, :v_t] = torch.arange(v_t, dtype=torch.int32, device=block_indices.device)
            eff_visible[r] = v_t
        else:
            v_lo = int(row_vis_lo[r].item())
            n_loc = min(max(0, v_t - v_lo), max(0, eff_block_topk - k_far))
            if k_far > 0:
                block_indices[r, :k_far] = grp_blocks[src, :k_far]
            if n_loc > 0:
                block_indices[r, k_far : k_far + n_loc] = torch.arange(
                    v_lo, v_lo + n_loc, dtype=torch.int32, device=block_indices.device
                )
            eff_visible[r] = min(v_t, k_far + n_loc)
    return eff_visible


def qsa_bf16_grouped_fresh_prefill(
    query: torch.Tensor,
    fresh_k: torch.Tensor,
    fresh_v: torch.Tensor,
    grp_lo: torch.Tensor,
    grp_hi: torch.Tensor,
    grp_req_base: torch.Tensor,
    grp_vis_lo: torch.Tensor,
    grp_parent: torch.Tensor,
    grp_blocks: torch.Tensor,
    *,
    output: torch.Tensor,
    output_gate: torch.Tensor | None = None,
    compress_ratio: int = 4,
) -> torch.Tensor:
    """Block-shared BF16 Tensor-Core sparse prefill over contiguous fresh K/V (`BLOCK_Q=16`)."""
    num_sub = int(grp_lo.shape[0])
    if num_sub == 0:
        return output
    _, num_q_heads, head_dim = query.shape
    num_kv_heads = int(fresh_k.shape[1])
    group_size = num_q_heads // num_kv_heads
    k_far = int(grp_blocks.shape[1]) if grp_blocks.ndim == 2 else 0
    softmax_scale = head_dim ** -0.5
    has_gate = output_gate is not None
    gate_view = output_gate.view_as(output) if has_gate else output

    if HAS_TRITON and query.is_cuda and fresh_k.is_cuda:
        low_smem = _is_low_smem_cuda(query.device)
        _qsa_bf16_grouped_prefill_kernel[(num_sub, num_q_heads)](
            query,
            fresh_k,
            fresh_v,
            gate_view,
            output,
            grp_lo,
            grp_hi,
            grp_req_base,
            grp_vis_lo,
            grp_parent,
            grp_blocks,
            softmax_scale,
            query.stride(0),
            query.stride(1),
            fresh_k.stride(0),
            fresh_k.stride(1),
            fresh_v.stride(0),
            fresh_v.stride(1),
            gate_view.stride(0),
            gate_view.stride(1),
            output.stride(0),
            output.stride(1),
            grp_blocks.stride(0) if grp_blocks.numel() > 0 else 1,
            k_far,
            num_sub,
            BLOCK_Q=16,
            BLOCK_N=32 if low_smem else 64,
            LOCAL_N=32,
            HEAD_DIM=head_dim,
            COMPRESS_RATIO=int(compress_ratio),
            GROUP_SIZE=group_size,
            HAS_GATE=has_gate,
            num_warps=4,
            num_stages=1 if low_smem else 2,
        )
        return output

    # Exact CPU reference path
    for s in range(num_sub):
        lo = int(grp_lo[s].item())
        hi = int(grp_hi[s].item())
        rb = int(grp_req_base[s].item())
        vlo = int(grp_vis_lo[s].item())
        pg = int(grp_parent[s].item())
        far_blks = [int(b) for b in grp_blocks[pg, : min(vlo, k_far)].tolist() if 0 <= int(b) < vlo]
        far_toks = [b * compress_ratio + o for b in far_blks for o in range(compress_ratio)]
        loc_toks = list(range(vlo * compress_ratio, hi - rb))
        all_toks = far_toks + loc_toks
        if not all_toks:
            continue
        t_idx = torch.tensor(all_toks, dtype=torch.long, device=query.device)
        k_sel = fresh_k[rb + t_idx].float()  # [M, Hkv, D]
        v_sel = fresh_v[rb + t_idx].float()
        for qg in range(lo, hi):
            qpos = qg - rb
            mask = t_idx <= qpos
            for hq in range(num_q_heads):
                hkv = hq // group_size
                qv = query[qg, hq].float()
                scores = (k_sel[:, hkv] @ qv) * softmax_scale
                scores = scores.masked_fill(~mask, float("-inf"))
                probs = torch.softmax(scores, dim=0)
                probs = torch.where(mask, probs, torch.zeros_like(probs))
                out_v = probs @ v_sel[:, hkv]
                if has_gate:
                    out_v = out_v.to(output.dtype).float() * torch.sigmoid(gate_view[qg, hq].float())
                output[qg, hq] = out_v.to(output.dtype)
    return output


def qsa_bf16_exact_fresh_prefill(
    query: torch.Tensor,
    fresh_k: torch.Tensor,
    fresh_v: torch.Tensor,
    logical_indices: torch.Tensor,
    row_ids: torch.Tensor,
    token_to_req: torch.Tensor,
    req_base: torch.Tensor,
    *,
    output: torch.Tensor,
    output_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact per-token BF16 Tensor-Core sparse prefill over contiguous fresh K/V."""
    num_exact = int(row_ids.shape[0])
    if num_exact == 0:
        return output
    _, num_q_heads, head_dim = query.shape
    num_kv_heads = int(fresh_k.shape[1])
    group_size = num_q_heads // num_kv_heads
    selection_width = int(logical_indices.shape[1]) - 1
    softmax_scale = head_dim ** -0.5
    has_gate = output_gate is not None
    gate_view = output_gate.view_as(output) if has_gate else output

    if HAS_TRITON and query.is_cuda and fresh_k.is_cuda:
        low_smem = _is_low_smem_cuda(query.device)
        block_m = max(16, triton.next_power_of_2(group_size))
        _qsa_bf16_exact_prefill_kernel[(num_exact, num_kv_heads)](
            query,
            fresh_k,
            fresh_v,
            gate_view,
            output,
            logical_indices,
            row_ids,
            token_to_req,
            req_base,
            softmax_scale,
            query.stride(0),
            query.stride(1),
            fresh_k.stride(0),
            fresh_k.stride(1),
            fresh_v.stride(0),
            fresh_v.stride(1),
            gate_view.stride(0),
            gate_view.stride(1),
            output.stride(0),
            output.stride(1),
            logical_indices.stride(0),
            num_exact,
            selection_width,
            BLOCK_M=block_m,
            BLOCK_N=32 if low_smem else 64,
            HEAD_DIM=head_dim,
            GROUP_SIZE=group_size,
            HAS_GATE=has_gate,
            num_warps=4,
            num_stages=1 if low_smem else 2,
        )
        return output

    # Exact CPU reference path
    for i in range(num_exact):
        row = int(row_ids[i].item())
        req = int(token_to_req[row].item())
        rb = int(req_base[req].item())
        cnt = int(logical_indices[row, selection_width].item())
        if cnt <= 0:
            continue
        toks = logical_indices[row, :cnt]
        toks = toks[toks >= 0].long()
        if toks.numel() == 0:
            continue
        k_sel = fresh_k[rb + toks].float()
        v_sel = fresh_v[rb + toks].float()
        for hq in range(num_q_heads):
            hkv = hq // group_size
            qv = query[row, hq].float()
            scores = (k_sel[:, hkv] @ qv) * softmax_scale
            probs = torch.softmax(scores, dim=0)
            out_v = probs @ v_sel[:, hkv]
            if has_gate:
                out_v = out_v.to(output.dtype).float() * torch.sigmoid(gate_view[row, hq].float())
            output[row, hq] = out_v.to(output.dtype)
    return output


def qsa_paged_grouped_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    grp_lo: torch.Tensor,
    grp_hi: torch.Tensor,
    grp_req: torch.Tensor,
    grp_lpos_base: torch.Tensor,
    grp_vis_lo: torch.Tensor,
    grp_parent: torch.Tensor,
    grp_blocks: torch.Tensor,
    *,
    output: torch.Tensor,
    output_gate: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    compress_ratio: int = 4,
) -> torch.Tensor:
    """Block-shared BF16/FP8 Tensor-Core sparse prefill over paged KV cache (`BLOCK_Q=16`).

    Works for BOTH fresh and chunked prefill on native BF16 and FP8-e4m3 QSA KV caches
    (`state is None`), sharing every loaded K/V tile across up to 16 queries (`16x` less HBM).
    """
    num_sub = int(grp_lo.shape[0])
    if num_sub == 0:
        return output
    _, num_q_heads, head_dim = query.shape
    num_cache_blocks, page_size, num_kv_heads, _ = key_cache.shape
    group_size = num_q_heads // num_kv_heads
    k_far = int(grp_blocks.shape[1]) if grp_blocks.ndim == 2 else 0
    softmax_scale = (head_dim ** -0.5) * (float(k_scale) if k_scale is not None else 1.0)
    v_out_scale = float(v_scale) if v_scale is not None else 1.0
    has_gate = output_gate is not None
    gate_view = output_gate.view_as(output) if has_gate else output

    if HAS_TRITON and query.is_cuda and key_cache.is_cuda:
        low_smem = _is_low_smem_cuda(query.device)
        _qsa_paged_grouped_prefill_kernel[(num_sub, num_q_heads)](
            query,
            key_cache,
            value_cache,
            block_table,
            gate_view,
            output,
            grp_lo,
            grp_hi,
            grp_req,
            grp_lpos_base,
            grp_vis_lo,
            grp_parent,
            grp_blocks,
            softmax_scale,
            v_out_scale,
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            block_table.stride(0),
            gate_view.stride(0),
            gate_view.stride(1),
            output.stride(0),
            output.stride(1),
            grp_blocks.stride(0) if grp_blocks.numel() > 0 else 1,
            k_far,
            num_sub,
            int(num_cache_blocks),
            int(block_table.shape[1]),
            PAGE_SIZE=int(page_size),
            BLOCK_Q=16,
            BLOCK_N=32 if low_smem else 64,
            LOCAL_N=32,
            HEAD_DIM=head_dim,
            COMPRESS_RATIO=int(compress_ratio),
            GROUP_SIZE=group_size,
            HAS_GATE=has_gate,
            num_warps=4,
            num_stages=1 if low_smem else 2,
        )
        return output

    # Exact CPU reference path
    for s in range(num_sub):
        lo = int(grp_lo[s].item())
        hi = int(grp_hi[s].item())
        req = int(grp_req[s].item())
        lbase = int(grp_lpos_base[s].item())
        vlo = int(grp_vis_lo[s].item())
        pg = int(grp_parent[s].item())
        far_blks = [int(b) for b in grp_blocks[pg, : min(vlo, k_far)].tolist() if 0 <= int(b) < vlo]
        far_toks = [b * compress_ratio + o for b in far_blks for o in range(compress_ratio)]
        loc_toks = list(range(vlo * compress_ratio, lbase + (hi - lo)))
        all_toks = [t for t in (far_toks + loc_toks) if t >= 0]
        if not all_toks:
            continue
        t_idx = torch.tensor(all_toks, dtype=torch.long, device=query.device)
        pages = block_table[req, t_idx // page_size].long()
        offs = (t_idx % page_size).long()
        k_sel = key_cache[pages, offs].float()
        v_sel = value_cache[pages, offs].float()
        for qg in range(lo, hi):
            qpos = lbase + (qg - lo)
            mask = t_idx <= qpos
            for hq in range(num_q_heads):
                hkv = hq // group_size
                qv = query[qg, hq].float()
                scores = (k_sel[:, hkv] @ qv) * softmax_scale
                scores = scores.masked_fill(~mask, float("-inf"))
                probs = torch.softmax(scores, dim=0)
                probs = torch.where(mask, probs, torch.zeros_like(probs))
                out_v = (probs @ v_sel[:, hkv]) * v_out_scale
                if has_gate:
                    out_v = out_v.to(output.dtype).float() * torch.sigmoid(gate_view[qg, hq].float())
                output[qg, hq] = out_v.to(output.dtype)
    return output


# ---------------------------------------------------------------------------
# Breakthrough B2 (#504 Task 2): Cascaded Multi-Block DFlash2 (block_size=8 x N)
# ---------------------------------------------------------------------------
# Runs DFlash2-W4A16 at its exact trained block_size (8 tokens = 1 anchor + 7 MASK)
# across N cascaded blocks inside ONE SINGLE FULL CUDA GRAPH:
#   Block 0: [bonus, MASK x 7] @ [P .. P+7]      -> drafts d_1..d_7, writes KV[P..P+7]
#   Block 1: [d_7,   MASK x 7] @ [P+7 .. P+14]   -> drafts d_8..d_14, overwrites KV[P+7], writes KV[P+8..P+14]
#   Block b: [d_{7b},MASK x 7] @ [P+7b .. P+7b+7]-> drafts d_{7b+1}..d_{7b+7}
# Zero host-device syncs, zero target weight mod, zero target pruning!

if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_reqs", "block_table_stride", "max_model_len"])
    def _advance_dflash_cascade_block_kernel(
        input_ids_ptr,
        positions_ptr,
        seq_lens_ptr,
        slot_mapping_ptr,
        block_table_ptr,
        sample_pos_ptr,
        prev_blk_tokens_ptr,
        stride_prev_row,
        num_reqs,
        block_table_stride,
        block_size: tl.constexpr,
        max_model_len,
        Q_PER_REQ: tl.constexpr,
        STEP_K: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PAD_SLOT_ID: tl.constexpr,
        ADVANCE_STATE: tl.constexpr,
    ) -> None:
        req = tl.program_id(0)
        if req >= num_reqs:
            return
        cur_seq = tl.load(seq_lens_ptr + req)
        if cur_seq <= 0:
            return

        q_base = req * Q_PER_REQ
        q_offs = tl.arange(0, BLOCK_Q)
        q_mask = q_offs < Q_PER_REQ
        old_pos = tl.load(positions_ptr + q_base + q_offs, mask=q_mask, other=0)
        if ADVANCE_STATE:
            new_pos = old_pos + STEP_K
            in_bounds = q_mask & (new_pos < max_model_len)
            clamped_pos = tl.minimum(new_pos, max_model_len - 1)
            tl.store(positions_ptr + q_base + q_offs, clamped_pos, mask=q_mask)
            # Anchor of next block = last drafted token of previous block (d_{STEP_K * b})
            anchor_tok = tl.load(
                prev_blk_tokens_ptr + req.to(tl.int64) * stride_prev_row + (STEP_K - 1)
            )
            tl.store(input_ids_ptr + q_base, anchor_tok.to(input_ids_ptr.dtype.element_ty))
            tl.store(seq_lens_ptr + req, tl.minimum(cur_seq + STEP_K, max_model_len))
            s_base = req * STEP_K
            s_offs = tl.arange(0, BLOCK_S)
            s_mask = s_offs < STEP_K
            old_sp = tl.load(sample_pos_ptr + s_base + s_offs, mask=s_mask, other=0)
            tl.store(sample_pos_ptr + s_base + s_offs, old_sp + STEP_K, mask=s_mask)
        else:
            new_pos = old_pos
            in_bounds = q_mask & (new_pos >= 0) & (new_pos < max_model_len)

        b_num = tl.minimum(tl.maximum(new_pos, 0) // block_size, block_table_stride - 1)
        b_id = tl.load(
            block_table_ptr + req.to(tl.int64) * block_table_stride + b_num,
            mask=in_bounds,
            other=0,
        ).to(tl.int64)
        new_slot = tl.where(
            in_bounds & (b_id != 0),
            b_id * block_size + (new_pos % block_size),
            PAD_SLOT_ID,
        )
        tl.store(slot_mapping_ptr + q_base + q_offs, new_slot, mask=q_mask)


def advance_dflash_cascade_block(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_mappings: list[torch.Tensor],
    block_tables: list[torch.Tensor],
    block_sizes: list[int],
    sample_pos: torch.Tensor,
    prev_blk_tokens: torch.Tensor,
    *,
    num_reqs: int,
    q_per_req: int,
    step_k: int,
    max_model_len: int,
    pad_slot_id: int = -1,
) -> None:
    """In-place CUDA-graph-safe state advance between cascaded DFlash2 blocks."""
    if num_reqs <= 0 or not slot_mappings:
        return
    if HAS_TRITON and input_ids.is_cuda:
        block_q = max(8, triton.next_power_of_2(int(q_per_req)))
        block_s = max(8, triton.next_power_of_2(int(step_k)))
        for idx, (sm, bt, bs) in enumerate(zip(slot_mappings, block_tables, block_sizes)):
            _advance_dflash_cascade_block_kernel[(num_reqs,)](
                input_ids,
                positions,
                seq_lens,
                sm,
                bt,
                sample_pos,
                prev_blk_tokens,
                prev_blk_tokens.stride(0),
                int(num_reqs),
                int(bt.shape[1]),
                block_size=int(bs),
                max_model_len=int(max_model_len),
                Q_PER_REQ=int(q_per_req),
                STEP_K=int(step_k),
                BLOCK_Q=block_q,
                BLOCK_S=block_s,
                PAD_SLOT_ID=int(pad_slot_id),
                ADVANCE_STATE=(idx == 0),
                num_warps=1,
            )
        return

    # Exact CPU reference path
    for r in range(int(num_reqs)):
        cur_seq = int(seq_lens[r].item())
        if cur_seq <= 0:
            continue
        qb = r * q_per_req
        old_pos = positions[qb : qb + q_per_req].clone()
        new_pos = old_pos + step_k
        positions[qb : qb + q_per_req] = new_pos.clamp(max=max_model_len - 1)
        input_ids[qb] = prev_blk_tokens[r, step_k - 1].to(input_ids.dtype)
        seq_lens[r] = min(cur_seq + step_k, max_model_len)
        sb = r * step_k
        sample_pos[sb : sb + step_k] = sample_pos[sb : sb + step_k] + step_k
        for sm, bt, bs in zip(slot_mappings, block_tables, block_sizes):
            ncols = int(bt.shape[1])
            for j in range(q_per_req):
                np_j = int(new_pos[j].item())
                if 0 <= np_j < max_model_len:
                    bn = min(np_j // bs, ncols - 1)
                    bid = int(bt[r, bn].item())
                    sm[qb + j] = (bid * bs + (np_j % bs)) if bid != 0 else pad_slot_id
                else:
                    sm[qb + j] = pad_slot_id


# ---------------------------------------------------------------------------
# MTP Turbo 1-CG Primitives (#514):
#   1. qsa_prepare_main_only_stock: stock BF16/FP8 main Q/K/V prepare without indexer
#   2. compact_mtp_decode_topk: copy step-0 compacted top-k into MTP decode buffer (+64 recency slots)
#   3. fused_mtp_step_init_meta / fused_mtp_step_advance: 1-kernel replacement for all 7
#      per-step MTP bookkeeping kernels + O(1) newly-drafted token recency append
#   4. fused_shortlist_sample: 1-kernel bias + greedy/Murmur3-Gumbel + shortlist_ids gather
# ---------------------------------------------------------------------------

MTP_TOPK_EXTRA_SLOTS = 64

if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_tokens", "num_main_blocks"])
    def _qsa_prepare_main_only_stock_kernel(
        positions_ptr,
        pos_stride_axis,
        pos_stride_token,
        cos_sin_ptr,
        main_qkv_ptr,
        main_qkv_stride_token,
        main_q_norm_weight_ptr,
        main_k_norm_weight_ptr,
        main_eps,
        main_q_out_ptr,
        main_gate_out_ptr,
        main_kv_ptr,
        stride_c_block,
        stride_c_tok,
        stride_c_head,
        main_slots_ptr,
        main_k_scale,
        main_v_scale,
        num_tokens,
        num_main_blocks,
        IS_2D_POSITIONS: tl.constexpr,
        MROPE_H: tl.constexpr,
        MROPE_W: tl.constexpr,
        ROT_DIM: tl.constexpr,
        MAIN_HQ: tl.constexpr,
        MAIN_HK: tl.constexpr,
        MAIN_D: tl.constexpr,
        MAIN_PAGE_SIZE: tl.constexpr,
        IS_FP8_KV: tl.constexpr,
    ) -> None:
        main_pid = tl.program_id(0)
        token = (main_pid // (MAIN_HQ + MAIN_HK)).to(tl.int64)
        if token >= num_tokens:
            return
        head = main_pid % (MAIN_HQ + MAIN_HK)
        HALF: tl.constexpr = ROT_DIM // 2
        dims = tl.arange(0, MAIN_D)
        row = main_qkv_ptr + token * main_qkv_stride_token
        is_k = head >= MAIN_HQ
        kv_head = (head - MAIN_HQ).to(tl.int64)
        if is_k:
            src = row + (2 * MAIN_HQ + kv_head) * MAIN_D
            weight_ptr = main_k_norm_weight_ptr
        else:
            src = row + 2 * head * MAIN_D
            weight_ptr = main_q_norm_weight_ptr

        x = tl.load(src + dims).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / MAIN_D + main_eps)
        w = tl.load(weight_ptr + dims).to(tl.float32) + 1.0
        y_bf16 = (x * inv_rms * w).to(tl.bfloat16).to(tl.float32)

        in_rot = dims < ROT_DIM
        pair_idx = dims % HALF
        partner_dims = tl.where(dims < HALF, dims + HALF, dims - HALF)
        safe_partner = tl.where(in_rot, partner_dims, 0)
        xp = tl.load(src + safe_partner, mask=in_rot, other=0.0).to(tl.float32)
        wp = tl.load(weight_ptr + safe_partner, mask=in_rot, other=0.0).to(tl.float32) + 1.0
        yp = (xp * inv_rms * wp).to(tl.bfloat16).to(tl.float32)

        pos = tl.load(positions_ptr + token * pos_stride_token).to(tl.int64)
        if IS_2D_POSITIONS:
            pos_h = tl.load(positions_ptr + pos_stride_axis + token * pos_stride_token).to(tl.int64)
            pos_w = tl.load(positions_ptr + 2 * pos_stride_axis + token * pos_stride_token).to(tl.int64)
            is_h = (pair_idx % 3 == 1) & (pair_idx < 3 * MROPE_H)
            is_w = (pair_idx % 3 == 2) & (pair_idx < 3 * MROPE_W)
            pos_full = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos))
        else:
            pos_full = tl.full((MAIN_D,), 0, dtype=tl.int64) + pos

        cos_v = tl.load(cos_sin_ptr + pos_full * ROT_DIM + pair_idx, mask=in_rot, other=1.0).to(tl.float32)
        sin_v = tl.load(cos_sin_ptr + pos_full * ROT_DIM + HALF + pair_idx, mask=in_rot, other=0.0).to(tl.float32)
        signed_sin = tl.where(dims < HALF, -sin_v, sin_v)
        rot_val = (y_bf16 * cos_v + yp * signed_sin).to(tl.bfloat16).to(tl.float32)
        vec = tl.where(in_rot, rot_val, y_bf16)

        if is_k:
            slot = tl.load(main_slots_ptr + token).to(tl.int64)
            total_main_slots = num_main_blocks.to(tl.int64) * MAIN_PAGE_SIZE
            if slot >= 0 and slot < total_main_slots:
                dst = (
                    main_kv_ptr
                    + (slot // MAIN_PAGE_SIZE) * stride_c_block
                    + (slot % MAIN_PAGE_SIZE) * stride_c_tok
                    + kv_head * stride_c_head
                )
                v_in = tl.load(src + MAIN_HK * MAIN_D + dims).to(tl.bfloat16)
                if IS_FP8_KV:
                    k_store = (vec.to(tl.bfloat16).to(tl.float32) / main_k_scale).to(main_kv_ptr.dtype.element_ty)
                    v_store = (v_in.to(tl.float32) / main_v_scale).to(main_kv_ptr.dtype.element_ty)
                else:
                    k_store = vec.to(main_kv_ptr.dtype.element_ty)
                    v_store = v_in.to(main_kv_ptr.dtype.element_ty)
                tl.store(dst + dims, k_store)
                tl.store(dst + MAIN_D + dims, v_store)
        else:
            out = (token * MAIN_HQ + head) * MAIN_D
            tl.store(main_q_out_ptr + out + dims, vec.to(main_q_out_ptr.dtype.element_ty))
            gate = tl.load(src + MAIN_D + dims)
            tl.store(main_gate_out_ptr + out + dims, gate)

    @triton.jit(do_not_specialize=["num_reqs", "src_sel_width", "dst_sel_width"])
    def _compact_mtp_decode_topk_kernel(
        src_ptr,
        src_stride_row,
        last_token_indices_ptr,
        dst_ptr,
        dst_stride_row,
        num_reqs,
        src_sel_width,
        dst_sel_width,
        BLOCK_C: tl.constexpr,
    ) -> None:
        req = tl.program_id(0)
        if req >= num_reqs:
            return
        src_row = tl.load(last_token_indices_ptr + req).to(tl.int64)
        src_base = src_ptr + src_row * src_stride_row
        dst_base = dst_ptr + req.to(tl.int64) * dst_stride_row

        cnt = tl.load(src_base + src_sel_width)
        cnt = tl.minimum(tl.maximum(cnt, 0), src_sel_width)
        tl.store(dst_base + dst_sel_width, cnt)

        for off in range(0, dst_sel_width, BLOCK_C):
            cols = off + tl.arange(0, BLOCK_C)
            in_dst = cols < dst_sel_width
            in_src = cols < src_sel_width
            val = tl.load(src_base + cols, mask=in_src, other=-1)
            tl.store(dst_base + cols, tl.where(in_src, val, -1), mask=in_dst)

    @triton.jit(
        do_not_specialize=[
            "num_reqs",
            "hidden_size",
            "max_model_len",
            "cur_step_val",
            "block_table_cols",
            "dst_sel_width",
        ]
    )
    def _fused_mtp_step_kernel(
        draft_tokens_ptr,
        output_draft_tokens_ptr,
        output_draft_tokens_stride,
        src_hidden_ptr,
        src_hidden_stride,
        dst_hidden_ptr,
        dst_hidden_stride,
        input_ids_ptr,
        positions_ptr,
        sample_src_positions_ptr,
        seq_lens_ptr,
        query_start_loc_ptr,
        idx_mapping_ptr,
        main_block_table_ptr,
        main_block_table_stride,
        main_slot_mapping_ptr,
        raw_t2r_ptr,
        raw_lpos_ptr,
        decode_topk_ptr,
        decode_topk_stride,
        current_draft_step_ptr,
        num_reqs,
        hidden_size,
        max_model_len,
        cur_step_val,
        block_table_cols,
        dst_sel_width,
        MAIN_BLOCK_SIZE: tl.constexpr,
        PAD_SLOT_ID: tl.constexpr,
        BLOCK_H: tl.constexpr,
        IS_INIT: tl.constexpr,
        DO_ADVANCE: tl.constexpr,
        HAS_DECODE_TOPK: tl.constexpr,
        HAS_CUR_STEP: tl.constexpr,
    ) -> None:
        req = tl.program_id(0)
        if req >= num_reqs:
            return
        req_i64 = req.to(tl.int64)

        if not IS_INIT:
            dtok = tl.load(draft_tokens_ptr + req_i64)
            tl.store(
                output_draft_tokens_ptr + req_i64 * output_draft_tokens_stride + cur_step_val,
                dtok,
            )
            if not DO_ADVANCE:
                return
            tl.store(input_ids_ptr + req_i64, dtok.to(input_ids_ptr.dtype.element_ty))
            spos = tl.load(sample_src_positions_ptr + req_i64)
            tl.store(sample_src_positions_ptr + req_i64, spos + 1)
            for h0 in range(0, hidden_size, BLOCK_H):
                h_offs = h0 + tl.arange(0, BLOCK_H)
                h_mask = h_offs < hidden_size
                hv = tl.load(src_hidden_ptr + req_i64 * src_hidden_stride + h_offs, mask=h_mask)
                tl.store(dst_hidden_ptr + req_i64 * dst_hidden_stride + h_offs, hv, mask=h_mask)

        num_mapped = tl.load(query_start_loc_ptr + num_reqs)
        req_state_idx = tl.load(idx_mapping_ptr + req_i64)
        cur_seq = tl.load(seq_lens_ptr + req_i64)
        cur_pos = tl.load(positions_ptr + req_i64)
        active = (req < num_mapped) & (req_state_idx >= 0) & (cur_seq > 0)

        if IS_INIT:
            eff_pos = cur_pos
            eff_seq = cur_seq
        else:
            eff_pos = tl.where(active, tl.minimum(cur_pos + 1, max_model_len - 1), cur_pos)
            eff_seq = tl.where(active, tl.minimum(cur_seq + 1, max_model_len), cur_seq)
            tl.store(positions_ptr + req_i64, eff_pos)
            tl.store(seq_lens_ptr + req_i64, eff_seq)

        lpos = tl.where(active, eff_seq - 1, -1)
        tl.store(raw_t2r_ptr + req_i64, tl.where(active, req, 0).to(tl.int32))
        tl.store(raw_lpos_ptr + req_i64, lpos.to(tl.int64))

        b_num = tl.maximum(eff_pos, 0).to(tl.int64) // MAIN_BLOCK_SIZE
        valid_slot = active & (eff_pos >= 0) & (b_num < block_table_cols)
        safe_b = tl.minimum(b_num, tl.maximum(block_table_cols - 1, 0))
        b_id = tl.load(
            main_block_table_ptr + req_i64 * main_block_table_stride + safe_b,
            mask=valid_slot,
            other=0,
        ).to(tl.int64)
        slot = tl.where(
            valid_slot,
            b_id * MAIN_BLOCK_SIZE + (tl.maximum(eff_pos, 0).to(tl.int64) % MAIN_BLOCK_SIZE),
            PAD_SLOT_ID,
        )
        tl.store(main_slot_mapping_ptr + req_i64, slot.to(tl.int64))

        if HAS_DECODE_TOPK:
            dt_row = decode_topk_ptr + req_i64 * decode_topk_stride
            if active:
                if lpos >= 0:
                    cnt = tl.load(dt_row + dst_sel_width)
                    if cnt >= 0:
                        if cnt < dst_sel_width:
                            prev_idx = tl.maximum(cnt - 1, 0)
                            prev_val = tl.load(dt_row + prev_idx)
                            lpos_i32 = lpos.to(tl.int32)
                            should_append = (cnt == 0) | (prev_val != lpos_i32)
                            if should_append:
                                tl.store(dt_row + cnt, lpos_i32)
                                tl.store(dt_row + dst_sel_width, cnt + 1)
            else:
                tl.store(dt_row + dst_sel_width, 0)

        if HAS_CUR_STEP:
            if req == 0:
                next_step = cur_step_val if IS_INIT else (cur_step_val + 1)
                tl.store(
                    current_draft_step_ptr,
                    tl.full((), next_step, dtype=current_draft_step_ptr.dtype.element_ty),
                )

    @triton.jit
    def _sl_rotl32(val, shift: tl.constexpr):
        return (val << shift) | (val >> (32 - shift))

    @triton.jit
    def _sl_murmur3_mix(h, key):
        key *= 0xCC9E2D51
        key = _sl_rotl32(key, 15)
        key *= 0x1B873593
        h ^= key
        h = _sl_rotl32(h, 13)
        return h * 5 + 0xE6546B64

    @triton.jit
    def _sl_murmur3_uniform32(seed, pos, offset):
        s = seed.to(tl.int64)
        p = pos.to(tl.int64)
        off = offset.to(tl.uint32)
        h = (s ^ s).to(tl.uint32)
        h = _sl_murmur3_mix(h, (s & 0xFFFFFFFF).to(tl.uint32))
        h = _sl_murmur3_mix(h, ((s >> 32) & 0xFFFFFFFF).to(tl.uint32))
        h = _sl_murmur3_mix(h, (p & 0xFFFFFFFF).to(tl.uint32))
        h = _sl_murmur3_mix(h, off)
        h ^= 16
        h ^= h >> 16
        h *= 0x85EBCA6B
        h ^= h >> 13
        h *= 0xC2B2AE35
        r32 = h ^ (h >> 16)
        hi16 = (r32 >> 16).to(tl.int32)
        lo16 = (r32 & 0xFFFF).to(tl.int32)
        return (
            hi16.to(tl.float32) * 1.52587890625e-05
            + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
        )

    @triton.jit
    def _sl_log1p_neg_stable(u):
        poly = 1.0 / 8.0
        poly = 1.0 / 7.0 + u * poly
        poly = 1.0 / 6.0 + u * poly
        poly = 1.0 / 5.0 + u * poly
        poly = 1.0 / 4.0 + u * poly
        poly = 1.0 / 3.0 + u * poly
        poly = 1.0 / 2.0 + u * poly
        poly = 1.0 + u * poly
        series = -u * poly
        direct = tl.log(tl.maximum(1.0 - u, 5.960464477539063e-08))
        return tl.where(u < 0.25, series, direct)

    @triton.jit(do_not_specialize=["vocab_short"])
    def _fused_shortlist_sample_kernel(
        logits_ptr,
        logits_stride,
        bias_ptr,
        shortlist_ids_ptr,
        idx_mapping_ptr,
        temp_ptr,
        seeds_ptr,
        pos_ptr,
        out_tokens_ptr,
        vocab_short,
        HAS_BIAS: tl.constexpr,
        FORCE_GREEDY: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        req = tl.program_id(0).to(tl.int64)
        req_state_idx = tl.load(idx_mapping_ptr + req).to(tl.int64)
        is_valid = req_state_idx >= 0
        if FORCE_GREEDY:
            temp = tl.full((), 0.0, dtype=tl.float32)
            seed = tl.full((), 0, dtype=tl.int64)
            pos = tl.full((), 0, dtype=tl.int64)
        else:
            temp = tl.load(temp_ptr + req_state_idx, mask=is_valid, other=0.0).to(tl.float32)
            seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid, other=0).to(tl.int64)
            pos = tl.load(pos_ptr + req).to(tl.int64) + tl.full((), 1 << 30, dtype=tl.int64)

        row_ptr = logits_ptr + req * logits_stride
        best_val = tl.full((), -3.4e38, dtype=tl.float32)
        best_idx = tl.full((), 0, dtype=tl.int32)
        is_temp_nz = temp != 0.0
        safe_temp = tl.where(is_temp_nz, temp, 1.0)
        inv_temp = 1.0 / safe_temp

        for col0 in range(0, vocab_short, BLOCK_N):
            cols = col0 + tl.arange(0, BLOCK_N)
            mask = cols < vocab_short
            v = tl.load(row_ptr + cols, mask=mask, other=-3.4e38).to(tl.float32)
            if HAS_BIAS:
                b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                v = v + b
            if not FORCE_GREEDY:
                if is_temp_nz:
                    u = _sl_murmur3_uniform32(seed, pos, cols)
                    gnoise = -tl.log(-_sl_log1p_neg_stable(u))
                    v = v * inv_temp + gnoise
            v = tl.where(mask, v, -3.4e38)
            chunk_val, chunk_rel = tl.max(v, axis=0, return_indices=True)
            take = (col0 == 0) | (chunk_val > best_val)
            best_val = tl.where(take, chunk_val, best_val)
            best_idx = tl.where(take, col0 + chunk_rel.to(tl.int32), best_idx)

        tok_id = tl.load(shortlist_ids_ptr + best_idx.to(tl.int64))
        tl.store(out_tokens_ptr + req, tok_id.to(out_tokens_ptr.dtype.element_ty))


def qsa_prepare_main_only_stock(
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    main_qkv: torch.Tensor,
    main_q_norm_weight: torch.Tensor,
    main_k_norm_weight: torch.Tensor,
    main_eps: float,
    main_kv_cache: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] | None = None,
    main_k_scale: float = 1.0,
    main_v_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stock BF16/FP8 main-only QSA prepare (skips all indexer norm/RoPE/cache writes on MTP steps 1+)."""
    num_tokens = int(main_qkv.shape[0])
    main_head_dim = int(main_q_norm_weight.shape[0])
    num_main_kv_heads = int(main_kv_cache.shape[2])
    num_main_q_heads = int(main_qkv.shape[1]) // (2 * main_head_dim) - num_main_kv_heads
    main_q_out = main_qkv.new_empty(num_tokens, num_main_q_heads, main_head_dim)
    main_gate_out = torch.empty_like(main_q_out)
    if num_tokens == 0:
        return main_q_out, main_gate_out

    rot_dim = int(cos_sin_cache.shape[-1])
    is_2d = positions.ndim == 2
    pos_sa, pos_st = positions.stride() if is_2d else (0, positions.stride(0))
    section = mrope_section if mrope_section is not None else (0, 0, 0)
    is_fp8 = main_kv_cache.dtype == torch.float8_e4m3fn

    if HAS_TRITON and main_qkv.is_cuda:
        num_main_work = num_tokens * (num_main_q_heads + num_main_kv_heads)
        _qsa_prepare_main_only_stock_kernel[(num_main_work,)](
            positions,
            pos_sa,
            pos_st,
            cos_sin_cache,
            main_qkv,
            main_qkv.stride(0),
            main_q_norm_weight,
            main_k_norm_weight,
            float(main_eps),
            main_q_out,
            main_gate_out,
            main_kv_cache,
            main_kv_cache.stride(0),
            main_kv_cache.stride(1),
            main_kv_cache.stride(2),
            main_slot_mapping,
            float(main_k_scale if main_k_scale else 1.0),
            float(main_v_scale if main_v_scale else 1.0),
            num_tokens,
            int(main_kv_cache.shape[0]),
            IS_2D_POSITIONS=is_2d,
            MROPE_H=int(section[1]),
            MROPE_W=int(section[2]),
            ROT_DIM=rot_dim,
            MAIN_HQ=num_main_q_heads,
            MAIN_HK=num_main_kv_heads,
            MAIN_D=main_head_dim,
            MAIN_PAGE_SIZE=int(main_kv_cache.shape[1]),
            IS_FP8_KV=is_fp8,
            num_warps=4,
        )
        return main_q_out, main_gate_out

    # Exact CPU reference path
    half = rot_dim // 2
    q_w = main_q_norm_weight.float() + 1.0
    k_w = main_k_norm_weight.float() + 1.0
    pos_1d = positions[0] if is_2d else positions
    page_sz = int(main_kv_cache.shape[1])
    total_slots = int(main_kv_cache.shape[0]) * page_sz
    for t in range(num_tokens):
        row = main_qkv[t]
        p = int(pos_1d[t].item())
        cs = cos_sin_cache[p].float()
        c_v, s_v = cs[:half], cs[half:rot_dim]
        for h in range(num_main_q_heads):
            raw_q = row[2 * h * main_head_dim : (2 * h + 1) * main_head_dim].float()
            gate = row[(2 * h + 1) * main_head_dim : (2 * h + 2) * main_head_dim]
            inv = torch.rsqrt(raw_q.square().mean() + float(main_eps))
            y = (raw_q * inv * q_w).to(torch.bfloat16).float()
            o1 = (y[:half] * c_v - y[half:rot_dim] * s_v).to(torch.bfloat16).float()
            o2 = (y[half:rot_dim] * c_v + y[:half] * s_v).to(torch.bfloat16).float()
            out_v = torch.cat((o1, o2, y[rot_dim:]), dim=0)
            main_q_out[t, h] = out_v.to(main_q_out.dtype)
            main_gate_out[t, h] = gate.to(main_gate_out.dtype)
        slot = int(main_slot_mapping[t].item())
        if 0 <= slot < total_slots:
            blk, off = slot // page_sz, slot % page_sz
            for hk in range(num_main_kv_heads):
                base = (2 * num_main_q_heads + hk) * main_head_dim
                raw_k = row[base : base + main_head_dim].float()
                raw_v = row[base + num_main_kv_heads * main_head_dim : base + (num_main_kv_heads + 1) * main_head_dim]
                inv = torch.rsqrt(raw_k.square().mean() + float(main_eps))
                y = (raw_k * inv * k_w).to(torch.bfloat16).float()
                o1 = (y[:half] * c_v - y[half:rot_dim] * s_v).to(torch.bfloat16).float()
                o2 = (y[half:rot_dim] * c_v + y[:half] * s_v).to(torch.bfloat16).float()
                k_out = torch.cat((o1, o2, y[rot_dim:]), dim=0)
                if is_fp8:
                    ks = float(main_k_scale if main_k_scale else 1.0)
                    vs = float(main_v_scale if main_v_scale else 1.0)
                    main_kv_cache[blk, off, hk, :main_head_dim] = (k_out.to(torch.bfloat16).float() / ks).to(main_kv_cache.dtype)
                    main_kv_cache[blk, off, hk, main_head_dim:] = (raw_v.to(torch.bfloat16).float() / vs).to(main_kv_cache.dtype)
                else:
                    main_kv_cache[blk, off, hk, :main_head_dim] = k_out.to(main_kv_cache.dtype)
                    main_kv_cache[blk, off, hk, main_head_dim:] = raw_v.to(main_kv_cache.dtype)
    return main_q_out, main_gate_out


def compact_mtp_decode_topk(
    src_topk: torch.Tensor,
    last_token_indices: torch.Tensor,
    dst_topk: torch.Tensor,
    num_reqs: int,
) -> None:
    """Copy step-0 compacted top-k rows into MTP's padded decode buffer (`dst_width >= src_width`)."""
    n_req = int(num_reqs)
    if n_req <= 0:
        return
    src_sel_w = int(src_topk.shape[1]) - 1
    dst_sel_w = int(dst_topk.shape[1]) - 1
    if src_sel_w < 0 or dst_sel_w < src_sel_w:
        raise ValueError(f"Invalid topk buffer widths: src={src_sel_w}, dst={dst_sel_w}")
    if HAS_TRITON and src_topk.is_cuda:
        _compact_mtp_decode_topk_kernel[(n_req,)](
            src_topk,
            src_topk.stride(0),
            last_token_indices,
            dst_topk,
            dst_topk.stride(0),
            n_req,
            src_sel_w,
            dst_sel_w,
            BLOCK_C=256,
            num_warps=4,
        )
        return
    idx = last_token_indices[:n_req].long()
    sel = src_topk.index_select(0, idx)
    dst_topk[:n_req, :src_sel_w].copy_(sel[:, :src_sel_w])
    if dst_sel_w > src_sel_w:
        dst_topk[:n_req, src_sel_w:dst_sel_w].fill_(-1)
    dst_topk[:n_req, dst_sel_w].copy_(sel[:, src_sel_w].clamp(0, src_sel_w))


def fused_mtp_step_init_meta(
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    main_block_table: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    raw_t2r: torch.Tensor,
    raw_lpos: torch.Tensor,
    *,
    num_reqs: int,
    main_block_size: int,
    max_model_len: int,
    decode_topk: torch.Tensor | None = None,
    current_draft_step: torch.Tensor | None = None,
    cur_step_val: int = 1,
    pad_slot_id: int = -1,
) -> None:
    """1-kernel init of MTP step-1 main slot_mapping + QSA lpos + O(1) decode top-k recency append."""
    n_req = int(num_reqs)
    if n_req <= 0:
        return
    has_dt = decode_topk is not None
    dst_sel_w = (int(decode_topk.shape[1]) - 1) if has_dt else 0
    dt_arg = decode_topk if has_dt else raw_t2r
    dt_stride = decode_topk.stride(0) if has_dt else 1
    has_cs = current_draft_step is not None
    cs_arg = current_draft_step if has_cs else positions

    if HAS_TRITON and positions.is_cuda:
        _fused_mtp_step_kernel[(n_req,)](
            positions,
            positions,
            1,
            positions,
            1,
            positions,
            1,
            positions,
            positions,
            positions,
            seq_lens,
            query_start_loc,
            idx_mapping,
            main_block_table,
            main_block_table.stride(0),
            main_slot_mapping,
            raw_t2r,
            raw_lpos,
            dt_arg,
            dt_stride,
            cs_arg,
            n_req,
            0,
            int(max_model_len),
            int(cur_step_val),
            int(main_block_table.shape[1]),
            dst_sel_w,
            MAIN_BLOCK_SIZE=int(main_block_size),
            PAD_SLOT_ID=int(pad_slot_id),
            BLOCK_H=1024,
            IS_INIT=True,
            DO_ADVANCE=False,
            HAS_DECODE_TOPK=has_dt,
            HAS_CUR_STEP=has_cs,
            num_warps=4,
        )
        return

    num_mapped = int(query_start_loc[n_req].item())
    bt_cols = int(main_block_table.shape[1])
    for r in range(n_req):
        ridx = int(idx_mapping[r].item())
        sl = int(seq_lens[r].item())
        p = int(positions[r].item())
        active = (r < num_mapped) and (ridx >= 0) and (sl > 0)
        lpos = (sl - 1) if active else -1
        raw_t2r[r] = r if active else 0
        raw_lpos[r] = lpos
        b_num = p // main_block_size
        if active and p >= 0 and b_num < bt_cols:
            bid = int(main_block_table[r, b_num].item())
            main_slot_mapping[r] = bid * main_block_size + (p % main_block_size)
        else:
            main_slot_mapping[r] = pad_slot_id
        if has_dt:
            if active and lpos >= 0:
                cnt = int(decode_topk[r, dst_sel_w].item())
                if 0 <= cnt < dst_sel_w:
                    if cnt == 0 or int(decode_topk[r, cnt - 1].item()) != lpos:
                        decode_topk[r, cnt] = lpos
                        decode_topk[r, dst_sel_w] = cnt + 1
            elif not active:
                decode_topk[r, dst_sel_w] = 0
    if has_cs:
        current_draft_step.fill_(int(cur_step_val))


def fused_mtp_step_advance(
    draft_tokens: torch.Tensor,
    output_draft_tokens: torch.Tensor,
    src_hidden: torch.Tensor,
    dst_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    sample_src_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    main_block_table: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    raw_t2r: torch.Tensor,
    raw_lpos: torch.Tensor,
    *,
    num_reqs: int,
    cur_step_val: int,
    do_advance: bool,
    main_block_size: int,
    max_model_len: int,
    decode_topk: torch.Tensor | None = None,
    current_draft_step: torch.Tensor | None = None,
    pad_slot_id: int = -1,
) -> None:
    """1-kernel MTP step finalize + advance (replaces 7 bookkeeping launches per draft step)."""
    n_req = int(num_reqs)
    if n_req <= 0:
        return
    hidden_size = int(src_hidden.shape[1]) if src_hidden.ndim >= 2 else 0
    has_dt = decode_topk is not None
    dst_sel_w = (int(decode_topk.shape[1]) - 1) if has_dt else 0
    dt_arg = decode_topk if has_dt else raw_t2r
    dt_stride = decode_topk.stride(0) if has_dt else 1
    has_cs = current_draft_step is not None
    cs_arg = current_draft_step if has_cs else positions

    if HAS_TRITON and draft_tokens.is_cuda:
        _fused_mtp_step_kernel[(n_req,)](
            draft_tokens,
            output_draft_tokens,
            output_draft_tokens.stride(0),
            src_hidden,
            src_hidden.stride(0),
            dst_hidden,
            dst_hidden.stride(0),
            input_ids,
            positions,
            sample_src_positions,
            seq_lens,
            query_start_loc,
            idx_mapping,
            main_block_table,
            main_block_table.stride(0),
            main_slot_mapping,
            raw_t2r,
            raw_lpos,
            dt_arg,
            dt_stride,
            cs_arg,
            n_req,
            hidden_size,
            int(max_model_len),
            int(cur_step_val),
            int(main_block_table.shape[1]),
            dst_sel_w,
            MAIN_BLOCK_SIZE=int(main_block_size),
            PAD_SLOT_ID=int(pad_slot_id),
            BLOCK_H=1024,
            IS_INIT=False,
            DO_ADVANCE=bool(do_advance),
            HAS_DECODE_TOPK=has_dt,
            HAS_CUR_STEP=has_cs,
            num_warps=4,
        )
        return

    output_draft_tokens[:n_req, cur_step_val].copy_(draft_tokens[:n_req])
    if not do_advance:
        return
    dst_hidden[:n_req, :hidden_size].copy_(src_hidden[:n_req, :hidden_size])
    input_ids[:n_req].copy_(draft_tokens[:n_req].to(input_ids.dtype))
    sample_src_positions[:n_req] += 1
    num_mapped = int(query_start_loc[n_req].item())
    bt_cols = int(main_block_table.shape[1])
    for r in range(n_req):
        ridx = int(idx_mapping[r].item())
        sl = int(seq_lens[r].item())
        p = int(positions[r].item())
        active = (r < num_mapped) and (ridx >= 0) and (sl > 0)
        if active:
            new_p = min(p + 1, max_model_len - 1)
            new_sl = min(sl + 1, max_model_len)
            positions[r] = new_p
            seq_lens[r] = new_sl
        else:
            new_p, new_sl = p, sl
        lpos = (new_sl - 1) if active else -1
        raw_t2r[r] = r if active else 0
        raw_lpos[r] = lpos
        b_num = new_p // main_block_size
        if active and new_p >= 0 and b_num < bt_cols:
            bid = int(main_block_table[r, b_num].item())
            main_slot_mapping[r] = bid * main_block_size + (new_p % main_block_size)
        else:
            main_slot_mapping[r] = pad_slot_id
        if has_dt:
            if active and lpos >= 0:
                cnt = int(decode_topk[r, dst_sel_w].item())
                if 0 <= cnt < dst_sel_w:
                    if cnt == 0 or int(decode_topk[r, cnt - 1].item()) != lpos:
                        decode_topk[r, cnt] = lpos
                        decode_topk[r, dst_sel_w] = cnt + 1
            elif not active:
                decode_topk[r, dst_sel_w] = 0
    if has_cs:
        current_draft_step.fill_(int(cur_step_val) + 1)


def _cpu_murmur3_uniform32(seed: int, pos: int, n: int) -> torch.Tensor:
    """Bit-exact CPU reference for vLLM's Murmur3-32 uniform draw on offsets `0..n-1`."""
    import numpy as np

    mask32 = np.uint64(0xFFFFFFFF)
    s64 = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    p64 = np.uint64(int(pos) & 0xFFFFFFFFFFFFFFFF)
    s_lo = np.uint32(s64 & mask32)
    s_hi = np.uint32((s64 >> np.uint64(32)) & mask32)
    p_lo = np.uint32(p64 & mask32)

    def _rotl(v, sh):
        return ((v << np.uint32(sh)) | (v >> np.uint32(32 - sh)))

    def _mix(h, k):
        k = k * np.uint32(0xCC9E2D51)
        k = _rotl(k, 15)
        k = k * np.uint32(0x1B873593)
        h = h ^ k
        h = _rotl(h, 13)
        return h * np.uint32(5) + np.uint32(0xE6546B64)

    with np.errstate(over="ignore"):
        h0 = np.uint32(0)
        h0 = _mix(h0, s_lo)
        h0 = _mix(h0, s_hi)
        h0 = _mix(h0, p_lo)
        offs = np.arange(n, dtype=np.uint32)
        h = _mix(np.full(n, h0, dtype=np.uint32), offs) ^ np.uint32(16)
        h ^= h >> np.uint32(16)
        h = h * np.uint32(0x85EBCA6B)
        h ^= h >> np.uint32(13)
        h = h * np.uint32(0xC2B2AE35)
        r32 = h ^ (h >> np.uint32(16))
    hi16 = (r32 >> np.uint32(16)).astype(np.int32).astype(np.float32)
    lo16 = (r32 & np.uint32(0xFFFF)).astype(np.int32).astype(np.float32)
    u = hi16 * np.float32(1.52587890625e-05) + (lo16 + np.float32(0.5)) * np.float32(2.3283064365386963e-10)
    return torch.from_numpy(u)


def fused_shortlist_sample(
    logits_short: torch.Tensor,
    shortlist_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    sample_src_positions: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    force_greedy: bool = False,
) -> torch.Tensor:
    """1-kernel fused shortlist bias + greedy/Murmur3-Gumbel sampling + global token ID gather."""
    num_reqs, vocab_short = int(logits_short.shape[0]), int(logits_short.shape[1])
    out = torch.empty((num_reqs,), dtype=torch.int64, device=logits_short.device)
    if num_reqs == 0:
        return out
    has_bias = bias is not None and torch.is_tensor(bias) and int(bias.numel()) == vocab_short
    if HAS_TRITON and logits_short.is_cuda:
        b_arg = bias if has_bias else logits_short
        _fused_shortlist_sample_kernel[(num_reqs,)](
            logits_short,
            logits_short.stride(0),
            b_arg,
            shortlist_ids,
            idx_mapping,
            temperature,
            seeds,
            sample_src_positions,
            out,
            vocab_short,
            HAS_BIAS=has_bias,
            FORCE_GREEDY=bool(force_greedy),
            BLOCK_N=1024,
            num_warps=8,
        )
        return out

    # Exact CPU reference path
    work = logits_short.float()
    if has_bias:
        work = work + bias.float().unsqueeze(0)
    for r in range(num_reqs):
        ridx = int(idx_mapping[r].item())
        temp = 0.0 if (force_greedy or ridx < 0) else float(temperature[ridx].item())
        row = work[r]
        if temp != 0.0:
            seed = int(seeds[ridx].item())
            pos = int(sample_src_positions[r].item()) + (1 << 30)
            u = _cpu_murmur3_uniform32(seed, pos, vocab_short).to(row.device)
            poly = (((((((1.0 / 8.0) * u + 1.0 / 7.0) * u + 1.0 / 6.0) * u + 1.0 / 5.0) * u + 1.0 / 4.0) * u + 1.0 / 3.0) * u + 1.0 / 2.0) * u + 1.0
            log1m = torch.where(u < 0.25, -u * poly, torch.log(torch.clamp(1.0 - u, min=5.960464477539063e-08)))
            gnoise = -torch.log(-log1m)
            row = row / temp + gnoise
        local_idx = int(torch.argmax(row).item())
        out[r] = shortlist_ids[local_idx]
    return out
