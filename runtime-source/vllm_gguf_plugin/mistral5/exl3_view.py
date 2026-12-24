# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 / NemoChonk EXL3 safetensors view (`turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3`).

Reads Hugging Face `NemoChonkForConditionalGeneration` EXL3 safetensors checkpoints in place and
exposes the unified `M5CheckpointView` protocol in Mistral's native consolidated release naming
(40 HF decoder blocks -> 72 release sublayers), with zero weight conversion or re-quantization:

  - Quantized trunk projections (`q/k/v/o_proj`, GDP `o_gate_proj`, dense FFN `w1/w2`,
    MoE `routed_expert_{down,up}_proj`, `shared_w1/w2`, `lm_head`): native EXL3 `PackedEXL3Part`
    wrapped by `M5EXL3LinearPart` (with 128-aligned TP row/col slicing).
  - Unquantized trunk projections (`decay_proj`, `beta_proj`, `gate`, DSA `indexer_{wq_b,wk,weights_proj}`):
    kept in their stored float dtype (`F16`/`BF16`/`F32`) inside `M5EXL3LinearPart`.
  - Routed MoE experts (`ffn.experts.{e}.{w1,w2}`): `M5EXL3ExpertStage` (stacked by `(k_half2, codebook)`
    bucket with per-expert pointer tables for single-launch CUDA dispatch and exact CPU oracle) plugged
    directly into `mistral5.experts.Relu2Experts`.
  - Quantized token embeddings (`embed_tokens.{trellis,signs}`): exact ExLlamaV3 256-wide rotated
    `mul1` tail-biting ring trellis decoder (`decode_exl3_embedding_rows`), streamed in chunks from
    safetensors to BF16 bit patterns (`int16 [n_rows, hidden]`).
  - Float parameters (RMSNorms, LayerNorms, 3-stream Wide Residual read/write/retention logits,
    `A_log`, `dt_bias`, `conv1d.weight` split into `{q,k,v}_conv1d.weight`, `router_biases`):
    streamed via `iter_float_weights()`, skipping Pixtral vision tower and MTP draft tensors.

Verified against all 5 `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3` branches (`sc_2.12bpw` through
`sc_4.12bpw`): GDP `k_proj`, `v_proj`, `beta_proj`, and `conv1d` are stored in head-major `[H, P, D]`
order matching Mistral's native release checkpoint (no Householder axis permutation required).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..exl3.cuda_ops import (
    _can_use_mma,
    _cuda_stream_ptr,
    _load_exl3_lib,
    exl3_moe_proj,
)
from ..exl3.format import (
    CODEBOOK_3INST,
    CODEBOOK_MCG,
    CODEBOOK_MUL1,
    CODEBOOK_NAMES,
    EXL3LayerSpec,
    EXL3ModelIndex,
    _list_safetensors_files,
    _read_safetensors_header,
    exl3_dequant_cpu,
    exl3_linear_cpu,
    is_exl3_dir,
    unpack_bitfield_signs,
)
from ..exl3.quant_config import (
    PackedEXL3Part,
    _align_down_128,
    _align_up_128,
    _load_exl3_part_from_handles,
)
from . import experts as _experts

ARCH = "mistral5_exl3"
FORMAT_NAME = "exl3"

_NEMOCHONK_MODEL_TYPES = frozenset({"nemochonk", "nemochonk_text", "mistral5"})
_SKIP_PREFIXES = (
    "model.vision_tower.",
    "model.multi_modal_projector.",
    "vision_tower.",
    "multi_modal_projector.",
    "mtp.",
)

# ExLlamaV3 rotated 256-wide mul1 ring trellis constants (`exllamav3/modules/quant/exl3_lib/ngram_codec.py`).
_EMB_GROUP_DIM = 256
_MUL1_CONST = 0x83DCD12D
_MUL1_CODEBOOK_F32_CPU: torch.Tensor | None = None


def _get_mul1_codebook_f32() -> torch.Tensor:
    """All 65,536 decoded `mul1` codebook values (FP16-rounded, stored as float32 on CPU)."""
    global _MUL1_CODEBOOK_F32_CPU
    if _MUL1_CODEBOOK_F32_CPU is None:
        s = torch.arange(65536, dtype=torch.int64)
        prod = (s * _MUL1_CONST) & 0xFFFFFFFF
        bsum = (
            (prod & 0xFF)
            + ((prod >> 8) & 0xFF)
            + ((prod >> 16) & 0xFF)
            + ((prod >> 24) & 0xFF)
        )
        h = (1024 + bsum).float()
        k_inv = torch.tensor([0x1EEE], dtype=torch.uint16).view(torch.float16).float().item()
        k_bias = torch.tensor([0xC931], dtype=torch.uint16).view(torch.float16).float().item()
        _MUL1_CODEBOOK_F32_CPU = (h * k_inv + k_bias).to(torch.float16).float().contiguous()
    return _MUL1_CODEBOOK_F32_CPU


def _hadamard_rotate_pow2(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform over the last dimension (power of two),
    matching ExLlamaV3 `ngram_codec.hadamard_rotate` butterfly order."""
    shape = x.shape
    n = int(shape[-1])
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.view(-1, n // (2 * h), 2, h)
        y = torch.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), dim=2)
        h *= 2
    return y.reshape(shape) * (n ** -0.5)


def decode_exl3_embedding_rows(
    trellis_rows: torch.Tensor,
    signs: torch.Tensor,
    hidden_size: int,
) -> torch.Tensor:
    """Exact CPU/tensor decoder for ExLlamaV3 `embed_tokens.{trellis,signs}`.

    Args:
        trellis_rows: `int16 [U, groups * (1 + 16 * K)]` packed 256-wide rotated `mul1` rings.
        signs: `float16/float32 [groups, 256]` per-group post-Hadamard signs (`{-1, +1}`).
        hidden_size: Logical embedding width (`<= groups * 256`).

    Returns:
        `float32 [U, hidden_size]` matching ExLlamaV3 `TableEmbedding.decode(..., out_dtype=torch.float32)`.
    """
    if trellis_rows.ndim != 2:
        raise ValueError(f"embed_tokens.trellis must be 2D, got {tuple(trellis_rows.shape)}")
    if signs.ndim != 2 or int(signs.shape[1]) != _EMB_GROUP_DIM:
        raise ValueError(
            f"embed_tokens.signs must be [groups, {_EMB_GROUP_DIM}], got {tuple(signs.shape)}"
        )
    u_rows, row_words = int(trellis_rows.shape[0]), int(trellis_rows.shape[1])
    groups = int(signs.shape[0])
    if groups <= 0 or groups * _EMB_GROUP_DIM < int(hidden_size):
        raise ValueError(
            f"embed_tokens.signs groups={groups} (* {_EMB_GROUP_DIM}) < hidden_size={hidden_size}"
        )
    if u_rows == 0:
        return torch.empty((0, int(hidden_size)), dtype=torch.float32, device=trellis_rows.device)
    if row_words % groups != 0:
        raise ValueError(f"embed_tokens.trellis width {row_words} not divisible by groups={groups}")
    words_per_group = row_words // groups
    if words_per_group <= 1 or (words_per_group - 1) % 16 != 0:
        raise ValueError(
            f"Invalid embed_tokens.trellis words_per_group={words_per_group} (expected 1 + 16*K)"
        )
    k_bits = (words_per_group - 1) // 16
    if not (1 <= k_bits <= 8):
        raise ValueError(f"Unsupported EXL3 embedding bit width K={k_bits} (expected 1..8)")

    dev = trellis_rows.device
    rings = trellis_rows.contiguous().view(u_rows * groups, words_per_group)
    scales = rings[:, 0].contiguous().view(torch.float16).float()  # [U * groups]
    stream = rings[:, 1:].contiguous().view(torch.uint16).to(torch.int64)  # [U * groups, 16 * K]
    words = words_per_group - 1

    bit = torch.arange(_EMB_GROUP_DIM, device=dev, dtype=torch.int64) * k_bits
    w0 = bit >> 4
    w1 = (w0 + 1) % words
    window = stream[:, w0] | (stream[:, w1] << 16)
    symbols = (window >> (bit & 15)) & ((1 << k_bits) - 1)

    states = torch.zeros_like(symbols)
    for j in range((15 + k_bits) // k_bits):
        shifted = torch.roll(symbols, shifts=j, dims=1) if j > 0 else symbols
        states |= shifted << (j * k_bits)
    states &= 0xFFFF

    cb = _get_mul1_codebook_f32()
    if cb.device != dev:
        cb = cb.to(device=dev)
    vals = cb[states] * scales.unsqueeze(1)
    vals = _hadamard_rotate_pow2(vals)
    signs_f32 = signs.to(device=dev, dtype=torch.float32)
    vals = vals.view(u_rows, groups, _EMB_GROUP_DIM) * signs_f32.unsqueeze(0)
    out = vals.reshape(u_rows, groups * _EMB_GROUP_DIM)
    if out.shape[1] != int(hidden_size):
        out = out[:, : int(hidden_size)].contiguous()
    return out


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def is_mistral5_exl3_dir(path: str | Path) -> bool:
    """Return True if `path` is a local Mistral 5 / NemoChonk EXL3 checkpoint directory."""
    root = Path(path).expanduser()
    if not root.is_dir():
        return False
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, dict):
        return False

    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    top_mt = str(cfg.get("model_type") or "").lower()
    txt_mt = str(text_cfg.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    is_m5_arch = (
        top_mt in _NEMOCHONK_MODEL_TYPES
        or txt_mt in _NEMOCHONK_MODEL_TYPES
        or any("NemoChonk" in a or "MistralLarge5" in a for a in archs)
    )
    if not is_m5_arch:
        return False
    return is_exl3_dir(root)


# ---------------------------------------------------------------------------
# Hybrid layer pattern parsing (40 HF blocks <-> 72 Mistral release sublayers)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BlockSpec:
    block_idx: int
    mixer_type: str        # "gdp" or "sparse_mqa"
    mixer_sublayer: int    # release sublayer for mixer (and MoE when ffn_type == "moe")
    ffn_type: str          # "none", "dense", or "moe"
    ffn_sublayer: int | None  # release sublayer for dense FFN (ms + 1), or None


def _parse_hybrid_pattern(pattern: str) -> list[_BlockSpec]:
    """Parse Mistral 5 `hybrid_layer_pattern` into block specs with exact release sublayer indices."""
    raw: list[list[Any]] = []
    for sub_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            raw.append([len(raw), "gdp" if ch == "M" else "sparse_mqa", sub_idx, "none", None])
        elif ch in ("-", "E"):
            if not raw or raw[-1][3] != "none":
                raise ValueError(
                    f"Unexpected FFN symbol {ch!r} at sublayer {sub_idx} in hybrid_layer_pattern {pattern!r}"
                )
            raw[-1][3] = "dense" if ch == "-" else "moe"
            raw[-1][4] = sub_idx
        else:
            raise ValueError(f"Unknown symbol {ch!r} at sublayer {sub_idx} in hybrid_layer_pattern {pattern!r}")
    return [_BlockSpec(*item) for item in raw]


# ---------------------------------------------------------------------------
# Linear part wrapper (EXL3 PackedEXL3Part OR unquantized dense tensor)
# ---------------------------------------------------------------------------


class M5EXL3LinearPart(nn.Module):
    """One Mistral 5 linear sub-projection backed by EXL3 `PackedEXL3Part` or an unquantized dense weight.

    Supports exact `rows`, `cols`, `nbytes`, `to(device)`, `forward(x, fp32=False)`,
    128-aligned `slice_rows(r0, r1)` / `slice_cols(c0, c1)`, `dequantize_cpu() -> FP32 [rows, cols]`,
    and optional `row_perm` (`LongTensor [rows]`) if output rows require permutation.
    """

    def __init__(
        self,
        packed: PackedEXL3Part | None = None,
        *,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        row_perm: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if (packed is None) == (weight is None):
            raise ValueError("M5EXL3LinearPart requires exactly one of `packed` or `weight`")

        self.packed: PackedEXL3Part | None = packed
        if packed is not None:
            self.is_exl3 = True
            self.weight = None
            self.bias = None
            base_rows = int(packed.out_features)
            self.cols = int(packed.in_features)
            if row_perm is not None:
                perm = torch.as_tensor(row_perm, dtype=torch.long).reshape(-1).contiguous()
                if perm.numel() == 0 or int(perm.min()) < 0 or int(perm.max()) >= base_rows:
                    raise ValueError(f"row_perm out of bounds for packed out_features={base_rows}")
                self.register_buffer("row_perm", perm)
                self.rows = int(perm.numel())
            else:
                self.row_perm = None
                self.rows = base_rows
            cb_name = CODEBOOK_NAMES.get(packed.codebook, f"cb{packed.codebook}")
            self.dtype_label = f"EXL3_{packed.k_half2 / 2.0:g}bpw_{cb_name}"
        else:
            assert weight is not None
            if weight.ndim != 2:
                raise ValueError(f"Dense linear weight must be 2D, got {tuple(weight.shape)}")
            self.is_exl3 = False
            w = weight.contiguous()
            b = bias.contiguous() if bias is not None else None
            if row_perm is not None:
                perm = torch.as_tensor(row_perm, dtype=torch.long).reshape(-1)
                if perm.numel() == 0 or int(perm.min()) < 0 or int(perm.max()) >= int(w.shape[0]):
                    raise ValueError(f"row_perm out of bounds for weight rows={w.shape[0]}")
                w = w.index_select(0, perm.to(w.device)).contiguous()
                if b is not None:
                    b = b.index_select(0, perm.to(b.device)).contiguous()
            self.register_buffer("weight", w)
            if b is not None:
                self.register_buffer("bias", b)
            else:
                self.bias = None
            self.row_perm = None
            self.rows = int(w.shape[0])
            self.cols = int(w.shape[1])
            _dt_names = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}
            self.dtype_label = _dt_names.get(w.dtype, str(w.dtype))

    @classmethod
    def from_exl3(
        cls,
        packed: PackedEXL3Part,
        *,
        row_perm: torch.Tensor | None = None,
    ) -> "M5EXL3LinearPart":
        return cls(packed=packed, row_perm=row_perm)

    @classmethod
    def from_dense(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        row_perm: torch.Tensor | None = None,
    ) -> "M5EXL3LinearPart":
        return cls(weight=weight, bias=bias, row_perm=row_perm)

    @property
    def nbytes(self) -> int:
        total = 0
        if self.packed is not None:
            p = self.packed
            total += p.trellis.numel() * p.trellis.element_size()
            total += p.suh.numel() * p.suh.element_size()
            total += p.svh.numel() * p.svh.element_size()
            if p.bias is not None:
                total += p.bias.numel() * p.bias.element_size()
        elif self.weight is not None:
            total += self.weight.numel() * self.weight.element_size()
            if self.bias is not None:
                total += self.bias.numel() * self.bias.element_size()
        if self.row_perm is not None:
            total += self.row_perm.numel() * self.row_perm.element_size()
        return int(total)

    def dequantize_cpu(self) -> torch.Tensor:
        """Exact FP32 weight matrix `[rows, cols]` on CPU (PyTorch `nn.Linear` layout)."""
        if self.packed is not None:
            p = self.packed
            w_kn = exl3_dequant_cpu(p.trellis, p.suh, p.svh, p.k_half2, p.codebook)
            k0, k1 = p.in_pad_offset, p.in_pad_offset + p.in_features
            n0, n1 = p.out_trim_offset, p.out_trim_offset + p.out_features
            w_nk = w_kn[k0:k1, n0:n1].T.contiguous().float()
            if self.row_perm is not None:
                w_nk = w_nk.index_select(0, self.row_perm.detach().cpu()).contiguous()
            return w_nk
        assert self.weight is not None
        return self.weight.detach().cpu().float().contiguous()

    def slice_rows(self, r0: int, r1: int) -> "M5EXL3LinearPart":
        """Exact output-row slice `[r0:r1, :]` (128-aligned EXL3 Hadamard block slicing)."""
        r0, r1 = int(r0), int(r1)
        if not (0 <= r0 < r1 <= self.rows):
            raise ValueError(f"row slice [{r0}, {r1}) out of bounds for rows={self.rows}")
        if r0 == 0 and r1 == self.rows:
            return self
        if self.packed is None:
            assert self.weight is not None
            b = self.bias[r0:r1].contiguous() if self.bias is not None else None
            return M5EXL3LinearPart(weight=self.weight[r0:r1].contiguous(), bias=b)

        p = self.packed
        if self.row_perm is not None:
            sub_perm = self.row_perm[r0:r1].contiguous()
            lo = int(sub_perm.min().item())
            hi = int(sub_perm.max().item()) + 1
            shifted_perm = (sub_perm - lo).contiguous()
            is_identity = (
                shifted_perm.numel() == (hi - lo)
                and bool(torch.equal(shifted_perm, torch.arange(hi - lo, device=shifted_perm.device)))
            )
            base_part = self._slice_packed_rows_unpermuted(p, lo, hi)
            return M5EXL3LinearPart(packed=base_part, row_perm=None if is_identity else shifted_perm)

        return M5EXL3LinearPart(packed=self._slice_packed_rows_unpermuted(p, r0, r1))

    @staticmethod
    def _slice_packed_rows_unpermuted(p: PackedEXL3Part, r0: int, r1: int) -> PackedEXL3Part:
        abs_out0 = p.out_trim_offset + r0
        abs_out1 = p.out_trim_offset + r1
        full_out_pad = int(p.trellis.shape[1]) * 16
        n_blk0 = _align_down_128(abs_out0)
        n_blk1 = min(full_out_pad, _align_up_128(abs_out1))
        tn0, tn1 = n_blk0 // 16, n_blk1 // 16
        trellis = p.trellis[:, tn0:tn1, :].contiguous()
        svh = p.svh[n_blk0:n_blk1].contiguous()
        bias = p.bias[r0:r1].contiguous() if p.bias is not None else None
        return PackedEXL3Part(
            trellis=trellis,
            suh=p.suh,
            svh=svh,
            k_half2=p.k_half2,
            codebook=p.codebook,
            in_features=p.in_features,
            out_features=r1 - r0,
            in_pad_offset=p.in_pad_offset,
            out_trim_offset=abs_out0 - n_blk0,
            bias=bias,
        )

    def slice_cols(self, c0: int, c1: int) -> "M5EXL3LinearPart":
        """Exact input-column slice `[:, c0:c1]` (128-aligned EXL3 Hadamard block slicing)."""
        c0, c1 = int(c0), int(c1)
        if not (0 <= c0 < c1 <= self.cols):
            raise ValueError(f"column slice [{c0}, {c1}) out of bounds for cols={self.cols}")
        if c0 == 0 and c1 == self.cols:
            return self
        if self.packed is None:
            assert self.weight is not None
            b = self.bias.contiguous() if (self.bias is not None and c0 == 0) else None
            return M5EXL3LinearPart(weight=self.weight[:, c0:c1].contiguous(), bias=b)

        p = self.packed
        abs_in0 = p.in_pad_offset + c0
        abs_in1 = p.in_pad_offset + c1
        full_in_pad = int(p.trellis.shape[0]) * 16
        k_blk0 = _align_down_128(abs_in0)
        k_blk1 = min(full_in_pad, _align_up_128(abs_in1))
        tk0, tk1 = k_blk0 // 16, k_blk1 // 16
        trellis = p.trellis[tk0:tk1, :, :].contiguous()
        suh = p.suh[k_blk0:k_blk1].contiguous()
        bias = p.bias.contiguous() if (p.bias is not None and c0 == 0) else None
        sliced = PackedEXL3Part(
            trellis=trellis,
            suh=suh,
            svh=p.svh,
            k_half2=p.k_half2,
            codebook=p.codebook,
            in_features=c1 - c0,
            out_features=p.out_features,
            in_pad_offset=abs_in0 - k_blk0,
            out_trim_offset=p.out_trim_offset,
            bias=bias,
        )
        return M5EXL3LinearPart(packed=sliced, row_perm=self.row_perm)

    def forward(self, x: torch.Tensor, fp32: bool = False) -> torch.Tensor:
        if x.shape[-1] != self.cols:
            raise ValueError(f"M5EXL3LinearPart: x has {x.shape[-1]} features, expected {self.cols}")
        out_dtype = torch.float32 if fp32 else x.dtype
        if x.numel() == 0:
            return torch.empty((*x.shape[:-1], self.rows), dtype=out_dtype, device=x.device)

        if self.packed is not None:
            # On CPU, promote input to FP32 when fp32=True so exl3_linear_cpu keeps full FP32 output.
            # On CUDA, keep BF16/FP16 activations for Tensor Cores and cast output to FP32 if requested.
            inp = x.float() if (fp32 and not x.is_cuda) else x
            y = self.packed(inp)
            if self.row_perm is not None:
                perm = self.row_perm if self.row_perm.device == y.device else self.row_perm.to(y.device)
                y = y.index_select(-1, perm)
            return y.to(out_dtype) if y.dtype != out_dtype else y

        assert self.weight is not None
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.cols)
        dev = x2.device
        w = self.weight if self.weight.device == dev else self.weight.to(dev)
        b = self.bias
        if b is not None and b.device != dev:
            b = b.to(dev)

        if fp32:
            if x2.is_cuda and x2.dtype == torch.bfloat16 and w.dtype == torch.bfloat16:
                y = torch.mm(x2, w.T, out_dtype=torch.float32)
            else:
                xf = x2.float()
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

        y = F.linear(x2.to(w.dtype), w, b.to(w.dtype) if b is not None else None)
        return y.to(x.dtype).reshape(*lead, self.rows)


# ---------------------------------------------------------------------------
# EXL3 routed expert stage (uniform + mixed-bpw/codebook buckets)
# ---------------------------------------------------------------------------


@dataclass
class _EXL3ExpertBucket:
    """Contiguous stacked EXL3 tensors for all experts sharing `(k_half2, codebook, tk, tn)`."""

    k_half2: int
    codebook: int
    tk: int
    tn: int
    expert_ids: tuple[int, ...]     # local expert ids in [0, E)
    trellis: torch.Tensor           # int16 [E_b, tk, tn, k_half2 * 8]
    suh: torch.Tensor               # float16 [E_b, tk * 16]
    svh: torch.Tensor               # float16 [E_b, tn * 16]


class M5EXL3ExpertStage:
    """One EXL3 routed-expert projection (`w1` or `w2`) implementing `Relu2Experts`'s stage contract.

    Groups experts into contiguous stacked buckets keyed by `(k_half2, codebook, tk, tn)`:
      - Uniform checkpoints (all 5 `turboderp` Nano branches): 1 single contiguous stacked tensor
        for all experts (zero allocator fragmentation, fast `.to(device)`).
      - Heterogeneous mixed-bpw / mixed-codebook checkpoints: 1 stacked tensor per `(k_half2, codebook)`
        bucket, STILL exposing unified per-expert CUDA pointer tables so `exl3_moe_proj` /
        `exl3_moe_mma_decode_grouped_c` / `exl3_moe_mma_grouped_c` execute all experts in one launch
        whenever `(tk, tn)` is uniform (with per-bucket fallback otherwise).
    """

    def __init__(
        self,
        trellises: Sequence[torch.Tensor],
        suhs: Sequence[torch.Tensor],
        svhs: Sequence[torch.Tensor],
        k_half2s: Sequence[int],
        codebooks: Sequence[int],
        *,
        rows: int,
        cols: int,
        device: str | torch.device = "cpu",
    ) -> None:
        n_exp = len(trellises)
        if not (len(suhs) == len(svhs) == len(k_half2s) == len(codebooks) == n_exp):
            raise ValueError("M5EXL3ExpertStage: mismatched expert component list lengths")
        self.E = int(n_exp)
        self.rows = int(rows)
        self.cols = int(cols)
        self.device = torch.device(device)

        # Group experts into contiguous stacked buckets by (k_half2, codebook, tk, tn).
        grouped: dict[tuple[int, int, int, int], list[int]] = {}
        for e in range(self.E):
            t = trellises[e]
            if t.ndim != 3:
                raise ValueError(f"Expert {e} trellis must be 3D, got {tuple(t.shape)}")
            key = (int(k_half2s[e]), int(codebooks[e]), int(t.shape[0]), int(t.shape[1]))
            grouped.setdefault(key, []).append(e)

        buckets: list[_EXL3ExpertBucket] = []
        loc_map: list[tuple[int, int]] = [(-1, -1)] * self.E
        for b_idx, ((kh2, cb, tk, tn), e_ids) in enumerate(grouped.items()):
            t_stack = torch.stack([trellises[e].contiguous() for e in e_ids], dim=0).contiguous()
            su_stack = torch.stack([suhs[e].to(torch.float16).contiguous() for e in e_ids], dim=0).contiguous()
            sv_stack = torch.stack([svhs[e].to(torch.float16).contiguous() for e in e_ids], dim=0).contiguous()
            buckets.append(
                _EXL3ExpertBucket(
                    k_half2=kh2,
                    codebook=cb,
                    tk=tk,
                    tn=tn,
                    expert_ids=tuple(e_ids),
                    trellis=t_stack,
                    suh=su_stack,
                    svh=sv_stack,
                )
            )
            for slot, e in enumerate(e_ids):
                loc_map[e] = (b_idx, slot)

        self.buckets: list[_EXL3ExpertBucket] = buckets
        self._expert_loc: tuple[tuple[int, int], ...] = tuple(loc_map)
        self.is_uniform: bool = len(buckets) <= 1

        # Uniform tile geometry check for single-launch CUDA MoE kernels.
        tile_shapes = {(b.tk, b.tn) for b in buckets}
        self._uniform_tiles: bool = len(tile_shapes) == 1
        self._tk: int = buckets[0].tk if self._uniform_tiles else 0
        self._tn: int = buckets[0].tn if self._uniform_tiles else 0
        cbs = {b.codebook for b in buckets}
        self._uniform_cb: int = next(iter(cbs)) if len(cbs) == 1 else -1

        self._trellis_ptrs: torch.Tensor | None = None
        self._suh_ptrs: torch.Tensor | None = None
        self._svh_ptrs: torch.Tensor | None = None
        self._k_half2_arr: torch.Tensor | None = None
        self._cb_arr: torch.Tensor | None = None
        self._bucket_ptrs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        if self.device.type != "cpu":
            self.to(self.device)

    @property
    def nbytes(self) -> int:
        total = 0
        for b in self.buckets:
            total += b.trellis.numel() * b.trellis.element_size()
            total += b.suh.numel() * b.suh.element_size()
            total += b.svh.numel() * b.svh.element_size()
        for arr in (self._trellis_ptrs, self._suh_ptrs, self._svh_ptrs, self._k_half2_arr, self._cb_arr):
            if arr is not None:
                total += arr.numel() * arr.element_size()
        return int(total)

    def _rebuild_device_tables(self) -> None:
        self._trellis_ptrs = None
        self._suh_ptrs = None
        self._svh_ptrs = None
        self._k_half2_arr = None
        self._cb_arr = None
        self._bucket_ptrs = []
        if self.device.type != "cuda" or self.E == 0:
            return

        t_ptrs = [0] * self.E
        su_ptrs = [0] * self.E
        sv_ptrs = [0] * self.E
        kh2s = [0] * self.E
        cbs = [0] * self.E

        for b in self.buckets:
            t_base = b.trellis.data_ptr()
            t_stride = b.trellis[0].numel() * b.trellis.element_size()
            su_base = b.suh.data_ptr()
            su_stride = b.suh[0].numel() * b.suh.element_size()
            sv_base = b.svh.data_ptr()
            sv_stride = b.svh[0].numel() * b.svh.element_size()

            b_tp, b_sup, b_svp, b_kh, b_cb = [], [], [], [], []
            for slot, e in enumerate(b.expert_ids):
                tp = t_base + slot * t_stride
                sup = su_base + slot * su_stride
                svp = sv_base + slot * sv_stride
                t_ptrs[e] = tp
                su_ptrs[e] = sup
                sv_ptrs[e] = svp
                kh2s[e] = b.k_half2
                cbs[e] = b.codebook
                b_tp.append(tp)
                b_sup.append(sup)
                b_svp.append(svp)
                b_kh.append(b.k_half2)
                b_cb.append(b.codebook)

            if not self._uniform_tiles:
                self._bucket_ptrs.append((
                    torch.tensor(b_tp, dtype=torch.int64, device=self.device),
                    torch.tensor(b_sup, dtype=torch.int64, device=self.device),
                    torch.tensor(b_svp, dtype=torch.int64, device=self.device),
                    torch.tensor(b_kh, dtype=torch.int32, device=self.device),
                    torch.tensor(b_cb, dtype=torch.int32, device=self.device),
                ))

        self._trellis_ptrs = torch.tensor(t_ptrs, dtype=torch.int64, device=self.device)
        self._suh_ptrs = torch.tensor(su_ptrs, dtype=torch.int64, device=self.device)
        self._svh_ptrs = torch.tensor(sv_ptrs, dtype=torch.int64, device=self.device)
        self._k_half2_arr = torch.tensor(kh2s, dtype=torch.int32, device=self.device)
        self._cb_arr = torch.tensor(cbs, dtype=torch.int32, device=self.device)

    def to(self, device: str | torch.device) -> "M5EXL3ExpertStage":
        dev = torch.device(device)
        for b in self.buckets:
            b.trellis = b.trellis.to(dev).contiguous()
            b.suh = b.suh.to(dev).contiguous()
            b.svh = b.svh.to(dev).contiguous()
        self.device = dev
        self._rebuild_device_tables()
        return self

    def dense(self, e: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Exact CPU dequantization of local expert `e` -> `[rows, cols]` in `dtype`."""
        e = int(e)
        if not (0 <= e < self.E):
            raise IndexError(f"expert index {e} out of bounds for E={self.E}")
        b_idx, slot = self._expert_loc[e]
        b = self.buckets[b_idx]
        w_kn = exl3_dequant_cpu(b.trellis[slot], b.suh[slot], b.svh[slot], b.k_half2, b.codebook)
        return w_kn[: self.cols, : self.rows].T.contiguous().to(dtype)

    def _run_cpu(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        t_tokens, top_k = int(ids.shape[0]), int(ids.shape[1])
        num_pairs = t_tokens * top_k
        out = torch.zeros((num_pairs, self.rows), dtype=torch.float32, device=x.device)
        if num_pairs == 0 or self.E == 0:
            return out
        flat_ids = ids.reshape(-1)
        x_f32 = x.float()
        for e in flat_ids.unique().tolist():
            e_int = int(e)
            if e_int < 0 or e_int >= self.E:
                continue
            sel = (flat_ids == e_int).nonzero(as_tuple=True)[0]
            rows_in = x_f32[sel // top_k] if shared else x_f32[sel]
            b_idx, slot = self._expert_loc[e_int]
            b = self.buckets[b_idx]
            y_e = exl3_linear_cpu(
                rows_in,
                b.trellis[slot],
                b.suh[slot],
                b.svh[slot],
                b.k_half2,
                b.codebook,
                out_features=self.rows,
            )
            out[sel] = y_e.float().to(out.device)
        return out

    def _run_cuda_uniform_tiles(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        shared: bool,
        *,
        trellis_ptrs: torch.Tensor,
        suh_ptrs: torch.Tensor,
        svh_ptrs: torch.Tensor,
        k_half2_arr: torch.Tensor,
        cb_arr: torch.Tensor,
        num_experts: int,
        tk: int,
        tn: int,
        uniform_cb: int,
    ) -> torch.Tensor:
        t_tokens, top_k = int(ids.shape[0]), int(ids.shape[1])
        num_pairs = t_tokens * top_k
        work_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        if num_pairs == 0 or num_experts == 0:
            return torch.zeros((num_pairs, self.rows), dtype=x.dtype, device=x.device)

        xc = (x if x.dtype == work_dtype else x.to(work_dtype)).contiguous()
        ids_i32 = ids.to(torch.int32).contiguous()
        is_bf16 = 1 if work_dtype == torch.bfloat16 else 0
        k_pad = tk * 16
        n_pad = tn * 16
        in_dim = int(xc.shape[-1])
        capturing = torch.cuda.is_current_stream_capturing()

        lib = _load_exl3_lib()
        if lib is None:
            return self._run_cpu(x, ids, shared)

        stream = _cuda_stream_ptr(x.device)

        # Fast GPU-only grouped Tensor-Core MMA path for batched decode & prefill (`num_pairs > 128`,
        # zero host sync, 100% CUDA-graph safe, works for any num_experts e.g. Mistral 5 E=512!).
        if num_pairs > 128 and _can_use_mma(x.device):
            from ..inkling.iq_cuda import build_expert_tiles_chunk_gpu, sort_tokens_by_expert

            flat_ids = ids_i32.reshape(-1)
            perm, offs = sort_tokens_by_expert(flat_ids, num_experts)
            s_ids = flat_ids.index_select(0, perm).contiguous()
            s_src = (perm // top_k) if shared else perm
            x_sorted = xc.index_select(0, s_src).contiguous()
            x_h = torch.empty((num_pairs, k_pad), dtype=work_dtype, device=x.device)
            err = lib.exl3_moe_had_in_c(
                x_sorted.data_ptr(), x_h.data_ptr(), suh_ptrs.data_ptr(), s_ids.data_ptr(),
                num_pairs, 1, num_experts, in_dim, k_pad, 0, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_had_in_c (grouped) failed with CUDA error {err}")

            y_h = torch.zeros((num_pairs, n_pad), dtype=work_dtype, device=x.device)
            for e_start in range(0, num_experts, 256):
                e_count = min(256, num_experts - e_start)
                t0, t1, te = build_expert_tiles_chunk_gpu(offs, num_pairs, e_start, e_count, 32)
                if e_start > 0:
                    te = torch.where(te >= 0, te + e_start, te)
                tile_meta = torch.stack((te, t0, t1), dim=1).contiguous()
                err = lib.exl3_moe_mma_grouped_c(
                    x_h.data_ptr(), trellis_ptrs.data_ptr(), k_half2_arr.data_ptr(), cb_arr.data_ptr(),
                    tile_meta.data_ptr(), y_h.data_ptr(),
                    int(tile_meta.shape[0]), tk, tn, uniform_cb, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_mma_grouped_c (grouped) failed with CUDA error {err}")

            y_sorted = torch.empty((num_pairs, self.rows), dtype=work_dtype, device=x.device)
            err = lib.exl3_moe_had_out_c(
                y_h.data_ptr(), y_sorted.data_ptr(), svh_ptrs.data_ptr(), 0, s_ids.data_ptr(),
                num_pairs, num_experts, n_pad, self.rows, 0, is_bf16, stream,
            )
            if err != 0:
                raise RuntimeError(f"exl3_moe_had_out_c (grouped) failed with CUDA error {err}")
            y_out = torch.empty((num_pairs, self.rows), dtype=work_dtype, device=x.device)
            y_out.index_copy_(0, perm, y_sorted)
            return y_out if y_out.dtype == x.dtype else y_out.to(x.dtype)

        # Decode / CUDA-graph capture path (zero host synchronization!)
        if num_pairs <= 128 or capturing:
            if t_tokens >= 2 and num_pairs <= 128 and _can_use_mma(x.device):
                x_h = torch.empty((num_pairs, k_pad), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_had_in_c(
                    xc.data_ptr(), x_h.data_ptr(), suh_ptrs.data_ptr(), ids_i32.data_ptr(),
                    num_pairs, top_k, num_experts, in_dim, k_pad, 1 if shared else 0, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_had_in_c failed with CUDA error {err}")

                grp_expert = torch.empty((num_pairs,), dtype=torch.int32, device=x.device)
                grp_count = torch.empty((num_pairs,), dtype=torch.int32, device=x.device)
                grp_pairs = torch.empty((num_pairs, 16), dtype=torch.int32, device=x.device)
                err = lib.exl3_moe_build_groups_c(
                    ids_i32.data_ptr(), grp_expert.data_ptr(), grp_count.data_ptr(), grp_pairs.data_ptr(),
                    num_pairs, num_experts, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_build_groups_c failed with CUDA error {err}")

                y_f32 = torch.empty((num_pairs, n_pad), dtype=torch.float32, device=x.device)
                err = lib.exl3_moe_mma_decode_grouped_c(
                    x_h.data_ptr(), trellis_ptrs.data_ptr(), k_half2_arr.data_ptr(), cb_arr.data_ptr(),
                    grp_expert.data_ptr(), grp_count.data_ptr(), grp_pairs.data_ptr(), y_f32.data_ptr(),
                    num_pairs, tk, tn, uniform_cb, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_mma_decode_grouped_c failed with CUDA error {err}")

                y_out = torch.empty((num_pairs, self.rows), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_had_out_c(
                    y_f32.data_ptr(), y_out.data_ptr(), svh_ptrs.data_ptr(), 0, ids_i32.data_ptr(),
                    num_pairs, num_experts, n_pad, self.rows, 1, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_had_out_c failed with CUDA error {err}")
                return y_out if y_out.dtype == x.dtype else y_out.to(x.dtype)

            # B=1 decode, sm_75, or large captured batch: single CUDA-graph-safe `exl3_moe_proj`
            if uniform_cb >= 0 and not capturing:
                x_h = torch.empty((num_pairs, k_pad), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_had_in_c(
                    xc.data_ptr(), x_h.data_ptr(), suh_ptrs.data_ptr(), ids_i32.data_ptr(),
                    num_pairs, top_k, num_experts, in_dim, k_pad, 1 if shared else 0, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_had_in_c failed with CUDA error {err}")
                y_f32 = torch.empty((num_pairs, n_pad), dtype=torch.float32, device=x.device)
                err = lib.exl3_moe_gemv_f32_c(
                    x_h.data_ptr(), trellis_ptrs.data_ptr(), k_half2_arr.data_ptr(), cb_arr.data_ptr(),
                    ids_i32.data_ptr(), y_f32.data_ptr(),
                    num_pairs, num_experts, tk, tn, uniform_cb, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_gemv_f32_c failed with CUDA error {err}")
                y_out = torch.empty((num_pairs, self.rows), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_had_out_c(
                    y_f32.data_ptr(), y_out.data_ptr(), svh_ptrs.data_ptr(), 0, ids_i32.data_ptr(),
                    num_pairs, num_experts, n_pad, self.rows, 1, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_had_out_c failed with CUDA error {err}")
                return y_out if y_out.dtype == x.dtype else y_out.to(x.dtype)

            y_out = exl3_moe_proj(
                xc, trellis_ptrs, suh_ptrs, svh_ptrs, k_half2_arr, cb_arr,
                ids_i32, tk, tn, self.rows, share_input=shared,
            )
            return y_out if y_out.dtype == x.dtype else y_out.to(x.dtype)

        # Prefill path (`num_pairs > 128` and not capturing): sort by expert and run grouped Tensor Cores.
        y_out = torch.zeros((num_pairs, self.rows), dtype=work_dtype, device=x.device)
        flat_ids = ids_i32.reshape(-1)
        valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
        valid_pairs = valid_mask.nonzero(as_tuple=True)[0]
        if valid_pairs.numel() == 0:
            return y_out if y_out.dtype == x.dtype else y_out.to(x.dtype)

        v_ids = flat_ids[valid_pairs]
        order = torch.argsort(v_ids)
        s_ids = v_ids[order].contiguous()
        s_pairs = valid_pairs[order]
        s_src = (s_pairs // top_k) if shared else s_pairs
        x_sorted = xc.index_select(0, s_src).contiguous()
        uniq, counts = torch.unique_consecutive(s_ids, return_counts=True)
        num_active = int(uniq.numel())
        counts_cpu = counts.tolist()
        offsets = [0]
        for c in counts_cpu:
            offsets.append(offsets[-1] + int(c))
        total_valid = int(s_ids.numel())

        if _can_use_mma(x.device):
            uniq_cpu = uniq.tolist()
            chunk_e = num_active if total_valid <= 32768 else max(1, min(32, num_active))
            for c0 in range(0, num_active, chunk_e):
                c1 = min(c0 + chunk_e, num_active)
                p0, p1 = offsets[c0], offsets[c1]
                n_p = p1 - p0
                if n_p <= 0:
                    continue
                ids_chunk = s_ids[p0:p1].contiguous()
                x_chunk = x_sorted[p0:p1].contiguous()
                tiles_flat: list[int] = []
                for slot_i in range(c0, c1):
                    e_id = int(uniq_cpu[slot_i])
                    lo = offsets[slot_i] - p0
                    hi = offsets[slot_i + 1] - p0
                    for r0 in range(lo, hi, 32):
                        tiles_flat.extend((e_id, r0, min(hi, r0 + 32)))
                tile_meta = torch.tensor(tiles_flat, dtype=torch.int32, device=x.device).view(-1, 3)

                x_h = torch.empty((n_p, k_pad), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_had_in_c(
                    x_chunk.data_ptr(), x_h.data_ptr(), suh_ptrs.data_ptr(), ids_chunk.data_ptr(),
                    n_p, 1, num_experts, in_dim, k_pad, 0, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_had_in_c (prefill) failed with CUDA error {err}")

                y_h = torch.empty((n_p, n_pad), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_mma_grouped_c(
                    x_h.data_ptr(), trellis_ptrs.data_ptr(), k_half2_arr.data_ptr(), cb_arr.data_ptr(),
                    tile_meta.data_ptr(), y_h.data_ptr(),
                    int(tile_meta.shape[0]), tk, tn, uniform_cb, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_mma_grouped_c failed with CUDA error {err}")

                y_chunk = torch.empty((n_p, self.rows), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_had_out_c(
                    y_h.data_ptr(), y_chunk.data_ptr(), svh_ptrs.data_ptr(), 0, ids_chunk.data_ptr(),
                    n_p, num_experts, n_pad, self.rows, 0, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_had_out_c (prefill) failed with CUDA error {err}")
                y_out.index_copy_(0, s_pairs[p0:p1], y_chunk)
        else:
            # sm_75 fallback: chunked batch-reconstruct + cuBLAS GEMM
            eff_chunk = max(1, min(16, num_active))
            w_buf = torch.empty((eff_chunk, k_pad, n_pad), dtype=work_dtype, device=x.device)
            for c0 in range(0, num_active, eff_chunk):
                c1 = min(c0 + eff_chunk, num_active)
                n_e = c1 - c0
                p0, p1 = offsets[c0], offsets[c1]
                n_p = p1 - p0
                if n_p <= 0:
                    continue
                e_chunk = uniq[c0:c1].to(torch.int32).contiguous()
                ids_chunk = s_ids[p0:p1].contiguous()
                x_chunk = x_sorted[p0:p1].contiguous()
                x_h = torch.empty((n_p, k_pad), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_had_in_c(
                    x_chunk.data_ptr(), x_h.data_ptr(), suh_ptrs.data_ptr(), ids_chunk.data_ptr(),
                    n_p, 1, num_experts, in_dim, k_pad, 0, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_had_in_c (reconstruct) failed with CUDA error {err}")
                err = lib.exl3_reconstruct_batch_c(
                    trellis_ptrs.data_ptr(), k_half2_arr.data_ptr(), cb_arr.data_ptr(), e_chunk.data_ptr(),
                    w_buf.data_ptr(), n_e, tk, tn, uniform_cb, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_reconstruct_batch_c failed with CUDA error {err}")
                y_h = torch.empty((n_p, n_pad), dtype=work_dtype, device=x.device)
                for slot in range(n_e):
                    lo = offsets[c0 + slot] - p0
                    hi = offsets[c0 + slot + 1] - p0
                    torch.mm(x_h[lo:hi], w_buf[slot], out=y_h[lo:hi])
                y_chunk = torch.empty((n_p, self.rows), dtype=work_dtype, device=x.device)
                err = lib.exl3_moe_had_out_c(
                    y_h.data_ptr(), y_chunk.data_ptr(), svh_ptrs.data_ptr(), 0, ids_chunk.data_ptr(),
                    n_p, num_experts, n_pad, self.rows, 0, is_bf16, stream,
                )
                if err != 0:
                    raise RuntimeError(f"exl3_moe_had_out_c (reconstruct) failed with CUDA error {err}")
                y_out.index_copy_(0, s_pairs[p0:p1], y_chunk)

        return y_out if y_out.dtype == x.dtype else y_out.to(x.dtype)

    def run(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        shared: bool,
        pass_index: int | None = None,
    ) -> torch.Tensor:
        """Compute routed expert outputs `[T * k, rows]` for `x` and `ids [T, k]`."""
        del pass_index
        t_tokens, top_k = int(ids.shape[0]), int(ids.shape[1])
        num_pairs = t_tokens * top_k
        if num_pairs == 0 or self.E == 0:
            return torch.zeros(
                (num_pairs, self.rows),
                dtype=x.dtype if x.is_cuda else torch.float32,
                device=x.device,
            )
        if not x.is_cuda or self.device.type != "cuda":
            return self._run_cpu(x, ids, shared)
        if num_pairs > 32768 and not torch.cuda.is_current_stream_capturing():
            t_step = max(1, 32768 // max(top_k, 1))
            chunks = []
            for t0 in range(0, t_tokens, t_step):
                t1 = min(t_tokens, t0 + t_step)
                x_sub = x[t0:t1] if shared else x[t0 * top_k : t1 * top_k]
                chunks.append(self.run(x_sub, ids[t0:t1], shared))
            return torch.cat(chunks, dim=0)

        if self._uniform_tiles:
            assert self._trellis_ptrs is not None
            assert self._suh_ptrs is not None
            assert self._svh_ptrs is not None
            assert self._k_half2_arr is not None
            assert self._cb_arr is not None
            return self._run_cuda_uniform_tiles(
                x, ids, shared,
                trellis_ptrs=self._trellis_ptrs,
                suh_ptrs=self._suh_ptrs,
                svh_ptrs=self._svh_ptrs,
                k_half2_arr=self._k_half2_arr,
                cb_arr=self._cb_arr,
                num_experts=self.E,
                tk=self._tk,
                tn=self._tn,
                uniform_cb=self._uniform_cb,
            )

        # Fallback when experts have heterogeneous padded tile shapes (tk, tn): dispatch per bucket.
        out = torch.zeros((num_pairs, self.rows), dtype=x.dtype, device=x.device)
        flat_ids = ids.reshape(-1)
        for b, (tp, sup, svp, kh, cb) in zip(self.buckets, self._bucket_ptrs):
            remap = torch.full((self.E,), -1, dtype=torch.int32, device=x.device)
            for slot, e in enumerate(b.expert_ids):
                remap[e] = slot
            valid = (flat_ids >= 0) & (flat_ids < self.E)
            local = torch.where(valid, remap[flat_ids.clamp(0, self.E - 1).long()], remap.new_full((), -1))
            mask = local >= 0
            if not bool(mask.any()):
                continue
            y_b = self._run_cuda_uniform_tiles(
                x, local.view(t_tokens, top_k), shared,
                trellis_ptrs=tp, suh_ptrs=sup, svh_ptrs=svp, k_half2_arr=kh, cb_arr=cb,
                num_experts=len(b.expert_ids), tk=b.tk, tn=b.tn, uniform_cb=b.codebook,
            )
            out[mask] = y_b[mask]
        return out


# ---------------------------------------------------------------------------
# Checkpoint metadata descriptors & M5EXL3View
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LinearSource:
    release_name: str
    rows: int
    cols: int
    exl3_spec: EXL3LayerSpec | None = None
    dense_key: str | None = None
    dense_file: str | None = None
    dense_dtype: str | None = None
    bias_key: str | None = None
    bias_file: str | None = None
    row_perm: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _FloatSource:
    hf_key: str
    file: str
    kind: str  # "copy" | "conv1d_split" | "conv1d_2d"
    release_targets: tuple[tuple[str, int], ...]  # ((release_name, rows_or_0), ...)


def _scan_dir_single_pass(
    root: Path,
) -> tuple[EXL3ModelIndex, dict[str, tuple[str, list[int], str]]]:
    """Scan all safetensors JSON headers once to produce both `EXL3ModelIndex` and full tensor metadata."""
    cfg_path = root / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    sf_files = _list_safetensors_files(root)

    all_tensors: dict[str, tuple[str, list[int], str]] = {}
    for sf in sf_files:
        hdr = _read_safetensors_header(sf)
        for name, meta in hdr.items():
            if isinstance(meta, dict) and "shape" in meta:
                all_tensors[name] = (sf.name, [int(d) for d in meta["shape"]], str(meta.get("dtype", "")))

    trellis_prefixes = sorted(
        name[: -len(".trellis")] for name in all_tensors if name.endswith(".trellis")
    )
    layers: dict[str, EXL3LayerSpec] = {}
    consumed: set[str] = set()

    for prefix in trellis_prefixes:
        t_key = f"{prefix}.trellis"
        t_file, t_shape, _ = all_tensors[t_key]
        if len(t_shape) != 3:
            continue
        tk, tn, tile_u16 = t_shape[0], t_shape[1], t_shape[2]
        if tile_u16 <= 0 or tile_u16 % 8 != 0:
            continue
        k_half2 = tile_u16 // 8

        if f"{prefix}.suh" in all_tensors:
            su_key, su_packed = f"{prefix}.suh", False
        elif f"{prefix}.su" in all_tensors:
            su_key, su_packed = f"{prefix}.su", True
        else:
            continue

        if f"{prefix}.svh" in all_tensors:
            sv_key, sv_packed = f"{prefix}.svh", False
        elif f"{prefix}.sv" in all_tensors:
            sv_key, sv_packed = f"{prefix}.sv", True
        else:
            continue

        if f"{prefix}.mul1" in all_tensors:
            cb = CODEBOOK_MUL1
            consumed.add(f"{prefix}.mul1")
        elif f"{prefix}.mcg" in all_tensors:
            cb = CODEBOOK_MCG
            consumed.add(f"{prefix}.mcg")
        else:
            cb = CODEBOOK_3INST

        bias_key = f"{prefix}.bias" if f"{prefix}.bias" in all_tensors else None
        bias_file = all_tensors[bias_key][0] if bias_key else None

        layers[prefix] = EXL3LayerSpec(
            prefix=prefix,
            tk=tk,
            tn=tn,
            k_half2=k_half2,
            codebook=cb,
            trellis_file=t_file,
            su_key=su_key,
            su_file=all_tensors[su_key][0],
            su_is_packed=su_packed,
            sv_key=sv_key,
            sv_file=all_tensors[sv_key][0],
            sv_is_packed=sv_packed,
            bias_key=bias_key,
            bias_file=bias_file,
        )
        consumed.update((t_key, su_key, sv_key))
        if bias_key:
            consumed.add(bias_key)

    non_exl3 = {name: info[0] for name, info in all_tensors.items() if name not in consumed}
    index = EXL3ModelIndex(
        model_dir=root,
        config=cfg,
        layers=layers,
        non_exl3_keys=non_exl3,
        safetensors_files=[f.name for f in sf_files],
    )
    return index, all_tensors


class M5EXL3View:
    """Unified `M5CheckpointView` over a local Mistral 5 / NemoChonk EXL3 safetensors directory."""

    ARCH = ARCH
    format_name = FORMAT_NAME

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir).expanduser()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Mistral 5 EXL3 directory not found: {self.model_dir}")
        self.index, self._tensor_meta = _scan_dir_single_pass(self.model_dir)
        self.config: dict[str, Any] = self.index.config
        self.text_config: dict[str, Any] = (
            self.config["text_config"]
            if isinstance(self.config.get("text_config"), dict)
            else self.config
        )

        pattern = self.text_config.get("hybrid_layer_pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"{self.model_dir}/config.json missing text_config.hybrid_layer_pattern")
        self.pattern: str = pattern
        self.blocks: list[_BlockSpec] = _parse_hybrid_pattern(pattern)

        # Core geometry from text_config
        tc = self.text_config
        self.hidden_size: int = int(tc["hidden_size"])
        self.intermediate_size: int = int(tc["intermediate_size"])
        self.vocab_size: int = int(tc.get("vocab_size") or self.config["vocab_size"])
        self.num_attention_heads: int = int(tc["num_attention_heads"])
        self.num_key_value_heads: int = int(tc.get("num_key_value_heads", 1))
        self.head_dim: int = int(tc.get("head_dim", 256))

        self.gdp_n_qk_heads: int = int(tc.get("gdp_n_qk_heads", 24))
        self.gdp_n_v_heads: int = int(tc.get("gdp_n_v_heads", self.gdp_n_qk_heads))
        self.gdp_qk_head_dim: int = int(tc.get("gdp_qk_head_dim", 128))
        self.gdp_v_head_dim: int = int(tc.get("gdp_v_head_dim", 64))
        self.gdp_conv_kernel_size: int = int(tc.get("gdp_conv_kernel_size", 4))
        self.gdp_num_householder: int = int(tc.get("gdp_num_householder", 3))

        self.dsa_topk: int = int(tc.get("dsa_topk", 2048))
        self.dsa_n_heads: int = int(tc.get("dsa_n_heads", 4))
        self.dsa_head_dim: int = int(tc.get("dsa_head_dim", 128))
        self.dsa_norm_eps: float = float(tc.get("dsa_norm_eps", 1e-6))

        self.num_experts: int = int(tc.get("moe_num_experts", 512))
        self.num_experts_per_tok: int = int(tc.get("moe_num_experts_per_tok", 10))
        self.expert_hidden_dim: int = int(tc.get("moe_expert_hidden_dim", 4096))
        self.expert_latent_dim: int = int(tc.get("moe_expert_latent_dim", 768))
        self.num_shared_experts: int = int(tc.get("moe_num_shared_experts", 1))
        self.routed_scale: float = float(tc.get("moe_routed_scale", 3.16))
        self.wide_residual_num_streams: int = int(tc.get("wide_residual_num_streams", 3))
        self.wide_residual_max_forget: float = float(tc.get("wide_residual_max_forget", 0.1))

        # Auto-detect HF LM key prefix ("model.language_model" for VLM vs "model" for text-only)
        if any(k.startswith("model.language_model.") for k in self._tensor_meta):
            self.lm_prefix = "model.language_model"
        else:
            self.lm_prefix = "model"

        self._handles: dict[str, Any] = {}
        self._linears: dict[str, _LinearSource] = {}
        self._floats: list[_FloatSource] = []
        self._moe_by_sublayer: dict[int, tuple[int, list[EXL3LayerSpec], list[EXL3LayerSpec]]] = {}
        self._dsa_has_indexer: dict[int, bool] = {}
        self._emb_quantized: bool = False
        self._emb_trellis_key: str | None = None
        self._emb_trellis_file: str | None = None
        self._emb_signs_key: str | None = None
        self._emb_signs_file: str | None = None
        self._emb_weight_key: str | None = None
        self._emb_weight_file: str | None = None
        self._emb_type_str: str = "BF16"
        self.skipped: list[str] = []

        self._build_mapping()

    def _get_handle(self, filename: str):
        fh = self._handles.get(filename)
        if fh is None:
            from safetensors import safe_open

            fh = safe_open(str(self.model_dir / filename), framework="pt", device="cpu")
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

    def __enter__(self) -> "M5EXL3View":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _build_mapping(self) -> None:
        lm = self.lm_prefix
        consumed: set[str] = set()

        def mark_exl3(spec: EXL3LayerSpec) -> None:
            consumed.add(f"{spec.prefix}.trellis")
            consumed.add(spec.su_key)
            consumed.add(spec.sv_key)
            if spec.codebook == CODEBOOK_MUL1:
                consumed.add(f"{spec.prefix}.mul1")
            elif spec.codebook == CODEBOOK_MCG:
                consumed.add(f"{spec.prefix}.mcg")
            if spec.bias_key:
                consumed.add(spec.bias_key)

        def register_linear(hf_prefix: str, release_name: str, rows: int, cols: int, *, optional: bool = False) -> bool:
            spec = self.index.layers.get(hf_prefix)
            if spec is not None:
                if rows > spec.out_padded or cols > spec.in_padded:
                    raise ValueError(
                        f"{hf_prefix}: EXL3 padded shape ({spec.out_padded}, {spec.in_padded}) "
                        f"smaller than expected ({rows}, {cols})"
                    )
                mark_exl3(spec)
                self._linears[release_name] = _LinearSource(
                    release_name=release_name, rows=rows, cols=cols, exl3_spec=spec
                )
                return True
            w_key = f"{hf_prefix}.weight"
            meta = self._tensor_meta.get(w_key)
            if meta is not None:
                fname, shape, dtype = meta
                if tuple(shape) != (rows, cols):
                    raise ValueError(f"{w_key}: shape {tuple(shape)} != expected ({rows}, {cols})")
                consumed.add(w_key)
                b_key = f"{hf_prefix}.bias" if f"{hf_prefix}.bias" in self._tensor_meta else None
                b_file = self._tensor_meta[b_key][0] if b_key else None
                if b_key:
                    consumed.add(b_key)
                self._linears[release_name] = _LinearSource(
                    release_name=release_name,
                    rows=rows,
                    cols=cols,
                    dense_key=w_key,
                    dense_file=fname,
                    dense_dtype=dtype,
                    bias_key=b_key,
                    bias_file=b_file,
                )
                return True
            if optional:
                return False
            raise KeyError(f"Missing required linear projection {hf_prefix!r} (for {release_name!r})")

        def register_float(
            hf_candidates: Sequence[str],
            release_name: str,
            *,
            optional: bool = False,
            kind: str = "copy",
        ) -> bool:
            for key in hf_candidates:
                if key in self._tensor_meta:
                    fname = self._tensor_meta[key][0]
                    consumed.add(key)
                    self._floats.append(
                        _FloatSource(hf_key=key, file=fname, kind=kind, release_targets=((release_name, 0),))
                    )
                    return True
            if optional:
                return False
            raise KeyError(f"Missing required float parameter {hf_candidates!r} (for {release_name!r})")

        # 1. Token embedding: quantized `{trellis, signs}` OR dense `.weight`
        emb_t = f"{lm}.embed_tokens.trellis"
        emb_s = f"{lm}.embed_tokens.signs"
        emb_w = f"{lm}.embed_tokens.weight"
        if emb_t in self._tensor_meta and emb_s in self._tensor_meta:
            t_file, t_shape, _ = self._tensor_meta[emb_t]
            s_file, s_shape, _ = self._tensor_meta[emb_s]
            if len(t_shape) != 2 or len(s_shape) != 2 or s_shape[1] != _EMB_GROUP_DIM:
                raise ValueError(f"Invalid EXL3 embedding shapes: trellis={t_shape}, signs={s_shape}")
            groups = s_shape[0]
            k_bits = (t_shape[1] // groups - 1) // 16
            if t_shape[1] != groups * (1 + 16 * k_bits):
                raise ValueError(f"Invalid EXL3 embedding width {t_shape[1]} for groups={groups}")
            self._emb_quantized = True
            self._emb_trellis_key = emb_t
            self._emb_trellis_file = t_file
            self._emb_signs_key = emb_s
            self._emb_signs_file = s_file
            self._emb_type_str = f"EXL3_EMB_K{k_bits}"
            consumed.update((emb_t, emb_s))
        elif emb_w in self._tensor_meta:
            w_file, _, w_dtype = self._tensor_meta[emb_w]
            self._emb_quantized = False
            self._emb_weight_key = emb_w
            self._emb_weight_file = w_file
            self._emb_type_str = w_dtype or "BF16"
            consumed.add(emb_w)
        else:
            raise KeyError(f"Missing token embeddings ({emb_t}+{emb_s} or {emb_w}) in {self.model_dir}")

        # 2. Top-level norm, wide-residual readout, and lm_head
        register_float((f"{lm}.norm.weight",), "norm.weight")
        register_float((f"{lm}.wide_residual_readout.read_logit",), "wide_residual_readout.read_logit")
        lm_head_prefix = "lm_head" if ("lm_head" in self.index.layers or "lm_head.weight" in self._tensor_meta) else f"{lm}.lm_head"
        register_linear(lm_head_prefix, "output.weight", self.vocab_size, self.hidden_size)

        # 3. Per-block mappings (40 HF blocks -> 72 Mistral release sublayers)
        dim = self.hidden_size
        gdp_h, gdp_dk, gdp_dv, gdp_p = (
            self.gdp_n_qk_heads,
            self.gdp_qk_head_dim,
            self.gdp_v_head_dim,
            self.gdp_num_householder,
        )
        d_q = gdp_h * gdp_dk
        d_k = gdp_h * gdp_p * gdp_dk
        d_v = gdp_h * gdp_p * gdp_dv
        d_o = gdp_h * gdp_dv
        mqa_q = self.num_attention_heads * self.head_dim
        mqa_kv = self.num_key_value_heads * self.head_dim

        for blk in self.blocks:
            b = blk.block_idx
            ms = blk.mixer_sublayer
            fs = blk.ffn_sublayer
            hf = f"{lm}.layers.{b}"
            rel_m = f"layers.{ms}"

            # Common mixer norms & wide-residual connection
            register_float((f"{hf}.attention_norm.weight",), f"{rel_m}.attention_norm.weight")
            register_float(
                (f"{hf}.attention_connection.reader.read_logit",),
                f"{rel_m}.attention_connection.reader.read_logit",
            )
            register_float(
                (f"{hf}.attention_connection.writer.write_logit",),
                f"{rel_m}.attention_connection.writer.write_logit",
            )
            register_float(
                (
                    f"{hf}.attention_connection.writer.retention_logit",
                    f"{hf}.attention_connection.writer.discount.retention_logit",
                ),
                f"{rel_m}.attention_connection.writer.discount.retention_logit",
            )

            # Mixer projections & parameters
            if blk.mixer_type == "gdp":
                register_linear(f"{hf}.mixer.q_proj", f"{rel_m}.attention.wq.weight", d_q, dim)
                register_linear(f"{hf}.mixer.k_proj", f"{rel_m}.attention.wk.weight", d_k, dim)
                register_linear(f"{hf}.mixer.v_proj", f"{rel_m}.attention.wv.weight", d_v, dim)
                register_linear(f"{hf}.mixer.o_gate_proj", f"{rel_m}.attention.wo_gate.weight", d_o, dim)
                register_linear(f"{hf}.mixer.o_proj", f"{rel_m}.attention.wo.weight", dim, d_o)
                register_linear(f"{hf}.mixer.decay_proj", f"{rel_m}.attention.w_decay.weight", gdp_h, dim)
                register_linear(f"{hf}.mixer.beta_proj", f"{rel_m}.attention.w_beta.weight", gdp_h * gdp_p, dim)

                register_float((f"{hf}.mixer.A_log",), f"{rel_m}.attention.decay.A_log")
                register_float((f"{hf}.mixer.dt_bias",), f"{rel_m}.attention.decay.dt_bias")
                register_float(
                    (f"{hf}.mixer.o_norm.weight", f"{hf}.mixer.o_norm"),
                    f"{rel_m}.attention.o_norm.weight",
                )

                # Conv1d: fused `mixer.conv1d.weight` [d_q+d_k+d_v, 1, W] OR split `{q,k,v}_conv1d[.weight]`
                fused_conv = f"{hf}.mixer.conv1d.weight"
                if fused_conv in self._tensor_meta:
                    c_file, c_shape, _ = self._tensor_meta[fused_conv]
                    if int(c_shape[0]) != d_q + d_k + d_v:
                        raise ValueError(
                            f"{fused_conv}: rows {c_shape[0]} != expected {d_q + d_k + d_v}"
                        )
                    consumed.add(fused_conv)
                    self._floats.append(
                        _FloatSource(
                            hf_key=fused_conv,
                            file=c_file,
                            kind="conv1d_split",
                            release_targets=(
                                (f"{rel_m}.attention.q_conv1d.weight", d_q),
                                (f"{rel_m}.attention.k_conv1d.weight", d_k),
                                (f"{rel_m}.attention.v_conv1d.weight", d_v),
                            ),
                        )
                    )
                else:
                    for part, rel_c in (("q", "q_conv1d"), ("k", "k_conv1d"), ("v", "v_conv1d")):
                        register_float(
                            (f"{hf}.mixer.{part}_conv1d.weight", f"{hf}.mixer.{part}_conv1d"),
                            f"{rel_m}.attention.{rel_c}.weight",
                            kind="conv1d_2d",
                        )
            else:
                # Sparse MQA + optional DSA Lightning Indexer
                register_linear(f"{hf}.mixer.q_proj", f"{rel_m}.attention.wq.weight", mqa_q, dim)
                register_linear(f"{hf}.mixer.k_proj", f"{rel_m}.attention.wk.weight", mqa_kv, dim)
                register_linear(f"{hf}.mixer.v_proj", f"{rel_m}.attention.wv.weight", mqa_kv, dim)
                register_linear(f"{hf}.mixer.o_proj", f"{rel_m}.attention.wo.weight", dim, mqa_q)

                has_idx = register_linear(
                    f"{hf}.mixer.indexer_wq_b",
                    f"{rel_m}.attention.indexer.wq_b.weight",
                    self.dsa_n_heads * self.dsa_head_dim,
                    dim,
                    optional=True,
                )
                self._dsa_has_indexer[b] = has_idx
                if has_idx:
                    register_linear(
                        f"{hf}.mixer.indexer_wk",
                        f"{rel_m}.attention.indexer.wk.weight",
                        self.dsa_head_dim,
                        dim,
                    )
                    register_linear(
                        f"{hf}.mixer.indexer_weights_proj",
                        f"{rel_m}.attention.indexer.weights_proj.weight",
                        self.dsa_n_heads,
                        dim,
                    )
                    register_float(
                        (f"{hf}.mixer.indexer_q_input_norm.weight",),
                        f"{rel_m}.attention.indexer.q_input_norm.weight",
                    )
                    register_float(
                        (f"{hf}.mixer.indexer_q_input_norm.bias",),
                        f"{rel_m}.attention.indexer.q_input_norm.bias",
                    )
                    register_float(
                        (f"{hf}.mixer.indexer_k_norm.weight",),
                        f"{rel_m}.attention.indexer.k_norm.weight",
                    )
                    register_float(
                        (f"{hf}.mixer.indexer_k_norm.bias",),
                        f"{rel_m}.attention.indexer.k_norm.bias",
                    )

            # Optional FFN / MoE branch
            if blk.ffn_type == "dense":
                assert fs is not None
                rel_f = f"layers.{fs}"
                register_float((f"{hf}.ffn_norm.weight",), f"{rel_f}.ffn_norm.weight")
                register_float(
                    (f"{hf}.ffn_connection.reader.read_logit",),
                    f"{rel_f}.ffn_connection.reader.read_logit",
                )
                register_float(
                    (f"{hf}.ffn_connection.writer.write_logit",),
                    f"{rel_f}.ffn_connection.writer.write_logit",
                )
                register_float(
                    (
                        f"{hf}.ffn_connection.writer.retention_logit",
                        f"{hf}.ffn_connection.writer.discount.retention_logit",
                    ),
                    f"{rel_f}.ffn_connection.writer.discount.retention_logit",
                )
                register_linear(f"{hf}.ffn.w1", f"{rel_f}.ffn.ffn.w1.weight", self.intermediate_size, dim)
                register_linear(f"{hf}.ffn.w2", f"{rel_f}.ffn.ffn.w2.weight", dim, self.intermediate_size)
            elif blk.ffn_type == "moe":
                # MoE tensors live at mixer sublayer `ms` in Mistral's release checkpoint.
                register_float((f"{hf}.ffn_norm.weight",), f"{rel_m}.ffn_norm.weight")
                register_float(
                    (f"{hf}.ffn_connection.reader.read_logit",),
                    f"{rel_m}.ffn_connection.reader.read_logit",
                )
                register_float(
                    (f"{hf}.ffn_connection.writer.write_logit",),
                    f"{rel_m}.ffn_connection.writer.write_logit",
                )
                register_float(
                    (
                        f"{hf}.ffn_connection.writer.retention_logit",
                        f"{hf}.ffn_connection.writer.discount.retention_logit",
                    ),
                    f"{rel_m}.ffn_connection.writer.discount.retention_logit",
                )
                register_float(
                    (f"{hf}.ffn.shortcut_moe_reader.read_logit",),
                    f"{rel_m}.shortcut_moe_reader.read_logit",
                )
                register_float(
                    (f"{hf}.ffn.shortcut_moe_pre_norm.weight",),
                    f"{rel_m}.shortcut_moe_pre_norm.weight",
                )
                register_float(
                    (f"{hf}.ffn.routed_expert_norm.weight",),
                    f"{rel_m}.routed_expert_norm.weight",
                )
                register_float(
                    (f"{hf}.ffn.router_biases",),
                    f"{rel_m}.router_biases",
                )

                register_linear(f"{hf}.ffn.gate", f"{rel_m}.gate.weight", self.num_experts, dim)
                register_linear(
                    f"{hf}.ffn.routed_expert_down_proj",
                    f"{rel_m}.routed_expert_down_proj.weight",
                    self.expert_latent_dim,
                    dim,
                )
                register_linear(
                    f"{hf}.ffn.routed_expert_up_proj",
                    f"{rel_m}.routed_expert_up_proj.weight",
                    dim,
                    self.expert_latent_dim,
                )
                if self.num_shared_experts > 0:
                    sh_inter = self.expert_hidden_dim * self.num_shared_experts
                    register_linear(
                        f"{hf}.ffn.shared_w1",
                        f"{rel_m}.shared_experts.w1.weight",
                        sh_inter,
                        dim,
                    )
                    register_linear(
                        f"{hf}.ffn.shared_w2",
                        f"{rel_m}.shared_experts.w2.weight",
                        dim,
                        sh_inter,
                    )

                w1_specs: list[EXL3LayerSpec] = []
                w2_specs: list[EXL3LayerSpec] = []
                for e in range(self.num_experts):
                    p1 = f"{hf}.ffn.experts.{e}.w1"
                    p2 = f"{hf}.ffn.experts.{e}.w2"
                    s1 = self.index.layers.get(p1)
                    s2 = self.index.layers.get(p2)
                    if s1 is None or s2 is None:
                        raise KeyError(
                            f"Missing EXL3 routed expert tensors for block {b} expert {e}: "
                            f"{p1 if s1 is None else p2}"
                        )
                    if self.expert_hidden_dim > s1.out_padded or self.expert_latent_dim > s1.in_padded:
                        raise ValueError(f"{p1}: padded ({s1.out_padded}, {s1.in_padded}) < ({self.expert_hidden_dim}, {self.expert_latent_dim})")
                    if self.expert_latent_dim > s2.out_padded or self.expert_hidden_dim > s2.in_padded:
                        raise ValueError(f"{p2}: padded ({s2.out_padded}, {s2.in_padded}) < ({self.expert_latent_dim}, {self.expert_hidden_dim})")
                    mark_exl3(s1)
                    mark_exl3(s2)
                    w1_specs.append(s1)
                    w2_specs.append(s2)
                self._moe_by_sublayer[ms] = (b, w1_specs, w2_specs)

        # Verify ZERO unmapped non-vision, non-MTP tensors remain
        unmapped: list[str] = []
        for name in sorted(self._tensor_meta):
            if name in consumed:
                continue
            if name.startswith(_SKIP_PREFIXES):
                self.skipped.append(name)
                continue
            unmapped.append(name)
        if unmapped:
            raise KeyError(
                f"Unmapped Mistral 5 EXL3 tensor(s) ({len(unmapped)}): {unmapped[:8]}"
            )

    # ---- M5CheckpointView protocol ------------------------------------------------

    def iter_float_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream all Mistral release float parameters (norms, wide-residual logits, GDP decay/conv, router biases)."""
        by_file: dict[str, list[_FloatSource]] = {}
        for src in self._floats:
            by_file.setdefault(src.file, []).append(src)

        for fname in sorted(by_file):
            fh = self._get_handle(fname)
            for src in by_file[fname]:
                tensor = fh.get_tensor(src.hf_key)
                if src.kind == "copy":
                    yield src.release_targets[0][0], tensor.contiguous()
                elif src.kind == "conv1d_2d":
                    if tensor.ndim == 3 and int(tensor.shape[1]) == 1:
                        tensor = tensor.squeeze(1)
                    yield src.release_targets[0][0], tensor.contiguous()
                elif src.kind == "conv1d_split":
                    if tensor.ndim == 3 and int(tensor.shape[1]) == 1:
                        tensor = tensor.squeeze(1)
                    if tensor.ndim != 2:
                        raise ValueError(f"{src.hf_key}: expected 2D/3D conv1d weight, got {tuple(tensor.shape)}")
                    row_off = 0
                    for rel_name, rows in src.release_targets:
                        yield rel_name, tensor[row_off : row_off + rows].contiguous()
                        row_off += rows
                    if row_off != int(tensor.shape[0]):
                        raise ValueError(
                            f"{src.hf_key}: split covered {row_off} of {tensor.shape[0]} conv channels"
                        )
                else:
                    raise ValueError(f"Unknown float source kind {src.kind!r}")

    def float_release_names(self) -> list[str]:
        """All Mistral release float parameter names (header-only, no tensor bytes read)."""
        return [name for src in self._floats for name, _ in src.release_targets]

    def linear_release_names(self) -> list[str]:
        """All non-expert Mistral release linear weight names."""
        return list(self._linears)

    def linear_rows(self, release_name: str) -> int:
        """Logical output row count of a release linear weight."""
        return self._linears[release_name].rows

    def linear_cols(self, release_name: str) -> int:
        """Logical input column count of a release linear weight."""
        return self._linears[release_name].cols

    def linear_part(
        self,
        release_name: str,
        r0: int | None = None,
        r1: int | None = None,
        c0: int | None = None,
        c1: int | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> M5EXL3LinearPart:
        """Load one release linear (or exact `[r0:r1, c0:c1]` shard) as `M5EXL3LinearPart`."""
        src = self._linears[release_name]
        row_start = 0 if r0 is None else int(r0)
        row_end = src.rows if r1 is None else int(r1)
        col_start = 0 if c0 is None else int(c0)
        col_end = src.cols if c1 is None else int(c1)
        if not (0 <= row_start < row_end <= src.rows):
            raise ValueError(f"{release_name}: row slice [{row_start}, {row_end}) out of bounds for rows={src.rows}")
        if not (0 <= col_start < col_end <= src.cols):
            raise ValueError(f"{release_name}: col slice [{col_start}, {col_end}) out of bounds for cols={src.cols}")

        dev = torch.device(device)
        if src.exl3_spec is not None:
            spec = src.exl3_spec
            handles = {
                spec.trellis_file: self._get_handle(spec.trellis_file),
                spec.su_file: self._get_handle(spec.su_file),
                spec.sv_file: self._get_handle(spec.sv_file),
            }
            if spec.bias_file:
                handles[spec.bias_file] = self._get_handle(spec.bias_file)
            packed = _load_exl3_part_from_handles(
                handles,
                spec,
                dev,
                in_start=col_start,
                in_size=col_end - col_start,
                out_start=row_start,
                out_size=row_end - row_start,
            )
            if col_start > 0 and packed.bias is not None:
                packed.bias = None
            perm_t = (
                torch.tensor(src.row_perm, dtype=torch.long, device=dev)
                if src.row_perm is not None
                else None
            )
            return M5EXL3LinearPart(packed=packed, row_perm=perm_t)

        assert src.dense_file is not None and src.dense_key is not None
        fh = self._get_handle(src.dense_file)
        w_slice = fh.get_slice(src.dense_key)[row_start:row_end, col_start:col_end].contiguous().to(dev)
        bias = None
        if src.bias_key and src.bias_file and col_start == 0:
            bfh = self._get_handle(src.bias_file)
            bias = bfh.get_slice(src.bias_key)[row_start:row_end].contiguous().to(dev)
        return M5EXL3LinearPart(weight=w_slice, bias=bias)

    def embedding_shape(self) -> tuple[int, int]:
        return (self.vocab_size, self.hidden_size)

    @property
    def embedding_type(self) -> str:
        return self._emb_type_str

    def embedding_bf16_words(
        self,
        row_start: int = 0,
        row_end: int | None = None,
        *,
        rows_per_chunk: int = 4096,
    ) -> torch.Tensor:
        """Decode `embed_tokens` rows `[row_start:row_end]` to BF16 bit patterns (`int16 [n_rows, hidden]`)."""
        r_start = int(row_start)
        r_end = self.vocab_size if row_end is None else int(row_end)
        if not (0 <= r_start <= r_end <= self.vocab_size):
            raise ValueError(f"embedding row slice [{r_start}, {r_end}) out of bounds for vocab={self.vocab_size}")
        n_rows = r_end - r_start
        if n_rows == 0:
            return torch.empty((0, self.hidden_size), dtype=torch.int16)

        if not self._emb_quantized:
            assert self._emb_weight_file is not None and self._emb_weight_key is not None
            fh = self._get_handle(self._emb_weight_file)
            sl = fh.get_slice(self._emb_weight_key)
            w = sl[r_start:r_end, : self.hidden_size].contiguous()
            if w.dtype != torch.bfloat16:
                w = w.to(torch.bfloat16)
            return w.view(torch.int16).contiguous()

        assert self._emb_trellis_file is not None and self._emb_trellis_key is not None
        assert self._emb_signs_file is not None and self._emb_signs_key is not None
        signs = self._get_handle(self._emb_signs_file).get_tensor(self._emb_signs_key).to(torch.float32)
        t_slice = self._get_handle(self._emb_trellis_file).get_slice(self._emb_trellis_key)

        out = torch.empty((n_rows, self.hidden_size), dtype=torch.int16)
        step = max(1, int(rows_per_chunk))
        for off in range(0, n_rows, step):
            end = min(n_rows, off + step)
            chunk = t_slice[r_start + off : r_start + end]
            dec_f32 = decode_exl3_embedding_rows(chunk, signs, self.hidden_size)
            out[off:end] = dec_f32.to(torch.bfloat16).view(torch.int16)
        return out

    def moe_sublayers(self) -> list[int]:
        """Sorted Mistral release sublayer indices that carry routed MoE experts."""
        return sorted(self._moe_by_sublayer)

    def build_experts(
        self,
        sublayer: int,
        clamp: float = _experts.CLAMP,
        device: str | torch.device = "cpu",
        round_dtype: torch.dtype | None = torch.bfloat16,
        expert_indices: Sequence[int] | slice | torch.Tensor | None = None,
        expert_offset: int = 0,
        global_num_experts: int | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> _experts.Relu2Experts:
        """Build `Relu2Experts` over `M5EXL3ExpertStage` (`w1`, `w2`) for release MoE `sublayer`."""
        sublayer = int(sublayer)
        if sublayer not in self._moe_by_sublayer:
            raise KeyError(f"Release sublayer {sublayer} has no EXL3 routed experts (valid: {self.moe_sublayers()})")
        _, w1_all, w2_all = self._moe_by_sublayer[sublayer]
        total_e = len(w1_all)
        if expert_indices is None:
            sel = list(range(total_e))
        else:
            sel = _experts._normalize_expert_indices(expert_indices, total_e)

        dev = torch.device(device)

        def _load_stage(specs: list[EXL3LayerSpec], rows: int, cols: int) -> M5EXL3ExpertStage:
            n_loc = len(sel)
            trellises: list[torch.Tensor | None] = [None] * n_loc
            suhs: list[torch.Tensor | None] = [None] * n_loc
            svhs: list[torch.Tensor | None] = [None] * n_loc
            kh2s = [0] * n_loc
            cbs = [0] * n_loc

            # Group by trellis file for sequential shard reads
            by_file: dict[str, list[tuple[int, EXL3LayerSpec]]] = {}
            for loc_i, glob_e in enumerate(sel):
                sp = specs[glob_e]
                kh2s[loc_i] = sp.k_half2
                cbs[loc_i] = sp.codebook
                by_file.setdefault(sp.trellis_file, []).append((loc_i, sp))

            for fname in sorted(by_file):
                fh_t = self._get_handle(fname)
                for loc_i, sp in by_file[fname]:
                    trellises[loc_i] = fh_t.get_tensor(f"{sp.prefix}.trellis")
                    fh_su = fh_t if sp.su_file == fname else self._get_handle(sp.su_file)
                    su_raw = fh_su.get_tensor(sp.su_key)
                    suhs[loc_i] = unpack_bitfield_signs(su_raw) if sp.su_is_packed else su_raw.to(torch.float16)
                    fh_sv = fh_t if sp.sv_file == fname else self._get_handle(sp.sv_file)
                    sv_raw = fh_sv.get_tensor(sp.sv_key)
                    svhs[loc_i] = unpack_bitfield_signs(sv_raw) if sp.sv_is_packed else sv_raw.to(torch.float16)

            return M5EXL3ExpertStage(
                trellises,  # type: ignore[arg-type]
                suhs,       # type: ignore[arg-type]
                svhs,       # type: ignore[arg-type]
                kh2s,
                cbs,
                rows=rows,
                cols=cols,
                device=dev,
            )

        up_stage = _load_stage(w1_all, rows=self.expert_hidden_dim, cols=self.expert_latent_dim)
        down_stage = _load_stage(w2_all, rows=self.expert_latent_dim, cols=self.expert_hidden_dim)
        emap = (
            expert_map.to(device=dev, dtype=torch.int32)
            if expert_map is not None
            else None
        )
        return _experts.Relu2Experts(
            up=up_stage,
            down=down_stage,
            clamp=float(clamp),
            round_dtype=round_dtype,
            expert_offset=int(expert_offset),
            global_num_experts=global_num_experts,
            expert_map=emap,
        )

    def params_dict(self) -> dict[str, Any]:
        """Generate a valid Mistral release `params.json` dict (text-only, without quantization/vision)
        compatible with Mistral's vLLM fork (`--config-format mistral`) and `make_serve_dir`."""
        tc = self.text_config

        # Build per-sublayer `dsa.sharing` string matching release params.json ("off" / "full" / "shared").
        sharing_entries: list[str] = ["off"] * len(self.pattern)
        for blk in self.blocks:
            if blk.mixer_type == "sparse_mqa":
                sharing_entries[blk.mixer_sublayer] = (
                    "full" if self._dsa_has_indexer.get(blk.block_idx, True) else "shared"
                )

        params: dict[str, Any] = {
            "dim": self.hidden_size,
            "n_layers": len(self.pattern),
            "head_dim": self.head_dim,
            "hidden_dim": self.intermediate_size,
            "n_heads": self.num_attention_heads,
            "n_kv_heads": self.num_key_value_heads,
            "rope_theta": float(tc.get("rope_theta", 10000.0)),
            "norm_eps": float(tc.get("rms_norm_eps", 1e-5)),
            "vocab_size": self.vocab_size,
            "tied_embeddings": bool(tc.get("tie_word_embeddings", self.config.get("tie_word_embeddings", False))),
            "max_position_embeddings": int(
                tc.get("max_position_embeddings") or self.config.get("max_position_embeddings") or 1048576
            ),
            "ragged_attention": None,
            "nope": "nope",
            "softmax_tanh_gating": None,
            "llama_4_scaling": None,
            "q_lora_rank": None,
            "qk_rope_head_dim": None,
            "qk_nope_head_dim": None,
            "kv_lora_rank": None,
            "v_head_dim": None,
            "ssmax_scaling": False,
            "lerope": False,
            "dsa": {
                "topk": self.dsa_topk,
                "n_heads": self.dsa_n_heads,
                "head_dim": self.dsa_head_dim,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": self.dsa_norm_eps,
                "sharing": ",".join(sharing_entries),
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "yarn": None,
            "kv_sharing": None,
            "moe": {
                "expert_parallel": 1,
                "expert_model_parallel": 1,
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": self.num_experts,
                "num_experts_per_tok": self.num_experts_per_tok,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": self.routed_scale,
                "expert_hidden_dim": self.expert_hidden_dim,
                "num_shared_experts": self.num_shared_experts,
                "expert_latent_dim": self.expert_latent_dim,
                "expert_latent_rms_norm": bool(tc.get("moe_expert_latent_rms_norm", True)),
                "shortcut_moe_pos1": bool(tc.get("moe_shortcut_pos1", True)),
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": str(tc.get("moe_router_bias_space", "score")),
            },
            "hybrid_layer_pattern": self.pattern,
            "layer_naming_convention": "megatron",
            "ffn_type": str(tc.get("ffn_type", "squared_relu")),
            "squared_relu_tanh_clamp_scale": float(tc.get("squared_relu_tanh_clamp_scale", 16.0)),
            "unemb_logits_in_fp32": bool(tc.get("unemb_logits_in_fp32", True)),
            "gdp": {
                "n_qk_heads": self.gdp_n_qk_heads,
                "n_v_heads": self.gdp_n_v_heads,
                "qk_head_dim": self.gdp_qk_head_dim,
                "v_head_dim": self.gdp_v_head_dim,
                "conv_kernel_size": self.gdp_conv_kernel_size,
                "output_gate": "mamba2",
                "decay": {
                    "activation": "softplus",
                    "lower_bound": tc.get("gdp_decay_lower_bound"),
                },
                "num_householder": self.gdp_num_householder,
            },
            "residual": {
                "residual_discount": None,
                "wide_residual": {
                    "num_residuals": self.wide_residual_num_streams,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {
                        "init": 0.999,
                        "max_forget": self.wide_residual_max_forget,
                    },
                },
            },
        }
        return params

    def type_counts(self) -> dict[str, int]:
        """Summary counts of stored quantization/dtype formats across served tensors."""
        counts: dict[str, int] = {}
        for src in self._linears.values():
            if src.exl3_spec is not None:
                cb = CODEBOOK_NAMES.get(src.exl3_spec.codebook, f"cb{src.exl3_spec.codebook}")
                lbl = f"EXL3_{src.exl3_spec.bpw:g}bpw_{cb}"
            else:
                lbl = src.dense_dtype or "DENSE"
            counts[lbl] = counts.get(lbl, 0) + 1
        for _, w1_specs, w2_specs in self._moe_by_sublayer.values():
            for sp in (*w1_specs, *w2_specs):
                cb = CODEBOOK_NAMES.get(sp.codebook, f"cb{sp.codebook}")
                lbl = f"EXL3_{sp.bpw:g}bpw_{cb}"
                counts[lbl] = counts.get(lbl, 0) + 1
        counts[self.embedding_type] = counts.get(self.embedding_type, 0) + 1
        return counts


def open_exl3_view(path: str | Path) -> M5EXL3View:
    """Open a local Mistral 5 / NemoChonk EXL3 directory as an `M5EXL3View`."""
    return M5EXL3View(path)


__all__ = [
    "ARCH",
    "FORMAT_NAME",
    "M5EXL3ExpertStage",
    "M5EXL3LinearPart",
    "M5EXL3View",
    "decode_exl3_embedding_rows",
    "is_mistral5_exl3_dir",
    "open_exl3_view",
]
