# SPDX-License-Identifier: Apache-2.0
"""Runtime quantization & L2-resident shortlist acceleration for Qwen4 MTP & target lm_head.

Supports:
1. Standalone BF16 MTP draft quantization (`KAILLM_ACT_QUANT_MTP=fp8|u4|u4_fp8|...`):
   Quantizes standalone BF16 `qwen4-mtp-draft-1207` dense linears, `lm_head`, and routed MoE
   experts (0.0000 KL lossless under exact target rejection sampling).
2. L2-resident draft shortlist `lm_head` (`KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST=8192|16384|32768`,
   `KAILLM_QWEN4_MTP_LMHEAD_QUANT=u4|u3|u2|u4_fp8|u3_fp8|fp8`):
   Slices Qwen4's frequency-ordered 248,320-token vocabulary to top-`S` tokens + tail special
   tokens (`248040..248319`) and packs to 2/3/4-bit Humming (`8-17 MB`, 100% L2-resident on
   RTX 5090 — 25x-60x less HBM traffic & 15x faster argmax on every draft step). Works on
   BF16 standalone drafts, GGUF embedded MTP drafts (Chimachima / GSQ-RCO), AND shared-head
   fallback from `target_model.lm_head`.
3. Embedded GGUF MTP MoE down-quantization (`KAILLM_QWEN4_MTP_MOE_QUANT=q4_0`):
   Exact GPU wire-format conversion of `Q8_0` MTP routed experts (`blk.40`, 856 MB -> 453 MB)
   to `Q4_0` (2x lower MTP MoE HBM reads + 403 MB VRAM saved).
4. Target BF16 `lm_head` quantization (`KAILLM_QWEN4_LMHEAD_QUANT=u4|u3|u4_fp8|u3_fp8|fp8`):
   Quantizes unquantized BF16 `Qwen4ExpForCausalLM.lm_head` (e.g. Dokidoki 20GB's 1,017 MB
   `lm_head` -> 191-254 MB W3/W4 Humming, freeing ~763-826 MB VRAM on RTX 3090).
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch

logger = logging.getLogger(__name__)

_GGML_TYPE_Q4_0 = 2
_GGML_TYPE_Q8_0 = 8
_Q8_0_BLOCK_BYTES = 34
_Q4_0_BLOCK_BYTES = 18


# Verified Qwen4-35B-A3B capitalized hesitation starter token IDs (vocab_size=248320):
#   13784="Wait", 13428=" Wait" (both <16384, inside 16k/32k shortlists)
#   77264="Hmm",  85152=" Hmm", 84485=" hmm"
# Lowercase "wait"/" wait" (11158/3655) are intentionally excluded to preserve code/prose.
QWEN4_DRAFT_WAIT_TOKEN_IDS: tuple[int, ...] = (13784, 13428, 77264, 85152, 84485)
_DRAFT_WAIT_WORDS: tuple[str, ...] = ("Wait", " Wait", "Hmm", " Hmm", " hmm")


def resolve_draft_wait_penalty_ids(
    vocab_size: int,
    *,
    penalty_override: float | None = None,
    tokenizer=None,
    is_dflash: bool = False,
) -> tuple[float, tuple[int, ...]]:
    """Resolve speculator-only hesitation damping `(penalty, token_ids)` from env or tokenizer."""
    if penalty_override is not None:
        pen = float(penalty_override)
    else:
        raw = ""
        if is_dflash:
            raw = (
                os.environ.get("KAILLM_DFLASH_WAIT_PENALTY", "").strip()
                or os.environ.get("KAILLM_QWEN4_DFLASH_WAIT_PENALTY", "").strip()
            )
        if not raw:
            raw = os.environ.get("KAILLM_QWEN4_MTP_WAIT_PENALTY", "0").strip()
        try:
            pen = float(raw) if raw else 0.0
        except ValueError:
            pen = 0.0
    if pen <= 0.0 or int(vocab_size) <= 0:
        return 0.0, ()
    v = int(vocab_size)
    raw_ids = os.environ.get("KAILLM_QWEN4_MTP_WAIT_IDS", "").strip()
    if raw_ids:
        out: list[int] = []
        for item in raw_ids.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                tid = int(item)
            except ValueError:
                continue
            if 0 <= tid < v and tid not in out:
                out.append(tid)
        return pen, tuple(out)
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        out = []
        for word in _DRAFT_WAIT_WORDS:
            try:
                enc = tokenizer.encode(word, add_special_tokens=False)
            except TypeError:
                enc = tokenizer.encode(word)
            except Exception:
                enc = []
            if isinstance(enc, (list, tuple)) and len(enc) == 1:
                tid = int(enc[0])
                if 0 <= tid < v and tid not in out:
                    out.append(tid)
        if out:
            return pen, tuple(out)
    if v == 248320:
        return pen, QWEN4_DRAFT_WAIT_TOKEN_IDS
    return pen, ()


def apply_draft_wait_penalty_to_bias(
    bias: torch.Tensor | None,
    *,
    vocab_size: int,
    penalty: float,
    token_ids: tuple[int, ...],
    shortlist_ids: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Apply speculator-only hesitation damping into a fresh draft bias tensor (NEVER mutates input)."""
    if penalty <= 0.0 or not token_ids:
        return bias
    out_rows = int(shortlist_ids.numel()) if shortlist_ids is not None else int(vocab_size)
    if out_rows <= 0:
        return bias
    if bias is not None and torch.is_tensor(bias) and int(bias.numel()) == out_rows:
        out = bias.to(device=device, dtype=dtype).clone()
    else:
        out = torch.zeros((out_rows,), dtype=dtype, device=device)
    applied = 0
    if shortlist_ids is not None:
        sl_cpu = shortlist_ids.detach().cpu().tolist()
        pos_map = {int(gid): idx for idx, gid in enumerate(sl_cpu)}
        for gid in token_ids:
            local_i = pos_map.get(int(gid))
            if local_i is not None:
                out[local_i] = out[local_i] - float(penalty)
                applied += 1
    else:
        for gid in token_ids:
            if 0 <= int(gid) < out_rows:
                out[int(gid)] = out[int(gid)] - float(penalty)
                applied += 1
    if applied == 0 and bias is None:
        return None
    return out.contiguous()


def maybe_attach_draft_wait_bias(
    draft_module: torch.nn.Module,
    *,
    target_lm_head: torch.nn.Module | None = None,
    attr_name: str = "_kaillm_draft_bias",
    tokenizer=None,
    is_dflash: bool = False,
) -> bool:
    """Attach a speculator-only hesitation bias buffer onto `draft_module` (NEVER mutates `target_lm_head`)."""
    lm_head = getattr(draft_module, "lm_head", None) or target_lm_head
    if lm_head is None:
        return False
    vocab_size = int(
        getattr(draft_module, "_kaillm_mtp_shortlist_vocab", 0)
        or getattr(lm_head, "org_vocab_size", 0)
        or getattr(lm_head, "vocab_size", 0)
        or getattr(getattr(draft_module, "config", None), "vocab_size", 0)
        or 0
    )
    if vocab_size <= 0:
        w = getattr(lm_head, "weight", None)
        if torch.is_tensor(w) and w.ndim == 2:
            vocab_size = int(w.shape[0])
    wait_pen, wait_ids = resolve_draft_wait_penalty_ids(
        vocab_size, tokenizer=tokenizer, is_dflash=is_dflash
    )
    if wait_pen <= 0.0 or not wait_ids:
        return False
    # Resolve device/dtype cleanly without touching target parameters.
    dev = _find_cuda_device(draft_module) or _find_cuda_device(lm_head)
    if dev is None:
        p = next(draft_module.parameters(), None)
        if p is None:
            p = next(lm_head.parameters(), None)
        dev = p.device if p is not None else torch.device("cpu")
    dtype = torch.bfloat16
    w_ref = getattr(lm_head, "weight", None)
    if torch.is_tensor(w_ref) and w_ref.dtype in (torch.float16, torch.bfloat16, torch.float32):
        dtype = w_ref.dtype
    src_bias = getattr(lm_head, "_kaillm_output_bias", None)
    if src_bias is None and target_lm_head is not None:
        src_bias = getattr(target_lm_head, "_kaillm_output_bias", None)
    base_bias = (
        src_bias.to(device=dev, dtype=dtype)
        if (src_bias is not None and torch.is_tensor(src_bias) and int(src_bias.numel()) == vocab_size)
        else None
    )
    draft_bias = apply_draft_wait_penalty_to_bias(
        base_bias,
        vocab_size=vocab_size,
        penalty=wait_pen,
        token_ids=wait_ids,
        shortlist_ids=None,
        device=dev,
        dtype=dtype,
    )
    if draft_bias is None:
        return False
    draft_module.register_buffer(attr_name, draft_bias, persistent=False)
    logger.info(
        "Applied speculator-only KAILLM_QWEN4_MTP_WAIT_PENALTY=%.2f on %s (%d tokens; target untouched).",
        wait_pen,
        attr_name,
        len(wait_ids),
    )
    return True


def build_shortlist_token_ids(
    vocab_size: int,
    shortlist_size: int,
    *,
    n_tail_special: int = 280,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build sorted unique token IDs `[S]` preserving head BPE tokens + tail special tokens.

    Qwen4's 248,320-token BPE vocabulary orders frequent merges from `0` upward and places all
    special/control tokens (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`,
    tool tags) in the trailing ~280 IDs (`248040..248319`). Aligns `S` to a multiple of 256 for
    zero-waste Humming N-tiling.
    """
    v = int(vocab_size)
    if v <= 0:
        raise ValueError(f"vocab_size must be positive, got {v}")
    req = int(shortlist_size)
    if req <= 0 or req >= v:
        return torch.arange(v, dtype=torch.int64, device=device)
    s_aligned = min(v, max(256, (req // 256) * 256))
    if s_aligned >= v:
        return torch.arange(v, dtype=torch.int64, device=device)
    n_tail = min(int(n_tail_special), s_aligned // 4, v - 1)
    n_head = s_aligned - n_tail
    if n_tail <= 0:
        return torch.arange(n_head, dtype=torch.int64, device=device)
    head = torch.arange(n_head, dtype=torch.int64, device=device)
    tail = torch.arange(v - n_tail, v, dtype=torch.int64, device=device)
    return torch.cat((head, tail), dim=0)


def _quantize_bf16_to_packed(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
):
    """Quantize a 2D `[N, K]` float/bf16 CUDA/CPU weight to `PackedGGUF` (`bits in {2, 3, 4}`).

    - `bits == 4`: symmetric `uint4` centered at 8 (`[-7, +7]`, `zero_points=None`).
    - `bits == 3`: symmetric `uint3` centered at 4 (`[-3, +3]`, `zero_points=None`).
    - `bits == 2`: affine 4-level `uint2` (`[0, 3]` with `zero_points=-wmin/scale`).
    """
    from ..quantization.gguf_repack import PackedGGUF, pack_bits

    bits = int(bits)
    if bits not in (2, 3, 4):
        raise ValueError(f"Unsupported bits={bits}; expected one of (2, 3, 4)")
    w = weight.detach().to(dtype=torch.float32)
    n, k = int(w.shape[0]), int(w.shape[1])
    if k % group_size != 0 or k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size} and 32")
    ng = k // group_size
    wg = w.view(n, ng, group_size)

    if bits == 2:
        wmin = wg.amin(dim=-1)
        wmax = wg.amax(dim=-1)
        span = wmax - wmin
        is_const = span < 1.0e-8
        scales = torch.where(is_const, torch.ones_like(span), span / 3.0)
        q = torch.round((wg - wmin.unsqueeze(-1)) / scales.unsqueeze(-1)).clamp(0, 3).to(torch.int32)
        q = torch.where(is_const.unsqueeze(-1), torch.zeros_like(q), q)
        zp = torch.where(is_const, -wmin, -wmin / scales)
        q16 = q.view(n, k // 16, 16)
        packed_i32 = torch.zeros((n, k // 16), dtype=torch.int32, device=q.device)
        for i in range(16):
            packed_i32 = packed_i32 | (q16[..., i] << (2 * i))
        return PackedGGUF(
            weight=packed_i32.cpu().numpy().astype(np.int32, copy=False),
            scales=scales.cpu().numpy().astype(np.float32, copy=False),
            zero_points=zp.cpu().numpy().astype(np.float32, copy=False),
            bits=2,
            group_size=group_size,
            shape=(n, k),
        )

    mid = 1 << (bits - 1)
    qmax = float(mid - 1)
    amax = wg.abs().amax(dim=-1)
    scales = (amax / qmax).clamp_min(1.0e-8)
    q = torch.round(wg / scales.unsqueeze(-1)).clamp(-qmax, qmax).to(torch.int32) + mid
    q_flat = q.view(n, k)

    if bits == 4:
        q8 = q_flat.view(n, k // 8, 8)
        packed_i32 = (
            q8[..., 0]
            | (q8[..., 1] << 4)
            | (q8[..., 2] << 8)
            | (q8[..., 3] << 12)
            | (q8[..., 4] << 16)
            | (q8[..., 5] << 20)
            | (q8[..., 6] << 24)
            | (q8[..., 7] << 28)
        ).to(torch.int32)
        weight_np = packed_i32.cpu().numpy().astype(np.int32, copy=False)
    else:
        weight_np = pack_bits(q_flat.to(torch.uint8).cpu().numpy(), bits)

    return PackedGGUF(
        weight=weight_np,
        scales=scales.cpu().numpy().astype(np.float32, copy=False),
        zero_points=None,
        bits=bits,
        group_size=group_size,
        shape=(n, k),
    )


def _quantize_bf16_to_packed_u4(weight: torch.Tensor, group_size: int = 128):
    """Quantize a 2D [N, K] float/bf16 CUDA/CPU weight to symmetric uint4 PackedGGUF."""
    return _quantize_bf16_to_packed(weight, bits=4, group_size=group_size)


def convert_gguf_q8_0_to_q4_0(
    w_q8: torch.Tensor, *, chunk_experts: int = 32
) -> torch.Tensor:
    """Convert raw GGML `Q8_0` (`[E, N, nb*34]`, uint8) to exact GGML `Q4_0` (`[E, N, nb*18]`, uint8).

    GGML wire formats (32 values/block):
      - `Q8_0` (34 B): `[f16 d8 (2 B), int8 qs[32]]`, value = `d8 * qs[i]`.
      - `Q4_0` (18 B): `[f16 d4 (2 B), uint8 nibs[16]]` where `nibs[j] = q[j] | (q[j+16] << 4)`,
        `q[i] in [0, 15]`, value = `(q[i] - 8) * d4`.

    Works identically on CUDA and CPU with bounded transient memory (`chunk_experts` at a time).
    """
    if w_q8.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 Q8_0 tensor, got {w_q8.dtype}")
    orig_ndim = w_q8.ndim
    if orig_ndim == 2:
        w3 = w_q8.unsqueeze(0)
    elif orig_ndim == 3:
        w3 = w_q8
    else:
        raise ValueError(f"Expected 2D or 3D Q8_0 tensor, got shape {tuple(w_q8.shape)}")
    e_total, n_rows, row_bytes = int(w3.shape[0]), int(w3.shape[1]), int(w3.shape[2])
    if row_bytes % _Q8_0_BLOCK_BYTES != 0:
        raise ValueError(f"Q8_0 row_bytes={row_bytes} is not divisible by {_Q8_0_BLOCK_BYTES}")
    n_blocks = row_bytes // _Q8_0_BLOCK_BYTES
    out = torch.empty((e_total, n_rows, n_blocks * _Q4_0_BLOCK_BYTES), dtype=torch.uint8, device=w3.device)

    step = max(1, int(chunk_experts))
    for e0 in range(0, e_total, step):
        e1 = min(e_total, e0 + step)
        blk = w3[e0:e1].contiguous().view(e1 - e0, n_rows, n_blocks, _Q8_0_BLOCK_BYTES)
        d8 = blk[..., :2].contiguous().view(torch.float16).to(torch.float32)  # [ec, N, nb, 1]
        qs = blk[..., 2:].view(torch.int8).to(torch.float32)  # [ec, N, nb, 32]
        x = d8 * qs
        amax = x.abs().amax(dim=-1, keepdim=True)
        d4_f16 = (amax / 7.0).to(torch.float16)
        d4_eff = d4_f16.to(torch.float32)
        inv_d4 = torch.where(d4_eff > 0.0, 1.0 / d4_eff, torch.zeros_like(d4_eff))
        q = torch.round(x * inv_d4).clamp(-8.0, 7.0).to(torch.int32) + 8
        q_lo = q[..., :16].to(torch.uint8)
        q_hi = q[..., 16:].to(torch.uint8)
        nibs = q_lo | (q_hi << 4)
        d4_bytes = d4_f16.contiguous().view(torch.uint8)  # [ec, N, nb, 2]
        out_blk = torch.cat((d4_bytes, nibs), dim=-1)  # [ec, N, nb, 18]
        out[e0:e1] = out_blk.view(e1 - e0, n_rows, n_blocks * _Q4_0_BLOCK_BYTES)

    return out.squeeze(0) if orig_ndim == 2 else out


def _quantize_bf16_to_fp8_col(weight: torch.Tensor):
    """Quantize a 2D [N, K] tensor to col-major FP8 E4M3 [K, N_pad16] + scale [1, N_pad16]."""
    w = weight.detach().to(dtype=torch.float32)
    n, k = w.shape
    n_pad16 = (n + 15) // 16 * 16
    if n_pad16 != n:
        w = torch.nn.functional.pad(w, (0, 0, 0, n_pad16 - n))
    w_sc = (w.abs().amax(dim=1, keepdim=True) * (1.0 / 448.0)).clamp_min(1.0e-8)
    w_col = (w / w_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t()
    return w_col, w_sc.t().contiguous()


class _QuantizedMTPLinearMethod:
    """Drop-in vLLM `quant_method` replacement for quantized MTP / target `lm_head` layers."""

    def __init__(
        self,
        *,
        out_features: int,
        dtype: torch.dtype,
        fp8_weight_col: torch.Tensor | None = None,
        fp8_weight_scale: torch.Tensor | None = None,
        fp8_min_m: int = 0,
        humming_layer: torch.nn.Module | None = None,
        orig_method=None,
    ) -> None:
        self.out_features = int(out_features)
        self.dtype = dtype
        self.fp8_weight_col = fp8_weight_col
        self.fp8_weight_scale = fp8_weight_scale
        self.fp8_min_m = int(fp8_min_m)
        self.humming_layer = humming_layer
        self.orig_method = orig_method

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], self.out_features), dtype=x.dtype)
        x2d = x.reshape(-1, x.shape[-1])
        if (
            self.fp8_weight_col is not None
            and self.fp8_min_m > 0
            and x2d.shape[0] >= self.fp8_min_m
        ):
            from ..quantization.humming import quantize_fp8_rowwise

            xq, xs = quantize_fp8_rowwise(x2d)
            out = torch._scaled_mm(
                xq,
                self.fp8_weight_col,
                scale_a=xs,
                scale_b=self.fp8_weight_scale,
                out_dtype=x.dtype,
            )
            out = out[..., : self.out_features].reshape(*x.shape[:-1], self.out_features)
            if bias is not None:
                out = out + bias
            return out
        if self.humming_layer is not None:
            return self.humming_layer(x, bias)
        if self.orig_method is not None:
            return self.orig_method.apply(layer, x, bias)
        raise RuntimeError("No active backend in _QuantizedMTPLinearMethod")


class _ShortlistLMHeadModule(torch.nn.Module):
    """Standalone lightweight draft `lm_head` container (avoids mutating shared target `lm_head`)."""

    def __init__(self, quant_method: _QuantizedMTPLinearMethod, *, out_features: int) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.quant_method = quant_method
        self.num_embeddings_per_partition = int(out_features)
        self.org_vocab_size = int(out_features)
        self.vocab_size = int(out_features)
        self.tp_size = 1
        self.shard_indices = SimpleNamespace(org_vocab_start_index=0, num_org_vocab_padding=0)


class _QuantizedMTPMoEMethod(torch.nn.Module):
    """Lossless FP8/INT8 W8A8 drop-in `quant_method` for unquantized BF16 MTP RoutedExperts.

    Quantizes `mtp.layers.*.mlp.experts` (`w13_weight` [E, 2I, H] + `w2_weight` [E, H, I],
    1,610.6 MB BF16) to per-channel FP8 E4M3 (sm_89+) or INT8 (sm_80/86), slashing MTP draft
    MoE HBM reads by 2x and enabling 8-bit Tensor Core MoE execution across all batches with
    0.0000 KL fidelity loss (exact target rejection sampling).
    """

    def __init__(self, *, orig_method, quant_config) -> None:
        super().__init__()
        object.__setattr__(self, "_orig_method", orig_method)
        self.moe = getattr(orig_method, "moe", None)
        self.moe_kernel = None
        self.moe_quant_config = quant_config
        self.is_monolithic = False
        self.supports_eplb = False
        self.uses_weight_scale_2_pattern = False
        self.skip_forward_padding = getattr(orig_method, "skip_forward_padding", False)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            orig = object.__getattribute__(self, "_orig_method")
            return getattr(orig, name)

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        return self.moe_quant_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        return fused_experts(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            quant_config=self.moe_quant_config,
        )


def _quantize_mtp_moe_3d(w: torch.Tensor, *, use_fp8: bool):
    """Per-expert per-output-channel 8-bit quantization of a 3D [E, N, K] BF16 MoE tensor."""
    wf = w.detach().to(dtype=torch.float32)
    max_val = 448.0 if use_fp8 else 127.0
    qdtype = torch.float8_e4m3fn if use_fp8 else torch.int8
    scale = (wf.abs().amax(dim=-1, keepdim=True) / max_val).clamp_min(1.0e-8)
    wq = (wf / scale).clamp(-max_val, max_val)
    if not use_fp8:
        wq = wq.round()
    return wq.to(qdtype).contiguous(), scale.to(torch.float32).contiguous()


def _maybe_quantize_mtp_routed_experts(
    mtp_module: torch.nn.Module, *, use_fp8: bool
) -> tuple[int, int]:
    """Quantize unquantized BF16 `mtp.layers.*.mlp.experts` (RoutedExperts) in place."""
    if os.environ.get("KAILLM_ACT_QUANT_MTP_MOE", "1").strip().lower() in ("0", "off", "false", "no"):
        return 0, 0
    pred = getattr(mtp_module, "model", None)
    if pred is None:
        return 0, 0
    try:
        from vllm.model_executor.layers.fused_moe.config import (
            fp8_w8a8_moe_quant_config,
            int8_w8a8_moe_quant_config,
        )
    except Exception:
        return 0, 0

    converted = 0
    freed_bytes = 0
    for layer in getattr(pred, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        exp_runner = getattr(mlp, "experts", None) if mlp is not None else None
        routed = getattr(exp_runner, "routed_experts", exp_runner) if exp_runner is not None else None
        if routed is None:
            continue
        qm = getattr(routed, "quant_method", None)
        if qm is None or isinstance(qm, _QuantizedMTPMoEMethod):
            continue
        if "Unquantized" not in type(qm).__name__:
            continue
        w13 = getattr(routed, "w13_weight", None)
        w2 = getattr(routed, "w2_weight", None)
        if (
            not torch.is_tensor(w13)
            or not torch.is_tensor(w2)
            or w13.ndim != 3
            or w2.ndim != 3
            or w13.dtype not in (torch.bfloat16, torch.float16)
            or not w13.is_cuda
        ):
            continue
        orig_bytes = w13.numel() * w13.element_size() + w2.numel() * w2.element_size()
        w13_q, w13_sc = _quantize_mtp_moe_3d(w13, use_fp8=use_fp8)
        w2_q, w2_sc = _quantize_mtp_moe_3d(w2, use_fp8=use_fp8)
        if use_fp8:
            qcfg = fp8_w8a8_moe_quant_config(
                w1_scale=w13_sc,
                w2_scale=w2_sc,
                per_act_token_quant=True,
                per_out_ch_quant=True,
            )
        else:
            qcfg = int8_w8a8_moe_quant_config(
                w1_scale=w13_sc,
                w2_scale=w2_sc,
                a1_scale=None,
                a2_scale=None,
                per_act_token_quant=True,
            )
        new_qm = _QuantizedMTPMoEMethod(orig_method=qm, quant_config=qcfg)
        routed.quant_method = new_qm
        routed.w13_weight = torch.nn.Parameter(w13_q, requires_grad=False)
        routed.w2_weight = torch.nn.Parameter(w2_q, requires_grad=False)
        routed.register_buffer("_kaillm_mtp_w13_scale", w13_sc, persistent=False)
        routed.register_buffer("_kaillm_mtp_w2_scale", w2_sc, persistent=False)
        freed_bytes += orig_bytes - (w13_q.numel() + w2_q.numel())
        converted += 1
    return converted, freed_bytes


def _maybe_downquant_gguf_mtp_moe(mtp_module: torch.nn.Module) -> tuple[int, int]:
    """Convert embedded GGUF `Q8_0` MTP routed experts to `Q4_0` (`KAILLM_QWEN4_MTP_MOE_QUANT=q4_0`)."""
    mode = os.environ.get("KAILLM_QWEN4_MTP_MOE_QUANT", "").strip().lower()
    if mode != "q4_0":
        return 0, 0
    pred = getattr(mtp_module, "model", None)
    if pred is None:
        return 0, 0

    converted = 0
    freed_bytes = 0
    for layer in getattr(pred, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        exp_runner = getattr(mlp, "experts", None) if mlp is not None else None
        routed = getattr(exp_runner, "routed_experts", exp_runner) if exp_runner is not None else None
        if routed is None:
            continue
        layer_changed = False
        for w_attr, t_attr in (
            ("w13_qweight", "w13_qweight_type"),
            ("w2_qweight", "w2_qweight_type"),
        ):
            w_param = getattr(routed, w_attr, None)
            t_param = getattr(routed, t_attr, None)
            if w_param is None or t_param is None:
                continue
            if isinstance(w_param, torch.nn.parameter.UninitializedParameter):
                continue
            if not torch.is_tensor(w_param) or w_param.ndim != 3 or w_param.dtype != torch.uint8:
                continue
            if int(getattr(t_param, "weight_type", 0)) != _GGML_TYPE_Q8_0:
                continue
            if int(w_param.shape[2]) % _Q8_0_BLOCK_BYTES != 0:
                continue
            orig_bytes = int(w_param.numel())
            w_q4 = convert_gguf_q8_0_to_q4_0(w_param.data)
            w_param.data = w_q4
            t_param.weight_type = _GGML_TYPE_Q4_0
            swt = getattr(t_param, "shard_weight_type", None)
            if isinstance(swt, dict):
                for k in list(swt.keys()):
                    swt[k] = _GGML_TYPE_Q4_0
            if (
                not isinstance(t_param, torch.nn.parameter.UninitializedParameter)
                and torch.is_tensor(t_param)
                and t_param.numel() > 0
            ):
                t_param.data.fill_(_GGML_TYPE_Q4_0)
            freed_bytes += orig_bytes - int(w_q4.numel())
            layer_changed = True
        if layer_changed:
            converted += 1

    if converted > 0:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        msg = (
            f"kaiLLM qwen4 MTP MoE down-quant: converted {converted} layer(s) Q8_0 -> Q4_0 "
            f"(freed {freed_bytes / 1e6:.1f} MB VRAM, 2x smaller MTP MoE reads)."
        )
        print(msg, flush=True)
        logger.info("%s", msg)
    return converted, freed_bytes


_MTP_Q4_MOE_LIBS: dict[str, object] = {}
_MTP_Q4_MOE_BUILD_CONTRACT = "mtp-q4-0-moe-fused-v1"


def _load_mtp_q4_0_moe_lib(device: torch.device):
    """Compile (cached) and load the speculator-only fused 2-kernel Q4_0 MTP MoE CUDA library."""
    import ctypes
    import json
    from pathlib import Path

    from ..native.cuda_architecture import bind_library_architecture, device_architecture
    from ..native.platform_compat import load_shared_library
    from ..quantization.yaqa_cuda import build_cuda_library

    arch = device_architecture(torch.cuda.get_device_capability(device))
    if arch is None:
        return None
    src = Path(__file__).parents[1] / "native" / "kernels" / "mtp_q4_0_moe.cu"
    if not src.is_file():
        return None
    identity = build_cuda_library(src, _MTP_Q4_MOE_BUILD_CONTRACT, "mtp_q4_0_moe", architecture=arch)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, arch)
    lib = _MTP_Q4_MOE_LIBS.get(key)
    if lib is None:
        lib = load_shared_library(identity["library"])
        p, i = ctypes.c_void_p, ctypes.c_int
        for name in ("mtp_q4_0_w13_swiglu_bf16", "mtp_q4_0_w13_swiglu_f16"):
            fn = getattr(lib, name)
            fn.argtypes = [p, p, p, p, i, i, i, i, p]
            fn.restype = i
        for name in ("mtp_q4_0_w2_reduce_bf16", "mtp_q4_0_w2_reduce_f16"):
            fn = getattr(lib, name)
            fn.argtypes = [p, p, p, p, p, i, i, i, i, p]
            fn.restype = i
        _MTP_Q4_MOE_LIBS[key] = lib
    return lib


def run_mtp_q4_0_moe_fused(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor | None:
    """Run speculator-only fused 2-kernel Q4_0 MoE decode (`w13_swiglu` + `w2_reduce`).

    Collapses 8 separate kernels (`w13` + `fp32->bf16` + `silu_and_mul` + `w2` + `fp32->bf16` +
    `weights->bf16` + `mul_` + `moe_sum`) into 2 zero-atomic, zero-cast CUDA kernels.
    Returns `[T, H]` in `x.dtype`, or `None` if unsupported (caller falls back cleanly).
    """
    if (
        not x.is_cuda
        or not w13.is_cuda
        or not w2.is_cuda
        or x.ndim != 2
        or w13.ndim != 3
        or w2.ndim != 3
        or x.dtype not in (torch.bfloat16, torch.float16)
        or w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
    ):
        return None
    T, K = int(x.shape[0]), int(x.shape[1])
    if T == 0:
        return torch.empty_like(x)
    top_k = int(topk_ids.shape[1])
    two_I = int(w13.shape[1])
    H = int(w2.shape[1])
    if two_I % 2 != 0:
        return None
    I = two_I // 2
    if (
        K <= 0
        or I <= 0
        or H <= 0
        or (K % 32) != 0
        or (I % 32) != 0
        or int(w13.shape[2]) != (K // 32) * _Q4_0_BLOCK_BYTES
        or int(w2.shape[2]) != (I // 32) * _Q4_0_BLOCK_BYTES
    ):
        return None
    dev = x.device
    if torch.cuda.get_device_capability(dev) < (8, 0):
        return None
    lib = _load_mtp_q4_0_moe_lib(dev)
    if lib is None:
        return None

    xc = x if x.is_contiguous() else x.contiguous()
    ids32 = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
    wf32 = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()
    R = T * top_k
    inter = torch.empty((R, I), dtype=torch.float32, device=dev)
    out = torch.empty((T, H), dtype=xc.dtype, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    sfx = "bf16" if xc.dtype == torch.bfloat16 else "f16"

    rc1 = getattr(lib, f"mtp_q4_0_w13_swiglu_{sfx}")(
        xc.data_ptr(), w13.data_ptr(), ids32.data_ptr(), inter.data_ptr(),
        R, top_k, I, K, stream,
    )
    if rc1 != 0:
        raise RuntimeError(f"mtp_q4_0_w13_swiglu_{sfx} failed: cuda error {rc1}")
    rc2 = getattr(lib, f"mtp_q4_0_w2_reduce_{sfx}")(
        inter.data_ptr(), w2.data_ptr(), ids32.data_ptr(), wf32.data_ptr(), out.data_ptr(),
        T, top_k, H, I, stream,
    )
    if rc2 != 0:
        raise RuntimeError(f"mtp_q4_0_w2_reduce_{sfx} failed: cuda error {rc2}")
    return out


class _FusedMTPQ4MoEMethod(torch.nn.Module):
    """Speculator-only `quant_method` wrapper routing `Q4_0` MTP decode MoE to 2 fused CUDA kernels."""

    def __init__(self, orig_method, *, max_tokens: int = 64) -> None:
        super().__init__()
        object.__setattr__(self, "_orig_method", orig_method)
        self._max_tokens = int(max_tokens)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            orig = object.__getattribute__(self, "_orig_method")
            return getattr(orig, name)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ):
        orig = object.__getattribute__(self, "_orig_method")
        if (
            x.ndim == 2
            and 1 <= int(x.shape[0]) <= self._max_tokens
            and x.is_cuda
            and not getattr(layer, "apply_router_weight_on_input", False)
            and str(getattr(getattr(layer, "activation", ""), "value", getattr(layer, "activation", ""))).lower() == "silu"
            and int(getattr(getattr(layer, "w13_qweight_type", None), "weight_type", 0)) == _GGML_TYPE_Q4_0
            and int(getattr(getattr(layer, "w2_qweight_type", None), "weight_type", 0)) == _GGML_TYPE_Q4_0
        ):
            out = run_mtp_q4_0_moe_fused(
                x, layer.w13_qweight, layer.w2_qweight, topk_weights, topk_ids
            )
            if out is not None:
                return out
        return orig.apply(
            layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
        )


def maybe_attach_mtp_fused_q4_moe(mtp_module: torch.nn.Module) -> int:
    """Attach speculator-only fused 2-kernel Q4_0 MoE decode wrapper on `mtp.layers.*.mlp.experts`."""
    if os.environ.get("KAILLM_QWEN4_MTP_FUSED_Q4_MOE", "1").strip().lower() in (
        "0", "off", "false", "no",
    ):
        return 0
    pred = getattr(mtp_module, "model", None)
    if pred is None:
        return 0
    max_t = int(os.environ.get("KAILLM_QWEN4_MTP_FUSED_Q4_MOE_MAX_T", "64") or "64")
    attached = 0
    warmed_dev = None
    for layer in getattr(pred, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        exp_runner = getattr(mlp, "experts", None) if mlp is not None else None
        routed = getattr(exp_runner, "routed_experts", exp_runner) if exp_runner is not None else None
        if routed is None:
            continue
        qm = getattr(routed, "quant_method", None)
        if qm is None or isinstance(qm, _FusedMTPQ4MoEMethod):
            continue
        w13 = getattr(routed, "w13_qweight", None)
        w2 = getattr(routed, "w2_qweight", None)
        t13 = getattr(routed, "w13_qweight_type", None)
        t2 = getattr(routed, "w2_qweight_type", None)
        if (
            not torch.is_tensor(w13)
            or not torch.is_tensor(w2)
            or not w13.is_cuda
            or not w2.is_cuda
            or int(getattr(t13, "weight_type", 0)) != _GGML_TYPE_Q4_0
            or int(getattr(t2, "weight_type", 0)) != _GGML_TYPE_Q4_0
        ):
            continue
        if torch.cuda.get_device_capability(w13.device) < (8, 0):
            continue
        try:
            if warmed_dev != w13.device:
                if _load_mtp_q4_0_moe_lib(w13.device) is None:
                    continue
                warmed_dev = w13.device
        except Exception as exc:
            logger.warning("kaiLLM qwen4 MTP fused Q4_0 MoE skipped: %s", exc)
            continue
        routed.quant_method = _FusedMTPQ4MoEMethod(qm, max_tokens=max_t)
        attached += 1
    if attached > 0:
        msg = (
            f"kaiLLM qwen4 MTP fused Q4_0 MoE: attached 2-kernel decode path on {attached} "
            f"layer(s) (T<={max_t}; collapses 8 kernels -> 2 kernels)."
        )
        print(msg, flush=True)
        logger.info("%s", msg)
    return attached


def _build_quantized_linear_method(
    *,
    weight_bf16: torch.Tensor | None = None,
    gguf_weight: torch.Tensor | None = None,
    gguf_type: int = 0,
    quant_mode: str = "u4",
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device,
    prefix: str = "lm_head",
    is_lmhead: bool = True,
    orig_method=None,
) -> tuple[_QuantizedMTPLinearMethod, torch.nn.Module | None, torch.Tensor | None, torch.Tensor | None]:
    """Build `_QuantizedMTPLinearMethod` + optional Humming/FP8 buffers from BF16 or GGUF weights."""
    from ..quantization.gguf_repack import repack_gguf, repack_gguf_to_sym
    from ..quantization.humming import (
        _build_humming_layer_from_packed,
        _reconstruct_packed_f32,
        humming_available,
    )

    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    mode = quant_mode.strip().lower()
    use_fp8 = ("fp8" in mode) and cap >= (8, 9)
    base_bits = 0
    if mode.startswith("u2"):
        base_bits = 2
    elif mode.startswith("u3"):
        base_bits = 3
    elif mode.startswith("u4"):
        base_bits = 4
    elif not use_fp8:
        # Auto-fallback `fp8` -> `u4` on Ampere sm_80/86.
        base_bits = 4

    if base_bits > 0 and not humming_available():
        base_bits = 0
        if not use_fp8:
            raise RuntimeError("Humming kernels unavailable and FP8 not supported on this GPU")

    hm_layer = None
    fp8_col = None
    fp8_sc = None
    fp8_min_m = 0
    packed = None
    out_features = 0

    if weight_bf16 is not None:
        out_features = int(weight_bf16.shape[0])
        if base_bits > 0:
            gs = 64 if base_bits == 2 else 128
            packed = _quantize_bf16_to_packed(weight_bf16, bits=base_bits, group_size=gs)
            eff_qt = {2: 10, 3: 11, 4: 2}[base_bits]
            prev_fp8_env = os.environ.pop("KAILLM_ACT_QUANT_DENSE_FP8", None)
            prev_q4_lm_env = os.environ.pop("KAILLM_QWEN4_LMHEAD_QUANT", None)
            try:
                hm_layer = _build_humming_layer_from_packed(
                    packed,
                    eff_quant_type=eff_qt,
                    dtype=dtype,
                    device=device,
                    prefix=prefix,
                    a_quant=None,
                )
            finally:
                if prev_fp8_env is not None:
                    os.environ["KAILLM_ACT_QUANT_DENSE_FP8"] = prev_fp8_env
                if prev_q4_lm_env is not None:
                    os.environ["KAILLM_QWEN4_LMHEAD_QUANT"] = prev_q4_lm_env
        if use_fp8:
            fp8_col, fp8_sc = _quantize_bf16_to_fp8_col(weight_bf16)
    elif gguf_weight is not None:
        out_features = int(gguf_weight.shape[0])
        gguf_np = gguf_weight.detach().cpu().numpy()
        qt_i = int(gguf_type)
        if base_bits in (3, 4):
            packed = repack_gguf_to_sym(gguf_np, qt_i, target_bits=base_bits, group_size=32)
            eff_qt = {3: 11, 4: 2}[base_bits]
        else:
            raw_packed = repack_gguf(gguf_np, qt_i)
            w_f32 = torch.from_numpy(_reconstruct_packed_f32(raw_packed)).to(device=device)
            if base_bits == 2:
                packed = _quantize_bf16_to_packed(w_f32, bits=2, group_size=64)
                eff_qt = 10
            if use_fp8:
                fp8_col, fp8_sc = _quantize_bf16_to_fp8_col(w_f32)
            del w_f32
        if base_bits > 0 and packed is not None:
            prev_fp8_env = os.environ.pop("KAILLM_ACT_QUANT_DENSE_FP8", None)
            prev_q4_lm_env = os.environ.pop("KAILLM_QWEN4_LMHEAD_QUANT", None)
            try:
                hm_layer = _build_humming_layer_from_packed(
                    packed,
                    eff_quant_type=eff_qt,
                    dtype=dtype,
                    device=device,
                    prefix=prefix,
                    a_quant=None,
                )
            finally:
                if prev_fp8_env is not None:
                    os.environ["KAILLM_ACT_QUANT_DENSE_FP8"] = prev_fp8_env
                if prev_q4_lm_env is not None:
                    os.environ["KAILLM_QWEN4_LMHEAD_QUANT"] = prev_q4_lm_env
        if use_fp8 and fp8_col is None and packed is not None:
            w_f32 = torch.from_numpy(_reconstruct_packed_f32(packed)).to(device=device)
            fp8_col, fp8_sc = _quantize_bf16_to_fp8_col(w_f32)
            del w_f32
    else:
        raise ValueError("Either weight_bf16 or gguf_weight must be provided")

    if use_fp8 and fp8_col is not None:
        if base_bits > 0:
            default_min_m = 16 if is_lmhead else 128
            env_m = os.environ.get("KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M", "").strip()
            fp8_min_m = int(env_m) if (is_lmhead and env_m) else default_min_m
        else:
            fp8_min_m = 1

    qm = _QuantizedMTPLinearMethod(
        out_features=out_features,
        dtype=dtype,
        fp8_weight_col=fp8_col,
        fp8_weight_scale=fp8_sc,
        fp8_min_m=fp8_min_m,
        humming_layer=hm_layer,
        orig_method=orig_method,
    )
    return qm, hm_layer, fp8_col, fp8_sc


def maybe_quantize_qwen4_target_lm_head(model: torch.nn.Module) -> dict | None:
    """In-place runtime quantization of an unquantized BF16 target `Qwen4ExpForCausalLM.lm_head`.

    Controlled by `KAILLM_QWEN4_LMHEAD_QUANT=u4|u3|u4_fp8|u3_fp8|fp8`. On Humming checkpoints
    such as Dokidoki 20GB (`ignored_layers: ['lm_head', ...]`), shrinks `lm_head` from
    1,017 MB BF16 to 191-254 MB W3/W4 Humming (4x-5.3x faster decode reads + ~763-826 MB
    freed VRAM). GGUF checkpoints are handled directly by `quantization/humming.py`.
    """
    mode = os.environ.get("KAILLM_QWEN4_LMHEAD_QUANT", "").strip().lower()
    if not mode or mode in ("0", "off", "false", "none"):
        return None
    if mode not in ("u4", "u3", "u4_fp8", "u3_fp8", "fp8"):
        logger.warning("Ignoring unknown KAILLM_QWEN4_LMHEAD_QUANT=%r", mode)
        return None

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight") or not torch.is_tensor(lm_head.weight):
        return None
    w = lm_head.weight
    if not w.is_cuda or w.ndim != 2 or w.dtype not in (torch.bfloat16, torch.float16):
        return None
    qm = getattr(lm_head, "quant_method", None)
    if qm is None or isinstance(qm, _QuantizedMTPLinearMethod) or "Unquantized" not in type(qm).__name__:
        return None
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    if k_cols % 128 != 0 or n_rows < 16:
        return None
    dev = w.device
    if torch.cuda.get_device_capability(dev) < (8, 0):
        return None

    # If draft shortlist is also requested, keep a small CPU copy of the shortlisted rows in case
    # the draft shares `target.lm_head` (freed immediately after draft `load_model`).
    shortlist_req = int(os.environ.get("KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST", "0") or "0")
    if shortlist_req > 0 and getattr(lm_head, "tp_size", 1) == 1:
        sl_ids = build_shortlist_token_ids(n_rows, shortlist_req, device=dev)
        lm_head._kaillm_shortlist_src_bf16 = w.index_select(0, sl_ids).detach().cpu()
        lm_head._kaillm_shortlist_src_ids = sl_ids.detach().cpu()
        lm_head._kaillm_shortlist_src_vocab = n_rows

    try:
        new_qm, hm_layer, fp8_col, fp8_sc = _build_quantized_linear_method(
            weight_bf16=w,
            quant_mode=mode,
            dtype=w.dtype,
            device=dev,
            prefix="lm_head",
            is_lmhead=True,
            orig_method=qm,
        )
    except Exception as exc:
        logger.warning("kaiLLM qwen4 target lm_head quant (%s) skipped: %s", mode, exc)
        return None

    if hm_layer is not None:
        lm_head.add_module("_kaillm_target_humming", hm_layer)
    if fp8_col is not None and fp8_sc is not None:
        lm_head.register_buffer("_kaillm_target_fp8_w", fp8_col, persistent=False)
        lm_head.register_buffer("_kaillm_target_fp8_s", fp8_sc, persistent=False)
    orig_bytes = int(w.numel() * w.element_size())
    lm_head.quant_method = new_qm
    lm_head.weight.data = torch.empty((0,), dtype=w.dtype, device=dev)
    torch.cuda.empty_cache()

    msg = (
        f"kaiLLM qwen4 target lm_head quant: {n_rows}x{k_cols} BF16 -> {mode} "
        f"(freed {orig_bytes / 1e6:.1f} MB BF16, fp8_min_m={new_qm.fp8_min_m})."
    )
    print(msg, flush=True)
    logger.info("%s", msg)
    return {"mode": mode, "rows": n_rows, "freed_mb": round(orig_bytes / 1e6, 1)}


def maybe_build_mtp_shortlist_lm_head(
    mtp_module: torch.nn.Module,
    *,
    target_lm_head: torch.nn.Module | None = None,
    shortlist_size: int | None = None,
    quant_mode: str | None = None,
    is_dflash: bool = False,
) -> dict | None:
    """Build an L2-resident shortlisted and/or quantized draft `lm_head` on a Qwen4 drafter.

    Controlled by (unless overridden by `shortlist_size` / `quant_mode` kwargs):
      - `KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST`: shortlist vocab size (e.g. `8192`, `16384`, `32768`;
        `0` disables vocabulary shortlisting).
      - `KAILLM_QWEN4_MTP_LMHEAD_QUANT`: `u4|u3|u2|u4_fp8|u3_fp8|fp8` (defaults to `u4` when
        shortlist > 0).
    """
    if getattr(mtp_module, "_kaillm_mtp_shortlist_built", False):
        return None
    if shortlist_size is not None:
        shortlist_req = int(shortlist_size)
    else:
        raw_sl = os.environ.get("KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST", "0").strip()
        shortlist_req = int(raw_sl) if raw_sl else 0
    if quant_mode is not None:
        lm_qmode = str(quant_mode).strip().lower()
    else:
        lm_qmode = os.environ.get("KAILLM_QWEN4_MTP_LMHEAD_QUANT", "").strip().lower()
    if lm_qmode in ("0", "off", "false", "none"):
        lm_qmode = ""
    if shortlist_req <= 0 and not lm_qmode:
        return None
    if not lm_qmode:
        lm_qmode = "u4"
    if lm_qmode not in ("u4", "u3", "u2", "u4_fp8", "u3_fp8", "fp8"):
        logger.warning("Ignoring unknown KAILLM_QWEN4_MTP_LMHEAD_QUANT=%r", lm_qmode)
        return None

    lm_head = getattr(mtp_module, "lm_head", None)
    if lm_head is not None and int(getattr(lm_head, "tp_size", 1) or 1) != 1:
        return None

    # Locate weight source: prefer draft's own lm_head, then fallback to target_lm_head.
    src_mod = None
    from_target = False
    src_bf16 = None
    src_gguf = None
    src_gguf_type = 0
    already_sliced = False
    pre_sl_ids = None
    vocab_size = 0
    dtype = torch.bfloat16
    dev = None

    candidates: list[tuple[torch.nn.Module | None, bool]] = []
    if lm_head is not None and lm_head is not target_lm_head:
        candidates.append((lm_head, False))
    if target_lm_head is not None:
        candidates.append((target_lm_head, True))
    for cand, is_tgt in candidates:
        if cand is None:
            continue
        if is_tgt and getattr(cand, "_kaillm_shortlist_src_gguf", None) is not None:
            cached_qw = cand._kaillm_shortlist_src_gguf
            cached_ids = cand._kaillm_shortlist_src_ids
            vocab_size = int(getattr(cand, "_kaillm_shortlist_src_vocab", 0))
            cached_qt = int(getattr(cand, "_kaillm_shortlist_src_gguf_type", 0))
            if vocab_size > 0 and cached_qt > 0 and torch.is_tensor(cached_qw) and cached_qw.ndim == 2:
                dev = (
                    _find_cuda_device(mtp_module)
                    or (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
                )
                src_gguf = cached_qw
                src_gguf_type = cached_qt
                cfg_dt = getattr(getattr(mtp_module, "config", None), "dtype", None)
                if isinstance(cfg_dt, torch.dtype) and cfg_dt in (torch.bfloat16, torch.float16):
                    dtype = cfg_dt
                pre_sl_ids = cached_ids.to(device=dev)
                already_sliced = True
                src_mod = cand
                from_target = True
                break
        if is_tgt and getattr(cand, "_kaillm_shortlist_src_bf16", None) is not None:
            cached_w = cand._kaillm_shortlist_src_bf16
            cached_ids = cand._kaillm_shortlist_src_ids
            vocab_size = int(getattr(cand, "_kaillm_shortlist_src_vocab", 0))
            if vocab_size > 0 and torch.is_tensor(cached_w) and cached_w.ndim == 2:
                dev = (
                    next((p.device for p in mtp_module.parameters() if p.is_cuda), None)
                    or (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
                )
                src_bf16 = cached_w.to(device=dev)
                dtype = src_bf16.dtype
                pre_sl_ids = cached_ids.to(device=dev)
                already_sliced = True
                src_mod = cand
                from_target = True
                break
        w = getattr(cand, "weight", None)
        if (
            torch.is_tensor(w)
            and not isinstance(w, torch.nn.parameter.UninitializedParameter)
            and w.ndim == 2
            and w.numel() > 0
            and w.is_cuda
            and w.dtype in (torch.bfloat16, torch.float16)
        ):
            src_mod = cand
            from_target = is_tgt
            src_bf16 = w
            vocab_size = int(w.shape[0])
            dtype = w.dtype
            dev = w.device
            break
        qw = getattr(cand, "qweight", None)
        qt = getattr(cand, "qweight_type", None)
        if (
            torch.is_tensor(qw)
            and not isinstance(qw, torch.nn.parameter.UninitializedParameter)
            and qw.ndim == 2
            and qw.numel() > 0
            and qw.is_cuda
            and qw.dtype == torch.uint8
            and qt is not None
            and int(getattr(qt, "weight_type", 0)) > 0
        ):
            src_mod = cand
            from_target = is_tgt
            src_gguf = qw
            src_gguf_type = int(qt.weight_type)
            vocab_size = int(qw.shape[0])
            dev = qw.device
            cfg_dt = getattr(getattr(mtp_module, "config", None), "dtype", None)
            if isinstance(cfg_dt, torch.dtype) and cfg_dt in (torch.bfloat16, torch.float16):
                dtype = cfg_dt
            break
        compact_parts = getattr(cand, "gguf_compact", None)
        if compact_parts is not None and len(compact_parts) == 1:
            part0 = compact_parts[0]
            pw = getattr(part0, "weight", None)
            pt = int(getattr(part0, "weight_type", 0) or 0)
            if (
                getattr(part0, "is_quantized", False)
                and torch.is_tensor(pw)
                and pw.ndim == 2
                and pw.numel() > 0
                and pw.is_cuda
                and pw.dtype == torch.uint8
                and pt > 0
            ):
                src_mod = cand
                from_target = is_tgt
                src_gguf = pw
                src_gguf_type = pt
                vocab_size = int(pw.shape[0])
                dev = pw.device
                p_dt = getattr(part0, "dtype", None)
                if isinstance(p_dt, torch.dtype) and p_dt in (torch.bfloat16, torch.float16):
                    dtype = p_dt
                break

    if src_mod is None or dev is None or dev.type != "cuda":
        return None
    if torch.cuda.get_device_capability(dev) < (8, 0):
        return None

    shortlist_ids: torch.Tensor | None = None
    if shortlist_req > 0 and shortlist_req < vocab_size:
        if already_sliced and pre_sl_ids is not None:
            shortlist_ids = pre_sl_ids
        else:
            shortlist_ids = build_shortlist_token_ids(vocab_size, shortlist_req, device=dev)
            if src_bf16 is not None:
                src_bf16 = src_bf16.index_select(0, shortlist_ids).contiguous()
            elif src_gguf is not None:
                src_gguf = src_gguf.index_select(0, shortlist_ids).contiguous()

    orig_method = getattr(src_mod, "quant_method", None) if not from_target else None
    try:
        new_qm, hm_layer, fp8_col, fp8_sc = _build_quantized_linear_method(
            weight_bf16=src_bf16,
            gguf_weight=src_gguf,
            gguf_type=src_gguf_type,
            quant_mode=lm_qmode,
            dtype=dtype,
            device=dev,
            prefix="mtp.lm_head",
            is_lmhead=True,
            orig_method=orig_method,
        )
    except Exception as exc:
        logger.warning("kaiLLM qwen4 MTP shortlist/quant lm_head skipped: %s", exc)
        return None

    out_rows = int(shortlist_ids.numel()) if shortlist_ids is not None else vocab_size
    freed_bytes = 0
    src_bias = getattr(src_mod, "_kaillm_output_bias", None)

    if from_target:
        dst_mod = _ShortlistLMHeadModule(new_qm, out_features=out_rows)
        if hm_layer is not None:
            dst_mod.add_module("_kaillm_mtp_humming", hm_layer)
        if fp8_col is not None and fp8_sc is not None:
            dst_mod.register_buffer("_kaillm_mtp_fp8_w", fp8_col, persistent=False)
            dst_mod.register_buffer("_kaillm_mtp_fp8_s", fp8_sc, persistent=False)
        mtp_module.lm_head = dst_mod
        # Clean up transient CPU cache on target_lm_head once consumed.
        for attr in (
            "_kaillm_shortlist_src_bf16",
            "_kaillm_shortlist_src_gguf",
            "_kaillm_shortlist_src_gguf_type",
            "_kaillm_shortlist_src_ids",
            "_kaillm_shortlist_src_vocab",
        ):
            if hasattr(src_mod, attr):
                delattr(src_mod, attr)
    else:
        dst_mod = src_mod
        if hm_layer is not None:
            dst_mod.add_module("_kaillm_mtp_humming", hm_layer)
        if fp8_col is not None and fp8_sc is not None:
            dst_mod.register_buffer("_kaillm_mtp_fp8_w", fp8_col, persistent=False)
            dst_mod.register_buffer("_kaillm_mtp_fp8_s", fp8_sc, persistent=False)
        dst_mod.quant_method = new_qm
        if hasattr(dst_mod, "qweight") and torch.is_tensor(dst_mod.qweight):
            freed_bytes = int(dst_mod.qweight.numel() * dst_mod.qweight.element_size())
            delattr(dst_mod, "qweight")
            if hasattr(dst_mod, "qweight_type"):
                delattr(dst_mod, "qweight_type")
        elif hasattr(dst_mod, "gguf_compact"):
            freed_bytes = sum(
                int(p.weight.numel() * p.weight.element_size())
                for p in dst_mod.gguf_compact
                if torch.is_tensor(getattr(p, "weight", None))
            )
            delattr(dst_mod, "gguf_compact")
            if hasattr(dst_mod, "_kai_compact_plan"):
                delattr(dst_mod, "_kai_compact_plan")
        elif hasattr(dst_mod, "weight") and torch.is_tensor(dst_mod.weight):
            freed_bytes = int(dst_mod.weight.numel() * dst_mod.weight.element_size())
            dst_mod.weight.data = torch.empty((0,), dtype=dtype, device=dev)

    base_dst_bias: torch.Tensor | None = None
    if src_bias is not None and torch.is_tensor(src_bias):
        b = src_bias.to(device=dev, dtype=dtype)
        if shortlist_ids is not None and int(b.numel()) == vocab_size:
            base_dst_bias = b.index_select(0, shortlist_ids).contiguous()
        elif shortlist_ids is None:
            base_dst_bias = b.contiguous()
    wait_pen, wait_ids = resolve_draft_wait_penalty_ids(vocab_size, is_dflash=is_dflash)
    if wait_pen > 0.0 and wait_ids:
        base_dst_bias = apply_draft_wait_penalty_to_bias(
            base_dst_bias,
            vocab_size=vocab_size,
            penalty=wait_pen,
            token_ids=wait_ids,
            shortlist_ids=shortlist_ids,
            device=dev,
            dtype=dtype,
        )
    if base_dst_bias is not None:
        if shortlist_ids is not None:
            dst_mod.register_buffer("_kaillm_shortlist_bias", base_dst_bias, persistent=False)
        else:
            dst_mod.register_buffer("_kaillm_output_bias", base_dst_bias, persistent=False)

    mtp_module._kaillm_mtp_shortlist_built = True
    mtp_module._kaillm_mtp_own_lm_head = True
    mtp_module._kaillm_mtp_shortlist_needs_perm = bool(from_target)
    mtp_module.has_own_lm_head = True
    if shortlist_ids is not None:
        mtp_module.register_buffer("_kaillm_mtp_shortlist_ids", shortlist_ids, persistent=False)
        mtp_module._kaillm_mtp_shortlist_vocab = vocab_size

    torch.cuda.empty_cache()
    msg = (
        f"kaiLLM qwen4 MTP lm_head: rows={out_rows}/{vocab_size} quant={lm_qmode} "
        f"(shortlist={'on' if shortlist_ids is not None else 'off'}, from_target={from_target}, "
        f"freed={freed_bytes / 1e6:.1f} MB)."
    )
    print(msg, flush=True)
    logger.info("%s", msg)
    return {
        "rows": out_rows,
        "vocab_size": vocab_size,
        "quant_mode": lm_qmode,
        "shortlist": shortlist_ids is not None,
        "freed_mb": round(freed_bytes / 1e6, 1),
    }


def _find_cuda_device(module: torch.nn.Module) -> torch.device | None:
    for p in module.parameters():
        if p.is_cuda:
            return p.device
    for b in module.buffers():
        if b.is_cuda:
            return b.device
    return None


def maybe_quantize_qwen4_mtp(mtp_module: torch.nn.Module) -> dict[str, object] | None:
    """In-place runtime quantization of Qwen4ExpMTP (GGUF down-quant, shortlist lm_head, BF16 Track B)."""
    # 1. Optional embedded GGUF Q8_0 -> Q4_0 MTP MoE down-quantization.
    gguf_moe_conv, gguf_moe_freed = _maybe_downquant_gguf_mtp_moe(mtp_module)

    # 1b. Attach speculator-only fused 2-kernel Q4_0 MoE decode on MTP layer(s).
    fused_q4_attached = maybe_attach_mtp_fused_q4_moe(mtp_module)

    # 2. Optional L2-resident shortlist / quantized MTP lm_head (works on BF16 and GGUF drafts).
    sl_info = maybe_build_mtp_shortlist_lm_head(mtp_module)

    # 3. Standalone BF16 MTP quantization (`KAILLM_ACT_QUANT_MTP`).
    mode = os.environ.get("KAILLM_ACT_QUANT_MTP", "").strip().lower()
    if not mode or mode in ("0", "off", "false", "none"):
        if gguf_moe_conv > 0 or fused_q4_attached > 0 or sl_info is not None:
            return {
                "mode": "phase2b",
                "gguf_moe_converted": gguf_moe_conv,
                "gguf_moe_freed_mb": round(gguf_moe_freed / 1e6, 1),
                "fused_q4_moe_attached": fused_q4_attached,
                "shortlist": sl_info,
            }
        return None
    if mode not in ("fp8", "u4", "u4_fp8", "fp8_lmhead", "u4_lmhead", "u4_fp8_lmhead"):
        logger.warning("Ignoring unknown KAILLM_ACT_QUANT_MTP=%r", mode)
        return None

    lmhead_only = mode.endswith("_lmhead")
    base_mode = mode.removesuffix("_lmhead")

    dev = _find_cuda_device(mtp_module)
    if dev is None:
        return None
    cap = torch.cuda.get_device_capability(dev)
    if cap < (8, 0):
        return None
    use_fp8 = ("fp8" in base_mode) and cap >= (8, 9)
    use_u4 = "u4" in base_mode
    if not use_fp8 and not use_u4:
        # Auto-fallback fp8 -> u4 on Ampere sm_80/86
        use_u4 = True

    from ..quantization.humming import _build_humming_layer_from_packed, humming_available

    if use_u4 and not humming_available():
        use_u4 = False
        if not use_fp8:
            return None

    lm_head = getattr(mtp_module, "lm_head", None)
    targets: list[tuple[str, torch.nn.Module, bool]] = []
    if lm_head is not None and hasattr(lm_head, "weight") and torch.is_tensor(lm_head.weight):
        targets.append(("lm_head", lm_head, True))
    if not lmhead_only:
        pred = getattr(mtp_module, "model", None)
        if pred is not None:
            for attr in ("fc_embedding", "fc_hidden"):
                m = getattr(pred, attr, None)
                if m is not None and hasattr(m, "weight") and hasattr(m, "quant_method"):
                    targets.append((attr, m, False))
            for idx, layer in enumerate(getattr(pred, "layers", ())):
                sa = getattr(layer, "self_attn", None)
                if sa is not None:
                    for attr in ("qkv_proj", "o_proj"):
                        m = getattr(sa, attr, None)
                        if m is not None and hasattr(m, "weight") and hasattr(m, "quant_method"):
                            targets.append((f"layers.{idx}.self_attn.{attr}", m, False))
                mlp = getattr(layer, "mlp", None)
                shexp = getattr(mlp, "shared_expert", None) if mlp is not None else None
                if shexp is not None:
                    for attr in ("gate_up_proj", "down_proj"):
                        m = getattr(shexp, attr, None)
                        if m is not None and hasattr(m, "weight") and hasattr(m, "quant_method"):
                            targets.append((f"layers.{idx}.mlp.shared_expert.{attr}", m, False))

    converted = 0
    lm_converted = False
    freed_bytes = 0
    for name, mod, is_lmhead in targets:
        w = getattr(mod, "weight", None)
        if (
            w is None
            or not torch.is_tensor(w)
            or w.ndim != 2
            or w.numel() == 0
            or w.dtype not in (torch.bfloat16, torch.float16)
        ):
            continue
        n_rows, k_cols = w.shape
        if (k_cols % 128 != 0) or (n_rows < 16):
            continue
        # Only convert unquantized modules (never touch GGUF/already-quantized drafts)
        qm = getattr(mod, "quant_method", None)
        if qm is None or isinstance(qm, _QuantizedMTPLinearMethod):
            continue
        qm_name = type(qm).__name__
        if "Unquantized" not in qm_name:
            continue

        fp8_col = None
        fp8_sc = None
        fp8_min_m = 0
        hm_layer = None

        if use_u4:
            packed = _quantize_bf16_to_packed_u4(w, group_size=128)
            prev_fp8_env = os.environ.pop("KAILLM_ACT_QUANT_DENSE_FP8", None)
            prev_q4_lm_env = os.environ.pop("KAILLM_QWEN4_LMHEAD_QUANT", None)
            try:
                hm_layer = _build_humming_layer_from_packed(
                    packed, eff_quant_type=2, dtype=w.dtype, device=dev, prefix=name, a_quant=None,
                )
            finally:
                if prev_fp8_env is not None:
                    os.environ["KAILLM_ACT_QUANT_DENSE_FP8"] = prev_fp8_env
                if prev_q4_lm_env is not None:
                    os.environ["KAILLM_QWEN4_LMHEAD_QUANT"] = prev_q4_lm_env
            mod.add_module("_kaillm_mtp_humming", hm_layer)
        if use_fp8:
            fp8_col, fp8_sc = _quantize_bf16_to_fp8_col(w)
            mod.register_buffer("_kaillm_mtp_fp8_w", fp8_col, persistent=False)
            mod.register_buffer("_kaillm_mtp_fp8_s", fp8_sc, persistent=False)
            if use_u4:
                fp8_min_m = 16 if is_lmhead else 128
            else:
                fp8_min_m = 1

        orig_bytes = w.numel() * w.element_size()
        mod.quant_method = _QuantizedMTPLinearMethod(
            out_features=n_rows,
            dtype=w.dtype,
            fp8_weight_col=fp8_col,
            fp8_weight_scale=fp8_sc,
            fp8_min_m=fp8_min_m,
            humming_layer=hm_layer,
            orig_method=qm,
        )
        # Reclaim BF16 storage now that quantized weights are active
        mod.weight.data = torch.empty((0,), dtype=w.dtype, device=dev)
        freed_bytes += orig_bytes
        converted += 1
        if is_lmhead:
            lm_converted = True

    moe_converted = 0
    if not lmhead_only:
        try:
            moe_converted, moe_freed = _maybe_quantize_mtp_routed_experts(
                mtp_module, use_fp8=(cap >= (8, 9))
            )
            freed_bytes += moe_freed
        except Exception as exc:
            logger.warning("kaiLLM Track B: MTP routed-expert quant skipped: %s", exc)

    if converted > 0 or moe_converted > 0:
        # Prevent vLLM's Eagle/MTP loader (`_should_share`) from discarding our
        # quantized draft lm_head or crashing on target GGUF ParallelLMHead.weight.
        if lm_converted:
            mtp_module._kaillm_mtp_own_lm_head = True
            mtp_module.has_own_lm_head = True
        torch.cuda.empty_cache()
        msg = (
            f"kaiLLM Track B: quantized Qwen4 MTP draft ({mode}) on {converted} linear + {moe_converted} MoE modules "
            f"(freed {freed_bytes / 1e6:.1f} MB BF16, own_lm_head={getattr(mtp_module, '_kaillm_mtp_own_lm_head', False)}, 0.0000 KL lossless)."
        )
        print(msg, flush=True)
        logger.info("%s", msg)
    return {
        "mode": mode,
        "converted": converted,
        "moe_converted": moe_converted,
        "gguf_moe_converted": gguf_moe_conv,
        "shortlist": sl_info,
        "freed_mb": round((freed_bytes + gguf_moe_freed) / 1e6, 1),
    }
