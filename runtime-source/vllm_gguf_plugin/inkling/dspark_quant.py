# SPDX-License-Identifier: Apache-2.0
"""Folded Markov head, Humming low-bit quantization, and fused logit kernel for Inkling DSpark."""

from __future__ import annotations

import json
import os

import torch
import triton
import triton.language as tl
from torch import nn

from ..quantization.humming import GGUFHummingLinear, humming_available

try:   # the backend-neutral module (the CUDA one's functions do not compile for AMD GPUs)
    from triton.language.extra import libdevice as _libdevice
except Exception:
    from triton.language.extra.cuda import libdevice as _libdevice


@triton.jit
def _markov_logits_fused_kernel(
    BASE, DELTA, BIAS, OUT,
    V_UNPAD, V_PAD,
    stride_b, stride_d, stride_o,
    softcap, inv_tscale,
    HAS_BIAS: tl.constexpr,
    HAS_CAP: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_pad = col < V_PAD
    in_voc = col < V_UNPAD
    b = tl.load(BASE + row * stride_b + col, mask=in_voc, other=0.0).to(tl.float32)
    d = tl.load(DELTA + row * stride_d + col, mask=in_voc, other=0.0).to(tl.float32)
    val = b + d
    if HAS_BIAS:
        val = val + tl.load(BIAS + col, mask=in_voc, other=0.0).to(tl.float32)
    if HAS_CAP:
        val = softcap * _libdevice.tanh(val / softcap)
    if HAS_SCALE:
        val = val * inv_tscale
    out = tl.where(in_voc, val, float("-inf"))
    tl.store(OUT + row * stride_o + col, out, mask=in_pad)


def markov_logits_fused(
    base_row: torch.Tensor,
    delta: torch.Tensor,
    folded_bias: torch.Tensor | None,
    softcap: float,
    v_unpadded: int,
    v_padded: int,
    draft_temp_scale: float = 1.0,
) -> torch.Tensor:
    """Single-pass fused base + delta + folded_bias -> softcap*tanh -> pad -inf ([B, v_padded] f32)."""
    B = base_row.shape[0]
    out = torch.empty((B, v_padded), dtype=torch.float32, device=base_row.device)
    base_c = base_row if base_row.stride(-1) == 1 else base_row.contiguous()
    delta_c = delta if delta.stride(-1) == 1 else delta.contiguous()
    has_scale = draft_temp_scale != 1.0 and draft_temp_scale > 0.0
    inv_tscale = (1.0 / float(draft_temp_scale)) if has_scale else 1.0
    BLOCK = 1024
    _markov_logits_fused_kernel[(B, triton.cdiv(v_padded, BLOCK))](
        base_c, delta_c, folded_bias if folded_bias is not None else delta_c, out,
        v_unpadded, v_padded,
        base_c.stride(0), delta_c.stride(0), out.stride(0),
        float(softcap or 0.0), float(inv_tscale),
        HAS_BIAS=folded_bias is not None,
        HAS_CAP=bool(softcap),
        HAS_SCALE=has_scale,
        BLOCK=BLOCK,
        num_warps=4,
    )
    return out


class HummingLinearAdapter(nn.Module):
    """Drop-in replacement for nn.Linear or vLLM LinearBase backed by GGUFHummingLinear."""

    def __init__(self, humming_layer: GGUFHummingLinear, *, return_tuple: bool = False,
                 bias: torch.Tensor | None = None):
        super().__init__()
        self.humming = humming_layer
        self.dtype = humming_layer.dtype
        self.return_tuple = return_tuple
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor):
        xin = x if x.dtype == self.humming.dtype else x.to(self.humming.dtype)
        y = self.humming(xin, self.bias)
        return (y, None) if self.return_tuple else y


_GGUF_Q4_0 = 2
_GGUF_Q8_0 = 8


@torch.no_grad()
def pack_gguf_q4_0_gpu(weight: torch.Tensor, *, chunk_rows: int = 8192) -> torch.Tensor:
    """Pack dense [N, K] (K % 32 == 0) tensor on GPU into GGUF Q4_0 bytes [N, (K // 32) * 18]."""
    N, K = weight.shape
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32 for GGUF Q4_0")
    nb = K // 32
    out = torch.empty((N, nb * 18), dtype=torch.uint8, device=weight.device)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        wg = weight[r0:r1].detach().float().reshape(r1 - r0, nb, 32)
        idx = wg.abs().argmax(dim=-1, keepdim=True)
        maxv = wg.gather(-1, idx).squeeze(-1)
        d_h = (maxv / -8.0).to(torch.float16)
        d_f = d_h.float()
        inv_d = torch.where(d_f != 0.0, 1.0 / d_f, torch.zeros_like(d_f))
        q = (torch.round(wg * inv_d.unsqueeze(-1)) + 8.0).clamp(0.0, 15.0).to(torch.uint8)
        qs = q[..., :16] | (q[..., 16:] << 4)
        d_bytes = d_h.contiguous().view(torch.uint8).reshape(r1 - r0, nb, 2)
        out[r0:r1] = torch.cat([d_bytes, qs], dim=-1).reshape(r1 - r0, nb * 18)
    return out


@torch.no_grad()
def pack_gguf_q8_0_gpu(weight: torch.Tensor, *, chunk_rows: int = 8192) -> torch.Tensor:
    """Pack dense [N, K] (K % 32 == 0) tensor on GPU into GGUF Q8_0 bytes [N, (K // 32) * 34]."""
    N, K = weight.shape
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32 for GGUF Q8_0")
    nb = K // 32
    out = torch.empty((N, nb * 34), dtype=torch.uint8, device=weight.device)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        wg = weight[r0:r1].detach().float().reshape(r1 - r0, nb, 32)
        amax = wg.abs().amax(dim=-1)
        d_h = (amax / 127.0).to(torch.float16)
        d_f = d_h.float()
        inv_d = torch.where(d_f > 0.0, 1.0 / d_f, torch.zeros_like(d_f))
        q = torch.round(wg * inv_d.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        d_bytes = d_h.contiguous().view(torch.uint8).reshape(r1 - r0, nb, 2)
        q_bytes = q.contiguous().view(torch.uint8).reshape(r1 - r0, nb, 32)
        out[r0:r1] = torch.cat([d_bytes, q_bytes], dim=-1).reshape(r1 - r0, nb * 34)
    return out


@torch.no_grad()
def pack_q2_32_chunk_gpu(w_chunk: torch.Tensor, *, iters: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack dense [C, K] (K % 32 == 0) tensor into 2-bit asymmetric per-32 (qs [C, nb*2] i32, dm [C, nb, 2] f16)."""
    C, K = w_chunk.shape
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32 for Q2_32")
    nb = K // 32
    wg = w_chunk.detach().float().reshape(C, nb, 32)
    mu = wg.mean(dim=-1)
    sd = wg.std(dim=-1, unbiased=False).clamp_min(1e-8)
    d = sd * 1.007
    m = mu - 1.51 * sd
    for _ in range(iters):
        inv_d = torch.where(d.abs() > 1e-12, 1.0 / d, torch.zeros_like(d))
        q = torch.round((wg - m.unsqueeze(-1)) * inv_d.unsqueeze(-1)).clamp(0.0, 3.0)
        qb = q.mean(dim=-1)
        dq = q - qb.unsqueeze(-1)
        vq = (dq * dq).mean(dim=-1)
        cov = (dq * (wg - mu.unsqueeze(-1))).mean(dim=-1)
        d = torch.where(vq > 1e-8, cov / vq, torch.zeros_like(vq))
        m = mu - d * qb
    d_h = d.to(torch.float16)
    m_h = m.to(torch.float16)
    d_f = d_h.float()
    m_f = m_h.float()
    inv_d = torch.where(d_f.abs() > 1e-12, 1.0 / d_f, torch.zeros_like(d_f))
    q = torch.round((wg - m_f.unsqueeze(-1)) * inv_d.unsqueeze(-1)).clamp(0.0, 3.0).to(torch.int32)
    qg = q.reshape(C, nb, 2, 4, 4)
    packed = (qg[..., 0, :] | (qg[..., 1, :] << 2) | (qg[..., 2, :] << 4) | (qg[..., 3, :] << 6)).to(torch.uint8)
    qs = packed.contiguous().view(torch.int32).reshape(C, nb * 2)
    dm = torch.stack([d_h, m_h], dim=-1).contiguous()
    return qs, dm


class GGUFDraftLinearAdapter(nn.Module):
    """Drop-in replacement for draft nn.Linear / vLLM LinearBase backed by GGUF Q4_0/Q8_0 on ROCm."""

    def __init__(self, qweight: torch.Tensor, qtype: int, out_features: int, *,
                 dtype: torch.dtype = torch.bfloat16, return_tuple: bool = False,
                 bias: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("qweight", qweight)
        self.qtype = int(qtype)
        self.out_features = int(out_features)
        self.dtype = dtype
        self.return_tuple = return_tuple
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor):
        from ..quantization.linear import _fused_mul_mat_gguf

        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        xin = x2d if (x2d.dtype == self.dtype and x2d.is_contiguous()) else x2d.to(self.dtype).contiguous()
        y = _fused_mul_mat_gguf(xin, self.qweight, self.qtype)
        if self.bias is not None:
            y = y + self.bias
        y = y.reshape(*orig_shape[:-1], self.out_features)
        return (y, None) if self.return_tuple else y


class Q2DraftLMHeadAdapter(nn.Module):
    """Drafter-only 2-bit asymmetric per-32 LM head adapter using RDNA dp4a GEMV."""

    def __init__(self, qs: torch.Tensor, dm: torch.Tensor, out_features: int, *,
                 dtype: torch.dtype = torch.bfloat16, bias: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("qs", qs)
        self.register_buffer("dm", dm)
        self.out_features = int(out_features)
        self.dtype = dtype
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from . import glue_rdna

        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        xin = x2d if (x2d.dtype == self.dtype and x2d.is_contiguous()) else x2d.to(self.dtype).contiguous()
        y = glue_rdna.q2_32_gemv(self.qs, self.dm, xin)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)


@torch.no_grad()
def quantize_weight_to_gguf_draft(
    weight: torch.Tensor,
    *,
    qfmt: str = "q4_0",
    dtype: torch.dtype = torch.bfloat16,
    return_tuple: bool = False,
    bias: torch.Tensor | None = None,
) -> GGUFDraftLinearAdapter | None:
    """Quantize dense [N, K] weight on GPU into a GGUFDraftLinearAdapter (Q4_0 or Q8_0)."""
    N, K = weight.shape
    if K % 32 != 0:
        return None
    if qfmt == "q4_0":
        qw = pack_gguf_q4_0_gpu(weight)
        qtype = _GGUF_Q4_0
    elif qfmt == "q8_0":
        qw = pack_gguf_q8_0_gpu(weight)
        qtype = _GGUF_Q8_0
    else:
        return None
    b_dev = bias.detach().to(device=weight.device, dtype=dtype).contiguous() if bias is not None else None
    return GGUFDraftLinearAdapter(qw, qtype, N, dtype=dtype, return_tuple=return_tuple, bias=b_dev)


@torch.no_grad()
def build_rocm_draft_lm_head(
    lm_head,
    *,
    bits: int,
    min_vocab: int,
    dtype: torch.dtype,
    chunk_rows: int = 8192,
) -> nn.Module | None:
    """Build a drafter-only 2-bit (Q2_32) or 4-bit (Q4_0) copy of lm_head without modifying target lm_head."""
    if lm_head is None or bits not in (2, 4):
        return None
    import gguf
    from .. import ops
    from ..quantization.linear import _view_scalar_qweight
    from ..quantization.utils import UNQUANTIZED_TYPES

    w_dense = None
    qweight = None
    qtype = None
    if hasattr(lm_head, "qweight") and hasattr(lm_head, "qweight_type"):
        qweight = lm_head.qweight
        qtype = int(lm_head.qweight_type.weight_type)
        if qtype in UNQUANTIZED_TYPES:
            w_dense = _view_scalar_qweight(qweight, qtype)
            V, K = int(w_dense.shape[0]), int(w_dense.shape[1])
            qweight = None
        elif qtype in gguf.GGML_QUANT_SIZES:
            block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
            V = int(qweight.shape[0])
            K = int(qweight.shape[1]) // type_size * block_size
        else:
            return None
    elif hasattr(lm_head, "weight") and lm_head.weight is not None:
        w_dense = lm_head.weight.detach()
        V, K = int(w_dense.shape[0]), int(w_dense.shape[1])
    else:
        return None

    if K % 32 != 0 or V < min_vocab:
        return None

    dev = qweight.device if qweight is not None else w_dense.device
    nb = K // 32
    bias_raw = getattr(lm_head, "bias", None)
    b_dev = bias_raw.detach().to(device=dev, dtype=dtype).contiguous() if bias_raw is not None else None

    if bits == 2:
        qs_out = torch.empty((V, nb * 2), dtype=torch.int32, device=dev)
        dm_out = torch.empty((V, nb, 2), dtype=torch.float16, device=dev)
        for r0 in range(0, V, chunk_rows):
            r1 = min(V, r0 + chunk_rows)
            if qweight is not None:
                wc = ops.ggml_dequantize(qweight[r0:r1].contiguous(), qtype, r1 - r0, K, torch.float32)
            else:
                wc = w_dense[r0:r1].float()
            qs_c, dm_c = pack_q2_32_chunk_gpu(wc)
            qs_out[r0:r1] = qs_c
            dm_out[r0:r1] = dm_c
            del wc, qs_c, dm_c
        return Q2DraftLMHeadAdapter(qs_out, dm_out, V, dtype=dtype, bias=b_dev)

    qw_out = torch.empty((V, nb * 18), dtype=torch.uint8, device=dev)
    for r0 in range(0, V, chunk_rows):
        r1 = min(V, r0 + chunk_rows)
        if qweight is not None:
            wc = ops.ggml_dequantize(qweight[r0:r1].contiguous(), qtype, r1 - r0, K, torch.float32)
        else:
            wc = w_dense[r0:r1].float()
        qw_out[r0:r1] = pack_gguf_q4_0_gpu(wc, chunk_rows=chunk_rows)
        del wc
    return GGUFDraftLinearAdapter(qw_out, _GGUF_Q4_0, V, dtype=dtype, return_tuple=False, bias=b_dev)


def _pack_bits_gpu(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned integer codes [N, K] (K % 32 == 0) into little-endian int32 bitstreams on GPU."""
    N, K = codes.shape
    dev = codes.device
    if bits == 4:
        g = codes.reshape(N, K // 8, 8).to(torch.int64)
        shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int64)
        return (g << shifts).sum(dim=-1).to(torch.int32).contiguous()
    if bits == 8:
        g = codes.reshape(N, K // 4, 4).to(torch.int64)
        shifts = torch.arange(0, 32, 8, device=dev, dtype=torch.int64)
        return (g << shifts).sum(dim=-1).to(torch.int32).contiguous()
    if bits == 5:
        groups = codes.reshape(N, K // 32, 32).to(torch.int64)
        words = torch.zeros((N, K // 32, 5), dtype=torch.int64, device=dev)
        for i in range(32):
            word, shift = divmod(i * 5, 32)
            v = groups[..., i]
            words[..., word] |= (v << shift) & 0xFFFFFFFF
            if shift + 5 > 32:
                words[..., word + 1] |= v >> (32 - shift)
        return words.reshape(N, -1).to(torch.int32).contiguous()
    raise ValueError(f"Unsupported bits={bits}")


def quantize_weight_to_humming(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    return_tuple: bool = False,
    bias: torch.Tensor | None = None,
    a_quant: str | None = None,
) -> HummingLinearAdapter:
    """Quantize dense [N, K] weight on GPU directly into a HummingLinearAdapter."""
    from vllm.utils.humming import (
        HummingInputSchema,
        HummingWeightSchema,
        InputQuantizationMode,
        prepare_and_transform_humming_tensors,
    )

    N, K = weight.shape
    if K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size}")
    dev = weight.device
    w = weight.detach().float()
    shape_n = (N + 7) // 8 * 8
    if shape_n != N:
        w = torch.nn.functional.pad(w, (0, 0, 0, shape_n - N))

    wg = w.reshape(shape_n, K // group_size, group_size)
    if bits == 4 and a_quant != "int8":
        wmin = wg.amin(dim=-1)
        wmax = wg.amax(dim=-1)
        span = wmax - wmin
        is_const = span < 1e-30
        sc = torch.where(is_const, torch.ones_like(span), span / 15.0)
        q = torch.round((wg - wmin.unsqueeze(-1)) / sc.unsqueeze(-1)).clamp(0.0, 15.0).to(torch.int32)
        q = torch.where(is_const.unsqueeze(-1), torch.zeros_like(q), q)
        zp = torch.where(is_const, -wmin, -wmin / sc)
        tensors = {
            "weight": _pack_bits_gpu(q.reshape(shape_n, K), 4),
            "weight_scale": sc.to(dtype).contiguous(),
            "zero_point": zp.to(dtype).contiguous(),
        }
        has_zp = True
    elif bits in (4, 5, 8):
        mid = float(1 << (bits - 1))
        hi = float((1 << bits) - 1)
        dmax = float((1 << (bits - 1)) - 1)
        amax = wg.abs().amax(dim=-1)
        is_zero = amax < 1e-30
        sc = torch.where(is_zero, torch.ones_like(amax), amax / dmax)
        q = (torch.round(wg / sc.unsqueeze(-1)) + mid).clamp(0.0, hi).to(torch.int32)
        q = torch.where(is_zero.unsqueeze(-1), torch.full_like(q, int(mid)), q)
        tensors = {
            "weight": _pack_bits_gpu(q.reshape(shape_n, K), bits),
            "weight_scale": sc.to(dtype).contiguous(),
        }
        has_zp = False
    else:
        raise ValueError(f"Unsupported bits={bits}")

    del w, wg, q
    use_i8 = (
        a_quant == "int8"
        and not has_zp
        and bits in (4, 5, 8)
        and dev.type == "cuda"
        and torch.cuda.get_device_capability(dev) >= (8, 0)
    )
    weight_schema = HummingWeightSchema(
        b_dtype=f"uint{bits}",
        weight_scale_group_size=group_size,
        has_zero_point=has_zp,
        is_fp_zero_point=has_zp,
    )
    if use_i8:
        input_schema = HummingInputSchema(
            a_dtype="int8",
            input_quant_mode=InputQuantizationMode.DynamicToken,
        )
    else:
        input_schema = HummingInputSchema(input_quant_mode=InputQuantizationMode.Disabled)
    config, tensors = prepare_and_transform_humming_tensors(
        tensors=tensors,
        shape_n=shape_n,
        shape_k=K,
        weight_schema=weight_schema,
        input_schema=input_schema,
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        has_bias=False,
        torch_dtype=dtype,
        device=dev,
    )
    policy = {"gemm_type": "dense", "use_f16_accum": False, "use_batch_invariant": False}
    layer = GGUFHummingLinear(
        config, tensors, shape=(N, K), dtype=dtype, compute_config=json.dumps(policy),
        a_quant="int8" if use_i8 else None,
    )
    b_dev = bias.detach().to(device=dev, dtype=dtype).contiguous() if bias is not None else None
    return HummingLinearAdapter(layer, return_tuple=return_tuple, bias=b_dev)


@torch.no_grad()
def optimize_dspark_model(model) -> None:
    """Fold Markov head into vocab space and quantize DSpark draft weights via Humming (when Tensor Cores exist)."""
    if os.environ.get("KAILLM_DSPARK_QUANT", "1") == "0":
        return
    c = model.config
    first_param = next(model.parameters())
    if not first_param.is_cuda:
        return
    from . import blackwell
    dev = first_param.device
    # Note: model.model.embed_norm may be shared FP32 from target, so inspect lm_head / 16-bit params first!
    lm_qm_dt = getattr(getattr(getattr(model, "lm_head", None), "quant_method", None), "params_dtype", None)
    lp_dt = getattr(getattr(model, "logits_processor", None), "head_dtype", None)
    if lm_qm_dt in (torch.bfloat16, torch.float16):
        dtype = lm_qm_dt
    elif lp_dt in (torch.bfloat16, torch.float16):
        dtype = lp_dt
    else:
        dtype = next(
            (p.dtype for p in model.parameters() if p.dtype in (torch.bfloat16, torch.float16)),
            torch.bfloat16,
        )
    use_humming = (
        humming_available()
        and blackwell.has_tensor_cores(dev)
        and (not blackwell.is_turing(dev) or os.environ.get("KAILLM_TURING_HUMMING", "0") == "1")
    )
    is_rocm_rdna = blackwell.is_rocm_rdna(dev)
    rocm_quant = os.environ.get("KAILLM_DSPARK_ROCM_QUANT", "q4_0" if is_rocm_rdna else "off").lower()
    use_rocm_gguf = is_rocm_rdna and not use_humming and rocm_quant in ("q4_0", "q8_0")
    use_i8 = os.environ.get("KAILLM_DSPARK_INT8", "1") != "0"
    a_quant = "int8" if use_i8 else None

    tmb_level = blackwell.trust_me_bro_level()
    # 1. Exact GPU folding of unfolded Markov head (Q4 Humming matches Q8 acceptance while halving VRAM & bandwidth)
    default_markov_bits = "4"
    markov_bits = int(os.environ.get("KAILLM_DSPARK_MARKOV_BITS", default_markov_bits))
    markov_topk = int(os.environ.get("KAILLM_DSPARK_MARKOV_TOPK", "0"))

    def _pack_markov_q4_rowmajor(w_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack [V, 256] into row-major symmetric INT4 [V, 128] uint8 + [V, 8] 16-bit scale (28.9 MB)."""
        V_rows, R_cols = w_f.shape
        wg = w_f.float().reshape(V_rows, R_cols // 32, 32)
        amax = wg.abs().amax(dim=-1).clamp_min(1e-8)
        sc = (amax / 7.0).to(dtype)
        q = (wg / sc.float().unsqueeze(-1)).round().clamp(-7, 7).to(torch.int16) + 8
        q_u8 = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8).reshape(V_rows, R_cols // 2).contiguous()
        return q_u8, sc.contiguous()

    def _try_humming(weight, *, bits, return_tuple=False, bias=None):
        if not use_humming:
            return None
        try:
            return quantize_weight_to_humming(
                weight, bits=bits, group_size=32, dtype=dtype,
                return_tuple=return_tuple, bias=bias, a_quant=a_quant,
            )
        except ValueError:
            return None

    if not model.markov.folded and model.lm_head is not None and os.environ.get("KAILLM_DSPARK_FOLD", "1") != "0":
        V = int(c.unpadded_vocab_size)
        w_out = model.markov.output.weight.detach()  # [H, rank]
        b_out = model.markov.output.bias.detach()    # [H]
        rank = w_out.shape[1]
        # Compute W_out^T @ W_lm^T in 64-row chunks on GPU to keep scratch tiny (~26 MB)
        chunks = []
        wt = w_out.t().contiguous().to(dtype)  # [rank, H]
        for s0 in range(0, rank, 64):
            s1 = min(rank, s0 + 64)
            logits_chunk = model.compute_logits(wt[s0:s1])[:, :V]  # [chunk, V]
            chunks.append(logits_chunk.to(dtype))
        w_folded = torch.cat(chunks, dim=0).t().contiguous()  # [V, rank]
        del chunks, wt
        b_folded = model.compute_logits(b_out[None, :].contiguous().to(dtype))[0, :V].float().contiguous()
        if markov_topk > 0 and rank == 256:
            wq4, ws = _pack_markov_q4_rowmajor(w_folded)
            del w_folded
            model.markov.output = nn.Identity()
            model.markov.register_buffer("folded_w_q4", wq4)
            model.markov.register_buffer("folded_w_s", ws)
            model.markov.topk_cand = markov_topk
        else:
            folded_lin = _try_humming(w_folded, bits=markov_bits, return_tuple=False)
            if folded_lin is None and use_rocm_gguf:
                folded_lin = quantize_weight_to_gguf_draft(
                    w_folded, qfmt=rocm_quant, dtype=dtype, return_tuple=False,
                )
            if folded_lin is None:
                folded_lin = nn.Linear(rank, V, bias=False, device=dev, dtype=dtype)
                folded_lin.weight.copy_(w_folded)
            del w_folded
            model.markov.output = folded_lin
        model.markov.register_buffer("folded_bias", b_folded)
        model.markov.folded = True
    elif (
        model.markov.folded
        and isinstance(model.markov.output, nn.Linear)
        and model.markov.output.weight.shape[1] % 32 == 0
    ):
        w_folded = model.markov.output.weight.detach().to(dtype)
        b_folded = (
            model.markov.output.bias.detach().float().contiguous()
            if model.markov.output.bias is not None
            else None
        )
        if markov_topk > 0 and w_folded.shape[1] == 256:
            wq4, ws = _pack_markov_q4_rowmajor(w_folded)
            model.markov.output = nn.Identity()
            model.markov.register_buffer("folded_w_q4", wq4)
            model.markov.register_buffer("folded_w_s", ws)
            model.markov.topk_cand = markov_topk
            if b_folded is not None:
                model.markov.register_buffer("folded_bias", b_folded)
        elif use_humming:
            folded_lin = _try_humming(w_folded, bits=markov_bits, return_tuple=False)
            if folded_lin is not None:
                model.markov.output = folded_lin
                if b_folded is not None:
                    model.markov.register_buffer("folded_bias", b_folded)
        elif use_rocm_gguf:
            folded_lin = quantize_weight_to_gguf_draft(
                w_folded, qfmt=rocm_quant, dtype=dtype, return_tuple=False,
            )
            if folded_lin is not None:
                model.markov.output = folded_lin
                if b_folded is not None:
                    model.markov.register_buffer("folded_bias", b_folded)

    # 1b. Exact algebraic split of Markov joint_proj (7x smaller L2-resident GEMV in sequential loop)
    if hasattr(model.markov, "split_joint_exact") and os.environ.get("KAILLM_DSPARK_SPLIT_JOINT", "1") != "0":
        model.markov.split_joint_exact()

    # 2. Quantize all 3 DraftLayer linears from 16-bit (524 MB) to Humming (NVIDIA) or GGUF Q4_0/Q8_0 (ROCm RDNA)
    default_draft_bits = "4" if tmb_level >= 3 else "5"
    draft_bits = int(os.environ.get("KAILLM_DSPARK_BITS", default_draft_bits))
    if use_humming and draft_bits in (4, 5, 8):
        for layer in model.model.layers:
            # context_kv: nn.Linear -> Tensor
            if isinstance(layer.context_kv, nn.Linear):
                repl = _try_humming(layer.context_kv.weight, bits=draft_bits,
                                    return_tuple=False, bias=layer.context_kv.bias)
                if repl is not None:
                    layer.context_kv = repl
            # vLLM attention & MLP linears -> (Tensor, None)
            for parent, attr in (
                (layer.self_attn, "qkv_proj"),
                (layer.self_attn, "o_proj"),
                (layer.mlp, "gate_up_proj"),
                (layer.mlp, "down_proj"),
            ):
                mod = getattr(parent, attr)
                if hasattr(mod, "weight") and mod.weight is not None and not isinstance(mod, HummingLinearAdapter):
                    b = getattr(mod, "bias", None)
                    repl = _try_humming(mod.weight, bits=draft_bits, return_tuple=True, bias=b)
                    if repl is not None:
                        setattr(parent, attr, repl)
    elif use_rocm_gguf:
        for layer in model.model.layers:
            if isinstance(layer.context_kv, nn.Linear):
                repl = quantize_weight_to_gguf_draft(
                    layer.context_kv.weight, qfmt=rocm_quant, dtype=dtype,
                    return_tuple=False, bias=layer.context_kv.bias,
                )
                if repl is not None:
                    layer.context_kv = repl
            for parent, attr in (
                (layer.self_attn, "qkv_proj"),
                (layer.self_attn, "o_proj"),
                (layer.mlp, "gate_up_proj"),
                (layer.mlp, "down_proj"),
            ):
                mod = getattr(parent, attr)
                if (hasattr(mod, "weight") and mod.weight is not None
                        and not isinstance(mod, (HummingLinearAdapter, GGUFDraftLinearAdapter))):
                    b = getattr(mod, "bias", None)
                    repl = quantize_weight_to_gguf_draft(
                        mod.weight, qfmt=rocm_quant, dtype=dtype, return_tuple=True, bias=b,
                    )
                    if repl is not None:
                        setattr(parent, attr, repl)

    # 3. Drafter-only low-bit LM head on ROCm RDNA (after Markov folding; leaves target lm_head untouched)
    if is_rocm_rdna and model.lm_head is not None:
        from . import glue_rdna
        default_head_bits = "2" if glue_rdna.enabled(dev) else "4"
        head_bits = int(os.environ.get("KAILLM_DSPARK_HEAD_BITS", default_head_bits))
        if head_bits in (2, 4):
            draft_head = build_rocm_draft_lm_head(
                model.lm_head, bits=head_bits, min_vocab=int(c.unpadded_vocab_size), dtype=dtype,
            )
            if draft_head is not None:
                model._draft_lm_head = draft_head
    torch.cuda.empty_cache()
