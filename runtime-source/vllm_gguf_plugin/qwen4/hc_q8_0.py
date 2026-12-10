# SPDX-License-Identifier: Apache-2.0
"""Qwen4's hyper-connection linears at decode sizes on AMD RDNA GPUs: in the GGUF's own Q8_0 where the file stores them
so, else on their 16-bit weights (_HCDenseMethod, glue_rdna.gemv_16; a file may store each of them in another format).

The model builds them as unquantized vLLM linears (quant_config=None), so the loader dequantizes the GGUF's Q8_0
rows to the model dtype and every decode step reads them as BF16 (162 of them a token: down + inject [260, 8192] and
up [8192, 256] for every layer's two connections, plus the final mixer).  Here the loader also keeps the Q8_0 rows
(stash()); after the weights are loaded, attach() gives each connection's linears their Q8_0 rows (down and inject
merged in the module's own row order, the module's alignment rows as zero blocks) and a quantization method that runs
them at decode sizes through a Q8_0 x 16-bit GEMV with float32 sums (glue_rdna.q8_0_gemv: the activations are not
quantized; the gates these linears feed are sensitive to it) and prompts through the GGUF matmul, and frees the BF16
copies.  Half the bytes a step, and the GGUF's values themselves (BF16 holds a Q8_0 value q * d only to 8 significant
bits; measured closer to a float32 reference of the file's weights than the BF16 copies: kit KL 6.6e-3 against 8.9e-3,
1.27e-2 against 1.32e-2).  KAILLM_QWEN4_HC_Q8_0=0 keeps the BF16 path.
"""

from __future__ import annotations

import os

import torch

Q8_0 = 8
_Q8_0_BLOCK, _Q8_0_BYTES = 32, 34

# HF name of a stashed linear weight -> its Q8_0 rows (uint8 [rows, cols / 32 * 34], CPU)
_STASH: dict[str, torch.Tensor] = {}


def enabled() -> bool:
    if not torch.version.hip or os.getenv("KAILLM_QWEN4_HC_Q8_0", "1") == "0" or not torch.cuda.is_available():
        return False
    from ..inkling import blackwell

    return blackwell.is_rocm_rdna(torch.device("cuda", torch.cuda.current_device()))


def stash(name: str, qweight: torch.Tensor, qtype: int) -> None:
    """Keep a hyper-connection linear's Q8_0 rows (the loader still hands the model its dequantized weight)."""
    if int(qtype) == Q8_0:
        _STASH[name] = qweight.detach().to("cpu", copy=True).contiguous()


# KAILLM_QWEN4_HC_REF32=1 (with KAILLM_QWEN4_HC_Q8_0=1): the linears in float32 on the rows' exact values, a reference
# for the accuracy of the BF16 copies and of the Q8_0 GEMV (kit records); not a serving mode (4 bytes a weight).
_REF32 = os.getenv("KAILLM_QWEN4_HC_REF32", "0") == "1"


def _dequant_q8_0_f32(q: torch.Tensor) -> torch.Tensor:
    rows, nbytes = q.shape
    b = q.reshape(rows, nbytes // _Q8_0_BYTES, _Q8_0_BYTES)
    d = b[..., 0:2].contiguous().view(torch.float16).float()
    v = b[..., 2:].contiguous().view(torch.int8).float()
    return (v * d).reshape(rows, -1).contiguous()


class _HCQ8_0Method:
    """quant_method of a hyper-connection linear holding Q8_0 rows (layer.hc_qweight)."""

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from ..quantization import fused_mul_mat_gguf

        x2 = x.reshape(-1, x.shape[-1])
        silu = getattr(layer, "hc_silu", None)   # (low-rank rows, hc_count): the silu of the mix, in the GEMV
        if _REF32:   # accuracy reference: the rows' exact values and the activations in float32
            w32 = getattr(layer, "_hc_w32", None)
            if w32 is None:
                w32 = _dequant_q8_0_f32(layer.hc_qweight)
                layer._hc_w32 = w32
            out = torch.nn.functional.linear(x2.float(), w32).to(x.dtype)
            out = _silu_rows(out, silu)
        elif 1 <= x2.shape[0] <= 16 and x2.dtype in (torch.bfloat16, torch.float16):
            from ..inkling import glue_rdna

            out = glue_rdna.q8_0_gemv(x2, layer.hc_qweight, layer.hc_qweight.shape[0],
                                      silu_rows=0 if silu is None else silu[0],
                                      hc=1.0 if silu is None else float(silu[1]))
        else:
            out = _silu_rows(fused_mul_mat_gguf(x2, layer.hc_qweight, Q8_0), silu)
        out = out.reshape(*x.shape[:-1], out.shape[-1])
        return out if bias is None else out + bias


def _silu_rows(out: torch.Tensor, silu) -> torch.Tensor:
    """The mix's silu ((y / hc) * sigmoid(y / hc), float32 on the stored values) on the first silu[0] columns."""
    if silu is None:
        return out
    low, hc = silu
    h = out[:, :low].float() / hc
    out[:, :low] = (h * torch.sigmoid(h)).to(out.dtype)
    return out


def _install(linear: torch.nn.Module, rows: list[torch.Tensor], out_features: int, device) -> bool:
    cols_bytes = rows[0].shape[1]
    have = sum(int(r.shape[0]) for r in rows)
    if have > out_features or any(r.shape[1] != cols_bytes for r in rows):
        return False
    weight = getattr(linear, "weight", None)
    if weight is None or weight.dim() != 2 or int(weight.shape[0]) != out_features:
        return False
    if int(weight.shape[1]) // _Q8_0_BLOCK * _Q8_0_BYTES != cols_bytes:
        return False
    q = torch.zeros((out_features, cols_bytes), dtype=torch.uint8)   # zero blocks: d = 0, every quant 0
    q[:have] = torch.cat(rows, dim=0)
    linear.register_buffer("hc_qweight", q.to(device), persistent=False)
    linear.quant_method = _HCQ8_0Method()
    del linear.weight
    return True


def dense_enabled() -> bool:
    """Hyper-connection linears the file stores in another format than Q8_0 (the loader's 16-bit weights) through
    glue_rdna.gemv_16 at decode sizes on AMD RDNA GPUs, unless KAILLM_QWEN4_HC_DENSE_RDNA=0."""
    if not torch.version.hip or os.getenv("KAILLM_QWEN4_HC_DENSE_RDNA", "1") == "0" or not torch.cuda.is_available():
        return False
    from ..inkling import blackwell

    return blackwell.is_rocm_rdna(torch.device("cuda", torch.cuda.current_device()))


class _HCDenseMethod:
    """quant_method of a hyper-connection linear that keeps its 16-bit weight: the weight's own values (what the
    model's linear multiplies), at decode sizes through glue_rdna.gemv_16 with the mix's silu in the same launch."""

    def __init__(self, base):
        self.base = base

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        silu = getattr(layer, "hc_silu", None)
        w = layer.weight
        x2 = x.reshape(-1, x.shape[-1])
        if 1 <= x2.shape[0] <= 16 and x2.dtype == w.dtype and bias is None:
            from ..inkling import glue_rdna

            out = glue_rdna.gemv_16(x2, w, silu_rows=0 if silu is None else silu[0],
                                    hc=1.0 if silu is None else float(silu[1]))
            return out.reshape(*x.shape[:-1], out.shape[-1])
        out = self.base.apply(layer, x, bias) if self.base is not None else torch.nn.functional.linear(x, w, bias)
        if silu is not None:
            out = _silu_rows(out.reshape(-1, out.shape[-1]), silu).reshape(out.shape)
        return out


def _install_dense(linear: torch.nn.Module) -> bool:
    from ..inkling import glue_rdna

    w = getattr(linear, "weight", None)
    if (w is None or w.dim() != 2 or w.dtype not in (torch.bfloat16, torch.float16) or not w.is_contiguous()
            or not glue_rdna.gemv_16_shape(int(w.shape[1])) or getattr(linear, "bias", None) is not None):
        return False
    linear.quant_method = _HCDenseMethod(linear.quant_method)
    linear.hc_dense = True
    return True


def attach(model: torch.nn.Module) -> int:
    """Give every hyper-connection linear its decode path: the file's Q8_0 rows where they were stashed, else (another
    format in the file) its 16-bit weight through the 16-bit GEMV; returns how many linears."""
    q8, dense = enabled(), dense_enabled()
    if not q8 and not dense:
        _STASH.clear()
        return 0
    n = 0
    for name, mod in model.named_modules():
        if not (hasattr(mod, "input_mix_weight_up") and hasattr(mod, "hc_norm")):
            continue
        dev = mod.hc_norm.weight.device
        up = _STASH.pop(f"{name}.input_mix_weight_up.weight", None)
        down = _STASH.pop(f"{name}.input_mix_weight_down.weight", None)
        inject = _STASH.pop(f"{name}.block_inject_weight.weight", None)
        up_lin = mod.input_mix_weight_up
        if hasattr(up_lin, "weight"):
            if q8 and up is not None:
                n += _install(up_lin, [up], int(up_lin.weight.shape[0]), dev)
            elif dense:
                n += _install_dense(up_lin)
        merged = hasattr(mod, "input_mix_weight_down_block_inject")
        lin = mod.input_mix_weight_down_block_inject if merged else getattr(mod, "input_mix_weight_down", None)
        if lin is None or not hasattr(lin, "weight"):
            continue
        rows = [down, inject] if merged else [down]
        if q8 and all(r is not None for r in rows):
            ok = _install(lin, rows, int(lin.weight.shape[0]), dev)
        else:
            ok = dense and _install_dense(lin)
        n += int(ok)
        lowrank, hc_count = getattr(mod, "hc_lowrank", None), getattr(mod, "hc_count", None)
        if ok and lowrank and hc_count and os.getenv("KAILLM_QWEN4_HC_SILU_FUSED", "1") != "0":
            lin.hc_silu = (int(lowrank), int(hc_count))   # the mix's silu in this linear (runtime_patches)
    _STASH.clear()
    return n
