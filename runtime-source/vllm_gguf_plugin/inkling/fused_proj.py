# SPDX-License-Identifier: Apache-2.0
"""Fused same-input Humming projections for Inkling-2-Mini (exact & --trust-me-bro Q4).

Concatenates projections sharing the exact same input activation and compatible
Humming weight schema along the output-row (N) dimension at load time, deleting
the individual raw weights so VRAM shrinks (fewer 256-row padding blocks and
Stream-K lock buffers) while cutting kernel launches and activation traffic.
"""

from __future__ import annotations

import os

import torch
from torch import nn

from . import blackwell, chima_verifier


class FusedBF16Linear(nn.Module):
    """Exact concatenated BF16 linear for same-input unquantized GGUF projections (zero extra VRAM)."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (x.is_cuda and self.weight.dtype == torch.float16
                and (x.numel() // max(x.shape[-1], 1)) >= 16
                and not blackwell.has_tensor_cores(x.device)):
            return torch.nn.functional.linear(x.float(), self.weight.float()).to(torch.float16)
        xin = x if x.dtype == self.weight.dtype else x.to(self.weight.dtype)
        if (torch.version.hip and xin.is_cuda and xin.dim() == 2 and 1 <= xin.shape[0] <= 16
                and xin.shape[1] == 2304 and self.weight.dtype in (torch.bfloat16, torch.float16)
                and self.weight.shape[0] <= 1024 and _skinny_rdna(xin.device)):
            from .glue_cuda import skinny_bf16_gemv

            # AMD RDNA: the 2304-wide skinny GEMV (one workgroup a weight row, FP32 sums) instead of hipBLASLt's
            # split-K GEMV for decode-sized inputs (Inkling's rel_proj + sink_proj: 408 rows)
            return skinny_bf16_gemv(xin, self.weight)
        return torch.nn.functional.linear(xin, self.weight)


def _skinny_unquantized(mod) -> bool:
    """Give an unquantized BF16/FP16 vLLM linear ([N <= 1024, 2304], no bias) the skinny-GEMV method."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    qm = getattr(mod, "quant_method", None)
    w = getattr(mod, "weight", None)
    if (type(qm) is not UnquantizedLinearMethod or getattr(mod, "bias", None) is not None or w is None
            or w.dim() != 2 or w.shape[1] != 2304 or w.shape[0] > 1024 or not w.is_cuda
            or w.dtype not in (torch.bfloat16, torch.float16)):
        return False
    mod.quant_method = _SkinnyUnquantizedMethod()
    return True


def _make_skinny_method():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class SkinnyUnquantizedMethod(UnquantizedLinearMethod):
        """UnquantizedLinearMethod with decode-sized inputs (1-16 rows of 2304) through skinny_bf16_gemv."""

        def apply(self, layer, x, bias=None):
            if (bias is None and x.dim() == 2 and 1 <= x.shape[0] <= 16 and x.shape[1] == 2304
                    and x.dtype == layer.weight.dtype):
                from .glue_cuda import skinny_bf16_gemv

                return skinny_bf16_gemv(x, layer.weight)
            return super().apply(layer, x, bias)

    return SkinnyUnquantizedMethod


def _SkinnyUnquantizedMethod():
    global _SKINNY_METHOD_CLS
    if _SKINNY_METHOD_CLS is None:
        _SKINNY_METHOD_CLS = _make_skinny_method()
    return _SKINNY_METHOD_CLS()


_SKINNY_METHOD_CLS = None


def _skinny_rdna(device) -> bool:
    """FusedBF16Linear through skinny_bf16_gemv on AMD RDNA GPUs, unless KAILLM_INKLING_SKINNY_FUSED_RDNA=0."""
    return blackwell.is_rocm_rdna(device) and os.getenv("KAILLM_INKLING_SKINNY_FUSED_RDNA", "1") != "0"


class FusedGGUFLinear(nn.Module):
    """Exact concatenated same-type GGUF linear for same-input quantized projections (0-ULP on decode)."""

    def __init__(self, qweight: torch.Tensor, qtype: int):
        super().__init__()
        self.register_buffer("qweight", qweight)
        self.qtype = int(qtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from ..quantization import fused_mul_mat_gguf as fused_mul_mat_gguf_op

        # Pass 2-D activations untouched so id(x) hits _Q8_1_SHARED precomputed by decode_fused_rdna.
        if x.dim() == 2:
            return fused_mul_mat_gguf_op(x, self.qweight, self.qtype)
        out = fused_mul_mat_gguf_op(x.reshape(-1, x.shape[-1]), self.qweight, self.qtype)
        return out.reshape(*x.shape[:-1], out.shape[-1])

    def forward_rows(self, x: torch.Tensor, s0: int, s1: int) -> torch.Tensor:
        """One projection of the fused weight (its rows s0:s1, contiguous) for a 2-D input: the unfused layer's
        computation, with a contiguous result."""
        from ..quantization import fused_mul_mat_gguf as fused_mul_mat_gguf_op

        return fused_mul_mat_gguf_op(x, self.qweight[s0:s1], self.qtype)


class _T2HummingLinearMethod:
    """Drop-in quant_method replacing UnquantizedLinearMethod/UnquantizedEmbeddingMethod for --trust-me-bro BF16."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return layer._t2_humming(x, bias)


def _extract_bf16_weight(mod) -> tuple[torch.Tensor | None, str]:
    """Return (weight, kind) where kind in ('weight', 'qweight') if mod is a single-shard CUDA BF16/FP16 linear."""
    if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor):
        w = mod.weight
        if w.ndim == 2 and w.is_cuda and w.dtype in (torch.bfloat16, torch.float16):
            return w, "weight"
    qm = getattr(mod, "quant_method", None)
    if (qm is not None and hasattr(qm, "_materialize_gguf_parameters")
            and hasattr(mod, "qweight") and hasattr(mod, "qweight_type")):
        qm._materialize_gguf_parameters(mod)
        qw = mod.qweight
        if (qw.ndim == 2 and qw.is_cuda and qw.dtype in (torch.bfloat16, torch.float16)
                and len(getattr(qw, "shard_id", ())) <= 1
                and int(mod.qweight_type.weight_type) in (1, 30)):
            return qw, "qweight"
    return None, ""


def fuse_inkling_projections(model, device: torch.device) -> int:
    """Fuse compatible same-input Humming and BF16/FP16 attention projections across all Inkling layers."""
    if (
        os.environ.get("KAILLM_INKLING_FUSED_PROJ", "1") == "0"
        or device.type != "cuda"
        or not blackwell.enabled(device)
        or chima_verifier.active()
    ):
        return 0
    from ..quantization.humming import (
        SUPPORTED_QUANT_TYPES,
        humming_available,
        prepare_fused_gguf_humming,
        repack_gguf_for_humming,
    )

    use_humming = (
        humming_available()
        and torch.cuda.get_device_capability(device) >= (7, 5)
        and blackwell.has_tensor_cores(device)
        and (not blackwell.is_turing(device) or os.environ.get("KAILLM_TURING_HUMMING", "0") == "1")
    )
    if not use_humming and torch.cuda.get_device_capability(device) < (7, 5):
        return 0
    fuse_gguf = (not use_humming) and os.environ.get("KAILLM_INKLING_FUSED_GGUF", "1") != "0"
    if fuse_gguf:
        from ..quantization.linear import DEQUANT_TYPES, MMVQ_QUANT_TYPES, _NEW_TYPES
        gguf_fuse_types = MMVQ_QUANT_TYPES | DEQUANT_TYPES | _NEW_TYPES
    else:
        gguf_fuse_types = frozenset()

    tmb_level = blackwell.trust_me_bro_level()
    t2_quant_bf16 = use_humming and tmb_level >= 1 and os.environ.get("KAILLM_T2_Q4_DENSE", "1") != "0"
    t2_quant_lmhead = use_humming and tmb_level >= 1 and os.environ.get("KAILLM_T2_Q4_LMHEAD", "1") != "0"
    t2_lmhead_bits = int(os.environ.get("KAILLM_T2_BF16_LMHEAD_BITS", "4" if tmb_level >= 2 else "5"))

    total_fused = 0
    for layer in model.model.layers:
        a = layer.attn
        dtype = getattr(layer, "act_dtype", torch.bfloat16)
        if dtype not in (torch.bfloat16, torch.float16):
            continue
        if layer.swa and not layer.looped:
            # Non-looped SWA layers never receive loop messages -> inputs[0] == inputs[1] == inputs[2]
            groups = [(0, ("q_proj", "k_proj", "v_proj", "gate_proj", "rel_proj", "sink_proj"))]
        elif layer.swa:
            groups = [(0, ("q_proj", "gate_proj", "rel_proj", "sink_proj"))]
        else:
            groups = [
                (0, ("q_proj", "gate_proj", "rel_proj", "sink_proj")),
                (1, ("k_proj", "k_conv_proj")),
                (2, ("v_proj", "v_conv_proj")),
            ]

        fused_mods = nn.ModuleList()
        fused_entries = []  # list of (inp_idx, mod_idx, tuple[(name, start, end), ...])
        absorbed: set[str] = set()

        for inp_idx, names in groups:
            if len(names) < 2:
                continue
            buckets: dict = {}
            gguf_buckets: dict = {}
            bf16_items: list = []
            for nm in names:
                mod = getattr(a, nm, None)
                if mod is None or getattr(mod, "bias", None) is not None:
                    continue
                w_bf16, kind = _extract_bf16_weight(mod)
                if w_bf16 is not None:
                    bf16_items.append((nm, mod, w_bf16, kind))
                    continue
                if not use_humming and not fuse_gguf:
                    continue
                qm = getattr(mod, "quant_method", None)
                if qm is None or not hasattr(qm, "_materialize_gguf_parameters"):
                    continue
                if not hasattr(mod, "qweight") or not hasattr(mod, "qweight_type"):
                    continue
                qm._materialize_gguf_parameters(mod)
                qw = mod.qweight
                if qw.dtype != torch.uint8 or qw.ndim != 2 or not qw.is_cuda:
                    continue
                shard_ids = getattr(qw, "shard_id", ())
                if len(shard_ids) > 1:
                    continue
                qt = int(mod.qweight_type.weight_type)
                if use_humming:
                    if qt not in SUPPORTED_QUANT_TYPES:
                        continue
                    packed, eff_qt, a_quant = repack_gguf_for_humming(
                        qw, qt, prefix=getattr(mod, "prefix", "")
                    )
                    key = (packed.bits, packed.group_size, packed.zero_points is not None, packed.shape[1], a_quant)
                    buckets.setdefault(key, []).append((nm, mod, packed, eff_qt, a_quant))
                elif qt in gguf_fuse_types:
                    gguf_buckets.setdefault((qt, int(qw.shape[1])), []).append((nm, mod, qw))

            for key, items in buckets.items():
                if len(items) < 2:
                    continue
                try:
                    fused_lin = prepare_fused_gguf_humming(
                        [p for _, _, p, _, _ in items], items[0][3], dtype, device, a_quant=items[0][4]
                    )
                except ValueError:
                    if dtype == torch.float16:
                        continue
                    raise
                mod_idx = len(fused_mods)
                fused_mods.append(fused_lin)
                slices = []
                off = 0
                for nm, mod, packed, _, _ in items:
                    rows_i = packed.shape[0]
                    slices.append((nm, off, off + rows_i))
                    off += rows_i
                    absorbed.add(nm)
                    # Release raw GGUF storage and prevent duplicate Humming preparation
                    if hasattr(mod, "qweight"):
                        del mod.qweight
                    if hasattr(mod, "qweight_type"):
                        del mod.qweight_type
                    mod.quant_method = None
                fused_entries.append((inp_idx, mod_idx, tuple(slices)))
                total_fused += len(items)

            for (qt, _width), items in gguf_buckets.items():
                if len(items) < 2:
                    continue
                w_cat = torch.cat([qw.detach() for _, _, qw in items], dim=0).contiguous()
                slices = []
                off = 0
                for nm, mod, qw in items:
                    rows_i = int(qw.shape[0])
                    slices.append((nm, off, off + rows_i))
                    off += rows_i
                    absorbed.add(nm)
                    if hasattr(mod, "qweight"):
                        del mod.qweight
                    if hasattr(mod, "qweight_type"):
                        del mod.qweight_type
                    mod.quant_method = None
                mod_idx = len(fused_mods)
                fused_mods.append(FusedGGUFLinear(w_cat, qt))
                fused_entries.append((inp_idx, mod_idx, tuple(slices)))
                total_fused += len(items)

            if len(bf16_items) >= 2:
                w_cat = torch.cat([w.detach().to(dtype) for _, _, w, _ in bf16_items], dim=0).contiguous()
                slices = []
                off = 0
                for nm, mod, w, kind in bf16_items:
                    rows_i = int(w.shape[0])
                    slices.append((nm, off, off + rows_i))
                    off += rows_i
                    absorbed.add(nm)
                    if kind == "weight" and hasattr(mod, "weight"):
                        del mod.weight
                    if hasattr(mod, "qweight"):
                        del mod.qweight
                    if hasattr(mod, "qweight_type"):
                        del mod.qweight_type
                    mod.quant_method = None
                if t2_quant_bf16 and w_cat.shape[1] % 32 == 0:
                    from .dspark_quant import quantize_weight_to_humming
                    fused_lin = quantize_weight_to_humming(
                        w_cat, bits=4, group_size=32, dtype=dtype, a_quant="int8"
                    )
                    del w_cat
                else:
                    fused_lin = FusedBF16Linear(w_cat)
                mod_idx = len(fused_mods)
                fused_mods.append(fused_lin)
                fused_entries.append((inp_idx, mod_idx, tuple(slices)))
                total_fused += len(bf16_items)

        # --trust-me-bro: also quantize unquantized BF16 o_proj / standalone dense projections
        if t2_quant_bf16:
            from .dspark_quant import quantize_weight_to_humming
            for nm in ("o_proj", "k_proj", "v_proj"):
                if nm in absorbed:
                    continue
                mod = getattr(a, nm, None)
                if mod is None or getattr(mod, "bias", None) is not None:
                    continue
                w_bf16, kind = _extract_bf16_weight(mod)
                if w_bf16 is not None and w_bf16.shape[1] % 32 == 0:
                    w_b = w_bf16.detach()
                    if kind == "weight":
                        del mod.weight
                    else:
                        del mod.qweight
                    hlin = quantize_weight_to_humming(
                        w_b, bits=4, group_size=32, dtype=dtype, a_quant="int8"
                    ).humming
                    del w_b
                    if kind == "weight":
                        mod._t2_humming = hlin
                        mod.quant_method = _T2HummingLinearMethod()
                    else:
                        mod.gguf_humming = nn.ModuleList([hlin])
                    total_fused += 1

        if torch.version.hip and _skinny_rdna(device):
            # AMD RDNA: the attention's remaining BF16/FP16 linears (sink_proj, the conv projections) through the
            # 2304-wide skinny GEMV for decode-sized inputs instead of the generic split-K GEMV
            for nm in ("q_proj", "k_proj", "v_proj", "gate_proj", "rel_proj", "sink_proj", "k_conv_proj", "v_conv_proj"):
                mod = getattr(a, nm, None)
                if mod is not None and nm not in absorbed:
                    _skinny_unquantized(mod)

        if fused_entries:
            a._fused_projs = fused_mods
            all_names = (
                ("q_proj", "k_proj", "v_proj", "gate_proj", "rel_proj", "sink_proj")
                if layer.swa
                else ("q_proj", "k_proj", "v_proj", "gate_proj", "rel_proj", "sink_proj", "k_conv_proj", "v_conv_proj")
            )
            inp_map = {
                "q_proj": 0, "gate_proj": 0, "rel_proj": 0, "sink_proj": 0,
                "k_proj": 1, "k_conv_proj": 1,
                "v_proj": 2, "v_conv_proj": 2,
            }
            unfused_entries = [
                (inp_map[nm], nm) for nm in all_names if nm not in absorbed
            ]
            a._fused_plan = (tuple(fused_entries), tuple(unfused_entries))

    # --trust-me-bro: quantize unquantized BF16 lm_head -> uint5 + int8
    if t2_quant_lmhead:
        lm = getattr(model, "lm_head", None)
        emb = getattr(model.model, "embed_tokens", None)
        emb_ptr = emb.weight.data_ptr() if (emb is not None and hasattr(emb, "weight") and isinstance(emb.weight, torch.Tensor)) else -1
        if lm is not None and not getattr(lm, "_gguf_keep_embedding_weight", False):
            w_bf16, kind = _extract_bf16_weight(lm)
            if w_bf16 is not None and w_bf16.data_ptr() != emb_ptr and w_bf16.shape[1] % 32 == 0:
                from .dspark_quant import quantize_weight_to_humming
                w_b = w_bf16.detach()
                if kind == "weight":
                    del lm.weight
                else:
                    del lm.qweight
                hlin = quantize_weight_to_humming(
                    w_b, bits=t2_lmhead_bits, group_size=32, dtype=torch.bfloat16, a_quant="int8"
                ).humming
                del w_b
                if kind == "weight":
                    lm._t2_humming = hlin
                    lm.quant_method = _T2HummingLinearMethod()
                else:
                    lm.gguf_humming = nn.ModuleList([hlin])
                total_fused += 1

    if total_fused > 0:
        torch.cuda.empty_cache()
    return total_fused


_STREAMS: dict = {}


def _get_streams(device: torch.device, n: int) -> tuple[torch.cuda.Stream, ...]:
    key = (device.index, n)
    st = _STREAMS.get(key)
    if st is None:
        st = _STREAMS[key] = tuple(torch.cuda.Stream(device=device) for _ in range(n))
    return st


def run_fused_projections(layer, inputs, lin_fn, lin_dynamic_fn, use_streams: bool) -> dict[str, torch.Tensor]:
    """Execute fused + remaining attention projections; uses parallel streams only when >=2 independent ops exist."""
    a = layer.attn
    fused_entries, unfused_entries = a._fused_plan
    fused_mods = a._fused_projs
    out: dict[str, torch.Tensor] = {}

    # Build lightweight task list
    n_tasks = len(fused_entries) + len(unfused_entries)
    if not use_streams or n_tasks <= 1 or torch.version.hip:
        for inp_idx, mod_idx, slices in fused_entries:
            x_in, fm = inputs[inp_idx], fused_mods[mod_idx]
            if isinstance(fm, FusedGGUFLinear) and x_in.dim() == 2 and 2 <= x_in.shape[0] <= 8:
                # column slices of a several-row result are not contiguous and their consumers copy them; each
                # projection's own rows of the fused weight give the same bits without the copies
                for nm, s0, s1 in slices:
                    out[nm] = fm.forward_rows(x_in, s0, s1)
                continue
            y = fm(x_in)
            for nm, s0, s1 in slices:
                out[nm] = y[:, s0:s1]
        for inp_idx, nm in unfused_entries:
            mod = getattr(a, nm)
            if nm in ("k_conv_proj", "v_conv_proj"):
                out[nm] = lin_dynamic_fn(mod, inputs[inp_idx])
            else:
                out[nm] = lin_fn(mod, inputs[inp_idx])
        return out

    # Multi-stream execution for decode when >= 2 independent projections remain (task 0 runs on main stream!)
    dev = inputs[0].device
    main = torch.cuda.current_stream(dev)
    n_side = min(3, n_tasks - 1)
    side_streams = _get_streams(dev, n_side)
    for st in side_streams:
        st.wait_stream(main)

    # Launch fused (largest) first on main stream, remaining round-robin across side streams
    t_idx = 0
    for inp_idx, mod_idx, slices in fused_entries:
        st = main if t_idx == 0 else side_streams[(t_idx - 1) % n_side]
        t_idx += 1
        with torch.cuda.stream(st):
            x_in = inputs[inp_idx]
            if st is not main:
                x_in.record_stream(st)
            y = fused_mods[mod_idx](x_in)
            if st is not main:
                y.record_stream(main)
            for nm, s0, s1 in slices:
                out[nm] = y[:, s0:s1]
    for inp_idx, nm in unfused_entries:
        st = main if t_idx == 0 else side_streams[(t_idx - 1) % n_side]
        t_idx += 1
        mod = getattr(a, nm)
        with torch.cuda.stream(st):
            x_in = inputs[inp_idx]
            if st is not main:
                x_in.record_stream(st)
            if nm in ("k_conv_proj", "v_conv_proj"):
                y = lin_dynamic_fn(mod, x_in)
            else:
                y = lin_fn(mod, x_in)
            if st is not main:
                y.record_stream(main)
            out[nm] = y

    for st in side_streams:
        main.wait_stream(st)
    return out
