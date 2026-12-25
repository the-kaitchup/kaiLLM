# SPDX-License-Identifier: Apache-2.0
"""vLLM QuantizationConfig, LinearMethod, LMHeadMethod, and FusedMoEMethod for native EXL3."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, Any
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture as _exl3_eager_break
except ImportError:
    def _exl3_eager_break(fn):
        return fn

_EXL3_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _extract_exl3_layer_idx(prefix: str | None) -> int | None:
    if not prefix:
        return None
    m = _EXL3_LAYER_RE.search(prefix)
    return int(m.group(1)) if m is not None else None

from .cuda_ops import (
    exl3_linear,
    exl3_linear_cached_bf16,
    exl3_linear_multi,
    exl3_moe_decode_fused,
    exl3_moe_prefill_batched,
    exl3_moe_proj,
    exl3_reconstruct_bf16,
)
from .format import (
    EXL3LayerSpec,
    EXL3ModelIndex,
    unpack_bitfield_signs,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationMethods


def _align_down_128(v: int) -> int:
    return (v // 128) * 128


def _align_up_128(v: int) -> int:
    return ((v + 127) // 128) * 128


class PackedEXL3Part(nn.Module):
    """One EXL3-quantized projection (or TP-sliced sub-projection) resident on device."""

    def __init__(
        self,
        trellis: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        k_half2: int,
        codebook: int,
        *,
        in_features: int,
        out_features: int,
        in_pad_offset: int = 0,
        out_trim_offset: int = 0,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("suh", suh.to(torch.float16).contiguous())
        self.register_buffer("svh", svh.to(torch.float16).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        self.k_half2 = int(k_half2)
        self.codebook = int(codebook)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.in_pad_offset = int(in_pad_offset)
        self.out_trim_offset = int(out_trim_offset)
        self._n_pad = int(trellis.shape[1]) * 16
        if (
            os.getenv("KAILLM_EXL3_CACHE_BF16", "0").strip().lower() in ("1", "true", "yes", "on")
            and trellis.is_cuda
        ):
            self.register_buffer("w_bf16", exl3_reconstruct_bf16(trellis, self.k_half2, self.codebook))
            self.register_buffer("trellis", None)
        else:
            self.register_buffer("w_bf16", None)
            self.register_buffer("trellis", trellis.contiguous())

    def forward(self, x: torch.Tensor, extra_bias: torch.Tensor | None = None) -> torch.Tensor:
        inp = x
        if self.in_pad_offset > 0:
            inp = F.pad(inp, (self.in_pad_offset, 0))
        dev = inp.device
        suh = self.suh.to(dev, non_blocking=self.suh.is_pinned()) if self.suh.device != dev else self.suh
        svh = self.svh.to(dev, non_blocking=self.svh.is_pinned()) if self.svh.device != dev else self.svh
        local_bias = (
            self.bias.to(dev, non_blocking=self.bias.is_pinned())
            if (self.bias is not None and self.bias.device != dev)
            else self.bias
        )
        n_pad = self._n_pad
        need_cols = self.out_trim_offset + self.out_features
        valid_cols = min(need_cols, n_pad)
        if self.w_bf16 is not None:
            y = exl3_linear_cached_bf16(
                inp,
                self.w_bf16,
                suh,
                svh,
                out_features=valid_cols,
                bias=local_bias if (self.out_trim_offset == 0 and valid_cols == need_cols) else None,
            )
        else:
            trellis = self.trellis.to(dev, non_blocking=self.trellis.is_pinned()) if self.trellis.device != dev else self.trellis
            y = exl3_linear(
                inp,
                trellis,
                suh,
                svh,
                self.k_half2,
                self.codebook,
                out_features=valid_cols,
                bias=local_bias if (self.out_trim_offset == 0 and valid_cols == need_cols) else None,
            )
        if valid_cols < need_cols:
            y = F.pad(y, (0, need_cols - valid_cols))
        if self.out_trim_offset > 0 or valid_cols < need_cols:
            y = y[..., self.out_trim_offset : self.out_trim_offset + self.out_features].contiguous()
            if local_bias is not None:
                b_len = int(local_bias.shape[0])
                if b_len == y.shape[-1]:
                    y = y + local_bias.to(y.dtype)
                else:
                    y[..., :b_len] = y[..., :b_len] + local_bias.to(y.dtype)
        if extra_bias is not None:
            y = y + extra_bias.to(y.dtype)
        return y


def _load_exl3_part_from_handles(
    handles: dict[str, Any],
    spec: EXL3LayerSpec,
    device: torch.device,
    *,
    in_start: int = 0,
    in_size: int | None = None,
    out_start: int = 0,
    out_size: int | None = None,
) -> PackedEXL3Part:
    """Load one EXL3 projection (with optional exact 128-aligned TP slicing) onto `device`."""
    full_in = spec.in_padded
    full_out = spec.out_padded
    eff_in = full_in if in_size is None else int(in_size)
    eff_out = full_out if out_size is None else int(out_size)

    k_blk0 = _align_down_128(in_start)
    k_blk1 = min(full_in, _align_up_128(in_start + eff_in))
    n_blk0 = _align_down_128(out_start)
    n_blk1 = min(full_out, _align_up_128(out_start + eff_out))

    tk0, tk1 = k_blk0 // 16, k_blk1 // 16
    tn0, tn1 = n_blk0 // 16, n_blk1 // 16

    t_full = handles[spec.trellis_file].get_tensor(f"{spec.prefix}.trellis")
    if tk0 == 0 and tk1 == spec.tk and tn0 == 0 and tn1 == spec.tn:
        trellis = t_full.to(device=device)
    else:
        trellis = t_full[tk0:tk1, tn0:tn1, :].contiguous().to(device=device)
    del t_full

    su_raw = handles[spec.su_file].get_tensor(spec.su_key)
    suh_full = unpack_bitfield_signs(su_raw) if spec.su_is_packed else su_raw.to(torch.float16)
    suh = suh_full[k_blk0:k_blk1].contiguous().to(device=device)
    del su_raw, suh_full

    sv_raw = handles[spec.sv_file].get_tensor(spec.sv_key)
    svh_full = unpack_bitfield_signs(sv_raw) if spec.sv_is_packed else sv_raw.to(torch.float16)
    svh = svh_full[n_blk0:n_blk1].contiguous().to(device=device)
    del sv_raw, svh_full

    bias = None
    if spec.bias_key and spec.bias_file:
        b_full = handles[spec.bias_file].get_tensor(spec.bias_key)
        b_end = min(b_full.shape[0], out_start + eff_out)
        if out_start < b_end:
            bias = b_full[out_start:b_end].contiguous().to(device=device)
        del b_full

    return PackedEXL3Part(
        trellis=trellis,
        suh=suh,
        svh=svh,
        k_half2=spec.k_half2,
        codebook=spec.codebook,
        in_features=eff_in,
        out_features=eff_out,
        in_pad_offset=in_start - k_blk0,
        out_trim_offset=out_start - n_blk0,
        bias=bias,
    )


class UnquantizedEXL3Part(nn.Module):
    """Unquantized dense sub-projection inside a mixed EXL3 + BF16 fused linear
    (e.g. EXL3-KFC Qwen4 MTP `qkv_proj` where `q/k/v_proj` are EXL3 and `indexer.index_qk_proj` is BF16)."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        self.out_features = int(weight.shape[0])
        self.in_features = int(weight.shape[1])

    def forward(self, x: torch.Tensor, extra_bias: torch.Tensor | None = None) -> torch.Tensor:
        dev = x.device
        w = self.weight.to(dev, non_blocking=self.weight.is_pinned()) if self.weight.device != dev else self.weight
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        b = self.bias
        if b is not None:
            if b.device != dev:
                b = b.to(dev, non_blocking=b.is_pinned())
            if b.dtype != x.dtype:
                b = b.to(x.dtype)
        y = F.linear(x, w, b)
        if extra_bias is not None:
            y = y + extra_bias.to(y.dtype)
        return y


class _UnquantizedPartSpec:
    """Lightweight reference to a BF16/FP16 sub-projection paired with EXL3 sub-projections."""

    __slots__ = ("prefix", "weight_key", "weight_file", "bias_key", "bias_file")

    def __init__(
        self,
        prefix: str,
        weight_key: str,
        weight_file: str,
        bias_key: str | None = None,
        bias_file: str | None = None,
    ) -> None:
        self.prefix = prefix
        self.weight_key = weight_key
        self.weight_file = weight_file
        self.bias_key = bias_key
        self.bias_file = bias_file


def _load_unquantized_part_from_handles(
    handles: dict[str, Any],
    spec: _UnquantizedPartSpec,
    device: torch.device,
    *,
    in_start: int = 0,
    in_size: int | None = None,
    out_start: int = 0,
    out_size: int | None = None,
) -> UnquantizedEXL3Part:
    w_full = handles[spec.weight_file].get_tensor(spec.weight_key)
    in_end = w_full.shape[1] if in_size is None else min(w_full.shape[1], in_start + int(in_size))
    out_end = w_full.shape[0] if out_size is None else min(w_full.shape[0], out_start + int(out_size))
    w = w_full[out_start:out_end, in_start:in_end].contiguous().to(device=device)
    del w_full
    bias = None
    if spec.bias_key and spec.bias_file:
        b_full = handles[spec.bias_file].get_tensor(spec.bias_key)
        b_end = min(b_full.shape[0], out_end)
        if out_start < b_end:
            bias = b_full[out_start:b_end].contiguous().to(device=device)
        del b_full
    return UnquantizedEXL3Part(w, bias=bias)


def _rewrite_mtp_layer_prefix(prefix: str, mtp_layer_offset: int) -> list[str]:
    """Generate candidate checkpoint prefixes for MTP draft layers indexed at `num_layers + i`."""
    cands = [prefix]
    if mtp_layer_offset > 0:
        m = _EXL3_LAYER_RE.search(prefix)
        if m is not None:
            idx = int(m.group(1))
            if idx >= mtp_layer_offset:
                local_idx = idx - mtp_layer_offset
                rewritten = prefix[: m.start(1)] + str(local_idx) + prefix[m.end(1) :]
                if rewritten not in cands:
                    cands.append(rewritten)
                # vLLM Qwen4ExpMTP uses `mtp.layers.<40+i>` while checkpoint uses `mtp.layers.<i>`
                if not rewritten.startswith("mtp.") and ".layers." in rewritten:
                    mtp_alt = "mtp." + rewritten.split(".", 1)[1]
                    if mtp_alt not in cands:
                        cands.append(mtp_alt)
    return cands


def _resolve_packed_subprefixes(
    prefix: str,
    index: EXL3ModelIndex,
    packed_mapping: dict[str, list[str]],
    *,
    mtp_layer_offset: int = 0,
) -> list[EXL3LayerSpec | _UnquantizedPartSpec] | None:
    """Resolve a vLLM layer prefix (e.g. `...qkv_proj` or `...o_proj`) to EXL3LayerSpecs."""
    mapping = dict(packed_mapping or {})
    mapping.setdefault("qkv_proj", ["q_proj", "k_proj", "v_proj"])
    mapping.setdefault("gate_up_proj", ["gate_proj", "up_proj"])

    for cand_prefix in _rewrite_mtp_layer_prefix(prefix, mtp_layer_offset):
        if cand_prefix in index.layers:
            return [index.layers[cand_prefix]]
        for fused_name, sub_names in mapping.items():
            if cand_prefix.endswith(f".{fused_name}") or cand_prefix == fused_name:
                base = cand_prefix[: -len(fused_name)]
                resolved: list[EXL3LayerSpec | _UnquantizedPartSpec] = []
                has_exl3 = False
                ok = True
                for sub in sub_names:
                    sub_prefix = f"{base}{sub}"
                    spec = index.layers.get(sub_prefix)
                    if spec is not None:
                        resolved.append(spec)
                        has_exl3 = True
                    else:
                        w_key = f"{sub_prefix}.weight"
                        w_file = index.non_exl3_keys.get(w_key)
                        if w_file is not None:
                            b_key = f"{sub_prefix}.bias" if f"{sub_prefix}.bias" in index.non_exl3_keys else None
                            b_file = index.non_exl3_keys.get(b_key) if b_key else None
                            resolved.append(_UnquantizedPartSpec(sub_prefix, w_key, w_file, b_key, b_file))
                        else:
                            ok = False
                            break
                if ok and has_exl3 and len(resolved) == len(sub_names):
                    return resolved
    return None


def _resolve_moe_expert_specs(
    prefix: str,
    num_experts: int,
    index: EXL3ModelIndex,
    *,
    mtp_layer_offset: int = 0,
) -> tuple[list[EXL3LayerSpec], list[EXL3LayerSpec], list[EXL3LayerSpec]] | None:
    """Resolve `RoutedExperts` prefix to per-expert (gate, up, down) EXL3LayerSpec lists."""
    # Common vLLM MoE prefixes:
    #   model.layers.0.mlp.experts  -> model.layers.0.mlp.experts.{e}.{gate,up,down}_proj
    #   model.layers.0.mlp          -> model.layers.0.mlp.experts.{e}.{gate,up,down}_proj
    candidates: list[str] = []
    for p in _rewrite_mtp_layer_prefix(prefix, mtp_layer_offset):
        candidates.append(p)
        if not p.endswith(".experts"):
            candidates.append(f"{p}.experts")
        if p.endswith(".experts.experts"):
            candidates.append(p[: -len(".experts")])

    for base in candidates:
        gates: list[EXL3LayerSpec] = []
        ups: list[EXL3LayerSpec] = []
        downs: list[EXL3LayerSpec] = []
        ok = True
        for e in range(num_experts):
            g = index.layers.get(f"{base}.{e}.gate_proj") or index.layers.get(f"{base}.{e}.w1")
            u = index.layers.get(f"{base}.{e}.up_proj") or index.layers.get(f"{base}.{e}.w3")
            d = index.layers.get(f"{base}.{e}.down_proj") or index.layers.get(f"{base}.{e}.w2")
            if g is None or u is None or d is None:
                ok = False
                break
            gates.append(g)
            ups.append(u)
            downs.append(d)
        if ok and len(gates) == num_experts:
            return gates, ups, downs
    return None


try:
    from vllm.model_executor.layers.fused_moe import (
        FusedMoEConfig,
        FusedMoEMethodBase,
        FusedMoEQuantConfig,
        RoutedExperts,
    )
    from vllm.model_executor.layers.linear import (
        LinearBase,
        LinearMethodBase,
        RowParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
        QuantizeMethodBase,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )
    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False
    QuantizationConfig = object  # type: ignore[assignment,misc]
    LinearMethodBase = object  # type: ignore[assignment,misc]
    FusedMoEMethodBase = object  # type: ignore[assignment,misc]
    QuantizeMethodBase = object  # type: ignore[assignment,misc]
    FusedMoEConfig = Any  # type: ignore[assignment,misc]
    FusedMoEQuantConfig = Any  # type: ignore[assignment,misc]
    RoutedExperts = Any  # type: ignore[assignment,misc]


class EXL3LinearMethod(LinearMethodBase):
    """Linear method executing native EXL3 projections (single or fused QKV/gate_up)."""

    def __init__(self, quant_config: "EXL3Config", specs: list[EXL3LayerSpec], prefix: str = "") -> None:
        self.quant_config = quant_config
        self.specs = specs
        self.prefix = prefix

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del extra_weight_attrs
        self.params_dtype = params_dtype
        handles = self.quant_config.exl3_handles
        if handles is None:
            raise RuntimeError("EXL3 safetensors handles not initialized; use --load-format exl3")

        device = torch.device(self.quant_config.exl3_device or ("cuda" if torch.cuda.is_available() else "cpu"))
        layer_idx = _extract_exl3_layer_idx(self.prefix)
        offload_dense = getattr(self.quant_config, "exl3_offload_dense_layers", None) or ()
        cpu_offload = layer_idx is not None and layer_idx in offload_dense
        load_device = torch.device("cpu") if cpu_offload else device
        tp_rank = int(getattr(layer, "tp_rank", 0) or 0)
        tp_size = int(getattr(layer, "tp_size", 1) or 1)
        is_row_parallel = _HAS_VLLM and isinstance(layer, RowParallelLinear)

        parts: list[PackedEXL3Part] = []
        if len(self.specs) == 1:
            spec = self.specs[0]
            out_part = sum(output_partition_sizes)
            if is_row_parallel and tp_size > 1:
                in_start = tp_rank * input_size_per_partition
                part = _load_exl3_part_from_handles(
                    handles, spec, load_device,
                    in_start=in_start, in_size=input_size_per_partition,
                    out_start=0, out_size=out_part,
                )
                if tp_rank > 0 and part.bias is not None:
                    part.bias = None
            elif tp_size > 1 and out_part < output_size:
                out_start = tp_rank * out_part
                part = _load_exl3_part_from_handles(
                    handles, spec, load_device,
                    in_start=0, in_size=input_size_per_partition,
                    out_start=out_start, out_size=out_part,
                )
            else:
                part = _load_exl3_part_from_handles(
                    handles, spec, load_device,
                    in_start=0, in_size=input_size_per_partition,
                    out_start=0, out_size=out_part,
                )
            parts.append(part)
        else:
            eff_specs = list(self.specs)
            # Qwen4ExpQSAAttention first creates a 3-partition QKVParallelLinear before
            # replacing it with 4-partition Qwen4ExpQSAQKVIndexerLinear (same prefix).
            if len(eff_specs) == 4 and len(output_partition_sizes) == 3:
                eff_specs = eff_specs[:3]
            if len(eff_specs) == 3 and len(output_partition_sizes) == 4 and self.prefix.endswith(".qkv_proj"):
                idx_obj = self.quant_config.exl3_index
                mtp_off = int(getattr(self.quant_config, "_qwen4_mtp_layer_offset", 0) or 0)
                if idx_obj is not None:
                    for cp in _rewrite_mtp_layer_prefix(self.prefix, mtp_off):
                        if cp.endswith(".qkv_proj"):
                            sub_p = cp[: -len("qkv_proj")] + "indexer.index_qk_proj"
                            s4 = idx_obj.layers.get(sub_p)
                            if s4 is not None:
                                eff_specs.append(s4)
                                break
                            wk = f"{sub_p}.weight"
                            wf = idx_obj.non_exl3_keys.get(wk)
                            if wf is not None:
                                bk = f"{sub_p}.bias" if f"{sub_p}.bias" in idx_obj.non_exl3_keys else None
                                bf = idx_obj.non_exl3_keys.get(bk) if bk else None
                                eff_specs.append(_UnquantizedPartSpec(sub_p, wk, wf, bk, bf))
                                break

            # GatedDeltaNet `in_proj_qkvz`: 2 checkpoint specs (`in_proj_qkv`, `in_proj_z`)
            # backing 4 logical partitions `[q, k, v, z]`.
            if (
                len(eff_specs) == 2
                and len(output_partition_sizes) == 4
                and self.prefix.endswith("in_proj_qkvz")
            ):
                p0, p1, p2, p3 = (int(v) for v in output_partition_sizes)
                if tp_size <= 1:
                    parts.append(
                        _load_exl3_part_from_handles(
                            handles, eff_specs[0], load_device,
                            in_start=0, in_size=input_size_per_partition,
                            out_start=0, out_size=p0 + p1 + p2,
                        )
                    )
                    parts.append(
                        _load_exl3_part_from_handles(
                            handles, eff_specs[1], load_device,
                            in_start=0, in_size=input_size_per_partition,
                            out_start=0, out_size=p3,
                        )
                    )
                else:
                    # Each of Q, K, V lives contiguously inside `in_proj_qkv` (`[Q_all; K_all; V_all]`).
                    full_q = p0 * tp_size
                    full_k = p1 * tp_size
                    for sub_base, sub_part in ((0, p0), (full_q, p1), (full_q + full_k, p2)):
                        parts.append(
                            _load_exl3_part_from_handles(
                                handles, eff_specs[0], load_device,
                                in_start=0, in_size=input_size_per_partition,
                                out_start=sub_base + tp_rank * sub_part, out_size=sub_part,
                            )
                        )
                    parts.append(
                        _load_exl3_part_from_handles(
                            handles, eff_specs[1], load_device,
                            in_start=0, in_size=input_size_per_partition,
                            out_start=tp_rank * p3, out_size=p3,
                        )
                    )
            else:
                if len(eff_specs) != len(output_partition_sizes):
                    raise ValueError(
                        f"EXL3 fused shard count ({len(eff_specs)}) != output_partition_sizes ({output_partition_sizes})"
                    )
                kv_replicas = int(getattr(layer, "num_kv_head_replicas", 1) or 1)
                is_qsa_qkv_idx = len(eff_specs) == 4 and self.prefix.endswith("qkv_proj")
                for idx_s, (spec, out_part) in enumerate(zip(eff_specs, output_partition_sizes)):
                    # QKVParallelLinear replicates K/V heads when total_num_kv_heads < tp_size;
                    # Qwen4ExpQSAQKVIndexerLinear replicates shard 3 (index_qk_proj) across all TP ranks.
                    if tp_size > 1:
                        if is_qsa_qkv_idx and idx_s == 3:
                            out_start = 0
                        elif kv_replicas > 1 and len(eff_specs) in (3, 4) and idx_s in (1, 2):
                            out_start = (tp_rank // kv_replicas) * out_part
                        else:
                            out_start = tp_rank * out_part
                    else:
                        out_start = 0
                    if isinstance(spec, _UnquantizedPartSpec):
                        part = _load_unquantized_part_from_handles(
                            handles, spec, load_device,
                            in_start=0, in_size=input_size_per_partition,
                            out_start=out_start, out_size=out_part,
                        )
                        consumed = getattr(self.quant_config, "exl3_consumed_unquant_keys", None)
                        if isinstance(consumed, set):
                            consumed.add(spec.weight_key)
                            if spec.bias_key:
                                consumed.add(spec.bias_key)
                    else:
                        part = _load_exl3_part_from_handles(
                            handles, spec, load_device,
                            in_start=0, in_size=input_size_per_partition,
                            out_start=out_start, out_size=out_part,
                        )
                    parts.append(part)

        layer.exl3_parts = nn.ModuleList(parts)
        layer.exl3_out_sizes = [p.out_features for p in parts]
        layer.exl3_cpu_offload = bool(cpu_offload)
        all_exl3_parts = all(isinstance(p, PackedEXL3Part) and p.w_bf16 is None for p in parts)
        layer.exl3_can_fast_multi = (
            not cpu_offload
            and all_exl3_parts
            and 1 < len(parts) <= 3
            and all(
                p.in_pad_offset == 0
                and p.out_trim_offset == 0
                and p.bias is None
                and p.out_features <= int(p.trellis.shape[1]) * 16
                for p in parts
            )
        )
        layer.exl3_shared_suh = (
            layer.exl3_can_fast_multi
            and all(
                p.suh.shape == parts[0].suh.shape and bool(torch.equal(p.suh, parts[0].suh))
                for p in parts[1:]
            )
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "exl3_cpu_offload", False) and x.is_cuda:
            return _exl3_linear_cpu_offload_apply(layer, x, bias)
        parts = layer.exl3_parts
        if len(parts) == 1:
            return parts[0](x, extra_bias=bias)
        if getattr(layer, "exl3_can_fast_multi", False) and x.is_cuda:
            y = exl3_linear_multi(
                x,
                [p.trellis for p in parts],
                [p.suh for p in parts],
                [p.svh for p in parts],
                [p.k_half2 for p in parts],
                [p.codebook for p in parts],
                [p.out_features for p in parts],
                shared_suh=bool(getattr(layer, "exl3_shared_suh", False)),
            )
            if bias is not None:
                y = y + bias.to(y.dtype)
            return y
        outs = [p(x) for p in parts]
        y = torch.cat(outs, dim=-1)
        if bias is not None:
            y = y + bias.to(y.dtype)
        return y


@_exl3_eager_break
def _exl3_linear_cpu_offload_apply(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    parts = layer.exl3_parts
    if len(parts) == 1:
        return parts[0](x, extra_bias=bias)
    outs = [p(x) for p in parts]
    y = torch.cat(outs, dim=-1)
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y


class EXL3LMHeadMethod(EXL3LinearMethod):
    """EXL3 method for quantized `ParallelLMHead` (untied output vocabulary head)."""

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("EXL3 input embeddings are kept unquantized (BF16/FP16)")

    def tie_weights(self, layer: torch.nn.Module, embed_tokens: Any):
        del layer
        return embed_tokens


class EXL3MoEMethod(FusedMoEMethodBase):
    """Native EXL3 routed MoE method (CUDA-graph safe decode + grouped GEMM prefill)."""

    def __init__(
        self,
        quant_config: "EXL3Config",
        moe: FusedMoEConfig,
        expert_specs: tuple[list[EXL3LayerSpec], list[EXL3LayerSpec], list[EXL3LayerSpec]],
        prefix: str = "",
    ) -> None:
        if _HAS_VLLM:
            super().__init__(moe)
        self.quant_config = quant_config
        self.gate_specs, self.up_specs, self.down_specs = expert_specs
        self.prefix = prefix

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del params_dtype, extra_weight_attrs
        handles = self.quant_config.exl3_handles
        if handles is None:
            raise RuntimeError("EXL3 safetensors handles not initialized; use --load-format exl3")

        device = torch.device(self.quant_config.exl3_device or ("cuda" if torch.cuda.is_available() else "cpu"))
        layer_idx = _extract_exl3_layer_idx(self.prefix)
        offload_moe = getattr(self.quant_config, "exl3_offload_moe_layers", None) or ()
        cpu_offload = layer_idx is not None and layer_idx in offload_moe
        load_device = torch.device("cpu") if cpu_offload else device
        tp_rank = int(getattr(self.moe, "tp_rank", 0) or 0) if hasattr(self, "moe") else 0
        tp_size = int(getattr(self.moe, "tp_size", 1) or 1) if hasattr(self, "moe") else 1

        inter_start = tp_rank * intermediate_size_per_partition if tp_size > 1 else 0

        gates: list[PackedEXL3Part] = []
        ups: list[PackedEXL3Part] = []
        downs: list[PackedEXL3Part] = []

        for e in range(num_experts):
            gates.append(
                _load_exl3_part_from_handles(
                    handles, self.gate_specs[e], load_device,
                    in_start=0, in_size=hidden_size,
                    out_start=inter_start, out_size=intermediate_size_per_partition,
                )
            )
            ups.append(
                _load_exl3_part_from_handles(
                    handles, self.up_specs[e], load_device,
                    in_start=0, in_size=hidden_size,
                    out_start=inter_start, out_size=intermediate_size_per_partition,
                )
            )
            downs.append(
                _load_exl3_part_from_handles(
                    handles, self.down_specs[e], load_device,
                    in_start=inter_start, in_size=intermediate_size_per_partition,
                    out_start=0, out_size=hidden_size,
                )
            )

        layer.exl3_gates = nn.ModuleList(gates)
        layer.exl3_ups = nn.ModuleList(ups)
        layer.exl3_downs = nn.ModuleList(downs)
        layer.exl3_hidden_size = int(hidden_size)
        layer.exl3_inter_size = int(intermediate_size_per_partition)
        layer.exl3_num_experts = int(num_experts)
        layer.exl3_cpu_offload = bool(cpu_offload)

        # Build device pointer tables for zero-sync CUDA-graph decode (GPU-resident layers only)
        def _build_tables(mod_list: list[PackedEXL3Part], prefix_name: str) -> None:
            layer.register_buffer(
                f"{prefix_name}_trellis_ptrs",
                torch.tensor([m.trellis.data_ptr() for m in mod_list], dtype=torch.int64, device=device),
                persistent=False,
            )
            layer.register_buffer(
                f"{prefix_name}_suh_ptrs",
                torch.tensor([m.suh.data_ptr() for m in mod_list], dtype=torch.int64, device=device),
                persistent=False,
            )
            layer.register_buffer(
                f"{prefix_name}_svh_ptrs",
                torch.tensor([m.svh.data_ptr() for m in mod_list], dtype=torch.int64, device=device),
                persistent=False,
            )
            layer.register_buffer(
                f"{prefix_name}_k_half2",
                torch.tensor([m.k_half2 for m in mod_list], dtype=torch.int32, device=device),
                persistent=False,
            )
            layer.register_buffer(
                f"{prefix_name}_cb",
                torch.tensor([m.codebook for m in mod_list], dtype=torch.int32, device=device),
                persistent=False,
            )

        if not cpu_offload:
            _build_tables(gates, "exl3_g")
            _build_tables(ups, "exl3_u")
            _build_tables(downs, "exl3_d")
        layer.exl3_gu_tk = int(gates[0].trellis.shape[0])
        layer.exl3_gu_tn = int(gates[0].trellis.shape[1])
        layer.exl3_d_tk = int(downs[0].trellis.shape[0])
        layer.exl3_d_tn = int(downs[0].trellis.shape[1])
        layer.exl3_uniform_cb_g = gates[0].codebook if all(m.codebook == gates[0].codebook for m in gates) else -1
        layer.exl3_uniform_cb_u = ups[0].codebook if all(m.codebook == ups[0].codebook for m in ups) else -1
        layer.exl3_uniform_cb_d = downs[0].codebook if all(m.codebook == downs[0].codebook for m in downs) else -1
        layer.exl3_has_offset = any(
            m.in_pad_offset > 0 or m.out_trim_offset > 0 for m in (*gates, *ups, *downs)
        )
        layer.exl3_uniform_shapes = (
            layer.exl3_gu_tn == layer.exl3_d_tk
            and all(int(m.trellis.shape[0]) == layer.exl3_gu_tk and int(m.trellis.shape[1]) == layer.exl3_gu_tn for m in (*gates, *ups))
            and all(int(m.trellis.shape[0]) == layer.exl3_d_tk and int(m.trellis.shape[1]) == layer.exl3_d_tn for m in downs)
        )
        _EXL3_MOE_REGISTRY[id(layer)] = weakref.ref(layer)

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        del layer
        return None

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        act_obj = getattr(layer, "activation", "silu")
        act_name = getattr(act_obj, "value", str(act_obj))
        apply_w_in = bool(getattr(layer, "apply_router_weight_on_input", False))
        layer_id = id(layer)
        if layer_id not in _EXL3_MOE_REGISTRY:
            _EXL3_MOE_REGISTRY[layer_id] = weakref.ref(layer)
        if _OP_EXL3_MOE_APPLY is not None and x.is_cuda:
            return _OP_EXL3_MOE_APPLY(x, topk_weights, topk_ids, layer_id, act_name, apply_w_in)
        return _exl3_moe_apply_eager(x, topk_weights, topk_ids, layer_id, act_name, apply_w_in)


_EXL3_MOE_REGISTRY: dict[int, weakref.ReferenceType[torch.nn.Module]] = {}


def _exl3_activate(g: torch.Tensor, u: torch.Tensor, act_name: str) -> torch.Tensor:
    low = str(act_name).lower()
    if "gelu" in low:
        approx = "tanh" if "tanh" in low else "none"
        return F.gelu(g, approximate=approx) * u
    return F.silu(g) * u


def _exl3_moe_apply_eager(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    layer_id: int,
    act_name: str,
    apply_router_weight_on_input: bool,
) -> torch.Tensor:
    num_tokens, hidden = x.shape
    if num_tokens == 0:
        return torch.empty_like(x)
    ref = _EXL3_MOE_REGISTRY.get(int(layer_id))
    layer = ref() if ref is not None else None
    if layer is None:
        raise RuntimeError(f"EXL3 MoE layer {layer_id} no longer alive")
    top_k = int(topk_ids.shape[1])

    act_low = str(act_name).lower()
    act_kind = (2 if "tanh" in act_low else 1) if "gelu" in act_low else 0
    uniform_shapes = bool(getattr(layer, "exl3_uniform_shapes", True))

    if getattr(layer, "exl3_cpu_offload", False) and x.is_cuda:
        return _apply_cpu_offloaded_exl3_moe(
            layer,
            x,
            topk_weights,
            topk_ids,
            act_name=act_name,
            act_kind=act_kind,
            uniform_shapes=uniform_shapes,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

    # Fast CUDA-graph-safe decode path (M <= 16, or ANY captured batch size during CUDA graph
    # capture such as MTP/DFlash verify graphs; zero host sync, fused Gate/Up->Act->HadIn + weighted HadOut)
    if (
        x.is_cuda
        and (num_tokens <= 16 or torch.cuda.is_current_stream_capturing())
        and uniform_shapes
        and not layer.exl3_has_offset
        and not apply_router_weight_on_input
    ):
        return exl3_moe_decode_fused(
            x,
            topk_weights,
            topk_ids,
            g_trellis_ptrs=layer.exl3_g_trellis_ptrs,
            g_suh_ptrs=layer.exl3_g_suh_ptrs,
            g_svh_ptrs=layer.exl3_g_svh_ptrs,
            g_k_half2=layer.exl3_g_k_half2,
            g_cb=layer.exl3_g_cb,
            u_trellis_ptrs=layer.exl3_u_trellis_ptrs,
            u_suh_ptrs=layer.exl3_u_suh_ptrs,
            u_svh_ptrs=layer.exl3_u_svh_ptrs,
            u_k_half2=layer.exl3_u_k_half2,
            u_cb=layer.exl3_u_cb,
            d_trellis_ptrs=layer.exl3_d_trellis_ptrs,
            d_suh_ptrs=layer.exl3_d_suh_ptrs,
            d_svh_ptrs=layer.exl3_d_svh_ptrs,
            d_k_half2=layer.exl3_d_k_half2,
            d_cb=layer.exl3_d_cb,
            gu_tk=layer.exl3_gu_tk,
            gu_tn=layer.exl3_gu_tn,
            d_tk=layer.exl3_d_tk,
            d_tn=layer.exl3_d_tn,
            inter_dim=layer.exl3_inter_size,
            hidden_dim=hidden,
            uniform_cb_g=int(getattr(layer, "exl3_uniform_cb_g", -1)),
            uniform_cb_u=int(getattr(layer, "exl3_uniform_cb_u", -1)),
            uniform_cb_d=int(getattr(layer, "exl3_uniform_cb_d", -1)),
            act_kind=act_kind,
        )

    # Fast batched Tensor-Core CUDA prefill path (M > 16): chunked batch-reconstruct + cuBLAS + fused mid-Had!
    if x.is_cuda and uniform_shapes and not layer.exl3_has_offset:
        return exl3_moe_prefill_batched(
            x,
            topk_weights,
            topk_ids,
            g_trellis_ptrs=layer.exl3_g_trellis_ptrs,
            g_suh_ptrs=layer.exl3_g_suh_ptrs,
            g_svh_ptrs=layer.exl3_g_svh_ptrs,
            g_k_half2=layer.exl3_g_k_half2,
            g_cb=layer.exl3_g_cb,
            u_trellis_ptrs=layer.exl3_u_trellis_ptrs,
            u_suh_ptrs=layer.exl3_u_suh_ptrs,
            u_svh_ptrs=layer.exl3_u_svh_ptrs,
            u_k_half2=layer.exl3_u_k_half2,
            u_cb=layer.exl3_u_cb,
            d_trellis_ptrs=layer.exl3_d_trellis_ptrs,
            d_suh_ptrs=layer.exl3_d_suh_ptrs,
            d_svh_ptrs=layer.exl3_d_svh_ptrs,
            d_k_half2=layer.exl3_d_k_half2,
            d_cb=layer.exl3_d_cb,
            gu_tk=layer.exl3_gu_tk,
            gu_tn=layer.exl3_gu_tn,
            d_tk=layer.exl3_d_tk,
            d_tn=layer.exl3_d_tn,
            inter_dim=layer.exl3_inter_size,
            hidden_dim=hidden,
            uniform_cb_g=int(getattr(layer, "exl3_uniform_cb_g", -1)),
            uniform_cb_u=int(getattr(layer, "exl3_uniform_cb_u", -1)),
            uniform_cb_d=int(getattr(layer, "exl3_uniform_cb_d", -1)),
            act_kind=act_kind,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

    # CPU / non-uniform offset fallback: group active tokens per expert
    out = torch.zeros((num_tokens, hidden), dtype=x.dtype, device=x.device)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).to(x.dtype)
    tok_idx = torch.arange(num_tokens, device=x.device).repeat_interleave(top_k)
    valid_mask = (flat_ids >= 0) & (flat_ids < layer.exl3_num_experts)
    if not bool(valid_mask.any()):
        return out
    v_ids = flat_ids[valid_mask]
    v_tok = tok_idx[valid_mask]
    v_w = flat_w[valid_mask]

    order = torch.argsort(v_ids)
    s_ids = v_ids[order]
    s_tok = v_tok[order]
    s_w = v_w[order]
    uniq, counts = torch.unique_consecutive(s_ids, return_counts=True)
    uniq_cpu = uniq.tolist()
    counts_cpu = counts.tolist()
    pos = 0
    for e, cnt in zip(uniq_cpu, counts_cpu):
        end = pos + cnt
        t_slice = s_tok[pos:end]
        w_slice = s_w[pos:end].unsqueeze(-1)
        xe = x.index_select(0, t_slice)
        if apply_router_weight_on_input:
            xe = xe * w_slice
        ge = layer.exl3_gates[e](xe)
        ue = layer.exl3_ups[e](xe)
        me = _exl3_activate(ge, ue, act_name)
        de = layer.exl3_downs[e](me)
        if not apply_router_weight_on_input:
            de = de * w_slice
        out.index_add_(0, t_slice, de)
        pos = end
    return out


@_exl3_eager_break
def _apply_cpu_offloaded_exl3_moe(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    act_name: str,
    act_kind: int,
    uniform_shapes: bool,
    apply_router_weight_on_input: bool,
) -> torch.Tensor:
    """Execute CPU-offloaded EXL3 MoE experts by streaming only active experts to GPU."""
    num_tokens, hidden = x.shape
    if num_tokens == 0:
        return torch.empty_like(x)
    dev = x.device
    num_experts = int(layer.exl3_num_experts)

    # Guard against padded/sentinel expert IDs during profiling or padded batches.
    chunk_e = max(1, int(os.environ.get("KAILLM_EXL3_OFFLOAD_EXPERT_CHUNK", "32")))
    cache = getattr(layer, "_kaillm_adaptive_cache", None)
    valid_mask = (topk_ids >= 0) & (topk_ids < num_experts)
    safe_w = torch.where(valid_mask, topk_weights, topk_weights.new_zeros(()))
    safe_ids = topk_ids.clamp(0, max(num_experts - 1, 0))

    if int(safe_ids.numel()) <= 64:
        # Fast B=1..B=8 decode path: 1 single D2H (eliminates bool(valid_mask.any()) + GPU torch.unique + 2 syncs!)
        raw_flat = topk_ids.reshape(-1).to(device="cpu", dtype=torch.long).tolist()
        if not any(0 <= e < num_experts for e in raw_flat):
            return torch.zeros_like(x)
        clamped_flat = [0 if e < 0 else (num_experts - 1 if e >= num_experts else e) for e in raw_flat]
        pos_map: dict[int, int] = {}
        unique_cpu: list[int] = []
        counts_cpu: list[int] = []
        inv_flat: list[int] = []
        for e in clamped_flat:
            idx = pos_map.get(e)
            if idx is None:
                idx = len(unique_cpu)
                pos_map[e] = idx
                unique_cpu.append(e)
                counts_cpu.append(1)
            else:
                counts_cpu[idx] += 1
            inv_flat.append(idx)
        from ..adaptive_expert_cache import _upload_small_tensor_pinned

        inv_2d = _upload_small_tensor_pinned(dev, inv_flat, tuple(safe_ids.shape), safe_ids.dtype)
        u = len(unique_cpu)
    else:
        if not bool(valid_mask.any()):
            return torch.zeros_like(x)
        unique_e, inv, counts_e = torch.unique(
            safe_ids.reshape(-1), sorted=True, return_inverse=True, return_counts=True
        )
        inv_2d = inv.reshape_as(safe_ids).to(safe_ids.dtype)
        unique_cpu = unique_e.to(device="cpu", dtype=torch.long).tolist()
        counts_cpu = counts_e.to(device="cpu", dtype=torch.long).tolist()
        u = len(unique_cpu)

    def _stage_list(src_list, ids_subset: list[int]):
        t_list = [src_list[e].trellis.to(dev, non_blocking=True) for e in ids_subset]
        su_list = [src_list[e].suh.to(dev, non_blocking=True) for e in ids_subset]
        sv_list = [src_list[e].svh.to(dev, non_blocking=True) for e in ids_subset]
        ptrs_t = torch.tensor([t.data_ptr() for t in t_list], dtype=torch.int64, device=dev)
        ptrs_su = torch.tensor([t.data_ptr() for t in su_list], dtype=torch.int64, device=dev)
        ptrs_sv = torch.tensor([t.data_ptr() for t in sv_list], dtype=torch.int64, device=dev)
        kh2 = torch.tensor([src_list[e].k_half2 for e in ids_subset], dtype=torch.int32, device=dev)
        cb = torch.tensor([src_list[e].codebook for e in ids_subset], dtype=torch.int32, device=dev)
        return (t_list, su_list, sv_list), ptrs_t, ptrs_su, ptrs_sv, kh2, cb

    def _run_chunk(
        x_sub: torch.Tensor,
        w_sub: torch.Tensor,
        ids_sub: torch.Tensor,
        e_subset: list[int],
        c_subset: list[int] | None = None,
    ) -> torch.Tensor:
        if uniform_shapes and not layer.exl3_has_offset:
            if cache is not None:
                _keep_tr, (g_tp, g_sup, g_svp, g_kh2, g_cb), (u_tp, u_sup, u_svp, u_kh2, u_cb), (d_tp, d_sup, d_svp, d_kh2, d_cb) = (
                    cache.fetch_stage_ptrs(
                        e_subset,
                        layer.exl3_gates,
                        layer.exl3_ups,
                        layer.exl3_downs,
                        dev,
                        counts=c_subset,
                        is_prefill=(x_sub.shape[0] > 16),
                    )
                )
                _keep_g = _keep_u = _keep_d = _keep_tr
            else:
                _keep_g, g_tp, g_sup, g_svp, g_kh2, g_cb = _stage_list(layer.exl3_gates, e_subset)
                _keep_u, u_tp, u_sup, u_svp, u_kh2, u_cb = _stage_list(layer.exl3_ups, e_subset)
                _keep_d, d_tp, d_sup, d_svp, d_kh2, d_cb = _stage_list(layer.exl3_downs, e_subset)
            if x_sub.shape[0] <= 16 and not apply_router_weight_on_input:
                out_c = exl3_moe_decode_fused(
                    x_sub,
                    w_sub,
                    ids_sub,
                    g_trellis_ptrs=g_tp, g_suh_ptrs=g_sup, g_svh_ptrs=g_svp, g_k_half2=g_kh2, g_cb=g_cb,
                    u_trellis_ptrs=u_tp, u_suh_ptrs=u_sup, u_svh_ptrs=u_svp, u_k_half2=u_kh2, u_cb=u_cb,
                    d_trellis_ptrs=d_tp, d_suh_ptrs=d_sup, d_svh_ptrs=d_svp, d_k_half2=d_kh2, d_cb=d_cb,
                    gu_tk=layer.exl3_gu_tk, gu_tn=layer.exl3_gu_tn,
                    d_tk=layer.exl3_d_tk, d_tn=layer.exl3_d_tn,
                    inter_dim=layer.exl3_inter_size, hidden_dim=hidden,
                    uniform_cb_g=int(getattr(layer, "exl3_uniform_cb_g", -1)),
                    uniform_cb_u=int(getattr(layer, "exl3_uniform_cb_u", -1)),
                    uniform_cb_d=int(getattr(layer, "exl3_uniform_cb_d", -1)),
                    act_kind=act_kind,
                )
            else:
                out_c = exl3_moe_prefill_batched(
                    x_sub,
                    w_sub,
                    ids_sub,
                    g_trellis_ptrs=g_tp, g_suh_ptrs=g_sup, g_svh_ptrs=g_svp, g_k_half2=g_kh2, g_cb=g_cb,
                    u_trellis_ptrs=u_tp, u_suh_ptrs=u_sup, u_svh_ptrs=u_svp, u_k_half2=u_kh2, u_cb=u_cb,
                    d_trellis_ptrs=d_tp, d_suh_ptrs=d_sup, d_svh_ptrs=d_svp, d_k_half2=d_kh2, d_cb=d_cb,
                    gu_tk=layer.exl3_gu_tk, gu_tn=layer.exl3_gu_tn,
                    d_tk=layer.exl3_d_tk, d_tn=layer.exl3_d_tn,
                    inter_dim=layer.exl3_inter_size, hidden_dim=hidden,
                    uniform_cb_g=int(getattr(layer, "exl3_uniform_cb_g", -1)),
                    uniform_cb_u=int(getattr(layer, "exl3_uniform_cb_u", -1)),
                    uniform_cb_d=int(getattr(layer, "exl3_uniform_cb_d", -1)),
                    act_kind=act_kind,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                )
            del _keep_g, _keep_u, _keep_d
            return out_c

        # Non-uniform / padded-offset fallback: per-expert forward (PackedEXL3Part stages to dev)
        out_c = torch.zeros_like(x_sub)
        flat_i = ids_sub.reshape(-1)
        flat_w = w_sub.reshape(-1).to(x_sub.dtype)
        tok_idx = torch.arange(x_sub.shape[0], device=dev).repeat_interleave(ids_sub.shape[1])
        for local_idx, real_e in enumerate(e_subset):
            m = (flat_i == local_idx) & (flat_w != 0)
            if not bool(m.any()):
                continue
            t_sel = tok_idx[m]
            w_sel = flat_w[m].unsqueeze(-1)
            xe = x_sub.index_select(0, t_sel)
            if apply_router_weight_on_input:
                xe = xe * w_sel
            ge = layer.exl3_gates[real_e](xe)
            ue = layer.exl3_ups[real_e](xe)
            me = _exl3_activate(ge, ue, act_name)
            de = layer.exl3_downs[real_e](me)
            if not apply_router_weight_on_input:
                de = de * w_sel
            out_c.index_add_(0, t_sel, de)
        return out_c

    if u <= chunk_e:
        return _run_chunk(x, safe_w, inv_2d, unique_cpu, counts_cpu)

    acc = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=dev)
    zeros_w = torch.zeros_like(safe_w)
    zeros_id = torch.zeros_like(inv_2d)
    for c0 in range(0, u, chunk_e):
        c1 = min(c0 + chunk_e, u)
        in_chunk = (inv_2d >= c0) & (inv_2d < c1)
        tok_mask = in_chunk.any(dim=1)
        if not bool(tok_mask.any()):
            continue
        w_sub = torch.where(in_chunk[tok_mask], safe_w[tok_mask], zeros_w[tok_mask])
        id_sub = torch.where(in_chunk[tok_mask], inv_2d[tok_mask] - c0, zeros_id[tok_mask])
        y_sub = _run_chunk(x[tok_mask], w_sub, id_sub, unique_cpu[c0:c1], counts_cpu[c0:c1])
        acc[tok_mask] += y_sub.float()
    return acc.to(x.dtype)


def _exl3_moe_apply_fake(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    layer_id: int,
    act_name: str,
    apply_router_weight_on_input: bool,
) -> torch.Tensor:
    del topk_weights, topk_ids, layer_id, act_name, apply_router_weight_on_input
    return torch.empty_like(x)


_OP_EXL3_MOE_APPLY = None
if _HAS_VLLM:
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        direct_register_custom_op(
            op_name="_kaillm_exl3_moe_apply",
            op_func=_exl3_moe_apply_eager,
            fake_impl=_exl3_moe_apply_fake,
        )
        _OP_EXL3_MOE_APPLY = torch.ops.vllm._kaillm_exl3_moe_apply
    except Exception:
        _OP_EXL3_MOE_APPLY = None


class EXL3Config(QuantizationConfig):
    """vLLM QuantizationConfig for native EXL3 (ExLlamaV3 / QTIP trellis) checkpoints."""

    def __init__(
        self,
        bits: float | None = None,
        head_bits: int | None = None,
        codebook: str | None = None,
    ) -> None:
        if _HAS_VLLM:
            super().__init__()
        self.bits = bits
        self.head_bits = head_bits
        self.codebook = codebook
        self.exl3_index: EXL3ModelIndex | None = None
        self.exl3_handles: dict[str, Any] | None = None
        self.exl3_device: torch.device | None = None
        self.exl3_offload_moe_layers: set[int] = set()
        self.exl3_offload_dense_layers: set[int] = set()
        self.exl3_consumed_unquant_keys: set[str] = set()
        self._qwen4_mtp_layer_offset: int = 0
        self.packed_modules_mapping: dict[str, list[str]] = getattr(self, "packed_modules_mapping", {})

    def __repr__(self) -> str:
        return f"EXL3Config(bits={self.bits}, codebook={self.codebook!r})"

    def get_name(self) -> "QuantizationMethods":
        return "exl3"  # type: ignore[return-value]

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["quantization_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "EXL3Config":
        bits = config.get("bits") or config.get("avg_bits")
        head_bits = config.get("head_bits")
        codebook = config.get("codebook")
        return cls(bits=bits, head_bits=head_bits, codebook=codebook)

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> "QuantizationMethods | None":
        del hf_config
        if user_quant == "exl3":
            return "exl3"  # type: ignore[return-value]
        if isinstance(hf_quant_cfg, dict):
            qm = str(hf_quant_cfg.get("quant_method") or "").lower()
            if qm == "exl3" or "exl3_dense" in hf_quant_cfg:
                return "exl3"  # type: ignore[return-value]
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        if not _HAS_VLLM:
            return None
        index = self.exl3_index
        if index is None:
            return None

        mtp_offset = int(getattr(self, "_qwen4_mtp_layer_offset", 0) or 0)

        if isinstance(layer, LinearBase):
            specs = _resolve_packed_subprefixes(
                prefix, index, self.packed_modules_mapping, mtp_layer_offset=mtp_offset
            )
            if specs:
                return EXL3LinearMethod(self, specs, prefix=prefix)
            return UnquantizedLinearMethod()

        if isinstance(layer, ParallelLMHead):
            specs = _resolve_packed_subprefixes(
                prefix, index, self.packed_modules_mapping, mtp_layer_offset=mtp_offset
            )
            if specs:
                return EXL3LMHeadMethod(self, specs, prefix=prefix)
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, VocabParallelEmbedding):
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, RoutedExperts):
            num_experts = int(getattr(layer.moe_config, "num_experts", 0) or 0)
            if num_experts > 0:
                expert_specs = _resolve_moe_expert_specs(
                    prefix, num_experts, index, mtp_layer_offset=mtp_offset
                )
                if expert_specs is not None:
                    return EXL3MoEMethod(self, layer.moe_config, expert_specs, prefix=prefix)
        return None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: Any) -> None:
        """Remap EXL3 layer prefixes when a model applies an HF-to-vLLM WeightsMapper.

        Appends a sentinel trailing dot before applying `hf_to_vllm_mapper` so both
        prefix rules with trailing dots (e.g. `"lm_head." -> "language_model.lm_head."`)
        and substring rules with or without trailing dots (e.g. `".self_attn.gate_proj"
        -> ".self_attn.output_gate_proj"`, `".attn.proj." -> ".attn.o_proj."`) match
        layer prefixes accurately, while `None` rules drop excluded modules (e.g. `"mtp."`).
        """
        if self.exl3_index is None or not self.exl3_index.layers:
            return
        remapped: dict[str, EXL3LayerSpec] = {}
        map_fn = getattr(hf_to_vllm_mapper, "map_name", None) or getattr(hf_to_vllm_mapper, "_map_name", None)
        if callable(map_fn):
            for k, spec in self.exl3_index.layers.items():
                mapped = map_fn(f"{k}.")
                if mapped is None:
                    continue
                if mapped.endswith("."):
                    mapped = mapped[:-1]
                remapped[mapped] = spec
            self.exl3_index.layers = remapped
        else:
            dotted = {f"{k}.": v for k, v in self.exl3_index.layers.items()}
            out = hf_to_vllm_mapper.apply_dict(dotted)
            self.exl3_index.layers = {
                (k[:-1] if k.endswith(".") else k): v for k, v in out.items()
            }
