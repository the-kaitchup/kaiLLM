# SPDX-License-Identifier: Apache-2.0
"""vLLM QuantizationConfig, LinearMethod, LMHeadMethod, and FusedMoEMethod for native EXL3."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cuda_ops import (
    exl3_linear,
    exl3_linear_multi,
    exl3_moe_decode_fused,
    exl3_moe_prefill_batched,
    exl3_moe_proj,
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
        self.register_buffer("trellis", trellis.contiguous())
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

    def forward(self, x: torch.Tensor, extra_bias: torch.Tensor | None = None) -> torch.Tensor:
        inp = x
        if self.in_pad_offset > 0:
            inp = F.pad(inp, (self.in_pad_offset, 0))
        n_pad = int(self.trellis.shape[1]) * 16
        need_cols = self.out_trim_offset + self.out_features
        valid_cols = min(need_cols, n_pad)
        y = exl3_linear(
            inp,
            self.trellis,
            self.suh,
            self.svh,
            self.k_half2,
            self.codebook,
            out_features=valid_cols,
            bias=self.bias if (self.out_trim_offset == 0 and valid_cols == need_cols) else None,
        )
        if valid_cols < need_cols:
            y = F.pad(y, (0, need_cols - valid_cols))
        if self.out_trim_offset > 0 or valid_cols < need_cols:
            y = y[..., self.out_trim_offset : self.out_trim_offset + self.out_features].contiguous()
            if self.bias is not None:
                b_len = int(self.bias.shape[0])
                if b_len == y.shape[-1]:
                    y = y + self.bias.to(y.dtype)
                else:
                    y[..., :b_len] = y[..., :b_len] + self.bias.to(y.dtype)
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


def _resolve_packed_subprefixes(
    prefix: str,
    index: EXL3ModelIndex,
    packed_mapping: dict[str, list[str]],
) -> list[EXL3LayerSpec] | None:
    """Resolve a vLLM layer prefix (e.g. `...qkv_proj` or `...o_proj`) to EXL3LayerSpecs."""
    if prefix in index.layers:
        return [index.layers[prefix]]
    # Check fused projection suffixes (qkv_proj -> q/k/v_proj, gate_up_proj -> gate/up_proj)
    mapping = dict(packed_mapping or {})
    mapping.setdefault("qkv_proj", ["q_proj", "k_proj", "v_proj"])
    mapping.setdefault("gate_up_proj", ["gate_proj", "up_proj"])
    for fused_name, sub_names in mapping.items():
        if prefix.endswith(f".{fused_name}") or prefix == fused_name:
            base = prefix[: -len(fused_name)]
            specs = [index.layers.get(f"{base}{sub}") for sub in sub_names]
            if all(s is not None for s in specs):
                return [s for s in specs if s is not None]
    return None


def _resolve_moe_expert_specs(
    prefix: str,
    num_experts: int,
    index: EXL3ModelIndex,
) -> tuple[list[EXL3LayerSpec], list[EXL3LayerSpec], list[EXL3LayerSpec]] | None:
    """Resolve `RoutedExperts` prefix to per-expert (gate, up, down) EXL3LayerSpec lists."""
    # Common vLLM MoE prefixes:
    #   model.layers.0.mlp.experts  -> model.layers.0.mlp.experts.{e}.{gate,up,down}_proj
    #   model.layers.0.mlp          -> model.layers.0.mlp.experts.{e}.{gate,up,down}_proj
    candidates = [prefix]
    if not prefix.endswith(".experts"):
        candidates.append(f"{prefix}.experts")
    if prefix.endswith(".experts.experts"):
        candidates.append(prefix[: -len(".experts")])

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

    def __init__(self, quant_config: "EXL3Config", specs: list[EXL3LayerSpec]) -> None:
        self.quant_config = quant_config
        self.specs = specs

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
                    handles, spec, device,
                    in_start=in_start, in_size=input_size_per_partition,
                    out_start=0, out_size=out_part,
                )
            elif tp_size > 1 and out_part < output_size:
                out_start = tp_rank * out_part
                part = _load_exl3_part_from_handles(
                    handles, spec, device,
                    in_start=0, in_size=input_size_per_partition,
                    out_start=out_start, out_size=out_part,
                )
            else:
                part = _load_exl3_part_from_handles(
                    handles, spec, device,
                    in_start=0, in_size=input_size_per_partition,
                    out_start=0, out_size=out_part,
                )
            parts.append(part)
        else:
            if len(self.specs) != len(output_partition_sizes):
                raise ValueError(
                    f"EXL3 fused shard count ({len(self.specs)}) != output_partition_sizes ({output_partition_sizes})"
                )
            kv_replicas = int(getattr(layer, "num_kv_head_replicas", 1) or 1)
            for idx_s, (spec, out_part) in enumerate(zip(self.specs, output_partition_sizes)):
                # QKVParallelLinear replicates K/V heads when total_num_kv_heads < tp_size.
                if tp_size > 1:
                    eff_rank = (tp_rank // kv_replicas) if (kv_replicas > 1 and len(self.specs) == 3 and idx_s >= 1) else tp_rank
                    out_start = eff_rank * out_part
                else:
                    out_start = 0
                part = _load_exl3_part_from_handles(
                    handles, spec, device,
                    in_start=0, in_size=input_size_per_partition,
                    out_start=out_start, out_size=out_part,
                )
                parts.append(part)

        layer.exl3_parts = nn.ModuleList(parts)
        layer.exl3_out_sizes = [p.out_features for p in parts]
        layer.exl3_can_fast_multi = (
            len(parts) > 1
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
    ) -> None:
        if _HAS_VLLM:
            super().__init__(moe)
        self.quant_config = quant_config
        self.gate_specs, self.up_specs, self.down_specs = expert_specs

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
        tp_rank = int(getattr(self.moe, "tp_rank", 0) or 0) if hasattr(self, "moe") else 0
        tp_size = int(getattr(self.moe, "tp_size", 1) or 1) if hasattr(self, "moe") else 1

        inter_start = tp_rank * intermediate_size_per_partition if tp_size > 1 else 0

        gates: list[PackedEXL3Part] = []
        ups: list[PackedEXL3Part] = []
        downs: list[PackedEXL3Part] = []

        for e in range(num_experts):
            gates.append(
                _load_exl3_part_from_handles(
                    handles, self.gate_specs[e], device,
                    in_start=0, in_size=hidden_size,
                    out_start=inter_start, out_size=intermediate_size_per_partition,
                )
            )
            ups.append(
                _load_exl3_part_from_handles(
                    handles, self.up_specs[e], device,
                    in_start=0, in_size=hidden_size,
                    out_start=inter_start, out_size=intermediate_size_per_partition,
                )
            )
            downs.append(
                _load_exl3_part_from_handles(
                    handles, self.down_specs[e], device,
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

        # Build device pointer tables for zero-sync CUDA-graph decode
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

    # Fast CUDA-graph-safe decode path (M <= 16, zero host sync, fused Gate/Up->Act->HadIn + weighted HadOut)
    if (
        x.is_cuda
        and num_tokens <= 16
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

        if isinstance(layer, LinearBase):
            specs = _resolve_packed_subprefixes(prefix, index, self.packed_modules_mapping)
            if specs:
                return EXL3LinearMethod(self, specs)
            return UnquantizedLinearMethod()

        if isinstance(layer, ParallelLMHead):
            specs = _resolve_packed_subprefixes(prefix, index, self.packed_modules_mapping)
            if specs:
                return EXL3LMHeadMethod(self, specs)
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, VocabParallelEmbedding):
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, RoutedExperts):
            num_experts = int(getattr(layer.moe_config, "num_experts", 0) or 0)
            if num_experts > 0:
                expert_specs = _resolve_moe_expert_specs(prefix, num_experts, index)
                if expert_specs is not None:
                    return EXL3MoEMethod(self, layer.moe_config, expert_specs)
        return None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: Any) -> None:
        """Remap EXL3 layer prefixes when a model applies an HF-to-vLLM WeightsMapper."""
        if self.exl3_index is not None and self.exl3_index.layers:
            self.exl3_index.layers = hf_to_vllm_mapper.apply_dict(self.exl3_index.layers)
