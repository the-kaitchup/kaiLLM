# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import torch
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

from .. import ops
from .params import (
    GGUFUninitializedWeightParameter,
    GGUFUninitializedWeightTypeParameter,
    _gguf_mixed_gate_up_weight_loader,
    _gguf_moe_weight_loader,
    _gguf_moe_weight_type_loader,
)
from .utils import MMQ_QUANT_TYPES, MMVQ_QUANT_TYPES, logger


def _fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    w3: torch.Tensor | None = None,
    qweight_type3: int = -1,
) -> torch.Tensor:
    """Routed GGUF MoE: ``w2(act(w13(x)))`` weighted by ``topk_weights``.

    Same-type layers pass the fused ``w13`` (gate rows then up rows) in ``w1``
    and no ``w3``. When ``ffn_gate_exps`` and ``ffn_up_exps`` use different
    GGUF quant types, ``w1`` holds only the gate rows (``qweight_type``) and
    ``w3`` the up rows (``qweight_type3``): each runs its own quant-type kernel
    and the outputs are concatenated into the ``[gate, up]`` layout that the
    fused ``w13`` produces, so the activation and ``w2`` stages are shared.
    """
    activation_enum = MoEActivation.from_str(activation)
    split_gate_up = w3 is not None

    def act(inp: torch.Tensor):
        d = inp.shape[-1] // 2
        output_shape = inp.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)
        apply_moe_activation(activation_enum, out, inp)
        return out

    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    out_hidden_states = torch.empty_like(x)
    import os
    if (
        w1.is_cuda
        and w1.dtype == torch.uint8
        and w2.dtype == torch.uint8
        and (not split_gate_up or w3.dtype == torch.uint8)
        and x.dtype in (torch.bfloat16, torch.float16)
        and os.environ.get("KAILLM_GGUF_MOE_CUDA", "1") != "0"
    ):
        from ..inkling import iq_cuda as _iq_cuda
        cap = torch.cuda.get_device_capability(x.device)
        iq_device_ok = cap >= (8, 0) or (
            cap == (7, 5)
            and (
                bool(getattr(_iq_cuda, "_SUPPORTS_SM75", False))
                or hasattr(_iq_cuda, "_TURING_DP4A_MAX_R")
            )
        )
        k1 = x.shape[-1]
        n1 = w1.shape[1]
        # Fused w13 stacks gate and up rows (n1 == 2 * I); split w1 is gate only.
        k2 = n1 if split_gate_up else n1 // 2
        if (
            iq_device_ok
            and _iq_cuda.can_run_gguf_moe_cuda(qweight_type, k1)
            and _iq_cuda.can_run_gguf_moe_cuda(qweight_type2, k2)
            and (
                not split_gate_up
                or _iq_cuda.can_run_gguf_moe_cuda(qweight_type3, k1)
            )
        ):
            if activation_enum == MoEActivation.SILU and not split_gate_up:
                fused_out = _iq_cuda.run_iq_moe_pair_fused(
                    x, w1, w2, topk_ids, topk_weights,
                    qweight_type, qweight_type2, k2, w2.shape[1],
                )
                if fused_out is not None:
                    out_hidden_states.copy_(fused_out)
                    return out_hidden_states
            num_tokens, _ = x.shape
            top_k = topk_ids.shape[1]
            use_fused_epilogue = os.environ.get("KAILLM_GGUF_MOE_FUSED_EPILOGUE", "1") != "0"
            y1 = _iq_cuda.run_iq_moe_cuda(x, w1, topk_ids, qweight_type, n1, k1, True)
            if split_gate_up:
                y1_up = _iq_cuda.run_iq_moe_cuda(
                    x, w3, topk_ids, qweight_type3, w3.shape[1], k1, True
                )
                y1 = torch.cat((y1, y1_up), dim=-1)
            if use_fused_epilogue and activation_enum == MoEActivation.SILU:
                from ..inkling.moe_triton import fused_silu_mul_f32_to_dtype
                out = fused_silu_mul_f32_to_dtype(y1, x.dtype)
            elif use_fused_epilogue and str(activation).lower() in ("gelu_pytorch_tanh", "gelu_tanh", "geglu_tanh", "gelu_new"):
                from ..inkling.moe_triton import fused_gelu_tanh_mul_f32_to_dtype
                out = fused_gelu_tanh_mul_f32_to_dtype(y1, x.dtype)
            else:
                out = act(y1.to(x.dtype) if y1.dtype != x.dtype else y1)
            y2 = _iq_cuda.run_iq_moe_cuda(out, w2, topk_ids, qweight_type2, w2.shape[1], k2, False)
            if use_fused_epilogue and 1 <= top_k <= 16:
                from ..inkling.moe_triton import fused_moe_weighted_sum_f32
                fused_moe_weighted_sum_f32(
                    y2, topk_weights, topk_ids, out_hidden_states,
                    check_negative_ids=True,
                )
                return out_hidden_states
            out = y2.to(x.dtype) if y2.dtype != x.dtype else y2
            out_3d = out.reshape(num_tokens, top_k, w2.shape[1])
            w_3d = topk_weights.view(num_tokens, top_k, 1).to(x.dtype)
            out_3d = torch.where(topk_ids.view(num_tokens, top_k, 1) >= 0, out_3d * w_3d, 0)
            ops.moe_sum(out_3d, out_hidden_states)
            return out_hidden_states
    if (
        qweight_type2 in MMQ_QUANT_TYPES
        and qweight_type in MMQ_QUANT_TYPES
        and (not split_gate_up or qweight_type3 in MMQ_QUANT_TYPES)
        and x.shape[0] > 64
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        block_size = ops.ggml_moe_get_block_size(qweight_type)

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, block_size, E
        )
        out = ops.ggml_moe_a8(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            N,
            top_k,
            num_tokens,
        )
        if split_gate_up:
            block_size3 = ops.ggml_moe_get_block_size(qweight_type3)
            align3 = (
                (sorted_token_ids, expert_ids, num_tokens_post_padded)
                if block_size3 == block_size
                else moe_align_block_size(topk_ids, block_size3, E)
            )
            up = ops.ggml_moe_a8(
                x, w3, *align3, qweight_type3, w3.shape[1], top_k, num_tokens
            )
            out = torch.cat((out, up), dim=-1)
        out = act(out)
        out = ops.ggml_moe_a8(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(
            topk_weights.view(num_tokens, top_k, 1)
        )
        ops.moe_sum(out, out_hidden_states)
    elif (
        qweight_type2 in MMVQ_QUANT_TYPES
        and qweight_type in MMVQ_QUANT_TYPES
        and (not split_gate_up or qweight_type3 in MMVQ_QUANT_TYPES)
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]

        out = ops.ggml_moe_a8_vec(x, w1, topk_ids, top_k, qweight_type, N, num_tokens)
        if split_gate_up:
            up = ops.ggml_moe_a8_vec(
                x, w3, topk_ids, top_k, qweight_type3, w3.shape[1], num_tokens
            )
            out = torch.cat((out, up), dim=-1)
        out = act(out)

        out = ops.ggml_moe_a8_vec(
            out, w2, topk_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(
            topk_weights.view(num_tokens, top_k, 1)
        )
        ops.moe_sum(out, out_hidden_states)
    else:
        from . import fused_mul_mat_gguf as fused_mul_mat_gguf_op

        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                out = fused_mul_mat_gguf_op(inp, w1[ii], qweight_type)
                if split_gate_up:
                    up = fused_mul_mat_gguf_op(inp, w3[ii], qweight_type3)
                    out = torch.cat((out, up), dim=-1)
                out = act(out)
                current_state = fused_mul_mat_gguf_op(out, w2[ii], qweight_type2).mul_(
                    ww
                )
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def _fused_moe_gguf_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    w3: torch.Tensor | None = None,
    qweight_type3: int = -1,
) -> torch.Tensor:
    del w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, activation
    del w3, qweight_type3
    return torch.empty_like(x)


try:
    direct_register_custom_op(
        op_name="_fused_moe_gguf",
        op_func=_fused_moe_gguf,
        fake_impl=_fused_moe_gguf_fake,
    )
    fused_moe_gguf = torch.ops.vllm._fused_moe_gguf
except AttributeError as error:
    raise error


def enable_mixed_gguf_gate_up(layer: RoutedExperts) -> None:
    """Store a layer's differently quantized gate and up experts separately.

    Call before loading weights, only for layers whose ``ffn_gate_exps`` and
    ``ffn_up_exps`` GGUF tensors use different quant types. ``w13_qweight``
    then holds only the gate rows and the new ``w3_qweight`` the up rows, each
    in its own packed byte width. Layers left alone keep the fused ``w13``.
    """
    if "w3_qweight" in layer._parameters:
        return
    if layer.moe_config.moe_parallel_config.tp_size != 1:
        raise NotImplementedError(
            "Mixed GGUF gate/up expert loading requires tensor parallel size one"
        )
    gate = layer.w13_qweight
    gate.weight_loader = partial(_gguf_mixed_gate_up_weight_loader, layer)
    up = GGUFUninitializedWeightParameter(requires_grad=False, device=gate.device)
    up.tensor_shape = gate.tensor_shape
    for attr in ("is_transposed", "_kaillm_cpu_offload", "_kaillm_cpu_pin"):
        if hasattr(gate, attr):
            setattr(up, attr, getattr(gate, attr))
    layer.register_parameter("w3_qweight", up)


def _split_gate_up_types(layer: RoutedExperts) -> tuple[int, int]:
    shard_types = layer.w13_qweight_type.shard_weight_type
    try:
        return shard_types["w1"], shard_types["w3"]
    except KeyError as error:
        raise RuntimeError(
            "Mixed GGUF gate/up experts need both gate and up quant types; "
            f"loaded {sorted(shard_types)}"
        ) from error


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF."""

    def __init__(
        self,
        quant_config,
        moe: FusedMoEConfig,
    ):
        super().__init__(moe)
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del params_dtype
        base_weight_loader = extra_weight_attrs.pop("weight_loader")
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_qweight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "weight_loader": partial(
                    _gguf_moe_weight_loader, layer, base_weight_loader
                ),
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight_type,
            {
                "weight_loader": _gguf_moe_weight_type_loader,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": 1,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_qweight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "weight_loader": partial(
                    _gguf_moe_weight_loader, layer, base_weight_loader
                ),
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight_type,
            {
                "weight_loader": _gguf_moe_weight_type_loader,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": 1,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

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
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "Apply router weight on input is not supported for"
                "fused GGUF MoE method."
            )

        from . import fused_moe_gguf as fused_moe_gguf_op

        if not layer.w13_qweight.is_cuda and x.is_cuda:
            return _apply_cpu_offloaded_gguf_moe(
                layer, x, topk_weights, topk_ids, fused_moe_gguf_op
            )

        w3 = layer._parameters.get("w3_qweight")
        if w3 is None:
            return fused_moe_gguf_op(
                x,
                layer.w13_qweight,
                layer.w2_qweight,
                topk_weights,
                topk_ids,
                layer.w13_qweight_type.weight_type,
                layer.w2_qweight_type.weight_type,
                layer.activation.value,
            )
        gate_type, up_type = _split_gate_up_types(layer)
        return fused_moe_gguf_op(
            x,
            layer.w13_qweight,
            layer.w2_qweight,
            topk_weights,
            topk_ids,
            gate_type,
            layer.w2_qweight_type.weight_type,
            layer.activation.value,
            w3,
            up_type,
        )


try:
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture as _moe_eager_break
except ImportError:
    def _moe_eager_break(fn):
        return fn


_OFFLOAD_STAGE: dict = {}


def _stage_and_copy_experts(
    w_host: torch.Tensor,
    ids_cpu: torch.Tensor,
    dev: torch.device,
    slot_key: str,
) -> torch.Tensor:
    """Gather `ids_cpu` experts from CPU (pageable or pinned) into a tiny reusable pinned
    staging buffer and async-DMA into a reusable GPU buffer (2-slot event double-buffered).

    Eliminates per-layer CPU/GPU malloc/free and gives full PCIe DMA throughput even when
    the 9 GiB expert tables are kept pageable in low-RAM / 0B-swap containers.
    """
    u = int(ids_cpu.numel())
    tail_shape = tuple(w_host.shape[1:])
    dtype = w_host.dtype
    if not dev.type == "cuda":
        return w_host.index_select(0, ids_cpu).to(dev)

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (dev_idx, slot_key, dtype, tail_shape)
    entry = _OFFLOAD_STAGE.get(key)
    if entry is None:
        entry = {"cap": 0, "parity": 0, "cpu": [None, None], "gpu": [None, None], "ev": [None, None]}
        _OFFLOAD_STAGE[key] = entry
    slot = entry["parity"] & 1
    entry["parity"] += 1

    if u > entry["cap"]:
        new_cap = max(u, 16)
        for s in range(2):
            ev = entry["ev"][s]
            if ev is not None:
                ev.synchronize()
            try:
                entry["cpu"][s] = torch.empty((new_cap, *tail_shape), dtype=dtype, device="cpu", pin_memory=True)
            except RuntimeError:
                entry["cpu"][s] = torch.empty((new_cap, *tail_shape), dtype=dtype, device="cpu")
            entry["gpu"][s] = torch.empty((new_cap, *tail_shape), dtype=dtype, device=dev)
            entry["ev"][s] = torch.cuda.Event()
        entry["cap"] = new_cap

    ev = entry["ev"][slot]
    if ev is not None:
        ev.synchronize()
    cpu_buf = entry["cpu"][slot][:u]
    gpu_buf = entry["gpu"][slot][:u]
    torch.index_select(w_host, 0, ids_cpu, out=cpu_buf)
    gpu_buf.copy_(cpu_buf, non_blocking=cpu_buf.is_pinned())
    ev.record(torch.cuda.current_stream(dev))
    return gpu_buf


@_moe_eager_break
def _apply_cpu_offloaded_gguf_moe(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    fused_moe_gguf_op,
) -> torch.Tensor:
    """Execute CPU-offloaded GGUF experts by streaming only active experts to GPU.

    For Qwen4-35B-A3B (E=256, top_k=8, H=2048, I=512), decode streams at most 8
    experts (~4.6 MiB/layer) per token via a tiny reusable pinned staging buffer;
    prefill chunks active experts (default 64 = ~36 MiB max transient VRAM).
    """
    import os

    if x.shape[0] == 0:
        return torch.empty_like(x)
    dev = x.device
    w3_host = getattr(layer, "w3_qweight", None)
    if w3_host is None:
        type13 = layer.w13_qweight_type.weight_type
        type3 = -1
    else:
        type13, type3 = _split_gate_up_types(layer)
    type2 = layer.w2_qweight_type.weight_type
    act_name = layer.activation.value
    w13_host = layer.w13_qweight
    w2_host = layer.w2_qweight
    num_experts = int(w13_host.shape[0])
    # Guard against sentinel/padded expert IDs (< 0 or >= num_experts) passed during
    # CUDA-graph memory profiling or padded batches: zero their weight and clamp IDs to
    # [0, num_experts - 1] so host torch.index_select never fails with IndexError.
    valid_mask = (topk_ids >= 0) & (topk_ids < num_experts)
    topk_weights = torch.where(valid_mask, topk_weights, topk_weights.new_zeros(()))
    safe_ids = topk_ids.clamp(0, max(num_experts - 1, 0))
    cache = getattr(layer, "_kaillm_adaptive_cache", None)
    default_chunk = "16" if cache is not None else "64"
    chunk_e = max(1, int(os.environ.get("KAILLM_GGUF_OFFLOAD_EXPERT_CHUNK", default_chunk)))
    n_route = int(safe_ids.numel())

    # FAST B=1..B=8 DECODE PATH FOR ADAPTIVE CACHE:
    # Eliminates GPU torch.unique + 4 redundant GPU->CPU syncs per layer + split-kernel cold overhead!
    if cache is not None and n_route <= 64:
        ids_flat = safe_ids.reshape(-1).to(device="cpu", dtype=torch.long).tolist()
        counts_dict: dict[int, int] = {}
        for e in ids_flat:
            counts_dict[e] = counts_dict.get(e, 0) + 1
        unique_list = list(counts_dict.keys())
        counts_list = [counts_dict[e] for e in unique_list]
        slot_map, cold_ids = cache.prepare_step_unified(unique_list, counts_list)
        if not cold_ids:
            # 100% of active experts (hits + admitted + scratch-tail cold misses) in ONE kernel call!
            slot_ids = cache.upload_slot_ids(
                [slot_map[e] for e in ids_flat], tuple(safe_ids.shape), safe_ids.dtype
            )
            if cache.w3_vram is None:
                return fused_moe_gguf_op(
                    x, cache.w13_vram, cache.w2_vram, topk_weights, slot_ids,
                    type13, type2, act_name,
                )
            return fused_moe_gguf_op(
                x, cache.w13_vram, cache.w2_vram, topk_weights, slot_ids,
                type13, type2, act_name, cache.w3_vram, type3,
            )

        # Rare overflow (> n_scratch cold misses in a single decode batch): zero-sync CPU-computed masks!
        cold_pos = {e: i for i, e in enumerate(cold_ids)}
        acc = torch.zeros_like(x, dtype=torch.float32)
        if slot_map:
            hit_flat = [slot_map.get(e, -1) for e in ids_flat]
            hit_slots = cache.upload_slot_ids(hit_flat, tuple(safe_ids.shape), torch.int32)
            is_hit = hit_slots >= 0
            if x.shape[0] == 1:
                h_m = is_hit[0]
                h_ids = hit_slots[0, h_m].unsqueeze(0).to(safe_ids.dtype)
                h_w = topk_weights[0, h_m].unsqueeze(0)
                x_h = x
                y_h = (
                    fused_moe_gguf_op(x_h, cache.w13_vram, cache.w2_vram, h_w, h_ids, type13, type2, act_name)
                    if cache.w3_vram is None
                    else fused_moe_gguf_op(
                        x_h, cache.w13_vram, cache.w2_vram, h_w, h_ids, type13, type2, act_name, cache.w3_vram, type3
                    )
                )
                acc.add_(y_h.float())
            else:
                h_ids = torch.where(is_hit, hit_slots, hit_slots.new_zeros(())).to(safe_ids.dtype)
                h_w = torch.where(is_hit, topk_weights, topk_weights.new_zeros(()))
                y_h = (
                    fused_moe_gguf_op(x, cache.w13_vram, cache.w2_vram, h_w, h_ids, type13, type2, act_name)
                    if cache.w3_vram is None
                    else fused_moe_gguf_op(
                        x, cache.w13_vram, cache.w2_vram, h_w, h_ids, type13, type2, act_name, cache.w3_vram, type3
                    )
                )
                acc.add_(y_h.float())

        cold_cpu = torch.tensor(cold_ids, dtype=torch.long)
        w13_c = _stage_and_copy_experts(w13_host, cold_cpu, dev, "w13")
        w2_c = _stage_and_copy_experts(w2_host, cold_cpu, dev, "w2")
        w3_c = _stage_and_copy_experts(w3_host, cold_cpu, dev, "w3") if w3_host is not None else None
        cold_flat = [cold_pos.get(e, -1) for e in ids_flat]
        cold_slots = cache.upload_slot_ids(cold_flat, tuple(safe_ids.shape), torch.int32)
        is_cold = cold_slots >= 0
        if x.shape[0] == 1:
            c_m = is_cold[0]
            c_ids = cold_slots[0, c_m].unsqueeze(0).to(safe_ids.dtype)
            c_w = topk_weights[0, c_m].unsqueeze(0)
            y_c = (
                fused_moe_gguf_op(x, w13_c, w2_c, c_w, c_ids, type13, type2, act_name)
                if w3_c is None
                else fused_moe_gguf_op(x, w13_c, w2_c, c_w, c_ids, type13, type2, act_name, w3_c, type3)
            )
            acc.add_(y_c.float())
        else:
            c_ids = torch.where(is_cold, cold_slots, cold_slots.new_zeros(())).to(safe_ids.dtype)
            c_w = torch.where(is_cold, topk_weights, topk_weights.new_zeros(()))
            y_c = (
                fused_moe_gguf_op(x, w13_c, w2_c, c_w, c_ids, type13, type2, act_name)
                if w3_c is None
                else fused_moe_gguf_op(x, w13_c, w2_c, c_w, c_ids, type13, type2, act_name, w3_c, type3)
            )
            acc.add_(y_c.float())
        return acc.to(x.dtype)

    flat_ids = safe_ids.reshape(-1)
    unique_e, inv, counts_e = torch.unique(
        flat_ids, sorted=True, return_inverse=True, return_counts=True
    )
    inv_2d = inv.reshape_as(safe_ids).to(safe_ids.dtype)
    unique_cpu = unique_e.to(device="cpu", dtype=torch.long)
    u = int(unique_cpu.numel())

    if u <= chunk_e:
        if cache is not None:
            unique_list = unique_cpu.tolist()
            counts_list = counts_e.to(device="cpu", dtype=torch.long).tolist()
            slot_map, cold_ids = cache.prepare_step_unified(unique_list, counts_list)
            if not cold_ids:
                # 100% of active experts are now in persistent/scratch VRAM cache slots — 0 PCIe for hits, 1 kernel!
                lut_u = cache.upload_slot_ids(
                    [slot_map[e] for e in unique_list], (u,), safe_ids.dtype
                )
                slot_ids = lut_u[inv_2d.long()]
                if cache.w3_vram is None:
                    return fused_moe_gguf_op(
                        x, cache.w13_vram, cache.w2_vram, topk_weights, slot_ids,
                        type13, type2, act_name,
                    )
                return fused_moe_gguf_op(
                    x, cache.w13_vram, cache.w2_vram, topk_weights, slot_ids,
                    type13, type2, act_name, cache.w3_vram, type3,
                )

            # Mixed step: run cached hits directly on persistent VRAM pool + stage ONLY overflow cold misses!
            cold_pos = {e: i for i, e in enumerate(cold_ids)}
            acc = torch.zeros_like(x, dtype=torch.float32)

            if slot_map:
                hit_lut_u = cache.upload_slot_ids(
                    [slot_map.get(e, -1) for e in unique_list], (u,), torch.int32
                )
                hit_slots = hit_lut_u[inv_2d.long()]
                is_hit = hit_slots >= 0
                hit_tok = is_hit.any(dim=1)
                h_m = is_hit[hit_tok]
                h_ids = torch.where(h_m, hit_slots[hit_tok], hit_slots.new_zeros(())).to(safe_ids.dtype)
                h_w = torch.where(h_m, topk_weights[hit_tok], topk_weights.new_zeros(()))
                x_h = x[hit_tok]
                if cache.w3_vram is None:
                    y_h = fused_moe_gguf_op(
                        x_h, cache.w13_vram, cache.w2_vram, h_w, h_ids,
                        type13, type2, act_name,
                    )
                else:
                    y_h = fused_moe_gguf_op(
                        x_h, cache.w13_vram, cache.w2_vram, h_w, h_ids,
                        type13, type2, act_name, cache.w3_vram, type3,
                    )
                acc[hit_tok] += y_h.float()

            if cold_ids:
                cold_lut_u = cache.upload_slot_ids(
                    [cold_pos.get(e, -1) for e in unique_list], (u,), torch.int32
                )
                cold_slots = cold_lut_u[inv_2d.long()]
                is_cold = cold_slots >= 0
                cold_cpu = torch.tensor(cold_ids, dtype=torch.long)
                w13_c = _stage_and_copy_experts(w13_host, cold_cpu, dev, "w13")
                w2_c = _stage_and_copy_experts(w2_host, cold_cpu, dev, "w2")
                w3_c = _stage_and_copy_experts(w3_host, cold_cpu, dev, "w3") if w3_host is not None else None
                cold_tok = is_cold.any(dim=1)
                c_m = is_cold[cold_tok]
                c_ids = torch.where(c_m, cold_slots[cold_tok], cold_slots.new_zeros(())).to(safe_ids.dtype)
                c_w = torch.where(c_m, topk_weights[cold_tok], topk_weights.new_zeros(()))
                x_c = x[cold_tok]
                if w3_c is None:
                    y_c = fused_moe_gguf_op(
                        x_c, w13_c, w2_c, c_w, c_ids, type13, type2, act_name
                    )
                else:
                    y_c = fused_moe_gguf_op(
                        x_c, w13_c, w2_c, c_w, c_ids, type13, type2, act_name, w3_c, type3
                    )
                acc[cold_tok] += y_c.float()
            return acc.to(x.dtype)

        w13_sub = _stage_and_copy_experts(w13_host, unique_cpu, dev, "w13")
        w2_sub = _stage_and_copy_experts(w2_host, unique_cpu, dev, "w2")
        if w3_host is None:
            return fused_moe_gguf_op(
                x, w13_sub, w2_sub, topk_weights, inv_2d, type13, type2, act_name
            )
        w3_sub = _stage_and_copy_experts(w3_host, unique_cpu, dev, "w3")
        return fused_moe_gguf_op(
            x, w13_sub, w2_sub, topk_weights, inv_2d, type13, type2, act_name,
            w3_sub, type3,
        )

    # PREFILL / LARGE-BATCH PATH (u > chunk_e):
    # When adaptive cache is attached, execute ALL already-resident VRAM experts directly on
    # `cache.w13_vram`/`cache.w2_vram` with ZERO PCIe transfer, then stream ONLY missing experts!
    acc = torch.zeros_like(x, dtype=torch.float32)
    zeros_w = torch.zeros_like(topk_weights)
    if cache is not None:
        unique_list_all = unique_cpu.tolist()
        counts_cpu_all = counts_e.to(device="cpu", dtype=torch.long).tolist()
        res_map, miss_ids, miss_counts = cache.split_resident_and_missing(unique_list_all, counts_cpu_all)

        def _run_prefill_chunked(x_in, w13_in, w2_in, w_in, id_in, w3_in):
            # Bound transient run_iq_moe_cuda fp32 intermediate buffers during long prefills
            # when an adaptive cache is occupying most of VRAM alongside KV cache.
            t_in = int(x_in.shape[0])
            if t_in <= 512:
                if w3_in is None:
                    return fused_moe_gguf_op(
                        x_in, w13_in, w2_in, w_in, id_in, type13, type2, act_name
                    )
                return fused_moe_gguf_op(
                    x_in, w13_in, w2_in, w_in, id_in, type13, type2, act_name, w3_in, type3
                )
            out_chunks = torch.empty_like(x_in)
            for t0 in range(0, t_in, 512):
                t1 = min(t0 + 512, t_in)
                if w3_in is None:
                    out_chunks[t0:t1] = fused_moe_gguf_op(
                        x_in[t0:t1], w13_in, w2_in, w_in[t0:t1], id_in[t0:t1],
                        type13, type2, act_name,
                    )
                else:
                    out_chunks[t0:t1] = fused_moe_gguf_op(
                        x_in[t0:t1], w13_in, w2_in, w_in[t0:t1], id_in[t0:t1],
                        type13, type2, act_name, w3_in, type3,
                    )
            return out_chunks

        # 1. Zero-PCIe resident pass over all cached experts (typically 50%-75% of all experts!)
        if res_map:
            res_lut_u = cache.upload_slot_ids(
                [res_map.get(e, -1) for e in unique_list_all], (u,), torch.int32
            )
            res_slots = res_lut_u[inv_2d.long()]
            is_res = res_slots >= 0
            tok_mask = is_res.any(dim=1)
            if bool(tok_mask.any()):
                m_sub = is_res[tok_mask]
                w_sub = torch.where(m_sub, topk_weights[tok_mask], zeros_w[tok_mask])
                id_sub = torch.where(m_sub, res_slots[tok_mask], res_slots.new_zeros(())).to(safe_ids.dtype)
                y_res = _run_prefill_chunked(
                    x[tok_mask], cache.w13_vram, cache.w2_vram, w_sub, id_sub, cache.w3_vram
                )
                acc[tok_mask] += y_res.float()
                del y_res

        # 2. Stream ONLY the missing experts from CPU RAM in chunks of `chunk_e` (2x-3x less PCIe DMA!)
        n_miss = len(miss_ids)
        if n_miss > 0:
            miss_pos = {e: i for i, e in enumerate(miss_ids)}
            miss_lut_u = cache.upload_slot_ids(
                [miss_pos.get(e, -1) for e in unique_list_all], (u,), torch.int32
            )
            miss_inv_2d = miss_lut_u[inv_2d.long()]
            zeros_m = torch.zeros_like(miss_inv_2d)
            for c0 in range(0, n_miss, chunk_e):
                c1 = min(c0 + chunk_e, n_miss)
                in_chunk = (miss_inv_2d >= c0) & (miss_inv_2d < c1)
                tok_mask = in_chunk.any(dim=1)
                if not bool(tok_mask.any()):
                    continue
                ids_c = torch.tensor(miss_ids[c0:c1], dtype=torch.long)
                w13_c = _stage_and_copy_experts(w13_host, ids_c, dev, "w13")
                w2_c = _stage_and_copy_experts(w2_host, ids_c, dev, "w2")
                w3_c = _stage_and_copy_experts(w3_host, ids_c, dev, "w3") if w3_host is not None else None
                cache.prime_from_gpu_chunk(
                    miss_ids[c0:c1], miss_counts[c0:c1], w13_c, w2_c, w3_c
                )
                m_sub = in_chunk[tok_mask]
                w_sub = torch.where(m_sub, topk_weights[tok_mask], zeros_w[tok_mask])
                id_sub = torch.where(m_sub, miss_inv_2d[tok_mask] - c0, zeros_m[tok_mask]).to(safe_ids.dtype)
                y_sub = _run_prefill_chunked(
                    x[tok_mask], w13_c, w2_c, w_sub, id_sub, w3_c
                )
                acc[tok_mask] += y_sub.float()
                del y_sub
        return acc.to(x.dtype)

    zeros_id = torch.zeros_like(inv_2d)
    for c0 in range(0, u, chunk_e):
        c1 = min(c0 + chunk_e, u)
        in_chunk = (inv_2d >= c0) & (inv_2d < c1)
        tok_mask = in_chunk.any(dim=1)
        if not bool(tok_mask.any()):
            continue
        ids_c = unique_cpu[c0:c1]
        w13_c = _stage_and_copy_experts(w13_host, ids_c, dev, "w13")
        w2_c = _stage_and_copy_experts(w2_host, ids_c, dev, "w2")
        w3_c = _stage_and_copy_experts(w3_host, ids_c, dev, "w3") if w3_host is not None else None
        m_sub = in_chunk[tok_mask]
        w_sub = torch.where(m_sub, topk_weights[tok_mask], zeros_w[tok_mask])
        id_sub = torch.where(m_sub, inv_2d[tok_mask] - c0, zeros_id[tok_mask])
        if w3_c is None:
            y_sub = fused_moe_gguf_op(
                x[tok_mask], w13_c, w2_c, w_sub, id_sub, type13, type2, act_name
            )
        else:
            y_sub = fused_moe_gguf_op(
                x[tok_mask], w13_c, w2_c, w_sub, id_sub, type13, type2, act_name,
                w3_c, type3,
            )
        acc[tok_mask] += y_sub.float()
    return acc.to(x.dtype)
