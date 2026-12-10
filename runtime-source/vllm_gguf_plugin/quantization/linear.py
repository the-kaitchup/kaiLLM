# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import weakref

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .. import ops
from .params import (
    GGUFUninitializedWeightParameter,
    GGUFUninitializedWeightTypeParameter,
    GGUFWeightParameter,
    _gguf_ordered_shard_ids,
    _materialize_gguf_weight_parameter,
    _materialize_gguf_weight_type_parameter,
    _resolve_gguf_weight_loader,
    _resolve_gguf_weight_type_loader,
)
from .utils import (
    DEQUANT_TYPES,
    IMATRIX_QUANT_TYPES,
    MMQ_QUANT_TYPES,
    MMVQ_QUANT_TYPES,
    UNQUANTIZED_TYPES,
)

# Use vLLM's configured logger hierarchy so the selected execution backend is
# visible in normal server logs, including spawned engine processes.
logger = init_logger("vllm.gguf.linear")


from ..inkling.ggml_types import NEW_TYPES as _NEW_TYPES  # noqa: E402  (MXFP4 / NVFP4 / Q1_0 / Q2_0: dequant path)

_SCALAR_QTYPE_TO_DTYPE = {
    int(WeightType.F32): torch.float32,
    int(WeightType.F16): torch.float16,
    int(WeightType.BF16): torch.bfloat16,
}


def _view_scalar_qweight(data: torch.Tensor, qweight_type: int) -> torch.Tensor:
    """Reinterpret byte-packed unquantized shard rows back to their scalar dtype."""
    target = _SCALAR_QTYPE_TO_DTYPE.get(int(qweight_type))
    if target is not None and data.dtype == torch.uint8:
        return data.contiguous().view(target)
    return data


# AMD RDNA 3: rows from which a quantized projection is dequantized and multiplied by the BF16 GEMM instead of mmq
_RDNA_DEQUANT_MIN_ROWS = int(os.getenv("KAILLM_GGUF_RDNA_DEQUANT_MIN_ROWS", "9"))

# Activations declared by share_q8_1: id -> [weak reference, q8_1 quantization or None]
_Q8_1_SHARED: dict = {}
# AMD RDNA, decode sizes: Q8_0 weights times the 16-bit activations themselves (inkling/glue_rdna.py q8_0_gemv: float32
# sums, no q8_1 rounding of the activations and no launch for it), as the dequantize + GEMM path already does from a
# few rows up.  For every Q8_0 projection of the process or none, whether or not its input was declared to
# share_q8_1 (a declaration must not change a result).  KAILLM_GGUF_Q8_0_DIRECT_RDNA=1 / 0 sets it; unset, a model
# family turns it on at load (q8_0_direct_default: Qwen4, whose Q8_0 projections each quantize their input for one
# product: +4.4 tok/s at one request; Inkling's share one quantization and are faster through it at four requests).
_Q8_0_DIRECT_RDNA = os.environ.get("KAILLM_GGUF_Q8_0_DIRECT_RDNA", "") == "1"


def share_q8_1(tensors, precomputed=None) -> None:
    """Declare activations that GGUF projections read unchanged (the inputs of Inkling's attention projections and
    o_proj).  When `precomputed` is given (fused RMSNorm / gate_attn q8_1 output), those quantizations are used
    directly; otherwise each is computed once on first use and reused until the next call."""
    _Q8_1_SHARED.clear()
    if not torch.version.hip:
        return
    if precomputed is None:
        for t in tensors:
            if t.is_cuda and t.dim() == 2:
                _Q8_1_SHARED[id(t)] = [weakref.ref(t), None]
        return
    for t, q in zip(tensors, precomputed, strict=True):
        if t.is_cuda and t.dim() == 2:
            _Q8_1_SHARED[id(t)] = [weakref.ref(t), q]


def _shared_q8_1(x: torch.Tensor) -> torch.Tensor | None:
    entry = _Q8_1_SHARED.get(id(x))
    if entry is None or entry[0]() is not x:
        return None
    if entry[1] is None:
        entry[1] = ops.ggml_quantize_q8_1(x)
    return entry[1]


def q8_0_direct_default(on: bool) -> None:
    """A model family's default for the direct Q8_0 products (see _Q8_0_DIRECT_RDNA); the environment variable, when
    set, decides."""
    global _Q8_0_DIRECT_RDNA
    if os.environ.get("KAILLM_GGUF_Q8_0_DIRECT_RDNA", "") == "":
        _Q8_0_DIRECT_RDNA = bool(on)


def _fused_mul_mat_gguf(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2 if qweight.shape[0] > 5120 else 6
        if torch.version.hip and mmvq_safe < x.shape[0] < _RDNA_DEQUANT_MIN_ROWS and x.dtype == torch.bfloat16:
            from ..inkling import blackwell
            # AMD RDNA 3: the matvec kernel passes over the weights once for up to 4 vectors, and mmq loses to it at
            # every row count below the dequantize + GEMM threshold (8 rows: 4 requests with a draft token each).
            if blackwell.is_rocm_rdna(x.device):
                mmvq_safe = _RDNA_DEQUANT_MIN_ROWS - 1
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    if qweight_type in UNQUANTIZED_TYPES:
        qweight = _view_scalar_qweight(qweight, qweight_type)
        if qweight.dtype != x.dtype:
            qweight = qweight.to(x.dtype)
        if (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and qweight.dtype == x.dtype
                and x.ndim == 2 and 1 <= x.shape[0] <= 16 and x.shape[1] == 2304
                and qweight.shape[0] <= 64):
            from ..inkling import blackwell
            if blackwell.enabled(x):                     # Inkling's skinny BF16/FP16 projections
                from ..inkling.glue_cuda import skinny_bf16_gemv
                return skinny_bf16_gemv(x, qweight)
        # On non-TC Turing (GTX 16xx TU116), cuBLAS FP16 GEMM stalls at 0.49 TF while FP32 SGEMM hits 2.33 TF (4.8x).
        if x.is_cuda and x.dtype == torch.float16 and x.shape[0] >= 16:
            from ..inkling import blackwell
            if not blackwell.has_tensor_cores(x.device):
                n = qweight.shape[0]
                xf = x.float()
                if n >= 16384:
                    y = torch.empty((x.shape[0], n), dtype=torch.float16, device=x.device)
                    chunk = 8192
                    for row0 in range(0, n, chunk):
                        row1 = min(row0 + chunk, n)
                        y[:, row0:row1] = torch.mm(xf, qweight[row0:row1].float().T).to(torch.float16)
                    return y
                return torch.mm(xf, qweight.float().T).to(torch.float16)
        return x @ qweight.T
    if (_Q8_0_DIRECT_RDNA and qweight_type == WeightType.Q8_0 and torch.version.hip and x.is_cuda and x.ndim == 2
            and 1 <= x.shape[0] <= 16 and x.dtype in (torch.bfloat16, torch.float16) and x.shape[1] % 32 == 0
            and (x.shape[1] >= 2048 or x.shape[1] in (32, 64, 128, 256, 512, 1024))
            and qweight.dtype == torch.uint8 and qweight.ndim == 2 and qweight.shape[1] == x.shape[1] // 32 * 34):
        from ..inkling import blackwell
        if blackwell.is_rocm_rdna(x.device):
            from ..inkling import glue_rdna
            return glue_rdna.q8_0_gemv(x, qweight, qweight.shape[0])
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        quant_x = _shared_q8_1(x) if _Q8_1_SHARED else None
        y = ops.ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0], quant_x)
    else:
        skip_mmq = False
        if x.is_cuda and x.dtype == torch.float16 and qweight_type in MMQ_QUANT_TYPES:
            from ..inkling import blackwell
            if blackwell.is_turing(x.device):
                # On Turing sm_75, dequant + cuBLAS HMMA (1.2-1.6ms @ 19.4 TF on RTX 2060) beats mmq (17-19.6ms)
                # by 11-15x; on non-TC TU116, dequant(fp32) + SGEMM beats mmq at M>=32 while staying exact!
                skip_mmq = x.shape[0] >= (16 if blackwell.has_tensor_cores(x.device) else 32)
        elif (x.is_cuda and x.dtype == torch.bfloat16 and x.shape[0] >= _RDNA_DEQUANT_MIN_ROWS
                and qweight_type in MMQ_QUANT_TYPES):
            from ..inkling import blackwell
            # On AMD RDNA 3 (ROCm), dequantize + the BF16 GEMM (hipBLASLt, WMMA) beats mmq from a few rows up, and
            # multiplies the BF16 activations themselves instead of their q8_1 rounding.
            skip_mmq = blackwell.is_rocm_rdna(x.device)
        if qweight_type in MMQ_QUANT_TYPES and not skip_mmq:
            y = ops.ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
        elif qweight_type in DEQUANT_TYPES or qweight_type in _NEW_TYPES:
            block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
            k = qweight.shape[1] // type_size * block_size
            n = qweight.shape[0]
            use_f32_sgemm = False
            if x.is_cuda and x.dtype == torch.float16 and x.shape[0] >= 16:
                from ..inkling import blackwell
                use_f32_sgemm = not blackwell.has_tensor_cores(x.device)
            if use_f32_sgemm:
                # Dequantize directly to FP32 + cuBLAS SGEMM (2.33 TF vs 0.49 TF FP16 on TU116 -> 4.8x faster!).
                xf = x.float()
                if n >= 16384:
                    y = torch.empty((x.shape[0], n), dtype=torch.float16, device=x.device)
                    chunk = 8192
                    for row0 in range(0, n, chunk):
                        row1 = min(row0 + chunk, n)
                        w_chunk = ops.ggml_dequantize(
                            qweight[row0:row1].contiguous(), qweight_type, row1 - row0, k, torch.float32
                        )
                        y[:, row0:row1] = torch.mm(xf, w_chunk.T).to(torch.float16)
                else:
                    weight = ops.ggml_dequantize(qweight, qweight_type, n, k, torch.float32)
                    y = torch.mm(xf, weight.T).to(torch.float16)
            elif n >= 32768 and x.is_cuda:
                # Chunk large vocab/lm_head matrices so transient FP16/BF16 dequant stays ~36 MiB on 6 GB GPUs.
                y = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
                chunk = 8192
                for row0 in range(0, n, chunk):
                    row1 = min(row0 + chunk, n)
                    w_chunk = ops.ggml_dequantize(
                        qweight[row0:row1].contiguous(), qweight_type, row1 - row0, k, x.dtype
                    )
                    torch.mm(x, w_chunk.T, out=y[:, row0:row1])
            else:
                weight = ops.ggml_dequantize(qweight, qweight_type, n, k, x.dtype)
                y = x @ weight.T
        else:
            qweight_type = WeightType(qweight_type)
            raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    return y


def _fused_mul_mat_gguf_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
) -> torch.Tensor:
    return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)


def _gguf_concat_projections(parts: list[torch.Tensor]) -> torch.Tensor:
    """Keep merged projection layout stable across compiled graph boundaries.

    Inductor can eliminate a cat followed by split and return a contiguous
    individual projection where a later graph expects a strided merged view.
    Qwen3.5 passes that view across its GDN attention custom-op boundary. Keep
    this small concatenation opaque so real and fake output strides agree.
    """
    return torch.cat(parts, dim=-1)


def _gguf_concat_projections_fake(parts: list[torch.Tensor]) -> torch.Tensor:
    return parts[0].new_empty(
        (*parts[0].shape[:-1], sum(part.shape[-1] for part in parts))
    )


try:
    direct_register_custom_op(
        op_name="_fused_mul_mat_gguf",
        op_func=_fused_mul_mat_gguf,
        fake_impl=_fused_mul_mat_gguf_fake,
    )
    fused_mul_mat_gguf = torch.ops.vllm._fused_mul_mat_gguf
    direct_register_custom_op(
        op_name="_gguf_concat_projections",
        op_func=_gguf_concat_projections,
        fake_impl=_gguf_concat_projections_fake,
    )
except AttributeError as error:
    raise error


@register_weight_loader_v2_supported_method
class _MergedGGUFPart(torch.nn.Module):
    """Pre-coalesced contiguous shard slice of a mixed-type GGUF merged linear."""

    def __init__(self, qweight: torch.Tensor, qtype: int):
        super().__init__()
        self.register_buffer("qweight", qweight)
        self.qtype = int(qtype)


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF."""

    operator_role = "body"

    def __init__(self, quant_config):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del input_size, output_size
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)
        fallback_weight_loader = extra_weight_attrs.pop("weight_loader", None)
        weight_loader = _resolve_gguf_weight_loader(layer, fallback_weight_loader)
        assert weight_loader is not None

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "weight_loader": weight_loader,
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "tp_rank": layer.tp_rank,
                "tp_size": layer.tp_size,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        weight_loader_type = _resolve_gguf_weight_type_loader(
            layer, fallback_weight_loader
        )
        assert weight_loader_type is not None
        qweight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            qweight_type,
            {
                "weight_loader": weight_loader_type,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": len(output_partition_sizes),
                "tp_rank": layer.tp_rank,
                "tp_size": layer.tp_size,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        if (hasattr(layer, "gguf_humming") or hasattr(layer, "_gguf_merged_parts")) and not hasattr(layer, "qweight"):
            return
        self._materialize_gguf_parameters(layer)
        qweight_type = layer.qweight_type.weight_type
        self._create_padded_weight_param(layer)
        if getattr(self.quant_config, "compact_gguf", False):
            self._prepare_compact_weights(layer)
            return
        self._prepare_humming_weights(layer)
        accelerated = hasattr(layer, "gguf_humming") or hasattr(
            layer, "gguf_packed_embedding"
        )
        if not accelerated:
            shard_types = [
                layer.qweight_type.shard_weight_type.get(idx, qweight_type)
                for idx in layer.qweight.shard_id
            ] or [qweight_type]
            for shard_type in shard_types:
                if shard_type not in (UNQUANTIZED_TYPES | DEQUANT_TYPES | _NEW_TYPES):
                    name = WeightType(shard_type).name
                    raise ValueError(
                        f"GGUF type {name} requires the Humming CUDA backend "
                        f"for layer {type(layer).__name__}."
                    )
            self._prepare_merged_gguf_parts(layer)

    def _prepare_merged_gguf_parts(self, layer: torch.nn.Module) -> None:
        """Pre-slice and coalesce consecutive same-type shards of mixed-type merged GGUF linears at load time."""
        if (
            os.environ.get("KAILLM_GGUF_COALESCE_SHARDS", "1") == "0"
            or getattr(layer, "_gguf_keep_embedding_weight", False)
            or not hasattr(layer, "qweight")
        ):
            return
        qweight = layer.qweight
        shard_id = getattr(qweight, "shard_id", ())
        shard_offset_map = getattr(qweight, "shard_offset_map", None)
        if not shard_id or len(shard_id) <= 1 or not shard_offset_map:
            return
        ordered = ["q", "k", "v"] if ("q" in shard_id and len(shard_id) == 3) else list(shard_id)
        fallback = layer.qweight_type.weight_type
        shard_types = [
            layer.qweight_type.shard_weight_type.get(idx, fallback) for idx in ordered
        ]
        if len(set(shard_types)) <= 1:
            return
        parts: list[tuple[torch.Tensor, int]] = []
        for idx, wtype in zip(ordered, shard_types):
            start, end, width = shard_offset_map[idx]
            part = qweight[start:end, :width].contiguous()
            if parts and parts[-1][1] == wtype and parts[-1][0].shape[1] == part.shape[1]:
                parts[-1] = (torch.cat((parts[-1][0], part), dim=0).contiguous(), wtype)
            else:
                parts.append((part, wtype))
        layer._gguf_merged_parts = torch.nn.ModuleList(
            [_MergedGGUFPart(data, wtype) for data, wtype in parts]
        )
        layer._gguf_mmvq_part_count = sum(1 for _, wtype in parts if wtype in MMVQ_QUANT_TYPES)
        del layer.qweight

    def _prepare_compact_weights(self, layer: torch.nn.Module) -> None:
        from .compact import PackedGGUFLinear

        weight = layer.qweight
        fallback = layer.qweight_type.weight_type
        if weight.shard_id and hasattr(weight, "shard_offset_map"):
            parts = []
            for idx in weight.shard_id:
                start, end, width = weight.shard_offset_map[idx]
                wtype = layer.qweight_type.shard_weight_type.get(idx, fallback)
                data = _view_scalar_qweight(weight[start:end, :width].contiguous(), wtype)
                parts.append(
                    PackedGGUFLinear(
                        data,
                        wtype,
                        self.params_dtype,
                        role=self.operator_role,
                        canonical_rounding=getattr(
                            self.quant_config, "canonical_gguf_rounding", False
                        ),
                    )
                )
        else:
            parts = [
                PackedGGUFLinear(
                    _view_scalar_qweight(weight, fallback),
                    fallback,
                    self.params_dtype,
                    role=self.operator_role,
                    canonical_rounding=getattr(
                        self.quant_config, "canonical_gguf_rounding", False
                    ),
                )
            ]
        layer.gguf_compact = torch.nn.ModuleList(parts)
        del layer.qweight
        logger.info_once("GGUF weights use compact wire-format CUDA kernels.")

    def _prepare_humming_weights(self, layer: torch.nn.Module) -> None:
        if not current_platform.is_cuda() or self.params_dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            return
        from .humming import (
            SUPPORTED_QUANT_TYPES,
            humming_available,
            prepare_gguf_humming,
        )

        import os
        from ..inkling import blackwell

        # On Turing sm_75 (RTX 2060 / GTX 1660), Humming WNA16 adds +665 MiB VRAM bloat & +110s boot time
        # and hits NVRTC builtin failures; compact _C_gguf mmvq (0.05ms decode) + dequant+HMMA (1.2ms prefill)
        # is both faster and saves +4 full-VRAM MoE layers on 6 GB cards.
        if (
            not humming_available()
            or not current_platform.has_device_capability(75)
            or not blackwell.has_tensor_cores(layer.qweight.device)
            or (blackwell.is_turing(layer.qweight.device) and os.environ.get("KAILLM_TURING_HUMMING", "0") != "1")
        ):
            return

        qweight = layer.qweight
        fallback_type = layer.qweight_type.weight_type
        shard_ids = qweight.shard_id
        shard_types = [
            layer.qweight_type.shard_weight_type.get(idx, fallback_type)
            for idx in shard_ids
        ] or [fallback_type]
        if not all(wtype in SUPPORTED_QUANT_TYPES for wtype in shard_types):
            return

        if len(set(shard_types)) == 1:
            parts = [(qweight, shard_types[0])]
        else:
            parts = []
            for idx, wtype in zip(shard_ids, shard_types):
                start, end, width = qweight.shard_offset_map[idx]
                part = qweight[start:end, :width].contiguous()
                if parts and parts[-1][1] == wtype:
                    parts[-1] = (torch.cat((parts[-1][0], part)), wtype)
                else:
                    parts.append((part, wtype))
        try:
            humming_parts = [
                prepare_gguf_humming(
                    data, wtype, self.params_dtype, prefix=getattr(layer, "prefix", "")
                )
                for data, wtype in parts
            ]
        except ValueError as err:
            if self.params_dtype == torch.float16:
                logger.warning_once(
                    "Falling back to GGML CUDA kernels for layer %s (%s).",
                    getattr(layer, "prefix", type(layer).__name__),
                    err,
                )
                return
            raise
        layer.gguf_humming = torch.nn.ModuleList(humming_parts)
        logger.info_once(
            "GGUF linear weights use Humming WNA16 kernels with FP32 accumulation."
        )
        if not getattr(layer, "_gguf_keep_embedding_weight", False):
            del layer.qweight

    def _materialize_gguf_parameters(self, layer: torch.nn.Module) -> None:
        self._materialize_qweight(layer)
        self._materialize_qweight_type(layer)

    def _materialize_qweight(self, layer: torch.nn.Module) -> None:
        _materialize_gguf_weight_parameter(layer, "qweight")

    def _materialize_qweight_type(self, layer: torch.nn.Module) -> None:
        _materialize_gguf_weight_type_parameter(layer, "qweight_type")

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtypes = {data.dtype for data in data_container}
            if len(dtypes) == 1:
                dtype = next(iter(dtypes))
                packed_items = data_container
            else:
                # Mixed quantized (uint8) + scalar (BF16/F16/F32) shards: pack raw row bytes
                # into uint8 so each shard retains its exact payload via shard_offset_map.
                dtype = torch.uint8
                packed_items = [
                    item if item.dtype == torch.uint8 else item.contiguous().view(torch.uint8)
                    for item in data_container
                ]
            padded_side = max(x.size(1) for x in packed_items)
            concat_side = sum(x.size(0) for x in packed_items)
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            shard_offset_map = dict[str, tuple[int, int, int]]()
            ordered_shard_ids = _gguf_ordered_shard_ids(shard_id)
            current_offset = 0
            for idx in ordered_shard_ids:
                id_in_container = shard_id_map[idx]
                start = current_offset
                end = start + packed_items[id_in_container].size(0)
                size = packed_items[id_in_container].size(1)
                padded_data[start:end, :size] = packed_items[id_in_container]
                shard_offset_map[idx] = (start, end, size)
                current_offset = end
            padded_param = GGUFWeightParameter(
                data=padded_data,
                weight_loader=qweight.weight_loader,
                input_dim=qweight.input_dim,
                output_dim=qweight.output_dim,
                tensor_shape=qweight.tensor_shape,
            )
            padded_param.data_container = []
            padded_param.shard_id = ordered_shard_ids
            padded_param.shard_id_map = dict(qweight.shard_id_map)
            padded_param.tp_rank = qweight.tp_rank
            padded_param.tp_size = qweight.tp_size
            if hasattr(qweight, "ignore_warning"):
                padded_param.ignore_warning = qweight.ignore_warning
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            qweight.data_container.clear()
            qweight.shard_id.clear()
            qweight.shard_id_map.clear()
            if qweight.data.numel() > 0:
                qweight.data = torch.empty(
                    0, dtype=qweight.dtype, device=qweight.device
                )
            layer.register_parameter("qweight", padded_param)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hasattr(layer, "gguf_compact"):
            fused = getattr(layer, "_kai_fused", None)
            if fused is None:
                from .native_fused import prepare as prepare_fused

                fused = prepare_fused(list(layer.gguf_compact)) or False
                layer._kai_fused = fused
            if fused and fused.supports(x):
                out = fused(x)
                return out if bias is None else out + bias
            outputs = [part(x) for part in layer.gguf_compact]
            out = (
                outputs[0]
                if len(outputs) == 1
                else torch.ops.vllm._gguf_concat_projections(outputs)
            )
            return out if bias is None else out + bias
        if hasattr(layer, "gguf_humming"):
            outputs = [part(x) for part in layer.gguf_humming]
            out = (
                outputs[0]
                if len(outputs) == 1
                else torch.ops.vllm._gguf_concat_projections(outputs)
            )
            return out if bias is None else out + bias

        from . import fused_mul_mat_gguf as fused_mul_mat_gguf_op

        if hasattr(layer, "_gguf_merged_parts"):
            parts = layer._gguf_merged_parts
            share_local = (
                bool(torch.version.hip)
                and x.is_cuda
                and x.dim() == 2
                and x.shape[0] < _RDNA_DEQUANT_MIN_ROWS
                and getattr(layer, "_gguf_mmvq_part_count", 0) >= 2
                and id(x) not in _Q8_1_SHARED
            )
            if share_local:
                _Q8_1_SHARED[id(x)] = [weakref.ref(x), None]
            try:
                result = [fused_mul_mat_gguf_op(x, part.qweight, part.qtype) for part in parts]
            finally:
                if share_local:
                    _Q8_1_SHARED.pop(id(x), None)
            out = result[0] if len(result) == 1 else torch.cat(result, dim=1)
            if bias is not None:
                out.add_(bias)
            return out

        shard_id = layer.qweight.shard_id
        if shard_id:
            shard_id = ["q", "k", "v"] if "q" in shard_id else shard_id
            qweight = layer.qweight
            fallback_wtype = layer.qweight_type.weight_type
            shard_weight_types = [
                layer.qweight_type.shard_weight_type.get(idx, fallback_wtype)
                for idx in shard_id
            ]
            if len(set(shard_weight_types)) == 1:
                out = fused_mul_mat_gguf_op(x, qweight, shard_weight_types[0])
                if bias is not None:
                    out.add_(bias)
                return out
            result = []
            for idx in shard_id:
                start, end, offset = layer.qweight.shard_offset_map[idx]
                qweight_type = layer.qweight_type.shard_weight_type.get(
                    idx, fallback_wtype
                )
                result.append(
                    fused_mul_mat_gguf_op(
                        x, qweight[start:end, :offset].contiguous(), qweight_type
                    )
                )
            out = torch.cat(result, axis=1)
        else:
            qweight = layer.qweight
            qweight_type = layer.qweight_type.weight_type
            out = fused_mul_mat_gguf_op(x, qweight, qweight_type)
        if bias is not None:
            out.add_(bias)
        return out
