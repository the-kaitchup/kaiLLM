# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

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

# MMQ types: dequantize + GEMM from a batch size on (mistral5-quant, (b): user choice for Mistral 5 Chimachima,
# 2026-12-18).  The MMQ kernels (vLLM's DP4A port of llama.cpp's, q8_1 activations) reach 6-21 TFLOP/s on GH200:
# 30-105x a BF16 GEMM at 4096 rows.  From MMQ_DEQUANT_MIN_M[type] rows on, the standard (Q4_0 .. Q8_0) and K (Q2_K ..
# Q6_K) types take the dequant branch instead, as the IQ types do: an exact dequantization (`ops.ggml_dequantize`:
# FP32 arithmetic, bit-exact with libggml) to the activation dtype, then a cuBLAS GEMM.  Below it, MMVQ / MMQ run as
# before.  The thresholds are the measured crossovers of the two paths on GH200 (quant-mistral5
# work/serve/mmq/probe_time3*: kaiLLM's own dispatch with and without the switch, CUDA graphs, every Mistral 5 Nano
# non-expert shape, head included), split by rows like mmvq_safe: per type and row group, the smallest batch size from
# which the switch lowers the model-weighted time (sum over the shapes of count x time) at every larger measured size.
# Up to 5120 rows the dequant branch wins right after MMVQ (MMQ no longer runs there); the big matrices (the head,
# attn_qkv_gate's 18432 rows, ffn_up's 12288) amortize their dequantization later.  KAILLM_MMQ_DEQUANT=0 restores MMQ
# at every batch size.
MMQ_DEQUANT = os.environ.get("KAILLM_MMQ_DEQUANT", "1") == "1"
MMQ_DEQUANT_MIN_M = {            # GGML type -> (rows <= 5120, rows > 5120)
    int(WeightType.Q4_0): (7, 24),
    int(WeightType.Q4_1): (7, 24),
    int(WeightType.Q5_0): (7, 16),
    int(WeightType.Q5_1): (7, 16),
    int(WeightType.Q8_0): (7, 10),
    int(WeightType.Q2_K): (7, 16),
    int(WeightType.Q3_K): (7, 5),
    int(WeightType.Q4_K): (7, 16),
    int(WeightType.Q5_K): (7, 10),
    int(WeightType.Q6_K): (7, 10),
}


def mmq_dequant_min_m(qweight_type: int, rows: int) -> int | None:
    """The batch size from which an MMQ type with `rows` output rows runs dequant + GEMM instead of MMQ; None: MMQ
    at every size (not an MMQ type, or KAILLM_MMQ_DEQUANT=0)."""
    if not MMQ_DEQUANT:
        return None
    thr = MMQ_DEQUANT_MIN_M.get(int(qweight_type))
    return None if thr is None else thr[int(rows) > 5120]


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


def _fused_mul_mat_gguf(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2 if qweight.shape[0] > 5120 else 6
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
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        y = ops.ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    else:
        if x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16 and qweight_type in gguf.GGML_QUANT_SIZES:
            import os as _os
            # Any M > mmvq_safe (e.g. M=3..8 for large K-quant projections where mmvq re-reads W
            # M times, or M=9..512 batched decode/spec-verify) dispatches directly to zero-SMEM-weight
            # in-register BF16 Tensor Core MMA (BM=16/32/64) instead of slow MMQ.
            _min_m = int(_os.getenv("KAILLM_GGUF_DENSE_MMA_MIN_M", "3"))
            _max_m = int(_os.getenv("KAILLM_GGUF_DENSE_MMA_MAX_M", "512"))
            if _min_m <= x.shape[0] <= _max_m:
                _bs, _ts = gguf.GGML_QUANT_SIZES[qweight_type]
                _k = qweight.shape[1] // _ts * _bs
                from ..inkling import iq_cuda as _iq_cuda
                if _iq_cuda.can_run_gguf_dense_mma(qweight_type, _k, x.device):
                    return _iq_cuda.gguf_dense_mma(
                        x, qweight, qweight_type, qweight.shape[0], _k, out_is_f32=False
                    )
        skip_mmq_turing = False
        if x.is_cuda and x.dtype == torch.float16 and qweight_type in MMQ_QUANT_TYPES:
            from ..inkling import blackwell
            if blackwell.is_turing(x.device):
                # On Turing sm_75, dequant + cuBLAS HMMA (1.2-1.6ms @ 19.4 TF on RTX 2060) beats mmq (17-19.6ms)
                # by 11-15x; on non-TC TU116, dequant(fp32) + SGEMM beats mmq at M>=32 while staying exact!
                skip_mmq_turing = x.shape[0] >= (16 if blackwell.has_tensor_cores(x.device) else 32)
        dq_min = mmq_dequant_min_m(qweight_type, qweight.shape[0]) if qweight_type in MMQ_QUANT_TYPES else None
        skip_mmq = skip_mmq_turing or (dq_min is not None and x.shape[0] >= dq_min)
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

    def _wants_humming_requant(self, layer: torch.nn.Module) -> bool:
        """Return True when env vars explicitly request Humming re-quantization on a compact GGUF layer."""
        import os

        prefix = getattr(layer, "prefix", "") or ""
        cls_name = type(layer).__name__
        is_lm_head = ("lm_head" in prefix) or (cls_name == "ParallelLMHead")
        if not is_lm_head and ("embed" in prefix or cls_name == "VocabParallelEmbedding"):
            return False
        is_mtp = (not is_lm_head) and (prefix.startswith("mtp.") or ".mtp." in prefix)
        tmb_level = int(os.environ.get("KAILLM_TRUST_ME_BRO", "0") or "0")

        def _active(val: str) -> bool:
            v = val.strip().lower()
            return bool(v) and v not in ("0", "off", "false", "none")

        if is_lm_head:
            if _active(os.environ.get("KAILLM_ACT_QUANT_LMHEAD", "")):
                return True
            q4_lm = os.environ.get("KAILLM_QWEN4_LMHEAD_QUANT", "").strip().lower()
            if _active(q4_lm) and q4_lm != "fp8":
                return True
            if tmb_level >= 1 and os.environ.get("KAILLM_T2_Q4_LMHEAD", "1") != "0":
                return True
            return False
        if is_mtp and _active(os.environ.get("KAILLM_QWEN4_MTP_DENSE_MODE", "")):
            return True
        if _active(os.environ.get("KAILLM_ACT_QUANT_DENSE", "")):
            return True
        if tmb_level >= 1 and os.environ.get("KAILLM_T2_Q4_DENSE", "1") != "0":
            return True
        return False

    def process_weights_after_loading(self, layer: torch.nn.Module):
        if hasattr(layer, "gguf_humming") and not hasattr(layer, "qweight"):
            return
        self._materialize_gguf_parameters(layer)
        qweight_type = layer.qweight_type.weight_type
        self._create_padded_weight_param(layer)
        if getattr(self.quant_config, "compact_gguf", False):
            if self._wants_humming_requant(layer):
                self._prepare_humming_weights(layer)
                if hasattr(layer, "gguf_humming"):
                    return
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
        layer_prefix = getattr(layer, "prefix", "") or (
            "lm_head" if type(layer).__name__ == "ParallelLMHead" else ""
        )
        try:
            humming_parts = [
                prepare_gguf_humming(
                    data, wtype, self.params_dtype, prefix=layer_prefix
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
        except torch.OutOfMemoryError as err:
            torch.cuda.empty_cache()
            if all(t in (UNQUANTIZED_TYPES | DEQUANT_TYPES | _NEW_TYPES) for t in shard_types):
                logger.warning_once(
                    "Falling back to GGML CUDA kernels for layer %s due to tight VRAM (%s).",
                    getattr(layer, "prefix", type(layer).__name__),
                    err,
                )
                return
            raise
        layer.gguf_humming = torch.nn.ModuleList(humming_parts)
        logger.info_once(
            "GGUF linear weights use Humming WNA16 kernels with FP32 accumulation."
        )
        # If MTP shortlist lm_head is requested on a GGUF target whose lm_head was repacked
        # to Humming, stash only the sliced shortlist rows on CPU before freeing `layer.qweight`
        # so shared-head drafts can still build the L2-resident shortlist in `load_model`.
        if (
            ("lm_head" in layer_prefix)
            and len(parts) == 1
            and int(getattr(layer, "tp_size", 1) or 1) == 1
        ):
            sl_req = int(os.environ.get("KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST", "0") or "0")
            data0, wtype0 = parts[0]
            if sl_req > 0 and torch.is_tensor(data0) and data0.ndim == 2 and data0.dtype == torch.uint8:
                from ..qwen4.mtp_quant import build_shortlist_token_ids

                sl_ids = build_shortlist_token_ids(int(data0.shape[0]), sl_req, device=data0.device)
                layer._kaillm_shortlist_src_gguf = data0.index_select(0, sl_ids).detach().cpu()
                layer._kaillm_shortlist_src_gguf_type = int(wtype0)
                layer._kaillm_shortlist_src_ids = sl_ids.detach().cpu()
                layer._kaillm_shortlist_src_vocab = int(data0.shape[0])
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
            plan = getattr(layer, "_kai_compact_plan", None)
            if plan is None:
                from .native_fused import prepare as prepare_fused

                parts = list(layer.gguf_compact)
                fused_all = prepare_fused(parts)
                if fused_all is not None:
                    plan = [("fused", fused_all, parts)]
                else:
                    # Partition mixed quantized + BF16 projections (e.g. Qwen4 QSA
                    # `[q_proj, k_proj, v_proj, indexer_bf16]`) so contiguous quantized
                    # shards still hit native fused MMVQ/MMQ instead of Triton F32 fallback!
                    plan = []
                    run: list[torch.nn.Module] = []
                    for part in parts:
                        if getattr(part, "is_quantized", False):
                            run.append(part)
                        else:
                            if run:
                                f_run = prepare_fused(run)
                                if f_run is not None:
                                    plan.append(("fused", f_run, list(run)))
                                else:
                                    for rp in run:
                                        plan.append(("part", rp, None))
                                run.clear()
                            plan.append(("part", part, None))
                    if run:
                        f_run = prepare_fused(run)
                        if f_run is not None:
                            plan.append(("fused", f_run, list(run)))
                        else:
                            for rp in run:
                                plan.append(("part", rp, None))
                layer._kai_compact_plan = plan
            if len(plan) == 1 and plan[0][0] == "fused" and plan[0][1].supports(x):
                out = plan[0][1](x)
                return out if bias is None else out + bias
            outputs = []
            for kind, runner, fallback_parts in plan:
                if kind == "fused":
                    if runner.supports(x):
                        outputs.append(runner(x))
                    else:
                        outputs.extend(p(x) for p in fallback_parts)
                else:
                    outputs.append(runner(x))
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
