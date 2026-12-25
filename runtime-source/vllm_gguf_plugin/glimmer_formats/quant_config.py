# SPDX-License-Identifier: Apache-2.0
"""vLLM QuantizationConfig, LinearMethod, and LMHeadMethod for Muse-Glimmer multi-format dense serving."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cuda_ops import (
    basalt_stq_dequant_bf16,
    fitq10_dequant_bf16,
    fwht_sign_bf16,
    honey_e8_dequant_bf16,
    meta_int4_dequant_bf16,
)
from .readers import BaseGlimmerExtSource

try:
    from vllm.model_executor.layers.linear import (
        LinearBase,
        LinearMethodBase,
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
    QuantizeMethodBase = object  # type: ignore[assignment,misc]
    LinearMethodBase = object  # type: ignore[assignment,misc]
    UnquantizedLinearMethod = object  # type: ignore[assignment,misc]
    UnquantizedEmbeddingMethod = object  # type: ignore[assignment,misc]
    LinearBase = object  # type: ignore[assignment,misc]
    ParallelLMHead = object  # type: ignore[assignment,misc]
    VocabParallelEmbedding = object  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationMethods

_LM_HEAD_CHUNK_ROWS = 16384


def _bf16_cache_budget_bytes() -> int:
    if os.getenv("KAILLM_GLIMMER_EXT_CACHE_BF16", "0").strip().lower() not in ("1", "true", "yes", "on"):
        return 0
    gb = float(os.getenv("KAILLM_GLIMMER_EXT_CACHE_BUDGET_GB", "32.0"))
    return max(0, int(gb * (1024 ** 3)))


class PackedGlimmerPart(nn.Module):
    """Single quantized dense projection for fractional_q4 / fitq / basalt_stq / honey_e8."""

    def __init__(self, spec: dict[str, Any], *, cache_bf16: bool = False) -> None:
        super().__init__()
        self.kind: str = str(spec["kind"])
        self.out_features: int = int(spec["out_features"])
        self.in_features: int = int(spec["in_features"])
        self.shared_in_key: str = ""
        self._folded_rotations: bool = False
        self.register_buffer("w_bf16", None)

        if self.kind == "fractional_q4":
            self.register_buffer("packed", spec["packed"])
            self.register_buffer("scale", spec["scale"])
            self.register_buffer("offset", spec["offset"])
            self.group_size: int = int(spec["group_size"])
        elif self.kind == "fitq":
            self.register_buffer("streams", spec["streams"])
            self.register_buffer("s_row", spec["s_row"])
            if spec["sign_in"] is not None:
                self.register_buffer("sign_in", spec["sign_in"])
            else:
                self.sign_in = None
            if spec["sign_out"] is not None:
                self.register_buffer("sign_out", spec["sign_out"])
            else:
                self.sign_out = None
            self.rot_in: int = int(spec["rot_in"])
            self.rot_out: int = int(spec["rot_out"])
            self.code_id: int = int(spec["code_id"])
            self.unit: float = float(spec["unit"])
            self.shared_in_key = f"fitq:{self.rot_in}:{spec.get('sign_in_key', '')}"
        elif self.kind == "fitq_plain8":
            self.register_buffer("u8", spec["u8"])
            self.register_buffer("s_row", spec["s_row"])
            if spec["sign_in"] is not None:
                self.register_buffer("sign_in", spec["sign_in"])
            else:
                self.sign_in = None
            if spec["sign_out"] is not None:
                self.register_buffer("sign_out", spec["sign_out"])
            else:
                self.sign_out = None
            self.rot_in: int = int(spec["rot_in"])
            self.rot_out: int = int(spec["rot_out"])
            self.shared_in_key = f"fitq:{self.rot_in}:{spec.get('sign_in_key', '')}"
        elif self.kind == "basalt_stq":
            self.register_buffer("trellis_u32", spec["trellis_u32"])
            self.register_buffer("suh", spec["suh"])
            self.register_buffer("svh", spec["svh"])
            self.rate_n: int = int(spec["rate_n"])
            self.shared_in_key = f"basalt:{spec.get('suh_key', '')}"
        elif self.kind == "honey_e8":
            self.register_buffer("q", spec["q"])
            self.register_buffer("g", spec["g"])
            self.register_buffer("row_s", spec["row_s"])
            self.register_buffer("centroids", spec["centroids"])
            self.register_buffer("signs_f16", spec["signs_f16"])
        else:
            raise ValueError(f"Unsupported PackedGlimmerPart kind: {self.kind}")

        if cache_bf16:
            self._materialize_bf16_cache()

    def _fold_chunk_rotations(self, wc: torch.Tensor, r0: int, rc: int) -> torch.Tensor:
        """Fold input (right) and output (left) orthonormal FWHT + sign/scale vectors into BF16 weight chunk [rc, K].
        Unfolded forward: y = ((x * s_in) H_in @ W^T) H_out * s_out
        Since H = H^T:    y = x @ (diag(s_out) H_out W H_in diag(s_in))^T
        Applying `apply_before=False` to rows of W computes (W H_in) diag(s_in).
        Applying `apply_before=False` to rows of W^T computes (W^T H_out) diag(s_out) -> transpose gives diag(s_out) H_out W.
        """
        if self.kind in ("fitq", "fitq_plain8"):
            if self.rot_in > 1:
                wc = fwht_sign_bf16(
                    wc, block_size=self.rot_in, apply_before=False, sign_bits=self.sign_in
                )
            if self.rot_out > 1:
                so = self.sign_out[r0 // 8 : (r0 + rc) // 8] if self.sign_out is not None else None
                wc = fwht_sign_bf16(
                    wc.T.contiguous(), block_size=self.rot_out, apply_before=False, sign_bits=so
                ).T.contiguous()
        elif self.kind == "basalt_stq":
            wc = fwht_sign_bf16(wc, block_size=128, apply_before=False, vec_f16=self.suh)
            sv = self.svh[r0 : r0 + rc]
            wc = fwht_sign_bf16(
                wc.T.contiguous(), block_size=128, apply_before=False, vec_f16=sv
            ).T.contiguous()
        elif self.kind == "honey_e8":
            wc = fwht_sign_bf16(wc, block_size=512, apply_before=False, vec_f16=self.signs_f16)
        return wc

    def _materialize_bf16_cache(self) -> None:
        """Pre-dequantize AND fold all block-Hadamard rotations once at load time to BF16
        and drop packed + sign buffers so high-batch decode runs pure cuBLAS BF16 Tensor Cores."""
        dev = next(self.buffers()).device
        if self.out_features <= _LM_HEAD_CHUNK_ROWS:
            w = self._fold_chunk_rotations(self._dequant_slice(0, self.out_features), 0, self.out_features).contiguous()
        else:
            w = torch.empty((self.out_features, self.in_features), dtype=torch.bfloat16, device=dev)
            step = _LM_HEAD_CHUNK_ROWS  # 16384: exact multiple of 128..4096
            for r0 in range(0, self.out_features, step):
                rc = min(step, self.out_features - r0)
                wc = self._fold_chunk_rotations(self._dequant_slice(r0, rc), r0, rc)
                w[r0 : r0 + rc].copy_(wc)
        self.register_buffer("w_bf16", w)
        self._folded_rotations = True
        # Release quantized source buffers and folded rotation vectors
        for attr in (
            "packed", "scale", "offset", "streams", "u8", "s_row", "trellis_u32",
            "q", "g", "row_s", "centroids",
            "sign_in", "sign_out", "suh", "svh", "signs_f16",
        ):
            if attr in self._buffers:
                del self._buffers[attr]

    def prep_input(self, x2: torch.Tensor) -> torch.Tensor:
        if self._folded_rotations or self.kind == "fractional_q4":
            return x2
        if self.kind in ("fitq", "fitq_plain8"):
            if self.rot_in > 1:
                return fwht_sign_bf16(
                    x2, block_size=self.rot_in, apply_before=True, sign_bits=self.sign_in
                )
            return x2
        if self.kind == "basalt_stq":
            return fwht_sign_bf16(x2, block_size=128, apply_before=True, vec_f16=self.suh)
        if self.kind == "honey_e8":
            return fwht_sign_bf16(x2, block_size=512, apply_before=True, vec_f16=self.signs_f16)
        return x2

    def forward_prepared(self, x_in: torch.Tensor) -> torch.Tensor:
        if self.w_bf16 is not None:
            y = F.linear(x_in, self.w_bf16)
            return y if self._folded_rotations else self._post_output(y)
        if self.out_features > _LM_HEAD_CHUNK_ROWS:
            return self._forward_chunked(x_in)
        w = self._dequant_slice(0, self.out_features)
        y = F.linear(x_in, w)
        return self._post_output(y)

    def _dequant_slice(self, r0: int, rc: int) -> torch.Tensor:
        if self.kind == "fractional_q4":
            return meta_int4_dequant_bf16(
                self.packed[r0 : r0 + rc],
                self.scale[r0 : r0 + rc],
                self.offset[r0 : r0 + rc],
                group_size=self.group_size,
            )
        if self.kind == "fitq":
            # streams is [N/16, K/16, words] flattened u32; row slice must be 16-aligned
            words_per_tile_row = self.streams.numel() // (self.out_features // 16)
            st_off = (r0 // 16) * words_per_tile_row
            st_len = (rc // 16) * words_per_tile_row
            return fitq10_dequant_bf16(
                self.streams[st_off : st_off + st_len],
                self.s_row[r0 : r0 + rc],
                N=rc,
                K=self.in_features,
                code_id=self.code_id,
                unit_val=self.unit,
            )
        if self.kind == "fitq_plain8":
            return (
                (self.u8[r0 : r0 + rc].to(torch.float32) - 128.0)
                * self.s_row[r0 : r0 + rc].to(torch.float32).unsqueeze(-1)
            ).to(torch.bfloat16)
        if self.kind == "basalt_stq":
            u32_per_pair_band = (self.in_features // 16) * self.rate_n
            st_off = (r0 // 32) * u32_per_pair_band
            st_len = (rc // 32) * u32_per_pair_band
            return basalt_stq_dequant_bf16(
                self.trellis_u32[st_off : st_off + st_len],
                rows=rc,
                K=self.in_features,
                rate_n=self.rate_n,
            )
        if self.kind == "honey_e8":
            return honey_e8_dequant_bf16(
                self.q[r0 : r0 + rc],
                self.g[r0 : r0 + rc],
                self.row_s[r0 : r0 + rc],
                self.centroids,
            )
        raise RuntimeError(f"Unexpected kind {self.kind}")

    def _post_output(self, y: torch.Tensor) -> torch.Tensor:
        if self.kind in ("fitq", "fitq_plain8") and self.rot_out > 1:
            return fwht_sign_bf16(
                y, block_size=self.rot_out, apply_before=False, sign_bits=self.sign_out
            )
        if self.kind == "basalt_stq":
            return fwht_sign_bf16(y, block_size=128, apply_before=False, vec_f16=self.svh)
        return y

    def _forward_chunked(self, x_in: torch.Tensor) -> torch.Tensor:
        rows_m = x_in.shape[0]
        y_out = torch.empty((rows_m, self.out_features), dtype=x_in.dtype, device=x_in.device)
        step = _LM_HEAD_CHUNK_ROWS  # multiple of 128 and 16
        for r0 in range(0, self.out_features, step):
            rc = min(step, self.out_features - r0)
            w = self._dequant_slice(r0, rc)
            yc = F.linear(x_in, w)
            if self.kind in ("fitq", "fitq_plain8") and self.rot_out > 1:
                so = self.sign_out[r0 // 8 : (r0 + rc) // 8] if self.sign_out is not None else None
                yc = fwht_sign_bf16(yc, block_size=self.rot_out, apply_before=False, sign_bits=so)
            elif self.kind == "basalt_stq":
                yc = fwht_sign_bf16(
                    yc, block_size=128, apply_before=False, vec_f16=self.svh[r0 : r0 + rc]
                )
            y_out[:, r0 : r0 + rc].copy_(yc)
        return y_out


def _resolve_subprefixes(
    prefix: str, source: BaseGlimmerExtSource, packed_mapping: dict[str, list[str]]
) -> list[str]:
    if source.has_quant_linear(prefix):
        return [prefix]
    for packed_name, sub_names in packed_mapping.items():
        if prefix.endswith(f".{packed_name}") or prefix == packed_name:
            base = prefix[: -len(packed_name)]
            subs = [f"{base}{s}" for s in sub_names]
            if all(source.has_quant_linear(sp) for sp in subs):
                return subs
    return []


class GlimmerExtLinearMethod(LinearMethodBase):
    def __init__(self, quant_config: "GlimmerExtConfig", subprefixes: list[str], prefix: str = "") -> None:
        self.quant_config = quant_config
        self.subprefixes = subprefixes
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
        del input_size_per_partition, output_partition_sizes, input_size, output_size, extra_weight_attrs
        self.params_dtype = params_dtype
        src = self.quant_config.source
        dev = self.quant_config.device
        assert src is not None and dev is not None
        parts_list: list[PackedGlimmerPart] = []
        budget = getattr(self.quant_config, "_bf16_cache_budget_bytes", 0)
        for sp in self.subprefixes:
            spec = src.load_quant_part(sp, dev)
            need = int(spec["out_features"]) * int(spec["in_features"]) * 2
            # Always reserve 3 GiB of budget for lm_head (2.69 GiB) if budget > 3 GiB
            is_head = (sp == "lm_head") or (int(spec["out_features"]) > _LM_HEAD_CHUNK_ROWS)
            used = getattr(self.quant_config, "_bf16_cache_used_bytes", 0)
            head_reserve = (3 * (1024 ** 3)) if (budget >= 6 * (1024 ** 3) and not is_head) else 0
            do_cache = budget > 0 and (used + need + head_reserve) <= budget
            if do_cache:
                self.quant_config._bf16_cache_used_bytes = used + need
            parts_list.append(PackedGlimmerPart(spec, cache_bf16=do_cache))
        if parts_list and all(p.w_bf16 is not None and p._folded_rotations for p in parts_list):
            if len(parts_list) == 1:
                w_fused = parts_list[0].w_bf16
            else:
                w_fused = torch.cat([p.w_bf16 for p in parts_list], dim=0).contiguous()
            layer.register_buffer("glimmer_ext_w_bf16", w_fused)
            layer.glimmer_ext_parts = nn.ModuleList()
            layer._glimmer_ext_shared_in = False
        else:
            parts = nn.ModuleList(parts_list)
            layer.register_buffer("glimmer_ext_w_bf16", None)
            layer.glimmer_ext_parts = parts
            layer._glimmer_ext_shared_in = (
                len(parts) > 1
                and bool(parts[0].shared_in_key)
                and all(p.shared_in_key == parts[0].shared_in_key for p in parts)
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_fused = getattr(layer, "glimmer_ext_w_bf16", None)
        if w_fused is not None:
            x_in = x if x.dtype == w_fused.dtype else x.to(w_fused.dtype)
            b_in = None if bias is None else (bias if bias.dtype == w_fused.dtype else bias.to(w_fused.dtype))
            y = F.linear(x_in, w_fused, b_in)
            return y if y.dtype == x.dtype else y.to(x.dtype)
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1]).to(torch.bfloat16)
        parts: nn.ModuleList = layer.glimmer_ext_parts
        if len(parts) == 1:
            y2 = parts[0].forward_prepared(parts[0].prep_input(x2))
        elif getattr(layer, "_glimmer_ext_shared_in", False):
            x_in = parts[0].prep_input(x2)
            y2 = torch.cat([p.forward_prepared(x_in) for p in parts], dim=-1)
        else:
            y2 = torch.cat([p.forward_prepared(p.prep_input(x2)) for p in parts], dim=-1)
        y = y2.to(x.dtype).reshape(*orig_shape[:-1], y2.shape[-1])
        return y if bias is None else y + bias


class GlimmerExtLMHeadMethod(GlimmerExtLinearMethod):
    """Quantized `ParallelLMHead` method matching `EXL3LMHeadMethod` for vLLM `LogitsProcessor`."""

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("glimmer_ext input embeddings are kept unquantized (BF16)")

    def tie_weights(self, layer: torch.nn.Module, embed_tokens: Any):
        del layer
        return embed_tokens


class GlimmerExtConfig(QuantizationConfig):
    """vLLM QuantizationConfig for Muse-Glimmer extended formats (INT4/FITQ/Basalt-STQ/Honey-E8)."""

    def __init__(self, fmt: str = "", source_path: str = "") -> None:
        super().__init__()
        self.fmt = fmt
        self.source_path = source_path
        self.source: BaseGlimmerExtSource | None = None
        self.device: torch.device | None = None
        self._bf16_cache_budget_bytes: int = _bf16_cache_budget_bytes()
        self._bf16_cache_used_bytes: int = 0
        self.packed_modules_mapping: dict[str, list[str]] = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "gate_up_proj": ["gate_proj", "up_proj"],
        }

    def get_name(self) -> "QuantizationMethods":
        return "glimmer_ext"  # type: ignore[return-value]

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["glimmer_ext_source.json", "packed_quant_config.json", "honey_e8_codec_manifest.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GlimmerExtConfig":
        return cls(
            fmt=str(config.get("format", "")),
            source_path=str(config.get("source_path", "")),
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        if not _HAS_VLLM or self.source is None:
            return None
        if isinstance(layer, LinearBase):
            subs = _resolve_subprefixes(prefix, self.source, self.packed_modules_mapping)
            if subs:
                return GlimmerExtLinearMethod(self, subs, prefix=prefix)
            return UnquantizedLinearMethod()
        if isinstance(layer, ParallelLMHead):
            subs = _resolve_subprefixes(prefix, self.source, self.packed_modules_mapping)
            if subs:
                return GlimmerExtLMHeadMethod(self, subs, prefix=prefix)
            return UnquantizedEmbeddingMethod()
        if isinstance(layer, VocabParallelEmbedding):
            return UnquantizedEmbeddingMethod()
        return None
