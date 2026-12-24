# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 routed experts: sigmoid router + selection bias, top-k, normalized weights x expert_weights_scale, SITU
activation, per-expert scales, and each projection (gate_up, down) dispatched by its OWN format (files mix formats
per tensor: e.g. gate_up IQ2_S or ITQ, down NVFP4).

Stage kernels on the GPU (no host synchronisation: tokens are grouped by expert on the device):
  * GGML MMVQ / MMQ families (Q4_0..Q8_0, K-quants, IQ*): `ggml_moe_a8_vec` (any batch) / `ggml_moe_a8` (standard and
    K-quants above 64 tokens), the existing Triton kernels;
  * MXFP4 / NVFP4 / Q1_0 / Q2_0 and float experts: triton/fused_moe/new_types.py (MXFP4 / NVFP4 / Q2_0 up to
    new_types.gemv_rows routed rows: one GEMV program row per routed row, no sorting; KAILLM_INKLING_GEMV_ROWS caps
    it, 0: off);
  * ITQ (itq-moe v1): inkling/itq_moe.py (decode GEMV per routed row, grouped prefill).
  * prefill-size calls (iq_mmq.min_rows() routed rows and more) of IQ1_S / IQ1_M / IQ2_* and Q2_0 / Q1_0 / NVFP4
    experts on sm_86: int8 tensor-core grouped GEMMs of Q8_1 activations (triton/fused_moe/iq_mmq.py).
CPU (tests): dequantized weight x activations per selected expert.
"""

from __future__ import annotations

import os

import torch
from torch import nn

from . import ggml_types as G
from . import blackwell

_FLOAT = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}
GEMV_ROWS = int(os.environ.get("KAILLM_INKLING_GEMV_ROWS", "4096"))      # cap over new_types.GEMV_TILES


def route(x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor | None, top_k: int, w_scale: float):
    """(ids [T, k] int64, weights [T, k] float32); router [E, D] float32 (llama.cpp: router in F32)."""
    return route_from_logits(x.float() @ router.float().t(), bias, top_k, w_scale)


def route_from_logits(logits, bias, top_k, w_scale):
    probs = torch.sigmoid(logits)
    sel = probs + bias.float() if bias is not None else probs
    ids = sel.topk(top_k, dim=-1).indices
    w = probs.gather(1, ids)
    w = w / (w.sum(-1, keepdim=True) + 1e-20)
    if w_scale not in (0.0, 1.0):
        w = w * w_scale
    return ids, w


def situ(gate: torch.Tensor, up: torch.Tensor, beta: float, lb: float) -> torch.Tensor:
    act = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if lb > 0:
        up = lb * torch.tanh(up / lb)
    return act * up


class ExpertStage:
    """One projection of all experts: GGUF bytes [E, rows, row_bytes] (or float [E, rows, cols]) + its GGML type."""

    def __init__(self, ggml_type: int, data: torch.Tensor, rows: int, cols: int, scale: torch.Tensor | None):
        self.type, self.rows, self.cols = int(ggml_type), rows, cols
        E = data.shape[0]
        self.data = data.reshape(E, rows, -1)
        self.iq_packed = None
        self.scale = scale
        self.iq_gate_tiles = None
        self.iq_gate_verifier_rows = False
        self.pro_dondon_prefill = None
        self.pro_dondon_routes = {}
        self.pro_iq4_tiles = None
        self.iq4_prefill_tile = None
        self.iq4_down_prefill_2048 = False
        self.dondon_m_down_prefill = False
        self.iq4_decode_tile = None
        self.iq4_sm86_packed = False
        self.decode_rows = 1
        self.decode_route = None
        self.q8_prefill = False
        self.q8_decode_tile = None
        self._fp8_prescale: float | None = None
        self._i8_row_inv_scale: torch.Tensor | None = None
        self._gguf_moe_cuda = False

    @property
    def E(self) -> int:
        return self.data.shape[0]

    def to(self, device):
        self.data = self.data.to(device)
        self.iq_packed = None
        self._gguf_moe_cuda = False
        if blackwell.enabled(self.data):
            if os.getenv("KAILLM_INKLING_FAST_IQ_MOE", "1") != "0" and not blackwell.is_turing(self.data):
                from . import iq_moe_cuda
                if iq_moe_cuda.can_pack(self.type, self.data, self.rows, self.cols):
                    self.iq_packed = iq_moe_cuda.repack(self.data, self.type, self.rows, self.cols)
                    # no GGUF bytes left: an empty [E, rows, 0] tensor keeps the expert count (ExpertStage.E)
                    self.data = torch.empty((self.data.shape[0], self.rows, 0), dtype=torch.uint8,
                                            device=self.iq_packed.device)
                    if self.scale is not None:
                        self.scale = self.scale.to(device)
                    return self
            if ((self.data.dtype == torch.uint8 or (self.type == 30 and self.data.dtype == torch.bfloat16))
                    and os.environ.get("KAILLM_GGUF_MOE_CUDA", "1") != "0"):
                from .iq_cuda import can_run_gguf_moe_cuda
                if can_run_gguf_moe_cuda(self.type, self.cols):
                    self._gguf_moe_cuda = True
                    if self.scale is not None:
                        self.scale = self.scale.to(device)
                    return self
        self.iq_gate_tiles = None
        self.iq_gate_verifier_rows = False
        self.pro_dondon_prefill = None
        self.pro_dondon_routes = {}
        if (self.data.is_cuda and self.type in (16, 17, 18, 19, 22) and self.E == 128
                and self.rows == self.cols == 2304 and self.data.dtype == torch.uint8
                and self.data.is_contiguous()):
            from vllm.config import get_current_vllm_config_or_none
            from .. import ops
            from .iq_gate import measured_tiles, portable_tiles
            if not ops._cuda_kernel_available("ggml_moe_a8_vec", self.type):
                serving = get_current_vllm_config_or_none()
                gpu = torch.cuda.get_device_name(self.data.device)
                visible = torch.cuda.device_count()
                self.iq_gate_tiles = measured_tiles(
                    gpu, self.type, serving, visible, self.data.shape[-1])
                if self.iq_gate_tiles is not None:
                    from .dondon_5090 import released_tier
                    # The released S/M GGUFs use row-addressed IQ1/IQ2 and direct IQ3 gates.
                    self.iq_gate_verifier_rows = (
                        serving.speculative_config is not None or gpu == "NVIDIA GeForce RTX 3090"
                        or (self.type in (16, 17, 19, 22) and released_tier(serving, gpu, visible) is not None)
                    )
                override = portable_tiles(serving, self.data.device, self.type, self.data.shape[-1])
                if override is not None:
                    self.iq_gate_tiles = {**(self.iq_gate_tiles or {}), **override}
                if self.iq_gate_tiles is None and self.type in (18, 22):
                    from .pro_dondon import iq_gate_tuning

                    self.pro_dondon_prefill, self.pro_dondon_routes = iq_gate_tuning(
                        serving, gpu, visible, self.type, self.data.shape[-1], self.data.device)
        self.pro_iq4_tiles = None
        self.iq4_prefill_tile = None
        self.iq4_down_prefill_2048 = False
        self.dondon_m_down_prefill = False
        self.iq4_decode_tile = None
        self.iq4_sm86_packed = False
        self.decode_rows = 1
        self.decode_route = None
        self.q8_prefill = False
        self.q8_decode_tile = None
        self._fp8_prescale: float | None = None
        self._i8_row_inv_scale: torch.Tensor | None = None
        self._gguf_moe_cuda = False
        if (self.data.is_cuda and self.type in (8, 20) and self.data.dtype == torch.uint8
                and self.E == 128 and self.rows == 2304 and self.cols in (1152, 2304)
                and self.data.shape[2] == self.cols // 32 * (34 if self.type == 8 else 18) and self.data.is_contiguous()):
            from vllm.config import get_current_vllm_config_or_none
            from .. import ops
            from .iq4_prefill import qualified_projection_tiles
            gpu_name = torch.cuda.get_device_name(self.data.device)
            is_ampere_3090 = gpu_name.endswith('GeForce RTX 3090')
            native_vec = ops._cuda_kernel_available('ggml_moe_a8_vec', self.type)
            # The Ampere Q8 measurements used the Triton paths for both MMQ and MMVQ.
            native = (ops._cuda_gemm_kernel_available('ggml_moe_a8', self.type)
                      if self.type == 8 and is_ampere_3090 else native_vec)
            serving = get_current_vllm_config_or_none()
            visible = torch.cuda.device_count()
            if self.type == 20 and self.cols == 1152 and not native:
                from .dondon_5090 import is_dondon_m
                from .iq4_prefill import supports_down_prefill_tile

                self.dondon_m_down_prefill = is_dondon_m(serving, gpu_name, visible)
                self.iq4_down_prefill_2048 = supports_down_prefill_tile(serving, self.data.device)
            if self.dondon_m_down_prefill:
                prefill, decode = 32, None
            else:
                prefill, decode = qualified_projection_tiles(serving, gpu_name, visible, native, self.cols, self.type)
            if self.type == 20:
                if not native:
                    from .iq4_prefill import pro_projection_tiles
                    self.pro_iq4_tiles = pro_projection_tiles(serving, gpu_name, visible, self.cols)
                self.iq4_sm86_packed = is_ampere_3090
                self.iq4_prefill_tile, self.iq4_decode_tile = prefill, decode
            else:
                self.q8_prefill = is_ampere_3090 and prefill is not None
                if not native_vec:
                    self.q8_decode_tile = decode
            if decode is not None:
                self.decode_rows = serving.scheduler_config.max_num_seqs
            if self.q8_decode_tile is not None or (self.iq4_decode_tile is not None and self.cols == 1152):
                from .iq4_decode import down_route
                self.decode_route = down_route(self.data.device, self.decode_rows)
        if self.scale is not None:
            self.scale = self.scale.to(device)
        return self

    def dense(self, e: int, dtype=torch.float32) -> torch.Tensor:
        """Expert e as a float [rows, cols] matrix."""
        if self.iq_packed is not None:
            from . import iq_moe_cuda
            return iq_moe_cuda.dequant_expert_bf16(self.iq_packed, self.type, e, self.rows, self.cols).to(dtype)
        w = self.data[e]
        if self.type in _FLOAT:
            return w.reshape(self.rows, self.cols).to(dtype)
        if self.type in G.NEW_TYPES:
            return G.dequantize(w, self.type, self.cols).to(dtype)
        if w.is_cuda:
            from .. import ops
            return ops.ggml_dequantize(w.contiguous(), self.type, self.rows, self.cols, dtype)
        import gguf
        from gguf.quants import dequantize
        arr = dequantize(w.cpu().numpy(), gguf.GGMLQuantizationType(self.type))
        return torch.from_numpy(arr).reshape(self.rows, self.cols).to(device=w.device, dtype=dtype)

    def _kernel(self, tokens: int) -> str:
        from ..quantization.utils import MMQ_QUANT_TYPES, MMVQ_QUANT_TYPES
        if not self.data.is_cuda:
            return "dense"
        if self.type in _FLOAT:
            return "float"
        if self.type in G.NEW_TYPES:
            return "new"
        if self.type in MMQ_QUANT_TYPES and tokens > 64:
            return "mmq"
        if self.type in MMVQ_QUANT_TYPES:
            return "mmvq"
        raise ValueError(f"no GPU MoE kernel for GGML type {self.type}")

    def run(self, x: torch.Tensor, ids: torch.Tensor, shared: bool, pass_index=None,
            out: torch.Tensor | None = None) -> torch.Tensor:
        """shared: x [T, cols] read by every slot of ids [T, k] -> [T * k, rows];
        else x [T * k, cols] (one row per slot) -> [T * k, rows].  Output x.dtype or float32."""
        if self.iq_packed is not None and x.is_cuda:
            from . import iq_moe_cuda
            return iq_moe_cuda.run_iq_moe(x, self.iq_packed, ids, self.type, self.E, self.rows, self.cols, shared)
        T, k = ids.shape
        if self._gguf_moe_cuda and x.is_cuda:
            from .iq_cuda import compute_fp8_prescale, compute_i8_row_scales, run_iq_moe_cuda
            if T * k >= 2048 and blackwell.trust_me_bro_level() >= 1:
                if blackwell.is_ampere(x.device):
                    if (
                        self._i8_row_inv_scale is None
                        and os.environ.get("KAILLM_T2_I8_MOE", "1") != "0"
                    ):
                        self._i8_row_inv_scale = compute_i8_row_scales(self.data, self.type, self.rows, self.cols)
                elif (
                    self._fp8_prescale is None
                    and os.environ.get("KAILLM_T2_FP8_MOE", "1") != "0"
                    and os.environ.get("KAILLM_T2_FP8_WSCALE") is None
                ):
                    self._fp8_prescale = compute_fp8_prescale(self.data, self.type, self.rows, self.cols)
            return run_iq_moe_cuda(
                x, self.data, ids, self.type, self.rows, self.cols, shared,
                fp8_prescale=self._fp8_prescale, i8_row_inv_scale=self._i8_row_inv_scale, out=out,
            )
        if (self.pro_iq4_tiles and T in self.pro_iq4_tiles and k == 8 and shared == (self.cols == 2304)
                and x.dtype == torch.bfloat16 and x.is_contiguous() and ids.is_contiguous()
                and ids.dtype in (torch.int32, torch.int64)):
            from .iq4_prefill import tiled_prefill
            block_m, block_n, k_blocks = self.pro_iq4_tiles[T]
            return tiled_prefill(x, self.data, ids, shared, self.rows, block_m, pro_geometry=(block_n, k_blocks))
        if (self.iq_gate_tiles and shared and k == 8 and x.dtype == torch.bfloat16
                and x.is_contiguous() and ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64)):
            tile = self.iq_gate_tiles.get(T)
            if tile is not None:
                from .iq_gate import run_projection
                return run_projection(x, self.data, ids, self.type, tile, verifier_rows=self.iq_gate_verifier_rows)
        if ((self.iq4_decode_tile or self.q8_decode_tile) and T == self.decode_rows and k == 8 and shared == (self.cols == 2304) and x.dtype == torch.bfloat16
                and x.is_contiguous() and ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64)):
            if self.q8_decode_tile is not None:
                from .q8_decode import grouped_q8_decode
                return grouped_q8_decode(x, self.data, ids, shared, self.q8_decode_tile, self.decode_route)
            if shared:
                from .iq4_decode import direct_gate_up
                return direct_gate_up(x, self.data, ids, self.iq4_decode_tile)
            from .iq4_decode import grouped_down
            return grouped_down(x, self.data, ids, self.iq4_decode_tile, self.decode_route)
        if ((self.dondon_m_down_prefill or self.iq4_down_prefill_2048) and T == 2048 and k == 8 and not shared
                and x.dtype == torch.bfloat16 and x.shape == (T * k, self.cols) and x.is_contiguous()
                and ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64)):
            from .iq4_prefill import tiled_prefill
            return tiled_prefill(x, self.data, ids, shared, self.rows, 32, self.iq4_sm86_packed)
        if ((self.iq4_prefill_tile or self.q8_prefill) and T in (512, 2048) and k == 8 and x.dtype == torch.bfloat16
                and shared == (self.cols == 2304) and not self.dondon_m_down_prefill):
            if self.q8_prefill:
                from .q8_prefill import tiled_q8_prefill
                return tiled_q8_prefill(x, self.data, ids, shared, self.rows)
            from .iq4_prefill import tiled_prefill
            return tiled_prefill(x, self.data, ids, shared, self.rows, self.iq4_prefill_tile, self.iq4_sm86_packed)
        kind = self._kernel(T if shared else T * k)
        from .. import ops
        if kind in ("float", "new"):
            from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
            from ..triton.fused_moe import new_types as N
            if kind == "new" and T * k >= 64:
                from ..triton.fused_moe import iq_mmq as Q
                if self.type in Q.nt_types() and Q.nt_enabled(x.device) and T * k >= Q.min_rows():
                    return self._run_nt_mmq(x, ids, shared)
            if kind == "new" and self.type in N.GEMV_TYPES and T * k <= min(GEMV_ROWS, N.gemv_rows(self.type)):
                xin = x if x.dtype in (torch.bfloat16, torch.float16) else x.to(torch.bfloat16)
                return N.moe_new_type_gemv(xin.contiguous(), self.data, ids.reshape(-1).to(torch.int32).contiguous(),
                                           self.type, self.rows, k if shared else 1)
            route = (ids if shared else ids.reshape(-1, 1)).to(torch.int32)
            block_m = N.moe_block_m()
            if (self.type == N.NVFP4 and not shared and (T, k, self.cols, self.rows, self.E) == (2048, 8, 1152, 2304, 128)
                    and x.dtype == torch.bfloat16 and x.is_contiguous() and self.data.is_contiguous()
                    and self.data.dtype == torch.uint8 and self.data.shape[-1] == (1152 // 64) * 36
                    and os.getenv("KAILLM_INKLING_NVFP4_PREFILL_TILE") == "1"
                    and torch.cuda.get_device_capability(x.device) == (12, 0)):
                block_m = 32
            sorted_ids, expert_ids, n_post = moe_align_block_size(route, block_m, self.E)
            xin = x if x.dtype in (torch.bfloat16, torch.float16) else x.to(torch.bfloat16)
            xin = xin.contiguous()
            if kind == "float":
                w = self.data.view(_FLOAT[self.type]).reshape(self.E, self.rows, self.cols)
                return N.moe_dense(xin, w, sorted_ids, expert_ids, self.rows, k if shared else 1, xin.shape[0],
                                   out_dtype=torch.float32)
            return N.moe_new_type(xin, self.data, sorted_ids, expert_ids, n_post, self.type, self.rows,
                                  k if shared else 1, xin.shape[0], out_dtype=torch.float32, block_m=block_m)
        if kind == "mmvq" and T * k >= 64:
            from ..quantization.utils import MMQ_QUANT_TYPES
            if self.type not in MMQ_QUANT_TYPES and self.cols % 256 == 0:
                from ..triton.fused_moe import iq_mmq as Q
                path = Q.iq_path(self.type, T * k, x.device)
                if path == "i8w":
                    return self._run_iq_i8w(x, ids, shared)
                if path == "mmq":
                    return self._run_iq_mmq(x, ids, shared)
        if kind == "mmvq":
            ids32 = ids.to(torch.int32).contiguous()            # the CUDA kernels read int32 expert ids
            if ((self.pro_dondon_prefill is not None or self.pro_dondon_routes)
                    and shared and k == 8 and x.dtype == torch.bfloat16 and x.is_contiguous()):
                prefill = self.pro_dondon_prefill if T == 512 else None
                routes = self.pro_dondon_routes.get(T)
                if prefill is not None or routes is not None:
                    from .pro_dondon import iq_gate_projection

                    return iq_gate_projection(x, self.data, ids32, self.type, self.rows, prefill, routes)
            if shared:
                return ops.ggml_moe_a8_vec(x, self.data, ids32, k, self.type, self.rows, T)
            return ops.ggml_moe_a8_vec(x, self.data, ids32.reshape(-1, 1), 1, self.type, self.rows, T * k)
        if kind == "mmq":
            from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
            block = ops.ggml_moe_get_block_size(self.type)
            flat_ids = ids if shared else ids.reshape(-1, 1)
            sorted_ids, expert_ids, n_post = moe_align_block_size(flat_ids, block, self.E)
            return ops.ggml_moe_a8(x, self.data, sorted_ids, expert_ids, n_post, self.type, self.rows,
                                   k if shared else 1, T if shared else T * k)
        flat = ids.reshape(-1)
        out = torch.zeros(flat.shape[0], self.rows, dtype=torch.float32, device=x.device)
        xin = x.float()
        for e in flat.unique().tolist():
            sel = (flat == e).nonzero(as_tuple=True)[0]
            rows_in = xin[sel // k] if shared else xin[sel]
            out[sel] = rows_in @ self.dense(e, torch.float32).t()
        return out

    def _run_iq_mmq(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        """KAILLM_INKLING_IQ_MMQ (default on sm_86): int8 tensor-core grouped GEMM of Q8_1 activations with the IQ
        codes decoded in the K loop (triton/fused_moe/iq_mmq.py; llama.cpp's MMQ products), no BF16 workspace."""
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
        from ..triton.fused_moe import iq_mmq as Q
        T, k = ids.shape
        bm, bn, st, nw = Q.tile(self.type, T * k)
        route = (ids if shared else ids.reshape(-1, 1)).to(torch.int32)
        sorted_ids, expert_ids, _ = moe_align_block_size(route, bm, self.E)
        q, s = Q.quantize_q8(x)
        out = torch.empty(T * k, self.rows, dtype=torch.float32, device=x.device)    # every routed row written
        return Q.iq_mmq(q, s, self.data, sorted_ids, expert_ids, self.type, self.rows, k if shared else 1,
                        x.shape[0], out=out, block_m=bm, block_n=bn, num_stages=st, num_warps=nw)

    def _run_iq_i8w(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        """KAILLM_INKLING_IQ_I8W (default on sm_86 above iq_mmq.max_rows()): the IQ experts decoded to exact int8 codes
        + float32 scales (ops.ggml_iq_codes, I8W_CHUNK experts at a time) and multiplied with Q8_1 activations on int8
        tensor cores (triton/fused_moe/iq_mmq.py i8w_moe_gemm; iq_mmq's products)."""
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
        from .. import ops
        from ..triton.fused_moe import iq_mmq as Q
        T, k = ids.shape
        bm, bn, st, nw = Q.i8w_tile(T * k, self.type)
        route = (ids if shared else ids.reshape(-1, 1)).to(torch.int32)
        sorted_ids, expert_ids, _ = moe_align_block_size(route, bm, self.E)
        q, s = Q.quantize_q8(x)
        out = torch.empty(T * k, self.rows, dtype=torch.float32, device=x.device)    # every routed row written once
        ch = max(1, min(Q.I8W_CHUNK, self.E))
        for c0 in range(0, self.E, ch):
            c1 = min(self.E, c0 + ch)
            n = c1 - c0
            codes, scales = ops.ggml_iq_codes(self.data[c0:c1].reshape(n * self.rows, -1), self.type, n * self.rows,
                                              self.cols)
            ec = torch.where((expert_ids >= c0) & (expert_ids < c1), expert_ids - c0, torch.full_like(expert_ids, -1))
            Q.i8w_moe_gemm(q, s, codes.view(n, self.rows, self.cols), scales.view(n, self.rows, -1), sorted_ids, ec,
                           self.rows, k if shared else 1, x.shape[0], out, block_m=bm, block_n=bn, num_stages=st,
                           num_warps=nw)
        return out

    def _run_nt_mmq(self, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
        """KAILLM_INKLING_NT_MMQ (default on sm_86): Q2_0 / Q1_0 / NVFP4 experts x Q8_1 activations on int8 tensor
        cores (triton/fused_moe/iq_mmq.py nt_mmq), the activation codes stored in the weights' code order."""
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
        from ..triton.fused_moe import iq_mmq as Q
        T, k = ids.shape
        bm, bn, st, nw = Q.tile(self.type, T * k)
        route = (ids if shared else ids.reshape(-1, 1)).to(torch.int32)
        sorted_ids, expert_ids, _ = moe_align_block_size(route, bm, self.E)
        q, s = Q.quantize_q8(x, Q.NT_PERM[self.type])
        out = torch.empty(T * k, self.rows, dtype=torch.float32, device=x.device)    # every routed row written
        return Q.nt_mmq(q, s, self.data, sorted_ids, expert_ids, self.type, self.rows, k if shared else 1,
                        x.shape[0], out=out, block_m=bm, block_n=bn, num_stages=st, num_warps=nw)


def _stream_experts() -> bool:
    return os.environ.get("KAILLM_INKLING_STREAM_EXPERTS", "1") == "1"


class InklingExperts(nn.Module):
    """Routed experts of one physical layer (shared by every visit of a looped layer)."""

    def __init__(self, num_experts: int, hidden: int, ff: int, top_k: int, beta: float, lb: float, w_scale: float):
        super().__init__()
        self.E, self.D, self.F, self.k = num_experts, hidden, ff, top_k
        self.beta, self.lb, self.w_scale = beta, lb, w_scale
        self.gate_up: ExpertStage | None = None
        self.down: ExpertStage | None = None
        self.itq_gate_up = None              # inkling/itq_moe.py stages (ITQ files)
        self.itq_down = None
        self._pending: dict = {}
        # the model's device (vLLM builds the model under `with target_device:`): expert tensors go there as soon
        # as they arrive (KAILLM_INKLING_STREAM_EXPERTS, default 1) instead of all of them waiting in host memory
        # for finalize()
        self._device = torch.empty(0).device

    def offer(self, part: str, kind: str, value: torch.Tensor) -> None:
        """Collect the loader's tensors: part in (gate_up, down, gate_up_scale, down_scale), kind in (type, data)."""
        self._pending.setdefault(part, {})[kind] = value
        plan = getattr(self, "_offload_plan", None)
        skip_gpu = plan is not None and (
            plan.defer_expert_gpu or plan.is_layer_offloaded(getattr(self, "_offload_layer_idx", -1))
        )
        for stage, rows, cols in (("gate_up", 2 * self.F, self.D), ("down", self.D, self.F)):
            p = self._pending.get(stage, {})
            if "type" in p and "data" in p and getattr(self, stage) is None:
                data = p["data"]
                if _stream_experts() and not skip_gpu and data.device != self._device:
                    data = p.pop("data").to(self._device)     # drop the host copy now (same bytes on the device)
                    p["data"] = data
                setattr(self, stage, ExpertStage(int(p["type"].item()), data, rows, cols, None))

    def finalize(self, device) -> None:
        plan = getattr(self, "_offload_plan", None)
        if plan is not None and plan.is_layer_offloaded(getattr(self, "_offload_layer_idx", -1)):
            from . import expert_offload
            if expert_offload.finalize_experts_with_plan(self, device):
                return
        for stage in ("gate_up", "down"):
            st = getattr(self, stage)
            if st is None and getattr(self, "itq_" + stage) is None:
                raise ValueError(f"missing expert tensor {stage}")
            if st is not None:
                sc = self._pending.get(stage + "_scale", {}).get("data")
                st.scale = None if sc is None else sc.float().reshape(-1)
                st.to(device)
        self._pending.clear()

    def _forward_fast(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, pass_index=None,
                      out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """forward() with the fused Blackwell/Ampere ITQ & GGUF MoE paths (inkling/blackwell.py)."""
        ctrl = getattr(self, "_offload_ctrl", None)
        if ctrl is not None:
            return ctrl.forward(x, ids, weights, pass_index, out_dtype)
        return self._forward_fast_inner(x, ids, weights, pass_index, out_dtype)

    def _forward_fast_inner(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, pass_index=None,
                            out_dtype: torch.dtype | None = None, *, has_masked_ids: bool = False) -> torch.Tensor:
        T = x.shape[0]
        k = ids.shape[1]
        target_dtype = out_dtype or x.dtype
        from . import chima_verifier, glue as G
        if (x.is_cuda and os.getenv("KAILLM_INKLING_FUSED_ITQ", "1") != "0"
                and not chima_verifier.active()):
            from .itq_moe import can_fuse_itq_combine, can_fuse_itq_pair, run_fused_itq_down_combine, run_fused_itq_pair
            if can_fuse_itq_pair(self.itq_gate_up, self.itq_down, k, target_dtype):
                return run_fused_itq_pair(
                    self.itq_gate_up, self.itq_down, x, ids, weights, self.beta, self.lb,
                    has_masked_ids=has_masked_ids,
                )
        if x.is_cuda:
            _vram = blackwell.total_memory_bytes(x)
            _chunk = 512 if _vram <= 8 * (1024 ** 3) else (1024 if _vram <= 12 * (1024 ** 3) else 0)
            if _chunk and T > _chunk:
                out = torch.empty((T, self.D), dtype=target_dtype, device=x.device)
                for t0 in range(0, T, _chunk):
                    t1 = min(t0 + _chunk, T)
                    out[t0:t1] = self._forward_fast_inner(
                        x[t0:t1], ids[t0:t1], weights[t0:t1], pass_index, target_dtype)
                return out
        gate_up = self.itq_gate_up if self.itq_gate_up is not None else self.gate_up
        gu = gate_up.run(x, ids, True, pass_index)
        st = self.gate_up
        h = G.gate_up_epilogue(gu, st.scale if st is not None else None, ids, self.F, self.beta, self.lb, x.dtype)
        del gu
        if (x.is_cuda and os.getenv("KAILLM_INKLING_FUSED_ITQ", "1") != "0"
                and not chima_verifier.active()):
            from .itq_moe import can_fuse_itq_combine, run_fused_itq_down_combine
            if can_fuse_itq_combine(self.itq_down, k, target_dtype):
                return run_fused_itq_down_combine(self.itq_down, h, ids, weights)
        down = self.itq_down if self.itq_down is not None else self.down
        y = down.run(h, ids, False, pass_index)
        del h
        scale = self.down.scale if self.down is not None else None
        target_dtype = out_dtype or x.dtype
        return chima_verifier.combine(G.combine, y, weights, scale, ids, target_dtype,
                                      itq=down is self.itq_down)

    def forward(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, pass_index=None,
                out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """x [T, D] (model dtype) -> [T, D] out_dtype (default x.dtype)."""
        if blackwell.enabled(x):
            return self._forward_fast(x, ids, weights, pass_index, out_dtype)
        ctrl = getattr(self, "_offload_ctrl", None)
        if ctrl is not None:
            return ctrl.forward(x, ids, weights, pass_index, out_dtype)
        from . import chima_verifier, glue as G
        T = x.shape[0]
        k = ids.shape[1]
        gate_up = self.itq_gate_up if self.itq_gate_up is not None else self.gate_up
        gu = gate_up.run(x, ids, True, pass_index)
        st = self.gate_up
        h = G.gate_up_epilogue(gu, st.scale if st is not None else None, ids, self.F, self.beta, self.lb, x.dtype)
        del gu
        down = self.itq_down if self.itq_down is not None else self.down
        y = down.run(h, ids, False, pass_index)
        del h
        scale = self.down.scale if self.down is not None else None
        target_dtype = out_dtype or x.dtype
        return chima_verifier.combine(G.combine, y, weights, scale, ids, target_dtype,
                                      itq=down is self.itq_down)
