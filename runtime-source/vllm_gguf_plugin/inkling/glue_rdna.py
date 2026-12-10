# SPDX-License-Identifier: Apache-2.0
"""Inkling glue kernels for AMD RDNA 3 GPUs (native/kernels/inkling_glue_rdna.cu): the fused loop controllers with an
output kernel that keeps its sums in registers (glue_cuda.py calls ctrl_fused() in place of its own library's
inkling_ctrl_fused where enabled(); the arguments and the result are the same), the gate attention fused with the q8_1
quantization of its output, the speculative drafter's 2-bit output head (q2_32_gemv), and the MoE router's GEMV and
top-8 in one launch (glue_cuda.rms_pair_route)."""

from __future__ import annotations

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from . import blackwell

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_glue_rdna.cu"
BUILD_CONTRACT = "sm86-inkling-glue-rdna-v2"

_LIBRARIES: dict[str, ctypes.CDLL] = {}


def enabled(device) -> bool:
    """An AMD RDNA GPU on ROCm, unless KAILLM_INKLING_GLUE_RDNA=0."""
    return blackwell.is_rocm_rdna(device) and os.getenv("KAILLM_INKLING_GLUE_RDNA", "1") != "0"


@lru_cache(maxsize=4)
def _build(architecture=None):
    from ..quantization.yaqa_cuda import build_cuda_library

    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_glue_rdna", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    from ..native.cuda_architecture import bind_library_architecture, device_architecture

    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None or not torch.version.hip:
        raise RuntimeError("inkling_glue_rdna kernels require an AMD GPU on ROCm")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.inkling_ctrl_fused_rdna.argtypes = [
            i, i,
            p, p, p, p,
            p, p, p, p, p, p, p, p, p,
            p, p, p, p,
            i, i, i, i, i, i, f, p,
        ]
        lib.inkling_ctrl_fused_rdna.restype = i
        for fn_name in ("inkling_gate_attn_q8_1_rdna", "inkling_gate_attn_q8_1_rdna_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, i, p, p, p, i, p]
            fn.restype = i
        for fn_name in ("inkling_q2_32_gemv_rdna", "inkling_q2_32_gemv_rdna_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, p, p, i, i, i, p]
            fn.restype = i
        for fn_name in ("inkling_rms_pair_route_rdna", "inkling_rms_pair_route_rdna_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, i, f, p, p, f, p, p, p, p, p, p, p, i, p]
            fn.restype = i
        lib.inkling_moe_shexp_epilogue_rdna.argtypes = [p, p, i, p, i, p, i, i, p]
        lib.inkling_moe_shexp_epilogue_rdna.restype = i
        for fn_name in ("inkling_topk8_softmax_256_rdna", "inkling_topk8_softmax_256_wave_rdna"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, i, i, i, p, p, i, p]
            fn.restype = i
        lib.inkling_gemv_16_2048_rdna.argtypes = [p, i, p, p, i, i, i, i, p]
        lib.inkling_gemv_16_2048_rdna.restype = i
        lib.inkling_q8_0_up_gate_mix_rdna.argtypes = [p, p, i, p, i, p, i, i, i, i, p]
        lib.inkling_q8_0_up_gate_mix_rdna.restype = i
        lib.inkling_gemv_16_rdna.argtypes = [p, i, p, p, i, i, i, i, i, f, i, p]
        lib.inkling_gemv_16_rdna.restype = i
        lib.inkling_gemv_16_up_gate_mix_rdna.argtypes = [p, i, p, p, i, p, i, i, i, i, p]
        lib.inkling_gemv_16_up_gate_mix_rdna.restype = i
        lib.inkling_itq_post_combine_conv_rdna.argtypes = [
            p, p, p, p, p, p, p, i, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong, p, i, i, p, i, p, i, i, p]
        lib.inkling_itq_post_combine_conv_rdna.restype = i
        for fn_name in ("inkling_q8_0_gemv_rdna", "inkling_q8_0_gemv_rdna_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, p, i, i, i, i, i, i, f, p]
            fn.restype = i
        for fn_name in ("inkling_rms_pair_prep_route_rdna", "inkling_rms_pair_prep_route_rdna_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, i, f, p, p, f, p, p, p, p, p, p, p, i, p, p, p, p, p]
            fn.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def ctrl_prefill_enabled(device, tokens: int) -> bool:
    """Tiled fused loop controllers for T > 32 on AMD RDNA GPUs (avoids under-occupied FP32 SGEMMs)."""
    if not enabled(device) or os.getenv("KAILLM_INKLING_CTRL_PREFILL_RDNA", "1") == "0":
        return False
    max_t = int(os.getenv("KAILLM_INKLING_CTRL_PREFILL_MAX_T", "0") or "0")
    return max_t <= 0 or tokens <= max_t


def ctrl_fused(device):
    """inkling_ctrl_fused_rdna: glue_cuda's inkling_ctrl_fused with the RDNA output kernel (and T > 32 tiling)."""
    return library(device).inkling_ctrl_fused_rdna


_ROUTE_DONE: dict[int, torch.Tensor] = {}


def router_fused_enabled(device) -> bool:
    """The router GEMV and its exact top-8 in one launch on RDNA, unless KAILLM_INKLING_ROUTER_FUSED_RDNA=0."""
    return enabled(device) and os.getenv("KAILLM_INKLING_ROUTER_FUSED_RDNA", "1") != "0"


def prep_fusable(device, stage, T: int) -> bool:
    """The ffn_norm launch can write this gate_up stage's decode input (KAILLM_INKLING_NORM_PREP_RDNA=0: never): a 2304-wide
    shared-input stage with block-256 rotation, signs and a shared (or no) post input scale, at decode row counts."""
    if not router_fused_enabled(device) or os.getenv("KAILLM_INKLING_NORM_PREP_RDNA", "1") == "0" or stage is None:
        return False
    from .itq_moe import DECODE_ROWS

    pis = getattr(stage, "pis", None)
    su = getattr(stage, "su", None)
    return (getattr(stage, "n", 0) == 2304 and getattr(stage, "block_in", 0) == 256 and su is not None
            and su.dtype == torch.int8 and su.numel() == 2304 and (pis is None or (pis.dim() == 1 and pis.dtype ==
            torch.float32 and pis.is_contiguous())) and T * 8 <= DECODE_ROWS)


def gate_gemv_enabled(device) -> bool:
    """Qwen4's router (and stacked shared-expert gate) GEMV at decode sizes through gemv_16_2048 on RDNA, unless
    KAILLM_QWEN4_GATE_GEMV_RDNA=0."""
    return enabled(device) and os.getenv("KAILLM_QWEN4_GATE_GEMV_RDNA", "1") != "0"


def gemv_16_2048(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """y [T, N] = x [T, 2048] W^T for W [N, 2048], both BF16 or both FP16 (float32 sums, rounded once)."""
    T, N = x.shape[0], w.shape[0]
    xin = x if x.stride(-1) == 1 else x.contiguous()
    y = torch.empty((T, N), dtype=x.dtype, device=x.device)
    code = library(x.device).inkling_gemv_16_2048_rdna(
        xin.data_ptr(), int(xin.stride(0)), w.data_ptr(), y.data_ptr(), int(y.stride(0)), T, N,
        1 if x.dtype == torch.float16 else 0, torch.cuda.current_stream(x.device).cuda_stream)
    if code:
        raise RuntimeError(f"inkling_gemv_16_2048_rdna failed with HIP error {code}")
    return y


def topk8_softmax_256(logits: torch.Tensor, renormalize: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights float32 [T, 8], ids int32 [T, 8]) of the softmax over 256 router logits, highest first.
    KAILLM_QWEN4_TOPK_RDNA=2: the 8-waves-a-token kernel instead of the one-wave one."""
    T = logits.shape[0]
    dev = logits.device
    lg = logits if logits.stride(-1) == 1 else logits.contiguous()
    code_dt = 1 if lg.dtype == torch.bfloat16 else (2 if lg.dtype == torch.float16 else 0)
    if code_dt == 0 and lg.dtype != torch.float32:
        lg, code_dt = lg.float().contiguous(), 0
    w = torch.empty((T, 8), dtype=torch.float32, device=dev)
    ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
    lib = library(dev)
    fn = (lib.inkling_topk8_softmax_256_rdna if os.getenv("KAILLM_QWEN4_TOPK_RDNA", "1") == "2"
          else lib.inkling_topk8_softmax_256_wave_rdna)
    code = fn(lg.data_ptr(), code_dt, int(lg.stride(0)), T, ids.data_ptr(), w.data_ptr(), 1 if renormalize else 0,
              torch.cuda.current_stream(dev).cuda_stream)
    if code:
        raise RuntimeError(f"inkling_topk8_softmax_256_rdna failed with HIP error {code}")
    return w, ids


def shexp_epilogue_enabled(device) -> bool:
    """Qwen4's MoE output (routed + sigmoid-gated shared expert) in one launch on RDNA, unless
    KAILLM_QWEN4_SHEXP_EPILOGUE_RDNA=0."""
    return enabled(device) and os.getenv("KAILLM_QWEN4_SHEXP_EPILOGUE_RDNA", "1") != "0"


def moe_shexp_epilogue(routed_f32: torch.Tensor, gate: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """bf16(bf16(routed) + bf16(bf16(sigmoid(gate)) * shared)) [T, D]: routed float32 [T, D], gate BF16 [T, 1],
    shared BF16 [T, D] (row-strided allowed)."""
    T, D = routed_f32.shape
    r = routed_f32 if routed_f32.is_contiguous() else routed_f32.contiguous()
    sh = shared if shared.stride(-1) == 1 else shared.contiguous()
    g = gate if gate.stride(-1) == 1 else gate.contiguous()
    out = torch.empty((T, D), dtype=torch.bfloat16, device=r.device)
    code = library(r.device).inkling_moe_shexp_epilogue_rdna(
        r.data_ptr(), g.data_ptr(), int(g.stride(0)), sh.data_ptr(), int(sh.stride(0)), out.data_ptr(), T, D,
        torch.cuda.current_stream(r.device).cuda_stream)
    if code:
        raise RuntimeError(f"inkling_moe_shexp_epilogue_rdna failed with HIP error {code}")
    return out


def topk_rdna_enabled(device) -> bool:
    """Qwen4's router softmax top-8 of 256 through topk8_softmax_256 on RDNA (a wave a token), unless
    KAILLM_QWEN4_TOPK_RDNA=0 (vLLM's topk_softmax); 2: the 8-waves-a-token kernel, which was no faster than
    topk_softmax end to end on the 7900 XTX.  The probabilities round differently from topk_softmax's."""
    return enabled(device) and os.getenv("KAILLM_QWEN4_TOPK_RDNA", "1") in ("1", "2")


def combine_conv_enabled(device) -> bool:
    """The experts' combine and the MoE output's conv + residual in one launch on RDNA, unless
    KAILLM_INKLING_COMBINE_CONV_RDNA=0."""
    return enabled(device) and os.getenv("KAILLM_INKLING_COMBINE_CONV_RDNA", "1") != "0"


def post_combine_conv(y_dn, sv, pos, ids32, w32, spec: dict, T: int) -> torch.Tensor:
    """itq_moe_post_combine then decode_fused.conv_add_2304 (spec: w [2304, 4], st, sidx, offset, res) in one launch:
    float32 [T, 2304], the conv state updated."""
    dev = y_dn.device
    st, sidx, res = spec["st"], spec["sidx"], spec["res"]
    wc = spec["w"] if (spec["w"].dtype == torch.float32 and spec["w"].is_contiguous()) else spec["w"].float().contiguous()
    rc = None if res is None else (res if (res.dtype == torch.float32 and res.stride(-1) == 1) else res.float().contiguous())
    st_code = 1 if st.dtype == torch.bfloat16 else (2 if st.dtype == torch.float16 else 0)
    out = torch.empty((T, 2304), dtype=torch.float32, device=dev)
    code = library(dev).inkling_itq_post_combine_conv_rdna(
        y_dn.data_ptr(), sv.data_ptr(), pos, ids32.data_ptr(), w32.data_ptr(), wc.data_ptr(), st.data_ptr(), st_code,
        int(st.stride(0)), int(st.stride(1)), int(st.stride(2)), sidx.data_ptr(), int(sidx.stride(0)),
        1 if sidx.dtype == torch.int64 else 0, None if rc is None else rc.data_ptr(), 0 if rc is None else int(rc.stride(0)),
        out.data_ptr(), int(spec["offset"]), T, torch.cuda.current_stream(dev).cuda_stream)
    if code:
        raise RuntimeError(f"inkling_itq_post_combine_conv_rdna failed with HIP error {code}")
    return out


def _aligned_copy(x: torch.Tensor) -> torch.Tensor:
    """A contiguous copy in a fresh allocation (16-byte aligned, as the kernels' vector loads need): .contiguous()
    returns the tensor itself when it is already contiguous, misaligned or not (a one-row slice of a wider tensor)."""
    return torch.empty(x.shape, dtype=x.dtype, device=x.device).copy_(x)


def q8_0_gemv(x: torch.Tensor, qweight: torch.Tensor, n: int, silu_rows: int = 0, hc: float = 1.0) -> torch.Tensor:
    """y [M, n] = x [M, K] W^T with W in Q8_0 rows (uint8 [n, K / 32 * 34]): float32 sums of the 16-bit activations
    with the file's weights (no activation quantization), for decode-sized M.  silu_rows (K >= 2048): the first
    silu_rows outputs stored as silu(y / hc) of their 16-bit value (Qwen4's hyper-connection low-rank activation)."""
    M, K = x.shape
    if K % 32 or qweight.dim() != 2 or qweight.shape[0] < n or qweight.shape[1] != K // 32 * 34 or (silu_rows and K < 2048):
        raise ValueError(f"q8_0_gemv: activations [{M}, {K}] do not fit Q8_0 rows {tuple(qweight.shape)} for {n} "
                         f"outputs (silu_rows {silu_rows})")
    is_f16 = x.dtype == torch.float16
    xin = x if (x.stride(-1) == 1 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0) else _aligned_copy(x)
    y = torch.empty((M, n), dtype=x.dtype, device=x.device)
    lib = library(x.device)
    fn = lib.inkling_q8_0_gemv_rdna_f16 if is_f16 else lib.inkling_q8_0_gemv_rdna
    code = fn(qweight.data_ptr(), xin.data_ptr(), y.data_ptr(), M, K, n, xin.stride(0), y.stride(0), int(silu_rows),
              float(hc), torch.cuda.current_stream(x.device).cuda_stream)
    if code:
        raise RuntimeError(f"inkling_q8_0_gemv_rdna failed with HIP error {code}")
    return y


def up_gate_mix_enabled(device) -> bool:
    """Qwen4's hyper-connection gate GEMV and gated mix in one launch on RDNA, unless KAILLM_QWEN4_HC_UP_MIX_RDNA=0."""
    return enabled(device) and os.getenv("KAILLM_QWEN4_HC_UP_MIX_RDNA", "1") != "0"


def q8_0_up_gate_mix(lowrank: torch.Tensor, qweight: torch.Tensor, xn: torch.Tensor) -> torch.Tensor | None:
    """out [M, HD] = mean over the 4 streams s of sigmoid(gate [s HD + d]) * xn [s HD + d], with gate [M, 4 HD] =
    lowrank [M, 256] W^T (W in Q8_0 rows, uint8 [4 HD, 272]) rounded to 16 bits as q8_0_gemv returns it: that GEMV
    and the mix of its result in one launch.  None when the shapes are not these."""
    M, K = lowrank.shape
    N = qweight.shape[0]
    if (K != 256 or N % 16 or xn.shape != (M, N) or xn.dtype != lowrank.dtype or qweight.shape[1] != 272
            or lowrank.dtype not in (torch.bfloat16, torch.float16) or not 1 <= M <= 16):
        return None
    x = lowrank
    if not (x.stride(-1) == 1 and x.data_ptr() % 16 == 0 and (M == 1 or x.stride(0) % 8 == 0)):
        x = _aligned_copy(x)
    xr = xn if xn.stride(-1) == 1 else xn.contiguous()
    out = torch.empty((M, N // 4), dtype=x.dtype, device=x.device)
    code = library(x.device).inkling_q8_0_up_gate_mix_rdna(
        qweight.data_ptr(), x.data_ptr(), int(x.stride(0)), xr.data_ptr(), int(xr.stride(0)), out.data_ptr(),
        int(out.stride(0)), M, N // 4, 1 if x.dtype == torch.float16 else 0,
        torch.cuda.current_stream(x.device).cuda_stream)
    if code:
        raise RuntimeError(f"inkling_q8_0_up_gate_mix_rdna failed with HIP error {code}")
    return out


def gemv_16_shape(k: int) -> bool:
    """Row widths gemv_16 takes: 256, or a multiple of 2048."""
    return k == 256 or (k >= 2048 and k % 2048 == 0)


def _rows_8(x: torch.Tensor) -> torch.Tensor:
    """x with unit column stride and 8-byte aligned rows (the kernels load 4 16-bit values at a time)."""
    if x.stride(-1) == 1 and x.data_ptr() % 8 == 0 and (x.shape[0] == 1 or x.stride(0) % 4 == 0):
        return x
    return x.contiguous()


def gemv_16(x: torch.Tensor, w: torch.Tensor, silu_rows: int = 0, hc: float = 1.0) -> torch.Tensor:
    """y [T, N] = x [T, K] W^T for W [N, K] in x's 16-bit type (float32 sums, rounded once), K as gemv_16_shape.
    silu_rows (K a multiple of 2048): the first outputs stored as silu(y / hc) of their 16-bit value."""
    T, K = x.shape
    N = w.shape[0]
    xin = _rows_8(x)
    y = torch.empty((T, N), dtype=x.dtype, device=x.device)
    code = library(x.device).inkling_gemv_16_rdna(
        xin.data_ptr(), int(xin.stride(0)), w.data_ptr(), y.data_ptr(), int(y.stride(0)), T, N, K, int(silu_rows),
        float(hc), 1 if x.dtype == torch.float16 else 0, torch.cuda.current_stream(x.device).cuda_stream)
    if code:
        raise RuntimeError(f"inkling_gemv_16_rdna failed with HIP error {code}")
    return y


def gemv_16_up_gate_mix(lowrank: torch.Tensor, w: torch.Tensor, xn: torch.Tensor) -> torch.Tensor | None:
    """q8_0_up_gate_mix for W [4 HD, 256] kept in the activations' 16-bit type."""
    M, K = lowrank.shape
    N = w.shape[0]
    if (K != 256 or N % 16 or w.shape[1] != 256 or w.dtype != lowrank.dtype or xn.shape != (M, N)
            or xn.dtype != lowrank.dtype or lowrank.dtype not in (torch.bfloat16, torch.float16) or not 1 <= M <= 16
            or not w.is_contiguous()):
        return None
    x = _rows_8(lowrank)
    xr = xn if xn.stride(-1) == 1 else xn.contiguous()
    out = torch.empty((M, N // 4), dtype=x.dtype, device=x.device)
    code = library(x.device).inkling_gemv_16_up_gate_mix_rdna(
        x.data_ptr(), int(x.stride(0)), w.data_ptr(), xr.data_ptr(), int(xr.stride(0)), out.data_ptr(),
        int(out.stride(0)), M, N, 1 if x.dtype == torch.float16 else 0,
        torch.cuda.current_stream(x.device).cuda_stream)
    if code:
        raise RuntimeError(f"inkling_gemv_16_up_gate_mix_rdna failed with HIP error {code}")
    return out


def route_done_counter(device: torch.device) -> torch.Tensor:
    """The fused router's completion counter on this device: one int32, 0 between launches."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    c = _ROUTE_DONE.get(idx)
    if c is None:
        c = torch.zeros(1, dtype=torch.int32, device=device)
        _ROUTE_DONE[idx] = c
    return c


_Q8_1_3072_COLS = 864  # 3072 // 32 * 9


def fused_q8_1_enabled(device) -> bool:
    """Gate attention fused with ggml q8_1 quantization on RDNA, unless KAILLM_INKLING_FUSED_Q8_1=0."""
    return enabled(device) and os.getenv("KAILLM_INKLING_FUSED_Q8_1", "1") != "0"


def gate_attn_q8_1(att: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """gate_attn_cuda plus the ggml q8_1 quantization of its [T, 3072] output in one launch."""
    T = gate.shape[0]
    dev = gate.device
    is_f16 = gate.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    a = att.reshape(T, -1)
    if not a.is_contiguous() or a.dtype not in (target_dt, torch.float32):
        a = a.float().contiguous()
    g = gate if (gate.dtype == target_dt and gate.is_contiguous()) else gate.to(target_dt).contiguous()
    out = torch.empty((T, 3072), dtype=target_dt, device=dev)
    q8 = torch.empty((T, _Q8_1_3072_COLS), dtype=torch.int32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_gate_attn_q8_1_rdna_f16 if is_f16 else lib.inkling_gate_attn_q8_1_rdna
    code = fn(a.data_ptr(), 1 if a.dtype == target_dt else 0, g.data_ptr(), out.data_ptr(), q8.data_ptr(), T, stream)
    if code:
        raise RuntimeError(f"inkling_glue_rdna gate_attn_q8_1 failed with HIP error {code}")
    return out, q8


def q2_32_gemv(qs: torch.Tensor, dm: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """2-bit asymmetric per-32 GEMV on RDNA: x [M, K] bf16/fp16 @ W_q2 [N, K]^T -> [M, N] bf16/fp16."""
    from .. import ops

    M, K = x.shape
    N = qs.shape[0]
    dev = x.device
    is_f16 = x.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    xin = x if (x.dtype == target_dt and x.is_contiguous()) else x.to(target_dt).contiguous()
    if M == 0:
        return torch.empty((0, N), dtype=target_dt, device=dev)
    q8 = ops.ggml_quantize_q8_1(xin)
    out = torch.empty((M, N), dtype=target_dt, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_q2_32_gemv_rdna_f16 if is_f16 else lib.inkling_q2_32_gemv_rdna
    code = fn(qs.data_ptr(), dm.data_ptr(), q8.data_ptr(), out.data_ptr(), K, N, M, stream)
    if code:
        raise RuntimeError(f"inkling_glue_rdna q2_32_gemv failed with HIP error {code}")
    return out
