# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 GGUF linears (`vllm_gguf_plugin.mistral5.linear`) on the GPU, against libggml (llama.cpp's CPU
reference, `LIB_GGML`), for every type kaiLLM runs as a linear: the 19 `_C_gguf` types and the new types MXFP4,
NVFP4, Q1_0, Q2_0, F8_E4M3.  Rows are quantized by libggml (`ggml_quantize_chunk`, a random imatrix).

  1. dequant: `ops.ggml_dequantize` to FP32 == libggml `to_float`, bit for bit, for every type: the IQ types
     through csrc/gguf, the new types and the standard / K types through Triton (csrc/gguf decodes the standard / K
     types in half arithmetic; since (b) `ops` no longer reads it for them);
  2. kernels: gguf_linear "prefill" == `_dequant_gemm` (the dispatch's dequant branch) for every quantized type on
     64 tokens, and == `_fused_mul_mat_gguf` wherever the dispatch takes that branch; "auto" ==
     `_fused_mul_mat_gguf` on 1 and 64 tokens; "decode" on 64 tokens == 64 one-token MMVQ calls, bit for bit.
     (b): the standard / K types switch from MMQ to dequant + GEMM at `mmq_dequant_min_m(type, rows)` tokens, for
     512-row and 6144-row weights (the two row groups): the dispatch equals MMQ one token below it (where MMQ runs)
     and `_dequant_gemm` at it, "prefill" is `_dequant_gemm` below it too, and MMQ's results are as accurate as
     MMVQ's (same q8_1 activations); with KAILLM_MMQ_DEQUANT off, "prefill" is MMQ again;
  3. accuracy: every path on BF16 integer activations with a +-127 in each 32-block (q8_1 keeps them exactly) vs
     float64 products of libggml's weights (rounded to BF16 on the dequant path, every prefill since (b)): max
     error / max |reference| under 2^-7 (BF16 results); fp32=True prefill (FP32 dequant, FP32 GEMM) within 1e-5;
  4. stored types are kept: F32 / F16 / BF16 weights run in their dtype (F32: FP32 GEMM, error 1e-5; F16: F16
     inputs; nothing cast to BF16), fp32=True gives FP32 results; scaled types apply the FP32 row scale after an
     FP32-result GEMM; `nbytes` is the GGUF bytes (+ 4 per row of scale).
GPU only, < 2 GB, about a minute.

    KAILLM_HY4_C_GGUF=<build>/vllm_gguf_plugin/_C_gguf.abi3.so LIB_GGML=<llama.cpp>/bin/libggml-base.so \
        $PY tests/gpu/test_mistral5_linear.py
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "runtime-source"
TYPES = {"Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8, "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13,
         "Q6_K": 14, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19, "IQ4_NL": 20, "IQ3_S": 21,
         "IQ2_S": 22, "IQ4_XS": 23, "IQ1_M": 29, "MXFP4": 39, "NVFP4": 40, "Q1_0": 41, "Q2_0": 42, "F8_E4M3": 43}
ROWS, COLS, T = 512, 3072, 64
BIG_ROWS = 6144                             # > 5120: the big-row group of mmvq_safe and the MMQ thresholds
Q8_SUM_TYPES = frozenset({3, 7})            # Q4_1 / Q5_1: their offset uses q8_1's block sum, stored in half


class _TypeTraits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                ("from_float_ref", ctypes.c_void_p)]


def load_kaillm():
    """vllm_gguf_plugin with the `_C_gguf` build of KAILLM_HY4_C_GGUF as its `_C_gguf` module."""
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("vllm_gguf_plugin._C_gguf", os.environ["KAILLM_HY4_C_GGUF"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["vllm_gguf_plugin._C_gguf"] = mod
    from vllm_gguf_plugin import ops
    from vllm_gguf_plugin.mistral5 import linear
    from vllm_gguf_plugin.quantization import linear as qlin
    assert ops._CUDA_ENABLED, "the _C_gguf build was not picked up"
    return ops, linear, qlin


class LibGGML:
    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)
        self.lib.ggml_get_type_traits.restype = ctypes.POINTER(_TypeTraits)
        self.lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                 ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]

    def traits(self, t: int) -> _TypeTraits:
        return self.lib.ggml_get_type_traits(t).contents

    def quantize(self, t: int, w: np.ndarray, imatrix: np.ndarray) -> np.ndarray:
        tr = self.traits(t)
        rows, cols = w.shape
        self.lib.ggml_quantize_init(t)
        out = np.zeros((rows, cols // tr.blck_size * tr.type_size), np.uint8)
        src = np.ascontiguousarray(w, np.float32)
        imx = np.ascontiguousarray(imatrix, np.float32)
        n = self.lib.ggml_quantize_chunk(t, src.ctypes.data, out.ctypes.data, 0, rows, cols, imx.ctypes.data)
        assert n == out.nbytes, (t, n, out.nbytes)
        return out

    def to_float(self, t: int, raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
        fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(self.traits(t).to_float)
        src = np.ascontiguousarray(raw, np.uint8)
        out = np.empty((rows, cols), np.float32)
        fn(src.ctypes.data, out.ctypes.data, rows * cols)
        return out


def exact_q8_inputs(n: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    x = torch.randint(-127, 128, (n, cols), generator=gen).float()
    x.view(n, cols // 32, 32)[:, :, 0] = 127.0 * torch.where(torch.rand(n, cols // 32, generator=gen) < 0.5, -1.0, 1.0)
    return x.bfloat16()


def rel(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.double().cpu() - want).abs().max() / want.abs().max())


def main() -> int:
    ops, L, qlin = load_kaillm()
    fused = qlin._fused_mul_mat_gguf
    gg = LibGGML(os.environ["LIB_GGML"])
    gen = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device("cuda")
    fails: list[str] = []
    x = exact_q8_inputs(T, COLS, gen).to(dev)
    x64 = x.double().cpu()
    mmvq, mmq, imx = L._sets()
    for name, t in TYPES.items():
        w = (rng.standard_normal((ROWS, COLS)) * 0.02).astype(np.float32)
        raw = gg.quantize(t, w, rng.uniform(0.5, 2.0, COLS))
        ref = gg.to_float(t, raw, ROWS, COLS)
        # 1. dequant
        got = ops.ggml_dequantize(torch.from_numpy(raw).to(dev), t, ROWS, COLS, torch.float32).cpu().numpy()
        nd = int((got.view(np.uint32) != ref.view(np.uint32)).sum())
        if nd:
            fails.append(f"{name}: dequant differs from libggml in {nd} of {ref.size} values")
        scale = torch.from_numpy(rng.uniform(0.5, 2.0, ROWS).astype(np.float32)) if t in L.SCALED else None
        gw = L.GGUFWeight.from_numpy(raw, t, ROWS, COLS, scale=scale, device=dev)
        if gw.nbytes != raw.nbytes + (0 if scale is None else 4 * ROWS):
            fails.append(f"{name}: nbytes {gw.nbytes}")
        # 2. kernels
        pre = L.gguf_linear(x, gw, "prefill")
        dec = L.gguf_linear(x, gw, "decode")
        dq_min = qlin.mmq_dequant_min_m(t, ROWS)
        if t not in L.SCALED:
            if not torch.equal(pre, L._dequant_gemm(x, gw)):
                fails.append(f"{name}: prefill != the dispatch's dequant branch")
            takes_dequant = t not in mmq or (dq_min is not None and T >= dq_min)
            if takes_dequant and T > L.mmvq_safe(t, ROWS) and not torch.equal(pre, fused(x, gw.data, t)):
                fails.append(f"{name}: prefill != _fused_mul_mat_gguf on {T} tokens")
            for n in (1, T):
                if not torch.equal(L.gguf_linear(x[:n], gw, "auto"), fused(x[:n], gw.data, t)):
                    fails.append(f"{name}: auto != _fused_mul_mat_gguf on {n} tokens")
        if t in mmq:
            for rows_g in (ROWS, BIG_ROWS):              # the two row groups of the thresholds
                if rows_g == ROWS:
                    gwg, refg = gw, ref
                else:
                    rawg = gg.quantize(t, (rng.standard_normal((rows_g, COLS)) * 0.02).astype(np.float32),
                                       rng.uniform(0.5, 2.0, COLS))
                    refg = gg.to_float(t, rawg, rows_g, COLS)
                    gwg = L.GGUFWeight.from_numpy(rawg, t, rows_g, COLS, device=dev)
                thr = qlin.mmq_dequant_min_m(t, rows_g)
                if thr is None:
                    fails.append(f"{name}: no dequant threshold for an MMQ type ({rows_g} rows)")
                    continue
                safe = L.mmvq_safe(t, rows_g)
                n1 = max(thr, safe + 1)
                xm = exact_q8_inputs(n1, COLS, gen).to(dev)
                if not torch.equal(fused(xm, gwg.data, t), L._dequant_gemm(xm, gwg)):
                    fails.append(f"{name}: the dispatch on {n1} tokens x {rows_g} rows is not dequant + GEMM")
                if n1 - 1 > safe:                       # MMQ's range: the dispatch, "auto"; "prefill" stays dequant
                    xs = xm[:n1 - 1]
                    mq = ops.ggml_mul_mat_a8(gwg.data, xs, t, rows_g)
                    if not torch.equal(fused(xs, gwg.data, t), mq) or not torch.equal(L.gguf_linear(xs, gwg), mq):
                        fails.append(f"{name}: the dispatch on {n1 - 1} tokens x {rows_g} rows is not MMQ")
                    if not torch.equal(L.gguf_linear(xs, gwg, "prefill"), L._dequant_gemm(xs, gwg)):
                        fails.append(f"{name}: prefill on {n1 - 1} tokens x {rows_g} rows is not dequant + GEMM")
                    want_m = xs.double().cpu() @ torch.from_numpy(refg).double().T
                    vq = ops.ggml_mul_mat_vec_a8(gwg.data, xs, t, rows_g)
                    em, ev = rel(mq, want_m), rel(vq, want_m)
                    if not em < 2 ** -7:
                        fails.append(f"{name}: MMQ on {n1 - 1} tokens x {rows_g} rows: rel error {em:.2e}")
                    print(f"{name:8s} {rows_g} rows: MMQ below {n1} tokens, rel error MMQ {em:.1e} MMVQ {ev:.1e} "
                          f"MMQ vs MMVQ {rel(mq, vq.double().cpu()):.1e}")
                else:
                    print(f"{name:8s} {rows_g} rows: MMVQ up to {safe} tokens, then dequant + GEMM (no MMQ)")
            qlin.MMQ_DEQUANT = False                    # KAILLM_MMQ_DEQUANT=0: MMQ on every batch size
            try:
                if not torch.equal(L.gguf_linear(x, gw, "prefill"), ops.ggml_mul_mat_a8(gw.data, x, t, ROWS)):
                    fails.append(f"{name}: MMQ dequant off, prefill is not MMQ")
            finally:
                qlin.MMQ_DEQUANT = True
        if t in mmvq:
            one = torch.cat([ops.ggml_mul_mat_vec_a8(gw.data, x[i:i + 1], t, ROWS) for i in range(T)])
            if not torch.equal(dec, one):
                fails.append(f"{name}: decode on {T} tokens != {T} one-token MMVQ calls")
        elif not torch.equal(dec, pre):
            fails.append(f"{name}: no MMVQ kernel, decode should be the prefill path")
        # 3. accuracy
        W64 = torch.from_numpy(ref).double()
        s64 = 1.0 if scale is None else scale.double()
        want_q8 = (x64 @ W64.T) * s64
        want_dq = (x64 @ torch.from_numpy(ref).bfloat16().double().T) * s64
        pre_want = want_dq                              # every prefill is dequant + GEMM since (b)
        for lbl, got_y, want in (("prefill", pre, pre_want), ("decode", dec, want_q8 if t in mmvq else want_dq)):
            e = rel(got_y, want)
            if not e < 2 ** -7:
                fails.append(f"{name} {lbl}: rel error {e:.2e}")
        # fp32=True: FP32 results, same activations
        y32 = L.gguf_linear(x, gw, "decode" if t in mmvq else "prefill", fp32=True)
        if y32.dtype != torch.float32:
            fails.append(f"{name}: fp32=True gave {y32.dtype}")
        e32 = rel(y32, want_q8 if t in mmvq else (x64 @ W64.T) * s64)
        if not e32 < (1e-3 if t in Q8_SUM_TYPES else 1e-5):
            fails.append(f"{name} fp32: rel error {e32:.2e}")
        p32 = L.gguf_linear(x, gw, "prefill", fp32=True)        # FP32 dequant + FP32 GEMM: exact products
        ep32 = rel(p32, (x64 @ W64.T) * s64)
        if p32.dtype != torch.float32 or not ep32 < 1e-5:
            fails.append(f"{name} fp32 prefill: {p32.dtype} rel error {ep32:.2e}")
        print(f"{name:8s} dequant diff {nd}  prefill {rel(pre, pre_want):.1e}  decode "
              f"{rel(dec, want_q8 if t in mmvq else want_dq):.1e}  fp32 {e32:.1e}  fp32 prefill {ep32:.1e}  "
              f"{'mmvq+' if t in mmvq else ''}{f'mmq<{dq_min}' if t in mmq else 'dequant'}")
    # 4. float types keep their dtype
    w = torch.randn(ROWS, COLS, generator=gen) * 0.02
    xf = torch.randn(T, COLS, generator=gen).bfloat16().to(dev)
    for name, t, dt in (("F32", 0, torch.float32), ("F16", 1, torch.float16), ("BF16", 30, torch.bfloat16)):
        gw = L.GGUFWeight(w.to(dt).to(dev), t, ROWS, COLS)
        y = L.gguf_linear(xf, gw, "prefill")
        y32 = L.gguf_linear(xf, gw, "prefill", fp32=True)
        want = xf.double().cpu() @ w.to(dt).double().T
        if name == "F32":
            e = rel(L.gguf_linear(xf.float(), gw, "prefill"), want)
            if not e < 1e-5:
                fails.append(f"F32: FP32 GEMM rel error {e:.2e}")
        if name == "F16" and not torch.equal(y, (xf.half() @ gw.data.T).to(torch.bfloat16)):
            fails.append("F16: not an F16 GEMM")
        e32 = rel(y32, want)
        if y32.dtype != torch.float32 or not e32 < 1e-5:
            fails.append(f"{name} fp32: {y32.dtype} rel error {e32:.2e}")
        if gw.nbytes != ROWS * COLS * torch.tensor([], dtype=dt).element_size():
            fails.append(f"{name}: nbytes {gw.nbytes}")
        print(f"{name:8s} out {y.dtype}  fp32 rel {e32:.1e}")
    # head-sized dequant chunking (>= 32768 rows): the scaled path and the IQ prefill replica chunk like the dispatch
    big = (rng.standard_normal((32768, 256)) * 0.02).astype(np.float32)
    for name in ("IQ4_XS", "NVFP4"):
        t = TYPES[name]
        raw = gg.quantize(t, big, np.ones(256))
        sc = torch.ones(32768) if t in L.SCALED else None
        gw = L.GGUFWeight.from_numpy(raw, t, 32768, 256, scale=sc, device=dev)
        xb = exact_q8_inputs(4, 256, gen).to(dev)
        yb = L.gguf_linear(xb, gw, "prefill")
        want = xb.double().cpu() @ torch.from_numpy(gg.to_float(t, raw, 32768, 256)).bfloat16().double().T
        if not rel(yb, want) < 2 ** -7:
            fails.append(f"{name} 32768 rows: rel error {rel(yb, want):.2e}")
    for f in fails:
        print("FAIL", f)
    print("OK" if not fails else f"{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
