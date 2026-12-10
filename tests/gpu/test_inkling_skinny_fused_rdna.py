# SPDX-License-Identifier: Apache-2.0
"""FusedBF16Linear (inkling/fused_proj.py) on AMD RDNA 3 GPUs for decode-sized inputs: the 2304-wide skinny GEMV
(glue_cuda.skinny_bf16_gemv, KAILLM_INKLING_SKINNY_FUSED_RDNA=1) in place of torch's linear (hipBLASLt), at
Inkling's fused rel_proj + sink_proj shape ([408, 2304]) and a few others, 1 to 16 rows, BF16 and FP16:
  - every output within one rounding of the exact (float64) product, or no further from it than torch's linear
    (outputs near zero after cancellation carry a few ulp of FP32 summation error in both);
  - with TIMES=1, the time of both per call (CUDA graph of 50 calls);
and the attention's remaining unquantized vLLM linears (fused_proj._skinny_unquantized: sink_proj [24, 2304], the
conv projections [32, 2304]) the same way, against vLLM's UnquantizedLinearMethod.
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_skinny_fused_rdna.py
"""

from __future__ import annotations

import os
import statistics
import sys

import torch


def graph_us(fn, reps=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    out = []
    for _ in range(7):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1000 / reps)
    return statistics.median(out)


def ulp(t: torch.Tensor) -> torch.Tensor:
    """The spacing of t's dtype at each value of t (as float64)."""
    a = t.abs().double().clamp_min(torch.finfo(t.dtype).tiny)
    return torch.exp2(torch.floor(torch.log2(a)) - (7 if t.dtype == torch.bfloat16 else 10))


def main():
    if not torch.version.hip:
        print("SKIP: AMD GPU on ROCm only")
        return 0
    from vllm_gguf_plugin.inkling import blackwell
    from vllm_gguf_plugin.inkling.fused_proj import FusedBF16Linear

    dev = torch.device("cuda")
    if not blackwell.is_rocm_rdna(dev):
        print("SKIP: not an RDNA GPU")
        return 0
    gen = torch.Generator().manual_seed(23)
    times = os.getenv("TIMES", "0") == "1"
    ok = True
    for N in (408, 24, 1024):
        for dt in (torch.bfloat16, torch.float16):
            w = (torch.randn(N, 2304, generator=gen) * 0.02).to(dt).to(dev)
            lin = FusedBF16Linear(w)
            worst = worst_ref = 0.0
            for M in (1, 2, 3, 4, 8, 9, 16):
                x = (torch.randn(M, 2304, generator=gen)).to(dt).to(dev)
                exact = x.double() @ w.double().t()
                os.environ["KAILLM_INKLING_SKINNY_FUSED_RDNA"] = "1"
                got = lin(x)
                os.environ["KAILLM_INKLING_SKINNY_FUSED_RDNA"] = "0"
                ref = lin(x)
                err = ((got.double() - exact).abs() / ulp(exact.to(dt))).max().item()
                err_ref = ((ref.double() - exact).abs() / ulp(exact.to(dt))).max().item()
                worst = max(worst, err)
                worst_ref = max(worst_ref, err_ref)
                good = (got.shape == ref.shape and got.dtype == dt and (err <= 1.0 or err <= err_ref)
                        and bool(torch.isfinite(got).all()))
                ok &= good
                if not good:
                    print(f"FAIL N={N} {dt} M={M}: skinny {err:.2f} ulp, linear {err_ref:.2f} ulp", flush=True)
            msg = (f"FusedBF16Linear [{N:4d} x 2304] {str(dt):14s} M=1..16: skinny within {worst:.2f} ulp of exact "
                   f"(torch's linear {worst_ref:.2f})")
            if times and N == 408:
                for M in (1, 4, 8):
                    x = torch.randn(M, 2304, generator=gen).to(dt).to(dev)
                    t = {}
                    for v in ("0", "1"):
                        os.environ["KAILLM_INKLING_SKINNY_FUSED_RDNA"] = v
                        t[v] = graph_us(lambda: lin(x))
                    msg += f"; M={M}: linear {t['0']:.1f} -> skinny {t['1']:.1f} us"
            print(msg, flush=True)
    os.environ.pop("KAILLM_INKLING_SKINNY_FUSED_RDNA", None)

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm_gguf_plugin.inkling.fused_proj import _skinny_unquantized

    for N in (24, 32):
        lin = torch.nn.Module()
        lin.weight = torch.nn.Parameter((torch.randn(N, 2304, generator=gen) * 0.02).to(torch.bfloat16).to(dev),
                                        requires_grad=False)
        lin.bias = None
        lin.quant_method = UnquantizedLinearMethod()
        installed = _skinny_unquantized(lin)
        worst = worst_ref = 0.0
        for M in (1, 2, 4, 8, 16, 17):
            x = torch.randn(M, 2304, generator=gen).to(torch.bfloat16).to(dev)
            exact = x.double() @ lin.weight.double().t()
            got = lin.quant_method.apply(lin, x)
            ref = UnquantizedLinearMethod().apply(lin, x)
            err = ((got.double() - exact).abs() / ulp(exact.to(torch.bfloat16))).max().item()
            err_ref = ((ref.double() - exact).abs() / ulp(exact.to(torch.bfloat16))).max().item()
            worst, worst_ref = max(worst, err), max(worst_ref, err_ref)
            good = got.shape == ref.shape and (err <= 1.0 or err <= err_ref) and bool(torch.isfinite(got).all())
            ok &= good
        ok &= installed
        msg = (f"unquantized linear [{N} x 2304] bf16 M=1..17: skinny method installed {installed}, within "
               f"{worst:.2f} ulp of exact (vLLM's method {worst_ref:.2f})")
        if times:
            x = torch.randn(1, 2304, generator=gen).to(torch.bfloat16).to(dev)
            t_ref = graph_us(lambda: UnquantizedLinearMethod().apply(lin, x))
            t_new = graph_us(lambda: lin.quant_method.apply(lin, x))
            msg += f"; M=1: {t_ref:.1f} -> {t_new:.1f} us"
        print(msg, flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
