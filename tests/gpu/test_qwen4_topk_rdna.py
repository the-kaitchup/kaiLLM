# SPDX-License-Identifier: Apache-2.0
"""Qwen4's router on AMD RDNA 3 GPUs.

The softmax top-8 of 256 experts (glue_rdna.topk8_softmax_256, KAILLM_QWEN4_TOPK_RDNA: the one-wave kernel and, with
2, the 8-waves-a-token one) against float64 (softmax, top-8 highest first with a tie to the smaller expert,
renormalized) and against vLLM's topk_softmax: the same experts in the same order on rows without near-ties, weights
within 2e-6 relative; BF16 and float32 logits, contiguous and as the first 256 columns of a wider row, T = 1 .. 64,
renormalized and not.

The router's GEMV (glue_rdna.gemv_16_2048, the router's 256 rows with the shared expert's gate row below) against
float64 products of the same 16-bit values: within half a 16-bit step plus the float32 summation bound.

With TIMES=1 the time per call (CUDA graph of 50 calls).
AMD GPU only (ROCm).

    $PY tests/gpu/test_qwen4_topk_rdna.py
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


def reference(logits: torch.Tensor, renorm: bool):
    p = torch.softmax(logits.double(), dim=-1)
    order = sorted(range(256), key=lambda j: (-float(p[j]), j))[:8]
    w = p[order]
    if renorm:
        w = w / w.sum()
    return torch.tensor(order, dtype=torch.int32), w


def main():
    if not torch.version.hip:
        print("SKIP: AMD GPU on ROCm only")
        return 0
    from vllm_gguf_plugin.inkling import glue_rdna

    dev = torch.device("cuda")
    if not glue_rdna.enabled(dev):
        print("SKIP: not an RDNA GPU")
        return 0
    gen = torch.Generator().manual_seed(3)
    ok = True
    for variant in ("2", "1"):                 # the 8-waves-a-token kernel, then the one-wave one (left selected)
        os.environ["KAILLM_QWEN4_TOPK_RDNA"] = variant
        ok &= check_topk(dev, gen, glue_rdna, variant)
    ok &= check_gemv(dev, gen, glue_rdna)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def check_gemv(dev, gen, glue_rdna) -> bool:
    ok = True
    for dtype in (torch.bfloat16, torch.float16):
        w = (torch.randn(257, 2048, generator=gen) * 0.05).to(dtype).to(dev)
        for T in (1, 2, 4, 16):
            x = (torch.randn(T, 2048 + 64, generator=gen) * 1.5).to(dtype).to(dev)[:, :2048]   # a strided row
            y = glue_rdna.gemv_16_2048(x, w)
            xd, wd = x.double().cpu(), w.double().cpu()
            ref = xd @ wd.t()
            bits = 8 if dtype == torch.bfloat16 else 11          # significand bits: a step is 2^(exponent - bits + 1)
            step = torch.exp2(torch.floor(torch.log2(ref.abs().clamp_min(1e-30))) - (bits - 1))
            tol = 0.5 * step + 4e-6 * (xd.abs() @ wd.abs().t())
            good = y.shape == (T, 257) and bool(((y.double().cpu() - ref).abs() <= tol).all())
            ok &= good
            if not good:
                worst = float(((y.double().cpu() - ref).abs() / tol).max())
                print(f"FAIL gemv_16_2048 {dtype} T={T}: {worst:.2f} x the bound", flush=True)
    print(f"router GEMV [257 x 2048]: within half a 16-bit step + the float32 summation bound of float64: {ok}",
          flush=True)
    if os.getenv("TIMES", "0") == "1":
        w = (torch.randn(257, 2048, generator=gen) * 0.05).to(torch.bfloat16).to(dev)
        for T in (1, 4):
            x = (torch.randn(T, 2048, generator=gen) * 1.5).to(torch.bfloat16).to(dev)
            try:
                from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

                gemm = dispatch_unquantized_gemm()
                gemm(None, x, w, None)
                t_v, name = graph_us(lambda: gemm(None, x, w, None)), "vLLM's unquantized GEMM"
            except Exception:
                t_v, name = graph_us(lambda: torch.nn.functional.linear(x, w)), "torch linear"
            t_r = graph_us(lambda: glue_rdna.gemv_16_2048(x, w))
            print(f"  TIME router GEMV T={T}: {name} {t_v:.1f} us -> {t_r:.1f} us per call", flush=True)
    return ok


def check_topk(dev, gen, glue_rdna, variant: str) -> bool:
    ok = True
    checked = 0
    for dtype in (torch.bfloat16, torch.float32):
        for renorm in (True, False):
            for T in (1, 2, 4, 8, 64):
                logits = (torch.randn(T, 257, generator=gen) * 2.0).to(dtype).to(dev)
                logits = logits[:, :256] if T != 8 else logits[:, :256].contiguous()
                w, ids = glue_rdna.topk8_softmax_256(logits, renorm)
                lf = logits.float().cpu()
                for t in range(T):
                    p = torch.softmax(lf[t].double(), dim=-1)
                    srt = torch.sort(p, descending=True).values
                    if float((srt[7] - srt[8]) / srt[7]) < 1e-5:   # a near-tie at the boundary: either pick is right
                        continue
                    rid, rw = reference(lf[t], renorm)
                    good = torch.equal(ids[t].cpu(), rid) and float(((w[t].cpu().double() - rw).abs() / rw).max()) < 2e-6
                    ok &= good
                    checked += 1
                    if not good:
                        print(f"FAIL {dtype} renorm={renorm} T={T} row {t}: ids {ids[t].tolist()} vs {rid.tolist()}",
                              flush=True)
    print(f"topk8 softmax 256 (KAILLM_QWEN4_TOPK_RDNA={variant}): {checked} rows against float64: same experts and "
          f"order, weights within 2e-6: {ok}", flush=True)
    if hasattr(torch.ops, "_moe_C") and hasattr(torch.ops._moe_C, "topk_softmax"):
        same_ids = 0
        rows = 0
        for T in (1, 4, 64):
            logits = (torch.randn(T, 256, generator=gen) * 2.0).to(torch.bfloat16).to(dev)
            w, ids = glue_rdna.topk8_softmax_256(logits, True)
            vw = torch.empty((T, 8), dtype=torch.float32, device=dev)
            vi = torch.empty((T, 8), dtype=torch.int32, device=dev)
            tei = torch.empty((T, 8), dtype=torch.int32, device=dev)
            torch.ops._moe_C.topk_softmax(vw, vi, tei, logits, True, None, None)
            same_ids += int((ids == vi).all(dim=1).sum())
            rows += T
            rel = float(((w - vw).abs() / vw.abs().clamp_min(1e-12)).max())
            ok &= rel < 1e-5
            print(f"  vs vLLM topk_softmax T={T}: same ids in {int((ids == vi).all(dim=1).sum())}/{T} rows, "
                  f"weights rel max {rel:.1e}", flush=True)
            if os.getenv("TIMES", "0") == "1" and T in (1, 4):
                t_v = graph_us(lambda: torch.ops._moe_C.topk_softmax(vw, vi, tei, logits, True, None, None))
                t_r = graph_us(lambda: glue_rdna.topk8_softmax_256(logits, True))
                print(f"  TIME T={T}: vLLM topk_softmax {t_v:.1f} us -> {t_r:.1f} us per call", flush=True)
        ok &= same_ids == rows
    return ok


if __name__ == "__main__":
    sys.exit(main())
