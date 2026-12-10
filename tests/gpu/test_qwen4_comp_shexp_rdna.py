# SPDX-License-Identifier: Apache-2.0
"""The expert compensators' one-launch kernel finishing Qwen4's MoE block output on AMD RDNA 3 GPUs
(inkling/comp_rdna.py fused_shexp, native/kernels/inkling_comp_rdna.cu) against the launches it replaces: the hidden
state's float32 copy, the compensators (comp.py, K12) and the output epilogue (glue_rdna.moe_shexp_epilogue): the same
BF16 bits, for shared ranks 8 .. 128 with and without pass adapters, D = 2048.  With TIMES=1 the time of both per call
(CUDA graph of 50 calls).
AMD GPU only (ROCm).

    $PY tests/gpu/test_qwen4_comp_shexp_rdna.py
"""

from __future__ import annotations

import os
import statistics
import sys

import torch

D = 2048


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


def parts(gen, r, P, rp, scale=0.2):
    p = {}
    if r:
        p["a"] = (torch.randn(r, D, generator=gen) / D ** 0.5).to(torch.bfloat16)
        p["b"] = (torch.randn(D, r, generator=gen) * scale / r ** 0.5).to(torch.bfloat16)
    if P:
        p["pa"] = (torch.randn(P, rp, D, generator=gen) / D ** 0.5).to(torch.bfloat16)
        p["pb"] = (torch.randn(P, D, rp, generator=gen) * scale / rp ** 0.5).to(torch.bfloat16)
    return p


def main():
    if not torch.version.hip:
        print("SKIP: AMD GPU on ROCm only")
        return 0
    from vllm_gguf_plugin.inkling import comp, comp_rdna, glue_rdna

    dev = torch.device("cuda")
    if not comp_rdna.enabled(dev):
        print("SKIP: not an RDNA GPU, or KAILLM_QWEN4_COMP_SHEXP_RDNA=0")
        return 0
    gen = torch.Generator().manual_seed(21)
    ok = True
    last = None
    for r, P, rp in ((8, 0, 0), (32, 0, 0), (64, 0, 0), (128, 0, 0), (32, 2, 8), (0, 1, 16)):
        c = comp.LayerCompensator(parts(gen, r, P, rp), dev)
        for trial in range(4):
            y = (torch.randn(1, D, generator=gen) * 0.7).to(dev)
            h = (torch.randn(1, D, generator=gen) * 1.3).to(torch.bfloat16).to(dev)
            gate = (torch.randn(1, 1, generator=gen) * 2.0).to(torch.bfloat16).to(dev)
            shared = (torch.randn(1, D + 64, generator=gen) * 0.5).to(torch.bfloat16).to(dev)[:, :D]
            p = min(trial, P - 1) if P else 0
            ref = glue_rdna.moe_shexp_epilogue(c(y, h.float(), p), gate, shared)
            got = comp_rdna.fused_shexp(c, y, h, p, gate, shared)
            good = got is not None and torch.equal(got.view(torch.int16), ref.view(torch.int16))
            ok &= good
            if not good:
                n = -1 if got is None else int((got != ref).sum())
                print(f"FAIL r={r} P={P} rp={rp} pass {p}: {'not taken' if got is None else f'{n} values differ'}",
                      flush=True)
            last = (c, y, h, gate, shared)
        print(f"compensators + MoE output, rank {r}, {P} pass adapters of rank {rp}: the same bits: {ok}", flush=True)
    # tensors the kernel does not take: the caller keeps the separate launches
    c, y, h, gate, shared = last
    declined = comp_rdna.fused_shexp(c, y.repeat(2, 1), h.repeat(2, 1), 0, gate, shared.repeat(2, 1)) is None
    declined &= comp_rdna.fused_shexp(c, y, h.float(), 0, gate, shared) is None
    ok &= declined
    print(f"two tokens or a float32 hidden state: left to the separate launches: {declined}", flush=True)
    if os.getenv("TIMES", "0") == "1":
        c = comp.LayerCompensator(parts(gen, 32, 0, 0), dev)
        t_old = graph_us(lambda: glue_rdna.moe_shexp_epilogue(c(y, h.float(), 0), gate, shared))
        t_new = graph_us(lambda: comp_rdna.fused_shexp(c, y, h, 0, gate, shared))
        print(f"  TIME rank 32: copy + compensators + epilogue {t_old:.1f} us -> one launch {t_new:.1f} us", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
