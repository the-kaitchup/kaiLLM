# SPDX-License-Identifier: Apache-2.0
"""Qwen4's MoE block output on AMD RDNA 3 GPUs in one launch (glue_rdna.moe_shexp_epilogue,
KAILLM_QWEN4_SHEXP_EPILOGUE_RDNA) against the PyTorch ops it replaces: routed.to(bfloat16), then
torch.sigmoid(gate) * shared, then the in-place add: the same bits, T = 1 .. 64, D = 2048, with a row-strided shared
output.  With TIMES=1 the time of both per call (CUDA graph of 50 calls).
AMD GPU only (ROCm).

    $PY tests/gpu/test_qwen4_shexp_epilogue_rdna.py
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


def eager(routed, gate, shared):
    final = routed.to(torch.bfloat16)
    final += torch.sigmoid(gate) * shared
    return final


def main():
    if not torch.version.hip:
        print("SKIP: AMD GPU on ROCm only")
        return 0
    from vllm_gguf_plugin.inkling import glue_rdna

    dev = torch.device("cuda")
    if not glue_rdna.shexp_epilogue_enabled(dev):
        print("SKIP: not an RDNA GPU, or KAILLM_QWEN4_SHEXP_EPILOGUE_RDNA=0")
        return 0
    gen = torch.Generator().manual_seed(4)
    ok = True
    for T in (1, 2, 3, 4, 8, 64):
        for strided in (False, True):
            routed = (torch.randn(T, D, generator=gen) * 0.7).to(dev)
            gate = (torch.randn(T, 1, generator=gen) * 2.0).to(torch.bfloat16).to(dev)
            big = (torch.randn(T, D + 64, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
            shared = big[:, :D] if strided else big[:, :D].contiguous()
            ref = eager(routed, gate, shared)
            got = glue_rdna.moe_shexp_epilogue(routed, gate, shared)
            good = torch.equal(got.view(torch.int16), ref.view(torch.int16))
            ok &= good
            if not good:
                n = int((got != ref).sum())
                print(f"FAIL T={T} strided={strided}: {n} of {got.numel()} values differ", flush=True)
        print(f"MoE epilogue T={T}: the same bits as the PyTorch ops: {ok}", flush=True)
    if os.getenv("TIMES", "0") == "1":
        routed = torch.randn(1, D, device=dev)
        gate = torch.randn(1, 1, device=dev).to(torch.bfloat16)
        shared = torch.randn(1, D, device=dev).to(torch.bfloat16)
        t_e = graph_us(lambda: eager(routed, gate, shared))
        t_f = graph_us(lambda: glue_rdna.moe_shexp_epilogue(routed, gate, shared))
        print(f"  TIME T=1: PyTorch ops {t_e:.1f} us -> one launch {t_f:.1f} us", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
