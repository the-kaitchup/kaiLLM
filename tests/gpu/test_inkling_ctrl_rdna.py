# SPDX-License-Identifier: Apache-2.0
"""The fused loop controllers for AMD RDNA 3 GPUs (inkling/glue_rdna.py, native/kernels/inkling_glue_rdna.cu:
inkling_ctrl_fused_rdna) through the served functions (glue_cuda.ctrl_fused_qkv, ctrl_fused_ffn) on random weights at
Inkling's shapes, float32 and BF16 weights, 1 to 32 tokens:
  1. against the controller in float64 (the same weights): max relative error < 1e-4;
  2. against inkling_ctrl_fused (KAILLM_INKLING_GLUE_RDNA=0): max relative difference < 1e-5;
  3. every token of a batch has the bits it has alone (one token a call);
  4. with TIMES=1, the time of both per call.
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_ctrl_rdna.py
"""

from __future__ import annotations

import os
import statistics
import sys
from types import SimpleNamespace

import torch

D, RANK = 2304, 64


def make_layer(dev, gen):
    layer = SimpleNamespace()
    for name in ("q", "k", "v", "ffn"):
        setattr(layer, f"ctrl_{name}_down", (torch.randn(RANK, 2 * D, generator=gen) * 0.03).to(dev))
        setattr(layer, f"ctrl_{name}_gain", (torch.randn(D, RANK, generator=gen) * 0.2).to(dev))
        setattr(layer, f"ctrl_{name}_forget", (torch.randn(D, RANK, generator=gen) * 0.2).to(dev))
    return layer


def reference(c, m, down, gain, forget, eps=1e-6):
    c, m, down, gain, forget = (t.double() for t in (c, m, down, gain, forget))
    inv_c = torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + eps)
    inv_m = torch.rsqrt(m.pow(2).mean(-1, keepdim=True) + eps)
    g = (c @ down[:, :D].t()) * inv_c + (m @ down[:, D:].t()) * inv_m
    return c - torch.tanh(g @ forget.t()) * c + torch.tanh(g @ gain.t()) * m


def ms(fn, reps=9):
    for _ in range(3):
        fn()
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def main():
    if not torch.version.hip:
        print("SKIP: the RDNA kernels need an AMD GPU on ROCm")
        return 0
    from vllm_gguf_plugin.inkling import glue_cuda, glue_rdna
    dev = torch.device("cuda")
    if not glue_rdna.enabled(dev):
        print("SKIP: not an RDNA GPU, or KAILLM_INKLING_GLUE_RDNA=0")
        return 0
    times = os.getenv("TIMES", "0") == "1"
    ok = True
    for bf16 in (False, True):
        os.environ["KAILLM_CTRL_BF16"] = "1" if bf16 else "0"
        os.environ["KAILLM_CTRL_FREE_F32"] = "0"
        gen = torch.Generator().manual_seed(7 + bf16)
        layer = make_layer(dev, gen)
        wdt = torch.bfloat16 if bf16 else torch.float32
        for T in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32):
            xs = [(torch.randn(T, D, generator=gen) * 0.8).to(dev) for _ in range(3)]
            msg = (torch.randn(T, 4, D, generator=gen) * 0.6).to(dev)

            def run():
                return glue_cuda.ctrl_fused_qkv(xs, msg, layer) + [glue_cuda.ctrl_fused_ffn(xs[0], msg, layer)]

            os.environ["KAILLM_INKLING_GLUE_RDNA"] = "0"
            base = [t.clone() for t in run()]
            t_base = ms(run) if times else 0.0
            os.environ["KAILLM_INKLING_GLUE_RDNA"] = "1"
            got = [t.clone() for t in run()]
            t_new = ms(run) if times else 0.0
            err = diff = 0.0
            for j, name in enumerate(("q", "k", "v", "ffn")):
                c = xs[j] if j < 3 else xs[0]
                want = reference(c, msg[:, j], *(getattr(layer, f"ctrl_{name}_{kind}").to(wdt)
                                                for kind in ("down", "gain", "forget")))
                err = max(err, float((got[j].double() - want).abs().max() / want.abs().max()))
                diff = max(diff, float((got[j] - base[j]).abs().max() / base[j].abs().max()))
            alone = True
            for r in range(T):
                one = (glue_cuda.ctrl_fused_qkv([x[r:r + 1] for x in xs], msg[r:r + 1], layer)
                       + [glue_cuda.ctrl_fused_ffn(xs[0][r:r + 1], msg[r:r + 1], layer)])
                alone &= all(torch.equal(one[j][0].view(torch.int32), got[j][r].view(torch.int32)) for j in range(4))
            finite = all(bool(torch.isfinite(t).all()) for t in got)
            good = finite and err < 1e-4 and diff < 1e-5 and alone
            ok &= good
            print(f"{'BF16' if bf16 else 'float32'} weights, T={T:2d}: vs float64 {err:.1e}, vs inkling_ctrl_fused "
                  f"{diff:.1e}, tokens as alone {alone}"
                  + (f", {1e3 * t_base:.0f} -> {1e3 * t_new:.0f} us (q/k/v + ffn)" if times else "")
                  + ("" if good else "  BAD"), flush=True)
    # the output kernel's workgroup size (KAILLM_INKLING_CTRL_OUT_BLOCK): the same bits for 256, 128, 64 and 32 threads
    os.environ["KAILLM_CTRL_BF16"] = "1"
    os.environ["KAILLM_INKLING_GLUE_RDNA"] = "1"
    gen = torch.Generator().manual_seed(31)
    layer = make_layer(dev, gen)
    for T in (1, 4):
        xs = [(torch.randn(T, D, generator=gen) * 0.8).to(dev) for _ in range(3)]
        msg = (torch.randn(T, 4, D, generator=gen) * 0.6).to(dev)

        def run():
            return glue_cuda.ctrl_fused_qkv(xs, msg, layer) + [glue_cuda.ctrl_fused_ffn(xs[0], msg, layer)]

        outs, line = {}, []
        for block in ("256", "128", "64", "32"):
            os.environ["KAILLM_INKLING_CTRL_OUT_BLOCK"] = block
            outs[block] = [t.clone() for t in run()]
            if times:
                line.append(f"{block}: {1e3 * ms(run):.1f} us")
        same = all(torch.equal(a.view(torch.int32), b.view(torch.int32))
                   for block in ("128", "64", "32") for a, b in zip(outs[block], outs["256"]))
        ok &= same
        print(f"output kernel, T={T}: 256 / 128 / 64 / 32 threads a workgroup, the same bits: {same}"
              + (f"; q/k/v + ffn per call, {', '.join(line)}" if times else ""), flush=True)
    os.environ.pop("KAILLM_INKLING_CTRL_OUT_BLOCK", None)
    # the 8-lanes-an-element output kernel (KAILLM_INKLING_CTRL_OUT_LANES=1, opt-in): another summation order, within
    # 1e-5 of the default, tokens as alone up to 32
    for T in (1, 4, 9, 32):
        xs = [(torch.randn(T, D, generator=gen) * 0.8).to(dev) for _ in range(3)]
        msg = (torch.randn(T, 4, D, generator=gen) * 0.6).to(dev)

        def run_all():
            return glue_cuda.ctrl_fused_qkv(xs, msg, layer) + [glue_cuda.ctrl_fused_ffn(xs[0], msg, layer)]

        base = [t.clone() for t in run_all()]
        t_base = ms(run_all) if times else 0.0
        os.environ["KAILLM_INKLING_CTRL_OUT_LANES"] = "1"
        got = [t.clone() for t in run_all()]
        t_lanes = ms(run_all) if times else 0.0
        alone = True
        for r in range(T):
            one = (glue_cuda.ctrl_fused_qkv([x[r:r + 1] for x in xs], msg[r:r + 1], layer)
                   + [glue_cuda.ctrl_fused_ffn(xs[0][r:r + 1], msg[r:r + 1], layer)])
            alone &= all(torch.equal(one[j][0].view(torch.int32), got[j][r].view(torch.int32)) for j in range(4))
        os.environ.pop("KAILLM_INKLING_CTRL_OUT_LANES", None)
        diff = max(float((g - b).abs().max() / b.abs().max()) for g, b in zip(got, base))
        good = diff < 1e-5 and alone
        ok &= good
        print(f"8 lanes an element, T={T:2d}: vs the default {diff:.1e}, tokens as alone {alone}"
              + (f", {1e3 * t_base:.1f} -> {1e3 * t_lanes:.1f} us (q/k/v + ffn)" if times else ""), flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
