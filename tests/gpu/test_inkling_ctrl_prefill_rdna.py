# SPDX-License-Identifier: Apache-2.0
"""Tiled prefill loop controllers for AMD RDNA 3 GPUs (inkling/glue_rdna.py, native/kernels/inkling_glue_rdna.cu:
ctrl_down_tiled_rdna_kernel + ctrl_out_tiled_rdna_kernel) through glue_cuda.ctrl_fused_qkv / ctrl_fused_ffn:
  1. T = 1 decode unchanged (float64 reference + KAILLM_INKLING_GLUE_RDNA=0 parity);
  2. T = 33..512 (including T = 71, 471, 512, both distinct and aliased QKV inputs, float32 and BF16 weights):
     - every row of a T-row prefill is bit-identical to the same token run alone through T = 1 decode;
     - within the rounding floor of the float64 reference and the _ctrl_prefill_f32 path
       (KAILLM_INKLING_CTRL_PREFILL_RDNA=0);
  3. with TIMES=1, reports per-call time of _ctrl_prefill_f32 vs tiled RDNA at T = 71, 471, 2048.
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_ctrl_prefill_rdna.py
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
        os.environ.pop("KAILLM_INKLING_CTRL_PREFILL_MAX_T", None)
        gen = torch.Generator().manual_seed(17 + bf16)
        layer = make_layer(dev, gen)
        wdt = torch.bfloat16 if bf16 else torch.float32
        f64_tol = 1e-4
        base_tol_prefill = 2e-2 if bf16 else 1e-5
        cases = [(1, False), (33, False), (64, False), (71, True), (71, False), (128, False), (471, True), (512, False)]
        for T, aliased in cases:
            if aliased:
                x0 = (torch.randn(T, D, generator=gen) * 0.8).to(dev)
                xs = [x0, x0, x0]
            else:
                xs = [(torch.randn(T, D, generator=gen) * 0.8).to(dev) for _ in range(3)]
            msg = (torch.randn(T, 4, D, generator=gen) * 0.6).to(dev)

            def run():
                return glue_cuda.ctrl_fused_qkv(xs, msg, layer) + [glue_cuda.ctrl_fused_ffn(xs[0], msg, layer)]

            os.environ["KAILLM_INKLING_GLUE_RDNA"] = "1" if T > 32 else "0"
            os.environ["KAILLM_INKLING_CTRL_PREFILL_RDNA"] = "0"
            base = [t.clone() for t in run()]
            os.environ["KAILLM_INKLING_GLUE_RDNA"] = "1"
            os.environ["KAILLM_INKLING_CTRL_PREFILL_RDNA"] = "1"
            got = [t.clone() for t in run()]

            err = diff = 0.0
            for j, name in enumerate(("q", "k", "v", "ffn")):
                c = xs[j] if j < 3 else xs[0]
                want = reference(c, msg[:, j], *(getattr(layer, f"ctrl_{name}_{kind}").to(wdt)
                                                for kind in ("down", "gain", "forget")))
                err = max(err, float((got[j].double() - want).abs().max() / want.abs().max()))
                diff = max(diff, float((got[j] - base[j]).abs().max() / base[j].abs().max()))

            # Check every row (for T <= 128) or a dense sample covering every chunk boundary + tail (for T > 128)
            if T <= 128:
                rows = range(T)
            else:
                rows = sorted({*range(0, 34), *range(T - 34, T), *(b + o for b in range(0, T, 16) for o in (0, 15) if b + o < T)})
            alone = True
            for r in rows:
                one = (glue_cuda.ctrl_fused_qkv([x[r:r + 1] for x in xs], msg[r:r + 1], layer)
                       + [glue_cuda.ctrl_fused_ffn(xs[0][r:r + 1], msg[r:r + 1], layer)])
                alone &= all(torch.equal(one[j][0].view(torch.int32), got[j][r].view(torch.int32)) for j in range(4))
            finite = all(bool(torch.isfinite(t).all()) for t in got)
            base_tol = 1e-5 if T == 1 else base_tol_prefill
            good = finite and err < f64_tol and diff < base_tol and alone
            ok &= good
            tag = "aliased" if aliased else "distinct"
            print(f"{'BF16' if bf16 else 'float32'} T={T:3d} ({tag:8s}): vs f64 {err:.1e}, vs base {diff:.1e}, "
                  f"rows-as-alone {alone}" + ("" if good else "  BAD"), flush=True)

        if times and not bf16:
            for T in (71, 471, 2048):
                x0 = (torch.randn(T, D, generator=gen) * 0.8).to(dev)
                xs = [x0, x0, x0]
                msg = (torch.randn(T, 4, D, generator=gen) * 0.6).to(dev)
                os.environ["KAILLM_INKLING_CTRL_PREFILL_RDNA"] = "0"
                t_base = ms(lambda: glue_cuda.ctrl_fused_qkv(xs, msg, layer) + [glue_cuda.ctrl_fused_ffn(x0, msg, layer)])
                os.environ["KAILLM_INKLING_CTRL_PREFILL_RDNA"] = "1"
                t_new = ms(lambda: glue_cuda.ctrl_fused_qkv(xs, msg, layer) + [glue_cuda.ctrl_fused_ffn(x0, msg, layer)])
                print(f"TIME float32 T={T:4d} (q/k/v + ffn): {1e3 * t_base:.0f} -> {1e3 * t_new:.0f} us "
                      f"({t_base / t_new:.2f}x)", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
