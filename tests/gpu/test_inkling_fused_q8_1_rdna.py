# SPDX-License-Identifier: Apache-2.0
"""RMS norm and gated attention output with the GGUF matvec kernels' q8_1 quantization in the same launch, for AMD
RDNA 3 GPUs (inkling/decode_fused_rdna.py: attn_rms_1_q8_1, attn_rms_3_q8_1; inkling/glue_rdna.py: gate_attn_q8_1),
on random rows, 1 to 16 tokens, with rows of zeros, of one value and of large values among them:
  1. the 16-bit outputs are the bits of the kernels they replace (decode_fused.attn_rms_1 / attn_rms_3,
     glue_cuda.gate_attn_cuda);
  2. the quantization is ops.ggml_quantize_q8_1 of those outputs, every int32 (scale, sum, codes, padding blocks);
  3. with TIMES=1, the time of one fused launch against the kernel plus the quantization.
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_fused_q8_1_rdna.py
"""

from __future__ import annotations

import os
import statistics
import sys

import torch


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


def rows(T, D, gen, scale):
    x = torch.randn(T, D, generator=gen) * scale
    if T >= 3:
        x[1] = 0.0                      # a row of zeros: scale 0, codes 0
        x[2] = 3.0                      # one value: every code 127
    if T >= 4:
        x[3] *= 300.0
    x[0, :64] = 0.0                     # two blocks of zeros in a live row
    return x


def same(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def main():
    if not torch.version.hip:
        print("SKIP: the RDNA kernels need an AMD GPU on ROCm")
        return 0
    from vllm_gguf_plugin import ops
    from vllm_gguf_plugin.inkling import decode_fused, decode_fused_rdna, glue_cuda, glue_rdna
    dev = torch.device("cuda")
    if not decode_fused_rdna.enabled(dev):
        print("SKIP: not an RDNA GPU, or KAILLM_INKLING_FUSED_Q8_1=0")
        return 0
    times = os.getenv("TIMES", "0") == "1"
    gen = torch.Generator().manual_seed(11)
    ok = True
    eps = 1e-6
    for T in (1, 2, 3, 4, 5, 8, 16):
        xs = [rows(T, 2304, gen, 0.9).to(dev) for _ in range(3)]
        ws = tuple((torch.rand(2304, generator=gen) + 0.5).to(dev) for _ in range(3))
        # three inputs
        ref = decode_fused.attn_rms_3(xs, ws, eps, out_dtype=torch.bfloat16)
        got, q8 = decode_fused_rdna.attn_rms_3_q8_1(xs, ws, eps, out_dtype=torch.bfloat16)
        out3 = all(same(g, r) for g, r in zip(got, ref))
        q3 = all(same(q, ops.ggml_quantize_q8_1(g)) for q, g in zip(q8, got))
        # one input, and a strided one (every second row of a wider tensor)
        wide = rows(2 * T, 2304, gen, 0.9).to(dev)
        out1 = q1 = True
        for x in (xs[0], wide[::2]):
            r1 = decode_fused.attn_rms_1(x, ws[0], eps, out_dtype=torch.bfloat16)
            g1, qq = decode_fused_rdna.attn_rms_1_q8_1(x, ws[0], eps, out_dtype=torch.bfloat16)
            out1 &= same(g1, r1)
            q1 &= same(qq, ops.ggml_quantize_q8_1(g1))
        # gated attention output: float32 and BF16 attention
        gate = (rows(T, 3072, gen, 1.5)).to(dev).to(torch.bfloat16)
        outg = qg = True
        for att in (rows(T, 3072, gen, 0.8).to(dev), rows(T, 3072, gen, 0.8).to(dev).to(torch.bfloat16)):
            rg = glue_cuda.gate_attn_cuda(att, gate)
            gg, qq = glue_rdna.gate_attn_q8_1(att, gate)
            outg &= same(gg, rg)
            qg &= same(qq, ops.ggml_quantize_q8_1(gg))
        good = out3 and q3 and out1 and q1 and outg and qg
        ok &= good
        line = (f"T={T:2d}: norm of 3 inputs: outputs {out3}, q8_1 {q3}; norm of 1: outputs {out1}, q8_1 {q1}; "
                f"gated attention: outputs {outg}, q8_1 {qg}")
        if times:
            att = rows(T, 3072, gen, 0.8).to(dev)
            a = ms(lambda: [ops.ggml_quantize_q8_1(t) for t in decode_fused.attn_rms_3(xs, ws, eps, out_dtype=torch.bfloat16)])
            b = ms(lambda: decode_fused_rdna.attn_rms_3_q8_1(xs, ws, eps, out_dtype=torch.bfloat16))
            c = ms(lambda: ops.ggml_quantize_q8_1(glue_cuda.gate_attn_cuda(att, gate)))
            d = ms(lambda: glue_rdna.gate_attn_q8_1(att, gate))
            line += f"; norm of 3 {1e3 * a:.0f} -> {1e3 * b:.0f} us, gated attention {1e3 * c:.0f} -> {1e3 * d:.0f} us"
        print(line + ("" if good else "  BAD"), flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
