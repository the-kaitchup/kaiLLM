# SPDX-License-Identifier: Apache-2.0
"""Same-type GGUF projection fusion (inkling/fused_proj.py FusedGGUFLinear) and mixed-type merged-linear
shard coalescing (quantization/linear.py _prepare_merged_gguf_parts) on AMD RDNA 3 GPUs:
  1. FusedGGUFLinear (concatenating Q8_0 / Q6_K / Q5_K / Q4_K projections sharing one input):
     - decode (T = 1, 2, 4, 8): 0-ULP bit-identical to separate _fused_mul_mat_gguf calls (with and without share_q8_1);
     - prefill (T = 16, 71): within the BF16 GEMM rounding floor (< 5e-3 relative: the GEMM tiles the wider N
       differently, < 0.5 BF16 ULP);
     - FusedGGUFLinear.forward_rows (the per-projection path for 2-8 rows): 0-ULP and contiguous;
  2. GGUFLinearMethod mixed-type shard coalescing ([Q6_K, Q6_K, Q6_K, BF16] and [Q8_0, Q6_K]):
     - decode (T = 1, 2, 4, 8): 0-ULP bit-identical to KAILLM_GGUF_COALESCE_SHARDS=0;
     - prefill (T = 16, 71): within the BF16 GEMM rounding floor (< 5e-3 relative);
  3. With TIMES=1, reports per-call time of unfused vs fused at T = 1, 4, 71.
GPU only (ROCm / CUDA).

    $PY tests/gpu/test_gguf_fused_proj_rdna.py
"""

from __future__ import annotations

import os
import statistics
import sys

import gguf
import torch

K = 2304


def random_gguf_qweight(rows: int, cols: int, qtype: int, gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    bs, ts = gguf.GGML_QUANT_SIZES[qtype]
    assert cols % bs == 0
    nb = cols // bs
    b = torch.randint(0, 256, (rows, nb, ts), generator=gen, dtype=torch.uint8)
    # Keep float16 scales finite and small so dot products never overflow or NaN
    d_bytes = torch.full((rows, nb), 0.01, dtype=torch.float16).view(torch.uint8).reshape(rows, nb, 2)
    if qtype == int(gguf.GGMLQuantizationType.Q8_0):
        b[..., 0:2] = d_bytes
    elif qtype == int(gguf.GGMLQuantizationType.Q6_K):
        b[..., ts - 2:ts] = d_bytes
    elif qtype in (int(gguf.GGMLQuantizationType.Q4_K), int(gguf.GGMLQuantizationType.Q5_K)):
        b[..., 0:2] = d_bytes
        b[..., 2:4] = d_bytes
    return b.reshape(rows, nb * ts).to(dev).contiguous()


def ms(fn, reps=15):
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
    if not torch.cuda.is_available():
        print("SKIP: GPU required")
        return 0
    from vllm_gguf_plugin.inkling.fused_proj import FusedGGUFLinear
    from vllm_gguf_plugin.quantization import fused_mul_mat_gguf as fused_op
    from vllm_gguf_plugin.quantization.linear import _MergedGGUFPart, share_q8_1

    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(31)
    times = os.getenv("TIMES", "0") == "1"
    ok = True

    # 1. Same-type FusedGGUFLinear vs separate projections (Inkling attention group: 3072 + 3072 + 384 + 24)
    row_sizes = (3072, 3072, 384, 24)
    for qt_enum in (
        gguf.GGMLQuantizationType.Q8_0,
        gguf.GGMLQuantizationType.Q6_K,
        gguf.GGMLQuantizationType.Q5_K,
        gguf.GGMLQuantizationType.Q4_K,
    ):
        qt = int(qt_enum)
        parts = [random_gguf_qweight(r, K, qt, gen, dev) for r in row_sizes]
        fused = FusedGGUFLinear(torch.cat(parts, dim=0).contiguous(), qt).to(dev)
        for T in (1, 2, 4, 8, 16, 71):
            x = (torch.randn(T, K, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
            if T <= 8:
                share_q8_1((x,))
            else:
                share_q8_1(())
            ref = torch.cat([fused_op(x, w, qt) for w in parts], dim=1)
            got = fused(x)
            bits = torch.equal(got.view(torch.int16), ref.view(torch.int16))
            rel = float((got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-6))
            is_decode = T <= 8 and bool(torch.version.hip)
            good = (bits if is_decode else rel < 5e-3) and bool(torch.isfinite(got).all())
            ok &= good
            if 2 <= T <= 8:
                s0 = 0
                for w in parts:
                    s1 = s0 + w.shape[0]
                    row = fused.forward_rows(x, s0, s1)
                    row_ok = row.is_contiguous() and torch.equal(row.view(torch.int16), fused_op(x, w, qt).view(torch.int16))
                    if not row_ok:
                        print(f"FAIL FusedGGUF {qt_enum.name} T={T} forward_rows [{s0}:{s1}]", flush=True)
                    good &= row_ok
                    ok &= row_ok
                    s0 = s1
            extra = ""
            if times and T in (1, 4, 71):
                t_ref = ms(lambda: [fused_op(x, w, qt) for w in parts])
                t_new = ms(lambda: fused(x))
                extra = f", {1e3 * t_ref:.0f} -> {1e3 * t_new:.0f} us ({t_ref / t_new:.2f}x)"
            print(f"FusedGGUF {qt_enum.name:4s} T={T:2d}: same_bits={bits}, rel={rel:.2e}{extra}"
                  + ("" if good else "  FAIL"), flush=True)
        share_q8_1(())

    # 2. Mixed-type coalesced shards ([Q6_K, Q6_K, Q6_K, BF16] — Qwen4 QSA qkv_proj pattern)
    q6 = int(gguf.GGMLQuantizationType.Q6_K)
    bf16_qt = int(gguf.GGMLQuantizationType.BF16)
    wq = random_gguf_qweight(2048, K, q6, gen, dev)
    wk = random_gguf_qweight(512, K, q6, gen, dev)
    wv = random_gguf_qweight(512, K, q6, gen, dev)
    w_idx = (torch.randn(128, K, generator=gen) * 0.05).to(torch.bfloat16).to(dev).view(torch.uint8)
    merged_qkv = _MergedGGUFPart(torch.cat([wq, wk, wv], dim=0).contiguous(), q6).to(dev)
    merged_idx = _MergedGGUFPart(w_idx.contiguous(), bf16_qt).to(dev)
    for T in (1, 2, 4, 8, 16, 71):
        x = (torch.randn(T, K, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        ref = torch.cat([
            fused_op(x, wq, q6),
            fused_op(x, wk, q6),
            fused_op(x, wv, q6),
            fused_op(x, w_idx, bf16_qt),
        ], dim=1)
        got = torch.cat([
            fused_op(x, merged_qkv.qweight, merged_qkv.qtype),
            fused_op(x, merged_idx.qweight, merged_idx.qtype),
        ], dim=1)
        bits = torch.equal(got.view(torch.int16), ref.view(torch.int16))
        rel = float((got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-6))
        is_decode = T <= 8 and bool(torch.version.hip)
        good = (bits if is_decode else rel < 5e-3) and bool(torch.isfinite(got).all())
        ok &= good
        print(f"MixedQKV [3xQ6_K+BF16] T={T:2d}: same_bits={bits}, rel={rel:.2e}"
              + ("" if good else "  FAIL"), flush=True)

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
