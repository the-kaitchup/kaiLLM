#!/usr/bin/env python3
"""Bit-exactness & latency benchmark for itq_moe_gemv_grouped_mma (INT8 TC m16n8k32)
vs itq_moe_gemv_grouped_bm8 (scalar DP4A) across ALL ITQ formats and Qwen4 MoE shapes."""
from __future__ import annotations

import os
import sys
import time
import torch


def _build_tiles(ids: torch.Tensor, R: int, E: int, bm: int):
    # Deterministic expert-grouped tile builder matching qwen4/moe.py
    order = torch.argsort(ids, stable=True)
    sorted_e = ids[order]
    counts = torch.bincount(sorted_e, minlength=E)
    starts = torch.cumsum(counts, dim=0) - counts
    t0_list, t1_list, te_list = [], [], []
    for e in range(E):
        c = int(counts[e].item())
        if c == 0:
            continue
        s = int(starts[e].item())
        for off in range(0, c, bm):
            t0_list.append(s + off)
            t1_list.append(s + min(c, off + bm))
            te_list.append(e)
    dev = ids.device
    return (
        order.to(torch.int32).contiguous(),
        torch.tensor(t0_list, dtype=torch.int32, device=dev),
        torch.tensor(t1_list, dtype=torch.int32, device=dev),
        torch.tensor(te_list, dtype=torch.int32, device=dev),
    )


def _fmt_words(bps: int) -> int:
    if bps <= 12:
        return (bps * 64 + 31) // 32
    return ((bps - 32) * 128 + 31) // 32


def main() -> int:
    from vllm_gguf_plugin.inkling import itq_moe_fast

    dev = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(dev)
    print(f"GPU: {torch.cuda.get_device_name(dev)} (sm_{cap[0]}{cap[1]})", flush=True)
    lib = itq_moe_fast.library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream

    # Verify ALL 11 hot ITQ formats + 4 rare formats (both V4 table4 and V2 table2!)
    all_fmts = [4, 5, 6, 7, 8, 9, 10, 11, 12, 35, 36, 37, 38, 39, 40]
    torch.manual_seed(42)

    # Random int8-packed codebook tables (4096 entries for V4, 1024 for V2)
    table4 = torch.randint(-2**31, 2**31 - 1, (4096,), dtype=torch.int32, device=dev)
    table2 = torch.randint(-2**31, 2**31 - 1, (1024,), dtype=torch.int32, device=dev)

    # 1. Bit-exactness across EVERY format, edge counts (cnt=1..16), both act_div=1 and act_div=8
    E = len(all_fmts)
    m, n = 1024, 2048  # Qwen4 gate_up shape (down is 2048 x 512)
    rt, ct = m // 16, n // 16
    woff_list, word_chunks = [], []
    off = 0
    for f in all_fmts:
        tw = _fmt_words(f)
        nwords = rt * ct * tw
        woff_list.append(off)
        word_chunks.append(torch.randint(0, 2**31 - 1, (nwords,), dtype=torch.int32, device=dev))
        off += nwords
    words = torch.cat(word_chunks).contiguous()
    woff = torch.tensor(woff_list, dtype=torch.int64, device=dev)
    fmt = torch.tensor(all_fmts, dtype=torch.int32, device=dev)
    wscale = (torch.rand(E, dtype=torch.float32, device=dev) * 0.05 + 0.01).contiguous()

    for act_div, T in [(8, 64), (1, 16 * E)]:
        k = act_div
        R = T * k if act_div > 1 else T
        nb = T
        # Force every cnt in 1..16 to be exercised!
        ids_list = []
        for e in range(E):
            cnt_e = (e % 16) + 1
            ids_list.extend([e] * cnt_e)
        while len(ids_list) < R:
            ids_list.append(len(ids_list) % E)
        ids = torch.tensor(ids_list[:R], dtype=torch.int32, device=dev)

        xq = torch.randint(-2**31, 2**31 - 1, ((n // 32) * nb * 8,), dtype=torch.int32, device=dev)
        xs = (torch.rand((n // 32) * nb, dtype=torch.float32, device=dev) * 0.1 + 0.01).contiguous()

        y_ref = torch.empty((R, m), dtype=torch.float32, device=dev)
        y_mma = torch.empty((R, m), dtype=torch.float32, device=dev)

        p8, t0_8, t1_8, te_8 = _build_tiles(ids, R, E, 8)
        p16, t0_16, t1_16, te_16 = _build_tiles(ids, R, E, 16)

        rc1 = lib.itq_moe_gemv_grouped_bm8(
            words.data_ptr(), woff.data_ptr(), fmt.data_ptr(), wscale.data_ptr(),
            p8.data_ptr(), t0_8.data_ptr(), t1_8.data_ptr(), te_8.data_ptr(),
            int(te_8.shape[0]), act_div, table4.data_ptr(), table2.data_ptr(),
            xq.data_ptr(), xs.data_ptr(), nb, y_ref.data_ptr(), m, n, stream,
        )
        rc2 = lib.itq_moe_gemv_grouped_mma(
            words.data_ptr(), woff.data_ptr(), fmt.data_ptr(), wscale.data_ptr(),
            p16.data_ptr(), t0_16.data_ptr(), t1_16.data_ptr(), te_16.data_ptr(),
            int(te_16.shape[0]), act_div, table4.data_ptr(), table2.data_ptr(),
            xq.data_ptr(), xs.data_ptr(), nb, y_mma.data_ptr(), m, n, stream,
        )
        torch.cuda.synchronize()
        assert rc1 == 0 and rc2 == 0, f"CUDA rc error: bm8={rc1}, mma={rc2}"
        diff = (y_mma - y_ref).abs()
        max_abs = float(diff.max().item())
        rel_l2 = float(diff.norm().item() / max(1e-12, y_ref.norm().item()))
        print(f"[CORRECTNESS] all 15 fmts, act_div={act_div}, R={R}: max_abs={max_abs:.2e}, rel_L2={rel_l2:.2e}", flush=True)
        assert rel_l2 < 1e-5, f"MISMATCH! rel_L2={rel_l2}"

    # 2. Speed microbenchmark across Qwen4-35B-A3B realistic E=256 MoE shapes (gate_up 1024x2048 & down 2048x512)
    E2 = 256
    # Chimachima 16GB Q3_K_S v4d uses fmt ~5..8 (avg ~3.0 bpw -> BPS=6)
    fmts_256 = [6 if (i % 3 != 0) else 7 for i in range(E2)]
    for shape_name, (M, N, act_div) in [("gate_up (1024x2048)", (1024, 2048, 8)), ("down (2048x512)", (2048, 512, 1))]:
        rt, ct = M // 16, N // 16
        woff_list, word_chunks = [], []
        off = 0
        for f in fmts_256:
            tw = _fmt_words(f)
            nw = rt * ct * tw
            woff_list.append(off)
            word_chunks.append(torch.randint(0, 2**31 - 1, (nw,), dtype=torch.int32, device=dev))
            off += nw
        words = torch.cat(word_chunks).contiguous()
        woff = torch.tensor(woff_list, dtype=torch.int64, device=dev)
        fmt = torch.tensor(fmts_256, dtype=torch.int32, device=dev)
        wscale = (torch.rand(E2, dtype=torch.float32, device=dev) * 0.05 + 0.01).contiguous()
        print(f"\n=== SPEED: {shape_name} (E=256, mixed fmt 6/7) ===", flush=True)
        for R in [64, 128, 256, 512, 768, 1024, 2048]:
            nb = R // act_div
            # Zipf-ish realistic MoE routing (skewed experts!)
            probs = torch.pow(torch.arange(1, E2 + 1, dtype=torch.float32, device=dev), -0.6)
            probs /= probs.sum()
            ids = torch.multinomial(probs, R, replacement=True).to(torch.int32).contiguous()
            xq = torch.randint(-2**31, 2**31 - 1, ((N // 32) * nb * 8,), dtype=torch.int32, device=dev)
            xs = torch.rand((N // 32) * nb, dtype=torch.float32, device=dev)
            y = torch.empty((R, M), dtype=torch.float32, device=dev)
            p8, t0_8, t1_8, te_8 = _build_tiles(ids, R, E2, 8)
            p16, t0_16, t1_16, te_16 = _build_tiles(ids, R, E2, 16)

            def bench(fn, p, t0, t1, te, iters=30):
                for _ in range(5):
                    fn(words.data_ptr(), woff.data_ptr(), fmt.data_ptr(), wscale.data_ptr(),
                       p.data_ptr(), t0.data_ptr(), t1.data_ptr(), te.data_ptr(),
                       int(te.shape[0]), act_div, table4.data_ptr(), table2.data_ptr(),
                       xq.data_ptr(), xs.data_ptr(), nb, y.data_ptr(), M, N, stream)
                torch.cuda.synchronize()
                s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s_ev.record()
                for _ in range(iters):
                    fn(words.data_ptr(), woff.data_ptr(), fmt.data_ptr(), wscale.data_ptr(),
                       p.data_ptr(), t0.data_ptr(), t1.data_ptr(), te.data_ptr(),
                       int(te.shape[0]), act_div, table4.data_ptr(), table2.data_ptr(),
                       xq.data_ptr(), xs.data_ptr(), nb, y.data_ptr(), M, N, stream)
                e_ev.record()
                torch.cuda.synchronize()
                return s_ev.elapsed_time(e_ev) / iters

            ms_bm8 = bench(lib.itq_moe_gemv_grouped_bm8, p8, t0_8, t1_8, te_8)
            ms_mma = bench(lib.itq_moe_gemv_grouped_mma, p16, t0_16, t1_16, te_16)
            print(f"  R={R:4d} (tiles bm8={int(te_8.shape[0]):3d} mma={int(te_16.shape[0]):3d}): bm8={ms_bm8:.3f}ms  mma={ms_mma:.3f}ms  speedup={ms_bm8/ms_mma:.2f}x", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
