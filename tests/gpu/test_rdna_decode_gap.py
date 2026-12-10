# SPDX-License-Identifier: Apache-2.0
"""GPU verification for RDNA 3 decode optimizations:
  1. Single-table 8-wave LDS ITQ MoE decode GEMV (itq_moe_gemv_rdna_lds) vs global-table itq_moe_gemv_rdna:
     bit-identical outputs across Inkling & Qwen4 shapes, all 15 trellis formats (V4 4-12, V2 3-8), SK in {1, 2, 4},
     pruned (e = -1) rows, and non-divisible row-tile tails.
  2. Wave-0 active-split compacted FlashDecode / FlashVerify reduce (inkling_attn_rdna.cu) vs baseline
     inkling_attn_cuda.cu reduce: bit-identical outputs across S in {1, 4, 8, 16, 32}, short and medium contexts
     (with empty splits), SWA & FULL, BF16 & FP16, decode's reduce as its own launch and in the attention launch
     (KAILLM_ATTN_RDNA_FUSED_REDUCE); plus RDNA 3 split-count selection checks.
  3. GGUF MoE dp4a decode routing on RDNA 3 (inkling/iq_cuda.py: KAILLM_GGUF_DP4A_DECODE=1 vs 0) across
     IQ1_S (19), IQ3_XXS (18), and IQ4_NL (20) at decode row counts; IQ2_S (22) stays on BF16-FMA.
AMD GPU only (ROCm).

    $PY tests/gpu/test_rdna_decode_gap.py
    TIMES=1 $PY tests/gpu/test_rdna_decode_gap.py
"""

from __future__ import annotations

import os
import statistics
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_inkling_itq_moe import make_tensor  # noqa: E402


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


def check_itq_lds(times: bool) -> bool:
    from vllm_gguf_plugin.inkling import itq_moe_rdna as rdna
    from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage

    gen = np.random.default_rng(31)
    torch.manual_seed(31)
    all_fm = [(4, b) for b in range(4, 13)] + [(2, b) for b in range(3, 9)]
    E = len(all_fm)
    ok = True

    shapes = (
        ("inkling_gu", (2304, 2304), False),
        ("inkling_dn", (2304, 1152), True),
        ("qwen4_gu", (1024, 2048), False),
        ("qwen4_dn", (2048, 512), True),
        ("tail_rt", (112, 256), False),  # rt=7 (not divisible by 2, 4, or 8)
    )
    for name, (m, n), pe in shapes:
        desc, comps = make_tensor(E, m, n, all_fm, gen, pis_per_expert=pe)
        if name.startswith("qwen4"):
            desc["rotation_in"] = desc["rotation_out"] = "block256"
            comps.pop("pass_output_scale", None)
        stage = ITQExpertStage(desc, {kk: v.clone() for kk, v in comps.items()}, "cuda")
        shared = not pe
        same_all = True
        for sk in (1, 2, 4):
            for k, T, holes in ((4, 1, False), (8, 1, False), (8, 1, True), (8, 2, False)):
                ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)]).cuda()
                if holes:
                    ids[0, 1] = -1
                    ids[0, 5] = -1
                x = (torch.randn(T if shared else T * k, n, device="cuda") * 0.7).to(torch.bfloat16)
                os.environ["KAILLM_ITQ_RDNA"] = "1"
                os.environ["KAILLM_ITQ_RDNA_SK"] = str(sk)
                os.environ["KAILLM_ITQ_RDNA_LDS"] = "0"
                ref = stage._run_decode(x, ids, shared, 1).clone()
                os.environ["KAILLM_ITQ_RDNA_LDS"] = "1"
                got = stage._run_decode(x, ids, shared, 1)
                valid = ids.reshape(-1) >= 0
                same = (
                    torch.equal(got[valid].view(torch.int32), ref[valid].view(torch.int32))
                    and bool(torch.isfinite(got[valid]).all())
                )
                same_all &= same
                if not same:
                    print(f"FAIL itq_lds {name} sk={sk} k={k} T={T} holes={holes}", flush=True)
        ok &= same_all
        print(f"itq_lds {name:10s} [{m:4d}x{n:4d}] sk=1,2,4: same_bits={same_all}", flush=True)

        if times and name != "tail_rt":
            ids = torch.stack([torch.randperm(E)[:8]]).cuda()
            x = (torch.randn(1 if shared else 8, n, device="cuda") * 0.7).to(torch.bfloat16)
            for sk in (2, 4):
                os.environ["KAILLM_ITQ_RDNA_SK"] = str(sk)
                os.environ["KAILLM_ITQ_RDNA_LDS"] = "0"
                t_glob = ms(lambda: stage._run_decode(x, ids, shared, 1))
                os.environ["KAILLM_ITQ_RDNA_LDS"] = "1"
                t_lds = ms(lambda: stage._run_decode(x, ids, shared, 1))
                print(
                    f"  TIME {name:10s} R=8 sk={sk}: global {t_glob * 1e3:6.1f} us -> lds {t_lds * 1e3:6.1f} us "
                    f"({t_glob / t_lds:.2f}x)",
                    flush=True,
                )
        del stage

    os.environ.pop("KAILLM_ITQ_RDNA_SK", None)
    os.environ.pop("KAILLM_ITQ_RDNA_LDS", None)
    return ok


def check_attn_reduce(times: bool) -> bool:
    from vllm_gguf_plugin.inkling import attn_cuda

    torch.manual_seed(42)
    dev = torch.device("cuda")
    ok = True

    # Verify RDNA 3 split defaults (no longer 170-SM 64-split FULL_B1 fallback for decode; verify keeps the
    # large-GPU 32 full-attention splits at one request).
    s_swa = attn_cuda.pick_splits(1, 512, dev)
    s_full = attn_cuda.pick_splits(1, 0, dev)
    s_vfull = attn_cuda.pick_verify_splits(1, 0, False, 0, dev)
    splits_ok = (s_swa == 16 and s_full == 16 and s_vfull == 32)
    ok &= splits_ok
    print(f"attn_splits RDNA B=1: swa={s_swa} full={s_full} verify_full={s_vfull} ok={splits_ok}", flush=True)

    page_size = 16
    extent = 64
    scale = 128.0 ** -0.5

    for kv_dtype in (torch.bfloat16, torch.float16):
        max_blocks = 64
        cache = (torch.randn(max_blocks, 8, page_size, 256, device=dev) * 0.25).to(kv_dtype)
        bias = torch.randn(extent, 16, device=dev, dtype=torch.float32) * 0.1

        # Decode cases: short ctx (many empty splits) + medium ctx, SWA + FULL, B=1 and B=2
        for reqs, seqs, window in ((1, [17], 0), (1, [64], 512), (1, [300], 0), (1, [300], 512), (2, [19, 257], 0)):
            T = reqs
            q = (torch.randn(T, 24, 128, device=dev) * 0.3).to(kv_dtype)
            rel = torch.randn(T, 24, 16, device=dev, dtype=torch.float32) * 0.2
            sink = (torch.randn(T, 24, device=dev) * 0.2).to(kv_dtype)
            bt = torch.zeros((reqs, 32), dtype=torch.int32, device=dev)
            cur_blk = 0
            for r, sl in enumerate(seqs):
                npages = (sl + page_size - 1) // page_size
                bt[r, :npages] = torch.arange(cur_blk, cur_blk + npages, dtype=torch.int32, device=dev)
                cur_blk += npages
            md = SimpleNamespace(
                tiles=torch.zeros((reqs, 1), dtype=torch.int32, device=dev),
                block_table=bt,
                seq_lens=torch.tensor(seqs, dtype=torch.int32, device=dev),
                query_start_loc=torch.arange(0, reqs + 1, dtype=torch.int32, device=dev),
            )
            for S in (1, 4, 8, 16, 32):
                os.environ["KAILLM_ATTN_RDNA_REDUCE"] = "0"
                ref = attn_cuda.flash_decode_g3(q, rel, sink, bias, cache, md, scale, window, extent, splits=S).clone()
                os.environ["KAILLM_ATTN_RDNA_REDUCE"] = "1"
                for fused in ("0", "1"):   # the RDNA reduce as its own launch, and in the attention launch
                    os.environ["KAILLM_ATTN_RDNA_FUSED_REDUCE"] = fused
                    got = attn_cuda.flash_decode_g3(q, rel, sink, bias, cache, md, scale, window, extent, splits=S)
                    same = (torch.equal(got.view(torch.int32), ref.view(torch.int32))
                            and bool(torch.isfinite(got).all()))
                    ok &= same
                    if not same:
                        diff = float((got - ref).abs().max())
                        print(f"FAIL attn_decode {kv_dtype} reqs={reqs} seqs={seqs} win={window} S={S} fused={fused} "
                              f"max_diff={diff:.2e}", flush=True)
                os.environ.pop("KAILLM_ATTN_RDNA_FUSED_REDUCE", None)

        # Verify cases: V=4 and V=6, B=1 and B=2
        for reqs, qlens, seqs, window in ((1, [4], [250], 0), (1, [6], [300], 512), (2, [3, 4], [48, 260], 0)):
            T = sum(qlens)
            q = (torch.randn(T, 24, 128, device=dev) * 0.3).to(kv_dtype)
            rel = torch.randn(T, 24, 16, device=dev, dtype=torch.float32) * 0.2
            sink = (torch.randn(T, 24, device=dev) * 0.2).to(kv_dtype)
            bt = torch.zeros((reqs, 32), dtype=torch.int32, device=dev)
            cur_blk = 0
            for r, sl in enumerate(seqs):
                npages = (sl + page_size - 1) // page_size
                bt[r, :npages] = torch.arange(cur_blk, cur_blk + npages, dtype=torch.int32, device=dev)
                cur_blk += npages
            qsl = [0]
            for ql in qlens:
                qsl.append(qsl[-1] + ql)
            md = SimpleNamespace(
                num_reqs=reqs,
                block_table=bt,
                seq_lens=torch.tensor(seqs, dtype=torch.int32, device=dev),
                query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=dev),
            )
            vw = max(qlens)
            for S in (1, 4, 8, 16, 32):
                os.environ["KAILLM_ATTN_RDNA_REDUCE"] = "0"
                ref = attn_cuda.flash_verify_g3(q, rel, sink, bias, cache, md, scale, window, extent, vw, splits=S).clone()
                os.environ["KAILLM_ATTN_RDNA_REDUCE"] = "1"
                got = attn_cuda.flash_verify_g3(q, rel, sink, bias, cache, md, scale, window, extent, vw, splits=S)
                same = torch.equal(got.view(torch.int32), ref.view(torch.int32)) and bool(torch.isfinite(got).all())
                ok &= same
                if not same:
                    diff = float((got - ref).abs().max())
                    print(f"FAIL attn_verify {kv_dtype} reqs={reqs} qlens={qlens} S={S} max_diff={diff:.2e}", flush=True)

        counters_zero = attn_cuda._DONE.get(0) is None or int(attn_cuda._DONE[0].abs().sum()) == 0
        ok &= counters_zero
        print(f"attn_reduce {str(kv_dtype):14s} decode (separate and fused reduce) + verify S=1..32: ok={ok}, "
              f"fused completion counters back at 0: {counters_zero}", flush=True)

    if times:
        cache = (torch.randn(128, 8, page_size, 256, device=dev) * 0.25).to(torch.bfloat16)
        bias = torch.randn(extent, 16, device=dev, dtype=torch.float32) * 0.1
        q = (torch.randn(1, 24, 128, device=dev) * 0.3).to(torch.bfloat16)
        rel = torch.randn(1, 24, 16, device=dev, dtype=torch.float32) * 0.2
        sink = (torch.randn(1, 24, device=dev) * 0.2).to(torch.bfloat16)
        for seq_len, window, s_old, s_new in ((256, 0, 64, 16), (256, 512, 32, 16), (1024, 0, 64, 16)):
            npages = (seq_len + 15) // 16
            bt = torch.arange(npages, dtype=torch.int32, device=dev).unsqueeze(0)
            md = SimpleNamespace(
                tiles=torch.zeros((1, 1), dtype=torch.int32, device=dev),
                block_table=bt,
                seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=dev),
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=dev),
            )
            os.environ["KAILLM_ATTN_RDNA_REDUCE"] = "0"
            t_old = ms(lambda: attn_cuda.flash_decode_g3(q, rel, sink, bias, cache, md, scale, window, extent, splits=s_old))
            os.environ["KAILLM_ATTN_RDNA_REDUCE"] = "1"
            t_new = ms(lambda: attn_cuda.flash_decode_g3(q, rel, sink, bias, cache, md, scale, window, extent, splits=s_new))
            print(
                f"  TIME attn ctx={seq_len:4d} win={window:3d}: old(S={s_old:2d}) {t_old * 1e3:5.1f} us -> "
                f"new(S={s_new:2d}, rdna_red) {t_new * 1e3:5.1f} us ({t_old / t_new:.2f}x)",
                flush=True,
            )

    os.environ.pop("KAILLM_ATTN_RDNA_REDUCE", None)
    return ok


def check_gguf_dp4a(times: bool) -> bool:
    from vllm_gguf_plugin.inkling import iq_cuda

    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    dev = torch.device("cuda")
    E, k = 16, 8
    rows, cols = 2304, 2304
    ok = True

    specs = (
        ("IQ1_S", 19, 256, 50),
        ("IQ3_XXS", 18, 256, 98),
        ("IQ4_NL", 20, 32, 18),
    )
    ids = torch.randperm(E, device=dev)[:k].unsqueeze(0).to(torch.int32)
    x = (torch.randn(1, cols, device=dev) * 0.5).to(torch.bfloat16)

    for label, qt, qk, bbytes in specs:
        row_bytes = (cols // qk) * bbytes
        # Synthetic valid GGUF blocks with bounded f16 scales (bytes 0..1 of each block; IQ4_NL's half d too).
        raw = rng.integers(0, 256, size=(E, rows, cols // qk, bbytes), dtype=np.uint8)
        d_f16 = (rng.uniform(-0.05, 0.05, size=(E, rows, cols // qk)).astype(np.float16)).view(np.uint8)
        raw[..., 0:2] = d_f16.reshape(E, rows, cols // qk, 2)
        w = torch.from_numpy(raw.reshape(E, rows, row_bytes)).to(dev)

        os.environ["KAILLM_GGUF_DP4A_DECODE"] = "0"
        ref = iq_cuda.run_iq_moe_cuda(x, w, ids, qt, rows, cols, True).float()
        os.environ["KAILLM_GGUF_DP4A_DECODE"] = "1"
        got = iq_cuda.run_iq_moe_cuda(x, w, ids, qt, rows, cols, True).float()

        finite = bool(torch.isfinite(got).all()) and bool(torch.isfinite(ref).all())
        denom = float(ref.abs().max()) + 1e-6
        rel = float((got - ref).abs().max()) / denom
        # Q8_1 quantization error vs BF16-FMA reference is ~1-2% relative max; check tight agreement.
        good = finite and rel < 0.05
        ok &= good
        msg = f"gguf_dp4a {label:8s} (qt={qt:2d}) R=8: finite={finite} rel_vs_bf16={rel:.4f}"
        if times:
            os.environ["KAILLM_GGUF_DP4A_DECODE"] = "0"
            t_bf16 = ms(lambda: iq_cuda.run_iq_moe_cuda(x, w, ids, qt, rows, cols, True))
            os.environ["KAILLM_GGUF_DP4A_DECODE"] = "1"
            t_dp4a = ms(lambda: iq_cuda.run_iq_moe_cuda(x, w, ids, qt, rows, cols, True))
            msg += f"  bf16={t_bf16 * 1e3:5.1f} us -> dp4a={t_dp4a * 1e3:5.1f} us ({t_bf16 / t_dp4a:.2f}x)"
        print(msg + ("" if good else "  FAIL"), flush=True)

    os.environ.pop("KAILLM_GGUF_DP4A_DECODE", None)
    iq2s_off = iq_cuda._ROCM_RDNA_DP4A_MAX_R.get(22, 0) == 0
    ok &= iq2s_off
    print(f"gguf_dp4a IQ2_S    (qt=22) stays on BF16-FMA: {iq2s_off}", flush=True)
    return ok


def main():
    if not torch.version.hip:
        print("SKIP: RDNA decode gap tests require an AMD GPU on ROCm")
        return 0
    times = os.getenv("TIMES", "0") == "1"
    ok = True
    ok &= check_itq_lds(times)
    ok &= check_attn_reduce(times)
    ok &= check_gguf_dp4a(times)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
