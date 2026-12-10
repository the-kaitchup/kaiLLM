# SPDX-License-Identifier: Apache-2.0
"""The ITQ MoE kernels for AMD RDNA 3 GPUs (inkling/itq_moe_rdna.py, native/kernels/inkling_itq_moe_rdna.cu) on
synthetic expert tensors at Inkling's shapes (test_inkling_itq_moe.py's generator):
  1. moe_segments (two Triton launches) == segments_reference (torch): the routed rows in expert order and the segment
     table, for power-of-two and other expert counts, with and without rows routed to no expert;
  2. prefill_wmma (trellis decode + WMMA in one kernel) against the path it replaces (every expert decoded to int8,
     then the grouped BF16 GEMM) for gate_up (one input per token) and down (one input per routed row): the same
     values (max relative difference < 1e-5; whether they are the same bits is printed), every row written;
  3. with TIMES=1, the time of both paths per call (128 experts, top-8);
  4. the decode GEMV (itq_moe_gemv_rdna) against the kernels of inkling_itq_moe_fast.cu (KAILLM_ITQ_RDNA=0) with
     every format of the kernel's table routed (V4 at 4-12 bits a step, V2 at 3-8), at 4 to 64 routed rows, with the
     tile words loaded by every lane itself (KAILLM_ITQ_RDNA_DIRECT=1, at each prefetch depth KAILLM_ITQ_RDNA_PF),
     with the V2 codebook in shared memory (KAILLM_ITQ_RDNA_T2LDS, the default), gathered through shuffles (=0), and on
     the persistent grid with the codebooks in shared memory
     (KAILLM_ITQ_RDNA_PERSIST=1, 1 or 2 workgroups a compute unit): the same bits.
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_itq_rdna.py
"""

from __future__ import annotations

import os
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_inkling_itq_moe import make_tensor  # noqa: E402


def ms(fn, reps=7):
    for _ in range(2):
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


def check_segments(R: int) -> bool:
    import triton
    from vllm_gguf_plugin.inkling import itq_moe_rdna as rdna
    ok = True
    for experts, per, holes in ((128, 64, False), (128, 64, True), (12, 64, False), (100, 32, True), (256, 64, False)):
        route = torch.randint(0, experts, (R,), device="cuda", dtype=torch.int64)
        if holes:
            route[torch.rand(R, device="cuda") < 0.2] = -1
        valid = int((route >= 0).sum())
        for dtype in (torch.int64, torch.int32):
            order, segs = rdna.moe_segments(route.to(dtype), experts, per)
            ref_order, ref_segs = rdna.segments_reference(route, experts, per, triton.next_power_of_2(experts))
            same = torch.equal(order[:valid], ref_order[:valid]) and torch.equal(segs, ref_segs)
            # every valid row is in exactly one segment of its expert
            covered = int(segs[segs[:, 0] >= 0, 2].sum()) == valid
            good = same and covered
            ok &= good
            if not good:
                print(f"segments R={R} experts={experts} per={per} holes={holes} {dtype}: order/segs equal {same}, "
                      f"rows covered {covered}  BAD", flush=True)
    return ok


def main():
    if not torch.version.hip:
        print("SKIP: the RDNA kernels need an AMD GPU on ROCm")
        return 0
    from vllm_gguf_plugin.inkling import itq_moe_rdna as rdna
    from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage
    gen = np.random.default_rng(3)
    torch.manual_seed(3)
    ok = True
    seg_ok = all(check_segments(R) for R in (1, 63, 64, 65, 1160, 3768, 16384))
    print(f"segments: two launches == torch reference: {seg_ok}", flush=True)
    ok &= seg_ok

    times = os.getenv("TIMES", "0") == "1"
    E, k = (128, 8) if times else (12, 4)
    fm = [(4, 5), (2, 4), (4, 8), (2, 8), (4, 4), (2, 3), (4, 12), (2, 6), (4, 6), (2, 5), (4, 9), (2, 7)]
    fm = [fm[i % len(fm)] for i in range(E)]
    for name, (m, n), pe in (("gate_up", (2304, 2304), False), ("down", (2304, 1152), True)):
        desc, comps = make_tensor(E, m, n, fm, gen, pis_per_expert=pe)
        stage = ITQExpertStage(desc, {kk: v.clone() for kk, v in comps.items()}, "cuda")
        shared = not pe
        for T in (9, 145, 471, 2048):
            ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)]).cuda()
            xr = (torch.randn(T if shared else T * k, n, device="cuda") * 0.7).to(torch.bfloat16)
            os.environ["KAILLM_ITQ_RDNA"] = "0"
            ref = stage._prefill_gemm(xr, None, ids, shared, "bf16").clone()
            t_ref = ms(lambda: stage._prefill_gemm(xr, None, ids, shared, "bf16")) if times else 0.0
            os.environ["KAILLM_ITQ_RDNA"] = "1"
            ids2 = ids.clone()                       # a fresh routing: its segments are built by this call
            got = rdna.prefill_wmma(stage, xr, ids2, shared)
            if got is None:
                print("FAIL: prefill_wmma declined the stage")
                return 1
            again = stage._prefill_gemm(xr, None, ids2, shared, "bf16")   # through the stage, cached segments
            t_new = ms(lambda: stage._prefill_gemm(xr, None, ids.clone(), shared, "bf16")) if times else 0.0
            bits = torch.equal(got.view(torch.int32), ref.view(torch.int32))
            rel = float((got.double() - ref.double()).abs().max() / ref.double().abs().max())
            good = (rel < 1e-5 and bool(torch.isfinite(got).all())
                    and torch.equal(got.view(torch.int32), again.view(torch.int32)))
            ok &= good
            print(f"{name:8s} [{m}x{n}] T={T:5d}: vs decode + grouped GEMM rel max {rel:.2e}, same bits {bits}"
                  + (f", {t_ref:.2f} -> {t_new:.2f} ms" if times else "") + ("" if good else "  FAIL"), flush=True)
        del stage
    # 4. decode: every format, every split-K layout
    all_fm = [(4, b) for b in range(4, 13)] + [(2, b) for b in range(3, 9)]
    for name, (m, n), pe in (("gate_up", (2304, 2304), False), ("down", (2304, 1152), True)):
        desc, comps = make_tensor(len(all_fm), m, n, all_fm, gen, pis_per_expert=pe)
        stage = ITQExpertStage(desc, {kk: v.clone() for kk, v in comps.items()}, "cuda")
        shared = not pe
        seen, same, cases = set(), True, 0
        for k, T in ((4, 1), (6, 1), (8, 1), (8, 2), (8, 3), (8, 4), (8, 8), (8, 1), (8, 3), (8, 4), (8, 2)):
            ids = torch.stack([torch.randperm(len(all_fm))[:k] for _ in range(T)]).cuda()
            x = (torch.randn(T if shared else T * k, n, device="cuda") * 0.7).to(torch.bfloat16)
            os.environ["KAILLM_ITQ_RDNA"] = "0"
            ref = stage._run_decode(x, ids, shared, 1).clone()
            os.environ["KAILLM_ITQ_RDNA"] = "1"
            for direct, pf, wgs, t2 in (("1", "0", "0", "1"), ("1", "0", "0", "0"), ("0", "0", "0", "0"),
                                        ("1", "1", "0", "0"), ("1", "2", "0", "0"), ("1", "4", "0", "0"),
                                        ("1", "0", "1", "0"), ("1", "0", "2", "0"), ("1", "1", "1", "0"),
                                        ("3", "0", "0", "1"), ("4", "0", "0", "1"), ("5", "0", "0", "1"), ("6", "0", "0", "1")):
                os.environ["KAILLM_ITQ_RDNA_DIRECT"], os.environ["KAILLM_ITQ_RDNA_PF"] = direct, pf
                os.environ["KAILLM_ITQ_RDNA_T2LDS"] = t2
                os.environ["KAILLM_ITQ_RDNA_PERSIST"], os.environ["KAILLM_ITQ_RDNA_PERSIST_WGS"] = (
                    "0" if wgs == "0" else "1"), wgs
                got = stage._run_decode(x, ids, shared, 1)
                one = torch.equal(got.view(torch.int32), ref.view(torch.int32)) and bool(torch.isfinite(got).all())
                if not one:
                    print(f"  differs: {name} k={k} T={T} direct={direct} prefetch={pf} persist={wgs} t2lds={t2}",
                          flush=True)
                same &= one
            for key in ("KAILLM_ITQ_RDNA_DIRECT", "KAILLM_ITQ_RDNA_PF", "KAILLM_ITQ_RDNA_PERSIST",
                        "KAILLM_ITQ_RDNA_PERSIST_WGS", "KAILLM_ITQ_RDNA_T2LDS"):
                os.environ.pop(key)
            seen |= set(ids.flatten().tolist())
            cases += 1
        good = same and len(seen) == len(all_fm)
        ok &= good
        print(f"{name:8s} decode GEMV, {cases} routings over {len(seen)} of {len(all_fm)} formats: same bits as "
              f"inkling_itq_moe_fast.cu's kernels {same}" + ("" if good else "  FAIL"), flush=True)
        del stage
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
