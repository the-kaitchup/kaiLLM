# SPDX-License-Identifier: Apache-2.0
"""The MoE router on AMD RDNA 3 GPUs with the router GEMV and the exact top-8 in one launch
(native/kernels/inkling_glue_rdna.cu router_gemv_topk8_128_rdna_kernel, glue_cuda.rms_pair_route with
KAILLM_INKLING_ROUTER_FUSED_RDNA=1) against the separate GEMV and top-8 launches (=0), at Inkling's shapes
(D = 2304, 128 experts, top-8):
  1. T = 1 .. 32 tokens, BF16 and FP16 outputs, with and without a router bias, some rows with tied scores: the same
     expert ids, weights, normed rows and router probabilities (bits);
  2. many calls in a row and CUDA-graph replays: the completion counter is back at 0 after every launch and the
     results stay the same;
  3. with TIMES=1, the time per call of both (CUDA graph of 50 calls);
  4. the ffn_norm launch writing the gate_up ITQ stage's decode input (prep_stage, KAILLM_INKLING_NORM_PREP_RDNA):
     xq / xs the same bits as itq_prep_rows_fast on the 16-bit rows, and the stage's decode output the same bits with
     and without it, for T = 1 .. 24, BF16 and FP16, with and without a post input scale.
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_router_rdna.py
"""

from __future__ import annotations

import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

D, E = 2304, 128


def run(x, nw, router, bias, out_dtype, fused: bool):
    from vllm_gguf_plugin.inkling import glue_cuda

    os.environ["KAILLM_INKLING_ROUTER_FUSED_RDNA"] = "1" if fused else "0"
    h32 = torch.empty((x.shape[0], D), dtype=torch.float32, device=x.device)
    h16, ids, w = glue_cuda.rms_pair_route(x, nw, 1e-6, router, bias, 2.5, h_f32=h32, out_dtype=out_dtype)
    probs = glue_cuda._scratch(x.device)["probs"][: x.shape[0]].clone()
    return h16.clone(), ids.clone(), w.clone(), h32.clone(), probs


def same(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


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


def main():
    if not torch.version.hip:
        print("SKIP: the RDNA kernels need an AMD GPU on ROCm")
        return 0
    from vllm_gguf_plugin.inkling import glue_cuda, glue_rdna

    dev = torch.device("cuda")
    if not glue_rdna.enabled(dev):
        print("SKIP: not an RDNA GPU, or KAILLM_INKLING_GLUE_RDNA=0")
        return 0
    gen = torch.Generator().manual_seed(17)
    nw = (torch.rand(D, generator=gen) + 0.5).to(dev)
    router = (torch.randn(E, D, generator=gen) / 50).to(dev)
    bias = (torch.randn(E, generator=gen) / 10).to(dev)
    tied = router.clone()
    tied[7] = tied[3]          # experts 3 and 7, and 64 and 65, score the same: the smaller index must win
    tied[65] = tied[64]
    ok = True
    for T in (1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 24, 32):
        x = (torch.randn(T, D, generator=gen) * 2.0).to(dev)
        for out_dtype in (torch.bfloat16, torch.float16):
            for rw, b, label in ((router, bias, "bias"), (router, None, "no bias"), (tied, bias, "tied")):
                ref = run(x, nw, rw, b, out_dtype, False)
                got = run(x, nw, rw, b, out_dtype, True)
                good = all(same(g, r) for g, r in zip(got, ref))
                ok &= good
                if not good:
                    names = ("h16", "ids", "weights", "h_f32", "probs")
                    print(f"FAIL T={T} {out_dtype} {label}: differ in "
                          f"{[n for n, g, r in zip(names, got, ref) if not same(g, r)]}", flush=True)
        print(f"router T={T:2d}: fused == separate launches (ids, weights, rows, probs; bf16/fp16; bias/none/tied): "
              f"{ok}", flush=True)
    counter = glue_rdna.route_done_counter(dev)
    zero = int(counter.item()) == 0
    ok &= zero
    print(f"completion counter back at 0 after {12 * 6} calls: {zero}", flush=True)

    # CUDA graph: replays give the same results and leave the counter at 0
    os.environ["KAILLM_INKLING_ROUTER_FUSED_RDNA"] = "1"
    x = (torch.randn(4, D, generator=gen) * 2.0).to(dev)
    ref = run(x, nw, router, bias, torch.bfloat16, False)
    os.environ["KAILLM_INKLING_ROUTER_FUSED_RDNA"] = "1"
    h32 = torch.empty((4, D), dtype=torch.float32, device=dev)
    holder = {}

    def step():
        holder["out"] = glue_cuda.rms_pair_route(x, nw, 1e-6, router, bias, 2.5, h_f32=h32)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(8):
            step()
    graph_ok = True
    for _ in range(5):
        g.replay()
        torch.cuda.synchronize()
        h16, ids, w = holder["out"]
        graph_ok &= same(ids, ref[1]) and same(w, ref[2]) and same(h16, ref[0]) and int(counter.item()) == 0
    ok &= graph_ok
    print(f"CUDA graph of 8 routers, 5 replays: same results, counter 0: {graph_ok}", flush=True)
    del g

    if os.getenv("TIMES", "0") == "1":
        for T in (1, 2, 4):
            x = (torch.randn(T, D, generator=gen) * 2.0).to(dev)
            h32 = torch.empty((T, D), dtype=torch.float32, device=dev)
            t = {}
            for fused in (False, True):
                os.environ["KAILLM_INKLING_ROUTER_FUSED_RDNA"] = "1" if fused else "0"
                t[fused] = graph_us(lambda: glue_cuda.rms_pair_route(x, nw, 1e-6, router, bias, 2.5, h_f32=h32))
            print(f"  TIME T={T}: separate {t[False]:.1f} us -> fused {t[True]:.1f} us per call", flush=True)
    os.environ.pop("KAILLM_INKLING_ROUTER_FUSED_RDNA", None)

    # 4. the norm launch writing the gate_up stage's decode input
    import numpy as np
    from test_inkling_itq_moe import make_tensor
    from vllm_gguf_plugin.inkling import itq_moe
    from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage

    ngen = np.random.default_rng(11)
    all_fm = [(4, b) for b in range(4, 13)] + [(2, b) for b in range(3, 9)]
    prep_ok = True
    for with_pis in (True, False):
        desc, comps = make_tensor(len(all_fm), D, D, all_fm, ngen, pis_per_expert=False)
        if not with_pis:
            comps.pop("post_input_scale", None)
            desc["components"].pop("post_input_scale", None)
        stage = ITQExpertStage(desc, {kk: v.clone() for kk, v in comps.items()}, "cuda")
        lib = itq_moe._lib(dev)
        for T in (1, 2, 3, 4, 8, 13, 24):
            x = (torch.randn(T, D, generator=gen) * 2.0).to(dev)
            ids = torch.stack([torch.randperm(len(all_fm))[:8] for _ in range(T)]).to(dev)
            for out_dtype in (torch.bfloat16, torch.float16):
                h32 = torch.empty((T, D), dtype=torch.float32, device=dev)
                h16, _, _ = glue_cuda.rms_pair_route(x, nw, 1e-6, router, bias, 2.5, h_f32=h32, out_dtype=out_dtype,
                                                     prep_stage=stage)
                entry = itq_moe._PREPARED.get(id(h16))
                if entry is None or entry[0]() is not h16:
                    prep_ok = False
                    print(f"FAIL prep T={T} {out_dtype} pis={with_pis}: no prepared input offered", flush=True)
                    continue
                xq, xs = entry[2].clone(), entry[3].clone()
                rq = torch.empty_like(xq)
                rs = torch.empty_like(xs)
                pis = stage.pis
                lib.itq_prep_rows_fast(h16.data_ptr(), 2 if out_dtype == torch.float16 else 1,
                                       None if pis is None else pis.data_ptr(), stage.su.data_ptr(), rq.data_ptr(),
                                       rs.data_ptr(), T, D, h16.stride(0), 256, T,
                                       torch.cuda.current_stream(dev).cuda_stream)
                with_prep = stage.run_raw_decode(h16, ids, True).clone()   # takes the offered input
                without = stage.run_raw_decode(h16, ids, True)             # its own prep
                good = (same(xq, rq) and same(xs, rs) and same(with_prep, without)
                        and id(h16) not in itq_moe._PREPARED)
                prep_ok &= good
                if not good:
                    print(f"FAIL prep T={T} {out_dtype} pis={with_pis}: xq {same(xq, rq)} xs {same(xs, rs)} "
                          f"decode {same(with_prep, without)}", flush=True)
        del stage
    ok &= prep_ok
    print(f"norm launch writing the gate_up decode input (T 1-24, bf16/fp16, with/without pis): same bits: {prep_ok}",
          flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
