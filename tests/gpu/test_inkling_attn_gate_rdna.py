# SPDX-License-Identifier: Apache-2.0
"""Two decode attention launches saved on AMD RDNA 3 GPUs, each against the launches it replaces, bit for bit:

1. attn_cuda.flash_decode_g3_gate (the attention gate and the gated output's ggml q8_1 in the split reduce,
   native/kernels/inkling_attn_rdna.cu) against attn_cuda.flash_decode_g3 followed by glue_rdna.gate_attn_q8_1: the
   same 16-bit output and the same q8_1 words, BF16 and FP16 caches, short and medium contexts, sliding-window and
   full attention, one and two requests, 4 .. 32 splits; and the same in the draft-verify attention
   (attn_cuda.flash_verify_g3 with gate), 2 .. 6 rows a request.
2. decode_fused.decode_pre_attn_fused with a KV head's K and V in two workgroups
   (native/kernels/inkling_decode_fused_rdna.cu, KAILLM_INKLING_PRE_ATTN_SPLIT_RDNA) against the original kernel: the
   same query and relative outputs, conv state and KV cache, with and without dynamic taps and tau, 16-bit and
   float32 conv states, int32 and int64 state indices, 1 .. 4 tokens, one of them without a cache slot.

With TIMES=1 the time of both per call (CUDA graph of 50 calls).
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_attn_gate_rdna.py
"""

from __future__ import annotations

import os
import statistics
import sys
from types import SimpleNamespace

import torch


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


def same(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def attention_case(dev, kv_dtype, seqs, cache_blocks=64):
    reqs = len(seqs)
    cache = (torch.randn(cache_blocks, 8, 16, 256, device=dev) * 0.25).to(kv_dtype)
    q = (torch.randn(reqs, 24, 128, device=dev) * 0.3).to(kv_dtype)
    rel = torch.randn(reqs, 24, 16, device=dev, dtype=torch.float32) * 0.2
    sink = (torch.randn(reqs, 24, device=dev) * 0.2).to(kv_dtype)
    gate = (torch.randn(reqs, 3072, device=dev) * 1.5).to(kv_dtype)
    bt = torch.zeros((reqs, cache_blocks), dtype=torch.int32, device=dev)
    cur = 0
    for r, sl in enumerate(seqs):
        npages = (sl + 15) // 16
        bt[r, :npages] = torch.arange(cur, cur + npages, dtype=torch.int32, device=dev)
        cur += npages
    md = SimpleNamespace(
        tiles=torch.zeros((reqs, 1), dtype=torch.int32, device=dev),
        block_table=bt,
        seq_lens=torch.tensor(seqs, dtype=torch.int32, device=dev),
        query_start_loc=torch.arange(0, reqs + 1, dtype=torch.int32, device=dev),
    )
    return cache, q, rel, sink, gate, md


def split_env(reqs, window):
    return f"KAILLM_ATTN_{'SWA' if window else 'FULL'}_SPLITS_B{1 if reqs <= 1 else 2}"


def check_gate_reduce(dev, times: bool) -> bool:
    from vllm_gguf_plugin.inkling import attn_cuda, glue_rdna

    torch.manual_seed(7)
    extent, scale = 64, 128.0 ** -0.5
    bias = torch.randn(extent, 16, device=dev, dtype=torch.float32) * 0.1
    ok = True
    for kv_dtype in (torch.bfloat16, torch.float16):
        for seqs, window in (([17], 0), ([64], 512), ([300], 0), ([300], 512), ([19, 257], 0), ([700, 5], 512)):
            cache, q, rel, sink, gate, md = attention_case(dev, kv_dtype, seqs)
            if len(seqs) == 1:
                gate[0, 640:672] = 0.0
                q[0, 5] = 0.0            # a head with the same score at every position
                cache[:, 3, :, 128:] = 0  # a KV head with zero values: all-zero q8_1 blocks (d = 0)
            name = split_env(len(seqs), window)
            for S in (4, 8, 12, 16, 24, 32):
                os.environ[name] = str(S)
                att = attn_cuda.flash_decode_g3(q, rel, sink, bias, cache, md, scale, window, extent, splits=S)
                ref, ref_q8 = glue_rdna.gate_attn_q8_1(att, gate)
                res = attn_cuda.flash_decode_g3_gate(q, rel, sink, bias, cache, md, scale, window, extent, gate)
                good = (res is not None and same(res[0], ref) and same(res[1], ref_q8)
                        and bool(torch.isfinite(res[0].float()).all()))
                ok &= good
                if not good:
                    what = "not taken" if res is None else f"out {same(res[0], ref)} q8_1 {same(res[1], ref_q8)}"
                    print(f"FAIL gate in the reduce {kv_dtype} seqs={seqs} window={window} S={S}: {what}", flush=True)
            os.environ.pop(name, None)
        print(f"gate + q8_1 in the split reduce, {str(kv_dtype):14s}: the same bits as the two launches: {ok}",
              flush=True)
    # a split count or a gate layout the path does not take: None, the caller keeps the two launches
    cache, q, rel, sink, gate, md = attention_case(dev, torch.bfloat16, [40])
    os.environ["KAILLM_ATTN_FULL_SPLITS_B1"] = "1"
    declined = attn_cuda.flash_decode_g3_gate(q, rel, sink, bias, cache, md, scale, 0, extent, gate) is None
    os.environ.pop("KAILLM_ATTN_FULL_SPLITS_B1", None)
    declined &= attn_cuda.flash_decode_g3_gate(q, rel, sink, bias, cache, md, scale, 0, extent, gate.float()) is None
    ok &= declined
    print(f"one split or a float32 gate: left to the two launches: {declined}", flush=True)
    if times:
        for seq_len, window in ((256, 512), (1024, 512), (1024, 0), (4096, 0)):
            cache, q, rel, sink, gate, md = attention_case(dev, torch.bfloat16, [seq_len], cache_blocks=260)
            t_two = graph_us(lambda: glue_rdna.gate_attn_q8_1(
                attn_cuda.flash_decode_g3(q, rel, sink, bias, cache, md, scale, window, extent), gate))
            t_one = graph_us(lambda: attn_cuda.flash_decode_g3_gate(q, rel, sink, bias, cache, md, scale, window,
                                                                    extent, gate))
            line = f"  TIME attention + gate, context {seq_len:4d} window {window:3d}: {t_two:5.1f} us -> {t_one:5.1f} us"
            name = split_env(1, window)
            for S in (12, 24):
                os.environ[name] = str(S)
                t_s = graph_us(lambda: attn_cuda.flash_decode_g3_gate(q, rel, sink, bias, cache, md, scale, window,
                                                                      extent, gate))
                line += f", {S} splits {t_s:5.1f} us"
            os.environ.pop(name, None)
            print(line, flush=True)
    return ok


def check_gate_verify(dev) -> bool:
    """The same in the draft-verify attention (attn_cuda.flash_verify_g3 with gate): 2 .. 6 rows a request."""
    from vllm_gguf_plugin.inkling import attn_cuda, glue_rdna

    torch.manual_seed(13)
    extent, scale = 64, 128.0 ** -0.5
    bias = torch.randn(extent, 16, device=dev, dtype=torch.float32) * 0.1
    ok = True
    for kv_dtype in (torch.bfloat16, torch.float16):
        cache = (torch.randn(64, 8, 16, 256, device=dev) * 0.25).to(kv_dtype)
        for qlens, seqs, window in (([2], [90], 512), ([4], [250], 0), ([6], [300], 512), ([3, 4], [48, 260], 0)):
            reqs, T = len(seqs), sum(qlens)
            q = (torch.randn(T, 24, 128, device=dev) * 0.3).to(kv_dtype)
            rel = torch.randn(T, 24, 16, device=dev, dtype=torch.float32) * 0.2
            sink = (torch.randn(T, 24, device=dev) * 0.2).to(kv_dtype)
            gate = (torch.randn(T, 3072, device=dev) * 1.5).to(kv_dtype)
            bt = torch.zeros((reqs, 32), dtype=torch.int32, device=dev)
            cur = 0
            for r, sl in enumerate(seqs):
                npages = (sl + 15) // 16
                bt[r, :npages] = torch.arange(cur, cur + npages, dtype=torch.int32, device=dev)
                cur += npages
            qsl = [0]
            for ql in qlens:
                qsl.append(qsl[-1] + ql)
            md = SimpleNamespace(
                num_reqs=reqs, block_table=bt,
                seq_lens=torch.tensor(seqs, dtype=torch.int32, device=dev),
                query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=dev),
            )
            vw = max(qlens)
            for S in (4, 8, 16, 32):
                att = attn_cuda.flash_verify_g3(q, rel, sink, bias, cache, md, scale, window, extent, vw, splits=S)
                ref, ref_q8 = glue_rdna.gate_attn_q8_1(att, gate)
                res = attn_cuda.flash_verify_g3(q, rel, sink, bias, cache, md, scale, window, extent, vw, splits=S,
                                                gate=gate)
                good = isinstance(res, tuple) and same(res[0], ref) and same(res[1], ref_q8)
                ok &= good
                if not good:
                    what = ("not taken" if not isinstance(res, tuple)
                            else f"out {same(res[0], ref)} q8_1 {same(res[1], ref_q8)}")
                    print(f"FAIL gate in the verify reduce {kv_dtype} rows={qlens} window={window} S={S}: {what}",
                          flush=True)
            one = attn_cuda.flash_verify_g3(q, rel, sink, bias, cache, md, scale, window, extent, vw, splits=1,
                                            gate=gate)
            ok &= not isinstance(one, tuple)
        print(f"gate + q8_1 in the verify split reduce, {str(kv_dtype):14s}: the same bits as the two launches: {ok}",
              flush=True)
    return ok


def check_pre_attn_split(dev, times: bool) -> bool:
    from vllm_gguf_plugin.inkling import decode_fused

    gen = torch.Generator().manual_seed(11)
    ok = True

    def case(T, act, st_dtype, sidx_dtype, dyn, full, no_slot):
        r = lambda *shape, s=0.5: torch.randn(*shape, generator=gen) * s
        args = dict(
            q_in=r(T, 3072).to(act).to(dev), kp_in=r(T, 1024).to(act).to(dev), vp_in=r(T, 1024).to(act).to(dev),
            rel_in=r(T, 384).to(act).to(dev),
            dk_in=r(T, 32, s=0.2).to(act).to(dev) if dyn else None,
            dv_in=r(T, 32, s=0.2).to(act).to(dev) if dyn else None,
            k_conv=r(1024, 4, s=0.3).to(dev), v_conv=r(1024, 4, s=0.3).to(dev),
            q_clip=(torch.rand(3072, generator=gen) + 0.5).to(dev),
            rel_clip=(torch.rand(384, generator=gen) + 0.5).to(dev),
            tau=(torch.rand(T, generator=gen) + 0.5).to(dev) if full else None,
        )
        st = r(6, 2048 + 2304, 3).to(st_dtype).to(dev)
        sidx = torch.randperm(6, generator=gen)[:T].to(sidx_dtype).to(dev)
        cache = r(8, 8, 16, 256, s=0.25).to(act).to(dev)
        slots = torch.randperm(8 * 16, generator=gen)[:T].to(torch.int64)
        if no_slot:
            slots[T - 1] = -1
        return args, st, sidx, cache, slots.to(dev)

    def run(split, args, st, sidx, cache, slots, full):
        os.environ["KAILLM_INKLING_PRE_ATTN_SPLIT_RDNA"] = split
        st2, cache2 = st.clone(), cache.clone()
        q, rel = decode_fused.decode_pre_attn_fused(
            args["q_in"], args["kp_in"], args["vp_in"], args["rel_in"], args["dk_in"], args["dv_in"],
            args["k_conv"], args["v_conv"], args["q_clip"], args["rel_clip"], args["tau"],
            st2, sidx, cache2, slots, 4.0, 2.0, 1e-6, full)
        return q, rel, st2, cache2

    for act in (torch.bfloat16, torch.float16):
        for T in (1, 2, 4):
            for st_dtype in (act, torch.float32):
                for sidx_dtype in (torch.int32, torch.int64):
                    for dyn, full in ((True, True), (False, False), (True, False), (False, True)):
                        c = case(T, act, st_dtype, sidx_dtype, dyn, full, no_slot=T == 4)
                        ref = run("0", *c, full)
                        got = run("1", *c, full)
                        good = all(same(a, b) for a, b in zip(got, ref)) and bool(torch.isfinite(got[0]).all())
                        ok &= good
                        if not good:
                            parts = [same(a, b) for a, b in zip(got, ref)]
                            print(f"FAIL K / V split {act} T={T} state {st_dtype} sidx {sidx_dtype} dyn={dyn} "
                                  f"full={full}: q, rel, state, cache {parts}", flush=True)
        print(f"K and V in two workgroups, {str(act):14s}: the same outputs, conv state and KV cache: {ok}",
              flush=True)
    # the draft-verify kernel (decode_fused.verify_pre_attn_fused): requests of 1 .. 4 rows, verify steps with 0 .. 2
    # accepted drafts and plain prefill rows, with and without earlier context
    def vrun(split, args, st, slots_r, offsets, seqs, accepted, verify, cache, slot_map, full):
        os.environ["KAILLM_INKLING_PRE_ATTN_SPLIT_RDNA"] = split
        st2, cache2 = st.clone(), cache.clone()
        q, rel = decode_fused.verify_pre_attn_fused(
            args["q_in"], args["kp_in"], args["vp_in"], args["rel_in"], args["dk_in"], args["dv_in"],
            args["k_conv"], args["v_conv"], args["q_clip"], args["rel_clip"], args["tau"],
            st2, slots_r, offsets, seqs, accepted, verify, cache2, slot_map, 4.0, 2.0, 1e-6, full)
        return q, rel, st2, cache2

    vok = True
    for act in (torch.bfloat16, torch.float16):
        for qlens, width in (([2], 5), ([3], 6), ([1, 4], 6), ([2, 2, 3], 8)):
            for st_dtype in (act, torch.float32):
                for dyn, full in ((True, True), (False, False)):
                    for is_verify in (True, False):
                        T, reqs = sum(qlens), len(qlens)
                        args, _, _, cache, slot_map = case(T, act, st_dtype, torch.int64, dyn, full, False)
                        st = (torch.randn(reqs + 2, 2048 + 2304, width, generator=gen) * 0.5).to(st_dtype).to(dev)
                        slots_r = (torch.randperm(reqs + 1, generator=gen)[:reqs] + 1).to(torch.int64).to(dev)
                        off = [0]
                        for ql in qlens:
                            off.append(off[-1] + ql)
                        offsets = torch.tensor(off, dtype=torch.int32, device=dev)
                        seqs = torch.tensor([ql + (37 if i % 2 == 0 else 0) for i, ql in enumerate(qlens)],
                                            dtype=torch.int32, device=dev)
                        accepted = torch.tensor([i % 3 for i in range(reqs)], dtype=torch.int32, device=dev)
                        verify = torch.full((reqs,), 1 if is_verify else 0, dtype=torch.uint8, device=dev)
                        c = (args, st, slots_r, offsets, seqs, accepted, verify, cache, slot_map, full)
                        ref = vrun("0", *c)
                        got = vrun("1", *c)
                        good = all(same(x, y) for x, y in zip(got, ref)) and bool(torch.isfinite(got[0]).all())
                        vok &= good
                        if not good:
                            parts = [same(x, y) for x, y in zip(got, ref)]
                            print(f"FAIL verify K / V split {act} rows={qlens} width={width} state {st_dtype} "
                                  f"dyn={dyn} full={full} verify={is_verify}: q, rel, state, cache {parts}",
                                  flush=True)
        print(f"draft-verify K and V in two workgroups, {str(act):14s}: the same outputs, state and cache: {vok}",
              flush=True)
    ok &= vok
    if times:
        for dyn, full in ((False, False), (True, True)):
            args, st, sidx, cache, slots = case(1, torch.bfloat16, torch.bfloat16, torch.int64, dyn, full, False)

            def call():
                decode_fused.decode_pre_attn_fused(
                    args["q_in"], args["kp_in"], args["vp_in"], args["rel_in"], args["dk_in"], args["dv_in"],
                    args["k_conv"], args["v_conv"], args["q_clip"], args["rel_clip"], args["tau"],
                    st, sidx, cache, slots, 4.0, 2.0, 1e-6, full)

            os.environ["KAILLM_INKLING_PRE_ATTN_SPLIT_RDNA"] = "0"
            t_old = graph_us(call)
            os.environ["KAILLM_INKLING_PRE_ATTN_SPLIT_RDNA"] = "1"
            t_new = graph_us(call)
            print(f"  TIME pre-attention, {'full' if full else 'sliding-window'} layer: one wave a KV head "
                  f"{t_old:.1f} us -> K and V apart {t_new:.1f} us", flush=True)
    os.environ.pop("KAILLM_INKLING_PRE_ATTN_SPLIT_RDNA", None)
    return ok


def main():
    if not torch.version.hip:
        print("SKIP: AMD GPU on ROCm only")
        return 0
    from vllm_gguf_plugin.inkling import blackwell

    dev = torch.device("cuda")
    if not blackwell.is_rocm_rdna(dev):
        print("SKIP: not an RDNA GPU")
        return 0
    times = os.getenv("TIMES", "0") == "1"
    ok = check_gate_reduce(dev, times)
    ok &= check_gate_verify(dev)
    ok &= check_pre_attn_split(dev, times)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
