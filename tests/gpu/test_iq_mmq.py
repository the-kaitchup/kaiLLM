# SPDX-License-Identifier: Apache-2.0
"""The int8 IQ MMQ grouped GEMM (triton/fused_moe/iq_mmq.py, default on sm_86: KAILLM_INKLING_IQ_MMQ) on random
IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S experts at Inkling's gate_up shape (128 experts, 2304 x 2304, top-8):
  1. the kernel's codes * scales == ggml_dequantize's float32 weights, bit for bit (4 experts per type);
  2. the Q8_1 quantizer == a torch port (amax / 127, x / d correctly rounded, half away from zero), bit for bit;
  3. the grouped GEMM vs float64 products of the same Q8_1 activations and the dequantized weights (rel < 1e-5) at
     T = 64 / 512 / 2048 (shared input) and one row per slot (T <= 512); its distance to the BF16 workspace path
     (the Q8_1 activation rounding, ~1e-2) is printed;
  4. a CUDA-graph replay == eager;
  5. times per call (CUDA events, quantization included) at T = 128 / 512 / 2048 for the tiles in TILE_SET, vs the
     BF16 workspace path (ggml_dequantize to BF16 + moe_dense).
Then the Q2_0 / Q1_0 kernel (nt_mmq, default on sm_86: KAILLM_INKLING_NT_MMQ) at the down shape (2304 x 1152, one
activation row per routed slot): codes * d == the exact torch dequantization bit for bit, the permuted quantizer,
the GEMM vs float64 (and its distance to the BF16 new-type kernel), graph == eager, times vs
new_types.moe_new_type.
GPU only, < 1.5 GB, ~3-6 min (Triton compiles); TIMES=0 skips 5 (~1-2 min), TYPES=19,16 / TILE_SET="64,64,2,4;..."
narrow it.

    KAILLM_HY4_C_GGUF=<_C_gguf build> timeout 1800 $PY tests/gpu/test_iq_mmq.py
"""

from __future__ import annotations

import os
import sys

import torch

TYPES = {19: ("IQ1_S", 50), 29: ("IQ1_M", 56), 16: ("IQ2_XXS", 66), 17: ("IQ2_XS", 74), 22: ("IQ2_S", 82)}
NT = {42: "Q2_0", 41: "Q1_0", 40: "NVFP4"}
DOWN_COLS = 1152
E, ROWS, COLS, K = 128, 2304, 2304, 8
# (block_m, block_n, num_stages, num_warps)
TILE_SET = [(64, 64, 2, 4), (64, 128, 2, 4), (32, 64, 2, 4), (64, 64, 3, 4), (128, 64, 2, 8), (64, 128, 3, 8)]
I8W_TILES = [(64, 128, 3, 4), (128, 128, 3, 8), (64, 64, 3, 4), (32, 128, 3, 4), (128, 64, 3, 4)]


def random_blocks(t: int, gen: torch.Generator) -> torch.Tensor:
    """Random block bytes with a sane scale: f16 d = 0.01 at bytes 0-1 (IQ1_S / IQ2_*), or IQ1_M's scale nibbles."""
    nb = COLS // 256
    size = TYPES[t][1]
    b = torch.randint(0, 256, (E, ROWS, nb, size), generator=gen, dtype=torch.uint8)
    if t == 29:        # IQ1_M: the f16 scale is the top nibbles of the four uint16 scale words (bytes 48..55)
        for j in (49, 51, 53):
            b[..., j] &= 0x0F
        b[..., 55] = (b[..., 55] & 0x0F) | 0x20          # f16 0x2000 = 2^-7
    else:
        d = torch.full((E, ROWS, nb), 0.01, dtype=torch.float16).view(torch.uint8).reshape(E, ROWS, nb, 2)
        b[..., :2] = d
    return b.reshape(E, ROWS, nb * size)


def ms(fn, reps: int = 10) -> float:
    """Mean ms per call after 3 warm-up calls (the first compiles; the GPU clocks drop during a compile)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def q8_ref(x: torch.Tensor):
    """The quantizer's arithmetic in float32: on CUDA on the GPU, as before; on ROCm in IEEE float32 on the CPU
    (PyTorch's division on AMD GPUs is not correctly rounded, while the kernel's div_rn is)."""
    xf = x.float()
    if torch.version.hip:
        xf = xf.cpu()
    xf = xf.reshape(x.shape[0], -1, 32)
    amax = xf.abs().amax(dim=2)
    d = amax / 127.0
    nz = amax > 0
    v = torch.where(nz[:, :, None], xf / torch.where(nz, d, torch.ones_like(d))[:, :, None], torch.zeros_like(xf))
    q = torch.where(v >= 0, torch.floor(v + 0.5), -torch.floor(0.5 - v))
    q = torch.where(nz[:, :, None], q, torch.zeros_like(q))
    return q.reshape(x.shape[0], -1).to(torch.int8), d


def nt_check(t: int, gen: torch.Generator, tiles, times: bool) -> bool:
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
    from vllm_gguf_plugin.inkling import ggml_types as G
    from vllm_gguf_plugin.triton.fused_moe import iq_mmq as Q
    from vllm_gguf_plugin.triton.fused_moe import new_types as N
    dev = torch.device("cuda")
    name, ok = NT[t], True
    qb, hw = Q.NT_BLOCK[t]
    nb = DOWN_COLS // qb
    b = torch.randint(0, 256, (E, ROWS, nb, 2 * hw), generator=gen, dtype=torch.uint8)
    if t == Q.NVFP4:            # UE4M3 scales around 2^-4 .. 2^0, some zero
        b[..., :4] = torch.randint(0x28, 0x48, (E, ROWS, nb, 4), generator=gen, dtype=torch.uint8)
        b[..., 0] = torch.where(b[..., 0] == 0x30, torch.zeros_like(b[..., 0]), b[..., 0])
    else:
        b[..., :2] = torch.full((E, ROWS, nb), 0.02, dtype=torch.float16).view(torch.uint8).reshape(E, ROWS, nb, 2)
    W = b.reshape(E, ROWS, nb * 2 * hw).to(dev)
    dec_ok = True
    for e in (0, 1, 63, 127):
        ref = G.dequantize(W[e].reshape(-1), t).reshape(ROWS, DOWN_COLS).float()
        got = Q.nt_decode_scaled_codes(W[e], t, ROWS, DOWN_COLS)
        dec_ok &= torch.equal(ref.view(torch.int32), got.view(torch.int32))
    ok &= dec_ok
    print(f"{name}: codes * d == torch dequantize float32 bitwise: {dec_ok}", flush=True)
    x = (torch.randn(512, DOWN_COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
    qn, sn = Q.quantize_q8(x, 0)
    qp, sp = Q.quantize_q8(x, Q.NT_PERM[t])
    v = Q.nt_perm_values(t, dev)
    perm_ok = torch.equal(qp.view(512, -1, 32), qn.view(512, -1, 32)[:, :, v]) and torch.equal(sp, sn)
    ok &= perm_ok
    print(f"{name}: permuted Q8_1 quantizer == plain codes permuted: {perm_ok}", flush=True)

    def mmq_path(x, route, tile=None):
        bm, bn, st, nw = tile or Q.TILES[t]
        sorted_ids, expert_ids, _ = moe_align_block_size(route, bm, E)
        q, s = Q.quantize_q8(x, Q.NT_PERM[t])
        out = torch.empty(route.numel(), ROWS, dtype=torch.float32, device=dev)
        return Q.nt_mmq(q, s, W, sorted_ids, expert_ids, t, ROWS, 1, x.shape[0], out=out, block_m=bm, block_n=bn,
                        num_stages=st, num_warps=nw)

    def new_type_path(x, route):
        bm = N.moe_block_m()
        sorted_ids, expert_ids, n_post = moe_align_block_size(route, bm, E)
        return N.moe_new_type(x, W, sorted_ids, expert_ids, n_post, t, ROWS, 1, x.shape[0], out_dtype=torch.float32,
                              block_m=bm)

    for T in (64, 512, 2048):
        ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).to(torch.int32).to(dev)
        route = ids.reshape(-1, 1)
        x = (torch.randn(T * K, DOWN_COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
        got = mmq_path(x, route)
        q, s = Q.quantize_q8(x, 0)
        xa = (q.double().view(T * K, -1, 32) * s.double()[:, :, None]).view(T * K, DOWN_COLS)
        flat = route.reshape(-1).long()
        ref = torch.empty(flat.numel(), ROWS, dtype=torch.float64, device=dev)
        for e in flat.unique().tolist():
            sel = (flat == e).nonzero(as_tuple=True)[0]
            w = G.dequantize(W[e].reshape(-1), t).reshape(ROWS, DOWN_COLS).double()
            ref[sel] = xa[sel] @ w.t()
        rel = float((ref - got.double()).abs().max() / ref.abs().max().clamp_min(1e-30))
        del ref
        bf = new_type_path(x, route)
        rel_bf = float((bf.double() - got.double()).abs().max() / bf.double().abs().max().clamp_min(1e-30))
        ok &= rel < 1e-5 and bool(torch.isfinite(got).all())
        print(f"{name} T {T:5d} slots : rel max vs float64 {rel:.2e} (vs the BF16 new-type kernel {rel_bf:.2e})",
              flush=True)
        del got, bf
    ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(512)]).to(torch.int32).to(dev)
    route = ids.reshape(-1, 1)
    x = (torch.randn(512 * K, DOWN_COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
    bm, bn, st, nw = Q.TILES[t]
    sorted_ids, expert_ids, _ = moe_align_block_size(route, bm, E)
    out = torch.empty(512 * K, ROWS, dtype=torch.float32, device=dev)

    def call():
        q, s = Q.quantize_q8(x, Q.NT_PERM[t])
        return Q.nt_mmq(q, s, W, sorted_ids, expert_ids, t, ROWS, 1, 512 * K, out=out, block_m=bm, block_n=bn,
                        num_stages=st, num_warps=nw)
    eager = call().clone()
    st_ = torch.cuda.Stream()
    st_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st_):
        call()
    torch.cuda.current_stream().wait_stream(st_)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        call()
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    same = torch.equal(out, eager)
    ok &= same
    print(f"{name}: graph replay == eager: {same}", flush=True)
    del g
    for T in ((128, 512, 2048) if times else ()):
        ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).to(torch.int32).to(dev)
        route = ids.reshape(-1, 1)
        x = (torch.randn(T * K, DOWN_COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
        tn = ms(lambda: new_type_path(x, route))
        tq = ms(lambda: Q.quantize_q8(x, Q.NT_PERM[t]))
        line = f"{name} T {T:5d}: BF16 new-type kernel {tn:6.2f} ms, quantize {tq:5.3f}; mmq"
        for tile in tiles:
            try:
                tm = f"{ms(lambda: mmq_path(x, route, tile)):6.2f}"
            except Exception as e:
                tm = f"({type(e).__name__})"
            line += f"  {','.join(map(str, tile))}: {tm}"
        print(line, flush=True)
    del W
    torch.cuda.empty_cache()
    return ok


def main():
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
    from vllm_gguf_plugin import ops
    from vllm_gguf_plugin.triton.fused_moe import iq_mmq as Q
    from vllm_gguf_plugin.triton.fused_moe import new_types as N
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(7)
    ok = True
    only = [int(v) for v in os.environ.get("TYPES", "").split(",") if v] or list(TYPES) + list(NT)
    tiles = [tuple(int(v) for v in it.split(",")) for it in os.environ.get("TILE_SET", "").split(";") if it] or TILE_SET
    times = os.environ.get("TIMES", "1") == "1"          # TIMES=0: exactness and graph checks only (short GPU run)

    def workspace_path(x, W, route, t, shared):
        sorted_ids, expert_ids, _ = moe_align_block_size(route, 64, E)
        T = x.shape[0]
        out = torch.empty(route.numel(), ROWS, dtype=torch.float32, device=dev)
        for c0 in range(0, E, 16):
            n = min(E, c0 + 16) - c0
            ws = ops.ggml_dequantize(W[c0:c0 + n].reshape(n * ROWS, -1), t, n * ROWS, COLS,
                                            torch.bfloat16).view(n, ROWS, COLS)
            ec = torch.where((expert_ids >= c0) & (expert_ids < c0 + n), expert_ids - c0,
                             torch.full_like(expert_ids, -1))
            N.moe_dense(x, ws, sorted_ids, ec, ROWS, K if shared else 1, T, out=out, block_m=64, block_n=128,
                        num_stages=3)
        return out

    def mmq_path(x, W, route, t, shared, tile=None):
        bm, bn, st, nw = tile or Q.TILES[t]
        sorted_ids, expert_ids, _ = moe_align_block_size(route, bm, E)
        q, s = Q.quantize_q8(x)
        out = torch.empty(route.numel(), ROWS, dtype=torch.float32, device=dev)
        return Q.iq_mmq(q, s, W, sorted_ids, expert_ids, t, ROWS, K if shared else 1, x.shape[0], out=out,
                        block_m=bm, block_n=bn, num_stages=st, num_warps=nw)

    def i8w_path(x, W, route, t, shared, tile=None):
        """ggml_iq_codes (32 experts at a time) + i8w_moe_gemm, as inkling/moe.py _run_iq_i8w."""
        bm, bn, st, nw = tile or Q.i8w_tile(route.numel())
        sorted_ids, expert_ids, _ = moe_align_block_size(route, bm, E)
        q, s = Q.quantize_q8(x)
        out = torch.empty(route.numel(), ROWS, dtype=torch.float32, device=dev)
        for c0 in range(0, E, 32):
            n = min(E, c0 + 32) - c0
            codes, scales = ops.ggml_iq_codes(W[c0:c0 + n].reshape(n * ROWS, -1), t, n * ROWS, COLS)
            ec = torch.where((expert_ids >= c0) & (expert_ids < c0 + n), expert_ids - c0,
                             torch.full_like(expert_ids, -1))
            Q.i8w_moe_gemm(q, s, codes.view(n, ROWS, COLS), scales.view(n, ROWS, -1), sorted_ids, ec, ROWS,
                           K if shared else 1, x.shape[0], out, block_m=bm, block_n=bn, num_stages=st, num_warps=nw)
        return out

    def f64_ref(x, W, route, t, shared):
        """float64 products of the Q8_1-dequantized activations with each expert's ggml_dequantize float32 weights."""
        q, s = Q.quantize_q8(x)
        xa = (q.double().reshape(x.shape[0], -1, 32) * s.double()[:, :, None]).reshape(x.shape[0], -1)
        flat = route.reshape(-1).long()
        rows_in = torch.arange(flat.numel(), device=dev) // (K if shared else 1)
        ref = torch.empty(flat.numel(), ROWS, dtype=torch.float64, device=dev)
        for e in flat.unique().tolist():
            sel = (flat == e).nonzero(as_tuple=True)[0]
            w = ops.ggml_dequantize(W[e], t, ROWS, COLS, torch.float32).double()
            ref[sel] = xa[rows_in[sel]] @ w.t()
        return ref

    for t in only:
        if t in NT:
            ok &= nt_check(t, gen, tiles, times)
            continue
        name = TYPES[t][0]
        W = random_blocks(t, gen).to(dev)
        # 1. codes * scales == ggml_dequantize (float32, bitwise)
        dec_ok = True
        for e in (0, 1, 63, 127):
            ref = ops.ggml_dequantize(W[e], t, ROWS, COLS, torch.float32)
            got = Q.decode_scaled_codes(W[e], t, ROWS, COLS)
            same = torch.equal(ref.view(torch.int32), got.view(torch.int32))
            if not same:
                bad = (ref.view(torch.int32) != got.view(torch.int32)).nonzero()
                print(f"{name} expert {e}: codes * scales differ at {bad.shape[0]} weights, first {bad[:3].tolist()}: "
                      f"ref {ref[tuple(bad[0])].item()} got {got[tuple(bad[0])].item()}", flush=True)
            dec_ok &= same
        ok &= dec_ok
        print(f"{name}: codes * scales == ggml_dequantize float32 bitwise: {dec_ok}", flush=True)
        cuda_ok = True
        for e in (0, 1, 63, 127):
            ref = ops.ggml_dequantize(W[e], t, ROWS, COLS, torch.float32)
            codes, scales = ops.ggml_iq_codes(W[e], t, ROWS, COLS)
            g = COLS // scales.shape[1]
            got = (codes.float().view(ROWS, -1, g) * scales[:, :, None]).view(ROWS, COLS)
            cuda_ok &= torch.equal(ref.view(torch.int32), got.view(torch.int32))
        ok &= cuda_ok
        print(f"{name}: ggml_iq_codes codes * scales == ggml_dequantize float32 bitwise: {cuda_ok}", flush=True)
        # 2. quantizer
        x = (torch.randn(512, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
        x[3, 64:96] = 0
        q, s = Q.quantize_q8(x)
        qr, sr = q8_ref(x)
        qsame = torch.equal(q.cpu(), qr.cpu()) and torch.equal(s.cpu().view(torch.int32), sr.cpu().view(torch.int32))
        ok &= qsame
        print(f"{name}: Q8_1 quantizer == torch port bitwise: {qsame}", flush=True)
        # 3. grouped GEMM vs float64 (and the BF16 workspace path's distance)
        for T in (64, 512, 2048):
            for shared in (True, False):
                if not shared and T > 512:
                    continue
                ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).to(torch.int32).to(dev)
                rows_x = T if shared else T * K
                x = (torch.randn(rows_x, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
                route = ids if shared else ids.reshape(-1, 1)
                ref = f64_ref(x, W, route, t, shared)
                got = mmq_path(x, W, route, t, shared)
                rel = float((ref - got.double()).abs().max() / ref.abs().max().clamp_min(1e-30))
                g8 = i8w_path(x, W, route, t, shared)
                same8 = torch.equal(g8, got)
                rel8 = float((ref - g8.double()).abs().max() / ref.abs().max().clamp_min(1e-30))
                ok &= rel8 < 1e-5 and bool(torch.isfinite(g8).all())
                print(f"{name} T {T:5d} {'shared' if shared else 'slots '}: i8w == iq_mmq bitwise {same8}, "
                      f"rel max vs float64 {rel8:.2e}", flush=True)
                del g8
                ws = workspace_path(x, W, route, t, shared)
                rel_ws = float((ws.double() - got.double()).abs().max() / ws.double().abs().max().clamp_min(1e-30))
                ok &= rel < 1e-5 and bool(torch.isfinite(got).all())
                print(f"{name} T {T:5d} {'shared' if shared else 'slots '}: rel max vs float64 {rel:.2e} "
                      f"(vs the BF16 workspace path {rel_ws:.2e})", flush=True)
                del ref, got, ws
        # 4. CUDA graph replay == eager (T = 512, shared)
        ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(512)]).to(torch.int32).to(dev)
        x = (torch.randn(512, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
        bm, bn, st, nw = Q.TILES[t]
        sorted_ids, expert_ids, _ = moe_align_block_size(ids, bm, E)
        out = torch.empty(512 * K, ROWS, dtype=torch.float32, device=dev)

        def call():
            q, s = Q.quantize_q8(x)
            return Q.iq_mmq(q, s, W, sorted_ids, expert_ids, t, ROWS, K, 512, out=out, block_m=bm, block_n=bn,
                            num_stages=st, num_warps=nw)
        eager = call().clone()
        st_ = torch.cuda.Stream()
        st_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st_):
            call()
        torch.cuda.current_stream().wait_stream(st_)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            call()
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        same = torch.equal(out, eager)
        ok &= same
        print(f"{name}: graph replay == eager: {same}", flush=True)
        del g
        eager8 = i8w_path(x, W, ids, t, True).clone()
        holder = {}
        st_ = torch.cuda.Stream()
        st_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st_):
            i8w_path(x, W, ids, t, True)
        torch.cuda.current_stream().wait_stream(st_)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            holder["out"] = i8w_path(x, W, ids, t, True)
        g.replay()
        torch.cuda.synchronize()
        same = torch.equal(holder["out"], eager8)
        ok &= same
        print(f"{name}: i8w graph replay == eager: {same}", flush=True)
        del g, holder
        # 5. times
        for T in ((128, 512, 2048) if times else ()):
            ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).to(torch.int32).to(dev)
            x = (torch.randn(T, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
            tw = ms(lambda: workspace_path(x, W, ids, t, True))
            tq = ms(lambda: Q.quantize_q8(x))
            line = f"{name} T {T:5d}: BF16 workspace {tw:6.2f} ms, quantize {tq:5.3f}; i8w"
            for tile in I8W_TILES:
                try:
                    tm = f"{ms(lambda: i8w_path(x, W, ids, t, True, tile)):6.2f}"
                except Exception as e:
                    tm = f"({type(e).__name__})"
                line += f"  {','.join(map(str, tile))}: {tm}"
            line += "; mmq"
            for tile in tiles:
                try:
                    tm = f"{ms(lambda: mmq_path(x, W, ids, t, True, tile)):6.2f}"
                except Exception as e:          # e.g. a tile over this GPU's shared memory (OutOfResources)
                    tm = f"({type(e).__name__})"
                line += f"  {','.join(map(str, tile))}: {tm}"
            print(line, flush=True)
        del W
        torch.cuda.empty_cache()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
