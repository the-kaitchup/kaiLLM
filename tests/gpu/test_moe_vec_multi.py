# SPDX-License-Identifier: Apache-2.0
"""The multi-row MoE-vec kernel
(csrc/gguf/moe_vec.cuh moe_vec_q_multi, KAILLM_MOE_VEC_MULTI=2|4, 4 by default on sm_86) vs the one-row kernel (moe_vec_q) on random
IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS experts at Inkling's gate_up shape (128 experts, 2304 x 2304, top-8),
T = 1 / 2 / 4 / 8 / 16 (shared input) and one row per slot (T = 1 / 8): outputs must be bit-identical (each row sums the
same sub-blocks in the same order); plus a CUDA-graph replay == eager, padding tokens (expert id -1, as vLLM masks
them) leaving their rows at zero and the other rows unchanged, and per-call times in CUDA graphs.
The setting is read once per process, so the script runs itself once per KAILLM_MOE_VEC_MULTI value and compares.
GPU only, ~0.2 GB per type, ~1-2 min.

    KAILLM_HY4_C_GGUF=<build with the kernel> timeout 900 $PY tests/gpu/test_moe_vec_multi.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import torch

TYPES = {19: ("IQ1_S", 50), 29: ("IQ1_M", 56), 16: ("IQ2_XXS", 66), 17: ("IQ2_XS", 74), 22: ("IQ2_S", 82), 18: ("IQ3_XXS", 98)}
E, ROWS, COLS, K = 128, 2304, 2304, 8


def random_blocks(t: int, gen: torch.Generator) -> torch.Tensor:
    """Random block bytes with a sane scale: f16 d = 0.01 at bytes 0-1 (IQ1_S / IQ2_* / IQ3_XXS), or IQ1_M's scale nibbles."""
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


def graph_us(fn, reps: int = 20) -> float:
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
    torch.cuda.synchronize()
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return a.elapsed_time(e) * 1e3 / (5 * reps)


def dump(out_path: str):
    so = os.environ["KAILLM_HY4_C_GGUF"]
    torch.ops.load_library(so)
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(11)
    res, times = {}, {}
    for t, (name, _) in TYPES.items():
        W = random_blocks(t, gen).to(dev)
        for T in (1, 2, 4, 8, 16):
            x = (torch.randn(T, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
            ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).to(torch.int32).to(dev)
            fn = lambda: torch.ops._C_gguf.ggml_moe_a8_vec(x, W, ids, K, t, ROWS, T)  # noqa: E731
            res[f"{name}|shared|T{T}"] = fn().float().cpu()
            times[f"{name}|T{T}"] = graph_us(fn)
            if T in (1, 8):
                xs = (torch.randn(T * K, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
                flat = ids.reshape(-1, 1).contiguous()
                res[f"{name}|slots|T{T}"] = torch.ops._C_gguf.ggml_moe_a8_vec(xs, W, flat, 1, t, ROWS,
                                                                               T * K).float().cpu()
        # CUDA-graph replay == eager (T = 8)
        x = (torch.randn(8, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
        ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(8)]).to(torch.int32).to(dev)
        eager = torch.ops._C_gguf.ggml_moe_a8_vec(x, W, ids, K, t, ROWS, 8).clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            torch.ops._C_gguf.ggml_moe_a8_vec(x, W, ids, K, t, ROWS, 8)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static = torch.ops._C_gguf.ggml_moe_a8_vec(x, W, ids, K, t, ROWS, 8)
        g.replay()
        torch.cuda.synchronize()
        res[f"{name}|graph_eq"] = torch.tensor([float(torch.equal(static, eager))])
        # padding tokens: vLLM masks their expert ids with -1; their rows stay zero, every other row is unchanged
        x = (torch.randn(4, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
        xs = (torch.randn(4 * K, COLS, generator=gen) * 0.6).to(torch.bfloat16).to(dev)
        ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(4)]).to(torch.int32).to(dev)
        pad = ids.clone()
        pad[2:] = -1
        pad[0, 3] = -1
        keep = (pad.reshape(-1) >= 0).cpu()
        ok_pad = True
        for args_full, args_pad in (((x, W, ids, K, t, ROWS, 4), (x, W, pad, K, t, ROWS, 4)),
                                    ((xs, W, ids.reshape(-1, 1).contiguous(), 1, t, ROWS, 4 * K),
                                     (xs, W, pad.reshape(-1, 1).contiguous(), 1, t, ROWS, 4 * K))):
            full = torch.ops._C_gguf.ggml_moe_a8_vec(*args_full).float().cpu()
            masked = torch.ops._C_gguf.ggml_moe_a8_vec(*args_pad).float().cpu()
            ok_pad &= torch.equal(masked[keep], full[keep]) and bool((masked[~keep] == 0).all())
        res[f"{name}|padding_ok"] = torch.tensor([float(ok_pad)])
        del W
    torch.save({"res": res, "times": times}, out_path)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--dump":
        dump(sys.argv[2])
        return 0
    tmp = tempfile.mkdtemp(prefix="moe-vec-multi-")
    runs = {}
    for v in ("1", "2", "4"):
        path = os.path.join(tmp, f"rows{v}.pt")
        env = dict(os.environ, KAILLM_MOE_VEC_MULTI=v)
        subprocess.run([sys.executable, __file__, "--dump", path], env=env, check=True, timeout=600)
        runs[v] = torch.load(path)
    ok = True
    base = runs["1"]
    for v in ("2", "4"):
        r = runs[v]
        same = [k for k in base["res"] if not k.endswith("graph_eq") and torch.equal(base["res"][k], r["res"][k])]
        n = sum(1 for k in base["res"] if not k.endswith("graph_eq"))
        graph_ok = all(float(r["res"][k][0]) == 1.0 for k in r["res"] if k.endswith("graph_eq"))
        ok &= len(same) == n and graph_ok
        print(f"KAILLM_MOE_VEC_MULTI={v}: {len(same)} / {n} outputs bit-identical to the one-row kernel; "
              f"graph == eager {graph_ok}", flush=True)
        for k in base["times"]:
            print(f"   {k:16s} {base['times'][k]:8.1f} us -> {r['times'][k]:8.1f} us "
                  f"({base['times'][k] / r['times'][k]:.2f}x)", flush=True)
    pad_ok = all(float(run["res"][k][0]) == 1.0 for run in runs.values() for k in run["res"] if k.endswith("padding_ok"))
    ok &= pad_ok
    print(f"padding tokens (expert id -1) left at zero, other rows unchanged: {pad_ok}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
