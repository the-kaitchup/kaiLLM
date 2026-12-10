# SPDX-License-Identifier: Apache-2.0
"""Small-R no-LDS ITQ MoE WMMA specialization for AMD RDNA 3 GPUs (inkling/itq_moe_rdna.py,
native/kernels/inkling_itq_moe_rdna.cu: itq_moe_wmma_nol_kernel<1, 4>) on synthetic expert tensors:
  1. Bit-identical outputs to itq_moe_wmma_kernel<4, 8> across R = 8..1024 (including T = 71 -> R = 568),
     for both gate_up (shared input per token) and down (input per routed row), covering all 15 trellis
     formats (V4 4-12 bits/step and V2 3-8 bits/step), including negative expert IDs (-1);
  2. With TIMES=1, reports per-call time of <4, 8> vs <1, 4> no-LDS at E=128, top-8 for T = 71, 128, 471.
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_itq_wmma_small_rdna.py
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


def main():
    if not torch.version.hip:
        print("SKIP: the RDNA kernels need an AMD GPU on ROCm")
        return 0
    from vllm_gguf_plugin.inkling import itq_moe_rdna as rdna
    from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage

    dev = torch.device("cuda")
    if not rdna.enabled(dev):
        print("SKIP: not an RDNA GPU, or KAILLM_ITQ_RDNA=0")
        return 0

    gen = np.random.default_rng(19)
    torch.manual_seed(19)
    ok = True
    all_fm = [(4, b) for b in range(4, 13)] + [(2, b) for b in range(3, 9)]
    E = 128
    fm = [all_fm[i % len(all_fm)] for i in range(E)]
    k = 8
    shapes = (("gate_up", (1536, 2304), False), ("down", (2304, 768), True))

    for name, (m, n), pe in shapes:
        desc, comps = make_tensor(E, m, n, fm, gen, pis_per_expert=pe)
        stage = ITQExpertStage(desc, {kk: v.clone() for kk, v in comps.items()}, "cuda")
        shared = not pe
        for T, holes in ((1, False), (4, False), (9, True), (32, False), (71, False), (71, True), (128, False)):
            ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)]).cuda()
            if holes:
                ids[torch.rand(T, k, device="cuda") < 0.15] = -1
            xr = (torch.randn(T if shared else T * k, n, device="cuda") * 0.7).to(torch.bfloat16)

            os.environ["KAILLM_ITQ_WMMA_SMALL_MAX_R"] = "0"
            base = rdna.prefill_wmma(stage, xr, ids.clone(), shared)
            os.environ["KAILLM_ITQ_WMMA_SMALL_MAX_R"] = "1024"
            got = rdna.prefill_wmma(stage, xr, ids.clone(), shared)
            assert base is not None and got is not None

            valid = (ids.reshape(-1) >= 0)
            same = torch.equal(got[valid].view(torch.int32), base[valid].view(torch.int32))
            finite = bool(torch.isfinite(got[valid]).all())
            good = same and finite
            ok &= good
            print(f"{name:8s} [{m}x{n}] T={T:3d} R={T * k:4d} holes={str(holes):5s}: "
                  f"same_bits={same}, finite={finite}" + ("" if good else "  FAIL"), flush=True)

        if os.getenv("TIMES", "0") == "1":
            for T in (71, 128, 471):
                ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)]).cuda()
                xr = (torch.randn(T if shared else T * k, n, device="cuda") * 0.7).to(torch.bfloat16)
                os.environ["KAILLM_ITQ_WMMA_SMALL_MAX_R"] = "0"
                t_base = ms(lambda: rdna.prefill_wmma(stage, xr, ids.clone(), shared))
                os.environ["KAILLM_ITQ_WMMA_SMALL_MAX_R"] = str(max(1024, T * k))
                t_small = ms(lambda: rdna.prefill_wmma(stage, xr, ids.clone(), shared))
                print(f"TIME {name:8s} T={T:3d} R={T * k:4d}: <4,8> {t_base:.3f} -> <1,4> nol {t_small:.3f} ms "
                      f"({t_base / t_small:.2f}x)", flush=True)
        del stage

    os.environ.pop("KAILLM_ITQ_WMMA_SMALL_MAX_R", None)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
