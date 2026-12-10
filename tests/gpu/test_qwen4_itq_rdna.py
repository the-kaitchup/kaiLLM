# SPDX-License-Identifier: Apache-2.0
"""Qwen4 ITQ MoE dispatch on AMD RDNA 3 GPUs (qwen4/moe.py -> inkling/itq_moe_rdna.py) at Qwen4-35B-A3B shapes
(E=256, k=8, D=2048, I=512, gate_up [1024, 2048], down [2048, 512]):
  1. Decode (T = 1, 2, 4, 9): exact bit parity against KAILLM_ITQ_RDNA=0 when split-K matches
     (4,2 at T=1; 2,2 at T=2,4; 1,1 at T=9), and within 1e-3 with default RDNA split-K (another summation order:
     the gate_up outputs move in their last bits and the down stage's int8 quantization of its input can then round
     a value to its neighbour);
  2. Prefill (T = 71, 128, 471): fused WMMA (small-R no-LDS <= 1024 and <4, 8> above) within 1e-5 of
     KAILLM_ITQ_RDNA=0;
  3. With TIMES=1, reports per-call time of KAILLM_ITQ_RDNA=0 vs 1 (and default SK vs SK=4,2 at T=1).
AMD GPU only (ROCm).

    $PY tests/gpu/test_qwen4_itq_rdna.py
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


def make_qwen4_stage(E, m, n, fm, gen):
    desc, comps = make_tensor(E, m, n, fm, gen, pis_per_expert=False)
    desc["rotation_in"] = "block256"
    desc["rotation_out"] = "block256"
    # Qwen4's fused expert pair carries neither a pass output scale nor a post input scale
    for key in ("pass_output_scale", "post_input_scale"):
        comps.pop(key, None)
        desc["components"].pop(key, None)
    return desc, comps


def main():
    if not torch.version.hip:
        print("SKIP: the RDNA kernels need an AMD GPU on ROCm")
        return 0
    from vllm_gguf_plugin.inkling import itq_moe_rdna as rdna
    from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage
    from vllm_gguf_plugin.qwen4.moe import can_fuse_qwen4_itq_pair, run_fused_qwen4_itq_pair

    dev = torch.device("cuda")
    if not rdna.enabled(dev):
        print("SKIP: not an RDNA GPU, or KAILLM_ITQ_RDNA=0")
        return 0

    gen = np.random.default_rng(29)
    torch.manual_seed(29)
    all_fm = [(4, b) for b in range(4, 13)] + [(2, b) for b in range(3, 9)]
    E, k, D, I = 256, 8, 2048, 512
    fm = [all_fm[i % len(all_fm)] for i in range(E)]

    desc_gu, comps_gu = make_qwen4_stage(E, 2 * I, D, fm, gen)
    desc_dn, comps_dn = make_qwen4_stage(E, D, I, fm, gen)
    gu = ITQExpertStage(desc_gu, {kk: v.clone() for kk, v in comps_gu.items()}, "cuda")
    dn = ITQExpertStage(desc_dn, {kk: v.clone() for kk, v in comps_dn.items()}, "cuda")
    assert can_fuse_qwen4_itq_pair(gu, dn, k, torch.bfloat16), "Expected fused Qwen4 ITQ pair"

    ok = True
    times = os.getenv("TIMES", "0") == "1"

    # 1. Decode (R <= 512): exact bits with matched split-K, and default RDNA split-K within floor
    for T, sk in ((1, "4,2"), (2, "2,2"), (4, "2,2"), (9, "1,1")):
        x = (torch.randn(T, D, device="cuda") * 0.6).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)]).to(torch.int32).cuda()
        w = torch.softmax(torch.randn(T, k, device="cuda"), dim=-1)

        os.environ["KAILLM_ITQ_RDNA"] = "0"
        os.environ.pop("KAILLM_ITQ_RDNA_SK", None)
        ref = run_fused_qwen4_itq_pair(gu, dn, x, ids, w).clone()
        t_ref = ms(lambda: run_fused_qwen4_itq_pair(gu, dn, x, ids, w)) if times else 0.0

        os.environ["KAILLM_ITQ_RDNA"] = "1"
        os.environ["KAILLM_ITQ_RDNA_SK"] = sk
        matched = run_fused_qwen4_itq_pair(gu, dn, x, ids, w).clone()
        t_sk = ms(lambda: run_fused_qwen4_itq_pair(gu, dn, x, ids, w)) if times else 0.0

        os.environ.pop("KAILLM_ITQ_RDNA_SK", None)
        got = run_fused_qwen4_itq_pair(gu, dn, x, ids, w).clone()
        t_def = ms(lambda: run_fused_qwen4_itq_pair(gu, dn, x, ids, w)) if times else 0.0

        bits = torch.equal(matched.view(torch.int32), ref.view(torch.int32))
        rel = float((got.double() - ref.double()).abs().max() / ref.double().abs().max())
        good = bits and rel < 1e-3 and bool(torch.isfinite(got).all())
        ok &= good
        print(f"decode  T={T:3d} (R={T * k:3d}): sk={sk} same_bits={bits}, default rel={rel:.2e}"
              + (f", {t_ref:.3f} -> def {t_def:.3f} / sk({sk}) {t_sk:.3f} ms" if times else "")
              + ("" if good else "  FAIL"), flush=True)

    # 2. Prefill (R > 512): BF16 fused WMMA (small-R <= 1024 and large-R > 1024)
    os.environ["KAILLM_ITQ_PREFILL_MODE"] = "bf16"
    for T in (71, 128, 471):
        x = (torch.randn(T, D, device="cuda") * 0.6).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)]).to(torch.int32).cuda()
        w = torch.softmax(torch.randn(T, k, device="cuda"), dim=-1)

        os.environ["KAILLM_ITQ_RDNA"] = "0"
        ref = run_fused_qwen4_itq_pair(gu, dn, x, ids, w).clone()
        t_ref = ms(lambda: run_fused_qwen4_itq_pair(gu, dn, x, ids, w)) if times else 0.0

        os.environ["KAILLM_ITQ_RDNA"] = "1"
        got = run_fused_qwen4_itq_pair(gu, dn, x, ids.clone(), w).clone()
        t_new = ms(lambda: run_fused_qwen4_itq_pair(gu, dn, x, ids.clone(), w)) if times else 0.0

        rel = float((got.double() - ref.double()).abs().max() / ref.double().abs().max())
        good = rel < 1e-5 and bool(torch.isfinite(got).all())
        ok &= good
        print(f"prefill T={T:3d} (R={T * k:4d}): rel={rel:.2e}"
              + (f", {t_ref:.3f} -> {t_new:.3f} ms ({t_ref / t_new:.2f}x)" if times else "")
              + ("" if good else "  FAIL"), flush=True)

    os.environ.pop("KAILLM_ITQ_PREFILL_MODE", None)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
