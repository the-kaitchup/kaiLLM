# SPDX-License-Identifier: Apache-2.0
"""GPU bit-exactness and timing check for single-launch RDNA depth mix (inkling_mix_rdna_2304)."""

from __future__ import annotations

import os
import time

import torch

from vllm_gguf_plugin.inkling import decode_fused, decode_fused_rdna, glue_cuda, triton_glue


def _check_bits() -> None:
    assert torch.cuda.is_available() and decode_fused_rdna.mix_enabled(torch.device("cuda"))
    torch.manual_seed(0)
    prev = os.environ.get("KAILLM_INKLING_MIX_RDNA")
    try:
        for T in (1, 2, 3, 4, 71):
            for S in (1, 2, 3, 4, 5, 8):
                states = [torch.randn((T, 2304), device="cuda", dtype=torch.float32) for _ in range(S)]
                blocks, cur = states[:-1], states[-1]
                for nq in (1, 2, 3, 4):
                    q = torch.randn((nq, 2304), device="cuda", dtype=torch.float32)
                    os.environ["KAILLM_INKLING_MIX_RDNA"] = "1"
                    got = decode_fused_rdna.mix_rdna(blocks, cur, q)
                    os.environ["KAILLM_INKLING_MIX_RDNA"] = "0"
                    if T <= 64:
                        ref = decode_fused.mix_2pass(blocks, cur, q)
                        assert torch.equal(got, ref), (
                            f"mix_rdna != mix_2pass bits for T={T} S={S} nq={nq}: "
                            f"max_diff={(got - ref).abs().max().item()}"
                        )
                    else:
                        ref = glue_cuda.mix_fused(blocks, cur, q)
                        diff = (got - ref).abs().max().item()
                        assert diff < 1e-5, f"mix_rdna vs mix_fused T={T} S={S} nq={nq}: max_diff={diff}"
                    # Rows-as-alone bit-exactness across T > 1
                    if T in (2, 4):
                        os.environ["KAILLM_INKLING_MIX_RDNA"] = "1"
                        for r in range(T):
                            g1 = decode_fused_rdna.mix_rdna([b[r : r + 1] for b in blocks], cur[r : r + 1], q)
                            assert torch.equal(got[r : r + 1], g1), f"rows-as-alone mismatch T={T} S={S} nq={nq} r={r}"
    finally:
        if prev is None:
            os.environ.pop("KAILLM_INKLING_MIX_RDNA", None)
        else:
            os.environ["KAILLM_INKLING_MIX_RDNA"] = prev


def _bench() -> None:
    prev = os.environ.get("KAILLM_INKLING_MIX_RDNA")
    try:
        for T, S, nq in ((1, 2, 1), (2, 2, 1), (1, 6, 1), (2, 6, 1), (2, 6, 3), (4, 6, 1), (71, 6, 1)):
            states = [torch.randn((T, 2304), device="cuda", dtype=torch.float32) for _ in range(S)]
            blocks, cur = states[:-1], states[-1]
            q = torch.randn((nq, 2304), device="cuda", dtype=torch.float32)

            def _time(fn, iters=200):
                for _ in range(20):
                    fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
                return (time.perf_counter() - t0) * 1e6 / iters

            os.environ["KAILLM_INKLING_MIX_RDNA"] = "1"
            us_rdna = _time(lambda: decode_fused_rdna.mix_rdna(blocks, cur, q))
            os.environ["KAILLM_INKLING_MIX_RDNA"] = "0"
            if T <= 64 and S >= 3:
                us_ref = _time(lambda: decode_fused.mix_2pass(blocks, cur, q))
                ref_name = "mix_2pass"
            elif T <= 64:
                us_ref = _time(lambda: triton_glue.mix_fused(blocks, cur, q))
                ref_name = "triton_mix"
            else:
                us_ref = _time(lambda: glue_cuda.mix_fused(blocks, cur, q))
                ref_name = "mix_fused"
            print(f"T={T:2d} S={S} nq={nq}: {ref_name:10s} {us_ref:6.2f} us -> mix_rdna {us_rdna:6.2f} us ({us_ref / us_rdna:.2f}x)")
    finally:
        if prev is None:
            os.environ.pop("KAILLM_INKLING_MIX_RDNA", None)
        else:
            os.environ["KAILLM_INKLING_MIX_RDNA"] = prev


if __name__ == "__main__":
    if not (torch.cuda.is_available() and torch.version.hip and decode_fused_rdna.mix_enabled(torch.device("cuda"))):
        print("SKIP: the RDNA kernels need an AMD GPU on ROCm (or KAILLM_INKLING_MIX_RDNA=0)")
        raise SystemExit(0)
    _check_bits()
    if os.environ.get("TIMES", "0") != "0":
        _bench()
    print("PASS")
