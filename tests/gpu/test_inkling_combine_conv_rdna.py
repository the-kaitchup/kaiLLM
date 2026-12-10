# SPDX-License-Identifier: Apache-2.0
"""The routed experts' combine and the MoE output's static conv + residual in one launch on AMD RDNA 3 GPUs
(glue_rdna.post_combine_conv, native/kernels/inkling_glue_rdna.cu itq_post_combine_conv_rdna_kernel) against the two
launches it replaces (itq_kernels' itq_moe_post_combine, then decode_fused.conv_add_2304): the same output and the same
conv state bits, for T = 1 .. 8 tokens, BF16 and float32 conv states, int32 and int64 slot indices, with and without a
post output scale and a residual.
AMD GPU only (ROCm).

    $PY tests/gpu/test_inkling_combine_conv_rdna.py
"""

from __future__ import annotations

import sys

import torch

D, E, K = 2304, 16, 8


def same(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def main():
    if not torch.version.hip:
        print("SKIP: AMD GPU on ROCm only")
        return 0
    from vllm_gguf_plugin.inkling import decode_fused, glue_rdna, itq_moe

    dev = torch.device("cuda")
    if not glue_rdna.combine_conv_enabled(dev):
        print("SKIP: not an RDNA GPU, or KAILLM_INKLING_COMBINE_CONV_RDNA=0")
        return 0
    lib = itq_moe._lib(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    gen = torch.Generator().manual_seed(9)
    ok = True
    offset = 2 * 1024 + 0
    for T in (1, 2, 3, 4, 8):
        for st_dtype in (torch.bfloat16, torch.float32):
            for sidx_dtype in (torch.int32, torch.int64):
                for with_pos, with_res in ((True, True), (False, True), (True, False)):
                    y_dn = (torch.randn(T * K, D, generator=gen) * 0.3).to(dev)
                    sv = torch.randint(-1, 2, (D,), generator=gen).clamp(-1, 1).to(torch.int8)
                    sv[sv == 0] = 1
                    sv = sv.to(dev)
                    pos = (torch.rand(E, D, generator=gen) + 0.5).to(dev) if with_pos else None
                    ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).to(torch.int32).to(dev)
                    w = torch.softmax(torch.randn(T, K, generator=gen), -1).to(dev).contiguous()
                    wconv = torch.randn(D, 4, generator=gen).to(dev).contiguous()
                    st0 = (torch.randn(12, offset + D, 3, generator=gen) * 0.5).to(st_dtype).to(dev)
                    sidx = torch.randperm(12, generator=gen)[:T].to(sidx_dtype).to(dev)
                    res = torch.randn(T, D, generator=gen).to(dev) if with_res else None
                    # reference: the two launches
                    st_ref = st0.clone()
                    comb = torch.empty(T, D, dtype=torch.float32, device=dev)
                    lib.itq_moe_post_combine(y_dn.data_ptr(), sv.data_ptr(), None if pos is None else pos.data_ptr(),
                                             ids.data_ptr(), w.data_ptr(), comb.data_ptr(), T, stream)
                    ref = decode_fused.conv_add_2304(comb, wconv, st_ref, sidx, offset, res)
                    # one launch
                    st_got = st0.clone()
                    spec = {"w": wconv, "st": st_got, "sidx": sidx, "offset": offset, "res": res}
                    got = glue_rdna.post_combine_conv(y_dn, sv, None if pos is None else pos.data_ptr(),
                                                      ids.reshape(-1).contiguous(), w.reshape(-1).contiguous(), spec, T)
                    good = same(got, ref) and same(st_got, st_ref) and bool(torch.isfinite(got).all())
                    ok &= good
                    if not good:
                        print(f"FAIL T={T} state {st_dtype} sidx {sidx_dtype} pos={with_pos} res={with_res}: "
                              f"out {same(got, ref)} state {same(st_got, st_ref)}", flush=True)
        print(f"combine + conv T={T}: the same output and state bits as the two launches: {ok}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
