# SPDX-License-Identifier: Apache-2.0
"""GPU accuracy, invariance, and optional timing tests for ROCm draft quantization and Q2_32 LM head.
GPU only (AMD RDNA); a failed check raises.

    TIMES=1 $PY tests/gpu/test_dspark_rocm_quant.py
"""

from __future__ import annotations

import os
import time

import torch

from vllm_gguf_plugin import ops
from vllm_gguf_plugin.inkling import blackwell, glue_rdna
from vllm_gguf_plugin.inkling.dspark_quant import (
    _GGUF_Q4_0,
    _GGUF_Q8_0,
    GGUFDraftLinearAdapter,
    Q2DraftLMHeadAdapter,
    pack_gguf_q4_0_gpu,
    pack_gguf_q8_0_gpu,
    pack_q2_32_chunk_gpu,
)


def _dequant_q2_32_ref(qs: torch.Tensor, dm: torch.Tensor) -> torch.Tensor:
    N, nb2 = qs.shape
    nb = nb2 // 2
    raw = qs.contiguous().view(torch.uint8).reshape(N, nb, 2, 4).to(torch.int32)
    q = torch.stack([
        (raw >> 0) & 3,
        (raw >> 2) & 3,
        (raw >> 4) & 3,
        (raw >> 6) & 3,
    ], dim=-2).reshape(N, nb, 32).float()
    d = dm[..., 0].float().unsqueeze(-1)
    m = dm[..., 1].float().unsqueeze(-1)
    return (m + d * q).reshape(N, nb * 32)


def test_pack_gguf_q4_q8() -> None:
    assert torch.cuda.is_available() and blackwell.is_rocm_rdna(torch.device("cuda"))
    torch.manual_seed(0)
    N, K = 512, 2304
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    x = torch.randn((4, K), device="cuda", dtype=torch.bfloat16)

    for name, pack_fn, qtype, min_cos in (
        ("q4_0", pack_gguf_q4_0_gpu, _GGUF_Q4_0, 0.994),
        ("q8_0", pack_gguf_q8_0_gpu, _GGUF_Q8_0, 0.9999),
    ):
        qw = pack_fn(w)
        w_deq = ops.ggml_dequantize(qw, qtype, N, K, torch.float32)
        cos_w = torch.nn.functional.cosine_similarity(w.float().flatten(), w_deq.flatten(), dim=0).item()
        assert cos_w > min_cos, f"{name} dequant cosine {cos_w} <= {min_cos}"

        adapter = GGUFDraftLinearAdapter(qw, qtype, N, dtype=torch.bfloat16)
        y_all = adapter(x)
        ref = (x.float() @ w_deq.T).to(torch.bfloat16)
        cos_y = torch.nn.functional.cosine_similarity(y_all.float(), ref.float(), dim=-1).min().item()
        assert cos_y > 0.999, f"{name} matvec cosine {cos_y} <= 0.999"
        # Rows-as-alone bit-exactness across NV=1 vs NV=4
        for r in range(4):
            y1 = adapter(x[r : r + 1])
            assert torch.equal(y_all[r : r + 1], y1), f"{name} row {r} mismatch between M=4 and M=1"
    print("PASS test_pack_gguf_q4_q8")


def test_q2_32_gemv_accuracy_and_invariance() -> None:
    assert torch.cuda.is_available() and glue_rdna.enabled(torch.device("cuda"))
    torch.manual_seed(1)
    for dt in (torch.bfloat16, torch.float16):
        N, K = 1024, 2304
        w = torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.04
        qs, dm = pack_q2_32_chunk_gpu(w)
        w_deq = _dequant_q2_32_ref(qs, dm)
        cos_w = torch.nn.functional.cosine_similarity(w.flatten(), w_deq.flatten(), dim=0).item()
        assert cos_w > 0.94, f"q2_32 weight cosine {cos_w} <= 0.94"

        head = Q2DraftLMHeadAdapter(qs, dm, N, dtype=dt)
        x_full = torch.randn((9, K), device="cuda", dtype=dt)
        y_alone = torch.cat([head(x_full[i : i + 1]) for i in range(9)], dim=0)
        for M in (1, 2, 3, 4, 5, 8, 9):
            y = head(x_full[:M])
            assert torch.equal(y, y_alone[:M]), f"q2_32 rows-as-alone mismatch for dtype={dt} M={M}"
            ref = (x_full[:M].float() @ w_deq.T).to(dt)
            cos_y = torch.nn.functional.cosine_similarity(y.float(), ref.float(), dim=-1).min().item()
            assert cos_y > 0.999, f"q2_32 matvec vs dequant cosine {cos_y} <= 0.999 (dtype={dt}, M={M})"
    print("PASS test_q2_32_gemv_accuracy_and_invariance")


def bench_lm_head() -> None:
    N, K = 201024, 2304
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.03
    qw4 = pack_gguf_q4_0_gpu(w)
    qs2 = torch.empty((N, (K // 32) * 2), dtype=torch.int32, device="cuda")
    dm2 = torch.empty((N, K // 32, 2), dtype=torch.float16, device="cuda")
    for r0 in range(0, N, 8192):
        r1 = min(N, r0 + 8192)
        qs2[r0:r1], dm2[r0:r1] = pack_q2_32_chunk_gpu(w[r0:r1])
    del w
    torch.cuda.empty_cache()

    head4 = GGUFDraftLinearAdapter(qw4, _GGUF_Q4_0, N, dtype=torch.bfloat16)
    head2 = Q2DraftLMHeadAdapter(qs2, dm2, N, dtype=torch.bfloat16)

    for M in (1, 2, 4, 8):
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        for label, fn, nbytes in (
            ("Q4_0 ", head4, qw4.numel()),
            ("Q2_32", head2, qs2.numel() * 4 + dm2.numel() * 2),
        ):
            for _ in range(5):
                fn(x)
            torch.cuda.synchronize()
            iters = 40
            t0 = time.perf_counter()
            for _ in range(iters):
                fn(x)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            gbps = nbytes / (ms * 1e6)
            print(f"lm_head [{N}x{K}] M={M} {label}: {ms:.3f} ms ({gbps:.0f} GB/s)")


if __name__ == "__main__":
    if not (torch.cuda.is_available() and torch.version.hip and blackwell.is_rocm_rdna(torch.device("cuda"))):
        print("SKIP: the RDNA DSpark quantization needs an AMD RDNA GPU on ROCm")
        raise SystemExit(0)
    test_pack_gguf_q4_q8()
    test_q2_32_gemv_accuracy_and_invariance()
    if os.environ.get("TIMES", "0") != "0":
        bench_lm_head()
    print("PASS")
