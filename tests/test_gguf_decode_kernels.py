# SPDX-License-Identifier: Apache-2.0
"""Unit tests for model-agnostic GGUF decode kernel optimizations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = ROOT / "runtime-source"
for _p in (str(RUNTIME_SRC), str(RUNTIME_SRC / "gguf-reader")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TestGGUFDecodeKernels(unittest.TestCase):
    def test_fused_silu_and_gelu_tanh_identities(self):
        from vllm_gguf_plugin.inkling.moe_triton import (
            fused_gelu_tanh_mul_f32_to_dtype,
            fused_silu_mul_f32_to_dtype,
        )

        torch.manual_seed(0)
        h = torch.randn(17, 2 * 704, dtype=torch.float32) * 3.0
        # Include extreme values to verify zero NaN/Inf in sigmoid-form gelu_tanh.
        h[0, 0] = 100.0
        h[0, 1] = -100.0

        y_silu = fused_silu_mul_f32_to_dtype(h, torch.bfloat16)
        ref_silu = (F.silu(h[:, :704]) * h[:, 704:]).to(torch.bfloat16)
        self.assertEqual(y_silu.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(y_silu, ref_silu))

        y_gelu = fused_gelu_tanh_mul_f32_to_dtype(h, torch.bfloat16)
        ref_gelu = (F.gelu(h[:, :704], approximate="tanh") * h[:, 704:]).to(torch.bfloat16)
        self.assertTrue(torch.allclose(y_gelu.float(), ref_gelu.float(), atol=1e-2, rtol=1e-2))

        # Verify exact algebraic identity used inside the Triton kernel:
        # 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))) == g * sigmoid(2*sqrt(2/pi) * (g + 0.044715 * g^3))
        g = h[:, :704]
        z2 = 1.5957691216057308 * (g + 0.044715 * g * g * g)
        triton_math = g * torch.sigmoid(z2)
        torch_math = F.gelu(g, approximate="tanh")
        self.assertTrue(torch.isfinite(triton_math).all())
        self.assertLess((triton_math - torch_math).abs().max().item(), 2e-5)

    def test_fused_moe_weighted_sum_normal_and_negative_ids(self):
        from vllm_gguf_plugin.inkling.moe_triton import fused_moe_weighted_sum_f32

        torch.manual_seed(1)
        T, K, H = 5, 8, 704
        y = torch.randn(T * K, H, dtype=torch.float32)
        w = torch.softmax(torch.randn(T, K, dtype=torch.float32), dim=-1)
        ids = torch.randint(0, 128, (T, K), dtype=torch.int32)
        out = torch.empty((T, H), dtype=torch.bfloat16)

        fused_moe_weighted_sum_f32(y, w, ids, out, check_negative_ids=False)
        ref = (y.view(T, K, H) * w.view(T, K, 1)).sum(dim=1).to(torch.bfloat16)
        self.assertTrue(torch.equal(out, ref))

        # Poison pruned slot with NaN and verify check_negative_ids=True masks it cleanly.
        y_nan = y.clone()
        ids_pruned = ids.clone()
        ids_pruned[2, 3] = -1
        y_nan[2 * K + 3, :] = float("nan")
        out2 = torch.empty((T, H), dtype=torch.bfloat16)
        fused_moe_weighted_sum_f32(y_nan, w, ids_pruned, out2, check_negative_ids=True)
        self.assertTrue(torch.isfinite(out2).all())

    def test_blackwell_is_ada_and_dense_mma_bm16_contract(self):
        from vllm_gguf_plugin.inkling import blackwell

        with mock.patch.object(blackwell, "_device_index", return_value=0), \
             mock.patch.object(blackwell, "_capability", return_value=(8, 9)):
            self.assertTrue(blackwell.is_ada(torch.device("cpu")))
            self.assertFalse(blackwell.is_ampere(torch.device("cpu")))

        cu = (RUNTIME_SRC / "vllm_gguf_plugin/native/kernels/gguf_mma_moe.cu").read_text(encoding="utf-8")
        self.assertIn("gguf_dense_mma_kernel<Runner, 1>", cu)
        self.assertIn("if (M <= 16)", cu)

    def test_cpu_offloaded_moe_sentinel_ids_guard(self):
        src = (RUNTIME_SRC / "vllm_gguf_plugin/quantization/fused_moe.py").read_text(encoding="utf-8")
        self.assertIn("valid_mask = (topk_ids >= 0) & (topk_ids < num_experts)", src)
        self.assertIn("safe_ids = topk_ids.clamp(0, max(num_experts - 1, 0))", src)
        rp_src = (RUNTIME_SRC / "vllm_gguf_plugin/qwen4/runtime_patches.py").read_text(encoding="utf-8")
        self.assertIn('"cpu-offloaded moe" in reason.lower()', rp_src)


if __name__ == "__main__":
    unittest.main()
