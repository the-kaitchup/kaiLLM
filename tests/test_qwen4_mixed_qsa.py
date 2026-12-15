# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for mixed BF16/quantized QSA qkv_proj weight loading (GSQ-RCO IQ3_XXS fix)."""

from __future__ import annotations

import logging
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _install_vllm_stubs_if_missing() -> None:
    if "vllm" in sys.modules:
        return
    try:
        import vllm  # noqa: F401
        return
    except ImportError:
        pass
    vllm_mod = types.ModuleType("vllm")
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: logging.getLogger(name)
    me_mod = types.ModuleType("vllm.model_executor")
    ml_mod = types.ModuleType("vllm.model_executor.model_loader")
    reload_mod = types.ModuleType("vllm.model_executor.model_loader.reload")
    reload_mod.record_metadata_for_reloading = lambda mod: None
    ml_mod.reload = reload_mod
    me_mod.model_loader = ml_mod
    vllm_mod.logger = logger_mod
    vllm_mod.model_executor = me_mod
    sys.modules["vllm"] = vllm_mod
    sys.modules["vllm.logger"] = logger_mod
    sys.modules["vllm.model_executor"] = me_mod
    sys.modules["vllm.model_executor.model_loader"] = ml_mod
    sys.modules["vllm.model_executor.model_loader.reload"] = reload_mod


_install_vllm_stubs_if_missing()

import gguf  # noqa: E402
from vllm_gguf_plugin.weights_adapter import qwen4 as qwen4_adapter_mod  # noqa: E402
from vllm_gguf_plugin.weights_adapter.qwen4 import (  # noqa: E402
    Qwen4GGUFAdapter,
    _QSA_PACKED_WEIGHT_NAMES,
)


class _DummyQKVQuantLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qweight = nn.Parameter(torch.zeros((4, 8), dtype=torch.uint8), requires_grad=False)


class _DummyQKVUnquantLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((4, 8), dtype=torch.bfloat16), requires_grad=False)


class TestQwen4MixedQSALoading(unittest.TestCase):
    """Verify GSQ-RCO IQ3_XXS / IQ2_S mixed BF16 + quantized QSA qkv_proj shards."""

    def _make_adapter(self, quantized_qkv_layers: set[str], *, is_mtp: bool = False):
        adapter = Qwen4GGUFAdapter.__new__(Qwen4GGUFAdapter)
        adapter._quantized_qkv_layers = set(quantized_qkv_layers)
        adapter._parameter_dtypes = {}
        adapter._row_permutations = {}
        adapter._column_permutations = {}
        adapter._deferred_input_gathers = {}
        adapter._hc_linear_cols = {}
        adapter._layer_expert_bytes = {}
        adapter._cpu_expert_offload_active = False
        adapter.is_mtp = is_mtp
        adapter.mmproj = None
        adapter.config = SimpleNamespace(
            get_text_config=lambda: SimpleNamespace(hc_lowrank=32, hc_count=4)
        )
        adapter.load_spec = SimpleNamespace(
            weights_source=[],
            gguf_to_hf_name_map={},
            gguf_row_splits=None,
            gguf_row_concats=None,
            gguf_col_splits=None,
        )
        return adapter

    def _run_prepare(self, adapter: Qwen4GGUFAdapter, raw_weights):
        with mock.patch.object(
            qwen4_adapter_mod,
            "gguf_quant_weights_iterator_multi",
            return_value=iter(raw_weights),
        ):
            return dict(adapter.prepare_weights(None))

    def test_packed_weight_names_complete(self):
        self.assertEqual(
            _QSA_PACKED_WEIGHT_NAMES,
            frozenset((
                "q_proj.weight",
                "k_proj.weight",
                "v_proj.weight",
                "indexer.index_qk_proj.weight",
            )),
        )

    def test_mixed_bf16_kv_indexer_with_quantized_q_proj(self):
        """GSQ-RCO IQ3_XXS layout: quantized q_proj + BF16 k_proj, v_proj, indexer.index_qk_proj."""
        adapter = self._make_adapter({"model.layers.3.self_attn"})
        q_bytes = torch.zeros((4, 8), dtype=torch.uint8)
        k_bf16 = torch.randn((4, 8), dtype=torch.bfloat16)
        v_bf16 = torch.randn((4, 8), dtype=torch.bfloat16)
        idx_bf16 = torch.randn((4, 8), dtype=torch.bfloat16)
        o_bf16 = torch.randn((4, 8), dtype=torch.bfloat16)

        raw = [
            ("model.layers.3.self_attn.q_proj.qweight_type", torch.tensor(int(gguf.GGMLQuantizationType.IQ4_XS))),
            ("model.layers.3.self_attn.q_proj.qweight", q_bytes),
            ("model.layers.3.self_attn.k_proj.weight", k_bf16),
            ("model.layers.3.self_attn.v_proj.weight", v_bf16),
            ("model.layers.3.self_attn.indexer.index_qk_proj.weight", idx_bf16),
            ("model.layers.3.self_attn.o_proj.weight", o_bf16),
        ]
        out = self._run_prepare(adapter, raw)

        # Quantized q_proj passes through untouched.
        self.assertIn("model.layers.3.self_attn.q_proj.qweight", out)
        self.assertIn("model.layers.3.self_attn.q_proj.qweight_type", out)

        # Scalar BF16 k_proj, v_proj, and indexer.index_qk_proj are promoted to qweight + qweight_type.
        bf16_id = int(gguf.GGMLQuantizationType.BF16)
        for shard, expected in (
            ("k_proj", k_bf16),
            ("v_proj", v_bf16),
            ("indexer.index_qk_proj", idx_bf16),
        ):
            base = f"model.layers.3.self_attn.{shard}"
            self.assertNotIn(f"{base}.weight", out)
            self.assertIn(f"{base}.qweight_type", out)
            self.assertEqual(out[f"{base}.qweight_type"].dtype, torch.uint8)
            self.assertEqual(int(out[f"{base}.qweight_type"].item()), bf16_id)
            self.assertTrue(torch.equal(out[f"{base}.qweight"], expected))

        # o_proj is NOT part of qkv_proj and must remain a regular weight.
        self.assertIn("model.layers.3.self_attn.o_proj.weight", out)
        self.assertNotIn("model.layers.3.self_attn.o_proj.qweight", out)

    def test_multimodal_language_model_prefix_and_mtp_prefix(self):
        """Both language_model.model.layers.* (VLM wrapper) and mtp.layers.* must promote cleanly."""
        adapter = self._make_adapter({
            "language_model.model.layers.7.self_attn",
            "mtp.layers.40.self_attn",
        })
        raw = [
            ("language_model.model.layers.7.self_attn.q_proj.weight", torch.randn((2, 4), dtype=torch.float16)),
            ("language_model.model.layers.7.self_attn.k_proj.weight", torch.randn((2, 4), dtype=torch.bfloat16)),
            ("language_model.model.layers.7.self_attn.v_proj.weight", torch.randn((2, 4), dtype=torch.float32)),
            ("mtp.layers.40.self_attn.k_proj.weight", torch.randn((2, 4), dtype=torch.bfloat16)),
            ("mtp.layers.40.self_attn.indexer.index_qk_proj.weight", torch.randn((2, 4), dtype=torch.bfloat16)),
        ]
        out = self._run_prepare(adapter, raw)

        self.assertEqual(
            int(out["language_model.model.layers.7.self_attn.q_proj.qweight_type"].item()),
            int(gguf.GGMLQuantizationType.F16),
        )
        self.assertEqual(
            int(out["language_model.model.layers.7.self_attn.k_proj.qweight_type"].item()),
            int(gguf.GGMLQuantizationType.BF16),
        )
        self.assertEqual(
            int(out["language_model.model.layers.7.self_attn.v_proj.qweight_type"].item()),
            int(gguf.GGMLQuantizationType.F32),
        )
        self.assertEqual(
            int(out["mtp.layers.40.self_attn.k_proj.qweight_type"].item()),
            int(gguf.GGMLQuantizationType.BF16),
        )
        self.assertEqual(
            int(out["mtp.layers.40.self_attn.indexer.index_qk_proj.qweight_type"].item()),
            int(gguf.GGMLQuantizationType.BF16),
        )

    def test_unquantized_qsa_layer_stays_scalar(self):
        """Layers whose qkv_proj is unquantized must NOT emit qweight/qweight_type."""
        adapter = self._make_adapter({"model.layers.3.self_attn"})
        k_bf16 = torch.randn((4, 8), dtype=torch.bfloat16)
        v_bf16 = torch.randn((4, 8), dtype=torch.bfloat16)
        raw = [
            ("model.layers.7.self_attn.k_proj.weight", k_bf16),
            ("model.layers.7.self_attn.v_proj.weight", v_bf16),
            ("model.layers.7.self_attn.indexer.index_qk_proj.weight", k_bf16),
        ]
        out = self._run_prepare(adapter, raw)
        self.assertIn("model.layers.7.self_attn.k_proj.weight", out)
        self.assertIn("model.layers.7.self_attn.v_proj.weight", out)
        self.assertIn("model.layers.7.self_attn.indexer.index_qk_proj.weight", out)
        self.assertNotIn("model.layers.7.self_attn.k_proj.qweight", out)

    def test_prepare_model_discovers_quantized_qkv_layers(self):
        """prepare_model registers quantized qkv_proj layers for both text and VLM wrappers."""
        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        layer0.self_attn.qkv_proj = _DummyQKVQuantLinear()
        layer1 = nn.Module()
        layer1.self_attn = nn.Module()
        layer1.self_attn.qkv_proj = _DummyQKVUnquantLinear()

        inner = nn.Module()
        inner.layers = nn.ModuleList([layer0, layer1])
        lm = nn.Module()
        lm.model = inner
        vlm = nn.Module()
        vlm.language_model = lm

        adapter = self._make_adapter(set())
        adapter.prepare_model(vlm)
        self.assertEqual(
            adapter._quantized_qkv_layers,
            {"language_model.model.layers.0.self_attn"},
        )


if __name__ == "__main__":
    unittest.main()
