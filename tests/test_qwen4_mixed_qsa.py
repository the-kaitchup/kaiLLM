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


class TestQwen4MixedQuantIndexerFusionGuard(unittest.TestCase):
    """Verify QSA keeps indexer.index_qk_proj unfused when quant_method types differ (Dokidoki 20GB Humming)."""

    def _build_patched_qsa_mod(self):
        from vllm_gguf_plugin.qwen4 import runtime_patches as rp

        class _HummingMethod:
            pass

        class _UnquantMethod:
            pass

        class _GGUFMethod:
            pass

        class _FakeLinear(nn.Module):
            def __init__(self, quant_method, output_size: int = 640):
                super().__init__()
                self.quant_method = quant_method
                self.output_size = output_size

        class _FakeFusedQKVIndexer(_FakeLinear):
            def __init__(self, qkv_proj, index_size, quant_config):
                super().__init__(qkv_proj.quant_method, qkv_proj.output_size + index_size)
                self.is_fused_wrapper = True
                self.base_qkv = qkv_proj
                self.index_size = index_size
                self.quant_config = quant_config

        class _FakeIndexer(nn.Module):
            def __init__(self, *, vllm_config, config, layer_id, rotary_emb, quant_config=None, prefix=""):
                super().__init__()
                self.use_fused_pre_indexer = True
                self.indexer_dtype = vllm_config.model_config.dtype
                idx_qm = getattr(quant_config, "indexer_method", _UnquantMethod()) if quant_config is not None else _UnquantMethod()
                self.index_qk_proj = _FakeLinear(idx_qm, output_size=640)

            def forward(self, *args, **kwargs):
                return None

        class _FakeQSA(nn.Module):
            def __init__(self, *, vllm_config, config, layer_id, quant_config=None, reduce_results=True, prefix=""):
                super().__init__()
                qkv_qm = getattr(quant_config, "qkv_method", _UnquantMethod()) if quant_config is not None else _UnquantMethod()
                self.qkv_proj = qsa_mod.QKVParallelLinear(qkv_qm, output_size=9216)
                self.indexer = qsa_mod.QSAIndexer(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=layer_id,
                    rotary_emb=None,
                    quant_config=quant_config,
                    prefix=f"{prefix}.indexer",
                )
                self.fuse_indexer_projection = vllm_config.lora_config is None
                if self.fuse_indexer_projection:
                    self.index_qk_size = self.indexer.index_qk_proj.output_size
                    fused_qc = getattr(quant_config, "fused_qc", quant_config)
                    self.qkv_proj = qsa_mod.Qwen4ExpQSAQKVIndexerLinear(
                        self.qkv_proj,
                        self.index_qk_size,
                        fused_qc,
                    )
                    del self.indexer.index_qk_proj

        class _FakeImpl:
            def __init__(self, *a, **kw):
                pass

            def do_kv_cache_update(self, *a, **kw):
                pass

            def forward_qsa(self, *a, **kw):
                pass

        class _FakeBuilder:
            def __init__(self, *a, **kw):
                pass

            def build(self, *a, **kw):
                pass

        class _FakeBackend:
            supported_dtypes = [torch.bfloat16]
            supported_kv_cache_dtypes = ["auto"]

        class _FakeStateBackend:
            supported_dtypes = [torch.bfloat16]
            supported_kv_cache_dtypes = ["auto"]

        cache_mod = types.ModuleType("vllm.models.qwen4_exp.common.qsa_cache")
        cache_mod.QSAStateBackend = _FakeStateBackend

        idx_mod = types.ModuleType("vllm.models.qwen4_exp.nvidia.indexer_qsa")
        idx_mod.QSAIndexer = _FakeIndexer

        qsa_mod = types.ModuleType("vllm.models.qwen4_exp.nvidia.qsa")
        qsa_mod.Qwen4ExpQSAFlashAttentionBackend = _FakeBackend
        qsa_mod.Qwen4ExpQSAFlashAttentionImpl = _FakeImpl
        qsa_mod.Qwen4ExpQSAMetadataBuilder = _FakeBuilder
        qsa_mod.Qwen4ExpQSAAttention = _FakeQSA
        qsa_mod.QKVParallelLinear = _FakeLinear
        qsa_mod.QSAIndexer = _FakeIndexer
        qsa_mod.Qwen4ExpQSAQKVIndexerLinear = _FakeFusedQKVIndexer

        qsa_ops = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa")
        qsa_ops.warmup_qsa_sparse_paged_attention = lambda *a, **kw: None
        qsa_ops.qsa_sparse_paged_attention = lambda *a, **kw: None

        idx_ops = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
        idx_ops.qsa_select_paged_decode = lambda *a, **kw: None
        idx_ops.qsa_select_paged_prefill = lambda *a, **kw: None
        idx_ops.warmup_qsa_mqa_paged_decode = lambda *a, **kw: None
        idx_ops.envs = SimpleNamespace(VLLM_QSA_PREFILL_LOGITS_BUDGET_MIB=512)

        pkg_models = types.ModuleType("vllm.models")
        pkg_q4 = types.ModuleType("vllm.models.qwen4_exp")
        pkg_common = types.ModuleType("vllm.models.qwen4_exp.common")
        pkg_nv = types.ModuleType("vllm.models.qwen4_exp.nvidia")
        pkg_ops = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops")
        pkg_common.qsa_cache = cache_mod
        pkg_nv.indexer_qsa = idx_mod
        pkg_nv.qsa = qsa_mod
        pkg_nv.ops = pkg_ops
        pkg_ops.qsa = qsa_ops
        pkg_ops.qsa_indexer = idx_ops
        pkg_q4.common = pkg_common
        pkg_q4.nvidia = pkg_nv
        pkg_models.qwen4_exp = pkg_q4

        stubs = {
            "vllm.models": pkg_models,
            "vllm.models.qwen4_exp": pkg_q4,
            "vllm.models.qwen4_exp.common": pkg_common,
            "vllm.models.qwen4_exp.common.qsa_cache": cache_mod,
            "vllm.models.qwen4_exp.nvidia": pkg_nv,
            "vllm.models.qwen4_exp.nvidia.indexer_qsa": idx_mod,
            "vllm.models.qwen4_exp.nvidia.qsa": qsa_mod,
            "vllm.models.qwen4_exp.nvidia.ops": pkg_ops,
            "vllm.models.qwen4_exp.nvidia.ops.qsa": qsa_ops,
            "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer": idx_ops,
        }
        with mock.patch.dict(sys.modules, stubs):
            rp._patch_qsa_sm75()
        return qsa_mod, _HummingMethod, _UnquantMethod, _GGUFMethod, _FakeFusedQKVIndexer

    def test_mixed_humming_qkv_and_unquant_indexer_stays_unfused(self):
        qsa_mod, _HummingMethod, _UnquantMethod, _, _FakeFusedQKVIndexer = self._build_patched_qsa_mod()
        for dtype in (torch.bfloat16, torch.float16):
            vcfg = SimpleNamespace(lora_config=None, model_config=SimpleNamespace(dtype=dtype))
            qc = SimpleNamespace(qkv_method=_HummingMethod(), indexer_method=_UnquantMethod())
            attn = qsa_mod.Qwen4ExpQSAAttention(
                vllm_config=vcfg, config=SimpleNamespace(), layer_id=3, quant_config=qc, prefix="layers.3.self_attn"
            )
            self.assertFalse(attn.fuse_indexer_projection)
            self.assertFalse(isinstance(attn.qkv_proj, _FakeFusedQKVIndexer))
            self.assertTrue(hasattr(attn.indexer, "index_qk_proj"))
            self.assertIn("index_qk_proj", attn.indexer._modules)
            self.assertIsInstance(attn.indexer.index_qk_proj.quant_method, _UnquantMethod)
            self.assertFalse(hasattr(attn, "index_qk_size"))
            self.assertIs(qsa_mod.Qwen4ExpQSAQKVIndexerLinear, _FakeFusedQKVIndexer)

    def test_matching_quant_and_bf16_remain_fused(self):
        qsa_mod, _HummingMethod, _UnquantMethod, _GGUFMethod, _FakeFusedQKVIndexer = self._build_patched_qsa_mod()
        vcfg = SimpleNamespace(lora_config=None, model_config=SimpleNamespace(dtype=torch.bfloat16))
        # Matching Humming/GGUF quant_method -> keep fused.
        for qc in (
            None,
            SimpleNamespace(qkv_method=_HummingMethod(), indexer_method=_HummingMethod()),
            SimpleNamespace(qkv_method=_GGUFMethod(), indexer_method=_GGUFMethod()),
            SimpleNamespace(qkv_method=_HummingMethod(), indexer_method=_UnquantMethod(), fused_qc=None),
        ):
            attn = qsa_mod.Qwen4ExpQSAAttention(
                vllm_config=vcfg, config=SimpleNamespace(), layer_id=3, quant_config=qc, prefix="layers.3.self_attn"
            )
            self.assertTrue(attn.fuse_indexer_projection)
            self.assertIsInstance(attn.qkv_proj, _FakeFusedQKVIndexer)
            self.assertFalse(hasattr(attn.indexer, "index_qk_proj"))

    def test_gguf_qkv_with_unquant_indexer_remains_fused(self):
        qsa_mod, _, _UnquantMethod, _GGUFMethod, _FakeFusedQKVIndexer = self._build_patched_qsa_mod()
        vcfg = SimpleNamespace(lora_config=None, model_config=SimpleNamespace(dtype=torch.bfloat16))

        class GGUFConfig:
            def __init__(self):
                self.qkv_method = _GGUFMethod()
                self.indexer_method = _UnquantMethod()

            @staticmethod
            def get_name():
                return "gguf"

        attn = qsa_mod.Qwen4ExpQSAAttention(
            vllm_config=vcfg, config=SimpleNamespace(), layer_id=3, quant_config=GGUFConfig(), prefix="layers.3.self_attn"
        )
        self.assertTrue(attn.fuse_indexer_projection)
        self.assertIsInstance(attn.qkv_proj, _FakeFusedQKVIndexer)
        self.assertFalse(hasattr(attn.indexer, "index_qk_proj"))


if __name__ == "__main__":
    unittest.main()
