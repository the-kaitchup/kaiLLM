# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the Mistral 5 runtime family: checkpoint detection and sm_12x rerouting.

The runtime patches are exercised against stub modules shaped like the pieces of
Mistral's vLLM fork they wrap, so these tests need neither the fork nor a GPU.
"""

from __future__ import annotations

import importlib
import json
import logging
import sys
import tempfile
import types
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vllm_gguf_plugin import mistral5  # noqa: E402

# Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) params.json, trimmed to the fields kaiLLM reads.
NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
NANO_PARAMS = {
    "dim": 3072,
    "n_layers": 72,
    "head_dim": 256,
    "n_heads": 16,
    "n_kv_heads": 1,
    "vocab_size": 262144,
    "max_position_embeddings": 1048576,
    "hybrid_layer_pattern": NANO_PATTERN,
    "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "fp8_indexer": True, "fp8_kv_cache": True},
    "moe": {"num_experts": 512, "num_experts_per_tok": 10, "experts_fake_quant": "mxfp4"},
    "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "num_householder": 3},
    "mtp": {"n_layers": 1, "depth": 3},
    "vision_encoder": {"hidden_size": 2048},
}

Capability = namedtuple("Capability", "major minor")


class FamilyDetectionTest(unittest.TestCase):
    def test_runtime_switch(self):
        self.assertTrue(mistral5.runtime_enabled({"KAILLM_RUNTIME_FAMILY": "mistral5"}))
        self.assertTrue(mistral5.runtime_enabled({"KAILLM_RUNTIME_FAMILY": " Mistral5 "}))
        self.assertFalse(mistral5.runtime_enabled({"KAILLM_RUNTIME_FAMILY": "qwen4"}))
        self.assertFalse(mistral5.runtime_enabled({}))

    def test_gguf_switch(self):
        for value in ("1", "true", " ON ", "/models/x-00001-of-00002.gguf"):
            self.assertTrue(mistral5.gguf_serving_enabled({"KAILLM_MISTRAL5_GGUF": value}), value)
        for value in ("", "0", "false", "Off", "no"):
            self.assertFalse(mistral5.gguf_serving_enabled({"KAILLM_MISTRAL5_GGUF": value}), value)
        self.assertFalse(mistral5.gguf_serving_enabled({}))

    def test_params_detection_and_geometry(self):
        self.assertTrue(mistral5.is_mistral5_params(NANO_PARAMS))
        for missing in ("gdp", "dsa", "moe"):
            params = {k: v for k, v in NANO_PARAMS.items() if k != missing}
            self.assertFalse(mistral5.is_mistral5_params(params), missing)
        self.assertFalse(mistral5.is_mistral5_params({**NANO_PARAMS, "hybrid_layer_pattern": "EEEE"}))
        self.assertFalse(mistral5.is_mistral5_params(None))

        info = mistral5.describe(NANO_PARAMS)
        self.assertEqual(info["sublayers"], len(NANO_PATTERN))
        self.assertEqual(info["gdp_layers"], 32)
        self.assertEqual(info["attention_layers"], 8)
        self.assertEqual(info["moe_layers"], 28)
        self.assertEqual(info["dense_ffn_layers"], 4)
        self.assertEqual(info["gdp_layers"] + info["attention_layers"], 40)  # 40 decoder layers in the served model
        self.assertEqual((info["dsa_topk"], info["n_kv_heads"], info["head_dim"]), (2048, 1, 256))
        self.assertEqual((info["num_experts"], info["experts_per_token"]), (512, 10))
        self.assertEqual(info["routed_expert_format"], "mxfp4")
        self.assertEqual((info["mtp_layers"], info["mtp_depth"]), (1, 3))
        self.assertTrue(info["fp8_kv_cache"])
        self.assertTrue(info["vision"])

    def test_checkpoint_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(mistral5.is_mistral5_checkpoint(root))
            (root / "params.json").write_text(json.dumps(NANO_PARAMS))
            (root / "tekken.json").write_text("{}")
            self.assertFalse(mistral5.is_mistral5_checkpoint(root))  # no consolidated shards yet
            (root / "consolidated-00001-of-00004.safetensors").write_bytes(b"")
            self.assertTrue(mistral5.is_mistral5_checkpoint(root))
            (root / "params.json").write_text("not json")
            self.assertFalse(mistral5.is_mistral5_checkpoint(root))


def _fork_stubs(capability: Capability) -> tuple[dict[str, types.ModuleType], SimpleNamespace]:
    """Stub modules for the parts of Mistral's vLLM fork that the patches wrap."""

    def module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # importable as a package
        for key, value in attrs.items():
            setattr(mod, key, value)
        return mod

    calls = SimpleNamespace(listing=[], original_get=[], original_method=[])

    def list_safetensors(path: str = "") -> list[str]:
        calls.listing.append(path)
        return ["runai://" + path]

    class RoutedExperts:
        def __init__(self, moe_config=None):
            self.moe_config = moe_config

    class Mxfp4MoEMethod:
        def __init__(self, moe):
            self.moe = moe

    class MistralHopperOnlineMxfp4MoEMethod(Mxfp4MoEMethod):
        pass

    class ClampedReLU2RoutedExperts(RoutedExperts):
        def _get_quant_method(self, prefix, quant_config, moe_config):
            calls.original_get.append(moe_config.moe_backend)
            return "original-get:" + moe_config.moe_backend

    class MistralModelOptMxfp4Mxfp8RoutedExpertsConfig:
        def __init__(self, packed: bool, excluded: tuple[str, ...] = ()):
            self.packed_routed_experts = packed
            self.excluded = excluded

        def is_layer_excluded(self, prefix):
            return prefix in self.excluded

        def get_quant_method(self, layer, prefix):
            calls.original_method.append(prefix)
            return "cute-dsl:" + prefix

    platform = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda: capability)
    nvidia = "vllm.models.mistral.mistral_large5.nvidia"
    modules = {
        "vllm": module("vllm"),
        "vllm.logger": module("vllm.logger", init_logger=logging.getLogger),
        "vllm.platforms": module("vllm.platforms", current_platform=platform),
        "vllm.models": module("vllm.models"),
        "vllm.models.mistral": module("vllm.models.mistral"),
        "vllm.models.mistral.mistral_large5": module("vllm.models.mistral.mistral_large5"),
        nvidia: module(nvidia),
        f"{nvidia}.fp8_scales": module(f"{nvidia}.fp8_scales", list_safetensors=list_safetensors),
        f"{nvidia}.moe": module(f"{nvidia}.moe", ClampedReLU2RoutedExperts=ClampedReLU2RoutedExperts),
        f"{nvidia}.mxfp4_routed_experts": module(
            f"{nvidia}.mxfp4_routed_experts",
            MistralModelOptMxfp4Mxfp8RoutedExpertsConfig=MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
            MistralHopperOnlineMxfp4MoEMethod=MistralHopperOnlineMxfp4MoEMethod,
        ),
        "vllm.model_executor": module("vllm.model_executor"),
        "vllm.model_executor.layers": module("vllm.model_executor.layers"),
        "vllm.model_executor.layers.fused_moe": module("vllm.model_executor.layers.fused_moe", RoutedExperts=RoutedExperts),
        "vllm.model_executor.layers.quantization": module("vllm.model_executor.layers.quantization"),
        "vllm.model_executor.layers.quantization.mxfp4": module(
            "vllm.model_executor.layers.quantization.mxfp4", Mxfp4MoEMethod=Mxfp4MoEMethod
        ),
    }
    # Parent packages expose their submodules as attributes, as real imports do.
    for name, mod in modules.items():
        parent, _, child = name.rpartition(".")
        if parent in modules:
            setattr(modules[parent], child, mod)
    return modules, calls


class RuntimePatchesTest(unittest.TestCase):
    PATCHES = "vllm_gguf_plugin.mistral5.runtime_patches"

    def _install(self, capability: Capability):
        modules, calls = _fork_stubs(capability)
        stubs = patch.dict(sys.modules, modules)
        stubs.start()
        self.addCleanup(stubs.stop)
        sys.modules.pop(self.PATCHES, None)
        self.addCleanup(sys.modules.pop, self.PATCHES, None)
        patches = importlib.import_module(self.PATCHES)
        return patches, modules, calls

    def test_install_without_fork_explains(self):
        sys.modules.pop(self.PATCHES, None)
        self.addCleanup(sys.modules.pop, self.PATCHES, None)
        blocked = {name: None for name in ("vllm", "vllm.models", "vllm.models.mistral", "vllm.models.mistral.mistral_large5")}
        with patch.dict(sys.modules, blocked):
            patches = importlib.import_module(self.PATCHES)
            with self.assertRaisesRegex(RuntimeError, "Mistral's vLLM fork"):
                patches.install(force=True)

    def test_sm120_reroutes_routed_experts_and_logs_first_use(self):
        patches, modules, calls = self._install(Capability(12, 0))
        nvidia = "vllm.models.mistral.mistral_large5.nvidia"
        with self.assertLogs("vllm.kaillm.mistral5", level="INFO") as logs:
            applied = patches.install(force=True)
            self.assertEqual(set(applied), {"local_safetensors_listing", "routed_experts_sm12x"})
            self.assertEqual(patches.USED, {})  # installing alone changes no routing

            experts = modules[f"{nvidia}.moe"].ClampedReLU2RoutedExperts()
            moe_config = SimpleNamespace(moe_backend="auto")
            self.assertEqual(experts._get_quant_method("layers.3.mlp", object(), moe_config), "original-get:humming")
            self.assertEqual(moe_config.moe_backend, "humming")

            mx = modules[f"{nvidia}.mxfp4_routed_experts"]
            Mxfp4MoEMethod = modules["vllm.model_executor.layers.quantization.mxfp4"].Mxfp4MoEMethod
            RoutedExperts = modules["vllm.model_executor.layers.fused_moe"].RoutedExperts
            layer = RoutedExperts(moe_config=moe_config)
            packed = mx.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig(packed=True)
            method = packed.get_quant_method(layer, "layers.3.mlp.experts")
            self.assertIs(type(method), Mxfp4MoEMethod)
            self.assertIs(method.moe, moe_config)
            online = mx.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig(packed=False)
            self.assertIs(type(online.get_quant_method(layer, "layers.5.mlp.experts")), mx.MistralHopperOnlineMxfp4MoEMethod)
            # Excluded layers and non-expert layers keep the fork's own method.
            excluded = mx.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig(packed=True, excluded=("layers.7.mlp.experts",))
            self.assertEqual(excluded.get_quant_method(layer, "layers.7.mlp.experts"), "cute-dsl:layers.7.mlp.experts")
            self.assertEqual(packed.get_quant_method(object(), "layers.3.mlp.gate"), "cute-dsl:layers.3.mlp.gate")

            with tempfile.TemporaryDirectory() as tmp:
                for name in ("consolidated-00002-of-00002.safetensors", "consolidated-00001-of-00002.safetensors"):
                    (Path(tmp) / name).write_bytes(b"")
                listed = modules[f"{nvidia}.fp8_scales"].list_safetensors(tmp)
            self.assertEqual([Path(p).name for p in listed],
                             ["consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors"])
            self.assertEqual(modules[f"{nvidia}.fp8_scales"].list_safetensors("mistralai/remote"), ["runai://mistralai/remote"])
            # A second model build in the same process does not log again.
            experts._get_quant_method("layers.4.mlp", object(), SimpleNamespace(moe_backend="auto"))

        routes = [r.getMessage() for r in logs.records if r.levelno == logging.INFO]
        self.assertEqual(len(routes), 3, routes)
        self.assertTrue(all(m.startswith("kaiLLM mistral5 route ") for m in routes))
        self.assertEqual(set(patches.USED), {"routed_experts_moe_backend", "routed_experts_sm12x", "local_safetensors_listing"})

    def test_moe_backend_override(self):
        patches, modules, _ = self._install(Capability(12, 1))
        patches.install(force=True)
        experts = modules["vllm.models.mistral.mistral_large5.nvidia.moe"].ClampedReLU2RoutedExperts()
        with patch.dict("os.environ", {patches.MOE_BACKEND_ENV: "marlin"}):
            cfg = SimpleNamespace(moe_backend="auto")
            experts._get_quant_method("p", object(), cfg)
        self.assertEqual(cfg.moe_backend, "marlin")
        explicit = SimpleNamespace(moe_backend="triton")  # a backend the user chose is kept
        experts._get_quant_method("p", object(), explicit)
        self.assertEqual(explicit.moe_backend, "triton")
        unquantized = SimpleNamespace(moe_backend="auto")
        experts._get_quant_method("p", None, unquantized)
        self.assertEqual(unquantized.moe_backend, "auto")

    def test_sm100_keeps_fork_routing_and_install_is_idempotent(self):
        patches, modules, calls = self._install(Capability(10, 0))
        patches.install(force=True)
        nvidia = "vllm.models.mistral.mistral_large5.nvidia"
        moe_cls = modules[f"{nvidia}.moe"].ClampedReLU2RoutedExperts
        cfg_cls = modules[f"{nvidia}.mxfp4_routed_experts"].MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
        wrapped = (moe_cls._get_quant_method, cfg_cls.get_quant_method, modules[f"{nvidia}.fp8_scales"].list_safetensors)
        patches.install(force=True)
        self.assertEqual(
            wrapped,
            (moe_cls._get_quant_method, cfg_cls.get_quant_method, modules[f"{nvidia}.fp8_scales"].list_safetensors),
        )

        cfg = SimpleNamespace(moe_backend="auto")
        self.assertEqual(moe_cls()._get_quant_method("p", object(), cfg), "original-get:auto")
        RoutedExperts = modules["vllm.model_executor.layers.fused_moe"].RoutedExperts
        self.assertEqual(cfg_cls(packed=True).get_quant_method(RoutedExperts(cfg), "e"), "cute-dsl:e")
        self.assertEqual(calls.original_get, ["auto"])  # wrapped exactly once
        self.assertNotIn("routed_experts_sm12x", patches.USED)
        self.assertNotIn("routed_experts_moe_backend", patches.USED)


class RegisterTest(unittest.TestCase):
    def test_mistral5_family_installs_only_its_patches(self):
        import vllm_gguf_plugin

        sentinel = {"routed_experts_sm12x": "x"}
        fake = types.ModuleType("vllm_gguf_plugin.mistral5.runtime_patches")
        fake.install = lambda: sentinel
        with patch.dict(sys.modules, {"vllm_gguf_plugin.mistral5.runtime_patches": fake}), \
                patch.dict("os.environ", {"KAILLM_RUNTIME_FAMILY": "mistral5"}), \
                patch.object(vllm_gguf_plugin, "_register_environment_variables",
                             side_effect=AssertionError("GGUF env registration must not run")):
            self.assertIs(vllm_gguf_plugin.register(), sentinel)

    def test_gguf_switch_registers_the_gguf_loader_in_the_mistral5_branch(self):
        import os

        import vllm_gguf_plugin

        sentinel = {"routed_experts_sm12x": "x"}
        fake = types.ModuleType("vllm_gguf_plugin.mistral5.runtime_patches")
        fake.install = lambda: sentinel
        calls = []
        serve = types.ModuleType("vllm_gguf_plugin.mistral5.serve")
        serve.register = lambda: calls.append("mistral5_gguf")
        base = {k: v for k, v in os.environ.items() if not k.startswith("KAILLM_")}
        cases = (({"KAILLM_RUNTIME_FAMILY": "mistral5", "KAILLM_MISTRAL5_GGUF": "1"}, 1),
                 ({"KAILLM_MISTRAL5_GGUF": "/models/x.gguf"}, 1),       # the GGUF switch implies the family
                 ({"KAILLM_RUNTIME_FAMILY": "mistral5", "KAILLM_MISTRAL5_GGUF": "0"}, 0))
        for env, registered in cases:
            calls.clear()
            with patch.dict(sys.modules, {"vllm_gguf_plugin.mistral5.runtime_patches": fake,
                                          "vllm_gguf_plugin.mistral5.serve": serve}), \
                    patch.dict("os.environ", {**base, **env}, clear=True), \
                    patch.object(vllm_gguf_plugin, "_register_environment_variables",
                                 side_effect=AssertionError("GGUF env registration must not run")):
                self.assertIs(vllm_gguf_plugin.register(), sentinel)
            self.assertEqual(calls, ["mistral5_gguf"] * registered, env)


if __name__ == "__main__":
    unittest.main()
