# SPDX-License-Identifier: Apache-2.0
"""CPU-only mocked unit tests for Blackwell (sm_100, sm_103, sm_120) and DGX Spark (sm_121, aarch64) support.

Strictly GPU-free (runs under CUDA_VISIBLE_DEVICES=""). Never invokes real CUDA kernels or GPU compilation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch

PROJECT = Path(__file__).resolve().parents[1]
RUNTIME = PROJECT / "runtime-source"
for p in (str(PROJECT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

from kaillm import cli  # noqa: E402
from vllm_gguf_plugin import act_quant  # noqa: E402
from vllm_gguf_plugin.inkling import blackwell, iq_cuda, itq_moe, itq_moe_fast  # noqa: E402
from vllm_gguf_plugin.inkling.moe import ExpertStage  # noqa: E402
from vllm_gguf_plugin.native import cuda_architecture, cuda_toolchain, platform_compat, spark  # noqa: E402
from vllm_gguf_plugin.quantization import itq  # noqa: E402

BLACKWELL_CAPS = ((10, 0), (10, 3), (12, 0), (12, 1))


def _cuda_dev(index: int = 0):
    return SimpleNamespace(type="cuda", index=index)


def _write_exe(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class CudaArchitectureBlackwellTests(unittest.TestCase):
    def tearDown(self):
        cuda_architecture._LIBRARY_ARCHITECTURES.clear()

    def test_supported_includes_all_blackwell_targets(self):
        for cap in BLACKWELL_CAPS:
            self.assertIn(cap, cuda_architecture.SUPPORTED)

    def test_parse_architecture_variants(self):
        cases = {
            "10.0": (10, 0), "100": (10, 0), "sm100": (10, 0), "sm_100": (10, 0), "SM_100": (10, 0),
            "10.3": (10, 3), "103": (10, 3), "sm103": (10, 3), "sm_103": (10, 3), "SM_103": (10, 3),
            "12.0": (12, 0), "120": (12, 0), "sm120": (12, 0), "sm_120": (12, 0), "SM_120": (12, 0),
            "12.1": (12, 1), "121": (12, 1), "sm121": (12, 1), "sm_121": (12, 1), "SM_121": (12, 1),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(cuda_architecture.parse_architecture(raw), expected)
                self.assertEqual(cuda_architecture.parse_architecture(list(expected)), expected)
                self.assertEqual(cuda_architecture.parse_architecture(expected), expected)
        for bad in ("10.1", "11.0", "sm_104", "7.0", None, 103):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "SM103"):
                cuda_architecture.parse_architecture(bad)

    def test_architecture_identity_and_gencode(self):
        expected_identities = {
            (10, 0): ("sm_100", "-gencode=arch=compute_100,code=sm_100", "explicit-sm86-sm120-native-YAQA-v1"),
            (10, 3): ("sm_103", "-gencode=arch=compute_103,code=sm_103", "explicit-sm86-sm120-native-YAQA-v1"),
            (12, 0): ("sm_120", "-gencode=arch=compute_120,code=sm_120", "explicit-sm86-sm120-native-YAQA-v1"),
            (12, 1): ("sm_121", "-gencode=arch=compute_121,code=sm_121", "sm121-native-YAQA-v1"),
        }
        for cap, (target, gencode, contract) in expected_identities.items():
            with self.subTest(cap=cap):
                ident = cuda_architecture.architecture_identity(cap)
                self.assertEqual(ident["compute_capability"], list(cap))
                self.assertEqual(ident["target"], target)
                self.assertEqual(ident["gencode"], gencode)
                self.assertEqual(ident["architecture_contract"], contract)

    def test_min_nvcc_version(self):
        self.assertEqual(cuda_architecture.min_nvcc_version("10.0"), (12, 9))
        self.assertEqual(cuda_architecture.min_nvcc_version("sm_103"), (12, 9))
        self.assertEqual(cuda_architecture.min_nvcc_version((12, 0)), (13, 0))
        self.assertEqual(cuda_architecture.min_nvcc_version("sm121"), (13, 0))
        self.assertIsNone(cuda_architecture.min_nvcc_version("8.6"))
        self.assertIsNone(cuda_architecture.min_nvcc_version("9.0"))

    def test_resolve_device_and_bind_validation(self):
        for cap in BLACKWELL_CAPS:
            tag = f"sm_{cap[0]}{cap[1]}"
            with self.subTest(cap=cap):
                with patch.dict(os.environ, {cuda_architecture.ENVIRONMENT: tag}, clear=False):
                    self.assertEqual(cuda_architecture.resolve_architecture(), cap)
                    self.assertEqual(cuda_architecture.device_architecture(cap), cap)
                with patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(cuda_architecture.device_architecture(cap), cap)
                key = f"lib-{tag}"
                cuda_architecture.bind_library_architecture(key, cap)
                cuda_architecture.validate_library_device(key, cap)
                other = (10, 0) if cap != (10, 0) else (10, 3)
                with self.assertRaisesRegex(ValueError, "differs"):
                    cuda_architecture.validate_library_device(key, other)
        with patch.dict(os.environ, {cuda_architecture.ENVIRONMENT: "sm103"}, clear=False):
            with self.assertRaisesRegex(ValueError, "differs"):
                cuda_architecture.device_architecture((10, 0))
        self.assertIsNone(cuda_architecture.device_architecture((11, 0)))


class BlackwellGateAndDispatchTests(unittest.TestCase):
    def setUp(self):
        blackwell._capability.cache_clear()
        blackwell._device_props.cache_clear()
        blackwell._device_name.cache_clear()

    def tearDown(self):
        blackwell._capability.cache_clear()
        blackwell._device_props.cache_clear()
        blackwell._device_name.cache_clear()

    def test_blackwell_helpers_for_all_four_targets(self):
        for cap in BLACKWELL_CAPS:
            with self.subTest(cap=cap):
                blackwell._capability.cache_clear()
                with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                        patch.dict(os.environ, {}, clear=True):
                    self.assertIn(cap, blackwell.TARGETS)
                    self.assertTrue(blackwell.enabled(_cuda_dev()))
                    self.assertTrue(blackwell.is_blackwell(_cuda_dev()))
                    self.assertTrue(blackwell.has_tensor_cores(_cuda_dev()))
                    self.assertFalse(blackwell.is_ampere(_cuda_dev()))
                    self.assertFalse(blackwell.is_turing(_cuda_dev()))
                    self.assertEqual(blackwell.is_gb10(_cuda_dev()), cap == (12, 1))
                with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                        patch.dict(os.environ, {blackwell.ENV: "0"}, clear=True):
                    self.assertFalse(blackwell.enabled(_cuda_dev()))
                with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                        patch.dict(os.environ, {blackwell.ENV: "1"}, clear=True):
                    self.assertTrue(blackwell.enabled(_cuda_dev()))

        blackwell._capability.cache_clear()
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            self.assertFalse(blackwell.is_blackwell(_cuda_dev()))

    def test_expert_stage_to_keeps_iq_cuda_active_on_all_blackwell_targets(self):
        # Mistral 5 Nano routed expert shapes: E=512, rows=768, cols=4096 (MXFP4=39, IQ2_XXS=16, Q4_K=12).
        # Must stay on _gguf_moe_cuda=True on sm_100, sm_103, sm_120, sm_121 (zero fallback drop!).
        for cap in BLACKWELL_CAPS:
            for ggml_type, row_bytes in ((39, 128 * 17), (16, 16 * 66), (12, 16 * 144)):
                with self.subTest(cap=cap, ggml_type=ggml_type):
                    blackwell._capability.cache_clear()
                    data = Mock(shape=(512, 768, row_bytes), is_cuda=True, dtype=torch.uint8,
                                device=torch.device("cuda", 0))
                    data.reshape.return_value = data
                    data.to.return_value = data
                    data.is_contiguous.return_value = True
                    stage = ExpertStage(ggml_type, data, 768, 4096, None)
                    with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                            patch.dict(os.environ, {}, clear=True):
                        stage.to(torch.device("cuda", 0))
                    self.assertTrue(stage._gguf_moe_cuda, f"dropped out of iq_cuda on {cap} type={ggml_type}")
                    self.assertIsNone(stage.iq_packed)


class ItqAndIqCudaMockedTests(unittest.TestCase):
    def setUp(self):
        blackwell._capability.cache_clear()
        blackwell._device_props.cache_clear()
        itq._PREFILL_BY_DEVICE.clear()
        itq.max_gemv_rows.cache_clear()
        itq._small_mma.cache_clear()
        itq._LIBRARIES.clear()
        iq_cuda._LIBRARIES.clear()
        itq_moe_fast._LIBRARIES.clear()
        cuda_architecture._LIBRARY_ARCHITECTURES.clear()

    def tearDown(self):
        blackwell._capability.cache_clear()
        blackwell._device_props.cache_clear()
        itq._PREFILL_BY_DEVICE.clear()
        itq.max_gemv_rows.cache_clear()
        itq._small_mma.cache_clear()
        itq._LIBRARIES.clear()
        iq_cuda._LIBRARIES.clear()
        itq_moe_fast._LIBRARIES.clear()
        cuda_architecture._LIBRARY_ARCHITECTURES.clear()

    def test_itq_prefill_launch_and_mocked_library_load(self):
        for cap in BLACKWELL_CAPS:
            with self.subTest(cap=cap):
                itq._PREFILL_BY_DEVICE.clear()
                itq.max_gemv_rows.cache_clear()
                itq._small_mma.cache_clear()
                dev = _cuda_dev()
                fake_ident = {
                    "architecture": cuda_architecture.architecture_identity(cap),
                    "library": f"/tmp/fake-itq-sm{cap[0]}{cap[1]}.so",
                }
                fake_cdll = MagicMock()
                with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                        patch.object(torch.cuda, "is_available", return_value=True), \
                        patch.object(itq, "_build", return_value=fake_ident) as build_mock, \
                        patch.object(itq, "load_shared_library", return_value=fake_cdll), \
                        patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(itq.prefill_mode(dev), "bf16")
                    self.assertEqual(itq.max_gemv_rows(0), itq.MAX_MMA_ROWS)
                    self.assertEqual(itq.launch_params(1, 8, 4096, cap[0]), (4, 4))
                    self.assertEqual(itq.launch_params(32, 8, 4096, cap[0]), (2, 8))
                    self.assertEqual(itq.launch_params(48, 8, 4096, cap[0]), (1, 8))
                    lib = itq.library(dev)
                    self.assertIs(lib, fake_cdll)
                    build_mock.assert_called_once_with(cap)
                    # Also verify itq_moe._lib binds all ITQ MoE entry points on the same lib
                    moe_lib = itq_moe._lib(dev)
                    self.assertIs(moe_lib, fake_cdll)
                    self.assertTrue(getattr(moe_lib, "_inkling_moe", False))

    def test_itq_moe_and_fast_library_across_blackwell(self):
        for cap in BLACKWELL_CAPS:
            with self.subTest(cap=cap):
                blackwell._capability.cache_clear()
                blackwell._device_props.cache_clear()
                dev = torch.device("cuda", 0)
                fake_ident = {
                    "architecture": cuda_architecture.architecture_identity(cap),
                    "library": f"/tmp/fake-itq-fast-sm{cap[0]}{cap[1]}.so",
                }
                fake_cdll = MagicMock()
                with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                        patch.object(itq_moe_fast, "_build", return_value=fake_ident) as build_mock, \
                        patch.object(itq_moe_fast, "load_shared_library", return_value=fake_cdll), \
                        patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(itq_moe._default_prefill_mode(dev), "int8_128")
                    self.assertTrue(itq_moe._use_hybrid_stream(dev))
                    lib = itq_moe_fast.library(dev)
                    self.assertIs(lib, fake_cdll)
                    build_mock.assert_called_once_with(cap)

    def test_iq_cuda_load_cdll_and_chunking_across_blackwell(self):
        hw_profiles = {
            (10, 0): SimpleNamespace(multi_processor_count=148, L2_cache_size=126 * (1024 ** 2),
                                     total_memory=192 * (1024 ** 3)),
            (10, 3): SimpleNamespace(multi_processor_count=160, L2_cache_size=126 * (1024 ** 2),
                                     total_memory=288 * (1024 ** 3)),
            (12, 0): SimpleNamespace(multi_processor_count=188, L2_cache_size=96 * (1024 ** 2),
                                     total_memory=96 * (1024 ** 3)),
            (12, 1): SimpleNamespace(multi_processor_count=48, L2_cache_size=24 * (1024 ** 2),
                                     total_memory=128 * (1024 ** 3)),
        }
        for cap, props in hw_profiles.items():
            with self.subTest(cap=cap):
                blackwell._capability.cache_clear()
                blackwell._device_props.cache_clear()
                dev = torch.device("cuda", 0)
                fake_ident = {
                    "architecture": cuda_architecture.architecture_identity(cap),
                    "library": f"/tmp/fake-iq-cuda-sm{cap[0]}{cap[1]}.so",
                }
                fake_cdll = MagicMock()
                with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                        patch.object(torch.cuda, "get_device_properties", return_value=props), \
                        patch.object(iq_cuda, "_build_lib", return_value=fake_ident) as build_mock, \
                        patch.object(iq_cuda, "load_shared_library", return_value=fake_cdll), \
                        patch.dict(os.environ, {}, clear=True):
                    lib = iq_cuda._load_cdll(dev, iq_cuda.SOURCE_NEW, iq_cuda.BUILD_CONTRACT_NEW,
                                             "gguf_new_moe", iq_cuda._bind_new)
                    self.assertIs(lib, fake_cdll)
                    build_mock.assert_called_once_with(str(iq_cuda.SOURCE_NEW), iq_cuda.BUILD_CONTRACT_NEW,
                                                       "gguf_new_moe", cap)
                    ec_fp16 = iq_cuda.default_expert_chunk(dev, 512, rows=768, cols=4096, use_fp8=False)
                    ec_fp8 = iq_cuda.default_expert_chunk(dev, 512, rows=768, cols=4096, use_fp8=True)
                    if cap == (12, 1):
                        self.assertEqual(ec_fp16, 4)
                        self.assertEqual(ec_fp8, 32)
                        self.assertEqual(iq_cuda._default_grouped_min_r(39, dev), 64)
                    else:
                        self.assertEqual(ec_fp16, 16)
                        self.assertGreaterEqual(ec_fp8, 16)
                        self.assertEqual(iq_cuda._default_grouped_min_r(39, dev), 96)
        self.assertTrue(iq_cuda.can_run_gguf_moe_cuda(39, 4096))
        self.assertTrue(iq_cuda.can_run_gguf_moe_cuda(16, 4096))
        self.assertTrue(iq_cuda.can_run_gguf_moe_cuda(12, 4096))


class SparkAndAarch64SupportTests(unittest.TestCase):
    def test_verify_mistral5_spark_env_accepts_16916ca8d_and_rejects_f3871c3cb(self):
        ok = spark.verify_mistral5_spark_env(
            vllm_commit="16916ca8d880553d3fa46e40715654c1b6d2f2c3",
            vllm_version="0.1.dev1+g16916ca8d",
            nvcc_version="Wrapper V1.0\nCuda compilation tools, release 13.0, V13.0.48",
            has_mistral_large5=True,
            system="Linux",
            machine="aarch64",
        )
        self.assertEqual(ok["target"], "sm_121")
        self.assertEqual(ok["host_arch"], "aarch64")
        self.assertEqual(ok["nvcc_version"], [13, 0])
        self.assertEqual(spark.parse_nvcc_version("Wrapper V2.1; release 13.2, V13.2.51"), (13, 2))

        with self.assertRaisesRegex(ValueError, "f3871c3cb"):
            spark.verify_mistral5_spark_env(
                vllm_commit="f3871c3cb1234", nvcc_version="13.0", system="Linux", machine="aarch64"
            )
        with self.assertRaisesRegex(ValueError, "16916ca8d"):
            spark.verify_mistral5_spark_env(
                vllm_version="0.32.1rc1+gf3871c3cb", nvcc_version="13.2", system="Linux", machine="aarch64"
            )
        with self.assertRaisesRegex(ValueError, "AArch64"):
            spark.verify_mistral5_spark_env(
                vllm_commit="16916ca8d", nvcc_version="13.0", system="Linux", machine="x86_64"
            )
        with self.assertRaisesRegex(ValueError, "nvcc >= 13.0"):
            spark.verify_mistral5_spark_env(
                vllm_commit="16916ca8d", nvcc_version="release 12.9, V12.9.86", system="Linux", machine="aarch64"
            )
        with self.assertRaisesRegex(ValueError, "mistral_large5"):
            spark.verify_mistral5_spark_env(
                vllm_commit="16916ca8d", nvcc_version="13.0", has_mistral_large5=False,
                system="Linux", machine="aarch64",
            )

    def test_platform_compat_and_toolchain_sbsa_aarch64_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            cuda_home = Path(tmp) / "cuda"
            sbsa_lib = cuda_home / "targets/sbsa-linux/lib"
            sbsa_inc = cuda_home / "targets/sbsa-linux/include"
            sbsa_lib.mkdir(parents=True)
            sbsa_inc.mkdir(parents=True)
            (sbsa_lib / "libcudart.so.13").write_bytes(b"fake")
            with patch("platform.machine", return_value="aarch64"), \
                    patch.object(platform_compat, "IS_WINDOWS", False):
                self.assertEqual(platform_compat.find_cuda_lib_dir(cuda_home), sbsa_lib)
                self.assertEqual(cuda_toolchain._find_cuda_include_dir(cuda_home), sbsa_inc)

    def test_act_quant_and_cli_accept_10_3(self):
        self.assertIn("10.3", act_quant.SUPPORTED_COMPUTE_CAPABILITIES)
        self.assertTrue(act_quant.supports_fp8("10.3"))
        self.assertTrue(act_quant.supports_int8_tensorcore("10.3"))
        family = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": False}
        res = act_quant.resolve_activation_quant("fp8_row", family=family, capability="10.3")
        self.assertEqual(res["resolved"], "fp8_row")
        self.assertIsNone(res["fallback_reason"])
        parser = cli.parser()
        parsed = parser.parse_args(["serve", "dummy.gguf", "--dry-run", "--compute-capability", "10.3"])
        self.assertEqual(parsed.compute_capability, "10.3")

    def test_deployment_serve_and_plugin_serve_support_10_3(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("deploy_serve_under_test", RUNTIME / "deployment/serve.py")
        dep_serve = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dep_serve)
        from vllm_gguf_plugin import serve as plugin_serve

        args = plugin_serve.parser().parse_args([
            "dummy.gguf", "--kv-cache-memory-bytes", "1073741824", "--dry-run",
            "--compute-capability", "10.3", "--plan", "fast",
        ])
        args.catalog = RUNTIME / "deployment/serving-catalog.json"
        args.core_root = Path("/tmp/fake-core")
        args.cuda_home = None
        family = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": False, "tokenizer": None}
        with patch.object(dep_serve.serving_defaults, "inspect", return_value=family), \
                patch.object(dep_serve.policy, "load_target", side_effect=ValueError("no frozen sm103 slot")):
            prepared = dep_serve.prepare(args, {})
        self.assertEqual(prepared["compute_capability"], "10.3")
        self.assertEqual(prepared["environment"]["VLLM_GGUF_YAQA_CUDA_ARCH"], "sm103")
        self.assertEqual(prepared["verified_native_assets"], 0)
        # Also test vllm_gguf_plugin.serve cap_hint resolution from VLLM_GGUF_YAQA_CUDA_ARCH=sm103 without --compute-capability
        args_no_cap = plugin_serve.parser().parse_args([
            "dummy.gguf", "--kv-cache-memory-bytes", "1073741824", "--dry-run", "--activation-quant", "fp8_row",
        ])
        selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm103"}, "conditional_adapter": None}
        res = plugin_serve.prepare_command(args_no_cap, selected, sys.executable, family=family)
        self.assertEqual(res["environment"]["KAILLM_ACT_QUANT_MOE"], "fp8_row")


class BuildCGgufScriptTests(unittest.TestCase):
    SCRIPT = PROJECT / "tests/gpu/build_c_gguf.sh"

    def test_bash_syntax_valid(self):
        res = subprocess.run(["bash", "-n", str(self.SCRIPT)], capture_output=True, text=True, timeout=15)
        self.assertEqual(res.returncode, 0, res.stderr)

    def _run_dry(self, *, nvcc_release: str | None = None, arch_list: str, sbsa_lib: bool = False,
                 nvcc_script: str | None = None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cuda_home = root / "cuda"
            script_body = nvcc_script if nvcc_script is not None else (
                f"#!/usr/bin/env bash\necho 'nvcc: NVIDIA (R) Cuda compiler driver'\n"
                f"echo 'Cuda compilation tools, release {nvcc_release}, V{nvcc_release}.1'\n"
            )
            _write_exe(cuda_home / "bin/nvcc", script_body)
            if sbsa_lib:
                (cuda_home / "targets/sbsa-linux/lib").mkdir(parents=True)
            else:
                (cuda_home / "lib64").mkdir(parents=True)
            out_dir = root / "out"
            env = {
                "PATH": f"{cuda_home / 'bin'}:/usr/bin:/bin",
                "CUDA_HOME": str(cuda_home),
                "TORCH_CUDA_ARCH_LIST": arch_list,
                "BUILD_C_GGUF_DRY_RUN": "1",
                "CUDA_VISIBLE_DEVICES": "",
            }
            return subprocess.run(
                ["bash", str(self.SCRIPT), sys.executable, str(out_dir)],
                env=env, capture_output=True, text=True, timeout=30,
            )

    def test_build_c_gguf_dry_run_arch_and_nvcc_checks(self):
        # SM10x requires nvcc >= 12.9
        r_ok_100 = self._run_dry(nvcc_release="12.9", arch_list="10.0", sbsa_lib=True)
        self.assertEqual(r_ok_100.returncode, 0, r_ok_100.stderr)
        self.assertIn("TORCH_CUDA_ARCH_LIST=10.0", r_ok_100.stdout)
        self.assertIn("targets/sbsa-linux/lib", r_ok_100.stdout)

        r_ok_103 = self._run_dry(nvcc_release="12.9", arch_list="10.3")
        self.assertEqual(r_ok_103.returncode, 0, r_ok_103.stderr)
        self.assertIn("TORCH_CUDA_ARCH_LIST=10.3", r_ok_103.stdout)

        r_old_103 = self._run_dry(nvcc_release="12.8", arch_list="10.3")
        self.assertNotEqual(r_old_103.returncode, 0)
        self.assertIn("requires nvcc >= 12.9", r_old_103.stderr)

        # SM12x requires nvcc >= 13.0
        r_ok_120 = self._run_dry(nvcc_release="13.0", arch_list="12.0")
        self.assertEqual(r_ok_120.returncode, 0, r_ok_120.stderr)
        self.assertIn("TORCH_CUDA_ARCH_LIST=12.0", r_ok_120.stdout)

        r_ok_121 = self._run_dry(nvcc_release="13.0", arch_list="12.1", sbsa_lib=True)
        self.assertEqual(r_ok_121.returncode, 0, r_ok_121.stderr)
        self.assertIn("TORCH_CUDA_ARCH_LIST=12.1", r_ok_121.stdout)
        self.assertIn("targets/sbsa-linux/lib", r_ok_121.stdout)

        r_old_121 = self._run_dry(nvcc_release="12.9", arch_list="12.1", sbsa_lib=True)
        self.assertNotEqual(r_old_121.returncode, 0)
        self.assertIn("requires nvcc >= 13.0", r_old_121.stderr)

        # Fail closed when nvcc --version produces an unparseable banner or exits non-zero
        r_weird = self._run_dry(arch_list="12.0", nvcc_script="#!/usr/bin/env bash\necho 'weird banner'\n")
        self.assertNotEqual(r_weird.returncode, 0)
        self.assertIn("could not parse version", r_weird.stderr)

        r_fail = self._run_dry(arch_list="10.3", nvcc_script="#!/usr/bin/env bash\necho 'boom' >&2\nexit 1\n")
        self.assertNotEqual(r_fail.returncode, 0)
        self.assertIn("could not parse version", r_fail.stderr)


if __name__ == "__main__":
    unittest.main()
