# SPDX-License-Identifier: Apache-2.0
"""The installer's GGUF CUDA extension step: which GPUs build it, what is skipped, and that it never fails an install."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from kaillm import gguf_extension as ext

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tools"))
import install_checkout
sys.path.pop(0)


class ExtensionStep(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # a payload with the repository's real serving catalog and extension sources
        self.payload = self.root / "_runtime"
        (self.payload / "deployment").mkdir(parents=True)
        shutil.copyfile(PROJECT / "runtime-source/deployment/serving-catalog.json",
                        self.payload / "deployment/serving-catalog.json")
        shutil.copytree(PROJECT / "runtime-source/vllm_gguf_plugin/csrc", self.payload / "vllm_gguf_plugin/csrc")
        self.toolkit = self.root / "cu13"

    def test_only_the_rtx_30_series_target_builds_it(self):
        for capability in ("7.5", "8.0", "8.6", "8.9"):
            self.assertEqual(ext.decide(capability, self.toolkit, self.payload), ("build", None, False))
        for capability in ("12.0", "12.1"):      # their catalog targets set VLLM_GGUF_USE_CUDA=0
            action, message, warning = ext.decide(capability, self.toolkit, self.payload)
            self.assertEqual((action, warning), ("skip", False))
            self.assertIn(f"not used on compute capability {capability}", message)

    def test_no_gpu_and_no_nvcc_skip_with_a_warning(self):
        for capability, toolkit, reason in ((None, self.toolkit, "no NVIDIA GPU"), ("8.6", None, "no nvcc")):
            action, message, warning = ext.decide(capability, toolkit, self.payload)
            self.assertEqual((action, warning), ("skip", True))
            self.assertTrue(message.startswith("Warning:"), message)
            self.assertIn(reason, message)
            self.assertIn(ext.FALLBACK, message)

    def test_unknown_gpus_skip(self):
        self.assertEqual(ext.decide("7.0", self.toolkit, self.payload)[0], "skip")

    def test_gpu_query_failure_means_no_gpu(self):
        env = {k: v for k, v in os.environ.items() if k != "KAILLM_CUDA_CAPABILITY"}
        with patch.dict(os.environ, env, clear=True):
            with patch.object(ext.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")):
                self.assertIsNone(ext.gpu_capability())
            completed = subprocess.CompletedProcess([], 0, stdout="8.6\n", stderr="")
            with patch.object(ext.subprocess, "run", return_value=completed):
                self.assertEqual(ext.gpu_capability(), "8.6")

    def test_cuda_capability_env_override_for_gpuless_builds(self):
        with (patch.dict(os.environ, {"KAILLM_CUDA_CAPABILITY": " 8.6 "}),
              patch.object(ext.subprocess, "run", side_effect=AssertionError("nvidia-smi should not run"))):
            self.assertEqual(ext.gpu_capability(), "8.6")
            self.assertEqual(ext.decide(ext.gpu_capability(), self.toolkit, self.payload), ("build", None, False))
        with (patch.dict(os.environ, {"KAILLM_CUDA_CAPABILITY": "   "}),
              patch.object(ext.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi"))):
            self.assertIsNone(ext.gpu_capability())
        lines = []
        with (patch.object(ext, "gpu_capability", side_effect=AssertionError("gpu_capability should not run")),
              patch.object(ext, "venv_cuda_home", return_value=self.toolkit)):
            self.assertEqual(ext.build(payload=self.payload, capability="12.0", out=lines.append), 0)
        self.assertIn("not used", lines[0])

    def test_build_reports_skips_and_succeeds(self):
        for capability, toolkit, expected in (("12.0", self.toolkit, "not used"), (None, self.toolkit, "Warning"),
                                              ("8.6", None, "Warning")):
            lines = []
            with (patch.object(ext, "gpu_capability", return_value=capability),
                  patch.object(ext, "venv_cuda_home", return_value=toolkit)):
                self.assertEqual(ext.build(payload=self.payload, out=lines.append), 0)
            self.assertEqual(len(lines), 1)
            self.assertIn(expected, lines[0])

    def test_build_failures_warn_and_keep_the_fallbacks(self):
        lines = []
        failed = subprocess.CompletedProcess([], 1, stdout="nvcc fatal: something\n")
        with (patch.object(ext, "gpu_capability", return_value="8.6"),
              patch.object(ext, "venv_cuda_home", return_value=self.toolkit),
              patch("importlib.metadata.version", return_value="2.14.1+cu130"),
              patch("kaillm.cuda_host_compiler.check_host_compiler", return_value=None),
              patch.object(ext, "tool_version", return_value=["tool 1.0"]),
              patch.object(ext, "load_cuda_toolchain") as toolchain,
              patch.object(ext, "rejected_flags", return_value=[]),
              patch.object(ext.subprocess, "run", return_value=failed),
              patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")})):
            toolchain.return_value.select_cuda_headers.return_value = {
                "include_directory": str(self.toolkit / "include"), "identity": {"strategy": "stock"}}
            self.assertEqual(ext.build(payload=self.payload, log=self.root / "build.log", out=lines.append),
                             ext.WARNED)
        self.assertTrue(lines[-1].startswith("Warning: the GGUF CUDA extension was not built"), lines[-1])
        self.assertIn(ext.FALLBACK, lines[-1])
        self.assertFalse((self.payload / "vllm_gguf_plugin" / ext.EXTENSION).exists())
        self.assertIn("nvcc fatal", (self.root / "build.log").read_text())

    def test_status_follows_the_installed_extension_and_its_sources(self):
        plugin = self.payload / "vllm_gguf_plugin"
        self.assertIsNone(ext.status("12.0", self.payload))
        missing = ext.status("8.6", self.payload)
        self.assertEqual(missing["status"], "missing")
        self.assertIn("decode uses Triton fallbacks", missing["message"])
        (plugin / ext.EXTENSION).write_bytes(b"\x7fELF fake")
        (plugin / ext.STAMP).write_text(json.dumps({
            "schema": ext.SCHEMA, "capability": "8.6", "csrc_sha256": ext.csrc_sha256(self.payload),
            "extension_sha256": ext.file_sha256(plugin / ext.EXTENSION), "torch": "2.14.1+cu130",
            "ops": {op: True for op in ext.REQUIRED_OPS}, "built": "2026-12-01T00:00:00+00:00"}))
        self.assertEqual(ext.status("8.6", self.payload)["status"], "active")
        self.assertTrue(ext.up_to_date("8.6", self.payload, "2.14.1+cu130"))
        self.assertFalse(ext.up_to_date("8.6", self.payload, "2.15.0+cu130"))     # another torch: rebuild
        with (plugin / "csrc/gguf/moe_vec.cuh").open("a") as stream:              # new sources: rebuild
            stream.write("// changed\n")
        self.assertEqual(ext.status("8.6", self.payload)["status"], "stale")
        self.assertFalse(ext.up_to_date("8.6", self.payload))

    def test_rejected_host_flags_are_read_from_the_compiler(self):
        compiler = self.root / "fake-c++"
        compiler.write_text("#!/bin/sh\necho \"c++: error: unrecognized command-line option "
                            "'-fdebug-default-version=4'\" >&2\nexit 1\n")
        compiler.chmod(0o755)
        flags = ["-O3", "-fdebug-default-version=4", "-fPIC"]
        self.assertEqual(ext.rejected_flags(str(compiler), flags, dict(os.environ)), ["-fdebug-default-version=4"])
        self.assertEqual(ext.rejected_flags("/bin/true", flags, dict(os.environ)), [])

    def test_the_installer_never_fails_on_the_extension(self):
        log = self.root / "gguf-extension-build.log"
        output = io.StringIO()
        with (patch.object(install_checkout.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)),
              redirect_stdout(output)):
            self.assertFalse(install_checkout.build_gguf_extension(Path(sys.executable), log))
        self.assertIn("Warning: the GGUF CUDA extension was not built", output.getvalue())
        output = io.StringIO()      # the module's own warning (exit status WARNED) is not repeated
        with (patch.object(install_checkout.subprocess, "run",
                           return_value=subprocess.CompletedProcess([], ext.WARNED)),
              redirect_stdout(output)):
            self.assertFalse(install_checkout.build_gguf_extension(Path(sys.executable), log))
        self.assertEqual(output.getvalue(), "")
        output = io.StringIO()
        with (patch.object(install_checkout.subprocess, "run",
                           side_effect=subprocess.TimeoutExpired("python", 7200)),
              redirect_stdout(output)):
            self.assertFalse(install_checkout.build_gguf_extension(Path(sys.executable), log))
        self.assertIn("Triton fallbacks", output.getvalue())

    def test_prebuild_mma_skips_turing_and_opt_out_and_handles_sm80_plus(self):
        real_runtime = PROJECT / "runtime-source"
        source, contract = ext.mma_source_and_contract(real_runtime)
        self.assertEqual(source, real_runtime / "vllm_gguf_plugin/native/kernels/gguf_mma_moe.cu")
        self.assertTrue(contract and contract.startswith("sm80-gguf-mma-moe-"), contract)

        lines = []
        with patch.dict(os.environ, {"KAILLM_SKIP_KERNEL_PREBUILD": "1"}):
            self.assertEqual(ext.prebuild_mma(payload=real_runtime, capability="12.0", out=lines.append), 0)
        self.assertTrue(any("skipped" in ln for ln in lines), lines)

        lines = []
        env = {k: v for k, v in os.environ.items() if k != "KAILLM_SKIP_KERNEL_PREBUILD"}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(ext.prebuild_mma(payload=real_runtime, capability="7.5", out=lines.append), 0)
        self.assertTrue(any("not used on compute capability 7.5" in ln for ln in lines), lines)

        # Successful cached run reports cached library and exits 0.
        lines = []
        fake_cuda = self.root / "fake_cu13"
        (fake_cuda / "bin").mkdir(parents=True)
        (fake_cuda / "bin/nvcc").write_text("#!/bin/sh\n")
        fake_ok = subprocess.CompletedProcess(
            [], 0, stdout=json.dumps({"library": "/tmp/libgguf_mma_moe.so", "seconds": 0.2}) + "\n", stderr=""
        )
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(ext, "venv_cuda_home", return_value=fake_cuda),
            patch("kaillm.cuda_host_compiler.check_host_compiler", return_value=None),
            patch.object(ext.subprocess, "run", return_value=fake_ok) as run_mock,
        ):
            rc = ext.prebuild_mma(payload=real_runtime, capability="12.0", out=lines.append)
        self.assertEqual(rc, 0)
        self.assertTrue(any("cached (libgguf_mma_moe.so" in ln for ln in lines), lines)
        self.assertEqual(run_mock.call_args.kwargs["env"]["CUDA_HOME"], str(fake_cuda))

        # Failure warns cleanly and returns WARNED (never breaks installation).
        lines = []
        fake_fail = subprocess.CompletedProcess([], 1, stdout="", stderr="nvcc fatal\n")
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(ext, "venv_cuda_home", return_value=fake_cuda),
            patch("kaillm.cuda_host_compiler.check_host_compiler", return_value=None),
            patch.object(ext.subprocess, "run", return_value=fake_fail),
        ):
            rc = ext.prebuild_mma(payload=real_runtime, capability="12.0", log=self.root / "mma.log", out=lines.append)
        self.assertEqual(rc, ext.WARNED)
        self.assertTrue(any("Warning: GGUF MMA kernel prebuild failed" in ln for ln in lines), lines)
        self.assertIn("nvcc fatal", (self.root / "mma.log").read_text())

        # Checkout wrapper never fails install.
        output = io.StringIO()
        with (patch.object(install_checkout.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)),
              redirect_stdout(output)):
            self.assertFalse(install_checkout.prebuild_gguf_mma(Path(sys.executable), self.root / "mma2.log"))
        self.assertIn("Warning: GGUF MMA kernel prebuild was skipped", output.getvalue())

    def test_yaqa_cuda_cache_key_is_relocation_invariant_across_checkout_revisions(self):
        """Identical nvcc + CUDA headers under two different checkout paths must hit the exact same cached .so."""
        from unittest import mock

        runtime_root = str(PROJECT / "runtime-source")
        patched_modules = {} if "torch" in sys.modules else {"torch": mock.MagicMock()}
        added = runtime_root not in sys.path
        if added:
            sys.path.insert(0, runtime_root)
        try:
            with mock.patch.dict(sys.modules, patched_modules):
                from vllm_gguf_plugin.native import cuda_toolchain
                from vllm_gguf_plugin.quantization import yaqa_cuda

                cache_dir = self.root / "xdg_cache"
                src = self.root / "kernel.cu"
                src.write_text('extern "C" int ok(void) { return 0; }\n')

                rev1 = self.root / "rev1/venv/nvidia/cu13"
                rev2 = self.root / "rev2/venv/nvidia/cu13"
                for cu in (rev1, rev2):
                    (cu / "bin").mkdir(parents=True)
                    (cu / "include").mkdir(parents=True)
                    (cu / "lib").mkdir(parents=True)
                    (cu / "bin/nvcc").write_bytes(b"identical-nvcc-binary")
                    (cu / "lib/libcudart.so.13").write_bytes(b"identical-cudart")

                compile_calls = []

                def fake_nvcc_run(cmd, stdout=None, stderr=None):
                    compile_calls.append(list(cmd))
                    out_idx = cmd.index("-o") + 1
                    Path(cmd[out_idx]).write_bytes(b"\x7fELF-compiled-mma")
                    return mock.MagicMock(returncode=0)

                def fake_select_headers(nvcc_path, cuda_home_path):
                    # Different path-dependent fingerprint per revision, identical portable content hashes.
                    return {
                        "identity": {
                            "contract": cuda_toolchain.CONTRACT,
                            "fingerprint": f"path-specific-{Path(cuda_home_path).parents[1].name}",
                            "strategy": "stock",
                            "headers_sha256": "same-normalized-headers-sha256",
                            "patched_math_sha256": None,
                        },
                        "include_directory": str(Path(cuda_home_path) / "include"),
                        "inputs": {
                            "compiler": {
                                "host_compilers": [{"path": "/usr/bin/g++", "sha256": "same-gxx-sha"}],
                                "flags_environment": {},
                            }
                        },
                    }

                yaqa_cuda.build_cuda_library.cache_clear()
                try:
                    with (
                        mock.patch.object(yaqa_cuda, "IS_WINDOWS", False),
                        mock.patch.object(cuda_toolchain, "select_cuda_headers", side_effect=fake_select_headers),
                        mock.patch.object(yaqa_cuda.subprocess, "check_output", return_value="nvcc release 13.0"),
                        mock.patch.object(yaqa_cuda.subprocess, "run", side_effect=fake_nvcc_run),
                        mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache_dir), "CUDA_HOME": str(rev1)}, clear=False),
                    ):
                        id1 = yaqa_cuda.build_cuda_library(src, "sm80-gguf-mma-moe-v5", "gguf_mma_moe", architecture=(12, 0))
                    self.assertEqual(len(compile_calls), 1)
                    yaqa_cuda.build_cuda_library.cache_clear()
                    # Simulate pruning rev1 and building from rev2!
                    shutil.rmtree(self.root / "rev1")
                    with (
                        mock.patch.object(yaqa_cuda, "IS_WINDOWS", False),
                        mock.patch.object(cuda_toolchain, "select_cuda_headers", side_effect=fake_select_headers),
                        mock.patch.object(yaqa_cuda.subprocess, "check_output", return_value="nvcc release 13.0"),
                        mock.patch.object(yaqa_cuda.subprocess, "run", side_effect=fake_nvcc_run),
                        mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache_dir), "CUDA_HOME": str(rev2)}, clear=False),
                    ):
                        id2 = yaqa_cuda.build_cuda_library(src, "sm80-gguf-mma-moe-v5", "gguf_mma_moe", architecture=(12, 0))
                    self.assertEqual(id1["library"], id2["library"])
                    self.assertEqual(len(compile_calls), 1, "rev2 must hit the persistent cache without recompiling")
                finally:
                    yaqa_cuda.build_cuda_library.cache_clear()
        finally:
            if added:
                sys.path.remove(runtime_root)


if __name__ == "__main__":
    unittest.main()
