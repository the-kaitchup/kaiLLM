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
        for capability in ("7.5", "8.6"):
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
            with (patch.object(ext.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")),
                  patch("kaillm.cli.query_rocm_gpu", side_effect=OSError("no AMD GPU"))):
                self.assertIsNone(ext.gpu_capability())
            with (patch.object(ext.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")),
                  patch("kaillm.cli.query_rocm_gpu", return_value={"compute_capability": "gfx1100"})):
                self.assertEqual(ext.gpu_capability(), "gfx1100")
            completed = subprocess.CompletedProcess([], 0, stdout="8.6\n", stderr="")
            with patch.object(ext.subprocess, "run", return_value=completed):
                self.assertEqual(ext.gpu_capability(), "8.6")

    def test_cuda_capability_env_override_for_gpuless_builds(self):
        with (patch.dict(os.environ, {"KAILLM_CUDA_CAPABILITY": " 8.6 "}),
              patch.object(ext.subprocess, "run", side_effect=AssertionError("nvidia-smi should not run"))):
            self.assertEqual(ext.gpu_capability(), "8.6")
            self.assertEqual(ext.decide(ext.gpu_capability(), self.toolkit, self.payload), ("build", None, False))
        with (patch.dict(os.environ, {"KAILLM_CUDA_CAPABILITY": "   "}),
              patch.object(ext.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")),
              patch("kaillm.cli.query_rocm_gpu", side_effect=OSError("no AMD GPU"))):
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


if __name__ == "__main__":
    unittest.main()
