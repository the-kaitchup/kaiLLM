# SPDX-License-Identifier: Apache-2.0
"""Automated cross-platform & mocked native Windows compatibility tests for kaiLLM."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = PROJECT / "runtime-source"
PLUGIN_ROOT = RUNTIME_ROOT / "vllm_gguf_plugin"

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))

from kaillm import _platform as pkg_plat  # noqa: E402
from kaillm import cuda_host_compiler, gguf_extension  # noqa: E402
from vllm_gguf_plugin.native import cuda_toolchain, platform_compat as rt_plat  # noqa: E402


POSIX_ONLY_MODULES = frozenset({"fcntl", "termios", "pty", "pwd", "grp", "resource", "syslog"})


class WindowsCompatTests(unittest.TestCase):
    def test_no_unguarded_top_level_posix_imports(self):
        """Every runtime & CLI module must import cleanly on Windows without top-level fcntl/termios/pwd/etc."""
        offenders: list[tuple[str, str]] = []
        roots = [PROJECT / "kaillm", PLUGIN_ROOT, RUNTIME_ROOT / "deployment", PROJECT / "tools"]
        for root in roots:
            for path in sorted(root.rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.split(".")[0] in POSIX_ONLY_MODULES:
                                offenders.append((str(path.relative_to(PROJECT)), alias.name))
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        if node.module.split(".")[0] in POSIX_ONLY_MODULES:
                            offenders.append((str(path.relative_to(PROJECT)), node.module))
        self.assertEqual(offenders, [], f"Unguarded top-level POSIX-only imports found: {offenders}")

    def test_windows_export_staging_covers_all_extern_c_kernels(self):
        """Every extern 'C' CUDA/C++ kernel exports __declspec(dllexport) when staged for Windows."""
        cu_files = sorted(PLUGIN_ROOT.rglob("*.cu")) + sorted(PLUGIN_ROOT.rglob("*.cpp"))
        checked = 0
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for src in cu_files:
                if src.name == "torch_bindings.cpp":
                    continue
                raw = src.read_text(encoding="utf-8", errors="replace")
                if 'extern "C"' not in raw:
                    continue
                if "KAI_OFFLOAD_EXPORT" in raw:
                    self.assertIn("__declspec(dllexport)", raw, f"{src.name} missing Windows dllexport macro")
                    checked += 1
                    continue
                out = rt_plat.prepare_windows_export_source(src, tmp_dir / src.name)
                staged = out.read_text(encoding="utf-8")
                self.assertIn("__declspec(dllexport)", staged, f"No dllexport injected for {src.relative_to(PROJECT)}")
                self.assertTrue(staged.startswith("#line 1 "), f"Missing #line directive for {src.name}")
                checked += 1
        self.assertGreaterEqual(checked, 50, "Expected at least 50 extern C kernel sources")

    def test_windows_platform_naming_helpers(self):
        with mock.patch.object(pkg_plat, "IS_WINDOWS", True), mock.patch.object(rt_plat, "IS_WINDOWS", True):
            self.assertEqual(pkg_plat.shared_lib_name("yaqa_k2"), "yaqa_k2.dll")
            self.assertEqual(pkg_plat.extension_name("_C_gguf"), "_C_gguf.pyd")
            self.assertEqual(pkg_plat.venv_scripts_dir("C:/venv").name, "Scripts")
            self.assertEqual(pkg_plat.venv_python("C:/venv").name, "python.exe")
            self.assertEqual(pkg_plat.venv_kaillm("C:/venv").name, "kaillm.exe")
            self.assertEqual(rt_plat.shared_lib_name("gguf_iq"), "gguf_iq.dll")

    def test_windows_exec_or_run_uses_subprocess(self):
        fake = mock.MagicMock(returncode=7)
        with mock.patch.object(pkg_plat, "IS_WINDOWS", True), \
             mock.patch.object(pkg_plat.subprocess, "run", return_value=fake) as mrun:
            rc = pkg_plat.exec_or_run(["python.exe", "-V"], {"FOO": "1"})
            self.assertEqual(rc, 7)
            mrun.assert_called_once_with(["python.exe", "-V"], env={"FOO": "1"})

    def test_windows_cuda_host_compiler_detects_msvc_and_missing_msvc(self):
        with mock.patch.object(cuda_host_compiler, "IS_WINDOWS", True), \
             mock.patch.object(cuda_host_compiler, "_nvcc", return_value=r"C:\CUDA\bin\nvcc.exe"):
            with mock.patch.object(cuda_host_compiler, "find_msvc_cl", return_value=r"C:\VS\cl.exe"):
                res = cuda_host_compiler.check_host_compiler({"PATH": r"C:\Windows\System32"})
                self.assertEqual(res["status"], "selected")
                self.assertEqual(res["environment"]["NVCC_CCBIN"], r"C:\VS\cl.exe")
            with mock.patch.object(cuda_host_compiler, "find_msvc_cl", return_value=None):
                res = cuda_host_compiler.check_host_compiler({"PATH": r"C:\Windows\System32"})
                self.assertEqual(res["status"], "needs_msvc")
                self.assertIn("Visual Studio", res["message"])

    def test_windows_cuda_toolchain_uses_stock_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            cuda_home = Path(tmp) / "CUDA"
            (cuda_home / "bin").mkdir(parents=True)
            (cuda_home / "include").mkdir(parents=True)
            nvcc = cuda_home / "bin" / "nvcc.exe"
            nvcc.write_text("", encoding="utf-8")
            cuda_toolchain.select_cuda_headers.cache_clear()
            try:
                with mock.patch.object(cuda_toolchain, "IS_WINDOWS", True):
                    res = cuda_toolchain.select_cuda_headers(str(nvcc), str(cuda_home))
                self.assertEqual(res["identity"]["strategy"], "stock")
                self.assertEqual(Path(res["include_directory"]), (cuda_home / "include").resolve())
            finally:
                cuda_toolchain.select_cuda_headers.cache_clear()

    def test_windows_yaqa_prefill_cpu_cache_rejects_tmpfs_cleanly(self):
        from vllm_gguf_plugin.quantization import yaqa_prefill_cpu_cache as ypc

        with mock.patch.object(ypc, "IS_WINDOWS", True):
            self.assertEqual(ypc.mode(), "none")
            with self.assertRaisesRegex(ValueError, "not supported on Windows"):
                ypc.require_tmpfs(Path("/tmp/vllm-yaqa-canonical-test"))

    def test_windows_installer_plan_and_launcher(self):
        spec = importlib.util.spec_from_file_location("install_windows", PROJECT / "tools" / "install_windows.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "kaillm"
            plan = mod.build_install_plan(
                prefix=prefix,
                vllm_wheel=r"C:\wheels\vllm-windows.whl",
            )
            self.assertEqual(plan["schema"], "kaillm-windows-install-plan-v1")
            step_names = [s["step"] for s in plan["steps"]]
            self.assertEqual(
                step_names,
                [
                    "create_venv",
                    "install_torch",
                    "install_runtime_deps",
                    "install_vllm_windows",
                    "install_kaillm_package",
                    "write_launcher",
                    "build_gguf_extension",
                    "doctor",
                ],
            )
            launcher = prefix / "bin" / "kaillm.cmd"
            mod.write_windows_launcher(launcher, prefix / "venv" / "Scripts" / "python.exe", module="kaillm.cli")
            txt = launcher.read_text(encoding="utf-8")
            self.assertIn("Managed by kaiLLM Windows installer", txt)
            self.assertIn("python.exe", txt)
            self.assertIn("-m kaillm.cli", txt)

    def test_requirements_windows_excludes_linux_only_packages(self):
        lines = [
            line.strip()
            for line in (PROJECT / "requirements-windows.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        pkgs = {line.split("==")[0].split(">=")[0].split("<=")[0].strip().lower() for line in lines}
        self.assertIn("triton-windows", pkgs)
        for bad in ("uvloop", "nvidia-nccl-cu13", "nvidia-nvshmem-cu13", "nvidia-cufile", "nccl4py", "triton"):
            self.assertNotIn(bad, pkgs, f"Linux-only package {bad} found in requirements-windows.txt")

    def test_windows_yaqa_cuda_command_uses_msvc_flags_and_dll(self):
        """Verify build_cuda_library builds a Windows .dll with MSVC flags and staged dllexport source."""
        patched_modules = {} if "torch" in sys.modules else {"torch": mock.MagicMock()}
        with mock.patch.dict(sys.modules, patched_modules):
            from vllm_gguf_plugin.quantization import yaqa_cuda

            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                cuda_home = tmp_dir / "CUDA"
                (cuda_home / "bin").mkdir(parents=True)
                (cuda_home / "include").mkdir(parents=True)
                (cuda_home / "lib" / "x64").mkdir(parents=True)
                nvcc = cuda_home / "bin" / "nvcc.exe"
                nvcc.write_text("", encoding="utf-8")
                (cuda_home / "lib" / "x64" / "cudart.lib").write_text("", encoding="utf-8")
                src = tmp_dir / "toy_kernel.cu"
                src.write_text('extern "C" int toy_run(int x) { return x; }\n', encoding="utf-8")

                captured_cmd: list[str] = []

                def fake_run(cmd, stdout=None, stderr=None):
                    captured_cmd.extend(cmd)
                    out_idx = cmd.index("-o") + 1
                    Path(cmd[out_idx]).write_bytes(b"MZfake-dll")
                    return mock.MagicMock(returncode=0)

                yaqa_cuda.build_cuda_library.cache_clear()
                cuda_toolchain.select_cuda_headers.cache_clear()
                try:
                    with mock.patch.object(yaqa_cuda, "IS_WINDOWS", True), \
                         mock.patch.object(rt_plat, "IS_WINDOWS", True), \
                         mock.patch.object(cuda_toolchain, "IS_WINDOWS", True), \
                         mock.patch.object(yaqa_cuda, "find_nvcc", return_value=str(nvcc)), \
                         mock.patch.object(yaqa_cuda, "exclusive_file_lock", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)), \
                         mock.patch.object(yaqa_cuda.subprocess, "check_output", return_value="nvcc release 13.0"), \
                         mock.patch.object(yaqa_cuda.subprocess, "run", side_effect=fake_run), \
                         mock.patch.dict(os.environ, {"CUDA_HOME": str(cuda_home), "XDG_CACHE_HOME": str(tmp_dir / "cache")}, clear=False):
                        ident = yaqa_cuda.build_cuda_library(src, "sm86-toy-v1", "toy_kernel", architecture="sm120")
                    self.assertTrue(ident["library"].endswith("toy_kernel.dll"))
                    self.assertIn("--shared", captured_cmd)
                    self.assertIn("-Xcompiler=/MD,/O2,/EHsc", captured_cmd)
                    self.assertIn("-lcudart", captured_cmd)
                    self.assertNotIn("-Xcompiler=-fPIC", captured_cmd)
                    self.assertFalse(any("-rpath=" in c for c in captured_cmd))
                finally:
                    yaqa_cuda.build_cuda_library.cache_clear()
                    cuda_toolchain.select_cuda_headers.cache_clear()

    def test_inkling_offload_cuda_has_windows_and_linux_bridges(self):
        src = (PLUGIN_ROOT / "native/kernels/inkling_offload_cuda.cu").read_text(encoding="utf-8")
        self.assertIn("#ifdef _WIN32", src)
        self.assertIn("cudart64_13.dll", src)
        self.assertIn("GetProcAddress", src)
        self.assertIn("#include <dlfcn.h>", src)
        self.assertIn("KAI_OFFLOAD_EXPORT", src)

    def test_windows_copy_runtime_payload_overlays_third_party_and_vllm_overrides(self):
        spec = importlib.util.spec_from_file_location("install_windows_copy", PROJECT / "tools" / "install_windows.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site-packages"
            (site / "vllm").mkdir(parents=True)
            dst = mod.copy_runtime_payload(PROJECT, site)
            self.assertTrue((dst / "deployment" / "serve.py").is_file())
            self.assertTrue((dst / "third-party" / "humming").is_dir())
            self.assertTrue((dst / "source-lock.json").is_file())
            self.assertTrue((dst / "checkout-source.sha256").is_file())
            self.assertTrue((site / "vllm" / "forward_context.py").is_file())
            self.assertFalse((dst / "compatible-vllm" / "core" / "vllm").exists())

    def test_windows_run_kaillm_bat_quotes_commas_spaces_and_sanitizes_title(self):
        from kaillm.deploy import write_launch_script

        with tempfile.TemporaryDirectory() as tmp:
            bat = write_launch_script(
                Path(tmp),
                r"C:\Users\John Doe (AI)\kaillm\bin\kaillm.cmd",
                ["serve", r"C:\My Models\foo & bar (100%)\m.gguf", "--device", "0,1", "--port", "8000"],
                {"KAILLM_TEST": "100% ok"},
                model_label="Qwen & Gemma (100%)",
                is_windows=True,
            )
            txt = bat.read_text(encoding="utf-8")
            self.assertIn('title kaiLLM - Qwen Gemma (100 )', txt)
            self.assertIn('set "KAILLM_TEST=100%% ok"', txt)
            self.assertIn('"0,1"', txt)
            self.assertIn(r'"C:\My Models\foo & bar (100%%)\m.gguf"', txt)

    def test_windows_scripts_avoid_unquoted_localappdata_and_store_stub(self):
        bat = (PROJECT / "START-HERE.bat").read_text(encoding="utf-8")
        self.assertIn('set "PY_EXE=', bat)
        self.assertNotIn('set "PY="%LOCALAPPDATA%', bat)
        # Never silently download/execute installers from a .bat (triggers Windows AV IDP.Generic heuristics)
        self.assertNotIn("Invoke-WebRequest", bat)
        self.assertNotIn("ExecutionPolicy Bypass", bat)
        self.assertNotIn("/quiet", bat)
        self.assertNotIn("--silent", bat)
        self.assertIn(r"\\WindowsApps\\", bat)
        ps1 = (PROJECT / "install.ps1").read_text(encoding="utf-8")
        self.assertIn("Test-PythonCandidate", ps1)
        self.assertIn("sys.version_info", ps1)

    def test_windows_serve_prepare_uses_jit_fallback_without_linux_so(self):
        from deployment import serve as deploy_serve

        with tempfile.TemporaryDirectory() as tmp:
            fake_gguf = Path(tmp) / "tiny.gguf"
            fake_gguf.write_bytes(b"GGUF")
            args = deploy_serve.serve.parser().parse_args([str(fake_gguf), "--compute-capability", "8.6", "--dry-run"])
            args.catalog = RUNTIME_ROOT / "deployment" / "serving-catalog.json"
            args.core_root = None
            args.cuda_home = None
            with mock.patch.object(deploy_serve, "IS_WINDOWS", True), \
                 mock.patch.object(deploy_serve.serving_defaults, "inspect", return_value={
                     "architecture": "qwen3", "tokenizer": None, "itq": False,
                 }):
                prep = deploy_serve.prepare(args, {}, executable=r"C:\venv\Scripts\python.exe")
            self.assertEqual(prep["environment"]["VLLM_GGUF_YAQA_CUDA_ARCH"], "sm86")
            self.assertNotIn("VLLM_GGUF_NATIVE_Q6_MMA_DEPENDENCY_DIR", prep["environment"])

    def test_windows_exl3_v4_mmq_hf_xet_and_mistral5_compat(self):
        # 1. EXL3 v4 CUDA source exports EXL3_API (__declspec(dllexport)) & guards sm_80+ PTX
        exl3_src = (PLUGIN_ROOT / "native/kernels/exl3_cuda.cu").read_text(encoding="utf-8")
        self.assertIn("#ifdef _WIN32", exl3_src)
        self.assertIn("#define EXL3_API __declspec(dllexport)", exl3_src)
        self.assertIn("EXL3_API int exl3_mma_c(", exl3_src)
        self.assertIn("EXL3_API int exl3_mma_multi_c(", exl3_src)
        self.assertIn("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800", exl3_src)
        for gcc_tok in ("__attribute__", "__builtin_", "__int128"):
            self.assertNotIn(gcc_tok, exl3_src)

        # 2. exl3/cuda_ops.py uses load_shared_library (os.add_dll_directory on Windows)
        exl3_ops_src = (PLUGIN_ROOT / "exl3/cuda_ops.py").read_text(encoding="utf-8")
        self.assertIn("load_shared_library", exl3_ops_src)
        self.assertNotIn("ctypes.CDLL(", exl3_ops_src)

        # 3. mmq.cuh adaptive MMQ_X has no GCC-only extensions
        mmq_src = (PLUGIN_ROOT / "csrc/gguf/mmq.cuh").read_text(encoding="utf-8")
        for gcc_tok in ("__attribute__", "__builtin_", "__int128"):
            self.assertNotIn(gcc_tok, mmq_src)

        # 4. deploy._try_hf_hub_download falls back to shutil.copy2 when link & symlink fail (Windows cross-drive)
        from kaillm import deploy as _deploy
        with tempfile.TemporaryDirectory() as tmp:
            src_f = Path(tmp) / "cached.gguf"
            src_f.write_bytes(b"WIN-CROSS-DRIVE")
            dst_f = Path(tmp) / "sub" / "model.gguf"
            fake_hub = mock.MagicMock(hf_hub_download=lambda **kw: str(src_f))
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}), \
                 mock.patch.object(_deploy.os, "link", side_effect=OSError("EXDEV")), \
                 mock.patch.object(_deploy.os, "symlink", side_effect=OSError("WinError 1314")):
                ok = _deploy._try_hf_hub_download("org/repo", "model.gguf", dst_f)
            self.assertTrue(ok)
            self.assertEqual(dst_f.read_bytes(), b"WIN-CROSS-DRIVE")

        # 5. mistral5_launcher handles Windows LOCALAPPDATA and non-symlink plugin wiring
        from kaillm import mistral5_launcher as _m5
        with tempfile.TemporaryDirectory() as tmp:
            fake_local = Path(tmp) / "LocalAppData"
            fake_payload = Path(tmp) / "payload"
            (fake_payload / "vllm_gguf_plugin").mkdir(parents=True)
            (fake_payload / "vllm_gguf_plugin" / "__init__.py").write_text("", encoding="utf-8")
            with mock.patch.object(_m5, "IS_WINDOWS", True), \
                 mock.patch.dict(os.environ, {"LOCALAPPDATA": str(fake_local)}, clear=False), \
                 mock.patch.object(_m5.os, "symlink", side_effect=OSError("WinError 1314")):
                rt_dir = _m5.wire_mistral5_plugin_dir(fake_payload)
                self.assertIn("LocalAppData", str(rt_dir))
                self.assertTrue((rt_dir / "vllm_gguf_plugin" / "__init__.py").is_file())

        # 6. gguf_mma_moe.cu uses warp-uniform warp_valid (no N%8!=0 mma.sync deadlock) & no GCC __attribute__
        mma_src = (PLUGIN_ROOT / "native/kernels/gguf_mma_moe.cu").read_text(encoding="utf-8")
        self.assertIn("const bool warp_valid = (r_base + warp * 8 < N);", mma_src)
        self.assertIn("const bool warp_valid = (r_base + warp * 8 < rows);", mma_src)
        self.assertNotIn("if (row_valid) {", mma_src)
        self.assertNotIn("__attribute__", mma_src)

        # 7. mistral5/serve.py guards non-P2P/PCIe symmetric-memory all-reduce & handles Windows copy fallback
        m5_serve_src = (PLUGIN_ROOT / "mistral5/serve.py").read_text(encoding="utf-8")
        self.assertIn("_patch_fused_ar_wide_residual", m5_serve_src)
        self.assertIn("cuMemSetAccess", m5_serve_src)
        self.assertIn("shutil.copy2(release / \"tekken.json\", tok)", m5_serve_src)


if __name__ == "__main__":
    unittest.main()
