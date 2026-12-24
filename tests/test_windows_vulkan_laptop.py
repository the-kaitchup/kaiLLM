# SPDX-License-Identifier: Apache-2.0
"""End-to-end mocked tests for native Windows 11 Intel Arc 140V (Lunar Lake) / non-CUDA Vulkan & CPU support.

Simulates a ThinkPad X1 Carbon Gen 13 / Windows 11 x64 laptop with:
  - CPU: Intel(R) Core(TM) Ultra 7 258V
  - RAM: 32.0 GB (31.5 GB usable)
  - GPU: Intel(R) Arc(TM) 140V GPU (16GB) reporting 128 MB dedicated AdapterRAM in Windows WMI
  - NO NVIDIA CUDA GPU (`nvidia-smi` absent)
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from kaillm import catalog, cli, deploy, vulkan_backend  # noqa: E402
from tools import install_windows  # noqa: E402


def _write_synthetic_gguf(
    path: Path,
    *,
    metadata: dict[str, object],
    tensors: list[tuple[str, tuple[int, ...], int]],
    pad_bytes: int = 0,
) -> Path:
    """Write a minimal valid GGUF v3 file readable by both stdlib & gguf readers."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))

    def _put_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    for k, v in metadata.items():
        _put_str(k)
        if isinstance(v, str):
            buf.extend(struct.pack("<I", 8))
            _put_str(v)
        elif isinstance(v, bool):
            buf.extend(struct.pack("<I?", 7, v))
        elif isinstance(v, int):
            buf.extend(struct.pack("<II", 4, v))
        else:
            raise TypeError(f"Unsupported test GGUF metadata type: {type(v)}")

    for name, dims, qtype in tensors:
        _put_str(name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", qtype, 0))

    if pad_bytes > 0:
        buf.extend(b"\x00" * pad_bytes)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


class WindowsIntelArcLaptopTests(unittest.TestCase):
    def test_windows_wmi_128mb_lunar_lake_arc_140v_corrected_to_16gb(self):
        raw_cim = json.dumps(
            {
                "Name": "Intel(R) Arc(TM) 140V GPU (16GB)",
                "AdapterRAM": 134217728,  # 128 MB Windows WMI dedicated stub
                "DriverVersion": "32.0.101.6651",
                "PNPDeviceID": "PCI\\VEN_8086&DEV_64A0",
            }
        )
        gpu = vulkan_backend.parse_windows_video_controllers(
            raw_cim,
            total_ram_gib=31.5,
            avail_ram_gib=24.0,
        )
        self.assertIsNotNone(gpu)
        assert gpu is not None
        self.assertEqual(gpu["backend"], "vulkan")
        self.assertEqual(gpu["name"], "Intel(R) Arc(TM) 140V GPU (16GB)")
        self.assertTrue(gpu["unified_memory"])
        # Must NOT stay stuck at 128 MiB; must recognize the 16 GiB unified pool.
        self.assertEqual(gpu["total_memory_MiB"], 16384)
        self.assertGreaterEqual(gpu["free_memory_MiB"], 12000)

    def test_parse_llama_list_devices_nested_parens_and_filters_virtual(self):
        sample = (
            "Available devices:\n"
            "  Vulkan0: Intel(R) Arc(TM) 140V GPU (16GB) (16138 MiB, 15400 MiB free)\n"
            "  Vulkan1: Microsoft Basic Render Driver (16138 MiB, 16138 MiB free)\n"
        )
        devs = vulkan_backend.parse_llama_list_devices(sample)
        self.assertEqual(len(devs), 1)
        d = devs[0]
        self.assertEqual(d["device_id"], "Vulkan0")
        self.assertEqual(d["name"], "Intel(R) Arc(TM) 140V GPU (16GB)")
        self.assertEqual(d["backend"], "vulkan")
        self.assertEqual(d["total_memory_MiB"], 16138)
        self.assertEqual(d["free_memory_MiB"], 15400)
        self.assertTrue(d["unified_memory"])

    def test_resolve_llama_cpp_release_asset_handles_prerelease_list_and_fallback(self):
        fake_releases = [
            {
                "tag_name": "b14001",
                "prerelease": True,
                "assets": [
                    {
                        "name": "llama-b14001-bin-win-vulkan-x64.zip",
                        "browser_download_url": "https://example.invalid/llama-b14001-bin-win-vulkan-x64.zip",
                    }
                ],
            }
        ]
        fake_resp = mock.MagicMock()
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.read.return_value = json.dumps(fake_releases).encode("utf-8")
        with mock.patch.object(vulkan_backend.urllib.request, "urlopen", return_value=fake_resp):
            tag, name, url = vulkan_backend.resolve_llama_cpp_release_asset(backend="vulkan", arch="x64")
        self.assertEqual(tag, "b14001")
        self.assertEqual(name, "llama-b14001-bin-win-vulkan-x64.zip")
        self.assertIn("b14001", url)

        # Offline fallback returns pinned verified tag
        with mock.patch.object(vulkan_backend.urllib.request, "urlopen", side_effect=OSError("offline")):
            fb_tag, fb_name, fb_url = vulkan_backend.resolve_llama_cpp_release_asset(backend="vulkan", arch="x64")
        self.assertEqual(fb_tag, vulkan_backend.FALLBACK_LLAMA_CPP_TAG)
        self.assertTrue(fb_name.endswith("-bin-win-vulkan-x64.zip"))
        self.assertIn(vulkan_backend.FALLBACK_LLAMA_CPP_TAG, fb_url)

    def test_windows_installer_auto_selects_vulkan_without_nvidia_smi(self):
        tc = {"nvcc": None, "msvc_cl": None, "uv": None, "nvidia_smi": None}
        self.assertEqual(install_windows.resolve_windows_backend("auto", toolchain=tc), "vulkan")

        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "kaillm"
            plan = install_windows.build_install_plan(prefix=prefix, backend="vulkan")
            self.assertEqual(plan["backend"], "vulkan")
            step_names = [s["step"] for s in plan["steps"]]
            self.assertIn("install_runtime_deps", step_names)
            self.assertIn("install_llama_cpp_runtime", step_names)
            self.assertNotIn("install_torch", step_names)
            self.assertNotIn("install_vllm_windows", step_names)
            self.assertNotIn("build_gguf_extension", step_names)

            deps_step = next(s for s in plan["steps"] if s["step"] == "install_runtime_deps")
            self.assertTrue(deps_step["requirements"].endswith("requirements-windows-vulkan.txt"))
            req_text = Path(deps_step["requirements"]).read_text(encoding="utf-8")
            self.assertIn("setuptools", req_text)
            self.assertIn("wheel", req_text)
            self.assertIn("huggingface-hub", req_text)

            # kaillm.cmd sets PYTHONUTF8=1 for Windows console safety
            cmd_path = prefix / "bin" / "kaillm.cmd"
            install_windows.write_windows_launcher(cmd_path, prefix / "venv" / "Scripts" / "kaillm.exe")
            cmd_text = cmd_path.read_text(encoding="utf-8")
            self.assertIn('set "PYTHONUTF8=1"', cmd_text)

    def test_catalog_recommendations_on_thinkpad_intel_arc_140v_16gb_32gb_ram(self):
        hw = catalog.HardwareProfile(
            os_name="Windows",
            arch="x86_64",
            gpu_name="Intel(R) Arc(TM) 140V GPU (16GB)",
            compute_capability="vulkan",
            gpu_count=1,
            total_vram_mib=16384,
            free_vram_mib=15360,
            host_ram_gib=24.0,
            disk_free_gib=470.0,
            matched_gpu_profile="Intel(R) Arc(TM) 140V GPU (16GB) (VULKAN)",
            exact_gpu_match=False,
            unified_memory=True,
            backend="vulkan",
        )
        recs = catalog.recommend_models(hw, include_all_variants=False)
        self.assertTrue(recs, "Expected compatible standard GGUF recommendations for Intel Arc 140V")

        by_family = {ev.entry.family_id: ev for ev in recs}
        # Never recommend CUDA-only Chimachima ITQ, Humming dirs, or external-PLE GSQ-RCO on Vulkan
        for ev in recs:
            self.assertNotEqual(ev.entry.tier, "chimachima")
            self.assertFalse(ev.entry.is_directory)
            self.assertIsNone(ev.entry.companion_ple)
            self.assertEqual(ev.kv_mode, "q8_0")
            self.assertEqual(ev.auto_consensus_n, 1)
            self.assertIn("Vulkan GPU", catalog.gpu_match_badge(ev.entry, hw))

        # Flagship models that fit natively on Intel Arc 140V 16 GB:
        self.assertIn("qwen4-35b-a3b", by_family)
        self.assertEqual(by_family["qwen4-35b-a3b"].entry.id, "qwen4-dondon-iq2_xxs")
        self.assertFalse(by_family["qwen4-35b-a3b"].uses_cpu_offload)
        self.assertGreaterEqual(by_family["qwen4-35b-a3b"].target_context, 65_536)

        self.assertIn("inkling-2-mini", by_family)
        self.assertEqual(by_family["inkling-2-mini"].entry.tier, "dondon")
        self.assertFalse(by_family["inkling-2-mini"].uses_cpu_offload)

        self.assertIn("nanbeige4.3-3b", by_family)
        self.assertIn("lfm3-1.7b", by_family)

    def test_inspect_gguf_compat_rejects_itq_and_excludes_qwen4_engram_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 1. Chimachima ITQ GGUF rejected cleanly
            itq_path = _write_synthetic_gguf(
                tdir / "Inkling-2-Mini-chimachima-kaiPTQ-Q2_K_S.gguf",
                metadata={"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24},
                tensors=[("blk.0.ffn_gate_exps.itq.codes", (64, 64), 0)],
            )
            ok, err, _ = vulkan_backend.inspect_gguf_vulkan_compat(itq_path)
            self.assertFalse(ok)
            self.assertIn("NVIDIA CUDA", err or "")

            # 2. Directory checkpoint (Humming / EXL3) rejected cleanly
            hdir = tdir / "Qwen4-dokidoki"
            hdir.mkdir()
            ok_d, err_d, _ = vulkan_backend.inspect_gguf_vulkan_compat(hdir)
            self.assertFalse(ok_d)
            self.assertIn("NVIDIA CUDA", err_d or "")

            # 3. Standard Qwen4 2-shard Dondon GGUF: shard 2 is host-only per_layer_token_embd.weight
            s1 = _write_synthetic_gguf(
                tdir / "Qwen4-35B-A3B-dondon-IQ2_XXS-00001-of-00002.gguf",
                metadata={
                    "general.architecture": "qwen4exp",
                    "qwen4exp.block_count": 40,
                    "qwen4exp.context_length": 262144,
                    "qwen4exp.expert_count": 256,
                },
                tensors=[("blk.0.attn_q.weight", (64, 64), 0)],
                pad_bytes=4096,
            )
            s2 = _write_synthetic_gguf(
                tdir / "Qwen4-35B-A3B-dondon-IQ2_XXS-00002-of-00002.gguf",
                metadata={"general.architecture": "qwen4exp"},
                tensors=[("per_layer_token_embd.weight", (64, 64), 0)],
                pad_bytes=8192,
            )
            ok_q4, err_q4, info = vulkan_backend.inspect_gguf_vulkan_compat(s1)
            self.assertTrue(ok_q4, err_q4)
            self.assertEqual(info["architecture"], "qwen4exp")
            self.assertEqual(info["block_count"], 40)
            self.assertEqual(info["expert_count"], 256)
            self.assertEqual(info["total_weight_bytes"], s1.stat().st_size)
            self.assertEqual(info["host_engram_bytes"], s2.stat().st_size)

    def test_build_vulkan_serve_command_full_gpu_and_hybrid_moe_offload(self):
        gpu_arc = {
            "name": "Intel(R) Arc(TM) 140V GPU (16GB)",
            "backend": "vulkan",
            "compute_capability": "vulkan",
            "total_memory_MiB": 16384,
            "free_memory_MiB": 15360,
            "unified_memory": True,
        }
        fake_args = SimpleNamespace(
            host="127.0.0.1",
            port=8000,
            max_model_len=32768,
            max_num_seqs=16,
            served_model_name="my-thinkpad",
            dry_run=True,
        )
        llama_exe = Path(r"C:\Users\El\AppData\Local\kaillm\runtime\llama-vulkan\llama-server.exe")

        # Case A: 10 GB Qwen4 Dondon fits 100% on Intel Arc 140V -> -ngl 99, no --n-cpu-moe
        small_info = {
            "architecture": "qwen4exp",
            "total_weight_bytes": int(9.9 * (1024**3)),
            "host_engram_bytes": int(11.5 * (1024**3)),
            "block_count": 40,
            "expert_count": 256,
            "context_length": 262144,
        }
        with mock.patch.object(vulkan_backend, "inspect_gguf_vulkan_compat", return_value=(True, None, small_info)), \
             mock.patch.object(vulkan_backend, "available_host_ram_gib", return_value=24.0):
            cmd_py, env = vulkan_backend.build_vulkan_serve_command(
                fake_args, [], model="qwen4.gguf", llama_server=llama_exe, gpu=gpu_arc
            )
        summary = json.loads(cmd_py[3])
        self.assertEqual(summary["backend"], "vulkan")
        self.assertEqual(summary["gpu_layers"], 99)
        self.assertIsNone(summary["n_cpu_moe"])
        self.assertTrue(summary["q8_kv"])
        self.assertIn("--alias", summary["command"])
        self.assertEqual(summary["command"][summary["command"].index("--alias") + 1], "my-thinkpad")
        self.assertIn("-ctk", summary["command"])
        self.assertIn("--flash-attn", summary["command"])
        self.assertIn("--jinja", summary["command"])
        self.assertEqual(env["KAILLM_ACTIVE_BACKEND"], "vulkan")

        # Case B: 18 GB MoE exceeds 16 GB Arc 140V -> keeps -ngl 99 + spills excess experts via --n-cpu-moe
        big_info = dict(small_info, total_weight_bytes=int(18.0 * (1024**3)))
        with mock.patch.object(vulkan_backend, "inspect_gguf_vulkan_compat", return_value=(True, None, big_info)), \
             mock.patch.object(vulkan_backend, "available_host_ram_gib", return_value=24.0):
            cmd_py2, _ = vulkan_backend.build_vulkan_serve_command(
                fake_args, [], model="qwen4-big.gguf", llama_server=llama_exe, gpu=gpu_arc
            )
        summary2 = json.loads(cmd_py2[3])
        self.assertEqual(summary2["gpu_layers"], 99)
        self.assertIsNotNone(summary2["n_cpu_moe"])
        self.assertGreater(summary2["n_cpu_moe"], 0)
        self.assertIn("--n-cpu-moe", summary2["command"])

    def test_cli_doctor_and_deploy_dry_run_on_windows_intel_arc(self):
        arc_dict = {
            "name": "Intel(R) Arc(TM) 140V GPU (16GB)",
            "backend": "vulkan",
            "compute_capability": "vulkan",
            "total_memory_MiB": 16384,
            "free_memory_MiB": 15360,
            "unified_memory": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake_llama = Path(tmp) / "llama-server.exe"
            fake_llama.write_bytes(b"MZ")

            # 1. `kaillm doctor` exits 0 when llama-server.exe exists and no NVIDIA GPU is present
            out_buf = io.StringIO()
            with mock.patch.object(cli, "query_gpu", side_effect=FileNotFoundError("nvidia-smi missing")), \
                 mock.patch.object(vulkan_backend, "find_llama_server", return_value=(fake_llama, "vulkan")), \
                 mock.patch.object(vulkan_backend, "detect_non_cuda_gpu", return_value=arc_dict), \
                 mock.patch("sys.stdout", out_buf):
                rc = cli.main(["doctor"])
            self.assertEqual(rc, 0)
            doc = json.loads(out_buf.getvalue())
            self.assertEqual(doc["backend"], "vulkan")
            self.assertTrue(doc["llama_server_present"])
            self.assertEqual(doc["GPU"]["total_memory_MiB"], 16384)

            # 2. `kaillm deploy --check --json` works end-to-end on simulated Intel Arc 140V
            dep_buf = io.StringIO()
            with mock.patch("sys.stdout", dep_buf):
                rc_dep = deploy.main([
                    "--check",
                    "--json",
                    "--models-dir", tmp,
                    "--simulate-gpu", json.dumps(arc_dict),
                ])
            self.assertEqual(rc_dep, 0)
            plan = json.loads(dep_buf.getvalue())
            self.assertEqual(plan["hardware"]["backend"], "vulkan")
            self.assertIn("--backend", plan["planned_serve_args"])
            self.assertIn("vulkan", plan["planned_serve_args"])
            self.assertEqual(plan["planned_serve_env"].get("KAILLM_BACKEND"), "vulkan")
            self.assertIsNone(plan["planned_paths"].get("ple_path"))

            # 3. `write_launch_script` creates valid Windows run-kaillm.bat
            bat = deploy.write_launch_script(
                Path(tmp),
                r"C:\Users\El\AppData\Local\kaillm\venv\Scripts\kaillm.exe",
                plan["planned_serve_args"],
                plan["planned_serve_env"],
                model_label="Inkling 2 Mini Dondon Q3_K_M",
                is_windows=True,
            )
            self.assertEqual(bat.name, "run-kaillm.bat")
            bat_text = bat.read_text(encoding="utf-8")
            self.assertIn('set "PYTHONUTF8=1"', bat_text)
            self.assertIn('set "KAILLM_BACKEND=vulkan"', bat_text)
            self.assertIn("--backend vulkan", bat_text)

    def test_serve_vulkan_with_auto_adjust_recovers_from_oom_and_unknown_flag(self):
        calls: list[list[str]] = []

        class _FakeProc:
            def __init__(self, lines: list[str], rc: int):
                self.stdout = iter(lines)
                self._rc = rc

            def wait(self, timeout=None):
                return self._rc

            def poll(self):
                return self._rc

        def _fake_popen(cmd, **kwargs):
            calls.append(list(cmd))
            if len(calls) == 1:
                return _FakeProc(["error: invalid argument: --n-cpu-moe\n"], 1)
            if len(calls) == 2:
                return _FakeProc(["ggml_vulkan: OutOfDeviceMemory failed to allocate buffer\n"], 1)
            return _FakeProc(["main: HTTP server listening on 127.0.0.1:8000\n"], 0)

        init_cmd = [
            "llama-server.exe", "-m", "m.gguf", "-c", "32768", "-ngl", "99",
            "--n-cpu-moe", "12", "--flash-attn", "on", "--jinja",
        ]
        with mock.patch.object(vulkan_backend.subprocess, "Popen", side_effect=_fake_popen):
            rc = vulkan_backend.serve_vulkan_with_auto_adjust(init_cmd, {})
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)
        # Attempt 2 dropped --n-cpu-moe
        self.assertNotIn("--n-cpu-moe", calls[1])
        # Attempt 3 halved -c from 32768 -> 16384 after Vulkan OOM
        self.assertEqual(calls[2][calls[2].index("-c") + 1], "16384")


if __name__ == "__main__":
    unittest.main()
