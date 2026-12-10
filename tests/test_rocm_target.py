# SPDX-License-Identifier: Apache-2.0
"""The gfx1100 (RDNA 3, ROCm) serving target: GPU discovery from the KFD topology, the catalog target and the
native-kernel architecture helpers. No GPU is needed."""
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "runtime-source")]
from kaillm import cli, gguf_extension
from vllm_gguf_plugin import serving_policy
from vllm_gguf_plugin.native import cuda_architecture, hip_toolchain, rocm

GIB = 1 << 30


def kfd_topology(root, gpus):
    """A KFD topology with a CPU node 0 and one GPU node per (gfx_target_version, VRAM bytes)."""
    cpu = root / "0"
    cpu.mkdir(parents=True)
    (cpu / "properties").write_text("cpu_cores_count 12\nsimd_count 0\ngfx_target_version 0\n")
    for index, (version, vram) in enumerate(gpus, 1):
        node = root / str(index)
        (node / "mem_banks/0").mkdir(parents=True)
        (node / "properties").write_text(
            f"cpu_cores_count 0\nsimd_count 192\nwave_front_size 32\ngfx_target_version {version}\n"
            f"device_id 29772\nunique_id 5785399871862110927\n")
        (node / "mem_banks/0/properties").write_text(f"heap_type 1\nsize_in_bytes {vram}\n")
    return root


class KfdDiscovery(unittest.TestCase):
    def test_target_names(self):
        self.assertEqual(rocm.target_name(110000), "gfx1100")
        self.assertEqual(rocm.target_name(110001), "gfx1101")
        self.assertEqual(rocm.target_name(120001), "gfx1201")
        self.assertEqual(rocm.target_name(90010), "gfx90a")

    def test_gpu_nodes_in_hip_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            topology = kfd_topology(Path(temporary), [(110000, 24 * GIB), (110001, 16 * GIB)])
            gpus = rocm.gpus(topology)
            self.assertEqual([g["target"] for g in gpus], ["gfx1100", "gfx1101"])
            self.assertEqual(gpus[0]["wave_size"], 32)
            self.assertEqual(gpus[0]["vram_bytes"], 24 * GIB)
            self.assertEqual(rocm.device_target(1, topology), "gfx1101")
            with self.assertRaisesRegex(ValueError, "does not exist"):
                rocm.device_target(2, topology)
            self.assertIsNone(rocm.device_target(0, Path(temporary) / "missing"))

    def test_capability_falls_back_to_rocm_without_the_cuda_driver(self):
        with patch.object(serving_policy.ctypes, "CDLL", side_effect=OSError("libcuda.so.1")), \
                patch.object(rocm, "device_target", return_value="gfx1100") as target:
            self.assertEqual(serving_policy.discover_capability(), "gfx1100")
            target.assert_called_once_with(0)
        with patch.object(serving_policy.ctypes, "CDLL", side_effect=OSError("libcuda.so.1")), \
                patch.object(rocm, "device_target", return_value=None):
            with self.assertRaises(OSError):
                serving_policy.discover_capability()

    def test_cli_inventory_without_nvidia_smi(self):
        with tempfile.TemporaryDirectory() as temporary:
            topology = kfd_topology(Path(temporary), [(110000, 25753026560)])
            with patch.object(cli.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")), \
                    patch.object(cli, "KFD_TOPOLOGY", topology):
                gpu = cli.query_gpu("0")
            self.assertEqual(gpu["compute_capability"], "gfx1100")
            self.assertEqual(gpu["total_memory_MiB"], 25753026560 >> 20)
            self.assertIn("gfx1100", gpu["name"])
            with self.assertRaisesRegex(ValueError, "does not exist"):
                cli.query_rocm_gpu("1", topology)
        with patch.object(cli.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")), \
                patch.object(cli, "KFD_TOPOLOGY", Path("/nonexistent/kfd")):
            with self.assertRaises(FileNotFoundError):
                cli.query_gpu("0")

    def test_nvidia_tools_without_an_nvidia_gpu(self):
        """The NVIDIA utilities or driver library installed on an AMD machine: they fail, and the AMD GPU answers."""
        failed = subprocess.CalledProcessError(9, ["nvidia-smi"])
        with tempfile.TemporaryDirectory() as temporary:
            topology = kfd_topology(Path(temporary), [(110000, 24 * GIB)])
            with patch.object(cli.subprocess, "run", side_effect=failed), patch.object(cli, "KFD_TOPOLOGY", topology):
                self.assertEqual(cli.query_gpu("0")["compute_capability"], "gfx1100")
                self.assertEqual(gguf_extension.gpu_capability("0"), "gfx1100")
                with self.assertRaises(subprocess.CalledProcessError):   # not an AMD device either: nvidia-smi's error
                    cli.query_gpu("3")
                self.assertIsNone(gguf_extension.gpu_capability("3"))
        with patch.object(cli.subprocess, "run", side_effect=failed), \
                patch.object(cli, "KFD_TOPOLOGY", Path("/nonexistent/kfd")):
            with self.assertRaises(subprocess.CalledProcessError):
                cli.query_gpu("0")
        no_device = SimpleNamespace(**{name: (lambda *arguments: 100) for name in (
            "cuInit", "cuCtxGetCurrent", "cuDeviceGet", "cuDeviceComputeCapability")})
        with patch.object(serving_policy.ctypes, "CDLL", return_value=no_device), \
                patch.object(rocm, "device_target", return_value="gfx1100"):
            self.assertEqual(serving_policy.discover_capability(), "gfx1100")
        with patch.object(serving_policy.ctypes, "CDLL", return_value=no_device), \
                patch.object(rocm, "device_target", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "cuInit failed: 100"):
                serving_policy.discover_capability()


class Gfx1100Target(unittest.TestCase):
    catalog = PROJECT / "runtime-source/deployment/serving-catalog.json"
    package = PROJECT / "runtime-source/vllm_gguf_plugin"

    def test_target_environment(self):
        inherited = {"ROCPROFILER_REGISTER_ENABLED": "1", "GPU_MAX_HW_QUEUES": "4", "VLLM_GGUF_BACKEND": "compact",
                     "HOME": "/home/user"}
        with patch.object(rocm, "verify_runtime", return_value={}) as receipt:
            selected = serving_policy.load_target(self.catalog, "gfx1100", self.package, inherited)
        receipt.assert_called_once_with(self.package.resolve().parent, "gfx1100")
        environment = selected["environment"]
        # rocprofiler-sdk's HIP API interception (loaded with PyTorch's ROCm wheels) corrupts host memory under
        # this runtime's decode graphs, so the target switches its registration off.
        self.assertEqual(environment["ROCPROFILER_REGISTER_ENABLED"], "0")
        # One hardware queue per process: with HIP's default (4) a decode step used two, and when the firmware placed
        # both on one CP pipe (it time-slices its queues) decode ran at 60 % of its speed.
        self.assertEqual(environment["GPU_MAX_HW_QUEUES"], "1")
        self.assertEqual(environment["VLLM_TARGET_DEVICE"], "rocm")
        self.assertNotIn("VLLM_GGUF_BACKEND", environment)  # compact GGUF needs an NVIDIA GPU
        self.assertEqual(environment["HOME"], "/home/user")
        self.assertIsNone(selected["conditional_adapter"])
        self.assertGreaterEqual(selected["verified_native_assets"], 2)

    def test_target_requires_the_installation_receipt(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(rocm.platform, "system", return_value="Linux"), \
                patch.object(rocm.platform, "machine", return_value="x86_64"):
            package = Path(temporary) / "vllm_gguf_plugin"
            package.mkdir()
            with self.assertRaisesRegex(ValueError, "ROCm runtime is not installed"):
                serving_policy.load_target(self.catalog, "gfx1100", package, {})

    def test_catalog_copies_match(self):
        self.assertEqual(self.catalog.read_bytes(), (self.package / "native/serving-catalog.json").read_bytes())

    def test_cli_accepts_the_target(self):
        args, _ = cli.parser().parse_known_args(["serve", "model.gguf", "--dry-run", "--compute-capability", "gfx1100"])
        self.assertEqual(args.compute_capability, "gfx1100")


class NativeArchitecture(unittest.TestCase):
    def test_rdna_targets(self):
        for target in ("gfx1100", "gfx1101", "gfx1151", "gfx1201"):
            self.assertTrue(cuda_architecture.is_rocm_target(target))
            self.assertEqual(cuda_architecture.parse_architecture(target), target)
        for target in ("gfx90a", "gfx942", "gfx1030", "8.6"):
            self.assertFalse(cuda_architecture.is_rocm_target(target))
        with self.assertRaises(ValueError):
            cuda_architecture.parse_architecture("gfx942")  # 64-lane wavefronts

    def test_worker_target_and_wavefronts(self):
        def device(name, warp, capability):
            return patch.object(cuda_architecture, "_rocm_properties", return_value=SimpleNamespace(
                gcnArchName=name, warp_size=warp, major=capability[0], minor=capability[1]))

        with device("gfx1100:sramecc-:xnack-", 32, (11, 0)), patch.dict("os.environ", {}, clear=True):
            self.assertEqual(cuda_architecture.device_architecture((11, 0)), "gfx1100")
            # a tensor on another GPU than the current one (the target is the current device's): no target
            self.assertIsNone(cuda_architecture.device_architecture((10, 3)))
        with device("gfx1201", 32, (12, 0)), patch.dict("os.environ", {}, clear=True):
            self.assertEqual(cuda_architecture.device_architecture((12, 0)), "gfx1201")  # not Blackwell's (12, 0)
        with device("gfx90a", 64, (9, 0)):
            self.assertIsNone(cuda_architecture.device_architecture((9, 0)))
        with device("gfx1100", 64, (11, 0)), self.assertRaisesRegex(RuntimeError, "32-lane wavefronts"):
            cuda_architecture.device_architecture((11, 0))
        with device("gfx1100", 32, (11, 0)):
            key = ("test", "validate-current-device")
            cuda_architecture.bind_library_architecture(key, "gfx1100")
            cuda_architecture.validate_library_device(key, (11, 0))
            with self.assertRaisesRegex(ValueError, "not the current device"):
                cuda_architecture.validate_library_device(key, (10, 3))

    def test_auto_target_without_a_context(self):
        """A process without a HIP context reads the KFD topology and creates none."""
        def fake_torch(initialized):
            def no_context(*arguments):
                raise AssertionError("auto discovery created a HIP context")
            cuda = SimpleNamespace(is_initialized=lambda: initialized, current_device=no_context,
                                   get_device_properties=no_context)
            return SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip="7.2.53211"))

        targets = {0: "gfx1100", 1: "gfx1201"}
        with patch.dict(sys.modules, {"torch": fake_torch(False)}), \
                patch.object(rocm, "device_target", side_effect=lambda index: targets[index]):
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(cuda_architecture._rocm_auto_target(), "gfx1100")
            with patch.dict("os.environ", {"HIP_VISIBLE_DEVICES": "1,0"}, clear=True):
                self.assertEqual(cuda_architecture._rocm_auto_target(), "gfx1201")
            with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "1"}, clear=True):
                self.assertEqual(cuda_architecture._rocm_auto_target(), "gfx1201")
            # ROCR_VISIBLE_DEVICES picks and orders the KFD GPUs that HIP numbers: still no HIP context
            with patch.dict("os.environ", {"ROCR_VISIBLE_DEVICES": "1"}, clear=True):
                self.assertEqual(cuda_architecture._rocm_auto_target(), "gfx1201")
            with patch.dict("os.environ", {"ROCR_VISIBLE_DEVICES": "1,0", "HIP_VISIBLE_DEVICES": "1"}, clear=True):
                self.assertEqual(cuda_architecture._rocm_auto_target(), "gfx1100")
        with patch.dict(sys.modules, {"torch": fake_torch(True)}), patch.dict("os.environ", {}, clear=True), \
                patch.object(cuda_architecture, "rocm_device_target", return_value="gfx1101") as current, \
                patch.object(rocm, "device_target", side_effect=AssertionError("a worker asks its device")):
            self.assertEqual(cuda_architecture._rocm_auto_target(), "gfx1101")
            current.assert_called_once_with()

    def test_hip_build_avoids_true16(self):
        self.assertIn("-real-true16", hip_toolchain.FLAGS)
        self.assertTrue((hip_toolchain.COMPAT / "hip_compat.cuh").is_file())
        for header in ("cuda_runtime.h", "cuda_fp16.h", "cuda_bf16.h", "cuda_fp8.h", "cooperative_groups.h"):
            self.assertIn('#include "hip_compat.cuh"', (hip_toolchain.COMPAT / header).read_text())


if __name__ == "__main__":
    unittest.main()
