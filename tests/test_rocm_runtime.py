# SPDX-License-Identifier: Apache-2.0
"""The ROCm installation (tools/install_rocm.py): the receipt of vLLM's x86-64 ROCm extensions and the pinned vLLM
provenance. No GPU is needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "runtime-source")]
import install_rocm as install
from vllm_gguf_plugin.native import rocm

X86_ELF = b"\x7fELF\x02\x01" + bytes(12) + b"\x3e\x00" + bytes(44)
ARM_ELF = b"\x7fELF\x02\x01" + bytes(12) + b"\xb7\x00" + bytes(44)


class RocmRuntime(unittest.TestCase):
    @staticmethod
    def put(root, rel, data):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def native_tree(self, root, target="gfx1100"):
        names = [rocm.CORE + "/" + n + ".abi3.so" for n in (*rocm.COMPONENTS, "_C_stable_libtorch")]
        hashes = {n: rocm.digest(self.put(root, n, X86_ELF)) for n in names}
        value = {"target": target, "vllm_commit": rocm.CORE_COMMIT, "torch_hip": "7.2.53211",
                 "native_sha256": hashes}
        self.put(root, rocm.RECEIPT, json.dumps(value).encode())
        return value

    def test_receipt_identifies_the_native_build(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rocm.platform, "system", return_value="Linux"), \
                patch.object(rocm.platform, "machine", return_value="x86_64"):
            root = Path(tmp)
            expected = self.native_tree(root)
            self.assertEqual(rocm.verify_runtime(root, "gfx1100"), expected)
            with self.assertRaisesRegex(ValueError, "gfx1101 vLLM ABI"):
                rocm.verify_runtime(root, "gfx1101")
            (root / rocm.CORE / "_rocm_C.abi3.so").write_bytes(ARM_ELF)
            with self.assertRaisesRegex(ValueError, "x86-64 ELF"):
                rocm.verify_runtime(root, "gfx1100")
            self.native_tree(root)
            self.put(root, rocm.CORE + "/extra.abi3.so", X86_ELF)
            with self.assertRaisesRegex(ValueError, "inventory changed"):
                rocm.verify_runtime(root, "gfx1100")
            (root / rocm.CORE / "_rocm_C.abi3.so").unlink()
            with self.assertRaisesRegex(ValueError, "does not contain _rocm_C"):
                rocm.verify_runtime(root, "gfx1100")
            with patch.object(rocm.platform, "machine", return_value="aarch64"), \
                    self.assertRaisesRegex(ValueError, "x86-64"):
                rocm.verify_runtime(root, "gfx1100")

    def test_native_core_copies_only_x86_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            core, root = Path(tmp) / "vllm", Path(tmp) / "root"
            self.put(core, "_C.abi3.so", X86_ELF)
            self.put(core, "worker/helper.py", b"# python stays with the release snapshot")
            install.copy_native_core(core, root)
            self.assertTrue((root / rocm.CORE / "_C.abi3.so").is_file())
            self.assertFalse((root / rocm.CORE / "worker/helper.py").exists())
            self.put(core, "_rocm_C.abi3.so", ARM_ELF)
            with self.assertRaisesRegex(ValueError, "x86-64 vLLM extension"):
                install.copy_native_core(core, Path(tmp) / "other")

    def test_editable_source_build_provenance(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(install.metadata, "distribution") as dist, \
                patch.object(install.importlib.util, "find_spec") as spec:
            core = Path(tmp) / "vllm"
            core.mkdir()
            spec.return_value.submodule_search_locations = [str(core)]
            dist.return_value.version = "0.1.dev1+gf3871c3cb.rocm72"
            dist.return_value.read_text.return_value = '{"url": "file:///src/vllm", "dir_info": {"editable": true}}'
            self.assertEqual(install.native_core(), (core.resolve(), dist.return_value.version))
            (core / "_version.py").write_text("commit_id: str | None\n__commit_id__ = commit_id = 'g111111111'\n")
            with self.assertRaisesRegex(ValueError, "ROCm vLLM build at commit"):
                install.native_core()


if __name__ == "__main__":
    unittest.main()
