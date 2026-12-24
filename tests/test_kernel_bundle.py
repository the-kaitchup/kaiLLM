# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for arch-tagged prebuilt CUDA kernel & `_C_gguf` release bundles."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaillm import gguf_extension as ge
from kaillm import kernel_bundle as kb
from kaillm import native_assets as na


class KernelBundleTests(unittest.TestCase):
    def test_discover_kernel_specs_finds_core_and_all_profiles(self):
        payload = ROOT / "runtime-source"
        core_sm89 = kb.discover_kernel_specs(payload, profile="core", capability="8.9")
        stems_sm89 = {s["stem"] for s in core_sm89}
        for must_have in (
            "gguf_mma_moe",
            "kaillm_exl3_cuda",
            "itq_kernels",
            "inkling_itq_moe_fast",
            "inkling_attn_cuda",
            "kai_gdn_deferred",
            "kai_verify_attn",
            "mtp_q4_0_moe",
        ):
            self.assertIn(must_have, stems_sm89)

        # Turing sm_75 must exclude sm_80+ MMA kernels (`gguf_mma_moe`, `mtp_q4_0_moe`)
        core_sm75 = kb.discover_kernel_specs(payload, profile="core", capability="7.5")
        stems_sm75 = {s["stem"] for s in core_sm75}
        self.assertNotIn("gguf_mma_moe", stems_sm75)
        self.assertNotIn("mtp_q4_0_moe", stems_sm75)
        self.assertIn("kaillm_exl3_cuda", stems_sm75)

        all_sm89 = kb.discover_kernel_specs(payload, profile="all", capability="8.9")
        self.assertGreater(len(all_sm89), len(core_sm89))

    def test_pack_inspect_hydrate_and_native_assets_resolve_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Create a realistic minimal runtime payload with 2 CUDA kernel sources + csrc
            payload = tmp / "payload"
            kern_dir = payload / "vllm_gguf_plugin" / "native" / "kernels"
            kern_dir.mkdir(parents=True)
            src_mma = kern_dir / "gguf_mma_moe.cu"
            src_exl = kern_dir / "exl3_cuda.cu"
            src_mma.write_text("// fake gguf mma kernel\n", encoding="utf-8")
            src_exl.write_text("// fake exl3 kernel\n", encoding="utf-8")

            csrc = payload / "vllm_gguf_plugin" / "csrc"
            csrc.mkdir(parents=True)
            (csrc / "torch_bindings.cpp").write_text("// fake c_gguf\n", encoding="utf-8")

            # Fake compiled native artifacts
            built = tmp / "built"
            built.mkdir()
            lib_mma = built / "gguf_mma_moe.so"
            lib_exl = built / "kaillm_exl3_cuda.so"
            lib_mma.write_bytes(b"\x7fELF-mma-sm89")
            lib_exl.write_bytes(b"\x7fELF-exl3-sm89")
            c_gguf_so = built / ge.EXTENSION
            c_gguf_so.write_bytes(b"\x7fELF-c-gguf-sm89")

            arch_89 = kb.architecture_identity_for_cap("8.9")
            contract_mma = kb.effective_contract_for_cap("sm80-gguf-mma-moe-v6", "8.9")
            contract_exl = kb.effective_contract_for_cap("kaillm-exl3-cuda-v4b", "8.9")

            bundle_path = tmp / "kaillm-kernels-linux-x86_64-sm_89.tar.gz"
            csrc_hash = ge.csrc_sha256(payload)
            packed = kb.pack_bundle_from_entries(
                bundle_path,
                capabilities=["8.9"],
                asset_files=[
                    {
                        "stem": "gguf_mma_moe",
                        "source_rel": "native/kernels/gguf_mma_moe.cu",
                        "source_sha256": na.digest(src_mma),
                        "contract": contract_mma,
                        "architecture": arch_89,
                        "library_path": lib_mma,
                        "identity": {"compiler_version": "nvcc 13.0", "platform": "linux"},
                    },
                    {
                        "stem": "kaillm_exl3_cuda",
                        "source_rel": "native/kernels/exl3_cuda.cu",
                        "source_sha256": na.digest(src_exl),
                        "contract": contract_exl,
                        "architecture": arch_89,
                        "library_path": lib_exl,
                        "identity": {"compiler_version": "nvcc 13.0", "platform": "linux"},
                    },
                ],
                c_gguf_entries=[
                    {
                        "capability": "8.9",
                        "extension_path": c_gguf_so,
                        "stamp": {
                            "schema": ge.SCHEMA,
                            "capability": "8.9",
                            "csrc_sha256": csrc_hash,
                            "torch": "2.9.0",
                            "ops": {op: True for op in ge.REQUIRED_OPS},
                        },
                    }
                ],
            )
            self.assertEqual(packed["asset_count"], 2)
            self.assertTrue(bundle_path.is_file())

            # Inspect validates checksums & lists stems
            info = kb.inspect_bundle(bundle_path)
            self.assertEqual(info["stems"], ["gguf_mma_moe", "kaillm_exl3_cuda"])

            # Hydrate into the payload (matching GPU cap 8.9)
            rep = kb.hydrate_bundle(bundle_path, payload=payload, capability="8.9", verify_torch=False, out=lambda _m: None)
            self.assertEqual(rep["hydrated_assets"], 2)
            self.assertEqual(rep["skipped_source_mismatch"], 0)
            self.assertTrue(rep["hydrated_c_gguf"])

            # Verify kaillm.native_assets.resolve finds BOTH hydrated kernels with exact SHA-256!
            manifest = payload / "runtime-native-cache" / "native-assets.json"
            res_mma = na.resolve(str(manifest), str(src_mma), contract_mma, "gguf_mma_moe", arch_89)
            self.assertIsNotNone(res_mma)
            assert res_mma is not None
            self.assertTrue(Path(res_mma["library"]).is_file())
            self.assertEqual(Path(res_mma["library"]).read_bytes(), b"\x7fELF-mma-sm89")

            res_exl = na.resolve(str(manifest), str(src_exl), contract_exl, "kaillm_exl3_cuda", arch_89)
            self.assertIsNotNone(res_exl)
            assert res_exl is not None
            self.assertEqual(Path(res_exl["library"]).read_bytes(), b"\x7fELF-exl3-sm89")

            # Verify hydrated _C_gguf satisfies gguf_extension.up_to_date()!
            self.assertTrue(ge.up_to_date("8.9", payload=payload, torch_version="2.9.0"))

            # Verify bundle_status reports hydrated assets cleanly
            st = kb.bundle_status("8.9", payload=payload)
            self.assertEqual(st["hydrated_for_gpu"], 2)
            self.assertIn(st["status"], ("active", "partial"))

            # Mutating one source skips ONLY that stale entry during re-hydration!
            src_exl.write_text("// modified kernel source!\n", encoding="utf-8")
            rep2 = kb.hydrate_bundle(bundle_path, payload=payload, capability="8.9", verify_torch=False, out=lambda _m: None)
            self.assertEqual(rep2["hydrated_assets"], 1)
            self.assertEqual(rep2["skipped_source_mismatch"], 1)

    def test_hydrate_rejects_path_traversal_and_platform_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            evil = tmp / "evil.tar.gz"
            payload = tmp / "payload"
            payload.mkdir()
            with tarfile.open(evil, "w:gz") as tf:
                f = tmp / "x.txt"
                f.write_text("bad", encoding="utf-8")
                tf.add(f, arcname="../escape.txt")
            with self.assertRaises(ValueError):
                kb.hydrate_bundle(evil, payload=payload, capability="8.9", out=lambda _m: None)

            other_os = "Windows" if platform.system() != "Windows" else "Linux"
            wrong_os_bundle = tmp / "wrong_os.tar.gz"
            kb.pack_bundle_from_entries(
                wrong_os_bundle,
                capabilities=["8.9"],
                asset_files=[],
                system_name=other_os,
            )
            with self.assertRaises(ValueError):
                kb.hydrate_bundle(wrong_os_bundle, payload=payload, capability="8.9", out=lambda _m: None)


if __name__ == "__main__":
    unittest.main()
