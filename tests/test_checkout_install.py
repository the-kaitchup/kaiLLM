# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from unittest.mock import patch
import venv

from kaillm.install_native_runtime import write_launcher

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tools"))
import install_checkout
import install_release
sys.path.pop(0)


class CheckoutInstallTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / "checkout"
        self.launcher = self.root / "bin/kaillm"
        self.previous = self.root / "rc6/venv/bin/kaillm"
        self.previous.parent.mkdir(parents=True)
        self.previous.write_text("#!/bin/sh\nprintf '%s\\n' previous\n")
        self.previous.chmod(0o755)
        (self.root / "rc6/.kaillm-installation").write_text("kaiLLM rc6\n")
        write_launcher(self.launcher, self.previous)
        environment = patch.dict(os.environ, {"KAILLM_BIN_DIR": str(self.launcher.parent)})
        environment.start()
        self.addCleanup(environment.stop)
        self.calls = []
        # The GGUF extension step runs with the installed interpreter on a GPU machine (tests/test_gguf_extension.py).
        self.extension_builds = []
        extension = patch.object(install_checkout, "build_gguf_extension",
                                 side_effect=lambda python, log: self.extension_builds.append((python, log)))
        extension.start()
        self.addCleanup(extension.stop)
        self.mma_prebuilds = []
        mma = patch.object(install_checkout, "prebuild_gguf_mma",
                           side_effect=lambda python, log: self.mma_prebuilds.append((python, log)))
        mma.start()
        self.addCleanup(mma.stop)
        self.fi_installs = []
        fi = patch.object(install_checkout, "install_flashinfer_cache",
                          side_effect=lambda python, log: self.fi_installs.append((python, log)))
        fi.start()
        self.addCleanup(fi.stop)

    def pinned_dependencies(self, *, archive, prefix, bin_dir):
        """Create an offline, standard-library substitute for the pinned venv."""
        self.assertEqual(archive, self.root / "release.tar.gz")
        self.assertEqual(bin_dir.parent, self.base)
        self.assertNotEqual(bin_dir, self.launcher.parent)
        self.assertTrue((prefix / install_checkout.OWNER).is_file())
        self.calls.append(prefix)
        interpreter = prefix / "venv/bin/python"
        if not interpreter.exists():
            venv.EnvBuilder(with_pip=False, symlinks=True).create(prefix / "venv")
        purelib = sysconfig.get_path("purelib", scheme="venv", vars={"base": str(prefix / "venv")})
        package = Path(purelib) / "kaillm"
        core = package / "_runtime/compatible-vllm/core/vllm"
        core.mkdir(parents=True, exist_ok=True)
        (core / "forward_context.py").write_text("# pinned base\n")
        (core / "__pycache__").mkdir(exist_ok=True)
        (core / "__pycache__/forward_context.fake.pyc").write_bytes(b"stale bytecode")
        (core / "pinned-native-base.so").write_bytes(b"pinned base")
        entrypoint = interpreter.with_name("kaillm")
        entrypoint.write_text(f"#!{interpreter}\nfrom kaillm.cli import main\nraise SystemExit(main())\n")
        entrypoint.chmod(0o755)
        write_launcher(bin_dir / "kaillm", entrypoint)

    def install(self):
        return install_checkout.install(archive=self.root / "release.tar.gz", prefix=self.base)

    def test_wires_checked_out_cli_and_runtime_over_the_pinned_base(self):
        with patch.object(install_checkout, "install_release", self.pinned_dependencies):
            launcher, revision = self.install()
            self.assertEqual(self.install(), (launcher, revision))
        self.assertEqual(launcher, self.launcher)
        self.assertEqual(self.calls, [self.base / revision])
        interpreter = self.calls[0] / "venv/bin/python"
        package = install_checkout.installed_package(self.calls[0], interpreter)
        self.assertEqual((package / "cli.py").read_bytes(), (PROJECT / "kaillm/cli.py").read_bytes())
        core = package / "_runtime/compatible-vllm/core/vllm"
        source = PROJECT / "runtime-source/vllm-overrides/vllm/forward_context.py"
        self.assertEqual((core / "forward_context.py").read_bytes(), source.read_bytes())
        self.assertEqual((core / "pinned-native-base.so").read_bytes(), b"pinned base")
        self.assertFalse((core / "__pycache__/forward_context.fake.pyc").exists())
        version = subprocess.check_output([launcher, "--version"], text=True).strip()
        self.assertTrue(version.endswith(f"(checkout {revision[:12]})"), version)
        # once per run, with the installed interpreter, also when the prefix is already complete
        self.assertEqual(self.extension_builds, [(interpreter, self.calls[0] / "gguf-extension-build.log")] * 2)
        self.assertEqual(self.mma_prebuilds, [(interpreter, self.calls[0] / "gguf-mma-prebuild.log")] * 2)

    def test_prunes_owned_stale_checkouts_only_after_publish_and_respects_opt_out(self):
        old_owned = self.base / ("a" * 64)
        (old_owned / "venv").mkdir(parents=True)
        (old_owned / install_checkout.OWNER).write_text("a" * 64 + "\n")
        (old_owned / "venv/dummy.bin").write_bytes(b"x" * 2048)

        unmanaged_hex = self.base / ("b" * 64)
        unmanaged_hex.mkdir(parents=True)
        (unmanaged_hex / "keep.txt").write_text("not owned\n")

        wrong_marker = self.base / ("c" * 64)
        wrong_marker.mkdir(parents=True)
        (wrong_marker / install_checkout.OWNER).write_text("d" * 64 + "\n")

        non_hex = self.base / "custom-dir"
        non_hex.mkdir(parents=True)

        # Failed validate() must NOT prune old owned checkouts.
        with patch.object(install_checkout, "install_release", self.pinned_dependencies):
            with patch.object(install_checkout, "validate", side_effect=OSError("boom")):
                with self.assertRaisesRegex(OSError, "boom"):
                    self.install()
        self.assertTrue(old_owned.is_dir())

        # Opt-out env var preserves old owned checkouts even after successful publish.
        with (
            patch.dict(os.environ, {"KAILLM_KEEP_OLD_CHECKOUTS": "1"}),
            patch.object(install_checkout, "install_release", self.pinned_dependencies),
        ):
            _, revision = self.install()
        self.assertTrue(old_owned.is_dir())
        self.assertTrue((self.base / revision).is_dir())

        # Default successful install prunes ONLY old owned 64-hex checkouts.
        with patch.object(install_checkout, "install_release", self.pinned_dependencies):
            _, revision = self.install()
        self.assertFalse(old_owned.exists())
        self.assertTrue((self.base / revision).is_dir())
        self.assertTrue(unmanaged_hex.is_dir())
        self.assertTrue(wrong_marker.is_dir())
        self.assertTrue(non_hex.is_dir())

    def test_failed_smoke_keeps_previous_launcher_and_retries_in_place(self):
        with patch.object(install_checkout, "install_release", self.pinned_dependencies):
            with patch.object(install_checkout, "validate", side_effect=OSError("offline smoke failure")):
                with self.assertRaisesRegex(OSError, "offline smoke failure"):
                    self.install()
            self.assertEqual(subprocess.check_output([self.launcher], text=True).strip(), "previous")
            self.assertFalse((self.calls[0] / install_checkout.READY).exists())
            launcher, revision = self.install()
        self.assertEqual(self.calls, [self.base / revision] * 2)
        self.assertIn(str(self.base / revision), launcher.read_text())

    def test_refuses_to_install_over_an_unmanaged_prefix(self):
        revision, _ = install_checkout.checkout_files(PROJECT)
        prefix = self.base / revision
        prefix.mkdir(parents=True)
        (prefix / ".kaillm-installation").write_text("kaiLLM rc6\n")
        with patch.object(install_checkout, "install_release") as pinned:
            with self.assertRaisesRegex(ValueError, "unmanaged directory"):
                self.install()
            pinned.assert_not_called()
        self.assertEqual(self.launcher.read_text().splitlines()[-1], f'exec {self.previous} "$@"')

    def test_checks_the_source_lock_before_installing_dependencies(self):
        source = self.root / "project/runtime-source"
        source.mkdir(parents=True)
        (source.parent / "release.json").write_bytes((PROJECT / "release.json").read_bytes())
        (source / "changed.py").write_bytes(b"changed")
        (source / "source-lock.json").write_text(json.dumps({"source_files": {"changed.py": "a" * 64}}))
        with patch.object(install_checkout, "install_release") as pinned:
            with self.assertRaisesRegex(ValueError, "Source hash does not match"):
                install_checkout.install(project=source.parent, prefix=self.base)
            pinned.assert_not_called()

    def test_pinned_installer_honors_the_private_cache_and_launcher_paths(self):
        archive = self.root / "fixture.tar.gz"
        archive.write_bytes(b"offline fixture")
        record = {"directory": "release", "sha256": install_release.sha256(archive)}
        cache = self.root / "cache"
        with (
            patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache)}),
            patch.object(install_release, "release_metadata", return_value=record),
            patch.object(install_release, "extract_release", return_value=self.root / "unpacked") as extract,
            patch.object(install_release.subprocess, "run") as run,
        ):
            install_release.install(archive=archive, prefix=self.base, bin_dir=self.root / "private-bin")
        self.assertTrue(extract.call_args.args[1].is_relative_to(cache / "kaillm"))
        self.assertEqual(run.call_args.kwargs["env"]["KAILLM_BIN_DIR"], str(self.root / "private-bin"))


class PruneStalePrefixesTests(unittest.TestCase):
    """Cross-architecture unit tests for `prune_stale_prefixes` (runs on both x86_64 and aarch64)."""

    def test_prunes_only_owned_superseded_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            keep = "1" * 64
            stale = "2" * 64
            unmanaged = "3" * 64
            mismatch = "4" * 64
            for rev, marker in ((keep, keep), (stale, stale), (mismatch, "9" * 64)):
                d = base / rev
                d.mkdir()
                (d / install_checkout.OWNER).write_text(marker + "\n")
                (d / "payload.bin").write_bytes(b"0" * 4096)
            (base / unmanaged).mkdir()
            (base / "unrelated").mkdir()
            sym = base / ("5" * 64)
            sym.symlink_to(base / "unrelated")

            lines = []
            with patch.dict(os.environ, {"KAILLM_KEEP_OLD_CHECKOUTS": "1"}):
                self.assertEqual(install_checkout.prune_stale_prefixes(base, keep, out=lines.append), [])
            self.assertTrue((base / stale).is_dir())

            env = {k: v for k, v in os.environ.items() if k != "KAILLM_KEEP_OLD_CHECKOUTS"}
            with patch.dict(os.environ, env, clear=True):
                removed = install_checkout.prune_stale_prefixes(base, keep, out=lines.append)
            self.assertEqual(removed, [base / stale])
            self.assertFalse((base / stale).exists())
            self.assertTrue((base / keep).is_dir())
            self.assertTrue((base / unmanaged).is_dir())
            self.assertTrue((base / mismatch).is_dir())
            self.assertTrue((base / "unrelated").is_dir())
            self.assertTrue(sym.is_symlink())
            self.assertTrue(any("Pruned 1 old checkout environment" in ln for ln in lines), lines)


if __name__ == "__main__":
    unittest.main()
