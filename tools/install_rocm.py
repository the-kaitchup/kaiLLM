# SPDX-License-Identifier: Apache-2.0
"""Assemble kaiLLM serving for AMD RDNA 3 GPUs (gfx1100) from pinned kaiLLM Python and a ROCm vLLM installation.

Run it with the CPython 3.12 interpreter of an environment that holds ROCm PyTorch and vLLM built for the GPU at
the pinned commit (docs/rocm.md). Like the DGX Spark installer, it takes the portable Python of the pinned release,
the environment's own vLLM extensions and the locked runtime sources, and records the native build in a receipt
that the launcher verifies. kaiLLM's native kernels are compiled for the GPU with hipcc when first used; the GGUF
extension is built here.
"""
import argparse
import ast
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

from install_release import download, release_metadata, sha256
from install_spark import frozen_sources, locked_source

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "runtime-source"
sys.path.insert(0, str(SOURCE))
from vllm_gguf_plugin.native import rocm


def native_core():
    """The environment's vLLM package directory and version; the build must come from the pinned commit."""
    distribution = metadata.distribution("vllm")
    spec = importlib.util.find_spec("vllm")  # also finds editable source builds, without importing vLLM
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM is not importable from this interpreter")
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    version_module = root / "_version.py"
    tree = ast.parse(version_module.read_text() if version_module.is_file() else "")
    commits = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "commit_id" for t in node.targets)
               and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)]
    origin = json.loads(distribution.read_text("direct_url.json") or "{}").get("vcs_info", {})
    if origin.get("vcs") == "git" and origin.get("commit_id"):
        commits.append(origin["commit_id"])
    wheel_commit = re.search(r"(?:[+.])g([0-9a-f]{9,40})(?:[.+]|$)", distribution.version)
    if wheel_commit:
        commits.append(wheel_commit.group(1))
    if not commits or not all(c.removeprefix("g").startswith(rocm.CORE_COMMIT) for c in commits):
        raise ValueError("Install the ROCm vLLM build at commit " + rocm.CORE_COMMIT + " (docs/rocm.md)")
    return root, distribution.version


def copy_native_core(core, root):
    dest = root / rocm.CORE
    for p in core.rglob("*.so*"):
        if p.is_file():
            if not rocm.x86_elf(p):
                raise ValueError("Expected an x86-64 vLLM extension: " + str(p))
            target = dest / p.relative_to(core)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
    libs = core.parent / "vllm.libs"
    if libs.is_dir():
        shutil.copytree(libs, dest.parent / libs.name)


def install(prefix, archive=None, device="0"):
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise ValueError("Run the ROCm installer with native Linux x86-64 Python")
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Use the CPython 3.12 environment containing ROCm PyTorch and vLLM")
    target = rocm.device_target(int(device))
    if target not in rocm.TARGETS:
        raise ValueError(f"Supported AMD GPUs: {', '.join(rocm.TARGETS)} (found {target or 'none'})")
    core, version = native_core()
    import torch
    if not torch.version.hip:
        raise ValueError("Install ROCm PyTorch in the vLLM environment")
    prefix = prefix.expanduser().absolute()
    source_lock = sha256(SOURCE / "source-lock.json")
    if prefix.exists():
        root = prefix / "kaillm/_runtime"
        stamp = root / "benchmark-source.sha256"
        if stamp.is_file() and stamp.read_text().strip() == source_lock:
            receipt = rocm.verify_runtime(root, target)
            if ((prefix / "bin/kaillm").is_file() and receipt["python"] == sys.executable
                    and receipt["torch_version"] == torch.__version__ and receipt["vllm_version"] == version):
                return prefix / "bin/kaillm"
        raise ValueError("Choose a new installation prefix for this source and interpreter")
    release = release_metadata(PROJECT / "release.json")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kaillm-rocm-", dir=prefix.parent) as tmp:
        work = Path(tmp)
        staged = work / "installation"
        public = staged / "kaillm"
        public.mkdir(parents=True)
        for p in (PROJECT / "kaillm").glob("*.py"):
            shutil.copy2(p, public / p.name)
        root = public / "_runtime"
        if archive is None:
            archive = work / "release.tar.gz"
            download(release["url"], archive)
        frozen_sources(archive, work, root, release)
        copy_native_core(core, root)
        locked_source(root)
        # humming's kernels are CUDA programs (the package imports cuda.bindings): left in an AMD installation, vLLM's
        # probe of it logs a failed import at every start, and nothing here can run it.
        for path in (root / "third-party").glob("humming*"):
            shutil.rmtree(path)
        # The runtime child runs with a clean PYTHONPATH, including its own copy of the pure-Python native asset
        # lookup for source-built ITQ.
        helper = root / "kaillm"
        helper.mkdir()
        for n in ("__init__.py", "native_assets.py"):
            shutil.copy2(public / n, helper / n)
        cache = root / "runtime-native-cache"
        cache.mkdir()
        (cache / "native-assets.json").write_text(json.dumps({"schema": "kaillm-frozen-native-assets-v1",
                                                              "assets": []}) + "\n")
        files = rocm.native_files(root)
        receipt = {"target": target, "vllm_commit": rocm.CORE_COMMIT, "vllm_version": version,
                   "torch_version": torch.__version__, "torch_hip": torch.version.hip, "python": sys.executable,
                   "frozen_source_sha256": release["sha256"],
                   "native_sha256": {n: sha256(root / n) for n in files}}
        (root / rocm.RECEIPT).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        rocm.verify_runtime(root, target)
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", ROCPROFILER_REGISTER_ENABLED="0")
        # The GGUF extension for this GPU (hipcc); without it, decoding uses Triton fallbacks.
        environment["PYTHONPATH"] = str(staged)
        subprocess.run([sys.executable, "-c", "import sys; from kaillm.gguf_extension import build; "
                        f"sys.exit(build(payload={str(root)!r}, device={device!r}))"],
                       cwd=work, env=environment, check=False)
        # Prove the ROCm Torch/vLLM imports in the assembled environment.
        environment["PYTHONPATH"] = os.pathsep.join(
            str(root / p) for p in (".", "compatible-vllm/core", "gguf-reader", "third-party"))
        subprocess.run([sys.executable, "-c", "import torch; assert torch.version.hip; "
                        "import vllm._C, vllm._rocm_C, vllm._moe_C_stable_libtorch, vllm.cumem_allocator; "
                        "from vllm.engine.arg_utils import EngineArgs; from vllm_gguf_plugin import register"],
                       cwd=work, env=environment, check=True)
        command = staged / "bin/kaillm"
        command.parent.mkdir()
        entry = ("import sys; sys.path.insert(0, " + repr(str(prefix)) + "); from kaillm.cli import main; "
                 "sys.exit(main())")
        command.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + " -c " + shlex.quote(entry) + ' "$@"\n')
        command.chmod(0o755)
        staged.rename(prefix)
    return prefix / "bin/kaillm"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prefix", type=Path, default=Path.home() / ".local/share/kaillm/rocm")
    parser.add_argument("--archive", type=Path,
                        help="Use a local, checksum-pinned release archive as the Python source")
    parser.add_argument("--device", default="0", help="The AMD GPU to check (logical HIP device)")
    args = parser.parse_args()
    print(install(args.prefix, args.archive, args.device))
