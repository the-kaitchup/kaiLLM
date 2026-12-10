# SPDX-License-Identifier: Apache-2.0
"""Build kaiLLM's native CUDA kernel sources for AMD GPUs with hipcc (ROCm).

The sources compile unchanged (their SHA-256 also identifies the shipped CUDA binaries): native/kernels/hip/ comes
first on the include path, so <cuda_runtime.h> and the other CUDA headers they include resolve to
native/kernels/hip/hip_compat.cuh (CUDA names, intrinsics and the "no CUDA compute capability" rule that keeps
NVIDIA-only paths off).  Libraries are cached like the CUDA builds, keyed by the source, the compatibility headers,
the compiler and the gfx target; building needs no GPU.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

COMPAT = Path(__file__).parent / "kernels/hip"
# No 16-bit register halves on gfx11: LLVM 21 (Ubuntu's ROCm 7.1 hipcc) at -O2+ writes the high half of a register
# while a 16-bit load into its low half is still in flight (true16 treats v.l / v.h as separate registers; the
# hardware does not), which gives wrong results that change from run to run (the GGUF Q6_K MMVQ: 27-41 % error,
# 6e-3 with this flag).  The flag selects the long-standing 32-bit-register code generation.
TRUE16_OFF = ("-Xclang", "-target-feature", "-Xclang", "-real-true16")
# -Wno-unused-*: the kernels ignore the status of a few runtime calls whose HIP declarations are [[nodiscard]].
# ITQ_NORM_DIV=1: itq_kernels' RMS-norm mean uses __fdividef (div.approx) where CUDA uses div.full.f32, which has no
# AMD counterpart; __fdividef is the closest approximate division.
FLAGS = ("-x", "hip", "-O3", "-std=c++17", "-shared", "-fPIC", "-Wno-unused-value", "-Wno-unused-result",
         "-DITQ_NORM_DIV=1", *TRUE16_OFF)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_QUOTED_INCLUDE = re.compile(r'\s*#\s*include\s*"([^"]+)"')


def _included_sha256(source, seen=None, root=None):
    """SHA-256 of every file next to `source` that it includes with quotes, directly or through such a file, keyed by
    its path relative to the top source's directory (for the flat kernel directory: the file name)."""
    seen = {} if seen is None else seen
    root = Path(source).parent if root is None else root
    for line in Path(source).read_text(errors="replace").splitlines():
        match = _QUOTED_INCLUDE.match(line)
        if match:
            path = Path(source).parent / match.group(1)
            if path.is_file():
                try:
                    key = str(path.resolve().relative_to(Path(root).resolve()))
                except ValueError:
                    key = str(path.resolve())
                if key not in seen:
                    seen[key] = _sha256(path)
                    _included_sha256(path, seen, root)
    return dict(sorted(seen.items()))


def _compat_sha256():
    digest = hashlib.sha256()
    for path in sorted(COMPAT.iterdir()):
        if path.is_file():
            digest.update(path.name.encode() + b"\0" + bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


@lru_cache(maxsize=1)
def hipcc():
    """hipcc from ROCM_PATH / HIP_PATH, then PATH, then /opt/rocm."""
    for variable in ("ROCM_PATH", "HIP_PATH"):
        if os.getenv(variable):
            candidate = Path(os.environ[variable]) / "bin/hipcc"
            if candidate.is_file():
                return str(candidate)
    found = shutil.which("hipcc")
    if found:
        return found
    candidate = Path("/opt/rocm/bin/hipcc")
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError("kaiLLM's native kernels on ROCm need hipcc (set ROCM_PATH)")


@lru_cache(maxsize=1)
def hipcc_version():
    return subprocess.check_output([hipcc(), "--version"], text=True, stderr=subprocess.STDOUT).strip()


def build_hip_library(source, contract, stem, target, extra_flags=()):
    """Compile `source` into lib<stem>.so for `target` (architecture_identity of a gfx target); returns the identity."""
    source = Path(source)
    compiler = hipcc()
    extra_flags = (*extra_flags, *os.getenv("KAILLM_HIP_FLAGS", "").split())   # e.g. -mcumode, for tuning
    identity = dict(
        contract=contract.replace("sm86-", target["target"] + "-", 1),
        architecture=target,
        source_sha256=_sha256(source),
        compat_sha256=_compat_sha256(),
        compiler=str(Path(compiler).resolve()),
        compiler_version=hipcc_version(),
        flags=list(FLAGS) + list(extra_flags),
    )
    included = _included_sha256(source)
    if included:   # e.g. a translation unit that includes another kernel source
        identity["included_sha256"] = included
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    cache = root / "vllm_gguf_plugin/hip" / key
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f"lib{stem}.so"
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = cache / f".library-{os.getpid()}.so"
            command = [compiler, *FLAGS, *extra_flags, target["offload_arch"], "-I", str(COMPAT),
                       "-I", str(source.parent), str(source), "-o", str(temporary)]
            with (cache / "build.log").open("w") as log:
                log.write(" ".join(command) + "\n")
                log.flush()
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"HIP build of {source.name} failed; see {cache / 'build.log'}")
            temporary.replace(library)
        identity.update(library=str(library), library_sha256=_sha256(library))
        (cache / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    return identity
