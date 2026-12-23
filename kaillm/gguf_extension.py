# SPDX-License-Identifier: Apache-2.0
"""Build the GGUF CUDA extension (vllm_gguf_plugin._C_gguf) for RTX 30-series GPUs during installation.

The release payload has no _C_gguf. On compute capability 8.6, the Inkling IQ prefill workspace (ggml_iq_codes) and
the MoE decode kernels (ggml_moe_a8_vec) live in it. Without it, kaiLLM runs Triton fallbacks: on an RTX 3060,
Dondon Q2_K_XXS decodes at 15 instead of 58 tok/s at batch 1.

The checkout installer runs `python -m kaillm.gguf_extension build` with the installed interpreter. The recipe is
tests/gpu/build_c_gguf.sh: the runtime's csrc, nvcc from the nvidia/cu13 wheel, and TORCH_CUDA_ARCH_LIST set to the
GPU's compute capability. Two portability fixes apply:
- host-compiler flags that the C++ compiler rejects are dropped from Python's build configuration (uv's clang-built
  CPython adds -fdebug-default-version=4, which g++ refuses);
- nvcc gets the runtime's CUDA header selection (vllm_gguf_plugin/native/cuda_toolchain.py), a patched overlay when
  the C library declares rsqrt / rsqrtf differently from CUDA 13.0 (glibc 2.43).
Any failure leaves the Triton paths in place and never fails the installation.
"""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time

from ._platform import IS_WINDOWS, cache_root, extension_name, find_nvcc

EXTENSION = extension_name("_C_gguf")
STAMP = "_C_gguf.build.json"
REQUIRED_OPS = ("ggml_iq_codes", "ggml_moe_a8_vec")
SOURCES = ("vllm_gguf_plugin/csrc/torch_bindings.cpp", "vllm_gguf_plugin/csrc/gguf/gguf_kernel.cu")
SCHEMA = 1
FALLBACK = "decode uses Triton fallbacks"
WARNED = 3          # exit status of a build that failed and already printed its warning
FLAG_CONFIG_VARS = ("CFLAGS", "CCSHARED", "LDSHARED", "LDCXXSHARED", "LDFLAGS")
REJECTED = (
    re.compile(r"unrecognized (?:command[- ]line )?option ['\"`‘]([^'\"`’]+)['\"`’]"),
    re.compile(r"unknown argument: ['\"`‘]([^'\"`’]+)['\"`’]"),
)

SETUP = """\
import json
import sys
import sysconfig

import setuptools._distutils.sysconfig as distutils_sysconfig

DROP = set(json.loads({drop!r}))
# Python's build configuration can carry flags of the compiler that built Python (clang); the host compiler refuses
# them, so they leave every configuration variable that reaches a compile or link command.
for variables in (sysconfig.get_config_vars(), distutils_sysconfig.get_config_vars()):
    for key, value in list(variables.items()):
        if isinstance(value, str) and DROP.intersection(value.split()):
            variables[key] = " ".join(token for token in value.split() if token not in DROP)

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(name="c_gguf", ext_modules=[CUDAExtension(
    name="vllm_gguf_plugin._C_gguf",
    sources={sources!r},
    include_dirs=["vllm_gguf_plugin/csrc", "vllm_gguf_plugin/csrc/gguf"], py_limited_api=(sys.platform != "win32"),
    extra_compile_args={{"cxx": ["/O2", "/std:c++17"] if sys.platform == "win32" else ["-O3", "-std=c++17"],
                        "nvcc": ["-O3", "-std=c++17", "--use_fast_math", "-DUSE_CUDA"]}})],
    cmdclass={{"build_ext": BuildExtension}})
"""

VERIFY = """\
import json
import os
import sys

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    for key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(key)
        if val and os.path.isdir(os.path.join(val, "bin")):
            os.add_dll_directory(os.path.join(val, "bin"))

sys.path.insert(0, sys.argv[1])
import torch
import vllm_gguf_plugin._C_gguf as extension

namespace = torch.ops._C_gguf
print(json.dumps({"module": extension.__file__, "ops": {op: hasattr(namespace, op) for op in sys.argv[2:]}}))
"""

PREBUILD_MMA_WORKER = """\
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from vllm_gguf_plugin.quantization.yaqa_cuda import build_cuda_library

source = Path(sys.argv[2])
contract = sys.argv[3]
stem = sys.argv[4]
arch = sys.argv[5]
wall0 = time.time()
t0 = time.monotonic()
ident = build_cuda_library(source, contract, stem, architecture=arch)
elapsed = round(time.monotonic() - t0, 2)
lib_path = Path(ident["library"])
build_log = lib_path.parent / "build.log"
cached = (not build_log.is_file()) or (build_log.stat().st_mtime < wall0 - 0.05)
print(json.dumps({"library": str(lib_path), "library_sha256": ident.get("library_sha256", ""), "seconds": elapsed, "cached": cached}))
"""

MMA_SUPPORTED_CAPS = frozenset(((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1)))


def payload_root():
    return Path(__file__).resolve().parent / "_runtime"


def plugin_directory(payload=None):
    return Path(payload or payload_root()) / "vllm_gguf_plugin"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def csrc_sha256(payload=None):
    """One hash over the extension sources: the relative path and content of every file under csrc."""
    root = plugin_directory(payload) / "csrc"
    files = sorted(path for path in root.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(root).as_posix()}\0{file_sha256(path)}\n".encode())
    return digest.hexdigest()


def venv_cuda_home(purelib=None):
    """The CUDA 13 toolkit of the installed nvidia wheels (or system CUDA on Windows), or None when nvcc is missing."""
    exe = "nvcc.exe" if IS_WINDOWS else "nvcc"
    home = Path(purelib or sysconfig.get_paths()["purelib"]) / "nvidia/cu13"
    nvcc = home / "bin" / exe
    if nvcc.is_file() and (IS_WINDOWS or os.access(nvcc, os.X_OK)):
        return home
    if IS_WINDOWS:
        found = find_nvcc()
        if found:
            return Path(found).resolve().parents[1]
    return None


def gpu_capability(device="0"):
    """Compute capability from KAILLM_CUDA_CAPABILITY (for GPU-less builds) or nvidia-smi."""
    override = os.environ.get("KAILLM_CUDA_CAPABILITY", "").strip()
    if override:
        return override
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", device],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    values = {line.strip() for line in completed.stdout.splitlines() if line.strip()}
    return values.pop() if len(values) == 1 else None


def target_environment(capability, payload=None):
    """The serving catalog's environment for this compute capability, or None when the catalog has no such target."""
    try:
        catalog = json.loads((Path(payload or payload_root()) / "deployment/serving-catalog.json").read_text())
        target = catalog["targets"][capability]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return target.get("environment", {})


PORTABLE_CUDA_EXTENSION_CAPS = frozenset(("8.0", "8.9"))


def wanted(capability, payload=None):
    """True for targets that load the extension: catalog targets that do not set VLLM_GGUF_USE_CUDA=0 (7.5, 8.6)
    plus portable Ampere/Ada targets (8.0, 8.9 — e.g. A100, RTX 4060/4070/4080/4090) where _C_gguf provides native
    CUDA dp4a dense & MoE decode kernels; 12.0 and 12.1 use their own native kernels."""
    if capability is None:
        return False
    environment = target_environment(capability, payload)
    if environment is None:
        return capability in PORTABLE_CUDA_EXTENSION_CAPS
    return str(environment.get("VLLM_GGUF_USE_CUDA", "1")) != "0"


def decide(capability, cuda_home, payload=None):
    """('build', None, False) or ('skip', message, is_warning) for the installer."""
    if capability is None:
        return ("skip", "Warning: no NVIDIA GPU was found, so the GGUF CUDA extension for Turing/Ampere/Ada GPUs "
                f"(RTX 20/30/40-series) was not built ({FALLBACK} there). Run bash install.sh again on the GPU "
                "machine, or set KAILLM_CUDA_CAPABILITY=8.9 (or 8.6 / 7.5) for a GPU-less container build.", True)
    if not wanted(capability, payload):
        return ("skip", f"GGUF CUDA extension: not used on compute capability {capability}.", False)
    if cuda_home is None:
        return ("skip", "Warning: the installed environment has no nvcc (nvidia/cu13), so the GGUF CUDA extension "
                f"was not built; {FALLBACK}.", True)
    return ("build", None, False)


def read_stamp(payload=None):
    try:
        return json.loads((plugin_directory(payload) / STAMP).read_text())
    except (OSError, ValueError):
        return None


def up_to_date(capability, payload=None, torch_version=None):
    """The installed extension matches these sources, this GPU target and, when given, this torch."""
    extension = plugin_directory(payload) / EXTENSION
    stamp = read_stamp(payload)
    if not extension.is_file() or not stamp or stamp.get("schema") != SCHEMA:
        return False
    if stamp.get("capability") != capability or stamp.get("csrc_sha256") != csrc_sha256(payload):
        return False
    if torch_version is not None and stamp.get("torch") != torch_version:
        return False
    if not all(stamp.get("ops", {}).get(op) for op in REQUIRED_OPS):
        return False
    return stamp.get("extension_sha256") == file_sha256(extension)


def status(capability, payload=None):
    """What `kaillm doctor` reports, or None on targets that do not use the extension."""
    if not wanted(capability, payload):
        return None
    extension = plugin_directory(payload) / EXTENSION
    if not extension.is_file():
        return {"status": "missing", "message": f"{FALLBACK}. Run bash install.sh again to build it."}
    if not up_to_date(capability, payload):
        return {"status": "stale", "path": str(extension),
                "message": "built from other sources or for another GPU. Run bash install.sh again to rebuild it."}
    stamp = read_stamp(payload)
    return {"status": "active", "path": str(extension), "ops": sorted(op for op, ok in stamp["ops"].items() if ok),
            "built": stamp.get("built"), "csrc_sha256": stamp["csrc_sha256"][:12]}


def rejected_flags(compiler, flags, environment):
    """The flags this C++ compiler refuses, from one probe compile."""
    if not flags:
        return []
    with tempfile.TemporaryDirectory(prefix="kaillm-flag-probe-") as temporary:
        source = Path(temporary) / "probe.cpp"
        source.write_text("int main() { return 0; }\n")
        try:
            completed = subprocess.run(
                [*shlex.split(compiler), *flags, "-c", str(source), "-o", str(Path(temporary) / "probe.o")],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
                env={**environment, "LC_ALL": "C", "LANG": "C"},
            )
        except (OSError, subprocess.SubprocessError):
            return []
    if completed.returncode == 0:
        return []
    found = [flag for pattern in REJECTED for flag in pattern.findall(completed.stderr)]
    return [flag for flag in dict.fromkeys(found) if flag in flags]


def config_flags():
    variables = sysconfig.get_config_vars()
    tokens = []
    for name in FLAG_CONFIG_VARS:
        value = variables.get(name)
        if isinstance(value, str):
            tokens += [token for token in shlex.split(value) if token.startswith("-")]
    return list(dict.fromkeys(tokens))


def load_cuda_toolchain(payload=None):
    """The runtime's CUDA header selection, loaded by path (standard library only, no torch or vLLM import)."""
    import types

    native_dir = plugin_directory(payload) / "native"
    pkg_name = "kaillm_runtime_native"
    pkg = sys.modules.get(pkg_name)
    if pkg is None:
        pkg = types.ModuleType(pkg_name)
        sys.modules[pkg_name] = pkg
    pkg.__path__ = [str(native_dir)]

    compat_name = f"{pkg_name}.platform_compat"
    compat_spec = importlib.util.spec_from_file_location(compat_name, native_dir / "platform_compat.py")
    compat_module = importlib.util.module_from_spec(compat_spec)
    sys.modules[compat_name] = compat_module
    compat_spec.loader.exec_module(compat_module)

    tc_name = f"{pkg_name}.cuda_toolchain"
    spec = importlib.util.spec_from_file_location(tc_name, native_dir / "cuda_toolchain.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[tc_name] = module
    spec.loader.exec_module(module)
    return module


def tool_version(command, environment):
    try:
        completed = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
                                   env=environment)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in (completed.stdout or completed.stderr).splitlines() if line.strip()]
    return lines


class BuildError(RuntimeError):
    pass


def build(*, payload=None, log=None, force=False, device="0", capability=None, out=print):
    """Build and install the extension when this GPU needs it: 0 when it is installed, current or not needed, WARNED
    after a failure (the warning is printed)."""
    payload = Path(payload or payload_root())
    started = time.monotonic()
    capability = capability or gpu_capability(device)
    cuda_home = venv_cuda_home()
    action, message, warning = decide(capability, cuda_home, payload)
    if action == "skip":
        out(message)
        return 0
    plugin = plugin_directory(payload)
    try:
        from importlib.metadata import PackageNotFoundError, version

        torch_version = version("torch")
    except PackageNotFoundError:
        out(f"Warning: the installed environment has no torch, so the GGUF CUDA extension was not built; {FALLBACK}.")
        return WARNED
    if not force and up_to_date(capability, payload, torch_version):
        out(f"GGUF CUDA extension: up to date ({plugin / EXTENSION}).")
        return 0
    logfile = Path(log) if log else None
    stream = logfile.open("a") if logfile else None

    def record(text):
        out(text)
        if stream:
            stream.write(text + "\n")
            stream.flush()

    try:
        record(f"GGUF CUDA extension: building for compute capability {capability} (Turing/Ampere/Ada dp4a kernels)")
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        from .cuda_host_compiler import check_host_compiler

        compiler = check_host_compiler(environment, cuda_home=str(cuda_home))
        if compiler is not None:
            if compiler["status"] in ("needs_compatible_gcc", "needs_msvc"):
                raise BuildError(compiler["message"])
            environment.update(compiler["environment"])
        nvcc = cuda_home / "bin" / ("nvcc.exe" if IS_WINDOWS else "nvcc")
        environment.update({
            "CUDA_HOME": str(cuda_home),
            "PATH": os.pathsep.join((str(cuda_home / "bin"), str(Path(sys.executable).parent),
                                     environment.get("PATH", os.defpath))),
            "TORCH_CUDA_ARCH_LIST": capability,
            "MAX_JOBS": environment.get("MAX_JOBS") or str(max(1, min(4, os.cpu_count() or 1))),
        })
        if IS_WINDOWS:
            environment.setdefault("CUDA_PATH", str(cuda_home))
        else:
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(
                filter(None, (str(cuda_home / "lib"), environment.get("LD_LIBRARY_PATH")))
            )
        cxx = environment.get("CXX") or ("cl.exe" if IS_WINDOWS else "c++")
        nvcc_version = [line for line in tool_version([str(nvcc), "--version"], environment) or ["?"]
                        if "release" in line] or ["?"]
        cxx_version = (
            tool_version([cxx], environment) or ["MSVC"]
            if IS_WINDOWS
            else (tool_version([*shlex.split(cxx), "--version"], environment) or ["?"])
        )
        record(f"  nvcc: {nvcc} ({nvcc_version[-1]}); host C++: {cxx} ({cxx_version[0]}); torch {torch_version}")
        # nvcc's header choice runs in this process's environment: the same host compiler as the build
        for key in ("NVCC_CCBIN", "CC", "CXX", "CUDAHOSTCXX"):
            if key in environment:
                os.environ[key] = environment[key]
        if IS_WINDOWS:
            include = str(cuda_home / "include")
            strategy = "stock"
            drop = []
        else:
            try:
                selection = load_cuda_toolchain(payload).select_cuda_headers(str(nvcc), str(cuda_home))
            except Exception as error:  # noqa: BLE001 - the probe's own diagnostics name the log
                raise BuildError(f"CUDA header probe failed: {error}") from error
            include = selection["include_directory"]
            strategy = selection["identity"]["strategy"]
            if strategy != "stock":
                environment["NVCC_PREPEND_FLAGS"] = " ".join(
                    filter(None, (environment.get("NVCC_PREPEND_FLAGS", ""), "-I" + shlex.quote(include))))
            drop = rejected_flags(cxx, config_flags(), environment)
        record(f"  CUDA headers: {strategy} ({include})")
        record("  host-compiler flags dropped from Python's build configuration: " + (" ".join(drop) or "none"))
        cache = cache_root() / "kaillm"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="gguf-extension-", dir=cache) as temporary:
            work = Path(temporary)
            shutil.copytree(plugin / "csrc", work / "vllm_gguf_plugin/csrc")
            (work / "setup.py").write_text(SETUP.format(drop=json.dumps(drop), sources=list(SOURCES)))
            command = [sys.executable, "-I", "setup.py", "build_ext", "--inplace"]
            record("  " + " ".join(f"{key}={environment[key]}" for key in
                                   ("TORCH_CUDA_ARCH_LIST", "MAX_JOBS", "NVCC_PREPEND_FLAGS") if key in environment)
                   + " " + " ".join(command))
            try:
                completed = subprocess.run(command, cwd=work, env=environment, stdin=subprocess.DEVNULL,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                           errors="replace", timeout=3600)
            except subprocess.TimeoutExpired as error:
                raise BuildError("the compiler did not finish within an hour") from error
            for line in completed.stdout.splitlines():
                record("    " + line)
            built = work / "vllm_gguf_plugin" / EXTENSION
            if completed.returncode != 0 or not built.is_file():
                raise BuildError(f"the compiler exited with status {completed.returncode}")
            target = plugin / EXTENSION
            staged = plugin / (EXTENSION + ".tmp")
            shutil.copyfile(built, staged)
            staged.chmod(0o755)
            (plugin / STAMP).unlink(missing_ok=True)
            staged.replace(target)
        verify = subprocess.run([sys.executable, "-I", "-c", VERIFY, str(payload), *REQUIRED_OPS],
                                env=environment, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                errors="replace", timeout=1800)
        report = None
        if verify.returncode == 0 and verify.stdout.strip():
            try:
                report = json.loads(verify.stdout.strip().splitlines()[-1])
            except ValueError:
                report = None
        if not report or not all(report["ops"].values()) or Path(report["module"]).resolve() != target.resolve():
            target.unlink(missing_ok=True)
            for line in (verify.stdout + verify.stderr).splitlines()[-20:]:
                record("    " + line)
            raise BuildError("the built extension did not import with " + ", ".join(REQUIRED_OPS))
        stamp = {
            "schema": SCHEMA, "capability": capability, "csrc_sha256": csrc_sha256(payload),
            "extension_sha256": file_sha256(target), "torch": torch_version, "nvcc": nvcc_version[-1],
            "host_compiler": cxx_version[0], "cuda_headers": strategy, "dropped_flags": drop,
            "ops": report["ops"], "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(time.monotonic() - started, 1),
        }
        temporary_stamp = plugin / (STAMP + ".tmp")
        temporary_stamp.write_text(json.dumps(stamp, indent=2) + "\n")
        temporary_stamp.replace(plugin / STAMP)
        record(f"GGUF CUDA extension: installed {target} in {stamp['seconds']:.0f} s "
               f"(sha256 {stamp['extension_sha256'][:12]}; {', '.join(REQUIRED_OPS)} verified)")
        return 0
    except (BuildError, OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        record(f"Warning: the GGUF CUDA extension was not built ({error}); {FALLBACK}, which decode several times "
               "slower on RTX 30-series GPUs." + (f" Details: {logfile}" if logfile else ""))
        return WARNED
    finally:
        if stream:
            stream.close()


def gpu_capabilities():
    """Return sorted unique compute capabilities across all host NVIDIA GPUs without initializing CUDA."""
    override = os.environ.get("KAILLM_CUDA_CAPABILITY", "").strip()
    if override:
        return sorted({c.strip() for c in override.split(",") if c.strip()})
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted({line.strip() for line in completed.stdout.splitlines() if line.strip()})


def mma_source_and_contract(payload=None):
    """Read `(SOURCE_MMA, BUILD_CONTRACT_MMA)` from `iq_cuda.py` via AST (no torch/triton import)."""
    plugin = plugin_directory(payload)
    source = plugin / "native/kernels/gguf_mma_moe.cu"
    iq_cuda = plugin / "inkling/iq_cuda.py"
    if not source.is_file() or not iq_cuda.is_file():
        return None, None
    tree = ast.parse(iq_cuda.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "BUILD_CONTRACT_MMA":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return source, node.value.value
    return None, None


def _parse_cap_tuple(capability):
    parts = str(capability or "").strip().split(".")
    if len(parts) != 2:
        return None
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return None


def prebuild_mma(*, payload=None, log=None, capability=None, out=print):
    """Precompile `gguf_mma_moe.cu` into the persistent CUDA library cache for local sm_80+ GPUs.

    Matches the exact `CUDA_HOME` and host-compiler selection used by `kaillm serve` so the first
    server launch hits the persistent cache in <1 s instead of stalling 2-3 minutes on nvcc.
    Best effort: returns 0 on success/skip, WARNED on failure (warning already printed).
    """
    if os.environ.get("KAILLM_SKIP_KERNEL_PREBUILD", "").strip().lower() in ("1", "true", "yes", "on"):
        out("GGUF MMA kernels: skipped (KAILLM_SKIP_KERNEL_PREBUILD=1).")
        return 0
    payload = Path(payload or payload_root())
    raw_caps = [capability] if capability else gpu_capabilities()
    targets = sorted({
        cap_t for cap in raw_caps
        if (cap_t := _parse_cap_tuple(cap)) is not None and cap_t in MMA_SUPPORTED_CAPS
    })
    if not targets:
        if raw_caps:
            out(f"GGUF MMA kernels: not used on compute capability {','.join(raw_caps)}.")
        else:
            out("GGUF MMA kernels: skipped (no NVIDIA GPU detected).")
        return 0
    source, contract = mma_source_and_contract(payload)
    if source is None or contract is None:
        out("GGUF MMA kernels: source not present in runtime payload; skipping prebuild.")
        return 0
    configured_home = os.environ.get("CUDA_HOME") or (os.environ.get("CUDA_PATH") if IS_WINDOWS else None)
    nvcc_exe = "nvcc.exe" if IS_WINDOWS else "nvcc"
    cuda_home = None
    if configured_home and (Path(configured_home) / "bin" / nvcc_exe).is_file():
        cuda_home = Path(configured_home).absolute()
    if cuda_home is None:
        cuda_home = venv_cuda_home()
    if cuda_home is None:
        found = find_nvcc()
        if found:
            cuda_home = Path(found).resolve().parents[1]
    if cuda_home is None:
        out("Warning: nvcc not found; skipping GGUF MMA kernel prebuild (first startup will compile on demand).")
        return WARNED

    logfile = Path(log) if log else None
    stream = logfile.open("a", encoding="utf-8") if logfile else None

    def record(text):
        out(text)
        if stream:
            stream.write(text + "\n")
            stream.flush()

    try:
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        from .cuda_host_compiler import check_host_compiler

        compiler = check_host_compiler(environment, cuda_home=str(cuda_home))
        if compiler is not None:
            if compiler["status"] in ("needs_compatible_gcc", "needs_msvc"):
                raise BuildError(compiler["message"])
            environment.update(compiler["environment"])
        cuda_home_str = str(cuda_home.absolute())
        environment["CUDA_HOME"] = cuda_home_str
        environment["PATH"] = os.pathsep.join((
            str(cuda_home / "bin"),
            str(Path(sys.executable).parent),
            environment.get("PATH", os.defpath),
        ))
        if IS_WINDOWS:
            environment.setdefault("CUDA_PATH", cuda_home_str)
        else:
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(
                filter(None, (environment.get("LD_LIBRARY_PATH"), str(cuda_home / "lib")))
            )
        assets = payload / "runtime-native-cache/native-assets.json"
        if assets.is_file():
            environment["KAILLM_NATIVE_ASSETS"] = str(assets)

        for major, minor in targets:
            arch_label = f"sm_{major}{minor}"
            arch_arg = f"{major}.{minor}"
            record(f"GGUF MMA kernels ({arch_label}): checking/prebuilding {source.name}...")
            completed = subprocess.run(
                [sys.executable, "-I", "-c", PREBUILD_MMA_WORKER, str(payload), str(source), contract, "gguf_mma_moe", arch_arg],
                env=environment,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=1800,
            )
            if completed.returncode != 0:
                for line in (completed.stdout + "\n" + completed.stderr).splitlines()[-25:]:
                    if line.strip():
                        record("    " + line)
                raise BuildError(f"prebuild exited with status {completed.returncode} for {arch_label}")
            lines = [ln.strip() for ln in completed.stdout.splitlines() if ln.strip()]
            report = json.loads(lines[-1])
            secs = float(report.get("seconds", 0.0))
            lib_path = report.get("library", "")
            is_cached = report.get("cached") if "cached" in report else (secs < 2.0)
            if is_cached:
                record(f"GGUF MMA kernels ({arch_label}): cached ({Path(lib_path).name}, {secs:.1f}s).")
            else:
                record(f"GGUF MMA kernels ({arch_label}): prebuilt in {secs:.0f}s ({lib_path}).")
            # Also prebuild the lightweight native EXL3 CUDA kernel (~3-4s) so first EXL3 launch is instant.
            exl3_src = plugin_directory(payload) / "native" / "kernels" / "exl3_cuda.cu"
            if exl3_src.is_file():
                exl3_done = subprocess.run(
                    [sys.executable, "-I", "-c", PREBUILD_MMA_WORKER, str(payload), str(exl3_src), "kaillm-exl3-cuda-v4b", "kaillm_exl3_cuda", arch_arg],
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=600,
                )
                if exl3_done.returncode == 0:
                    exl3_lines = [ln.strip() for ln in exl3_done.stdout.splitlines() if ln.strip()]
                    if exl3_lines:
                        exl3_rep = json.loads(exl3_lines[-1])
                        exl3_secs = float(exl3_rep.get("seconds", 0.0))
                        exl3_cached = exl3_rep.get("cached") if "cached" in exl3_rep else (exl3_secs < 2.0)
                        if exl3_cached:
                            record(f"EXL3 CUDA kernels ({arch_label}): cached ({Path(exl3_rep.get('library', '')).name}, {exl3_secs:.1f}s).")
                        else:
                            record(f"EXL3 CUDA kernels ({arch_label}): prebuilt in {exl3_secs:.0f}s.")
        return 0
    except (BuildError, OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        record(
            f"Warning: GGUF MMA kernel prebuild failed ({error}); first startup will compile on demand."
            + (f" Details: {logfile}" if logfile else "")
        )
        return WARNED
    finally:
        if stream:
            stream.close()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kaillm.gguf_extension", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="Build and install the extension when this GPU uses it")
    make.add_argument("--log", type=Path, help="Append the full build output to this file")
    make.add_argument("--force", action="store_true", help="Rebuild even when the installed extension is current")
    make.add_argument("--device", default="0")
    make.add_argument("--compute-capability", help="Target CUDA compute capability for GPU-less builds (e.g. 8.6)")
    mma = commands.add_parser("prebuild-mma", help="Precompile gguf_mma_moe.cu into the persistent CUDA cache for sm_80+ GPUs")
    mma.add_argument("--log", type=Path, help="Append prebuild output to this file")
    mma.add_argument("--compute-capability", help="Target CUDA compute capability override (e.g. 12.0)")
    show = commands.add_parser("status", help="Print the extension status for this GPU")
    show.add_argument("--device", default="0")
    show.add_argument("--compute-capability", help="Target CUDA compute capability override (e.g. 8.6)")
    args = parser.parse_args(argv)
    if args.command == "build":
        return build(log=args.log, force=args.force, device=args.device, capability=args.compute_capability)
    if args.command == "prebuild-mma":
        return prebuild_mma(log=args.log, capability=args.compute_capability)
    print(json.dumps(status(args.compute_capability or gpu_capability(args.device)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
