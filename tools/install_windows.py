#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Install kaiLLM natively on Windows x86-64 (NVIDIA CUDA 13 OR Intel Arc / AMD Vulkan / CPU).

Auto-detects the host GPU (`--backend auto|cuda|vulkan|cpu`):
  - **NVIDIA CUDA GPU present**: creates `%LOCALAPPDATA%\\kaillm\\venv`, installs PyTorch CUDA 13,
    `requirements-windows.txt`, a native Windows vLLM wheel (`--vllm-wheel` / `--vllm-index`),
    overlays `runtime-source/`, and optionally builds `_C_gguf.pyd`.
  - **No NVIDIA GPU (e.g., Intel Arc 140V / Lunar Lake, AMD Radeon, Intel Iris/UHD, CPU-only)**:
    creates `%LOCALAPPDATA%\\kaillm\\venv` with lightweight pure-Python dependencies
    (`requirements-windows-vulkan.txt` — no 3 GB CUDA PyTorch, no MSVC, no CUDA Toolkit),
    downloads the official prebuilt `ggml-org/llama.cpp` Windows Vulkan binary (`llama-server.exe`,
    ~31 MB, with automatic AVX2 CPU fallback), writes `%LOCALAPPDATA%\\kaillm\\bin\\kaillm.cmd`,
    and runs `kaillm doctor`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from kaillm._platform import IS_WINDOWS, find_msvc_cl, find_nvcc, venv_python, venv_scripts_dir  # noqa: E402
from kaillm.vulkan_backend import detect_non_cuda_gpu, ensure_llama_server, has_nvidia_cuda  # noqa: E402

DEFAULT_VLLM_SPEC = "vllm"


def default_prefix() -> Path:
    local = os.getenv("LOCALAPPDATA")
    if local:
        return Path(local) / "kaillm"
    return Path.home() / "AppData" / "Local" / "kaillm"


def check_platform(*, allow_non_windows: bool = False) -> None:
    if not allow_non_windows and not IS_WINDOWS:
        raise ValueError("tools/install_windows.py targets native Windows x86-64 (use install.sh on Linux)")
    arch = platform.machine().lower()
    if not allow_non_windows and arch not in ("amd64", "x86_64"):
        raise ValueError(f"Unsupported Windows CPU architecture: {arch} (x86_64 / AMD64 required)")


def discover_toolchain(env: dict[str, str] | None = None) -> dict[str, str | None]:
    env = dict(os.environ) if env is None else env
    return {
        "nvcc": find_nvcc(env),
        "msvc_cl": find_msvc_cl(env),
        "uv": shutil.which("uv", path=env.get("PATH", "")),
        "nvidia_smi": shutil.which("nvidia-smi", path=env.get("PATH", "")),
    }


def resolve_windows_backend(requested: str = "auto", *, toolchain: dict[str, str | None] | None = None) -> str:
    """Choose `'cuda'`, `'vulkan'`, or `'cpu'` for Windows installation."""
    req = (requested or "auto").strip().lower()
    if req in ("cuda", "vulkan", "cpu"):
        return req
    if toolchain is not None and not toolchain.get("nvidia_smi"):
        return "vulkan"
    return "cuda" if has_nvidia_cuda() else "vulkan"


def build_install_plan(
    *,
    prefix: Path,
    python_version: str = "3.12",
    backend: str = "cuda",
    vllm_wheel: str | None = None,
    vllm_index: str | None = None,
    skip_torch: bool = False,
    skip_gguf_ext: bool = False,
) -> dict:
    """Compute the deterministic Windows installation plan (pure CPU, testable on any OS)."""
    venv_dir = prefix / "venv"
    py = venv_dir / "Scripts" / "python.exe"
    launcher = prefix / "bin" / "kaillm.cmd"
    eff_backend = (backend or "cuda").strip().lower()

    steps: list[dict] = [
        {"step": "create_venv", "venv": str(venv_dir), "python_version": python_version},
    ]

    if eff_backend in ("vulkan", "cpu"):
        steps.append({
            "step": "install_runtime_deps",
            "requirements": str(PROJECT / "requirements-windows-vulkan.txt"),
        })
        steps.append({
            "step": "install_kaillm_package",
            "project": str(PROJECT),
            "runtime_source": str(PROJECT / "runtime-source"),
            "backend": eff_backend,
        })
        steps.append({
            "step": "install_llama_cpp_runtime",
            "backend": eff_backend,
            "runtime_dir": str(prefix / "runtime"),
        })
        steps.append({
            "step": "write_launcher",
            "path": str(launcher),
            "target": str(py),
            "module": "kaillm.cli",
        })
        steps.append({
            "step": "doctor",
            "command": [str(py), "-m", "kaillm.cli", "doctor"],
        })
        return {
            "schema": "kaillm-windows-install-plan-v2",
            "backend": eff_backend,
            "prefix": str(prefix),
            "venv": str(venv_dir),
            "launcher": str(launcher),
            "steps": steps,
        }

    torch_req = PROJECT / "requirements-torch.txt"
    win_req = PROJECT / "requirements-windows.txt"
    vllm_target = vllm_wheel or DEFAULT_VLLM_SPEC

    if not skip_torch:
        steps.append({
            "step": "install_torch",
            "requirements": str(torch_req),
        })
    steps.append({
        "step": "install_runtime_deps",
        "requirements": str(win_req),
    })
    steps.append({
        "step": "install_vllm_windows",
        "target": vllm_target,
        "extra_index_url": vllm_index,
    })
    steps.append({
        "step": "install_kaillm_package",
        "project": str(PROJECT),
        "runtime_source": str(PROJECT / "runtime-source"),
        "backend": "cuda",
    })
    steps.append({
        "step": "write_launcher",
        "path": str(launcher),
        "target": str(py),
        "module": "kaillm.cli",
    })
    if not skip_gguf_ext:
        steps.append({
            "step": "build_gguf_extension",
            "command": [str(py), "-IBu", "-m", "kaillm.gguf_extension", "build"],
        })
    steps.append({
        "step": "doctor",
        "command": [str(py), "-m", "kaillm.cli", "doctor"],
    })
    return {
        "schema": "kaillm-windows-install-plan-v1",
        "backend": "cuda",
        "prefix": str(prefix),
        "venv": str(venv_dir),
        "launcher": str(launcher),
        "steps": steps,
    }


def write_windows_launcher(
    launcher_path: Path,
    target_exe: Path,
    *,
    module: str | None = None,
) -> None:
    """Write a managed `kaillm.cmd` wrapper next to `%LOCALAPPDATA%\\kaillm\\bin`.

    Invoking signed `python.exe -m kaillm.cli` (when ``module`` is set) avoids
    pip's unsigned generated `kaillm.exe` stub in `%LOCALAPPDATA%`.
    """
    launcher_path.parent.mkdir(parents=True, exist_ok=True)
    invoke = f'"{target_exe}" -m {module} %*' if module else f'"{target_exe}" %*'
    content = (
        "@echo off\r\n"
        "REM Managed by kaiLLM Windows installer.\r\n"
        'set "PYTHONUTF8=1"\r\n'
        f"{invoke}\r\n"
    )
    launcher_path.write_text(content, encoding="utf-8")


def copy_runtime_payload(project: Path, site_packages: Path, *, backend: str = "cuda") -> Path:
    """Overlay checked-out `runtime-source/` into `kaillm/_runtime/` and installed `vllm/`."""
    src = project / "runtime-source"
    dst = site_packages / "kaillm" / "_runtime"
    dst.mkdir(parents=True, exist_ok=True)
    rels = ("gguf-reader",) if backend in ("vulkan", "cpu") else ("deployment", "gguf-reader", "vllm_gguf_plugin", "third-party")
    for rel in rels:
        s = src / rel
        if s.is_dir():
            shutil.copytree(s, dst / rel, dirs_exist_ok=True)
    if backend == "cuda":
        # Overlay kaiLLM's vLLM core overrides directly onto the installed Windows vllm package
        # (do NOT create a partial compatible-vllm/core/vllm shadow package that would hide other vllm modules).
        vllm_overrides = src / "vllm-overrides" / "vllm"
        installed_vllm = site_packages / "vllm"
        if vllm_overrides.is_dir() and installed_vllm.is_dir():
            shutil.copytree(vllm_overrides, installed_vllm, dirs_exist_ok=True)
    # Record installed backend metadata so `kaillm doctor` / `kaillm serve` work seamlessly.
    (dst / "backend.json").write_text(
        json.dumps({"backend": backend, "platform": "windows"}, indent=2) + "\n",
        encoding="utf-8",
    )
    # Copy source-lock.json and write checkout source stamp
    lock = src / "source-lock.json"
    if lock.is_file():
        lock_bytes = lock.read_bytes()
        (dst / "source-lock.json").write_bytes(lock_bytes)
        stamp = hashlib.sha256(lock_bytes).hexdigest()
        (dst / "checkout-source.sha256").write_text(stamp + "\n", encoding="utf-8")
    return dst


def run_install(args: argparse.Namespace) -> int:
    check_platform(allow_non_windows=args.dry_run)
    prefix = Path(args.prefix).expanduser().resolve()
    toolchain = discover_toolchain()
    backend = resolve_windows_backend(getattr(args, "backend", "auto"), toolchain=toolchain)
    plan = build_install_plan(
        prefix=prefix,
        python_version=args.python_version,
        backend=backend,
        vllm_wheel=args.vllm_wheel,
        vllm_index=args.vllm_index,
        skip_torch=args.skip_torch,
        skip_gguf_ext=args.skip_gguf_ext,
    )
    if args.dry_run:
        print(json.dumps({"plan": plan, "toolchain": toolchain}, indent=2))
        return 0

    prefix.mkdir(parents=True, exist_ok=True)
    (prefix / ".kaillm-installation").write_text(f"kaiLLM Windows native installation ({backend})\n", encoding="utf-8")
    venv_dir = Path(plan["venv"])
    uv = toolchain["uv"]

    def pip_install(pip_args: list[str]) -> None:
        if uv:
            cmd = [uv, "pip", "install", "--python", str(venv_python(venv_dir)), *pip_args]
        else:
            cmd = [str(venv_python(venv_dir)), "-m", "pip", "install", *pip_args]
        subprocess.run(cmd, check=True)

    if not venv_python(venv_dir).is_file():
        if uv:
            subprocess.run(
                [uv, "venv", "--python-preference", "only-managed", "--python", args.python_version, str(venv_dir)],
                check=True,
            )
        else:
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    if backend in ("vulkan", "cpu"):
        gpu_hint = detect_non_cuda_gpu()
        print(
            f"\nkaiLLM: No NVIDIA CUDA GPU detected (detected: {gpu_hint['name']}).\n"
            f"Installing lightweight Windows {backend.upper()} runtime (official llama.cpp Vulkan/CPU backend — "
            "no CUDA Toolkit, 3 GB PyTorch, or MSVC required)...\n",
            flush=True,
        )
        req_vk = PROJECT / "requirements-windows-vulkan.txt"
        if req_vk.is_file():
            pip_install(["-r", str(req_vk)])
        else:
            pip_install([
                "huggingface-hub>=1.0.0", "hf-xet>=1.1.0", "httpx>=0.28.1",
                "requests>=2.32.3", "psutil>=7.0.0", "rich>=13.9.4",
                "numpy>=2.1.0", "setuptools>=78,<81", "wheel>=0.45.0",
            ])

        pkg_args = ["--no-deps", "--no-build-isolation"]
        if not uv:
            # Allow Vulkan/CPU installs on Python 3.10-3.13 (no CUDA vLLM wheel ABI lock).
            pkg_args.append("--ignore-requires-python")
        pkg_args.append(str(PROJECT))
        pip_install(pkg_args)

        purelib = Path(
            subprocess.check_output(
                [str(venv_python(venv_dir)), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
            ).strip()
        )
        llama_exe, active_backend = ensure_llama_server(prefix / "runtime", backend=backend)
        copy_runtime_payload(PROJECT, purelib, backend=active_backend)

        launcher_path = Path(plan["launcher"])
        write_windows_launcher(launcher_path, venv_python(venv_dir), module="kaillm.cli")

        print(f"\nkaiLLM ({active_backend.upper()}) installed to {prefix}")
        print(f"Inference engine: {llama_exe}")
        print(f"Launcher: {launcher_path}")
        print(f"Add {launcher_path.parent} to your User PATH to run `kaillm` from any terminal.")
        print(f'Quick start: "{launcher_path}" deploy\n')
        return subprocess.run([str(venv_python(venv_dir)), "-m", "kaillm.cli", "doctor"], check=False).returncode

    if not args.skip_torch:
        pip_install(["-r", str(PROJECT / "requirements-torch.txt")])

    pip_install(["-r", str(PROJECT / "requirements-windows.txt")])

    vllm_cmd = ["--no-deps"] if args.vllm_no_deps else []
    if args.vllm_index:
        vllm_cmd.extend(["--extra-index-url", args.vllm_index])
    vllm_cmd.append(args.vllm_wheel or DEFAULT_VLLM_SPEC)
    pip_install(vllm_cmd)

    pip_install(["--no-deps", "--no-build-isolation", str(PROJECT)])

    purelib = Path(
        subprocess.check_output(
            [str(venv_python(venv_dir)), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    copy_runtime_payload(PROJECT, purelib, backend="cuda")

    launcher_path = Path(plan["launcher"])
    write_windows_launcher(launcher_path, venv_python(venv_dir), module="kaillm.cli")

    if getattr(args, "kernel_bundle", None) or os.environ.get("KAILLM_KERNEL_BUNDLE"):
        kb_cmd = [str(venv_python(venv_dir)), "-IBu", "-m", "kaillm.kernel_bundle", "hydrate"]
        if getattr(args, "kernel_bundle", None):
            kb_cmd.append(str(args.kernel_bundle))
        subprocess.run(kb_cmd, check=False)

    if not args.skip_gguf_ext:
        log = prefix / "gguf-extension-build.log"
        subprocess.run(
            [str(venv_python(venv_dir)), "-IBu", "-m", "kaillm.gguf_extension", "build", "--log", str(log)],
            check=False,
        )

    print(f"\nkaiLLM installed to {prefix}")
    print(f"Launcher: {launcher_path}")
    print(f"Add {launcher_path.parent} to your User PATH to run `kaillm` from any terminal.\n")
    return subprocess.run([str(venv_python(venv_dir)), "-m", "kaillm.cli", "doctor"], check=False).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", default=str(default_prefix()), help="Installation directory (default: %%LOCALAPPDATA%%\\kaillm)")
    ap.add_argument("--python-version", default="3.12", help="Python version for uv venv (default: 3.12)")
    ap.add_argument(
        "--backend",
        choices=("auto", "cuda", "vulkan", "cpu"),
        default="auto",
        help="Target Windows inference backend (auto selects CUDA if NVIDIA GPU is present, otherwise Vulkan/CPU)",
    )
    ap.add_argument("--vllm-wheel", help="Path or URL to a native Windows vLLM wheel (e.g. from SystemPanic/vllm-windows)")
    ap.add_argument("--vllm-index", help="Optional extra pip index URL hosting Windows vLLM wheels")
    ap.add_argument("--vllm-no-deps", action="store_true", help="Pass --no-deps when installing the Windows vLLM wheel")
    ap.add_argument("--skip-torch", action="store_true", help="Skip installing PyTorch CUDA 13 wheels")
    ap.add_argument("--skip-gguf-ext", action="store_true", help="Skip building optional _C_gguf.pyd extension")
    ap.add_argument("--kernel-bundle", help="Optional prebuilt arch-tagged CUDA kernel + _C_gguf bundle path or URL")
    ap.add_argument("--dry-run", action="store_true", help="Print installation plan and detected toolchain without modifying disk")
    args = ap.parse_args(argv)
    return run_install(args)


if __name__ == "__main__":
    raise SystemExit(main())
