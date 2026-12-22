# SPDX-License-Identifier: Apache-2.0
"""Install architecture-matched FlashInfer precompiled JIT cache wheels.

On fresh Linux x86_64/aarch64 machines (especially Blackwell sm_120 RTX 50-series),
`flashinfer-python` otherwise invokes `nvcc` at server startup to JIT-compile C++
modules like `topk.so` (~10-15 minutes cold stall).

FlashInfer 0.7+ publishes small per-architecture provider wheels (`115-298 MB` each,
instead of the 1.55 GB all-arch bundle) alongside a 4 KB `flashinfer-jit-cache`
discovery shim on `https://flashinfer.ai/whl/<cu_tag>`. This helper installs ONLY
the shim + the single provider matching the host GPU(s), using `--no-deps`, so cold
local startup drops from ~15 minutes to under 2 minutes without bloating disk.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import urllib.parse
import urllib.request
import zipfile

ARCH_PROVIDER_MAP: dict[tuple[int, int], str] = {
    (8, 0): "sm80",
    (8, 6): "sm80",
    (8, 7): "sm80",
    (8, 9): "sm89",
    (9, 0): "sm90a",
    (10, 0): "sm100a",
    (10, 3): "sm103a",
    (10, 7): "sm107a",
    (11, 0): "sm110a",
    (12, 0): "sm120f",
    (12, 1): "sm121a",
}

SUPPORTED_CUDA_TAGS = ("cu129", "cu130", "cu134")
WARNED = 3  # Mirrors gguf_extension.WARNED (module already printed its warning)


def _parse_cap(raw: str) -> tuple[int, int] | None:
    text = str(raw or "").strip()
    if not text:
        return None
    parts = text.split(".")
    if len(parts) != 2:
        return None
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return None


def provider_for_capability(capability: str) -> str | None:
    """Map a GPU compute capability like '12.0' or '8.6' to its FlashInfer provider arch."""
    parsed = _parse_cap(capability)
    if parsed is None:
        return None
    if parsed in ARCH_PROVIDER_MAP:
        return ARCH_PROVIDER_MAP[parsed]
    major, minor = parsed
    if major == 8 and minor >= 0:
        return "sm80"
    if major == 12 and minor >= 0:
        return "sm120f"
    return None


def detect_gpu_capabilities() -> list[str]:
    """Return sorted unique compute capabilities across all host NVIDIA GPUs without initializing CUDA."""
    override = os.environ.get("KAILLM_CUDA_CAPABILITY", "").strip()
    if override:
        caps = [c.strip() for c in override.split(",") if _parse_cap(c.strip()) is not None]
        return sorted(set(caps))
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    caps = [line.strip() for line in completed.stdout.splitlines() if _parse_cap(line.strip()) is not None]
    return sorted(set(caps))


def detect_flashinfer_version() -> str | None:
    """Return installed `flashinfer-python` base version (e.g. '0.7.2'), or None if absent."""
    try:
        ver = importlib.metadata.version("flashinfer-python")
    except importlib.metadata.PackageNotFoundError:
        return None
    return ver.split("+", 1)[0].strip() or None


def detect_cuda_tag(purelib: str | Path | None = None) -> str | None:
    """Detect the CUDA wheel tag (`cu130`, `cu129`, `cu134`) matching this venv's CUDA runtime."""
    override = os.environ.get("KAILLM_FLASHINFER_CUDA_TAG", "").strip().lower()
    if override in SUPPORTED_CUDA_TAGS:
        return override
    # 1. Inspect installed `cuda-toolkit` or `nvidia-cuda-runtime` package metadata.
    for dist_name in ("nvidia-cuda-runtime", "cuda-toolkit", "nvidia-cuda-runtime-cu12"):
        try:
            ver = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        parts = ver.split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            tag = f"cu{parts[0]}{parts[1]}"
            if tag in SUPPORTED_CUDA_TAGS:
                return tag
    # 2. Check bundled `nvidia/cu13` wheel layout (kaiLLM Linux x86_64 default).
    root = Path(purelib or sysconfig.get_paths()["purelib"])
    if (root / "nvidia/cu13").is_dir():
        return "cu130"
    # 3. Inspect `torch` package version suffix (e.g. '2.10.0+cu130') without importing torch.
    try:
        tver = importlib.metadata.version("torch")
        if "+cu" in tver:
            suffix = "cu" + tver.split("+cu", 1)[1].split(".", 1)[0][:3]
            if suffix in SUPPORTED_CUDA_TAGS:
                return suffix
    except importlib.metadata.PackageNotFoundError:
        pass
    return None


def installed_provider_versions() -> dict[str, str]:
    """Return installed versions for `flashinfer-jit-cache` and its arch provider packages."""
    found: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").strip().lower().replace("_", "-")
        if name == "flashinfer-jit-cache" or name.startswith("flashinfer-jit-cache-"):
            found[name] = dist.version
    return found


def missing_packages(
    flashinfer_version: str | None,
    cuda_tag: str | None,
    capabilities: list[str],
    installed: dict[str, str] | None = None,
) -> list[str]:
    """Return exact package specs (`pkg==ver+cu`) that still need installation."""
    if not flashinfer_version or not cuda_tag or not capabilities:
        return []
    providers = sorted({p for cap in capabilities if (p := provider_for_capability(cap)) is not None})
    if not providers:
        return []
    cur = installed if installed is not None else installed_provider_versions()
    target_ver = f"{flashinfer_version}+{cuda_tag}"
    needed = ["flashinfer-jit-cache", *(f"flashinfer-jit-cache-{p}" for p in providers)]
    missing: list[str] = []
    for pkg in needed:
        cur_ver = cur.get(pkg, "")
        # Accept exact `0.7.2+cu130` or `0.7.2.post1+cu130` matching base version & CUDA tag.
        if cur_ver == target_ver or (
            cur_ver.startswith(f"{flashinfer_version}.") and cur_ver.endswith(f"+{cuda_tag}")
        ):
            continue
        missing.append(f"{pkg}=={target_ver}")
    return missing


def _find_installer_command(python: str | Path, index_url: str, specs: list[str]) -> list[str] | None:
    """Prefer `uv pip install --no-deps`, falling back to `python -m pip install --no-deps`."""
    candidates = [
        shutil.which("uv"),
        str(Path.home() / ".local/bin/uv"),
        str(Path.home() / ".cargo/bin/uv"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return [
                cand,
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                "--extra-index-url",
                index_url,
                *specs,
            ]
    probe = subprocess.run(
        [str(python), "-I", "-m", "pip", "--version"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if probe.returncode == 0:
        return [
            str(python),
            "-I",
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--extra-index-url",
            index_url,
            *specs,
        ]
    return None


def _select_wheel_link(html: str, pkg_name: str, target_ver: str, machine: str) -> tuple[str, str | None] | None:
    """Pick the matching PEP-503 wheel `(url, expected_sha256)` for `(pkg_name, target_ver, machine)`."""
    norm_pkg = pkg_name.lower().replace("-", "_")
    arch_suffix = f"_{machine.lower()}.whl"
    base_ver, cu_tag = target_ver.split("+", 1) if "+" in target_ver else (target_ver, "")
    exact_prefix = f"{norm_pkg}-{target_ver}-"
    post_prefix = f"{norm_pkg}-{base_ver}.post"
    hrefs = re.findall(r'href="([^"]+)"', html)
    best: tuple[int, str, str | None] | None = None
    for raw_href in hrefs:
        url, _, frag = raw_href.partition("#")
        fname = urllib.parse.unquote(url.rsplit("/", 1)[-1])
        low_fname = fname.lower()
        if not low_fname.endswith(".whl"):
            continue
        if not (low_fname.endswith(arch_suffix) or low_fname.endswith("-none-any.whl")):
            continue
        sha = None
        if frag.startswith("sha256="):
            sha = frag.split("=", 1)[1].strip().lower()
        if low_fname.startswith(exact_prefix.lower()):
            prio = 2
        elif cu_tag and low_fname.startswith(post_prefix.lower()) and f"+{cu_tag}-" in low_fname:
            prio = 1
        else:
            continue
        if best is None or prio > best[0]:
            best = (prio, url, sha)
    return (best[1], best[2]) if best is not None else None


def _extract_wheel_to_site_packages(wheel_path: Path, site_packages: Path) -> int:
    """Extract a `.whl` archive directly into `site_packages`, preserving executable bits."""
    dest_root = site_packages.resolve()
    extracted = 0
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename
            # PEP 427: unpack `<dist>-<ver>.data/{purelib,platlib}/...` directly into site-packages.
            parts = rel.split("/", 2)
            if len(parts) == 3 and parts[0].endswith(".data") and parts[1] in ("purelib", "platlib"):
                rel = parts[2]
            if not rel:
                continue
            target = (dest_root / rel).resolve()
            if dest_root not in target.parents:
                raise ValueError(f"Unsafe path in wheel: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            mode = (info.external_attr >> 16) & 0o777
            if mode:
                os.chmod(target, mode)
            extracted += 1
    return extracted


def _install_wheels_direct(
    index_url: str,
    specs: list[str],
    *,
    site_packages: Path | None = None,
    log_path: Path | None = None,
) -> tuple[str, str]:
    """Zero-dependency PEP-503 wheel installer when neither `uv` nor `pip` is installed."""
    dest = Path(site_packages or sysconfig.get_paths()["purelib"])
    machine = platform.machine()
    log_lines: list[str] = [f"direct wheel install into {dest} (arch={machine})"]
    try:
        with tempfile.TemporaryDirectory(prefix="kaillm-fi-whl-") as tmp:
            tmp_dir = Path(tmp)
            for spec in specs:
                pkg_name, target_ver = spec.split("==", 1)
                simple_url = f"{index_url.rstrip('/')}/{pkg_name}/"
                req = urllib.request.Request(simple_url, headers={"User-Agent": "kaiLLM-flashinfer-cache/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    html = resp.read().decode("utf-8", errors="replace")
                picked = _select_wheel_link(html, pkg_name, target_ver, machine)
                if picked is None:
                    raise RuntimeError(f"No matching wheel for {spec} ({machine}) at {simple_url}")
                whl_url, expected_sha = picked
                whl_url = urllib.parse.urljoin(simple_url, whl_url)
                whl_name = urllib.parse.unquote(whl_url.rsplit("/", 1)[-1])
                whl_file = tmp_dir / whl_name
                log_lines.append(f"GET {whl_url}")
                dl_req = urllib.request.Request(whl_url, headers={"User-Agent": "kaiLLM-flashinfer-cache/1.0"})
                hasher = hashlib.sha256()
                total_bytes = 0
                with urllib.request.urlopen(dl_req, timeout=300) as resp, open(whl_file, "wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        hasher.update(chunk)
                        total_bytes += len(chunk)
                actual_sha = hasher.hexdigest()
                if expected_sha and actual_sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {whl_name}: expected {expected_sha[:16]}, got {actual_sha[:16]}"
                    )
                n_files = _extract_wheel_to_site_packages(whl_file, dest)
                log_lines.append(
                    f"Extracted {whl_name} ({total_bytes / (1024 * 1024):.1f} MiB, {n_files} files, sha256={actual_sha[:16]})"
                )
    except Exception as exc:
        log_lines.append(f"ERROR: {exc}")
        if log_path is not None:
            log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        return (
            "warned",
            f"Warning: FlashInfer JIT cache install failed ({exc}); first startup may JIT-compile.",
        )
    if log_path is not None:
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return ("installed", f"FlashInfer JIT cache installed: {', '.join(specs)}.")


def ensure_installed(log_path: Path | None = None) -> tuple[str, str]:
    """Ensure precompiled FlashInfer JIT cache wheels for local GPUs are installed.

    Returns `(state, message)` where state is one of `'skipped'`, `'present'`,
    `'installed'`, or `'warned'`.
    """
    if os.environ.get("KAILLM_SKIP_FLASHINFER_CACHE", "").strip().lower() in ("1", "true", "yes", "on"):
        return ("skipped", "FlashInfer JIT cache: skipped (KAILLM_SKIP_FLASHINFER_CACHE=1).")
    if platform.system() != "Linux":
        return ("skipped", "FlashInfer JIT cache: Linux only.")
    fi_ver = detect_flashinfer_version()
    if not fi_ver:
        return ("skipped", "FlashInfer JIT cache: flashinfer-python not installed.")
    caps = detect_gpu_capabilities()
    if not caps:
        return ("skipped", "FlashInfer JIT cache: no NVIDIA GPU detected.")
    cuda_tag = detect_cuda_tag()
    if not cuda_tag:
        return ("skipped", "FlashInfer JIT cache: no supported CUDA runtime tag detected.")
    specs = missing_packages(fi_ver, cuda_tag, caps)
    if not specs:
        providers = sorted({p for c in caps if (p := provider_for_capability(c))})
        if not providers:
            return ("skipped", f"FlashInfer JIT cache: no prebuilt cache for GPU capability {','.join(caps)}.")
        return ("present", f"FlashInfer JIT cache: already installed for {','.join(providers)} ({fi_ver}+{cuda_tag}).")

    index_url = f"https://flashinfer.ai/whl/{cuda_tag}"
    print(
        f"Installing precompiled FlashInfer JIT cache ({', '.join(specs)}) to avoid cold-start nvcc compile...",
        flush=True,
    )
    cmd = _find_installer_command(sys.executable, index_url, specs)
    if cmd is None:
        return _install_wheels_direct(index_url, specs, log_path=log_path)
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        msg = f"Warning: FlashInfer JIT cache install skipped ({exc}); first startup may JIT-compile."
        if log_path is not None:
            log_path.write_text(msg + "\n", encoding="utf-8")
        return ("warned", msg)

    if log_path is not None:
        log_path.write_text(
            f"$ {' '.join(cmd)}\n\n{completed.stdout}\n{completed.stderr}",
            encoding="utf-8",
        )
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip().splitlines()
        detail = tail[-1] if tail else f"exit {completed.returncode}"
        return (
            "warned",
            f"Warning: FlashInfer JIT cache install failed ({detail}); first startup may JIT-compile.",
        )
    return ("installed", f"FlashInfer JIT cache installed: {', '.join(specs)}.")


def status() -> dict[str, object]:
    fi_ver = detect_flashinfer_version()
    cuda_tag = detect_cuda_tag()
    caps = detect_gpu_capabilities()
    installed = installed_provider_versions()
    missing = missing_packages(fi_ver, cuda_tag, caps, installed=installed)
    return {
        "flashinfer_python": fi_ver,
        "cuda_tag": cuda_tag,
        "gpu_capabilities": caps,
        "installed": installed,
        "missing": missing,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inst = sub.add_parser("install", help="Install architecture-matched FlashInfer JIT cache wheels")
    inst.add_argument("--log", type=Path, default=None)
    sub.add_parser("status", help="Print JSON status of installed FlashInfer JIT cache providers")
    args = parser.parse_args(argv)
    if args.command == "status":
        print(json.dumps(status(), indent=2))
        return 0
    state, msg = ensure_installed(log_path=args.log)
    if state in ("installed", "warned"):
        print(msg, flush=True)
    return WARNED if state == "warned" else 0


if __name__ == "__main__":
    raise SystemExit(main())
