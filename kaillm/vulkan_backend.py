# SPDX-License-Identifier: Apache-2.0
"""Native Windows & non-CUDA Vulkan/CPU serving backend for kaiLLM.

Enables zero-friction one-click deployment and serving on laptops/desktops without
an NVIDIA CUDA GPU — such as Windows 11 Intel Core Ultra (Lunar Lake / Intel Arc 140V
16 GB unified memory), AMD Radeon iGPU/dGPU, or CPU-only x86-64 machines.

Uses the official prebuilt `ggml-org/llama.cpp` Windows Vulkan (`llama-server.exe`)
release binary (with automatic AVX2 CPU fallback), exposing the same OpenAI-compatible
HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) and
transparently handling:
  - Windows 11 WMI `AdapterRAM` 128 MB iGPU reporting bug on Intel Arc 140V / Lunar Lake
  - Automatic Vulkan device discovery (`llama-server --list-devices` + PowerShell CIM)
  - Hugging Face GGUF & split-shard resolution/download
  - Clear detection of CUDA-only checkpoints (Chimachima ITQ/YAQA, Humming, EXL3)
  - Automatic `-ngl`, `--n-cpu-moe`, `-c`, `-np`, `-ctk q8_0 -ctv q8_0`, `-fa on`, `--jinja`
  - Self-healing startup recovery on Vulkan OOM or unsupported flags
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request
import zipfile

from ._platform import IS_WINDOWS, available_host_ram_gib, config_root, total_host_ram_gib

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024

# Pinned known-good fallback in case GitHub API rate-limits unauthenticated callers.
FALLBACK_LLAMA_CPP_TAG = "b13683"
FALLBACK_LLAMA_CPP_ASSETS = {
    ("win", "vulkan", "x64"): (
        f"llama-{FALLBACK_LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip",
        f"https://github.com/ggml-org/llama.cpp/releases/download/{FALLBACK_LLAMA_CPP_TAG}/"
        f"llama-{FALLBACK_LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip",
    ),
    ("win", "cpu", "x64"): (
        f"llama-{FALLBACK_LLAMA_CPP_TAG}-bin-win-cpu-x64.zip",
        f"https://github.com/ggml-org/llama.cpp/releases/download/{FALLBACK_LLAMA_CPP_TAG}/"
        f"llama-{FALLBACK_LLAMA_CPP_TAG}-bin-win-cpu-x64.zip",
    ),
    ("win", "vulkan", "arm64"): (
        f"llama-{FALLBACK_LLAMA_CPP_TAG}-bin-win-vulkan-arm64.zip",
        f"https://github.com/ggml-org/llama.cpp/releases/download/{FALLBACK_LLAMA_CPP_TAG}/"
        f"llama-{FALLBACK_LLAMA_CPP_TAG}-bin-win-vulkan-arm64.zip",
    ),
    ("win", "cpu", "arm64"): (
        f"llama-{FALLBACK_LLAMA_CPP_TAG}-bin-win-cpu-arm64.zip",
        f"https://github.com/ggml-org/llama.cpp/releases/download/{FALLBACK_LLAMA_CPP_TAG}/"
        f"llama-{FALLBACK_LLAMA_CPP_TAG}-bin-win-cpu-arm64.zip",
    ),
}

_VIRTUAL_ADAPTER_MARKERS = (
    "microsoft basic",
    "microsoft remote",
    "remote desktop",
    "virtual display",
    "parsec",
    "citrix",
    "vmware",
    "virtualbox",
    "iddcx",
)

_INTEGRATED_GPU_MARKERS = (
    "intel(r) arc",
    "intel arc",
    "intel(r) iris",
    "intel(r) uhd",
    "intel(r) graphics",
    "radeon(tm) graphics",
    "radeon 780m",
    "radeon 880m",
    "radeon 890m",
    "radeon 8060s",
    "radeon 8050s",
)

_LLAMA_DEVICE_RE = re.compile(
    r"^\s*(Vulkan\d+|SYCL\d+|ROCm\d+|Metal\d+|OpenCL\d+)\s*:\s*(.+?)\s*"
    r"\(\s*(\d+)\s*MiB(?:\s*,\s*(\d+)\s*MiB\s*free)?\s*\)\s*$",
    re.IGNORECASE,
)

_NAME_GB_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*GB\s*\)", re.IGNORECASE)
_SPLIT_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

# Architectures incompatible with mainline llama.cpp Vulkan/CPU (all current kaiLLM catalog
# architectures — qwen4exp, inkling2_loop, qwen35, muse-glimmer, nanbeige, lfm3, gemma4,
# hy_v4_flash, nemochonk — are supported as standard GGUFs in upstream llama.cpp; only
# Chimachima kaiPTQ ITQ/YAQA tensors, Humming/EXL3 directories, and external `--ple` checkpoints
# require NVIDIA CUDA).
VULKAN_UNSUPPORTED_ARCHS: frozenset[str] = frozenset()


def vulkan_runtime_root() -> Path:
    """Return directory storing managed non-CUDA runtime binaries (`llama-server`)."""
    env_dir = os.environ.get("KAILLM_VULKAN_RUNTIME_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return config_root() / "runtime"


def has_nvidia_cuda() -> bool:
    """Return True iff `nvidia-smi` succeeds and reports at least one NVIDIA GPU."""
    override = os.environ.get("KAILLM_BACKEND", "").strip().lower()
    if override in ("vulkan", "cpu"):
        return False
    if override == "cuda":
        return True
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        res = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def find_llama_server(runtime_root: Path | None = None) -> tuple[Path | None, str]:
    """Locate an installed `llama-server` executable and return `(path, backend)`."""
    env_exe = os.environ.get("KAILLM_LLAMA_SERVER")
    if env_exe:
        p = Path(env_exe).expanduser()
        if p.is_file():
            backend = "vulkan" if "vulkan" in str(p).lower() else "cpu"
            return p, backend

    exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
    root = runtime_root or vulkan_runtime_root()
    for backend in ("vulkan", "cpu"):
        cand = root / f"llama-{backend}" / exe_name
        if cand.is_file():
            return cand, backend
        # Also check one nested subdirectory in case an archive extracted a folder.
        sub_dir = root / f"llama-{backend}"
        if sub_dir.is_dir():
            for hit in sorted(sub_dir.glob(f"*/{exe_name}")):
                if hit.is_file():
                    return hit, backend

    found = shutil.which(exe_name) or shutil.which("llama-server")
    if found:
        return Path(found), "vulkan"
    return None, "cpu"


def parse_llama_list_devices(output: str) -> list[dict[str, Any]]:
    """Parse `llama-server --list-devices` output into structured GPU dicts."""
    devices: list[dict[str, Any]] = []
    for raw_line in (output or "").splitlines():
        m = _LLAMA_DEVICE_RE.match(raw_line.strip())
        if not m:
            continue
        dev_id, name, total_s, free_s = m.groups()
        name_clean = name.strip()
        low = name_clean.lower()
        if any(marker in low for marker in _VIRTUAL_ADAPTER_MARKERS):
            continue
        total_mib = int(total_s)
        free_mib = int(free_s) if free_s is not None else total_mib
        unified = any(marker in low for marker in _INTEGRATED_GPU_MARKERS) or "(16gb)" in low or "(32gb)" in low
        backend = "vulkan" if dev_id.lower().startswith("vulkan") else dev_id.lower().rstrip("0123456789")
        devices.append({
            "device_id": dev_id,
            "name": name_clean,
            "backend": backend,
            "compute_capability": backend,
            "total_memory_MiB": total_mib,
            "free_memory_MiB": free_mib,
            "unified_memory": unified,
        })
    return devices


def parse_windows_video_controllers(
    raw_json: str,
    *,
    total_ram_gib: float | None = None,
    avail_ram_gib: float | None = None,
) -> dict[str, Any] | None:
    """Parse PowerShell `Get-CimInstance Win32_VideoController | ConvertTo-Json` output.

    Corrects the Windows 11 WMI 32-bit `AdapterRAM` quirk where integrated GPUs such as
    Intel Arc 140V (Lunar Lake, 16 GB unified) report only `128 MB` (`134217728` bytes).
    """
    text = (raw_json or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    rows = [parsed] if isinstance(parsed, dict) else (list(parsed) if isinstance(parsed, list) else [])

    candidates: list[tuple[int, dict[str, Any]]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("Name") or "").strip()
        if not name:
            continue
        low = name.lower()
        if any(marker in low for marker in _VIRTUAL_ADAPTER_MARKERS):
            continue
        raw_ram = row.get("AdapterRAM")
        adapter_mib = 0
        if isinstance(raw_ram, (int, float)) and raw_ram > 0:
            adapter_mib = int(raw_ram // _MIB)

        is_integrated = any(marker in low for marker in _INTEGRATED_GPU_MARKERS)
        unified = is_integrated or (adapter_mib <= 512 and (total_ram_gib or 0.0) >= 8.0)

        total_mib: int | None = None
        if unified:
            # Windows WDDM allocates ~50% of physical RAM to integrated GPUs (e.g. 16 GB on 32 GB Lunar Lake).
            # Prefer explicit `(16GB)` in the device name when bounded by physical RAM.
            m_gb = _NAME_GB_RE.search(name)
            if m_gb:
                named_mib = int(float(m_gb.group(1)) * 1024)
                if total_ram_gib and total_ram_gib > 0:
                    total_mib = min(named_mib, int(total_ram_gib * 1024 * 0.55))
                else:
                    total_mib = named_mib
            elif total_ram_gib and total_ram_gib > 0:
                total_mib = int(total_ram_gib * 1024 * 0.50)
            elif avail_ram_gib and avail_ram_gib > 0:
                total_mib = int(avail_ram_gib * 1024 * 0.60)
            else:
                total_mib = max(adapter_mib, 4096)
        elif adapter_mib > 0:
            # Note: Win32_VideoController.AdapterRAM is uint32 and saturates at ~4095 MiB for >4 GB dGPUs.
            total_mib = adapter_mib
            if total_mib >= 4090:
                m_gb = _NAME_GB_RE.search(name)
                if m_gb:
                    total_mib = max(total_mib, int(float(m_gb.group(1)) * 1024))

        free_mib = total_mib
        if total_mib is not None and unified and avail_ram_gib is not None:
            free_mib = min(total_mib, max(1024, int(avail_ram_gib * 1024 * 0.80)))

        # Score: prefer Arc / Radeon / discrete GPUs over generic Intel UHD.
        score = 10
        if "arc" in low or "radeon" in low or "nvidia" in low:
            score += 50
        elif "iris" in low:
            score += 30
        if not unified and (total_mib or 0) >= 4096:
            score += 20
        candidates.append((
            score,
            {
                "name": name,
                "backend": "vulkan",
                "compute_capability": "vulkan",
                "total_memory_MiB": total_mib,
                "free_memory_MiB": free_mib,
                "unified_memory": unified,
                "driver_version": str(row.get("DriverVersion") or "").strip() or None,
            },
        ))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: (pair[0], pair[1].get("total_memory_MiB") or 0), reverse=True)
    return candidates[0][1]


def _probe_windows_cim_gpu() -> dict[str, Any] | None:
    if not IS_WINDOWS:
        return None
    ps = shutil.which("powershell.exe") or shutil.which("pwsh") or shutil.which("powershell")
    if not ps:
        return None
    cmd = [
        ps,
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion,PNPDeviceID | ConvertTo-Json -Compress",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        if res.returncode != 0 or not res.stdout.strip():
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_windows_video_controllers(
        res.stdout,
        total_ram_gib=total_host_ram_gib(),
        avail_ram_gib=available_host_ram_gib(),
    )


def probe_llama_server_devices(llama_server: Path) -> list[dict[str, Any]]:
    """Run `llama-server --list-devices` and return discovered non-CPU accelerator devices."""
    try:
        res = subprocess.run(
            [str(llama_server), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        return parse_llama_list_devices(combined)
    except (OSError, subprocess.SubprocessError):
        return []


def detect_non_cuda_gpu(*, llama_server: Path | None = None) -> dict[str, Any]:
    """Detect non-CUDA local accelerator (Intel Arc / AMD Vulkan GPU) or fall back cleanly to CPU."""
    forced = os.environ.get("KAILLM_BACKEND", "").strip().lower()
    if forced != "cpu":
        srv = llama_server
        if srv is None:
            srv, _ = find_llama_server()
        if srv is not None and srv.is_file():
            devs = probe_llama_server_devices(srv)
            if devs:
                best = max(devs, key=lambda d: int(d.get("total_memory_MiB") or 0))
                return best
        cim_gpu = _probe_windows_cim_gpu()
        if cim_gpu is not None:
            return cim_gpu

    total_ram = total_host_ram_gib() or available_host_ram_gib() or 16.0
    avail_ram = available_host_ram_gib() or total_ram
    cpu_name = platform.processor().strip() or f"{platform.machine()} CPU"
    return {
        "name": f"{cpu_name} (CPU)",
        "backend": "cpu",
        "compute_capability": "cpu",
        "total_memory_MiB": int(total_ram * 1024),
        "free_memory_MiB": int(avail_ram * 1024),
        "unified_memory": True,
    }


def _host_arch_tag() -> str:
    m = platform.machine().lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    return "x64"


def resolve_llama_cpp_release_asset(
    *,
    backend: str = "vulkan",
    arch: str | None = None,
    timeout: int = 15,
) -> tuple[str, str, str]:
    """Return `(tag, filename, download_url)` for the latest official Windows llama.cpp zip.

    Queries `releases?per_page=10` (not `releases/latest`, because llama.cpp binary builds are
    published as `bXXXX` pre-releases) and falls back cleanly to a pinned verified release.
    """
    arch_tag = arch or _host_arch_tag()
    target_suffix = f"-bin-win-{backend}-{arch_tag}.zip"
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
    try:
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "kaiLLM-installer/1.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        if isinstance(releases, list):
            for rel in releases:
                tag = str(rel.get("tag_name") or "").strip()
                for asset in rel.get("assets") or []:
                    name = str(asset.get("name") or "")
                    url = str(asset.get("browser_download_url") or "")
                    if name.startswith("llama-") and name.endswith(target_suffix) and url:
                        return tag, name, url
    except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError):
        pass

    fb = FALLBACK_LLAMA_CPP_ASSETS.get(("win", backend, arch_tag))
    if fb is None:
        raise RuntimeError(f"No prebuilt llama.cpp archive available for Windows {backend}/{arch_tag}")
    return FALLBACK_LLAMA_CPP_TAG, fb[0], fb[1]


def _extract_zip_safely(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_dir / member.filename).resolve()
            if not member_path.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(dest_dir)


def _download_with_progress(url: str, dest: Path, *, label: str = "") -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "kaiLLM-installer/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -10
        with dest.open("wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 20 or pct == 100:
                        last_pct = pct
                        print(
                            f"  Downloading {label}: {done / _MIB:.1f}/{total / _MIB:.1f} MiB ({pct}%)",
                            flush=True,
                        )


def ensure_llama_server(
    runtime_root: Path | None = None,
    *,
    backend: str = "vulkan",
    force_download: bool = False,
) -> tuple[Path, str]:
    """Ensure a working `llama-server` binary is installed locally; return `(exe_path, active_backend)`.

    On Windows, downloads the official prebuilt `llama-*-bin-win-vulkan-x64.zip` release (~31 MB)
    into `%LOCALAPPDATA%\\kaillm\\runtime\\llama-vulkan\\`, verifies Vulkan device detection via
    `llama-server.exe --list-devices`, and automatically falls back to `llama-*-bin-win-cpu-x64.zip`
    if Vulkan is unavailable on the host.
    """
    root = (runtime_root or vulkan_runtime_root()).expanduser().resolve()
    if not force_download:
        existing, ex_backend = find_llama_server(root)
        if existing is not None and (backend == "cpu" or ex_backend == backend or ex_backend == "vulkan"):
            return existing, ex_backend

    if not IS_WINDOWS:
        found = shutil.which("llama-server")
        if found:
            return Path(found), backend
        raise RuntimeError(
            "No NVIDIA CUDA GPU detected and `llama-server` was not found on PATH. "
            "Install llama.cpp or set KAILLM_LLAMA_SERVER=/path/to/llama-server."
        )

    def _install_one(kind: str) -> Path:
        tag, filename, url = resolve_llama_cpp_release_asset(backend=kind)
        target_dir = root / f"llama-{kind}"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="kaillm-llama-", dir=root) as tmp:
            tmp_dir = Path(tmp)
            archive = tmp_dir / filename
            print(f"  Fetching official llama.cpp {tag} ({kind}) binary from GitHub...", flush=True)
            _download_with_progress(url, archive, label=filename)
            staged = tmp_dir / "extracted"
            _extract_zip_safely(archive, staged)
            hits = list(staged.rglob("llama-server.exe"))
            if not hits:
                raise RuntimeError(f"Downloaded archive {filename} did not contain llama-server.exe")
            bin_dir = hits[0].parent
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
            shutil.copytree(bin_dir, target_dir, dirs_exist_ok=True)
            manifest = {
                "schema": "kaillm-llama-runtime-v1",
                "backend": kind,
                "tag": tag,
                "asset": filename,
                "url": url,
                "installed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            (target_dir / "runtime-manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
        return target_dir / "llama-server.exe"

    if backend == "vulkan":
        exe = _install_one("vulkan")
        devs = probe_llama_server_devices(exe)
        if devs:
            print(
                f"  Verified Vulkan GPU: {devs[0]['name']} ({devs[0]['total_memory_MiB']} MiB)",
                flush=True,
            )
            return exe, "vulkan"
        # Check if executable itself runs (even if Vulkan driver isn't active, Vulkan binary can still run -ngl 0).
        try:
            probe = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=10, check=False)
            if probe.returncode == 0:
                print(
                    "  Note: Vulkan GPU was not enumerated by llama-server; running with CPU fallback "
                    "(update Intel/AMD graphics drivers to enable Vulkan GPU acceleration).",
                    flush=True,
                )
                return exe, "cpu"
        except OSError:
            pass
        print("  Vulkan binary could not initialize on this system; installing CPU AVX2 binary...", flush=True)
        return _install_one("cpu"), "cpu"

    return _install_one("cpu"), "cpu"


def _read_gguf_header_stdlib(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Minimal pure-stdlib GGUF v2/v3 metadata + tensor-name reader (zero third-party deps)."""
    md: dict[str, Any] = {}
    tensor_names: list[str] = []

    def _read_str(f) -> str:
        n_b = f.read(8)
        if len(n_b) < 8:
            raise EOFError
        n = struct.unpack("<Q", n_b)[0]
        if n > 16 * 1024 * 1024:
            raise ValueError("String too large")
        return f.read(n).decode("utf-8", errors="replace")

    _SCALAR_FMTS = {
        0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
        4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
        10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
    }

    def _read_val(f, vtype: int, keep: bool):
        if vtype in _SCALAR_FMTS:
            fmt, sz = _SCALAR_FMTS[vtype]
            raw = f.read(sz)
            return struct.unpack(fmt, raw)[0] if keep else None
        if vtype == 8:
            if keep:
                return _read_str(f)
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, os.SEEK_CUR)
            return None
        if vtype == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in _SCALAR_FMTS:
                fmt, sz = _SCALAR_FMTS[et]
                if keep and cnt <= 64:
                    return [struct.unpack(fmt, f.read(sz))[0] for _ in range(cnt)]
                f.seek(cnt * sz, os.SEEK_CUR)
                return None
            for _ in range(cnt):
                _read_val(f, et, False)
            return None
        raise ValueError(f"Unknown GGUF value type {vtype}")

    _KEEP_KEYS = {
        "general.architecture",
        "general.name",
        "general.file_type",
    }

    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return md, tensor_names
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            return md, tensor_names
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            keep = (
                key in _KEEP_KEYS
                or key.endswith((".block_count", ".context_length", ".expert_count", ".expert_used_count"))
                or key.startswith("kaillm.")
            )
            val = _read_val(f, vtype, keep)
            if keep and val is not None:
                md[key] = val
        # Read up to 4096 tensor names to detect custom ITQ/YAQA codecs quickly.
        for _ in range(min(n_tensors, 4096)):
            tname = _read_str(f)
            tensor_names.append(tname)
            n_dims = struct.unpack("<I", f.read(4))[0]
            f.seek(n_dims * 8 + 4 + 8, os.SEEK_CUR)
    return md, tensor_names


def _is_host_engram_only_shard_stdlib(path: Path) -> bool:
    """Return True if a GGUF shard holds only the lazy host-mmap `per_layer_token_embd.weight` table."""
    try:
        _, tnames = _read_gguf_header_stdlib(path)
        return len(tnames) == 1 and tnames[0] == "per_layer_token_embd.weight"
    except Exception:
        return False


def inspect_gguf_vulkan_compat(model: str | Path) -> tuple[bool, str | None, dict[str, Any]]:
    """Inspect a local model path for Vulkan / CPU (`llama-server`) compatibility."""
    p = Path(model)
    info: dict[str, Any] = {"total_weight_bytes": 0, "host_engram_bytes": 0, "shards": 1}

    if p.is_dir():
        return (
            False,
            f"Directory checkpoint '{p.name}' (Humming / EXL3 / safetensors) requires an NVIDIA CUDA GPU. "
            "On Windows Intel Arc / AMD Vulkan or CPU, serve a standard `.gguf` file (Dondon or Unsloth GGUF), "
            "or run `kaillm deploy` to pick a compatible checkpoint.",
            info,
        )

    if not p.is_file():
        # Remote/dry-run check based on filename heuristics only.
        low = str(model).lower()
        if "chimachima" in low or "kaiptq" in low or "dokidoki" in low or "exl3" in low:
            return (
                False,
                "Chimachima (kaiPTQ ITQ) / Dokidoki / EXL3 checkpoints require an NVIDIA CUDA GPU. "
                "On Intel Arc / Vulkan or CPU, choose a standard GGUF (Dondon or Unsloth) checkpoint instead.",
                info,
            )
        return True, None, info

    # Sum split shard sizes if this is a multi-part GGUF, keeping lazy host-mmap Engram shards separate.
    m_split = _SPLIT_SHARD_RE.match(p.name)
    if m_split:
        prefix, _, total_s = m_split.groups()
        n_shards = int(total_s)
        total_b = 0
        engram_b = 0
        for idx in range(1, n_shards + 1):
            sp = p.parent / f"{prefix}-{idx:05d}-of-{total_s}.gguf"
            if sp.is_file():
                sz = sp.stat().st_size
                if _is_host_engram_only_shard_stdlib(sp):
                    engram_b += sz
                else:
                    total_b += sz
        info["total_weight_bytes"] = total_b or p.stat().st_size
        info["host_engram_bytes"] = engram_b
        info["shards"] = n_shards
    else:
        info["total_weight_bytes"] = p.stat().st_size

    try:
        md, tnames = _read_gguf_header_stdlib(p)
    except Exception:
        md, tnames = {}, []

    arch = str(md.get("general.architecture") or "").strip().lower()
    info["architecture"] = arch
    if arch:
        for suffix, key in (
            (".block_count", "block_count"),
            (".context_length", "context_length"),
            (".expert_count", "expert_count"),
            (".expert_used_count", "expert_used_count"),
        ):
            if f"{arch}{suffix}" in md:
                info[key] = int(md[f"{arch}{suffix}"])

    has_itq = any(".itq." in n or ".yaqa." in n for n in tnames)
    if has_itq:
        return (
            False,
            f"'{p.name}' uses kaiLLM's custom Chimachima ITQ/YAQA tensor codec, which requires an NVIDIA CUDA GPU. "
            "On Intel Arc / Vulkan or CPU, use a standard GGUF checkpoint (e.g. Dondon GGUF or Unsloth GGUF) — "
            "run `kaillm deploy` to list Vulkan-compatible checkpoints for your laptop.",
            info,
        )

    if arch in VULKAN_UNSUPPORTED_ARCHS:
        return (
            False,
            f"Architecture '{arch}' currently requires an NVIDIA CUDA GPU in kaiLLM. "
            "Run `kaillm deploy` to select a Vulkan-compatible GGUF model (such as Inkling 2 Mini Dondon, "
            "Qwen3.8-27B, Qwen4-35B-A3B Dondon/Unsloth, Nanbeige4.3-3B, or LFM3-1.7B).",
            info,
        )

    return True, None, info


def _flag_value(args: list[str], flag: str) -> str | None:
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            return args[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _estimate_vulkan_kv_bytes(arch: str, ctx_tokens: int, *, q8_kv: bool) -> int:
    bpt_bf16 = {
        "qwen4exp": 30_720,
        "inkling2_loop": 36_864,
        "qwen35": 49_152,
        "qwen35moe": 32_768,
        "qwen3moe": 32_768,
        "qwen3": 65_536,
        "lfm2": 16_384,
        "lfm3": 16_384,
        "nanbeige": 32_768,
    }.get(arch, 40_960)
    scale = 0.55 if q8_kv else 1.0
    return int(ctx_tokens * bpt_bf16 * scale) + 256 * _MIB


def build_vulkan_serve_command(
    args: Any,
    forwarded: list[str],
    *,
    model: str,
    llama_server: Path,
    gpu: dict[str, Any],
    ple: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build deterministic `llama-server` command + env for Windows Vulkan / CPU serving."""
    ok, err, info = inspect_gguf_vulkan_compat(model)
    if not ok:
        raise ValueError(err or f"Checkpoint '{model}' is not compatible with the Vulkan/CPU backend.")

    if ple and not getattr(args, "dry_run", False):
        print(
            "kaiLLM (Vulkan/CPU): ignoring CUDA-only --ple flag (standard Dondon/Unsloth Qwen4 GGUFs "
            "bundle their Engram table inside the GGUF shards).",
            file=sys.stderr,
        )

    backend = str(gpu.get("backend") or "vulkan").lower()
    arch = str(info.get("architecture") or "").lower()
    weight_bytes = int(info.get("total_weight_bytes") or 0)
    block_count = int(info.get("block_count") or 32)
    expert_count = int(info.get("expert_count") or 0)
    native_ctx = int(info.get("context_length") or 0)

    vram_mib = int(gpu.get("total_memory_MiB") or 0)
    vram_bytes = vram_mib * _MIB
    avail_ram_gib = available_host_ram_gib() or total_host_ram_gib() or 16.0
    unified = bool(gpu.get("unified_memory", False))

    req_ctx = int(getattr(args, "max_model_len", 32768) or 32768)
    if native_ctx > 0:
        req_ctx = min(req_ctx, native_ctx)
    # Keep default laptop context practical when user didn't pass an explicit --max-model-len.
    req_seqs = int(getattr(args, "max_num_seqs", 1) or 1)
    # In llama-server, `-c` is split across `-np` parallel slots; default to 1 slot on laptops
    # unless the user explicitly requested a small batch (e.g. 2-4), so the full context is usable.
    np_slots = 1 if req_seqs >= 16 else max(1, min(req_seqs, 4))

    kv_flag = (_flag_value(forwarded, "--kv-cache-dtype") or "auto").lower()
    use_q8_kv = kv_flag in ("fp8", "fp8_e4m3", "q8_0", "q8", "int8") or (
        kv_flag == "auto" and (vram_mib <= 20 * 1024 or unified)
    )

    # Cap total context so weights + KV fit safely within usable GPU/RAM memory.
    usable_gpu_bytes = int(vram_bytes * (0.85 if unified else 0.88)) if vram_bytes > 0 else 0
    usable_ram_bytes = int(avail_ram_gib * _GIB * 0.82)
    effective_pool = max(usable_gpu_bytes, usable_ram_bytes)
    if weight_bytes > 0 and effective_pool > 0:
        kv_headroom = max(512 * _MIB, effective_pool - int(weight_bytes * 1.08) - 512 * _MIB)
        while req_ctx > 4096 and _estimate_vulkan_kv_bytes(arch, req_ctx * np_slots, q8_kv=use_q8_kv) > kv_headroom:
            req_ctx = max(4096, (req_ctx // 2 // 1024) * 1024)

    total_ctx = req_ctx * np_slots
    est_kv = _estimate_vulkan_kv_bytes(arch, total_ctx, q8_kv=use_q8_kv)

    # Decide Vulkan layer offload (`-ngl`) and optional MoE CPU offload (`--n-cpu-moe`).
    ngl = 0
    n_cpu_moe: int | None = None
    offload_note: str | None = None
    if backend == "vulkan" and usable_gpu_bytes > 0:
        if weight_bytes <= 0 or (weight_bytes + est_kv + 512 * _MIB) <= usable_gpu_bytes:
            ngl = 99
        elif expert_count > 0:
            # Hybrid Vulkan + CPU MoE offload: keep attention, norms, embeddings, KV cache, and
            # as many MoE layers as fit on Intel Arc / AMD Vulkan, spilling only excess experts to RAM!
            ngl = 99
            overflow_frac = min(1.0, max(0.15, (weight_bytes + est_kv + 768 * _MIB - usable_gpu_bytes) / max(weight_bytes * 0.82, 1)))
            n_cpu_moe = max(1, min(block_count, int(round(block_count * overflow_frac))))
            offload_note = (
                f"kaiLLM (Vulkan): model ({weight_bytes / _GIB:.1f} GiB) exceeds Vulkan pool "
                f"({vram_mib / 1024:.1f} GiB) — offloading {n_cpu_moe}/{block_count} MoE expert layers "
                f"to CPU RAM (--n-cpu-moe {n_cpu_moe}) while keeping attention & KV on {gpu['name']}."
            )
        else:
            avail_for_w = max(0, usable_gpu_bytes - est_kv - 512 * _MIB)
            frac = max(0.0, min(1.0, avail_for_w / max(weight_bytes, 1)))
            ngl = max(0, min(block_count, int(block_count * frac)))
            offload_note = (
                f"kaiLLM (Vulkan): model ({weight_bytes / _GIB:.1f} GiB) exceeds Vulkan pool "
                f"({vram_mib / 1024:.1f} GiB) — placing {ngl}/{block_count} layers on {gpu['name']} "
                "and spilling the remainder to CPU RAM."
            )

    if offload_note and not getattr(args, "dry_run", False):
        print(offload_note, file=sys.stderr, flush=True)

    served_name = (
        getattr(args, "served_model_name", None)
        or _flag_value(forwarded, "--served-model-name")
        or "kaillm"
    )
    host = str(getattr(args, "host", "127.0.0.1") or "127.0.0.1")
    port = int(getattr(args, "port", 8000) or 8000)

    cmd = [
        str(llama_server),
        "-m", str(model),
        "--host", host,
        "--port", str(port),
        "--alias", served_name,
        "-c", str(total_ctx),
        "-np", str(np_slots),
        "-ngl", str(ngl),
        "--flash-attn", "on",
        "--jinja",
    ]
    if use_q8_kv:
        cmd.extend(["-ctk", "q8_0", "-ctv", "q8_0"])
    if n_cpu_moe is not None:
        cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])
    if backend == "cpu":
        n_threads = max(1, (os.cpu_count() or 4) - 1)
        cmd.extend(["-t", str(n_threads)])

    # Forward explicit llama-server compatible flags if passed by advanced users.
    pass_flags = {"-t", "--threads", "-b", "--batch-size", "-ub", "--ubatch-size", "--seed", "--reasoning-budget"}
    i = 0
    while i < len(forwarded):
        tok = forwarded[i]
        if tok in pass_flags and i + 1 < len(forwarded):
            cmd.extend([tok, forwarded[i + 1]])
            i += 2
            continue
        i += 1

    env = dict(os.environ)
    env["KAILLM_ACTIVE_BACKEND"] = backend

    if getattr(args, "dry_run", False):
        summary = {
            "backend": backend,
            "gpu": gpu,
            "model": str(model),
            "command": cmd,
            "context_per_slot": req_ctx,
            "parallel_slots": np_slots,
            "gpu_layers": ngl,
            "n_cpu_moe": n_cpu_moe,
            "q8_kv": use_q8_kv,
        }
        return [sys.executable, "-c", "import sys; print(sys.argv[1])", json.dumps(summary, indent=2)], env

    if not getattr(args, "dry_run", False):
        print(
            f"kaiLLM ({backend.upper()}): starting {gpu['name']} · ctx={req_ctx:,} (slots={np_slots}) · "
            f"ngl={ngl}" + (f" · n_cpu_moe={n_cpu_moe}" if n_cpu_moe else "") +
            (" · KV=q8_0" if use_q8_kv else " · KV=f16") +
            f"\n  OpenAI API & Web UI: http://{host}:{port}/",
            file=sys.stderr,
            flush=True,
        )
    return cmd, env


def _replace_cli_value(cmd: list[str], flag: str, new_value: str) -> tuple[list[str], str | None]:
    out = list(cmd)
    for i, tok in enumerate(out):
        if tok == flag and i + 1 < len(out):
            prev = out[i + 1]
            out[i + 1] = new_value
            return out, prev
    return out, None


def _remove_cli_flag(cmd: list[str], flag: str, *, has_value: bool = True) -> tuple[list[str], bool]:
    out: list[str] = []
    removed = False
    i = 0
    while i < len(cmd):
        if cmd[i] == flag:
            removed = True
            i += 2 if has_value else 1
            continue
        out.append(cmd[i])
        i += 1
    return out, removed


def serve_vulkan_with_auto_adjust(
    command: list[str],
    environment: dict[str, str],
    *,
    max_retries: int = 3,
) -> int:
    """Run `llama-server` and transparently recover from Vulkan OOM or unsupported CLI flags."""
    cur_cmd = list(command)
    active_proc: list[subprocess.Popen | None] = [None]

    def _forward_sig(_signum, _frame):
        p = active_proc[0]
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except OSError:
                pass

    prev_sigterm = None
    if hasattr(signal, "SIGTERM"):
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _forward_sig)
        except (ValueError, OSError):
            prev_sigterm = None

    try:
        for attempt in range(max_retries + 1):
            ring: list[str] = []
            started = False
            proc = subprocess.Popen(
                cur_cmd,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
            )
            active_proc[0] = proc
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    if not started:
                        ring.append(line)
                        if len(ring) > 120:
                            ring.pop(0)
                        low_line = line.lower()
                        if "server is listening on" in low_line or "http server listening" in low_line:
                            started = True
                            ring.clear()
                rc = int(proc.wait())
            except KeyboardInterrupt:
                try:
                    proc.terminate()
                    proc.wait(timeout=15)
                except (OSError, subprocess.SubprocessError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                return 130
            finally:
                active_proc[0] = None

            if rc == 0 or started or attempt >= max_retries:
                return rc

            tail = "".join(ring).lower()
            # 1. If an older llama-server doesn't recognize --n-cpu-moe or --flash-attn on, strip and retry.
            if "invalid argument" in tail or "unknown argument" in tail or "error: invalid" in tail:
                if "--n-cpu-moe" in tail:
                    cur_cmd, removed = _remove_cli_flag(cur_cmd, "--n-cpu-moe", has_value=True)
                    if removed:
                        cur_cmd, _ = _replace_cli_value(cur_cmd, "-ngl", "16")
                        print("kaiLLM (Vulkan): retrying without --n-cpu-moe (partial -ngl 16)...", file=sys.stderr, flush=True)
                        continue
                if "--flash-attn" in tail:
                    cur_cmd, removed = _remove_cli_flag(cur_cmd, "--flash-attn", has_value=True)
                    if removed:
                        print("kaiLLM (Vulkan): retrying without --flash-attn...", file=sys.stderr, flush=True)
                        continue
                if "--jinja" in tail:
                    cur_cmd, removed = _remove_cli_flag(cur_cmd, "--jinja", has_value=False)
                    if removed:
                        print("kaiLLM (Vulkan): retrying without --jinja...", file=sys.stderr, flush=True)
                        continue

            # 2. Vulkan OOM / allocation failure -> halve context or step down GPU layers (eventually CPU).
            if any(
                m in tail
                for m in (
                    "out of memory",
                    "outofdevicememory",
                    "failed to allocate",
                    "vulkan",
                    "cannot allocate",
                )
            ):
                prev_ngl_s = _flag_value(cur_cmd, "-ngl")
                prev_ctx_s = _flag_value(cur_cmd, "-c")
                prev_ngl = int(prev_ngl_s) if (prev_ngl_s and prev_ngl_s.isdigit()) else 0
                prev_ctx = int(prev_ctx_s) if (prev_ctx_s and prev_ctx_s.isdigit()) else 8192
                if prev_ctx > 8192:
                    new_ctx = max(4096, (prev_ctx // 2 // 1024) * 1024)
                    cur_cmd, _ = _replace_cli_value(cur_cmd, "-c", str(new_ctx))
                    print(
                        f"kaiLLM (Vulkan): memory limit hit on startup; adjusting context -c {prev_ctx} -> {new_ctx}...",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                if prev_ngl > 0:
                    new_ngl = 16 if prev_ngl > 24 else 0
                    cur_cmd, _ = _replace_cli_value(cur_cmd, "-ngl", str(new_ngl))
                    cur_cmd, _ = _remove_cli_flag(cur_cmd, "--n-cpu-moe", has_value=True)
                    mode_lbl = f"partial GPU offload (-ngl {new_ngl})" if new_ngl > 0 else "CPU-only (-ngl 0)"
                    print(
                        f"kaiLLM (Vulkan): GPU memory limit hit; falling back to {mode_lbl}...",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
            return rc
        return 1
    finally:
        if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError):
                pass
