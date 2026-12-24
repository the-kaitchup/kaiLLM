# SPDX-License-Identifier: Apache-2.0
"""One-click `kaillm serve` / `kaillm deploy` launcher for Mistral 5 Nano Preview (`nemochonk` / `mistral5`).

Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) runs on Mistral's vLLM fork
(`Mistral5-NemoChonk-Preview`) with kaiLLM's `mistral5_gguf` runtime plugin on `PYTHONPATH`.
This module auto-detects `nemochonk`/`mistral5` GGUFs, lazily bootstraps an isolated Mistral 5
fork venv on first use (respecting `$KAILLM_MISTRAL5_VENV`), caches `params.json` + `tekken.json`,
builds a deterministic per-GGUF serve dir via `make_serve_dir`, and constructs the exact vLLM
server command & environment.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from ._platform import IS_WINDOWS, find_nvcc

MISTRAL5_FORK_REPO = "https://github.com/mistral/Mistral5-NemoChonk-Preview.git"
MISTRAL5_PRECOMPILED_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"
MISTRAL5_OFFICIAL_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
MISTRAL5_ARCHS = frozenset({"nemochonk", "mistral5"})


def is_mistral5_gguf(model_path: str | Path) -> bool:
    """Return True when `model_path` is a local GGUF declaring `nemochonk` or `mistral5`."""
    p = Path(str(model_path)).expanduser()
    if not p.is_file():
        return False
    from .cli import _read_gguf_kv_header

    try:
        md = _read_gguf_kv_header(p)
    except Exception:
        return False
    arch = str(md.get("general.architecture") or "").strip().lower()
    return arch in MISTRAL5_ARCHS


def _first_safetensors_header_keys(root: Path) -> set[str]:
    """Read key names from a safetensors index JSON or first shard header without reading weights."""
    import struct

    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_p = root / idx_name
        if idx_p.is_file():
            try:
                wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map")
                if isinstance(wm, dict) and wm:
                    return set(wm.keys())
            except (OSError, ValueError):
                pass
    for sf in sorted(root.glob("*.safetensors")):
        if sf.name.lower().startswith("cal_trace"):
            continue
        try:
            with sf.open("rb") as fh:
                raw = fh.read(8)
                if len(raw) != 8:
                    continue
                hlen = struct.unpack("<Q", raw)[0]
                if 2 <= hlen <= 256 * 1024 * 1024:
                    hdr = json.loads(fh.read(hlen).decode("utf-8"))
                    if isinstance(hdr, dict):
                        return set(hdr.keys())
        except (OSError, ValueError, struct.error):
            continue
    return set()


def is_mistral5_quant_dir(model_path: str | Path) -> bool:
    """Return True when `model_path` is a local Mistral 5 quantized safetensors directory:
    EXL3 (`turboderp`), OXIL-Q3 / OXIL-FITQ (`oxil-engine`), or Sushi-STQ (`Xylolabs`/`beamster`)."""
    p = Path(str(model_path)).expanduser()
    if not p.is_dir():
        return False
    # 1) Mistral 5 / NemoChonk EXL3 (`config.json` + `.trellis`)
    cfg_p = p / "config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        tc = cfg.get("text_config") or cfg
        mt = str(tc.get("model_type") or cfg.get("model_type") or "").lower()
        archs = [str(a) for a in (cfg.get("architectures") or ())]
        is_m5 = mt in ("nemochonk", "nemochonk_text", "mistral5") or any(
            ("NemoChonk" in a or "MistralLarge5" in a) for a in archs
        )
        if is_m5:
            qcfg = cfg.get("quantization_config") or {}
            if str(qcfg.get("quant_method") or "").lower() == "exl3" or "exl3_dense" in qcfg:
                return True
            if any(k.endswith(".trellis") for k in _first_safetensors_header_keys(p)):
                return True

    # 2) Mistral 5 native `params.json` + safetensors (OXIL-Q3, OXIL-FITQ, Sushi-STQ)
    params_p = p / "params.json"
    if params_p.is_file():
        try:
            params = json.loads(params_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            params = {}
        pat = params.get("hybrid_layer_pattern")
        is_m5_params = (
            isinstance(pat, str)
            and "M" in pat
            and "*" in pat
            and isinstance(params.get("gdp"), dict)
            and isinstance(params.get("dsa"), dict)
            and isinstance(params.get("moe"), dict)
        )
        if is_m5_params:
            if (
                (p / "omlx_oqh.json").is_file()
                or isinstance(params.get("oxil_quant"), dict)
                or isinstance(params.get("sushi_mistral5_pack"), dict)
            ):
                return True
            keys = _first_safetensors_header_keys(p)
            if any(k.endswith((".trellis_pm", ".tq_words", ".qweight", ".trellis")) for k in keys):
                return True
    return False


def is_mistral5_model(model_path: str | Path) -> bool:
    """Return True when `model_path` is any kaiLLM-supported Mistral 5 checkpoint (GGUF, Maya, Gyro,
    EXL3, OXIL-Q3, OXIL-FITQ, or Sushi-STQ)."""
    return is_mistral5_gguf(model_path) or is_mistral5_quant_dir(model_path)


def _mistral5_data_root() -> Path:
    env_dir = os.environ.get("KAILLM_MISTRAL5_HOME")
    if env_dir:
        return Path(env_dir).expanduser()
    if IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local).expanduser() if local else (Path.home() / "AppData" / "Local")
        return base / "kaillm" / "mistral5"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "kaillm" / "mistral5"


def _mistral5_cache_root() -> Path:
    if IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local).expanduser() if local else (Path.home() / "AppData" / "Local")
        return base / "kaillm" / "cache" / "mistral5"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "kaillm" / "mistral5"


def find_mistral5_python() -> Path | None:
    """Locate an existing Mistral 5 vLLM fork Python interpreter."""
    env_venv = os.environ.get("KAILLM_MISTRAL5_VENV")
    candidates: list[Path] = []
    if env_venv:
        v = Path(env_venv).expanduser()
        candidates.append(v / ("Scripts/python.exe" if IS_WINDOWS else "bin/python"))
    root = _mistral5_data_root()
    candidates.append(root / "venv" / ("Scripts/python.exe" if IS_WINDOWS else "bin/python"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _find_existing_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    candidates: list[Path] = [
        Path.home() / ".local" / "bin" / "uv",
        Path.home() / ".cargo" / "bin" / "uv",
        Path("/usr/local/bin/uv"),
        Path(sys.executable).resolve().parent / "uv",
        _mistral5_data_root() / "bin" / "uv",
        _mistral5_data_root() / "uv-pkg" / "bin" / "uv",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _ensure_uv() -> str:
    found = _find_existing_uv()
    if found:
        return found
    if not IS_WINDOWS:
        # Auto-bootstrap standalone `uv` into our managed Mistral 5 data dir so
        # `kaillm serve <NemoChonk-Nano>` works out-of-the-box on fresh Linux machines
        # where `uv` is not pre-installed on PATH.
        bin_dir = _mistral5_data_root() / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        uv_target = bin_dir / "uv"
        try:
            print(
                f"kaiLLM: `uv` not found on PATH; bootstrapping standalone uv into {bin_dir}...",
                file=sys.stderr,
                flush=True,
            )
            install_script = None
            curl_bin = shutil.which("curl")
            if curl_bin:
                res = subprocess.run(
                    [curl_bin, "-LsSf", "https://astral.sh/uv/install.sh"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    install_script = res.stdout
            if not install_script:
                import urllib.request

                with urllib.request.urlopen("https://astral.sh/uv/install.sh", timeout=60) as resp:
                    install_script = resp.read().decode("utf-8", errors="replace")
            if install_script:
                env = {
                    **os.environ,
                    "UV_UNMANAGED_INSTALL": str(bin_dir),
                    "INSTALLER_NO_MODIFY_PATH": "1",
                }
                subprocess.run(
                    ["sh"],
                    input=install_script,
                    text=True,
                    env=env,
                    timeout=180,
                    check=True,
                )
                if uv_target.is_file() and os.access(uv_target, os.X_OK):
                    return str(uv_target)
        except Exception as exc:
            print(f"kaiLLM: standalone uv install failed ({exc}); trying pip fallback...", file=sys.stderr, flush=True)

        # Fallback: install `uv` wheel via `pip` into a private target directory if pip exists
        try:
            pkg_dir = _mistral5_data_root() / "uv-pkg"
            res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(pkg_dir), "uv"],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            pip_uv = pkg_dir / "bin" / "uv"
            if res.returncode == 0 and pip_uv.is_file() and os.access(pip_uv, os.X_OK):
                return str(pip_uv)
        except Exception:
            pass

    raise RuntimeError(
        "Mistral 5 Nano auto-bootstrap requires `uv` on PATH and automatic download failed. "
        "Install uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`) or set `KAILLM_MISTRAL5_VENV` "
        "to an existing Mistral5-NemoChonk-Preview Python environment (see docs/mistral5.md)."
    )


def ensure_mistral5_venv() -> Path:
    """Return the Mistral 5 fork venv Python, bootstrapping it on demand if missing."""
    existing = find_mistral5_python()
    if existing is not None:
        return existing
    if IS_WINDOWS:
        raise RuntimeError(
            "Automatic Mistral 5 fork bootstrap is currently Linux-only. "
            "Set `KAILLM_MISTRAL5_VENV` to a prebuilt Mistral5-NemoChonk-Preview venv."
        )
    uv_bin = _ensure_uv()
    root = _mistral5_data_root()
    src_dir = root / "Mistral5-NemoChonk-Preview"
    venv_dir = root / "venv"
    py = venv_dir / "bin" / "python"
    root.mkdir(parents=True, exist_ok=True)

    print(f"kaiLLM: bootstrapping isolated Mistral 5 Nano runtime in {venv_dir}...", file=sys.stderr, flush=True)
    if not src_dir.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", MISTRAL5_FORK_REPO, str(src_dir)], check=True)
    subprocess.run([uv_bin, "venv", str(venv_dir), "--python", "3.12"], check=True)

    # Read torch pin from the fork's build requirements (e.g. torch==2.14.0)
    torch_pin = "torch==2.14.0"
    for req_file in (src_dir / "requirements/cuda.txt", src_dir / "requirements/build/cuda.txt"):
        if req_file.is_file():
            for line in req_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith(("torch==", "torch>=")):
                    torch_pin = s.split(";")[0].strip()
                    break

    installed_torch = False
    for idx_url in ("https://download.pytorch.org/whl/cu130", "https://download.pytorch.org/whl/cu128"):
        res = subprocess.run(
            [uv_bin, "pip", "install", "--python", str(py), torch_pin, "--index-url", idx_url],
            check=False,
        )
        if res.returncode == 0:
            installed_torch = True
            break
    if not installed_torch:
        subprocess.run([uv_bin, "pip", "install", "--python", str(py), "torch"], check=True)

    subprocess.run(
        [
            uv_bin, "pip", "install", "--python", str(py),
            "setuptools>=78.1.1,<81.0.0", "setuptools-rust>=1.9.0,<1.14",
            "setuptools-scm", "packaging", "wheel", "jinja2", "ninja", "cmake",
        ],
        check=True,
    )
    env = {
        **os.environ,
        "VLLM_USE_PRECOMPILED": "1",
        "VLLM_PRECOMPILED_WHEEL_COMMIT": MISTRAL5_PRECOMPILED_COMMIT,
    }
    subprocess.run(
        [uv_bin, "pip", "install", "--python", str(py), "-e", str(src_dir), "--no-build-isolation"],
        env=env,
        check=True,
    )
    subprocess.run(
        [uv_bin, "pip", "install", "--python", str(py), "huggingface_hub", "hf_xet", "gguf"],
        check=True,
    )
    return py


def wire_mistral5_plugin_dir(payload_root: Path) -> Path:
    """Create a lightweight `PYTHONPATH` entry exposing kaiLLM's `vllm_gguf_plugin` entry point."""
    rt_dir = _mistral5_cache_root() / "plugin-rt"
    dist_info = rt_dir / "kaillm_gguf_plugin-0.1.0.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    ep = dist_info / "entry_points.txt"
    ep.write_text("[vllm.general_plugins]\nkaillm_gguf = vllm_gguf_plugin:register\n", encoding="utf-8")

    plugin_src = payload_root / "vllm_gguf_plugin"
    plugin_dst = rt_dir / "vllm_gguf_plugin"
    if plugin_dst.is_symlink() or plugin_dst.is_file():
        plugin_dst.unlink()
    if not plugin_dst.exists():
        try:
            os.symlink(str(plugin_src.resolve()), str(plugin_dst))
        except OSError:
            shutil.copytree(plugin_src.resolve(), plugin_dst, dirs_exist_ok=True)

    gguf_src = payload_root / "gguf-reader" / "gguf"
    gguf_dst = rt_dir / "gguf"
    if gguf_src.is_dir():
        if gguf_dst.is_symlink() or gguf_dst.is_file():
            gguf_dst.unlink()
        if not gguf_dst.exists():
            try:
                os.symlink(str(gguf_src.resolve()), str(gguf_dst))
            except OSError:
                shutil.copytree(gguf_src.resolve(), gguf_dst, dirs_exist_ok=True)
    return rt_dir


def _gguf_serve_dir_key(gguf_path: Path) -> str:
    if gguf_path.is_dir():
        parts: list[str] = [str(gguf_path.resolve())]
        for p in sorted(gguf_path.iterdir()):
            if not p.is_file():
                continue
            low = p.name.lower()
            if low.startswith("cal_trace"):
                continue
            if low.endswith(".safetensors") or p.name in (
                "config.json", "params.json", "omlx_oqh.json", "MANIFEST", "tekken.json",
                "model.safetensors.index.json", "consolidated.safetensors.index.json",
            ):
                st = p.stat()
                parts.append(f"{p.name}:{st.st_size}:{st.st_mtime_ns}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
    st = gguf_path.stat()
    raw = f"{gguf_path.resolve()}:{st.st_size}:{st.st_mtime_ns}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _find_mistral5_cuda_home(python_exe: Path) -> Path | None:
    """Locate a CUDA toolkit (`nvcc`) usable by the Mistral 5 venv (venv wheels first, then env/system).

    Checking the venv's own `nvidia/cu13` / `nvidia/cuda_nvcc` wheels BEFORE `$CUDA_HOME` or
    `/usr/local/cuda` guarantees the `nvcc` major/minor version matches the venv's PyTorch build
    (e.g. `torch==2.14.0+cu130` running inside a CUDA 12.8 container).
    """
    nvcc_exe = "nvcc.exe" if IS_WINDOWS else "nvcc"

    # 1. Prefer the venv's own matching nvidia/cu13 or nvidia/cuda_nvcc wheels first!
    # Do NOT call `.resolve()` on `python_exe`: uv venvs symlink bin/python to the base CPython!
    venv_root = Path(os.path.abspath(str(python_exe))).parent.parent
    lib_dir = venv_root / ("Lib/site-packages" if IS_WINDOWS else "lib")
    site_candidates: list[Path] = []
    if IS_WINDOWS:
        site_candidates.append(lib_dir)
    elif lib_dir.is_dir():
        site_candidates.extend(sorted(lib_dir.glob("python*/site-packages")))
    for sp in site_candidates:
        for rel in ("nvidia/cu13", "nvidia/cuda_nvcc"):
            cand = sp / rel
            if (cand / "bin" / nvcc_exe).is_file():
                return cand.resolve()

    # 2. Fallback to configured CUDA_HOME / system nvcc
    env_home = os.environ.get("CUDA_HOME") or (os.environ.get("CUDA_PATH") if IS_WINDOWS else None)
    if env_home and (Path(env_home) / "bin" / nvcc_exe).is_file():
        return Path(env_home).resolve()

    found = find_nvcc()
    if found:
        return Path(found).resolve().parents[1]
    for sys_home in (Path("/usr/local/cuda"),):
        if (sys_home / "bin" / nvcc_exe).is_file():
            return sys_home.resolve()
    return None


def _probe_mistral5_c_gguf(python_exe: Path, plugin_rt_dir: Path) -> bool:
    """Return True if `vllm_gguf_plugin._C_gguf` imports cleanly in `python_exe` with required ops."""
    from . import gguf_extension as ge

    probe_code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import torch; import vllm_gguf_plugin._C_gguf; "
        "ns = torch.ops._C_gguf; "
        "ok = all(hasattr(ns, op) for op in sys.argv[2:]); "
        "sys.exit(0 if ok else 2)"
    )
    try:
        res = subprocess.run(
            [str(python_exe), "-c", probe_code, str(plugin_rt_dir), *ge.REQUIRED_OPS],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=90,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_mistral5_c_gguf(
    python_exe: Path,
    payload_root: Path,
    plugin_rt_dir: Path,
    *,
    device: str = "0",
) -> bool:
    """Verify or auto-build `vllm_gguf_plugin._C_gguf` for the Mistral 5 venv on Turing/Ampere/Ada GPUs.

    On compute capabilities 7.5/8.0/8.6/8.9, `_C_gguf` provides native dp4a linear & MoE kernels
    (avoiding ~+68 ms/tok Triton fallbacks). Skips cleanly on Blackwell/Hopper (where native
    kernels are used) and never fails server launch if nvcc or a host C++ compiler is unavailable.
    """
    if IS_WINDOWS or os.environ.get("KAILLM_SKIP_C_GGUF_BUILD", "").strip().lower() in ("1", "true", "yes", "on"):
        return False

    from . import gguf_extension as ge

    dev_idx = str(device).split(",")[0].strip() or "0"
    capability = ge.gpu_capability(dev_idx)
    if not ge.wanted(capability, payload_root):
        return False

    plugin_dir = payload_root / "vllm_gguf_plugin"
    csrc_dir = plugin_dir / "csrc"
    if not csrc_dir.is_dir():
        return False

    src_hash = ge.csrc_sha256(payload_root)
    ext_path = plugin_dir / ge.EXTENSION
    stamp_path = plugin_rt_dir / "_C_gguf.mistral5.json"

    # Fast path (< 2 ms): stamp matches current GPU arch, csrc hash, and venv Python.
    if ext_path.is_file() and stamp_path.is_file():
        try:
            st = json.loads(stamp_path.read_text(encoding="utf-8"))
            if (
                st.get("capability") == capability
                and st.get("csrc_sha256") == src_hash
                and st.get("python") == str(python_exe.resolve())
                and st.get("extension_sha256") == ge.file_sha256(ext_path)
            ):
                return True
        except (OSError, ValueError):
            pass

    # Next: if `_C_gguf` already exists and imports cleanly in the Mistral 5 venv (e.g. built by
    # install.sh for the same compute capability), record stamp and skip rebuild!
    if ext_path.is_file() and ge.up_to_date(capability, payload_root) and _probe_mistral5_c_gguf(python_exe, plugin_rt_dir):
        try:
            stamp_path.write_text(
                json.dumps(
                    {
                        "capability": capability,
                        "csrc_sha256": src_hash,
                        "python": str(python_exe.resolve()),
                        "extension_sha256": ge.file_sha256(ext_path),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
        return True

    cuda_home = _find_mistral5_cuda_home(python_exe)
    if cuda_home is None:
        print(
            f"kaiLLM: warning — `_C_gguf` missing for sm_{capability.replace('.', '')} and nvcc not found; "
            "Mistral 5 GGUF linears will use slower Triton fallbacks.",
            file=sys.stderr,
            flush=True,
        )
        return False

    print(
        f"kaiLLM: building native GGUF CUDA extension (`_C_gguf`) for sm_{capability.replace('.', '')} "
        f"in Mistral 5 runtime (one-time)...",
        file=sys.stderr,
        flush=True,
    )
    try:
        from .cuda_host_compiler import check_host_compiler

        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        compiler = check_host_compiler(env, cuda_home=str(cuda_home))
        if compiler is not None:
            if compiler["status"] in ("needs_compatible_gcc", "needs_msvc"):
                raise RuntimeError(compiler["message"])
            env.update(compiler["environment"])

        nvcc = cuda_home / "bin" / "nvcc"
        env.update(
            {
                "CUDA_HOME": str(cuda_home),
                "PATH": os.pathsep.join(
                    (str(cuda_home / "bin"), str(python_exe.parent), env.get("PATH", os.defpath))
                ),
                "TORCH_CUDA_ARCH_LIST": capability,
                "MAX_JOBS": env.get("MAX_JOBS") or str(max(1, min(4, os.cpu_count() or 1))),
            }
        )
        cuda_lib_dirs = [d for d in (cuda_home / "lib", cuda_home / "lib64") if d.is_dir()]
        if cuda_lib_dirs:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                filter(None, (*(str(d) for d in cuda_lib_dirs), env.get("LD_LIBRARY_PATH")))
            )

        # Select glibc-compatible CUDA headers if needed (e.g. glibc 2.43 + CUDA 13.0)
        try:
            selection = ge.load_cuda_toolchain(payload_root).select_cuda_headers(str(nvcc), str(cuda_home))
            if selection["identity"]["strategy"] != "stock":
                inc = selection["include_directory"]
                env["NVCC_PREPEND_FLAGS"] = " ".join(
                    filter(None, (env.get("NVCC_PREPEND_FLAGS", ""), "-I" + shlex.quote(inc)))
                )
        except Exception:
            pass

        # Probe target Python's build flags against host C++ compiler
        cxx = env.get("CXX") or "c++"
        flags_out = subprocess.run(
            [
                str(python_exe),
                "-c",
                "import json, shlex, sysconfig; "
                "vs = sysconfig.get_config_vars(); "
                "toks = [t for k in ('CFLAGS','CCSHARED','LDSHARED','LDCXXSHARED','LDFLAGS') "
                "if isinstance(vs.get(k), str) for t in shlex.split(vs[k]) if t.startswith('-')]; "
                "print(json.dumps(list(dict.fromkeys(toks))))",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        try:
            py_flags = json.loads(flags_out.stdout) if flags_out.returncode == 0 else []
        except ValueError:
            py_flags = []
        drop = ge.rejected_flags(cxx, py_flags, env)

        build_parent = _mistral5_cache_root()
        build_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="m5-c-gguf-", dir=build_parent) as tmp_str:
            work = Path(tmp_str)
            # If cuda_home has `libcudart.so.13` (or `.12`) without unversioned `libcudart.so`,
            # create a temporary symlink shim dir and expose it via LIBRARY_PATH + LDFLAGS!
            has_unversioned = any((d / "libcudart.so").exists() for d in cuda_lib_dirs)
            if not has_unversioned:
                for d in cuda_lib_dirs:
                    versioned = sorted(d.glob("libcudart.so.*"))
                    if versioned:
                        shim_dir = work / "libshim"
                        shim_dir.mkdir(exist_ok=True)
                        os.symlink(str(versioned[0].resolve()), str(shim_dir / "libcudart.so"))
                        env["LIBRARY_PATH"] = os.pathsep.join(
                            filter(None, (str(shim_dir), str(d), env.get("LIBRARY_PATH")))
                        )
                        env["LDFLAGS"] = " ".join(filter(None, (f"-L{shim_dir}", f"-L{d}", env.get("LDFLAGS", ""))))
                        break

            shutil.copytree(csrc_dir, work / "vllm_gguf_plugin/csrc")
            (work / "setup.py").write_text(
                ge.SETUP.format(drop=json.dumps(drop), sources=list(ge.SOURCES)),
                encoding="utf-8",
            )
            res = subprocess.run(
                [str(python_exe), "-I", "setup.py", "build_ext", "--inplace"],
                cwd=work,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=1800,
            )
            built = work / "vllm_gguf_plugin" / ge.EXTENSION
            if res.returncode != 0 or not built.is_file():
                tail = "\n".join(res.stdout.splitlines()[-12:])
                raise RuntimeError(f"build_ext exited {res.returncode}:\n{tail}")

            staged = plugin_dir / (ge.EXTENSION + ".tmp")
            shutil.copyfile(built, staged)
            staged.chmod(0o755)
            staged.replace(ext_path)

        if not _probe_mistral5_c_gguf(python_exe, plugin_rt_dir):
            ext_path.unlink(missing_ok=True)
            raise RuntimeError("built extension failed import/op verification")

        stamp_path.write_text(
            json.dumps(
                {
                    "capability": capability,
                    "csrc_sha256": src_hash,
                    "python": str(python_exe.resolve()),
                    "extension_sha256": ge.file_sha256(ext_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"kaiLLM: installed native `_C_gguf` ({ext_path.name}) for sm_{capability.replace('.', '')}.",
            file=sys.stderr,
            flush=True,
        )
        return True
    except Exception as exc:
        print(
            f"kaiLLM: warning — auto-building `_C_gguf` for Mistral 5 failed ({exc}); "
            "continuing with Triton linear fallbacks.",
            file=sys.stderr,
            flush=True,
        )
        return False


def ensure_mistral5_serve_dir(
    gguf_path: Path,
    python_exe: Path,
    plugin_rt_dir: Path,
    *,
    dry_run: bool = False,
) -> Path:
    """Fetch `params.json` + `tekken.json` and materialize a deterministic per-GGUF serve directory."""
    cache_root = _mistral5_cache_root()
    cfg_dir = cache_root / "official-cfg"
    serve_dir = cache_root / "serve-dirs" / _gguf_serve_dir_key(gguf_path)
    if dry_run:
        return serve_dir

    cfg_dir.mkdir(parents=True, exist_ok=True)
    self_contained_dir = (
        gguf_path.is_dir()
        and (gguf_path / "tekken.json").is_file()
        and ((gguf_path / "params.json").is_file() or (gguf_path / "config.json").is_file())
    )
    need_cfg = (not self_contained_dir) and (
        not ((cfg_dir / "params.json").is_file() and (cfg_dir / "tekken.json").is_file())
    )
    if need_cfg:
        fetch_script = (
            "from huggingface_hub import hf_hub_download; import sys; "
            "repo, out = sys.argv[1], sys.argv[2]; "
            "[hf_hub_download(repo, fn, local_dir=out) for fn in ('params.json', 'tekken.json')]"
        )
        subprocess.run([str(python_exe), "-c", fetch_script, MISTRAL5_OFFICIAL_REPO, str(cfg_dir)], check=True)

    record_path = serve_dir / "kaillm-gguf.json"
    if not record_path.is_file():
        serve_dir.parent.mkdir(parents=True, exist_ok=True)
        prep_script = (
            "import sys; from vllm_gguf_plugin.mistral5.serve import make_serve_dir; "
            "rel = None if sys.argv[1] == '' else sys.argv[1]; "
            "make_serve_dir(rel, sys.argv[2], gguf=sys.argv[3])"
        )
        env = {**os.environ, "PYTHONPATH": str(plugin_rt_dir)}
        rel_arg = "" if self_contained_dir else str(cfg_dir)
        subprocess.run(
            [str(python_exe), "-c", prep_script, rel_arg, str(serve_dir), str(gguf_path.resolve())],
            env=env,
            check=True,
        )
    return serve_dir


def prepare_mistral5_serve(
    args: Any,
    forwarded: list[str],
    *,
    model: str,
    device: str,
    payload_root: Path,
) -> tuple[list[str], dict[str, str]]:
    """Build exact `(command, env)` to launch Mistral 5 Nano GGUF via `kaillm serve`."""
    gguf_path = Path(model).expanduser().resolve()
    dry_run = bool(getattr(args, "dry_run", False))

    if dry_run:
        python_exe = find_mistral5_python() or (_mistral5_data_root() / "venv/bin/python")
        plugin_rt_dir = _mistral5_cache_root() / "plugin-rt"
    else:
        python_exe = ensure_mistral5_venv()
        plugin_rt_dir = wire_mistral5_plugin_dir(payload_root)
        ensure_mistral5_c_gguf(python_exe, payload_root, plugin_rt_dir, device=device)

    serve_dir = ensure_mistral5_serve_dir(gguf_path, python_exe, plugin_rt_dir, dry_run=dry_run)

    # Filter out kaiLLM-only flags not recognized by Mistral's vLLM fork.
    skip_with_val = {
        "--ple", "--plan", "--activation-quant", "--act", "--loop-breaker",
        "--trust-me-bro", "--consensus", "--consensus-strategy", "--consensus-portfolio",
        "--consensus-top-logprobs", "--dflash", "--dspark", "--dspine", "--spec-tokens",
        "--spec-method", "--kv-cache-dtype", "--cpu-cache-dir",
    }
    skip_bool = {"--autotune", "--autotune-apply", "--consensus-early-stop", "--no-consensus-early-stop"}
    extra_vllm: list[str] = []
    i = 0
    while i < len(forwarded):
        tok = forwarded[i]
        flag = tok.split("=", 1)[0]
        if flag in skip_bool:
            i += 1
            continue
        if flag in skip_with_val:
            i += 1 if "=" in tok else 2
            continue
        if flag == "--extra-vllm-args":
            raw_json = tok.split("=", 1)[1] if "=" in tok else (forwarded[i + 1] if i + 1 < len(forwarded) else "[]")
            try:
                extra_vllm.extend(str(x) for x in json.loads(raw_json))
            except ValueError:
                pass
            i += 1 if "=" in tok else 2
            continue
        extra_vllm.append(tok)
        i += 1

    tp_size = int(getattr(args, "tensor_parallel_size", 1) or 1)
    served_name = getattr(args, "served_model_name", None) or MISTRAL5_OFFICIAL_REPO
    cmd = [
        str(python_exe),
        "-m", "vllm.entrypoints.cli.main", "serve", str(serve_dir),
        "--served-model-name", str(served_name),
        "--tokenizer-mode", "mistral",
        "--config-format", "mistral",
        "--load-format", "mistral5_gguf",
        "--quantization", "mistral5_gguf",
        "--reasoning-parser", "mistral",
        "--tool-call-parser", "mistral",
        "--enable-auto-tool-choice",
        "--host", str(args.host),
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
    ]
    if tp_size > 1:
        cmd.extend(["--tensor-parallel-size", str(tp_size)])
    # On tight-VRAM GPUs (<= 16 GiB, where CPU+VRAM expert offloading is active), disabling
    # Mistral fork's extensible KV cache avoids its hardcoded 1.0 GiB margin floor + 1.8 GiB
    # activation reservation growth (+1.7 GiB freed for adaptive expert cache + KV blocks).
    has_ext_flag = any(
        tok in ("--enable-extensible-kv-cache", "--no-enable-extensible-kv-cache")
        or tok.startswith("--enable-extensible-kv-cache=")
        for tok in extra_vllm
    )
    if not has_ext_flag and tp_size == 1:
        try:
            out_mb = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip().splitlines()
            dev_idx = int(str(device).split(",")[0].strip()) if str(device).strip() else 0
            if 0 <= dev_idx < len(out_mb) and int(out_mb[dev_idx].strip()) <= 16500:
                cmd.append("--no-enable-extensible-kv-cache")
        except Exception:
            pass
    cmd.extend(extra_vllm)

    existing_pp = os.environ.get("PYTHONPATH", "")
    new_pp = f"{plugin_rt_dir}{os.pathsep}{existing_pp}" if existing_pp else str(plugin_rt_dir)
    env = {
        **os.environ,
        "KAILLM_RUNTIME_FAMILY": "mistral5",
        "KAILLM_MISTRAL5_GGUF": "1",
        "CUDA_VISIBLE_DEVICES": str(device),
        "PYTHONPATH": new_pp,
    }
    if dry_run:
        plan = {
            "command": cmd,
            "environment": {
                "KAILLM_RUNTIME_FAMILY": "mistral5",
                "KAILLM_MISTRAL5_GGUF": "1",
                "CUDA_VISIBLE_DEVICES": str(device),
                "PYTHONPATH": new_pp,
            },
            "model_architecture": "nemochonk",
            "model_format": "mistral5_gguf",
            "serve_dir": str(serve_dir),
        }
        print(json.dumps(plan, indent=2))
        return [sys.executable, "-c", "pass"], env
    return cmd, env
