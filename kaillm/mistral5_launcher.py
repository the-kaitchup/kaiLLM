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
import shutil
import subprocess
import sys
from typing import Any

from ._platform import IS_WINDOWS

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


def _ensure_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "uv",
        Path("/usr/local/bin/uv"),
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise RuntimeError(
        "Mistral 5 Nano auto-bootstrap requires `uv` on PATH. "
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
    st = gguf_path.stat()
    raw = f"{gguf_path.resolve()}:{st.st_size}:{st.st_mtime_ns}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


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
    need_cfg = not ((cfg_dir / "params.json").is_file() and (cfg_dir / "tekken.json").is_file())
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
            "make_serve_dir(sys.argv[1], sys.argv[2], gguf=sys.argv[3])"
        )
        env = {**os.environ, "PYTHONPATH": str(plugin_rt_dir)}
        subprocess.run(
            [str(python_exe), "-c", prep_script, str(cfg_dir), str(serve_dir), str(gguf_path.resolve())],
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
