# SPDX-License-Identifier: Apache-2.0
"""One-click Windows & Linux interactive deployment wizard for kaiLLM.

Inspired by Strata (`START-HERE.bat` / `setup.sh`) and TensorFold (`start --check`):
  1. Inspects local GPU(s), VRAM, host RAM, disk space, and CUDA/compiler toolchain.
  2. Recommends models optimized for your GPU (or the nearest profile), strictly promoting:
       Chimachima (kaiPTQ) -> Dondon (GGUF) -> other public checkpoints
     and choosing the version maximizing GPU memory at 262k context (or max below 262k).
  3. Presents interactive checkboxes with BOTH enabled by default:
       [x] Auto-tune checkpoint for your exact GPU & model (warns it can take a few hours)
       [x] Consensus decoding with auto-adjusted N based on available GPU memory
  4. Installs/updates the isolated kaiLLM runtime (Linux `install.sh` or Windows `install_windows.py`).
  5. Downloads all required model shards, Engram (--ple), and drafter files with resume support.
  6. Runs optional auto-tuning, saves `~/.config/kaillm/deployment.json` (or `%LOCALAPPDATA%\\kaillm`),
     writes one-click `run-kaillm.sh` / `run-kaillm.bat`, and starts the OpenAI-compatible server.

Uses only the Python standard library so it works before any runtime venv exists.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from ._platform import (
    IS_WINDOWS,
    config_root,
    enable_windows_ansi,
    exec_or_run,
    find_msvc_cl,
    find_nvcc,
    models_root,
)
from .catalog import (
    MODEL_CATALOG,
    TARGET_CONTEXT_TOKENS,
    TIER_LABELS,
    TIER_PRIORITY,
    CheckpointEntry,
    CompanionFile,
    FitEvaluation,
    HardwareProfile,
    detect_hardware,
    evaluate_checkpoint_fit,
    find_checkpoint_by_id,
    gpu_match_badge,
    rank_fit_evaluation,
    recommend_models,
)
from dataclasses import replace as _dc_replace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT_SCHEMA = "kaillm-deployment-v1"
_GIB = float(2**30)
_GB = float(10**9)


class _Style:
    def __init__(self, enabled: bool) -> None:
        self.on = enabled

    def _w(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def bold(self, s: str) -> str:
        return self._w("1", s)

    def dim(self, s: str) -> str:
        return self._w("2", s)

    def cyan(self, s: str) -> str:
        return self._w("36", s)

    def green(self, s: str) -> str:
        return self._w("32", s)

    def yellow(self, s: str) -> str:
        return self._w("33", s)

    def red(self, s: str) -> str:
        return self._w("31", s)


def _use_color() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    if not sys.stdout.isatty():
        return False
    return enable_windows_ansi()


def _fmt_ctx(tokens: int) -> str:
    if tokens >= 262_144:
        return "262k"
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return f"{tokens:,}"


def _fmt_gb(num_bytes: int) -> str:
    return f"{num_bytes / _GB:.1f} GB"


def _fmt_gib(num_bytes: int) -> str:
    return f"{num_bytes / _GIB:.1f} GiB"


def deployment_config_path() -> Path:
    return config_root() / "deployment.json"


def load_saved_deployment(path: Path | None = None) -> dict[str, Any] | None:
    cfg_path = path or deployment_config_path()
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == DEPLOYMENT_SCHEMA:
            return data
    except (OSError, ValueError):
        return None
    return None


def save_deployment(data: dict[str, Any], path: Path | None = None) -> Path:
    cfg_path = path or deployment_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(cfg_path)
    return cfg_path


def find_installed_kaillm(*, is_windows: bool | None = None) -> Path | None:
    """Locate an installed `kaillm` executable/launcher across standard Linux & Windows paths."""
    win = IS_WINDOWS if is_windows is None else is_windows
    if win:
        local = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData/Local"))
        for cand in (
            local / "kaillm/venv/Scripts/kaillm.exe",
            local / "kaillm/bin/kaillm.cmd",
        ):
            if cand.is_file():
                return cand
        found = shutil.which("kaillm.exe") or shutil.which("kaillm.cmd") or shutil.which("kaillm")
        return Path(found) if found else None

    bin_dir = Path(os.environ.get("KAILLM_BIN_DIR") or (Path.home() / ".local/bin")).expanduser()
    for cand in (
        bin_dir / "kaillm",
        Path.home() / ".local/share/kaillm/spark/bin/kaillm",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("kaillm")
    return Path(found) if found else None


def find_installed_python(kaillm_bin: Path | None = None, *, is_windows: bool | None = None) -> Path:
    """Locate the Python interpreter belonging to an installed kaiLLM environment."""
    win = IS_WINDOWS if is_windows is None else is_windows
    if win:
        local = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData/Local"))
        cand = local / "kaillm/venv/Scripts/python.exe"
        if cand.is_file():
            return cand
    elif kaillm_bin is not None and kaillm_bin.is_file():
        try:
            text = kaillm_bin.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("exec "):
                    parts = shlex.split(line[5:])
                    if parts:
                        target = Path(parts[0])
                        py = target.parent / "python"
                        if py.is_file():
                            return py
        except OSError:
            pass
    return Path(sys.executable)


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "kaillm-oneclick-deploy/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _hf_resolve_url(repo_id: str, rel_path: str, revision: str = "main") -> str:
    encoded = "/".join(urllib.parse.quote(part, safe="") for part in rel_path.split("/"))
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{encoded}?download=true"


def _list_hf_subdir_files(repo_id: str, subdir: str, revision: str = "main") -> list[tuple[str, int]]:
    prefix = subdir.strip("/")
    url = f"https://huggingface.co/api/models/{repo_id}/tree/{revision}/{urllib.parse.quote(prefix)}?recursive=true"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    out: list[tuple[str, int]] = []
    for item in items:
        if item.get("type") == "file" and item.get("path"):
            out.append((str(item["path"]), int(item.get("size", 0) or 0)))
    return out


def _list_hf_repo_files(repo_id: str, revision: str = "main") -> list[tuple[str, int]]:
    url = f"https://huggingface.co/api/models/{repo_id}/tree/{revision}?recursive=true"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    out: list[tuple[str, int]] = []
    for item in items:
        if item.get("type") == "file" and item.get("path"):
            out.append((str(item["path"]), int(item.get("size", 0) or 0)))
    return out


_SPLIT_GGUF_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_ALL_CAPS: tuple[str, ...] = ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0", "12.1")
_QWEN4_CAPS: tuple[str, ...] = ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0")


def _slugify_custom(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip()).strip("-").lower()
    return slug[:80] or "custom-gguf"


def normalize_hf_repo_id(raw: str) -> str | None:
    """Parse `owner/repo`, `hf://owner/repo`, or `https://huggingface.co/owner/repo/...` into `owner/repo`."""
    text = raw.strip()
    if not text or text.startswith("-") or text.endswith(".gguf"):
        return None
    if text.startswith("hf://"):
        text = text[5:]
    elif text.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(text)
        if parsed.netloc.lower() not in ("huggingface.co", "www.huggingface.co", "hf.co"):
            return None
        text = parsed.path.lstrip("/")
        if text.startswith("models/"):
            text = text[7:]
    parts = [p for p in text.strip("/").split("/") if p]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1]
    if not re.match(r"^[A-Za-z0-9._-]+$", owner) or not re.match(r"^[A-Za-z0-9._-]+$", repo):
        return None
    return f"{owner}/{repo}"


def _infer_custom_arch_and_tier(repo_id: str, filename: str) -> tuple[str, str, int, tuple[str, ...]]:
    """Infer architecture, tier label, native context cap, and supported CUDA caps from repo/file names."""
    hay = f"{repo_id} {filename}".lower()
    if "chimachima" in hay or "kaiptq" in hay:
        tier = "chimachima"
    elif "dondon" in hay:
        tier = "dondon"
    else:
        tier = "public"

    if "inkling" in hay:
        return "inkling2_loop", tier, 262_144, _ALL_CAPS
    if "qwen4" in hay or "qwen-4" in hay:
        return "qwen4exp", tier, 262_144, _QWEN4_CAPS
    if any(tok in hay for tok in ("qwen3.5", "qwen3_5", "qwen3.8", "qwen3_8", "daisyrose")):
        return "qwen35", tier, 262_144, _ALL_CAPS
    if "nanbeige" in hay:
        return "nanbeige", tier, 131_072, _ALL_CAPS
    if "lfm3" in hay or "lfm-3" in hay:
        return "lfm3", tier, 32_768, _ALL_CAPS
    if "hy4" in hay or "hy_v4" in hay or "hunyuan" in hay:
        return "hy_v4_flash", tier, 262_144, _ALL_CAPS
    if "glimmer" in hay:
        return "muse-glimmer", tier, 262_144, ("8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
    if "nemochonk" in hay or "mistral5" in hay or "mistral-5" in hay:
        return "nemochonk", tier, 262_144, ("8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
    return "gguf", tier, 262_144, _ALL_CAPS


def _is_aux_gguf(rel_path: str) -> bool:
    p = Path(rel_path)
    low = p.name.lower()
    parts_low = [part.lower() for part in p.parts[:-1]]
    return (
        low.startswith(("mmproj", "imatrix", "dspark", "mtp-", "mtp_", "engram", "ple-", "ple_"))
        or "-mmproj" in low
        or "_mmproj" in low
        or "-imatrix" in low
        or "_imatrix" in low
        or "draft" in low
        or "mtp" in parts_low
        or "engram" in parts_low
    )


def build_local_gguf_fit(
    gguf_path: Path,
    hw: HardwareProfile,
    *,
    max_context_cap: int = TARGET_CONTEXT_TOKENS,
) -> FitEvaluation:
    """Create a FitEvaluation for an existing local GGUF file (grouping split shards if present)."""
    p = gguf_path.expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Local GGUF file not found: {p}")

    extra_files: list[str] = []
    shard_sizes: list[int] = [p.stat().st_size]
    m = _SPLIT_GGUF_RE.match(p.name)
    if m:
        prefix, idx_s, total_s = m.group(1), int(m.group(2)), int(m.group(3))
        if idx_s != 1:
            shard1 = p.with_name(f"{prefix}-00001-of-{total_s:05d}.gguf")
            if shard1.is_file():
                p = shard1
                shard_sizes = [p.stat().st_size]
        for s_idx in range(2, total_s + 1):
            sib = p.with_name(f"{prefix}-{s_idx:05d}-of-{total_s:05d}.gguf")
            if sib.is_file():
                extra_files.append(str(sib))
                shard_sizes.append(sib.stat().st_size)

    arch, tier, native_ctx, caps = _infer_custom_arch_and_tier(p.parent.name, p.name)
    total_disk = sum(shard_sizes)
    if arch == "qwen4exp" and len(shard_sizes) == 2 and 9.5e9 <= shard_sizes[1] <= 13.5e9:
        vram_bytes, host_engram = shard_sizes[0], shard_sizes[1]
    else:
        vram_bytes, host_engram = total_disk, 0

    entry = CheckpointEntry(
        id=f"local-{_slugify_custom(p.stem)}",
        family_id=f"local-{_slugify_custom(p.parent.name)}",
        family_name=p.parent.name or "Local GGUF",
        family_description=f"Local GGUF checkpoint ({p})",
        variant_label=p.name,
        tier=tier,
        architecture=arch,
        repo_id="__local__",
        primary_file=str(p),
        extra_files=tuple(extra_files),
        vram_weight_bytes=vram_bytes,
        host_engram_bytes=host_engram,
        disk_bytes=total_disk,
        native_context_len=native_ctx,
        supported_capabilities=caps,
        optimized_gpus=(),
    )
    return evaluate_checkpoint_fit(entry, hw, max_context_cap=max_context_cap)


def discover_hf_gguf_candidates(
    repo_id: str,
    hw: HardwareProfile,
    *,
    max_context_cap: int = TARGET_CONTEXT_TOKENS,
    revision: str = "main",
    files: list[tuple[str, int]] | None = None,
) -> list[FitEvaluation]:
    """List GGUF checkpoints in a Hugging Face repo, group split shards, and rank fit for `hw`."""
    repo_files = files if files is not None else _list_hf_repo_files(repo_id, revision=revision)
    gguf_files = [(path, sz) for path, sz in repo_files if path.lower().endswith(".gguf")]
    if not gguf_files:
        # Support Humming safetensors HF repos (root or subdirectories containing config.json + *.safetensors).
        sf_dirs: dict[str, list[tuple[str, int]]] = {}
        cfg_dirs: set[str] = set()
        for rel_path, sz in repo_files:
            parent = str(Path(rel_path).parent)
            if parent == ".":
                parent = ""
            low = Path(rel_path).name.lower()
            if low == "config.json":
                cfg_dirs.add(parent)
            elif low.endswith(".safetensors") and not low.startswith("cal_trace"):
                sf_dirs.setdefault(parent, []).append((rel_path, sz))
        humming_dirs = sorted(d for d in sf_dirs if d in cfg_dirs)
        if not humming_dirs:
            # EXL3 repos on Hugging Face (e.g. turboderp/*-exl3) often store quantizations on bpw branches
            # rather than `main`; surface available branches cleanly in the error message.
            branch_hint = ""
            if files is None:
                try:
                    refs_url = f"https://huggingface.co/api/models/{repo_id}/refs"
                    req = urllib.request.Request(refs_url, headers=_hf_headers())
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        refs = json.loads(resp.read().decode("utf-8"))
                    branches = [b["name"] for b in refs.get("branches", []) if b.get("name") != revision]
                    if branches:
                        branch_hint = f" Available branches (pass --revision <branch>): {', '.join(branches[:8])}."
                except Exception:
                    pass
            raise ValueError(
                f"No .gguf, EXL3, or Humming safetensors checkpoints found in Hugging Face repo '{repo_id}' (revision '{revision}').{branch_hint}"
            )
        repo_short = repo_id.split("/")[-1]
        repo_low = f"{repo_id} {revision}".lower()
        is_exl3_repo = "exl3" in repo_low
        is_humming_repo = any(tok in repo_low for tok in ("humming", "dokidoki"))
        hf_quant_method = ""
        if not is_exl3_repo and files is None and humming_dirs:
            try:
                sub0 = humming_dirs[0]
                cfg_rel = f"{sub0}/config.json" if sub0 else "config.json"
                cfg_url = _hf_resolve_url(repo_id, cfg_rel, revision=revision)
                req = urllib.request.Request(cfg_url, headers=_hf_headers())
                with urllib.request.urlopen(req, timeout=15) as resp:
                    cfg_probe = json.loads(resp.read().decode("utf-8"))
                qcfg_probe = cfg_probe.get("quantization_config") or {}
                if isinstance(qcfg_probe, dict):
                    hf_quant_method = str(qcfg_probe.get("quant_method") or "").strip().lower()
                if hf_quant_method == "exl3" or "exl3_dense" in (qcfg_probe if isinstance(qcfg_probe, dict) else {}):
                    is_exl3_repo = True
                elif hf_quant_method == "humming":
                    is_humming_repo = True
            except Exception:
                pass
        if is_exl3_repo:
            fmt_label = "EXL3 safetensors"
            desc_fmt = "EXL3"
        elif is_humming_repo:
            fmt_label = "Humming safetensors"
            desc_fmt = "Humming"
        else:
            q_tag = hf_quant_method or "bf16"
            fmt_label = f"HF safetensors ({q_tag})"
            desc_fmt = f"HF {q_tag}"
        h_evals: list[FitEvaluation] = []
        for sub in humming_dirs:
            arch, tier, native_ctx, caps = _infer_custom_arch_and_tier(repo_id, sub or repo_short)
            if is_exl3_repo or not is_humming_repo:
                tier = "public"
            total_disk = sum(sz for _, sz in sf_dirs[sub])
            engram_disk = sum(sz for p, sz in sf_dirs[sub] if "engram" in Path(p).name.lower())
            # Qwen4 Humming checkpoints (e.g. Dokidoki) offload engram-*.safetensors to host RAM.
            if engram_disk > 0:
                host_engram = engram_disk
            else:
                host_engram = int(11.5 * _GB) if (is_humming_repo and arch == "qwen4exp" and total_disk >= 24 * _GB) else 0
            vram_bytes = max(int(1.0 * _GB), total_disk - host_engram)
            rev_suffix = f" @{revision}" if (revision != "main") else ""
            label = f"{sub}{rev_suffix} ({fmt_label})" if sub else f"{repo_short}{rev_suffix} ({fmt_label})"
            comp_df = (
                CompanionFile(
                    repo_id="quant-mind/Qwen4-35B-A3B-DFlash2-W4A16",
                    path="",
                    size_bytes=int(0.45 * _GB),
                    role="dflash_repo",
                )
                if (is_humming_repo and arch == "qwen4exp" and "35b" in f"{repo_id} {sub}".lower())
                else None
            )
            entry = CheckpointEntry(
                id=f"custom-{_slugify_custom(repo_id)}-{_slugify_custom(sub or revision or 'root')}",
                family_id=f"custom-{_slugify_custom(repo_id)}",
                family_name=repo_short,
                family_description=f"Custom Hugging Face {desc_fmt} repo ({repo_id})",
                variant_label=label,
                tier=tier,
                architecture=arch,
                repo_id=repo_id,
                primary_file=sub or ".",
                is_directory=True,
                revision=revision,
                vram_weight_bytes=vram_bytes,
                host_engram_bytes=host_engram,
                disk_bytes=total_disk,
                native_context_len=native_ctx,
                supported_capabilities=caps,
                optimized_gpus=(),
                companion_drafter=comp_df,
            )
            h_evals.append(evaluate_checkpoint_fit(entry, hw, max_context_cap=max_context_cap))
        fitting = [e for e in h_evals if e.fits]
        fitting.sort(key=rank_fit_evaluation, reverse=True)
        too_large = [e for e in h_evals if not e.fits]
        too_large.sort(key=lambda e: e.entry.vram_weight_bytes)
        return fitting + too_large

    # Detect companion dspark drafter or engram PLE file in the same repo.
    dspark_candidates = [
        (path, sz) for path, sz in gguf_files if Path(path).name.lower().startswith("dspark")
    ]
    dspark_companion: CompanionFile | None = None
    if dspark_candidates:
        dspark_candidates.sort(
            key=lambda t: (
                1 if "_old" in t[0].lower() else 0,
                0 if t[0].lower().endswith("q8_0.gguf") else (1 if "q8_0" in t[0].lower() else 2),
                t[0].lower(),
            )
        )
        dp_path, dp_sz = dspark_candidates[0]
        dspark_companion = CompanionFile(
            repo_id=repo_id,
            path=dp_path,
            size_bytes=dp_sz or int(0.40 * _GB),
            role="dspark",
        )
    engram_candidates = [
        (path, sz)
        for path, sz in repo_files
        if path.lower().endswith((".gguf_file", ".gguf"))
        and ("engram" in path.lower() or Path(path).name.lower().startswith(("ple-", "ple_")))
    ]
    engram_companion: CompanionFile | None = None
    if engram_candidates:
        engram_candidates.sort(key=lambda t: t[0].lower())
        ep_path, ep_sz = engram_candidates[0]
        engram_companion = CompanionFile(
            repo_id=repo_id,
            path=ep_path,
            size_bytes=ep_sz or int(11.52 * _GB),
            role="ple",
        )

    # Group split GGUF shards (`*-00001-of-0000N.gguf`) into single logical checkpoints.
    split_groups: dict[tuple[str, str, int], dict[int, tuple[str, int]]] = {}
    singles: list[tuple[str, int]] = []
    for rel_path, sz in gguf_files:
        if _is_aux_gguf(rel_path):
            continue
        p = Path(rel_path)
        m = _SPLIT_GGUF_RE.match(p.name)
        if m:
            key = (str(p.parent), m.group(1), int(m.group(3)))
            split_groups.setdefault(key, {})[int(m.group(2))] = (rel_path, sz)
        else:
            singles.append((rel_path, sz))

    grouped_items: list[tuple[str, tuple[str, ...], list[int], str]] = []
    for (_, prefix, total_shards), shard_map in sorted(split_groups.items()):
        # Skip incomplete split shard sets so downloads never fail mid-flight.
        if len(shard_map) != total_shards or 1 not in shard_map:
            continue
        ordered = [shard_map[k] for k in sorted(shard_map.keys())]
        primary = ordered[0][0]
        extras = tuple(x[0] for x in ordered[1:])
        sizes = [x[1] for x in ordered]
        label = f"{prefix}.gguf ({len(ordered)} shards)"
        grouped_items.append((primary, extras, sizes, label))
    for rel_path, sz in sorted(singles):
        grouped_items.append((rel_path, (), [sz], Path(rel_path).name))

    if not grouped_items:
        raise ValueError(
            f"Repo '{repo_id}' only contains auxiliary GGUF files (mmproj/drafters), no target model GGUFs."
        )

    repo_short = repo_id.split("/")[-1]
    evals: list[FitEvaluation] = []
    for primary, extras, sizes, label in grouped_items:
        arch, tier, native_ctx, caps = _infer_custom_arch_and_tier(repo_id, primary)
        total_disk = sum(sizes)
        # Qwen4 split GGUFs store the ~11.5 GB Engram table in shard 2 (host RAM, 0 VRAM).
        ple_comp: CompanionFile | None = None
        if arch == "qwen4exp" and len(sizes) == 2 and 9.5e9 <= sizes[1] <= 13.5e9:
            vram_bytes = sizes[0]
            host_engram = sizes[1]
        elif arch == "qwen4exp" and len(sizes) == 1:
            vram_bytes = total_disk
            ple_comp = engram_companion or CompanionFile(
                repo_id="unsloth/Qwen4-35B-A3B-GGUF",
                path="engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
                size_bytes=int(11.52 * _GB),
                role="ple",
            )
            host_engram = ple_comp.size_bytes
        else:
            vram_bytes = total_disk
            host_engram = 0

        companion: CompanionFile | None = None
        if arch == "inkling2_loop":
            companion = dspark_companion or CompanionFile(
                repo_id="unsloth/Inkling-2-Mini-GGUF",
                path="dspark-Inkling-2-Mini-Q8_0.gguf",
                size_bytes=int(0.50 * _GB),
                role="dspark",
            )
        elif arch == "qwen4exp" and "35b" in f"{repo_id} {primary}".lower():
            companion = CompanionFile(
                repo_id="quant-mind/Qwen4-35B-A3B-DFlash2-W4A16",
                path="",
                size_bytes=int(0.45 * _GB),
                role="dflash_repo",
            )
        elif arch == "muse-glimmer":
            companion = CompanionFile(
                repo_id="meta-models/Muse-Glimmer-1.5-30B-assistant",
                path="",
                size_bytes=int(0.80 * _GB),
                role="dflash_repo",
            )

        entry = CheckpointEntry(
            id=f"custom-{_slugify_custom(repo_id)}-{_slugify_custom(Path(primary).stem)}",
            family_id=f"custom-{_slugify_custom(repo_id)}",
            family_name=repo_short,
            family_description=f"Custom Hugging Face repo ({repo_id})",
            variant_label=label,
            tier=tier,
            architecture=arch,
            repo_id=repo_id,
            primary_file=primary,
            extra_files=extras,
            revision=revision,
            vram_weight_bytes=vram_bytes,
            host_engram_bytes=host_engram,
            disk_bytes=total_disk + (ple_comp.size_bytes if ple_comp is not None else 0),
            native_context_len=native_ctx,
            supported_capabilities=caps,
            optimized_gpus=(),
            companion_ple=ple_comp,
            companion_drafter=companion,
        )
        evals.append(evaluate_checkpoint_fit(entry, hw, max_context_cap=max_context_cap))

    # Fitting checkpoints first (ordered by VRAM-max at 262k), then non-fitting smallest-first.
    fitting = [e for e in evals if e.fits]
    fitting.sort(key=rank_fit_evaluation, reverse=True)
    too_large = [e for e in evals if not e.fits]
    too_large.sort(key=lambda e: e.entry.vram_weight_bytes)
    return fitting + too_large


def _select_gguf_from_candidates(
    candidates: list[FitEvaluation],
    gguf_query: str | None,
) -> FitEvaluation:
    """Select a GGUF from discovered repo candidates by query (exact/substring) or #1 best fit."""
    if gguf_query:
        needle = gguf_query.strip().lower()
        for ev in candidates:
            if (
                ev.entry.primary_file.lower() == needle
                or Path(ev.entry.primary_file).name.lower() == needle
                or ev.entry.variant_label.lower() == needle
            ):
                return ev
        matches = [
            ev for ev in candidates
            if needle in ev.entry.primary_file.lower() or needle in ev.entry.variant_label.lower()
        ]
        if matches:
            fitting_m = [m for m in matches if m.fits]
            return fitting_m[0] if fitting_m else matches[0]
        avail = ", ".join(Path(c.entry.primary_file).name for c in candidates[:8])
        raise ValueError(f"No GGUF matching {gguf_query!r} found. Available: {avail}")

    fitting = [ev for ev in candidates if ev.fits]
    if fitting:
        return fitting[0]
    raise ValueError(
        f"None of the {len(candidates)} GGUFs in {candidates[0].entry.repo_id} fit this GPU "
        f"(smallest requires {_fmt_gb(candidates[0].entry.vram_weight_bytes)} VRAM)."
    )


def _try_hf_hub_download(
    repo_id: str,
    rel_path: str,
    dest: Path,
    *,
    revision: str = "main",
    expected_size: int = 0,
    label: str | None = None,
) -> bool:
    """Fast-path download via `huggingface_hub.hf_hub_download` (uses `hf_xet` multi-stream when installed).

    Links or copies the cached file into `dest` so repeated deploys reuse the HF cache instantaneously
    and avoid single-stream HTTP bridge timeouts/504s. Returns False if `huggingface_hub` is unavailable.
    """
    if os.environ.get("KAILLM_DEPLOY_NO_HF_HUB") == "1":
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        print(f"  [cached] {label or dest.name} ({dest.stat().st_size / _GB:.2f} GB)", flush=True)
        return True
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    try:
        name = label or dest.name
        t0 = time.monotonic()
        cached = Path(hf_hub_download(repo_id=repo_id, filename=rel_path, revision=revision))
        real_src = cached.resolve()
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        try:
            os.link(real_src, dest)
        except OSError:
            try:
                os.symlink(real_src, dest)
            except OSError:
                shutil.copy2(real_src, dest)
        dt = max(time.monotonic() - t0, 1e-3)
        sz = dest.stat().st_size
        print(f"  [hf_hub] {name}: {sz / _GB:.2f} GB in {dt:.1f}s ({sz / dt / 1e6:.0f} MB/s)", flush=True)
        return True
    except Exception as exc:
        print(f"  [hf_hub fallback] {label or dest.name}: {exc}; falling back to HTTPS resume...", flush=True)
        return False


def _download_hf_file(
    repo_id: str,
    rel_path: str,
    dest: Path,
    *,
    revision: str = "main",
    expected_size: int = 0,
    label: str | None = None,
) -> Path:
    """Download a Hugging Face file preferring `hf_hub_download` (`hf_xet`) with stdlib HTTPS fallback."""
    if _try_hf_hub_download(
        repo_id,
        rel_path,
        dest,
        revision=revision,
        expected_size=expected_size,
        label=label,
    ):
        return dest
    return download_file_resumable(
        _hf_resolve_url(repo_id, rel_path, revision=revision),
        dest,
        expected_size=expected_size,
        label=label,
    )


def download_file_resumable(
    url: str,
    dest: Path,
    *,
    expected_size: int = 0,
    label: str | None = None,
    retries: int = 4,
) -> Path:
    """Resumable HTTPS download with HTTP Range support, atomic rename, and live progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        print(f"  [cached] {label or dest.name} ({dest.stat().st_size / _GB:.2f} GB)", flush=True)
        return dest

    part = dest.with_name(dest.name + ".part")
    name = label or dest.name

    for attempt in range(1, retries + 1):
        existing = part.stat().st_size if part.is_file() else 0
        headers = _hf_headers()
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 206:
                    mode = "ab"
                    content_len = int(resp.headers.get("Content-Length", "0") or 0)
                    total = existing + content_len if content_len > 0 else expected_size
                else:
                    mode = "wb"
                    existing = 0
                    content_len = int(resp.headers.get("Content-Length", "0") or 0)
                    total = content_len if content_len > 0 else expected_size

                written = existing
                t0 = time.monotonic()
                last_print = 0.0
                with part.open(mode) as fh:
                    while True:
                        chunk = resp.read(2 * 1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written += len(chunk)
                        now = time.monotonic()
                        if now - last_print >= 0.4 or (total > 0 and written >= total):
                            elapsed = max(now - t0, 1e-3)
                            speed_mb = (written - existing) / elapsed / 1e6
                            if total > 0:
                                pct = min(100.0, 100.0 * written / total)
                                eta_s = max(0.0, (total - written) / max(speed_mb * 1e6, 1.0))
                                eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s" if eta_s >= 60 else f"{int(eta_s)}s"
                                msg = f"\r  Downloading {name}: {pct:5.1f}% ({written / _GB:.2f}/{total / _GB:.2f} GB) {speed_mb:5.1f} MB/s ETA {eta_str}   "
                            else:
                                msg = f"\r  Downloading {name}: {written / _GB:.2f} GB ({speed_mb:5.1f} MB/s)   "
                            sys.stdout.write(msg)
                            sys.stdout.flush()
                            last_print = now
                sys.stdout.write("\n")
                sys.stdout.flush()
                if total > 0 and written < total:
                    raise IOError(f"Short read for {name}: got {written} of {total} bytes")
                part.replace(dest)
                return dest
        except urllib.error.HTTPError as exc:
            sys.stdout.write("\n")
            if exc.code == 416 and part.is_file():
                # Remote file changed or stale .part >= remote length; restart cleanly from byte 0.
                try:
                    part.unlink()
                except OSError:
                    pass
                print(f"  [reset] {name}: stale partial download (HTTP 416); restarting from byte 0...", flush=True)
                continue
            if attempt >= retries:
                raise RuntimeError(f"Failed downloading {name} after {retries} attempts: {exc}") from exc
            wait_s = min(15, 2**attempt)
            print(f"  [retry {attempt}/{retries}] {name}: {exc} (waiting {wait_s}s)...", flush=True)
            time.sleep(wait_s)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            sys.stdout.write("\n")
            if attempt >= retries:
                raise RuntimeError(f"Failed downloading {name} after {retries} attempts: {exc}") from exc
            wait_s = min(15, 2**attempt)
            print(f"  [retry {attempt}/{retries}] {name}: {exc} (waiting {wait_s}s)...", flush=True)
            time.sleep(wait_s)
    return dest


def download_checkpoint_bundle(
    fit: FitEvaluation,
    target_models_dir: Path,
    *,
    dry_run: bool = False,
    skip_ple: bool = False,
) -> dict[str, str | None]:
    """Download all shards + optional PLE + optional drafter into `target_models_dir`."""
    entry = fit.entry
    model_dir = target_models_dir / entry.id

    if entry.repo_id == "__local__":
        local_model = Path(entry.primary_file)
        local_tokenizer = None
    elif entry.is_directory:
        local_model = model_dir if entry.primary_file in ("", ".") else (model_dir / entry.primary_file)
        local_tokenizer = (local_model / entry.tokenizer_subdir) if entry.tokenizer_subdir else None
    else:
        local_model = model_dir / Path(entry.primary_file).name
        local_tokenizer = None

    local_ple: Path | None = None
    if entry.companion_ple is not None and not skip_ple:
        local_ple = target_models_dir / "shared" / Path(entry.companion_ple.path).name

    local_dflash: Path | None = None
    local_dspark: Path | None = None
    if fit.use_dflash and entry.companion_drafter is not None:
        slug = entry.companion_drafter.repo_id.split("/")[-1]
        local_dflash = target_models_dir / "drafters" / slug
    elif fit.use_dspark and entry.companion_drafter is not None:
        local_dspark = model_dir / Path(entry.companion_drafter.path).name

    result = {
        "model_path": str(local_model),
        "ple_path": str(local_ple) if local_ple else None,
        "dflash_path": str(local_dflash) if local_dflash else None,
        "dspark_path": str(local_dspark) if local_dspark else None,
        "tokenizer_path": str(local_tokenizer) if local_tokenizer else None,
    }
    if dry_run:
        return result

    # Guard against filling disk halfway through a multi-GB checkpoint download.
    if entry.repo_id != "__local__" and entry.disk_bytes > 0 and not local_model.exists():
        try:
            target_models_dir.mkdir(parents=True, exist_ok=True)
            free_bytes = shutil.disk_usage(target_models_dir).free
            needed_bytes = int(entry.disk_bytes) + int(1.5 * _GIB)
            if free_bytes < needed_bytes:
                raise RuntimeError(
                    f"Insufficient disk space in {target_models_dir}: need ~{needed_bytes / _GIB:.1f} GiB "
                    f"for {entry.variant_label}, only {free_bytes / _GIB:.1f} GiB free. "
                    "Free space or pass `--models-dir <path-on-larger-drive>`."
                )
        except OSError:
            pass

    if entry.repo_id == "__local__":
        print(f"  [local] {local_model}", flush=True)
    else:
        model_dir.mkdir(parents=True, exist_ok=True)
        if entry.is_directory:
            files = (
                _list_hf_repo_files(entry.repo_id, revision=entry.revision)
                if entry.primary_file in ("", ".")
                else _list_hf_subdir_files(entry.repo_id, entry.primary_file, revision=entry.revision)
            )
            for rel_path, sz in files:
                if Path(rel_path).name.lower().startswith("cal_trace"):
                    continue
                dest = model_dir / rel_path
                _download_hf_file(
                    entry.repo_id,
                    rel_path,
                    dest,
                    revision=entry.revision,
                    expected_size=sz,
                    label=Path(rel_path).name,
                )
        else:
            for rel_path in (entry.primary_file, *entry.extra_files):
                dest = model_dir / Path(rel_path).name
                _download_hf_file(
                    entry.repo_id,
                    rel_path,
                    dest,
                    revision=entry.revision,
                    label=Path(rel_path).name,
                )

    if entry.companion_ple is not None and local_ple is not None and not skip_ple:
        _download_hf_file(
            entry.companion_ple.repo_id,
            entry.companion_ple.path,
            local_ple,
            expected_size=entry.companion_ple.size_bytes,
            label=local_ple.name,
        )

    if fit.use_dflash and entry.companion_drafter is not None and local_dflash is not None:
        local_dflash.mkdir(parents=True, exist_ok=True)
        for rel_path, sz in _list_hf_repo_files(entry.companion_drafter.repo_id):
            dest = local_dflash / rel_path
            _download_hf_file(
                entry.companion_drafter.repo_id,
                rel_path,
                dest,
                expected_size=sz,
                label=f"{local_dflash.name}/{rel_path}",
            )

    if fit.use_dspark and entry.companion_drafter is not None and local_dspark is not None:
        _download_hf_file(
            entry.companion_drafter.repo_id,
            entry.companion_drafter.path,
            local_dspark,
            label=local_dspark.name,
        )

    return result


def _multi_gpu_parallel_flag(architecture: str, *, tier: str = "", gpu_count: int = 2) -> str:
    """Choose the correct multi-GPU parallelism flag (`--tensor-parallel-size` vs `--pipeline-parallel-size`)."""
    arch = str(architecture or "").lower()
    if str(tier or "").lower() == "chimachima":
        return "--pipeline-parallel-size"
    if arch in ("qwen4exp", "inkling2_loop"):
        return "--tensor-parallel-size"
    if gpu_count > 0 and (gpu_count & (gpu_count - 1)) == 0:
        return "--tensor-parallel-size"
    return "--pipeline-parallel-size"


def build_serve_spec(
    fit: FitEvaluation,
    paths: dict[str, str | None],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "0",
    enable_consensus: bool = True,
    consensus_n: str | int = "auto",
    trust_me_bro_level: int | None = None,
    hw: HardwareProfile | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build deterministic `kaillm serve` CLI arguments and runtime environment."""
    entry = fit.entry
    stages = max(1, len([d.strip() for d in str(device).split(",") if d.strip()]))
    safe_ctx = max(4096, int(fit.target_context or 0))
    args: list[str] = [
        "serve",
        str(paths["model_path"]),
        "--max-model-len", str(safe_ctx),
        "--host", str(host),
        "--port", str(port),
        "--served-model-name", "kaillm",
    ]
    if hw is not None and hw.backend in ("vulkan", "cpu"):
        args.extend(["--backend", hw.backend])
        if fit.kv_mode and fit.kv_mode != "auto":
            args.extend(["--kv-cache-dtype", fit.kv_mode])
        return args, {"KAILLM_BACKEND": hw.backend}
    args.extend(["--device", str(device)])
    if entry.architecture == "nemochonk":
        # Mistral 5 Nano runs via isolated Mistral fork venv (`mistral5_launcher`); uses exact BF16 KV & single-stream.
        enable_consensus = False
        trust_me_bro_level = None
    if stages > 1:
        pflag = _multi_gpu_parallel_flag(entry.architecture, tier=entry.tier, gpu_count=stages)
        if entry.architecture == "nemochonk":
            pflag = "--tensor-parallel-size"
        args.extend([pflag, str(stages)])
    if paths.get("ple_path"):
        args.extend(["--ple", str(paths["ple_path"])])
    if paths.get("tokenizer_path"):
        args.extend(["--tokenizer", str(paths["tokenizer_path"])])
    elif entry.architecture == "muse-glimmer":
        args.extend(["--tokenizer", "meta-models/Muse-Glimmer-1.5-30B"])
    if fit.kv_mode and fit.kv_mode != "auto":
        args.extend(["--kv-cache-dtype", fit.kv_mode])
    if paths.get("dflash_path"):
        if entry.architecture == "muse-glimmer":
            args.extend([
                "--speculative-config",
                json.dumps({
                    "method": "dflash",
                    "model": str(paths["dflash_path"]),
                    "num_speculative_tokens": 15,
                }),
            ])
        else:
            args.extend(["--dflash", str(paths["dflash_path"])])
            if trust_me_bro_level is None or int(trust_me_bro_level) <= 0:
                args.extend(["--spec-tokens", "3"])
    elif paths.get("dspark_path"):
        args.extend(["--dspark", str(paths["dspark_path"])])
    elif fit.uses_cpu_offload and entry.architecture == "qwen4exp":
        # Embedded MTP adds ~1.5 GiB dense weights + draft buffers on top of the ~3.6 GiB
        # resident backbone, causing OOM on 6-8 GiB GPUs where MoE experts run offloaded.
        args.extend(["--spec-tokens", "0"])
    if entry.architecture in ("qwen4exp", "qwen35", "qwen35moe"):
        # GDN/Mamba hybrid attention models need prefix caching disabled to avoid Mamba align-mode
        # 1072-token pages and keep single-slot GDN CUDA graphs active (including under --consensus).
        args.append("--no-enable-prefix-caching")
    if entry.architecture in ("qwen35", "qwen35moe"):
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3"])
    elif entry.architecture == "muse-glimmer":
        args.extend([
            "--enable-auto-tool-choice",
            "--tool-call-parser", "muse_glimmer",
            "--reasoning-parser", "muse_glimmer",
            "--extra-vllm-args", json.dumps(["--language-model-only", "--dtype", "bfloat16", "--trust-remote-code"]),
        ])
    if trust_me_bro_level is not None and int(trust_me_bro_level) > 0:
        args.extend(["--trust-me-bro", str(int(trust_me_bro_level))])

    env: dict[str, str] = {
        "KAILLM_GDN_SINGLE_SLOT": "1",
        "KAILLM_GGUF_MMA_MOE": "1",
        "KAILLM_GGUF_DENSE_MMA": "1",
        "KAILLM_ITQ_MMA_MOE": "1",
        "KAILLM_ITQ_MMA_MIN_R": "1024",
        "KAILLM_ITQ_GROUPED_MIN_R": "128",
    }

    if entry.architecture in ("qwen35", "qwen35moe") and entry.tier != "chimachima" and (hw is None or hw.compute_capability != "12.0"):
        # Plain Qwen3.5/Qwen3.8 GGUFs require explicit opt-in outside sm_120 (Chimachima kaiPTQ is natively qualified on sm_86).
        env["KAILLM_ALLOW_QWEN35_SM86"] = "1"

    if entry.architecture == "qwen4exp":
        env.update({
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "64",
            "KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL": "1",
            "KAILLM_QWEN4_QSA_BUDGET": "2048",
        })
        engram_pin_thresh = 110.0 if entry.is_directory else 24.0
        if hw is not None and hw.host_ram_gib is not None and hw.host_ram_gib >= engram_pin_thresh:
            env["KAILLM_QWEN4_ENGRAM_PIN"] = "1"

    eff_consensus_n = fit.auto_consensus_n if str(consensus_n).strip().lower() == "auto" else int(consensus_n)
    if enable_consensus and eff_consensus_n >= 2:
        args.extend([
            "--consensus", str(consensus_n),
            "--consensus-strategy", "critique",
            "--consensus-portfolio", "canonical",
            "--consensus-top-logprobs", "5",
        ])
        env.update({
            "KAILLM_CONSENSUS_NO_MAJORITY": "1",
            "KAILLM_CONSENSUS_CASCADE": "1",
            "KAILLM_CONSENSUS_CASCADE_MODE": "tiered_inverted_band",
            "KAILLM_CONSENSUS_TIER1_TOK": "12000",
            "KAILLM_CONSENSUS_CASCADE_MAX_TOK": "36000",
            "KAILLM_CONSENSUS_TIER3_TOK": "36000",
            "KAILLM_CONSENSUS_RESCUE_CAP": "-1",
            "KAILLM_CONSENSUS_CONCLUDE_ON_TRUNC": "1",
            "KAILLM_CONSENSUS_LONG_AUDIT_FIX_ONLY": "1",
            "KAILLM_CONSENSUS_LONG_AUDIT_MAX_CONF": "6.8",
            "KAILLM_CONSENSUS_REASONING_AUDIT_CONF": "6.0",
            "KAILLM_CONSENSUS_AUDIT_MODE": "dryrun",
            "KAILLM_CONSENSUS_AUDIT_EFFORT": "medium",
            "KAILLM_CONSENSUS_AUDIT_MAX_TOK": "8192",
            "KAILLM_CONSENSUS_CODE_STRAGGLER": "1",
            "KAILLM_CONSENSUS_CODE_AST_QUORUM": "0.0",
            "KAILLM_CONSENSUS_CODE_JUDGE": "1",
            "KAILLM_CONSENSUS_CODE_JUDGE_MODE": "dryrun_critique",
            "KAILLM_CONSENSUS_CODE_JUDGE_EFFORT": "high",
            "KAILLM_CONSENSUS_CODE_JUDGE_MAX_TOK": "16384",
        })
    return args, env


def write_launch_script(
    dest_dir: Path,
    kaillm_exe: str,
    serve_args: list[str],
    serve_env: dict[str, str],
    *,
    model_label: str,
    is_windows: bool | None = None,
) -> Path:
    """Write a standalone one-click launch script (`run-kaillm.bat` on Windows, `run-kaillm.sh` on Linux)."""
    win = IS_WINDOWS if is_windows is None else is_windows
    dest_dir.mkdir(parents=True, exist_ok=True)
    if win:
        script_path = dest_dir / "run-kaillm.bat"
        safe_title = " ".join(re.sub(r'[&|<>^%"\r\n]+', " ", str(model_label)).split())
        lines = [
            "@echo off",
            f"rem One-click kaiLLM launcher for {safe_title}",
            "setlocal",
            'set "PYTHONUTF8=1"',
            f"title kaiLLM - {safe_title}",
        ]
        for k, v in sorted(serve_env.items()):
            safe_v = str(v).replace("%", "%%")
            lines.append(f'set "{k}={safe_v}"')
        _win_meta = frozenset(" ;,=&()^!%")
        q_parts: list[str] = []
        for raw_a in serve_args:
            a = str(raw_a).replace("%", "%%")
            q_parts.append(f'"{a}"' if (not a or any(ch in _win_meta for ch in a)) else a)
        quoted_args = " ".join(q_parts)
        safe_exe = str(kaillm_exe).replace("%", "%%")
        lines.append(f'"{safe_exe}" {quoted_args} %*')
        lines.append("if errorlevel 1 pause")
        script_path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        return script_path

    script_path = dest_dir / "run-kaillm.sh"
    lines = [
        "#!/usr/bin/env bash",
        f"# One-click kaiLLM launcher for {model_label}",
        "set -euo pipefail",
    ]
    for k, v in sorted(serve_env.items()):
        lines.append(f"export {k}={shlex.quote(v)}")
    quoted_cmd = " ".join(shlex.quote(a) for a in [kaillm_exe, *serve_args])
    lines.append(f'exec {quoted_cmd} "$@"')
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        script_path.chmod(0o755)
    except OSError:
        pass
    return script_path


def _install_runtime(
    *,
    project_root: Path,
    vllm_wheel: str | None = None,
    vllm_index: str | None = None,
    vllm_no_deps: bool = False,
    backend: str = "cuda",
    dry_run: bool = False,
) -> Path | None:
    """Install or update the isolated kaiLLM runtime using the platform-native installer."""
    existing = find_installed_kaillm()
    if dry_run:
        return existing or (
            Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData/Local")) / "kaillm/bin/kaillm.cmd"
            if IS_WINDOWS
            else Path.home() / ".local/bin/kaillm"
        )

    if IS_WINDOWS:
        installer = project_root / "tools/install_windows.py"
        if not installer.is_file():
            if existing is not None:
                return existing
            raise RuntimeError("Windows installer tools/install_windows.py not found in this checkout.")
        cmd = [sys.executable, str(installer), "--backend", backend]
        if backend == "cuda":
            if vllm_wheel:
                cmd.extend(["--vllm-wheel", vllm_wheel])
            if vllm_index:
                cmd.extend(["--vllm-index", vllm_index])
            if vllm_no_deps:
                cmd.append("--vllm-no-deps")
            print("  Installing kaiLLM Windows runtime (venv + PyTorch CUDA + Triton-Windows + runtime overlay)...", flush=True)
        else:
            print(f"  Installing kaiLLM Windows {backend.upper()} runtime (lightweight venv + official llama.cpp Vulkan/CPU)...", flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            if backend == "cuda":
                raise RuntimeError(
                    "Windows runtime installation failed. If PyPI has no native Windows vLLM wheel for your Python/CUDA, "
                    "re-run with `--vllm-wheel <path-or-url-to-vllm-windows.whl>` (see docs/windows.md)."
                )
            raise RuntimeError(
                f"Windows {backend.upper()} runtime installation failed. Check internet connectivity and retry `install.ps1`."
            )
        return find_installed_kaillm()

    installer_sh = project_root / "install.sh"
    if not installer_sh.is_file():
        if existing is not None:
            return existing
        raise RuntimeError("Linux installer install.sh not found in this checkout.")
    print("  Installing/verifying isolated kaiLLM Linux runtime (`bash install.sh`)...", flush=True)
    inst_env = {**os.environ, "UV_PYTHON_PREFERENCE": os.environ.get("UV_PYTHON_PREFERENCE", "only-managed")}
    subprocess.run(["bash", str(installer_sh)], cwd=str(project_root), env=inst_env, check=True)
    return find_installed_kaillm()


def _prompt_input(prompt: str, default: str = "") -> str:
    try:
        raw = input(prompt)
    except EOFError:
        return default
    return raw.strip() if raw is not None else default


def _render_banner(st: _Style) -> None:
    print()
    print(st.cyan("╔══════════════════════════════════════════════════════════════════════════╗"))
    print(st.cyan("║") + st.bold("                 kaiLLM — One-Click Local Deployment                      ") + st.cyan("║"))
    print(st.cyan("║") + "       Fast GGUF & kaiPTQ Inference · Auto-Tune · Consensus Decoding      " + st.cyan("║"))
    print(st.cyan("╚══════════════════════════════════════════════════════════════════════════╝"))
    print()


def _render_hardware(hw: HardwareProfile, st: _Style) -> None:
    if hw.total_vram_mib is not None:
        per_gib = hw.total_vram_mib / 1024
        if hw.gpu_count > 1:
            tot_gib = per_gib * hw.gpu_count
            vram_txt = (
                f"{per_gib:.1f} GiB/GPU, {tot_gib:.1f} GiB total"
                + (f" ({hw.free_vram_mib / 1024:.1f} GiB/GPU free)" if hw.free_vram_mib is not None else "")
            )
        else:
            vram_txt = (
                f"{per_gib:.1f} GiB total"
                + (f" ({hw.free_vram_mib / 1024:.1f} GiB free)" if hw.free_vram_mib is not None else "")
            )
    else:
        vram_txt = "Unified memory"
    match_txt = (
        f"{hw.matched_gpu_profile} (exact optimized profile)"
        if hw.exact_gpu_match
        else f"{hw.matched_gpu_profile} (nearest optimized profile)"
    )
    print(st.bold("[1/6] Hardware & Environment"))
    print(f"  OS / Arch       : {hw.os_name} {hw.arch}")
    if hw.backend in ("vulkan", "cpu"):
        bk_tag = "Vulkan (llama.cpp)" if hw.backend == "vulkan" else "CPU (llama.cpp)"
        mem_tag = f"{vram_txt}, unified" if hw.unified_memory else vram_txt
        print(f"  Accelerator     : {hw.gpu_name} ({bk_tag}, {mem_tag})")
        print(f"  Backend         : {st.green(bk_tag)} (no NVIDIA CUDA required)")
    else:
        print(f"  GPU             : {hw.gpu_name} (sm_{hw.compute_capability.replace('.', '')}, {vram_txt})")
        print(f"  Matched Profile : {st.green(match_txt)}")
    if hw.host_ram_gib is not None:
        print(f"  System RAM      : {hw.host_ram_gib:.1f} GiB available")
        if hw.total_vram_mib is not None and not hw.unified_memory:
            vram_tot_gib = (hw.total_vram_mib / 1024.0) * max(1, hw.gpu_count)
            usable_ram_gib = (
                max(0.0, hw.host_ram_gib - max(4.0, hw.host_ram_gib * 0.12))
                if hw.host_ram_gib > 8.0
                else max(0.0, hw.host_ram_gib * 0.80)
            )
            print(
                f"  Total Pool      : {vram_tot_gib + usable_ram_gib:.1f} GiB "
                f"({vram_tot_gib:.1f} GiB VRAM + {usable_ram_gib:.1f} GiB offloadable CPU RAM)"
            )
    if hw.disk_free_gib is not None:
        print(f"  Disk Free       : {hw.disk_free_gib:.1f} GiB")
    if hw.backend == "cuda":
        nvcc = find_nvcc()
        if IS_WINDOWS:
            cl = find_msvc_cl()
            print(f"  Windows Tools   : nvcc={'ok' if nvcc else 'missing (CUDA 13 needed)'}, MSVC cl.exe={'ok' if cl else 'missing (VS C++ Build Tools)'}")
        else:
            print(f"  CUDA Compiler   : {nvcc or 'bundled/auto'}")
    print()


def _render_model_table(recs: list[FitEvaluation], hw: HardwareProfile, st: _Style, *, expanded: bool = False) -> None:
    title = "All Compatible Checkpoints" if expanded else (
        f"Recommended Models for Your {hw.backend.upper()} Accelerator" if hw.backend in ("vulkan", "cpu") else "Recommended Models for Your GPU"
    )
    print(st.bold(f"[2/6] {title}"))
    if hw.backend in ("vulkan", "cpu"):
        print(st.dim("  Priority: Dondon (GGUF) -> Public · Standard GGUFs accelerated natively via Vulkan/CPU (Chimachima ITQ is CUDA-only)"))
    else:
        print(st.dim("  Priority: Chimachima (kaiPTQ) -> Dondon (GGUF) -> Public · Sized to maximize VRAM at 262k (or max below 262k)"))
    print()
    hdr = f"  {'#':>2}  {'Model':<16} {'Checkpoint':<29} {'Tier':<11} {'Weights':>8} {'Context':>8} {'KV':>5} {'Auto-N':>7}"
    print(st.bold(hdr))
    print("  " + "─" * 92)
    for idx, ev in enumerate(recs, 1):
        e = ev.entry
        tier_short = {"chimachima": "Chimachima", "dondon": "Dondon", "public": "Public"}.get(e.tier, e.tier)
        star = st.green("★") if idx == 1 else " "
        ctx_s = _fmt_ctx(ev.target_context)
        n_s = f"N={ev.auto_consensus_n}" if ev.auto_consensus_n >= 2 else "off"
        kv_s = "bf16" if ev.kv_mode == "auto" else ev.kv_mode
        line = f"  {idx:>2}{star} {e.family_name:<15} {e.variant_label:<29} {tier_short:<11} {_fmt_gb(e.vram_weight_bytes):>8} {ctx_s:>8} {kv_s:>5} {n_s:>7}"
        print(line)
        badge = gpu_match_badge(e, hw)
        extra_bits = [badge, f"VRAM ~{_fmt_gib(ev.vram_used_bytes)} ({int(ev.vram_utilization * 100)}%)"]
        if e.host_engram_bytes > 0:
            extra_bits.append(f"+{_fmt_gb(e.host_engram_bytes)} host RAM Engram")
        if ev.uses_cpu_offload:
            extra_bits.append("CPU RAM offload (slower than full-VRAM)")
        if ev.use_dflash:
            extra_bits.append("DFlash2 spec")
        elif ev.use_dspark:
            extra_bits.append("DSpark spec")
        print(st.dim("      " + " · ".join(extra_bits)))
    print()


def _render_custom_repo_table(
    repo_id: str,
    candidates: list[FitEvaluation],
    hw: HardwareProfile,
    st: _Style,
) -> None:
    print()
    print(st.bold(f"  Custom Repo: {repo_id} ({len(candidates)} GGUF checkpoint{'s' if len(candidates) != 1 else ''})"))
    print(st.dim("  Ranked by best GPU fit (maximizes VRAM at 262k or max achievable context below 262k)"))
    print()
    hdr = f"  {'#':>2}  {'GGUF File':<44} {'Weights':>8} {'Context':>8} {'KV':>5} {'Auto-N':>7} {'Status'}"
    print(st.bold(hdr))
    print("  " + "─" * 94)
    first_fit_shown = False
    for idx, ev in enumerate(candidates, 1):
        e = ev.entry
        label = e.variant_label if len(e.variant_label) <= 44 else ("…" + e.variant_label[-43:])
        if ev.fits:
            star = st.green("★") if not first_fit_shown else " "
            status_txt = st.green("Best fit") if not first_fit_shown else st.green("Fits")
            first_fit_shown = True
            ctx_s = _fmt_ctx(ev.target_context)
            kv_s = "bf16" if ev.kv_mode == "auto" else ev.kv_mode
            n_s = f"N={ev.auto_consensus_n}" if ev.auto_consensus_n >= 2 else "off"
        else:
            star = " "
            status_txt = st.red("Too large")
            ctx_s = "-"
            kv_s = "-"
            n_s = "-"
        print(f"  {idx:>2}{star} {label:<44} {_fmt_gb(e.vram_weight_bytes):>8} {ctx_s:>8} {kv_s:>5} {n_s:>7} {status_txt}")
        if ev.fits and (e.host_engram_bytes > 0 or ev.uses_cpu_offload or ev.use_dflash or ev.use_dspark):
            bits = []
            if e.host_engram_bytes > 0:
                bits.append(f"+{_fmt_gb(e.host_engram_bytes)} host RAM Engram")
            if ev.uses_cpu_offload:
                bits.append("CPU RAM offload (slower than full-VRAM)")
            if ev.use_dflash:
                bits.append("DFlash2 spec")
            elif ev.use_dspark:
                bits.append("DSpark spec")
            print(st.dim("      " + " · ".join(bits)))
    print()


def _ensure_safe_target_context(ev: FitEvaluation, max_context_cap: int) -> FitEvaluation:
    """Guarantee target_context is never 0 even if a user overrides a VRAM warning interactively."""
    if int(ev.target_context or 0) > 0:
        return ev
    native = int(ev.entry.native_context_len or 4096)
    fallback_ctx = max(1024, min(native, int(max_context_cap or 4096), 4096))
    return _dc_replace(ev, target_context=fallback_ctx)


def _format_catalog_suggestions(hw: HardwareProfile, max_context_cap: int) -> str:
    recs = recommend_models(hw, max_context_cap=max_context_cap, include_all_variants=False)
    if not recs:
        return "Run with `--check` to inspect compatible models for this GPU."
    top = ", ".join(f"`--model {r.entry.id}` ({r.entry.family_name} {r.entry.variant_label})" for r in recs[:2])
    return f"Recommended models that fit {hw.gpu_name}: {top}."


def _prompt_custom_repo_choice(
    hw: HardwareProfile,
    st: _Style,
    *,
    max_context_cap: int,
    non_interactive: bool,
    initial_input: str | None = None,
    requested_gguf: str | None = None,
    revision: str = "main",
) -> FitEvaluation | None:
    """Prompt for a custom Hugging Face repo (or local .gguf) and let the user pick a GGUF."""
    raw = initial_input
    while True:
        if not raw:
            raw = _prompt_input(
                "  Enter Hugging Face repo (e.g. owner/repo or URL) or local .gguf path ('b' to go back): ",
                "",
            )
            if not raw or raw.lower() in ("b", "back"):
                return None

        # Direct local .gguf path support
        cand_path = Path(raw).expanduser()
        if raw.lower().endswith(".gguf") and cand_path.is_file():
            ev = build_local_gguf_fit(cand_path, hw, max_context_cap=max_context_cap)
            if not ev.fits:
                print(st.yellow(f"  Warning: {cand_path.name} may not fit this GPU ({ev.reason})."))
                if non_interactive:
                    sugg = _format_catalog_suggestions(hw, max_context_cap)
                    raise ValueError(f"Local GGUF {cand_path.name} does not fit your GPU: {ev.reason}. {sugg}")
                confirm = _prompt_input(
                    st.yellow("  Continue anyway with minimum 4k context? [y/N]: "),
                    "n",
                )
                if confirm.lower() not in ("y", "yes"):
                    raw = None
                    continue
                ev = _ensure_safe_target_context(ev, max_context_cap)
            return ev

        repo_id = normalize_hf_repo_id(raw)
        if not repo_id:
            if non_interactive:
                raise ValueError(f"Invalid Hugging Face repo or GGUF path: {raw!r}")
            print(st.yellow("  Enter a Hugging Face repo like 'owner/repo', a huggingface.co URL, or a local .gguf file."))
            raw = None
            continue

        print(st.dim(f"  Fetching GGUF list from https://huggingface.co/{repo_id} ..."), flush=True)
        try:
            candidates = discover_hf_gguf_candidates(
                repo_id, hw, max_context_cap=max_context_cap, revision=revision
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            if non_interactive:
                raise RuntimeError(f"Could not inspect Hugging Face repo {repo_id!r}: {exc}") from exc
            print(st.red(f"  Could not load repo '{repo_id}': {exc}"))
            raw = None
            continue

        fitting = [c for c in candidates if c.fits]

        if requested_gguf:
            chosen = _select_gguf_from_candidates(candidates, requested_gguf)
            if not chosen.fits:
                if fitting:
                    alt = fitting[0]
                    kv_s = "bf16" if alt.kv_mode == "auto" else alt.kv_mode
                    if non_interactive:
                        print(
                            st.yellow(
                                f"  [auto-adjust] {chosen.entry.variant_label} does not fit {hw.gpu_name} "
                                f"({chosen.reason})."
                            )
                        )
                        print(
                            st.green(
                                f"  [auto-adjust] Switched to largest fitting GGUF in {repo_id}: "
                                f"{alt.entry.variant_label} ({_fmt_ctx(alt.target_context)} ctx, {kv_s}).\n"
                            )
                        )
                        return alt
                    print(st.yellow(f"  Warning: {chosen.entry.variant_label} exceeds GPU VRAM ({chosen.reason})."))
                    use_alt = _prompt_input(
                        f"  Switch to fitting GGUF {alt.entry.variant_label} ({_fmt_ctx(alt.target_context)} ctx, {kv_s})? [Y/n]: ",
                        "y",
                    )
                    if use_alt.lower() not in ("n", "no"):
                        return alt
                    requested_gguf = None
                else:
                    sugg = _format_catalog_suggestions(hw, max_context_cap)
                    if non_interactive:
                        raise ValueError(
                            f"{chosen.entry.variant_label} does not fit {hw.gpu_name} ({chosen.reason}), "
                            f"and no smaller GGUF in {repo_id} fits. {sugg}"
                        )
                    print(st.red(f"  No GGUF in {repo_id} fits {hw.gpu_name} ({chosen.reason})."))
                    print(st.yellow(f"  {sugg}"))
                    raw = None
                    requested_gguf = None
                    continue
            else:
                return chosen

        _render_custom_repo_table(repo_id, candidates, hw, st)
        if non_interactive:
            if not fitting:
                reason = candidates[0].reason if candidates else "insufficient GPU VRAM"
                sugg = _format_catalog_suggestions(hw, max_context_cap)
                raise ValueError(f"No GGUF in {repo_id} fits {hw.gpu_name} ({reason}). {sugg}")
            chosen = fitting[0]
            print(f"  Auto-selected #1: {st.bold(chosen.entry.family_name + ' — ' + chosen.entry.variant_label)}\n")
            return chosen

        if not fitting:
            sugg = _format_catalog_suggestions(hw, max_context_cap)
            print(st.yellow(f"  Note: None of the GGUFs in {repo_id} fit {hw.gpu_name}. {sugg}"))

        while True:
            ans = _prompt_input(f"  Choose a GGUF number (1-{len(candidates)}, 'b' to go back) [1]: ", "1")
            if ans == "":
                ans = "1"
            if ans.lower() in ("b", "back"):
                return None
            pick: FitEvaluation | None = None
            if ans.isdigit():
                idx = int(ans)
                if 1 <= idx <= len(candidates):
                    pick = candidates[idx - 1]
            if pick is None:
                # Also allow typing a quant substring like Q4_K_M directly
                try:
                    pick = _select_gguf_from_candidates(candidates, ans)
                except ValueError:
                    print(st.yellow(f"  Enter a number 1-{len(candidates)}, a quant name (e.g. Q4_K_M), or 'b' to go back."))
                    continue
            if not pick.fits:
                confirm = _prompt_input(
                    st.yellow(f"  Warning: {pick.reason}. Continue anyway with minimum 4k context? [y/N]: "),
                    "n",
                )
                if confirm.lower() not in ("y", "yes"):
                    continue
                pick = _ensure_safe_target_context(pick, max_context_cap)
            return pick


def _prompt_model_choice(
    hw: HardwareProfile,
    st: _Style,
    *,
    max_context_cap: int,
    non_interactive: bool,
    requested_model: str | None,
    requested_repo: str | None = None,
    requested_gguf: str | None = None,
    revision: str = "main",
) -> FitEvaluation:
    if requested_repo:
        picked = _prompt_custom_repo_choice(
            hw,
            st,
            max_context_cap=max_context_cap,
            non_interactive=non_interactive,
            initial_input=requested_repo,
            requested_gguf=requested_gguf,
            revision=revision,
        )
        if picked is not None:
            return picked

    recs = recommend_models(hw, max_context_cap=max_context_cap, include_all_variants=False)
    if not recs and not requested_model:
        if non_interactive:
            raise RuntimeError(
                f"No catalog checkpoints fit {hw.gpu_name} (sm_{hw.compute_capability.replace('.', '')}). "
                "Pass `--repo owner/repo` or a custom GGUF via `kaillm serve`."
            )

    if requested_model:
        # Allow passing a local .gguf path or HF owner/repo directly to --model as well.
        if requested_model.lower().endswith(".gguf") and Path(requested_model).expanduser().is_file():
            ev = build_local_gguf_fit(Path(requested_model), hw, max_context_cap=max_context_cap)
            if not ev.fits:
                if non_interactive:
                    sugg = _format_catalog_suggestions(hw, max_context_cap)
                    raise ValueError(f"Local GGUF {Path(requested_model).name} does not fit your GPU: {ev.reason}. {sugg}")
                print(st.yellow(f"  Warning: {Path(requested_model).name} may not fit this GPU ({ev.reason})."))
                ev = _ensure_safe_target_context(ev, max_context_cap)
            return ev
        if normalize_hf_repo_id(requested_model) is not None and find_checkpoint_by_id(requested_model) is None:
            picked = _prompt_custom_repo_choice(
                hw,
                st,
                max_context_cap=max_context_cap,
                non_interactive=non_interactive,
                initial_input=requested_model,
                requested_gguf=requested_gguf,
                revision=revision,
            )
            if picked is not None:
                return picked
        entry = find_checkpoint_by_id(requested_model)
        if entry is None:
            # Also match by family_id (uses promoted winner for that family)
            for ev in recs:
                if ev.entry.family_id.lower() == requested_model.strip().lower():
                    return ev
            # Match across all variants by substring
            needle = requested_model.strip().lower()
            all_evs = recommend_models(hw, max_context_cap=max_context_cap, include_all_variants=True)
            for ev in all_evs:
                if needle in ev.entry.id.lower() or needle in ev.entry.variant_label.lower():
                    return ev
            raise ValueError(
                f"Unknown catalog model {requested_model!r}. Run with `--check --all-variants` or `--repo owner/repo`."
            )
        ev = evaluate_checkpoint_fit(entry, hw, max_context_cap=max_context_cap)
        if not ev.fits:
            raise ValueError(f"Selected checkpoint {entry.id} does not fit your GPU: {ev.reason}")
        return ev

    expanded = False
    current = recs
    if current:
        _render_model_table(current, hw, st, expanded=False)

    if non_interactive:
        print(f"  Auto-selected #1: {st.bold(current[0].entry.family_name + ' — ' + current[0].entry.variant_label)}\n")
        return current[0]

    while True:
        hint = "[1]" if current else ""
        toggle_txt = ", 'a' for all variants" if not expanded else ", 'r' for recommended"
        ans = _prompt_input(
            f"  Choose a model (1-{len(current)}{toggle_txt}, 'c' for custom HF repo/GGUF) {hint}: ",
            "1" if current else "c",
        )
        if ans == "" and current:
            return current[0]
        low = ans.lower()
        if low == "a" and not expanded:
            expanded = True
            current = recommend_models(hw, max_context_cap=max_context_cap, include_all_variants=True)
            _render_model_table(current, hw, st, expanded=True)
            continue
        if low == "r" and expanded:
            expanded = False
            current = recs
            _render_model_table(current, hw, st, expanded=False)
            continue
        if low in ("c", "custom", "repo", "hf"):
            picked = _prompt_custom_repo_choice(
                hw, st, max_context_cap=max_context_cap, non_interactive=False, revision=revision
            )
            if picked is not None:
                return picked
            if current:
                _render_model_table(current, hw, st, expanded=expanded)
            continue
        if ans.isdigit():
            idx = int(ans)
            if 1 <= idx <= len(current):
                return current[idx - 1]
        # Allow pasting an HF repo (`owner/repo` / URL) or local `.gguf` directly at the prompt!
        if normalize_hf_repo_id(ans) is not None or (ans.lower().endswith(".gguf") and Path(ans).expanduser().is_file()):
            picked = _prompt_custom_repo_choice(
                hw,
                st,
                max_context_cap=max_context_cap,
                non_interactive=False,
                initial_input=ans,
                revision=revision,
            )
            if picked is not None:
                return picked
            if current:
                _render_model_table(current, hw, st, expanded=expanded)
            continue
        print(st.yellow(f"  Enter 1-{len(current)}, 'a' for all variants, 'c' (or paste owner/repo) for a custom GGUF."))


def _prompt_options(
    fit: FitEvaluation,
    hw: HardwareProfile,
    st: _Style,
    *,
    autotune_enabled: bool,
    autotune_mode: str,
    consensus_enabled: bool,
    non_interactive: bool,
) -> tuple[bool, str, bool]:
    """Interactive checkboxes with Auto-tune (with multi-hour warning) & Consensus checked by default."""
    if hw.backend in ("vulkan", "cpu"):
        print(st.bold("[3/6] Deployment Options"))
        print(st.dim(f"  Running on {hw.backend.upper()} backend (llama.cpp): CUDA auto-tune and multi-stream consensus are skipped for peak single-stream speed.\n"))
        return False, autotune_mode, False
    auto_on = autotune_enabled
    mode = autotune_mode
    cons_on = consensus_enabled

    def _print_boxes() -> None:
        print(st.bold("[3/6] Deployment Options (both checked by default)"))
        box_a = st.green("[x]") if auto_on else "[ ]"
        box_c = st.green("[x]") if cons_on else "[ ]"
        eta_txt = "typically 1–4 hours" if mode == "full" else "typically 20–60 minutes (full mode: 1–4 hours)"
        print(f"  {box_a} 1. Auto-tune checkpoint for your exact GPU & model ({st.bold(mode)} mode)")
        print("         Optimizes kaiLLM's speed/quality profile for this exact hardware + checkpoint.")
        print(st.yellow(f"         WARNING: Auto-tuning can take a long time ({eta_txt})."))
        print(st.dim("         Results are cached locally so all future launches start immediately."))
        print()
        if fit.auto_consensus_n >= 2:
            n_desc = f"auto-adjusted N={fit.auto_consensus_n} streams for ~{fit.est_kv_tokens // 1000}k KV tokens"
        else:
            n_desc = "auto-disabled on this GPU (VRAM too tight for multi-stream KV; runs single-stream safely)"
        print(f"  {box_c} 2. Consensus decoding ({st.bold(n_desc)})")
        print("         Batches parallel streams with zero-execution critique & tiered cascade for higher accuracy;")
        print("         N automatically adapts to available GPU memory at launch.")
        print()

    _print_boxes()
    if non_interactive:
        return auto_on, mode, cons_on

    while True:
        ans = _prompt_input(
            "  Toggle options (1 = auto-tune, 2 = consensus, m = quick/full mode), or Enter to continue [Enter]: ",
            "",
        )
        if ans == "":
            return auto_on, mode, cons_on
        tokens = [tok.strip().lower() for tok in ans.replace(",", " ").split() if tok.strip()]
        changed = False
        for tok in tokens:
            if tok in ("1", "a", "autotune"):
                auto_on = not auto_on
                changed = True
            elif tok in ("2", "c", "consensus"):
                cons_on = not cons_on
                changed = True
            elif tok in ("m", "mode"):
                mode = "quick" if mode == "full" else "full"
                changed = True
        if changed:
            print()
            _print_boxes()
        else:
            print(st.yellow("  Enter 1, 2, m, or press Enter to confirm."))


def _reconcile_fit_with_profiled_kv(
    fit: FitEvaluation,
    profiled_kv_tokens: int | None,
) -> tuple[FitEvaluation, str | None]:
    """Align `fit.target_context` & `auto_consensus_n` to vLLM's live GPU-profiled KV capacity."""
    if not profiled_kv_tokens or int(profiled_kv_tokens) <= 0:
        return fit, None
    kv_toks = int(profiled_kv_tokens)
    safe_cap = int(kv_toks * 0.95)
    new_ctx = fit.target_context
    if fit.target_context > safe_cap:
        ladder_ok = [c for c in _PREFLIGHT_CONTEXT_LADDER if c <= safe_cap and c < fit.target_context]
        new_ctx = ladder_ok[0] if ladder_ok else max(4096, min(kv_toks, (safe_cap // 4096) * 4096))
    # Cap auto Consensus N so parallel streams never exceed profiled GPU KV capacity.
    est_n = max(1, min(fit.auto_consensus_n, max(1, kv_toks // 32_768)))
    if new_ctx == fit.target_context and est_n == fit.auto_consensus_n and kv_toks == fit.est_kv_tokens:
        return fit, None
    updated = _dc_replace(
        fit,
        target_context=new_ctx,
        est_kv_tokens=kv_toks,
        auto_consensus_n=est_n,
    )
    note = None
    if new_ctx != fit.target_context or est_n != fit.auto_consensus_n:
        note = (
            f"aligned context {_fmt_ctx(fit.target_context)} -> {_fmt_ctx(new_ctx)} "
            f"(Consensus N={est_n}) to match live vLLM KV capacity ({kv_toks:,} tokens)"
        )
    return updated, note


def _run_autotune_step(
    python_exe: Path,
    paths: dict[str, str | None],
    fit: FitEvaluation,
    *,
    device: str,
    host: str,
    port: int,
    mode: str,
    levels: str | None = None,
    budget_kld: float = 0.02,
    min_ear: float = 0.95,
    st: _Style,
    dry_run: bool = False,
) -> tuple[int | None, int | None]:
    """Run `kaillm autotune` for the selected checkpoint and return `(winning_level, profiled_kv_tokens)`."""
    print(st.bold("[5/6] Auto-Tuning Checkpoint for Your Exact Hardware"), flush=True)
    eta = "1–4 hours" if mode == "full" else "20–60 minutes"
    print(st.yellow(f"  Note: Auto-tuning benchmarks candidate speed/quality levels and can take {eta}."), flush=True)
    print(st.dim("  Press Ctrl+C to skip auto-tuning and fall back to default serving.\n"), flush=True)

    # Use 73728 (8k+64k) cap for autotune matrix if model context >= 73728, else model's target context.
    safe_ctx = max(4096, int(fit.target_context or 0))
    tune_ctx = min(safe_ctx, 73_728) if safe_ctx >= 73_728 else safe_ctx
    if levels:
        eff_levels = levels
    elif fit.entry.architecture == "qwen4exp":
        eff_levels = "0-10" if mode == "full" else "0,1,2,3,5"
    else:
        # Non-Qwen4 architectures expose 4 distinct levels (L0 exact, L1 balanced, L2 aggressive, L3 wild).
        eff_levels = "0,1,2,3"
    cmd = [
        str(python_exe), "-m", "kaillm.cli", "autotune",
        str(paths["model_path"]),
        "--device", str(device),
        "--host", str(host),
        "--port", str(port),
        "--max-model-len", str(tune_ctx),
        "--levels", str(eff_levels),
        "--budget", str(budget_kld),
        "--min-ear", str(min_ear),
        "--mode", str(mode),
    ]
    stages = max(1, len([d.strip() for d in str(device).split(",") if d.strip()]))
    if stages > 1:
        pflag = _multi_gpu_parallel_flag(fit.entry.architecture, tier=fit.entry.tier, gpu_count=stages)
        cmd.extend([pflag, str(stages)])
    if paths.get("ple_path"):
        cmd.extend(["--ple", str(paths["ple_path"])])
    if paths.get("tokenizer_path"):
        cmd.extend(["--tokenizer", str(paths["tokenizer_path"])])
    if fit.kv_mode and fit.kv_mode != "auto" and fit.entry.architecture != "qwen4exp":
        cmd.extend(["--kv-cache-dtype", str(fit.kv_mode)])
    if paths.get("dflash_path"):
        cmd.extend(["--dflash", str(paths["dflash_path"])])
    elif paths.get("dspark_path"):
        cmd.extend(["--dspark", str(paths["dspark_path"])])
    if dry_run:
        cmd.append("--dry-run")
        print("  [dry-run] Would run:", " ".join(cmd), flush=True)
        return None, None

    tune_env = {**os.environ, "PYTHONSAFEPATH": "1"}
    if fit.entry.architecture in ("qwen35", "qwen35moe") and fit.entry.tier != "chimachima":
        tune_env["KAILLM_ALLOW_QWEN35_SM86"] = "1"
    tune_cwd = str(Path(paths["model_path"]).parent) if Path(paths["model_path"]).parent.is_dir() else None
    try:
        res = subprocess.run(cmd, env=tune_env, cwd=tune_cwd, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Auto-tune failed (exit code {res.returncode}): none of the candidate serving levels "
                "could start on this GPU/runtime. Check the error above or re-run with `--no-autotune`."
            )
    except KeyboardInterrupt:
        print(st.yellow("\n  Auto-tune skipped by user; continuing with default serving."))
        return None, None

    # Read winning level + real vLLM-profiled KV capacity from cached autotune profile.
    try:
        probe = (
            "import json, sys; from kaillm import autotune; "
            "gpu = autotune.detect_gpu_profile(sys.argv[1]); "
            "mod = autotune.detect_model_profile(sys.argv[2], ple=sys.argv[3] or None); "
            "prof = autotune.load_profile(autotune.profile_cache_path(gpu, mod)); "
            "sel = autotune.select_best_level(prof, max_kld=float(sys.argv[4]), min_ear=float(sys.argv[5])) if prof else None; "
            "print(json.dumps({'level': sel.get('level'), 'gpu_kv_cache_tokens': sel.get('gpu_kv_cache_tokens')}) if sel else '')"
        )
        out = subprocess.check_output(
            [
                str(python_exe), "-c", probe,
                str(device), str(paths["model_path"]), str(paths.get("ple_path") or ""),
                str(budget_kld), str(min_ear),
            ],
            env=tune_env,
            cwd=tune_cwd,
            text=True,
        ).strip()
        if out:
            parsed = json.loads(out)
            lvl_val = parsed.get("level")
            kv_toks = parsed.get("gpu_kv_cache_tokens")
            if lvl_val is not None:
                chosen_lvl = int(lvl_val)
                print(st.green(f"  Auto-tune complete! Selected optimal --trust-me-bro level: L{chosen_lvl}\n"))
                return chosen_lvl, (int(kv_toks) if kv_toks else None)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        pass
    return None, None


_PREFLIGHT_CONTEXT_LADDER: tuple[int, ...] = (
    262_144,
    196_608,
    131_072,
    98_304,
    65_536,
    49_152,
    32_768,
    16_384,
    8_192,
)

_RECOVERABLE_STARTUP_MARKERS: tuple[str, ...] = (
    "out of memory",
    "outofmemoryerror",
    "cuda error: out of memory",
    "cuda error",
    "illegal memory access",
    "of kv cache, but only",
    "kv cache is needed",
    "larger than the available kv cache memory",
    "exceeds the available kv cache",
    "estimated maximum model length is",
    "turboquant kv cache requires",
    "notimplementederror",
    "enginedeaderror",
    "address already in use",
    "errno 98",
)


def _pick_next_free_port(host: str, start_port: int, *, max_scan: int = 40) -> int:
    import socket

    bind_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    for cand in range(int(start_port), min(65535, int(start_port) + max_scan)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((bind_host, cand))
                return cand
        except OSError:
            continue
    return int(start_port) + 1


def _refine_fit_from_local_checkpoint(
    fit: FitEvaluation,
    paths: dict[str, str | None],
    hw: HardwareProfile,
    *,
    max_context_cap: int = TARGET_CONTEXT_TOKENS,
) -> FitEvaluation:
    """Inspect real downloaded GGUF/Humming metadata to replace filename-based guesses with exact architecture & context."""
    model_str = paths.get("model_path")
    if not model_str:
        return fit
    model_path = Path(model_str)
    if not model_path.exists():
        return fit
    if not (fit.entry.id.startswith(("custom-", "local-")) or fit.entry.architecture == "gguf"):
        return fit

    from . import cli as _cli

    new_arch = fit.entry.architecture
    new_native_ctx = fit.entry.native_context_len
    new_vram_bytes = fit.entry.vram_weight_bytes
    new_kv_bpt = fit.entry.kv_bytes_per_token_bf16
    if model_path.is_file():
        md = _cli._read_gguf_kv_header(model_path)
        real_arch = md.get("general.architecture")
        if isinstance(real_arch, str) and real_arch.strip():
            new_arch = real_arch.strip()
            ctx_val = _cli._first_int(md, f"{new_arch}.context_length", 0)
            if ctx_val > 0:
                new_native_ctx = ctx_val
            real_vram = _cli._gguf_vram_weight_bytes(model_path, new_arch)
            if real_vram > 0:
                new_vram_bytes = real_vram
            est = _cli._estimate_kv_bytes(model_path, 8192)
            if est is not None:
                min_kv_8k, _ = est
                fixed_est = 384 * (1024 * 1024) if new_arch in ("qwen4exp", "inkling2_loop") else 256 * (1024 * 1024)
                bpt_est = int(max(0, min_kv_8k - fixed_est) / 8192)
                if bpt_est >= 4096:
                    new_kv_bpt = bpt_est
    elif model_path.is_dir() and (model_path / "config.json").is_file():
        try:
            cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
            tc = cfg.get("text_config") or cfg
            mtype = str(cfg.get("model_type") or tc.get("model_type") or "").lower()
            if "qwen4_exp" in mtype:
                new_arch = "qwen4exp"
            elif "qwen3_5" in mtype or "qwen35" in mtype:
                new_arch = "qwen35"
            ctx_val = int(tc.get("max_position_embeddings", 0) or 0)
            if ctx_val > 0:
                new_native_ctx = ctx_val
            real_vram = _cli._safetensors_vram_weight_bytes(model_path)
            if real_vram > 0:
                new_vram_bytes = real_vram
        except (OSError, ValueError):
            pass

    if (
        new_arch == fit.entry.architecture
        and new_native_ctx == fit.entry.native_context_len
        and new_vram_bytes == fit.entry.vram_weight_bytes
        and new_kv_bpt == fit.entry.kv_bytes_per_token_bf16
    ):
        return fit
    refined_entry = _dc_replace(
        fit.entry,
        architecture=new_arch,
        native_context_len=new_native_ctx,
        vram_weight_bytes=new_vram_bytes,
        kv_bytes_per_token_bf16=new_kv_bpt,
    )
    refined_fit = evaluate_checkpoint_fit(refined_entry, hw, max_context_cap=max_context_cap)
    return refined_fit if refined_fit.fits else _dc_replace(fit, entry=refined_entry, target_context=min(fit.target_context, new_native_ctx))

_VLLM_EST_MAX_LEN_RE = re.compile(r"estimated maximum model length is (\d+)", re.IGNORECASE)


def _extract_error_summary(output: str) -> str:
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        low = ln.lower()
        if any(tok in low for tok in ("kaillm:", "outofmemory", "out of memory", "notimplementederror", "valueerror:", "runtimeerror:")):
            return ln[:240]
    return lines[-1][:240] if lines else "unknown startup error"


def _probe_serve_dry_run(
    python_exe: Path,
    serve_args: list[str],
    serve_env: dict[str, str],
    *,
    cwd: str | None = None,
) -> tuple[bool, str]:
    """Validate exact `kaillm serve ... --dry-run` against the real downloaded GGUF and live GPU VRAM."""
    py_safe = ["-P"] if sys.version_info >= (3, 11) else []
    cmd = [str(python_exe), *py_safe, "-m", "kaillm.cli", *serve_args, "--dry-run"]
    env = {**os.environ, **serve_env, "PYTHONSAFEPATH": "1"}
    try:
        res = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if res.returncode == 0:
        return True, ""
    return False, _extract_error_summary((res.stderr or "") + "\n" + (res.stdout or ""))


def find_alternative_checkpoints(
    failed_fit: FitEvaluation,
    hw: HardwareProfile,
    *,
    max_context_cap: int = TARGET_CONTEXT_TOKENS,
    limit: int = 3,
) -> list[FitEvaluation]:
    """Suggest better-fitting checkpoints (same family -> same architecture -> other recommended families)."""
    all_evs = recommend_models(hw, max_context_cap=max_context_cap, include_all_variants=True)
    same_family = [
        ev for ev in all_evs
        if ev.entry.id != failed_fit.entry.id
        and ev.entry.family_id == failed_fit.entry.family_id
        and ev.entry.vram_weight_bytes < failed_fit.entry.vram_weight_bytes
    ]
    same_family.sort(
        key=lambda ev: (
            TIER_PRIORITY.get(ev.entry.tier, 99),
            tuple(-x for x in rank_fit_evaluation(ev)),
        )
    )
    same_arch = [
        ev for ev in all_evs
        if ev.entry.id != failed_fit.entry.id
        and ev.entry.family_id != failed_fit.entry.family_id
        and ev.entry.architecture == failed_fit.entry.architecture
    ]
    same_arch.sort(
        key=lambda ev: (
            TIER_PRIORITY.get(ev.entry.tier, 99),
            tuple(-x for x in rank_fit_evaluation(ev)),
        )
    )
    promoted_other = [
        ev for ev in recommend_models(hw, max_context_cap=max_context_cap, include_all_variants=False)
        if ev.entry.family_id != failed_fit.entry.family_id
    ]
    other_smaller = [ev for ev in promoted_other if ev.entry.vram_weight_bytes <= failed_fit.entry.vram_weight_bytes]
    other_rest = [ev for ev in promoted_other if ev.entry.vram_weight_bytes > failed_fit.entry.vram_weight_bytes]
    seen: set[str] = set()
    out: list[FitEvaluation] = []
    for ev in (*same_family, *same_arch, *other_smaller, *other_rest):
        if ev.entry.id not in seen:
            seen.add(ev.entry.id)
            out.append(ev)
        if len(out) >= limit:
            break
    return out


def auto_adjust_fit_settings(
    python_exe: Path,
    fit: FitEvaluation,
    paths: dict[str, str | None],
    *,
    host: str,
    port: int,
    device: str,
    enable_consensus: bool,
    consensus_n: str | int,
    trust_me_bro_level: int | None,
    hw: HardwareProfile,
    dry_run_probe: Any = None,
) -> tuple[FitEvaluation | None, dict[str, str | None], int | None, str | None, str]:
    """Probe exact `kaillm serve --dry-run` and automatically search safer settings if initial config fails.

    Returns `(adjusted_fit_or_None, adjusted_paths, adjusted_tmb_level, adjustment_note, initial_error)`.
    """
    probe_fn = dry_run_probe or _probe_serve_dry_run
    model_parent = str(Path(paths["model_path"]).parent) if paths.get("model_path") and Path(paths["model_path"]).parent.is_dir() else None

    def _try_one(cand_fit: FitEvaluation, cand_paths: dict[str, str | None], cand_tmb: int | None) -> tuple[bool, str]:
        s_args, s_env = build_serve_spec(
            cand_fit,
            cand_paths,
            host=host,
            port=port,
            device=device,
            enable_consensus=enable_consensus,
            consensus_n=consensus_n,
            trust_me_bro_level=cand_tmb,
            hw=hw,
        )
        return probe_fn(python_exe, s_args, s_env, cwd=model_parent)

    ok, init_err = _try_one(fit, paths, trust_me_bro_level)
    if ok:
        return fit, paths, trust_me_bro_level, None, ""

    candidates: list[tuple[FitEvaluation, dict[str, str | None], int | None, str]] = []
    low_err = init_err.lower()

    # 1. If a tuned TMB level failed validation, try exact L0 first.
    if trust_me_bro_level is not None and int(trust_me_bro_level) > 0:
        candidates.append((fit, dict(paths), 0, f"reverted --trust-me-bro L{trust_me_bro_level} -> L0 (exact)"))

    # 2. If a non-auto KV dtype caused NotImplementedError or unsupported KV, switch to auto (bf16).
    base_kv_modes: list[str] = [fit.kv_mode]
    if fit.entry.architecture == "qwen4exp":
        for m in ("k8v4", "tq4", "auto"):
            if m not in base_kv_modes:
                base_kv_modes.append(m)
    elif fit.kv_mode != "auto" or "turboquant" in low_err or "notimplementederror" in low_err:
        if "auto" not in base_kv_modes:
            base_kv_modes.insert(0, "auto")

    # 3. Try more compact KV modes at the current context first (Qwen4).
    for kv_m in base_kv_modes:
        if kv_m != fit.kv_mode:
            c_fit = _dc_replace(fit, kv_mode=kv_m)
            candidates.append((c_fit, dict(paths), trust_me_bro_level, f"switched KV cache {fit.kv_mode} -> {kv_m}"))

    # 4. Step down --max-model-len along the context ladder (highest achievable context first).
    smaller_ctxs = [c for c in _PREFLIGHT_CONTEXT_LADDER if c < fit.target_context]
    for ctx in smaller_ctxs:
        for kv_m in base_kv_modes:
            c_fit = _dc_replace(fit, target_context=ctx, kv_mode=kv_m)
            kv_note = f", KV={kv_m}" if kv_m != fit.kv_mode else ""
            candidates.append(
                (c_fit, dict(paths), 0 if (trust_me_bro_level and trust_me_bro_level > 0) else trust_me_bro_level,
                 f"lowered context {_fmt_ctx(fit.target_context)} -> {_fmt_ctx(ctx)}{kv_note}")
            )

    # 5. If a drafter (--dspark / --dflash) is active, try disabling it to reclaim VRAM & KV headroom.
    if paths.get("dspark_path") or paths.get("dflash_path"):
        no_draft_paths = {**paths, "dspark_path": None, "dflash_path": None}
        for ctx in [fit.target_context, *smaller_ctxs]:
            c_fit = _dc_replace(fit, target_context=ctx, use_dspark=False, use_dflash=False)
            candidates.append(
                (c_fit, no_draft_paths, 0 if (trust_me_bro_level and trust_me_bro_level > 0) else trust_me_bro_level,
                 f"disabled speculative drafter + context {_fmt_ctx(ctx)}")
            )

    # 6. Last resort: disable multi-stream consensus at smallest feasible context.
    if enable_consensus:
        for ctx in [fit.target_context, *smaller_ctxs]:
            c_fit = _dc_replace(fit, target_context=ctx, auto_consensus_n=1, use_dspark=False, use_dflash=False)
            no_draft_paths = {**paths, "dspark_path": None, "dflash_path": None}
            candidates.append((c_fit, no_draft_paths, 0, f"single-stream (consensus off) + context {_fmt_ctx(ctx)}"))

    for cand_fit, cand_paths, cand_tmb, desc in candidates:
        c_ok, _ = _try_one(cand_fit, cand_paths, cand_tmb)
        if c_ok:
            return cand_fit, cand_paths, cand_tmb, desc, init_err

    return None, paths, trust_me_bro_level, None, init_err


def _preflight_validate_and_recover(
    python_exe: Path,
    chosen: FitEvaluation,
    paths: dict[str, str | None],
    *,
    target_models_dir: Path,
    host: str,
    port: int,
    device: str,
    enable_consensus: bool,
    consensus_n: str | int,
    trust_me_bro_level: int | None,
    hw: HardwareProfile,
    st: _Style,
    non_interactive: bool,
    max_context_cap: int = TARGET_CONTEXT_TOKENS,
    dry_run_probe: Any = None,
) -> tuple[FitEvaluation, dict[str, str | None], int | None]:
    """Validate launch plan against real GGUF & live GPU VRAM; auto-adjust settings or offer another model."""
    adj_fit, adj_paths, adj_tmb, note, init_err = auto_adjust_fit_settings(
        python_exe,
        chosen,
        paths,
        host=host,
        port=port,
        device=device,
        enable_consensus=enable_consensus,
        consensus_n=consensus_n,
        trust_me_bro_level=trust_me_bro_level,
        hw=hw,
        dry_run_probe=dry_run_probe,
    )
    if note is None and adj_fit is not None:
        return chosen, paths, trust_me_bro_level

    alts = find_alternative_checkpoints(chosen, hw, max_context_cap=max_context_cap)
    print(st.yellow(f"\n  Pre-flight check caught a fit issue with {chosen.entry.variant_label}:"))
    print(st.yellow(f"    {init_err}"))

    if non_interactive:
        if adj_fit is not None:
            print(st.green(f"  Auto-adjusted settings: {note} (verified to fit live GPU VRAM)."))
            if alts:
                alt = alts[0]
                print(
                    st.dim(
                        f"  Tip: for larger context, you can also run with `--model {alt.entry.id}` "
                        f"({alt.entry.variant_label}, {_fmt_gb(alt.entry.vram_weight_bytes)}, {_fmt_ctx(alt.target_context)} ctx)."
                    )
                )
            print()
            return adj_fit, adj_paths, adj_tmb
        if alts:
            alt = alts[0]
            print(
                st.green(
                    f"  Auto-switching to best fitting alternative: {alt.entry.family_name} — "
                    f"{alt.entry.variant_label} ({_fmt_gb(alt.entry.vram_weight_bytes)}, {_fmt_ctx(alt.target_context)} ctx).\n"
                )
            )
            alt_paths = download_checkpoint_bundle(alt, target_models_dir, dry_run=False)
            return alt, alt_paths, 0
        raise RuntimeError(f"Could not auto-adjust settings for {chosen.entry.variant_label}: {init_err}")

    # Interactive recovery menu: let the user accept adjusted settings OR switch to a suggested smaller model!
    menu: list[tuple[str, Any]] = []
    print()
    if adj_fit is not None:
        menu.append(("adjust", (adj_fit, adj_paths, adj_tmb)))
        print(
            f"  {st.bold(str(len(menu)))}. Auto-adjusted settings for this model: "
            f"{st.green(note)} (verified)"
        )
    for alt in alts:
        menu.append(("switch", alt))
        kv_s = "bf16" if alt.kv_mode == "auto" else alt.kv_mode
        n_s = f"N={alt.auto_consensus_n}" if alt.auto_consensus_n >= 2 else "single-stream"
        print(
            f"  {st.bold(str(len(menu)))}. Switch to alternative model: "
            f"{st.cyan(alt.entry.family_name + ' — ' + alt.entry.variant_label)} "
            f"({_fmt_gb(alt.entry.vram_weight_bytes)}, {_fmt_ctx(alt.target_context)} {kv_s}, {n_s})"
        )
    if not menu:
        raise RuntimeError(f"No valid fallback found for {chosen.entry.variant_label}: {init_err}")

    while True:
        ans = _prompt_input(f"  Choose recovery option (1-{len(menu)}) [1]: ", "1")
        if ans == "":
            ans = "1"
        if ans.isdigit() and 1 <= int(ans) <= len(menu):
            kind, payload = menu[int(ans) - 1]
            if kind == "adjust":
                a_fit, a_paths, a_tmb = payload
                print(st.green(f"  Applied adjusted settings: {note}\n"))
                return a_fit, a_paths, a_tmb
            alt_fit = payload
            print(st.green(f"  Switching to {alt_fit.entry.family_name} — {alt_fit.entry.variant_label}...\n"))
            alt_paths = download_checkpoint_bundle(alt_fit, target_models_dir, dry_run=False)
            return alt_fit, alt_paths, 0
        print(st.yellow(f"  Please enter a number between 1 and {len(menu)}."))


def _launch_server_with_recovery(
    kaillm_bin: Path,
    python_exe: Path,
    chosen: FitEvaluation,
    paths: dict[str, str | None],
    serve_args: list[str],
    serve_env: dict[str, str],
    *,
    script_dir: Path,
    target_models_dir: Path,
    host: str,
    port: int,
    device: str,
    enable_consensus: bool,
    consensus_n: str | int,
    trust_me_bro_level: int | None,
    autotune_on: bool,
    autotune_mode: str,
    hw: HardwareProfile,
    st: _Style,
    non_interactive: bool,
    max_retries: int = 2,
) -> int:
    """Start kaiLLM interactively and auto-recover if startup crashes with CUDA OOM or KV mismatch."""
    cur_fit = chosen
    cur_paths = dict(paths)
    cur_tmb = trust_me_bro_level
    cur_args = list(serve_args)
    cur_env = dict(serve_env)

    for attempt in range(max_retries + 1):
        full_env = {**os.environ, **cur_env}
        t0 = time.monotonic()
        ring: list[str] = []
        # On Windows, invoke python.exe -m kaillm.cli directly when kaillm_bin is a .cmd/.bat wrapper
        # to avoid cmd.exe quoting issues with spaces in user profile paths and preserve clean Ctrl+C.
        if IS_WINDOWS and kaillm_bin.suffix.lower() in (".cmd", ".bat") and python_exe.is_file():
            launch_cmd = [str(python_exe), "-m", "kaillm.cli", *cur_args]
        else:
            launch_cmd = [str(kaillm_bin), *cur_args]
        proc = subprocess.Popen(
            launch_cmd,
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                ring.append(line)
                if len(ring) > 120:
                    ring.pop(0)
            rc = proc.wait()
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

        elapsed = time.monotonic() - t0
        tail_text = "".join(ring)
        low_tail = tail_text.lower()
        is_recoverable = rc != 0 and elapsed < 420.0 and any(m in low_tail for m in _RECOVERABLE_STARTUP_MARKERS)
        if not is_recoverable or attempt >= max_retries:
            return rc

        err_line = _extract_error_summary(tail_text)
        print(st.yellow(f"\n  Server startup failed ({err_line}). Attempting automatic recovery..."), flush=True)

        # If the port is already bound by another process, cleanly move to the next free port!
        if "address already in use" in low_tail or "errno 98" in low_tail:
            new_port = _pick_next_free_port(host, port + 1)
            print(st.green(f"  Port {port} is already in use; switching to free port {new_port}.\n"), flush=True)
            port = new_port
            cur_args, cur_env = build_serve_spec(
                cur_fit,
                cur_paths,
                host=host,
                port=port,
                device=device,
                enable_consensus=enable_consensus,
                consensus_n=consensus_n,
                trust_me_bro_level=cur_tmb,
                hw=hw,
            )
            launcher_script = write_launch_script(
                script_dir,
                str(kaillm_bin),
                cur_args,
                cur_env,
                model_label=f"{cur_fit.entry.family_name} {cur_fit.entry.variant_label}",
            )
            continue

        # Pick next safer runtime setting: if vLLM's native profiler reported the exact
        # maximum model length that fits, align cleanly to it; else drop TMB -> step context -> drop drafter.
        next_fit: FitEvaluation | None = None
        next_paths = dict(cur_paths)
        next_tmb = cur_tmb
        note = ""
        m_est = _VLLM_EST_MAX_LEN_RE.search(tail_text)
        if m_est:
            est_max = int(m_est.group(1))
            # Pick highest clean ladder step <= 95% of vLLM's empirical max, or round down to 4096-tok multiple.
            safe_budget = int(est_max * 0.95)
            ladder_fit = [c for c in _PREFLIGHT_CONTEXT_LADDER if c <= safe_budget and c < cur_fit.target_context]
            safe_ctx = ladder_fit[0] if ladder_fit else max(4096, (safe_budget // 4096) * 4096)
            if safe_ctx < cur_fit.target_context:
                next_fit = _dc_replace(cur_fit, target_context=safe_ctx)
                note = f"adjusted context {_fmt_ctx(cur_fit.target_context)} -> {_fmt_ctx(safe_ctx)} (from vLLM profiler max {est_max:,})"
        if next_fit is None and cur_tmb is not None and int(cur_tmb) > 0:
            next_fit = cur_fit
            next_tmb = 0
            note = f"reverted --trust-me-bro L{cur_tmb} -> L0 (exact)"
        elif next_fit is None:
            smaller = [c for c in _PREFLIGHT_CONTEXT_LADDER if c < cur_fit.target_context]
            if smaller:
                next_fit = _dc_replace(cur_fit, target_context=smaller[0])
                note = f"lowered context {_fmt_ctx(cur_fit.target_context)} -> {_fmt_ctx(smaller[0])}"
            elif cur_paths.get("dspark_path") or cur_paths.get("dflash_path"):
                next_fit = _dc_replace(cur_fit, use_dspark=False, use_dflash=False)
                next_paths = {**cur_paths, "dspark_path": None, "dflash_path": None}
                note = "disabled speculative drafter to free VRAM"

        alts = find_alternative_checkpoints(cur_fit, hw)
        if non_interactive:
            if next_fit is None:
                return rc
            print(st.green(f"  Auto-retrying with safer settings: {note}\n"), flush=True)
            cur_fit, cur_paths, cur_tmb = next_fit, next_paths, next_tmb
        else:
            opts: list[tuple[str, Any]] = []
            if next_fit is not None:
                opts.append(("retry", (next_fit, next_paths, next_tmb)))
                print(f"  1. Retry with safer settings: {st.green(note)}")
            for alt in alts[:2]:
                opts.append(("switch", alt))
                print(
                    f"  {len(opts)}. Switch to smaller model: "
                    f"{st.cyan(alt.entry.family_name + ' — ' + alt.entry.variant_label)} "
                    f"({_fmt_gb(alt.entry.vram_weight_bytes)}, {_fmt_ctx(alt.target_context)})"
                )
            opts.append(("exit", None))
            print(f"  {len(opts)}. Exit")
            ans = _prompt_input(f"  Choose recovery option (1-{len(opts)}) [1]: ", "1") or "1"
            if not ans.isdigit() or not (1 <= int(ans) <= len(opts)):
                return rc
            kind, payload = opts[int(ans) - 1]
            if kind == "exit":
                return rc
            if kind == "retry":
                cur_fit, cur_paths, cur_tmb = payload
            else:
                cur_fit = payload
                cur_paths = download_checkpoint_bundle(cur_fit, target_models_dir, dry_run=False)
                cur_tmb = 0

        cur_args, cur_env = build_serve_spec(
            cur_fit,
            cur_paths,
            host=host,
            port=port,
            device=device,
            enable_consensus=enable_consensus,
            consensus_n=consensus_n,
            trust_me_bro_level=cur_tmb,
            hw=hw,
        )
        launcher_script = write_launch_script(
            script_dir,
            str(kaillm_bin),
            cur_args,
            cur_env,
            model_label=f"{cur_fit.entry.family_name} {cur_fit.entry.variant_label}",
        )
        save_deployment({
            "schema": DEPLOYMENT_SCHEMA,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint_id": cur_fit.entry.id,
            "family_id": cur_fit.entry.family_id,
            "family_name": cur_fit.entry.family_name,
            "variant_label": cur_fit.entry.variant_label,
            "tier": cur_fit.entry.tier,
            "target_context": cur_fit.target_context,
            "kv_mode": cur_fit.kv_mode,
            "autotune_enabled": autotune_on,
            "autotune_mode": autotune_mode,
            "trust_me_bro_level": cur_tmb,
            "consensus_enabled": bool(enable_consensus and cur_fit.auto_consensus_n >= 2),
            "consensus_n": consensus_n,
            "auto_consensus_n": cur_fit.auto_consensus_n,
            "model_path": cur_paths["model_path"],
            "ple_path": cur_paths["ple_path"],
            "dflash_path": cur_paths["dflash_path"],
            "dspark_path": cur_paths["dspark_path"],
            "kaillm_exe": str(kaillm_bin),
            "launcher_script": str(launcher_script),
            "host": host,
            "port": port,
            "serve_args": cur_args,
            "serve_env": cur_env,
            "hardware": hw.to_dict(),
        })
        print(st.dim(f"  Updated launcher: {launcher_script}\n"), flush=True)
    return 1


def _print_connect_guide(host: str, port: int, launcher_script: Path, st: _Style) -> None:
    base_url = f"http://{host}:{port}/v1"
    print(st.bold("Quick Connect (OpenAI-compatible API & Coding Agents)"))
    print(f"  Endpoint        : {st.cyan(base_url)}")
    print(f"  Model name      : {st.bold('kaillm')}")
    print(f"  Re-launch later : {st.green(str(launcher_script))}")
    print()
    print(st.dim("  Test with curl:"))
    print(f"    curl http://{host}:{port}/v1/chat/completions -H 'Content-Type: application/json' \\")
    print('      -d \'{"model":"kaillm","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}\'')
    print()
    print(st.dim("  Coding agents (OpenCode / Continue / Cursor / Codex):"))
    print(f"    OPENAI_BASE_URL={base_url}  OPENAI_API_KEY=local-kaillm  model=kaillm")
    print()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="kaillm deploy",
        description="One-click Windows/Linux hardware-aware installer, model selector, auto-tuner, and consensus launcher.",
    )
    ap.add_argument("--yes", "-y", action="store_true", help="Accept recommended defaults without interactive prompts")
    ap.add_argument("--setup", action="store_true", help="Re-run interactive setup even if a saved deployment exists")
    ap.add_argument("--check", "--dry-run", dest="dry_run", action="store_true",
                    help="Inspect hardware, print recommendations and launch plan without installing or downloading")
    ap.add_argument("--all-variants", action="store_true", help="Show all fitting checkpoints across all tiers during --check")
    ap.add_argument("--no-start", action="store_true", help="Install, download, and write launcher without starting the server")
    ap.add_argument("--skip-install", action="store_true", help="Skip runtime installation (use existing kaillm install)")
    ap.add_argument("--model", help="Catalog checkpoint ID (e.g. qwen4-chimachima-q3_k_s), family ID, HF repo, or local .gguf")
    ap.add_argument("--repo", default=None, help="Custom Hugging Face repo (e.g. owner/repo or URL) to choose a GGUF from")
    ap.add_argument("--gguf", default=None, help="GGUF filename or quant substring within --repo (e.g. Q4_K_M)")
    ap.add_argument("--revision", default="main", help="Hugging Face repo revision/branch for --repo (default: main)")
    ap.add_argument("--context", type=int, default=TARGET_CONTEXT_TOKENS,
                    help="Maximum target context length (default: 262144)")
    ap.add_argument("--autotune", action=argparse.BooleanOptionalAction, default=True,
                    help="Run checkpoint auto-tuning for this exact GPU+model (checked by default; can take a few hours)")
    ap.add_argument("--autotune-mode", choices=("quick", "full"), default="full",
                    help="Auto-tune depth: full (8k/64k B=1..8, 1–4 hours, default) or quick (20–60 min)")
    ap.add_argument("--autotune-levels", default=None,
                    help="Optional candidate level list for auto-tune (e.g. '0,1,2,3'; default: 0-10 in full, 0,1,2,3,5 in quick)")
    ap.add_argument("--autotune-budget", type=float, default=0.02,
                    help="Maximum allowed ΔKL@10 budget for auto-tune selection (default: 0.02)")
    ap.add_argument("--autotune-min-ear", type=float, default=0.95,
                    help="Minimum allowed EAR@10 for auto-tune selection (default: 0.95)")
    ap.add_argument("--consensus", action=argparse.BooleanOptionalAction, default=True,
                    help="Enable consensus decoding with auto-adjusted N based on GPU memory (checked by default)")
    ap.add_argument("--consensus-n", default="auto",
                    help="Consensus stream count ('auto' by default, or explicit integer >= 1)")
    ap.add_argument("--device", default="0", help="CUDA device ID(s) (default: 0)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    ap.add_argument("--models-dir", type=Path, default=None, help="Directory for downloaded model checkpoints")
    ap.add_argument("--vllm-wheel", default=None, help="Windows: path/URL to native Windows vLLM wheel")
    ap.add_argument("--vllm-index", default=None, help="Windows: extra pip index URL for Windows vLLM wheel")
    ap.add_argument("--vllm-no-deps", action="store_true", help="Windows: pass --no-deps for vLLM wheel")
    ap.add_argument("--json", dest="emit_json", action="store_true", help="With --check, output machine-readable JSON")
    ap.add_argument("--simulate-gpu", default=None, help=argparse.SUPPRESS)
    return ap


def _parse_simulated_gpu(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--simulate-gpu expects a JSON object")
    return data


def _launch_saved_profile(saved: dict[str, Any], st: _Style, *, no_start: bool) -> int:
    label = f"{saved.get('family_name', '')} — {saved.get('variant_label', saved.get('checkpoint_id', ''))}"
    launcher_script = Path(str(saved.get("launcher_script") or ""))
    kaillm_exe = str(saved.get("kaillm_exe") or find_installed_kaillm() or "kaillm")
    serve_args = list(saved.get("serve_args") or [])
    serve_env = dict(saved.get("serve_env") or {})
    host = str(saved.get("host") or "127.0.0.1")
    port = int(saved.get("port") or 8000)

    print(st.green(f"Using saved deployment: {label}"))
    print(f"  Context : {_fmt_ctx(int(saved.get('target_context', TARGET_CONTEXT_TOKENS)))} | "
          f"Consensus: {'on (' + str(saved.get('consensus_n', 'auto')) + ')' if saved.get('consensus_enabled') else 'off'} | "
          f"Auto-tune: {'L' + str(saved['trust_me_bro_level']) if saved.get('trust_me_bro_level') is not None else 'default'}")
    print(st.dim("  (Pass --setup to choose a different model or change options.)\n"))
    _print_connect_guide(host, port, launcher_script, st)
    if no_start:
        return 0
    full_env = {**os.environ, **serve_env}
    exe_path = Path(kaillm_exe)
    if IS_WINDOWS and exe_path.suffix.lower() in (".cmd", ".bat"):
        py_exe = find_installed_python(exe_path)
        if py_exe.is_file():
            return exec_or_run([str(py_exe), "-m", "kaillm.cli", *serve_args], full_env)
    return exec_or_run([kaillm_exe, *serve_args], full_env)


def _resolve_requested_model(
    hw: HardwareProfile,
    *,
    max_context_cap: int,
    requested_model: str | None,
    recs: list[FitEvaluation],
) -> FitEvaluation | None:
    if not recs:
        return None
    if not requested_model:
        return recs[0]
    entry = find_checkpoint_by_id(requested_model)
    if entry is not None:
        ev = evaluate_checkpoint_fit(entry, hw, max_context_cap=max_context_cap)
        if not ev.fits:
            raise ValueError(f"Selected checkpoint {entry.id} does not fit your GPU: {ev.reason}")
        return ev
    for ev in recs:
        if ev.entry.family_id.lower() == requested_model.strip().lower():
            return ev
    needle = requested_model.strip().lower()
    for ev in recommend_models(hw, max_context_cap=max_context_cap, include_all_variants=True):
        if needle in ev.entry.id.lower() or needle in ev.entry.variant_label.lower():
            return ev
    raise ValueError(
        f"Unknown catalog model {requested_model!r}. Run with `--check --all-variants` to list valid IDs."
    )


def main(argv: list[str] | None = None) -> int:
    if IS_WINDOWS:
        # Prevent cp1252 UnicodeEncodeError on box-drawing / star glyphs when launched without PYTHONUTF8=1.
        for _stream in (sys.stdout, sys.stderr):
            try:
                if hasattr(_stream, "reconfigure"):
                    _stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    ap = build_parser()
    args = ap.parse_args(argv)
    st = _Style(_use_color() and not args.emit_json)
    non_interactive = bool(args.yes or args.dry_run or not sys.stdin.isatty())

    # Strata-style fast-path on repeat runs when a valid saved deployment exists.
    saved = load_saved_deployment()
    if (
        saved is not None
        and not args.setup
        and not args.dry_run
        and not args.model
        and not args.repo
        and Path(str(saved.get("model_path") or "")).exists()
    ):
        _render_banner(st)
        if non_interactive:
            return _launch_saved_profile(saved, st, no_start=args.no_start)
        label = f"{saved.get('family_name', '')} ({saved.get('variant_label', '')})"
        ans = _prompt_input(f"Saved setup found: {label}. Press Enter to start, or 's' to reconfigure [Enter]: ", "")
        if ans.lower() not in ("s", "setup", "reconfigure"):
            return _launch_saved_profile(saved, st, no_start=args.no_start)

    if not args.emit_json:
        _render_banner(st)

    target_models_dir = (args.models_dir or models_root()).expanduser().resolve()
    gpu_override = _parse_simulated_gpu(args.simulate_gpu)
    try:
        hw = detect_hardware(device=args.device, models_dir=target_models_dir, gpu_override=gpu_override)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        print(st.red(f"Error detecting hardware: {exc}"), file=sys.stderr)
        return 2

    if args.dry_run and args.emit_json:
        recs = recommend_models(hw, max_context_cap=args.context, include_all_variants=args.all_variants)
        promoted = recommend_models(hw, max_context_cap=args.context, include_all_variants=False)
        if args.repo:
            repo_id = normalize_hf_repo_id(args.repo)
            if not repo_id:
                raise ValueError(f"Invalid Hugging Face repo: {args.repo!r}")
            repo_cands = discover_hf_gguf_candidates(
                repo_id, hw, max_context_cap=args.context, revision=args.revision
            )
            chosen = _select_gguf_from_candidates(repo_cands, args.gguf)
            recs = repo_cands
        else:
            chosen = _resolve_requested_model(
                hw, max_context_cap=args.context, requested_model=args.model, recs=promoted
            )
        plan: dict[str, Any] = {
            "schema": DEPLOYMENT_SCHEMA,
            "hardware": hw.to_dict(),
            "recommendations": [r.to_dict() for r in recs],
            "defaults": {
                "autotune": bool(args.autotune),
                "autotune_mode": args.autotune_mode,
                "autotune_warning": "Auto-tuning can take a few hours (cached for future runs).",
                "consensus": bool(args.consensus),
                "consensus_n": args.consensus_n,
            },
        }
        if chosen is not None:
            paths = download_checkpoint_bundle(chosen, target_models_dir, dry_run=True)
            s_args, s_env = build_serve_spec(
                chosen,
                paths,
                host=args.host,
                port=args.port,
                device=args.device,
                enable_consensus=bool(args.consensus),
                consensus_n=args.consensus_n,
                hw=hw,
            )
            plan["selected"] = chosen.to_dict()
            plan["planned_paths"] = paths
            plan["planned_serve_args"] = s_args
            plan["planned_serve_env"] = s_env
        print(json.dumps(plan, indent=2))
        return 0

    _render_hardware(hw, st)

    if args.dry_run and args.all_variants:
        all_recs = recommend_models(hw, max_context_cap=args.context, include_all_variants=True)
        _render_model_table(all_recs, hw, st, expanded=True)
        return 0

    chosen = _prompt_model_choice(
        hw,
        st,
        max_context_cap=args.context,
        non_interactive=non_interactive,
        requested_model=args.model,
        requested_repo=args.repo,
        requested_gguf=args.gguf,
        revision=args.revision,
    )

    if chosen.warnings:
        for w in chosen.warnings:
            print(st.yellow(f"  Note: {w}"))
        print()
    if hw.backend == "cuda" and chosen.entry.architecture in ("qwen35", "qwen35moe") and chosen.entry.tier != "chimachima" and hw.compute_capability != "12.0":
        print(
            st.yellow(
                f"  Note: Non-kaiPTQ Qwen3.5/Qwen3.8 GGUF on sm_{hw.compute_capability.replace('.', '')} uses "
                "experimental enablement (KAILLM_ALLOW_QWEN35_SM86=1); Chimachima kaiPTQ is the qualified sm_86 build.\n"
            )
        )

    autotune_on, autotune_mode, consensus_on = _prompt_options(
        chosen,
        hw,
        st,
        autotune_enabled=bool(args.autotune),
        autotune_mode=args.autotune_mode,
        consensus_enabled=bool(args.consensus),
        non_interactive=non_interactive,
    )

    # Step 4: Install / verify runtime
    print(st.bold("[4/6] Runtime & Checkpoint Preparation"))
    if args.skip_install:
        kaillm_bin = find_installed_kaillm() or Path("kaillm")
        print(f"  Using existing kaiLLM installation: {kaillm_bin}")
    else:
        kaillm_bin = _install_runtime(
            project_root=PROJECT_ROOT,
            vllm_wheel=args.vllm_wheel,
            vllm_index=args.vllm_index,
            vllm_no_deps=bool(args.vllm_no_deps),
            backend=hw.backend,
            dry_run=args.dry_run,
        ) or Path("kaillm")

    paths = download_checkpoint_bundle(
        chosen,
        target_models_dir,
        dry_run=args.dry_run,
        skip_ple=(hw.backend in ("vulkan", "cpu")),
    )
    print()

    # Refine custom/local checkpoint metadata from the real downloaded GGUF/Humming header
    # before pre-flight validation and auto-tuning (never relies solely on filename heuristics).
    if not args.dry_run:
        chosen = _refine_fit_from_local_checkpoint(chosen, paths, hw, max_context_cap=args.context)

    # Pre-flight validation against the real downloaded GGUF & live GPU VRAM before auto-tuning or launching.
    py_exe = find_installed_python(kaillm_bin)
    if not args.dry_run:
        chosen, paths, _ = _preflight_validate_and_recover(
            py_exe,
            chosen,
            paths,
            target_models_dir=target_models_dir,
            host=args.host,
            port=args.port,
            device=args.device,
            enable_consensus=consensus_on,
            consensus_n=args.consensus_n,
            trust_me_bro_level=None,
            hw=hw,
            st=st,
            non_interactive=non_interactive,
            max_context_cap=args.context,
        )

    # Step 5: Optional Auto-Tune
    tmb_level: int | None = None
    profiled_kv_tokens: int | None = None
    if autotune_on:
        tmb_level, profiled_kv_tokens = _run_autotune_step(
            py_exe,
            paths,
            chosen,
            device=args.device,
            host=args.host,
            port=args.port,
            mode=autotune_mode,
            levels=args.autotune_levels,
            budget_kld=float(args.autotune_budget),
            min_ear=float(args.autotune_min_ear),
            st=st,
            dry_run=args.dry_run,
        )
        if not args.dry_run and profiled_kv_tokens:
            chosen, kv_note = _reconcile_fit_with_profiled_kv(chosen, profiled_kv_tokens)
            if kv_note:
                print(st.yellow(f"  Note: {kv_note}\n"))
    else:
        print(st.dim("[5/6] Auto-tune skipped (unchecked).\n"))

    # Re-validate after auto-tune if a non-zero --trust-me-bro level was selected (extra workspace VRAM).
    if not args.dry_run and tmb_level is not None and int(tmb_level) > 0:
        chosen, paths, tmb_level = _preflight_validate_and_recover(
            py_exe,
            chosen,
            paths,
            target_models_dir=target_models_dir,
            host=args.host,
            port=args.port,
            device=args.device,
            enable_consensus=consensus_on,
            consensus_n=args.consensus_n,
            trust_me_bro_level=tmb_level,
            hw=hw,
            st=st,
            non_interactive=non_interactive,
            max_context_cap=args.context,
        )

    # Step 6: Build serve command, write one-click launcher & saved profile
    serve_args, serve_env = build_serve_spec(
        chosen,
        paths,
        host=args.host,
        port=args.port,
        device=args.device,
        enable_consensus=consensus_on,
        consensus_n=args.consensus_n,
        trust_me_bro_level=tmb_level,
        hw=hw,
    )

    print(st.bold("[6/6] Launch Configuration"))
    print(f"  Model     : {chosen.entry.family_name} — {chosen.entry.variant_label} ({TIER_LABELS.get(chosen.entry.tier, chosen.entry.tier)})")
    print(f"  Context   : {_fmt_ctx(chosen.target_context)} ({chosen.target_context:,} tokens) | KV: {chosen.kv_mode}")
    print(f"  Consensus : {'enabled (' + str(args.consensus_n) + f' -> N={chosen.auto_consensus_n})' if (consensus_on and chosen.auto_consensus_n >= 2) else 'off'}")
    print(f"  Auto-tune : {'enabled (' + autotune_mode + (f', L{tmb_level}' if tmb_level is not None else '') + ')' if autotune_on else 'off'}")
    print(f"  Command   : {kaillm_bin} {' '.join(serve_args)}\n")

    if args.dry_run:
        print(st.green("Dry-run complete (no files written, no model downloaded)."))
        return 0

    script_dir = PROJECT_ROOT if (PROJECT_ROOT / "pyproject.toml").is_file() else config_root()
    launcher_script = write_launch_script(
        script_dir,
        str(kaillm_bin),
        serve_args,
        serve_env,
        model_label=f"{chosen.entry.family_name} {chosen.entry.variant_label}",
    )

    profile_record = {
        "schema": DEPLOYMENT_SCHEMA,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_id": chosen.entry.id,
        "family_id": chosen.entry.family_id,
        "family_name": chosen.entry.family_name,
        "variant_label": chosen.entry.variant_label,
        "tier": chosen.entry.tier,
        "target_context": chosen.target_context,
        "kv_mode": chosen.kv_mode,
        "autotune_enabled": autotune_on,
        "autotune_mode": autotune_mode,
        "trust_me_bro_level": tmb_level,
        "consensus_enabled": bool(consensus_on and chosen.auto_consensus_n >= 2),
        "consensus_n": args.consensus_n,
        "auto_consensus_n": chosen.auto_consensus_n,
        "model_path": paths["model_path"],
        "ple_path": paths["ple_path"],
        "dflash_path": paths["dflash_path"],
        "dspark_path": paths["dspark_path"],
        "kaillm_exe": str(kaillm_bin),
        "launcher_script": str(launcher_script),
        "host": args.host,
        "port": args.port,
        "serve_args": serve_args,
        "serve_env": serve_env,
        "hardware": hw.to_dict(),
    }
    saved_path = save_deployment(profile_record)
    print(st.dim(f"  Saved profile  : {saved_path}"))
    print(st.dim(f"  Launcher script: {launcher_script}\n"))

    _print_connect_guide(args.host, args.port, launcher_script, st)

    if args.no_start:
        print(st.green(f"Deployment ready! Start anytime with: {launcher_script}"))
        return 0

    print(st.green("Starting kaiLLM server (Ctrl+C to stop)..."))
    if hw.backend in ("vulkan", "cpu"):
        print(st.dim(f"  Loading model on {hw.gpu_name} via llama.cpp ({hw.backend.upper()}) (~5–20s)...\n"), flush=True)
    else:
        print(st.dim("  First start compiles GPU CUDA kernels for your exact architecture (~3–10 min once; cached for fast future launches).\n"), flush=True)
    return _launch_server_with_recovery(
        kaillm_bin,
        py_exe,
        chosen,
        paths,
        serve_args,
        serve_env,
        script_dir=script_dir,
        target_models_dir=target_models_dir,
        host=args.host,
        port=args.port,
        device=args.device,
        enable_consensus=consensus_on,
        consensus_n=args.consensus_n,
        trust_me_bro_level=tmb_level,
        autotune_on=autotune_on,
        autotune_mode=autotune_mode,
        hw=hw,
        st=st,
        non_interactive=non_interactive,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        raise SystemExit(1)
