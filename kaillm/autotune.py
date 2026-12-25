# SPDX-License-Identifier: Apache-2.0
"""Automated 10-level `--trust-me-bro` discovery, Pareto profiling, and cache for kaiLLM.

Works repeatably for ANY `(model, GPU)` pair:
  1. Auto-detects GPU architecture (`sm_120`, `sm_86`, etc.), VRAM, peak bandwidth,
     and checkpoint format (`itq`, `gguf`, `humming`), weight footprint, MTP & Engram.
  2. Estimates VRAM feasibility across candidate `--trust-me-bro` levels (`0..10`)
     for target context length (default 73,728 = 8k in + 64k out) and batch sizes
     (`1, 2, 4, 8`).
  3. Evaluates candidate levels live (measuring B=1/2/4/8 throughput, PP8k, peak
     VRAM, `num_preemptions_total`, Stage-1 paired ΔKL@10 / EAR@10 + long-context
     fidelity, and Stage-2 agentic accuracy + Token Efficiency).
  4. Computes the non-dominated Pareto frontier on `(effective_tok_s, ΔKL)`, caches
     a machine-readable profile at `~/.cache/kaillm/autotune/<gpu>__<model>.json`,
     prints Markdown + CSV Pareto tables, and supports `--autotune --apply` with
     `--autotune-budget <max_kld>` / `--autotune-min-ear <min_ear>`.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

from . import cli
from ._platform import IS_WINDOWS, available_host_ram_gib
from .models import resolve_model, resolve_ple
from .trust_me_bro import (
    DFLASH2_DEFAULT_MODEL,
    KV_MODE_MEMORY_FACTOR,
    MAX_TRUST_ME_BRO_LEVEL,
    MIN_TRUST_ME_BRO_LEVEL,
    TrustMeBroLevelSpec,
    estimate_dflash_vram_bytes,
    normalize_kv_mode,
    resolve_trust_me_bro,
    speculator_display_name,
    supports_fp8_capability,
)

SCHEMA_VERSION = "kaillm-autotune-v1"
_MIB = 2**20
_GIB = 2**30

# Reference peak memory bandwidth (GB/s) for roofline/Amdahl diagnostics.
_GPU_BANDWIDTH_GBPS: tuple[tuple[str, float], ...] = (
    ("B200", 8000.0),
    ("H200", 4800.0),
    ("GH200", 4000.0),
    ("H100", 3350.0),
    ("A100", 2039.0),
    ("RTX PRO 6000", 1792.0),
    ("RTX 5090", 1792.0),
    ("RTX 4090", 1008.0),
    ("RTX 5080", 960.0),
    ("RTX 3090", 936.0),
    ("RTX 5070 Ti", 896.0),
    ("L40S", 864.0),
    ("RTX 3080 Ti", 912.0),
    ("RTX 3080", 760.0),
    ("RTX 5070", 672.0),
    ("RTX 4080", 717.0),
    ("RTX 3060", 360.0),
    ("GB10", 273.0),
)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return slug or "unknown"


def estimate_gpu_bandwidth_gbps(gpu_name: str | None) -> float | None:
    if not gpu_name:
        return None
    upper = gpu_name.upper()
    for token, gbps in _GPU_BANDWIDTH_GBPS:
        if token.upper() in upper:
            return gbps
    return None


def detect_available_host_ram_gib(
    *,
    cgroup_v2_max: Path = Path("/sys/fs/cgroup/memory.max"),
    cgroup_v2_cur: Path = Path("/sys/fs/cgroup/memory.current"),
    cgroup_v1_max: Path = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    cgroup_v1_cur: Path = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    proc_meminfo: Path = Path("/proc/meminfo"),
) -> float | None:
    """Detect available host RAM in GiB (Linux cgroup v2/v1 + /proc/meminfo, Windows GlobalMemoryStatusEx)."""
    return available_host_ram_gib(
        cgroup_v2_max=cgroup_v2_max,
        cgroup_v2_cur=cgroup_v2_cur,
        cgroup_v1_max=cgroup_v1_max,
        cgroup_v1_cur=cgroup_v1_cur,
        proc_meminfo=proc_meminfo,
    )


def recommended_engram_pin(
    available_ram_gib: float | None,
    *,
    threshold_gib: float = 110.0,
) -> str:
    """Return '1' (UVA-pinned FULL_DECODE_ONLY CUDA graphs) when host RAM >= threshold_gib, else '0'."""
    if available_ram_gib is None:
        return "1"
    return "1" if available_ram_gib >= threshold_gib else "0"


def parse_levels(spec: str | None) -> list[int]:
    """Parse level specification like '0-10', '0,1,2,5,8-10', or None -> [0..10]."""
    if not spec or str(spec).strip().lower() in ("all", "*"):
        return list(range(MIN_TRUST_ME_BRO_LEVEL, MAX_TRUST_ME_BRO_LEVEL + 1))
    levels: list[int] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                raise ValueError(f"Invalid level range {tok!r}: start > end")
            levels.extend(range(lo, hi + 1))
        else:
            levels.append(int(tok))
    out = sorted(set(levels))
    if not out:
        raise ValueError("At least one candidate level is required")
    for lvl in out:
        if not (MIN_TRUST_ME_BRO_LEVEL <= lvl <= MAX_TRUST_ME_BRO_LEVEL):
            raise ValueError(
                f"Candidate level {lvl} out of range {MIN_TRUST_ME_BRO_LEVEL}..{MAX_TRUST_ME_BRO_LEVEL}"
            )
    return out


def parse_batches(spec: str | None) -> list[int]:
    if not spec:
        return [1, 2, 4, 8]
    out = sorted({int(x.strip()) for x in str(spec).split(",") if x.strip()})
    if not out or any(b < 1 for b in out):
        raise ValueError(f"Invalid --batches value: {spec!r}")
    return out


@dataclass(frozen=True)
class GPUProfile:
    name: str
    compute_capability: str
    total_memory_mib: int | None
    free_memory_mib: int | None
    estimated_bandwidth_gbps: float | None
    supports_fp8: bool
    supports_int8_tc: bool
    slug: str
    gpu_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelProfile:
    path: str
    name: str
    slug: str
    architecture: str
    checkpoint_format: str  # "itq" | "gguf" | "humming"
    vram_weight_bytes: int
    has_mtp: bool
    mtp_layers: int
    has_engram: bool
    ple_path: str | None
    language_model_only: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def as_family(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "format": "humming" if self.checkpoint_format == "humming" else "gguf",
            "humming": self.checkpoint_format == "humming",
            "itq": self.checkpoint_format == "itq",
            "mtp_layers": self.mtp_layers,
            "speculation": "mtp" if self.has_mtp else "none",
            "has_engram": self.has_engram,
            "language_model_only": self.language_model_only,
        }


def detect_gpu_profile(
    device: str = "0",
    *,
    capability: str | None = None,
    gpu_override: dict[str, Any] | None = None,
) -> GPUProfile:
    """Detect live GPU inventory via nvidia-smi or synthesize a dry-run target."""
    if gpu_override is not None:
        info = dict(gpu_override)
    elif capability is not None:
        default_mem = {
            "12.0": (32768, "Simulated Blackwell sm_120 (32GB)"),
            "8.6": (24576, "Simulated Ampere sm_86 (24GB)"),
            "8.9": (24576, "Simulated Ada sm_89 (24GB)"),
            "9.0": (81920, "Simulated Hopper sm_90 (80GB)"),
            "10.0": (98304, "Simulated Blackwell sm_100 (96GB)"),
            "12.1": (None, "Simulated GB10 sm_121"),
            "8.0": (40960, "Simulated Ampere sm_80 (40GB)"),
            "7.5": (16384, "Simulated Turing sm_75 (16GB)"),
        }
        mem_mib, name = default_mem.get(capability, (24576, f"Simulated GPU sm_{capability.replace('.', '')}"))
        info = {
            "compute_capability": capability,
            "total_memory_MiB": mem_mib,
            "free_memory_MiB": mem_mib,
            "name": name,
        }
    else:
        info = cli.query_gpu(device)

    cap = str(info["compute_capability"])
    name = str(info.get("name") or f"GPU_{cap}")
    cap_slug = "sm" + cap.replace(".", "")
    total_mib = info.get("total_memory_MiB")
    free_mib = info.get("free_memory_MiB")
    bw = estimate_gpu_bandwidth_gbps(name)
    if bw is None and cap == "12.0":
        bw = 1792.0
    elif bw is None and cap == "8.6":
        bw = 936.0
    gpu_count = max(
        1,
        int(info.get("gpu_count") or len([d.strip() for d in str(device).split(",") if d.strip()]) or 1),
    )
    slug_base = f"{gpu_count}x_{name}_{cap_slug}" if gpu_count > 1 else f"{name}_{cap_slug}"
    return GPUProfile(
        name=name,
        compute_capability=cap,
        total_memory_mib=int(total_mib) if total_mib is not None else None,
        free_memory_mib=int(free_mib) if free_mib is not None else None,
        estimated_bandwidth_gbps=bw,
        supports_fp8=supports_fp8_capability(cap),
        supports_int8_tc=True,
        slug=_slugify(slug_base),
        gpu_count=gpu_count,
    )


def _inspect_gguf_has_itq_and_mtp(path: Path) -> tuple[bool, int]:
    """Read GGUF tensor names quickly (without reading tensor payloads) to detect ITQ & MTP."""
    try:
        from vllm_gguf_plugin import serving_defaults as sd
    except ImportError:
        runtime_src = Path(__file__).resolve().parents[1] / "runtime-source"
        if runtime_src.is_dir() and str(runtime_src) not in sys.path:
            sys.path.insert(0, str(runtime_src))
        try:
            from vllm_gguf_plugin import serving_defaults as sd
        except ImportError:
            sd = None
    if sd is not None:
        try:
            fam = sd.inspect(str(path))
            return bool(fam.get("itq")), int(fam.get("mtp_layers", 0) or 0)
        except (OSError, ValueError):
            pass
    md = cli._read_gguf_kv_header(path)
    arch = str(md.get("general.architecture") or "")
    nextn = int(md.get(f"{arch}.nextn_predict_layers", 0) or 0)
    is_itq = "chimachima" in path.name.lower() or "kaiptq" in path.name.lower() or "itq" in path.name.lower()
    return is_itq, nextn


def detect_model_profile(model_path: str | Path, *, ple: str | None = None) -> ModelProfile:
    """Inspect a GGUF file or Humming directory without loading any weights."""
    p = Path(str(model_path)).expanduser()
    name = p.name or str(model_path)

    if p.is_dir() and (p / "config.json").is_file():
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        tc = cfg.get("text_config") or cfg
        model_type = str(cfg.get("model_type") or tc.get("model_type") or "").lower()
        archs = [str(a) for a in (cfg.get("architectures") or [])]
        if "qwen4_exp" in model_type or any("Qwen4Exp" in a for a in archs):
            arch = "qwen4exp"
        elif "qwen3_5" in model_type or "qwen35" in model_type:
            arch = "qwen35"
        else:
            arch = model_type or "humming"

        nextn = int(tc.get("num_nextn_predict_layers", 0) or cfg.get("num_nextn_predict_layers", 0) or 0)
        has_mtp_weights = False
        has_engram = bool(ple)
        index_path = p / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
                has_mtp_weights = any(".mtp." in k or k.startswith("mtp.") for k in wmap)
                if not has_engram:
                    has_engram = any("ple_embedding" in k or "ngram_embedding" in k for k in wmap)
            except (OSError, ValueError):
                pass
        eff_mtp = nextn if has_mtp_weights else 0
        weight_bytes = cli._safetensors_vram_weight_bytes(p)
        return ModelProfile(
            path=str(p.resolve()),
            name=name,
            slug=_slugify(name),
            architecture=arch,
            checkpoint_format="humming",
            vram_weight_bytes=weight_bytes,
            has_mtp=eff_mtp > 0,
            mtp_layers=eff_mtp,
            has_engram=has_engram,
            ple_path=str(Path(ple).expanduser()) if ple else None,
            language_model_only=arch == "qwen4exp" and any("ConditionalGeneration" in a for a in archs),
        )

    if p.is_file():
        md = cli._read_gguf_kv_header(p)
        arch = str(md.get("general.architecture") or "qwen4exp")
        hidden_size = cli._first_int(md, "qwen4exp.embedding_length", 0) or None
        weight_bytes = cli._gguf_vram_weight_bytes(p, arch, hidden_size=hidden_size, language_model_only=True)
        is_itq, mtp_layers = _inspect_gguf_has_itq_and_mtp(p)
        has_engram = bool(ple) or any(
            cli._is_host_engram_only_shard(s) for s in cli._gguf_shards(p) if s.is_file()
        )
        return ModelProfile(
            path=str(p.resolve()),
            name=name,
            slug=_slugify(p.stem),
            architecture=arch,
            checkpoint_format="itq" if is_itq else "gguf",
            vram_weight_bytes=weight_bytes,
            has_mtp=mtp_layers > 0,
            mtp_layers=mtp_layers,
            has_engram=has_engram,
            ple_path=str(Path(ple).expanduser()) if ple else None,
            language_model_only=arch == "qwen4exp",
        )

    # Dry-run fallback for non-existent / remote HF references
    lower = str(model_path).lower()
    if "dokidoki" in lower or "humming" in lower:
        fmt = "humming"
        est_w = int(20.0 * _GIB)
        has_mtp = False
    elif "chimachima" in lower or "kaiptq" in lower or "itq" in lower:
        fmt = "itq"
        est_w = int(12.9 * _GIB)
        has_mtp = True
    else:
        fmt = "gguf"
        est_w = int(14.5 * _GIB)
        has_mtp = True
    return ModelProfile(
        path=str(model_path),
        name=name,
        slug=_slugify(name),
        architecture="qwen4exp",
        checkpoint_format=fmt,
        vram_weight_bytes=est_w,
        has_mtp=has_mtp,
        mtp_layers=1 if has_mtp else 0,
        has_engram=bool(ple),
        ple_path=str(ple) if ple else None,
        language_model_only=True,
    )


def estimate_level_feasibility(
    spec: TrustMeBroLevelSpec,
    gpu: GPUProfile,
    model: ModelProfile,
    *,
    max_model_len: int = 73728,
    max_num_seqs: int = 8,
) -> dict[str, Any]:
    """Estimate VRAM feasibility & maximum preemption-free batch size for a level."""
    if gpu.total_memory_mib is None:
        return {
            "feasible": True,
            "est_weights_gib": round(model.vram_weight_bytes / _GIB, 2),
            "est_kv_1seq_gib": None,
            "est_gdn_gib": None,
            "est_available_kv_gib": None,
            "max_feasible_batch": max_num_seqs,
            "reason": None,
        }

    stages = max(1, int(getattr(gpu, "gpu_count", 1) or 1))
    per_gpu_bytes = (gpu.free_memory_mib or gpu.total_memory_mib) * _MIB
    total_bytes = per_gpu_bytes * stages
    weight_pad = (
        1.03
        if (per_gpu_bytes <= 12.5 * _GIB and model.architecture == "qwen4exp" and model.checkpoint_format in ("itq", "gguf"))
        else 1.08
    )
    weights_bytes = int(model.vram_weight_bytes * weight_pad)
    # Runtime scratch + CUDA graphs + PyTorch allocator overhead (scaled per GPU stage)
    if per_gpu_bytes <= 12.5 * _GIB:
        per_gpu_overhead = int(1.30 * _GIB)
    elif per_gpu_bytes <= 16 * _GIB:
        per_gpu_overhead = int(1.8 * _GIB)
    else:
        per_gpu_overhead = max(int(2.4 * _GIB), int(per_gpu_bytes * 0.075))
    overhead_bytes = per_gpu_overhead * stages

    # GDN recurrent state per slot: 30 layers * 32 heads * 128 * 128 * (2 or 4 bytes).
    # vLLM allocates 1 committed slot (+1 speculative staging slot when speculation is active),
    # independent of speculative draft length K (verified at K=31, B=8 in 20.3 GiB on RTX 3090).
    spec_method = str(getattr(spec, "spec_method", "mtp") or "mtp").lower()
    gdn_elem_bytes = 2 if spec.mamba_cache_dtype == "bfloat16" else 4
    if spec_method == "mtp":
        eff_spec_k = spec.spec_tokens if model.has_mtp else 0
    elif spec_method in ("dflash", "ngram_gpu", "ngram"):
        eff_spec_k = spec.spec_tokens
    else:
        eff_spec_k = 0
    gdn_single_slot = str((spec.environment or {}).get("KAILLM_GDN_SINGLE_SLOT", "0")).strip().lower() in (
        "1", "true", "yes", "on",
    )
    gdn_slots_per_seq = 1 if (gdn_single_slot or eff_spec_k == 0) else 2
    gdn_per_seq = 30 * 32 * 128 * 128 * gdn_elem_bytes * gdn_slots_per_seq if model.architecture == "qwen4exp" else 0

    # Drafter VRAM:
    #   - DFlash2: ~0.38 GiB W4A16 / ~0.79 GiB BF16 + 5x sw=2048 BF16 KV (drops MTP's 11th QSA layer!)
    #   - ngram_gpu / none: 0 MiB drafter VRAM (drops MTP's 11th QSA layer!)
    #   - MTP: embedded in GGUF weights (adds 11th QSA layer)
    drafter_bytes = (
        estimate_dflash_vram_bytes(getattr(spec, "spec_model", None), max_num_seqs=max_num_seqs)
        if (spec_method == "dflash" and eff_spec_k > 0)
        else 0
    )

    # QSA KV bytes per token across all full-attention layers (10 backbone + 1 only when MTP is active)
    uses_mtp_qsa = (spec_method == "mtp" and model.has_mtp and eff_spec_k > 0)
    n_qsa = 10 + (1 if uses_mtp_qsa else 0)
    per_tok_bf16 = n_qsa * (2048 + 320) if model.architecture == "qwen4exp" else 16 * 2048
    kv_1seq_bytes = int(max_model_len * per_tok_bf16 * spec.kv_bytes_factor)
    sink_recent_bytes = (
        max_num_seqs * (spec.kv_sink_tokens + spec.kv_recent_tokens) * n_qsa * 2048
        if spec.kv_mode != "bf16"
        else 0
    )

    avail_for_kv_and_gdn = total_bytes - weights_bytes - overhead_bytes - drafter_bytes - sink_recent_bytes
    gdn_total = gdn_per_seq * max_num_seqs
    avail_kv = avail_for_kv_and_gdn - gdn_total

    # Compute largest batch B in [1..max_num_seqs] whose full max_model_len KV + GDN fits without preemption
    max_b = 0
    for b in range(1, max_num_seqs + 1):
        need = b * (kv_1seq_bytes + gdn_per_seq)
        if need <= avail_for_kv_and_gdn:
            max_b = b

    feasible = avail_for_kv_and_gdn >= (kv_1seq_bytes + gdn_per_seq)
    reason = None
    if not feasible:
        reason = (
            f"Estimated {model.name} ({weights_bytes / _GIB:.1f} GiB) + 1x{max_model_len} KV "
            f"({kv_1seq_bytes / _GIB:.2f} GiB, {spec.kv_mode}) exceeds "
            f"{total_bytes / _GIB:.1f} GiB VRAM"
        )

    return {
        "feasible": feasible,
        "est_weights_gib": round(weights_bytes / _GIB, 2),
        "est_kv_1seq_gib": round(kv_1seq_bytes / _GIB, 2),
        "est_gdn_gib": round(gdn_total / _GIB, 2),
        "est_available_kv_gib": round(max(avail_kv, 0) / _GIB, 2),
        "max_feasible_batch": max_b,
        "reason": reason,
    }


def default_cache_dir(override: str | Path | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "kaillm" / "autotune"


def profile_cache_path(
    gpu: GPUProfile,
    model: ModelProfile,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    return default_cache_dir(cache_dir) / f"{gpu.slug}__{model.slug}.json"


def save_profile(profile: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profile, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_profile(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION:
            return data
    except (OSError, ValueError):
        return None
    return None


def _entry_kld(entry: dict[str, Any]) -> float:
    """Return effective ΔKL relative to L0 (using delta_kld_short if annotated, else kld_short)."""
    ks = entry.get("delta_kld_short")
    if ks is None:
        ks = entry.get("kld_short")
    vals = [float(v) for v in (ks, entry.get("kld_long")) if v is not None]
    return max(vals) if vals else 0.0


def _entry_ear(entry: dict[str, Any]) -> float | None:
    vals = [float(v) for v in (entry.get("ear_short"), entry.get("ear_long")) if v is not None]
    return min(vals) if vals else None


def _entry_ear_retention(entry: dict[str, Any]) -> float | None:
    ret = entry.get("ear_retention")
    if ret is not None:
        return float(ret)
    return _entry_ear(entry)


def _entry_batch_preemptions(entry: dict[str, Any], batch: int) -> int:
    bp = entry.get("batch_preemptions")
    if isinstance(bp, dict) and str(batch) in bp:
        return int(bp[str(batch)] or 0)
    return int(entry.get("preemptions") or 0)


def _entry_batch_tok_s(entry: dict[str, Any], batch: int, *, effective: bool = True) -> float | None:
    key = str(batch)
    if effective:
        eff_map = entry.get("batch_effective_tok_s") or {}
        if key in eff_map and eff_map[key] is not None:
            return float(eff_map[key])
    raw_map = entry.get("batch_tok_s") or {}
    val = raw_map.get(key)
    if val is None:
        return None
    eff = min(1.0, float(entry.get("token_efficiency") or 1.0)) if effective else 1.0
    return float(val) * eff


def annotate_pareto_and_derived(
    entries: list[dict[str, Any]],
    *,
    target_batch: int = 1,
) -> list[dict[str, Any]]:
    """Compute token-efficiency penalized throughput, Prefill/Decode speedups vs Base (and No-MTP Ref), and 2D Pareto frontier."""
    by_level = {int(e["level"]): e for e in entries}
    base = by_level.get(0)
    ref = by_level.get(-1)
    ref_b1 = _entry_batch_tok_s(ref, 1, effective=False) if ref else None
    base_pp8k = float(base["pp8k_tok_s"]) if (base and base.get("pp8k_tok_s")) else None
    base_b1 = _entry_batch_tok_s(base, 1, effective=False) if base else None
    base_b2 = _entry_batch_tok_s(base, 2, effective=False) if base else None
    base_b4 = _entry_batch_tok_s(base, 4, effective=False) if base else None
    base_b8 = _entry_batch_tok_s(base, 8, effective=False) if base else None
    base_acc = base.get("val_acc") if base else None
    base_tokens = base.get("val_total_tokens") if base else None
    base_kld_short = float(base["kld_short"]) if (base and base.get("kld_short") is not None) else None
    base_ear_short = float(base["ear_short"]) if (base and base.get("ear_short") is not None) else None
    base_ear_long = float(base["ear_long"]) if (base and base.get("ear_long") is not None) else None

    for e in entries:
        # Compute ΔKL@10 and EAR retention relative to L0 (so quantized checkpoints whose L0
        # has inherent KL vs BF16 ref are judged by marginal degradation ΔKL vs L0).
        if e.get("kld_short") is not None:
            if base_kld_short is not None:
                e["delta_kld_short"] = round(max(0.0, float(e["kld_short"]) - base_kld_short), 5)
            else:
                e["delta_kld_short"] = round(float(e["kld_short"]), 5)
        else:
            e["delta_kld_short"] = None

        if e.get("ear_short") is not None and base_ear_short is not None and base_ear_short > 0:
            ear_rets = [min(1.0, float(e["ear_short"]) / base_ear_short)]
            if e.get("ear_long") is not None:
                if base_ear_long is not None and base_ear_long > 0:
                    ear_rets.append(min(1.0, float(e["ear_long"]) / base_ear_long))
                else:
                    ear_rets.append(float(e["ear_long"]))
            e["ear_retention"] = round(min(ear_rets), 5)
        else:
            e["ear_retention"] = _entry_ear(e)

        # Compute raw + statistically gated token efficiency = L0_tokens / level_tokens.
        raw_tok_eff = e.get("raw_token_efficiency")
        if raw_tok_eff is None:
            lvl_toks = e.get("val_total_tokens")
            if base_tokens and lvl_toks and float(lvl_toks) > 0:
                raw_tok_eff = float(base_tokens) / float(lvl_toks)
            elif e.get("token_efficiency") is not None:
                raw_tok_eff = float(e["token_efficiency"])
            else:
                raw_tok_eff = 1.0
        raw_tok_eff = round(float(raw_tok_eff), 4)
        e["raw_token_efficiency"] = raw_tok_eff

        # Strict penalty semantics for token_efficiency (<= 1.0 ALWAYS!):
        #   - Base (level=0) & Ref (level=-1) are always 1.000
        #   - Mathematically lossless configs (loop_breaker=off and |dKL| < 0.001) stay 1.000
        #   - NEVER grant a >1.0x speedup bonus for generating fewer tokens (premature EOS,
        #     truncation, or loop-breaker cutoffs), even when loop_breaker is enabled!
        #   - ALWAYS enforce token-inflation penalties (< 1.0): any plan generating more tokens
        #     than Base is penalized via min(1.0, Base_tokens / level_tokens) whenever either
        #     statistically significant (CI upper bound < 1.0), >10% token inflation (< 0.90),
        #     or no paired CI is available.
        ci95 = e.get("token_efficiency_ci95")
        sp = e.get("spec") or {}
        lb = str(sp.get("loop_breaker") or "off").lower()
        dkl_s = e.get("delta_kld_short")
        lb_off = lb in ("off", "none", "")
        is_lossless_nolb = lb_off and (dkl_s is not None) and (abs(float(dkl_s)) < 0.001)
        if int(e["level"]) <= 0 or is_lossless_nolb:
            penalized_eff = 1.0
        elif isinstance(ci95, dict) and ci95.get("n", 0) >= 2:
            ci_hi = float(ci95.get("ci95_hi") if ci95.get("ci95_hi") is not None else 1.0)
            sig_penalty = (ci_hi < 1.0) or (bool(ci95.get("significant")) and raw_tok_eff < 1.0)
            if sig_penalty or raw_tok_eff < 0.90:
                penalized_eff = min(1.0, raw_tok_eff)
            else:
                penalized_eff = 1.0
        else:
            penalized_eff = min(1.0, raw_tok_eff)
        e["token_efficiency"] = round(min(1.0, float(penalized_eff)), 4)

        raw_batches = e.get("batch_tok_s") or {}
        e["batch_effective_tok_s"] = {
            str(b): round(float(v) * e["token_efficiency"], 2)
            for b, v in raw_batches.items()
            if v is not None
        }

        eff_b1 = _entry_batch_tok_s(e, 1, effective=True)
        eff_b2 = _entry_batch_tok_s(e, 2, effective=True)
        eff_b4 = _entry_batch_tok_s(e, 4, effective=True)
        eff_b8 = _entry_batch_tok_s(e, 8, effective=True)
        pp8k_val = float(e["pp8k_tok_s"]) if e.get("pp8k_tok_s") else None
        e["pp8k_speedup"] = round(pp8k_val / base_pp8k, 3) if (pp8k_val and base_pp8k) else None
        e["speedup_b1"] = round(eff_b1 / base_b1, 3) if (eff_b1 and base_b1) else None
        e["speedup_b2"] = round(eff_b2 / base_b2, 3) if (eff_b2 and base_b2) else None
        e["speedup_b4"] = round(eff_b4 / base_b4, 3) if (eff_b4 and base_b4) else None
        e["speedup_vs_nomtp_b1"] = round(eff_b1 / ref_b1, 3) if (eff_b1 and ref_b1) else None
        e["speedup_b8"] = round(eff_b8 / base_b8, 3) if (eff_b8 and base_b8) else None

        acc = e.get("val_acc")
        if acc is not None and base_acc is not None and float(base_acc) > 0:
            e["val_acc_retention"] = round(float(acc) / float(base_acc), 4)
        elif acc is not None:
            e["val_acc_retention"] = 1.0 if int(e["level"]) == 0 else None
        else:
            e["val_acc_retention"] = None
        e["pareto_optimal"] = False

    # Pareto frontier on (maximize effective_tok_s[target_batch], minimize effective_kld)
    valid = [
        e for e in entries
        if e.get("status") == "ok"
        and _entry_batch_preemptions(e, target_batch) == 0
        and _entry_batch_tok_s(e, target_batch, effective=True) is not None
    ]
    for a in valid:
        a_spd = _entry_batch_tok_s(a, target_batch, effective=True)
        a_kl = _entry_kld(a)
        dominated = False
        for b in valid:
            if b is a:
                continue
            b_spd = _entry_batch_tok_s(b, target_batch, effective=True)
            b_kl = _entry_kld(b)
            if b_spd >= a_spd and b_kl <= a_kl and (b_spd > a_spd or b_kl < a_kl):
                dominated = True
                break
        a["pareto_optimal"] = not dominated
    return entries


def select_best_level(
    profile: dict[str, Any],
    *,
    max_kld: float | None = None,
    min_ear: float | None = None,
    min_acc_retention: float | None = None,
    target_batch: int = 1,
    require_zero_preemptions: bool = True,
) -> dict[str, Any]:
    """Select the fastest valid level satisfying quality/preemption constraints."""
    entries = list(profile.get("levels") or [])
    eligible: list[dict[str, Any]] = []
    for e in entries:
        if e.get("status") != "ok":
            continue
        if require_zero_preemptions and _entry_batch_preemptions(e, target_batch) > 0:
            continue
        spd = _entry_batch_tok_s(e, target_batch, effective=True)
        if spd is None or spd <= 0:
            continue
        kl = _entry_kld(e)
        ear_ret = _entry_ear_retention(e)
        ret = e.get("val_acc_retention")
        if max_kld is not None and kl > max_kld + 1e-12:
            continue
        if min_ear is not None and ear_ret is not None and ear_ret < min_ear - 1e-12:
            continue
        if min_acc_retention is not None and ret is not None and float(ret) < min_acc_retention - 1e-12:
            continue
        eligible.append(e)

    if not eligible:
        fallback = next((e for e in entries if int(e["level"]) == 0), entries[0] if entries else None)
        fb_lvl = int(fallback["level"]) if fallback else 0
        return {
            "level": fb_lvl,
            "reason": f"No measured level satisfied all constraints; falling back to {_lvl_tag(fb_lvl)} baseline.",
            "entry": fallback,
        }

    eligible.sort(
        key=lambda e: (
            -(_entry_batch_tok_s(e, target_batch, effective=True) or 0.0),
            _entry_kld(e),
            int(e["level"]),
        )
    )
    winner = eligible[0]
    spd = _entry_batch_tok_s(winner, target_batch, effective=True)
    return {
        "level": int(winner["level"]),
        "reason": (
            f"{_lvl_tag(int(winner['level']))} ({winner['name']}): effective B={target_batch} "
            f"{spd:.1f} tok/s, max ΔKL={_entry_kld(winner):.4f}, "
            f"tok_eff={winner.get('token_efficiency', 1.0):.3f}x"
        ),
        "entry": winner,
    }


def compute_recommended_tiers(profile: dict[str, Any], *, target_batch: int = 1) -> dict[str, int]:
    """Compute canonical operating points (including consensus-ready high-speed tier)."""
    return {
        "exact": 0,
        "near_lossless_kl005": select_best_level(
            profile, max_kld=0.005, min_ear=0.98, min_acc_retention=0.98, target_batch=target_batch
        )["level"],
        "balanced_kl02": select_best_level(
            profile, max_kld=0.02, min_ear=0.95, min_acc_retention=0.95, target_batch=target_batch
        )["level"],
        "fast_kl05": select_best_level(
            profile, max_kld=0.05, min_ear=0.90, min_acc_retention=0.90, target_batch=target_batch
        )["level"],
        "consensus_ready": select_best_level(
            profile, max_kld=None, min_ear=None, min_acc_retention=0.75, target_batch=target_batch
        )["level"],
        "max_speed": select_best_level(
            profile, max_kld=None, min_ear=None, min_acc_retention=None, target_batch=target_batch
        )["level"],
    }


def _extract_pareto_frontier(
    entries: list[dict[str, Any]],
    *,
    target_batch: int = 1,
) -> list[dict[str, Any]]:
    """Return strict 2D Pareto-optimal entries (maximize effective speed, minimize ΔKL),
    sorted ascending by effective speed."""
    pts = [
        (float(_entry_batch_tok_s(e, target_batch, effective=True) or 0.0), float(_entry_kld(e)), e)
        for e in entries
        if (_entry_batch_tok_s(e, target_batch, effective=True) or 0.0) > 0.0
    ]
    pts.sort(key=lambda t: (-t[0], t[1]))
    frontier: list[tuple[float, float, dict[str, Any]]] = []
    min_kl_seen = float("inf")
    for spd, kl, e in pts:
        if kl < min_kl_seen - 1e-12:
            frontier.append((spd, kl, e))
            min_kl_seen = kl
        elif abs(kl - min_kl_seen) <= 1e-12 and frontier and abs(spd - frontier[-1][0]) <= 1e-9:
            # Tie on exact (speed, kl) — keep the first one
            continue
    frontier.sort(key=lambda t: (t[0], t[1]))
    return [e for _, _, e in frontier]


def select_spaced_10_levels(
    base_entry: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    n_levels: int = 10,
    target_batch: int = 1,
    min_step_gain: float = 0.05,
    max_kld_cap: float | None = None,
    min_long_ctx: float | None = None,
    min_tok_eff: float | None = 0.70,
    require_zero_preemptions: bool = True,
) -> dict[str, Any]:
    """Empirically select `n_levels` (default 10) strictly monotonic speed levels (`L1..L10`)
    above `Base` (Lossless MTP) using exact Uniform Log-Speedup Dynamic Programming over
    the true Pareto frontier.

    Drops flat/redundant/dominated candidates so every step `Base -> L1 -> ... -> L10`
    delivers a clear, significant speed jump while flagging any remaining speed gaps.
    """
    s0 = float(_entry_batch_tok_s(base_entry, target_batch, effective=True) or 0.0)
    if s0 <= 0.0:
        raise ValueError(f"Base entry has no positive effective speed at B={target_batch}")

    valid: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for c in candidates:
        if c.get("status", "ok") != "ok":
            rejected.append({"id": c.get("id") or c.get("name"), "reason": f"status={c.get('status')}"})
            continue
        if require_zero_preemptions and _entry_batch_preemptions(c, target_batch) > 0:
            rejected.append({"id": c.get("id") or c.get("name"), "reason": "preemptions>0"})
            continue
        spd = _entry_batch_tok_s(c, target_batch, effective=True)
        if spd is None or spd <= s0 * 1.005:
            rejected.append({"id": c.get("id") or c.get("name"), "reason": "not_faster_than_base"})
            continue
        kl = _entry_kld(c)
        if max_kld_cap is not None and kl > max_kld_cap + 1e-12:
            rejected.append({"id": c.get("id") or c.get("name"), "reason": f"kld={kl:.4f}>cap"})
            continue
        lc = c.get("long_ctx_acc")
        if min_long_ctx is not None and lc is not None and float(lc) < min_long_ctx - 1e-12:
            rejected.append({"id": c.get("id") or c.get("name"), "reason": f"long_ctx={lc:.3f}<min"})
            continue
        te = float(c.get("token_efficiency") or 1.0)
        if min_tok_eff is not None and te < min_tok_eff - 1e-12:
            rejected.append({"id": c.get("id") or c.get("name"), "reason": f"tok_eff={te:.3f}<min"})
            continue
        valid.append(c)

    frontier = _extract_pareto_frontier(valid, target_batch=target_batch)
    pareto_size = len(frontier)
    pool = list(frontier)
    used_peel = False

    # If strict Pareto frontier has fewer than n_levels points, peel successive non-dominated
    # layers only where they fill distinct speed slots (>=1% apart).
    if len(pool) < n_levels and len(valid) > len(pool):
        used_peel = True
        remaining = [c for c in valid if c not in pool]
        while len(pool) < n_levels and remaining:
            layer = _extract_pareto_frontier(remaining, target_batch=target_batch)
            if not layer:
                break
            added_any = False
            for cand in layer:
                c_spd = float(_entry_batch_tok_s(cand, target_batch, effective=True) or 0.0)
                if all(
                    abs(c_spd - float(_entry_batch_tok_s(p, target_batch, effective=True) or 0.0)) / max(c_spd, 1e-9) >= 0.01
                    for p in pool
                ):
                    pool.append(cand)
                    added_any = True
                remaining.remove(cand)
            if not added_any:
                break
        pool.sort(key=lambda e: (float(_entry_batch_tok_s(e, target_batch, effective=True) or 0.0), _entry_kld(e)))

    m = len(pool)
    if m == 0:
        return {
            "base_speed": round(s0, 2),
            "target_batch": target_batch,
            "n_requested": n_levels,
            "pareto_frontier_size": 0,
            "used_peel_layers": False,
            "selected": [],
            "step_ratios": [],
            "cumulative_speedups": [],
            "min_step_ratio": None,
            "max_speedup": 1.0,
            "gaps": [],
            "flat_steps": [],
            "rejected": rejected,
        }

    if m <= n_levels:
        chosen = list(pool)
    else:
        # Exact Uniform Log-Speedup Spacing DP anchored at Base (idx 0) and max speed (idx m)
        speeds = [s0] + [float(_entry_batch_tok_s(e, target_batch, effective=True) or s0) for e in pool]
        ideal_log = math.log(speeds[m] / s0) / float(n_levels)
        min_log = math.log(1.0 + max(0.0, float(min_step_gain)))

        INF = float("inf")
        dp = [[INF] * (m + 1) for _ in range(n_levels + 1)]
        parent = [[-1] * (m + 1) for _ in range(n_levels + 1)]
        dp[0][0] = 0.0

        for k in range(1, n_levels + 1):
            v_lo = k
            v_hi = m if k == n_levels else (m - (n_levels - k))
            for v in range(v_lo, v_hi + 1):
                if k == n_levels and v != m:
                    continue
                u_lo = 0 if k == 1 else (k - 1)
                u_hi = 0 if k == 1 else (v - 1)
                best_cost = INF
                best_u = -1
                sv = speeds[v]
                for u in range(u_lo, u_hi + 1):
                    prev = dp[k - 1][u]
                    if prev >= INF:
                        continue
                    su = speeds[u]
                    if sv <= su:
                        continue
                    step_log = math.log(sv / su)
                    cost = prev + (step_log - ideal_log) ** 2
                    if step_log < min_log:
                        cost += 10.0 * (min_log - step_log) ** 2
                    if cost < best_cost:
                        best_cost = cost
                        best_u = u
                dp[k][v] = best_cost
                parent[k][v] = best_u

        # Backtrack optimal indices 1..m
        idxs: list[int] = []
        cur = m
        for k in range(n_levels, 0, -1):
            if cur <= 0:
                break
            idxs.append(cur)
            cur = parent[k][cur]
        idxs.reverse()
        chosen = [pool[idx - 1] for idx in idxs]

    # Compute adjacent step ratios, cumulative speedups, gaps, and flat steps
    chosen_speeds = [float(_entry_batch_tok_s(e, target_batch, effective=True) or s0) for e in chosen]
    step_ratios: list[float] = []
    cum_speedups: list[float] = []
    gaps: list[dict[str, Any]] = []
    flat_steps: list[dict[str, Any]] = []
    max_spd = chosen_speeds[-1] / s0
    gap_thresh = max(1.30, max_spd ** (1.75 / max(len(chosen), 1)))

    prev_s = s0
    for idx, (e, cur_s) in enumerate(zip(chosen, chosen_speeds), start=1):
        ratio = cur_s / prev_s
        step_ratios.append(round(ratio, 4))
        cum_speedups.append(round(cur_s / s0, 3))
        if ratio > gap_thresh:
            gaps.append({
                "between": [f"L{idx - 1}" if idx > 1 else "Base", f"L{idx}"],
                "speed_from": round(prev_s, 1),
                "speed_to": round(cur_s, 1),
                "ratio": round(ratio, 3),
            })
        if ratio < 1.0 + min_step_gain:
            flat_steps.append({
                "between": [f"L{idx - 1}" if idx > 1 else "Base", f"L{idx}"],
                "speed_from": round(prev_s, 1),
                "speed_to": round(cur_s, 1),
                "ratio": round(ratio, 3),
            })
        prev_s = cur_s

    return {
        "base_speed": round(s0, 2),
        "target_batch": target_batch,
        "n_requested": n_levels,
        "pareto_frontier_size": pareto_size,
        "used_peel_layers": used_peel,
        "selected": chosen,
        "step_ratios": step_ratios,
        "cumulative_speedups": cum_speedups,
        "min_step_ratio": min(step_ratios) if step_ratios else None,
        "max_speedup": round(max_spd, 3),
        "gaps": gaps,
        "flat_steps": flat_steps,
        "rejected": rejected,
    }


def build_phase2b_probe_pool(
    *,
    family: dict[str, Any],
    capability: str | None = "12.0",
) -> list[dict[str, Any]]:
    """Build a 100% #375-compliant 3-axis discovery candidate pool (ZERO target weight
    modification, ZERO persistent shadows, ZERO target MoE/layer/PLE pruning) covering:
      - Axis A: Pure activation-only quant (`i8_row`/`fp8_moe` -> `mxfp4_row`/`i4_row`/
        `mxfp4_moe`/`i4_moe`) + zero-shadow L2-chunked `KAILLM_ACT_QUANT_DENSE_PREFILL_TC`
        (`bf16` -> `auto` [`fp8`/`int8`], `MIN_M=256`, 0 persistent weight bytes) + `ITQ_FUSED_COMBINE=1`.
      - Axis B: Pure KV/GDN/QSA (`GDN_SINGLE_SLOT=1` FP32 GDN, `k8v4 -> k4v2/k8v4 -> tq25`,
        `QSA 2048 -> 128`, `FRESH_BF16_PREFILL=1`, `INDEXER_KV_DTYPE=fp8`, and LongCtx-safe
        progressive `grouped_topk` `G=4..32`, `EXACT_TAIL=64`; NEVER `window`!).
      - Axis C: MTP Turbo 1-CG (`u4` draft dense, `q4_0` 2-kernel fused MoE, O(1) index-share,
        1-kernel step loop & sampler, `WAIT_PENALTY=2.5`), `DFlash2-W4A16 K=7`, `NgramGPU K=5`,
        and bounded `CRIT_MODE=all -> math_key_stop -> math_stop -> digits_stop` with
        hesitation protection (`PROTECT_HESITATION=1`).
    """
    is_humming = family.get("format") == "humming" or bool(family.get("humming"))
    has_mtp = int(family.get("mtp_layers", 1 if not is_humming else 0) or 0) > 0
    cap_t = tuple(int(p) for p in str(capability).split(".")) if capability and "." in str(capability) else (12, 0)
    has_fp8 = cap_t >= (8, 9)
    has_fp4 = cap_t >= (10, 0)
    has_i4 = (7, 5) <= cap_t < (9, 0)

    base_act = "none"
    act_8bit = ("fp8_moe" if has_fp8 else "i8_moe") if is_humming else ("fp8_row" if has_fp8 else "i8_row")
    if is_humming:
        act_4bit_safe = "fp8_all" if has_fp8 else "i8_all"
        act_4bit_fast = act_4bit_safe
    else:
        act_4bit_safe = "mxfp4_row" if has_fp4 else ("i4_row" if has_i4 else act_8bit)
        act_4bit_fast = act_4bit_safe
    kv_8bit = "fp8" if has_fp8 else "k8v8"

    pool: list[dict[str, Any]] = []

    def _add(
        cid: str,
        label: str,
        *,
        act: str = act_8bit,
        kv: str = "bf16",
        qsa_budget: int = 2048,
        spec_tokens: int = 3 if has_mtp else 0,
        spec_method: str = "mtp" if has_mtp else "none",
        spec_model: str | None = None,
        loop_breaker: str = "off",
        mamba_ssm_cache_dtype: str = "auto",
        env: dict[str, str] | None = None,
    ) -> None:
        e = {
            "KAILLM_ACT_QUANT_DENSE_FP8": "off",
            "KAILLM_ACT_QUANT_DENSE_HADAMARD": "0",
            "KAILLM_QWEN4_MOE_TOPK": "8",
            "KAILLM_QWEN4_KV_MODE": kv,
            "KAILLM_QWEN4_QSA_BUDGET": str(qsa_budget),
            "KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M": "16",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
            "KAILLM_T2_Q4_DENSE": "0",
            "KAILLM_T2_Q4_LMHEAD": "0",
        }
        if env:
            e.update(env)
        eff_k = spec_tokens if (spec_method in ("dflash", "ngram_gpu", "ngram") or has_mtp) else 0
        pool.append({
            "id": cid,
            "label": label,
            "activation_quant": act,
            "kv_mode": kv,
            "qsa_budget": qsa_budget,
            "spec_method": spec_method if eff_k > 0 else "none",
            "spec_model": spec_model,
            "spec_tokens": eff_k,
            "loop_breaker": loop_breaker,
            "mamba_ssm_cache_dtype": mamba_ssm_cache_dtype,
            "environment": e,
        })

    # 0. Exact Baseline: Lossless MTP K=3 + exact BF16 KV + exact activations (no draft down-quant!)
    _add(
        "base",
        "Base (Lossless MTP K=3 + BF16 KV + Full-40L top_k=8)",
        act=base_act,
        kv="bf16",
        qsa_budget=2048,
        spec_tokens=3,
        env={"KAILLM_T2_LOSSY_SPEC": "0", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0"},
    )

    pure_common: dict[str, str] = {
        "KAILLM_GDN_SINGLE_SLOT": "1",
        "KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL": "1",
        "KAILLM_QWEN4_INDEXER_KV_DTYPE": "fp8",
    }
    if bool(family.get("itq")):
        pure_common["KAILLM_ITQ_FUSED_COMBINE"] = "1"

    def _dense_tc(mode: str | None) -> dict[str, str]:
        if is_humming or not mode:
            return {}
        return {
            "KAILLM_ACT_QUANT_DENSE_PREFILL_TC": mode,
            "KAILLM_ACT_QUANT_DENSE_PREFILL_MIN_M": "256",
        }

    def _grouped_qsa(grp: int | None, qsa_b: int) -> dict[str, str]:
        if grp is None:
            return {}
        return {
            "KAILLM_QWEN4_QSA_PREFILL_MODE": "grouped_topk",
            "KAILLM_QWEN4_QSA_PREFILL_GROUP": str(grp),
            "KAILLM_QWEN4_QSA_PREFILL_EXACT_TAIL": "64",
            "KAILLM_QWEN4_QSA_PREFILL_BUDGET": str(qsa_b),
        }

    # MTP Turbo 1-CG (`u4` W4A16 draft dense, 2-kernel fused `q4_0` MoE, O(1) index-share,
    # 1-kernel step loop & sampler, sharp `MTP_MOE_TOPK=8`, `WAIT_PENALTY=2.5`).
    def _sharp_mtp(qsa_b: int, shortlist: int = 32768, wait_p: str = "2.5") -> dict[str, str]:
        return {
            "KAILLM_ACT_QUANT_MTP": "u4_fp8" if has_fp8 else "u4",
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_QWEN4_MTP_MOE_QUANT": "q4_0",
            "KAILLM_QWEN4_MTP_DENSE_MODE": "u4",
            "KAILLM_QWEN4_MTP_MOE_TOPK": "8",
            "KAILLM_QWEN4_MTP_QSA_BUDGET": str(qsa_b),
            "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u4",
            "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": str(shortlist),
            "KAILLM_QWEN4_MTP_WAIT_PENALTY": wait_p,
            "KAILLM_QWEN4_MTP_INDEX_SHARE": "1",
            "KAILLM_QWEN4_MTP_FUSED_LOOP": "1",
            "KAILLM_QWEN4_MTP_FUSED_Q4_MOE": "1",
            "KAILLM_QWEN4_MTP_FUSED_SAMPLE": "1",
        }

    # Tier 1–3: Exact Lossless -> ConfGate (`all -> math_key_stop`, `exact -> G=4 -> G=8`)
    _add(
        "p01_lossless_8bit_k4_k8v4",
        "Pure 8-bit Act + GDN1 + k8v4 + QSA1024 + Lossless MTP-Turbo K=4",
        act=act_8bit,
        kv="k8v4",
        qsa_budget=1024,
        spec_tokens=4,
        env={
            **pure_common,
            **_sharp_mtp(1024, 32768),
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_T2_LOSSY_SPEC": "0",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        },
    )
    _add(
        "p02_pure_cg15_k4_k8v4",
        "Pure 8-bit Act + GDN1 + k8v4 + QSA1024 + MTP-Turbo(u4,k8,32k) K=4 Crit(all) CG(1.5)",
        act=act_8bit,
        kv="k8v4",
        qsa_budget=1024,
        spec_tokens=4,
        loop_breaker="strong",
        env={
            **pure_common,
            **_sharp_mtp(1024, 32768),
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_CONF_GATE": "1",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
            "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "16",
            "KAILLM_T2_SPEC_PROTECT_STOP": "1",
            "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
            "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
            "KAILLM_T2_SPEC_CRIT_MODE": "all",
            "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
            "KAILLM_T2_SPEC_CONF_THR": "0.82",
            "KAILLM_T2_SPEC_TIGHT_GAP": "0.20",
            "KAILLM_T2_SPEC_MAX_GAP": "1.5",
            "KAILLM_T2_SPEC_GREEDY_GAP": "0.45",
            "KAILLM_T2_SPEC_BETA": "2.0",
        },
    )
    _add(
        "p03_pure_cg25_k6_k4v2",
        "Pure 8-bit Act + DenseTC(bf16) + GDN1 + k4v2/k8v4 + QSA768(G4) + MTP-Turbo K=6 Crit(math_key_stop) CG(2.5)",
        act=act_8bit,
        kv="k4v2",
        qsa_budget=768,
        spec_tokens=6,
        loop_breaker="strong",
        env={
            **pure_common,
            **_dense_tc("bf16"),
            **_grouped_qsa(4, 768),
            **_sharp_mtp(768, 32768),
            "KAILLM_QWEN4_KV_EDGE_MODE": "k8v4",
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_CONF_GATE": "1",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
            "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "16",
            "KAILLM_T2_SPEC_PROTECT_STOP": "1",
            "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
            "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
            "KAILLM_T2_SPEC_CRIT_MODE": "math_key_stop",
            "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
            "KAILLM_T2_SPEC_CONF_THR": "0.75",
            "KAILLM_T2_SPEC_TIGHT_GAP": "0.35",
            "KAILLM_T2_SPEC_MAX_GAP": "2.5",
            "KAILLM_T2_SPEC_GREEDY_GAP": "0.85",
            "KAILLM_T2_SPEC_BETA": "2.8",
        },
    )
    _add(
        "p04_pure_cg35_k8_mks0",
        "Pure 8-bit Act + DenseTC(auto) + GDN1 + k4v2/k8v4 + QSA512(G8) + MTP-Turbo K=8 Crit(math_key_stop) CG(3.5)",
        act=act_8bit,
        kv="k4v2",
        qsa_budget=512,
        spec_tokens=8,
        loop_breaker="strong",
        env={
            **pure_common,
            **_dense_tc("auto"),
            **_grouped_qsa(8, 512),
            **_sharp_mtp(512, 32768),
            "KAILLM_QWEN4_KV_EDGE_MODE": "k8v4",
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_CONF_GATE": "1",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
            "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "16",
            "KAILLM_T2_SPEC_PROTECT_STOP": "1",
            "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
            "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
            "KAILLM_T2_SPEC_CRIT_MODE": "math_key_stop",
            "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
            "KAILLM_T2_SPEC_CONF_THR": "0.70",
            "KAILLM_T2_SPEC_TIGHT_GAP": "0.50",
            "KAILLM_T2_SPEC_MAX_GAP": "3.5",
            "KAILLM_T2_SPEC_GREEDY_GAP": "1.20",
            "KAILLM_T2_SPEC_BETA": "3.5",
        },
    )

    # Tier 4–10: Pure 4-bit Act + Zero-Shadow DenseTC(auto) + TQ2.5 + grouped_topk(G8..G32)
    # + MTP-Turbo(u4,k8,16k) K=10..31 (`math_key_stop -> math_stop -> digits_stop`).
    for cid, lbl, act_m, qsa_b, grp, edge, rec, k_val, cmode, cgap, nc_gap in (
        ("p05_pure_nc50_k10_tq25", "4-bit Act + DenseTC(auto) + tq25/k4v2 + QSA384(G8) + MTP-Turbo K=10 mks(0) NC(5.0)",
         act_4bit_safe, 384, 8, "k4v2", 96, 10, "math_key_stop", "0.0", "5.0"),
        ("p06_pure_nc65_k12_tq25", "4-bit Act + DenseTC(auto) + tq25/k4v2 + QSA256(G16) + MTP-Turbo K=12 ms(0.5) NC(6.5)",
         act_4bit_fast, 256, 16, "k4v2", 96, 12, "math_stop", "0.5", "6.5"),
        ("p07_pure_nc75_k14_tq25", "4-bit Act + DenseTC(auto) + tq25 + QSA256(G16) + MTP-Turbo K=14 ms(1.0) NC(7.5)",
         act_4bit_fast, 256, 16, None, 64, 14, "math_stop", "1.0", "7.5"),
        ("p08_pure_nc80_k16_digits", "4-bit Act + DenseTC(auto) + tq25 + QSA192(G16) + MTP-Turbo K=16 digits(0) NC(8.0)",
         act_4bit_fast, 192, 16, None, 64, 16, "digits_stop", "0.0", "8.0"),
        ("p09_pure_nc88_k20_digits", "4-bit Act + DenseTC(auto) + tq25 + QSA160(G16) + MTP-Turbo K=20 digits(0.25) NC(8.8)",
         act_4bit_fast, 160, 16, None, 64, 20, "digits_stop", "0.25", "8.8"),
        ("p10_pure_nc95_k24_digits", "4-bit Act + DenseTC(auto) + tq25 + QSA128(G24) + MTP-Turbo K=24 digits(0.5) NC(9.5)",
         act_4bit_fast, 128, 24, None, 64, 24, "digits_stop", "0.5", "9.5"),
        ("p11_pure_nc110_k31_digits", "4-bit Act + DenseTC(auto) + tq25 + QSA128(G32) + MTP-Turbo K=31 digits(1.0) NC(11.0)",
         act_4bit_fast, 128, 32, None, 64, 31, "digits_stop", "1.0", "11.0"),
    ):
        env_i = {
            **pure_common,
            **_dense_tc("auto"),
            **_grouped_qsa(grp, qsa_b),
            **_sharp_mtp(qsa_b, 16384),
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": str(rec),
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_CONF_GATE": "1",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
            "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
            "KAILLM_T2_SPEC_PROTECT_STOP": "1",
            "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
            "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
            "KAILLM_T2_SPEC_CRIT_MODE": cmode,
            "KAILLM_T2_SPEC_CRIT_GAP": cgap,
            "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
            "KAILLM_T2_SPEC_NONCRIT_GAP": nc_gap,
        }
        if edge:
            env_i["KAILLM_QWEN4_KV_EDGE_MODE"] = edge
        _add(
            cid, lbl,
            act=act_m, kv="tq25", qsa_budget=qsa_b,
            spec_tokens=k_val, loop_breaker="strong", mamba_ssm_cache_dtype="auto",
            env=env_i,
        )

    # Multi-Speculator pure candidates (100% #375-compliant, ZERO target pruning or weight mod!):
    # DFlash2-W4A16 (parallel 5L dense drafter, 0.38 GiB, drops MTP's 11th QSA layer, optimal K=7!)
    # and zero-VRAM Triton ngram_gpu (lossless K=5).
    dflash_ref = os.environ.get("KAILLM_QWEN4_DFLASH_MODEL") or DFLASH2_DEFAULT_MODEL
    _add(
        "df01_dflash_lossless_k7_k8v4",
        "DFlash2-W4A16 Exact Lossless K=7 + 4-bit Act + GDN1 + k8v4 + QSA1024",
        act=act_4bit_safe,
        kv="k8v4",
        qsa_budget=1024,
        spec_tokens=7,
        spec_method="dflash",
        spec_model=dflash_ref,
        loop_breaker="off",
        mamba_ssm_cache_dtype="auto",
        env={
            **pure_common,
            "KAILLM_DFLASH_LMHEAD_QUANT": "u4",
            "KAILLM_DFLASH_LMHEAD_SHORTLIST": "32768",
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_T2_LOSSY_SPEC": "0",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "0",
        },
    )
    _add(
        "df02_dflash_critcg_k7_k4v2",
        "DFlash2-W4A16 K=7 (u4-32k) + DenseTC(auto) + GDN1 + k4v2/k8v4 + QSA512(G8) + Crit(math_key_stop,0) CG(3.5)",
        act=act_4bit_safe,
        kv="k4v2",
        qsa_budget=512,
        spec_tokens=7,
        spec_method="dflash",
        spec_model=dflash_ref,
        loop_breaker="strong",
        mamba_ssm_cache_dtype="auto",
        env={
            **pure_common,
            **_dense_tc("auto"),
            **_grouped_qsa(8, 512),
            "KAILLM_DFLASH_LMHEAD_QUANT": "u4",
            "KAILLM_DFLASH_LMHEAD_SHORTLIST": "32768",
            "KAILLM_DFLASH_WAIT_PENALTY": "2.5",
            "KAILLM_QWEN4_KV_EDGE_MODE": "k8v4",
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_CONF_GATE": "1",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "0",
            "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "16",
            "KAILLM_T2_SPEC_PROTECT_STOP": "1",
            "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
            "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
            "KAILLM_T2_SPEC_CRIT_MODE": "math_key_stop",
            "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
            "KAILLM_T2_SPEC_CONF_THR": "0.70",
            "KAILLM_T2_SPEC_TIGHT_GAP": "0.50",
            "KAILLM_T2_SPEC_MAX_GAP": "3.5",
            "KAILLM_T2_SPEC_GREEDY_GAP": "1.20",
            "KAILLM_T2_SPEC_BETA": "3.5",
        },
    )
    _add(
        "df03_dflash_noncrit75_k7_tq25",
        "DFlash2-W4A16 K=7 (u4-16k) + 4-bit Act + DenseTC(auto) + tq25 + QSA256(G16) + Crit(math_stop,1.0) NC(7.5)",
        act=act_4bit_fast,
        kv="tq25",
        qsa_budget=256,
        spec_tokens=7,
        spec_method="dflash",
        spec_model=dflash_ref,
        loop_breaker="strong",
        mamba_ssm_cache_dtype="auto",
        env={
            **pure_common,
            **_dense_tc("auto"),
            **_grouped_qsa(16, 256),
            "KAILLM_DFLASH_LMHEAD_QUANT": "u4",
            "KAILLM_DFLASH_LMHEAD_SHORTLIST": "16384",
            "KAILLM_DFLASH_WAIT_PENALTY": "2.5",
            "KAILLM_QWEN4_KV_EDGE_MODE": "k4v2",
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "96",
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_CONF_GATE": "1",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "0",
            "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
            "KAILLM_T2_SPEC_PROTECT_STOP": "1",
            "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
            "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
            "KAILLM_T2_SPEC_CRIT_MODE": "math_stop",
            "KAILLM_T2_SPEC_CRIT_GAP": "1.0",
            "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
            "KAILLM_T2_SPEC_NONCRIT_GAP": "7.5",
        },
    )
    _add(
        "df04_dflash_digits100_k7_tq25",
        "DFlash2-W4A16 K=7 (u4-16k) + 4-bit Act + DenseTC(auto) + tq25 + QSA128(G24) + Crit(digits_stop,0.5) NC(10.0)",
        act=act_4bit_fast,
        kv="tq25",
        qsa_budget=128,
        spec_tokens=7,
        spec_method="dflash",
        spec_model=dflash_ref,
        loop_breaker="strong",
        mamba_ssm_cache_dtype="auto",
        env={
            **pure_common,
            **_dense_tc("auto"),
            **_grouped_qsa(24, 128),
            "KAILLM_DFLASH_LMHEAD_QUANT": "u4",
            "KAILLM_DFLASH_LMHEAD_SHORTLIST": "16384",
            "KAILLM_DFLASH_WAIT_PENALTY": "2.5",
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "64",
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_CONF_GATE": "1",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "0",
            "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
            "KAILLM_T2_SPEC_PROTECT_STOP": "1",
            "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
            "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
            "KAILLM_T2_SPEC_CRIT_MODE": "digits_stop",
            "KAILLM_T2_SPEC_CRIT_GAP": "0.5",
            "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
            "KAILLM_T2_SPEC_NONCRIT_GAP": "10.0",
        },
    )
    _add(
        "ng01_ngram_gpu_lossless_k5_k8v4",
        "NgramGPU (0 MB) Exact Lossless K=5 + 4-bit Act + GDN1 + k8v4 + QSA1024",
        act=act_4bit_safe,
        kv=kv_8bit,
        qsa_budget=1024,
        spec_tokens=5,
        spec_method="ngram_gpu",
        loop_breaker="off",
        mamba_ssm_cache_dtype="auto",
        env={
            **pure_common,
            "KAILLM_T2_LOSSY_SPEC": "0",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
            "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "0",
        },
    )
    return pool


def _fmt_num(val: float | None, fmt: str = ".1f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "-"
    return f"{val:{fmt}}{suffix}"


def _lvl_tag(lvl: int) -> str:
    if int(lvl) < 0:
        return "Ref"
    return "Base" if int(lvl) == 0 else f"L{int(lvl)}"


def render_markdown_table(profile: dict[str, Any]) -> str:
    """Render 5 crisp <=8-column Markdown Pareto tables with strictly one value per cell,
    plain-English headers, and explicit Prefill vs Decode separation."""
    gpu = profile.get("gpu") or {}
    model = profile.get("model") or {}
    wt_bytes = int(model.get("vram_weight_bytes") or 0)
    wt_seg = f" | **Weights**: `{wt_bytes / _GIB:.2f} GiB`" if wt_bytes > 0 else ""
    entries = list(profile.get("levels") or [])
    base_e = next((e for e in entries if int(e.get("level", -99)) == 0), None)
    base_sp = (base_e.get("spec") or {}) if base_e else {}
    base_k = int(base_sp.get("spec_tokens") or 0)
    base_kv = str(base_sp.get("kv_mode") or "bf16")
    base_name = str(base_e.get("name") or "base") if base_e else "base"
    base_spec_method = (
        (base_e.get("spec_method") if base_e else None)
        or base_sp.get("spec_method")
        or ("mtp" if base_k > 0 else "none")
    )
    base_spec_lbl = speculator_display_name(base_spec_method, base_k) if base_k > 0 else ""
    base_spec_desc = (
        f"Lossless {base_spec_lbl} `K={base_k}` + `{base_kv}` KV"
        if base_k > 0
        else f"`{base_name}` (no speculator) + `{base_kv}` KV"
    )

    def _fmt_eff_dec(e: dict[str, Any], b_key: str) -> str:
        st = (e.get("batch_status") or {}).get(b_key)
        if st in ("kv_exceeds_vram", "kv_oom_infeasible", "oom"):
            return "KV-OOM"
        val = (e.get("batch_effective_tok_s") or {}).get(b_key)
        if val is None:
            val = _entry_batch_tok_s(e, int(b_key), effective=True)
        return _fmt_num(val) if val is not None else "-"

    def _fmt_raw_dec(e: dict[str, Any], b_key: str) -> str:
        st = (e.get("batch_status") or {}).get(b_key)
        if st in ("kv_exceeds_vram", "kv_oom_infeasible", "oom"):
            return "KV-OOM"
        val = (e.get("batch_tok_s") or {}).get(b_key)
        return _fmt_num(val) if val is not None else "-"

    def _fmt_pp(e: dict[str, Any], b_key: str) -> str:
        st = (e.get("batch_status") or {}).get(b_key)
        if st in ("kv_exceeds_vram", "kv_oom_infeasible", "oom"):
            return "KV-OOM"
        pp_b = e.get("batch_pp_tok_s") or {}
        val = pp_b.get(b_key) if pp_b.get(b_key) is not None else (e.get("pp8k_tok_s") if b_key == "1" else None)
        return _fmt_num(val, ".0f") if val is not None else "-"

    def _fmt_status(e: dict[str, Any]) -> str:
        status_str = str(e.get("status", "?"))
        if status_str == "planned":
            feas = e.get("feasibility") or {}
            if feas.get("feasible") is False:
                return "planned-oom"
            if feas.get("max_feasible_batch"):
                return f"planned-B{feas['max_feasible_batch']}"
        return status_str

    lines = [
        f"### {model.get('name', '?')} on {gpu.get('name', '?')} (`sm_{str(gpu.get('compute_capability', '?')).replace('.', '')}`)",
        "",
        f"- **Format**: `{model.get('checkpoint_format', '?')}`{wt_seg} | "
        f"**MTP**: `{model.get('has_mtp', False)}` | **Context**: `{profile.get('max_model_len', 73728)}` | **Mode**: `{profile.get('mode', '?')}`",
        f"- **Baseline (`Base`)**: {base_spec_desc}. Pure 3-axis (40/40 layers, MoE `top_k=8`, FP32 GDN, 0% target weight mod). Token Efficiency is strictly a penalty (`<= 1.000`): `Effective Decode = Raw Decode × Token Efficiency`.",
        "",
        "#### Table 1 — Configuration",
        "",
        "| Level | Profile | Activation Quant | KV Cache | QSA Budget | Speculator | Spec Tokens | Loop Breaker |",
        "|---|---|---|---|---:|---|---:|---|",
    ]
    for e in entries:
        sp = e.get("spec") or {}
        spec_toks = sp.get("spec_tokens")
        spec_method = e.get("spec_method") or sp.get("spec_method") or ("mtp" if (spec_toks and int(spec_toks) > 0) else "none")
        spec_lbl = speculator_display_name(spec_method, spec_toks)
        lines.append(
            f"| {_lvl_tag(int(e['level']))} | `{e['name']}` | `{sp.get('activation_quant', '-')}` | "
            f"`{sp.get('kv_mode', '-')}` | {sp.get('qsa_budget', '-')} | {spec_lbl} | "
            f"{0 if not spec_toks else int(spec_toks)} | `{sp.get('loop_breaker', '-')}` |"
        )

    lines.extend([
        "",
        "#### Table 2 — Effective Decode Throughput (8k-in / 64k-out, Token-Efficiency Penalized, tok/s)",
        "",
        "| Level | Status | Token Efficiency | Effective Decode B=1 | Effective Decode B=2 | Effective Decode B=4 | Effective Decode B=8 | Pareto |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ])
    for e in entries:
        lines.append(
            f"| {_lvl_tag(int(e['level']))} | {_fmt_status(e)} | "
            f"{_fmt_num(e.get('token_efficiency', 1.0), '.3f')} | "
            f"{_fmt_eff_dec(e, '1')} | {_fmt_eff_dec(e, '2')} | {_fmt_eff_dec(e, '4')} | {_fmt_eff_dec(e, '8')} | "
            f"{'★' if e.get('pareto_optimal') else ''} |"
        )

    lines.extend([
        "",
        "#### Table 3 — Speedups & Raw Decode Throughput (8k-in / 64k-out, tok/s)",
        "",
        "| Level | Effective Speedup B=1 | Effective Speedup B=8 | Speedup vs No-MTP | Raw Decode B=1 | Raw Decode B=2 | Raw Decode B=4 | Raw Decode B=8 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for e in entries:
        lines.append(
            f"| {_lvl_tag(int(e['level']))} | "
            f"{_fmt_num(e.get('speedup_b1'), '.2f', 'x')} | "
            f"{_fmt_num(e.get('speedup_b8'), '.2f', 'x')} | "
            f"{_fmt_num(e.get('speedup_vs_nomtp_b1'), '.2f', 'x')} | "
            f"{_fmt_raw_dec(e, '1')} | {_fmt_raw_dec(e, '2')} | {_fmt_raw_dec(e, '4')} | {_fmt_raw_dec(e, '8')} |"
        )

    lines.extend([
        "",
        "#### Table 4 — Prefill Throughput & Runtime Health (8k-in, tok/s)",
        "",
        "| Level | Prefill B=1 | Prefill B=2 | Prefill B=4 | Prefill B=8 | Prefill Speedup | VRAM GiB | Preemptions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for e in entries:
        vram_gib = (float(e["peak_vram_mib"]) / 1024.0) if e.get("peak_vram_mib") is not None else None
        lines.append(
            f"| {_lvl_tag(int(e['level']))} | "
            f"{_fmt_pp(e, '1')} | {_fmt_pp(e, '2')} | {_fmt_pp(e, '4')} | {_fmt_pp(e, '8')} | "
            f"{_fmt_num(e.get('pp8k_speedup'), '.2f', 'x')} | "
            f"{_fmt_num(vram_gib, '.2f')} | {int(e.get('preemptions') or 0)} |"
        )

    lines.extend([
        "",
        "#### Table 5 — Accuracy, LongCtx Quality & Natural-Chat Diversity",
        "",
        "| Level | EAR (vs BF16) | KLD (vs Base) | Long KLD (vs Base) | LongCtx Acc | Short Val Acc | Chat Decode | 8-Gram Diversity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for e in entries:
        ear_val = e.get("ear_short") if e.get("ear_short") is not None else _entry_ear(e)
        dkl_val = e.get("delta_kld_short") if e.get("delta_kld_short") is not None else e.get("kld_short")
        lines.append(
            f"| {_lvl_tag(int(e['level']))} | "
            f"{_fmt_num(ear_val, '.4f')} | {_fmt_num(dkl_val, '.4f')} | "
            f"{_fmt_num(e.get('kld_long'), '.4f')} | {_fmt_num(e.get('long_ctx_acc'), '.3f')} | "
            f"{_fmt_num(e.get('val_acc'), '.3f')} | {_fmt_num(e.get('chat_decode_tok_s'))} | "
            f"{_fmt_num(e.get('unique_8gram_ratio'), '.2f')} |"
        )

    recs = profile.get("recommended_levels") or {}
    if recs:
        rec_items = ", ".join(f"`{k}` → **{_lvl_tag(v)}**" for k, v in recs.items())
        lines.extend(["", f"**Recommended operating points (Decode B=1)**: {rec_items}"])
        by_lvl = {int(e["level"]): e for e in entries}
        for hi_b in (8, 4):
            hi_valid = [
                e for e in entries
                if e.get("status") == "ok"
                and _entry_batch_preemptions(e, hi_b) == 0
                and _entry_batch_tok_s(e, hi_b, effective=True) is not None
            ]
            if not hi_valid:
                continue
            hi_recs = compute_recommended_tiers(profile, target_batch=hi_b)
            hi_clean = {
                k: v for k, v in hi_recs.items()
                if k != "exact"
                and v in by_lvl
                and _entry_batch_preemptions(by_lvl[v], hi_b) == 0
                and _entry_batch_tok_s(by_lvl[v], hi_b, effective=True) is not None
            }
            if hi_clean and any(hi_clean.get(k) != recs.get(k) for k in hi_clean):
                hi_items = ", ".join(f"`{k}` → **{_lvl_tag(v)}**" for k, v in hi_clean.items())
                lines.append(f"**Recommended operating points (Decode B={hi_b}, zero-preemption)**: {hi_items}")
            break
    return "\n".join(lines) + "\n"


def render_csv_table(profile: dict[str, Any]) -> str:
    """Render a machine-readable CSV table of all evaluated levels (strictly one value per cell)."""
    buf = io.StringIO()
    cols = [
        "gpu", "compute_capability", "model", "format", "level", "level_tag", "name", "risk_tier",
        "activation_quant", "kv_mode", "qsa_budget", "moe_topk", "spec_method", "spec_mode", "spec_tokens",
        "loop_breaker", "status",
        "prefill_b1_tok_s", "prefill_b2_tok_s", "prefill_b4_tok_s", "prefill_b8_tok_s", "prefill_speedup",
        "decode_b1_4k_tok_s", "decode_b1_tok_s", "decode_b2_tok_s", "decode_b4_tok_s", "decode_b8_tok_s",
        "unique_8gram_ratio", "chat_mtp_accept_rate", "chat_mtp_mean_accept_len", "chat_decode_tok_s",
        "raw_token_efficiency", "token_efficiency",
        "eff_decode_b1_tok_s", "eff_decode_b2_tok_s", "eff_decode_b4_tok_s", "eff_decode_b8_tok_s",
        "decode_speedup_b1", "decode_speedup_b2", "decode_speedup_b4", "decode_speedup_vs_nomtp_b1", "decode_speedup_b8",
        "mtp_accept_rate", "ear", "kld_raw", "kld_delta", "ear_long", "kld_long",
        "long_ctx_acc", "long_ctx_16k", "long_ctx_32k", "long_ctx_57k",
        "short_val_acc", "val_acc_retention", "loop_rate", "peak_vram_mib",
        "preemptions", "pareto_optimal",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    gpu = profile.get("gpu") or {}
    model = profile.get("model") or {}
    for e in profile.get("levels") or []:
        sp = e.get("spec") or {}
        raw_b = e.get("batch_tok_s") or {}
        eff_b = e.get("batch_effective_tok_s") or {}
        pp_b = e.get("batch_pp_tok_s") or {}
        lc_len = e.get("long_ctx_by_len") or {}
        writer.writerow({
            "gpu": gpu.get("name", ""),
            "compute_capability": gpu.get("compute_capability", ""),
            "model": model.get("name", ""),
            "format": model.get("checkpoint_format", ""),
            "level": e.get("level"),
            "level_tag": _lvl_tag(int(e["level"])),
            "name": e.get("name"),
            "risk_tier": sp.get("risk_tier", ""),
            "activation_quant": sp.get("activation_quant", ""),
            "kv_mode": sp.get("kv_mode", ""),
            "qsa_budget": sp.get("qsa_budget", ""),
            "moe_topk": sp.get("moe_topk", ""),
            "spec_method": speculator_display_name(
                e.get("spec_method") or sp.get("spec_method") or ("mtp" if sp.get("spec_tokens") else "none"),
                sp.get("spec_tokens"),
            ),
            "spec_mode": sp.get("spec_mode", ""),
            "spec_tokens": sp.get("spec_tokens", ""),
            "loop_breaker": sp.get("loop_breaker", ""),
            "status": e.get("status", ""),
            "prefill_b1_tok_s": pp_b.get("1", e.get("pp8k_tok_s", "")),
            "prefill_b2_tok_s": pp_b.get("2", ""),
            "prefill_b4_tok_s": pp_b.get("4", ""),
            "prefill_b8_tok_s": pp_b.get("8", ""),
            "prefill_speedup": e.get("pp8k_speedup", ""),
            "decode_b1_4k_tok_s": e.get("b1_4k_tok_s", ""),
            "decode_b1_tok_s": raw_b.get("1", ""),
            "decode_b2_tok_s": raw_b.get("2", ""),
            "decode_b4_tok_s": raw_b.get("4", ""),
            "decode_b8_tok_s": raw_b.get("8", ""),
            "unique_8gram_ratio": e.get("unique_8gram_ratio", ""),
            "chat_mtp_accept_rate": e.get("chat_mtp_accept_rate", ""),
            "chat_mtp_mean_accept_len": e.get("chat_mtp_mean_accept_len", ""),
            "chat_decode_tok_s": e.get("chat_decode_tok_s", ""),
            "raw_token_efficiency": e.get("raw_token_efficiency", ""),
            "token_efficiency": e.get("token_efficiency", ""),
            "eff_decode_b1_tok_s": eff_b.get("1", ""),
            "eff_decode_b2_tok_s": eff_b.get("2", ""),
            "eff_decode_b4_tok_s": eff_b.get("4", ""),
            "eff_decode_b8_tok_s": eff_b.get("8", ""),
            "decode_speedup_b1": e.get("speedup_b1", ""),
            "decode_speedup_b2": e.get("speedup_b2", ""),
            "decode_speedup_b4": e.get("speedup_b4", ""),
            "decode_speedup_vs_nomtp_b1": e.get("speedup_vs_nomtp_b1", ""),
            "decode_speedup_b8": e.get("speedup_b8", ""),
            "mtp_accept_rate": e.get("mtp_accept_rate", ""),
            "ear": e.get("ear_short", ""),
            "kld_raw": e.get("kld_short", ""),
            "kld_delta": e.get("delta_kld_short", ""),
            "ear_long": e.get("ear_long", ""),
            "kld_long": e.get("kld_long", ""),
            "long_ctx_acc": e.get("long_ctx_acc", ""),
            "long_ctx_16k": lc_len.get("16384", ""),
            "long_ctx_32k": lc_len.get("32768", ""),
            "long_ctx_57k": lc_len.get("57344", ""),
            "short_val_acc": e.get("val_acc", ""),
            "val_acc_retention": e.get("val_acc_retention", ""),
            "loop_rate": e.get("loop_rate", ""),
            "peak_vram_mib": e.get("peak_vram_mib", ""),
            "preemptions": e.get("preemptions", 0),
            "pareto_optimal": e.get("pareto_optimal", False),
        })
    return buf.getvalue()


def _is_port_open(host: str, port: int) -> bool:
    import socket

    bind_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((bind_host, int(port)), timeout=0.4):
            return True
    except OSError:
        return False


def _pick_free_port(host: str, preferred_port: int, *, max_scan: int = 40) -> int:
    """Return `preferred_port` if free, otherwise the next unbound TCP port so autotune never talks to a foreign server."""
    import socket

    bind_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    for cand in range(int(preferred_port), min(65535, int(preferred_port) + max_scan)):
        if _is_port_open(bind_host, cand):
            continue
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((bind_host, cand))
                return cand
        except OSError:
            continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((bind_host, 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 1200.0) -> tuple[bool, str | None]:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url}/health"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return False, f"Server exited early with code {rc}"
        try:
            with urllib.request.urlopen(health_url, timeout=3.0) as resp:
                if resp.status == 200:
                    return True, None
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    return False, f"Server health check timed out after {timeout_s:.0f}s"


def _stop_server(proc: subprocess.Popen, *, term_timeout_s: float = 20.0, kill_timeout_s: float = 30.0) -> None:
    if proc.poll() is not None:
        return
    if IS_WINDOWS:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=term_timeout_s,
            )
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=kill_timeout_s)
        except subprocess.TimeoutExpired:
            pass
        return
    pgid: int | None = None
    try:
        cand = os.getpgid(proc.pid)
        if cand == proc.pid:
            pgid = cand
    except (ProcessLookupError, PermissionError, OSError):
        pgid = None
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=term_timeout_s)
    except subprocess.TimeoutExpired:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=kill_timeout_s)
        except subprocess.TimeoutExpired:
            pass


def _scrape_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5.0) as resp:
            text = resp.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return out
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        key_raw, val_s = parts
        try:
            val = float(val_s)
        except ValueError:
            continue
        name = key_raw.split("{", 1)[0]
        if any(
            tok in name
            for tok in (
                "num_preemptions_total",
                "spec_decode_num_draft_tokens_total",
                "spec_decode_num_accepted_tokens_total",
                "spec_decode_num_drafts_total",
            )
        ):
            out[name] = out.get(name, 0.0) + val
    return out


def _query_gpu_used_mib(device: str = "0") -> float | None:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", device],
            capture_output=True, text=True, check=True, timeout=10,
        )
        vals = [float(x.strip()) for x in res.stdout.splitlines() if x.strip()]
        return max(vals) if vals else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _wait_for_vram_clear(device: str = "0", *, threshold_mib: float = 1500.0, timeout_s: float = 25.0) -> None:
    """Wait after stopping vLLM until CUDA context teardown frees GPU VRAM."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        used = _query_gpu_used_mib(device)
        if used is None or used <= threshold_mib:
            return
        time.sleep(1.5)


_BUILTIN_VAL_PROMPTS: tuple[str, ...] = (
    "Write a concise Python function `merge_intervals(intervals)` that merges overlapping [start, end] pairs and state its time complexity in one sentence.",
    "Solve step by step and give the final numeric answer: A train travels 180 km at 60 km/h and returns along the same route at 90 km/h. What is its average speed for the round trip?",
    "Briefly explain in 3 bullet points why quantized KV caches keep recent tokens and initial attention sink tokens in higher precision.",
    "Given an array of integers nums and target k, explain concisely whether a two-pointer scan works when nums can contain negative integers.",
    "Convert the decimal number 213 to binary and hexadecimal, showing one line of work for each.",
    "Return a valid JSON object with keys `language`, `stable_sort`, and `worst_case_complexity` describing Python's `sorted()`.",
    "Write a single SQL query that finds the top 3 customers by total order amount from tables `customers(id, name)` and `orders(id, customer_id, amount)`.",
    "In two sentences, explain the difference between tensor parallelism and pipeline parallelism for multi-GPU LLM inference.",
)


def _paired_token_efficiency_ci(
    base_counts: list[int],
    cand_counts: list[int],
    *,
    n_boot: int = 1000,
    seed: int = 1337,
) -> dict[str, Any] | None:
    """Paired bootstrap 95% CI on `sum(base_tokens) / sum(cand_tokens)` with strict penalty-only semantics."""
    import random

    pairs = [
        (int(b), int(c))
        for b, c in zip(base_counts, cand_counts)
        if int(b) > 0 and int(c) > 0
    ]
    n = len(pairs)
    if n < 2:
        return None
    sum_b = sum(b for b, _ in pairs)
    sum_c = sum(c for _, c in pairs)
    raw_eff = float(sum_b) / float(max(sum_c, 1))
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        sb = 0
        sc = 0
        for _j in range(n):
            b_t, c_t = pairs[rng.randrange(n)]
            sb += b_t
            sc += c_t
        boots.append(float(sb) / float(max(sc, 1)))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    sig_penalty = hi < 1.0
    penalized = min(1.0, raw_eff) if (sig_penalty or raw_eff < 0.90) else 1.0
    return {
        "raw_tok_eff": round(raw_eff, 4),
        "gated_tok_eff": round(penalized, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "significant": sig_penalty,
        "n": n,
    }


def _extract_top_logprobs_list(choice: dict[str, Any]) -> list[dict[str, float]]:
    lp_obj = choice.get("logprobs") or {}
    top = lp_obj.get("top_logprobs") or []
    out: list[dict[str, float]] = []
    for pos in top:
        if isinstance(pos, dict) and pos:
            out.append({str(k): float(v) for k, v in pos.items() if v is not None})
        else:
            out.append({})
    return out


def _paired_kl_and_ear(
    base_positions: list[dict[str, float]],
    cand_positions: list[dict[str, float]],
) -> tuple[float | None, float | None]:
    """Compute mean paired top-K KL divergence (base || cand) and Exact Argmax Agreement Rate."""
    n = min(len(base_positions), len(cand_positions))
    if n <= 0:
        return None, None
    kl_sum = 0.0
    ear_hits = 0
    valid = 0
    for b_map, c_map in zip(base_positions[:n], cand_positions[:n]):
        if not b_map or not c_map:
            continue
        b_top = max(b_map.items(), key=lambda kv: kv[1])[0]
        c_top = max(c_map.items(), key=lambda kv: kv[1])[0]
        if b_top == c_top:
            ear_hits += 1
        # Compute true Gibbs-inequality KL divergence D_KL(P_base || Q_cand) over base's
        # top-K support plus residual tail mass (vLLM returns full-vocab log-softmax logprobs).
        p_raw = {k: math.exp(min(0.0, float(v))) for k, v in b_map.items()}
        p_sum = sum(p_raw.values())
        if p_sum <= 1.0001 and p_sum > 0.0:
            p_rem = max(0.0, 1.0 - p_sum)
            c_vals = {k: math.exp(min(0.0, float(v))) for k, v in c_map.items()}
            c_floor = math.exp(min(0.0, min(c_map.values()) - 2.0))
            q_raw = {k: c_vals.get(k, c_floor) for k in b_map}
            q_sum = sum(q_raw.values())
            if p_rem > 1e-9:
                q_rem = max(1e-12, 1.0 - q_sum) if q_sum < 1.0 else max(1e-12, p_rem * 1e-3)
                p_norm = p_sum + p_rem
                q_norm = q_sum + q_rem
                kl = sum(
                    (p / p_norm) * math.log((p / p_norm) / max(1e-15, q_raw[k] / q_norm))
                    for k, p in p_raw.items()
                    if p > 0.0
                )
                kl += (p_rem / p_norm) * math.log((p_rem / p_norm) / max(1e-15, q_rem / q_norm))
            else:
                q_norm = max(q_sum, 1e-15)
                kl = sum(
                    (p / p_sum) * math.log((p / p_sum) / max(1e-15, q_raw[k] / q_norm))
                    for k, p in p_raw.items()
                    if p > 0.0
                )
        else:
            b_max = max(b_map.values())
            b_exp = {k: math.exp(v - b_max) for k, v in b_map.items()}
            b_z = sum(b_exp.values()) or 1.0
            c_floor = min(c_map.values()) - 2.0
            c_aligned = {k: c_map.get(k, c_floor) for k in b_map}
            c_max = max(c_aligned.values())
            c_exp = {k: math.exp(v - c_max) for k, v in c_aligned.items()}
            c_z = sum(c_exp.values()) or 1.0
            kl = sum(
                (b_exp[k] / b_z) * math.log((b_exp[k] / b_z) / max(1e-15, c_exp[k] / c_z))
                for k in b_map
                if b_exp[k] > 0.0
            )
        kl_sum += max(0.0, kl)
        valid += 1
    if valid == 0:
        return None, None
    return round(kl_sum / valid, 5), round(ear_hits / valid, 5)


def _unique_8gram_ratio(texts: list[str]) -> float | None:
    grams: list[tuple[str, ...]] = []
    for txt in texts:
        toks = txt.split()
        if len(toks) >= 8:
            grams.extend(tuple(toks[i : i + 8]) for i in range(len(toks) - 7))
    if not grams:
        return None
    return round(len(set(grams)) / len(grams), 4)


def _builtin_probe_benchmark(
    base_url: str,
    *,
    served_model: str,
    batches: list[int],
    prompt_tokens: int = 512,
    decode_tokens: int = 128,
    max_model_len: int | None = None,
    baseline_val: dict[str, Any] | None = None,
    is_baseline: bool = False,
) -> dict[str, Any]:
    """Self-contained zero-dependency OpenAI HTTP speed + paired ΔKL@10 / EAR@10 probe."""
    import concurrent.futures

    if max_model_len is not None and max_model_len > 0:
        # Clamp probe lengths cleanly for short-context models (e.g. 4k/8k) so requests never HTTP 400.
        prompt_tokens = min(int(prompt_tokens), max(128, int(max_model_len * 0.55)))
        decode_tokens = min(int(decode_tokens), max(64, int(max_model_len) - prompt_tokens - 128))
    val_max_tok = min(256, max(48, (int(max_model_len) // 4) if max_model_len else 256))

    prompt_unit = "Explain sparse attention, KV cache compression, and speculative decoding carefully. "
    prompt = prompt_unit * max(1, prompt_tokens // 14)

    def _post_completion(payload_dict: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/v1/completions",
            data=json.dumps(payload_dict).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_chat_completion(payload_dict: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload_dict).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _stream_completion(payload_dict: dict[str, Any], timeout_s: float = 300.0) -> tuple[int, float, float, float]:
        """Stream `/v1/completions` SSE to separate TTFT (prefill) from pure decode throughput."""
        body_payload = {
            **payload_dict,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            f"{base_url}/v1/completions",
            data=json.dumps(body_payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        t_start = time.monotonic()
        t_first: float | None = None
        comp_tokens = 0
        chunks_with_text = 0
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if not data_s or data_s == "[DONE]":
                    break
                try:
                    ev = json.loads(data_s)
                except ValueError:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    comp_tokens = int(usage["completion_tokens"])
                choices = ev.get("choices") or []
                if choices and (choices[0].get("text") or ""):
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks_with_text += 1
        t_end = time.monotonic()
        if comp_tokens <= 0:
            comp_tokens = max(chunks_with_text, int(payload_dict.get("max_tokens") or 1))
        if t_first is None:
            t_first = t_start
        return comp_tokens, t_start, t_first, t_end

    # Warmup long-prompt prefill + multi-token speculative decode + B=2 batched decode
    # BEFORE any timed probe so first-call Triton/CUDA JIT compilations (unified attention,
    # GDN delta-rule update, ConfGate rejection sampler) never fire mid-benchmark.
    try:
        _post_completion(
            {"model": served_model, "prompt": f"[warmup1] {prompt}", "max_tokens": 32, "temperature": 0.0, "ignore_eos": True},
            timeout_s=180.0,
        )
        warmup_short = prompt_unit * 18
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(
                    _post_completion,
                    {
                        "model": served_model,
                        "prompt": f"[warmup2_{i}] {warmup_short}",
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "ignore_eos": True,
                    },
                    180.0,
                )
                for i in range(2)
            ]
            for f in futs:
                f.result()
    except (urllib.error.URLError, TimeoutError, OSError):
        pass

    # 1) Prefill throughput probe (max_tokens=1 on long uncached prompt, steady-state of 2 runs)
    pp_tok_s: float | None = None
    pp_samples: list[float] = []
    for tag in ("pp_probe_a", "pp_probe_b"):
        try:
            t0 = time.monotonic()
            pp_body = _post_completion({
                "model": served_model,
                "prompt": f"[{tag} {time.monotonic_ns()}] {prompt}",
                "max_tokens": 1,
                "temperature": 0.0,
            })
            dt = max(time.monotonic() - t0, 1e-6)
            p_tok = int((pp_body.get("usage") or {}).get("prompt_tokens") or prompt_tokens)
            pp_samples.append(round(p_tok / dt, 1))
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
    if pp_samples:
        pp_tok_s = max(pp_samples)

    # 2) Pure batched decode throughput probe across B in batches (TTFT excluded via SSE!)
    def _one_req(idx: int) -> tuple[int, float, float, float]:
        req_payload = {
            "model": served_model,
            "prompt": f"[req {idx} {time.monotonic_ns()}] {prompt}",
            "max_tokens": decode_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
        }
        try:
            return _stream_completion(req_payload)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            t0 = time.monotonic()
            body = _post_completion(req_payload)
            t1 = time.monotonic()
            comp = int((body.get("usage") or {}).get("completion_tokens") or decode_tokens)
            return comp, t0, t0, t1

    batch_tok_s: dict[str, float] = {}
    batch_per_req_tok_s: dict[str, float] = {}
    for b in batches:
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=b) as pool:
                futs = [pool.submit(_one_req, i) for i in range(b)]
                results = [f.result() for f in futs]
            # Exclude prefill TTFT: measure pure decode span from first emitted token to last token.
            t_dec_start = min(r[2] for r in results)
            t_dec_end = max(r[3] for r in results)
            dec_wall = max(t_dec_end - t_dec_start, 1e-6)
            total_dec_toks = sum(max(1, r[0] - (1 if r[2] > r[1] else 0)) for r in results)
            batch_tok_s[str(b)] = round(total_dec_toks / dec_wall, 2)
            batch_per_req_tok_s[str(b)] = round(total_dec_toks / dec_wall / b, 2)
        except (urllib.error.URLError, TimeoutError, OSError):
            break

    # 3) Paired quality probe (exact teacher-forced ΔKL@10, EAR@10, paired Token Efficiency CI, 8-gram)
    # Prefer `/v1/chat/completions` so instruct models emit authentic EOS tokens instead of
    # hitting raw-completion max_tokens caps; fall back cleanly to `/v1/completions` for base models.
    val_gen_texts: list[str] = []
    val_prompt_tokens: list[int] = []
    val_total_tokens = 0
    use_chat_val = True
    for p_txt in _BUILTIN_VAL_PROMPTS:
        gen_text = ""
        comp_toks = 0
        if use_chat_val:
            try:
                body = _post_chat_completion({
                    "model": served_model,
                    "messages": [{"role": "user", "content": p_txt}],
                    "max_tokens": val_max_tok,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                ch = (body.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                gen_text = str(msg.get("content") or msg.get("reasoning_content") or "")
                comp_toks = int((body.get("usage") or {}).get("completion_tokens") or 0)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                use_chat_val = False
        if not use_chat_val:
            try:
                body = _post_completion({
                    "model": served_model,
                    "prompt": p_txt + "\n",
                    "max_tokens": val_max_tok,
                    "temperature": 0.0,
                })
                ch = (body.get("choices") or [{}])[0]
                gen_text = str(ch.get("text") or "")
                comp_toks = int((body.get("usage") or {}).get("completion_tokens") or 0)
            except (urllib.error.URLError, TimeoutError, OSError):
                gen_text = ""
                comp_toks = 0
        val_gen_texts.append(gen_text)
        val_prompt_tokens.append(comp_toks)
        val_total_tokens += comp_toks

    tok_eff_ci95: dict[str, Any] | None = None
    raw_tok_eff: float | None = None
    base_prompt_tokens = (baseline_val or {}).get("prompt_tokens")
    if isinstance(base_prompt_tokens, list) and len(base_prompt_tokens) == len(val_prompt_tokens):
        tok_eff_ci95 = _paired_token_efficiency_ci(base_prompt_tokens, val_prompt_tokens)
        if tok_eff_ci95 is not None:
            raw_tok_eff = tok_eff_ci95.get("raw_tok_eff")

    # Capture teacher-forced top-10 logprobs over baseline continuations (exact paired ΔKL@10 / EAR@10!)
    ref_continuations = (baseline_val or {}).get("continuations") or val_gen_texts
    tf_positions: list[dict[str, float]] = []
    for p_txt, c_txt in zip(_BUILTIN_VAL_PROMPTS, ref_continuations):
        if not c_txt:
            continue
        try:
            body = _post_completion({
                "model": served_model,
                "prompt": p_txt + "\n" + c_txt,
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": 10,
            })
            ch = (body.get("choices") or [{}])[0]
            pos = _extract_top_logprobs_list(ch)
            # Keep the last ~128 completion token positions for clean paired comparison
            tf_positions.extend(pos[-128:])
        except (urllib.error.URLError, TimeoutError, OSError):
            pass

    kld_short: float | None = None
    ear_short: float | None = None
    if is_baseline and baseline_val is None:
        kld_short = 0.0
        ear_short = 1.0
    elif baseline_val is not None and baseline_val.get("tf_positions") and tf_positions:
        kld_short, ear_short = _paired_kl_and_ear(baseline_val["tf_positions"], tf_positions)

    return {
        "batch_tok_s": batch_tok_s,
        "batch_per_req_tok_s": batch_per_req_tok_s,
        "pp8k_tok_s": pp_tok_s,
        "kld_short": kld_short,
        "ear_short": ear_short,
        "val_total_tokens": val_total_tokens if val_total_tokens > 0 else None,
        "raw_token_efficiency": raw_tok_eff,
        "token_efficiency_ci95": tok_eff_ci95,
        "unique_8gram_ratio": _unique_8gram_ratio(val_gen_texts),
        "val_bundle": {
            "continuations": ref_continuations,
            "tf_positions": tf_positions,
            "prompt_tokens": val_prompt_tokens,
        },
    }


def _find_external_scripts() -> tuple[Path | None, Path | None]:
    candidates: list[Path] = []
    env_dir = os.environ.get("KAILLM_AUTOTUNE_SCRIPTS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path(__file__).resolve().parents[1] / "scripts")
    for root in candidates:
        sm = root / "run_speed_matrix.py"
        fv = root / "run_fast_val.py"
        if sm.is_file() or fv.is_file():
            return (sm if sm.is_file() else None, fv if fv.is_file() else None)
    return None, None


_AVAIL_KV_GIB_RE = re.compile(r"Available KV cache memory:\s*([0-9]+(?:\.[0-9]+)?)\s*GiB", re.IGNORECASE)
_GPU_KV_TOKENS_RE = re.compile(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", re.IGNORECASE)


def _parse_kv_profile_from_log(log_text: str) -> tuple[float | None, int | None]:
    """Extract vLLM's empirically profiled `(available_kv_gib, gpu_kv_cache_tokens)` from an EngineCore log."""
    avail_gib: float | None = None
    kv_tokens: int | None = None
    for m in _AVAIL_KV_GIB_RE.finditer(log_text or ""):
        try:
            avail_gib = round(float(m.group(1)), 2)
        except ValueError:
            pass
    for m in _GPU_KV_TOKENS_RE.finditer(log_text or ""):
        try:
            kv_tokens = int(m.group(1).replace(",", ""))
        except ValueError:
            pass
    return avail_gib, kv_tokens


def _extract_log_root_error(log_text: str) -> str | None:
    """Pull the most informative root error line from a failed vLLM/kaiLLM server log."""
    lines = [ln.strip() for ln in (log_text or "").splitlines() if ln.strip()]
    priority_markers = (
        "fatal error:",
        "outofmemoryerror",
        "cuda error:",
        "validationerror:",
        "value error,",
        "valueerror:",
        "runtimeerror:",
        "modulenotfounderror:",
        "importerror:",
        "calledprocesserror:",
        "kaillm:",
    )
    for ln in reversed(lines):
        low = ln.lower()
        if any(m in low for m in priority_markers):
            return ln[:240]
    return None


def _extract_cli_opt(argv: list[str], opt: str) -> str | None:
    """Return the last value for `--opt val` or `--opt=val` in `argv`, or None."""
    val: str | None = None
    for idx, tok in enumerate(argv):
        if tok == opt and idx + 1 < len(argv):
            val = argv[idx + 1]
        elif tok.startswith(f"{opt}="):
            val = tok.split("=", 1)[1]
    return val


def run_autotune(
    model_arg: str,
    *,
    filename: str | None = None,
    revision: str = "main",
    ple: str | None = None,
    tokenizer: str | None = None,
    device: str = "0",
    host: str = "127.0.0.1",
    port: int = 8000,
    max_model_len: int = 73728,
    levels: list[int] | None = None,
    batches: list[int] | None = None,
    mode: str = "quick",
    fast_val_data: str | None = None,
    cache_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    force: bool = False,
    render_only: bool = False,
    dry_run: bool = False,
    capability: str | None = None,
    gpu_override: dict[str, Any] | None = None,
    target_batch: int = 1,
    extra_serve_args: list[str] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Execute or load an autotune campaign for `(model, GPU)` and return `(profile, cache_path)`."""
    resolved_model = resolve_model(model_arg, filename=filename, revision=revision, dry_run=dry_run)
    resolved_ple = resolve_ple(ple, revision=revision, dry_run=dry_run) if ple else None
    gpu = detect_gpu_profile(device=device, capability=capability if dry_run else None, gpu_override=gpu_override)
    model = detect_model_profile(resolved_model, ple=resolved_ple)
    host_ram_gib = detect_available_host_ram_gib()
    engram_pin_thresh = 110.0 if model.checkpoint_format == "humming" else 24.0
    engram_pin_rec = recommended_engram_pin(host_ram_gib, threshold_gib=engram_pin_thresh)
    cpath = profile_cache_path(gpu, model, cache_dir=cache_dir)

    if levels is not None:
        cand_levels = levels
    elif model.architecture == "qwen4exp":
        cand_levels = list(range(MIN_TRUST_ME_BRO_LEVEL, MAX_TRUST_ME_BRO_LEVEL + 1))
    else:
        cand_levels = [0, 1, 2, 3]
    cand_batches = batches if batches is not None else [1, 2, 4, 8]

    if render_only or (not force and not dry_run and cpath.is_file()):
        cached = load_profile(cpath)
        if cached is not None:
            annotate_pareto_and_derived(cached.get("levels") or [], target_batch=target_batch)
            cached["recommended_levels"] = compute_recommended_tiers(cached, target_batch=target_batch)
            return cached, cpath
        if render_only:
            raise FileNotFoundError(f"No cached autotune profile found at {cpath}")

    family = model.as_family()
    entries: list[dict[str, Any]] = []
    speed_script, val_script = _find_external_scripts()
    builtin_base_val: dict[str, Any] | None = None

    for lvl in cand_levels:
        spec = resolve_trust_me_bro(lvl, family=family, capability=gpu.compute_capability)
        extra_list = list(extra_serve_args or ())
        kv_override = _extract_cli_opt(extra_list, "--kv-cache-dtype")
        level_kv_arg: str | None = None
        if kv_override and kv_override.strip().lower() not in ("", "auto"):
            norm_kv = normalize_kv_mode(kv_override, capability=gpu.compute_capability)
            kv_fac = KV_MODE_MEMORY_FACTOR.get(norm_kv, 0.54 if norm_kv == "fp8" else spec.kv_bytes_factor)
            spec = replace(spec, kv_mode=norm_kv, kv_bytes_factor=kv_fac)
        feas = estimate_level_feasibility(
            spec, gpu, model, max_model_len=max_model_len, max_num_seqs=max(cand_batches)
        )
        # On tight-VRAM GPUs (e.g. 12 GiB RTX 3060), if Base (L0) bf16 KV does not fit max_model_len
        # on Qwen4, automatically fall back Base's KV mode to compressed QSA KV (tq4 / k8v4) so Base
        # can still establish a valid baseline instead of skipping as OOM.
        if (
            lvl == 0
            and not feas["feasible"]
            and model.architecture == "qwen4exp"
            and not kv_override
            and spec.kv_mode == "bf16"
        ):
            per_gpu_mib = gpu.free_memory_mib or gpu.total_memory_mib or 0
            fallback_modes = ("tq4",) if per_gpu_mib <= 12_800 else ("k8v4", "tq4")
            for cand_kv in fallback_modes:
                cand_spec = replace(
                    spec,
                    kv_mode=cand_kv,
                    kv_bytes_factor=KV_MODE_MEMORY_FACTOR.get(cand_kv, 0.365),
                )
                cand_feas = estimate_level_feasibility(
                    cand_spec, gpu, model, max_model_len=max_model_len, max_num_seqs=max(cand_batches)
                )
                if cand_feas["feasible"]:
                    spec = cand_spec
                    feas = cand_feas
                    level_kv_arg = cand_kv
                    break
        spec_dict = spec.to_dict()
        if "--dflash" in extra_list or any(a.startswith("--dflash=") for a in extra_list):
            spec_dict["spec_method"] = "dflash"
            if int(spec_dict.get("spec_tokens") or 0) > 7:
                spec_dict["spec_tokens"] = 7
        elif "--dspark" in extra_list or any(a.startswith("--dspark=") for a in extra_list):
            spec_dict["spec_method"] = "dspark"
            if int(spec_dict.get("spec_tokens") or 0) <= 0:
                spec_dict["spec_tokens"] = 6 if lvl >= 3 else 5
        if kv_override and kv_override.strip().lower() not in ("", "auto"):
            spec_dict["vllm_kv_cache_dtype"] = kv_override.strip()
        elif level_kv_arg is not None:
            spec_dict["vllm_kv_cache_dtype"] = level_kv_arg
        entry: dict[str, Any] = {
            "level": lvl,
            "name": spec.name,
            "label": spec.label,
            "risk_tier": spec.risk_tier,
            "spec": spec_dict,
            "spec_method": spec_dict.get("spec_method"),
            "feasibility": feas,
            "status": "planned" if dry_run else "pending",
            "error": None,
            "peak_vram_mib": None,
            "preemptions": 0,
            "pp8k_tok_s": None,
            "batch_tok_s": {},
            "batch_per_req_tok_s": {},
            "batch_effective_tok_s": {},
            "mtp_accept_rate": None,
            "mtp_mean_accept_len": None,
            "kld_short": None,
            "ear_short": None,
            "kld_long": None,
            "ear_long": None,
            "long_ctx_acc": None,
            "long_ctx_by_len": None,
            "long_ctx_by_family": None,
            "val_acc": None,
            "val_total_tokens": None,
            "val_acc_retention": None,
            "token_efficiency": 1.0,
            "loop_rate": None,
            "pareto_optimal": False,
        }
        if dry_run:
            entries.append(entry)
            continue

        if not feas["feasible"]:
            entry["status"] = "oom"
            entry["error"] = feas["reason"]
            print(f"[autotune] {_lvl_tag(lvl)} ({spec.name}): skipped (infeasible: {feas['reason']})", flush=True)
            entries.append(entry)
            continue

        # Launch isolated `kaillm serve` for this candidate level on a guaranteed-free port.
        # `-P` (Python 3.11+) + `PYTHONSAFEPATH=1` ensure running from a source checkout
        # never shadows the installed `kaillm/_runtime` package.
        run_port = _pick_free_port(host, port)
        if run_port != port:
            print(f"[autotune] port {port} is busy; using free port {run_port} for {_lvl_tag(lvl)}", flush=True)
        py_safe_flags = ["-P"] if sys.version_info >= (3, 11) else []

        def _build_serve_argv(ctx_len: int) -> list[str]:
            argv = [
                sys.executable, *py_safe_flags, "-m", "kaillm.cli", "serve", resolved_model,
                "--trust-me-bro", str(lvl),
                "--max-model-len", str(ctx_len),
                "--max-num-seqs", str(max(cand_batches)),
                "--host", host, "--port", str(run_port),
                "--device", device,
                "--served-model-name", "kaillm",
            ]
            if gpu.gpu_count > 1 and not any(
                a == "--pipeline-parallel-size"
                or a.startswith("--pipeline-parallel-size=")
                or a == "--tensor-parallel-size"
                or a.startswith("--tensor-parallel-size=")
                for a in (extra_serve_args or ())
            ):
                if model.architecture in ("qwen4exp", "inkling2_loop") or (
                    model.checkpoint_format != "itq" and (gpu.gpu_count & (gpu.gpu_count - 1)) == 0
                ):
                    argv.extend(["--tensor-parallel-size", str(gpu.gpu_count)])
                else:
                    argv.extend(["--pipeline-parallel-size", str(gpu.gpu_count)])
            if model.architecture in ("qwen4exp", "qwen35", "qwen35moe") and not any(
                a in ("--enable-prefix-caching", "--no-enable-prefix-caching") for a in (extra_serve_args or ())
            ):
                argv.append("--no-enable-prefix-caching")
            if resolved_ple:
                argv.extend(["--ple", resolved_ple])
            if tokenizer:
                argv.extend(["--tokenizer", tokenizer])
            if level_kv_arg is not None:
                argv.extend(["--kv-cache-dtype", level_kv_arg])
            if extra_serve_args:
                argv.extend(extra_serve_args)
            return argv

        print(f"[autotune] {_lvl_tag(lvl)} ({spec.name}): launching server...", flush=True)
        log_dir = Path(out_dir).expanduser() / "logs" if out_dir else default_cache_dir(cache_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{model.slug}_L{lvl}.log"
        base_url = f"http://{host}:{run_port}"

        child_env = dict(os.environ)
        child_env["PYTHONSAFEPATH"] = "1"
        child_env["KAILLM_NO_AUTO_ADJUST"] = "1"
        if model.architecture == "qwen4exp" and "KAILLM_QWEN4_ENGRAM_PIN" not in child_env:
            child_env["KAILLM_QWEN4_ENGRAM_PIN"] = engram_pin_rec

        max_attempts = 2 if lvl == 0 else 1
        for attempt_idx in range(max_attempts):
            serve_argv = _build_serve_argv(max_model_len)
            with open(log_path, "w", encoding="utf-8") as logf:
                popen_kwargs: dict[str, Any] = {
                    "stdout": logf,
                    "stderr": subprocess.STDOUT,
                    "env": child_env,
                }
                if IS_WINDOWS:
                    popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                else:
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(serve_argv, **popen_kwargs)
                try:
                    ok, err = _wait_for_health(base_url, proc)
                    if not ok:
                        logf.flush()
                        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2400:]
                        low_tail = tail.lower()
                        is_oom = any(
                            m in low_tail
                            for m in (
                                "out of memory",
                                "cuda error: out of memory",
                                "no available memory for the cache blocks",
                                "kv cache is needed",
                                "estimated maximum model length is",
                                "larger than the available kv cache memory",
                            )
                        )
                        if lvl == 0 and attempt_idx + 1 < max_attempts:
                            m_est = re.search(r"estimated maximum model length is (\d+)", tail, re.IGNORECASE)
                            if m_est:
                                est_max = int(m_est.group(1))
                                safe_ctx = max(4096, (int(est_max * 0.92) // 4096) * 4096)
                                if safe_ctx < max_model_len:
                                    print(
                                        f"[autotune] Base exceeded KV at {max_model_len}; auto-stepping context -> {safe_ctx} "
                                        f"(vLLM profiler max {est_max:,}) and retrying...",
                                        flush=True,
                                    )
                                    max_model_len = safe_ctx
                                    continue
                        entry["status"] = "oom" if is_oom else "failed"
                        root_exc = _extract_log_root_error(log_path.read_text(encoding="utf-8", errors="replace")[-8000:])
                        full_err = f"{err}: {root_exc}" if (root_exc and root_exc not in str(err or "")) else err
                        entry["error"] = full_err
                        print(f"[autotune] {_lvl_tag(lvl)} ({spec.name}): {entry['status']} ({full_err})", flush=True)
                        break

                    m_before = _scrape_metrics(base_url)
                    peak_vram = _query_gpu_used_mib(device) or 0.0

                    # Speed matrix measurement
                    if speed_script is not None:
                        speed_out = log_dir / f"{model.slug}_L{lvl}_speed.json"
                        sm_prompt = min(8192 if mode == "full" else 2048, max(256, max_model_len // 2))
                        sm_decode = min(65536 if mode == "full" else 512, max(64, max_model_len - sm_prompt - 256))
                        sm_cmd = [
                            sys.executable, str(speed_script),
                            "--base-url", base_url,
                            "--model", "kaillm",
                            "--batches", ",".join(map(str, cand_batches)),
                            "--prompt-tokens", str(sm_prompt),
                            "--decode-tokens", str(sm_decode),
                            "--out", str(speed_out),
                        ]
                        sm_res = subprocess.run(sm_cmd, capture_output=True, text=True)
                        if sm_res.returncode == 0 and speed_out.is_file():
                            sdata = json.loads(speed_out.read_text(encoding="utf-8"))
                            entry["batch_tok_s"] = sdata.get("batch_tok_s") or {}
                            entry["batch_per_req_tok_s"] = sdata.get("batch_per_req_tok_s") or {}
                            entry["pp8k_tok_s"] = sdata.get("pp8k_tok_s")
                            entry["batch_pp_tok_s"] = sdata.get("batch_pp_tok_s") or {}
                            entry["b1_4k_tok_s"] = sdata.get("b1_4k_tok_s")
                            entry["unique_8gram_ratio"] = sdata.get("unique_8gram_ratio")
                            batches_raw = sdata.get("batches") or {}
                            entry["batch_preemptions"] = {
                                str(bk): int(bv["preemptions"] or 0)
                                for bk, bv in batches_raw.items()
                                if isinstance(bv, dict) and "preemptions" in bv
                            }
                            entry["batch_status"] = {
                                str(bk): str(bv["status"])
                                for bk, bv in batches_raw.items()
                                if isinstance(bv, dict) and bv.get("status")
                            }
                            if sdata.get("peak_vram_mib"):
                                peak_vram = max(peak_vram, float(sdata["peak_vram_mib"]))
                        else:
                            entry["error"] = f"speed matrix failed: {sm_res.stderr[-300:]}"
                    else:
                        pdata = _builtin_probe_benchmark(
                            base_url,
                            served_model="kaillm",
                            batches=cand_batches,
                            prompt_tokens=4096 if mode == "full" else 1024,
                            decode_tokens=512 if mode == "full" else 192,
                            max_model_len=max_model_len,
                            baseline_val=builtin_base_val,
                            is_baseline=(lvl == 0),
                        )
                        entry["batch_tok_s"] = pdata["batch_tok_s"]
                        entry["batch_per_req_tok_s"] = pdata.get("batch_per_req_tok_s") or {}
                        entry["pp8k_tok_s"] = pdata["pp8k_tok_s"]
                        entry["kld_short"] = pdata.get("kld_short")
                        entry["ear_short"] = pdata.get("ear_short")
                        entry["val_total_tokens"] = pdata.get("val_total_tokens")
                        if pdata.get("raw_token_efficiency") is not None:
                            entry["raw_token_efficiency"] = pdata.get("raw_token_efficiency")
                        if pdata.get("token_efficiency_ci95") is not None:
                            entry["token_efficiency_ci95"] = pdata.get("token_efficiency_ci95")
                        entry["unique_8gram_ratio"] = pdata.get("unique_8gram_ratio")
                        if lvl == 0 and builtin_base_val is None and pdata.get("val_bundle"):
                            builtin_base_val = pdata["val_bundle"]

                    vram_after_speed = _query_gpu_used_mib(device) or 0.0
                    peak_vram = max(peak_vram, vram_after_speed)

                    # Stage 1 + Stage 2 fast validation
                    if val_script is not None:
                        val_out = log_dir / f"{model.slug}_L{lvl}_val.json"
                        l0_val = log_dir / f"{model.slug}_L0_val.json"
                        fv_cmd = [
                            sys.executable, str(val_script),
                            "--base-url", base_url,
                            "--model", "kaillm",
                            "--out", str(val_out),
                        ]
                        if fast_val_data:
                            fv_cmd.extend(["--data-dir", fast_val_data])
                        if lvl > 0 and l0_val.is_file():
                            fv_cmd.extend(["--baseline-json", str(l0_val)])
                        fv_res = subprocess.run(fv_cmd, capture_output=True, text=True)
                        if fv_res.returncode == 0 and val_out.is_file():
                            vdata = json.loads(val_out.read_text(encoding="utf-8"))
                            entry["kld_short"] = vdata.get("kld_short")
                            entry["ear_short"] = vdata.get("ear_short")
                            entry["kld_long"] = vdata.get("kld_long")
                            entry["ear_long"] = vdata.get("ear_long")
                            entry["long_ctx_acc"] = vdata.get("long_ctx_acc")
                            entry["long_ctx_by_len"] = vdata.get("long_ctx_by_len")
                            entry["long_ctx_by_family"] = vdata.get("long_ctx_by_family")
                            entry["val_acc"] = vdata.get("val_acc")
                            entry["val_total_tokens"] = vdata.get("val_total_tokens")
                            entry["raw_token_efficiency"] = vdata.get("raw_token_efficiency")
                            entry["token_efficiency"] = vdata.get("token_efficiency")
                            entry["token_efficiency_ci95"] = vdata.get("token_efficiency_ci95")
                            entry["chat_decode_tok_s"] = vdata.get("chat_decode_tok_s")
                            entry["chat_mtp_accept_rate"] = vdata.get("chat_mtp_accept_rate")
                            entry["chat_mtp_mean_accept_len"] = vdata.get("chat_mtp_mean_accept_len")
                            entry["loop_rate"] = vdata.get("loop_rate")

                    m_after = _scrape_metrics(base_url)
                    preempt_delta = 0
                    draft_tok_delta = 0.0
                    acc_tok_delta = 0.0
                    drafts_delta = 0.0
                    for k, v in m_after.items():
                        dv = max(0.0, v - m_before.get(k, 0.0))
                        if "num_preemptions_total" in k:
                            preempt_delta += int(round(dv))
                        elif "spec_decode_num_draft_tokens_total" in k:
                            draft_tok_delta += dv
                        elif "spec_decode_num_accepted_tokens_total" in k:
                            acc_tok_delta += dv
                        elif "spec_decode_num_drafts_total" in k:
                            drafts_delta += dv

                    entry["peak_vram_mib"] = round(peak_vram, 1) if peak_vram > 0 else None
                    entry["preemptions"] = preempt_delta
                    if draft_tok_delta > 0:
                        entry["mtp_accept_rate"] = round(acc_tok_delta / draft_tok_delta, 4)
                    if drafts_delta > 0:
                        entry["mtp_mean_accept_len"] = round(1.0 + acc_tok_delta / drafts_delta, 3)

                    # Detect mid-probe EngineCore crashes / CUDA OOM & record vLLM's empirical KV capacity.
                    logf.flush()
                    full_log = log_path.read_text(encoding="utf-8", errors="replace")
                    avail_kv_gib, gpu_kv_toks = _parse_kv_profile_from_log(full_log)
                    if avail_kv_gib is not None:
                        entry["available_kv_gib"] = avail_kv_gib
                    if gpu_kv_toks is not None:
                        entry["gpu_kv_cache_tokens"] = gpu_kv_toks
                    log_tail = full_log[-3000:].lower()
                    mid_oom = "out of memory" in log_tail or "outofmemoryerror" in log_tail
                    mid_dead = proc.poll() is not None or "enginedeaderror" in log_tail
                    if mid_oom:
                        entry["status"] = "oom"
                        entry["error"] = "CUDA out of memory during batched benchmark probe"
                    elif mid_dead:
                        entry["status"] = "failed"
                        entry["error"] = "EngineCore exited during benchmark probe"
                    elif preempt_delta > 0:
                        entry["status"] = "preemption"
                    elif entry["batch_tok_s"].get(str(cand_batches[0])):
                        entry["status"] = "ok"
                    else:
                        entry["status"] = "failed"
                        entry["error"] = entry.get("error") or "No batch throughput recorded"
                    print(
                        f"[autotune] {_lvl_tag(lvl)} ({spec.name}): status={entry['status']} "
                        f"B1={entry['batch_tok_s'].get('1')} tok/s PP={entry['pp8k_tok_s']} tok/s "
                        f"KLD={entry['kld_short']} EAR={entry['ear_short']} pre={preempt_delta}",
                        flush=True,
                    )
                    break
                finally:
                    _stop_server(proc)
                    _wait_for_vram_clear(device)
        entries.append(entry)

    annotate_pareto_and_derived(entries, target_batch=target_batch)
    profile: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "max_model_len": max_model_len,
        "batches": cand_batches,
        "gpu": gpu.to_dict(),
        "host": {
            "available_ram_gib": host_ram_gib,
            "recommended_engram_pin": engram_pin_rec,
        },
        "model": model.to_dict(),
        "levels": entries,
    }
    profile["recommended_levels"] = compute_recommended_tiers(profile, target_batch=target_batch)

    has_any_ok = any(e.get("status") == "ok" for e in entries)
    if not dry_run and has_any_ok:
        save_profile(profile, cpath)

    if out_dir:
        od = Path(out_dir).expanduser()
        od.mkdir(parents=True, exist_ok=True)
        save_profile(profile, od / f"{gpu.slug}__{model.slug}.json")
        (od / f"{gpu.slug}__{model.slug}_pareto.md").write_text(render_markdown_table(profile), encoding="utf-8")
        (od / f"{gpu.slug}__{model.slug}_pareto.csv").write_text(render_csv_table(profile), encoding="utf-8")

    return profile, cpath


def handle_serve_autotune(args: Any, forwarded: list[str]) -> int:
    """Entrypoint called by `kaillm serve --autotune [...]`; returns selected TMB level."""
    levels = parse_levels(getattr(args, "autotune_levels", None))
    profile, cpath = run_autotune(
        args.model,
        filename=getattr(args, "filename", None),
        revision=getattr(args, "revision", "main"),
        ple=getattr(args, "ple", None),
        tokenizer=getattr(args, "tokenizer", None),
        device=getattr(args, "device", None) or "0",
        host=getattr(args, "host", "127.0.0.1"),
        port=getattr(args, "port", 8000),
        max_model_len=getattr(args, "max_model_len", 8192),
        levels=levels,
        mode=getattr(args, "autotune_mode", "quick"),
        out_dir=getattr(args, "autotune_out", None),
        dry_run=bool(getattr(args, "dry_run", False)),
        capability=getattr(args, "compute_capability", None),
        extra_serve_args=forwarded,
    )
    print(render_markdown_table(profile))
    if not getattr(args, "dry_run", False):
        levels_out = list(profile.get("levels") or [])
        if levels_out and not any(e.get("status") in ("ok", "preemption") for e in levels_out):
            first_err = next((e.get("error") for e in levels_out if e.get("error")), "all candidate levels failed")
            raise RuntimeError(f"Auto-tune failed on every candidate level ({first_err}). Check logs under {cpath.parent / 'logs'}.")
    sel = select_best_level(
        profile,
        max_kld=getattr(args, "autotune_budget", None),
        min_ear=getattr(args, "autotune_min_ear", None),
    )
    print(f"kaiLLM autotune cache: {cpath}", file=sys.stderr)
    print(f"kaiLLM autotune selected: {sel['reason']}", file=sys.stderr)
    return int(sel["level"])


def run_autotune_cli(args: Any, forwarded: list[str]) -> int:
    """Entrypoint for `kaillm autotune <model> [...]`."""
    levels = parse_levels(getattr(args, "levels", "0-10"))
    batches = parse_batches(getattr(args, "batches", "1,2,4,8"))
    profile, cpath = run_autotune(
        args.model,
        filename=getattr(args, "filename", None),
        revision=getattr(args, "revision", "main"),
        ple=getattr(args, "ple", None),
        tokenizer=getattr(args, "tokenizer", None),
        device=getattr(args, "device", "0") or "0",
        host=getattr(args, "host", "127.0.0.1"),
        port=getattr(args, "port", 8000),
        max_model_len=getattr(args, "max_model_len", 73728),
        levels=levels,
        batches=batches,
        mode=getattr(args, "mode", "quick"),
        fast_val_data=getattr(args, "fast_val_data", None),
        cache_dir=getattr(args, "cache_dir", None),
        out_dir=getattr(args, "out", None),
        force=bool(getattr(args, "force", False)),
        render_only=bool(getattr(args, "render_only", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
        capability=getattr(args, "compute_capability", None),
        target_batch=int(getattr(args, "target_batch", 1) or 1),
        extra_serve_args=forwarded,
    )
    print(render_markdown_table(profile))
    levels_out = list(profile.get("levels") or [])
    all_failed = (
        not getattr(args, "dry_run", False)
        and not getattr(args, "render_only", False)
        and bool(levels_out)
        and not any(e.get("status") in ("ok", "preemption") for e in levels_out)
    )
    if all_failed:
        first_err = next((e.get("error") for e in levels_out if e.get("error")), "all candidate levels failed")
        print(
            f"ERROR: Auto-tune failed on all {len(levels_out)} candidate levels ({first_err}).\n"
            f"Inspect server logs in: {cpath.parent / 'logs'}",
            file=sys.stderr,
        )
        return 1
    sel = select_best_level(
        profile,
        max_kld=getattr(args, "budget", None),
        min_ear=getattr(args, "min_ear", None),
        min_acc_retention=getattr(args, "min_acc", None),
        target_batch=int(getattr(args, "target_batch", 1) or 1),
    )
    print(f"Profile cache: {cpath}")
    print(f"Selected level: {_lvl_tag(sel['level'])} ({sel['reason']})")

    if getattr(args, "apply", False) and not getattr(args, "dry_run", False):
        serve_argv = [
            "serve", args.model,
            "--trust-me-bro", str(sel["level"]),
            "--max-model-len", str(args.max_model_len),
            "--host", args.host, "--port", str(args.port),
            "--device", args.device,
        ]
        if args.filename:
            serve_argv.extend(["--filename", args.filename])
        if args.ple:
            serve_argv.extend(["--ple", args.ple])
        if args.tokenizer:
            serve_argv.extend(["--tokenizer", args.tokenizer])
        serve_argv.extend(forwarded)
        return cli.main(serve_argv)
    return 0
