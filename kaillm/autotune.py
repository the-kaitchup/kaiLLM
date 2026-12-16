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
from dataclasses import asdict, dataclass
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
from .models import resolve_model, resolve_ple
from .trust_me_bro import (
    DFLASH2_DEFAULT_MODEL,
    MAX_TRUST_ME_BRO_LEVEL,
    MIN_TRUST_ME_BRO_LEVEL,
    TrustMeBroLevelSpec,
    estimate_dflash_vram_bytes,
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
    """Detect available host RAM in GiB, respecting cgroup v2/v1 container limits."""
    candidates: list[float] = []
    # Check cgroup v2 first, then cgroup v1 (containers like Vast.ai often expose
    # host /proc/meminfo while enforcing a smaller cgroup RAM ceiling).
    for lim_p, cur_p in ((cgroup_v2_max, cgroup_v2_cur), (cgroup_v1_max, cgroup_v1_cur)):
        try:
            raw_lim = lim_p.read_text(encoding="utf-8").strip()
            if raw_lim.isdigit():
                lim_b = int(raw_lim)
                # Ignore kernel sentinel "unlimited" values (>= 1 PiB)
                if 0 < lim_b < (1 << 50):
                    cur_b = 0
                    if cur_p.is_file():
                        raw_cur = cur_p.read_text(encoding="utf-8").strip()
                        if raw_cur.isdigit():
                            cur_b = int(raw_cur)
                    candidates.append(max(0, lim_b - cur_b) / _GIB)
        except OSError:
            pass

    try:
        for line in proc_meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    candidates.append((int(parts[1]) * 1024) / _GIB)
                    break
    except OSError:
        pass

    return round(min(candidates), 2) if candidates else None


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
    return GPUProfile(
        name=name,
        compute_capability=cap,
        total_memory_mib=int(total_mib) if total_mib is not None else None,
        free_memory_mib=int(free_mib) if free_mib is not None else None,
        estimated_bandwidth_gbps=bw,
        supports_fp8=supports_fp8_capability(cap),
        supports_int8_tc=True,
        slug=_slugify(f"{name}_{cap_slug}"),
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

    total_bytes = (gpu.free_memory_mib or gpu.total_memory_mib) * _MIB
    weights_bytes = int(model.vram_weight_bytes * 1.08)
    # Runtime scratch + CUDA graphs + PyTorch allocator overhead
    overhead_bytes = int(1.8 * _GIB) if total_bytes <= 16 * _GIB else max(int(2.4 * _GIB), int(total_bytes * 0.075))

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
    gdn_slots_per_seq = 2 if eff_spec_k > 0 else 1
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
    """Build a diverse Phase 2B candidate pool (Base + geometrically escalated frontier up to >=10x)
    using the Phase 2B kernel env-var contract (#92/#95) for rapid empirical 10-level discovery."""
    is_humming = family.get("format") == "humming" or bool(family.get("humming"))
    has_mtp = int(family.get("mtp_layers", 1 if not is_humming else 0) or 0) > 0
    cap_t = tuple(int(p) for p in str(capability).split(".")) if capability and "." in str(capability) else (12, 0)
    has_fp8 = cap_t >= (8, 9)

    base_act = "none"
    fast_act = ("fp8_moe" if has_fp8 else "i8_moe") if is_humming else "i8_row"
    kv_8bit = "fp8" if has_fp8 else "k8v8"

    pool: list[dict[str, Any]] = []

    def _add(
        cid: str,
        label: str,
        *,
        act: str = fast_act,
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
            "KAILLM_QWEN4_KV_MODE": kv,
            "KAILLM_QWEN4_QSA_BUDGET": str(qsa_budget),
            "KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M": "16",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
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

    # 0. Base = Vanilla Lossless MTP K=3 + exact BF16 KV + exact activations (no MTP down-quant!)
    _add("base", "Base (Lossless MTP K=3 + BF16 KV)", act=base_act, kv="bf16", qsa_budget=2048, spec_tokens=3, env={})

    # Progressive MTP drafter tiers:
    #   - lossless_mtp: keeps full top_k=8 & QSA=1024 so lossless acceptance stays high (#129),
    #     while Q4_0 MoE + u4 lm_head halves draft latency at ~0% acceptance loss!
    #   - fast_mtp / tiny_mtp / nano_mtp: progressive shortlist (32k->16k u4/u3) & top_k=4->2->0 for lossy tiers!
    lossless_mtp = {
        "KAILLM_ACT_QUANT_MTP": "u4_fp8" if has_fp8 else "u4",
        "KAILLM_ACT_QUANT_MTP_MOE": "1",
        "KAILLM_QWEN4_MTP_MOE_QUANT": "q4_0",
        "KAILLM_QWEN4_MTP_DENSE_MODE": "sym4_i8",
        "KAILLM_QWEN4_MTP_MOE_TOPK": "8",
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "1024",
        "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u4",
    }
    fast_mtp = {
        **lossless_mtp,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "4",
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "256",
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "32768",
    }
    tiny_mtp = {
        **fast_mtp,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "2",
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "128",
        "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u4",
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "16384",
    }
    nano_mtp_u4 = {
        **tiny_mtp,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "1",  # 1.7 MB Q4_0 — avoids topk=0 pos-3 self-loop cliff (#134/#136)!
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "128",
        "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u4",
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "16384",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.5",
    }
    nano_mtp_u3 = {
        **nano_mtp_u4,
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "64",
        "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u3",
    }
    # Target weights are NEVER modified (weight quantization/shortlisting is strictly draft-only!).
    lmhead_u4 = {"KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M": "16"}
    lmhead_u3 = {"KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M": "16"}
    dense_fast = {"KAILLM_ACT_QUANT_DENSE_FP8": "prenorm" if has_fp8 else "off", "KAILLM_ACT_QUANT_DENSE_FP8_MIN_M": "16"}

    # Tier 1–3: Near-lossless to gentle (lossless verify: full MTP top_k=8 / QSA=1024 for max accept!)
    _add("p01_fast_mtp_kv8", "Lossless Q4 MTP K=4 + 8-bit KV + i8 Act", kv=kv_8bit, spec_tokens=4, env={**lossless_mtp, **dense_fast})
    _add("p02_fast_mtp_k8v4_lm4", "Lossless Q4 MTP K=5 + k8v4 + u4 lm_head", kv="k8v4", spec_tokens=5, env={**lossless_mtp, **lmhead_u4, **dense_fast})
    _add("p03_k4v2_qsa1024_k6", "Lossless Q4 MTP K=6 + k4v2 + QSA1024 + prob=0.15", kv="k4v2", qsa_budget=1024, spec_tokens=6, env={
        **lossless_mtp, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "6", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MOE_PROB_THRESH": "0.15", "KAILLM_QWEN4_MOE_MIN_K": "3",
    })

    # Tier 4–6: Medium (~2.0x - 4.0x over Base: dynamic MoE + mild/med lossy K=7..10 + GDN skip)
    _add("p04_k4v2_topk5_mild_k7", "Fast MTP K=7 + k4v2 + QSA512 + top_k=5 + mild lossy + hmm3", kv="k4v2", qsa_budget=512, spec_tokens=7, loop_breaker="hmm3", env={
        **fast_mtp, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "5", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MOE_PROB_THRESH": "0.18", "KAILLM_QWEN4_MOE_MIN_K": "3",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "0", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "1.8", "KAILLM_T2_SPEC_MAX_GAP": "1.8",
        "KAILLM_T2_SPEC_CONF_THR": "0.85", "KAILLM_T2_SPEC_TIGHT_GAP": "0.35",
        "KAILLM_T2_SPEC_GREEDY_GAP": "0.5",
    })
    _add("p05_tq25_topk4_skip6gdn_k8", "Tiny MTP K=8 + tq25 + QSA512 + top_k=4 + skip 6 GDN + med lossy", kv="tq25", qsa_budget=512, spec_tokens=8, loop_breaker="hmm3", env={
        **tiny_mtp, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MOE_PROB_THRESH": "0.22", "KAILLM_QWEN4_MOE_MIN_K": "2",
        "KAILLM_QWEN4_SKIP_GDN_LAYERS": "count:6",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "2.4", "KAILLM_T2_SPEC_MAX_GAP": "2.5",
        "KAILLM_T2_SPEC_CONF_THR": "0.86", "KAILLM_T2_SPEC_TIGHT_GAP": "0.45",
        "KAILLM_T2_SPEC_GREEDY_GAP": "1.0",
    })
    _add("p06_tq25_topk4_skip10gdn_k10", "Tiny MTP K=10 + tq25 + QSA384 + top_k=4 + skip 10 GDN + Q4 dense", kv="tq25", qsa_budget=384, spec_tokens=10, loop_breaker="hmm3", env={
        **tiny_mtp, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MOE_PROB_THRESH": "0.25", "KAILLM_QWEN4_MOE_MIN_K": "2",
        "KAILLM_QWEN4_SKIP_GDN_LAYERS": "count:10",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "3.0", "KAILLM_T2_SPEC_MAX_GAP": "3.2",
        "KAILLM_T2_SPEC_CONF_THR": "0.88", "KAILLM_T2_SPEC_TIGHT_GAP": "0.55",
        "KAILLM_T2_SPEC_GREEDY_GAP": "1.4",
    })

    # Tier 7–10: Aggressive to Ultra >=10x (u4 shortlist K=12..23 for B=8 KV fit & quality + K=31 ceiling!)
    _add("p07_nano_k12_skip12gdn_topk3", "Tiny u4-16k MTP K=12 + tq25 + QSA256 + top_k=3 + skip 12 GDN + aggr lossy", kv="tq25", qsa_budget=256, spec_tokens=12, loop_breaker="hmm3", env={
        **tiny_mtp, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "3", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MOE_PROB_THRESH": "0.25", "KAILLM_QWEN4_MOE_MIN_K": "2",
        "KAILLM_QWEN4_SKIP_GDN_LAYERS": "count:12",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "4.0", "KAILLM_T2_SPEC_MAX_GAP": "4.5",
        "KAILLM_T2_SPEC_CONF_THR": "0.90", "KAILLM_T2_SPEC_TIGHT_GAP": "0.60",
        "KAILLM_T2_SPEC_GREEDY_GAP": "1.5",
    })
    _add("p08_nano_k15_keep16_topk3_td", "Nano u4-16k MTP K=15 + tq25 + QSA256 + keep:16 layers + top_k=3 + trust-draft", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="strong", env={
        **nano_mtp_u4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.0",
        "KAILLM_QWEN4_MOE_TOPK": "3", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MOE_PROB_THRESH": "0.35", "KAILLM_QWEN4_MOE_MIN_K": "1",
        "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:16",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })
    _add("p09_nano_k19_keep10_topk2_td", "Nano u4-16k MTP K=19 + tq25 + QSA192 + keep:10 layers + top_k=2 + trust-draft", kv="tq25", qsa_budget=192, spec_tokens=19, loop_breaker="strong", env={
        **nano_mtp_u4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MOE_PROB_THRESH": "0.40", "KAILLM_QWEN4_MOE_MIN_K": "1",
        "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:10",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })
    _add("p10_nano_k23_keep6_topk2_td", "Ultra >=10x Nano u4-16k MTP K=23 + tq25 + QSA128 + keep:6 layers + FP32 GDN + trust-draft", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="strong", mamba_ssm_cache_dtype="auto", env={
        **nano_mtp_u4, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "1",
        "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:6",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })
    _add("p11_nano_k23_keep4_topk1_td", "Ultra >=12x Nano u3-16k MTP K=23 + tq25 + QSA96 + keep:4 layers + skip PLE + FP32 GDN", kv="tq25", qsa_budget=96, spec_tokens=23, loop_breaker="strong", mamba_ssm_cache_dtype="auto", env={
        **nano_mtp_u3, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "1", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "1",
        "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:4",
        "KAILLM_QWEN4_SKIP_PLE_ON_DECODE": "1",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })
    _add("p12_ultra_k31_keep4_topk1_td", "Ceiling >=15x Nano u3-16k MTP K=31 + tq25 + QSA64 + keep:4 layers + skip PLE + FP32 GDN", kv="tq25", qsa_budget=64, spec_tokens=31, loop_breaker="strong", mamba_ssm_cache_dtype="auto", env={
        **nano_mtp_u3, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "1", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "1",
        "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:4",
        "KAILLM_QWEN4_SKIP_PLE_ON_DECODE": "1",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })

    # Full-Depth High-K Sharp-MTP candidates (#148): keep ALL 40 target layers (in-distribution
    # layer-39 hidden states for blk.40!) + sharp Q4_0 MTP (top_k=4/8/2, u4-32k/16k) + 1-row
    # TRUST_FAST_VERIFY + fp16 GDN SSM -> targets 6x-11x B=1 & 15x-25x B=4/8 with high LongCtx!
    sharp_mtp_4 = {
        **lossless_mtp,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "4",
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "1024",
        "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u4",
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "32768",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.8",
    }
    sharp_mtp_8 = {
        **sharp_mtp_4,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "8",
    }
    sharp_mtp_2 = {
        **sharp_mtp_4,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "2",
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "512",
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "16384",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.0",
    }
    _add("p13_full40_k15_mtp4_td", "Full-40L Sharp MTP(k4,u4-32k) K=15 + tq25 + QSA256 + top_k=4 + fp16 GDN + trust-draft", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="float16", env={
        **sharp_mtp_4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })
    _add("p14_full40_k23_mtp4_td", "Full-40L Sharp MTP(k4,u4-32k) K=23 + tq25 + QSA256 + top_k=3 + fp16 GDN + trust-draft", kv="tq25", qsa_budget=256, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="float16", env={
        **sharp_mtp_4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "3", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })
    _add("p15_full40_k31_mtp2_td", "Full-40L Sharp MTP(k2,u4-16k) K=31 + tq25 + QSA128 + top_k=2 + fp16 GDN + trust-draft", kv="tq25", qsa_budget=128, spec_tokens=31, loop_breaker="strong", mamba_ssm_cache_dtype="float16", env={
        **sharp_mtp_2, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })
    _add("p16_full40_k23_mtp8_td", "Full-40L Max-Sharp MTP(k8,u4-32k) K=23 + tq25 + QSA256 + top_k=4 + fp16 GDN + trust-draft", kv="tq25", qsa_budget=256, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="float16", env={
        **sharp_mtp_8, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
    })

    # Nucleus-Verified High-K candidates (#152): real target verification inside top_p=0.95 nucleus
    # (`KAILLM_T2_LOSSY_ACCEPT_ALL=0`, `KAILLM_T2_SPEC_NO_BI_GUARD=1`, `KAILLM_T2_SPEC_EXACT_PERIOD=0`,
    # confidence-gated `CONF_THR` + `TIGHT_GAP` protecting factual/numeric tokens while accepting
    # plausible prose within `MAX_GAP` = 3/6/12 nats!).
    nuc_mtp_4 = {
        **lossless_mtp,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "4",
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "1024",
        "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u4",
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "32768",
    }
    nuc_mtp_2 = {
        **nuc_mtp_4,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "2",
        "KAILLM_QWEN4_MTP_QSA_BUDGET": "512",
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "16384",
    }
    _add("p17_nucleus_k15_tol3", "Nucleus-Verified K=15 (gap=3.0, tight=0.35@0.85) + skip GDN every:3 + top_k=4 + tq25", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="float16", env={
        **nuc_mtp_4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_SKIP_GDN_LAYERS": "every:3",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "3.0", "KAILLM_T2_SPEC_MAX_GAP": "3.0",
        "KAILLM_T2_SPEC_CONF_THR": "0.85", "KAILLM_T2_SPEC_TIGHT_GAP": "0.35",
        "KAILLM_T2_SPEC_GREEDY_GAP": "0.5",
    })
    _add("p18_nucleus_k23_tol6", "Nucleus-Verified K=23 (gap=6.0, tight=0.6@0.88) + skip GDN every:2 + top_k=3 + tq25", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="float16", env={
        **nuc_mtp_4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "3", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_SKIP_GDN_LAYERS": "every:2",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "6.0", "KAILLM_T2_SPEC_MAX_GAP": "6.0",
        "KAILLM_T2_SPEC_CONF_THR": "0.88", "KAILLM_T2_SPEC_TIGHT_GAP": "0.6",
        "KAILLM_T2_SPEC_GREEDY_GAP": "1.0",
    })
    _add("p19_nucleus_k31_tol12_skip20gdn", "Nucleus-Verified K=31 (gap=12.0, tight=1.2@0.92) + skip 20 GDN + top_k=2 + tq25", kv="tq25", qsa_budget=96, spec_tokens=31, loop_breaker="strong", mamba_ssm_cache_dtype="float16", env={
        **nuc_mtp_2, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_SKIP_GDN_LAYERS": "count:20",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "12.0", "KAILLM_T2_SPEC_MAX_GAP": "12.0",
        "KAILLM_T2_SPEC_CONF_THR": "0.92", "KAILLM_T2_SPEC_TIGHT_GAP": "1.2",
        "KAILLM_T2_SPEC_GREEDY_GAP": "1.8",
    })

    # Clean Full-40L FP32-SSM candidates (#168): NO SKIP_GDN_LAYERS, NO SKIP_DECODE_LAYERS,
    # NO MOE_PROB_THRESH, FP32 mamba_ssm_cache_dtype="auto" (preserves 18k+ FlashInfer prefill
    # AND Qwen4's 4-stream HyperConnection residual stream on decode!).
    clean_mtp_4_16k = {
        **nuc_mtp_4,
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "16384",
    }
    clean_mtp_1_16k = {
        **nuc_mtp_2,
        "KAILLM_QWEN4_MTP_MOE_TOPK": "1",
    }
    _add("p20_clean_k10_gap3_topk4", "Clean Full-40L K=10 (gap=3.0, tight=0.35@0.85) + top_k=4 + tq25 + QSA256 + FP32 SSM", kv="tq25", qsa_budget=256, spec_tokens=10, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "0", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "3.0", "KAILLM_T2_SPEC_MAX_GAP": "3.0",
        "KAILLM_T2_SPEC_CONF_THR": "0.85", "KAILLM_T2_SPEC_TIGHT_GAP": "0.35",
        "KAILLM_T2_SPEC_GREEDY_GAP": "0.6",
    })
    _add("p21_clean_k15_gap5_topk3", "Clean Full-40L K=15 (gap=5.0, tight=0.5@0.88) + top_k=3 + tq25 + QSA256 + FP32 SSM", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_4_16k, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "3", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "0", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "6.0", "KAILLM_T2_SPEC_MAX_GAP": "5.0",
        "KAILLM_T2_SPEC_CONF_THR": "0.88", "KAILLM_T2_SPEC_TIGHT_GAP": "0.5",
        "KAILLM_T2_SPEC_GREEDY_GAP": "1.0",
    })
    _add("p22_clean_k23_gap10_topk2", "Clean Full-40L K=23 (gap=10.0, tight=1.0@0.92) + top_k=2 + tq25 + QSA128 + FP32 SSM", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "0", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "12.0", "KAILLM_T2_SPEC_MAX_GAP": "10.0",
        "KAILLM_T2_SPEC_CONF_THR": "0.92", "KAILLM_T2_SPEC_TIGHT_GAP": "1.0",
        "KAILLM_T2_SPEC_GREEDY_GAP": "2.0",
    })
    _add("p23_full40_k15_rpen25_td", "Clean Full-40L K=15 + top_k=2 + tq25 + QSA128 + MTP(k2,rpen=2.5) + trust-draft", kv="tq25", qsa_budget=128, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.5",
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
    })
    _add("p24_full40_k23_rpen25_td", "Clean Full-40L K=23 + top_k=2 + tq25 + QSA128 + MTP(k1,rpen=2.5) + trust-draft", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_1_16k, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.5",
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
    })

    # Surgical middle/upper NO-GDN-SKIP candidates (#179): SKIP_MOE_LAYERS keeps ALL 40
    # GDN+QSA+HC+shared_expert intact while cutting routed-MoE GEMM bandwidth, and K=5/9/23
    # trust-draft sweeps target re-anchoring frequency cleanly across 2x-10x+!
    _add("p25_clean_k12_gap4_rpen13_skipmoe2", "Full-40L GDN/HC + SKIP_MOE every:2 + top_k=3 + K=12 (gap=4.0, rpen=1.25) + tq25", kv="tq25", qsa_budget=256, spec_tokens=12, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_4_16k, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_SKIP_MOE_LAYERS": "every:2",
        "KAILLM_QWEN4_MOE_TOPK": "3", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_BETA": "5.0", "KAILLM_T2_SPEC_MAX_GAP": "4.0",
        "KAILLM_T2_SPEC_CONF_THR": "0.88", "KAILLM_T2_SPEC_TIGHT_GAP": "0.5",
        "KAILLM_T2_SPEC_GREEDY_GAP": "0.8",
    })
    _add("p26_full40_k5_mtp4_rpen20_td", "Full-40L K=5 (re-anchor every 6 tok) + top_k=2 + tq25 + QSA256 + MTP(k4,u4-32k,rpen=2.0) + td", kv="tq25", qsa_budget=256, spec_tokens=5, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.0",
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
    })
    _add("p27_full40_k9_skipmoe2_rpen22_td", "Full-40L GDN/HC + SKIP_MOE every:2 + K=9 + top_k=2 + tq25 + QSA128 + MTP(k2,rpen=2.2) + td", kv="tq25", qsa_budget=128, spec_tokens=9, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.2",
        "KAILLM_QWEN4_SKIP_MOE_LAYERS": "every:2",
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
    })
    _add("p28_full40_k23_skipmoeall_rpen25_td", "Full-40L GDN/HC+shared + SKIP_MOE all + K=23 + tq25 + QSA128 + MTP(k1,u3-16k,rpen=2.5) + td", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_1_16k, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u3",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.5",
        "KAILLM_QWEN4_SKIP_MOE_LAYERS": "all",
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
    })

    # Confidence-Gated High-K + Direct-Shortlist candidates (#186/#187/#188):
    # Exact target_argmax whenever p_top1 >= CONF_THR (protects digits/vars/keys/tags),
    # wide nucleus-verified relaxation on uncertain phrasing, 15x faster direct shortlist
    # drafting, AND rock-solid Full-40L MOE_TOPK=4 backbone (85% LongCtx, zero MoE cliff!).
    _add("p29_confgate80_k15_topk4", "ConfGate(0.80, tight=0, gap=6) + Direct-Shortlist K=15 + Full-40L top_k=4 + tq25", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_4_16k, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.80", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "6.0", "KAILLM_T2_SPEC_GREEDY_GAP": "6.0",
        "KAILLM_T2_SPEC_BETA": "6.0",
    })
    _add("p30_confgate90_k15_topk4", "ConfGate(0.90, tight=0, gap=8) + Direct-Shortlist K=15 + Full-40L top_k=4 + tq25", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.90", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "8.0", "KAILLM_T2_SPEC_GREEDY_GAP": "8.0",
        "KAILLM_T2_SPEC_BETA": "8.0",
    })
    _add("p31_confgate95_k23_topk4", "ConfGate(0.95, tight=0, gap=10) + Direct-Shortlist K=23 + Full-40L top_k=4 + tq25", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.35",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.95", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "10.0", "KAILLM_T2_SPEC_GREEDY_GAP": "10.0",
        "KAILLM_T2_SPEC_BETA": "10.0",
    })
    _add("p32_confgate98_k23_skipmoe2", "ConfGate(0.98, tight=0, gap=12) + Direct-Shortlist K=23 + SKIP_MOE every:2 (top_k=4) + MTP(k1,u3-16k)", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_1_16k, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u3",
        "KAILLM_QWEN4_SKIP_MOE_LAYERS": "every:2",
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.5",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.98", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "12.0", "KAILLM_T2_SPEC_GREEDY_GAP": "12.0",
        "KAILLM_T2_SPEC_BETA": "12.0",
    })

    # Tight-Gap ConfGate sweet-spot candidates (#195): keep TIGHT_GAP=0.0 (100% exact on
    # confident digits/vars/tags) AND cap MAX_GAP=1.5..3.0 / GREEDY_GAP=0.8..2.0 so uncertain
    # tokens only accept plausible 10-30%-relative phrasing (never 0.25% garbage!) on the
    # 85%-LongCtx Full-40L MOE_TOPK=4 backbone (+ gentle every:4 MoE skip in p36).
    _add("p33_confgate75_gap15_k10_topk4", "Tight ConfGate(0.75, tight=0, gap=1.5/0.8) + Direct-Shortlist K=10 + Full-40L top_k=4 + tq25", kv="tq25", qsa_budget=256, spec_tokens=10, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_4, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.75", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "1.5", "KAILLM_T2_SPEC_GREEDY_GAP": "0.8",
        "KAILLM_T2_SPEC_BETA": "2.0",
    })
    _add("p34_confgate82_gap22_k15_topk4", "Tight ConfGate(0.82, tight=0, gap=2.2/1.4) + Direct-Shortlist K=15 + Full-40L top_k=4 + tq25", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_4_16k, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.82", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "2.2", "KAILLM_T2_SPEC_GREEDY_GAP": "1.4",
        "KAILLM_T2_SPEC_BETA": "3.0",
    })
    _add("p35_confgate88_gap30_k23_topk4", "Tight ConfGate(0.88, tight=0, gap=3.0/2.0) + Direct-Shortlist K=23 + Full-40L top_k=4 + tq25", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.88", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "3.0", "KAILLM_T2_SPEC_GREEDY_GAP": "2.0",
        "KAILLM_T2_SPEC_BETA": "4.0",
    })
    _add("p36_confgate90_gap30_k23_skipmoe4", "Tight ConfGate(0.90, tight=0, gap=3.0/2.0) + Direct-Shortlist K=23 + SKIP_MOE every:4 (top_k=4)", kv="tq25", qsa_budget=128, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u3, **dense_fast,
        "KAILLM_QWEN4_SKIP_MOE_LAYERS": "every:4",
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "256",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.90", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "3.0", "KAILLM_T2_SPEC_GREEDY_GAP": "2.0",
        "KAILLM_T2_SPEC_BETA": "4.0",
    })

    # Batch Expert Consolidation (KAILLM_QWEN4_MOE_BATCH_TOP_E) candidates (#204/#207):
    # Bounds unique active experts per layer across all M = B*(K+1) decode tokens (222 -> 8..32),
    # cutting MoE HBM reads 4x-29x while keeping ALL 40 layers, GDN, QSA, HC, shared_expert, and
    # per-token top_k=4..8 routing 100% intact across ITQ, GGUF, and Humming!
    _add("p37_lossless_k3_bte32", "Lossless MTP K=3 + k8v4 + Full-40L top_k=8 + BATCH_TOP_E=32 (consensus booster)", kv="k8v4", qsa_budget=2048, spec_tokens=3, loop_breaker="off", mamba_ssm_cache_dtype="auto", env={
        **lossless_mtp, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "8", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_BATCH_TOP_E": "32",
    })
    _add("p38_confgate82_k15_bte24", "ConfGate(0.82, gap=2.2/1.4) + K=15 + Full-40L top_k=4 + BATCH_TOP_E=24 + tq25", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_4_16k, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_BATCH_TOP_E": "24",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.82", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "2.2", "KAILLM_T2_SPEC_GREEDY_GAP": "1.4",
        "KAILLM_T2_SPEC_BETA": "3.0",
    })
    _add("p39_confgate85_k15_bte16", "ConfGate(0.85, gap=2.5/1.6) + K=15 + Full-40L top_k=4 + BATCH_TOP_E=16 + tq25", kv="tq25", qsa_budget=256, spec_tokens=15, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_4_16k, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_BATCH_TOP_E": "16",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.85", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "2.5", "KAILLM_T2_SPEC_GREEDY_GAP": "1.6",
        "KAILLM_T2_SPEC_BETA": "3.5",
    })
    _add("p40_confgate90_k23_bte12", "ConfGate(0.88, gap=2.5/1.6) + K=23 + Full-40L top_k=4 + BATCH_TOP_E=12 + QSA256 + u4 lmhead", kv="tq25", qsa_budget=256, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_BATCH_TOP_E": "12",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.25",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.88", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "2.5", "KAILLM_T2_SPEC_GREEDY_GAP": "1.6",
        "KAILLM_T2_SPEC_BETA": "4.0",
    })
    _add("p41_confgate92_k23_bte8", "ConfGate(0.90, gap=3.0/1.8) + K=23 + Full-40L top_k=4 + BATCH_TOP_E=8 + QSA256 + u4 lmhead", kv="tq25", qsa_budget=256, spec_tokens=23, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_BATCH_TOP_E": "8",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.35",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.90", "KAILLM_T2_SPEC_TIGHT_GAP": "0.0",
        "KAILLM_T2_SPEC_MAX_GAP": "3.0", "KAILLM_T2_SPEC_GREEDY_GAP": "1.8",
        "KAILLM_T2_SPEC_BETA": "5.0",
    })

    # Exact L3..L6 (2.0x -> 5.0x) geometric bridge candidates (#218):
    #   - p42/p43: optimal-K (K=8/11) + rpen=0 + TIGHT_GAP=0.35/0.60 + sharp MTP(k8/k4) + Full-40L top_k=4
    #   - p44/p45: keep:24/keep:20 + K=11/15 + FP32 GDN SSM + TRUST_FAST_VERIFY bridging cleanly into p08..p12!
    sweet_mtp_8_32k = {
        **lossless_mtp,
        "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "32768",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "0",
    }
    _add("p42_sweet_k8_gap25_topk4", "Sweet-Spot L3: ConfGate(0.88, tight=0.35, gap=2.5/1.2) + K=8 + sharp MTP(k8,u4-32k,rpen=0) + Full-40L top_k=4", kv="tq25", qsa_budget=256, spec_tokens=8, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **sweet_mtp_8_32k, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.88", "KAILLM_T2_SPEC_TIGHT_GAP": "0.35",
        "KAILLM_T2_SPEC_MAX_GAP": "2.5", "KAILLM_T2_SPEC_GREEDY_GAP": "1.2",
        "KAILLM_T2_SPEC_BETA": "3.0",
    })
    _add("p43_sweet_k11_gap35_bte48", "Sweet-Spot L4: ConfGate(0.92, tight=0.60, gap=3.5/1.6) + K=11 + BTE=48 + MTP(k4,u4-16k,rpen=0) + top_k=4", kv="tq25", qsa_budget=256, spec_tokens=11, loop_breaker="hmm3", mamba_ssm_cache_dtype="auto", env={
        **clean_mtp_4_16k, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "4", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MOE_BATCH_TOP_E": "48",
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "0",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": "0.92", "KAILLM_T2_SPEC_TIGHT_GAP": "0.60",
        "KAILLM_T2_SPEC_MAX_GAP": "3.5", "KAILLM_T2_SPEC_GREEDY_GAP": "1.6",
        "KAILLM_T2_SPEC_BETA": "5.0",
    })
    _add("p44_bridge_k11_keep24_topk3_td", "Bridge L5: keep:24 layers + K=11 + top_k=3 + tq25 + QSA256 + u4 lmhead + FP32 GDN + trust-draft", kv="tq25", qsa_budget=256, spec_tokens=11, loop_breaker="strong", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.5",
        "KAILLM_QWEN4_MOE_TOPK": "3", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:24",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
    })
    _add("p45_bridge_k15_keep20_topk2_td", "Bridge L6: keep:20 layers + K=15 + top_k=2 + tq25 + QSA128 + u4 lmhead + FP32 GDN + trust-draft", kv="tq25", qsa_budget=128, spec_tokens=15, loop_breaker="strong", mamba_ssm_cache_dtype="auto", env={
        **nuc_mtp_2, **lmhead_u4, **dense_fast,
        "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "2.5",
        "KAILLM_QWEN4_MOE_TOPK": "2", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:20",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
    })

    # Multi-Speculator candidates (#258/#259): DFlash2-W4A16 (parallel 5-layer dense block drafter,
    # 0.38 GiB, B=1..8 CGs, drops MTP's 11th QSA layer!) + zero-VRAM Triton ngram_gpu (lossless!).
    # Strictly zero target weight modification across all candidates!
    dflash_ref = os.environ.get("KAILLM_QWEN4_DFLASH_MODEL") or DFLASH2_DEFAULT_MODEL
    _add("df01_dflash_lossless_k7_k8v4", "DFlash2-W4A16 Exact Lossless K=7 + k8v4 + QSA1024 + Full-40L top_k=8", kv="k8v4", qsa_budget=1024, spec_tokens=7, spec_method="dflash", spec_model=dflash_ref, loop_breaker="off", mamba_ssm_cache_dtype="auto", env={
        **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "8", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_T2_LOSSY_SPEC": "0", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
    })
    _add("df02_dflash_confgate_k7_k4v2", "DFlash2-W4A16 Gentle ConfGate K=7 + PM-KVQ k4v2(edge k8v4) + QSA512 + top_k=6 + strong LB", kv="k4v2", qsa_budget=512, spec_tokens=7, spec_method="dflash", spec_model=dflash_ref, loop_breaker="strong", mamba_ssm_cache_dtype="auto", env={
        **dense_fast,
        "KAILLM_QWEN4_KV_EDGE_MODE": "k8v4",
        "KAILLM_QWEN4_MOE_TOPK": "6", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MTP_WAIT_PENALTY": "1.5",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "16",
        "KAILLM_T2_SPEC_PROTECT_STOP": "1",
        "KAILLM_T2_SPEC_CONF_THR": "0.80", "KAILLM_T2_SPEC_TIGHT_GAP": "0.15",
        "KAILLM_T2_SPEC_MAX_GAP": "1.25", "KAILLM_T2_SPEC_GREEDY_GAP": "0.35",
        "KAILLM_T2_SPEC_BETA": "1.8",
    })
    _add("df03_dflash_confgate_k7_pmkvq", "DFlash2-W4A16 Balanced ConfGate K=7 + PM-KVQ tq25(edge k4v2) + QSA256 + top_k=5 + strong LB", kv="tq25", qsa_budget=256, spec_tokens=7, spec_method="dflash", spec_model=dflash_ref, loop_breaker="strong", mamba_ssm_cache_dtype="auto", env={
        **dense_fast,
        "KAILLM_QWEN4_KV_EDGE_MODE": "k4v2",
        "KAILLM_QWEN4_MOE_TOPK": "5", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_MTP_WAIT_PENALTY": "1.5",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "0",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "12",
        "KAILLM_T2_SPEC_PROTECT_STOP": "1",
        "KAILLM_T2_SPEC_CONF_THR": "0.85", "KAILLM_T2_SPEC_TIGHT_GAP": "0.25",
        "KAILLM_T2_SPEC_MAX_GAP": "1.8", "KAILLM_T2_SPEC_GREEDY_GAP": "0.65",
        "KAILLM_T2_SPEC_BETA": "2.5",
    })
    _add("df04_dflash_trust_k7_keep30", "DFlash2-W4A16 Trust-Draft K=7 + keep:30 + PM-KVQ tq25(edge k4v2) + QSA256 + top_k=3 + strong LB", kv="tq25", qsa_budget=256, spec_tokens=7, spec_method="dflash", spec_model=dflash_ref, loop_breaker="strong", mamba_ssm_cache_dtype="auto", env={
        **dense_fast,
        "KAILLM_QWEN4_KV_EDGE_MODE": "k4v2",
        "KAILLM_QWEN4_MOE_TOPK": "3", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:30",
        "KAILLM_QWEN4_MTP_WAIT_PENALTY": "1.8",
        "KAILLM_T2_LOSSY_SPEC": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_PROTECT_STOP": "1",
    })
    _add("ng01_ngram_gpu_lossless_k5_k8v4", "NgramGPU (0 MB) Exact Lossless K=5 + k8v4 + QSA1024 + Full-40L top_k=8", kv="k8v4", qsa_budget=1024, spec_tokens=5, spec_method="ngram_gpu", loop_breaker="off", mamba_ssm_cache_dtype="auto", env={
        **dense_fast,
        "KAILLM_QWEN4_MOE_TOPK": "8", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        "KAILLM_T2_LOSSY_SPEC": "0", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
    })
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
    """Render clean Markdown Pareto tables with strictly one value per cell,
    plain English headers, and explicit Prefill vs Decode separation."""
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
    base_spec_desc = (
        f"Lossless MTP `K={base_k}` + `{base_kv}` KV"
        if base_k > 0
        else f"`{base_name}` (no MTP) + `{base_kv}` KV"
    )

    lines = [
        f"### {model.get('name', '?')} on {gpu.get('name', '?')} (`sm_{str(gpu.get('compute_capability', '?')).replace('.', '')}`)",
        "",
        f"- **Format**: `{model.get('checkpoint_format', '?')}`{wt_seg} | "
        f"**MTP**: `{model.get('has_mtp', False)}` | **Context**: `{profile.get('max_model_len', 73728)}` | **Mode**: `{profile.get('mode', '?')}`",
        f"- **Baseline (`Base`)**: {base_spec_desc}. Token Efficiency is strictly a penalty (`<= 1.000`): `Effective Decode = Raw Decode × Token Efficiency`, and all speedups and Pareto rankings use Effective Decode.",
        "",
        "#### Effective Decode Speed & Quality (8k-in / 64k-out, Token-Efficiency Penalized, tok/s)",
        "",
        "| Level | Profile | Status | Token Efficiency | Effective Decode B=1 | Effective Decode B=2 | Effective Decode B=4 | Effective Decode B=8 | Effective Speedup vs Base | Effective Speedup vs No-MTP | EAR (vs BF16) | KLD (vs Base) | Long KLD (vs Base) | LongCtx Acc | Short Val Acc | Pareto |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for e in entries:
        eff_b = e.get("batch_effective_tok_s") or {}
        b_st = e.get("batch_status") or {}

        def _fmt_eff_dec(b_key: str) -> str:
            st = b_st.get(b_key)
            if st in ("kv_exceeds_vram", "kv_oom_infeasible", "oom"):
                return "KV-OOM"
            val = eff_b.get(b_key)
            if val is None:
                val = _entry_batch_tok_s(e, int(b_key), effective=True)
            return _fmt_num(val) if val is not None else "-"

        ear_val = e.get("ear_short") if e.get("ear_short") is not None else _entry_ear(e)
        dkl_val = e.get("delta_kld_short") if e.get("delta_kld_short") is not None else e.get("kld_short")
        status_str = str(e.get("status", "?"))
        if status_str == "planned":
            feas = e.get("feasibility") or {}
            if feas.get("feasible") is False:
                status_str = "planned-oom"
            elif feas.get("max_feasible_batch"):
                status_str = f"planned-B{feas['max_feasible_batch']}"
        lines.append(
            f"| {_lvl_tag(int(e['level']))} | `{e['name']}` | {status_str} | "
            f"{_fmt_num(e.get('token_efficiency', 1.0), '.3f')} | "
            f"{_fmt_eff_dec('1')} | {_fmt_eff_dec('2')} | {_fmt_eff_dec('4')} | {_fmt_eff_dec('8')} | "
            f"{_fmt_num(e.get('speedup_b1'), '.2f', 'x')} | {_fmt_num(e.get('speedup_vs_nomtp_b1'), '.2f', 'x')} | "
            f"{_fmt_num(ear_val, '.4f')} | {_fmt_num(dkl_val, '.4f')} | "
            f"{_fmt_num(e.get('kld_long'), '.4f')} | {_fmt_num(e.get('long_ctx_acc'), '.3f')} | "
            f"{_fmt_num(e.get('val_acc'), '.3f')} | {'★' if e.get('pareto_optimal') else ''} |"
        )

    lines.extend([
        "",
        "#### Raw Decode, Prefill Speed, Runtime Health & Configuration (8k-in / 64k-out, tok/s)",
        "",
        "| Level | Raw Decode B=1 | Raw Decode B=2 | Raw Decode B=4 | Raw Decode B=8 | Prefill B=1 | Prefill B=2 | Prefill B=4 | Prefill B=8 | Prefill Speedup | Raw Token Efficiency | Chat Decode | Chat MTP Len | 8-Gram Diversity | VRAM GiB | Preemptions | Activation Quant | KV Cache | QSA Budget | MoE Top-K | Speculator | Spec Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|---:|",
    ])
    for e in entries:
        sp = e.get("spec") or {}
        raw_b = e.get("batch_tok_s") or {}
        pp_b = e.get("batch_pp_tok_s") or {}
        b_st = e.get("batch_status") or {}

        def _fmt_raw_dec(b_key: str) -> str:
            st = b_st.get(b_key)
            if st in ("kv_exceeds_vram", "kv_oom_infeasible", "oom"):
                return "KV-OOM"
            val = raw_b.get(b_key)
            return _fmt_num(val) if val is not None else "-"

        def _fmt_pp(b_key: str) -> str:
            st = b_st.get(b_key)
            if st in ("kv_exceeds_vram", "kv_oom_infeasible", "oom"):
                return "KV-OOM"
            val = pp_b.get(b_key) if pp_b.get(b_key) is not None else (e.get("pp8k_tok_s") if b_key == "1" else None)
            return _fmt_num(val, ".0f") if val is not None else "-"

        vram_gib = (float(e["peak_vram_mib"]) / 1024.0) if e.get("peak_vram_mib") is not None else None
        spec_toks = sp.get("spec_tokens")
        spec_method = e.get("spec_method") or sp.get("spec_method") or ("mtp" if (spec_toks and int(spec_toks) > 0) else "none")
        spec_lbl = speculator_display_name(spec_method, spec_toks)
        lines.append(
            f"| {_lvl_tag(int(e['level']))} | "
            f"{_fmt_raw_dec('1')} | {_fmt_raw_dec('2')} | {_fmt_raw_dec('4')} | {_fmt_raw_dec('8')} | "
            f"{_fmt_pp('1')} | {_fmt_pp('2')} | "
            f"{_fmt_pp('4')} | {_fmt_pp('8')} | "
            f"{_fmt_num(e.get('pp8k_speedup'), '.2f', 'x')} | "
            f"{_fmt_num(e.get('raw_token_efficiency', e.get('token_efficiency', 1.0)), '.3f')} | "
            f"{_fmt_num(e.get('chat_decode_tok_s'))} | {_fmt_num(e.get('chat_mtp_mean_accept_len'), '.2f')} | "
            f"{_fmt_num(e.get('unique_8gram_ratio'), '.2f')} | "
            f"{_fmt_num(vram_gib, '.2f')} | {int(e.get('preemptions') or 0)} | "
            f"`{sp.get('activation_quant', '-')}` | `{sp.get('kv_mode', '-')}` | "
            f"{sp.get('qsa_budget', '-')} | {sp.get('moe_topk', '-')} | "
            f"{spec_lbl} | {0 if not spec_toks else int(spec_toks)} |"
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


def _wait_for_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 720.0) -> tuple[bool, str | None]:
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


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=20.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        proc.wait(timeout=5.0)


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


def _builtin_probe_benchmark(
    base_url: str,
    *,
    served_model: str,
    batches: list[int],
    prompt_tokens: int = 512,
    decode_tokens: int = 128,
) -> dict[str, Any]:
    """Zero-dependency OpenAI HTTP fallback probe when external harness scripts aren't present."""
    import concurrent.futures

    prompt_unit = "Explain sparse attention, KV cache compression, and speculative decoding carefully. "
    prompt = prompt_unit * max(1, prompt_tokens // 14)

    def _one_req(idx: int) -> tuple[int, float]:
        payload = json.dumps({
            "model": served_model,
            "prompt": f"[req {idx}] {prompt}",
            "max_tokens": decode_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt = max(time.monotonic() - t0, 1e-6)
        usage = body.get("usage") or {}
        comp = int(usage.get("completion_tokens") or decode_tokens)
        return comp, dt

    batch_tok_s: dict[str, float] = {}
    for b in batches:
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=b) as pool:
            futs = [pool.submit(_one_req, i) for i in range(b)]
            results = [f.result() for f in futs]
        wall = max(time.monotonic() - t0, 1e-6)
        total_comp = sum(r[0] for r in results)
        batch_tok_s[str(b)] = round(total_comp / wall, 2)
    return {"batch_tok_s": batch_tok_s, "pp8k_tok_s": None}


def _find_external_scripts() -> tuple[Path | None, Path | None]:
    candidates = [
        Path("/home/ubuntu/kaillm-tmb10-runs/scripts"),
        Path(__file__).resolve().parents[1] / "scripts",
    ]
    for root in candidates:
        sm = root / "run_speed_matrix.py"
        fv = root / "run_fast_val.py"
        if sm.is_file() or fv.is_file():
            return (sm if sm.is_file() else None, fv if fv.is_file() else None)
    return None, None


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
    engram_pin_rec = recommended_engram_pin(host_ram_gib)
    cpath = profile_cache_path(gpu, model, cache_dir=cache_dir)

    cand_levels = levels if levels is not None else list(range(MIN_TRUST_ME_BRO_LEVEL, MAX_TRUST_ME_BRO_LEVEL + 1))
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

    for lvl in cand_levels:
        spec = resolve_trust_me_bro(lvl, family=family, capability=gpu.compute_capability)
        feas = estimate_level_feasibility(
            spec, gpu, model, max_model_len=max_model_len, max_num_seqs=max(cand_batches)
        )
        entry: dict[str, Any] = {
            "level": lvl,
            "name": spec.name,
            "label": spec.label,
            "risk_tier": spec.risk_tier,
            "spec": spec.to_dict(),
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
            entries.append(entry)
            continue

        # Launch isolated `kaillm serve` for this candidate level.
        serve_argv = [
            sys.executable, "-m", "kaillm.cli", "serve", resolved_model,
            "--trust-me-bro", str(lvl),
            "--max-model-len", str(max_model_len),
            "--max-num-seqs", str(max(cand_batches)),
            "--host", host, "--port", str(port),
            "--device", device,
            "--served-model-name", "kaillm",
        ]
        if resolved_ple:
            serve_argv.extend(["--ple", resolved_ple])
        if tokenizer:
            serve_argv.extend(["--tokenizer", tokenizer])
        if extra_serve_args:
            serve_argv.extend(extra_serve_args)

        log_dir = Path(out_dir).expanduser() / "logs" if out_dir else default_cache_dir(cache_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{model.slug}_L{lvl}.log"
        base_url = f"http://{host}:{port}"

        with open(log_path, "w", encoding="utf-8") as logf:
            child_env = dict(os.environ)
            if model.architecture == "qwen4exp" and "KAILLM_QWEN4_ENGRAM_PIN" not in child_env:
                child_env["KAILLM_QWEN4_ENGRAM_PIN"] = engram_pin_rec
            proc = subprocess.Popen(
                serve_argv,
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=child_env,
                start_new_session=True,
            )
            try:
                ok, err = _wait_for_health(base_url, proc)
                if not ok:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    is_oom = "out of memory" in tail.lower() or "cuda error: out of memory" in tail.lower()
                    entry["status"] = "oom" if is_oom else "failed"
                    entry["error"] = err
                    entries.append(entry)
                    continue

                m_before = _scrape_metrics(base_url)
                peak_vram = _query_gpu_used_mib(device) or 0.0

                # Speed matrix measurement
                if speed_script is not None:
                    speed_out = log_dir / f"{model.slug}_L{lvl}_speed.json"
                    sm_cmd = [
                        sys.executable, str(speed_script),
                        "--base-url", base_url,
                        "--model", "kaillm",
                        "--batches", ",".join(map(str, cand_batches)),
                        "--prompt-tokens", "8192" if mode == "full" else "2048",
                        "--decode-tokens", "65536" if mode == "full" else "512",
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
                        prompt_tokens=2048 if mode == "full" else 512,
                        decode_tokens=512 if mode == "full" else 128,
                    )
                    entry["batch_tok_s"] = pdata["batch_tok_s"]
                    entry["pp8k_tok_s"] = pdata["pp8k_tok_s"]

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
                entry["status"] = "preemption" if preempt_delta > 0 else ("ok" if entry["batch_tok_s"] else "failed")
            finally:
                _stop_server(proc)
                time.sleep(3.0)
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

    if not dry_run:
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
