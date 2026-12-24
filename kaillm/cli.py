"""Small serving interface; the numerical runtime is an assembled frozen payload."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

from . import __version__
from ._platform import IS_WINDOWS, available_host_ram_gib, exec_or_run
from .cuda_host_compiler import check_host_compiler
from .models import resolve_model, resolve_ple
from .trust_me_bro import (
    MAX_TRUST_ME_BRO_LEVEL,
    estimate_dflash_vram_bytes,
    estimate_qwen4_kv_factor,
    normalize_kv_mode,
    resolve_qwen4_level,
)

_MIB = 2**20
_GIB = 2**30
_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_GGUF_SPLIT = re.compile(r"^(?P<stem>.*)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


def _read_gguf_kv_header(path: Path) -> dict:
    """Read GGUF v2/v3 scalar and small numeric/bool array metadata (no tensor data)."""
    try:
        with open(path, "rb", buffering=1 << 18) as stream:
            if stream.read(4) != b"GGUF":
                return {}
            version = struct.unpack("<I", stream.read(4))[0]
            if version not in (2, 3):
                return {}
            _tensors, count = struct.unpack("<QQ", stream.read(16))

            def read_u64():
                return struct.unpack("<Q", stream.read(8))[0]

            def read_str():
                return stream.read(read_u64()).decode("utf-8", "replace")

            metadata = {}
            for _ in range(count):
                key = read_str()
                kind = struct.unpack("<I", stream.read(4))[0]
                if kind == 8:
                    metadata[key] = read_str()
                elif kind == 9:
                    item, length = struct.unpack("<IQ", stream.read(12))
                    if item == 8:
                        for _ in range(length):
                            stream.seek(read_u64(), 1)
                    elif item in _GGUF_SCALARS:
                        fmt = _GGUF_SCALARS[item]
                        elem_size = struct.calcsize("<" + fmt)
                        if length <= 256:
                            metadata[key] = list(struct.unpack("<" + fmt * length, stream.read(length * elem_size)))
                        else:
                            stream.seek(length * elem_size, 1)
                    else:
                        return metadata
                elif kind in _GGUF_SCALARS:
                    fmt = _GGUF_SCALARS[kind]
                    metadata[key] = struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]
                else:
                    return metadata
            return metadata
    except (OSError, struct.error, ValueError):
        return {}


def _gguf_shards(path: Path) -> list[Path]:
    match = _GGUF_SPLIT.match(path.name)
    if match is None:
        return [path]
    count = int(match["count"])
    return [path.with_name(f"{match['stem']}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def _gguf_has_nextn_tensors(path: Path) -> bool | None:
    """Return True if any GGUF shard contains `.nextn.` MTP tensors, False if none, None if header has 0 tensors."""
    saw_any_tensors = False
    for shard in _gguf_shards(path):
        if not shard.is_file():
            continue
        try:
            with open(shard, "rb", buffering=1 << 18) as stream:
                if stream.read(4) != b"GGUF":
                    continue
                if struct.unpack("<I", stream.read(4))[0] not in (2, 3):
                    continue
                ntensors, nkv = struct.unpack("<QQ", stream.read(16))
                if ntensors == 0:
                    continue
                saw_any_tensors = True

                def read_u64():
                    return struct.unpack("<Q", stream.read(8))[0]

                for _ in range(nkv):
                    stream.seek(read_u64(), 1)
                    kind = struct.unpack("<I", stream.read(4))[0]
                    if kind == 8:
                        stream.seek(read_u64(), 1)
                    elif kind == 9:
                        item, length = struct.unpack("<IQ", stream.read(12))
                        if item == 8:
                            for _ in range(length):
                                stream.seek(read_u64(), 1)
                        elif item in _GGUF_SCALARS:
                            stream.seek(length * struct.calcsize("<" + _GGUF_SCALARS[item]), 1)
                        else:
                            return None
                    elif kind in _GGUF_SCALARS:
                        stream.seek(struct.calcsize("<" + _GGUF_SCALARS[kind]), 1)
                    else:
                        return None
                for _ in range(ntensors):
                    name = stream.read(read_u64()).decode("utf-8", "replace")
                    if ".nextn." in name:
                        return True
                    ndims = struct.unpack("<I", stream.read(4))[0]
                    stream.seek(ndims * 8 + 4 + 8, 1)
        except (OSError, struct.error, ValueError):
            continue
    return False if saw_any_tensors else None


def _is_host_engram_only_shard(path: Path) -> bool:
    """Return True if a GGUF shard stores only the zero-VRAM host-mmap PLE table."""
    try:
        with open(path, "rb", buffering=1 << 18) as stream:
            if stream.read(4) != b"GGUF":
                return False
            if struct.unpack("<I", stream.read(4))[0] not in (2, 3):
                return False
            ntensors, nkv = struct.unpack("<QQ", stream.read(16))
            if ntensors != 1:
                return False

            def read_u64():
                return struct.unpack("<Q", stream.read(8))[0]

            for _ in range(nkv):
                stream.seek(read_u64(), 1)
                kind = struct.unpack("<I", stream.read(4))[0]
                if kind == 8:
                    stream.seek(read_u64(), 1)
                elif kind == 9:
                    item, length = struct.unpack("<IQ", stream.read(12))
                    if item == 8:
                        for _ in range(length):
                            stream.seek(read_u64(), 1)
                    elif item in _GGUF_SCALARS:
                        stream.seek(length * struct.calcsize("<" + _GGUF_SCALARS[item]), 1)
                    else:
                        return False
                elif kind in _GGUF_SCALARS:
                    stream.seek(struct.calcsize("<" + _GGUF_SCALARS[kind]), 1)
                else:
                    return False
            name = stream.read(read_u64()).decode("utf-8", "replace")
            return name == "per_layer_token_embd.weight"
    except (OSError, struct.error, ValueError):
        return False


def _find_qwen4_mmproj(model_path: Path, hidden_size: int | None = None) -> Path | None:
    """Locate an adjacent compatible Qwen3-VL mmproj GGUF for auto-KV weight sizing."""
    override = os.environ.get("KAILLM_QWEN4_MMPROJ", "").strip()
    if override:
        if override.lower() in ("0", "false", "no", "off", "none"):
            return None
        cand = Path(override).expanduser()
        return cand if cand.is_file() else None
    seen_dirs: set[Path] = set()
    for directory in (model_path.parent, model_path.parent.parent):
        resolved_dir = directory.resolve()
        if resolved_dir in seen_dirs:
            continue
        seen_dirs.add(resolved_dir)
        for cand in sorted(directory.glob("*mmproj*.gguf")):
            if not cand.is_file():
                continue
            md = _read_gguf_kv_header(cand)
            if md.get("general.type") != "mmproj":
                continue
            if not str(md.get("clip.projector_type") or "").startswith("qwen3vl"):
                continue
            proj_dim = md.get("clip.vision.projection_dim")
            if hidden_size is not None and proj_dim is not None and int(proj_dim) != int(hidden_size):
                continue
            return cand
    return None


def _gguf_token_embd_bytes(path: Path) -> int:
    """Return raw byte size of `token_embd.weight` from GGUF header (0 if absent)."""
    try:
        with open(path, "rb", buffering=1 << 18) as stream:
            if stream.read(4) != b"GGUF" or struct.unpack("<I", stream.read(4))[0] not in (2, 3):
                return 0
            ntensors, nkv = struct.unpack("<QQ", stream.read(16))

            def read_u64():
                return struct.unpack("<Q", stream.read(8))[0]

            for _ in range(nkv):
                stream.seek(read_u64(), 1)
                kind = struct.unpack("<I", stream.read(4))[0]
                if kind == 8:
                    stream.seek(read_u64(), 1)
                elif kind == 9:
                    item, length = struct.unpack("<IQ", stream.read(12))
                    if item == 8:
                        for _ in range(length):
                            stream.seek(read_u64(), 1)
                    elif item in _GGUF_SCALARS:
                        stream.seek(length * struct.calcsize("<" + _GGUF_SCALARS[item]), 1)
                    else:
                        return 0
                elif kind in _GGUF_SCALARS:
                    stream.seek(struct.calcsize("<" + _GGUF_SCALARS[kind]), 1)
                else:
                    return 0
            for _ in range(ntensors):
                name = stream.read(read_u64()).decode("utf-8", "replace")
                ndims = struct.unpack("<I", stream.read(4))[0]
                dims = struct.unpack(f"<{ndims}Q", stream.read(8 * ndims))
                qtype_id, _rel = struct.unpack("<IQ", stream.read(12))
                if name == "token_embd.weight":
                    # BF16=30, F16=1 -> 2 bytes/elem; F32=0 -> 4 bytes/elem
                    elem_bytes = 2 if qtype_id in (1, 30) else (4 if qtype_id == 0 else 0)
                    if elem_bytes:
                        n = 1
                        for d in dims:
                            n *= int(d)
                        return n * elem_bytes
                    return 0
    except (OSError, struct.error, ValueError):
        return 0
    return 0


def _gguf_vram_weight_bytes(
    model_path: Path,
    arch: str | None,
    *,
    hidden_size: int | None = None,
    language_model_only: bool = False,
) -> int:
    total = 0
    for shard in _gguf_shards(model_path):
        if not shard.is_file():
            continue
        if arch in ("qwen4exp", "deepseek41") and _is_host_engram_only_shard(shard):
            continue
        shard_bytes = shard.stat().st_size
        if arch == "deepseek41":
            # DeepSeek-V4.1 pins original BF16 token_embd.weight on CPU (excluded from GPU VRAM).
            shard_bytes = max(0, shard_bytes - _gguf_token_embd_bytes(shard))
        total += shard_bytes
    if arch == "qwen4exp" and not language_model_only:
        mmproj = _find_qwen4_mmproj(model_path, hidden_size=hidden_size)
        if mmproj is not None and mmproj.is_file():
            total += mmproj.stat().st_size
    return total


def _first_int(metadata: dict, key: str, default: int = 0) -> int:
    value = metadata.get(key)
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return int(value[0]) if value else default
    return int(value)


def _flag_value(forwarded: list[str], name: str) -> str | None:
    prefix = name + "="
    for i, item in enumerate(forwarded):
        if item == name and i + 1 < len(forwarded):
            return forwarded[i + 1]
        if item.startswith(prefix):
            return item[len(prefix):]
    return None


def _has_flag(forwarded: list[str], name: str) -> bool:
    prefix = name + "="
    return any(item == name or item.startswith(prefix) for item in forwarded)


def _consensus_streams(forwarded: list[str]) -> int:
    """Return requested --consensus stream count from forwarded flags (0 if disabled or auto-unresolved)."""
    for i, item in enumerate(forwarded):
        if item == "--consensus":
            if i + 1 < len(forwarded):
                nxt = forwarded[i + 1].strip().lower()
                if nxt.isdigit():
                    return int(nxt)
                if nxt == "auto":
                    return 0
            return 5
        if item.startswith("--consensus="):
            raw = item.split("=", 1)[1].strip().lower()
            if raw.isdigit():
                return int(raw)
            if raw == "auto":
                return 0
    return 0


def _has_consensus_auto(forwarded: list[str]) -> bool:
    for i, item in enumerate(forwarded):
        if item == "--consensus" and i + 1 < len(forwarded) and forwarded[i + 1].strip().lower() == "auto":
            return True
        if item.startswith("--consensus=") and item.split("=", 1)[1].strip().lower() == "auto":
            return True
    return False


def _replace_consensus_arg(forwarded: list[str], n: int) -> list[str]:
    """Replace `--consensus auto` with `--consensus <N>` (or strip it when N <= 1)."""
    out: list[str] = []
    i = 0
    while i < len(forwarded):
        item = forwarded[i]
        if item == "--consensus" and i + 1 < len(forwarded) and forwarded[i + 1].strip().lower() == "auto":
            if n >= 2:
                out.extend(["--consensus", str(n)])
            i += 2
            continue
        if item.startswith("--consensus=") and item.split("=", 1)[1].strip().lower() == "auto":
            if n >= 2:
                out.extend(["--consensus", str(n)])
            i += 1
            continue
        out.append(item)
        i += 1
    return out


def compute_auto_consensus_n(
    kv_bytes: int,
    kv_bytes_per_token: float | None,
    max_model_len: int,
    *,
    architecture: str | None = None,
    fixed_kv_bytes: int = 384 * _MIB,
) -> tuple[int, int]:
    """Choose consensus stream count N in [1..5] from available KV cache memory.

    Returns ``(n_streams, estimated_kv_tokens)``. ``n_streams == 1`` means available KV
    headroom is too tight for multi-stream consensus and consensus should be disabled.
    """
    usable_kv = max(0, int(kv_bytes) - int(fixed_kv_bytes))
    if kv_bytes_per_token and kv_bytes_per_token > 0:
        est_kv_tokens = int(usable_kv // kv_bytes_per_token)
    else:
        est_kv_tokens = int(usable_kv // 32768)

    if kv_bytes < _GIB or est_kv_tokens < 48_000:
        # Allow small-context models (e.g., LFM3 at 32k) when KV holds >= 2x full context.
        if max_model_len <= 32768 and kv_bytes >= _GIB and est_kv_tokens >= int(2.0 * max_model_len):
            pass
        else:
            return 1, est_kv_tokens

    if max_model_len <= 65536:
        ratio = est_kv_tokens / max(float(max_model_len), 1.0)
        if ratio >= 6.0 and kv_bytes >= 3 * _GIB:
            n = 5
        elif ratio >= 4.0 and kv_bytes >= 2 * _GIB:
            n = 4
        elif ratio >= 2.5 and kv_bytes >= int(1.5 * _GIB):
            n = 3
        elif ratio >= 1.5 and kv_bytes >= _GIB:
            n = 2
        else:
            n = 1
    else:
        if est_kv_tokens >= 900_000 and kv_bytes >= 8 * _GIB:
            n = 5
        elif est_kv_tokens >= 500_000 and kv_bytes >= int(4.5 * _GIB):
            n = 4
        elif est_kv_tokens >= 200_000 and kv_bytes >= 2 * _GIB:
            n = 3
        elif est_kv_tokens >= 64_000 and kv_bytes >= _GIB:
            n = 2
        else:
            n = 1

    # Guard per-stream recurrent state on Qwen4 (single-slot FP32 GDN ~300 MiB/seq).
    if architecture == "qwen4exp" and n > 2:
        max_by_gdn = max(2, int((kv_bytes * 0.45) // (300 * _MIB)))
        n = min(n, max_by_gdn)
    return max(1, min(5, n)), est_kv_tokens


def _align_up(value: int, step: int) -> int:
    return ((value + step - 1) // step) * step


def _align_down(value: int, step: int) -> int:
    return (value // step) * step


def _estimate_kv_bytes(path: Path, max_model_len: int, *, has_dspark: bool = False) -> tuple[int, int] | None:
    """Estimate (minimum, target) BF16 KV cache bytes for max_model_len from GGUF header metadata."""
    md = _read_gguf_kv_header(path)
    arch = md.get("general.architecture")
    if not arch:
        return None
    fixed = (384 if has_dspark else 256) * _MIB
    if arch in ("inkling2_loop", "inkling2"):
        hkv = _first_int(md, f"{arch}.attention.head_count_kv", 4)
        hd = _first_int(md, f"{arch}.attention.key_length", 128)
        pattern = md.get(f"{arch}.attention.sliding_window_pattern")
        if arch == "inkling2_loop":
            n_phys = _first_int(md, f"{arch}.block_count", 24)
            start = _first_int(md, f"{arch}.loop.start", 0)
            end = _first_int(md, f"{arch}.loop.end", 0)
            passes = _first_int(md, f"{arch}.loop.count", 1)
            if 0 <= start < end <= n_phys and passes >= 1:
                visits = list(range(start)) + list(range(start, end)) * passes + list(range(end, n_phys))
            else:
                visits = list(range(n_phys))
            if isinstance(pattern, list) and len(pattern) >= n_phys:
                n_full = sum(1 for v in visits if not bool(pattern[v]))
            else:
                n_full = max(1, len(visits) // 4)
        else:
            n_logical = _first_int(md, f"{arch}.block_count", 48)
            if isinstance(pattern, list) and len(pattern) == n_logical:
                n_full = sum(1 for x in pattern if not bool(x))
            else:
                n_full = max(1, n_logical // 4)
        # Inkling's vLLM hybrid KV pool unifies full-attention, SWA and short-conv pages (~1.35x full-attn KV;
        # ~1.65x with --dspark due to the drafter's 3-layer KV cache and extended speculative conv state).
        hybrid_mult = 1.65 if has_dspark else 1.35
        per_token = int(n_full * 2 * hkv * hd * 2 * hybrid_mult)
    elif arch == "qwen35":
        n_layers = _first_int(md, "qwen35.block_count", 0)
        interval = max(_first_int(md, "qwen35.full_attention_interval", 4), 1)
        n_full = max(1, n_layers // interval) if n_layers else 0
        hkv = _first_int(md, "qwen35.attention.head_count_kv", 4)
        hd = _first_int(md, "qwen35.attention.key_length", 256)
        per_token = int(n_full * 2 * hkv * hd * 2 * 1.35)
    elif arch == "qwen4exp":
        n_blocks = _first_int(md, "qwen4exp.block_count", 41)
        nextn = _first_int(md, "qwen4exp.nextn_predict_layers", 0)
        n_layers = max(1, n_blocks - nextn)
        rec = md.get("qwen4exp.attention.recurrent_layers")
        if isinstance(rec, list) and len(rec) >= n_layers:
            n_qsa = sum(1 for x in rec[:n_layers] if not bool(x))
        else:
            interval = max(_first_int(md, "qwen4exp.full_attention_interval", 4), 1)
            n_qsa = max(1, n_layers // interval)
        n_qsa += max(0, nextn)
        hkv = _first_int(md, "qwen4exp.attention.head_count_kv", 2)
        hd = _first_int(md, "qwen4exp.attention.key_length", 256)
        idx_hkv = _first_int(md, "qwen4exp.attention.indexer.head_count_kv", 1)
        idx_hd = _first_int(md, "qwen4exp.attention.indexer.key_length", 128)
        ratios = md.get("qwen4exp.attention.compress_ratios")
        ratio = next((int(r) for r in ratios if int(r) > 0), 4) if isinstance(ratios, list) else 4
        # Main BF16/FP16 KV + QSA raw/compressed indexer key caches + hybrid GDN/PLE pool overhead.
        per_layer = 2 * hkv * hd * 2 + idx_hkv * idx_hd * 2 * (1.0 + 1.0 / max(ratio, 1))
        per_token = int(n_qsa * per_layer * 1.35)
        fixed = max(fixed, 384 * _MIB)
    elif arch == "lfm3":
        hkv_raw = md.get("lfm3.attention.head_count_kv")
        if isinstance(hkv_raw, list) and hkv_raw:
            n_full = sum(1 for v in hkv_raw if int(v) > 0)
            hkv = max(int(v) for v in hkv_raw)
        else:
            n_full = max(1, _first_int(md, "lfm3.block_count", 0) // 3)
            hkv = _first_int(md, "lfm3.attention.head_count_kv", 8)
        hd = _first_int(md, "lfm3.attention.key_length", 64)
        per_token = int(n_full * 2 * hkv * hd * 2 * 1.35)
    elif arch == "nanbeige":
        n_phys = _first_int(md, "nanbeige.block_count", 22)
        n_loops = max(1, _first_int(md, "nanbeige.num_loops", 1))
        n_layers = n_phys * n_loops
        hkv = _first_int(md, "nanbeige.attention.head_count_kv", 8)
        hd = _first_int(md, "nanbeige.attention.key_length", 128)
        per_token = int(n_layers * 2 * hkv * hd * 2 * 1.05)
    elif arch == "muse-glimmer":
        # Hybrid 3:1 SWA-2048 / full-attention iRoPE (13 full-attn layers, 2 KV heads, 128 head_dim).
        n_layers = _first_int(md, "muse-glimmer.block_count", 52)
        pattern = md.get("muse-glimmer.attention.sliding_window_pattern")
        if isinstance(pattern, list) and len(pattern) == n_layers:
            n_full = sum(1 for x in pattern if not bool(x))
        else:
            n_full = max(1, n_layers // 4)
        hkv = _first_int(md, "muse-glimmer.attention.head_count_kv", 2)
        hd = _first_int(md, "muse-glimmer.attention.key_length", 128)
        per_token = int(n_full * 2 * hkv * hd * 2 * 1.35)
    elif arch == "deepseek41":
        # CSA2 shared compressed KV cache: only kv_source_layers allocate long-context compressed
        # KV + indexer K rows (`(head_dim + index_head_dim) * 2` bytes / ratio); raw sliding window
        # is bounded by `window_size` tokens.
        hd = _first_int(md, "deepseek41.attention.key_length", 512)
        idx_hd = _first_int(md, "deepseek41.attention.indexer.key_length", 128)
        kv_srcs = md.get("deepseek41.attention.kv_source_layers")
        ratios = md.get("deepseek41.attention.compress_ratios")
        if isinstance(kv_srcs, list) and kv_srcs and isinstance(ratios, list):
            comp_bytes_per_tok = sum(
                (hd + idx_hd) * 2.0 / max(int(ratios[int(il)]), 1)
                for il in kv_srcs
                if 0 <= int(il) < len(ratios)
            )
        else:
            comp_bytes_per_tok = 4 * (hd + idx_hd) * 2.0 / 2.0
        per_token = max(1, int(comp_bytes_per_tok * 1.25))
        fixed = max(fixed, 512 * _MIB)
    else:
        n_layers = _first_int(md, f"{arch}.block_count", 0)
        hc = _first_int(md, f"{arch}.attention.head_count", 0)
        hkv = _first_int(md, f"{arch}.attention.head_count_kv", 0) or hc
        hd = _first_int(md, f"{arch}.attention.key_length", 0)
        if hd <= 0:
            emb = _first_int(md, f"{arch}.embedding_length", 0)
            hd = (emb // hc) if (emb > 0 and hc > 0) else 128
        # Gemma 3/4 use 5:1 sliding-window-to-global attention; only ~1/6 of non-shared layers hold full-context KV.
        if arch == "gemma4" and n_layers > 0:
            shared_kv = _first_int(md, "gemma4.attention.shared_kv_layers", 0)
            active_layers = max(1, n_layers - shared_kv)
            eff_layers = max(1, (active_layers + 5) // 6)
            raw_hkv = md.get("gemma4.attention.head_count_kv")
            if isinstance(raw_hkv, (list, tuple)) and raw_hkv:
                hkv = min(int(x) for x in raw_hkv)
            elif hkv <= 0:
                hkv = 2
            per_token = int(eff_layers * 2 * hkv * hd * 2 * 1.25)
        else:
            eff_layers = max(1, (n_layers + 5) // 6) if arch == "gemma3" and n_layers > 0 else n_layers
            per_token = int(eff_layers * 2 * hkv * hd * 2 * 1.15)
    if per_token <= 0:
        return None
    min_kv = _align_up(max_model_len * per_token + fixed, 64 * _MIB)
    target_kv = _align_up(int(min_kv * 1.20), 64 * _MIB)
    return min_kv, target_kv


def _is_engram_tensor_name(name: str) -> bool:
    return "ple_embedding" in name or "ngram_embedding" in name or ".engram." in name


def _is_vision_tensor_name(name: str) -> bool:
    return (
        name.startswith(("model.visual.", "visual.", "model.vision_", "vision_"))
        or ".vision_tower." in name
        or ".vision_encoder." in name
        or ".vision_adapter." in name
        or ".vision_projection." in name
    )


def _safetensors_vram_weight_bytes(model_dir: Path, *, skip_vision: bool = True) -> int:
    """Sum on-GPU weight bytes in a Humming/EXL3/safetensors directory, excluding host Engram (and optional vision) tables."""
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        return 0
    index_path = model_dir / "model.safetensors.index.json"
    skipped_shards: set[str] = set()
    if index_path.is_file():
        try:
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            by_shard: dict[str, list[str]] = {}
            for k, fname in wmap.items():
                by_shard.setdefault(str(fname), []).append(str(k))
            for fname, keys in by_shard.items():
                if keys and all(
                    _is_engram_tensor_name(k) or (skip_vision and _is_vision_tensor_name(k))
                    for k in keys
                ):
                    skipped_shards.add(fname)
        except (OSError, ValueError):
            pass

    total = 0
    for shard in shards:
        if shard.name in skipped_shards or shard.name.lower() == "ngram_embedding.safetensors":
            continue
        if skip_vision and "vision" in shard.name.lower() and shard.name.lower().endswith(".safetensors"):
            continue
        parsed = False
        try:
            fsize = shard.stat().st_size
            with open(shard, "rb") as stream:
                raw_len = stream.read(8)
                if len(raw_len) == 8:
                    hdr_len = struct.unpack("<Q", raw_len)[0]
                    if 2 <= hdr_len <= min(fsize - 8, 64 * _MIB):
                        hdr = json.loads(stream.read(hdr_len).decode("utf-8"))
                        if isinstance(hdr, dict):
                            shard_bytes = 0
                            for k, meta in hdr.items():
                                if k == "__metadata__" or not isinstance(meta, dict):
                                    continue
                                if _is_engram_tensor_name(k) or (skip_vision and _is_vision_tensor_name(k)):
                                    continue
                                offs = meta.get("data_offsets")
                                if isinstance(offs, list) and len(offs) == 2:
                                    shard_bytes += max(0, int(offs[1]) - int(offs[0]))
                            total += shard_bytes
                            parsed = True
        except (OSError, ValueError, struct.error):
            pass
        if not parsed:
            try:
                total += shard.stat().st_size
            except OSError:
                pass
    return total


def _estimate_humming_kv_bytes(model_dir: Path, max_model_len: int) -> tuple[tuple[int, int] | None, str | None]:
    """Estimate (minimum, target) BF16 KV cache bytes and arch from a safetensors checkpoint's config.json."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None, None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    qcfg = cfg.get("quantization_config") or {}
    qm = str(qcfg.get("quant_method") or "").lower() if isinstance(qcfg, dict) else ""

    tc = cfg.get("text_config") or cfg
    model_type = str(cfg.get("model_type") or tc.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    if (
        "qwen4_exp" in model_type
        or "qwen4_moe" in model_type
        or any("Qwen4Exp" in a or "Qwen4Moe" in a for a in archs)
    ):
        arch = "qwen4exp"
    elif "muse_glimmer" in model_type or any("MuseGlimmer" in a for a in archs):
        arch = "muse-glimmer"
    elif "qwen3_5" in model_type or "qwen35" in model_type:
        arch = "qwen35"
    else:
        arch = model_type or qm or "hf"

    n_layers = int(tc.get("num_hidden_layers", 0) or 0)
    hkv = int(tc.get("num_key_value_heads", 0) or tc.get("num_attention_heads", 0) or 0)
    hd = int(tc.get("head_dim", 0) or 0)
    if hd <= 0:
        n_heads = int(tc.get("num_attention_heads", 0) or 0)
        h_size = int(tc.get("hidden_size", 0) or 0)
        if n_heads > 0 and h_size > 0:
            hd = h_size // n_heads
    if n_layers <= 0 or hkv <= 0 or hd <= 0:
        return None, arch

    fixed = 256 * _MIB
    if arch == "qwen4exp":
        layer_types = tc.get("layer_types")
        if isinstance(layer_types, list) and len(layer_types) >= n_layers:
            n_qsa = sum(1 for lt in layer_types[:n_layers] if str(lt) == "full_attention")
        else:
            interval = max(int(tc.get("full_attention_interval", 4) or 4), 1)
            n_qsa = max(1, n_layers // interval)
        # Count MTP layer only if safetensors actually include MTP weights.
        nextn = int(tc.get("num_nextn_predict_layers", 0) or cfg.get("num_nextn_predict_layers", 0) or 0)
        index_path = model_dir / "model.safetensors.index.json"
        if nextn > 0 and index_path.is_file():
            try:
                wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
                if not any(".mtp." in k or k.startswith("mtp.") for k in wmap):
                    nextn = 0
            except (OSError, ValueError):
                nextn = 0
        n_qsa += max(0, nextn)
        idx_hkv = int(tc.get("indexer_n_kv_heads") or tc.get("indexer_kv_heads") or 1)
        idx_hd = int(tc.get("indexer_head_dim", 128) or 128)
        ratios = tc.get("compress_ratios")
        if isinstance(ratios, list):
            ratio = next((int(r) for r in ratios if int(r) > 0), 4)
        else:
            ratio = max(int(tc.get("indexer_compress_ratio") or 4), 1)
        per_layer = 2 * hkv * hd * 2 + idx_hkv * idx_hd * 2 * (1.0 + 1.0 / max(ratio, 1))
        per_token = int(n_qsa * per_layer * 1.35)
        fixed = max(fixed, 384 * _MIB)
    elif arch == "muse-glimmer":
        layer_types = tc.get("layer_types")
        if isinstance(layer_types, list) and len(layer_types) >= n_layers:
            n_full = sum(1 for lt in layer_types[:n_layers] if str(lt) == "full_attention")
            n_sw = n_layers - n_full
        else:
            n_full = max(1, n_layers // 4)
            n_sw = n_layers - n_full
        sw_len = int(tc.get("sliding_window") or 1024)
        per_full_tok = 2 * hkv * hd * 2
        per_token = int(n_full * per_full_tok * 1.15)
        fixed = max(fixed, int(n_sw * min(max_model_len, sw_len) * per_full_tok * 1.15) + 256 * _MIB)
    elif arch == "qwen35":
        interval = max(int(tc.get("full_attention_interval", 4) or 4), 1)
        n_full = max(1, n_layers // interval)
        per_token = int(n_full * 2 * hkv * hd * 2 * 1.35)
    else:
        per_token = int(n_layers * 2 * hkv * hd * 2 * 1.15)
    if per_token <= 0:
        return None, arch
    min_kv = _align_up(max_model_len * per_token + fixed, 64 * _MIB)
    target_kv = _align_up(int(min_kv * 1.20), 64 * _MIB)
    return (min_kv, target_kv), arch


def _usable_host_ram_bytes() -> int:
    """Host RAM safely available for CPU weight offloading (preserving OS headroom)."""
    avail_gib = available_host_ram_gib()
    if avail_gib is None or avail_gib <= 0:
        return 0
    avail_bytes = int(avail_gib * _GIB)
    if avail_bytes > 8 * _GIB:
        reserve = max(4 * _GIB, int(avail_bytes * 0.12))
    else:
        reserve = int(avail_bytes * 0.20)
    return max(0, avail_bytes - reserve)


def _detect_checkpoint_offload_profile(
    model_path: Path,
    md: dict,
    arch: str | None,
    raw_weights: int,
) -> tuple[str | None, int, int]:
    """Return ``(offload_kind, min_resident_bytes, max_offloadable_bytes)`` for a checkpoint.

    ``offload_kind`` is:
      - ``"moe_native"``: GGUF MoE or EXL3 MoE (native per-layer CPU-RAM expert offload)
      - ``"exl3_native"``: EXL3 dense model (native per-layer CPU-RAM offload)
      - ``"vllm_uva"``: HF / safetensors checkpoint (vLLM UVA ``--cpu-offload-gb``)
      - ``None``: no automatic offload (e.g. dense GGUF without expert routing)
    """
    if raw_weights <= 0:
        return None, raw_weights, 0
    if model_path.is_file():
        # GGUF checkpoint: offloadable natively whenever it declares routed MoE experts.
        expert_count = 0
        if arch:
            expert_count = _first_int(md, f"{arch}.expert_count", 0)
        if expert_count <= 0:
            expert_count = _first_int(md, "expert_count", 0)
        if expert_count > 1:
            if arch == "qwen4exp":
                min_res = min(raw_weights, int(3.5 * _GIB))
            else:
                min_res = min(raw_weights, max(int(2.0 * _GIB), int(raw_weights * 0.22)))
            return "moe_native", min_res, max(0, raw_weights - min_res)
        return None, raw_weights, 0
    if model_path.is_dir() and (model_path / "config.json").is_file():
        try:
            cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, raw_weights, 0
        tc = cfg.get("text_config") or cfg
        qcfg = cfg.get("quantization_config") or {}
        qm = str(qcfg.get("quant_method") or "").lower() if isinstance(qcfg, dict) else ""
        is_exl3 = qm == "exl3" or (isinstance(qcfg, dict) and "exl3_dense" in qcfg)
        n_exp = 0
        for key in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
            val = tc.get(key) or cfg.get(key) or 0
            try:
                n_exp = max(n_exp, int(val))
            except (TypeError, ValueError):
                pass
        if is_exl3:
            if n_exp > 1:
                min_res = min(raw_weights, max(int(2.0 * _GIB), int(raw_weights * 0.20)))
                return "moe_native", min_res, max(0, raw_weights - min_res)
            min_res = min(raw_weights, max(int(1.5 * _GIB), int(raw_weights * 0.15)))
            return "exl3_native", min_res, max(0, raw_weights - min_res)
        # Generic HF / safetensors / FP8 / AWQ / BF16 models use vLLM's UVA --cpu-offload-gb.
        min_res = min(raw_weights, max(int(1.5 * _GIB), int(raw_weights * 0.15)))
        return "vllm_uva", min_res, max(0, raw_weights - min_res)
    return None, raw_weights, 0


def _merge_extra_vllm_args(forwarded: list[str], extra_flags: list[str]) -> list[str]:
    """Append flags into `--extra-vllm-args` JSON array without clobbering existing args."""
    out = list(forwarded)
    for i, tok in enumerate(out):
        if tok == "--extra-vllm-args" and i + 1 < len(out):
            try:
                existing = json.loads(out[i + 1])
                if isinstance(existing, list):
                    out[i + 1] = json.dumps([*existing, *extra_flags])
                    return out
            except (ValueError, TypeError):
                pass
        elif tok.startswith("--extra-vllm-args="):
            try:
                existing = json.loads(tok.split("=", 1)[1])
                if isinstance(existing, list):
                    out[i] = "--extra-vllm-args=" + json.dumps([*existing, *extra_flags])
                    return out
            except (ValueError, TypeError):
                pass
    out.extend(["--extra-vllm-args", json.dumps(extra_flags)])
    return out


def _auto_kv_cache_bytes(
    model: str,
    max_model_len: int,
    gpu: dict | None,
    stages: int,
    forwarded: list[str],
    base_kv: int,
    *,
    trust_me_bro: int | None = None,
    capability: str | None = None,
    meta_out: dict | None = None,
) -> tuple[int, bool]:
    """Automatically size KV cache from available GPU VRAM by default across GGUF and Humming checkpoints.

    Scales UP on large GPUs (e.g. 24/32/48/96 GiB) so available VRAM is used for concurrency and
    prefix caching, and scales DOWN safely on tight or partially-occupied GPUs (using live
    `free_memory_MiB` when reported) so startup avoids OOM. Honors `--cpu-fit`, `--trust-me-bro`,
    quantized QSA KV modes, and explicit `--gpu-memory-utilization`.
    """
    if _has_flag(forwarded, "--cpu-fit"):
        return base_kv, False
    model_path = Path(model)
    estimate: tuple[int, int] | None = None
    arch: str | None = None
    raw_weights = 0
    has_mtp = False
    md: dict = {}
    if model_path.is_file():
        md = _read_gguf_kv_header(model_path)
        arch = md.get("general.architecture")
        estimate = _estimate_kv_bytes(model_path, max_model_len, has_dspark=_has_flag(forwarded, "--dspark"))
        extra_raw = _flag_value(forwarded, "--extra-vllm-args") or ""
        lm_only = _has_flag(forwarded, "--language-model-only") or "--language-model-only" in extra_raw
        hidden_size = _first_int(md, "qwen4exp.embedding_length", 0) or None
        raw_weights = _gguf_vram_weight_bytes(
            model_path, arch, hidden_size=hidden_size, language_model_only=lm_only
        )
        if arch:
            meta_mtp = _first_int(md, f"{arch}.nextn_predict_layers", 0) > 0
            tensor_mtp = _gguf_has_nextn_tensors(model_path) if meta_mtp else False
            has_mtp = meta_mtp if tensor_mtp is None else bool(tensor_mtp)
    elif model_path.is_dir() and (model_path / "config.json").is_file():
        estimate, arch = _estimate_humming_kv_bytes(model_path, max_model_len)
        raw_weights = _safetensors_vram_weight_bytes(model_path)
        try:
            cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
            tc = cfg.get("text_config") or cfg
            nextn = int(tc.get("num_nextn_predict_layers", 0) or cfg.get("num_nextn_predict_layers", 0) or 0)
            index_path = model_path / "model.safetensors.index.json"
            if nextn > 0 and index_path.is_file():
                wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
                has_mtp = any(".mtp." in k or k.startswith("mtp.") for k in wmap)
        except (OSError, ValueError):
            has_mtp = False
    else:
        return base_kv, False

    eff_cap = capability or (gpu.get("compute_capability") if gpu else None)
    kv_dtype = (_flag_value(forwarded, "--kv-cache-dtype") or "auto").lower()
    compressed = kv_dtype not in ("auto", "bfloat16", "bf16", "float16", "fp16", "half")

    tmb_level = trust_me_bro
    if tmb_level is None:
        raw_tmb = _flag_value(forwarded, "--trust-me-bro")
        if raw_tmb is not None and raw_tmb.isdigit():
            tmb_level = int(raw_tmb)
        elif _has_flag(forwarded, "--trust-me-bro"):
            tmb_level = 1

    if arch == "qwen4exp":
        edge_mode = None
        if compressed:
            kv_mode = normalize_kv_mode(kv_dtype, capability=eff_cap)
        elif tmb_level is not None:
            tmb_spec_kv = resolve_qwen4_level(tmb_level, capability=eff_cap)
            kv_mode = tmb_spec_kv.kv_mode
            edge_mode = tmb_spec_kv.environment.get("KAILLM_QWEN4_KV_EDGE_MODE")
        elif os.environ.get("KAILLM_QWEN4_KV_MODE"):
            kv_mode = normalize_kv_mode(os.environ.get("KAILLM_QWEN4_KV_MODE"), capability=eff_cap)
            edge_mode = os.environ.get("KAILLM_QWEN4_KV_EDGE_MODE") or None
        else:
            kv_mode = "bf16"
        if kv_mode != "bf16":
            compressed = True
            if estimate is not None:
                kv_factor = estimate_qwen4_kv_factor(kv_mode, capability=eff_cap, edge_mode=edge_mode)
                min_kv, target_kv = estimate
                fixed_kv = 384 * _MIB
                scaled_min = _align_up(int(max(0, min_kv - fixed_kv) * kv_factor) + fixed_kv, 64 * _MIB)
                scaled_target = _align_up(int(scaled_min * 1.20), 64 * _MIB)
                estimate = (scaled_min, scaled_target)

    if gpu is not None and gpu.get("total_memory_MiB") is not None:
        total_per_gpu = gpu["total_memory_MiB"] * _MIB
        free_mib = gpu.get("free_memory_MiB")
        effective_per_gpu = min(total_per_gpu, free_mib * _MIB) if free_mib is not None else total_per_gpu
        util_raw = _flag_value(forwarded, "--gpu-memory-utilization")
        if util_raw is not None:
            try:
                util = float(util_raw)
                if 0.0 < util <= 1.0:
                    effective_per_gpu = min(effective_per_gpu, int(total_per_gpu * util))
            except ValueError:
                pass
        budget_bytes = effective_per_gpu * stages

        # Qwen4-Exp automatically offloads routed MoE experts to CPU RAM on tight-VRAM GPUs (<10 GiB),
        # leaving ~3.42 GiB of resident non-expert weights in VRAM; reserve >=1.1 GiB scratch so
        # exact FP16 KV auto-sizes cleanly to ~1.0 GiB (~40k tokens) on 6 GB RTX 2060 & GTX 1660S.
        qwen4_cpu_offload = arch == "qwen4exp" and budget_bytes < 10 * _GIB and raw_weights > int(3.0 * _GIB)
        if qwen4_cpu_offload:
            raw_weights = int(3.5 * _GIB)

        spec_tokens_raw = _flag_value(forwarded, "--spec-tokens")
        spec_method_raw = (_flag_value(forwarded, "--spec-method") or "").strip().lower()
        dflash_flag = _flag_value(forwarded, "--dflash")
        spec_cfg_raw = _flag_value(forwarded, "--speculative-config")
        spec_cfg_obj = None
        if spec_cfg_raw:
            try:
                parsed_sc = json.loads(spec_cfg_raw)
                if isinstance(parsed_sc, dict):
                    spec_cfg_obj = parsed_sc
            except (ValueError, TypeError):
                spec_cfg_obj = None

        # Determine active speculator backend (`mtp`, `dflash`, `ngram_gpu`, `ngram`, `none`)
        active_spec_method = "none"
        dflash_model_ref = dflash_flag
        if spec_tokens_raw is not None and spec_tokens_raw.isdigit() and int(spec_tokens_raw) == 0:
            active_spec_method = "none"
        elif dflash_flag or spec_method_raw == "dflash":
            active_spec_method = "dflash"
        elif spec_method_raw in ("ngram_gpu", "ngram", "none"):
            active_spec_method = spec_method_raw
        elif spec_cfg_obj is not None:
            sc_m = str(spec_cfg_obj.get("method") or "none").lower()
            sc_k = int(spec_cfg_obj.get("num_speculative_tokens", 1) or 0)
            if sc_k > 0:
                active_spec_method = sc_m
                if sc_m == "dflash":
                    dflash_model_ref = spec_cfg_obj.get("model")
        elif arch == "qwen4exp" and tmb_level is not None:
            tmb_spec_s = resolve_qwen4_level(tmb_level, capability=eff_cap)
            if tmb_spec_s.spec_tokens > 0:
                tmb_m = str(getattr(tmb_spec_s, "spec_method", "mtp") or "mtp").lower()
                if tmb_m == "dflash":
                    active_spec_method = "dflash"
                    dflash_model_ref = os.environ.get("KAILLM_QWEN4_DFLASH_MODEL") or tmb_spec_s.spec_model
                elif tmb_m in ("ngram_gpu", "ngram"):
                    active_spec_method = tmb_m
                elif tmb_m == "mtp" and has_mtp:
                    active_spec_method = "mtp"
        elif has_mtp:
            active_spec_method = "mtp"

        # When switching off MTP (`dflash`, `ngram_gpu`, `none`) on a GGUF that has an embedded
        # MTP layer, vLLM drops MTP's 11th QSA KV layer (10 backbone QSA layers vs 11)!
        if arch == "qwen4exp" and has_mtp and active_spec_method != "mtp" and estimate is not None:
            min_kv, target_kv = estimate
            fixed_kv = 384 * _MIB
            adj_min = _align_up(int(max(0, min_kv - fixed_kv) * (10.0 / 11.0)) + fixed_kv, 64 * _MIB)
            adj_tgt = _align_up(int(adj_min * 1.20), 64 * _MIB)
            estimate = (adj_min, adj_tgt)

        # Accurate per-speculator VRAM pricing:
        #   - `mtp`: 1792 MiB scratch across all GPUs (prevents 10-30 MiB OOM on 24 GiB RTX 3090
        #     AND eliminates CUDACachingAllocator OOM defrag stalls on 32 GiB RTX 5090 during 8k/57k
        #     prefill under PM-KVQ + K=5..31 MTP CUDA graphs!)
        #   - `dflash`: ~400 MiB W4A16 / ~810 MiB BF16 weights + 5x sw=2048 BF16 KV + 256 MiB scratch
        #   - `ngram_gpu` / `ngram` / `none`: 0 MiB drafter VRAM!
        spec_vram = 0
        if not (_has_flag(forwarded, "--dspark") or _has_flag(forwarded, "--dspine")):
            if active_spec_method == "mtp":
                spec_vram = 1792 * _MIB * stages
            elif active_spec_method == "dflash":
                ext_sz = 0
                if isinstance(dflash_model_ref, str):
                    sp = Path(dflash_model_ref).expanduser()
                    if sp.is_dir():
                        ext_sz = sum(f.stat().st_size for f in sp.glob("*.safetensors") if f.is_file())
                    elif sp.is_file():
                        ext_sz = sp.stat().st_size
                if ext_sz > 0 and arch != "qwen4exp":
                    spec_vram = (int(ext_sz * 1.15) + 2 * _GIB) * stages
                elif arch != "qwen4exp" and spec_cfg_obj is not None:
                    spec_vram = int(7.5 * _GIB) * stages
                else:
                    max_seqs_raw = _flag_value(forwarded, "--max-num-seqs")
                    max_seqs_est = int(max_seqs_raw) if (max_seqs_raw and max_seqs_raw.isdigit()) else 8
                    spec_vram = estimate_dflash_vram_bytes(dflash_model_ref, max_num_seqs=max_seqs_est) * stages
            elif spec_cfg_obj is not None:
                spec_model = spec_cfg_obj.get("model")
                ext_sz = 0
                if isinstance(spec_model, str):
                    sp = Path(spec_model).expanduser()
                    if sp.is_dir():
                        ext_sz = sum(f.stat().st_size for f in sp.glob("*.safetensors") if f.is_file())
                    elif sp.is_file():
                        ext_sz = sp.stat().st_size
                if ext_sz > 0:
                    spec_vram = (int(ext_sz * 1.15) + 2 * _GIB) * stages

        if qwen4_cpu_offload or effective_per_gpu <= 10 * _GIB:
            overhead = int(1.1 * _GIB) * stages
        elif effective_per_gpu <= 12.5 * _GIB and arch == "qwen4exp":
            overhead = int(1.4 * _GIB) * stages
        elif effective_per_gpu <= 16 * _GIB:
            overhead = int(1.8 * _GIB) * stages
        elif arch == "qwen4exp" and active_spec_method in ("dflash", "ngram_gpu", "ngram"):
            overhead = max(int(2.5 * _GIB), int(effective_per_gpu * 0.08)) * stages
        else:
            overhead = max(int(3.0 * _GIB), int(effective_per_gpu * 0.08)) * stages

        drafter_bytes = (600 * _MIB if _has_flag(forwarded, "--dspark") else 0) + (
            1600 * _MIB if _has_flag(forwarded, "--dspine") else 0
        ) + spec_vram
        if arch == "qwen4exp" and effective_per_gpu <= 12.5 * _GIB:
            weight_pad = 1.04
        elif arch == "qwen4exp" and active_spec_method in ("dflash", "ngram_gpu", "ngram"):
            weight_pad = 1.05
        else:
            weight_pad = 1.08
        available_kv = _align_down(budget_bytes - int(raw_weights * weight_pad) - drafter_bytes - overhead, 64 * _MIB)
        if meta_out is not None:
            meta_out["raw_weights_bytes"] = raw_weights
            meta_out["available_kv_bytes"] = available_kv
            meta_out["budget_bytes"] = budget_bytes

        # Generic CPU+VRAM offloading when GPU VRAM alone is insufficient (KAILLM_CPU_OFFLOAD != 0):
        # treat total memory as GPU VRAM + usable host RAM, automatically spilling overflow MoE
        # experts (GGUF/EXL3 native) or layers (EXL3 dense / HF vLLM UVA --cpu-offload-gb) with a
        # light warning that execution will be slower than full-VRAM.
        cpu_offload_enabled = os.environ.get("KAILLM_CPU_OFFLOAD", "auto").strip().lower() not in (
            "0", "false", "no", "off", "disable", "disabled",
        )
        req_kv = estimate[0] if (not compressed and estimate is not None) else int(1.0 * _GIB)
        if cpu_offload_enabled and not qwen4_cpu_offload and available_kv < req_kv:
            offload_kind, min_res, max_offload = _detect_checkpoint_offload_profile(
                model_path, md, arch, raw_weights
            )
            usable_ram = _usable_host_ram_bytes()
            extra_vllm_raw = _flag_value(forwarded, "--extra-vllm-args") or ""
            already_uva = "--cpu-offload-gb" in extra_vllm_raw or _has_flag(forwarded, "--cpu-offload-gb")
            needed_spill = (int(raw_weights * weight_pad) + drafter_bytes + overhead + req_kv) - budget_bytes
            if (
                offload_kind is not None
                and not (offload_kind == "vllm_uva" and already_uva)
                and 0 < needed_spill <= max_offload
                and usable_ram > 0
                and needed_spill <= usable_ram
            ):
                pool_gib = (budget_bytes + usable_ram) / _GIB
                if offload_kind == "vllm_uva":
                    offload_gb = max(1, int(math.ceil(needed_spill / float(max(stages, 1) * _GIB))))
                    spilled_bytes = min(max_offload, offload_gb * max(stages, 1) * _GIB)
                    resident_after = max(min_res, raw_weights - spilled_bytes)
                    available_kv = _align_down(
                        budget_bytes - int(resident_after * weight_pad) - drafter_bytes - overhead,
                        64 * _MIB,
                    )
                    warn_msg = (
                        f"kaiLLM: model weights ({raw_weights / _GIB:.1f} GiB) exceed GPU VRAM "
                        f"({budget_bytes / _GIB:.1f} GiB); automatically enabling --cpu-offload-gb {offload_gb} "
                        f"(VRAM + CPU RAM pool: {pool_gib:.1f} GiB) — generation will be slower than full-VRAM."
                    )
                    if meta_out is not None:
                        meta_out["cpu_offload_mode"] = "vllm_uva"
                        meta_out["cpu_offload_gb"] = offload_gb
                        meta_out["cpu_offload_spill_bytes"] = spilled_bytes
                        meta_out["cpu_offload_warning"] = warn_msg
                        meta_out["available_kv_bytes"] = available_kv
                else:
                    spilled_bytes = min(max_offload, int(math.ceil(needed_spill / weight_pad)))
                    resident_after = max(min_res, raw_weights - spilled_bytes)
                    available_kv = _align_down(
                        budget_bytes - int(resident_after * weight_pad) - drafter_bytes - overhead,
                        64 * _MIB,
                    )
                    label = "MoE experts" if offload_kind == "moe_native" else "decoder layers"
                    warn_msg = (
                        f"kaiLLM: model weights ({raw_weights / _GIB:.1f} GiB) exceed GPU VRAM "
                        f"({budget_bytes / _GIB:.1f} GiB); automatically offloading ~{spilled_bytes / _GIB:.1f} GiB "
                        f"of overflow {label} to CPU RAM (VRAM + CPU RAM pool: {pool_gib:.1f} GiB) "
                        f"— generation will be slower than full-VRAM."
                    )
                    if meta_out is not None:
                        meta_out["cpu_offload_mode"] = offload_kind
                        meta_out["cpu_offload_spill_bytes"] = spilled_bytes
                        meta_out["cpu_offload_warning"] = warn_msg
                        meta_out["available_kv_bytes"] = available_kv

        if not compressed and estimate is not None:
            min_kv, _target_kv = estimate
            if available_kv < min_kv:
                if meta_out is not None:
                    meta_out["available_kv_bytes"] = available_kv
                    meta_out["min_kv_bytes"] = min_kv
                    meta_out["budget_bytes"] = budget_bytes
                    meta_out["native_ctx"] = _first_int(md, f"{arch}.context_length", 0) if (md and arch) else 0
                raise ValueError(
                    f"Requested --max-model-len {max_model_len} needs about {min_kv / _GIB:.2f} GiB of KV cache, "
                    f"but only {max(available_kv, 0) / _GIB:.2f} GiB is estimated available after loading "
                    f"{model_path.name} ({raw_weights / _GIB:.1f} GiB) on "
                    f"{budget_bytes / _GIB:.1f} GiB available VRAM. Lower --max-model-len, pass an explicit "
                    f"--kv-cache-memory-bytes, or use --cpu-fit."
                )

        if available_kv <= 0:
            if compressed:
                chosen = min(base_kv, 512 * _MIB)
                return chosen, chosen != base_kv
            return base_kv, False

        chosen = max(256 * _MIB, _align_down(available_kv // stages, 64 * _MIB))
        return chosen, chosen != base_kv

    # Unified-memory or dry-run targets without reported total VRAM (e.g. DGX Spark GB10):
    if estimate is None:
        return base_kv, False
    _min_kv, target_kv = estimate
    if target_kv <= base_kv:
        return base_kv, False
    chosen = max(base_kv, _align_up(target_kv // stages, 64 * _MIB))
    return chosen, chosen != base_kv


def payload_root():
    return Path(__file__).resolve().parent / "_runtime"


def checkout_source():
    stamp = payload_root() / "checkout-source.sha256"
    return stamp.read_text().strip() if stamp.is_file() else None


def query_gpu(device="0"):
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap,memory.total,memory.free,name", "--format=csv,noheader,nounits", "-i", device],
        capture_output=True, text=True, check=True,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Missing CUDA device inventory")
    parsed_rows = []
    has_free = True
    for line in lines:
        parts4 = line.split(",", 3)
        if len(parts4) == 4 and ("N/A" in parts4[2] or parts4[2].strip().isdigit()):
            parsed_rows.append((parts4[0].strip(), parts4[1].strip(), parts4[2].strip(), parts4[3].strip()))
        else:
            has_free = False
            parts3 = line.split(",", 2)
            if len(parts3) != 3:
                raise ValueError("Missing CUDA device inventory")
            parsed_rows.append((parts3[0].strip(), parts3[1].strip(), None, parts3[2].strip()))
    capabilities = {row[0] for row in parsed_rows}
    if len(capabilities) != 1:
        raise ValueError("Select GPUs with the same compute capability for a shared runtime")
    capability = capabilities.pop()
    total_mem = (
        None if any("N/A" in row[1] for row in parsed_rows)
        else min(int(row[1]) for row in parsed_rows)
    )
    result = {
        "compute_capability": capability,
        "total_memory_MiB": total_mem,
        "name": ", ".join(row[3] for row in parsed_rows),
    }
    if has_free:
        result["free_memory_MiB"] = (
            None if any(row[2] is None or "N/A" in row[2] for row in parsed_rows)
            else min(int(row[2]) for row in parsed_rows)
        )
    return result


def parser():
    result = argparse.ArgumentParser(prog="kaillm", description="Batched inference for GGUF and kaiPTQ models.")
    source = checkout_source()
    version = "kaiLLM " + __version__
    if source:
        version += " (checkout " + source[:12] + ")"
    result.add_argument("--version", action="version", version=version)
    commands = result.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Inspect installation and GPU availability without loading a model")
    doctor.add_argument("--device", default="0")
    serve = commands.add_parser("serve", help="Start an OpenAI-compatible server for a GGUF or Humming checkpoint")
    serve.add_argument("model", help="Local GGUF/Humming checkpoint or Hugging Face owner/repository:filename.gguf")
    serve.add_argument("--filename", help="GGUF filename when model is a Hugging Face repository")
    serve.add_argument("--revision", default="main", help="Hugging Face model revision")
    serve.add_argument("--ple", metavar="ENGRAM_FILE",
                       help="External Qwen4 PLE/Engram table (local .gguf/.gguf_file or "
                            "Hugging Face owner/repository:path/to/engram.gguf_file)")
    serve.add_argument("--tokenizer", help="Tokenizer override. By default it follows the GGUF: "
                       "LiquidAI/LFM3-1.7B for LFM3, the GGUF's own tokenizer for Qwen3.5/Qwen3.8/Qwen4")
    serve.add_argument("--plan", choices=("exact", "balanced", "fast", "speed", "max-speed", "ultra"), default=None,
                       help="Serving speed/fidelity preset: exact (BF16/FP16 activations, default), "
                            "balanced (near-lossless universal INT8 activation quant), "
                            "fast/speed (peak 8-bit throughput for the target GPU), "
                            "max-speed/ultra (fast + --trust-me-bro 1)")
    serve.add_argument("--activation-quant", "--act", dest="activation_quant",
                       choices=("none", "off", "auto", "i8", "int8", "i8_row", "i8_hybrid", "fp8", "fp8_row",
                                "i8_moe", "fp8_moe", "i8_all", "fp8_all",
                                "i4", "int4", "i4_row", "i4_moe", "i4_moe_group", "i4_all",
                                "fp4", "mxfp4", "fp4_row", "mxfp4_row", "fp4_moe", "mxfp4_moe", "fp4_all"),
                       default=None,
                       help="Enable dynamic 4-bit or 8-bit activation quantization across Dondon/GSQ-RCO, Chimachima, and Dokidoki "
                            "(overrides --plan; e.g. --act auto, --act i8, --act fp8, --act i4_moe, --act mxfp4_row, --act none)")
    serve.add_argument("--loop-breaker", dest="loop_breaker", default=None,
                       help="Zero-overhead reasoning hesitation loop-breaker via lm_head output bias "
                            "(off, hmm3, mild, strong, hmm3:<lam>, or ids:<id1,id2,...>:<lam>)")
    serve.add_argument("--trust-me-bro", dest="trust_me_bro", type=int,
                       choices=tuple(range(0, MAX_TRUST_ME_BRO_LEVEL + 1)), default=None, metavar="LEVEL",
                       help="10-level opt-in speed ladder (0 = exact baseline, 1..10 = progressive speed levels; "
                            "bare flag defaults to 1; Inkling 1..3 backward compatible)")
    serve.add_argument("--autotune", action="store_true",
                       help="Discover/evaluate optimal --trust-me-bro level (L0..L10) for this (model, GPU) pair, "
                            "cache the Pareto profile, and print comparison tables")
    serve.add_argument("--autotune-apply", action="store_true",
                       help="With --autotune, automatically select and launch the fastest level meeting quality bounds")
    serve.add_argument("--autotune-budget", type=float, default=None, metavar="MAX_KLD",
                       help="Maximum allowed delta-KL@10 budget for --autotune selection (e.g. 0.02)")
    serve.add_argument("--autotune-min-ear", type=float, default=None, metavar="MIN_EAR",
                       help="Minimum allowed EAR@10 threshold for --autotune selection (e.g. 0.95)")
    serve.add_argument("--autotune-levels", default=None, metavar="LIST",
                       help="Comma-separated candidate levels for --autotune (default: 0..10)")
    serve.add_argument("--autotune-mode", choices=("quick", "full"), default="quick",
                       help="Autotune evaluation depth: quick (probe + Stage 1/2) or full (8k->64k B=1,2,4,8 + Stage 1/2)")
    serve.add_argument("--autotune-out", default=None, metavar="DIR",
                       help="Directory to write autotune Markdown/CSV tables and JSON profiles")
    serve.add_argument("--max-num-seqs", type=int, default=8)
    serve.add_argument("--max-model-len", type=int, default=8192)
    serve.add_argument("--kv-cache-memory-bytes", type=int,
                       help="Explicit KV cache size in bytes (default: automatically sized from available GPU VRAM)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--served-model-name", default="kaillm")
    serve.add_argument("--device", help="Comma-separated CUDA device IDs or UUIDs")
    serve.add_argument(
        "--backend",
        choices=("auto", "cuda", "vulkan", "cpu"),
        default="auto",
        help="Inference backend: auto (CUDA if NVIDIA GPU present, else non-CUDA Vulkan/CPU via llama-server)",
    )
    serve.add_argument("--cuda-home", help="CUDA toolkit directory. The isolated toolkit is used by default.")
    serve.add_argument("--pipeline-parallel-size", type=int, default=1,
                       help="Number of GPUs to use for successive model layers")
    serve.add_argument("--tensor-parallel-size", type=int, default=1,
                       help="Number of GPUs to shard model weights across")
    serve.add_argument("--dry-run", action="store_true", help="Prepare a command without starting the runtime")
    serve.add_argument("--compute-capability", choices=("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "10.3", "12.0", "12.1"), help=argparse.SUPPRESS)

    tune = commands.add_parser(
        "autotune",
        help="Auto-explore --trust-me-bro levels 0..10 for any (model, GPU) pair and generate Pareto tables",
    )
    tune.add_argument("model", help="Local GGUF/Humming checkpoint or Hugging Face owner/repository:filename.gguf")
    tune.add_argument("--filename", help="GGUF filename when model is a Hugging Face repository")
    tune.add_argument("--revision", default="main", help="Hugging Face model revision")
    tune.add_argument("--ple", metavar="ENGRAM_FILE", help="External Qwen4 PLE/Engram table")
    tune.add_argument("--tokenizer", help="Optional tokenizer override")
    tune.add_argument("--device", default="0", help="CUDA device ID")
    tune.add_argument("--host", default="127.0.0.1")
    tune.add_argument("--port", type=int, default=8000)
    tune.add_argument("--max-model-len", type=int, default=73728, help="Target context length (default: 73728 = 8k+64k)")
    tune.add_argument("--levels", default="0-10", help="Candidate levels, e.g. '0-10' or '0,1,2,3,5,7,10'")
    tune.add_argument("--batches", default="1,2,4,8", help="Comma-separated batch sizes to benchmark (default: 1,2,4,8)")
    tune.add_argument("--budget", "--max-kld", dest="budget", type=float, default=None,
                      help="Maximum allowed delta-KL@10 for selecting the recommended level")
    tune.add_argument("--min-ear", type=float, default=None,
                      help="Minimum allowed EAR@10 for selecting the recommended level")
    tune.add_argument("--min-acc", type=float, default=None,
                      help="Minimum Stage-2 accuracy retention fraction vs L0 (e.g. 0.90)")
    tune.add_argument("--target-batch", type=int, default=1, help="Batch size to optimize throughput for (default: 1)")
    tune.add_argument("--mode", choices=("quick", "full"), default="quick",
                      help="quick = fast probe + Stage 1/2 validation; full = full 8k-in/64k-out B=1,2,4,8 matrix")
    tune.add_argument("--apply", action="store_true",
                      help="Launch `kaillm serve` with the winning level after autotune (or using cached profile)")
    tune.add_argument("--force", action="store_true", help="Ignore cached profile and re-run exploration")
    tune.add_argument("--fast-val-data", default=None, help="Path to fast-val dataset directory (hc2/hc2-L/voxel-dev)")
    tune.add_argument("--out", default=None, help="Directory to export Markdown/CSV Pareto tables and JSON report")
    tune.add_argument("--cache-dir", default=None, help="Override autotune profile cache directory")
    tune.add_argument("--render-only", action="store_true", help="Render cached profile tables without benchmarking")
    tune.add_argument("--dry-run", action="store_true", help="Inspect hardware/model + candidate ladder without running GPU benchmarks")
    tune.add_argument("--compute-capability", choices=("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "10.3", "12.0", "12.1"), help=argparse.SUPPRESS)

    deploy = commands.add_parser(
        "deploy",
        help="Interactive one-click GPU-aware model selector, downloader, auto-tuner, and consensus launcher",
    )
    deploy.add_argument("--yes", "-y", action="store_true", help="Accept recommended GPU defaults without prompts")
    deploy.add_argument("--setup", action="store_true", help="Re-run interactive setup even if a saved profile exists")
    deploy.add_argument("--check", "--dry-run", dest="dry_run", action="store_true",
                        help="Inspect hardware and recommended models without downloading or starting")
    deploy.add_argument("--no-start", action="store_true", help="Prepare environment, model, and scripts without starting the server")
    return result


def prepare_serve(args, forwarded):
    if any(value <= 0 for value in (args.max_num_seqs, args.max_model_len, args.port)) or args.port > 65535:
        raise ValueError("Sequence capacity, context length and port must be positive")
    if args.compute_capability and not args.dry_run:
        raise ValueError("--compute-capability is available only with --dry-run")
    stages = args.pipeline_parallel_size
    tp_size = getattr(args, "tensor_parallel_size", 1)
    if stages < 1 or tp_size < 1:
        raise ValueError("Pipeline and tensor parallel sizes must be positive")
    world_size = stages * tp_size
    if args.device is not None:
        device = args.device
    elif world_size == 1:
        available = os.environ.get("CUDA_VISIBLE_DEVICES")
        device = available.split(",")[0].strip() if available and available.strip() else "0"
    else:
        available = os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = available.split(",") if available is not None else list(map(str, range(world_size)))
        device = ",".join(ids[:world_size])
    selected = [value.strip() for value in device.split(",") if value.strip()]
    if len(set(selected)) < world_size:
        raise ValueError("Select at least one distinct CUDA device per parallel worker")
    req_backend = (getattr(args, "backend", None) or os.environ.get("KAILLM_BACKEND") or "auto").strip().lower()
    if req_backend in ("vulkan", "cpu") or (
        req_backend == "auto" and not args.compute_capability
    ):
        from .vulkan_backend import (
            build_vulkan_serve_command,
            detect_non_cuda_gpu,
            ensure_llama_server,
            find_llama_server,
            has_nvidia_cuda,
        )

        use_non_cuda = req_backend in ("vulkan", "cpu") or not has_nvidia_cuda()
        if use_non_cuda:
            model = resolve_model(args.model, filename=args.filename, revision=args.revision, dry_run=args.dry_run)
            target_bk = "cpu" if req_backend == "cpu" else "vulkan"
            if args.dry_run:
                llama_exe, _ = find_llama_server()
                if llama_exe is None:
                    llama_exe = Path("llama-server.exe" if IS_WINDOWS else "llama-server")
                gpu_nc = detect_non_cuda_gpu(llama_server=llama_exe if llama_exe.is_file() else None)
                if req_backend == "cpu":
                    gpu_nc["backend"] = "cpu"
                    gpu_nc["compute_capability"] = "cpu"
            else:
                llama_exe, active_bk = ensure_llama_server(backend=target_bk)
                gpu_nc = detect_non_cuda_gpu(llama_server=llama_exe)
                if req_backend == "cpu" or active_bk == "cpu":
                    gpu_nc["backend"] = "cpu"
                    gpu_nc["compute_capability"] = "cpu"
            return build_vulkan_serve_command(
                args,
                forwarded,
                model=model,
                llama_server=llama_exe,
                gpu=gpu_nc,
                ple=getattr(args, "ple", None),
            )

    gpu = None if args.compute_capability else query_gpu(device)
    capability = args.compute_capability or gpu["compute_capability"]
    if capability not in ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "10.3", "12.0", "12.1"):
        raise ValueError("Supported CUDA compute capabilities are 7.5, 8.0, 8.6, 8.9, 9.0, 10.0, 10.3, 12.0 and 12.1")
    # DSpine adds a 1.5 GB drafter. On GPUs with 16 GB or less, a 1 GiB KV cache (8,192 tokens for one sequence) and
    # 512-token prefill chunks keep the server within the GPU's memory: beyond it, decoding gets about 4x slower.
    small_dspine = any(a == "--dspine" or a.startswith("--dspine=") for a in forwarded) and (
        gpu["total_memory_MiB"] is not None and gpu["total_memory_MiB"] <= 16 * 1024 if gpu else capability in ("7.5", "8.6"))
    kv = args.kv_cache_memory_bytes
    if kv is not None and kv <= 0:
        raise ValueError("KV reservation must be positive")
    root = payload_root()
    launcher = root / "deployment/serve.py"
    if not launcher.is_file():
        hint = "powershell -ExecutionPolicy Bypass -File install.ps1" if IS_WINDOWS else "bash install.sh"
        raise RuntimeError(f"The runtime payload is missing. Run `{hint}` from the kaiLLM source or release archive.")
    model = resolve_model(args.model, filename=args.filename, revision=args.revision, dry_run=args.dry_run)
    # One-click Mistral 5 Nano Preview (`nemochonk`/`mistral5`) GGUF routing via isolated fork venv.
    from .mistral5_launcher import is_mistral5_gguf, prepare_mistral5_serve

    if is_mistral5_gguf(model):
        return prepare_mistral5_serve(args, forwarded, model=model, device=device, payload_root=root)
    ple = (
        resolve_ple(args.ple, revision=args.revision, dry_run=args.dry_run)
        if getattr(args, "ple", None) is not None
        else None
    )
    explicit_kv = args.kv_cache_memory_bytes
    use_vllm_native_profiling = (
        explicit_kv is None
        and not small_dspine
        and not _has_flag(forwarded, "--cpu-fit")
        and gpu is not None
        and gpu.get("total_memory_MiB") is not None
    )
    kv = explicit_kv
    auto_sized_kv = False
    est_kv_bytes: int | None = explicit_kv
    kv_meta: dict = {}
    # On <= 10 GiB GPUs running Qwen4 with automatic CPU-RAM expert offload, disable embedded MTP
    # unless the user explicitly requested a speculator (MTP adds ~1.5 GiB dense weights + draft
    # buffers on top of the ~3.6 GiB resident backbone, causing immediate OOM on 6-8 GiB GPUs).
    if (
        gpu is not None
        and gpu.get("total_memory_MiB") is not None
        and int(gpu["total_memory_MiB"]) * _MIB * max(world_size, 1) < 10 * _GIB
        and Path(model).is_file()
        and _read_gguf_kv_header(Path(model)).get("general.architecture") == "qwen4exp"
        and not any(
            _has_flag(forwarded, fl)
            for fl in ("--spec-tokens", "--spec-method", "--dflash", "--speculative-config")
        )
    ):
        forwarded = [*forwarded, "--spec-tokens", "0"]
        if not args.dry_run:
            print(
                "kaiLLM: disabling embedded MTP on <=10 GiB CPU-offload GPU to preserve KV headroom",
                file=sys.stderr,
            )

    if kv is None:
        base_kv = 2**30 if small_dspine else (2 if capability in ("7.5", "8.6") else 4) * 2**30
        if small_dspine:
            kv = base_kv
            est_kv_bytes = kv
        else:
            try:
                est_kv_bytes, auto_sized_kv = _auto_kv_cache_bytes(
                    model,
                    args.max_model_len,
                    gpu,
                    world_size,
                    forwarded,
                    base_kv,
                    trust_me_bro=getattr(args, "trust_me_bro", None),
                    capability=capability,
                    meta_out=kv_meta,
                )
            except ValueError:
                avail_kv_b = int(kv_meta.get("available_kv_bytes") or 0)
                min_kv_b = int(kv_meta.get("min_kv_bytes") or 0)
                no_adj = os.environ.get("KAILLM_NO_AUTO_ADJUST", "").strip().lower() in ("1", "true", "yes")
                _tot_m = (gpu or {}).get("total_memory_MiB")
                _free_m = (gpu or {}).get("free_memory_MiB")
                gpu_busy = bool(_tot_m and _free_m is not None and (float(_free_m) / float(_tot_m)) < 0.85)
                if args.dry_run or no_adj or not gpu_busy or avail_kv_b < 512 * _MIB or min_kv_b <= 384 * _MIB:
                    raise
                bpt_est = max(1.0, (min_kv_b - 384 * _MIB) / max(args.max_model_len, 1))
                fit_toks = int(max(0, avail_kv_b - 384 * _MIB) / bpt_est)
                native_ctx = int(kv_meta.get("native_ctx") or 0)
                if native_ctx > 0:
                    fit_toks = min(fit_toks, native_ctx)
                safe_ctx = max(4096, (int(fit_toks * 0.90) // 4096) * 4096)
                if safe_ctx >= args.max_model_len:
                    raise
                orig_ctx = args.max_model_len
                args.max_model_len = safe_ctx
                bud_gib = float(kv_meta.get("budget_bytes") or 0) / _GIB
                print(
                    f"kaiLLM: live available VRAM ({bud_gib:.1f} GiB) is below requested --max-model-len {orig_ctx:,}; "
                    f"auto-adjusting --max-model-len {orig_ctx:,} -> {safe_ctx:,}",
                    file=sys.stderr,
                )
                est_kv_bytes, auto_sized_kv = _auto_kv_cache_bytes(
                    model,
                    args.max_model_len,
                    gpu,
                    world_size,
                    forwarded,
                    base_kv,
                    trust_me_bro=getattr(args, "trust_me_bro", None),
                    capability=capability,
                    meta_out=kv_meta,
                )
            if not use_vllm_native_profiling:
                kv = est_kv_bytes
    if kv_meta.get("cpu_offload_mode") == "vllm_uva" and kv_meta.get("cpu_offload_gb"):
        forwarded = _merge_extra_vllm_args(
            forwarded, ["--cpu-offload-gb", str(int(kv_meta["cpu_offload_gb"]))]
        )
    if kv_meta.get("cpu_offload_warning") and not args.dry_run:
        print(kv_meta["cpu_offload_warning"], file=sys.stderr)
    native_gpu_util: float | None = None
    if use_vllm_native_profiling and not _has_flag(forwarded, "--gpu-memory-utilization"):
        total_mib = gpu["total_memory_MiB"]
        free_mib = gpu.get("free_memory_MiB")
        # Default to vLLM's standard 0.90 utilization, capped safely below live free VRAM on shared/desktop GPUs,
        # and nudged up to 0.95 on idle tight-VRAM GPUs where model weights occupy >=72% of total VRAM (e.g. 9.3 GiB on 12 GiB RTX 3060).
        native_gpu_util = 0.90
        if free_mib is not None and total_mib and total_mib > 0:
            free_ratio = float(free_mib) / float(total_mib)
            if free_ratio < 0.93:
                total_gib = float(total_mib) / 1024.0
                margin = max(0.06, min(0.12, 1.3 / max(total_gib, 1.0)))
                native_gpu_util = max(0.15, round(free_ratio - margin, 2))
            elif free_ratio >= 0.95:
                raw_w_b = int(kv_meta.get("raw_weights_bytes") or 0)
                if raw_w_b > 0 and (float(raw_w_b) / float(total_mib * _MIB * max(world_size, 1))) >= 0.72:
                    native_gpu_util = min(0.95, round(free_ratio - 0.015, 2))
    if use_vllm_native_profiling and not args.dry_run:
        util_disp = _flag_value(forwarded, "--gpu-memory-utilization") or f"{native_gpu_util:.2f}"
        print(
            f"kaiLLM: using vLLM native memory profiling (--gpu-memory-utilization {util_disp}, "
            f"max-model-len {args.max_model_len})",
            file=sys.stderr,
        )
    elif auto_sized_kv and kv is not None and not args.dry_run:
        avail_note = ""
        if gpu is not None and gpu.get("total_memory_MiB") is not None:
            eff_mib = min(gpu["total_memory_MiB"], gpu["free_memory_MiB"]) if gpu.get("free_memory_MiB") is not None else gpu["total_memory_MiB"]
            avail_note = f" from {eff_mib * _MIB * world_size / _GIB:.1f} GiB available VRAM"
        print(f"kaiLLM: auto-sized --kv-cache-memory-bytes to {kv / _GIB:.2f} GiB{avail_note} "
              f"(max-model-len {args.max_model_len})", file=sys.stderr)
    if _has_consensus_auto(forwarded):
        est_bpt = None
        est_arch = None
        m_path = Path(model)
        if m_path.is_file():
            md_c = _read_gguf_kv_header(m_path)
            est_arch = md_c.get("general.architecture")
            kv_est = _estimate_kv_bytes(m_path, args.max_model_len, has_dspark=_has_flag(forwarded, "--dspark"))
            if kv_est is not None:
                est_bpt = max(1.0, (kv_est[0] - 384 * _MIB) / max(args.max_model_len, 1))
        elif m_path.is_dir() and (m_path / "config.json").is_file():
            kv_est, est_arch = _estimate_humming_kv_bytes(m_path, args.max_model_len)
            if kv_est is not None:
                est_bpt = max(1.0, (kv_est[0] - 384 * _MIB) / max(args.max_model_len, 1))
        if est_bpt is not None:
            kv_dtype_c = (_flag_value(forwarded, "--kv-cache-dtype") or "auto").lower()
            if est_arch == "qwen4exp":
                kv_mode_c = normalize_kv_mode(kv_dtype_c, capability=capability) if kv_dtype_c not in ("auto", "bf16", "bfloat16", "fp16", "float16", "half") else "bf16"
                if kv_mode_c != "bf16":
                    cal_factors = {"k8v4": 0.40, "tq4": 0.26, "tq35": 0.23, "tq3": 0.20, "k4v2": 0.22, "tq25": 0.17}
                    est_bpt *= cal_factors.get(kv_mode_c, estimate_qwen4_kv_factor(kv_mode_c, capability=capability))
            else:
                cap_t = tuple(int(p) for p in capability.split(".")) if "." in str(capability) else (0, 0)
                tmb_c = getattr(args, "trust_me_bro", None)
                fp8_implicit = (kv_dtype_c == "auto" and tmb_c is not None and int(tmb_c) >= 2 and cap_t >= (8, 9))
                if kv_dtype_c.startswith("fp8") or fp8_implicit:
                    est_bpt *= 0.50
        kv_for_consensus = (kv if kv is not None else est_kv_bytes) or (2 * _GIB)
        auto_n, est_kv_tok = compute_auto_consensus_n(
            kv_for_consensus * world_size, est_bpt, args.max_model_len, architecture=est_arch
        )
        forwarded = _replace_consensus_arg(forwarded, auto_n)
        if not args.dry_run:
            if auto_n >= 2:
                print(
                    f"kaiLLM: auto-adjusted --consensus N={auto_n} "
                    f"(~{est_kv_tok:,} KV tokens in ~{kv_for_consensus * world_size / _GIB:.2f} GiB KV cache)",
                    file=sys.stderr,
                )
            else:
                print(
                    f"kaiLLM: auto-disabled --consensus (only ~{est_kv_tok:,} KV tokens in "
                    f"~{kv_for_consensus * world_size / _GIB:.2f} GiB KV cache; running single-stream to avoid OOM)",
                    file=sys.stderr,
                )
    effective_max_num_seqs = max(args.max_num_seqs, _consensus_streams(forwarded))
    command = [sys.executable, str(launcher), model,
               "--max-num-seqs", str(effective_max_num_seqs),
               "--max-model-len", str(args.max_model_len),
               *(("--kv-cache-memory-bytes", str(kv)) if kv is not None else ()),
               *(("--gpu-memory-utilization", f"{native_gpu_util:.2f}") if native_gpu_util is not None else ()),
               "--host", args.host, "--port", str(args.port),
               "--served-model-name", args.served_model_name,
               "--device", device, *forwarded]
    if getattr(args, "plan", None) is not None and not _has_flag(forwarded, "--plan"):
        command.extend(["--plan", args.plan])
    if getattr(args, "activation_quant", None) is not None and not (
        _has_flag(forwarded, "--activation-quant") or _has_flag(forwarded, "--act")
    ):
        command.extend(["--activation-quant", args.activation_quant])
    if getattr(args, "loop_breaker", None) is not None and not _has_flag(forwarded, "--loop-breaker"):
        command.extend(["--loop-breaker", args.loop_breaker])
    if getattr(args, "trust_me_bro", None) is not None and not _has_flag(forwarded, "--trust-me-bro"):
        command.extend(["--trust-me-bro", str(args.trust_me_bro)])
    if ple is not None:
        command.extend(["--ple", ple])
    if stages > 1:
        command += ["--pipeline-parallel-size", str(stages)]
    if tp_size > 1:
        command += ["--tensor-parallel-size", str(tp_size)]
    cuda_home = getattr(args, "cuda_home", None)
    if cuda_home is not None:
        command.extend(["--cuda-home", cuda_home])
    if args.tokenizer is not None:
        command[3:3] = ["--tokenizer", args.tokenizer]
    if small_dspine and not any(a == "--max-num-batched-tokens" or a.startswith("--max-num-batched-tokens=")
                                for a in forwarded):
        command.extend(["--max-num-batched-tokens", "512"])
    elif (
        gpu is not None
        and gpu["total_memory_MiB"] is not None
        and gpu["total_memory_MiB"] * _MIB * stages <= 8 * _GIB
        and Path(model).is_file()
        and _read_gguf_kv_header(Path(model)).get("general.architecture") == "qwen4exp"
        and not any(a == "--max-num-batched-tokens" or a.startswith("--max-num-batched-tokens=") for a in forwarded)
    ):
        command.extend(["--max-num-batched-tokens", "1024"])
    elif (
        getattr(args, "trust_me_bro", None) is not None
        and int(args.trust_me_bro) >= 1
        and int(getattr(args, "max_model_len", 0) or 0) >= 8192
        and (gpu is None or gpu["total_memory_MiB"] is None or gpu["total_memory_MiB"] * _MIB * stages >= 20 * _GIB)
        and not any(a == "--max-num-batched-tokens" or a.startswith("--max-num-batched-tokens=") for a in forwarded)
    ):
        # Bumping max_num_batched_tokens to 8192 boosts Qwen4 (tiny QSA KV) and large-VRAM GPUs
        # (>=30 GiB), but on <=28 GiB GPUs with dense or Inkling checkpoints it consumes ~1.6-2.2 GiB
        # of extra activation workspace during vLLM profiling, starving KV cache capacity.
        _total_vram = (gpu["total_memory_MiB"] * _MIB * stages) if (gpu and gpu.get("total_memory_MiB")) else None
        _arch_mbt = ""
        if Path(model).is_file():
            _hdr_mbt = _read_gguf_kv_header(Path(model))
            _arch_mbt = str(_hdr_mbt.get("general.architecture") or "").lower()
        if _arch_mbt == "qwen4exp" or _total_vram is None or _total_vram >= 30 * _GIB:
            command.extend(["--max-num-batched-tokens", "8192"])
    if args.dry_run:
        command.extend(["--dry-run", "--compute-capability", capability])
    environment = dict(os.environ)
    environment.setdefault("OMP_NUM_THREADS", "8")
    if ple is not None:
        environment["KAILLM_QWEN4_PLE"] = ple
        if Path(model).is_file() and _read_gguf_kv_header(Path(model)).get("general.architecture") == "deepseek41":
            environment["KAILLM_DEEPSEEK41_ENGRAM"] = ple
    assets = root / "runtime-native-cache/native-assets.json"
    if assets.is_file():
        environment["KAILLM_NATIVE_ASSETS"] = str(assets)
    # FlashInfer 0.7+ merged cubins into per-arch `flashinfer-jit-cache-<arch>` wheels and no longer
    # publishes `flashinfer-cubin`; silence vLLM's stale cubin warning when our matching JIT cache is installed.
    if "VLLM_HAS_FLASHINFER_CUBIN" not in environment:
        try:
            from . import flashinfer_cache

            fi_ver = flashinfer_cache.detect_flashinfer_version()
            if fi_ver and tuple(int(p) for p in fi_ver.split(".")[:2] if p.isdigit()) >= (0, 7):
                fi_inst = flashinfer_cache.installed_provider_versions()
                if "flashinfer-jit-cache" in fi_inst and any(
                    k.startswith("flashinfer-jit-cache-") for k in fi_inst
                ):
                    environment["VLLM_HAS_FLASHINFER_CUBIN"] = "1"
        except Exception:
            pass
    compiler = check_host_compiler(environment, cuda_home=cuda_home)
    if compiler is not None:
        environment.update(compiler["environment"])
        if not args.dry_run and compiler["status"] != "explicit":
            print("kaiLLM: " + compiler["message"], file=sys.stderr)
    return command, environment


def _normalize_cli_argv(argv):
    """Normalize bare `--trust-me-bro` to `--trust-me-bro=1` before argparse."""
    if argv is None:
        return None
    items = list(argv)
    out = []
    i = 0
    valid_tmb = {str(x) for x in range(0, MAX_TRUST_ME_BRO_LEVEL + 1)}
    while i < len(items):
        tok = items[i]
        if tok == "--trust-me-bro":
            if i + 1 < len(items) and items[i + 1] in valid_tmb:
                out.append(f"--trust-me-bro={items[i + 1]}")
                i += 2
            else:
                out.append("--trust-me-bro=1")
                i += 1
        else:
            out.append(tok)
            i += 1
    return out


_VLLM_EST_MAX_LEN_RE = re.compile(r"estimated maximum model length is (\d+)", re.IGNORECASE)


def _replace_max_model_len(command: list[str], new_ctx: int) -> tuple[list[str], int | None]:
    """Return `(updated_command, previous_ctx)` with `--max-model-len` set to `new_ctx`."""
    out = list(command)
    prev: int | None = None
    for i, tok in enumerate(out):
        if tok == "--max-model-len" and i + 1 < len(out):
            try:
                prev = int(out[i + 1])
            except ValueError:
                prev = None
            out[i + 1] = str(new_ctx)
            return out, prev
        if tok.startswith("--max-model-len="):
            try:
                prev = int(tok.split("=", 1)[1])
            except ValueError:
                prev = None
            out[i] = f"--max-model-len={new_ctx}"
            return out, prev
    out.extend(["--max-model-len", str(new_ctx)])
    return out, prev


def _replace_gpu_mem_util(command: list[str], new_util: float) -> tuple[list[str], float | None]:
    """Return `(updated_command, previous_util)` with `--gpu-memory-utilization` set to `new_util`."""
    out = list(command)
    prev: float | None = None
    val_s = f"{new_util:.2f}"
    for i, tok in enumerate(out):
        if tok == "--gpu-memory-utilization" and i + 1 < len(out):
            try:
                prev = float(out[i + 1])
            except ValueError:
                prev = None
            out[i + 1] = val_s
            return out, prev
        if tok.startswith("--gpu-memory-utilization="):
            try:
                prev = float(tok.split("=", 1)[1])
            except ValueError:
                prev = None
            out[i] = f"--gpu-memory-utilization={val_s}"
            return out, prev
    out.extend(["--gpu-memory-utilization", val_s])
    return out, prev


def _serve_with_auto_adjust(command: list[str], environment: dict[str, str], *, max_retries: int = 2) -> int:
    """Run vLLM serve and transparently self-heal `--max-model-len` if live GPU profiling reports a tighter KV fit."""
    import signal
    import time

    cur_cmd = list(command)
    active_proc: list[subprocess.Popen | None] = [None]

    def _forward_sig(signum, _frame):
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
            t0 = time.monotonic()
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
                        if len(ring) > 160:
                            ring.pop(0)
                        if "application startup complete" in line.lower():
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

            elapsed = time.monotonic() - t0
            if rc == 0 or started or attempt >= max_retries or elapsed >= 420.0:
                return rc

            tail = "".join(ring)
            m_est = _VLLM_EST_MAX_LEN_RE.search(tail)
            if m_est:
                est_max = int(m_est.group(1))
                safe_ctx = max(4096, min(est_max, (int(est_max * 0.95) // 4096) * 4096))
                updated_cmd, prev_ctx = _replace_max_model_len(cur_cmd, safe_ctx)
                if prev_ctx is not None and safe_ctx >= prev_ctx:
                    return rc
                print(
                    f"kaiLLM: live vLLM GPU profiler reported max context {est_max:,}; "
                    f"auto-adjusting --max-model-len {prev_ctx or 'auto'} -> {safe_ctx} and restarting...",
                    file=sys.stderr,
                    flush=True,
                )
                cur_cmd = updated_cmd
                time.sleep(2.0)
                continue

            low_tail = tail.lower()
            if "no available memory for the cache blocks" in low_tail:
                prev_util_raw = _flag_value(cur_cmd, "--gpu-memory-utilization")
                prev_util = float(prev_util_raw) if prev_util_raw else 0.90
                prev_ctx_raw = _flag_value(cur_cmd, "--max-model-len")
                prev_ctx = int(prev_ctx_raw) if (prev_ctx_raw and prev_ctx_raw.isdigit()) else None
                if prev_util < 0.95:
                    new_util = min(0.95, round(prev_util + 0.05, 2))
                    updated_cmd, _ = _replace_gpu_mem_util(cur_cmd, new_util)
                    print(
                        f"kaiLLM: live startup had no free KV cache blocks at --gpu-memory-utilization {prev_util:.2f}; "
                        f"auto-adjusting -> {new_util:.2f} and restarting...",
                        file=sys.stderr,
                        flush=True,
                    )
                    cur_cmd = updated_cmd
                    time.sleep(2.0)
                    continue
                if prev_ctx and prev_ctx > 4096:
                    new_ctx = max(4096, ((prev_ctx // 2) // 4096) * 4096)
                    if new_ctx < prev_ctx:
                        updated_cmd, _ = _replace_max_model_len(cur_cmd, new_ctx)
                        print(
                            f"kaiLLM: live startup had no free KV cache blocks; "
                            f"auto-adjusting --max-model-len {prev_ctx} -> {new_ctx} and restarting...",
                            file=sys.stderr,
                            flush=True,
                        )
                        cur_cmd = updated_cmd
                        time.sleep(2.0)
                        continue
                return rc

            if any(
                tok in low_tail
                for tok in (
                    "outofmemoryerror",
                    "cuda out of memory",
                    "is less than desired gpu memory utilization",
                )
            ):
                prev_util_raw = _flag_value(cur_cmd, "--gpu-memory-utilization")
                prev_util = float(prev_util_raw) if prev_util_raw else 0.90
                new_util = max(0.15, round(prev_util - 0.05, 2))
                prev_ctx_raw = _flag_value(cur_cmd, "--max-model-len")
                prev_ctx = int(prev_ctx_raw) if (prev_ctx_raw and prev_ctx_raw.isdigit()) else None
                new_ctx = max(4096, ((prev_ctx // 2) // 4096) * 4096) if (prev_ctx and prev_ctx > 4096) else prev_ctx
                if new_util >= prev_util and (new_ctx is None or new_ctx == prev_ctx):
                    return rc
                updated_cmd, _ = _replace_gpu_mem_util(cur_cmd, new_util)
                if new_ctx is not None and new_ctx != prev_ctx:
                    updated_cmd, _ = _replace_max_model_len(updated_cmd, new_ctx)
                print(
                    f"kaiLLM: live startup hit CUDA OOM; auto-adjusting --gpu-memory-utilization "
                    f"{prev_util:.2f} -> {new_util:.2f}"
                    + (f", --max-model-len {prev_ctx} -> {new_ctx}" if (new_ctx and new_ctx != prev_ctx) else "")
                    + " and restarting...",
                    file=sys.stderr,
                    flush=True,
                )
                cur_cmd = updated_cmd
                time.sleep(2.0)
                continue
            return rc
        return 1
    finally:
        if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError):
                pass


def main(argv=None):
    arguments = parser()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args, forwarded = arguments.parse_known_args(_normalize_cli_argv(raw_argv))
    try:
        if args.command == "doctor":
            if forwarded:
                arguments.error("Unrecognized doctor arguments: " + " ".join(forwarded))
            status = {"kaiLLM": __version__, "Python": sys.version.split()[0],
                      "runtime_payload": str(payload_root()),
                      "runtime_payload_present": (payload_root() / "deployment/serve.py").is_file()}
            source = checkout_source()
            if source:
                status["checkout_source"] = source
            try:
                status["GPU"] = query_gpu(args.device)
                status["backend"] = "cuda"
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                from .vulkan_backend import detect_non_cuda_gpu, find_llama_server

                llama_exe, llama_bk = find_llama_server()
                nc_gpu = detect_non_cuda_gpu(llama_server=llama_exe)
                status["GPU"] = nc_gpu
                status["backend"] = nc_gpu.get("backend", llama_bk)
                status["llama_server"] = str(llama_exe) if llama_exe is not None else None
                status["llama_server_present"] = bool(llama_exe is not None and llama_exe.is_file())
                status["CUDA_note"] = str(error)
            if status.get("backend") == "cuda" and "GPU" in status:
                from .gguf_extension import status as extension_status
                from .kernel_bundle import bundle_status

                cap = status["GPU"]["compute_capability"]
                extension = extension_status(cap)
                if extension is not None:
                    status["GGUF_CUDA_extension"] = extension
                status["kernel_bundle"] = bundle_status(cap, payload=payload_root())
                compiler = check_host_compiler(os.environ)
                if compiler is not None:
                    status["CUDA_host_compiler"] = compiler
            print(json.dumps(status, indent=2))
            if status.get("backend") in ("vulkan", "cpu"):
                return 0 if status.get("llama_server_present") else 1
            return 0 if status["runtime_payload_present"] and "GPU" in status else 1
        if args.command == "autotune":
            from . import autotune

            return autotune.run_autotune_cli(args, forwarded)
        if args.command == "deploy":
            from . import deploy

            # Forward full raw argv after 'deploy' so `kaillm deploy` supports every wizard flag cleanly.
            sub_idx = raw_argv.index("deploy") + 1 if "deploy" in raw_argv else 1
            return deploy.main(raw_argv[sub_idx:])
        if getattr(args, "autotune", False):
            from . import autotune

            chosen = autotune.handle_serve_autotune(args, forwarded)
            if not getattr(args, "autotune_apply", False):
                return 0
            args.trust_me_bro = chosen
        command, environment = prepare_serve(args, forwarded)
        if getattr(args, "dry_run", False) or os.environ.get("KAILLM_NO_AUTO_ADJUST", "").strip() == "1":
            return exec_or_run(command, environment)
        if environment.get("KAILLM_ACTIVE_BACKEND") in ("vulkan", "cpu"):
            from .vulkan_backend import serve_vulkan_with_auto_adjust

            return serve_vulkan_with_auto_adjust(command, environment)
        return _serve_with_auto_adjust(command, environment)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
        arguments.exit(2, "kaillm: " + str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
