# SPDX-License-Identifier: Apache-2.0
"""Generic, frictionless CPU+VRAM offloading across GGUF MoE and EXL3 checkpoints.

When model weights + KV cache exceed available GPU VRAM, total usable memory is
treated as ``GPU VRAM + usable host RAM``:
  - Resident non-expert layers (attention, norms, routers, shared projections)
    plus as many full MoE/decoder layers as fit stay in GPU VRAM.
  - Overflow layers spill automatically to pageable host RAM (`0 B` persistent
    GPU VRAM) and stream only active weights/experts to GPU on demand.
  - A concise light warning is emitted explaining that CPU RAM offloading is
    active and generation will be slower than full-VRAM execution.

Controls:
  - ``KAILLM_CPU_OFFLOAD``: ``auto`` (default), ``1``/``on`` (force), or
    ``0``/``off`` (disable automatic CPU offloading).
  - ``KAILLM_CPU_OFFLOAD_ALL``: ``1`` offloads all offloadable layers (useful
    for testing or extreme-context runs).
  - ``KAILLM_CPU_OFFLOAD_RESERVE_MIB``: override VRAM headroom reserved for KV
    cache and runtime scratch (default: clamp(18% of VRAM, 1536..4096 MiB)).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any

import torch

from .native.platform_compat import IS_WINDOWS

logger = logging.getLogger(__name__)

_MIB = 1024 ** 2
_GIB = 1024 ** 3

_GGUF_BLK_RE = re.compile(r"^blk\.(\d+)\.")
_EXL3_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


@dataclass(frozen=True)
class OffloadPlan:
    """Result of generic VRAM+CPU layer placement planning."""

    active: bool
    offloaded_layer_ids: tuple[int, ...]
    resident_layer_ids: tuple[int, ...]
    offloaded_bytes: int
    resident_bytes: int
    non_layer_bytes: int
    free_vram_bytes: int
    total_vram_bytes: int
    usable_host_ram_bytes: int
    total_pool_bytes: int
    fits_in_pool: bool
    kind: str = "MoE"
    warning: str | None = None
    adaptive_cache_budget_bytes: int = 0
    adaptive_cache_slots: dict[int, int] | None = None


def cpu_offload_env_mode() -> str:
    """Return normalized ``KAILLM_CPU_OFFLOAD`` mode: ``auto``, ``on``, or ``off``."""
    raw = os.environ.get("KAILLM_CPU_OFFLOAD", "auto").strip().lower()
    if raw in ("0", "false", "no", "off", "disable", "disabled"):
        return "off"
    if raw in ("1", "true", "yes", "on", "force"):
        return "on"
    return "auto"


def available_host_ram_bytes() -> int | None:
    """Best-effort available host RAM in bytes (Linux cgroup-aware + Windows)."""
    if IS_WINDOWS:
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return int(st.ullAvailPhys)
        except Exception:
            return None

    avail_host: int | None = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail_host = int(line.split()[1]) * 1024
                    break
    except OSError:
        avail_host = None

    # Respect Linux cgroup v2 / v1 container memory limits when tighter than host RAM.
    cgroup_avail: int | None = None
    for max_p, cur_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            raw_max = Path(max_p).read_text(encoding="utf-8").strip()
            if raw_max and raw_max != "max":
                lim = int(raw_max)
                if 0 < lim < (1 << 55):
                    cur = int(Path(cur_p).read_text(encoding="utf-8").strip())
                    cgroup_avail = max(0, lim - cur)
                    break
        except (OSError, ValueError):
            continue

    if avail_host is not None and cgroup_avail is not None:
        return min(avail_host, cgroup_avail)
    if avail_host is not None:
        return avail_host
    if cgroup_avail is not None:
        return cgroup_avail
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return int(pages) * int(psize)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def usable_host_ram_bytes(host_avail_bytes: int | None = None) -> int:
    """Host RAM safe to allocate for offloaded weights while preserving OS headroom."""
    avail = available_host_ram_bytes() if host_avail_bytes is None else host_avail_bytes
    if avail is None or avail <= 0:
        return 0
    if avail > 8 * _GIB:
        reserve = max(4 * _GIB, int(avail * 0.12))
    else:
        reserve = int(avail * 0.20)
    return max(0, avail - reserve)


def default_kv_reserve_bytes(total_vram_bytes: int) -> int:
    """Default GPU VRAM reserved for KV cache + CUDA graphs + runtime scratch."""
    env_mib = os.environ.get("KAILLM_CPU_OFFLOAD_RESERVE_MIB", "").strip()
    if env_mib:
        try:
            val = int(env_mib)
            if val >= 0:
                return val * _MIB
        except ValueError:
            pass
    # Keep at least 1.5 GiB (tight 6-8 GB cards) up to 4.0 GiB (24+ GB cards) for KV + scratch.
    scaled = int(total_vram_bytes * 0.18)
    return max(1536 * _MIB, min(4096 * _MIB, scaled))


def plan_layer_offload(
    layer_bytes: dict[int, int],
    *,
    non_layer_bytes: int,
    free_vram_bytes: int,
    total_vram_bytes: int,
    kv_reserve_bytes: int | None = None,
    force: bool = False,
    offload_all: bool = False,
    host_avail_bytes: int | None = None,
    kind: str = "MoE expert",
) -> OffloadPlan:
    """Compute a VRAM-first + CPU-spill placement plan across indexed layers."""
    ordered_ids = sorted(idx for idx, sz in layer_bytes.items() if sz > 0)
    total_layer = sum(layer_bytes[i] for i in ordered_ids)
    total_weights = non_layer_bytes + total_layer
    kv_reserve = (
        default_kv_reserve_bytes(total_vram_bytes)
        if kv_reserve_bytes is None
        else max(0, int(kv_reserve_bytes))
    )
    usable_ram = usable_host_ram_bytes(host_avail_bytes)
    total_pool = free_vram_bytes + usable_ram

    if not ordered_ids or (not force and free_vram_bytes >= total_weights + kv_reserve):
        return OffloadPlan(
            active=False,
            offloaded_layer_ids=(),
            resident_layer_ids=tuple(ordered_ids),
            offloaded_bytes=0,
            resident_bytes=total_layer,
            non_layer_bytes=non_layer_bytes,
            free_vram_bytes=free_vram_bytes,
            total_vram_bytes=total_vram_bytes,
            usable_host_ram_bytes=usable_ram,
            total_pool_bytes=total_pool,
            fits_in_pool=True,
            kind=kind,
            warning=None,
        )

    vram_budget = 0 if offload_all else max(0, free_vram_bytes - non_layer_bytes - kv_reserve)
    resident: list[int] = []
    offloaded: list[int] = []
    used = 0
    for idx in ordered_ids:
        sz = int(layer_bytes[idx])
        if not offload_all and used + sz <= vram_budget:
            used += sz
            resident.append(idx)
        else:
            offloaded.append(idx)

    # When force=True and everything fit in vram_budget, spill at least the last layer
    # unless the caller only asked to check overflow.
    if force and not offloaded and ordered_ids:
        last_id = resident.pop()
        used -= int(layer_bytes[last_id])
        offloaded.append(last_id)

    offloaded_bytes = sum(int(layer_bytes[i]) for i in offloaded)
    fits_in_pool = (usable_ram <= 0) or (offloaded_bytes <= usable_ram)

    if not offloaded:
        return OffloadPlan(
            active=False,
            offloaded_layer_ids=(),
            resident_layer_ids=tuple(resident),
            offloaded_bytes=0,
            resident_bytes=used,
            non_layer_bytes=non_layer_bytes,
            free_vram_bytes=free_vram_bytes,
            total_vram_bytes=total_vram_bytes,
            usable_host_ram_bytes=usable_ram,
            total_pool_bytes=total_pool,
            fits_in_pool=True,
            kind=kind,
            warning=None,
        )

    pool_note = (
        f"VRAM + CPU RAM pool: {total_pool / _GIB:.1f} GiB"
        if usable_ram > 0
        else "using host RAM"
    )
    tight_ram_note = (
        f" (warning: offloaded {offloaded_bytes / _GIB:.1f} GiB exceeds usable RAM "
        f"{usable_ram / _GIB:.1f} GiB; OS paging may occur)"
        if (usable_ram > 0 and not fits_in_pool)
        else ""
    )
    if total_weights > free_vram_bytes:
        vram_reason = (
            f"exceed GPU VRAM ({free_vram_bytes / _GIB:.1f} GiB free / "
            f"{total_vram_bytes / _GIB:.1f} GiB total)"
        )
    else:
        avail_for_weights = max(0, free_vram_bytes - kv_reserve)
        vram_reason = (
            f"exceed available weight VRAM budget ({avail_for_weights / _GIB:.1f} GiB "
            f"after {kv_reserve / _GIB:.1f} GiB KV/scratch reserve)"
        )
    warning = (
        f"kaiLLM: model weights ({total_weights / _GIB:.1f} GiB) {vram_reason}; "
        f"automatically offloading {len(offloaded)}/{len(ordered_ids)} {kind} layers "
        f"({offloaded_bytes / _GIB:.1f} GiB) to CPU RAM ({pool_note}){tight_ram_note}. "
        f"Generation will be slower than full-VRAM execution."
    )
    return OffloadPlan(
        active=True,
        offloaded_layer_ids=tuple(offloaded),
        resident_layer_ids=tuple(resident),
        offloaded_bytes=offloaded_bytes,
        resident_bytes=used,
        non_layer_bytes=non_layer_bytes,
        free_vram_bytes=free_vram_bytes,
        total_vram_bytes=total_vram_bytes,
        usable_host_ram_bytes=usable_ram,
        total_pool_bytes=total_pool,
        fits_in_pool=fits_in_pool,
        kind=kind,
        warning=warning,
    )


def maybe_evict_file_cache(paths: Any) -> None:
    """Best-effort POSIX_FADV_DONTNEED to avoid double-buffering offloaded checkpoints."""
    if IS_WINDOWS or not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    if isinstance(paths, (str, Path)):
        file_list = [paths]
    elif isinstance(paths, (list, tuple, set)):
        file_list = list(paths)
    else:
        return
    for item in file_list:
        try:
            p = Path(str(item))
            if not p.is_file():
                continue
            fd = os.open(str(p), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            continue


def _tp_world_size() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        return max(1, int(get_tensor_model_parallel_world_size()))
    except Exception:
        return 1


def _find_model_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    text_model = getattr(model, "language_model", model)
    inner = getattr(text_model, "model", text_model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return []
    if isinstance(layers, torch.nn.ModuleDict):
        return [layers[k] for k in sorted(layers.keys(), key=lambda s: int(s) if s.isdigit() else s)]
    return list(layers)


def _find_gguf_routed_experts(layer: torch.nn.Module) -> torch.nn.Module | None:
    for mod in layer.modules():
        if hasattr(mod, "w13_qweight") and hasattr(mod, "w2_qweight"):
            return mod
    return None


def _scan_gguf_expert_and_non_expert_bytes(weights_source: Any) -> tuple[dict[int, int], int]:
    """Header-only scan of GGUF shard(s) returning ``(per_layer_expert_bytes, non_expert_bytes)``."""
    from .weight_utils import FastGGUFReader

    if isinstance(weights_source, (str, Path)):
        paths = [str(weights_source)]
    elif isinstance(weights_source, (list, tuple)):
        paths = [str(p) for p in weights_source]
    else:
        return {}, 0

    layer_exp: dict[int, int] = {}
    non_exp = 0
    for p in paths:
        if not Path(p).is_file():
            continue
        try:
            reader = FastGGUFReader(p)
        except Exception:
            continue
        for t in reader.tensors:
            nbytes = int(t.n_bytes)
            name = t.name
            m = _GGUF_BLK_RE.match(name)
            if m and ("_exps." in name or name.endswith("_exps")):
                idx = int(m.group(1))
                layer_exp[idx] = layer_exp.get(idx, 0) + nbytes
            else:
                non_exp += nbytes
    return layer_exp, non_exp


def downgrade_cudagraph_mode_for_cpu_offload(vllm_config: Any, reason: str = "CPU-RAM weight offload active") -> bool:
    """Switch vLLM cudagraph_mode -> NONE when CPU-offloaded layers stream over PCIe.

    CPU-offloaded MoE / decoder layers perform host index selection and H2D staging
    which cannot be captured inside FULL CUDA graphs (`cudaErrorStreamCaptureUnsupported`),
    and disabling CUDA graphs also frees ~0.5-1.0 GiB of graph pool VRAM for KV cache.
    """
    if vllm_config is None:
        return False
    comp = getattr(vllm_config, "compilation_config", None)
    if comp is None:
        return False
    mode = getattr(comp, "cudagraph_mode", None)
    if mode is None or getattr(mode, "name", str(mode)) == "NONE":
        return False
    try:
        from vllm.config.compilation import CUDAGraphMode

        target = CUDAGraphMode.NONE
    except ImportError:
        target = getattr(type(mode), "NONE", "NONE")
    prev_name = getattr(mode, "name", str(mode))
    comp.cudagraph_mode = target
    logger.info("kaiLLM cpu_offload: %s; switching cudagraph_mode %s -> NONE", reason, prev_name)
    return True


def _emit_offload_warning(warning: str | None) -> None:
    if not warning:
        return
    if logger.handlers or logging.getLogger().handlers:
        logger.warning("%s", warning)
    else:
        print(warning, file=sys.stderr, flush=True)


def plan_generic_gguf_cpu_offload(
    model: torch.nn.Module,
    adapter: Any,
    vllm_config: Any = None,
) -> OffloadPlan | None:
    """Automatically plan CPU-RAM MoE expert offloading for ANY GGUF MoE model.

    Skips models whose specialized adapter already planned offloading (e.g. Qwen4,
    Inkling) or when ``KAILLM_CPU_OFFLOAD=0``.
    """
    mode = cpu_offload_env_mode()
    if mode == "off" or not torch.cuda.is_available():
        return None
    if getattr(adapter, "_cpu_expert_offload_active", False):
        return None
    # Specialized adapters that run their own exact host offload planner.
    adapter_name = type(adapter).__name__
    if adapter_name in ("Qwen4GGUFAdapter", "InklingGGUFAdapter"):
        return None

    layers = _find_model_layers(model)
    if not layers:
        return None

    routed_by_layer: dict[int, torch.nn.Module] = {}
    for idx, layer in enumerate(layers):
        routed = _find_gguf_routed_experts(layer)
        if routed is not None:
            # Skip if already marked by an adapter.
            if getattr(getattr(routed, "w13_qweight", None), "_kaillm_cpu_offload", False):
                return None
            routed_by_layer[idx] = routed
    if not routed_by_layer:
        return None

    load_spec = getattr(adapter, "load_spec", None)
    weights_source = getattr(load_spec, "weights_source", None) if load_spec is not None else None
    if not weights_source:
        return None

    raw_layer_exp, raw_non_exp = _scan_gguf_expert_and_non_expert_bytes(weights_source)
    if not raw_layer_exp:
        return None

    tp_size = _tp_world_size()
    local_layer_exp = {
        idx: max(1, raw_layer_exp[idx] // tp_size)
        for idx in routed_by_layer
        if idx in raw_layer_exp
    }
    if not local_layer_exp:
        return None

    # Non-expert weights scale partially with TP (embeddings/norms stay unsharded, linears shard).
    eff_non_exp = raw_non_exp // tp_size if tp_size > 1 else raw_non_exp
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    offload_all = os.environ.get("KAILLM_CPU_OFFLOAD_ALL", "0").strip().lower() in ("1", "true", "yes")
    plan = plan_layer_offload(
        local_layer_exp,
        non_layer_bytes=eff_non_exp,
        free_vram_bytes=int(free_bytes),
        total_vram_bytes=int(total_bytes),
        force=(mode == "on"),
        offload_all=offload_all,
        kind="GGUF MoE expert",
    )
    if not plan.active:
        return plan

    # Check if Strata-inspired Adaptive Per-Layer Hot-Expert VRAM Cache should distribute
    # the expert VRAM budget across ALL MoE layers instead of pinning only a few full layers.
    from .adaptive_expert_cache import plan_generic_adaptive_slots

    kv_reserve = default_kv_reserve_bytes(int(total_bytes))
    exp_vram_budget = 0 if offload_all else max(0, int(free_bytes) - eff_non_exp - kv_reserve)
    layer_E: dict[int, int] = {}
    for idx, routed in routed_by_layer.items():
        if idx not in local_layer_exp:
            continue
        w13 = getattr(routed, "w13_qweight", None)
        tshape = getattr(w13, "tensor_shape", None) if w13 is not None else None
        if tshape and len(tshape) >= 1 and int(tshape[0]) > 0:
            layer_E[idx] = int(tshape[0])
        else:
            e_attr = getattr(routed, "local_num_experts", None) or getattr(routed, "global_num_experts", None)
            if e_attr and int(e_attr) > 0:
                layer_E[idx] = int(e_attr)

    adaptive_slots = (
        plan_generic_adaptive_slots(local_layer_exp, layer_E, exp_vram_budget)
        if (not offload_all and exp_vram_budget > 0 and len(layer_E) == len(local_layer_exp))
        else None
    )

    pin_experts = os.environ.get("KAILLM_CPU_OFFLOAD_PIN", "0").strip().lower() in ("1", "true", "yes")
    if adaptive_slots:
        all_ids = tuple(sorted(local_layer_exp.keys()))
        total_off_b = sum(int(local_layer_exp[i]) for i in all_ids)
        for idx in all_ids:
            routed = routed_by_layer.get(idx)
            if routed is None:
                continue
            for pname in ("w13_qweight", "w2_qweight", "w3_qweight"):
                param = getattr(routed, pname, None)
                if param is not None:
                    param._kaillm_cpu_offload = True
                    param._kaillm_cpu_pin = pin_experts
            routed._kaillm_adaptive_cache_slots = int(adaptive_slots[idx])
            routed._kaillm_adaptive_cache_layer_id = int(idx)
        model._kaillm_adaptive_cache_budget_bytes = int(exp_vram_budget)
        model._kaillm_adaptive_kv_reserve_bytes = int(kv_reserve)
        avg_slots = sum(adaptive_slots.values()) / max(len(adaptive_slots), 1)
        avg_E = sum(layer_E.values()) / max(len(layer_E), 1)
        plan = OffloadPlan(
            active=True,
            offloaded_layer_ids=all_ids,
            resident_layer_ids=(),
            offloaded_bytes=total_off_b,
            resident_bytes=0,
            non_layer_bytes=plan.non_layer_bytes,
            free_vram_bytes=plan.free_vram_bytes,
            total_vram_bytes=plan.total_vram_bytes,
            usable_host_ram_bytes=plan.usable_host_ram_bytes,
            total_pool_bytes=plan.total_pool_bytes,
            fits_in_pool=(plan.usable_host_ram_bytes <= 0) or (total_off_b <= plan.usable_host_ram_bytes),
            kind=plan.kind,
            warning=(
                f"kaiLLM: model weights ({(plan.non_layer_bytes + total_off_b) / _GIB:.1f} GiB) exceed GPU VRAM "
                f"({plan.free_vram_bytes / _GIB:.1f} GiB free / {plan.total_vram_bytes / _GIB:.1f} GiB total); "
                f"enabling adaptive per-layer hot-expert VRAM cache (~{avg_slots:.0f}/{avg_E:.0f} slots/layer across "
                f"{len(all_ids)} {plan.kind} layers, {exp_vram_budget / _GIB:.1f} GiB VRAM budget + "
                f"{total_off_b / _GIB:.1f} GiB host RAM)."
            ),
            adaptive_cache_budget_bytes=int(exp_vram_budget),
            adaptive_cache_slots=adaptive_slots,
        )
    else:
        for idx in plan.offloaded_layer_ids:
            routed = routed_by_layer.get(idx)
            if routed is None:
                continue
            for pname in ("w13_qweight", "w2_qweight", "w3_qweight"):
                param = getattr(routed, pname, None)
                if param is not None:
                    param._kaillm_cpu_offload = True
                    param._kaillm_cpu_pin = pin_experts

    downgrade_cudagraph_mode_for_cpu_offload(vllm_config, "GGUF MoE CPU-RAM expert offload active")
    _emit_offload_warning(plan.warning)
    return plan


def _exl3_spec_bytes(spec: Any) -> int:
    # trellis int16 [tk, tn, k_half2 * 8] + fp16 suh [tk*16] + fp16 svh [tn*16]
    return int(spec.tk) * int(spec.tn) * int(spec.k_half2) * 16 + (int(spec.in_padded) + int(spec.out_padded)) * 2


def plan_generic_exl3_cpu_offload(
    index: Any,
    vllm_config: Any = None,
) -> tuple[OffloadPlan | None, str]:
    """Automatically plan CPU-RAM offloading for ANY EXL3 checkpoint (MoE experts first, else dense layers).

    Returns ``(plan, target_scope)`` where ``target_scope`` is ``"moe"`` or ``"dense"``.
    """
    mode = cpu_offload_env_mode()
    if mode == "off" or not torch.cuda.is_available():
        return None, "none"

    tp_size = _tp_world_size()
    moe_layer_bytes: dict[int, int] = {}
    moe_layer_experts: dict[int, set[int]] = {}
    dense_layer_bytes: dict[int, int] = {}
    other_bytes = 0
    _exl3_exp_re = re.compile(r"\.experts\.(\d+)\.")

    model_cfg = getattr(vllm_config, "model_config", None) if vllm_config is not None else None
    mm_cfg = getattr(model_cfg, "multimodal_config", None) if model_cfg is not None else None
    skip_vision = bool(getattr(mm_cfg, "language_model_only", False)) or (
        model_cfg is not None and not hasattr(getattr(model_cfg, "hf_config", None), "vision_config")
    )
    spec_cfg = getattr(vllm_config, "speculative_config", None) if vllm_config is not None else None
    skip_mtp = spec_cfg is None or str(getattr(spec_cfg, "method", "") or "").lower() != "mtp"

    for prefix, spec in index.layers.items():
        if skip_mtp and (prefix.startswith("mtp.") or ".mtp." in prefix):
            continue
        if skip_vision and (
            prefix.startswith(("model.visual.", "visual.", "model.vision_", "vision_"))
            or ".vision_tower." in prefix
            or ".vision_encoder." in prefix
        ):
            continue
        nbytes = _exl3_spec_bytes(spec)
        m = _EXL3_LAYER_RE.search(prefix)
        if m is None:
            other_bytes += nbytes
            continue
        idx = int(m.group(1))
        if ".experts." in prefix or ".block_sparse_moe.experts." in prefix:
            moe_layer_bytes[idx] = moe_layer_bytes.get(idx, 0) + nbytes
            em = _exl3_exp_re.search(prefix)
            if em is not None:
                moe_layer_experts.setdefault(idx, set()).add(int(em.group(1)))
        else:
            dense_layer_bytes[idx] = dense_layer_bytes.get(idx, 0) + nbytes

    # Estimate unquantized non-EXL3 weights (embeddings, norms, routers, unquantized heads).
    cfg = index.config or {}
    tc = cfg.get("text_config") or cfg
    vocab = int(tc.get("vocab_size", 0) or 0)
    hidden = int(tc.get("hidden_size", 0) or 0)
    est_embed = vocab * hidden * 2 if (vocab > 0 and hidden > 0) else 0
    if not bool(tc.get("tie_word_embeddings", False)) and not any(
        k.endswith("lm_head") for k in index.layers
    ):
        est_embed *= 2
    other_bytes += est_embed

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    offload_all = os.environ.get("KAILLM_CPU_OFFLOAD_ALL", "0").strip().lower() in ("1", "true", "yes")

    # Prefer offloading MoE experts when present (keeps attention + routers 100% in VRAM).
    if moe_layer_bytes:
        scaled_moe = {k: max(1, v // tp_size) for k, v in moe_layer_bytes.items()}
        non_moe = (other_bytes + sum(dense_layer_bytes.values())) // tp_size
        plan = plan_layer_offload(
            scaled_moe,
            non_layer_bytes=non_moe,
            free_vram_bytes=int(free_bytes),
            total_vram_bytes=int(total_bytes),
            force=(mode == "on"),
            offload_all=offload_all,
            kind="EXL3 MoE expert",
        )
        if plan.active:
            from .adaptive_expert_cache import plan_generic_adaptive_slots

            kv_reserve = default_kv_reserve_bytes(int(total_bytes))
            exp_vram_budget = 0 if offload_all else max(0, int(free_bytes) - non_moe - kv_reserve)
            layer_E = {k: len(v) for k, v in moe_layer_experts.items() if len(v) > 0}
            adaptive_slots = (
                plan_generic_adaptive_slots(scaled_moe, layer_E, exp_vram_budget)
                if (not offload_all and exp_vram_budget > 0 and len(layer_E) == len(scaled_moe))
                else None
            )
            if adaptive_slots:
                all_ids = tuple(sorted(scaled_moe.keys()))
                total_off_b = sum(int(scaled_moe[i]) for i in all_ids)
                avg_slots = sum(adaptive_slots.values()) / max(len(adaptive_slots), 1)
                avg_E = sum(layer_E.values()) / max(len(layer_E), 1)
                plan = OffloadPlan(
                    active=True,
                    offloaded_layer_ids=all_ids,
                    resident_layer_ids=(),
                    offloaded_bytes=total_off_b,
                    resident_bytes=0,
                    non_layer_bytes=plan.non_layer_bytes,
                    free_vram_bytes=plan.free_vram_bytes,
                    total_vram_bytes=plan.total_vram_bytes,
                    usable_host_ram_bytes=plan.usable_host_ram_bytes,
                    total_pool_bytes=plan.total_pool_bytes,
                    fits_in_pool=(plan.usable_host_ram_bytes <= 0) or (total_off_b <= plan.usable_host_ram_bytes),
                    kind=plan.kind,
                    warning=(
                        f"kaiLLM: model weights ({(plan.non_layer_bytes + total_off_b) / _GIB:.1f} GiB) exceed GPU VRAM "
                        f"({plan.free_vram_bytes / _GIB:.1f} GiB free / {plan.total_vram_bytes / _GIB:.1f} GiB total); "
                        f"enabling adaptive per-layer hot-expert VRAM cache (~{avg_slots:.0f}/{avg_E:.0f} slots/layer across "
                        f"{len(all_ids)} {plan.kind} layers, {exp_vram_budget / _GIB:.1f} GiB VRAM budget + "
                        f"{total_off_b / _GIB:.1f} GiB host RAM)."
                    ),
                    adaptive_cache_budget_bytes=int(exp_vram_budget),
                    adaptive_cache_slots=adaptive_slots,
                )
            downgrade_cudagraph_mode_for_cpu_offload(vllm_config, "EXL3 MoE CPU-RAM expert offload active")
            _emit_offload_warning(plan.warning)
        return plan, "moe"

    if dense_layer_bytes:
        scaled_dense = {k: max(1, v // tp_size) for k, v in dense_layer_bytes.items()}
        non_dense = other_bytes // tp_size
        plan = plan_layer_offload(
            scaled_dense,
            non_layer_bytes=non_dense,
            free_vram_bytes=int(free_bytes),
            total_vram_bytes=int(total_bytes),
            force=(mode == "on"),
            offload_all=offload_all,
            kind="EXL3 decoder",
        )
        if plan.active:
            downgrade_cudagraph_mode_for_cpu_offload(vllm_config, "EXL3 dense CPU-RAM layer offload active")
            _emit_offload_warning(plan.warning)
        return plan, "dense"

    return None, "none"


def attach_generic_gguf_adaptive_caches(
    model: torch.nn.Module,
    device: torch.device | str,
) -> int:
    """Allocate pre-sized per-layer hot-expert VRAM caches for offloaded generic GGUF MoE layers.

    Runs right after `model.load_weights(...)` and BEFORE vLLM KV cache profiling so vLLM sees
    exact steady-state VRAM usage and never over-allocates KV cache.
    """
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0

    candidates: list[tuple[int, torch.nn.Module, int]] = []
    for mod in model.modules():
        slots = int(getattr(mod, "_kaillm_adaptive_cache_slots", 0) or 0)
        if slots <= 0:
            continue
        w13 = getattr(mod, "w13_qweight", None)
        w2 = getattr(mod, "w2_qweight", None)
        if w13 is None or w2 is None or w13.is_cuda or w2.is_cuda:
            continue
        lid = int(getattr(mod, "_kaillm_adaptive_cache_layer_id", len(candidates)))
        candidates.append((lid, mod, slots))
    if not candidates:
        return 0

    from .adaptive_expert_cache import GenericGGUFExpertCacheLayer, plan_generic_adaptive_slots

    torch.cuda.empty_cache()
    free_now, total_vram = torch.cuda.mem_get_info(dev)
    kv_reserve = int(getattr(model, "_kaillm_adaptive_kv_reserve_bytes", 0) or default_kv_reserve_bytes(total_vram))
    # Leave explicit transient headroom for prefill staging + MoE activation scratch so high
    # `--gpu-memory-utilization` (e.g. 0.95) never OOMs on the first long prefill after profiling.
    prefill_headroom = 384 * _MIB
    planned_budget = int(getattr(model, "_kaillm_adaptive_cache_budget_bytes", 0) or 0)
    live_budget = max(0, int(free_now) - kv_reserve - prefill_headroom)
    eff_budget = min(planned_budget, live_budget) if planned_budget > 0 else live_budget

    layer_bytes: dict[int, int] = {}
    layer_E: dict[int, int] = {}
    mod_by_lid: dict[int, torch.nn.Module] = {}
    for lid, mod, _ in candidates:
        w13 = mod.w13_qweight
        w2 = mod.w2_qweight
        w3 = getattr(mod, "w3_qweight", None)
        nb = w13.numel() * w13.element_size() + w2.numel() * w2.element_size()
        if w3 is not None:
            nb += w3.numel() * w3.element_size()
        layer_bytes[lid] = int(nb)
        layer_E[lid] = int(w13.shape[0])
        mod_by_lid[lid] = mod

    final_slots = plan_generic_adaptive_slots(layer_bytes, layer_E, eff_budget)
    if not final_slots:
        return 0

    attached = 0
    total_vram_used = 0
    for lid in sorted(final_slots.keys()):
        mod = mod_by_lid[lid]
        n_slots = min(int(final_slots[lid]), int(getattr(mod, "_kaillm_adaptive_cache_slots", final_slots[lid])))
        if n_slots < 4:
            continue
        w3 = getattr(mod, "w3_qweight", None)
        cache = GenericGGUFExpertCacheLayer(
            lid,
            mod.w13_qweight.data,
            mod.w2_qweight.data,
            n_slots,
            dev,
            w3_host=None if w3 is None else w3.data,
        )
        mod._kaillm_adaptive_cache = cache
        total_vram_used += cache.vram_bytes
        attached += 1

    if attached > 0:
        avg_s = sum(getattr(mod_by_lid[l]._kaillm_adaptive_cache, "n_slots", 0) for l in final_slots if hasattr(mod_by_lid[l], "_kaillm_adaptive_cache")) / attached
        avg_e = sum(layer_E.values()) / max(len(layer_E), 1)
        print(
            f"kaiLLM adaptive_cache (generic GGUF MoE): attached to {attached} layers "
            f"(avg {avg_s:.1f}/{avg_e:.0f} slots/layer, {total_vram_used / _GIB:.2f} GiB VRAM; "
            f"live_free_before={free_now / _GIB:.2f} GiB, reserve={kv_reserve / _GIB:.2f} GiB)",
            file=sys.stderr,
            flush=True,
        )
    return attached


def attach_generic_exl3_adaptive_caches(
    model: torch.nn.Module,
    device: torch.device | str,
    offload_plan: OffloadPlan | None,
) -> int:
    """Allocate pre-sized per-layer hot-expert VRAM caches for offloaded EXL3 MoE layers."""
    dev = torch.device(device)
    if (
        offload_plan is None
        or not offload_plan.active
        or not offload_plan.adaptive_cache_slots
        or dev.type != "cuda"
        or not torch.cuda.is_available()
    ):
        return 0

    from .adaptive_expert_cache import GenericEXL3ExpertCacheLayer, plan_generic_adaptive_slots

    candidates: list[tuple[int, torch.nn.Module]] = []
    for name, mod in model.named_modules():
        if not getattr(mod, "exl3_cpu_offload", False):
            continue
        if not (hasattr(mod, "exl3_gates") and hasattr(mod, "exl3_ups") and hasattr(mod, "exl3_downs")):
            continue
        if not bool(getattr(mod, "exl3_uniform_shapes", True)) or bool(getattr(mod, "exl3_has_offset", False)):
            continue
        m = _EXL3_LAYER_RE.search(name)
        lid = int(m.group(1)) if m is not None else len(candidates)
        if lid in offload_plan.adaptive_cache_slots:
            candidates.append((lid, mod))
    if not candidates:
        return 0

    torch.cuda.empty_cache()
    free_now, total_vram = torch.cuda.mem_get_info(dev)
    kv_reserve = default_kv_reserve_bytes(total_vram)
    prefill_headroom = 384 * _MIB
    live_budget = max(0, int(free_now) - kv_reserve - prefill_headroom)
    eff_budget = (
        min(int(offload_plan.adaptive_cache_budget_bytes), live_budget)
        if offload_plan.adaptive_cache_budget_bytes > 0
        else live_budget
    )

    layer_bytes: dict[int, int] = {}
    layer_E: dict[int, int] = {}
    mod_by_lid: dict[int, torch.nn.Module] = {}
    for lid, mod in candidates:
        E = len(mod.exl3_gates)
        # Account for flat max-slot sizing so mixed-precision EXL3-KFC pools never exceed budget!
        max_slot_b = 0
        for parts in (mod.exl3_gates, mod.exl3_ups, mod.exl3_downs):
            max_slot_b += max(p.trellis.numel() * p.trellis.element_size() for p in parts)
            max_slot_b += max(p.suh.numel() * p.suh.element_size() for p in parts)
            max_slot_b += max(p.svh.numel() * p.svh.element_size() for p in parts)
        layer_bytes[lid] = int(max_slot_b * E)
        layer_E[lid] = int(E)
        mod_by_lid[lid] = mod

    final_slots = plan_generic_adaptive_slots(layer_bytes, layer_E, eff_budget)
    if not final_slots:
        return 0

    attached = 0
    total_vram_used = 0
    for lid in sorted(final_slots.keys()):
        mod = mod_by_lid[lid]
        n_slots = min(int(final_slots[lid]), int(offload_plan.adaptive_cache_slots.get(lid, final_slots[lid])))
        if n_slots < 4:
            continue
        cache = GenericEXL3ExpertCacheLayer(
            lid,
            list(mod.exl3_gates),
            list(mod.exl3_ups),
            list(mod.exl3_downs),
            n_slots,
            dev,
        )
        mod._kaillm_adaptive_cache = cache
        total_vram_used += cache.vram_bytes
        attached += 1

    if attached > 0:
        avg_s = sum(getattr(mod_by_lid[l]._kaillm_adaptive_cache, "n_slots", 0) for l in final_slots if hasattr(mod_by_lid[l], "_kaillm_adaptive_cache")) / attached
        avg_e = sum(layer_E.values()) / max(len(layer_E), 1)
        print(
            f"kaiLLM adaptive_cache (generic EXL3 MoE): attached to {attached} layers "
            f"(avg {avg_s:.1f}/{avg_e:.0f} slots/layer, {total_vram_used / _GIB:.2f} GiB VRAM; "
            f"live_free_before={free_now / _GIB:.2f} GiB, reserve={kv_reserve / _GIB:.2f} GiB)",
            file=sys.stderr,
            flush=True,
        )
    return attached
