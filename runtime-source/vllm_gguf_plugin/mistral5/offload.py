# SPDX-License-Identifier: Apache-2.0
"""Auto VRAM-Budgeted CPU-RAM Expert Offloading for Mistral 5 Nano (NemoChonk).

Supports both Chimachima (`itq-moe` trellis) and Dondon / public GGUFs (stock GGML
stacks: MXFP4, IQ2_XXS/XS/S, IQ3_XXS/S, Q2_K, Q3_K, etc.) on low-VRAM GPUs such as
RTX 3080 10 GB + 32 GB RAM, with zero load-time VRAM spike:

  1. Computes exact pending non-expert linear bytes + per-layer MoE bytes from GGUF
     headers before any expert tensor is moved to GPU.
  2. Pins as many full MoE layers (plus optional partial per-expert split at the
     boundary) into GPU VRAM as fit while reserving KV cache + CUDA-graph headroom.
  3. Places remaining MoE layers in pinned host RAM (falling back to zero-copy
     unpinned host/mmap backing for tail layers if host `MemAvailable` drops below
     the safety floor on 32 GB RAM hosts).
  4. Executes offloaded layers via three exact backends (`KAILLM_EXPERT_OFFLOAD_MODE`):
     - `cpu` (default in `auto`): persistent AVX2+FMA+F16C thread pool via CUDA Graph
       Host Nodes (`offload_fused_moe_cuda_async`, fused `up -> clamped_relu2 -> down`),
       optional concurrent dual-bus (`KAILLM_OFFLOAD_HYBRID_UVA_SLOTS`: CPU DDR4 + GPU
       PCIe UVA simultaneously), concurrent GPU-VRAM + CPU-DDR4 on partial layers, and
       double-buffered async PCIe DMA prefill into GPU Tensor Cores for `T > cpu_max_t`.
     - `zerocopy`: direct GPU CUDA kernels reading pinned host UVA aliases over PCIe.
     - `dma`: async H2D staging of only active `top-k` experts into tiny VRAM scratch.
"""
from __future__ import annotations

import ctypes
import gc
import os
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from ..inkling.expert_offload import (
    GIB,
    MIB,
    _HOST_JOBS_KEEP,
    _HostMoEJobC,
    _LayerMoEDescC,
    _StageDescC,
    _build_itq_stage_host_or_split,
    _get_cpu_iq_tables,
    _get_dma_staging_pair,
    _get_offload_stream,
    _get_pinned_scratch,
    _measure_pcie_gbps,
    get_cpu_lib,
    host_alias_any,
    pin_cpu_tensor,
    resolve_offload_mode,
)
from . import experts as m5ex

_DEFAULT_RESERVE_MIB = 2800
_DEFAULT_RESERVE_EXTENSIBLE_MIB = 3350
_DEFAULT_RESERVE_STANDARD_MIB = 1350
_DEFAULT_PIN_FLOOR_MIB = 3584

_HOST_PIN_PREFILL_PAIR: list[torch.Tensor] = []


def _get_prefill_host_pin_pair(nbytes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reusable tiny 2-slot pinned CPU bounce buffer for full-bandwidth async prefill DMA from mmap."""
    need = max(int(nbytes), 4 * MIB)
    if not _HOST_PIN_PREFILL_PAIR or int(_HOST_PIN_PREFILL_PAIR[0].numel()) < need:
        _HOST_PIN_PREFILL_PAIR.clear()
        _HOST_PIN_PREFILL_PAIR.append(torch.empty(need, dtype=torch.uint8, device="cpu", pin_memory=True))
        _HOST_PIN_PREFILL_PAIR.append(torch.empty(need, dtype=torch.uint8, device="cpu", pin_memory=True))
    return _HOST_PIN_PREFILL_PAIR[0], _HOST_PIN_PREFILL_PAIR[1]


def _host_mem_available_bytes() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return int(pages) * int(psize)
    except Exception:
        pass
    return 16 * GIB


def _tensor_nbytes(view, gname: str) -> int:
    manifest = getattr(view, "manifest", None) or {}
    if gname in manifest:
        desc = manifest[gname]
        comps = desc.get("components", {})
        tot = 0
        for cname in ("stream", "nvfp4"):
            tname = comps.get(cname)
            if tname and tname in view.tensors:
                tot += int(view.tensors[tname].data.nbytes)
        if tot > 0:
            return tot
    t = view.tensors.get(gname)
    return int(t.data.nbytes) if t is not None else 0


def _pending_linear_bytes(model, view, decode_bf16: bool) -> int:
    from .serve import M5LinearMethod

    tot = 0
    for mod in model.modules():
        qm = getattr(mod, "quant_method", None)
        if not isinstance(qm, M5LinearMethod) or getattr(mod, "m5_meta", None) is not None:
            continue
        if decode_bf16:
            tot += int(getattr(mod, "m5_rows", 0)) * int(getattr(mod, "m5_cols", 0)) * 2
            continue
        col_range = getattr(mod, "m5_col_range", None)
        full_cols = max(1, int(getattr(mod, "m5_full_cols", getattr(mod, "m5_cols", 1))))
        col_frac = ((col_range[1] - col_range[0]) / full_cols) if col_range is not None else 1.0
        for _, _, gname, g0, g1 in getattr(mod, "m5_src", ()):
            if g1 <= g0:
                continue
            t = view.tensors.get(gname)
            if t is None:
                continue
            total_rows = max(1, int(t.shape[1]) if len(t.shape) >= 2 else int(t.shape[0]))
            tot += int(int(t.data.nbytes) * ((g1 - g0) / total_rows) * col_frac)
    return tot


def _expert_names(view, blk: int) -> tuple[str, str]:
    if view is not None and hasattr(view, "expert_tensor_names"):
        return view.expert_tensor_names(blk)
    return f"blk.{blk}.{m5ex.UP}", f"blk.{blk}.{m5ex.DOWN}"


def _cpu_cost_weight(view, blk: int) -> float:
    """Relative CPU decode cost per byte for smart GPU-pin ordering (slowest-on-CPU first)."""
    up_name, dn_name = _expert_names(view, blk)
    manifest = getattr(view, "manifest", None) or {}
    if up_name in manifest or dn_name in manifest:
        # ITQ: larger byte size means higher avg bitrate -> prioritize heavier layers on GPU
        return float(_tensor_nbytes(view, up_name) + _tensor_nbytes(view, dn_name))
    # GGML: MXFP4 (39) is largest (~1.4 GB/layer); IQ3_S/IQ2_S/IQ2_XS/IQ2_XXS have LUT cost
    type_cost = {
        39: 1.35,  # MXFP4 (largest bytes/tok)
        21: 1.30,  # IQ3_S
        18: 1.20,  # IQ3_XXS
        22: 1.15,  # IQ2_S
        17: 1.10,  # IQ2_XS
        16: 1.05,  # IQ2_XXS
        11: 1.10,  # Q3_K
        10: 0.95,  # Q2_K
    }
    cost = 0.0
    for nm in (up_name, dn_name):
        t = view.tensors.get(nm)
        if t is not None:
            cost += float(t.data.nbytes) * type_cost.get(int(t.tensor_type), 1.0)
    return cost


@dataclass
class M5OffloadPlan:
    active: bool = False
    mode: str = "cpu"
    block_vram_experts: dict[int, list[int]] = field(default_factory=dict)
    block_host_experts: dict[int, list[int]] = field(default_factory=dict)
    block_pin_host: dict[int, bool] = field(default_factory=dict)
    block_bytes: dict[int, int] = field(default_factory=dict)
    adaptive_specs: dict[int, Any] = field(default_factory=dict)
    adaptive_manager: Any = None
    total_expert_bytes: int = 0
    vram_expert_bytes: int = 0
    host_expert_bytes: int = 0
    pinned_host_bytes: int = 0
    summary: str = ""

    def is_block_offloaded(self, blk: int) -> bool:
        return self.active and (
            len(self.block_host_experts.get(blk, ())) > 0 or blk in self.adaptive_specs
        )


def plan_m5_offload(model, view, *, device: str | torch.device = "cuda",
                    decode_bf16: bool = False) -> M5OffloadPlan:
    """Compute exact per-block VRAM/CPU placement plan for Mistral 5 routed experts."""
    env = os.environ.get("KAILLM_EXPERT_OFFLOAD", "auto").strip().lower()
    if env in ("0", "false", "no", "off"):
        return M5OffloadPlan(active=False)
    force_on = env in ("1", "true", "yes", "on")

    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return M5OffloadPlan(active=False)
    if not hasattr(view, "reader") or not hasattr(view, "tensors"):
        return M5OffloadPlan(active=False)

    from ..inkling.tq_gyro import TQ_TYPES
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    moe_mods: list[tuple[int, Any]] = []
    for mod in model.modules():
        if isinstance(mod, RoutedExperts) and getattr(mod, "m5_block", None) is not None:
            moe_mods.append((int(mod.m5_block), mod))
    if not moe_mods:
        return M5OffloadPlan(active=False)
    moe_mods.sort(key=lambda pair: pair[0])

    # Estimate per-block bytes (respecting TP/EP expert sharding if active)
    block_bytes: dict[int, int] = {}
    block_E: dict[int, int] = {}
    for blk, mod in moe_mods:
        E, _, _ = getattr(mod, "m5_shape", (512, 768, 4096))
        gE, _, _ = getattr(mod, "m5_global_shape", (E, 768, 4096))
        frac = float(E) / max(1, int(gE))
        up_name, dn_name = _expert_names(view, blk)
        tu = view.tensors.get(up_name)
        td = view.tensors.get(dn_name)
        if (tu is not None and int(tu.tensor_type) in TQ_TYPES) or (td is not None and int(td.tensor_type) in TQ_TYPES):
            return M5OffloadPlan(active=False)
        up_b = _tensor_nbytes(view, up_name)
        dn_b = _tensor_nbytes(view, dn_name)
        block_bytes[blk] = int((up_b + dn_b) * frac)
        block_E[blk] = int(E)

    total_exp = sum(block_bytes.values())
    pending_lin = _pending_linear_bytes(model, view, decode_bf16)

    # Flush PyTorch's CUDA caching allocator (releases dead BF16 embed_tokens / adopted weights from initialize_model!)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    free_vram, total_vram = torch.cuda.mem_get_info(dev)
    used_now = total_vram - free_vram

    util = 0.90
    extensible_kv: bool | None = None
    try:
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
        if vcfg is not None and getattr(vcfg, "cache_config", None) is not None:
            cc = vcfg.cache_config
            util = float(cc.gpu_memory_utilization)
            extensible_kv = getattr(cc, "enable_extensible_kv_cache", None)
    except Exception:
        pass

    reserve_env = os.environ.get("KAILLM_M5_OFFLOAD_RESERVE_MIB", "").strip()
    if reserve_env:
        reserve_bytes = int(float(reserve_env) * MIB)
    elif extensible_kv is False:
        reserve_bytes = max(_DEFAULT_RESERVE_STANDARD_MIB * MIB, int(0.13 * total_vram))
    else:
        reserve_bytes = max(_DEFAULT_RESERVE_EXTENSIBLE_MIB * MIB, int(0.16 * total_vram))

    # Account for small GPU metadata per offloaded layer (~2 MiB/layer)
    meta_overhead = len(moe_mods) * 2 * MIB
    usable_ceiling = int(total_vram * util) - reserve_bytes
    exp_vram_budget = max(0, usable_ceiling - used_now - pending_lin - meta_overhead)

    # Optional explicit cap on GPU expert layers (useful for reproducible benchmarking)
    max_gpu_layers_env = os.environ.get("KAILLM_M5_GPU_EXPERT_LAYERS", "").strip()
    max_gpu_layers: int | None = int(max_gpu_layers_env) if max_gpu_layers_env else None

    if not force_on and max_gpu_layers is None and total_exp <= exp_vram_budget:
        return M5OffloadPlan(active=False, total_expert_bytes=total_exp)

    mode = resolve_offload_mode()
    order_pref = os.environ.get("KAILLM_M5_OFFLOAD_ORDER", "auto").strip().lower()
    blocks = [blk for blk, _ in moe_mods]
    if order_pref == "first":
        ranked = list(blocks)
    elif order_pref == "heavy_first":
        ranked = sorted(blocks, key=lambda b: (-block_bytes[b], b))
    else:
        # auto / slow_first: pin highest CPU-cost layers into GPU VRAM first
        ranked = sorted(blocks, key=lambda b: (-_cpu_cost_weight(view, b), b))

    plan = M5OffloadPlan(
        active=True,
        mode=mode,
        block_bytes=block_bytes,
        total_expert_bytes=total_exp,
    )

    # Check if general Strata-inspired Adaptive Per-Layer Hot-Expert VRAM Cache should activate!
    # Distributes exp_vram_budget across ALL MoE layers as fixed-address shadow-slot LRU pools,
    # raising VRAM hit rate from ~7-10% (static 1-2 layers) to ~55-68% with zero CUDA-graph breaks.
    adaptive_specs = None
    if max_gpu_layers is None and mode == "cpu" and exp_vram_budget > 0:
        from .. import yaqa_gguf as yg
        from ..adaptive_expert_cache import AdaptiveExpertCacheManager, plan_adaptive_layer_specs

        manifest = getattr(view, "manifest", None) or {}
        layer_infos: dict[int, dict[str, Any]] = {}
        ok_all = True
        for blk, mod in moe_mods:
            E = block_E[blk]
            gE, _, _ = getattr(mod, "m5_global_shape", (E, 768, 4096))
            if E != int(gE):
                ok_all = False  # TP/EP sharded experts keep static path
                break
            up_name, dn_name = _expert_names(view, blk)
            if up_name in manifest and dn_name in manifest:
                du, dd = manifest[up_name], manifest[dn_name]
                fu = yg.itq_moe_formats(du)
                fd = yg.itq_moe_formats(dd)
                ou = yg.itq_moe_offsets(du)
                od = yg.itq_moe_offsets(dd)
                up_w = [(ou[i + 1] - ou[i]) // 4 for i in range(E)]
                dn_w = [(od[i + 1] - od[i]) // 4 for i in range(E)]
                up_c = [0 if V == 0 else (bps if V == 4 else 32 + bps) for V, bps in fu]
                dn_c = [0 if V == 0 else (bps if V == 4 else 32 + bps) for V, bps in fd]
                _, m_u, n_u = du["shape"]
                _, m_d, n_d = dd["shape"]
                meta_b = 32
                if "post_output_scale" in du.get("components", {}):
                    meta_b += int(m_u) * 4
                if "post_output_scale" in dd.get("components", {}):
                    meta_b += int(m_d) * 4
                if "post_input_scale" in dd.get("components", {}):
                    meta_b += int(n_d) * 4
                layer_infos[blk] = {
                    "kind": "itq", "E": E, "total_bytes": block_bytes[blk],
                    "up_words": up_w, "dn_words": dn_w, "up_codes": up_c, "dn_codes": dn_c,
                    "meta_bytes_per_slot": meta_b,
                }
            else:
                tu = view.tensors.get(up_name)
                td = view.tensors.get(dn_name)
                if tu is None or td is None:
                    ok_all = False
                    break
                layer_infos[blk] = {
                    "kind": "ggml", "E": E, "total_bytes": block_bytes[blk],
                    "up_bytes_per_exp": int(tu.data.nbytes) // max(E, 1),
                    "dn_bytes_per_exp": int(td.data.nbytes) // max(E, 1),
                    "cpu_cost": _cpu_cost_weight(view, blk) / max(block_bytes[blk], 1),
                }
        if ok_all and layer_infos:
            n_sh = max(1, int(os.environ.get("KAILLM_ADAPTIVE_CACHE_SHADOW_SLOTS", "1")))
            adaptive_specs = plan_adaptive_layer_specs(layer_infos, exp_vram_budget, n_shadow_per_tier=n_sh)

    remaining_vram = exp_vram_budget
    gpu_full_count = 0
    partial_count = 0
    if adaptive_specs is not None:
        from ..adaptive_expert_cache import AdaptiveExpertCacheManager

        plan.adaptive_specs = adaptive_specs
        plan.adaptive_manager = AdaptiveExpertCacheManager(dev)
        for blk in blocks:
            E = block_E[blk]
            plan.block_vram_experts[blk] = []
            plan.block_host_experts[blk] = list(range(E))
            plan.vram_expert_bytes += adaptive_specs[blk].total_bytes
            plan.host_expert_bytes += block_bytes[blk]
    else:
        for blk in ranked:
            E = block_E[blk]
            b_tot = block_bytes[blk]
            if max_gpu_layers is not None and gpu_full_count >= max_gpu_layers:
                plan.block_vram_experts[blk] = []
                plan.block_host_experts[blk] = list(range(E))
                plan.host_expert_bytes += b_tot
                continue
            if b_tot <= remaining_vram and (max_gpu_layers is None or gpu_full_count < max_gpu_layers):
                plan.block_vram_experts[blk] = list(range(E))
                plan.block_host_experts[blk] = []
                remaining_vram -= b_tot
                plan.vram_expert_bytes += b_tot
                gpu_full_count += 1
            elif (max_gpu_layers is None and remaining_vram >= max(b_tot // 8, 96 * MIB)
                  and os.environ.get("KAILLM_M5_PARTIAL_LAYER", "1") != "0"):
                n_v = max(1, min(E - 1, int(E * (remaining_vram / max(b_tot, 1)))))
                plan.block_vram_experts[blk] = list(range(n_v))
                plan.block_host_experts[blk] = list(range(n_v, E))
                v_b = int(b_tot * (n_v / E))
                plan.vram_expert_bytes += v_b
                plan.host_expert_bytes += b_tot - v_b
                remaining_vram = 0
                partial_count += 1
            else:
                plan.block_vram_experts[blk] = []
                plan.block_host_experts[blk] = list(range(E))
                plan.host_expert_bytes += b_tot

    # Decide which offloaded layers can safely use pin_memory=True without starving 32 GB host RAM.
    # In `cpu` mode, zero-copy mmap avoids cudaHostAlloc compaction stalls & double-buffering on <= 32 GB hosts;
    # only pin when `mode == "zerocopy"`, `KAILLM_M5_PIN_HOST=1`, or explicit `HYBRID_UVA_SLOTS > 0` with ample RAM.
    pin_env = os.environ.get("KAILLM_M5_PIN_HOST", "auto").strip().lower()
    uva_env = os.environ.get("KAILLM_OFFLOAD_HYBRID_UVA_SLOTS", "0").strip().lower()
    want_uva = (mode == "zerocopy") or (uva_env not in ("", "0", "off", "false", "none"))
    pin_floor = int(float(os.environ.get("KAILLM_M5_HOST_PIN_FLOOR_MIB", "4608")) * MIB)
    mem_avail = _host_mem_available_bytes()
    if pin_env in ("0", "false", "no", "off"):
        pin_budget = 0
    elif pin_env in ("1", "true", "yes", "on"):
        pin_budget = max(0, mem_avail - 2560 * MIB)
    elif want_uva:
        # Cap pinned weights to <= 65% of available RAM so Linux kernel never stalls in cudaHostAlloc compaction
        pin_budget = max(0, min(int(mem_avail * 0.65), mem_avail - pin_floor))
    else:
        pin_budget = 0

    pinned_layers = 0
    unpinned_layers = 0
    for blk in blocks:
        if not plan.is_block_offloaded(blk):
            plan.block_pin_host[blk] = False
            continue
        b_tot = block_bytes[blk]
        if b_tot <= pin_budget:
            plan.block_pin_host[blk] = True
            pin_budget -= b_tot
            plan.pinned_host_bytes += b_tot
            pinned_layers += 1
        else:
            plan.block_pin_host[blk] = False
            unpinned_layers += 1

    n_off = len(blocks) - gpu_full_count
    if plan.adaptive_specs:
        avg_act = sum(s.total_active for s in plan.adaptive_specs.values()) / max(len(plan.adaptive_specs), 1)
        avg_sh = sum(s.total_slots - s.total_active for s in plan.adaptive_specs.values()) / max(len(plan.adaptive_specs), 1)
        plan.summary = (
            f"mode={mode} adaptive_cache={len(plan.adaptive_specs)}/{len(blocks)} "
            f"(avg_slots={avg_act:.1f}+{avg_sh:.1f}shadow/layer, pinned={pinned_layers}, mmap={unpinned_layers}) "
            f"vram_exp={plan.vram_expert_bytes / GIB:.2f}GiB host_exp={plan.host_expert_bytes / GIB:.2f}GiB "
            f"(pending_lin={pending_lin / GIB:.2f}GiB, reserve={reserve_bytes / GIB:.2f}GiB, "
            f"host_avail={mem_avail / GIB:.2f}GiB)"
        )
    else:
        plan.summary = (
            f"mode={mode} gpu_full={gpu_full_count}/{len(blocks)} partial={partial_count} "
            f"offloaded={n_off} (pinned={pinned_layers}, mmap/unpinned={unpinned_layers}) "
            f"vram_exp={plan.vram_expert_bytes / GIB:.2f}GiB host_exp={plan.host_expert_bytes / GIB:.2f}GiB "
            f"(pending_lin={pending_lin / GIB:.2f}GiB, reserve={reserve_bytes / GIB:.2f}GiB, "
            f"host_avail={mem_avail / GIB:.2f}GiB)"
        )
    print(
        f"kaiLLM: Mistral 5 experts ({total_exp / GIB:.2f} GiB) exceed available VRAM "
        f"({exp_vram_budget / GIB:.2f} GiB budget) — auto-offloading to CPU+VRAM (may be slower than full VRAM): "
        f"{plan.summary}",
        file=sys.stderr,
        flush=True,
    )
    return plan


def _build_ggml_stage_host_or_split(tensor, device: torch.device, vram_experts: list[int],
                                    mode: str, *, allow_pin: bool = True,
                                    expert_indices=None):
    """Build a host-resident (pinned or zero-copy mmap) GGML ExpertStage + optional VRAM sub-stage."""
    from ..inkling.iq_cuda import can_run_gguf_moe_cuda
    from ..inkling.moe import ExpertStage

    ne = [int(x) for x in tensor.shape]
    while len(ne) > 3 and ne[-1] == 1:
        ne.pop()
    E, rows, cols = reversed(ne)
    typ = int(tensor.tensor_type)
    arr = np.asarray(tensor.data)
    sel = None if expert_indices is None else (
        expert_indices if isinstance(expert_indices, slice) else m5ex._normalize_expert_indices(expert_indices, E)
    )

    if typ in m5ex._FLOAT_DTYPES:
        np_dtype = m5ex._FLOAT_DTYPES[typ]
        if np_dtype is None:
            view = arr.view(np.uint8).reshape(E, rows, cols * 2)
            part = view if sel is None else np.ascontiguousarray(view[sel])
            raw_cpu = torch.from_numpy(part).view(torch.bfloat16)
        else:
            view = arr.reshape(E, rows, cols)
            part = view if sel is None else np.ascontiguousarray(view[sel], dtype=np_dtype)
            raw_cpu = torch.from_numpy(part)
    else:
        view = arr.view(np.uint8).reshape(E, rows, -1)
        part = view if sel is None else np.ascontiguousarray(view[sel])
        raw_cpu = torch.from_numpy(part)

    if allow_pin:
        cpu_data = pin_cpu_tensor(raw_cpu)
        pinned = True
    else:
        # Zero-copy directly onto GGUF mmap buffer when host RAM is tight!
        cpu_data = raw_cpu if raw_cpu.is_contiguous() else raw_cpu.contiguous()
        pinned = False

    stage = ExpertStage(typ, cpu_data, rows, cols, None)
    stage._cpu_data = cpu_data
    stage._cpu_scale = None
    stage._host_pinned = pinned
    stage._offloaded = True
    stage._offload_mode = mode
    stage._vram_substage = None

    if vram_experts:
        idx_t = torch.tensor(vram_experts, dtype=torch.long)
        v_data = cpu_data[idx_t].contiguous()
        stage._vram_substage = ExpertStage(typ, v_data, rows, cols, None).to(device)

    if pinned and mode in ("zerocopy", "cpu"):
        alias, _ = host_alias_any(cpu_data, already_pinned=True)
        stage.data = alias
        if (stage.data.dtype == torch.uint8 or (stage.type == 30 and stage.data.dtype == torch.bfloat16)
                or (stage.type == 1 and stage.data.dtype == torch.float16)) \
                and can_run_gguf_moe_cuda(stage.type, stage.cols):
            stage._gguf_moe_cuda = True
        stage.iq_packed = None
    else:
        stage.data = cpu_data
        stage._gguf_moe_cuda = False
        stage.iq_packed = None

    return stage


def _run_prefill_dma_gguf_stage(stage, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
    """Double-buffered async PCIe DMA chunked prefill for a Mistral 5 GGML ExpertStage."""
    from ..inkling import blackwell
    from ..inkling.iq_cuda import (
        _IQ256_INFO,
        _SIMPLE_NAMES,
        _simple_lib,
        build_expert_tiles_chunk_gpu,
        default_expert_chunk,
        get_fp16_workspace,
        library_iq_ext,
        sort_tokens_by_expert,
    )
    from ..inkling.moe_triton import grouped_moe_triton
    from ..triton.gemm.iq_quant.iq_tables import get_iq_table_tensors

    dev = x.device
    main_s = torch.cuda.current_stream(dev)
    copy_s = _get_offload_stream(dev)
    T, k = ids.shape
    R = T * k
    E = stage.E
    qt = int(stage.type)
    rows, cols = stage.rows, stage.cols
    row_bytes = stage._cpu_data.shape[2]
    elem_size = stage._cpu_data.element_size()

    ids32 = ids.reshape(-1).to(torch.int32).contiguous()
    perm, offs = sort_tokens_by_expert(ids32, E)
    perm32 = perm.to(torch.int32)
    bm = 64 if (R >= 8192 or (not blackwell.has_tensor_cores(dev) and R >= 2048)) else 32
    e_chunk = min(default_expert_chunk(dev, E), int(os.getenv("KAILLM_M5_PREFILL_E_CHUNK", "8")))

    out = torch.empty((R, rows), dtype=torch.float32, device=dev)
    xin_fp16 = x.to(torch.float16).contiguous()
    w_buf_full = get_fp16_workspace(dev, e_chunk, rows, cols)
    tables = get_iq_table_tensors(dev) if qt in _IQ256_INFO else None

    chunk_bytes = e_chunk * rows * row_bytes * elem_size
    stg0, stg1 = _get_dma_staging_pair(dev, chunk_bytes)
    stgs = (stg0, stg1)
    host_pins = None if stage._host_pinned else _get_prefill_host_pin_pair(chunk_bytes)
    cpu_lib = None if stage._host_pinned else get_cpu_lib()
    evs = [torch.cuda.Event(), torch.cuda.Event()]
    comp_evs = [torch.cuda.Event(), torch.cuda.Event()]
    # Skip chunks with zero routed tokens (big speedup for small/medium prefill T=32..256!)
    offs_cpu = offs.cpu().tolist()
    chunks = []
    for e0 in range(0, E, e_chunk):
        e1 = min(E, e0 + e_chunk)
        r0 = 0 if e0 == 0 else offs_cpu[e0 - 1]
        r1 = offs_cpu[e1 - 1]
        if r1 > r0:
            chunks.append(e0)

    def _launch_dma(ci: int):
        e_start = chunks[ci]
        e_count = min(e_chunk, E - e_start)
        slot = ci & 1
        nbytes = e_count * rows * row_bytes * elem_size
        if host_pins is not None:
            if ci >= 2:
                evs[slot].synchronize()
            src_t = stage._cpu_data[e_start : e_start + e_count]
            pin_view = host_pins[slot][:nbytes]
            if cpu_lib is not None and hasattr(cpu_lib, "offload_copy_parallel"):
                cpu_lib.offload_copy_parallel(pin_view.data_ptr(), src_t.data_ptr(), nbytes)
            else:
                pin_view.view(src_t.dtype).view_as(src_t).copy_(src_t)
            with torch.cuda.stream(copy_s):
                if ci >= 2:
                    copy_s.wait_event(comp_evs[slot])
                dst = stgs[slot][:nbytes].view(stage._cpu_data.dtype).view(e_count, rows, row_bytes)
                dst.copy_(pin_view.view(stage._cpu_data.dtype).view(e_count, rows, row_bytes), non_blocking=True)
                evs[slot].record(copy_s)
        else:
            with torch.cuda.stream(copy_s):
                if ci >= 2:
                    copy_s.wait_event(comp_evs[slot])
                dst = stgs[slot][:nbytes].view(stage._cpu_data.dtype).view(e_count, rows, row_bytes)
                dst.copy_(stage._cpu_data[e_start : e_start + e_count], non_blocking=True)
                evs[slot].record(copy_s)

    copy_s.wait_stream(main_s)
    if chunks:
        _launch_dma(0)

    for ci, e_start in enumerate(chunks):
        e_count = min(e_chunk, E - e_start)
        slot = ci & 1
        if ci + 1 < len(chunks):
            _launch_dma(ci + 1)

        main_s.wait_event(evs[slot])
        nbytes = e_count * rows * row_bytes * elem_size
        w_q = stgs[slot][:nbytes].view(stage._cpu_data.dtype).view(e_count, rows, row_bytes)
        w_chunk = w_buf_full[:e_count]
        t0, t1, te = build_expert_tiles_chunk_gpu(offs, R, e_start, e_count, bm)
        c_stream = main_s.cuda_stream

        if qt == 30:
            w_chunk.copy_(w_q.to(torch.float16))
        elif qt == 1:
            w_chunk.copy_(w_q)
        elif qt == 0:
            w_chunk.copy_(w_q.to(torch.float16))
        elif qt in _SIMPLE_NAMES:
            fn = getattr(_simple_lib(dev, qt), f"{_SIMPLE_NAMES[qt]}_decode_fp16_chunk")
            rc = fn(w_q.data_ptr(), 0, w_chunk.data_ptr(), 0, e_count, rows, cols, 1.0, c_stream)
            if rc:
                raise RuntimeError(f"M5 offload prefill decode({qt}) failed: rc={rc}")
        elif qt == 20:
            rc = library_iq_ext(dev).iq4_nl_decode_fp16_chunk(
                w_q.data_ptr(), 0, w_chunk.data_ptr(), 0, e_count, rows, cols, 1.0, c_stream
            )
            if rc:
                raise RuntimeError(f"M5 offload prefill decode({qt}) failed: rc={rc}")
        elif qt in _IQ256_INFO:
            nm, gkey, skey = _IQ256_INFO[qt]
            sptr = tables[skey].data_ptr() if skey else 0
            fn = getattr(library_iq_ext(dev), f"{nm}_decode_fp16_chunk")
            rc = fn(
                w_q.data_ptr(), tables[gkey].data_ptr(), sptr, 0, w_chunk.data_ptr(),
                0, e_count, rows, cols, 1.0, c_stream,
            )
            if rc:
                raise RuntimeError(f"M5 offload prefill decode({qt}) failed: rc={rc}")
        else:
            from .. import ops

            w_chunk.copy_(ops.ggml_dequantize(w_q.contiguous(), qt, e_count * rows, cols, torch.float16).view(
                e_count, rows, cols
            ))
        comp_evs[slot].record(main_s)

        grouped_moe_triton(
            xin_fp16, w_chunk, perm32, t0, t1, te,
            top_k=k, shared_x=shared, x_is_sorted=False, scatter_y=True,
            scalar_scale=1.0, bm=bm, out=out, offs=offs, e_start=e_start,
        )
    return out


def _run_prefill_dma_itq_stage(stage, x: torch.Tensor, ids: torch.Tensor, shared: bool) -> torch.Tensor:
    """Double-buffered async PCIe DMA chunked prefill for a Mistral 5 ITQExpertStage."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    from ..inkling import blackwell, itq_moe_fast
    from ..inkling.iq_moe_cuda import get_shared_moe_workspace
    from ..inkling.itq_moe import _check, _default_prefill_mode, _itq_x_dtype, _lib, _lut_neg_safe
    from ..inkling.itq_moe_prefill import moe_dense_bf16_fast, moe_dense_fp16_fast, moe_dense_i8_blk128

    dev = x.device
    main_s = torch.cuda.current_stream(dev)
    copy_s = _get_offload_stream(dev)
    lib = _lib(dev)
    flib = itq_moe_fast.library(dev)
    T, k = ids.shape
    R = T * k
    E = stage.E

    ids_itq = _lut_neg_safe(stage.itq_id_lut, ids) if stage.nv_experts else ids
    xin, pis_ptr = stage._prepared_input(x, ids_itq, shared)
    rows_act = xin.shape[0]
    xin, x_code = _itq_x_dtype(xin)
    pf_mode = _default_prefill_mode(dev)
    use_i8 = (pf_mode == "int8_128" and stage.block_in in (128, 256) and stage.n % 128 == 0)
    use_fp16 = (pf_mode == "fp16")
    if use_i8:
        xq = torch.empty((rows_act, stage.n), dtype=torch.int8, device=dev)
        xs = torch.empty((rows_act, stage.n // 128), dtype=torch.float32, device=dev)
        _check(lib.itq_prep_blk128_i8(
            xin.data_ptr(), x_code, pis_ptr, stage.su.data_ptr(),
            xq.data_ptr(), xs.data_ptr(), rows_act, stage.n,
            xin.stride(0), stage.block_in, main_s.cuda_stream,
        ), "m5_offload_itq_prep_blk128_i8")
        xr = None
    elif use_fp16:
        xq = xs = None
        xr = torch.empty((rows_act, stage.n), dtype=torch.float16, device=dev)
        _check(lib.itq_prep_fast_f16(
            xin.data_ptr(), x_code, pis_ptr, stage.su.data_ptr(),
            xr.data_ptr(), rows_act, stage.n,
            xin.stride(0), stage.block_in, main_s.cuda_stream,
        ), "m5_offload_itq_prep_fast_f16")
    else:
        xq = xs = None
        xr = torch.empty((rows_act, stage.n), dtype=torch.bfloat16, device=dev)
        _check(lib.itq_prep_fast_bf16(
            xin.data_ptr(), x_code, pis_ptr, stage.su.data_ptr(),
            xr.data_ptr(), rows_act, stage.n,
            xin.stride(0), stage.block_in, main_s.cuda_stream,
        ), "m5_offload_itq_prep_fast_bf16")

    route = (ids_itq if shared else ids_itq.reshape(-1, 1)).to(torch.int32)
    block_m = 64 if (R > 4096 or (not blackwell.has_tensor_cores(dev) and R >= 2048)) else 32
    sorted_ids, expert_ids, _ = moe_align_block_size(route, block_m, E)

    e_chunk = int(os.getenv("KAILLM_M5_ITQ_PREFILL_E_CHUNK", "8"))
    # Skip empty expert chunks on small/medium prompts (e.g., T=32..256 saves 2-5x PCIe traffic!)
    if R < E * 4:
        e_counts = torch.bincount(ids_itq.reshape(-1).clamp_min(0).long(), minlength=E).cpu().tolist()
        chunks = [e0 for e0 in range(0, E, e_chunk) if any(e_counts[e0 : min(E, e0 + e_chunk)])]
    else:
        chunks = list(range(0, E, e_chunk))
    max_chunk_words = max(
        stage.word_end_host[min(E, e0 + e_chunk) - 1] - stage.word_off_host[e0]
        for e0 in chunks
    ) if chunks else 0
    max_chunk_bytes = max(max_chunk_words * 4, 4096)
    stg0, stg1 = _get_dma_staging_pair(dev, max_chunk_bytes)
    stgs = (stg0, stg1)
    host_pins = None if stage._host_pinned else _get_prefill_host_pin_pair(max_chunk_bytes)
    cpu_lib = None if stage._host_pinned else get_cpu_lib()
    evs = [torch.cuda.Event(), torch.cuda.Event()]
    comp_evs = [torch.cuda.Event(), torch.cuda.Event()]
    woff_local_bufs = [torch.empty(e_chunk, dtype=torch.int64, device=dev) for _ in range(2)]

    def _launch_dma(ci: int):
        e0 = chunks[ci]
        e1 = min(E, e0 + e_chunk)
        slot = ci & 1
        w0 = stage.word_off_host[e0]
        w1 = stage.word_end_host[e1 - 1]
        nbytes = (w1 - w0) * 4
        if host_pins is not None and nbytes > 0:
            if ci >= 2:
                evs[slot].synchronize()
            pin_view = host_pins[slot][:nbytes]
            src_ptr = int(stage._cpu_words.data_ptr()) + w0 * 4
            if cpu_lib is not None and hasattr(cpu_lib, "offload_copy_parallel"):
                cpu_lib.offload_copy_parallel(pin_view.data_ptr(), src_ptr, nbytes)
            else:
                pin_view.view(torch.int32).copy_(stage._cpu_words[w0:w1])
            with torch.cuda.stream(copy_s):
                if ci >= 2:
                    copy_s.wait_event(comp_evs[slot])
                dst_w = stgs[slot][:nbytes].view(torch.int32)
                dst_w.copy_(pin_view.view(torch.int32), non_blocking=True)
                evs[slot].record(copy_s)
        else:
            with torch.cuda.stream(copy_s):
                if ci >= 2:
                    copy_s.wait_event(comp_evs[slot])
                if w1 > w0:
                    dst_w = stgs[slot][:nbytes].view(torch.int32)
                    dst_w.copy_(stage._cpu_words[w0:w1], non_blocking=True)
                evs[slot].record(copy_s)

    copy_s.wait_stream(main_s)
    if chunks:
        _launch_dma(0)

    t4, t2 = stage.tables.get(4), stage.tables.get(2)
    out = torch.empty((R, stage.m), device=dev, dtype=torch.float32)

    for ci, e0 in enumerate(chunks):
        e1 = min(E, e0 + e_chunk)
        ec = e1 - e0
        slot = ci & 1
        if ci + 1 < len(chunks):
            _launch_dma(ci + 1)

        main_s.wait_event(evs[slot])
        w0 = stage.word_off_host[e0]
        woff_c = woff_local_bufs[slot][:ec]
        woff_c.copy_(stage.woff[e0:e1] - w0)
        w8_c = get_shared_moe_workspace(dev, ec * stage.m * stage.n).view(torch.int8).view(ec, stage.m, stage.n)
        fmt_ptr = stage.fmt.data_ptr() + 4 * e0
        _check(flib.itq_decode_i8_all_128b(
            stgs[slot].data_ptr(), woff_c.data_ptr(), fmt_ptr,
            None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
            w8_c.data_ptr(), ec, stage.m, stage.n, main_s.cuda_stream,
        ), "m5_offload_itq_decode_i8_128b")
        comp_evs[slot].record(main_s)

        eids_c = torch.where((expert_ids >= e0) & (expert_ids < e1), expert_ids - e0,
                             torch.full_like(expert_ids, -1))
        if use_i8:
            moe_dense_i8_blk128(
                xq, xs, w8_c, stage.wscale[e0:e1], sorted_ids, eids_c,
                stage.m, k if shared else 1, R, block_m=block_m, out=out,
            )
        elif use_fp16:
            moe_dense_fp16_fast(
                xr, w8_c, stage.wscale[e0:e1], sorted_ids, eids_c,
                stage.m, k if shared else 1, R, block_m=block_m, out=out,
            )
        else:
            moe_dense_bf16_fast(
                xr, w8_c, stage.wscale[e0:e1], sorted_ids, eids_c,
                stage.m, k if shared else 1, R, block_m=block_m, out=out,
            )

    return stage._finish(out, ids_itq, None)


class M5OffloadedExperts:
    """Drop-in replacement for `Relu2Experts` when a Mistral 5 MoE block is offloaded to CPU+VRAM."""

    def __init__(self, up_stage, down_stage, *, blk: int, clamp: float, round_dtype: torch.dtype | None,
                 vram_experts: list[int], host_experts: list[int], mode: str, device: torch.device,
                 expert_offset: int = 0, global_num_experts: int | None = None,
                 expert_map: torch.Tensor | None = None,
                 adaptive_cache=None, adaptive_manager=None):
        from ..inkling.itq_moe import ITQExpertStage

        self.blk = int(blk)
        self.up = up_stage
        self.down = down_stage
        self.clamp = float(clamp)
        self.round_dtype = round_dtype
        self.mode = mode
        self.device = torch.device(device)
        self.is_itq = isinstance(up_stage, ITQExpertStage) and isinstance(down_stage, ITQExpertStage)
        self.E = int(m5ex._n_experts(up_stage))
        self.F, self.L = m5ex._rows_cols(up_stage)
        self.expert_offset = int(expert_offset)
        self.global_num_experts = None if global_num_experts is None else int(global_num_experts)
        self.expert_map = expert_map
        self.vram_experts = list(vram_experts)
        self.host_experts = list(host_experts)
        self.adaptive_cache = adaptive_cache
        self.adaptive_manager = adaptive_manager
        self.has_vram = (len(self.vram_experts) > 0) or (adaptive_cache is not None)
        self.can_uva = bool(getattr(up_stage, "_host_pinned", False) and getattr(down_stage, "_host_pinned", False))

        # Full UVA Relu2Experts view (only valid when both stages are pinned & aliased)
        self._uva_relu2 = (
            m5ex.Relu2Experts(
                up_stage, down_stage, clamp=self.clamp, round_dtype=self.round_dtype,
                expert_offset=self.expert_offset, global_num_experts=self.global_num_experts,
                expert_map=self.expert_map,
            )
            if self.can_uva and mode in ("zerocopy", "cpu") else None
        )

        # Compact VRAM-resident sub-stage (adaptive per-layer slot pool or static partial boundary layer)
        self.vram_up = None
        self.vram_dn = None
        self.vram_relu2 = None
        self.vram_slot_lut = None
        if adaptive_cache is not None:
            self.vram_up = adaptive_cache.vram_up
            self.vram_dn = adaptive_cache.vram_dn
            self.vram_slot_lut = adaptive_cache.vram_slot_lut
            self._cpu_mask_np = adaptive_cache.cpu_mask_np
        else:
            if self.has_vram:
                v_up = getattr(up_stage, "_vram_substage", None)
                v_dn = getattr(down_stage, "_vram_substage", None)
                if v_up is not None and v_dn is not None:
                    self.vram_up = v_up
                    self.vram_dn = v_dn
                    self.vram_relu2 = m5ex.Relu2Experts(v_up, v_dn, clamp=self.clamp, round_dtype=self.round_dtype)
                    lut = torch.full((self.E,), -1, dtype=torch.int32)
                    for slot_i, e in enumerate(self.vram_experts):
                        lut[e] = slot_i
                    self.vram_slot_lut = lut.to(self.device)
            cpu_mask = np.zeros(self.E, dtype=np.uint8)
            for e in self.host_experts:
                cpu_mask[e] = 1
            self._cpu_mask_np = np.ascontiguousarray(cpu_mask)

        self._keep_refs: list[Any] = [self._cpu_mask_np]
        if adaptive_cache is not None:
            self._keep_refs.extend([adaptive_cache.route_ring_np, adaptive_cache.route_ring_head_np])
        if getattr(up_stage, "_cpu_data", None) is not None:
            self._keep_refs.append(up_stage._cpu_data)
        if getattr(down_stage, "_cpu_data", None) is not None:
            self._keep_refs.append(down_stage._cpu_data)

        self._jobs: dict[tuple[int, int, int], _HostMoEJobC] = {}
        self._c_desc = None
        self._pcie_gbps = _measure_pcie_gbps(self.device) if self.device.type == "cuda" else 0.0
        if self.mode == "cpu" and get_cpu_lib() is not None:
            self._c_desc = self._build_c_desc()

    def _fill_stage(self, c_sg: _StageDescC, st) -> None:
        from ..inkling.itq_moe import ITQExpertStage

        if isinstance(st, ITQExpertStage):
            c_sg.kind = 1
            c_sg.E = st.E
            c_sg.rows = st.m
            c_sg.cols = st.n
            c_sg.words = st._cpu_words.data_ptr()
            c_sg.woff = st._cpu_woff.data_ptr()
            c_sg.fmt = st._cpu_fmt.data_ptr()
            c_sg.wscale = st._cpu_wscale.data_ptr()
            c_sg.su = st._cpu_su.data_ptr()
            c_sg.sv = st._cpu_sv.data_ptr()
            if st._cpu_pis is not None:
                c_sg.pis = st._cpu_pis.data_ptr()
                c_sg.pis_per_expert = 1 if st._cpu_pis.dim() == 2 else 0
            if st._cpu_pos is not None:
                c_sg.pos = st._cpu_pos.data_ptr()
            if st._cpu_pass_scale is not None:
                c_sg.pass_scale = st._cpu_pass_scale.data_ptr()
            t4 = st._cpu_tables.get(4)
            t2 = st._cpu_tables.get(2)
            c_sg.t4 = 0 if t4 is None else t4.data_ptr()
            c_sg.t2 = 0 if t2 is None else t2.data_ptr()
            c_sg.block_in = st.block_in
            c_sg.block_out = st.block_out
            if st._cpu_nv_data is not None:
                c_sg.nv_data = st._cpu_nv_data.data_ptr()
                c_sg.nv_slot = st._cpu_nv_slot.data_ptr()
                c_sg.nv_row_bytes = st._nv_row_bytes
            self._keep_refs.extend([
                st._cpu_words, st._cpu_woff, st._cpu_fmt, st._cpu_wscale, st._cpu_su, st._cpu_sv,
            ])
        else:
            c_sg.kind = 0
            c_sg.E = st.E
            c_sg.rows = st.rows
            c_sg.cols = st.cols
            c_sg.ggml_type = st.type
            c_sg.row_bytes = st._cpu_data.shape[2] * st._cpu_data.element_size()
            c_sg.data = st._cpu_data.data_ptr()
            c_sg.scale = 0 if st._cpu_scale is None else st._cpu_scale.data_ptr()
            c_sg.host_slot = 0

    def _build_c_desc(self) -> _LayerMoEDescC:
        iq_c, iq_keep = _get_cpu_iq_tables()
        self._keep_refs.extend(iq_keep)
        desc = _LayerMoEDescC()
        self._fill_stage(desc.gu, self.up)
        self._fill_stage(desc.dn, self.down)
        desc.iq = iq_c
        desc.cpu_mask = self._cpu_mask_np.ctypes.data if self.has_vram else 0
        desc.D = self.L
        desc.F = self.F
        desc.beta = self.clamp
        desc.lb = 0.0
        if self.adaptive_cache is not None:
            desc.route_ring = self.adaptive_cache.route_ring_np.ctypes.data
            desc.route_ring_head = self.adaptive_cache.route_ring_head_np.ctypes.data
            desc.route_ring_cap = self.adaptive_cache.RING_CAP
        else:
            desc.route_ring = 0
            desc.route_ring_head = 0
            desc.route_ring_cap = 0
        return desc

    def _get_host_job(self, T: int, k: int, is_fp16: bool) -> _HostMoEJobC:
        f16_flag = 1 if is_fp16 else 0
        key = (T, k, f16_flag)
        job = self._jobs.get(key)
        if job is None:
            sc = _get_pinned_scratch(self.device, D=max(self.L, 768), max_T=max(T, 32), max_k=max(k, 16))
            job = _HostMoEJobC(
                desc=ctypes.addressof(self._c_desc),
                x_host=sc["x"].data_ptr(),
                ids_host=sc["ids"].data_ptr(),
                w_host=sc["w"].data_ptr(),
                out_host=sc["out"].data_ptr(),
                T=T,
                k=k,
                pass_index=-1,
                act_is_fp16=f16_flag,
            )
            self._jobs[key] = job
            _HOST_JOBS_KEEP.append(job)
        return job

    def _resolve_hybrid_uva_slots(self, T: int, k: int) -> int:
        if self.has_vram or not self.can_uva or self._uva_relu2 is None or k <= 1 or T > 8:
            return 0
        raw = os.environ.get("KAILLM_OFFLOAD_HYBRID_UVA_SLOTS", "0").strip().lower()
        if raw != "auto":
            try:
                return max(0, min(k - 1, int(raw)))
            except ValueError:
                return 0
        # On PCIe >= 8 GB/s, splitting 2-3 of k=10 active experts onto GPU PCIe UVA
        # concurrently with CPU DDR4 adds both memory buses together with 0 extra VRAM!
        if self._pcie_gbps >= 8.0:
            if self.is_itq:
                return min(3, k - 1)
            if getattr(self.up, "_gguf_moe_cuda", False) and getattr(self.down, "_gguf_moe_cuda", False):
                return min(3, k - 1)
        return 0

    def _run_vram_partial(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Execute ONLY the VRAM-resident hits on GPU, skipping -1 CPU-miss slots natively (0 wasted GEMVs!)."""
        from ..inkling.itq_moe import ITQExpertStage

        T, k = ids.shape
        R = T * k
        ids_v = self.vram_slot_lut[ids.clamp_min(0).long()]
        ids_v = torch.where(ids >= 0, ids_v, -1)
        is_hit = ids_v >= 0
        w_v = torch.where(is_hit, weights.float(), 0.0)

        v_up, v_dn = self.vram_up, self.vram_dn
        if v_up is None or v_dn is None:
            return torch.zeros((T, self.L), dtype=torch.float32, device=x.device)

        if isinstance(v_up, ITQExpertStage) and isinstance(v_dn, ITQExpertStage):
            ids32 = ids_v.reshape(-1).to(torch.int32).contiguous()
            y_up = torch.zeros((R, v_up.m), dtype=torch.float32, device=x.device)
            v_up.run_raw_decode(x, ids_v, True, out=y_up, ids32=ids32)
            h = v_up._finish(y_up, ids_v, None)
            a = m5ex.clamped_relu2(h, self.clamp, self.round_dtype)
            if x.dtype in (torch.bfloat16, torch.float16):
                a = a.to(x.dtype)
            y_dn = torch.zeros((R, v_dn.m), dtype=torch.float32, device=x.device)
            v_dn.run_raw_decode(a, ids_v, False, out=y_dn, ids32=ids32)
            y = v_dn._finish(y_dn, ids_v, None)
            return (y.float().view(T, k, self.L) * w_v[..., None]).sum(dim=1)

        if getattr(v_up, "_gguf_moe_cuda", False) and getattr(v_dn, "_gguf_moe_cuda", False):
            h = torch.zeros((R, v_up.rows), dtype=torch.float32, device=x.device)
            h = v_up.run(x, ids_v, True, None, out=h)
            a = m5ex.clamped_relu2(h, self.clamp, self.round_dtype)
            if x.dtype in (torch.bfloat16, torch.float16):
                a = a.to(x.dtype)
            y = torch.zeros((R, v_dn.rows), dtype=torch.float32, device=x.device)
            y = v_dn.run(a, ids_v, False, None, out=y)
            return (y.float().view(T, k, self.L) * w_v[..., None]).sum(dim=1)

        # Fallback for non-skip-negative stages
        if self.vram_relu2 is None:
            self.vram_relu2 = m5ex.Relu2Experts(v_up, v_dn, clamp=self.clamp, round_dtype=self.round_dtype)
        return self.vram_relu2.run(x, ids_v, w_v)

    def _run_decode_dma(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        dev = x.device
        T, k = ids.shape
        ids_cpu = ids.reshape(-1).cpu().tolist()
        uniq = sorted({e for e in ids_cpu if 0 <= e < self.E and (not self.has_vram or self._cpu_mask_np[e])})
        out_gpu = self._run_vram_partial(x, ids, weights) if self.has_vram else None
        if not uniq:
            return out_gpu if out_gpu is not None else torch.zeros((T, self.L), dtype=torch.float32, device=dev)

        id_map = {e: i for i, e in enumerate(uniq)}
        remapped = torch.tensor([id_map.get(e, -1) for e in ids_cpu], dtype=torch.int32, device=dev).view(T, k)
        w_m = torch.where(remapped >= 0, weights.float(), torch.zeros_like(weights, dtype=torch.float32))

        if self.is_itq:
            from ..inkling.itq_moe import ITQExpertStage

            def _stage_itq(st, stg_buf):
                woffs, fmts = [], []
                cur = 0
                for e in uniq:
                    woffs.append(cur)
                    fmts.append(st.codes_host[e])
                    w0, w1 = st.word_off_host[e], st.word_end_host[e]
                    if w1 > w0:
                        stg_buf[cur * 4 : (cur + (w1 - w0)) * 4].view(torch.int32).copy_(
                            st._cpu_words[w0:w1], non_blocking=st._host_pinned
                        )
                        cur += (w1 - w0)
                sub = object.__new__(ITQExpertStage)
                sub.descriptor = st.descriptor
                sub.E, sub.m, sub.n = len(uniq), st.m, st.n
                sub.block_in, sub.block_out = st.block_in, st.block_out
                sub.device = dev
                sub.components = None
                sub._dense = {}
                sub.words = stg_buf[: max(cur, 1) * 4].view(torch.int32)
                sub.word_off_host = woffs
                sub.woff = torch.tensor(woffs, dtype=torch.int64, device=dev)
                sub.formats = [st.formats[e] for e in uniq]
                sub.codes_host = fmts
                sub.V_host = [st.V_host[e] for e in uniq]
                sub.fmt = torch.tensor(fmts, dtype=torch.int32, device=dev)
                sub.present = sorted({(c, V) for c, V in zip(fmts, sub.V_host) if V})
                idx_t = torch.tensor(uniq, dtype=torch.long)
                sub.wscale = st._cpu_wscale[idx_t].to(dev)
                sub.su, sub.sv = st.su, st.sv
                sub.per_expert_su, sub.per_expert_sv = st.per_expert_su, st.per_expert_sv
                sub._su_kernel, sub._sv_kernel = st._su_kernel, st._sv_kernel
                sub.tables = st.tables
                sub.pis = st.pis
                sub.pos = None if st._cpu_pos is None else st._cpu_pos[idx_t].to(dev)
                sub.pass_scale = None
                sub.nv_experts = []
                sub.nv_stage = None
                sub.nv_is_u8 = None
                sub.itq_id_lut = None
                sub.allow_negative_ids = True
                return sub

            up_w = sum(self.up.word_end_host[e] - self.up.word_off_host[e] for e in uniq)
            dn_w = sum(self.down.word_end_host[e] - self.down.word_off_host[e] for e in uniq)
            stg0, stg1 = _get_dma_staging_pair(dev, max(up_w, dn_w, 1024) * 4)
            sub_up = _stage_itq(self.up, stg0)
            sub_dn = _stage_itq(self.down, stg1)
        else:
            from ..inkling.moe import ExpertStage

            n_u = len(uniq)
            up_rb = self.up._cpu_data.shape[2]
            dn_rb = self.down._cpu_data.shape[2]
            up_nb = n_u * self.up.rows * up_rb * self.up._cpu_data.element_size()
            dn_nb = n_u * self.down.rows * dn_rb * self.down._cpu_data.element_size()
            stg0, stg1 = _get_dma_staging_pair(dev, max(up_nb, dn_nb, 4096))
            w_up = stg0[:up_nb].view(self.up._cpu_data.dtype).view(n_u, self.up.rows, up_rb)
            w_dn = stg1[:dn_nb].view(self.down._cpu_data.dtype).view(n_u, self.down.rows, dn_rb)
            for slot, e in enumerate(uniq):
                w_up[slot].copy_(self.up._cpu_data[e], non_blocking=self.up._host_pinned)
                w_dn[slot].copy_(self.down._cpu_data[e], non_blocking=self.down._host_pinned)
            sub_up = ExpertStage(self.up.type, w_up, self.up.rows, self.up.cols, None)
            sub_dn = ExpertStage(self.down.type, w_dn, self.down.rows, self.down.cols, None)
            from ..inkling.iq_cuda import can_run_gguf_moe_cuda

            sub_up._gguf_moe_cuda = can_run_gguf_moe_cuda(sub_up.type, sub_up.cols)
            sub_dn._gguf_moe_cuda = can_run_gguf_moe_cuda(sub_dn.type, sub_dn.cols)

        out_dma = m5ex.Relu2Experts(sub_up, sub_dn, clamp=self.clamp, round_dtype=self.round_dtype).run(
            x, remapped, w_m
        )
        if out_gpu is not None:
            out_gpu.add_(out_dma)
            return out_gpu
        return out_dma

    def _run_prefill_dma(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        T, k = ids.shape
        pad = ids < 0
        safe = ids.clamp_min(0)
        w32 = weights.float().masked_fill(pad, 0.0)
        if self.is_itq:
            h = _run_prefill_dma_itq_stage(self.up, x, safe, True)
        else:
            h = _run_prefill_dma_gguf_stage(self.up, x, safe, True)
        a = m5ex.clamped_relu2(h, self.clamp, self.round_dtype)
        del h
        if x.dtype in (torch.bfloat16, torch.float16):
            a = a.to(x.dtype)
        if self.is_itq:
            y = _run_prefill_dma_itq_stage(self.down, a, safe, False)
        else:
            y = _run_prefill_dma_gguf_stage(self.down, a, safe, False)
        del a
        out = (y.float().view(T, k, self.L) * w32[..., None]).sum(dim=1)
        # Prefill-to-decode priming: warm adaptive VRAM slots on real prompts (T >= 32) with batched async H2D (~30ms)!
        if self.adaptive_cache is not None and T >= 32 and not torch.cuda.is_current_stream_capturing():
            mgr = self.adaptive_manager
            if mgr is not None:
                mgr.flush_before_prefill()
                stage_buf = mgr.get_prefill_stage_buf()
                copy_s = mgr.copy_stream
            else:
                stage_buf = None
                copy_s = None
            self.adaptive_cache.prime_from_prefill(safe, copy_s=copy_s, stage_buf=stage_buf)
        return out

    def run(self, z: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, pass_index=None) -> torch.Tensor:
        del pass_index
        dev = z.device
        T, k = ids.shape
        if T == 0:
            return torch.zeros((0, self.L), dtype=torch.float32, device=dev)

        # 1. Zero-copy UVA mode
        if self.mode == "zerocopy" and self._uva_relu2 is not None:
            if not self.has_vram:
                return self._uva_relu2.run(z, ids, weights)
            out_v = self._run_vram_partial(z, ids, weights)
            is_v = self.vram_slot_lut[ids.clamp_min(0).long()] >= 0
            ids_h = torch.where(is_v, torch.full_like(ids, -1), ids)
            w_h = torch.where(is_v, torch.zeros_like(weights), weights)
            if T <= 64 or torch.cuda.is_current_stream_capturing():
                out_v.add_(self._uva_relu2.run(z, ids_h, w_h))
                return out_v
            return self._run_prefill_dma(z, ids, weights)

        # 2. CPU AVX2+ThreadPool mode (with optional concurrent GPU PCIe UVA dual-bus & CUDA-graph capture!)
        capturing = torch.cuda.is_current_stream_capturing() if dev.type == "cuda" else False
        cpu_max_t = int(os.environ.get("KAILLM_OFFLOAD_CPU_MAX_T", "16"))
        max_cpu_cap = 32 if capturing else cpu_max_t
        if self.mode == "cpu" and T <= max_cpu_cap and self._c_desc is not None and z.is_cuda:
            if T > 32:
                out_all = torch.empty((T, self.L), dtype=torch.float32, device=dev)
                for t0 in range(0, T, 32):
                    t1 = min(T, t0 + 32)
                    out_all[t0:t1] = self.run(z[t0:t1], ids[t0:t1], weights[t0:t1])
                return out_all
            lib = get_cpu_lib()
            is_f16 = (z.dtype == torch.float16)
            xin = z.contiguous() if (is_f16 or z.dtype == torch.bfloat16) else z.to(torch.bfloat16).contiguous()
            ids32 = ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.to(torch.int32).contiguous()
            w32 = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.float().contiguous()
            out_cpu = torch.empty((T, self.L), dtype=torch.float32, device=dev)

            if not self.has_vram:
                k_uva = self._resolve_hybrid_uva_slots(T, k)
                if k_uva > 0:
                    k_cpu = k - k_uva
                    ids_cpu = ids32[:, :k_cpu].contiguous()
                    w_cpu = w32[:, :k_cpu].contiguous()
                    ids_uva = ids32[:, k_cpu:].contiguous()
                    w_uva = w32[:, k_cpu:].contiguous()
                    job_cpu = self._get_host_job(T, k_cpu, is_f16)
                    main_s = torch.cuda.current_stream(dev)
                    off_s = _get_offload_stream(dev)
                    ev_start = torch.cuda.Event()
                    ev_done = torch.cuda.Event()
                    ev_start.record(main_s)
                    off_s.wait_event(ev_start)
                    rc = lib.offload_fused_moe_cuda_async(
                        ctypes.byref(job_cpu), xin.data_ptr(), ids_cpu.data_ptr(), w_cpu.data_ptr(),
                        out_cpu.data_ptr(), off_s.cuda_stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"M5 offload_fused_moe_cuda_async (hybrid_uva) failed: rc={rc}")
                    ev_done.record(off_s)
                    out_gpu = self._uva_relu2.run(xin, ids_uva, w_uva)
                    main_s.wait_event(ev_done)
                    out_gpu.add_(out_cpu)
                    return out_gpu

                job = self._get_host_job(T, k, is_f16)
                main_s = torch.cuda.current_stream(dev)
                rc = lib.offload_fused_moe_cuda_async(
                    ctypes.byref(job), xin.data_ptr(), ids32.data_ptr(), w32.data_ptr(),
                    out_cpu.data_ptr(), main_s.cuda_stream,
                )
                if rc != 0:
                    raise RuntimeError(f"M5 offload_fused_moe_cuda_async failed: rc={rc}")
                return out_cpu

            # Partially-offloaded boundary layer: concurrent GPU-VRAM + CPU-DDR4!
            job = self._get_host_job(T, k, is_f16)
            main_s = torch.cuda.current_stream(dev)
            off_s = _get_offload_stream(dev)
            ev_start = torch.cuda.Event()
            ev_done = torch.cuda.Event()
            ev_start.record(main_s)
            off_s.wait_event(ev_start)
            rc = lib.offload_fused_moe_cuda_async(
                ctypes.byref(job), xin.data_ptr(), ids32.data_ptr(), w32.data_ptr(),
                out_cpu.data_ptr(), off_s.cuda_stream,
            )
            if rc != 0:
                raise RuntimeError(f"M5 offload_fused_moe_cuda_async (partial) failed: rc={rc}")
            ev_done.record(off_s)
            out_gpu = self._run_vram_partial(xin, ids32, w32)
            main_s.wait_event(ev_done)
            out_gpu.add_(out_cpu)
            return out_gpu

        # 3. DMA decode mode
        if self.mode == "dma" and T <= 64 and not capturing:
            return self._run_decode_dma(z, ids, weights)

        # 4. Capturing large batches (T > 32): single-stream UVA if pinned, else chunked CPU
        if capturing:
            if self._uva_relu2 is not None:
                return self._uva_relu2.run(z, ids, weights)
            # Chunk into <=32 slices through offload_fused_moe_cuda_async (still 100% capturable!)
            if self._c_desc is not None:
                lib = get_cpu_lib()
                is_f16 = (z.dtype == torch.float16)
                xin = z.contiguous() if (is_f16 or z.dtype == torch.bfloat16) else z.to(torch.bfloat16).contiguous()
                ids32 = ids.to(torch.int32).contiguous()
                w32 = weights.float().contiguous()
                out = torch.empty((T, self.L), dtype=torch.float32, device=dev)
                main_s = torch.cuda.current_stream(dev)
                for t0 in range(0, T, 32):
                    t1 = min(T, t0 + 32)
                    tc = t1 - t0
                    job = self._get_host_job(tc, k, is_f16)
                    rc = lib.offload_fused_moe_cuda_async(
                        ctypes.byref(job), xin[t0:t1].data_ptr(), ids32[t0:t1].data_ptr(),
                        w32[t0:t1].data_ptr(), out[t0:t1].data_ptr(), main_s.cuda_stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"M5 offload_fused_moe_cuda_async (chunk) failed: rc={rc}")
                if self.has_vram:
                    out.add_(self._run_vram_partial(xin, ids32, w32))
                return out

        # 5. Prefill (T > cpu_max_t, non-capturing): double-buffered async PCIe DMA into GPU Tensor Cores!
        return self._run_prefill_dma(z, ids, weights)


def _load_yaqa_components_zerocopy(reader, descriptor: dict) -> dict[str, torch.Tensor]:
    """Load itq-moe components using zero-copy mmap views for large streams (avoids 2x RAM spike)."""
    from .. import yaqa_gguf as yg

    tensors = {t.name: t for t in reader.tensors}
    yg.validate_yaqa_descriptor(descriptor, tensors)
    dtypes = {
        0: torch.float32, 1: torch.float16, 24: torch.int8, 25: torch.int16,
        26: torch.int32, 27: torch.int64, 28: torch.float64, 30: torch.bfloat16,
    }
    result: dict[str, torch.Tensor] = {}
    for field_name, tname in descriptor["components"].items():
        tensor = tensors[tname]
        qtype = int(tensor.tensor_type)
        if qtype not in dtypes:
            raise ValueError("YAQA components require ordinary scalar GGUF types")
        # Keep large packed streams zero-copy on mmap; copy only tiny metadata tensors (< 8 MiB)
        arr = np.asarray(tensor.data)
        if field_name not in ("stream", "nvfp4") or not arr.flags["C_CONTIGUOUS"]:
            arr = np.array(arr, copy=True)
        raw = arr.view(np.uint8)
        val = torch.from_numpy(raw.reshape(-1)).view(dtypes[qtype])
        result[field_name] = val.reshape(tuple(reversed(tensor.shape.tolist())))
    return yg.check_itq_moe_components(descriptor, result)


def _evict_reader_pagecache(reader) -> None:
    """Advise kernel to drop redundant file page cache after pinning a layer copy into cudaHostAlloc."""
    try:
        mm = getattr(reader, "data", None)
        fn = getattr(mm, "filename", None)
        if fn and hasattr(os, "posix_fadvise"):
            fd = os.open(fn, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
    except Exception:
        pass


def build_offloaded_m5_layer(reader, blk: int, clamp: float, *, device: str | torch.device,
                             manifest: dict | None, round_dtype: torch.dtype | None,
                             plan: M5OffloadPlan, expert_indices=None, expert_offset: int = 0,
                             global_num_experts: int | None = None,
                             expert_map: torch.Tensor | None = None,
                             up_name: str | None = None,
                             down_name: str | None = None) -> M5OffloadedExperts:
    """Construct an offloaded Mistral 5 MoE layer without spiking GPU VRAM or host RAM."""
    from .. import yaqa_gguf as yg

    dev = torch.device(device)
    manifest = yg.read_yaqa_manifest(reader) if manifest is None else manifest
    vram_experts = list(plan.block_vram_experts.get(blk, []))
    host_experts = list(plan.block_host_experts.get(blk, []))
    allow_pin = bool(plan.block_pin_host.get(blk, False))
    mode = plan.mode

    def _build_stage(name: str):
        if name in manifest:
            desc = manifest[name]
            comps = _load_yaqa_components_zerocopy(reader, desc)
            if expert_indices is not None:
                desc, comps = m5ex.slice_itq_moe(desc, comps, expert_indices)
            st = _build_itq_stage_host_or_split(desc, comps, dev, vram_experts, mode, allow_pin=allow_pin)
            del comps
            return st
        for t in reader.tensors:
            if t.name == name:
                return _build_ggml_stage_host_or_split(
                    t, dev, vram_experts, mode, allow_pin=allow_pin, expert_indices=expert_indices
                )
        raise KeyError(f"{name} is neither a GGUF tensor nor in the yaqa manifest")

    up_name = f"blk.{blk}.{m5ex.UP}" if up_name is None else up_name
    down_name = f"blk.{blk}.{m5ex.DOWN}" if down_name is None else down_name
    up = _build_stage(up_name)
    down = _build_stage(down_name)
    if allow_pin:
        _evict_reader_pagecache(reader)

    adaptive_cache = None
    adaptive_mgr = plan.adaptive_manager
    if plan.adaptive_specs and blk in plan.adaptive_specs:
        from ..adaptive_expert_cache import AdaptiveExpertCacheLayer

        adaptive_cache = AdaptiveExpertCacheLayer(plan.adaptive_specs[blk], up, down, dev)
        if adaptive_mgr is not None:
            adaptive_mgr.add_layer(adaptive_cache)

    mod = M5OffloadedExperts(
        up, down, blk=blk, clamp=clamp, round_dtype=round_dtype,
        vram_experts=vram_experts, host_experts=host_experts, mode=mode, device=dev,
        expert_offset=expert_offset, global_num_experts=global_num_experts, expert_map=expert_map,
        adaptive_cache=adaptive_cache, adaptive_manager=adaptive_mgr,
    )
    mod._keep_refs.append(getattr(reader, "data", None))
    return mod


def _build_fadvise_index(view) -> dict[str, tuple[str, int, int]]:
    """Build (cached on `view`) mapping `gguf_tensor_name -> (filepath, file_offset, nbytes)`."""
    cached = getattr(view, "_kaillm_fadvise_index", None)
    if cached is not None:
        return cached
    index: dict[str, tuple[str, int, int]] = {}
    reader = getattr(view, "reader", None)
    if reader is not None:
        parts = getattr(reader, "parts", None) or [reader]
        for part in parts:
            mm = getattr(part, "data", None)
            fn = getattr(mm, "filename", None)
            if not fn:
                continue
            base_off = int(getattr(part, "data_offset", 0))
            for t in getattr(part, "tensors", ()):
                nb = int(getattr(t, "n_bytes", 0) or t.data.nbytes)
                off = base_off + int(getattr(t, "data_offset", 0))
                index[t.name] = (fn, off, nb)
    try:
        view._kaillm_fadvise_index = index
    except Exception:
        pass
    return index


def evict_gguf_tensor_pagecache(view, tensor_names, *, min_bytes: int = 512 * 1024) -> int:
    """Incrementally advise Linux to drop OS file page cache for already-loaded GGUF tensors.

    Called immediately after `token_embd` pins to host RAM and after each GPU linear finishes
    copying its rows to VRAM, preventing multi-GiB dead page-cache spikes that otherwise push
    anonymous memory to swap during model load on 32 GB RAM hosts.
    """
    if view is None or not tensor_names or not hasattr(os, "posix_fadvise"):
        return 0
    index = _build_fadvise_index(view)
    if not index:
        return 0
    by_file: dict[str, list[tuple[int, int]]] = {}
    for gname in tensor_names:
        info = index.get(gname)
        if info is None:
            continue
        fn, off, nb = info
        if nb < min_bytes:
            continue
        by_file.setdefault(fn, []).append((off, nb))
    evicted = 0
    for fn, ranges in by_file.items():
        try:
            fd = os.open(fn, os.O_RDONLY)
        except OSError:
            continue
        try:
            for off, nb in ranges:
                os.posix_fadvise(fd, off, nb, os.POSIX_FADV_DONTNEED)
                evicted += nb
        except Exception:
            pass
        finally:
            os.close(fd)
    return evicted


def evict_dead_gguf_pagecache(view, plan: M5OffloadPlan | None) -> int:
    """Advise Linux to drop file page-cache pages for tensors already copied to GPU/pinned RAM.

    Leaves 100% of CPU-offloaded mmap expert byte ranges hot in OS page cache so 32 GB RAM
    hosts avoid NVMe major page-fault spikes and swap thrashing during B=4/B=8 decode.
    """
    if plan is None or not plan.active or not hasattr(os, "posix_fadvise"):
        return 0
    reader = getattr(view, "reader", None)
    if reader is None:
        return 0
    offloaded_blks = {
        blk for blk in plan.block_bytes.keys()
        if plan.is_block_offloaded(blk) and not plan.block_pin_host.get(blk, False)
    }
    # Collect per-file (fd_path) byte ranges to keep vs evict
    manifest = getattr(view, "manifest", None) or {}
    keep_names: set[str] = set()
    for blk in offloaded_blks:
        for gname in _expert_names(view, blk):
            keep_names.add(gname)
            if gname in manifest:
                for tname in manifest[gname].get("components", {}).values():
                    if tname:
                        keep_names.add(tname)

    parts = getattr(reader, "parts", None) or [reader]
    evicted = 0
    for part in parts:
        mm = getattr(part, "data", None)
        fn = getattr(mm, "filename", None)
        if not fn:
            continue
        base_off = int(getattr(part, "data_offset", 0))
        try:
            fd = os.open(fn, os.O_RDONLY)
        except OSError:
            continue
        try:
            for t in getattr(part, "tensors", ()):
                if t.name in keep_names:
                    continue
                nb = int(getattr(t, "n_bytes", 0) or t.data.nbytes)
                if nb < 1024 * 1024:  # skip tiny metadata tensors (<1 MiB)
                    continue
                off = base_off + int(getattr(t, "data_offset", 0))
                os.posix_fadvise(fd, off, nb, os.POSIX_FADV_DONTNEED)
                evicted += nb
        except Exception:
            pass
        finally:
            os.close(fd)
    return evicted
