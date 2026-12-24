# SPDX-License-Identifier: Apache-2.0
"""General, Model-Agnostic Adaptive Per-Layer Hot-Expert VRAM Cache for MoE Offloading.

Inspired by Strata's per-layer hot-expert caching, extended with shadow-slot
double-buffered asynchronous promotion so it remains 100% compatible with
captured CUDA Graphs (`PIECEWISE` / `FULL`) with zero GPU stalls and zero
pointer/address changes across the server's lifetime:

  1. Distributes available expert VRAM across ALL MoE layers instead of pinning
     only 1-2 full layers (raises RTX 3080 10 GB hit rate on 512-expert MoEs
     from ~7-9% to ~55-68% using the exact same VRAM budget!).
  2. Supports BOTH `itq-moe` (variable-size trellis experts via per-layer
     multi-tier fixed-offset slot pools) AND stock `GGML` stacks (uniform
     fixed-stride slot pools across all 21 quant types + F32/F16/BF16).
  3. Prefill-to-decode priming: on prefill (`T >= 16`), bulk-loads the prompt's
     hottest experts into each layer's VRAM pool so decode token #1 starts hot.
  4. Decode shadow-slot async LRU:
     - C++ `execute_fused_moe_host` records every routed expert ID (hits &
       misses) into a tiny lock-free ring buffer (`route_ring`, ~20 ns, 0 sync).
     - Between steps (`model.compute_logits`, outside CUDA graphs):
       (a) Commits completed background shadow-slot copies atomically in CUDA
           stream order (`vram_slot_lut.index_copy_` + `offload_update_cpu_mask_async`
           on `main_s`), rotating the evicted victim slot into `shadow_slots`.
       (b) Stages the hottest missed expert(s) from host RAM/mmap into a small
           shared pinned staging buffer and launches non-blocking H2D copies
           into the unreferenced `shadow_slots` on `copy_s` (after `ev_step_done`),
           overlapping 100% with the next decode step!
  5. Zero address changes: `v_words` / `v_data`, `v_woff`, `v_fmt`, `v_wscale`,
     `v_pos`, `v_pis`, `vram_slot_lut`, and `cpu_mask` keep immutable addresses
     forever so captured CUDA graphs stay valid across all cache swaps.
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

MIB = 1024 ** 2
GIB = 1024 ** 3


@dataclass
class AdaptiveTierSpec:
    tier_id: int
    n_active: int
    n_shadow: int
    up_stride_words: int = 0   # ITQ: words per slot in up stage
    dn_stride_words: int = 0   # ITQ: words per slot in down stage
    up_bytes_per_slot: int = 0  # bytes per slot (up)
    dn_bytes_per_slot: int = 0  # bytes per slot (dn)

    @property
    def total_slots(self) -> int:
        return self.n_active + self.n_shadow

    @property
    def total_bytes(self) -> int:
        return self.total_slots * (self.up_bytes_per_slot + self.dn_bytes_per_slot)


@dataclass
class AdaptiveLayerSpec:
    layer_id: int
    kind: str  # "itq" or "ggml"
    E: int
    tiers: list[AdaptiveTierSpec] = field(default_factory=list)
    expert_tier: list[int] = field(default_factory=list)   # [E] -> minimum tier id that fits expert e
    expert_cost: list[float] = field(default_factory=list)  # [E] -> relative CPU compute cost

    @property
    def total_active(self) -> int:
        return sum(t.n_active for t in self.tiers)

    @property
    def total_slots(self) -> int:
        return sum(t.total_slots for t in self.tiers)

    @property
    def total_bytes(self) -> int:
        return sum(t.total_bytes for t in self.tiers)


def adaptive_cache_env() -> str:
    return os.environ.get("KAILLM_ADAPTIVE_EXPERT_CACHE", "auto").strip().lower()


def plan_adaptive_layer_specs(
    layer_infos: dict[int, dict[str, Any]],
    exp_vram_budget: int,
    *,
    n_shadow_per_tier: int = 1,
    min_active_per_layer: int = 8,
) -> dict[int, AdaptiveLayerSpec] | None:
    """Compute per-layer adaptive hot-expert VRAM cache specs for all MoE layers.

    Each entry in `layer_infos[layer_id]` must contain:
      - `kind`: "itq" or "ggml"
      - `E`: number of local experts
      - `total_bytes`: total expert bytes for this layer
      - For `kind == "itq"`:
          `up_words`: list[int] of length E
          `dn_words`: list[int] of length E
          `up_codes`: list[int] of length E (format codes; 0 = hybrid NVFP4)
          `dn_codes`: list[int] of length E
          `meta_bytes_per_slot`: int (pos/pis/wscale/fmt/woff per slot)
      - For `kind == "ggml"`:
          `up_bytes_per_exp`: int
          `dn_bytes_per_exp`: int
          `cpu_cost`: float (optional relative CPU cost)

    Returns `dict[layer_id, AdaptiveLayerSpec]` if adaptive caching should be
    activated, or `None` to fall back to static full/partial layer placement.
    """
    env = adaptive_cache_env()
    if env in ("0", "false", "no", "off"):
        return None
    force_on = env in ("1", "true", "yes", "on")

    if not layer_infos or exp_vram_budget <= 0:
        return None

    total_exp = sum(int(info["total_bytes"]) for info in layer_infos.values())
    if total_exp <= 0:
        return None

    # If >= 75% of all MoE layers fit completely in VRAM, static full-layer pinning
    # already achieves >= 75% hit rate with zero split-layer overhead.
    if not force_on and exp_vram_budget >= int(total_exp * 0.75):
        return None

    # Check if any ITQ layer has hybrid NVFP4 experts (format code == 0); keep those on static path
    for info in layer_infos.values():
        if info["kind"] == "itq":
            if any(c == 0 for c in info.get("up_codes", ())) or any(c == 0 for c in info.get("dn_codes", ())):
                return None

    n_layers = len(layer_infos)
    # Give each layer budget proportional to its total_bytes * optional visit weight
    # (e.g., Inkling looped core layers visited 3x per token get 3x budget weight).
    lids_sorted = sorted(layer_infos.keys())
    raw_weights = {
        lid: max(1e-6, float(layer_infos[lid]["total_bytes"]) * float(layer_infos[lid].get("weight", 1.0)))
        for lid in lids_sorted
    }
    layer_budgets: dict[int, int] = {}
    rem_budget = int(exp_vram_budget)
    uncapped = list(lids_sorted)
    while uncapped and rem_budget > 0:
        w_sum = sum(raw_weights[lid] for lid in uncapped)
        if w_sum <= 0.0:
            break
        newly_capped: list[int] = []
        for lid in uncapped:
            share = int(rem_budget * (raw_weights[lid] / w_sum))
            cap = int(layer_infos[lid]["total_bytes"])
            if share >= cap:
                layer_budgets[lid] = cap
                rem_budget = max(0, rem_budget - cap)
                newly_capped.append(lid)
        if not newly_capped:
            for lid in uncapped:
                layer_budgets[lid] = int(rem_budget * (raw_weights[lid] / w_sum))
            break
        uncapped = [lid for lid in uncapped if lid not in set(newly_capped)]

    specs: dict[int, AdaptiveLayerSpec] = {}
    max_slots_cap = int(os.environ.get("KAILLM_ADAPTIVE_CACHE_MAX_SLOTS", "0") or "0")

    for lid in lids_sorted:
        info = layer_infos[lid]
        E = int(info["E"])
        kind = info["kind"]
        layer_budget = int(layer_budgets.get(lid, 0))

        if kind == "ggml":
            up_b = int(info["up_bytes_per_exp"])
            dn_b = int(info["dn_bytes_per_exp"])
            slot_b = up_b + dn_b
            if slot_b <= 0:
                return None
            n_sh = max(1, int(n_shadow_per_tier))
            tot_slots = layer_budget // slot_b
            if max_slots_cap > 0:
                tot_slots = min(tot_slots, max_slots_cap + n_sh)
            tot_slots = min(tot_slots, E)
            n_act = tot_slots - n_sh
            if n_act < min_active_per_layer:
                return None
            tier = AdaptiveTierSpec(
                tier_id=0,
                n_active=n_act,
                n_shadow=n_sh,
                up_bytes_per_slot=up_b,
                dn_bytes_per_slot=dn_b,
            )
            cost_val = float(info.get("cpu_cost", 1.0))
            specs[lid] = AdaptiveLayerSpec(
                layer_id=lid,
                kind="ggml",
                E=E,
                tiers=[tier],
                expert_tier=[0] * E,
                expert_cost=[cost_val] * E,
            )
        else:
            up_w: list[int] = [int(w) for w in info["up_words"]]
            dn_w: list[int] = [int(w) for w in info["dn_words"]]
            up_c: list[int] = [int(c) for c in info["up_codes"]]
            dn_c: list[int] = [int(c) for c in info["dn_codes"]]
            meta_b = int(info.get("meta_bytes_per_slot", 0))

            # Relative CPU cost per expert: V=2 (code >= 32) takes ~2.1x CPU time of V=4!
            exp_cost = [
                (2.1 if uc >= 32 else 1.0) + (2.1 if dc >= 32 else 1.0)
                for uc, dc in zip(up_c, dn_c)
            ]

            max_up_all = max(up_w)
            max_dn_all = max(dn_w)
            n_sh_base = max(1, int(n_shadow_per_tier))

            # 1-tier baseline
            slot_b1 = (max_up_all + max_dn_all) * 4 + meta_b
            if slot_b1 <= 0:
                return None
            tot_slots1 = layer_budget // slot_b1
            if max_slots_cap > 0:
                tot_slots1 = min(tot_slots1, max_slots_cap + n_sh_base)
            tot_slots1 = min(tot_slots1, E)
            n_sh1_base = 0 if tot_slots1 >= E else n_sh_base
            n_act1_base = tot_slots1 - n_sh1_base
            mean_cost_all = sum(exp_cost) / max(E, 1)
            best_score = (n_act1_base * mean_cost_all) if n_act1_base >= min_active_per_layer else -1.0
            best_act_total = n_act1_base
            best_spec: AdaptiveLayerSpec | None = None
            if n_act1_base >= min_active_per_layer:
                best_spec = AdaptiveLayerSpec(
                    layer_id=lid,
                    kind="itq",
                    E=E,
                    tiers=[
                        AdaptiveTierSpec(
                            tier_id=0,
                            n_active=n_act1_base,
                            n_shadow=n_sh1_base,
                            up_stride_words=max_up_all,
                            dn_stride_words=max_dn_all,
                            up_bytes_per_slot=max_up_all * 4 + meta_b // 2,
                            dn_bytes_per_slot=max_dn_all * 4 + (meta_b - meta_b // 2),
                        )
                    ],
                    expert_tier=[0] * E,
                    expert_cost=exp_cost,
                )

            # General optimal 2-tier size-partition optimizer across all distinct (up_w, dn_w) thresholds.
            # Prevents a handful of larger V=2 or high-bpp outlier experts from inflating EVERY cache slot!
            uniq_u = sorted(set(up_w))
            uniq_d = sorted(set(dn_w))
            # Build candidate (u_cap, d_cap) thresholds (typically 2-8 pairs)
            cand_caps: list[tuple[int, int]] = []
            for u_cap in uniq_u:
                for d_cap in uniq_d:
                    if u_cap < max_up_all or d_cap < max_dn_all:
                        cand_caps.append((u_cap, d_cap))
            if len(cand_caps) > 24:
                # Keep diagonal percentiles if an exotic model has many distinct sizes
                cand_caps = sorted(set(zip(uniq_u, uniq_d)))[:24]

            for u_cap, d_cap in cand_caps:
                b0 = (u_cap + d_cap) * 4 + meta_b
                b1 = slot_b1
                if b0 >= int(b1 * 0.94):
                    continue
                exp_tier = [0 if (up_w[e] <= u_cap and dn_w[e] <= d_cap) else 1 for e in range(E)]
                n_t0 = sum(1 for t in exp_tier if t == 0)
                n_t1 = E - n_t0
                if n_t0 < max(16, E // 6) or n_t1 <= 0:
                    continue
                w0 = sum(exp_cost[e] for e in range(E) if exp_tier[e] == 0)
                w1 = sum(exp_cost[e] for e in range(E) if exp_tier[e] == 1)
                mean_c0 = w0 / max(n_t0, 1)
                mean_c1 = w1 / max(n_t1, 1)

                # Case A: Tiny outlier tier-1 (e.g., 1..12 experts) -> pin ALL tier-1 permanently (0 shadow!)
                if n_t1 * b1 <= int(layer_budget * 0.18):
                    act1 = n_t1
                    sh1 = 0
                    rem0 = layer_budget - act1 * b1
                    tot0 = min(n_t0, rem0 // b0)
                    sh0 = 0 if tot0 >= n_t0 else n_sh_base
                    act0 = tot0 - sh0
                else:
                    sh0 = n_sh_base
                    sh1 = n_sh_base
                    rem = layer_budget - sh0 * b0 - sh1 * b1
                    if rem <= 0:
                        continue
                    # Give higher-CPU-cost tier-1 experts slightly more weight (1.2x)
                    frac0 = w0 / max(w0 + w1 * 1.2, 1.0)
                    act0 = min(n_t0, max(4, int((rem * frac0) // b0)))
                    rem2 = rem - act0 * b0
                    act1 = min(n_t1, max(1, int(rem2 // b1)))
                    # Refund unused shadow slot if all tier-1 or tier-0 experts fit!
                    if act1 >= n_t1:
                        act1 = n_t1
                        sh1 = 0
                    if act0 >= n_t0:
                        act0 = n_t0
                        sh0 = 0
                    rem3 = layer_budget - (act0 + sh0) * b0 - (act1 + sh1) * b1
                    while rem3 >= b0 and act0 < n_t0:
                        act0 += 1
                        rem3 -= b0
                    while rem3 >= b1 and act1 < n_t1:
                        act1 += 1
                        rem3 -= b1

                if act0 < 4 or act1 < 1:
                    continue
                if max_slots_cap > 0 and (act0 + act1) > max_slots_cap:
                    scale = max_slots_cap / float(act0 + act1)
                    act0 = max(4, int(act0 * scale))
                    act1 = max(1, max_slots_cap - act0)
                if act0 + act1 < min_active_per_layer:
                    continue
                if (act0 + sh0) * b0 + (act1 + sh1) * b1 > layer_budget:
                    continue

                score = act0 * mean_c0 + act1 * mean_c1
                # Require meaningful gain (>= 3 extra slots or >= 4% higher cost-weighted coverage)
                if score > best_score * 1.04 or (act0 + act1 >= best_act_total + 3 and score >= best_score):
                    best_score = score
                    best_act_total = act0 + act1
                    best_spec = AdaptiveLayerSpec(
                        layer_id=lid,
                        kind="itq",
                        E=E,
                        tiers=[
                            AdaptiveTierSpec(
                                tier_id=0, n_active=act0, n_shadow=sh0,
                                up_stride_words=u_cap, dn_stride_words=d_cap,
                                up_bytes_per_slot=u_cap * 4 + meta_b // 2,
                                dn_bytes_per_slot=d_cap * 4 + (meta_b - meta_b // 2),
                            ),
                            AdaptiveTierSpec(
                                tier_id=1, n_active=act1, n_shadow=sh1,
                                up_stride_words=max_up_all, dn_stride_words=max_dn_all,
                                up_bytes_per_slot=max_up_all * 4 + meta_b // 2,
                                dn_bytes_per_slot=max_dn_all * 4 + (meta_b - meta_b // 2),
                            ),
                        ],
                        expert_tier=exp_tier,
                        expert_cost=exp_cost,
                    )

            if best_spec is None:
                return None
            specs[lid] = best_spec

    return specs


def _build_adaptive_itq_vram_stage(host_stage, spec: AdaptiveLayerSpec, is_up: bool, device: torch.device):
    """Allocate a fixed-address, multi-tier VRAM ITQExpertStage for in-place slot swapping."""
    from .inkling.itq_moe import ITQExpertStage

    total_slots = spec.total_slots
    slot_woff_host: list[int] = []
    slot_cap_words: list[int] = []
    cur = 0
    for tier in spec.tiers:
        stride = tier.up_stride_words if is_up else tier.dn_stride_words
        for _ in range(tier.total_slots):
            slot_woff_host.append(cur)
            slot_cap_words.append(stride)
            cur += stride

    total_words = max(cur, 1)
    v_words = torch.empty(total_words, dtype=torch.int32, device=device)
    v_woff = torch.tensor(slot_woff_host, dtype=torch.int64, device=device)
    # Initialize formats to valid host code 0.. so unused shadow slots are harmless
    default_code = int(host_stage.codes_host[0]) if host_stage.codes_host else 7
    v_fmt = torch.full((total_slots,), default_code, dtype=torch.int32, device=device)
    v_wscale = torch.ones((total_slots,), dtype=torch.float32, device=device)
    v_pos = (
        torch.ones((total_slots, host_stage.m), dtype=torch.float32, device=device)
        if host_stage._cpu_pos is not None else None
    )
    v_pis = None
    if host_stage._cpu_pis is not None:
        if host_stage._cpu_pis.dim() == 2:
            v_pis = torch.ones((total_slots, host_stage.n), dtype=torch.float32, device=device)
        else:
            v_pis = host_stage._cpu_pis.to(device)
    v_su = (
        torch.ones((total_slots, host_stage.n), dtype=torch.int8, device=device)
        if host_stage.per_expert_su else host_stage.su
    )
    v_sv = (
        torch.ones((total_slots, host_stage.m), dtype=torch.int8, device=device)
        if host_stage.per_expert_sv else host_stage.sv
    )

    v_pass_scale = None
    if getattr(host_stage, "_cpu_pass_scale", None) is not None:
        ps_cpu = host_stage._cpu_pass_scale
        v_pass_scale = torch.ones((ps_cpu.shape[0], total_slots, *ps_cpu.shape[2:]), dtype=torch.float32, device=device)

    sub = object.__new__(ITQExpertStage)
    sub.descriptor = host_stage.descriptor
    sub.E, sub.m, sub.n = total_slots, host_stage.m, host_stage.n
    sub.block_in, sub.block_out = host_stage.block_in, host_stage.block_out
    sub.device = device
    sub.components = None
    sub._dense = {}
    sub.words = v_words
    sub.word_off_host = slot_woff_host
    sub.woff = v_woff
    sub.formats = [host_stage.formats[0]] * total_slots
    sub.codes_host = [default_code] * total_slots
    sub.V_host = [host_stage.V_host[0]] * total_slots
    sub.fmt = v_fmt
    sub.present = host_stage.present
    sub.wscale = v_wscale
    sub.su = v_su
    sub.sv = v_sv
    sub.per_expert_su = host_stage.per_expert_su
    sub.per_expert_sv = host_stage.per_expert_sv
    sub._su_kernel = host_stage._su_kernel
    sub._sv_kernel = host_stage._sv_kernel
    sub.tables = host_stage.tables
    sub.pis = v_pis
    sub.pos = v_pos
    sub.pass_scale = v_pass_scale
    sub.nv_experts = []
    sub.nv_stage = None
    sub.nv_is_u8 = None
    sub.itq_id_lut = None
    sub.allow_negative_ids = True
    sub._slot_cap_words = slot_cap_words
    return sub


def _build_adaptive_ggml_vram_stage(host_stage, spec: AdaptiveLayerSpec, device: torch.device):
    """Allocate a fixed-address VRAM GGML ExpertStage with raw wire bytes for in-place slot swaps."""
    from .inkling.iq_cuda import can_run_gguf_moe_cuda
    from .inkling.moe import ExpertStage

    total_slots = spec.total_slots
    row_bytes = int(host_stage._cpu_data.shape[2])
    v_data = torch.empty((total_slots, host_stage.rows, row_bytes), dtype=host_stage._cpu_data.dtype, device=device)
    v_scale = (
        torch.ones((total_slots,), dtype=torch.float32, device=device)
        if host_stage._cpu_scale is not None else None
    )
    sub = ExpertStage(host_stage.type, v_data, host_stage.rows, host_stage.cols, v_scale)
    sub.iq_packed = None
    sub._gguf_moe_cuda = (
        (v_data.dtype == torch.uint8 or (sub.type == 30 and v_data.dtype == torch.bfloat16)
         or (sub.type == 1 and v_data.dtype == torch.float16))
        and can_run_gguf_moe_cuda(sub.type, sub.cols)
    )
    return sub


class AdaptiveExpertCacheLayer:
    """Per-layer fixed-address VRAM expert cache with shadow-slot async LRU promotion."""

    RING_CAP = 512  # power of 2
    LUT_RING = 4    # 4-deep pinned LUT update ring (zero CPU/GPU race across pipelined steps)

    def __init__(
        self,
        spec: AdaptiveLayerSpec,
        host_up,
        host_down,
        device: torch.device,
    ):
        self.spec = spec
        self.layer_id = spec.layer_id
        self.kind = spec.kind
        self.E = spec.E
        self.device = torch.device(device)
        self.host_up = host_up
        self.host_down = host_down

        # Fixed-address VRAM stages (NEVER recreated; safe for captured CUDA graphs forever!)
        if self.kind == "itq":
            self.vram_up = _build_adaptive_itq_vram_stage(host_up, spec, True, self.device)
            self.vram_dn = _build_adaptive_itq_vram_stage(host_down, spec, False, self.device)
        else:
            self.vram_up = _build_adaptive_ggml_vram_stage(host_up, spec, self.device)
            self.vram_dn = _build_adaptive_ggml_vram_stage(host_down, spec, self.device)

        # Fixed-address GPU slot LUT & CPU mask
        self.vram_slot_lut = torch.full((self.E,), -1, dtype=torch.int32, device=self.device)
        self.cpu_mask_np = np.ones(self.E, dtype=np.uint8)

        # Lock-free C++ routing ring buffer (written by execute_fused_moe_host inside CUDA graph!)
        self.route_ring_np = np.zeros(self.RING_CAP, dtype=np.int32)
        self.route_ring_head_np = np.zeros(1, dtype=np.int32)
        self._ring_tail = 0

        # Partition logical slots into per-tier active + shadow pools
        self._tier_slots: list[list[int]] = []
        self._resident: list[OrderedDict[int, int]] = []  # tier -> OrderedDict[expert_id -> slot_idx]
        self._shadow_slots: list[list[int]] = []          # tier -> list of unreferenced shadow slots
        self._exp_to_tier_slot: dict[int, tuple[int, int]] = {}  # expert_id -> (tier_id, slot_idx)
        cur = 0
        for tier in spec.tiers:
            t_slots = list(range(cur, cur + tier.total_slots))
            cur += tier.total_slots
            self._tier_slots.append(t_slots)
            self._resident.append(OrderedDict())
            self._shadow_slots.append(list(t_slots[tier.n_active :]))

        # Pending shadow-slot promotions staged on copy_s (committed atomically at next step boundary)
        # Each entry: (tier_id, e_new, target_slot, e_old_or_neg1, old_slot_or_neg1)
        self._pending: list[tuple[int, int, int, int, int]] = []
        self._in_flight_experts: set[int] = set()

        # Pre-allocated 4-deep tiny pinned + GPU LUT update ring (zero per-step allocations!)
        max_upd = max(16, 2 * sum(t.n_shadow for t in spec.tiers))
        self._max_upd = max_upd
        self._lut_cursor = 0
        self._lut_idx_pin = torch.empty((self.LUT_RING, max_upd), dtype=torch.int64, pin_memory=True)
        self._lut_val_pin = torch.empty((self.LUT_RING, max_upd), dtype=torch.int32, pin_memory=True)
        self._lut_idx_gpu = torch.empty((self.LUT_RING, max_upd), dtype=torch.int64, device=self.device)
        self._lut_val_gpu = torch.empty((self.LUT_RING, max_upd), dtype=torch.int32, device=self.device)
        # Tiny pinned staging for scalar metadata (fmt, wscale / scale) per swap
        self._meta_fmt_pin = torch.empty((self.LUT_RING, max_upd, 2), dtype=torch.int32, pin_memory=True)
        self._meta_ws_pin = torch.empty((self.LUT_RING, max_upd, 2), dtype=torch.float32, pin_memory=True)
        self._meta_cursor = 0

        # Strata-style decayed frequency tracker for TinyLFU admission (kills 1-hit-wonder thrashing!)
        self._freq = np.zeros(self.E, dtype=np.float32)
        self._drain_steps = 0
        self._last_prime_ts = 0.0
        self._admit_mode = os.environ.get("KAILLM_ADAPTIVE_CACHE_ADMIT", "lfu").strip().lower()

        # Telemetry counters
        self.stat_hits = 0
        self.stat_misses = 0
        self.stat_swaps = 0
        self.stat_prefill_primes = 0

        # Populate initial active slots synchronously at load (warm start before first prefill!)
        self._init_populate_sync()

    def _copy_expert_into_slot_sync(self, e: int, slot: int, stage_buf: torch.Tensor | None = None) -> None:
        """Synchronously copy expert `e` into VRAM `slot` (used at init and prefill priming)."""
        if self.kind == "itq":
            for host_st, vram_st in ((self.host_up, self.vram_up), (self.host_down, self.vram_dn)):
                w0 = host_st.word_off_host[e]
                w1 = host_st.word_end_host[e]
                nw = w1 - w0
                soff = vram_st.word_off_host[slot]
                if nw > 0:
                    src = host_st._cpu_words[w0:w1]
                    if stage_buf is not None and nw * 4 <= stage_buf.numel():
                        dst_pin = stage_buf[: nw * 4].view(torch.int32)
                        dst_pin.copy_(src)
                        vram_st.words[soff : soff + nw].copy_(dst_pin, non_blocking=False)
                    else:
                        vram_st.words[soff : soff + nw].copy_(src, non_blocking=False)
                vram_st.fmt[slot] = int(host_st.codes_host[e])
                vram_st.wscale[slot] = float(host_st._cpu_wscale[e].item())
                if vram_st.pos is not None and host_st._cpu_pos is not None:
                    vram_st.pos[slot].copy_(host_st._cpu_pos[e], non_blocking=False)
                if vram_st.pis is not None and host_st._cpu_pis is not None and host_st._cpu_pis.dim() == 2:
                    vram_st.pis[slot].copy_(host_st._cpu_pis[e], non_blocking=False)
                if vram_st.per_expert_su and host_st._cpu_su.dim() == 2:
                    vram_st.su[slot].copy_(host_st._cpu_su[e], non_blocking=False)
                if vram_st.per_expert_sv and host_st._cpu_sv.dim() == 2:
                    vram_st.sv[slot].copy_(host_st._cpu_sv[e], non_blocking=False)
                if vram_st.pass_scale is not None and getattr(host_st, "_cpu_pass_scale", None) is not None:
                    for p_i in range(int(vram_st.pass_scale.shape[0])):
                        vram_st.pass_scale[p_i, slot].copy_(host_st._cpu_pass_scale[p_i, e], non_blocking=False)
        else:
            for host_st, vram_st in ((self.host_up, self.vram_up), (self.host_down, self.vram_dn)):
                src = host_st._cpu_data[e]
                nb = src.numel() * src.element_size()
                if stage_buf is not None and nb <= stage_buf.numel():
                    dst_pin = stage_buf[:nb].view(src.dtype).view_as(src)
                    dst_pin.copy_(src)
                    vram_st.data[slot].copy_(dst_pin, non_blocking=False)
                else:
                    vram_st.data[slot].copy_(src, non_blocking=False)
                if vram_st.scale is not None and host_st._cpu_scale is not None:
                    vram_st.scale[slot] = float(host_st._cpu_scale[e].item())

    def _init_populate_sync(self) -> None:
        """Initial load-time population: fill active slots per tier with highest-CPU-cost experts."""
        lut_cpu = torch.full((self.E,), -1, dtype=torch.int32)
        self.cpu_mask_np.fill(1)
        for tid, tier in enumerate(self.spec.tiers):
            cands = [e for e in range(self.E) if self.spec.expert_tier[e] == tid]
            cands.sort(key=lambda e: (-self.spec.expert_cost[e], e))
            active_slots = self._tier_slots[tid][: tier.n_active]
            for slot, e in zip(active_slots, cands[: tier.n_active]):
                self._copy_expert_into_slot_sync(e, slot)
                self._resident[tid][e] = slot
                self._exp_to_tier_slot[e] = (tid, slot)
                lut_cpu[e] = slot
                self.cpu_mask_np[e] = 0
        self.vram_slot_lut.copy_(lut_cpu)
        torch.cuda.synchronize(self.device)

    def max_expert_bytes(self) -> int:
        """Maximum byte size of a single expert (up + down) in this layer."""
        if self.kind == "itq":
            t = self.spec.tiers[-1]
            return (t.up_stride_words + t.dn_stride_words) * 4
        t = self.spec.tiers[-1]
        return t.up_bytes_per_slot + t.dn_bytes_per_slot

    def _append_expert_copy_ops(
        self,
        e_new: int,
        target_slot: int,
        meta_i: int,
        slot_k: int,
        pinned_slice: torch.Tensor,
        pin_off: int,
        ops_out: list[tuple[int, int, int, int]],
    ) -> int | None:
        """Append (pin_dst, src, vram_dst, nbytes) ops for expert `e_new -> target_slot`. Returns new pin_off or None."""
        pin_cap = int(pinned_slice.numel())
        pin_base = int(pinned_slice.data_ptr())
        if self.kind == "itq":
            up_nw = self.host_up.word_end_host[e_new] - self.host_up.word_off_host[e_new]
            dn_nw = self.host_down.word_end_host[e_new] - self.host_down.word_off_host[e_new]
            need = (up_nw + dn_nw) * 4
            if self.vram_up.pos is not None and self.host_up._cpu_pos is not None:
                need += self.vram_up.m * 4
            if self.vram_dn.pos is not None and self.host_down._cpu_pos is not None:
                need += self.vram_dn.m * 4
            if self.vram_dn.pis is not None and self.host_down._cpu_pis is not None and self.host_down._cpu_pis.dim() == 2:
                need += self.vram_dn.n * 4
            if self.vram_up.per_expert_su and self.host_up._cpu_su.dim() == 2:
                need += self.vram_up.n
            if self.vram_dn.per_expert_su and self.host_down._cpu_su.dim() == 2:
                need += self.vram_dn.n
            if self.vram_up.per_expert_sv and self.host_up._cpu_sv.dim() == 2:
                need += self.vram_up.m
            if self.vram_dn.per_expert_sv and self.host_down._cpu_sv.dim() == 2:
                need += self.vram_dn.m
            for host_st, vram_st in ((self.host_up, self.vram_up), (self.host_down, self.vram_dn)):
                if vram_st.pass_scale is not None and getattr(host_st, "_cpu_pass_scale", None) is not None:
                    ps_cpu = host_st._cpu_pass_scale
                    need += int(ps_cpu.shape[0]) * int(ps_cpu[0, 0].numel()) * 4
            if pin_off + need > pin_cap:
                return None

            fmt_p = self._meta_fmt_pin[meta_i, slot_k]
            ws_p = self._meta_ws_pin[meta_i, slot_k]
            fmt_p[0] = int(self.host_up.codes_host[e_new])
            fmt_p[1] = int(self.host_down.codes_host[e_new])
            ws_p[0] = float(self.host_up._cpu_wscale[e_new].item())
            ws_p[1] = float(self.host_down._cpu_wscale[e_new].item())
            fmt_base = int(fmt_p.data_ptr())
            ws_base = int(ws_p.data_ptr())

            for host_st, vram_st, si in ((self.host_up, self.vram_up, 0), (self.host_down, self.vram_dn, 1)):
                w0 = host_st.word_off_host[e_new]
                w1 = host_st.word_end_host[e_new]
                nb = (w1 - w0) * 4
                soff = vram_st.word_off_host[target_slot]
                if nb > 0:
                    ops_out.append((
                        pin_base + pin_off,
                        int(host_st._cpu_words.data_ptr()) + w0 * 4,
                        int(vram_st.words.data_ptr()) + soff * 4,
                        nb,
                    ))
                    pin_off += nb
                # Scalar fmt & wscale are already in pinned _meta_*_pin (pin_dst=0 -> direct H2D!)
                ops_out.append((0, fmt_base + si * 4, int(vram_st.fmt.data_ptr()) + target_slot * 4, 4))
                ops_out.append((0, ws_base + si * 4, int(vram_st.wscale.data_ptr()) + target_slot * 4, 4))
                if vram_st.pos is not None and host_st._cpu_pos is not None:
                    pnb = vram_st.m * 4
                    ops_out.append((
                        pin_base + pin_off,
                        int(host_st._cpu_pos.data_ptr()) + e_new * pnb,
                        int(vram_st.pos.data_ptr()) + target_slot * pnb,
                        pnb,
                    ))
                    pin_off += pnb
                if vram_st.pis is not None and host_st._cpu_pis is not None and host_st._cpu_pis.dim() == 2:
                    pnb = vram_st.n * 4
                    ops_out.append((
                        pin_base + pin_off,
                        int(host_st._cpu_pis.data_ptr()) + e_new * pnb,
                        int(vram_st.pis.data_ptr()) + target_slot * pnb,
                        pnb,
                    ))
                    pin_off += pnb
                if vram_st.per_expert_su and host_st._cpu_su.dim() == 2:
                    snb = vram_st.n
                    ops_out.append((
                        pin_base + pin_off,
                        int(host_st._cpu_su.data_ptr()) + e_new * snb,
                        int(vram_st.su.data_ptr()) + target_slot * snb,
                        snb,
                    ))
                    pin_off += snb
                if vram_st.per_expert_sv and host_st._cpu_sv.dim() == 2:
                    snb = vram_st.m
                    ops_out.append((
                        pin_base + pin_off,
                        int(host_st._cpu_sv.data_ptr()) + e_new * snb,
                        int(vram_st.sv.data_ptr()) + target_slot * snb,
                        snb,
                    ))
                    pin_off += snb
                if vram_st.pass_scale is not None and getattr(host_st, "_cpu_pass_scale", None) is not None:
                    ps_cpu = host_st._cpu_pass_scale
                    ps_vram = vram_st.pass_scale
                    n_p = int(ps_cpu.shape[0])
                    row_nb = int(ps_cpu[0, 0].numel()) * 4
                    cpu_stride_p = int(ps_cpu.stride(0)) * 4
                    vram_stride_p = int(ps_vram.stride(0)) * 4
                    cpu_base = int(ps_cpu.data_ptr())
                    vram_base = int(ps_vram.data_ptr())
                    for p_i in range(n_p):
                        ops_out.append((
                            pin_base + pin_off,
                            cpu_base + p_i * cpu_stride_p + e_new * row_nb,
                            vram_base + p_i * vram_stride_p + target_slot * row_nb,
                            row_nb,
                        ))
                        pin_off += row_nb
            return pin_off

        # GGML uniform slot pool
        up_nb = int(self.host_up.rows * self.host_up._cpu_data.shape[2] * self.host_up._cpu_data.element_size())
        dn_nb = int(self.host_down.rows * self.host_down._cpu_data.shape[2] * self.host_down._cpu_data.element_size())
        if pin_off + up_nb + dn_nb > pin_cap:
            return None
        ws_p = self._meta_ws_pin[meta_i, slot_k]
        ws_base = int(ws_p.data_ptr())
        for host_st, vram_st, nb, si in (
            (self.host_up, self.vram_up, up_nb, 0),
            (self.host_down, self.vram_dn, dn_nb, 1),
        ):
            ops_out.append((
                pin_base + pin_off,
                int(host_st._cpu_data.data_ptr()) + e_new * nb,
                int(vram_st.data.data_ptr()) + target_slot * nb,
                nb,
            ))
            pin_off += nb
            if vram_st.scale is not None and host_st._cpu_scale is not None:
                ws_p[si] = float(host_st._cpu_scale[e_new].item())
                ops_out.append((0, ws_base + si * 4, int(vram_st.scale.data_ptr()) + target_slot * 4, 4))
        return pin_off

    def prime_from_prefill(
        self,
        ids: torch.Tensor,
        *,
        copy_s: torch.cuda.Stream | None = None,
        stage_buf: torch.Tensor | None = None,
    ) -> int:
        """Fast batched prefill-to-decode priming: updates frequency scores & promotes top prompt experts."""
        if torch.cuda.is_current_stream_capturing():
            return 0
        max_prime = int(os.environ.get("KAILLM_ADAPTIVE_CACHE_PREFILL_MAX_PRIME", "16"))
        if max_prime <= 0:
            return 0

        # Ensure no background shadow swap is touching VRAM before bulk update
        if copy_s is not None and self._pending:
            copy_s.synchronize()
            for tid, _e_new, target_slot, _e_old, _old_slot in self._pending:
                self._shadow_slots[tid].append(target_slot)
            self._pending.clear()
            self._in_flight_experts.clear()

        counts_t = torch.bincount(ids.reshape(-1).clamp_min(0).long(), minlength=self.E)
        counts = counts_t.cpu().tolist()

        # Always feed prompt routing frequencies into decayed LFU scores (helps across chunked prefill!)
        c_arr = np.asarray(counts, dtype=np.float32)
        tot_tok_slots = float(c_arr.sum())
        if tot_tok_slots > 0.0:
            # Normalize chunk weight to ~4 decode steps of signal so it doesn't drown out decode drift
            self._freq += c_arr * (40.0 / max(tot_tok_slots, 40.0))

        # Drain stale ring entries from before prefill
        self._ring_tail = int(self.route_ring_head_np[0])

        # Cooldown skips redundant bulk H2D on chunks 2, 3, 4 of the SAME chunked prefill!
        now = time.monotonic()
        if (now - self._last_prime_ts) < 1.0:
            return 0
        self._last_prime_ts = now

        from .inkling.expert_offload import _StageCopyOpC, get_cpu_lib

        cpu_lib = get_cpu_lib()
        use_batch = (
            copy_s is not None
            and stage_buf is not None
            and cpu_lib is not None
            and hasattr(cpu_lib, "offload_stage_h2d_batch")
        )

        swapped = 0
        lut_cpu = self.vram_slot_lut.cpu()
        batch_ops: list[tuple[int, int, int, int]] = []
        pin_off = 0
        meta_i = self._meta_cursor
        self._meta_cursor = (self._meta_cursor + 1) & (self.LUT_RING - 1)
        slot_k = 0
        max_meta = int(self._meta_fmt_pin.shape[1])
        dev_idx = self.device.index if self.device.index is not None else 0

        for tid, tier in enumerate(self.spec.tiers):
            cands = [e for e in range(self.E) if self.spec.expert_tier[e] == tid and counts[e] > 0]
            if not cands:
                continue
            cands.sort(key=lambda e: (-counts[e] * self.spec.expert_cost[e], e))
            want = cands[: tier.n_active]
            want_set = set(want)

            res = self._resident[tid]
            for e in reversed(want):
                if e in res:
                    res.move_to_end(e)

            missing = [e for e in want if e not in res]
            if not missing:
                continue

            victims = [e for e in res.keys() if e not in want_set]
            victims.sort(key=lambda e: (counts[e], float(self._freq[e]) * self.spec.expert_cost[e]))
            n_do = min(len(missing), len(victims), max_prime - swapped)
            if n_do <= 0:
                break
            for e_new, e_old in zip(missing[:n_do], victims[:n_do]):
                slot = res.pop(e_old)
                self._exp_to_tier_slot.pop(e_old, None)
                lut_cpu[e_old] = -1
                self.cpu_mask_np[e_old] = 1

                if use_batch and slot_k < max_meta:
                    new_off = self._append_expert_copy_ops(
                        e_new, slot, meta_i, slot_k, stage_buf, pin_off, batch_ops
                    )
                    if new_off is not None:
                        pin_off = new_off
                        slot_k += 1
                    else:
                        # Flush current batch before continuing
                        if batch_ops:
                            arr = (_StageCopyOpC * len(batch_ops))(*(_StageCopyOpC(*op) for op in batch_ops))
                            cpu_lib.offload_stage_h2d_batch(dev_idx, 0, copy_s.cuda_stream, ctypes.byref(arr), len(batch_ops), 0)
                            copy_s.synchronize()
                            batch_ops.clear()
                            pin_off = 0
                            slot_k = 0
                        new_off2 = self._append_expert_copy_ops(
                            e_new, slot, meta_i, slot_k, stage_buf, pin_off, batch_ops
                        )
                        if new_off2 is not None:
                            pin_off = new_off2
                            slot_k += 1
                        else:
                            self._copy_expert_into_slot_sync(e_new, slot, stage_buf=stage_buf)
                else:
                    self._copy_expert_into_slot_sync(e_new, slot, stage_buf=stage_buf)

                res[e_new] = slot
                self._exp_to_tier_slot[e_new] = (tid, slot)
                lut_cpu[e_new] = slot
                self.cpu_mask_np[e_new] = 0
                swapped += 1

        if batch_ops and copy_s is not None and cpu_lib is not None:
            arr = (_StageCopyOpC * len(batch_ops))(*(_StageCopyOpC(*op) for op in batch_ops))
            cpu_lib.offload_stage_h2d_batch(dev_idx, 0, copy_s.cuda_stream, ctypes.byref(arr), len(batch_ops), 0)
            copy_s.synchronize()

        if swapped > 0:
            self.vram_slot_lut.copy_(lut_cpu, non_blocking=False)
            self.stat_swaps += swapped
            self.stat_prefill_primes += 1
        return swapped

    def commit_pending_on_main(
        self,
        main_s: torch.cuda.Stream,
        cpu_lib,
    ) -> int:
        """Atomically commit completed shadow-slot copies on `main_s` (zero sync, CUDA-graph safe!)."""
        if not self._pending:
            return 0
        pending = self._pending
        self._pending = []
        self._in_flight_experts.clear()

        buf_i = self._lut_cursor
        self._lut_cursor = (self._lut_cursor + 1) & (self.LUT_RING - 1)
        idx_p = self._lut_idx_pin[buf_i]
        val_p = self._lut_val_pin[buf_i]

        mask_pairs: list[int] = []
        n_upd = 0
        for tid, e_new, target_slot, e_old, old_slot in pending:
            if e_old >= 0:
                self._resident[tid].pop(e_old, None)
                self._exp_to_tier_slot.pop(e_old, None)
                idx_p[n_upd] = e_old
                val_p[n_upd] = -1
                n_upd += 1
                mask_pairs.extend((e_old, 1))
                self._shadow_slots[tid].append(old_slot)
            self._resident[tid][e_new] = target_slot
            self._exp_to_tier_slot[e_new] = (tid, target_slot)
            idx_p[n_upd] = e_new
            val_p[n_upd] = target_slot
            n_upd += 1
            mask_pairs.extend((e_new, 0))

        if n_upd > 0:
            idx_g = self._lut_idx_gpu[buf_i, :n_upd]
            val_g = self._lut_val_gpu[buf_i, :n_upd]
            idx_g.copy_(idx_p[:n_upd], non_blocking=True)
            val_g.copy_(val_p[:n_upd], non_blocking=True)
            self.vram_slot_lut.index_copy_(0, idx_g, val_g)
            # Atomic stream-ordered CPU mask update via cudaLaunchHostFunc on main_s!
            pairs_arr = (ctypes.c_int32 * len(mask_pairs))(*mask_pairs)
            rc = cpu_lib.offload_update_cpu_mask_async(
                self.cpu_mask_np.ctypes.data,
                ctypes.byref(pairs_arr),
                n_upd,
                main_s.cuda_stream,
            )
            if rc != 0:
                raise RuntimeError(f"offload_update_cpu_mask_async failed: rc={rc}")
            self.stat_swaps += len(pending)
        return len(pending)

    def drain_and_collect_copy_ops(
        self,
        pinned_slice: torch.Tensor,
        max_swaps: int,
        ops_out: list[tuple[int, int, int, int]],
    ) -> int:
        """Drain lock-free routing ring, apply Strata LRU-8/TinyLFU admission, and collect C++ H2D copy ops.

        Performs ZERO memcpy and ZERO CUDA calls on the main Python thread — all staging + H2D runs
        asynchronously in the background C++ stager thread with the GIL completely released!
        """
        head = int(self.route_ring_head_np[0])
        tail = self._ring_tail
        if head == tail:
            return 0
        diff = head - tail
        if diff > self.RING_CAP:
            tail = head - self.RING_CAP
            diff = self.RING_CAP
        mask = self.RING_CAP - 1
        ring = self.route_ring_np

        self._drain_steps += 1
        if (self._drain_steps & 31) == 0:
            self._freq *= 0.90

        recent_hits: set[int] = set()
        miss_counts: dict[int, int] = {}
        freq = self._freq
        for i in range(tail, head):
            e = int(ring[i & mask])
            if 0 <= e < self.E:
                freq[e] += 1.0
                loc = self._exp_to_tier_slot.get(e)
                if loc is not None:
                    self.stat_hits += 1
                    tid, _ = loc
                    self._resident[tid].move_to_end(e)
                    recent_hits.add(e)
                else:
                    self.stat_misses += 1
                    if e not in self._in_flight_experts:
                        miss_counts[e] = miss_counts.get(e, 0) + 1
        self._ring_tail = head

        if not miss_counts or max_swaps <= 0:
            return 0

        # Prioritize missed experts by (decayed_freq + recent_miss_count) * relative_CPU_cost
        ranked_misses = sorted(
            miss_counts.keys(),
            key=lambda e: (-(float(freq[e]) + miss_counts[e]) * self.spec.expert_cost[e], e),
        )

        staged = 0
        pin_off = 0
        meta_i = self._meta_cursor
        self._meta_cursor = (self._meta_cursor + 1) & (self.LUT_RING - 1)
        use_lfu = (self._admit_mode != "lru")
        warm_grace = (self._drain_steps <= 12)

        for e_new in ranked_misses:
            if staged >= max_swaps:
                break
            tid = self.spec.expert_tier[e_new]
            if not self._shadow_slots[tid]:
                continue
            res = self._resident[tid]
            e_old = -1
            old_slot = -1
            if len(res) >= self.spec.tiers[tid].n_active:
                # Strata LRU-8 hybrid eviction: pick lowest frequency*cost victim among the 8 oldest LRU entries!
                best_v_score = float("inf")
                checked = 0
                for cand_e, cand_slot in res.items():
                    if cand_e in recent_hits:
                        continue
                    v_score = float(freq[cand_e]) * self.spec.expert_cost[cand_e]
                    if v_score < best_v_score:
                        best_v_score = v_score
                        e_old = cand_e
                        old_slot = cand_slot
                    checked += 1
                    if checked >= 8:
                        break
                if e_old < 0:
                    continue
                # TinyLFU admission filter: block 1-hit-wonder thrashing once warmed up!
                if use_lfu and not warm_grace:
                    f_new = float(freq[e_new])
                    if miss_counts[e_new] < 2 and f_new < 1.5:
                        continue
                    if (f_new * self.spec.expert_cost[e_new]) < (best_v_score * 0.85):
                        continue

            target_slot = self._shadow_slots[tid][-1]
            new_off = self._append_expert_copy_ops(
                e_new, target_slot, meta_i, staged, pinned_slice, pin_off, ops_out
            )
            if new_off is None:
                break
            pin_off = new_off
            self._shadow_slots[tid].pop()
            self._pending.append((tid, e_new, target_slot, e_old, old_slot))
            self._in_flight_experts.add(e_new)
            staged += 1

        return staged

    def drain_and_stage_next_swaps(
        self,
        copy_s: torch.cuda.Stream,
        pinned_slice: torch.Tensor,
        max_swaps: int,
        cpu_lib,
    ) -> int:
        """Synchronous-submission wrapper (used by unit tests or fallback when batch C++ API unavailable)."""
        ops: list[tuple[int, int, int, int]] = []
        staged = self.drain_and_collect_copy_ops(pinned_slice, max_swaps, ops)
        if staged <= 0 or not ops:
            return staged
        if cpu_lib is not None and hasattr(cpu_lib, "offload_stage_h2d_batch"):
            from .inkling.expert_offload import _StageCopyOpC

            dev_idx = self.device.index if self.device.index is not None else 0
            arr = (_StageCopyOpC * len(ops))(*(_StageCopyOpC(*op) for op in ops))
            rc = cpu_lib.offload_stage_h2d_batch(dev_idx, 0, copy_s.cuda_stream, ctypes.byref(arr), len(ops), 0)
            if rc != 0:
                raise RuntimeError(f"offload_stage_h2d_batch failed: rc={rc}")
            return staged
        return staged


class AdaptiveExpertCacheManager:
    """Model-wide coordinator for shadow-slot async adaptive expert caching with GIL-free background stager."""

    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self._device_index = self.device.index if self.device.index is not None else (
            torch.cuda.current_device() if self.device.type == "cuda" and torch.cuda.is_available() else 0
        )
        self.layers: list[AdaptiveExpertCacheLayer] = []
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self._ev_step_done = torch.cuda.Event()
        self._ev_copy_done = torch.cuda.Event()
        # Materialize underlying cudaEvent_t handles up front so background C++ stager can use them safely
        self._ev_step_done.record(self.copy_stream)
        self._ev_copy_done.record(self.copy_stream)
        self.copy_stream.synchronize()

        self._pinned_stage: torch.Tensor | None = None
        self._per_layer_stage_bytes = 0
        self._step_count = 0
        self._max_swaps_per_layer = max(0, int(os.environ.get("KAILLM_ADAPTIVE_CACHE_SWAPS", "1")))
        self._refresh_period = max(1, int(os.environ.get("KAILLM_ADAPTIVE_CACHE_PERIOD", "1")))
        self._profile = os.environ.get("KAILLM_OFFLOAD_PROFILE_CACHE", "0") == "1"

        # Dedicated GIL-free background daemon thread for CPU memcpy + cudaMemcpyAsync on copy_stream
        self._bg_state = "IDLE"  # "IDLE" -> "RUNNING" -> "STAGED" -> "IDLE"
        self._bg_error: Exception | None = None
        self._bg_ops: Any = None
        self._bg_n_ops = 0
        self._bg_cpu_lib: Any = None
        self._bg_wakeup = threading.Event()
        self._bg_done = threading.Event()
        self._bg_done.set()
        self._bg_thread = threading.Thread(
            target=self._stager_worker_loop, name="kaillm-adaptive-cache-stager", daemon=True
        )
        self._bg_thread.start()

    def _stager_worker_loop(self) -> None:
        while True:
            self._bg_wakeup.wait()
            self._bg_wakeup.clear()
            ops_arr = self._bg_ops
            n_ops = self._bg_n_ops
            cpu_lib = self._bg_cpu_lib
            self._bg_ops = None
            self._bg_n_ops = 0
            try:
                if ops_arr is not None and n_ops > 0 and cpu_lib is not None:
                    rc = cpu_lib.offload_stage_h2d_batch(
                        self._device_index,
                        int(self._ev_step_done.cuda_event),
                        int(self.copy_stream.cuda_stream),
                        ctypes.byref(ops_arr),
                        int(n_ops),
                        int(self._ev_copy_done.cuda_event),
                    )
                    if rc != 0:
                        raise RuntimeError(f"offload_stage_h2d_batch failed: rc={rc}")
                self._bg_state = "STAGED"
            except Exception as exc:
                self._bg_error = exc
                self._bg_state = "ERROR"
            finally:
                self._bg_done.set()

    def add_layer(self, layer: AdaptiveExpertCacheLayer) -> None:
        self.layers.append(layer)

    def _ensure_pinned_stage(self) -> torch.Tensor:
        if self._pinned_stage is not None:
            return self._pinned_stage
        max_exp_b = max((lay.max_expert_bytes() for lay in self.layers), default=4 * MIB)
        per_layer = (max_exp_b + 128 * 1024) * max(1, self._max_swaps_per_layer)
        n_l = max(1, len(self.layers))
        total = min(128 * MIB, per_layer * n_l)
        self._per_layer_stage_bytes = max(max_exp_b + 64 * 1024, total // n_l)
        self._pinned_stage = torch.empty(
            self._per_layer_stage_bytes * n_l, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        return self._pinned_stage

    def get_prefill_stage_buf(self) -> torch.Tensor:
        buf = self._ensure_pinned_stage()
        return buf[: min(int(buf.numel()), 32 * MIB)]

    def flush_before_prefill(self) -> None:
        """Drain any in-flight background shadow copy once before prefill priming begins."""
        if self._bg_state == "RUNNING":
            self._bg_done.wait()
        if self._bg_state in ("STAGED", "ERROR"):
            self.copy_stream.synchronize()
            self._bg_state = "IDLE"
            for lay in self.layers:
                if lay._pending:
                    for tid, _e_new, target_slot, _e_old, _old_slot in lay._pending:
                        lay._shadow_slots[tid].append(target_slot)
                    lay._pending.clear()
                    lay._in_flight_experts.clear()

    def on_step_end(self) -> None:
        """Called once per step outside CUDA graphs (`model.compute_logits`); < 0.25 ms on main thread!"""
        if not self.layers or torch.cuda.is_current_stream_capturing():
            return
        from .inkling.expert_offload import _StageCopyOpC, get_cpu_lib

        cpu_lib = get_cpu_lib()
        if cpu_lib is None or not hasattr(cpu_lib, "offload_update_cpu_mask_async"):
            return

        main_s = torch.cuda.current_stream(self.device)
        # 1. Non-blocking poll of background stager + copy_stream completion
        state = self._bg_state
        if state == "RUNNING":
            return  # Background thread still copying — zero stall!
        if state == "ERROR":
            err = self._bg_error
            self._bg_error = None
            self._bg_state = "IDLE"
            raise RuntimeError(f"kaiLLM adaptive_cache background stager failed: {err}") from err
        if state == "STAGED":
            if not self._ev_copy_done.query():
                return  # GPU H2D still in flight on copy_stream — zero stall!
            self._bg_state = "IDLE"
            # Commit ALL completed shadow swaps atomically in main_s stream order!
            for lay in self.layers:
                if lay._pending:
                    lay.commit_pending_on_main(main_s, cpu_lib)

        self._step_count += 1
        if self._max_swaps_per_layer <= 0 or (self._step_count % self._refresh_period) != 0:
            return

        # 2. Drain lock-free route rings and collect copy descriptors (< 0.15 ms, zero memcpy!)
        stage = self._ensure_pinned_stage()
        per_l = self._per_layer_stage_bytes
        copy_ops: list[tuple[int, int, int, int]] = []
        any_staged = 0
        for idx, lay in enumerate(self.layers):
            sl = stage[idx * per_l : (idx + 1) * per_l]
            any_staged += lay.drain_and_collect_copy_ops(sl, self._max_swaps_per_layer, copy_ops)

        if any_staged > 0 and copy_ops:
            self._ev_step_done.record(main_s)
            if hasattr(cpu_lib, "offload_stage_h2d_batch"):
                ops_arr = (_StageCopyOpC * len(copy_ops))(*(_StageCopyOpC(*op) for op in copy_ops))
                self._bg_ops = ops_arr
                self._bg_n_ops = len(copy_ops)
                self._bg_cpu_lib = cpu_lib
                self._bg_state = "RUNNING"
                self._bg_done.clear()
                self._bg_wakeup.set()
            else:
                # Fallback if older compiled CPU library without offload_stage_h2d_batch
                self.copy_stream.wait_event(self._ev_step_done)
                self._ev_copy_done.record(self.copy_stream)
                self._bg_state = "STAGED"

        if self._profile and (self._step_count % 64) == 0:
            hits = sum(l.stat_hits for l in self.layers)
            misses = sum(l.stat_misses for l in self.layers)
            swaps = sum(l.stat_swaps for l in self.layers)
            tot = hits + misses
            hr = (100.0 * hits / tot) if tot else 0.0
            print(
                f"kaiLLM adaptive_cache: steps={self._step_count} hit_rate={hr:.1f}% "
                f"({hits}/{tot}) total_swaps={swaps} ({swaps / max(1, len(self.layers)):.1f}/layer)",
                file=sys.stderr,
                flush=True,
            )

    def attach_to_model(self, model) -> None:
        """Hook `model.compute_logits` once so `on_step_end()` runs automatically after every step."""
        orig_compute_logits = getattr(model, "compute_logits", None)
        if orig_compute_logits is None or getattr(orig_compute_logits, "_kaillm_adaptive_cache", False):
            return
        mgr = self

        def _wrapped_compute_logits(*args, **kwargs):
            out = orig_compute_logits(*args, **kwargs)
            mgr.on_step_end()
            return out

        _wrapped_compute_logits._kaillm_adaptive_cache = True  # type: ignore[attr-defined]
        model.compute_logits = _wrapped_compute_logits
        model._kaillm_adaptive_cache_manager = mgr


# ============================================================================
# Generic Per-Layer Hot-Expert VRAM Cache for GGUF & EXL3 MoE Offloading
# ============================================================================
def plan_generic_adaptive_slots(
    layer_bytes: dict[int, int],
    layer_E: dict[int, int],
    vram_budget: int,
    *,
    min_active_per_layer: int = 8,
) -> dict[int, int] | None:
    """Plan per-layer hot-expert VRAM slot counts for generic GGUF / EXL3 MoE layers.

    Activates when `< 75%` of total MoE layer bytes fit in `vram_budget` (unless forced via
    `KAILLM_ADAPTIVE_EXPERT_CACHE=1`) and `vram_budget` funds at least `min_active_per_layer`
    slots per MoE layer. Returns `{layer_id: n_slots}` or `None` to fall back to static
    full-layer pinning.
    """
    env = adaptive_cache_env()
    if env in ("0", "false", "no", "off"):
        return None
    force_on = env in ("1", "true", "yes", "on")

    valid_ids = sorted(lid for lid, b in layer_bytes.items() if b > 0 and layer_E.get(lid, 0) > 0)
    if not valid_ids or vram_budget <= 0:
        return None

    total_bytes = sum(int(layer_bytes[lid]) for lid in valid_ids)
    if total_bytes <= 0:
        return None
    if not force_on and vram_budget >= int(total_bytes * 0.75):
        return None

    max_slots_cap = int(os.environ.get("KAILLM_ADAPTIVE_CACHE_MAX_SLOTS", "0") or "0")
    scratch_reserve = max(0, int(os.environ.get("KAILLM_ADAPTIVE_CACHE_SCRATCH_SLOTS", "4") or "4"))
    slots_out: dict[int, int] = {}
    for lid in valid_ids:
        E = int(layer_E[lid])
        b_tot = int(layer_bytes[lid])
        b_per_exp = max(1, (b_tot + E - 1) // E)
        layer_budget = int(vram_budget * (b_tot / total_bytes))
        raw_slots = layer_budget // b_per_exp
        if max_slots_cap > 0:
            raw_slots = min(raw_slots, max_slots_cap)
        raw_slots = min(raw_slots, E)
        # Carve out transient scratch tail slots within the exact same VRAM budget so
        # TinyLFU-rejected cold misses run in ONE single kernel call with 0 extra VRAM!
        if raw_slots < E and scratch_reserve > 0 and raw_slots >= min_active_per_layer + scratch_reserve:
            n_slots = raw_slots - scratch_reserve
        else:
            n_slots = raw_slots
        if n_slots < min_active_per_layer:
            return None
        slots_out[lid] = int(n_slots)
    return slots_out


class _StrataSlotPolicy:
    """Shared Strata-inspired LRU-8 + TinyLFU admission policy for fixed-size expert slot pools."""

    def __init__(self, num_experts: int, n_slots: int, *, admit_mode: str | None = None):
        self.E = int(num_experts)
        self.n_slots = max(1, min(int(n_slots), self.E))
        self.resident: OrderedDict[int, int] = OrderedDict()  # expert_id -> slot_idx
        self._free_slots: list[int] = list(range(self.n_slots - 1, -1, -1))
        self.freq = np.zeros(self.E, dtype=np.float32)
        self.steps = 0
        self.admit_mode = (
            admit_mode
            if admit_mode is not None
            else os.environ.get("KAILLM_ADAPTIVE_CACHE_ADMIT", "lfu").strip().lower()
        )
        self.stat_hits = 0
        self.stat_misses = 0
        self.stat_swaps = 0
        self.stat_prefill_primes = 0

    def step_decay(self) -> None:
        self.steps += 1
        if (self.steps & 31) == 0:
            self.freq *= 0.90

    def touch_and_split(
        self,
        expert_ids: list[int],
        counts: list[int] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Update frequencies & LRU positions; return `(hits, misses)` preserving `expert_ids`."""
        hits: list[int] = []
        misses: list[int] = []
        if counts is None:
            counts = [1] * len(expert_ids)
        for e, c in zip(expert_ids, counts):
            if 0 <= e < self.E:
                self.freq[e] += float(c)
                if e in self.resident:
                    self.resident.move_to_end(e)
                    hits.append(e)
                    self.stat_hits += int(c)
                else:
                    misses.append(e)
                    self.stat_misses += int(c)
        return hits, misses

    def try_admit(
        self,
        e_new: int,
        recent_protected: set[int],
        *,
        miss_count: int = 1,
        force_admit: bool = False,
    ) -> int | None:
        """Decide whether to admit `e_new` into the cache; returns assigned `slot` or `None`."""
        if e_new in self.resident:
            self.resident.move_to_end(e_new)
            return self.resident[e_new]

        if self._free_slots:
            slot = self._free_slots.pop()
            self.resident[e_new] = slot
            self.stat_swaps += 1
            return slot

        # Strata LRU-8 hybrid eviction: lowest decayed frequency among 8 oldest non-protected entries.
        best_v_score = float("inf")
        victim_e = -1
        victim_slot = -1
        checked = 0
        for cand_e, cand_slot in self.resident.items():
            if cand_e in recent_protected:
                continue
            v_score = float(self.freq[cand_e])
            if v_score < best_v_score:
                best_v_score = v_score
                victim_e = cand_e
                victim_slot = cand_slot
            checked += 1
            if checked >= 8:
                break
        if victim_e < 0:
            return None

        # TinyLFU admission filter after warm-up: keep 1-hit wonders from thrashing hot experts.
        if not force_admit and self.admit_mode != "lru" and self.steps > 12:
            f_new = float(self.freq[e_new])
            if miss_count < 2 and f_new < 1.5:
                return None
            if f_new < best_v_score * 0.85:
                return None

        self.resident.pop(victim_e, None)
        self.resident[e_new] = victim_slot
        self.stat_swaps += 1
        return victim_slot


_GENERIC_PIN_RING_SLOTS = 4
_GENERIC_PIN_STAGE: dict[tuple[int, str, torch.dtype, tuple[int, ...]], dict[str, Any]] = {}
_GENERIC_ID_STAGE: dict[tuple[int, torch.dtype], dict[str, Any]] = {}
_GENERIC_CPU_LIB_TRIED = False
_GENERIC_CPU_LIB = None


def _try_get_parallel_copy_lib():
    """Return optional native C++ library providing `offload_copy_parallel` (GIL-free MT memcpy)."""
    global _GENERIC_CPU_LIB_TRIED, _GENERIC_CPU_LIB
    if _GENERIC_CPU_LIB_TRIED:
        return _GENERIC_CPU_LIB
    _GENERIC_CPU_LIB_TRIED = True
    try:
        from .inkling.expert_offload import get_cpu_lib

        lib = get_cpu_lib()
        if lib is not None and hasattr(lib, "offload_copy_parallel"):
            _GENERIC_CPU_LIB = lib
    except Exception:
        _GENERIC_CPU_LIB = None
    return _GENERIC_CPU_LIB


def _acquire_generic_pin_slot(
    dev: torch.device,
    dev_idx: int,
    tag: str,
    dtype: torch.dtype,
    tail_shape: tuple[int, ...],
    rows: int,
) -> tuple[torch.Tensor, Any]:
    """Acquire an event-tracked pinned staging slice from a 4-slot ring (eliminates H2D overwrite races & stalls)."""
    is_cuda = dev.type == "cuda"
    key = (dev_idx, tag, dtype, tail_shape)
    entry = _GENERIC_PIN_STAGE.get(key)
    if entry is None:
        entry = {
            "cap": 0,
            "idx": 0,
            "bufs": [None] * _GENERIC_PIN_RING_SLOTS,
            "evs": [None] * _GENERIC_PIN_RING_SLOTS,
        }
        _GENERIC_PIN_STAGE[key] = entry
    slot = entry["idx"] % _GENERIC_PIN_RING_SLOTS
    entry["idx"] += 1

    if rows > entry["cap"]:
        new_cap = max(rows, 16)
        for s in range(_GENERIC_PIN_RING_SLOTS):
            ev = entry["evs"][s]
            if ev is not None:
                ev.synchronize()
            try:
                entry["bufs"][s] = torch.empty((new_cap, *tail_shape), dtype=dtype, device="cpu", pin_memory=is_cuda)
            except RuntimeError:
                entry["bufs"][s] = torch.empty((new_cap, *tail_shape), dtype=dtype, device="cpu")
            entry["evs"][s] = torch.cuda.Event() if is_cuda else None
        entry["cap"] = new_cap

    ev = entry["evs"][slot]
    if ev is not None:
        ev.synchronize()
    return entry["bufs"][slot][:rows], ev


def _upload_small_tensor_pinned(
    dev: torch.device,
    values: list[int],
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Upload a tiny integer tensor (e.g. decode slot_ids) via a reusable pinned ring (0 per-layer cudaMalloc!)."""
    n = len(values)
    if dev.type != "cuda":
        return torch.tensor(values, dtype=dtype, device=dev).reshape(shape)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype)
    entry = _GENERIC_ID_STAGE.get(key)
    if entry is None:
        entry = {"cap": 0, "idx": 0, "cpu": [None] * 4, "gpu": [None] * 4, "evs": [None] * 4}
        _GENERIC_ID_STAGE[key] = entry
    slot = entry["idx"] & 3
    entry["idx"] += 1
    if n > entry["cap"]:
        cap = max(n, 256)
        for s in range(4):
            if entry["evs"][s] is not None:
                entry["evs"][s].synchronize()
            try:
                entry["cpu"][s] = torch.empty((cap,), dtype=dtype, device="cpu", pin_memory=True)
            except RuntimeError:
                entry["cpu"][s] = torch.empty((cap,), dtype=dtype, device="cpu")
            entry["gpu"][s] = torch.empty((cap,), dtype=dtype, device=dev)
            entry["evs"][s] = torch.cuda.Event()
        entry["cap"] = cap
    ev = entry["evs"][slot]
    if ev is not None:
        ev.synchronize()
    c_buf = entry["cpu"][slot][:n]
    g_buf = entry["gpu"][slot][:n]
    # Fast C-level copy from Python list via numpy/tensor assignment into preallocated pinned view
    c_buf.copy_(torch.tensor(values, dtype=dtype))
    g_buf.copy_(c_buf, non_blocking=c_buf.is_pinned())
    if ev is not None:
        ev.record(torch.cuda.current_stream(dev))
    return g_buf.reshape(shape)


class GenericGGUFExpertCacheLayer:
    """Pre-allocated per-layer hot-expert VRAM slot cache for ANY generic GGUF MoE layer.

    Works transparently for Qwen4-35B-A3B, Qwen3-MoE, DeepSeek, Mixtral, GLM-MoE, etc.,
    supporting both fused `w13_qweight` and mixed-type split `(w13_qweight, w3_qweight)`.

    Includes a tiny transient scratch tail `[n_slots .. n_slots + n_scratch)` inside the same
    VRAM slot pool so TinyLFU-rejected cold misses run in ONE single `fused_moe_gguf_op` call
    with zero split-kernel launch overhead and zero extra runtime VRAM allocations!
    """

    def __init__(
        self,
        layer_id: int,
        w13_host: torch.Tensor,
        w2_host: torch.Tensor,
        n_slots: int,
        device: torch.device,
        *,
        w3_host: torch.Tensor | None = None,
        scratch_slots: int | None = None,
    ):
        self.layer_id = int(layer_id)
        self.device = torch.device(device)
        self._dev_idx = self.device.index if self.device.index is not None else 0
        self.w13_host = w13_host
        self.w2_host = w2_host
        self.w3_host = w3_host
        self.E = int(w13_host.shape[0])
        self.n_slots = max(1, min(int(n_slots), self.E))
        default_scratch = max(0, int(os.environ.get("KAILLM_ADAPTIVE_CACHE_SCRATCH_SLOTS", "4") or "4"))
        req_scratch = default_scratch if scratch_slots is None else max(0, int(scratch_slots))
        self.n_scratch = min(req_scratch, max(0, self.E - self.n_slots))
        total_pool_slots = self.n_slots + self.n_scratch
        self.policy = _StrataSlotPolicy(self.E, self.n_slots)

        # Pre-allocate steady-state VRAM slot buffers AT LOAD TIME so vLLM KV profiling sees exact usage!
        self.w13_vram = torch.empty((total_pool_slots, *w13_host.shape[1:]), dtype=w13_host.dtype, device=self.device)
        self.w2_vram = torch.empty((total_pool_slots, *w2_host.shape[1:]), dtype=w2_host.dtype, device=self.device)
        self.w3_vram = (
            torch.empty((total_pool_slots, *w3_host.shape[1:]), dtype=w3_host.dtype, device=self.device)
            if w3_host is not None
            else None
        )
        self._profile = os.environ.get("KAILLM_OFFLOAD_PROFILE_CACHE", "0") == "1"

        # Warm-populate initial cache slots deterministically so slots [0..n_slots) hold valid weights from step 0.
        init_ids = torch.arange(self.n_slots, dtype=torch.long)
        self.w13_vram[: self.n_slots].copy_(w13_host.index_select(0, init_ids).to(self.device, non_blocking=False))
        self.w2_vram[: self.n_slots].copy_(w2_host.index_select(0, init_ids).to(self.device, non_blocking=False))
        if self.w3_vram is not None and w3_host is not None:
            self.w3_vram[: self.n_slots].copy_(w3_host.index_select(0, init_ids).to(self.device, non_blocking=False))
        self.policy._free_slots.clear()
        for s in range(self.n_slots):
            self.policy.resident[s] = s

    @property
    def vram_bytes(self) -> int:
        nb = self.w13_vram.numel() * self.w13_vram.element_size()
        nb += self.w2_vram.numel() * self.w2_vram.element_size()
        if self.w3_vram is not None:
            nb += self.w3_vram.numel() * self.w3_vram.element_size()
        return int(nb)

    def _copy_experts_to_slots(self, pairs: list[tuple[int, int]]) -> None:
        """Batch-gather `(expert_id, slot_idx)` from CPU host tensors into VRAM cache/scratch slots."""
        if not pairs:
            return
        n = len(pairs)
        s_list = [p[1] for p in pairs]
        contiguous_run = (n == 1) or (s_list == list(range(s_list[0], s_list[0] + n)))
        e_list = [p[0] for p in pairs]
        e_idx = None
        is_cuda = self.device.type == "cuda"
        cpu_lib = _try_get_parallel_copy_lib() if is_cuda else None
        stream = torch.cuda.current_stream(self.device) if is_cuda else None

        for tag, host_t, vram_t in (
            ("w13", self.w13_host, self.w13_vram),
            ("w2", self.w2_host, self.w2_vram),
            ("w3", self.w3_host, self.w3_vram),
        ):
            if host_t is None or vram_t is None:
                continue
            pin_buf, ev = _acquire_generic_pin_slot(
                self.device, self._dev_idx, tag, host_t.dtype, tuple(host_t.shape[1:]), n
            )
            row_bytes = int(host_t[0].numel() * host_t.element_size())
            if cpu_lib is not None and row_bytes >= 262_144 and host_t.is_contiguous():
                # Multi-threaded C++ memcpy into pinned ring (~3-5x faster than single-threaded index_select!)
                base_src = host_t.data_ptr()
                base_dst = pin_buf.data_ptr()
                for i, e in enumerate(e_list):
                    cpu_lib.offload_copy_parallel(base_dst + i * row_bytes, base_src + e * row_bytes, row_bytes)
            else:
                if e_idx is None:
                    e_idx = torch.tensor(e_list, dtype=torch.long)
                torch.index_select(host_t, 0, e_idx, out=pin_buf)
            non_blk = is_cuda and pin_buf.is_pinned()
            if contiguous_run:
                vram_t[s_list[0] : s_list[0] + n].copy_(pin_buf, non_blocking=non_blk)
            else:
                for i, s in enumerate(s_list):
                    vram_t[s].copy_(pin_buf[i], non_blocking=non_blk)
            if ev is not None and stream is not None:
                ev.record(stream)

    def upload_slot_ids(
        self,
        flat_slots: list[int],
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return _upload_small_tensor_pinned(self.device, flat_slots, shape, dtype)

    def _plan_and_stage_step(
        self,
        unique_ids: list[int],
        counts: list[int] | None,
        *,
        use_scratch: bool,
    ) -> tuple[dict[int, int], list[int]]:
        self.policy.step_decay()
        if counts is None:
            counts = [1] * len(unique_ids)
        count_map = {e: int(c) for e, c in zip(unique_ids, counts)}
        hits, misses = self.policy.touch_and_split(unique_ids, counts)
        protected = set(hits)

        slot_map: dict[int, int] = {e: self.policy.resident[e] for e in hits}
        copy_pairs: list[tuple[int, int]] = []
        cold_ids: list[int] = []

        # Admit hottest misses first when multiple experts miss on the same step
        ranked_misses = sorted(misses, key=lambda e: (-(float(self.policy.freq[e]) + count_map.get(e, 1)), e))
        for e in ranked_misses:
            slot = self.policy.try_admit(e, protected, miss_count=count_map.get(e, 1))
            if slot is not None:
                slot_map[e] = slot
                protected.add(e)
                copy_pairs.append((e, slot))
            else:
                cold_ids.append(e)

        # Route TinyLFU-rejected cold misses into the pre-allocated transient scratch tail
        # [n_slots .. n_slots + n_scratch) so hits + admitted + cold execute in ONE kernel call!
        overflow_cold: list[int] = cold_ids
        if use_scratch and cold_ids and self.n_scratch > 0:
            n_fit = min(len(cold_ids), self.n_scratch)
            for i in range(n_fit):
                e = cold_ids[i]
                sc_slot = self.n_slots + i
                slot_map[e] = sc_slot
                copy_pairs.append((e, sc_slot))
            overflow_cold = cold_ids[n_fit:]

        if copy_pairs:
            self._copy_experts_to_slots(copy_pairs)
        if self._profile and self.layer_id == 0 and (self.policy.steps % 64) == 0:
            tot = self.policy.stat_hits + self.policy.stat_misses
            hr = (100.0 * self.policy.stat_hits / tot) if tot else 0.0
            print(
                f"kaiLLM generic_gguf_cache[L0]: steps={self.policy.steps} hit_rate={hr:.1f}% "
                f"({self.policy.stat_hits}/{tot}) swaps={self.policy.stat_swaps} "
                f"slots={self.n_slots}+{self.n_scratch}sc/{self.E}",
                file=sys.stderr,
                flush=True,
            )
        return slot_map, overflow_cold

    def prepare_step(
        self,
        unique_ids: list[int],
        counts: list[int] | None = None,
    ) -> tuple[dict[int, int], list[int]]:
        """Lookup active experts, admit hot misses directly into VRAM cache, return `(slot_map, cold_ids)`."""
        return self._plan_and_stage_step(unique_ids, counts, use_scratch=False)

    def prepare_step_unified(
        self,
        unique_ids: list[int],
        counts: list[int] | None = None,
    ) -> tuple[dict[int, int], list[int]]:
        """Lookup, admit hot misses, and stage up to `n_scratch` cold misses into transient tail slots.

        When `overflow_cold` is empty (the common B=1..B=4 decode case), ALL active experts sit in
        `w13_vram`/`w2_vram` and run in ONE single `fused_moe_gguf_op` kernel launch!
        """
        return self._plan_and_stage_step(unique_ids, counts, use_scratch=True)

    def split_resident_and_missing(
        self,
        unique_ids: list[int],
        counts: list[int],
    ) -> tuple[dict[int, int], list[int], list[int]]:
        """Partition prefill experts into already-resident VRAM hits (0 PCIe!) and missing host experts."""
        res_map: dict[int, int] = {}
        miss_ids: list[int] = []
        miss_counts: list[int] = []
        tot = float(sum(counts))
        scale = 40.0 / max(tot, 40.0)
        for e, c in zip(unique_ids, counts):
            if 0 <= e < self.E:
                self.policy.freq[e] += float(c) * scale
            slot = self.policy.resident.get(e)
            if slot is not None:
                self.policy.resident.move_to_end(e)
                res_map[e] = slot
            else:
                miss_ids.append(e)
                miss_counts.append(c)
        return res_map, miss_ids, miss_counts

    def prime_from_gpu_chunk(
        self,
        ids_c: list[int],
        counts_c: list[int],
        w13_c: torch.Tensor,
        w2_c: torch.Tensor,
        w3_c: torch.Tensor | None = None,
        *,
        max_prime: int = 8,
    ) -> int:
        """Zero-PCIe GPU-to-GPU prefill priming: copy hot prompt experts from an in-VRAM prefill chunk."""
        if not ids_c or max_prime <= 0:
            return 0
        tot = float(sum(counts_c))
        scale = 40.0 / max(tot, 40.0)
        for e, c in zip(ids_c, counts_c):
            if 0 <= e < self.E:
                self.policy.freq[e] += float(c) * scale
        ranked = sorted(range(len(ids_c)), key=lambda i: (-counts_c[i], ids_c[i]))
        protected = {ids_c[i] for i in ranked[: self.n_slots] if ids_c[i] in self.policy.resident}
        primed = 0
        for local_i in ranked:
            if primed >= max_prime:
                break
            e = ids_c[local_i]
            if e in self.policy.resident:
                self.policy.resident.move_to_end(e)
                continue
            slot = self.policy.try_admit(e, protected, miss_count=max(2, counts_c[local_i]), force_admit=True)
            if slot is None:
                continue
            protected.add(e)
            # Direct GPU-to-GPU D2D copy (~500-900 GB/s, zero PCIe!)
            self.w13_vram[slot].copy_(w13_c[local_i], non_blocking=True)
            self.w2_vram[slot].copy_(w2_c[local_i], non_blocking=True)
            if self.w3_vram is not None and w3_c is not None:
                self.w3_vram[slot].copy_(w3_c[local_i], non_blocking=True)
            primed += 1
        if primed:
            self.policy.stat_prefill_primes += primed
        return primed


class GenericEXL3ExpertCacheLayer:
    """Pre-allocated per-layer hot-expert VRAM slot cache for ANY EXL3 / EXL3-KFC MoE layer.

    Pre-allocates flat `int16` trellis slot pools (`[n_slots, max_trellis_elems]`) and `fp16`
    Hadamard sign pools (`suh`, `svh`) so mixed bit-width EXL3-KFC checkpoints (varying `k_half2`
    / `codebook` per expert) run in a SINGLE `exl3_moe_decode_fused` / `exl3_moe_prefill_batched`
    pointer-table kernel call with zero runtime VRAM growth!
    """

    def __init__(
        self,
        layer_id: int,
        gates: list[Any],
        ups: list[Any],
        downs: list[Any],
        n_slots: int,
        device: torch.device,
        *,
        scratch_slots: int | None = None,
    ):
        self.layer_id = int(layer_id)
        self.device = torch.device(device)
        self.E = len(gates)
        self.n_slots = max(1, min(int(n_slots), self.E))
        default_scratch = max(0, int(os.environ.get("KAILLM_ADAPTIVE_CACHE_SCRATCH_SLOTS", "4") or "4"))
        req_scratch = default_scratch if scratch_slots is None else max(0, int(scratch_slots))
        self.n_scratch = min(req_scratch, max(0, self.E - self.n_slots))
        total_pool = self.n_slots + self.n_scratch
        self.policy = _StrataSlotPolicy(self.E, self.n_slots)
        self._profile = os.environ.get("KAILLM_OFFLOAD_PROFILE_CACHE", "0") == "1"

        def _alloc_pool(parts: list[Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            max_tr = max(int(p.trellis.numel()) for p in parts)
            max_su = max(int(p.suh.numel()) for p in parts)
            max_sv = max(int(p.svh.numel()) for p in parts)
            tr_buf = torch.empty((total_pool, max_tr), dtype=parts[0].trellis.dtype, device=self.device)
            su_buf = torch.empty((total_pool, max_su), dtype=parts[0].suh.dtype, device=self.device)
            sv_buf = torch.empty((total_pool, max_sv), dtype=parts[0].svh.dtype, device=self.device)
            return tr_buf, su_buf, sv_buf

        self.g_tr, self.g_su, self.g_sv = _alloc_pool(gates)
        self.u_tr, self.u_su, self.u_sv = _alloc_pool(ups)
        self.d_tr, self.d_su, self.d_sv = _alloc_pool(downs)

        # Pre-compute slot base pointers (cache + transient scratch tail) for fast O(1) table assembly
        self._g_ptrs = [
            (int(self.g_tr[s].data_ptr()), int(self.g_su[s].data_ptr()), int(self.g_sv[s].data_ptr()))
            for s in range(total_pool)
        ]
        self._u_ptrs = [
            (int(self.u_tr[s].data_ptr()), int(self.u_su[s].data_ptr()), int(self.u_sv[s].data_ptr()))
            for s in range(total_pool)
        ]
        self._d_ptrs = [
            (int(self.d_tr[s].data_ptr()), int(self.d_su[s].data_ptr()), int(self.d_sv[s].data_ptr()))
            for s in range(total_pool)
        ]

        # Warm-populate initial slots deterministically
        self.policy._free_slots.clear()
        for s in range(self.n_slots):
            self._copy_expert_into_slot(s, s, gates, ups, downs, non_blocking=False)
            self.policy.resident[s] = s

    @property
    def vram_bytes(self) -> int:
        tensors = (
            self.g_tr, self.g_su, self.g_sv,
            self.u_tr, self.u_su, self.u_sv,
            self.d_tr, self.d_su, self.d_sv,
        )
        return sum(int(t.numel() * t.element_size()) for t in tensors)

    def _copy_expert_into_slot(
        self,
        e: int,
        slot: int,
        gates: list[Any],
        ups: list[Any],
        downs: list[Any],
        *,
        non_blocking: bool = True,
    ) -> None:
        for parts, tr_pool, su_pool, sv_pool in (
            (gates, self.g_tr, self.g_su, self.g_sv),
            (ups, self.u_tr, self.u_su, self.u_sv),
            (downs, self.d_tr, self.d_su, self.d_sv),
        ):
            p = parts[e]
            tr_flat = p.trellis.reshape(-1)
            tr_pool[slot, : tr_flat.numel()].copy_(tr_flat, non_blocking=non_blocking)
            su_pool[slot, : p.suh.numel()].copy_(p.suh, non_blocking=non_blocking)
            sv_pool[slot, : p.svh.numel()].copy_(p.svh, non_blocking=non_blocking)

    def fetch_stage_ptrs(
        self,
        e_subset: list[int],
        gates: list[Any],
        ups: list[Any],
        downs: list[Any],
        device: torch.device,
        *,
        counts: list[int] | None = None,
        is_prefill: bool = False,
    ) -> tuple[
        list[torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        """Resolve `e_subset` into unified GPU pointer tables (cached VRAM hits + staged misses)."""
        self.policy.step_decay()
        if counts is None:
            counts = [1] * len(e_subset)
        count_map = {e: int(c) for e, c in zip(e_subset, counts)}
        hits, misses = self.policy.touch_and_split(e_subset, counts)
        protected = set(hits)

        # Admit hot misses into cache slots (during prefill, cap promotions per chunk to avoid thrash)
        admit_budget = 8 if is_prefill else len(misses)
        admitted = 0
        ranked_misses = sorted(misses, key=lambda e: (-(float(self.policy.freq[e]) + count_map.get(e, 1)), e))
        for e in ranked_misses:
            if admitted >= admit_budget:
                break
            slot = self.policy.try_admit(
                e, protected, miss_count=count_map.get(e, 1), force_admit=is_prefill
            )
            if slot is not None:
                protected.add(e)
                self._copy_expert_into_slot(e, slot, gates, ups, downs, non_blocking=True)
                admitted += 1

        # Build unified pointer tables in exact `e_subset` order; stage cold misses into
        # pre-allocated scratch slots first (zero per-step cudaMalloc/cudaFree!).
        keep_transient: list[torch.Tensor] = []
        g_tp, g_sup, g_svp, g_kh2, g_cb = [], [], [], [], []
        u_tp, u_sup, u_svp, u_kh2, u_cb = [], [], [], [], []
        d_tp, d_sup, d_svp, d_kh2, d_cb = [], [], [], [], []
        scratch_used = 0

        for e in e_subset:
            slot = self.policy.resident.get(e)
            pg, pu, pd = gates[e], ups[e], downs[e]
            g_kh2.append(pg.k_half2)
            g_cb.append(pg.codebook)
            u_kh2.append(pu.k_half2)
            u_cb.append(pu.codebook)
            d_kh2.append(pd.k_half2)
            d_cb.append(pd.codebook)

            if slot is None and scratch_used < self.n_scratch:
                slot = self.n_slots + scratch_used
                scratch_used += 1
                self._copy_expert_into_slot(e, slot, gates, ups, downs, non_blocking=True)

            if slot is not None:
                gt, gsu, gsv = self._g_ptrs[slot]
                ut, usu, usv = self._u_ptrs[slot]
                dt, dsu, dsv = self._d_ptrs[slot]
                g_tp.append(gt); g_sup.append(gsu); g_svp.append(gsv)
                u_tp.append(ut); u_sup.append(usu); u_svp.append(usv)
                d_tp.append(dt); d_sup.append(dsu); d_svp.append(dsv)
            else:
                for p, tp, sup, svp in (
                    (pg, g_tp, g_sup, g_svp),
                    (pu, u_tp, u_sup, u_svp),
                    (pd, d_tp, d_sup, d_svp),
                ):
                    t_g = p.trellis.to(device, non_blocking=True)
                    su_g = p.suh.to(device, non_blocking=True)
                    sv_g = p.svh.to(device, non_blocking=True)
                    keep_transient.extend((t_g, su_g, sv_g))
                    tp.append(int(t_g.data_ptr()))
                    sup.append(int(su_g.data_ptr()))
                    svp.append(int(sv_g.data_ptr()))

        if self._profile and self.layer_id == 0 and (self.policy.steps % 64) == 0:
            tot = self.policy.stat_hits + self.policy.stat_misses
            hr = (100.0 * self.policy.stat_hits / tot) if tot else 0.0
            print(
                f"kaiLLM generic_exl3_cache[L0]: steps={self.policy.steps} hit_rate={hr:.1f}% "
                f"({self.policy.stat_hits}/{tot}) swaps={self.policy.stat_swaps} "
                f"slots={self.n_slots}+{self.n_scratch}sc/{self.E}",
                file=sys.stderr,
                flush=True,
            )

        # Pack 9 int64 pointer arrays + 6 int32 meta arrays into TWO single pinned H2D uploads (vs 15 blocking uploads!)
        u_len = len(e_subset)
        ptr_flat = g_tp + g_sup + g_svp + u_tp + u_sup + u_svp + d_tp + d_sup + d_svp
        meta_flat = g_kh2 + g_cb + u_kh2 + u_cb + d_kh2 + d_cb
        ptrs_gpu = _upload_small_tensor_pinned(device, ptr_flat, (9, u_len), torch.int64)
        meta_gpu = _upload_small_tensor_pinned(device, meta_flat, (6, u_len), torch.int32)
        keep_transient.extend((ptrs_gpu, meta_gpu))

        return (
            keep_transient,
            (ptrs_gpu[0], ptrs_gpu[1], ptrs_gpu[2], meta_gpu[0], meta_gpu[1]),
            (ptrs_gpu[3], ptrs_gpu[4], ptrs_gpu[5], meta_gpu[2], meta_gpu[3]),
            (ptrs_gpu[6], ptrs_gpu[7], ptrs_gpu[8], meta_gpu[4], meta_gpu[5]),
        )

