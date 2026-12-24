# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 routed experts over kaiLLM expert stages: non-gated, tanh-clamped squared ReLU.

The latent MoE's routed experts (Nano: 512 experts, top-10, latent L = 768, expert width F = 4096) are

    y_e(z) = w2_e  relu(c tanh((w1_e z) / c))^2          z: the routed latent [T, L], c = 16

with no gate projection, so a Mistral 5 MoE layer is two kaiLLM expert stages: ``ffn_up_exps`` (w1, [E, F, L],
every slot of a token reads the token's latent: ``shared=True``) and ``ffn_down_exps`` (w2, [E, L, F], one row per
slot).  A stage is either a stock GGML stack (``inkling.moe.ExpertStage``; Dondon GGUFs) or an ``itq-moe`` tensor of
the ``yaqa.manifest`` (``inkling.itq_moe.ITQExpertStage``; Chimachima GGUFs); both keep the contract
``run(x, ids, shared, pass_index) -> float32 [T * k, rows]`` and have a CPU oracle path.

Routing is the release's (``sigmoid_bias_routing`` of the Mistral fork, ``router_bias_space: score`` for Nano):
scores = sigmoid(logits), top-k of scores + bias, weights = scores[ids] / sum * routed_scale.

GPU serving (later phase): ``Relu2Experts`` replaces the fork's ``MistralLatentMoE.experts`` (a FusedMoE with
``CLAMPED_RELU2_NO_MUL``); the latent down/up projections, latent norm, router and shared expert stay the fork's.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

CLAMP = 16.0
UP = "ffn_up_exps.weight"
DOWN = "ffn_down_exps.weight"


def expert_shard_range(total_experts: int, rank: int, world_size: int) -> tuple[int, int]:
    """Contiguous expert slice ``[start, end)`` partitioning ``total_experts`` across ``world_size`` ranks."""
    total_experts, rank, world_size = int(total_experts), int(rank), int(world_size)
    if total_experts < 0 or world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"invalid expert shard: total={total_experts}, rank={rank}, world_size={world_size}")
    base, rem = divmod(total_experts, world_size)
    start = rank * base + min(rank, rem)
    end = start + base + (1 if rank < rem else 0)
    return start, end


def _normalize_expert_indices(expert_indices, total_experts: int) -> list[int]:
    if isinstance(expert_indices, slice):
        indices = list(range(*expert_indices.indices(total_experts)))
    elif isinstance(expert_indices, torch.Tensor):
        indices = [int(e) for e in expert_indices.reshape(-1).tolist()]
    else:
        indices = [int(e) for e in expert_indices]
    for e in indices:
        if not (0 <= e < total_experts):
            raise ValueError(f"expert index {e} out of bounds for E={total_experts}")
    return indices


def clamped_relu2(h: torch.Tensor, clamp: float = CLAMP, round_dtype: torch.dtype | None = None) -> torch.Tensor:
    """relu(c tanh(h / c))^2 in float32; ``round_dtype`` rounds the clamped value as the fork does (its BF16
    activations: ``clamped.to(input.dtype)`` before the ReLU)."""
    t = clamp * torch.tanh(h.float() / clamp)
    if round_dtype is not None:
        t = t.to(round_dtype).float()
    return torch.relu(t).square()


def route(logits: torch.Tensor, bias: torch.Tensor | None, top_k: int, routed_scale: float,
          bias_space: str = "score") -> tuple[torch.Tensor, torch.Tensor]:
    """(weights float32 [T, k], ids int32 [T, k]) of the release router (the fork's CPU formula)."""
    if bias_space not in ("score", "logit"):
        raise ValueError(f"router bias space {bias_space!r}")
    logits = logits.float()
    scores = torch.sigmoid(logits)
    if bias is None:
        keys = scores
    else:
        keys = logits + bias.float() if bias_space == "logit" else scores + bias.float()
    ids = torch.topk(keys, k=top_k, dim=-1).indices
    w = scores.gather(1, ids)
    return w / w.sum(dim=-1, keepdim=True) * routed_scale, ids.to(torch.int32)


@dataclass
class Relu2Experts:
    """One MoE layer's routed experts: up (w1) and down (w2) stages + the clamped squared ReLU.

    Under TP > 1 or EP > 1, each rank holds a disjoint subset of intact experts (no splitting of
    block256 ITQ rotations or GGML quantization blocks):
      * contiguous shard ``[expert_offset, expert_offset + E)`` of ``global_num_experts``; or
      * arbitrary placement via ``expert_map`` (int32 ``[global_num_experts]``, local id or ``-1``).
    Non-local routed slots are masked to weight 0 and zeroed before summing, so vLLM's existing
    single ``tensor_model_parallel_all_reduce`` produces the exact global MoE sum.
    """

    up: object
    down: object
    clamp: float = CLAMP
    round_dtype: torch.dtype | None = None       # the fork's activation rounding (bf16 on GPU), None on the oracle
    expert_offset: int = 0
    global_num_experts: int | None = None
    expert_map: torch.Tensor | None = None

    def __post_init__(self):
        E_up, E_down = _n_experts(self.up), _n_experts(self.down)
        if E_up != E_down:
            raise ValueError(f"up stage has {E_up} experts, down stage {E_down}")
        F_up, L_up = _rows_cols(self.up)
        L_down, F_down = _rows_cols(self.down)
        if (F_up, L_up) != (F_down, L_down):
            raise ValueError(f"up [{F_up}, {L_up}] and down [{L_down}, {F_down}] do not chain")
        self.E, self.F, self.L = E_up, F_up, L_up
        self.expert_offset = int(self.expert_offset)
        if self.global_num_experts is not None:
            self.global_num_experts = int(self.global_num_experts)

    @property
    def is_sharded(self) -> bool:
        return (self.expert_map is not None or self.expert_offset != 0
                or (self.global_num_experts is not None and self.global_num_experts != self.E))

    def run(self, z: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, pass_index=None) -> torch.Tensor:
        """z [T, L], ids [T, k] (-1: padding slot), weights [T, k] -> float32 [T, L] = sum_k w_k y_{ids_k}(z)."""
        T, k = ids.shape
        if not self.is_sharded:
            pad = ids < 0
            safe = ids.clamp_min(0)
            weights = weights.float().masked_fill(pad, 0.0)
            h = _run(self.up, z, safe, True, pass_index)                      # [T k, F]
            a = clamped_relu2(h, self.clamp, self.round_dtype)
            if z.dtype in (torch.bfloat16, torch.float16):
                a = a.to(z.dtype)
            y = _run(self.down, a, safe, False, pass_index)                   # [T k, L]
            return (y.float().view(T, k, self.L) * weights[..., None]).sum(dim=1)

        if self.E == 0 or T == 0:
            return torch.zeros((T, self.L), dtype=torch.float32, device=z.device)
        if self.expert_map is not None:
            emap = self.expert_map
            if emap.device != ids.device or emap.dtype != torch.int32:
                emap = emap.to(device=ids.device, dtype=torch.int32)
                self.expert_map = emap
            e_glob = emap.shape[0]
            in_range = (ids >= 0) & (ids < e_glob)
            mapped = emap[ids.clamp(0, e_glob - 1).long()]
            valid = in_range & (mapped >= 0)
            local_ids = torch.where(valid, mapped, torch.zeros_like(mapped)).to(ids.dtype)
        else:
            e0 = self.expert_offset
            e1 = e0 + self.E
            valid = (ids >= e0) & (ids < e1)
            local_ids = torch.where(valid, ids - e0, torch.zeros_like(ids))
        masked_weights = weights.float().masked_fill(~valid, 0.0)
        h = _run(self.up, z, local_ids, True, pass_index)                     # [T k, F]
        a = clamped_relu2(h, self.clamp, self.round_dtype)
        if z.dtype in (torch.bfloat16, torch.float16):
            a = a.to(z.dtype)
        y = _run(self.down, a, local_ids, False, pass_index)                  # [T k, L]
        contrib = torch.where(valid[..., None], y.float().view(T, k, self.L) * masked_weights[..., None], 0.0)
        return contrib.sum(dim=1)

    def forward_routed(self, z: torch.Tensor, logits: torch.Tensor, bias: torch.Tensor | None, top_k: int,
                       routed_scale: float, bias_space: str = "score") -> torch.Tensor:
        weights, ids = route(logits, bias, top_k, routed_scale, bias_space)
        return self.run(z, ids, weights)

    def dense(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Expert e's (w1 [F, L], w2 [L, F]) as float32 matrices (the stages' own decoding)."""
        return decode_expert(self.up, e), decode_expert(self.down, e)


def _run(stage, x, ids, shared, pass_index):
    """stage.run, except a host-resident GGML stack: its dequantizing CPU loop (the same products as
    ``ExpertStage.run``'s fallback, which first imports the vLLM kernel tables)."""
    data = getattr(stage, "data", None)
    if hasattr(stage, "dense") and isinstance(data, torch.Tensor) and not data.is_cuda \
            and getattr(stage, "iq_packed", None) is None:
        k = ids.shape[1]
        flat = ids.reshape(-1)
        out = torch.zeros(flat.numel(), _rows_cols(stage)[0], dtype=torch.float32)
        xin = x.float()
        for e in flat.unique().tolist():
            sel = (flat == e).nonzero(as_tuple=True)[0]
            rows_in = xin[sel // k] if shared else xin[sel]
            out[sel] = rows_in @ stage.dense(e, torch.float32).t()
        return out
    return stage.run(x, ids, shared, pass_index)


def _n_experts(stage) -> int:
    return int(stage.E)


def _rows_cols(stage) -> tuple[int, int]:
    if hasattr(stage, "rows") and hasattr(stage, "cols"):
        return int(stage.rows), int(stage.cols)                         # ExpertStage
    return int(stage.m), int(stage.n)                                    # ITQExpertStage


def decode_expert(stage, e: int) -> torch.Tensor:
    """Expert e of a stage as the float32 matrix [rows, cols] its CPU oracle multiplies by (every scale folded:
    ITQ ``post_input_scale`` per expert and ``post_output_scale``; ``pass_output_scale`` is per pass, not folded)."""
    if hasattr(stage, "dense"):
        return stage.dense(e, torch.float32)
    w = stage._expert(e).float()                                         # ITQExpertStage (CPU components)
    if stage.pis is not None and stage.pis.dim() == 2 and e not in stage.nv_experts:
        w = w * stage.pis[e].cpu()[None, :]
    if stage.pos is not None:
        w = w * stage.pos[e].cpu()[:, None]
    return w


class _NVFP4OnlyStage:
    """Pure-NVFP4 shard of a version-2 itq-moe tensor (when a TP/EP rank owns only NVFP4 experts)."""

    def __init__(self, descriptor: dict, components: dict, device="cpu"):
        from .. import yaqa_gguf as yg
        from ..inkling.ggml_types import NVFP4
        from ..inkling.moe import ExpertStage

        E, m, n = descriptor["shape"]
        self.descriptor = descriptor
        self.E, self.m, self.n = int(E), int(m), int(n)
        self.rows, self.cols = self.m, self.n
        self.nv_experts = list(range(self.E))
        self.pis = None
        dev = torch.device(device)
        self.device = dev
        rb = yg.itq_moe_nvfp4_row_bytes(self.n)
        data = components["nvfp4"].reshape(-1).view(torch.uint8).reshape(self.E, self.m, rb).contiguous()
        stage = ExpertStage(NVFP4, data, self.m, self.n, None)
        self.nv_stage = stage.to(dev) if dev.type != "cpu" else stage
        self.wscale = components["wscale"].reshape(-1).float().to(dev)
        pos = components.get("post_output_scale")
        self.pos = None if pos is None else pos.float().to(dev)
        ps = components.get("pass_output_scale")
        self.pass_scale = None if ps is None else ps.float().to(dev)

    def dense(self, e: int, dtype=torch.float32) -> torch.Tensor:
        w = self.nv_stage.dense(e, torch.float64) * self.wscale[e].cpu().double()
        if self.pos is not None:
            w = w * self.pos[e].cpu().double()[:, None]
        return w.to(dtype)

    def run(self, x: torch.Tensor, ids: torch.Tensor, shared: bool, pass_index=None) -> torch.Tensor:
        y = _run(self.nv_stage, x, ids, shared, pass_index).float()
        flat = ids.reshape(-1).clamp_min(0).long()
        y = y * self.wscale[flat][:, None]
        if self.pos is not None:
            y = y * self.pos[flat]
        if self.pass_scale is not None and pass_index is not None:
            y = y * self.pass_scale[pass_index][flat]
        return y


def slice_itq_moe(descriptor: dict, components: dict, expert_indices: Sequence[int] | slice) -> tuple[dict, dict]:
    """Slice an ``itq-moe`` descriptor and its CPU components to a subset of experts (exact, zero re-quantization)."""
    from .. import yaqa_gguf as yg

    E, m, n = descriptor["shape"]
    indices = _normalize_expert_indices(expert_indices, E)
    if not indices:
        raise ValueError("itq-moe expert slice cannot be empty")
    if len(indices) == E and indices == list(range(E)):
        return descriptor, components

    formats = yg.itq_moe_formats(descriptor)
    offsets = yg.itq_moe_offsets(descriptor)
    nv_global = yg.itq_moe_nvfp4_experts(descriptor)
    nv_slot_map = {e: slot for slot, e in enumerate(nv_global)}

    new_V = [formats[e][0] for e in indices]
    new_bps = [formats[e][1] for e in indices]
    new_nv = [local_i for local_i, e in enumerate(indices) if e in nv_slot_map]

    stream_flat = components["stream"].reshape(-1)
    is_contiguous = indices == list(range(indices[0], indices[0] + len(indices)))
    if is_contiguous:
        new_stream = stream_flat[offsets[indices[0]]:offsets[indices[-1] + 1]].contiguous()
    else:
        parts = [stream_flat[offsets[e]:offsets[e + 1]] for e in indices if offsets[e + 1] > offsets[e]]
        new_stream = torch.cat(parts).contiguous() if parts else stream_flat.new_empty(0)

    idx_t = torch.tensor(indices, dtype=torch.long)
    new_comps: dict[str, torch.Tensor] = {
        "stream": new_stream,
        "su": components["su"],
        "sv": components["sv"],
        "wscale": components["wscale"].reshape(-1)[idx_t].contiguous(),
    }
    for V in sorted({v for v in new_V if v}):
        new_comps[f"table_v{V}"] = components[f"table_v{V}"]
    if new_nv:
        rb = yg.itq_moe_nvfp4_row_bytes(n)
        eb = m * rb
        nv_flat = components["nvfp4"].reshape(-1)
        nv_parts = [nv_flat[nv_slot_map[e] * eb:(nv_slot_map[e] + 1) * eb] for e in indices if e in nv_slot_map]
        new_comps["nvfp4"] = torch.cat(nv_parts).contiguous()
    if "post_output_scale" in components:
        new_comps["post_output_scale"] = components["post_output_scale"][idx_t].contiguous()
    if "post_input_scale" in components:
        pis = components["post_input_scale"]
        new_comps["post_input_scale"] = pis[idx_t].contiguous() if pis.dim() == 2 else pis
    if "pass_output_scale" in components:
        new_comps["pass_output_scale"] = components["pass_output_scale"][:, idx_t, :].contiguous()

    new_desc = dict(descriptor)
    new_desc["shape"] = [len(indices), m, n]
    new_desc["V"] = new_V
    new_desc["bps"] = new_bps
    new_desc["components"] = {k: v for k, v in descriptor["components"].items() if k in new_comps}
    if new_desc.get("version") == 2:
        new_desc["nvfp4_experts"] = new_nv
    return new_desc, new_comps


# ---- stages from a GGUF ----------------------------------------------------------------------------------------
_FLOAT_DTYPES = {0: np.float32, 1: np.float16, 30: None}                 # F32, F16, BF16 (raw words)


def ggml_stage(tensor, device="cpu", expert_indices: Sequence[int] | slice | None = None):
    """A stock GGML expert stack of a GGUFReader tensor -> ``ExpertStage`` (CPU: the dequantizing oracle)."""
    from ..inkling.moe import ExpertStage

    ne = [int(x) for x in tensor.shape]
    while len(ne) > 3 and ne[-1] == 1:                                    # llama.cpp's writer stores 4 dims
        ne.pop()
    E, rows, cols = reversed(ne)
    typ = int(tensor.tensor_type)
    arr = np.asarray(tensor.data)
    sel = None if expert_indices is None else (
        expert_indices if isinstance(expert_indices, slice) else _normalize_expert_indices(expert_indices, E)
    )
    if typ in _FLOAT_DTYPES:
        np_dtype = _FLOAT_DTYPES[typ]
        if np_dtype is None:                                              # BF16: raw 2-byte words
            view = arr.view(np.uint8).reshape(E, rows, cols * 2)
            part = view if sel is None else view[sel]
            data = torch.from_numpy(np.ascontiguousarray(part).copy()).view(torch.bfloat16)
        else:
            view = arr.reshape(E, rows, cols)
            part = view if sel is None else view[sel]
            data = torch.from_numpy(np.ascontiguousarray(part, dtype=np_dtype))
    else:
        view = arr.view(np.uint8).reshape(E, rows, -1)
        part = view if sel is None else view[sel]
        data = torch.from_numpy(np.ascontiguousarray(part).copy())
    stage = ExpertStage(typ, data, rows, cols, None)
    if torch.device(device).type != "cpu":
        stage = stage.to(device)
    return stage


def itq_stage(reader, descriptor: dict, device="cpu", expert_indices: Sequence[int] | slice | None = None):
    """An ``itq-moe`` tensor of the ``yaqa.manifest`` -> ``ITQExpertStage`` (or pure-NVFP4 shard stage)."""
    from .. import yaqa_gguf as yg
    from ..inkling.itq_moe import ITQExpertStage

    if descriptor.get("codec") != "itq-moe":
        raise ValueError(f"not an itq-moe descriptor: {descriptor.get('codec')}")
    comps = yg.load_yaqa_components(reader, descriptor)
    if expert_indices is not None:
        descriptor, comps = slice_itq_moe(descriptor, comps, expert_indices)
    formats = yg.itq_moe_formats(descriptor)
    if formats and all(V == 0 for V, _ in formats):
        return _NVFP4OnlyStage(descriptor, comps, device)
    return ITQExpertStage(descriptor, comps, device)


def _cached_prism_hadamard(reader):
    cached = getattr(reader, "_kaillm_prism_hadamard", _UNSET_HADAMARD)
    if cached is not _UNSET_HADAMARD:
        return cached
    from ..inkling.tq_gyro import parse_prism_hadamard_from_reader

    had = parse_prism_hadamard_from_reader(reader)
    try:
        setattr(reader, "_kaillm_prism_hadamard", had)
    except Exception:
        pass
    return had


_UNSET_HADAMARD = object()


def expert_stage(reader, name: str, manifest: dict | None = None, device="cpu",
                 expert_indices: Sequence[int] | slice | None = None, hadamard=None):
    """The kaiLLM stage of GGUF expert tensor ``name`` (ITQ when the manifest lists it, Gyro TQ for
    types 144..146 with ``prism.hadamard.*``, else stock GGML stack)."""
    from .. import yaqa_gguf as yg
    from ..inkling.tq_gyro import TQ_TYPES, gyro_expert_stage

    manifest = yg.read_yaqa_manifest(reader) if manifest is None else manifest
    if name in manifest:
        return itq_stage(reader, manifest[name], device, expert_indices=expert_indices)
    for t in reader.tensors:
        if t.name == name:
            if int(t.tensor_type) in TQ_TYPES:
                had = _cached_prism_hadamard(reader) if hadamard is None else hadamard
                return gyro_expert_stage(t, had, device=device, expert_indices=expert_indices)
            return ggml_stage(t, device, expert_indices=expert_indices)
    raise KeyError(f"{name} is neither a GGUF tensor nor in the yaqa manifest")


def layer_experts(reader, block: int, clamp: float = CLAMP, device="cpu", manifest: dict | None = None,
                  round_dtype: torch.dtype | None = None, expert_indices: Sequence[int] | slice | None = None,
                  expert_offset: int = 0, global_num_experts: int | None = None,
                  expert_map: torch.Tensor | None = None,
                  up_name: str | None = None, down_name: str | None = None,
                  view=None) -> Relu2Experts:
    """Block ``block``'s routed experts of a mistral5 / nemochonk / Maya / Gyro GGUF."""
    from .. import yaqa_gguf as yg

    manifest = yg.read_yaqa_manifest(reader) if manifest is None else manifest
    if up_name is None or down_name is None:
        if view is not None and hasattr(view, "expert_tensor_names"):
            u_def, d_def = view.expert_tensor_names(block)
        else:
            u_def, d_def = f"blk.{block}.{UP}", f"blk.{block}.{DOWN}"
        up_name = u_def if up_name is None else up_name
        down_name = d_def if down_name is None else down_name
    had = _cached_prism_hadamard(reader)
    up = expert_stage(reader, up_name, manifest, device, expert_indices=expert_indices, hadamard=had)
    down = expert_stage(reader, down_name, manifest, device, expert_indices=expert_indices, hadamard=had)
    return Relu2Experts(up, down, clamp, round_dtype, expert_offset=expert_offset,
                        global_num_experts=global_num_experts, expert_map=expert_map)


def moe_blocks(reader) -> list[int]:
    """Blocks (or Maya sublayers) of a mistral5 / nemochonk / Maya GGUF with routed experts."""
    from . import maya_view as mv

    if mv.is_maya_gguf(reader):
        return mv.moe_blocks_of(reader)
    names = {t.name for t in reader.tensors}
    from .. import yaqa_gguf as yg

    names |= set(yg.read_yaqa_manifest(reader))
    out = []
    for n in names:
        if n.endswith("." + UP) and n.startswith("blk."):
            out.append(int(n.split(".")[1]))
    return sorted(out)
