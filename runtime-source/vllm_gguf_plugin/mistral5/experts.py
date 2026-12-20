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

from dataclasses import dataclass

import numpy as np
import torch

CLAMP = 16.0
UP = "ffn_up_exps.weight"
DOWN = "ffn_down_exps.weight"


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
    """One MoE layer's routed experts: up (w1) and down (w2) stages + the clamped squared ReLU."""

    up: object
    down: object
    clamp: float = CLAMP
    round_dtype: torch.dtype | None = None       # the fork's activation rounding (bf16 on GPU), None on the oracle

    def __post_init__(self):
        E_up, E_down = _n_experts(self.up), _n_experts(self.down)
        if E_up != E_down:
            raise ValueError(f"up stage has {E_up} experts, down stage {E_down}")
        F_up, L_up = _rows_cols(self.up)
        L_down, F_down = _rows_cols(self.down)
        if (F_up, L_up) != (F_down, L_down):
            raise ValueError(f"up [{F_up}, {L_up}] and down [{L_down}, {F_down}] do not chain")
        self.E, self.F, self.L = E_up, F_up, L_up

    def run(self, z: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, pass_index=None) -> torch.Tensor:
        """z [T, L], ids [T, k] (-1: padding slot), weights [T, k] -> float32 [T, L] = sum_k w_k y_{ids_k}(z)."""
        T, k = ids.shape
        pad = ids < 0
        safe = ids.clamp_min(0)
        weights = weights.float().masked_fill(pad, 0.0)
        h = _run(self.up, z, safe, True, pass_index)                      # [T k, F]
        a = clamped_relu2(h, self.clamp, self.round_dtype)
        if z.dtype in (torch.bfloat16, torch.float16):
            a = a.to(z.dtype)
        y = _run(self.down, a, safe, False, pass_index)                   # [T k, L]
        return (y.float().view(T, k, self.L) * weights[..., None]).sum(dim=1)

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


# ---- stages from a GGUF ----------------------------------------------------------------------------------------
_FLOAT_DTYPES = {0: np.float32, 1: np.float16, 30: None}                 # F32, F16, BF16 (raw words)


def ggml_stage(tensor, device="cpu"):
    """A stock GGML expert stack of a GGUFReader tensor -> ``ExpertStage`` (CPU: the dequantizing oracle)."""
    from ..inkling.moe import ExpertStage

    ne = [int(x) for x in tensor.shape]
    while len(ne) > 3 and ne[-1] == 1:                                    # llama.cpp's writer stores 4 dims
        ne.pop()
    E, rows, cols = reversed(ne)
    typ = int(tensor.tensor_type)
    arr = np.ascontiguousarray(np.asarray(tensor.data))
    if typ in _FLOAT_DTYPES:
        np_dtype = _FLOAT_DTYPES[typ]
        if np_dtype is None:                                              # BF16: raw 2-byte words
            data = torch.from_numpy(arr.view(np.uint8).reshape(E, rows, cols * 2).copy()).view(torch.bfloat16)
        else:
            data = torch.from_numpy(arr.astype(np_dtype).reshape(E, rows, cols))
    else:
        data = torch.from_numpy(arr.view(np.uint8).reshape(E, rows, -1).copy())
    stage = ExpertStage(typ, data, rows, cols, None)
    if torch.device(device).type != "cpu":
        stage = stage.to(device)
    return stage


def itq_stage(reader, descriptor: dict, device="cpu"):
    """An ``itq-moe`` tensor of the ``yaqa.manifest`` -> ``ITQExpertStage``."""
    from .. import yaqa_gguf as yg
    from ..inkling.itq_moe import ITQExpertStage

    if descriptor.get("codec") != "itq-moe":
        raise ValueError(f"not an itq-moe descriptor: {descriptor.get('codec')}")
    return ITQExpertStage(descriptor, yg.load_yaqa_components(reader, descriptor), device)


def expert_stage(reader, name: str, manifest: dict | None = None, device="cpu"):
    """The kaiLLM stage of GGUF expert tensor ``name`` (ITQ when the manifest lists it, else its GGML stack)."""
    from .. import yaqa_gguf as yg

    manifest = yg.read_yaqa_manifest(reader) if manifest is None else manifest
    if name in manifest:
        return itq_stage(reader, manifest[name], device)
    for t in reader.tensors:
        if t.name == name:
            return ggml_stage(t, device)
    raise KeyError(f"{name} is neither a GGUF tensor nor in the yaqa manifest")


def layer_experts(reader, block: int, clamp: float = CLAMP, device="cpu", manifest: dict | None = None,
                  round_dtype: torch.dtype | None = None) -> Relu2Experts:
    """Block ``block``'s routed experts of a mistral5 GGUF (Dondon or Chimachima)."""
    from .. import yaqa_gguf as yg

    manifest = yg.read_yaqa_manifest(reader) if manifest is None else manifest
    up = expert_stage(reader, f"blk.{block}.{UP}", manifest, device)
    down = expert_stage(reader, f"blk.{block}.{DOWN}", manifest, device)
    return Relu2Experts(up, down, clamp, round_dtype)


def moe_blocks(reader) -> list[int]:
    """Blocks of a mistral5 GGUF with routed experts."""
    names = {t.name for t in reader.tensors}
    from .. import yaqa_gguf as yg

    names |= set(yg.read_yaqa_manifest(reader))
    out = []
    for n in names:
        if n.endswith("." + UP) and n.startswith("blk."):
            out.append(int(n.split(".")[1]))
    return sorted(out)
