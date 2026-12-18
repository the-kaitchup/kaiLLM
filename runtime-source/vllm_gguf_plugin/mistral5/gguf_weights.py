# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 GGUF (architecture `mistral5`, written by m5-forge) -> the release checkpoint's names and values.

The GGUF keeps the fork's packed matrices and stores the wide-residual connections as precomputed factors
(m5-forge `gguf_map.py`, `convert.py`); llama.cpp reads it directly.  The Mistral vLLM fork loads the release
(consolidated) layout, so this module inverts the GGUF layout:

  blk.{b}.attn_qkv_gate      -> layers.{m}.attention.{wq, wk, wv, wo_gate}.weight              (row splits)
  blk.{b}.ssm_beta_alpha     -> layers.{m}.attention.{w_decay, w_beta}.weight
  blk.{b}.ssm_conv1d         -> layers.{m}.attention.{q, k, v}_conv1d.weight
  blk.{b}.ssm_a              -> layers.{m}.attention.decay.A_log = log(-ssm_a)
  blk.{b}.wr_attn [3, S]     -> layers.{m}.attention_connection.reader.read_logit      = logit(read)
                                ...writer.write_logit                                   = logit(write / 2)
                                ...writer.discount.retention_logit                      = -logit((1 - retain) / max_forget)
  blk.{b}.wr_moe_read [S]    -> layers.{m}.shortcut_moe_reader.read_logit
  output_wr_read [S]         -> wide_residual_readout.read_logit

where m (f) is the checkpoint sublayer of block b's mixer (FFN symbol): the GGUF has one block per mixer and its
optional FFN, the checkpoint one `layers.N` per pattern symbol.  MoE tensors live at the mixer sublayer, dense FFN
tensors at the FFN sublayer.  Matrices come back dequantized to float32 (GGML types) or as their ITQ descriptor
(yaqa.manifest), routed experts per expert.  The read factor of a release GGUF is BF16-rounded as the fork rounds
it, so logit(read) gives back exactly the factor the fork applies.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import torch

ARCH = "mistral5"
MAX_FORGET_KEY = f"{ARCH}.wide_residual.max_forget"
RELEASE_MAX_FORGET = 0.1            # params.json wide residual retention max_forget of the Nano/Flash releases
# DSA blocks that share another block's top-k (params dsa sharing 'shared') carry no indexer tensors
OPTIONAL_PREFIX = ".indexer."


@dataclass(frozen=True)
class Layout:
    """Block layout and GDP widths from the GGUF key-values."""

    recurrent: tuple[bool, ...]
    ffn: tuple[int, ...]               # dense FFN width per block (0: none)
    ffn_exp: tuple[int, ...]           # expert width per block (0: no MoE)
    n_experts: int
    gdp_heads: int
    gdp_k: int
    gdp_v: int
    gdp_hh: int
    max_forget: float
    sublayers: tuple[tuple[int, int | None], ...] = field(default=())   # (mixer, ffn) checkpoint sublayer per block

    @property
    def n_blocks(self) -> int:
        return len(self.recurrent)

    def ffn_kind(self, b: int) -> str:
        return "moe" if self.ffn_exp[b] else ("dense" if self.ffn[b] else "none")

    @property
    def gdp_rows(self) -> tuple[int, int, int, int]:
        """(q, k, v, gate) rows of attn_qkv_gate."""
        H, K, V, hh = self.gdp_heads, self.gdp_k, self.gdp_v, self.gdp_hh
        return H * K, H * hh * K, H * hh * V, H * V


def _sublayers(ffn_kinds: list[str]) -> tuple[tuple[int, int | None], ...]:
    out, s = [], 0
    for kind in ffn_kinds:
        if kind == "none":
            out.append((s, None))
            s += 1
        else:
            out.append((s, s + 1))
            s += 2
    return tuple(out)


def layout_from_kv(kv: dict) -> Layout:
    a = ARCH
    rec = tuple(bool(x) for x in kv[f"{a}.attention.recurrent_layers"])
    n = len(rec)

    def per_block(key):
        v = kv.get(key, 0)
        return tuple(int(x) for x in v) if isinstance(v, (list, tuple)) else (int(v),) * n

    ffn, ffn_exp = per_block(f"{a}.feed_forward_length"), per_block(f"{a}.expert_feed_forward_length")
    H = int(kv[f"{a}.ssm.time_step_rank"])
    V = kv.get(f"{a}.ssm.value_size")
    V = int(kv[f"{a}.ssm.inner_size"]) // H if V is None else int(V)
    lay = Layout(rec, ffn, ffn_exp, int(kv[f"{a}.expert_count"]), H, int(kv[f"{a}.ssm.state_size"]), V,
                 int(kv[f"{a}.ssm.householder_count"]), float(kv.get(MAX_FORGET_KEY, RELEASE_MAX_FORGET)))
    kinds = [lay.ffn_kind(b) for b in range(n)]
    return Layout(**{**lay.__dict__, "sublayers": _sublayers(kinds)})


# ---- names ---------------------------------------------------------------------------------------------------
def conn_names(prefix: str) -> tuple[str, str, str]:
    return (f"{prefix}.reader.read_logit", f"{prefix}.writer.write_logit",
            f"{prefix}.writer.discount.retention_logit")


def name_map(lay: Layout) -> dict[str, tuple]:
    """GGUF tensor -> ('copy', ckpt name) | ('split', [(ckpt name, rows), ...]) | ('conn', prefix) |
    ('conn_read', ckpt name) | ('neg_log', ckpt name) | ('experts', prefix, 'w1' | 'w2')."""
    out: dict[str, tuple] = {
        "token_embd.weight": ("copy", "tok_embeddings.weight"),
        "output_wr_read.weight": ("conn_read", "wide_residual_readout.read_logit"),
        "output_norm.weight": ("copy", "norm.weight"),
        "output.weight": ("copy", "output.weight"),
    }
    qd, kd, vd, od = lay.gdp_rows
    H, hh = lay.gdp_heads, lay.gdp_hh
    for b, (ms, fs) in enumerate(lay.sublayers):
        p, m = f"blk.{b}", f"layers.{ms}"
        a = f"{m}.attention"
        out[f"{p}.attn_norm.weight"] = ("copy", f"{m}.attention_norm.weight")
        out[f"{p}.wr_attn.weight"] = ("conn", f"{m}.attention_connection")
        if lay.recurrent[b]:
            out[f"{p}.attn_qkv_gate.weight"] = ("split", [(f"{a}.wq.weight", qd), (f"{a}.wk.weight", kd),
                                                         (f"{a}.wv.weight", vd), (f"{a}.wo_gate.weight", od)])
            out[f"{p}.ssm_beta_alpha.weight"] = ("split", [(f"{a}.w_decay.weight", H), (f"{a}.w_beta.weight", H * hh)])
            out[f"{p}.ssm_conv1d.weight"] = ("split", [(f"{a}.q_conv1d.weight", qd), (f"{a}.k_conv1d.weight", kd),
                                                      (f"{a}.v_conv1d.weight", vd)])
            out[f"{p}.ssm_a"] = ("neg_log", f"{a}.decay.A_log")
            out[f"{p}.ssm_dt.bias"] = ("copy", f"{a}.decay.dt_bias")
            out[f"{p}.ssm_norm.weight"] = ("copy", f"{a}.o_norm.weight")
            out[f"{p}.ssm_out.weight"] = ("copy", f"{a}.wo.weight")
        else:
            for g, c in (("attn_q", "wq"), ("attn_k", "wk"), ("attn_v", "wv"), ("attn_output", "wo")):
                out[f"{p}.{g}.weight"] = ("copy", f"{a}.{c}.weight")
            i = f"{a}.indexer"
            out[f"{p}.indexer.q_norm.weight"] = ("copy", f"{i}.q_input_norm.weight")
            out[f"{p}.indexer.q_norm.bias"] = ("copy", f"{i}.q_input_norm.bias")
            out[f"{p}.indexer.attn_q_b.weight"] = ("copy", f"{i}.wq_b.weight")
            out[f"{p}.indexer.attn_k.weight"] = ("copy", f"{i}.wk.weight")
            out[f"{p}.indexer.proj.weight"] = ("copy", f"{i}.weights_proj.weight")
            out[f"{p}.indexer.k_norm.weight"] = ("copy", f"{i}.k_norm.weight")
            out[f"{p}.indexer.k_norm.bias"] = ("copy", f"{i}.k_norm.bias")
        kind = lay.ffn_kind(b)
        if kind == "dense":
            f = f"layers.{fs}"
            out[f"{p}.ffn_norm.weight"] = ("copy", f"{f}.ffn_norm.weight")
            out[f"{p}.wr_ffn.weight"] = ("conn", f"{f}.ffn_connection")
            out[f"{p}.ffn_up.weight"] = ("copy", f"{f}.ffn.ffn.w1.weight")
            out[f"{p}.ffn_down.weight"] = ("copy", f"{f}.ffn.ffn.w2.weight")
        elif kind == "moe":
            out[f"{p}.ffn_norm.weight"] = ("copy", f"{m}.ffn_norm.weight")
            out[f"{p}.wr_ffn.weight"] = ("conn", f"{m}.ffn_connection")
            out[f"{p}.wr_moe_read.weight"] = ("conn_read", f"{m}.shortcut_moe_reader.read_logit")
            out[f"{p}.moe_shortcut_norm.weight"] = ("copy", f"{m}.shortcut_moe_pre_norm.weight")
            out[f"{p}.ffn_gate_inp.weight"] = ("copy", f"{m}.gate.weight")
            out[f"{p}.exp_probs_b.bias"] = ("copy", f"{m}.router_biases")
            out[f"{p}.ffn_routed_down.weight"] = ("copy", f"{m}.routed_expert_down_proj.weight")
            out[f"{p}.ffn_routed_norm.weight"] = ("copy", f"{m}.routed_expert_norm.weight")
            out[f"{p}.ffn_routed_up.weight"] = ("copy", f"{m}.routed_expert_up_proj.weight")
            out[f"{p}.ffn_up_exps.weight"] = ("experts", f"{m}.experts", "w1")
            out[f"{p}.ffn_down_exps.weight"] = ("experts", f"{m}.experts", "w2")
            out[f"{p}.ffn_up_shexp.weight"] = ("copy", f"{m}.shared_experts.w1.weight")
            out[f"{p}.ffn_down_shexp.weight"] = ("copy", f"{m}.shared_experts.w2.weight")
    return out


# ---- values ----------------------------------------------------------------------------------------------------
def _logit(p: torch.Tensor) -> torch.Tensor:
    p = p.double()
    return (torch.log(p) - torch.log1p(-p)).float()


def conn_logits(factors: torch.Tensor, max_forget: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[3, S] (read, write, retain) -> (read_logit, write_logit, retention_logit)."""
    read, write, retain = factors.double()
    return _logit(read), _logit(write / 2), -_logit((1 - retain) / max_forget)


def transform(entry: tuple, value: torch.Tensor, lay: Layout) -> list[tuple[str, torch.Tensor]]:
    """Release (name, value) pairs of one GGUF tensor (value: float32, torch order)."""
    kind = entry[0]
    if kind == "copy":
        return [(entry[1], value)]
    if kind == "split":
        out, r = [], 0
        for name, rows in entry[1]:
            out.append((name, value[r:r + rows]))
            r += rows
        if r != value.shape[0]:
            raise ValueError(f"{entry}: {value.shape[0]} rows, the splits cover {r}")
        return out
    if kind == "neg_log":
        return [(entry[1], torch.log(-value.double()).float())]
    if kind == "conn_read":
        return [(entry[1], _logit(value))]
    if kind == "conn":
        return list(zip(conn_names(entry[1]), conn_logits(value, lay.max_forget)))
    if kind == "experts":
        prefix, proj = entry[1], entry[2]
        return [(f"{prefix}.{e}.{proj}.weight", value[e]) for e in range(value.shape[0])]
    raise ValueError(kind)


# ---- reading -----------------------------------------------------------------------------------------------------
def read_kv(reader) -> dict:
    out = {}
    for k, f in reader.fields.items():
        if k.startswith("tokenizer.") or k.startswith("GGUF."):
            continue
        try:
            out[k] = f.contents()
        except Exception:                                                   # pragma: no cover - older readers
            out[k] = None
    return out


def manifest(reader) -> dict:
    f = reader.fields.get("yaqa.manifest")
    return {} if f is None else json.loads(f.contents())["tensors"]


def dequantize(tensor) -> torch.Tensor:
    """A GGUF tensor -> float32 in torch order."""
    from gguf import GGMLQuantizationType, quants

    shape = tuple(int(x) for x in reversed(tensor.shape.tolist()))
    typ = GGMLQuantizationType(int(tensor.tensor_type))
    data = np.asarray(tensor.data)
    if typ in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
        arr = data.astype(np.float32)
    else:
        arr = quants.dequantize(data, typ).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.reshape(shape)))


def release_names(entry: tuple, n_experts: int) -> list[str]:
    """The release names one GGUF tensor becomes (``transform``'s output names, in order)."""
    kind = entry[0]
    if kind in ("copy", "conn_read", "neg_log"):
        return [entry[1]]
    if kind == "split":
        return [name for name, _ in entry[1]]
    if kind == "conn":
        return list(conn_names(entry[1]))
    if kind == "experts":
        return [f"{entry[1]}.{e}.{entry[2]}.weight" for e in range(n_experts)]
    raise ValueError(kind)


class GGUFRelease:
    """Lazy release-checkpoint view of a mistral5 GGUF: ``names()``, ``get(name)`` (float32, torch order).

    One GGUF tensor is decoded at a time (the last one is kept, so a split or a connection costs one decode); a routed
    expert is decoded alone through its kaiLLM expert stage (GGML bytes or itq-moe components), never the stack."""

    def __init__(self, path_or_reader):
        from gguf import GGUFReader

        self.reader = path_or_reader if hasattr(path_or_reader, "tensors") else GGUFReader(str(path_or_reader))
        self.kv = read_kv(self.reader)
        if self.kv.get("general.architecture") != ARCH:
            raise ValueError(f"not a {ARCH} GGUF: {self.kv.get('general.architecture')}")
        self.layout = layout_from_kv(self.kv)
        gguf_math_check(self.layout)
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.manifest = manifest(self.reader)
        self.entries: dict[str, tuple] = {}
        self.index: dict[str, str] = {}
        for gname, entry in name_map(self.layout).items():
            if gname not in self.tensors and gname not in self.manifest:
                if OPTIONAL_PREFIX in gname:
                    continue
                raise KeyError(f"{gname} missing from the GGUF")
            self.entries[gname] = entry
            for r in release_names(entry, self.layout.n_experts):
                self.index[r] = gname
        self._last: tuple[str | None, dict] = (None, {})
        self._stages: dict[str, object] = {}

    def names(self) -> list[str]:
        return list(self.index)

    def __contains__(self, name: str) -> bool:
        return name in self.index

    def gguf_type(self, gname: str) -> str:
        """GGML type name of a GGUF tensor, or the codec of a manifest tensor."""
        if gname in self.manifest:
            return self.manifest[gname]["codec"]
        from gguf import GGMLQuantizationType
        return GGMLQuantizationType(int(self.tensors[gname].tensor_type)).name

    def gguf_value(self, gname: str) -> torch.Tensor:
        """A whole GGUF tensor (or manifest tensor) as float32 in torch order."""
        from .. import yaqa_gguf as yg

        if gname in self.manifest:
            desc = self.manifest[gname]
            comps = yg.load_yaqa_components(self.reader, desc)
            value = yg.reconstruct_itq_moe(desc, comps) if desc["codec"] == "itq-moe" else yg.reconstruct_yaqa(desc, comps)
            return value.float()
        return dequantize(self.tensors[gname])

    def expert_stage(self, gname: str):
        """The kaiLLM stage of an expert tensor (CPU), built once."""
        if gname not in self._stages:
            from .experts import expert_stage
            self._stages[gname] = expert_stage(self.reader, gname, self.manifest)
        return self._stages[gname]

    def get(self, name: str) -> torch.Tensor:
        gname = self.index[name]
        entry = self.entries[gname]
        if entry[0] == "experts":
            from .experts import decode_expert
            e = int(name[len(entry[1]) + 1:].split(".", 1)[0])
            return decode_expert(self.expert_stage(gname), e)
        if self._last[0] != gname:
            self._last = (gname, dict(transform(entry, self.gguf_value(gname), self.layout)))
        return self._last[1][name]


def release_tensors(path_or_reader, *, experts: bool = True) -> Iterator[tuple[str, torch.Tensor]]:
    """(release name, float32 value) for every text-model tensor of a mistral5 GGUF (experts=False skips the
    routed experts).  ITQ tensors are reconstructed with kaiLLM's FP32 oracle."""
    view = GGUFRelease(path_or_reader)
    for gname, entry in view.entries.items():
        if entry[0] == "experts":
            if experts:
                for name in release_names(entry, view.layout.n_experts):
                    yield name, view.get(name)
            continue
        yield from transform(entry, view.gguf_value(gname), view.layout)


def gguf_math_check(lay: Layout) -> None:
    """Sanity bounds of the layout (raises on an impossible file)."""
    if lay.gdp_v > lay.gdp_k:
        raise ValueError("GDP value head larger than the key head")
    if not 0 < lay.max_forget <= 1:
        raise ValueError(f"max_forget {lay.max_forget}")
    if any(e and f for e, f in zip(lay.ffn_exp, lay.ffn)):
        raise ValueError("a block with both a dense FFN and a MoE")
    if math.isnan(lay.max_forget):                                          # pragma: no cover
        raise ValueError("max_forget is NaN")
