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

`open_release` opens either layout: a `mistral5` file here, a `nemochonk` file (upstream llama.cpp's architecture,
the public GGUFs) through `nemochonk_view.NemochonkRelease`, which gives the same release names.  `open_gguf` reads
a split GGUF (llama.cpp's `gguf-split`, `<name>-00001-of-0000N.gguf`) as one file from any of its parts.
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
SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")


def check_split(parts_kv: list[dict], parts_names: list[list[str]]) -> None:
    """The split keys of a GGUF's parts (in file order) against their tensors: part i has split.no i and
    split.count = the number of parts, split.tensors.count is the total, and no tensor is in two parts."""
    n, total = len(parts_kv), sum(len(names) for names in parts_names)
    for i, kv in enumerate(parts_kv):
        no, count, tensors = (kv.get(k) for k in SPLIT_KEYS)
        if n == 1 and no is None and count is None:
            continue
        if no is None or count is None or int(no) != i or int(count) != n:
            raise ValueError(f"GGUF part {i + 1} of {n}: split.no {no}, split.count {count}")
        if tensors is not None and int(tensors) != total:
            raise ValueError(f"GGUF part {i + 1}: split.tensors.count {tensors}, the parts hold {total} tensors")
    names = [name for part in parts_names for name in part]
    if len(set(names)) != len(names):
        raise ValueError("a tensor is in two parts of the split GGUF")


class SplitReader:
    """The parts of a split GGUF as one reader: ``fields`` of the first part (which holds the key-values; the
    others hold the split keys only), ``tensors`` of every part in order (each tensor's ``data`` maps its own
    part)."""

    def __init__(self, paths):
        from ..weight_utils import open_fast_gguf_reader

        self.paths = [str(p) for p in paths]
        self.parts = [open_fast_gguf_reader(p) for p in self.paths]
        check_split([{k: r.fields[k].contents() for k in SPLIT_KEYS if k in r.fields} for r in self.parts],
                    [[t.name for t in r.tensors] for r in self.parts])
        self.fields = self.parts[0].fields
        self.tensors = [t for r in self.parts for t in r.tensors]


def gguf_parts(path) -> list[str]:
    """The files of a GGUF: the path itself, or every part of a split GGUF given any of them (all must exist)."""
    from ..qwen35_metadata import resolve_gguf_shards

    return [str(p) for p in resolve_gguf_shards(path)]


def open_gguf(path_or_reader):
    """A reader (``fields``, ``tensors``) of a GGUF file, of a split GGUF given any of its parts (all the parts are
    read), or an open reader (returned as it is)."""
    if hasattr(path_or_reader, "tensors"):
        return path_or_reader
    from ..inkling.ggml_types import ensure_gguf_new_types
    from ..weight_utils import open_fast_gguf_reader

    ensure_gguf_new_types()
    parts = gguf_parts(path_or_reader)
    return open_fast_gguf_reader(parts[0]) if len(parts) == 1 else SplitReader(parts)


def open_release(path_or_reader, *, max_forget: float | None = None):
    """The release view of a GGUF by its architecture: ``GGUFRelease`` (mistral5),
    ``maya_view.MayaRelease`` (Project Maya native-named nemochonk), or
    ``nemochonk_view.NemochonkRelease`` (standard nemochonk; ``max_forget``: the wide residual's,
    which the file does not store, default the release's)."""
    reader = open_gguf(path_or_reader)
    field = reader.fields.get("general.architecture")
    arch = None if field is None else field.contents()
    if arch == ARCH:
        return GGUFRelease(reader)
    from . import nemochonk_view as nv

    if arch == nv.ARCH:
        from . import maya_view as mv

        mf = RELEASE_MAX_FORGET if max_forget is None else max_forget
        if mv.is_maya_gguf(reader):
            return mv.MayaRelease(reader, max_forget=mf)
        return nv.NemochonkRelease(reader, max_forget=mf)
    raise ValueError(f"not a {ARCH} or {nv.ARCH} GGUF: {arch}")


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


def ggml_ne(tensor) -> list[int]:
    """A GGUF tensor's dims (ne, innermost first) without trailing 1s, as ggml counts them: llama.cpp's own writer
    (llama-quantize, gguf-split) stores every tensor with 4 dims, gguf-py with the array's."""
    ne = [int(x) for x in tensor.shape]
    while len(ne) > 1 and ne[-1] == 1:
        ne.pop()
    return ne


def dequantize(tensor) -> torch.Tensor:
    """A GGUF tensor -> float32 in torch order."""
    from gguf import GGMLQuantizationType, quants
    from ..inkling.ggml_types import NEW_TYPES, dequantize as dequantize_new
    from ..inkling.tq_gyro import TQ_TYPES, dequantize_tq

    shape = tuple(reversed(ggml_ne(tensor)))
    q = int(tensor.tensor_type)
    data = np.asarray(tensor.data)
    if q in NEW_TYPES:
        raw = torch.from_numpy(np.ascontiguousarray(data).view(np.uint8))
        return dequantize_new(raw, q).reshape(shape).float()
    if q in TQ_TYPES:
        raw = torch.from_numpy(np.ascontiguousarray(data).view(np.uint8))
        return dequantize_tq(raw, q).reshape(shape).float()
    typ = GGMLQuantizationType(q)
    if typ in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
        arr = data.astype(np.float32)
    else:
        arr = quants.dequantize(data, typ).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.reshape(shape)))


def bf16_words(tensor, rows_per_chunk: int = 16384, row_start: int = 0, row_end: int | None = None) -> torch.Tensor:
    """A GGUF matrix (or row slice ``[row_start:row_end]``) of any GGML type as BF16 bit patterns
    (int16 [n_rows, cols], torch order): BF16 as stored; F32, F16 and every quantized type through
    gguf-py / inkling exact dequantization to float32, rounded once to BF16 (round to nearest even),
    ``rows_per_chunk`` rows at a time."""
    rows, cols = int(np.prod([int(x) for x in tensor.shape[1:]])), int(tensor.shape[0])
    return decode_bf16_words(np.asarray(tensor.data), int(tensor.tensor_type), rows, cols, rows_per_chunk,
                             row_start=row_start, row_end=row_end)


def decode_bf16_words(data: np.ndarray, qtype: int, rows: int, cols: int, rows_per_chunk: int = 16384,
                      row_start: int = 0, row_end: int | None = None) -> torch.Tensor:
    """``bf16_words`` of a GGUF reader's tensor data (uint8 blocks, or F32 / F16 values) of type ``qtype``."""
    from ..inkling.ggml_types import NEW_TYPES, dequantize as dequantize_new

    q = int(qtype)
    r_start = int(row_start)
    r_end = rows if row_end is None else int(row_end)
    if not (0 <= r_start <= r_end <= rows):
        raise ValueError(f"row slice [{r_start}, {r_end}) out of bounds for rows={rows}")
    n_rows = r_end - r_start
    if n_rows == 0:
        return torch.empty(0, cols, dtype=torch.int16)
    if q == 30:                                                     # BF16
        arr = np.asarray(data).view(np.int16).reshape(rows, cols)
        return torch.from_numpy(np.ascontiguousarray(arr[r_start:r_end]))
    raw = np.asarray(data).reshape(rows, -1)[r_start:r_end]
    out = torch.empty(n_rows, cols, dtype=torch.int16)
    if q in NEW_TYPES:
        for r0 in range(0, n_rows, rows_per_chunk):
            r1 = min(n_rows, r0 + rows_per_chunk)
            part = torch.from_numpy(np.ascontiguousarray(raw[r0:r1]).view(np.uint8))
            v = dequantize_new(part, q, cols).reshape(r1 - r0, cols)
            out[r0:r1] = v.to(torch.bfloat16).view(torch.int16)
        return out
    from ..inkling.tq_gyro import TQ_TYPES, dequantize_tq

    if q in TQ_TYPES:
        for r0 in range(0, n_rows, rows_per_chunk):
            r1 = min(n_rows, r0 + rows_per_chunk)
            part = torch.from_numpy(np.ascontiguousarray(raw[r0:r1]).view(np.uint8))
            v = dequantize_tq(part, q, cols).reshape(r1 - r0, cols)
            out[r0:r1] = v.to(torch.bfloat16).view(torch.int16)
        return out
    from gguf import GGMLQuantizationType, quants

    typ = GGMLQuantizationType(q)
    for r0 in range(0, n_rows, rows_per_chunk):
        r1 = min(n_rows, r0 + rows_per_chunk)
        part = np.ascontiguousarray(raw[r0:r1])
        if typ in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            v = part.astype(np.float32)
        else:
            v = quants.dequantize(part, typ)
        v = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32).reshape(r1 - r0, cols))
        out[r0:r1] = v.to(torch.bfloat16).view(torch.int16)
    return out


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
    expert is decoded alone through its kaiLLM expert stage (GGML bytes or itq-moe components), never the stack.
    Subclasses (``nemochonk_view.NemochonkRelease``) give another layout the same release names through ``ARCH``,
    ``_layout``, ``_name_map``, ``release_names_of``, ``transform_of``, ``matmul_rows`` and ``row_index``."""

    ARCH = ARCH

    def __init__(self, path_or_reader):
        self.reader = open_gguf(path_or_reader)
        self.kv = read_kv(self.reader)
        if self.kv.get("general.architecture") != self.ARCH:
            raise ValueError(f"not a {self.ARCH} GGUF: {self.kv.get('general.architecture')}")
        self.layout = self._layout()
        gguf_math_check(self.layout)
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.manifest = manifest(self.reader)
        self.entries: dict[str, tuple] = {}
        self.index: dict[str, str] = {}
        for gname, entry in self._name_map().items():
            if gname not in self.tensors and gname not in self.manifest:
                if OPTIONAL_PREFIX in gname:
                    continue
                raise KeyError(f"{gname} missing from the GGUF")
            self.entries[gname] = entry
            for r in self.release_names_of(gname):
                self.index[r] = gname
        self._last: tuple[str | None, dict] = (None, {})
        self._stages: dict[str, object] = {}

    # ---- layout hooks (overridden by other GGUF layouts) ----
    def _layout(self) -> Layout:
        return layout_from_kv(self.kv)

    def _name_map(self) -> dict[str, tuple]:
        return name_map(self.layout)

    def release_names_of(self, gname: str) -> list[str]:
        """The release names GGUF tensor ``gname`` becomes, in ``transform_of``'s order."""
        return release_names(self.entries[gname], self.layout.n_experts)

    def transform_of(self, gname: str, value: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        """Release (name, value) pairs of GGUF tensor ``gname`` from its float32 value (torch order)."""
        return transform(self.entries[gname], value, self.layout)

    def matmul_rows(self, gname: str) -> list[int] | None:
        """Rows of each release matrix GGUF tensor ``gname`` feeds, in ``release_names_of``'s order (consecutive
        GGUF rows, or the ``row_index`` order), or None if its entry cannot feed linear rows."""
        entry = self.entries[gname]
        if entry[0] == "copy":
            shape = ggml_ne(self.tensors[gname])
            return [shape[1]] if len(shape) == 2 else None
        if entry[0] == "split":
            return [rows for _, rows in entry[1]]
        return None

    def row_index(self, gname: str) -> np.ndarray | None:
        """GGUF row of each release row of a matrix (None: the rows in order)."""
        return None

    def matrix_rows(self, gname: str, g0: int, g1: int) -> tuple[np.ndarray, int, int, np.ndarray | None]:
        """Release rows g0:g1 of GGUF matrix ``gname`` as stored: (data rows: uint8 blocks or F32 / F16 / BF16
        values, GGML type, columns, FP32 row scale of a scaled type or None), in ``row_index`` order."""
        from .linear import SCALED

        t = self.tensors[gname]
        qtype = int(t.tensor_type)
        raw = np.asarray(t.data)
        raw = raw.reshape(int(t.shape[1]), -1) if raw.ndim != 2 else raw
        index = self.row_index(gname)
        rows = slice(g0, g1) if index is None else index[g0:g1]
        scale = None
        if qtype in SCALED:
            st = self.tensors.get(gname.rsplit(".", 1)[0] + ".scale")
            if st is None:
                raise KeyError(f"{gname}: type {qtype} needs its row scale tensor")
            scale = np.asarray(st.data, dtype=np.float32).reshape(-1)[rows]
        return np.ascontiguousarray(raw[rows]), qtype, int(t.shape[0]), scale

    def release_values(self, gname: str) -> list[tuple[str, torch.Tensor]]:
        return self.transform_of(gname, self.gguf_value(gname))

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
            self._last = (gname, dict(self.release_values(gname)))
        return self._last[1][name]


def release_tensors(path_or_reader, *, experts: bool = True) -> Iterator[tuple[str, torch.Tensor]]:
    """(release name, float32 value) for every text-model tensor of a mistral5 or nemochonk GGUF (experts=False
    skips the routed experts).  ITQ tensors are reconstructed with kaiLLM's FP32 oracle."""
    view = open_release(path_or_reader)
    for gname, entry in view.entries.items():
        if entry[0] == "experts":
            if experts:
                for name in view.release_names_of(gname):
                    yield name, view.get(name)
            continue
        yield from view.release_values(gname)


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
