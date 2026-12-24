# SPDX-License-Identifier: Apache-2.0
"""Project Maya Mistral 5 GGUFs (native Mistral release tensor layout under arch ``nemochonk``) as the release
checkpoint, read in place.

Project Maya (``mw00/project-maya``, e.g. ``peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF``:
``Maya-S-IQ2_M``, ``Maya-M-IQ3_S`` split, ``Maya-L-MXFP4`` split) stores ``general.architecture = "nemochonk"``
with Mistral's native consolidated release tensor names and conventions rather than upstream llama.cpp's
``blk.{b}.*`` layout:

  * Tensor names are already the release checkpoint names (``tok_embeddings.weight``, ``norm.weight``,
    ``output.weight``, ``wide_residual_readout.read_logit``, ``layers.{s}.*``) with one sublayer index ``s`` per
    character of ``nemochonk.hybrid_layer_pattern`` (MoE tensors live at the mixer sublayer ``ms``; dense FFN
    tensors live at ``fs = ms + 1``).
  * Wide-residual logits (``*.read_logit``, ``*.write_logit``, ``*.retention_logit``) and ``attention.decay.A_log``
    are stored directly as raw parameters (not transformed into sigmoid/exp factors), so no inversion or snapping
    is needed.
  * GDP projections (``attention.wk.weight``, ``attention.wv.weight``, ``attention.w_beta.weight``) and depthwise
    convolutions (``attention.{q,k,v}_conv1d.weight``) are already separate tensors in Mistral's head-major order
    (``[head][update][row]``), so no row reordering or splitting is needed.
  * Routed experts are stacked 3D tensors at ``layers.{ms}.experts.w1.weight`` (GGUF ne ``[L, F, E]`` -> torch
    ``[E, F, L]``) and ``layers.{ms}.experts.w2.weight`` (GGUF ne ``[F, L, E]`` -> torch ``[E, L, F]``).
  * ``*.qscale_weight`` tensors (F32, GGUF ne ``[cols/32, rows]``) are leftover MXFP8 serving scales copied
    verbatim from Mistral's consolidated safetensors when building Maya's lossless ``Maya-L`` base GGUF; the
    actual ``*.weight`` tensors (BF16 or quantized Q8_0/IQ*) already carry full unscaled weights
    (verified against ``mw00/project-maya`` ``src/nemochonk/nc_model.cpp`` & ``tests/nemochonk/ref_nemochonk.py``
    and live ``Maya-S`` tensor bytes where ``blk_max / qscale_weight <= 448``).  They are skipped and recorded
    in ``self.skipped``.
  * Inline MTP drafter tensors (``mtp_layers.*``, ``mtp_linear.*``, ``mtp_norm*``) and vision encoder tensors
    (``vision.*``, ``vision_encoder.*``, ``mm_projector.*``) are skipped and recorded in ``self.skipped``.

To interoperate seamlessly with ``serve.py`` (``_host_embedding``, ``M5Loader``) while preserving exact raw names:
  * ``self.tensors`` keeps ``"tok_embeddings.weight"`` and aliases ``"token_embd.weight"`` to the same tensor;
  * ``self.entries`` keys the embedding under ``"token_embd.weight" -> ("copy", "tok_embeddings.weight")``;
  * ``self.expert_tensor_names(block)`` and ``self.block_of_expert_tensor(gname)`` map between 0-based decoder
    block indices (``0..n_blocks-1``) and Maya's sublayer-indexed ``layers.{ms}.experts.w{1,2}.weight`` names.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import torch

from . import gguf_weights as gw

ARCH = "nemochonk"
FORMAT_KIND = "maya"
EMBEDDING_ALIAS = "token_embd.weight"
EMBEDDING_RAW = "tok_embeddings.weight"

_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_LAYER_RE = re.compile(r"^layers\.(\d+)\.experts\.(w[12])\.weight$")
_EXPERT_BLK_RE = re.compile(r"^blk\.(\d+)\.ffn_(up|down)_exps\.weight$")
_SKIP_PREFIXES = (
    "mtp_layers.",
    "mtp_linear.",
    "mtp_norm.",
    "mtp_norm_e.",
    "mtp_norm_h.",
    "vision.",
    "vision_encoder.",
    "mm_projector.",
)
_CONV1D_SUFFIXES = (
    ".q_conv1d.weight",
    ".k_conv1d.weight",
    ".v_conv1d.weight",
)


# ---- detection & metadata helpers --------------------------------------------------------------------------------
def _reader_arch(reader) -> str | None:
    fields = getattr(reader, "fields", None)
    if not fields:
        return None
    f = fields.get("general.architecture")
    if f is None:
        return None
    return f.contents() if hasattr(f, "contents") else f


def is_maya_gguf(reader) -> bool:
    """Return True if ``reader`` is a Project Maya Mistral 5 GGUF (arch ``nemochonk`` with native Mistral release
    tensor names such as ``layers.0.attention.wq.weight`` or ``tok_embeddings.weight``)."""
    if _reader_arch(reader) != ARCH:
        return False
    names = {t.name for t in getattr(reader, "tensors", ())}
    if "blk.0.attn_norm.weight" in names:
        return False
    if (
        "layers.0.attention.wq.weight" in names
        or EMBEDDING_RAW in names
        or "layers.0.attention_norm.weight" in names
    ):
        return True
    fields = getattr(reader, "fields", None) or {}
    return "nemochonk.hybrid_layer_pattern" in fields and "nemochonk.attention.layer_norm_epsilon" not in fields


def _nested_get(d: dict | None, dotted: str) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _params_json(kv: dict) -> dict:
    raw = kv.get(f"{ARCH}.params_json")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _maya_param(kv: dict, pjson: dict, dotted: str, top_key: str | None = None, default: Any = None) -> Any:
    """Look up a Maya metadata parameter across ``nemochonk.<top_key>``, ``nemochonk.params.<dotted>``, and
    embedded ``nemochonk.params_json`` (treating literal ``'null'`` strings as ``None``)."""
    candidates = []
    if top_key is not None:
        candidates.append(kv.get(f"{ARCH}.{top_key}"))
    candidates.append(kv.get(f"{ARCH}.params.{dotted}"))
    candidates.append(_nested_get(pjson, dotted))
    for val in candidates:
        if val is None or val == "null":
            continue
        return val
    return default


def _parse_hybrid_pattern(pattern: str) -> list[tuple[str, str]]:
    """Split a Mistral 5 ``hybrid_layer_pattern`` into ``(mixer, ffn)`` symbols per decoder block:
    mixer in ``{'M', '*'}``, ffn in ``{'-', 'E', ''}``."""
    if not pattern:
        raise ValueError("nemochonk.hybrid_layer_pattern is empty")
    blocks: list[list[str]] = []
    for idx, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append([ch, ""])
        elif ch in "-E" and blocks and not blocks[-1][1]:
            blocks[-1][1] = ch
        else:
            raise ValueError(f"invalid hybrid_layer_pattern {pattern!r} at index {idx}: {ch!r}")
    return [(m, f) for m, f in blocks]


def layout_from_kv(kv: dict, max_forget: float | None = None) -> gw.Layout:
    """Parse a Maya GGUF's ``nemochonk.*`` key-values into ``gguf_weights.Layout``."""
    pjson = _params_json(kv)
    pattern = _maya_param(kv, pjson, "hybrid_layer_pattern", "hybrid_layer_pattern")
    if not isinstance(pattern, str) or not pattern:
        raise KeyError("Maya GGUF missing nemochonk.hybrid_layer_pattern")
    blocks = _parse_hybrid_pattern(pattern)

    dense_ff = int(_maya_param(kv, pjson, "hidden_dim", "feed_forward_length", 0))
    exp_ff = int(_maya_param(kv, pjson, "moe.expert_hidden_dim", "expert_feed_forward_length", 0))
    n_experts = int(_maya_param(kv, pjson, "moe.num_experts", "expert_count", 0))

    gdp_heads = int(_maya_param(kv, pjson, "gdp.n_v_heads", "ssm.time_step_rank"))
    gdp_qk_heads = _maya_param(kv, pjson, "gdp.n_qk_heads", "ssm.group_count", gdp_heads)
    if int(gdp_qk_heads) != gdp_heads:
        raise ValueError(f"GDP needs as many qk heads ({gdp_qk_heads}) as value heads ({gdp_heads})")
    gdp_k = int(_maya_param(kv, pjson, "gdp.qk_head_dim", "ssm.state_size"))
    gdp_v = _maya_param(kv, pjson, "gdp.v_head_dim")
    if gdp_v is None:
        inner = kv.get(f"{ARCH}.ssm.inner_size")
        gdp_v = int(inner) // gdp_heads if inner is not None else 64
    else:
        gdp_v = int(gdp_v)
    gdp_hh = int(_maya_param(kv, pjson, "gdp.num_householder", default=3))

    if max_forget is None:
        mf_raw = _maya_param(kv, pjson, "residual.wide_residual.retention.max_forget", default=gw.RELEASE_MAX_FORGET)
        mf = float(mf_raw)
    else:
        mf = float(max_forget)

    recurrent = tuple(m == "M" for m, _ in blocks)
    ffn = tuple(dense_ff if f == "-" else 0 for _, f in blocks)
    ffn_exp = tuple(exp_ff if f == "E" else 0 for _, f in blocks)
    lay = gw.Layout(
        recurrent=recurrent,
        ffn=ffn,
        ffn_exp=ffn_exp,
        n_experts=n_experts,
        gdp_heads=gdp_heads,
        gdp_k=gdp_k,
        gdp_v=gdp_v,
        gdp_hh=gdp_hh,
        max_forget=mf,
    )
    kinds = [lay.ffn_kind(b) for b in range(lay.n_blocks)]
    return gw.Layout(**{**lay.__dict__, "sublayers": gw._sublayers(kinds)})


# ---- names -------------------------------------------------------------------------------------------------------
def expert_tensor_names_for_sublayer(sublayer: int) -> tuple[str, str]:
    """Maya GGUF expert tensor names ``(w1, w2)`` for checkpoint sublayer ``sublayer``."""
    s = int(sublayer)
    return f"layers.{s}.experts.w1.weight", f"layers.{s}.experts.w2.weight"


def name_map(lay: gw.Layout) -> dict[str, tuple]:
    """Maya GGUF tensor name -> ``gguf_weights`` entry tuple.

    Every tensor in a Maya GGUF is already in Mistral's release layout (no splits, no row permutations, no
    wide-residual/A_log factor inversions).  The embedding tensor is initially keyed as ``tok_embeddings.weight``
    so ``GGUFRelease.__init__`` finds it in the raw GGUF tensor table, and ``MayaRelease.__init__`` aliases it to
    ``token_embd.weight`` for seamless compatibility with ``serve.py``.
    """
    out: dict[str, tuple] = {
        EMBEDDING_RAW: ("copy", EMBEDDING_RAW),
        "wide_residual_readout.read_logit": ("copy", "wide_residual_readout.read_logit"),
        "norm.weight": ("copy", "norm.weight"),
        "output.weight": ("copy", "output.weight"),
    }
    for b, (ms, fs) in enumerate(lay.sublayers):
        m = f"layers.{ms}"
        a = f"{m}.attention"
        out[f"{m}.attention_norm.weight"] = ("copy", f"{m}.attention_norm.weight")
        for cname in gw.conn_names(f"{m}.attention_connection"):
            out[cname] = ("copy", cname)
        if lay.recurrent[b]:
            for suffix in (
                "wq.weight",
                "wk.weight",
                "wv.weight",
                "wo_gate.weight",
                "wo.weight",
                "w_decay.weight",
                "w_beta.weight",
                "q_conv1d.weight",
                "k_conv1d.weight",
                "v_conv1d.weight",
                "decay.A_log",
                "decay.dt_bias",
                "o_norm.weight",
            ):
                n = f"{a}.{suffix}"
                out[n] = ("copy", n)
        else:
            for suffix in ("wq.weight", "wk.weight", "wv.weight", "wo.weight"):
                n = f"{a}.{suffix}"
                out[n] = ("copy", n)
            idx = f"{a}.indexer"
            for suffix in (
                "q_input_norm.weight",
                "q_input_norm.bias",
                "k_norm.weight",
                "k_norm.bias",
                "wq_b.weight",
                "wk.weight",
                "weights_proj.weight",
            ):
                n = f"{idx}.{suffix}"
                out[n] = ("copy", n)
        kind = lay.ffn_kind(b)
        if kind == "dense":
            f = f"layers.{fs}"
            out[f"{f}.ffn_norm.weight"] = ("copy", f"{f}.ffn_norm.weight")
            for cname in gw.conn_names(f"{f}.ffn_connection"):
                out[cname] = ("copy", cname)
            out[f"{f}.ffn.ffn.w1.weight"] = ("copy", f"{f}.ffn.ffn.w1.weight")
            out[f"{f}.ffn.ffn.w2.weight"] = ("copy", f"{f}.ffn.ffn.w2.weight")
        elif kind == "moe":
            out[f"{m}.ffn_norm.weight"] = ("copy", f"{m}.ffn_norm.weight")
            for cname in gw.conn_names(f"{m}.ffn_connection"):
                out[cname] = ("copy", cname)
            out[f"{m}.shortcut_moe_reader.read_logit"] = ("copy", f"{m}.shortcut_moe_reader.read_logit")
            out[f"{m}.shortcut_moe_pre_norm.weight"] = ("copy", f"{m}.shortcut_moe_pre_norm.weight")
            out[f"{m}.gate.weight"] = ("copy", f"{m}.gate.weight")
            out[f"{m}.router_biases"] = ("copy", f"{m}.router_biases")
            out[f"{m}.routed_expert_down_proj.weight"] = ("copy", f"{m}.routed_expert_down_proj.weight")
            out[f"{m}.routed_expert_norm.weight"] = ("copy", f"{m}.routed_expert_norm.weight")
            out[f"{m}.routed_expert_up_proj.weight"] = ("copy", f"{m}.routed_expert_up_proj.weight")
            w1, w2 = expert_tensor_names_for_sublayer(ms)
            out[w1] = ("experts", f"{m}.experts", "w1")
            out[w2] = ("experts", f"{m}.experts", "w2")
            out[f"{m}.shared_experts.w1.weight"] = ("copy", f"{m}.shared_experts.w1.weight")
            out[f"{m}.shared_experts.w2.weight"] = ("copy", f"{m}.shared_experts.w2.weight")
    return out


# ---- the view ----------------------------------------------------------------------------------------------------
class MayaRelease(gw.GGUFRelease):
    """``gguf_weights.GGUFRelease`` of a Project Maya Mistral 5 GGUF (single file, split GGUF part, or reader).

    ``self.skipped`` lists every GGUF tensor intentionally ignored for text-only serving:
      * ``*.qscale_weight`` (unused MXFP8 serving scales from the consolidated checkpoint; weights are unscaled)
      * ``mtp_layers.*``, ``mtp_linear.*``, ``mtp_norm*`` (inline MTP drafter)
      * ``vision.*``, ``vision_encoder.*``, ``mm_projector.*`` (vision tower)
      * any ``layers.{s}.*`` with ``s >= len(hybrid_layer_pattern)``
    Any other unexpected tensor raises ``KeyError``.
    """

    ARCH = ARCH
    FORMAT_KIND = FORMAT_KIND

    def __init__(self, path_or_reader, max_forget: float | None = None):
        from ..inkling.ggml_types import ensure_gguf_new_types

        ensure_gguf_new_types()
        self._explicit_max_forget = None if max_forget is None else float(max_forget)
        self.stats: dict[str, Any] = {
            "snap": {},
            "skipped_qscale": 0,
            "skipped_mtp": 0,
            "skipped_vision": 0,
        }
        super().__init__(path_or_reader)

        self.max_forget = float(self.layout.max_forget)
        self.embedding_tensor_name = EMBEDDING_RAW if EMBEDDING_RAW in self.tensors else EMBEDDING_ALIAS

        # Alias "token_embd.weight" -> raw "tok_embeddings.weight" so serve.py (_host_embedding, M5Loader) works
        # with zero special-casing while keeping "tok_embeddings.weight" addressable in self.tensors.
        if EMBEDDING_RAW in self.entries and EMBEDDING_ALIAS not in self.entries:
            self.tensors[EMBEDDING_ALIAS] = self.tensors[EMBEDDING_RAW]
            new_entries: dict[str, tuple] = {}
            for k, v in self.entries.items():
                if k == EMBEDDING_RAW:
                    new_entries[EMBEDDING_ALIAS] = v
                else:
                    new_entries[k] = v
            self.entries = new_entries
            self.index[EMBEDDING_RAW] = EMBEDDING_ALIAS

        # Build fast decoder-block <-> checkpoint-sublayer maps for MoE/expert helpers.
        self.block_of_sublayer: dict[int, int] = {}
        self.sublayer_count = 0
        for b, (ms, fs) in enumerate(self.layout.sublayers):
            self.block_of_sublayer[ms] = b
            self.sublayer_count = max(self.sublayer_count, ms + 1)
            if fs is not None:
                self.block_of_sublayer[fs] = b
                self.sublayer_count = max(self.sublayer_count, fs + 1)

        from .linear import SCALED

        used = set(self.entries) | {EMBEDDING_RAW}
        for gname in list(self.entries):
            t = self.tensors.get(gname)
            if t is not None and int(t.tensor_type) in SCALED:
                scale = gname.rsplit(".", 1)[0] + ".scale"
                if scale not in self.tensors:
                    raise KeyError(f"{gname}: type {int(t.tensor_type)} needs its row scale {scale}")
                used.add(scale)

        self.skipped: list[str] = []
        raw_names = [t.name for t in self.reader.tensors]
        for name in raw_names:
            if name in used:
                continue
            if name.endswith(".qscale_weight"):
                self.skipped.append(name)
                self.stats["skipped_qscale"] += 1
                continue
            if name.startswith(_SKIP_PREFIXES):
                self.skipped.append(name)
                if name.startswith("mtp_"):
                    self.stats["skipped_mtp"] += 1
                else:
                    self.stats["skipped_vision"] += 1
                continue
            m = _LAYER_RE.match(name)
            if m is not None and int(m.group(1)) >= self.sublayer_count:
                self.skipped.append(name)
                self.stats["skipped_mtp"] += 1
                continue
            raise KeyError(f"{name}: no release tensor for it (a Maya nemochonk tensor this view does not know)")

    # ---- GGUFRelease hooks ----
    def _layout(self) -> gw.Layout:
        return layout_from_kv(self.kv, self._explicit_max_forget)

    def _name_map(self) -> dict[str, tuple]:
        return name_map(self.layout)

    def matmul_rows(self, gname: str) -> list[int] | None:
        if gname.endswith(_CONV1D_SUFFIXES):
            return None
        return super().matmul_rows(gname)

    def gguf_type(self, gname: str) -> str:
        if gname in self.manifest:
            return self.manifest[gname]["codec"]
        from ..inkling.ggml_types import ensure_gguf_new_types
        from gguf import GGMLQuantizationType

        ensure_gguf_new_types()
        return GGMLQuantizationType(int(self.tensors[gname].tensor_type)).name

    def gguf_value(self, gname: str) -> torch.Tensor:
        """Whole GGUF tensor as float32 in torch order (handles BF16 and new GGML types cleanly)."""
        if gname in self.manifest:
            return super().gguf_value(gname)
        t = self.tensors[gname]
        qtype = int(t.tensor_type)
        shape = tuple(reversed(gw.ggml_ne(t)))
        if qtype == 30:  # BF16
            raw = np.asarray(t.data)
            u16 = np.ascontiguousarray(raw).view(np.int16)
            return torch.from_numpy(u16.copy()).view(torch.bfloat16).float().reshape(shape)
        from ..inkling.ggml_types import NEW_TYPES, dequantize as dequantize_new

        if qtype in NEW_TYPES:
            raw = np.ascontiguousarray(np.asarray(t.data)).view(np.uint8)
            cols = int(gw.ggml_ne(t)[0])
            return dequantize_new(torch.from_numpy(raw.copy()), qtype, cols).reshape(shape).float()
        return gw.dequantize(t)

    # ---- Maya / M5Loader / experts.py helpers ----
    def raw_tensor_name(self, gname: str) -> str:
        """The literal GGUF tensor name stored in the file for ``gname`` (resolves ``token_embd.weight`` alias)."""
        t = self.tensors.get(gname)
        return t.name if t is not None else gname

    def sublayer_of_block(self, block: int) -> int:
        """Checkpoint mixer sublayer index ``ms`` corresponding to 0-based decoder block ``block``."""
        b = int(block)
        if not (0 <= b < self.layout.n_blocks):
            raise IndexError(f"block {b} out of range for {self.layout.n_blocks} blocks")
        return self.layout.sublayers[b][0]

    def block_of_expert_tensor(self, gname: str) -> int:
        """0-based decoder block index ``b`` for an expert tensor name (Maya ``layers.{ms}.experts.w{1,2}.weight``
        or standard ``blk.{b}.ffn_{up,down}_exps.weight``)."""
        m = _EXPERT_LAYER_RE.match(gname)
        if m is not None:
            sub = int(m.group(1))
            if sub not in self.block_of_sublayer:
                raise KeyError(f"{gname}: sublayer {sub} is not in this Maya model's layout")
            return self.block_of_sublayer[sub]
        m = _EXPERT_BLK_RE.match(gname)
        if m is not None:
            b = int(m.group(1))
            if not (0 <= b < self.layout.n_blocks):
                raise KeyError(f"{gname}: block {b} out of range for {self.layout.n_blocks} blocks")
            return b
        raise ValueError(f"not an expert tensor name: {gname!r}")

    def expert_tensor_names(self, block_or_sublayer: int, *, by_sublayer: bool = False) -> tuple[str, str]:
        """Return ``(up_gname, down_gname)`` = ``(layers.{ms}.experts.w1.weight, layers.{ms}.experts.w2.weight)``.

        By default ``block_or_sublayer`` is the 0-based decoder block index ``b`` (matching ``layer_experts`` and
        ``M5ExpertsMethod``'s ``layer.m5_block``).  Pass ``by_sublayer=True`` to address a checkpoint sublayer
        index directly.
        """
        idx = int(block_or_sublayer)
        if by_sublayer:
            w1, w2 = expert_tensor_names_for_sublayer(idx)
            if w1 not in self.entries or w2 not in self.entries:
                raise KeyError(f"sublayer {idx} has no routed experts in this Maya GGUF")
            return w1, w2
        if not (0 <= idx < self.layout.n_blocks):
            raise IndexError(f"block {idx} out of range for {self.layout.n_blocks} blocks")
        if self.layout.ffn_kind(idx) != "moe":
            raise KeyError(f"block {idx} is {self.layout.ffn_kind(idx)!r}, not MoE")
        ms = self.layout.sublayers[idx][0]
        return expert_tensor_names_for_sublayer(ms)

    def moe_blocks(self) -> list[int]:
        """Sorted 0-based decoder block indices with routed experts."""
        return [b for b in range(self.layout.n_blocks) if self.layout.ffn_kind(b) == "moe"]

    def hparam_mismatches(self, params: dict) -> list[str]:
        """Compare this Maya GGUF's metadata against a release ``params.json``."""
        return hparam_mismatches(self.kv, params)


def moe_blocks_of(reader_or_view) -> list[int]:
    """Sorted 0-based decoder block indices with routed experts, for a ``MayaRelease`` or raw Maya reader."""
    if isinstance(reader_or_view, MayaRelease):
        return reader_or_view.moe_blocks()
    kv = gw.read_kv(reader_or_view)
    lay = layout_from_kv(kv)
    return [b for b in range(lay.n_blocks) if lay.ffn_kind(b) == "moe"]


# ---- metadata check against params.json --------------------------------------------------------------------------
def hparam_mismatches(kv: dict, params: dict) -> list[str]:
    """Keys where a Maya GGUF disagrees with a release ``params.json`` (floats compared in F32 as stored)."""
    pjson = _params_json(kv)
    moe, dsa, gdp = params.get("moe") or {}, params.get("dsa") or {}, params.get("gdp") or {}
    wide = ((params.get("residual") or {}).get("wide_residual") or {})
    ret = wide.get("retention") or {}

    checks: list[tuple[str, Any, Any]] = [
        ("hybrid_layer_pattern", _maya_param(kv, pjson, "hybrid_layer_pattern", "hybrid_layer_pattern"),
         params.get("hybrid_layer_pattern")),
        ("dim", _maya_param(kv, pjson, "dim", "embedding_length"), params.get("dim")),
        ("vocab_size", _maya_param(kv, pjson, "vocab_size", "vocab_size"), params.get("vocab_size")),
        ("hidden_dim", _maya_param(kv, pjson, "hidden_dim", "feed_forward_length"), params.get("hidden_dim")),
        ("n_heads", _maya_param(kv, pjson, "n_heads", "attention.head_count"), params.get("n_heads")),
        ("n_kv_heads", _maya_param(kv, pjson, "n_kv_heads", "attention.head_count_kv"), params.get("n_kv_heads")),
        ("head_dim", _maya_param(kv, pjson, "head_dim", "attention.key_length"), params.get("head_dim")),
        ("norm_eps", _maya_param(kv, pjson, "norm_eps", "attention.layer_norm_rms_epsilon"), params.get("norm_eps")),
        ("squared_relu_tanh_clamp_scale",
         _maya_param(kv, pjson, "squared_relu_tanh_clamp_scale", "squared_relu_tanh_clamp_scale"),
         params.get("squared_relu_tanh_clamp_scale")),
        ("moe.num_experts", _maya_param(kv, pjson, "moe.num_experts", "expert_count"), moe.get("num_experts")),
        ("moe.num_experts_per_tok", _maya_param(kv, pjson, "moe.num_experts_per_tok", "expert_used_count"),
         moe.get("num_experts_per_tok")),
        ("moe.num_shared_experts", _maya_param(kv, pjson, "moe.num_shared_experts", "expert_shared_count"),
         moe.get("num_shared_experts")),
        ("moe.expert_hidden_dim", _maya_param(kv, pjson, "moe.expert_hidden_dim", "expert_feed_forward_length"),
         moe.get("expert_hidden_dim")),
        ("moe.expert_latent_dim", _maya_param(kv, pjson, "moe.expert_latent_dim", "moe_latent_size"),
         moe.get("expert_latent_dim")),
        ("moe.routed_scale", _maya_param(kv, pjson, "moe.routed_scale", "expert_weights_scale"),
         moe.get("routed_scale")),
        ("moe.router_bias_space", _maya_param(kv, pjson, "moe.router_bias_space", "router_bias_space"),
         moe.get("router_bias_space")),
        ("dsa.n_heads", _maya_param(kv, pjson, "dsa.n_heads", "attention.indexer.head_count"), dsa.get("n_heads")),
        ("dsa.head_dim", _maya_param(kv, pjson, "dsa.head_dim", "attention.indexer.key_length"), dsa.get("head_dim")),
        ("dsa.topk", _maya_param(kv, pjson, "dsa.topk", "attention.indexer.top_k"), dsa.get("topk")),
        ("dsa.norm_eps", _maya_param(kv, pjson, "dsa.norm_eps", "attention.layer_norm_epsilon"), dsa.get("norm_eps")),
        ("gdp.conv_kernel_size", _maya_param(kv, pjson, "gdp.conv_kernel_size", "ssm.conv_kernel"),
         gdp.get("conv_kernel_size")),
        ("gdp.n_qk_heads", _maya_param(kv, pjson, "gdp.n_qk_heads", "ssm.group_count"), gdp.get("n_qk_heads")),
        ("gdp.n_v_heads", _maya_param(kv, pjson, "gdp.n_v_heads", "ssm.time_step_rank"), gdp.get("n_v_heads")),
        ("gdp.qk_head_dim", _maya_param(kv, pjson, "gdp.qk_head_dim", "ssm.state_size"), gdp.get("qk_head_dim")),
        ("gdp.v_head_dim", _maya_param(kv, pjson, "gdp.v_head_dim"), gdp.get("v_head_dim")),
        ("gdp.num_householder", _maya_param(kv, pjson, "gdp.num_householder"), gdp.get("num_householder")),
        ("residual.wide_residual.num_residuals",
         _maya_param(kv, pjson, "residual.wide_residual.num_residuals", "hyper_connection.count"),
         wide.get("num_residuals")),
        ("residual.wide_residual.retention.max_forget",
         _maya_param(kv, pjson, "residual.wide_residual.retention.max_forget"),
         ret.get("max_forget")),
    ]

    bad: list[str] = []
    for label, got, want in checks:
        if want is None or got is None:
            continue
        if isinstance(want, float) or isinstance(got, float):
            ok = np.float32(got) == np.float32(want)
        elif isinstance(want, str):
            ok = str(got).lower() == want.lower()
        else:
            ok = int(got) == int(want)
        if not ok:
            bad.append(f"{label}: GGUF {got!r}, params.json {want!r}")

    renorm = _maya_param(kv, pjson, "moe.renorm_strategy")
    if renorm is not None and str(renorm).upper() != "NORMALIZED_SIGMOID":
        bad.append(f"moe.renorm_strategy: GGUF {renorm!r}, the fork routes with 'NORMALIZED_SIGMOID'")

    lower_want = ((gdp.get("decay") or {}).get("lower_bound"))
    lower_got = _maya_param(kv, pjson, "gdp.decay.lower_bound")
    if lower_got is not None or lower_want is not None:
        if (lower_got is None) != (lower_want is None) or (
            lower_got is not None and np.float32(lower_got) != np.float32(lower_want)
        ):
            bad.append(f"gdp.decay.lower_bound: GGUF {lower_got!r}, params.json {lower_want!r}")
    return bad
