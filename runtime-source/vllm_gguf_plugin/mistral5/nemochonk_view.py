# SPDX-License-Identifier: Apache-2.0
"""Nemochonk GGUFs (upstream llama.cpp's Mistral 5 architecture) as the release checkpoint, read in place.

The public Mistral 5 Nano GGUFs come from upstream's converter (`convert_hf_to_gguf.py`, `NemoChonkModel`) and
`llama-quantize`; m5-forge's `nemochonk.py` repacks a mistral5 file into the same layout.  This view gives a
nemochonk file the release names of the mistral5 view (its map is derived from `gguf_weights.name_map`), so the
mistral5_gguf loader serves it as it serves a mistral5 file, from the file's own bytes: no converted copy, nothing
re-quantized.

  nemochonk, per block                          release (the mistral5 tensor it replaces)
  attn_q, attn_k*, attn_v*, attn_gate           wq, wk, wv, wo_gate                 (attn_qkv_gate rows)
  ssm_alpha, ssm_beta*                          w_decay, w_beta                     (ssm_beta_alpha rows)
  ssm_conv1d [q | k* | v* channels]             q / k / v_conv1d                    (ssm_conv1d)
  ssm_a.weight, attn_output (GDP)               decay.A_log = log(-ssm_a), wo       (ssm_a, ssm_out)
  hc_{attn,ffn}_read, _write, _mix              ..._connection read / write / retention logits      (wr_*)
  hc_moe_read, hc_head_read                     shortcut_moe_reader, wide_residual_readout read logits
  ffn_pre_exp_norm, ffn_latent_down / _up       shortcut_moe_pre_norm, routed_expert_down / up_proj
  * rows in update-major order ([update][head][row], upstream's `_reorder_updates`); the view reads them back in
    the release's head-major order ([head][update][row]): `row_index` for a matrix (its bytes, row by row, and
    the row scale of a scaled type), a gather for the conv channels

Every fused module of the fork (GDP's wqkv_gate and w_decay_beta, the DSA qkv, the indexer's wk_weights_proj) gets
one part per GGUF tensor, each kept in its own type: the mixed-type groups of the public files need no common type.

Values.  Upstream's converter computes, in F32 from the BF16 checkpoint: read = sigmoid(x) (not rounded), write =
2 sigmoid(x), mix = diag(1 - max_forget sigmoid(-x)), ssm_a = -exp(A_log).  The view inverts each in float64 and
snaps the result to BF16 where that BF16 value gives back the stored factor exactly through the same F32 formula:
the checkpoint's own parameter.  Elsewhere (a factor the file stores rounded: the BF16 / F16 mix tensors of some
public files, m5-forge's BF16-rounded read factors) it keeps the float32 inverse, the parameter closest to the
stored factor, as the mistral5 view does.  A factor on or past the edge of its range is served at |logit| = 30:
* on the edge (a mix of exactly 1.0, a read of 1.0 in F32) that gives the stored factor back exactly;
* past it, the factor rounded out of the range the fork can apply: a retention stored below 1 - max_forget (a BF16
  mix of 0.8984375 or an F16 mix of 0.89990234 for max_forget 0.1, in some public files) is served as 1 - max_forget,
  1.6e-3 above the BF16 value (9.8e-5 above the F16 one).  That is closer to the checkpoint's retention (always above
  1 - max_forget) than the file's rounding, but not what llama.cpp applies for the same file.
``stats["snap"]`` counts, per kind, the BF16 and F32 parameters, the factors given back exactly on the edge and the
ones clamped to it, and the largest |factor applied - factor stored|; the loader logs them.

Metadata: the nemochonk.* key-values give the layout (recurrent blocks have head_count_kv 0).  Upstream hard-codes
three Householder updates, 64-wide value heads and the relu^2 clamp 16, and stores no max_forget: the fork's value
(params.json) inverts the mix.  `hparam_mismatches` compares the key-values with a release params.json and with the
fork's fixed routing (sigmoid gating, top-k weights renormalized).
"""

from __future__ import annotations

import math
import re

import numpy as np
import torch

from . import gguf_weights as gw

ARCH = "nemochonk"
HOUSEHOLDER = 3                 # hard-coded upstream (llama.cpp's nemochonk graph and converter)
VALUE_HEAD = 64
RELU2_CLAMP = 16.0
LOGIT_BOUND = 30.0              # |logit| of a factor stored on the edge of its range: sigmoid(30) is 1.0 in F32
RANGE_SLACK = 0.05              # how far rounding may push a stored factor past its range before the file is refused
SNAPPED = ("hc_read", "hc_write", "hc_mix", "a_log")
SNAP_COUNTS = ("bf16", "f32", "edge", "clamped")        # stats["snap"][kind], with "max_delta" (`snapped`)
GATING_SIGMOID = 2              # llama.cpp LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID (gguf-py ExpertGatingFuncType)
# the fork's MoE routing, whatever params.json says (nvidia/moe.py): sigmoid scores, top-k weights always renormalized
FORK_ROUTING = {f"{ARCH}.expert_gating_func": GATING_SIGMOID, f"{ARCH}.expert_weights_norm": True}

# per-block mistral5 tensor -> its nemochonk name, entry unchanged (m5-forge nemochonk.RENAME)
RENAME = {"ssm_a": "ssm_a.weight", "ssm_out.weight": "attn_output.weight",
          "moe_shortcut_norm.weight": "ffn_pre_exp_norm.weight", "ffn_routed_down.weight": "ffn_latent_down.weight",
          "ffn_routed_up.weight": "ffn_latent_up.weight"}
CONN = {"wr_attn.weight": "attn", "wr_ffn.weight": "ffn"}
READS = {"wr_moe_read.weight": "hc_moe_read.weight", "output_wr_read.weight": "hc_head_read.weight"}


# ---- layout ----------------------------------------------------------------------------------------------------
def layout_from_kv(kv: dict, max_forget: float = gw.RELEASE_MAX_FORGET) -> gw.Layout:
    a = ARCH
    n = int(kv[f"{a}.block_count"])

    def per_block(key, default=0):
        v = kv.get(key, default)
        out = tuple(int(x) for x in v) if isinstance(v, (list, tuple)) else (int(v),) * n
        if len(out) != n:
            raise ValueError(f"{key}: {len(out)} values for {n} blocks")
        return out

    recurrent = tuple(h == 0 for h in per_block(f"{a}.attention.head_count_kv"))
    H = int(kv[f"{a}.ssm.time_step_rank"])
    if int(kv.get(f"{a}.ssm.group_count", H)) != H:
        raise ValueError("GDP needs as many qk heads as value heads")
    inner = int(kv[f"{a}.ssm.inner_size"])
    if inner % H:
        raise ValueError(f"ssm.inner_size {inner} is not a multiple of {H} heads")
    lay = gw.Layout(recurrent, per_block(f"{a}.feed_forward_length"), per_block(f"{a}.expert_feed_forward_length"),
                    int(kv[f"{a}.expert_count"]), H, int(kv[f"{a}.ssm.state_size"]), inner // H, HOUSEHOLDER,
                    float(max_forget))
    return gw.Layout(**{**lay.__dict__, "sublayers": gw._sublayers([lay.ffn_kind(b) for b in range(n)])})


def head_major(rows: int, heads: int, updates: int) -> np.ndarray:
    """Release row i (head-major, [head][update][row]) is nemochonk row index[i] (update-major): the inverse of
    upstream's `_reorder_updates` (m5-forge `nemochonk.update_major`)."""
    if rows % (heads * updates):
        raise ValueError(f"{rows} rows do not split into {heads} heads x {updates} updates")
    return np.arange(rows).reshape(updates, heads, -1).transpose(1, 0, 2).reshape(-1)


def name_map(lay: gw.Layout) -> dict[str, tuple]:
    """nemochonk tensor -> entry, from the mistral5 view's map: its 'copy', 'split' and 'experts' entries, and
    ('rows', name, index): a matrix whose release row i is GGUF row index[i];
    ('split', [(name, rows), ...], index): channels gathered by index, then split;
    ('hc_read' | 'hc_write' | 'hc_mix' | 'a_log', name): a stored factor and its snapped inverse."""
    H, hh = lay.gdp_heads, lay.gdp_hh
    qd, kd, vd, _ = lay.gdp_rows
    out: dict[str, tuple] = {}
    for gname, entry in gw.name_map(lay).items():
        m = re.match(r"(blk\.\d+\.)(.+)$", gname)
        pre, rest = (m.group(1), m.group(2)) if m else ("", gname)
        kind = entry[0]
        if rest == "attn_qkv_gate.weight":
            (q, _), (k, _), (v, _), (g, _) = entry[1]
            out[pre + "attn_q.weight"] = ("copy", q)
            out[pre + "attn_k.weight"] = ("rows", k, head_major(kd, H, hh))
            out[pre + "attn_v.weight"] = ("rows", v, head_major(vd, H, hh))
            out[pre + "attn_gate.weight"] = ("copy", g)
        elif rest == "ssm_beta_alpha.weight":
            (decay, _), (beta, _) = entry[1]
            out[pre + "ssm_alpha.weight"] = ("copy", decay)
            out[pre + "ssm_beta.weight"] = ("rows", beta, head_major(H * hh, H, hh))
        elif rest == "ssm_conv1d.weight":
            index = np.concatenate([np.arange(qd), qd + head_major(kd, H, hh), qd + kd + head_major(vd, H, hh)])
            out[gname] = ("split", entry[1], index)
        elif kind == "conn":
            read, write, retention = gw.conn_names(entry[1])
            part = CONN[rest]
            out[f"{pre}hc_{part}_read.weight"] = ("hc_read", read)
            out[f"{pre}hc_{part}_write.weight"] = ("hc_write", write)
            out[f"{pre}hc_{part}_mix.weight"] = ("hc_mix", retention)
        elif kind == "conn_read":
            out[pre + READS[rest]] = ("hc_read", entry[1])
        elif kind == "neg_log":
            out[pre + RENAME.get(rest, rest)] = ("a_log", entry[1])
        else:
            out[pre + RENAME.get(rest, rest)] = entry
    return out


# ---- values ----------------------------------------------------------------------------------------------------
def forward(kind: str, x: torch.Tensor, max_forget: float) -> torch.Tensor:
    """The converter's F32 factor of a parameter (upstream `NemoChonkModel.modify_tensors`, m5-forge
    `convert.conn_factors` / `dense_value`); hc_mix: the diagonal."""
    x = x.float()
    if kind == "hc_read":
        return torch.sigmoid(x)
    if kind == "hc_write":
        return 2 * torch.sigmoid(x)
    if kind == "hc_mix":
        return 1 - max_forget * torch.sigmoid(-x)
    if kind == "a_log":
        return -torch.exp(x)
    raise ValueError(kind)


def inverse(kind: str, factor: torch.Tensor, max_forget: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(float64 parameter, saturated mask) of stored factors (the mistral5 view's float64 formulas, with max_forget
    in F32 as the F32 formula applies it); a factor on or just past the edge of its range (rounding) saturates at
    |logit| = LOGIT_BOUND, one far outside is refused."""
    v = factor.double()
    if kind == "a_log":
        if not bool(torch.isfinite(v).all()) or bool((v >= 0).any()):
            raise ValueError("ssm_a must be finite and negative")
        return torch.log(-v), torch.zeros_like(v, dtype=torch.bool)
    mf = float(np.float32(max_forget))
    p = {"hc_read": v, "hc_write": v / 2, "hc_mix": (1 - v) / mf}[kind]
    if not bool(torch.isfinite(p).all()) or bool(((p < -RANGE_SLACK) | (p > 1 + RANGE_SLACK)).any()):
        raise ValueError(f"{kind}: stored factors outside their range (max_forget {max_forget})")
    lo = 1.0 / (1.0 + math.exp(LOGIT_BOUND))
    saturated = (p < lo) | (p > 1 - lo)
    p = p.clamp(lo, 1 - lo)
    x = torch.log(p) - torch.log1p(-p)
    return (-x if kind == "hc_mix" else x), saturated


def snapped(kind: str, factor: torch.Tensor, max_forget: float, stats: dict | None = None) -> torch.Tensor:
    """The float32 parameter of stored factors: the BF16 inverse where `forward` gives the factor back exactly,
    else the float32 inverse; a factor on or past the edge of its range at |logit| = LOGIT_BOUND.  ``stats[kind]``
    counts them (``SNAP_COUNTS``: bf16, f32, and on the edge: given back exactly, or clamped from past it) and keeps
    the largest |forward(parameter) - factor| (``max_delta``)."""
    stored = factor.float()
    x, saturated = inverse(kind, stored, max_forget)
    b = x.to(torch.bfloat16).float()
    exact = forward(kind, b, max_forget) == stored
    out = torch.where(exact, b, x.float())
    if stats is not None:
        delta = (forward(kind, out, max_forget) - stored).abs()
        c = stats.setdefault(kind, {**dict.fromkeys(SNAP_COUNTS, 0), "max_delta": 0.0})
        c["bf16"] += int((exact & ~saturated).sum())
        c["f32"] += int((~exact & ~saturated).sum())
        c["edge"] += int((saturated & (delta == 0)).sum())
        c["clamped"] += int((saturated & (delta != 0)).sum())
        c["max_delta"] = max(c["max_delta"], float(delta.max()) if delta.numel() else 0.0)
    return out


def mix_diagonal(mix: torch.Tensor) -> torch.Tensor:
    """The retention factors of an hc mix matrix (upstream stores diag(retain)); refuses any stream mixing."""
    if mix.dim() != 2 or mix.shape[0] != mix.shape[1]:
        raise ValueError(f"hc mix: square matrix expected, got {tuple(mix.shape)}")
    d = torch.diagonal(mix)
    if bool((mix - torch.diag(d)).abs().max() > 0):
        raise ValueError("hc mix has off-diagonal terms: the fork's retention is per stream")
    return d


def transform(entry: tuple, value: torch.Tensor, lay: gw.Layout, stats: dict | None = None
              ) -> list[tuple[str, torch.Tensor]]:
    """Release (name, value) pairs of one nemochonk tensor (value: float32, torch order)."""
    kind = entry[0]
    if kind == "rows":
        return [(entry[1], value[torch.from_numpy(entry[2])])]
    if kind == "split" and len(entry) == 3:
        return gw.transform(entry[:2], value[torch.from_numpy(entry[2])], lay)
    if kind in SNAPPED:
        if kind == "hc_mix":
            value = mix_diagonal(value)
        return [(entry[1], snapped(kind, value.reshape(-1), lay.max_forget, stats))]
    return gw.transform(entry, value, lay)


def release_names(entry: tuple, n_experts: int) -> list[str]:
    kind = entry[0]
    if kind == "rows" or kind in SNAPPED:
        return [entry[1]]
    return gw.release_names(entry[:2] if kind == "split" else entry, n_experts)


# ---- the view ----------------------------------------------------------------------------------------------------
class NemochonkRelease(gw.GGUFRelease):
    """``gguf_weights.GGUFRelease`` of a nemochonk GGUF (a path, a split GGUF's part, or a reader).  Every tensor of
    the file is used, except blocks past ``block_count`` (an MTP drafter, not served): ``skipped``."""

    ARCH = ARCH

    def __init__(self, path_or_reader, max_forget: float = gw.RELEASE_MAX_FORGET):
        self.max_forget = float(max_forget)
        self.stats: dict = {"snap": {}}
        super().__init__(path_or_reader)
        from .linear import SCALED

        used = set(self.entries)
        for gname in list(used):
            t = self.tensors.get(gname)
            if t is not None and int(t.tensor_type) in SCALED:
                scale = gname.rsplit(".", 1)[0] + ".scale"
                if scale not in self.tensors:
                    raise KeyError(f"{gname}: type {int(t.tensor_type)} needs its row scale {scale}")
                used.add(scale)
        self.skipped = []
        n = self.layout.n_blocks
        for name in self.tensors:
            if name in used:
                continue
            m = re.match(r"blk\.(\d+)\.", name)
            if m is not None and int(m.group(1)) >= n:
                self.skipped.append(name)
                continue
            raise KeyError(f"{name}: no release tensor for it (a nemochonk tensor this view does not know)")

    def _layout(self) -> gw.Layout:
        return layout_from_kv(self.kv, self.max_forget)

    def _name_map(self) -> dict[str, tuple]:
        return name_map(self.layout)

    def release_names_of(self, gname: str) -> list[str]:
        return release_names(self.entries[gname], self.layout.n_experts)

    def transform_of(self, gname: str, value: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        return transform(self.entries[gname], value, self.layout, self.stats["snap"])

    def matmul_rows(self, gname: str) -> list[int] | None:
        entry = self.entries[gname]
        if entry[0] == "rows":
            return [len(entry[2])]
        if entry[0] == "split":
            return None                     # the conv filter: a float parameter, never linear rows
        return super().matmul_rows(gname)

    def row_index(self, gname: str) -> np.ndarray | None:
        entry = self.entries[gname]
        return entry[2] if entry[0] == "rows" else None


# ---- metadata against a release params.json ----------------------------------------------------------------------
def _blocks(pattern: str) -> list[tuple[str, str]]:
    """(mixer, ffn) symbols per block of a hybrid layer pattern ('M' GDP, '*' DSA; '-' dense, 'E' MoE, '' none)."""
    out: list[list[str]] = []
    for c in pattern:
        if c in "M*":
            out.append([c, ""])
        elif c in "-E" and out and not out[-1][1]:
            out[-1][1] = c
        else:
            raise ValueError(f"layer pattern {pattern!r}: unexpected {c!r}")
    return [(m, f) for m, f in out]


def expected_hparams(params: dict) -> dict:
    """The nemochonk.* key-values a release params.json implies (the keys upstream's converter writes and its graph
    reads), and the upstream constants as ``fixed.*``."""
    a = ARCH
    blocks = _blocks(params["hybrid_layer_pattern"])
    moe, dsa, gdp = params.get("moe") or {}, params.get("dsa") or {}, params.get("gdp") or {}
    wide = ((params.get("residual") or {}).get("wide_residual") or {})
    hp = {
        f"{a}.block_count": len(blocks),
        f"{a}.embedding_length": params.get("dim"),
        f"{a}.vocab_size": params.get("vocab_size"),
        f"{a}.feed_forward_length": [params.get("hidden_dim") if f == "-" else 0 for _, f in blocks],
        f"{a}.expert_feed_forward_length": [moe.get("expert_hidden_dim") if f == "E" else 0 for _, f in blocks],
        f"{a}.attention.head_count_kv": [0 if m == "M" else params.get("n_kv_heads") for m, _ in blocks],
        f"{a}.attention.head_count": params.get("n_heads"),
        f"{a}.attention.key_length": params.get("head_dim"),
        f"{a}.attention.value_length": params.get("head_dim"),
        f"{a}.attention.layer_norm_rms_epsilon": params.get("norm_eps"),
        f"{a}.expert_count": moe.get("num_experts"),
        f"{a}.expert_used_count": moe.get("num_experts_per_tok"),
        f"{a}.expert_shared_count": moe.get("num_shared_experts"),
        f"{a}.expert_weights_scale": moe.get("routed_scale"),
        f"{a}.moe_latent_size": moe.get("expert_latent_dim"),
        f"{a}.router_bias_space": moe.get("router_bias_space"),
        f"{a}.attention.indexer.head_count": dsa.get("n_heads"),
        f"{a}.attention.indexer.key_length": dsa.get("head_dim"),
        f"{a}.attention.indexer.top_k": dsa.get("topk"),
        f"{a}.attention.layer_norm_epsilon": dsa.get("norm_eps"),
        f"{a}.ssm.conv_kernel": gdp.get("conv_kernel_size"),
        f"{a}.ssm.state_size": gdp.get("qk_head_dim"),
        f"{a}.ssm.group_count": gdp.get("n_qk_heads"),
        f"{a}.ssm.time_step_rank": gdp.get("n_v_heads"),
        f"{a}.ssm.inner_size": (gdp["n_v_heads"] * gdp["v_head_dim"]) if "n_v_heads" in gdp and "v_head_dim" in gdp
        else None,
        f"{a}.hyper_connection.count": wide.get("num_residuals"),
        "fixed.householder_count": gdp.get("num_householder"),
        "fixed.value_head": gdp.get("v_head_dim"),
        "fixed.relu2_clamp": params.get("squared_relu_tanh_clamp_scale"),
    }
    return {k: v for k, v in hp.items() if v is not None}


def hparam_mismatches(kv: dict, params: dict) -> list[str]:
    """Keys where a nemochonk file disagrees with a release params.json, or with the fork's fixed MoE routing
    (``FORK_ROUTING``, keys the file must have: llama.cpp requires them); floats compared in F32, as stored.  Another
    key the file lacks is not compared.  ``ssm.decay_min`` (upstream clamps the GDP log decay at it when it is below
    0) must match ``gdp.decay.lower_bound``.  A mismatch: a GGUF of another model, or a params.json the fork cannot
    serve it with."""
    fixed = {"fixed.householder_count": HOUSEHOLDER, "fixed.value_head": VALUE_HEAD, "fixed.relu2_clamp": RELU2_CLAMP}
    bad = []
    lower = ((params.get("gdp") or {}).get("decay") or {}).get("lower_bound")
    dmin = kv.get(f"{ARCH}.ssm.decay_min")
    clamp = None if dmin is None or float(dmin) >= 0 else float(dmin)
    if (clamp is None) != (lower is None) or (clamp is not None and np.float32(clamp) != np.float32(lower)):
        bad.append(f"{ARCH}.ssm.decay_min: GGUF {dmin!r}, params.json gdp.decay.lower_bound {lower!r}")
    for k, want in {**expected_hparams(params), **FORK_ROUTING}.items():
        got = fixed[k] if k in fixed else kv.get(k)
        if got is None:
            if k in FORK_ROUTING:
                bad.append(f"{k}: missing from the GGUF, the fork routes with {want!r}")
            continue
        if isinstance(want, list):
            ok = isinstance(got, (list, tuple)) and [int(x) for x in got] == [int(x) for x in want]
        elif isinstance(want, float) or isinstance(got, float):
            ok = np.float32(got) == np.float32(want)
        elif isinstance(want, str):
            ok = str(got).lower() == want.lower()
        else:
            ok = int(got) == int(want)
        if not ok:
            bad.append(f"{k}: GGUF {got!r}, {'the fork routes with' if k in FORK_ROUTING else 'params.json'} {want!r}")
    return bad
