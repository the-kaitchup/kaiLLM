# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 nemochonk GGUFs (upstream llama.cpp's layout: the public GGUFs) on CPU: the in-place nemochonk view
against the mistral5 view, the factor inverses, the token_embd decode, split GGUFs and the load plan of every
public file.

    PYTHONPATH=runtime-source:runtime-source/gguf-reader python -m pytest tests/test_mistral5_public_gguf_cpu.py

The view-against-view tests write a tiny model in both layouts with m5-forge (`m5forge` on PYTHONPATH; skipped
without it).  The kernel-route checks need vLLM and the kaiLLM kernel modules (their type tables; no GPU is used).
KAILLM_M5_NEMOCHONK_HEADERS=<path>[:<path>...] adds nemochonk files read from their first megabytes (a header
copy) to the load-plan check.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader")]

import gguf  # noqa: E402
from gguf.quants import dequantize as gguf_dequantize  # noqa: E402

from vllm_gguf_plugin.mistral5 import gguf_weights as gw  # noqa: E402
from vllm_gguf_plugin.mistral5 import nemochonk_view as nv  # noqa: E402

T = gguf.GGMLQuantizationType
FIXTURE = json.loads((ROOT / "tests/data/mistral5_public_ggufs.json").read_text())


# ---- helpers -------------------------------------------------------------------------------------------------------
class Field:
    def __init__(self, value):
        self.value = value

    def contents(self):
        return self.value


def expand(patterns) -> dict[str, list[int]]:
    """[[pattern, dims, indices], ...] (or [[pattern, indices]]) -> {name: dims}."""
    out = {}
    for row in patterns:
        pattern, idx = row[0], row[-1]
        dims = row[1] if len(row) == 3 else []
        for name in ([pattern.format(i) for i in idx] if "{}" in pattern else [pattern]):
            out[name] = dims
    return out


def table_reader(kv: dict, tensors: list[tuple[str, str, list[int]]]):
    """A header-only reader (``fields``, ``tensors`` without data) from key-values and (name, type, dims)."""
    return SimpleNamespace(fields={k: Field(v) for k, v in kv.items()},
                           tensors=[SimpleNamespace(name=n, tensor_type=T[t], shape=np.array(d, dtype=np.int64),
                                                    data=None) for n, t, d in tensors])


def public_reader(fid: str):
    """A public file's header: its tensors with the dims as stored (llama.cpp pads most to 4 with 1s)."""
    dims = expand(FIXTURE["tensors"])
    names = sorted(dims)
    letters, ranks = FIXTURE["types"][fid], FIXTURE["ranks"][fid]
    assert len(letters) == len(ranks) == len(names)
    types = [FIXTURE["type_names"][ord(c) - 65] for c in letters]
    return table_reader(FIXTURE["kv"], [(n, t, dims[n] + [1] * (int(r) - len(dims[n])))
                                        for n, t, r in zip(names, types, ranks)])


def release_names() -> set[str]:
    names = set(expand(FIXTURE["release_names"]))
    for layer in FIXTURE["release_expert_layers"]:
        names |= {f"layers.{layer}.experts.{e}.{w}.weight" for e in range(FIXTURE["release_experts"])
                  for w in ("w1", "w2")}
    return names


def expected_shape(name: str, p: dict) -> tuple[int, ...]:
    """The release checkpoint's shape of a text-model tensor, from params.json."""
    dim, S = p["dim"], p["residual"]["wide_residual"]["num_residuals"]
    g, d, m = p["gdp"], p["dsa"], p["moe"]
    H, K, Vh, r, ck = g["n_v_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
    E, F, L, sh = m["num_experts"], m["expert_hidden_dim"], m["expert_latent_dim"], m["num_shared_experts"]
    nh, hd, nkv = p["n_heads"], p["head_dim"], p["n_kv_heads"]
    top = {"tok_embeddings.weight": (p["vocab_size"], dim), "output.weight": (p["vocab_size"], dim),
           "norm.weight": (dim,), "wide_residual_readout.read_logit": (S,)}
    if name in top:
        return top[name]
    sub, rest = re.match(r"layers\.(\d+)\.(.+)$", name).groups()
    gdp = p["hybrid_layer_pattern"][int(sub)] == "M"
    if rest.endswith(("read_logit", "write_logit", "retention_logit")):
        return (S,)
    ex = re.match(r"experts\.\d+\.(w[12])\.weight$", rest)
    if ex:
        return (F, L) if ex.group(1) == "w1" else (L, F)
    return {
        "attention_norm.weight": (dim,), "ffn_norm.weight": (dim,),
        "attention.wq.weight": (H * K, dim) if gdp else (nh * hd, dim),
        "attention.wk.weight": (H * r * K, dim) if gdp else (nkv * hd, dim),
        "attention.wv.weight": (H * r * Vh, dim) if gdp else (nkv * hd, dim),
        "attention.wo.weight": (dim, H * Vh) if gdp else (dim, nh * hd),
        "attention.wo_gate.weight": (H * Vh, dim), "attention.w_decay.weight": (H, dim),
        "attention.w_beta.weight": (H * r, dim), "attention.q_conv1d.weight": (H * K, ck),
        "attention.k_conv1d.weight": (H * r * K, ck), "attention.v_conv1d.weight": (H * r * Vh, ck),
        "attention.decay.A_log": (H,), "attention.decay.dt_bias": (H,), "attention.o_norm.weight": (H * Vh,),
        "attention.indexer.wq_b.weight": (d["n_heads"] * d["head_dim"], dim),
        "attention.indexer.wk.weight": (d["head_dim"], dim),
        "attention.indexer.weights_proj.weight": (d["n_heads"], dim),
        "attention.indexer.q_input_norm.weight": (dim,), "attention.indexer.q_input_norm.bias": (dim,),
        "attention.indexer.k_norm.weight": (d["head_dim"],), "attention.indexer.k_norm.bias": (d["head_dim"],),
        "ffn.ffn.w1.weight": (p["hidden_dim"], dim), "ffn.ffn.w2.weight": (dim, p["hidden_dim"]),
        "gate.weight": (E, dim), "router_biases": (E,), "routed_expert_down_proj.weight": (L, dim),
        "routed_expert_up_proj.weight": (dim, L), "routed_expert_norm.weight": (L,),
        "shortcut_moe_pre_norm.weight": (dim,),
        "shared_experts.w1.weight": (F * sh, dim), "shared_experts.w2.weight": (dim, F * sh),
    }[rest]


def release_shapes(view, gname: str) -> dict[str, tuple[int, ...]]:
    """The release shapes GGUF tensor ``gname`` gives, from its GGUF dims and the view's entry."""
    t = view.tensors[gname]
    shape = tuple(reversed(gw.ggml_ne(t)))
    entry = view.entries[gname]
    names = view.release_names_of(gname)
    kind = entry[0]
    if kind == "experts":
        return {n: shape[1:] for n in names}
    if kind == "split":
        assert sum(r for _, r in entry[1]) == shape[0], gname
        return {n: (r, *shape[1:]) for n, r in entry[1]}
    if kind == "hc_mix":
        assert len(shape) == 2 and shape[0] == shape[1], gname
        return {names[0]: shape[:1]}
    return {names[0]: shape}


def role(view, gname: str) -> str:
    entry = view.entries[gname]
    if entry[0] == "experts":
        return "experts"
    if gname == "token_embd.weight":
        return "embedding"
    if gname == "output.weight":
        return "head"
    if view.release_names_of(gname)[0].endswith(".gate.weight"):
        return "router"
    if view.matmul_rows(gname) is not None and len(gw.ggml_ne(view.tensors[gname])) == 2:   # 4 dims as stored
        return "linear"
    return "float"


def check_plan(view, params: dict, routes: dict | None) -> dict:
    """Every GGUF tensor of a view placed (role, kernel path), its release shapes those of params.json; returns
    {role: {type: path}}."""
    plan: dict = {}
    for gname in view.entries:
        rl, typ = role(view, gname), view.gguf_type(gname)
        for name, shape in release_shapes(view, gname).items():
            assert shape == expected_shape(name, params), (gname, name, shape)
        if rl in ("linear", "head", "router"):
            assert sum(view.matmul_rows(gname) or [0]) == int(view.tensors[gname].shape[1]) or rl != "linear", gname
            path = None if routes is None else routes["linear"](typ, int(view.tensors[gname].shape[0]))
        elif rl == "experts":
            path = None if routes is None else routes["experts"](typ, int(view.tensors[gname].shape[0]))
        else:                                            # floats and token_embd: gguf-py on the CPU
            path = "cpu-float" if typ in ("F32", "F16", "BF16") else "cpu-dequant"
            if typ not in ("F32", "F16", "BF16"):
                assert T[typ] in gguf.quants._type_traits, (gname, typ)
        assert routes is None or path is not None, (gname, rl, typ)
        plan.setdefault(rl, {})[typ] = path
    return plan


@pytest.fixture(scope="module")
def routes():
    """GPU kernel path of a linear / expert type (kaiLLM's type tables; vLLM imported, no GPU used)."""
    pytest.importorskip("vllm.logger")
    from vllm_gguf_plugin.inkling import iq_cuda
    from vllm_gguf_plugin.mistral5 import linear

    kt = linear.kernel_types()

    def linear_path(typ: str, cols: int):
        q = int(T[typ])
        if q not in kt:
            return None
        bs = gguf.GGML_QUANT_SIZES[T[typ]][0]
        if cols % bs:
            return None
        if q in linear.FLOAT_DTYPES:
            return "float-gemm"
        return "+".join(linear.paths(q))

    def expert_path(typ: str, cols: int):
        q = int(T[typ])
        return "gguf-moe-cuda" if iq_cuda.can_run_gguf_moe_cuda(q, cols) else None

    return {"linear": linear_path, "experts": expert_path}


# ---- T2: the public files' load plans --------------------------------------------------------------------------------
@pytest.mark.parametrize("fid", sorted(FIXTURE["types"]))
def test_public_file_has_a_complete_load_plan(fid):
    view = gw.open_release(public_reader(fid))
    assert isinstance(view, nv.NemochonkRelease)
    assert {len(t.shape) for t in view.tensors.values()} >= {4}                 # as llama.cpp stores them
    assert set(view.entries) == set(view.tensors) and not view.skipped        # every tensor of the file is used
    assert set(view.names()) == release_names()                               # every release tensor is produced
    assert nv.hparam_mismatches(view.kv, FIXTURE["params"]) == []
    check_plan(view, FIXTURE["params"], None)


def test_public_files_route_every_type_to_a_kaillm_kernel(routes):
    seen: dict = {}
    for fid in sorted(FIXTURE["types"]):
        for rl, types in check_plan(gw.open_release(public_reader(fid)), FIXTURE["params"], routes).items():
            seen.setdefault(rl, {}).update(types)
    assert set(seen) == {"linear", "head", "router", "experts", "float", "embedding"}
    assert set(seen["experts"]) == {"IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "Q2_K", "Q3_K", "Q4_K",
                                    "MXFP4"}
    assert set(seen["experts"].values()) == {"gguf-moe-cuda"}
    # every matmul type (check_plan: each tensor on a kaiLLM linear kernel path)
    assert set(seen["linear"]) == {"BF16", "F32", "IQ1_S", "IQ2_XXS", "IQ4_XS", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}
    assert set(seen["head"]) == {"BF16", "Q5_K", "Q6_K", "Q8_0"} and set(seen["router"]) == {"F32"}
    assert set(seen["float"]) == {"BF16", "F16", "F32"}         # norms, conv, factors, biases: no quantized type
    assert set(seen["embedding"]) == {"Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16"}


def test_public_split_files_pass_the_split_check():
    for fid, parts in FIXTURE["splits"].items():
        names = [[f"t{i}.{j}" for j in range(p["tensors"])] for i, p in enumerate(parts)]
        kvs = [{k: v for k, v in p.items() if k.startswith("split.")} for p in parts]
        gw.check_split(kvs, names)
        bad = [dict(kv, **{"split.count": 3}) for kv in kvs]
        with pytest.raises(ValueError):
            gw.check_split(bad, names)
        with pytest.raises(ValueError):
            gw.check_split(kvs[::-1], names[::-1])


def test_hparam_mismatch_is_reported():
    kv = dict(FIXTURE["kv"])
    kv["nemochonk.expert_used_count"] = 8
    kv["nemochonk.attention.head_count_kv"] = [1] + list(kv["nemochonk.attention.head_count_kv"][1:])
    bad = nv.hparam_mismatches(kv, FIXTURE["params"])
    assert len(bad) == 2 and "expert_used_count" in bad[0] + bad[1]
    p = json.loads(json.dumps(FIXTURE["params"]))
    p["gdp"]["num_householder"] = 4                    # upstream hard-codes 3
    assert any("householder" in b for b in nv.hparam_mismatches(FIXTURE["kv"], p))


@pytest.mark.parametrize("change, key", [
    ({"nemochonk.expert_gating_func": 1}, "expert_gating_func"),        # softmax: the fork routes with sigmoid
    ({"nemochonk.expert_gating_func": None}, "expert_gating_func"),     # llama.cpp requires it
    ({"nemochonk.expert_weights_norm": False}, "expert_weights_norm"),  # the fork always renormalizes the top k
    ({"nemochonk.expert_weights_norm": None}, "expert_weights_norm"),
    ({"nemochonk.ssm.decay_min": -5.0}, "decay_min"),                   # upstream clamps the decay, Nano does not
])
def test_routing_and_decay_mismatches_are_reported(change, key):
    assert FIXTURE["kv"]["nemochonk.expert_gating_func"] == nv.GATING_SIGMOID
    kv = {k: v for k, v in {**FIXTURE["kv"], **change}.items() if v is not None}
    bad = nv.hparam_mismatches(kv, FIXTURE["params"])
    assert len(bad) == 1 and key in bad[0], bad


def test_decay_bound_is_compared_with_the_release():
    p = json.loads(json.dumps(FIXTURE["params"]))
    p["gdp"]["decay"] = {"activation": "softplus", "lower_bound": -5.0}
    assert nv.hparam_mismatches({**FIXTURE["kv"], "nemochonk.ssm.decay_min": -5.0}, p) == []
    assert len(nv.hparam_mismatches(FIXTURE["kv"], p)) == 1                         # the GGUF does not clamp
    assert len(nv.hparam_mismatches({**FIXTURE["kv"], "nemochonk.ssm.decay_min": -4.0}, p)) == 1
    assert nv.hparam_mismatches({**FIXTURE["kv"], "nemochonk.ssm.decay_min": 0.0}, FIXTURE["params"]) == []


def read_header(path: Path, limit: int = 256 << 20):
    """(key-values, [(name, type, dims)]) of a GGUF from its first bytes (no tensor data needed)."""
    buf = memoryview(open(path, "rb").read(limit))
    o = 0
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def u(f):
        nonlocal o
        v = struct.unpack_from(f, buf, o)[0]
        o += struct.calcsize(f)
        return v

    def s():
        n = u("<Q")
        nonlocal o
        v = bytes(buf[o:o + n]).decode("utf-8")
        o += n
        return v

    def value(t):
        if t == 8:
            return s()
        if t == 9:
            at, n = u("<I"), u("<Q")
            return [value(at) for _ in range(n)] if n < 100_000 else [value(at) for _ in range(n)][:0]
        return u(fmt[t])

    assert bytes(buf[:4]) == b"GGUF"
    o = 4
    _, nt, nkv = u("<I"), u("<Q"), u("<Q")
    kv = {}
    for _ in range(nkv):
        k = s()
        kv[k] = value(u("<I"))
    tensors = []
    for _ in range(nt):
        name = s()
        dims = [u("<Q") for _ in range(u("<I"))]
        typ = u("<I")
        u("<Q")
        tensors.append((name, T(typ).name, dims))
    return kv, tensors


HEADERS = [Path(p) for p in os.environ.get("KAILLM_M5_NEMOCHONK_HEADERS", "").split(":") if p]


@pytest.mark.skipif(not HEADERS, reason="KAILLM_M5_NEMOCHONK_HEADERS unset")
@pytest.mark.parametrize("path", HEADERS, ids=[p.name for p in HEADERS])
def test_nemochonk_header_has_a_complete_load_plan(path, routes):
    kv, tensors = read_header(path)
    view = gw.open_release(table_reader(kv, tensors), max_forget=0.1)
    assert isinstance(view, nv.NemochonkRelease) and not view.skipped
    assert set(view.names()) == release_names()
    assert nv.hparam_mismatches(view.kv, FIXTURE["params"]) == []
    plan = check_plan(view, FIXTURE["params"], routes)
    print(path.name, json.dumps(plan, sort_keys=True))


# ---- the factor inverses ---------------------------------------------------------------------------------------------
def upstream_factor(kind: str, x: torch.Tensor, max_forget: float) -> torch.Tensor:
    """Upstream's converter (`NemoChonkModel.modify_tensors`): the BF16 checkpoint upcast to F32, then the factor."""
    x = x.float()
    return {"hc_read": lambda: torch.sigmoid(x), "hc_write": lambda: 2 * torch.sigmoid(x),
            "hc_mix": lambda: torch.diag(1 - max_forget * torch.sigmoid(-x)), "a_log": lambda: -torch.exp(x)}[kind]()


@pytest.mark.parametrize("kind", nv.SNAPPED)
def test_snap_gives_back_the_checkpoint_parameters(kind):
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(4096, generator=g) * (0.5 if kind == "a_log" else 3)).to(torch.bfloat16)
    if kind == "hc_mix":
        x = torch.cat([x, torch.tensor([7.0, 12.0, -6.0], dtype=torch.bfloat16)])
    stats: dict = {}
    (name, got), = nv.transform((kind, "p"), upstream_factor(kind, x, 0.1), gw.Layout((), (), (), 0, 1, 1, 1, 1, 0.1),
                                stats)
    assert got.dtype == torch.float32 and torch.equal(got, x.float())
    assert stats[kind] == {"bf16": x.numel(), "f32": 0, "edge": 0, "clamped": 0, "max_delta": 0.0}


def test_rounded_factors_keep_the_file_value():
    """A mix stored in BF16 (some public files): no BF16 parameter gives it back, the float32 inverse does; a
    retention rounded to 1.0 sits on the edge and still gives 1.0; a factor far outside its range is refused."""
    g = torch.Generator().manual_seed(4)
    x = torch.randn(2048, generator=g).to(torch.bfloat16)
    x = torch.cat([x, torch.tensor([4.6, 9.0, 20.0], dtype=torch.bfloat16)])    # 1 - 0.1 sigmoid(-x) -> BF16 1.0
    mix = upstream_factor("hc_mix", x, 0.1).to(torch.bfloat16).float()
    stats: dict = {}
    got = nv.snapped("hc_mix", torch.diagonal(mix), 0.1, stats)
    assert bool(torch.isfinite(got).all()) and float(got.abs().max()) <= nv.LOGIT_BOUND
    back = nv.forward("hc_mix", got, 0.1)
    stored = torch.diagonal(mix)
    assert float((back - stored).abs().max()) <= 2 ** -23 and stats["hc_mix"]["max_delta"] <= 2 ** -23
    assert bool((back[stored == 1.0] == 1.0).all()) and stats["hc_mix"]["edge"] >= 3
    assert stats["hc_mix"]["clamped"] == 0 and sum(stats["hc_mix"][k] for k in nv.SNAP_COUNTS) == stored.numel()
    read = torch.sigmoid(x.float()).to(torch.bfloat16).float()                  # m5-forge's rounded read factor
    r = nv.snapped("hc_read", read, 0.1)
    assert torch.equal(torch.sigmoid(r).to(torch.bfloat16).float(), read)       # what the fork applies
    with pytest.raises(ValueError):
        nv.snapped("hc_write", torch.tensor([2.5]), 0.1)
    with pytest.raises(ValueError):
        nv.snapped("a_log", torch.tensor([0.0]), 0.1)
    with pytest.raises(ValueError):
        nv.mix_diagonal(torch.tensor([[1.0, 0.1], [0.0, 1.0]]))


def test_retention_rounded_past_the_edge_is_clamped_and_counted():
    """A retention rounded below 1 - max_forget (the BF16 0.8984375 and F16 0.89990234375 mixes of some public
    files) is served as 1 - max_forget, counted as clamped with its deviation, apart from a mix of 1.0 (on the edge,
    given back exactly)."""
    stored = torch.tensor([0.8984375, 0.89990234375, 1.0, 0.95])
    stats: dict = {}
    back = nv.forward("hc_mix", nv.snapped("hc_mix", stored, 0.1, stats), 0.1)
    edge = float(np.float32(0.9))                                # 1 - max_forget, as the F32 formula gives it
    assert back.tolist() == [edge, edge, 1.0, float(np.float32(0.95))]
    c = stats["hc_mix"]
    assert (c["bf16"], c["f32"], c["edge"], c["clamped"]) == (1, 0, 1, 2)
    assert c["max_delta"] == pytest.approx(edge - 0.8984375, rel=1e-6)          # 1.6e-3 above the BF16 factor
    assert edge - 0.89990234375 == pytest.approx(9.76e-5, rel=1e-3)              # 9.8e-5 above the F16 one


def test_head_major_inverts_the_update_major_order():
    for heads, updates, per in ((24, 3, 128), (24, 3, 64), (24, 3, 1), (2, 3, 16)):
        rows = heads * updates * per
        update_major = np.arange(rows).reshape(heads, updates, -1).transpose(1, 0, 2).reshape(-1)
        inv = nv.head_major(rows, heads, updates)
        assert np.array_equal(update_major[inv], np.arange(rows))
        w = torch.randn(rows, 3)
        upstream = w.reshape(heads, updates, -1, 3).transpose(0, 1).reshape_as(w)   # `_reorder_updates`
        assert torch.equal(upstream[torch.from_numpy(inv)], w)


# ---- T3: token_embd of any type ------------------------------------------------------------------------------------
def synthetic_blocks(typ: T, rows: int, cols: int, rng) -> np.ndarray:
    """Random blocks of a GGML type with finite F16 scales (quantize where gguf-py can, else random bytes)."""
    bs, ts = gguf.GGML_QUANT_SIZES[typ]
    if typ in (T.F32, T.F16, T.BF16, T.Q8_0):
        x = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
        return gguf.quants.quantize(x, typ)
    raw = rng.integers(0, 256, size=(rows, cols // bs, ts), dtype=np.uint8)
    half = (rng.uniform(-1, 1, size=(rows, cols // bs, 2)) * 0.01).astype(np.float16).view(np.uint8)
    if typ in (T.Q4_K, T.Q5_K):                         # d, dmin first
        raw[..., 0:4] = half.reshape(rows, cols // bs, 4)
    elif typ in (T.Q3_K, T.Q6_K):                       # d last
        raw[..., ts - 2:ts] = half[..., :2]
    else:
        raise ValueError(typ)
    return raw.reshape(rows, -1)


@pytest.mark.parametrize("typ", [T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K, T.Q8_0, T.BF16, T.F16, T.F32])
def test_embedding_decode_is_gguf_py_dequantization_in_bf16(typ):
    rng = np.random.default_rng(int(typ))
    rows, cols = 37, 512
    raw = synthetic_blocks(typ, rows, cols, rng)
    got = gw.decode_bf16_words(raw, int(typ), rows, cols, rows_per_chunk=8)
    assert got.dtype == torch.int16 and tuple(got.shape) == (rows, cols)
    if typ == T.BF16:
        assert np.array_equal(got.numpy(), raw.view(np.int16).reshape(rows, cols))
        return
    ref = gguf_dequantize(raw, typ).astype(np.float32).reshape(rows, cols)
    assert np.isfinite(ref).all()
    want = torch.from_numpy(ref).to(torch.bfloat16).view(torch.int16)
    assert torch.equal(got, want)
    if typ == T.Q8_0:                                  # an independent decode: d * q per 32-value block
        blk = raw.reshape(rows, cols // 32, 34)
        d = blk[..., :2].copy().view(np.float16).astype(np.float32)
        q = blk[..., 2:].view(np.int8).astype(np.float32)
        assert np.array_equal((d * q).reshape(rows, cols), ref)
    tensor = SimpleNamespace(data=raw, tensor_type=typ, shape=np.array([cols, rows]))
    assert torch.equal(gw.bf16_words(tensor, rows_per_chunk=5), got)


# ---- T4: split GGUFs -------------------------------------------------------------------------------------------------
def write_gguf(path: Path, tensors: dict[str, np.ndarray], kv: dict | None = None, split_max_tensors: int = 0):
    w = gguf.GGUFWriter(str(path), "test", split_max_tensors=split_max_tensors)
    for k, v in (kv or {}).items():
        w.add_uint32(k, v)
    for name, a in tensors.items():
        w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_split_gguf_reads_every_part(tmp_path):
    rng = np.random.default_rng(0)
    tensors = {f"t{i}.weight": rng.standard_normal((3 + i, 8)).astype(np.float32) for i in range(5)}
    write_gguf(tmp_path / "m.gguf", tensors, {"test.value": 7}, split_max_tensors=2)
    parts = sorted(tmp_path.glob("m-*-of-*.gguf"))
    assert [p.name for p in parts] == [f"m-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    for given in (parts[0], parts[2]):
        r = gw.open_gguf(given)
        assert isinstance(r, gw.SplitReader) and r.paths == [str(p) for p in parts]
        assert [t.name for t in r.tensors] == list(tensors)
        assert r.fields["test.value"].contents() == 7
        for t in r.tensors:
            assert np.array_equal(np.asarray(t.data), tensors[t.name])
    assert gw.gguf_parts(parts[1]) == [str(p) for p in parts]
    single = tmp_path / "one.gguf"
    write_gguf(single, tensors)
    assert not isinstance(gw.open_gguf(single), gw.SplitReader) and gw.gguf_parts(single) == [str(single)]
    parts[1].unlink()
    with pytest.raises(FileNotFoundError):
        gw.open_gguf(parts[0])


@pytest.fixture
def serve_case(tmp_path, monkeypatch):
    """(serve module, release dir, the parts of a split GGUF, a single-file GGUF), KAILLM_* cleared."""
    pytest.importorskip("vllm.model_executor.model_loader.base_loader")
    from vllm_gguf_plugin.mistral5 import serve

    for k in (serve.ENV_GGUF, serve.ENV_BF16, "VLLM_DISABLE_COMPILE_CACHE"):
        monkeypatch.delenv(k, raising=False)
    release = tmp_path / "release"
    release.mkdir()
    (release / "params.json").write_text(json.dumps({"dim": 8, "quantization": {"x": 1}, "converted": {"y": 2},
                                                     "vision_encoder": {"z": 3}}))
    (release / "tekken.json").write_text("{}")
    write_gguf(tmp_path / "g.gguf", {f"t{i}": np.zeros((2, 4), np.float32) for i in range(3)}, split_max_tensors=2)
    write_gguf(tmp_path / "other.gguf", {"t0": np.zeros((2, 4), np.float32)})
    return serve, release, sorted(tmp_path.glob("g-*-of-*.gguf")), tmp_path / "other.gguf"


def test_serve_dir_records_the_gguf(serve_case, tmp_path, monkeypatch):
    serve, release, parts, _ = serve_case
    out = serve.make_serve_dir(release, tmp_path / "serve", gguf=parts[0])
    assert json.loads((out / "params.json").read_text()) == {"dim": 8}
    assert (out / "tekken.json").resolve() == (release / "tekken.json").resolve()
    record = json.loads((out / serve.SERVE_RECORD).read_text())
    files = [[p.stat().st_size, p.stat().st_mtime_ns] for p in parts]
    assert record == {"gguf": str(parts[0]), "parts": [str(p) for p in parts], "files": files, "decode_bf16": False}
    assert serve.make_serve_dir(release, out, gguf=parts[1]) == out                # the same GGUF again: unchanged
    assert json.loads((out / serve.SERVE_RECORD).read_text()) == record
    monkeypatch.setenv(serve.ENV_GGUF, "1")
    assert serve._gguf_path(out) == str(parts[0]) and serve.M5GGUFConfig().gguf is None
    with pytest.raises(ValueError):
        serve._gguf_path(tmp_path)                      # no record there
    monkeypatch.setenv(serve.ENV_GGUF, str(parts[1]))   # a path naming the recorded GGUF (any part)
    assert serve._gguf_path(out) == str(parts[0]) and serve.M5GGUFConfig().gguf == str(parts[1])
    serve.make_serve_dir(release, tmp_path / "plain")
    assert not (tmp_path / "plain" / serve.SERVE_RECORD).exists()
    serve.register()
    serve.register()                                    # once per process
    from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
    assert QUANTIZATION_METHODS.count(serve.QUANT) == 1


def test_a_serve_dir_serves_one_gguf_in_one_decode_mode(serve_case, tmp_path, monkeypatch):
    """vLLM caches the compiled model per serve dir, with each part's GGML type and shape and the decode mode as
    constants: a serve dir is bound to its GGUF, unchanged, in its decode mode."""
    serve, release, parts, other = serve_case
    out = serve.make_serve_dir(release, tmp_path / "serve", gguf=parts[0])
    record = (out / serve.SERVE_RECORD).read_text()
    for path, bf16 in ((other, False), (parts[0], True)):                         # make_serve_dir refuses to rebind
        with pytest.raises(ValueError, match="one serve dir per GGUF"):
            serve.make_serve_dir(release, out, gguf=path, decode_bf16=bf16)
        assert (out / serve.SERVE_RECORD).read_text() == record
    monkeypatch.setenv(serve.ENV_GGUF, str(other))                                # the loader: another GGUF
    with pytest.raises(ValueError, match="one serve dir per GGUF"):
        serve._gguf_path(out, compile_cache=False)
    monkeypatch.setenv(serve.ENV_GGUF, "1")
    monkeypatch.setenv(serve.ENV_BF16, "1")                                       # another decode mode
    with pytest.raises(ValueError, match="one serve dir per decode mode"):
        serve._gguf_path(out)
    bf16_dir = serve.make_serve_dir(release, tmp_path / "serve-bf16", gguf=parts[0], decode_bf16=True)
    assert serve._gguf_path(bf16_dir) == str(parts[0])
    monkeypatch.delenv(serve.ENV_BF16)
    with pytest.raises(ValueError, match="one serve dir per decode mode"):
        serve._gguf_path(bf16_dir)
    st = parts[1].stat()                                                          # a part rewritten in place
    os.utime(parts[1], ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    with pytest.raises(ValueError, match="changed"):
        serve._gguf_path(out)
    with pytest.raises(ValueError, match="one serve dir per GGUF"):
        serve.make_serve_dir(release, out, gguf=parts[0])
    assert serve._gguf_path(serve.make_serve_dir(release, tmp_path / "serve-new", gguf=parts[0])) == str(parts[0])


def test_an_unrecorded_gguf_path_needs_the_compile_cache_off(serve_case, tmp_path, monkeypatch):
    serve, release, parts, other = serve_case
    plain = serve.make_serve_dir(release, tmp_path / "plain")
    monkeypatch.setenv(serve.ENV_GGUF, str(other))
    with pytest.raises(ValueError, match="compiled-model cache"):
        serve._gguf_path(plain, compile_cache=True)
    assert serve._gguf_path(plain, compile_cache=False) == str(other)
    assert serve._compile_cached(SimpleNamespace(enforce_eager=False))            # no vLLM config set: the model's
    assert not serve._compile_cached(SimpleNamespace(enforce_eager=True))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    assert not serve._compile_cached(SimpleNamespace(enforce_eager=False))


# ---- T1: a tiny model in both layouts (m5-forge) ------------------------------------------------------------------
def make_meta(nc, m5: Path, out: Path) -> Path:
    """A nemochonk metadata file for the tiny model (m5-forge tests/test_nemochonk.py `make_meta`)."""
    src = nc.Source(m5)
    try:
        kv = src.kv()
        hp = {f"{nc.ARCH}.context_length": int(kv["mistral5.context_length"]), **nc.nemochonk_hparams(kv)}
        w = gguf.GGUFWriter(str(out), nc.ARCH)
        w.add_type("model")
        for k, v in hp.items():
            if isinstance(v, list):
                w.add_array(k, [int(x) for x in v])
            elif isinstance(v, bool):
                w.add_bool(k, v)
            elif isinstance(v, int):
                w.add_uint32(k, v)
            elif isinstance(v, float):
                w.add_float32(k, v)
            else:
                w.add_string(k, v)
        w.add_uint32("general.file_type", 32)
        for k, f in src.reader.fields.items():
            if k.startswith("tokenizer."):
                sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
                w.add_key_value(k, f.contents(), f.types[0], sub)
        w.write_header_to_file(path=out)
        w.write_kv_data_to_file()
        w.close()
    finally:
        src.close()
    return out


@pytest.fixture(scope="module")
def tiny_pair(tmp_path_factory):
    """A tiny random model as a mistral5 GGUF (m5-forge's converter: BF16 / Q8_0 / NVFP4 matrices, MXFP4 experts)
    and its nemochonk repack (m5-forge `nemochonk.convert`)."""
    pytest.importorskip("m5forge")
    from m5forge import checkpoint as ck
    from m5forge import convert
    from m5forge import nemochonk as nc
    from m5forge.config import M5Config

    cfg = M5Config.tiny(gdp_k=128, gdp_v=64)          # upstream's 128-wide keys and 64-wide value heads
    tensors = ck.random_tensors(cfg, seed=5, include_mtp=False)
    types = convert.base_types(cfg)
    gdp = [b.index for b in cfg.blocks if b.mixer == "gdp"]
    moe = [b.index for b in cfg.blocks if b.ffn == "moe"]
    types[f"blk.{gdp[0]}.attn_qkv_gate.weight"] = "NVFP4"      # a row-scaled type: permuted rows and scales
    types[f"blk.{gdp[1]}.attn_qkv_gate.weight"] = "Q8_0"
    types[f"blk.{gdp[1]}.ssm_beta_alpha.weight"] = "Q8_0"
    types[f"blk.{moe[0]}.ffn_routed_down.weight"] = "NVFP4"
    d = tmp_path_factory.mktemp("m5pair")
    m5 = convert.write_gguf(d / "m5.gguf", cfg, types, convert.CheckpointTensors(ck.DictSource(tensors), cfg, types))
    out = d / "nc.gguf"
    nc.convert(m5, out, make_meta(nc, m5, d / "meta.gguf"), name="tiny", floor=0, log=lambda s: None)
    return cfg, tensors, m5, out


def linear_parts(view) -> dict[str, tuple]:
    """Release matrix -> (stored rows bytes, GGML type, cols, row scale bytes) as the loader attaches them."""
    out = {}
    for gname in view.entries:
        rows = view.matmul_rows(gname)
        if rows is None:
            continue
        g = 0
        for name, n in zip(view.release_names_of(gname), rows):
            raw, q, cols, scale = view.matrix_rows(gname, g, g + n)
            out[name] = (raw.tobytes(), q, cols, None if scale is None else scale.tobytes())
            g += n
    return out


def test_views_agree_on_names_part_bytes_and_values(tiny_pair):
    cfg, tensors, m5, ncp = tiny_pair
    a, b = gw.open_release(m5), gw.open_release(ncp, max_forget=cfg.max_forget)
    assert type(a) is gw.GGUFRelease and type(b) is nv.NemochonkRelease
    assert sorted(a.names()) == sorted(b.names()) and not b.skipped
    assert set(b.entries) | {n for n in b.tensors if n.endswith(".scale")} == set(b.tensors)
    pa, pb = linear_parts(a), linear_parts(b)
    convs = {n for n in pa if "_conv1d." in n}               # the mistral5 view lists the conv split as rows too
    assert set(pa) - convs == set(pb) and len(pb) > 20
    for name in pb:
        assert pa[name] == pb[name], name
    assert any(q == 40 and s is not None for _, q, _, s in pb.values())      # NVFP4 rows with their scales
    kinds = {r: b.entries[g][0] for r, g in b.index.items()}
    snapped = 0
    for name in a.names():
        if ".experts." in name and not name.split(".experts.")[1].startswith("0."):
            continue
        va, vb = a.get(name), b.get(name)
        kind = kinds[name]
        if kind in nv.SNAPPED:
            # the same stored factor: the mistral5 view keeps its float32 inverse, the nemochonk view snaps it
            factor = _stored_factor(a, name, kind)
            assert torch.equal(va, nv.inverse(kind, factor, cfg.max_forget)[0].float()), name
            assert torch.equal(vb, nv.snapped(kind, factor, cfg.max_forget)), name
            if kind in ("hc_write", "hc_mix", "a_log"):          # F32 converter outputs: the checkpoint's BF16 value
                assert torch.equal(vb, tensors[name].float()), name
                snapped += vb.numel()
            else:                                                # BF16-rounded read factor: what the fork applies
                assert torch.equal(torch.sigmoid(vb).to(torch.bfloat16), torch.sigmoid(va).to(torch.bfloat16)), name
        else:
            assert torch.equal(va, vb), name
    assert snapped > 0
    assert b.stats["snap"]["hc_write"]["f32"] == 0 and b.stats["snap"]["a_log"]["f32"] == 0
    assert all(c["clamped"] == 0 for c in b.stats["snap"].values())


def _stored_factor(view, name: str, kind: str) -> torch.Tensor:
    """The factor a mistral5 file stores for a release logit (its wr_* row, wr_*_read, or ssm_a)."""
    gname = view.index[name]
    value = view.gguf_value(gname)
    entry = view.entries[gname]
    if entry[0] == "conn":
        return value[list(gw.conn_names(entry[1])).index(name)]
    return value


def test_split_nemochonk_file_gives_the_same_view(tiny_pair, tmp_path):
    """The tiny nemochonk file rewritten as llama.cpp's tools write one (split, every tensor stored with 4 dims): the
    same names, linear parts and values (routed experts through their expert stages)."""
    cfg, _, _, ncp = tiny_pair
    r = gguf.GGUFReader(str(ncp))
    w = gguf.GGUFWriter(str(tmp_path / "nc.gguf"), nv.ARCH, split_max_tensors=40)
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(k, f.contents(), f.types[0], sub)
    for t in r.tensors:
        a = np.asarray(t.data)
        w.add_tensor(t.name, a, raw_shape=(1,) * (4 - a.ndim) + a.shape, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    parts = sorted(tmp_path.glob("nc-*-of-*.gguf"))
    assert len(parts) > 2
    one, split = gw.open_release(ncp, max_forget=cfg.max_forget), gw.open_release(parts[0], max_forget=cfg.max_forget)
    assert isinstance(split.reader, gw.SplitReader) and split.names() == one.names()
    assert {len(t.shape) for t in split.tensors.values()} == {4}
    assert linear_parts(split) == linear_parts(one)
    for name in one.names():
        if ".experts." not in name or ".experts.1." in name:
            assert torch.equal(one.get(name), split.get(name)), name
