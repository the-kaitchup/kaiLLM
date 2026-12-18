# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 quantized GGUFs on CPU: the non-gated clamped relu^2 experts over kaiLLM's GGML and ITQ expert stages,
the release router, and the GGUF -> release-checkpoint adapter (layout, names, inverse transforms).

    PYTHONPATH=runtime-source:runtime-source/gguf-reader python -m pytest tests/test_mistral5_quant_cpu.py

m5-forge (`tests/test_kaillm_mistral5.py`) runs the same pieces on GGUFs written by its converter and exporters.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader")]

import gguf  # noqa: E402
from gguf.quants import dequantize as gguf_dequantize  # noqa: E402
from gguf.quants import quantize as gguf_quantize  # noqa: E402

from vllm_gguf_plugin import yaqa_gguf as yg  # noqa: E402
from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage  # noqa: E402
from vllm_gguf_plugin.inkling.moe import ExpertStage  # noqa: E402
from vllm_gguf_plugin.mistral5 import experts as mx  # noqa: E402
from vllm_gguf_plugin.mistral5 import gguf_weights as gw  # noqa: E402

Q8_0 = gguf.GGMLQuantizationType.Q8_0


def reference(W1, W2, z, ids, w, clamp=mx.CLAMP):
    """float64 sum_k w_k W2_e relu(c tanh(W1_e z / c))^2 (ids -1: skipped)."""
    out = torch.zeros(z.shape[0], W2.shape[1], dtype=torch.float64)
    for t in range(z.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e < 0:
                continue
            h = W1[e].double() @ z[t].double()
            a = torch.relu(clamp * torch.tanh(h / clamp)).square()
            out[t] += float(w[t, j]) * (W2[e].double() @ a)
    return out


def routing(T, E, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    w, ids = mx.route(torch.randn(T, E, generator=g) * 2, torch.randn(E, generator=g) * 0.05, k, 3.16)
    return w, ids


def q8_stack(W):
    """[E, rows, cols] float -> (Q8_0 bytes [E, rows, row_bytes], dequantized float32 [E, rows, cols])."""
    E, rows, cols = W.shape
    q = gguf_quantize(W.reshape(E * rows, cols).numpy().astype(np.float32), Q8_0)
    deq = gguf_dequantize(q, Q8_0).reshape(E, rows, cols)
    return torch.from_numpy(q.reshape(E, rows, -1).copy()), torch.from_numpy(deq.astype(np.float32))


def itq_tables(rng):
    """Random V4 / V2 codebooks; GGUF-global (`itq.table.v*`), so every itq-moe tensor of a file shares them."""
    return {V: np.clip(np.round(rng.normal(0, 40, size=(1 << yg.ITQ_TABLE_BITS[V], V))), -127, 127).astype(np.int8)
            for V in (4, 2)}


def itq_tensor(rng, E, m, n, base, formats, scale, tab):
    """A random itq-moe tensor (block-256 rotations, as Mistral 5's Chimachima bank writes them)."""
    desc = {"codec": "itq-moe", "version": 1, "shape": [E, m, n], "L": 16, "hash": "mul",
            "layout": "tile16-rowmajor-steps-lsb", "V": [V for V, _ in formats], "bps": [b for _, b in formats],
            "rotation_in": "block256", "rotation_out": "block256", "components": {}}
    total = yg.itq_moe_offsets(desc)[-1]
    comps = {"stream": rng.integers(-128, 128, size=total, dtype=np.int8),
             "su": (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int8),
             "sv": (rng.integers(0, 2, size=m) * 2 - 1).astype(np.int8),
             "wscale": (rng.uniform(0.5, 2.0, size=E) * scale).astype(np.float32),
             "table_v4": tab[4], "table_v2": tab[2]}
    for key in comps:
        desc["components"][key] = (f"itq.table.v{key[-1]}t{yg.ITQ_TABLE_BITS[int(key[-1])]}"
                                   if key.startswith("table_v") else f"{base}.itq.{key}")
    return desc, comps


def tt(c):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in c.items()}


# ---- router --------------------------------------------------------------------------------------------------------
def test_route_matches_the_release_formula():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(9, 40, generator=g) * 3
    bias = torch.randn(40, generator=g) * 0.1
    for space in ("score", "logit"):
        w, ids = mx.route(logits, bias, 5, 3.16, space)
        scores = torch.sigmoid(logits)
        keys = scores + bias if space == "score" else logits + bias
        want = torch.topk(keys, 5, dim=-1).indices
        assert ids.dtype == torch.int32 and torch.equal(ids.long(), want)
        sel = torch.sigmoid(logits.double()).gather(1, want)
        torch.testing.assert_close(w.double(), sel / sel.sum(-1, keepdim=True) * 3.16, rtol=1e-6, atol=1e-6)
    w, ids = mx.route(logits, None, 5, 1.0)
    assert torch.equal(ids.long(), torch.topk(torch.sigmoid(logits), 5, dim=-1).indices)
    with pytest.raises(ValueError):
        mx.route(logits, bias, 5, 1.0, "prob")


def test_clamped_relu2():
    h = torch.tensor([-40.0, -1.0, 0.0, 0.5, 3.0, 16.0, 200.0])
    want = torch.relu(16 * torch.tanh(h.double() / 16)).square()
    torch.testing.assert_close(mx.clamped_relu2(h).double(), want, rtol=1e-6, atol=1e-6)
    assert float(mx.clamped_relu2(torch.tensor([1e6]))) <= 256.0 + 1e-3        # bounded by c^2
    r = mx.clamped_relu2(torch.tensor([3.3]), round_dtype=torch.bfloat16)
    assert float(r) == float(torch.tensor(16 * np.tanh(3.3 / 16)).to(torch.bfloat16).float()) ** 2


# ---- experts over GGML stages ----------------------------------------------------------------------------------
@pytest.mark.parametrize("quantized", [False, True])
def test_relu2_experts_over_ggml_stages(quantized):
    E, L, F, T, k = 6, 64, 96, 7, 3
    g = torch.Generator().manual_seed(1)
    W1 = torch.randn(E, F, L, generator=g)                     # h ~ N(0, 3 sqrt(L)): the tanh clamp is active
    W2 = torch.randn(E, L, F, generator=g) * 0.05
    z = torch.randn(T, L, generator=g) * 3
    if quantized:
        d1, W1 = q8_stack(W1)
        d2, W2 = q8_stack(W2)
        up, down = ExpertStage(int(Q8_0), d1, F, L, None), ExpertStage(int(Q8_0), d2, L, F, None)
    else:
        up, down = ExpertStage(0, W1.clone(), F, L, None), ExpertStage(0, W2.clone(), L, F, None)
    ex = mx.Relu2Experts(up, down)
    assert (ex.E, ex.F, ex.L) == (E, F, L)
    w, ids = routing(T, E, k)
    got = ex.run(z, ids, w)
    want = reference(W1, W2, z, ids, w)
    assert got.dtype == torch.float32 and got.shape == (T, L)
    torch.testing.assert_close(got.double(), want, rtol=2e-5, atol=2e-5 * float(want.abs().max()))
    h = (W1[ids.long()].double() @ z.double()[:, None, :, None]).squeeze(-1)
    assert float(h.abs().max()) > 2 * mx.CLAMP                              # the clamp was exercised
    w1, w2 = ex.dense(2)
    torch.testing.assert_close(w1, W1[2])
    torch.testing.assert_close(w2, W2[2])


def test_padding_slots_contribute_nothing():
    E, L, F = 4, 32, 32
    g = torch.Generator().manual_seed(2)
    W1, W2 = torch.randn(E, F, L, generator=g), torch.randn(E, L, F, generator=g)
    ex = mx.Relu2Experts(ExpertStage(0, W1, F, L, None), ExpertStage(0, W2, L, F, None))
    z = torch.randn(3, L, generator=g)
    w, ids = routing(3, E, 2, seed=3)
    ids[2] = -1
    ids[1, 1] = -1
    got = ex.run(z, ids, w)
    assert torch.count_nonzero(got[2]) == 0
    torch.testing.assert_close(got.double(), reference(W1, W2, z, ids, w), rtol=1e-5, atol=1e-4)


def test_mismatched_stages_are_refused():
    up = ExpertStage(0, torch.zeros(4, 48, 32), 48, 32, None)
    with pytest.raises(ValueError):
        mx.Relu2Experts(up, ExpertStage(0, torch.zeros(4, 32, 40), 32, 40, None))      # F 48 vs 40
    with pytest.raises(ValueError):
        mx.Relu2Experts(up, ExpertStage(0, torch.zeros(3, 32, 48), 32, 48, None))      # 4 vs 3 experts


# ---- experts over ITQ stages and from a GGUF -----------------------------------------------------------------------
FORMATS = [(4, 4), (4, 8), (2, 5), (4, 11), (2, 8)]        # 1.0 / 2.0 / 2.5 / 2.75 / 4.0 bits per weight


def write_moe_gguf(path, rng):
    """Block 1: Q8_0 experts (a Dondon layer); block 3: itq-moe experts (a Chimachima layer)."""
    E, L, F = len(FORMATS), 256, 512
    g = torch.Generator().manual_seed(4)
    d1, W1 = q8_stack(torch.randn(E, F, L, generator=g) * 0.2)
    d2, W2 = q8_stack(torch.randn(E, L, F, generator=g) * 0.02)
    tab = itq_tables(rng)
    up = itq_tensor(rng, E, F, L, "blk.3.ffn_up_exps", FORMATS, 2e-3, tab)
    down = itq_tensor(rng, E, L, F, "blk.3.ffn_down_exps", FORMATS[::-1], 2e-4, tab)
    manifest = {"blk.3.ffn_up_exps.weight": up[0], "blk.3.ffn_down_exps.weight": down[0]}
    w = gguf.GGUFWriter(str(path), gw.ARCH)
    w.add_string(yg.MANIFEST_KEY, json.dumps({"version": 1, "tensors": manifest}))
    for name, data in (("blk.1.ffn_up_exps.weight", d1), ("blk.1.ffn_down_exps.weight", d2)):
        rows, cols = (F, L) if "up" in name else (L, F)
        w.add_tensor(name, data.numpy(), raw_shape=(E, rows, data.shape[-1]), raw_dtype=Q8_0)
    written = set()
    for desc, comps in (up, down):
        for field, name in desc["components"].items():
            if name not in written:
                w.add_tensor(name, np.ascontiguousarray(comps[field]))
                written.add(name)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return (W1, W2), (up, down)


def test_layer_experts_from_a_gguf(tmp_path):
    rng = np.random.default_rng(5)
    (W1, W2), (up, down) = write_moe_gguf(tmp_path / "m.gguf", rng)
    reader = gguf.GGUFReader(str(tmp_path / "m.gguf"))
    assert mx.moe_blocks(reader) == [1, 3]
    E, L = W1.shape[0], W1.shape[2]
    g = torch.Generator().manual_seed(6)
    z = torch.randn(9, L, generator=g)
    w, ids = routing(9, E, 2, seed=7)

    dondon = mx.layer_experts(reader, 1)
    assert type(dondon.up) is ExpertStage and dondon.up.type == int(Q8_0)
    want = reference(W1, W2, z, ids, w)
    torch.testing.assert_close(dondon.run(z, ids, w).double(), want, rtol=2e-5, atol=2e-5 * float(want.abs().max()))

    chima = mx.layer_experts(reader, 3)
    assert type(chima.up) is ITQExpertStage and (chima.E, chima.F, chima.L) == (E, 512, L)
    R1 = yg.reconstruct_itq_moe(up[0], tt(up[1])).float()
    R2 = yg.reconstruct_itq_moe(down[0], tt(down[1])).float()
    want = reference(R1, R2, z, ids, w)
    got = chima.run(z, ids, w)
    assert float(want.abs().max()) > 0
    torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4 * float(want.abs().max()))
    w1, w2 = chima.dense(3)
    torch.testing.assert_close(w1, R1[3], rtol=1e-5, atol=1e-5 * float(R1[3].abs().max()))
    torch.testing.assert_close(w2, R2[3], rtol=1e-5, atol=1e-5 * float(R2[3].abs().max()))
    with pytest.raises(KeyError):
        mx.layer_experts(reader, 2)


# ---- GGUF -> release checkpoint ----------------------------------------------------------------------------------
def small_kv():
    a = gw.ARCH
    # pattern "M-M*EME": block 0 = M - (sublayers 0, 1), block 1 = M (2), block 2 = * E (3, 4), block 3 = M E (5, 6)
    return {f"{a}.attention.recurrent_layers": [True, True, False, True],
            f"{a}.feed_forward_length": [96, 0, 0, 0], f"{a}.expert_feed_forward_length": [0, 0, 64, 64],
            f"{a}.expert_count": 8, f"{a}.ssm.time_step_rank": 2, f"{a}.ssm.state_size": 16,
            f"{a}.ssm.inner_size": 16, f"{a}.ssm.value_size": 8, f"{a}.ssm.householder_count": 3,
            gw.MAX_FORGET_KEY: 0.1}


def test_layout_and_names_follow_the_pattern():
    lay = gw.layout_from_kv(small_kv())
    gw.gguf_math_check(lay)
    assert lay.sublayers == ((0, 1), (2, None), (3, 4), (5, 6))
    assert [lay.ffn_kind(b) for b in range(4)] == ["dense", "none", "moe", "moe"]
    assert lay.gdp_rows == (2 * 16, 2 * 3 * 16, 2 * 3 * 8, 2 * 8)
    names = gw.name_map(lay)
    assert names["blk.0.ffn_up.weight"] == ("copy", "layers.1.ffn.ffn.w1.weight")
    assert names["blk.0.wr_ffn.weight"] == ("conn", "layers.1.ffn_connection")
    assert names["blk.2.ffn_gate_inp.weight"] == ("copy", "layers.3.gate.weight")          # MoE: mixer sublayer
    assert names["blk.2.wr_moe_read.weight"] == ("conn_read", "layers.3.shortcut_moe_reader.read_logit")
    assert names["blk.3.ffn_up_exps.weight"] == ("experts", "layers.5.experts", "w1")
    assert names["blk.2.indexer.attn_q_b.weight"] == ("copy", "layers.3.attention.indexer.wq_b.weight")
    assert "blk.1.ffn_norm.weight" not in names and "blk.1.attn_q.weight" not in names
    split = names["blk.3.attn_qkv_gate.weight"]
    assert split[0] == "split" and [r for _, r in split[1]] == list(lay.gdp_rows)
    released = [n for e in names.values() for n in (
        [e[1]] if e[0] in ("copy", "conn_read", "neg_log") else
        [x for x, _ in e[1]] if e[0] == "split" else
        list(gw.conn_names(e[1])) if e[0] == "conn" else [])]
    assert len(released) == len(set(released))                               # no release name produced twice
    kv = small_kv()
    kv.pop(f"{gw.ARCH}.ssm.value_size")
    assert gw.layout_from_kv(kv).gdp_v == 8                                  # inner_size / heads


def test_value_transforms_invert_the_converter():
    lay = gw.layout_from_kv(small_kv())
    g = torch.Generator().manual_seed(8)
    r, wl, kl = (torch.randn(6, generator=g) * 2 for _ in range(3))
    # the converter's factors (m5-forge convert.conn_factors): read rounded to BF16 as the fork reads it
    read = torch.sigmoid(r).to(torch.bfloat16).float()
    write = 2 * torch.sigmoid(wl)
    retain = 1 - lay.max_forget * torch.sigmoid(-kl)
    out = dict(gw.transform(("conn", "p"), torch.stack([read, write, retain]), lay))
    assert torch.equal(torch.sigmoid(out["p.reader.read_logit"]).to(torch.bfloat16).float(), read)
    torch.testing.assert_close(2 * torch.sigmoid(out["p.writer.write_logit"]), write, rtol=0, atol=1e-6)
    torch.testing.assert_close(1 - lay.max_forget * torch.sigmoid(-out["p.writer.discount.retention_logit"]), retain,
                               rtol=0, atol=1e-7)
    torch.testing.assert_close(out["p.writer.write_logit"], wl, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out["p.writer.discount.retention_logit"], kl, rtol=1e-3, atol=1e-3)
    a_log = torch.randn(4, generator=g)
    (name, got), = gw.transform(("neg_log", "A"), -torch.exp(a_log), lay)
    torch.testing.assert_close(got, a_log)
    rows = list(lay.gdp_rows)
    packed = torch.randn(sum(rows), 5, generator=g)
    parts = gw.transform(("split", [(f"w{i}", n) for i, n in enumerate(rows)]), packed, lay)
    assert torch.equal(torch.cat([v for _, v in parts]), packed) and [v.shape[0] for _, v in parts] == rows
    with pytest.raises(ValueError):
        gw.transform(("split", [("a", 3)]), packed, lay)
    stack = torch.randn(3, 4, 5, generator=g)
    ex = gw.transform(("experts", "layers.3.experts", "w2"), stack, lay)
    assert [n for n, _ in ex] == [f"layers.3.experts.{e}.w2.weight" for e in range(3)]
    assert torch.equal(ex[1][1], stack[1])
