# SPDX-License-Identifier: Apache-2.0
"""The `mistral5_gguf` loader's statement about what it served, on CPU: `M5Loader.load_weights` over a stand-in
fork model and GGUF view (a router, a linear, a float parameter, token_embd) for a split GGUF recorded in a serve dir.

    PYTHONPATH=runtime-source:runtime-source/gguf-reader python -m pytest tests/test_mistral5_loader_cpu.py

The loader's imports need Mistral's vLLM fork (skipped without it).  No GPU: the router weight stays on the CPU and
token_embd is not placed.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader")]

import gguf  # noqa: E402

from vllm_gguf_plugin.mistral5 import gguf_weights as gw  # noqa: E402

# release name -> the fork's parameter name (stands in for map_ml5_weight_name)
FORK_NAMES = {"layers.0.feed_forward.gate.weight": "model.layers.0.mlp.gate.weight",
              "layers.0.attention.wo.weight": "model.layers.0.self_attn.o_proj.weight",
              "norm.weight": "model.norm.weight"}
# GGUF tensor -> (kind, release names); the router comes last, as in a real file
ENTRIES = {"token_embd.weight": ("embedding", []),
           "blk.0.attn_output.weight": ("matrix", ["layers.0.attention.wo.weight"]),
           "output_norm.weight": ("norm", ["norm.weight"]),
           "blk.0.ffn_gate_inp.weight": ("router", ["layers.0.feed_forward.gate.weight"])}
HIDDEN, ROWS = 8, 2


class View:
    """What the loader reads of a release view (`gguf_weights.open_release`)."""

    ARCH = gw.ARCH

    def __init__(self, nparts: int):
        self.reader = SimpleNamespace(parts=[None] * nparts)
        self.entries = {g: (kind,) for g, (kind, _) in ENTRIES.items()}
        self.tensors = {g: SimpleNamespace(shape=np.array([HIDDEN, ROWS])) for g in ENTRIES}
        self.stats, self.skipped, self.manifest = {"snap": {}}, [], None

    def release_names_of(self, gname):
        return list(ENTRIES[gname][1])

    def matmul_rows(self, gname):
        return [ROWS] if ENTRIES[gname][0] == "matrix" else None

    def release_values(self, gname):
        return [(n, torch.ones(HIDDEN)) for n in ENTRIES[gname][1]]

    def gguf_type(self, gname):
        return "F32"


class Model(nn.Module):
    """The fork model's modules those names land in: a router (`...mlp.gate`), a linear built with the quant config,
    a norm."""

    def __init__(self, serve):
        super().__init__()
        self.config = SimpleNamespace(wide_residual_max_forget=None, activation_tanh_clamp_scale=16.0,
                                      hybrid_layer_pattern="-")
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.gate = nn.Linear(HIDDEN, ROWS, bias=False)
        layer.self_attn = nn.Module()
        layer.self_attn.o_proj = nn.Module()
        layer.self_attn.o_proj.quant_method = serve.M5LinearMethod("model.layers.0.self_attn.o_proj", fp32=False,
                                                                   bf16=False)
        layer.self_attn.o_proj.m5_src, layer.self_attn.o_proj.m5_meta = [], None
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([layer])
        self.model.norm = nn.Module()
        self.model.norm.weight = nn.Parameter(torch.zeros(HIDDEN), requires_grad=False)

    def _packed_weights_mapper(self):
        return SimpleNamespace(orig_to_new_stacked={})

    def load_weights(self, weights):
        return {FORK_NAMES[n] for n, _ in weights}


def cpu_weight(view, gname, g0, g1):
    """A router weight that stays on the CPU (`.to("cuda")` returns it)."""
    w = SimpleNamespace(data=torch.zeros(g1 - g0, HIDDEN), scale=None, qtype=0, rows=g1 - g0, cols=HIDDEN,
                        nbytes=(g1 - g0) * HIDDEN * 4)
    w.to = lambda device: w
    return w


class Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def test_load_statement_names_the_served_gguf(tmp_path, monkeypatch):
    """`STATS["gguf"]` and the `kaiLLM mistral5_gguf load` line name the GGUF the loader opened (part 1 of a split
    file, from the serve dir's record), not a module path the loader walked after it (the last router's)."""
    pytest.importorskip("vllm.models.mistral.mistral_large5.nvidia.model")
    import vllm.models.mistral.common.layer_pattern as layer_pattern
    import vllm.models.mistral.mistral_large5.nvidia.model as fork_model

    from vllm_gguf_plugin.mistral5 import serve

    w = gguf.GGUFWriter(str(tmp_path / "m.gguf"), "test", split_max_tensors=1)
    for i in range(3):
        w.add_tensor(f"t{i}", np.zeros((2, 4), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    parts = [str(p) for p in sorted(tmp_path.glob("m-*-of-*.gguf"))]
    assert len(parts) == 3
    release = tmp_path / "release"
    release.mkdir()
    (release / "params.json").write_text(json.dumps({"dim": HIDDEN}))
    serve_dir = serve.make_serve_dir(release, tmp_path / "serve", gguf=parts[1])

    opened = []

    def open_release(path, max_forget=None):
        opened.append(path)
        return View(len(gw.gguf_parts(path)))

    monkeypatch.setenv(serve.ENV_GGUF, "1")
    monkeypatch.delenv(serve.ENV_BF16, raising=False)
    monkeypatch.setattr(gw, "open_release", open_release)
    monkeypatch.setattr(fork_model, "map_ml5_weight_name", lambda name, sub: FORK_NAMES.get(name))
    monkeypatch.setattr(layer_pattern, "blocks_of_sublayers", lambda pattern: [])
    monkeypatch.setattr(serve, "_weight", cpu_weight)
    monkeypatch.setattr(serve, "_host_embedding", lambda model, view: None)
    monkeypatch.setattr(serve.M5Loader, "VIEW", None)
    monkeypatch.setattr(serve.M5Loader, "CLAMP", None)
    model = Model(serve)
    lines, log = Lines(), logging.getLogger("vllm.kaillm.mistral5")
    level = log.level
    log.addHandler(lines)
    log.setLevel(logging.INFO)
    try:
        serve.M5Loader(SimpleNamespace()).load_weights(model, SimpleNamespace(model=str(serve_dir), enforce_eager=True))
    finally:
        log.removeHandler(lines)
        log.setLevel(level)

    # the loader walked a linear and a router after resolving the GGUF
    assert isinstance(model.model.layers[0].mlp.gate, serve.M5Router)
    assert model.model.layers[0].self_attn.o_proj.m5_src == [(0, ROWS, "blk.0.attn_output.weight", 0, ROWS)]
    assert opened == [parts[0]]
    assert serve.STATS["gguf"] == parts[0] and serve.STATS["gguf_parts"] == 3
    loads = [m for m in lines.messages if m.startswith("kaiLLM mistral5_gguf load: ")]
    assert len(loads) == 1, lines.messages
    doc = json.loads(loads[0].split(": ", 1)[1])
    assert (doc["gguf"], doc["gguf_parts"], doc["gguf_arch"]) == (parts[0], 3, gw.ARCH)
