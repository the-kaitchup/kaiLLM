# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Mistral 5 Maya GGUF view (`maya_view.py`) and Agention Gyro trellis + Hadamard
(`inkling/tq_gyro.py`, `native/kernels/gguf_tq_gyro_moe.cu`).

Run on CPU without touching any GPU:
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=runtime-source:runtime-source/gguf-reader \
        /home/ubuntu/quant-mistral5/.venv-gpu/bin/python -m pytest tests/test_mistral5_maya_gyro.py -v
"""

from __future__ import annotations

import hashlib
import json
import math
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
from gguf import GGMLQuantizationType as T  # noqa: E402

from vllm_gguf_plugin.inkling import ggml_types as gt  # noqa: E402
from vllm_gguf_plugin.inkling import tq_gyro as tg  # noqa: E402
from vllm_gguf_plugin.mistral5 import experts as m5ex  # noqa: E402
from vllm_gguf_plugin.mistral5 import gguf_weights as gw  # noqa: E402
from vllm_gguf_plugin.mistral5 import linear as m5lin  # noqa: E402
from vllm_gguf_plugin.mistral5 import maya_view as mv  # noqa: E402
from vllm_gguf_plugin.weight_utils import open_fast_gguf_reader  # noqa: E402

FIXTURE = json.loads((ROOT / "tests/data/mistral5_public_ggufs.json").read_text())
EXPECTED_TQ_LUT_SHA256 = "ee481f151d8947ce8b08817fdf89d0a56d647b6435ceb3df0f079ea748e0e588"


# ---- helpers -----------------------------------------------------------------------------------------------------
class _Field:
    def __init__(self, value):
        self._value = value

    def contents(self):
        return self._value


def _header_reader(kv: dict, tensors: list[tuple[str, int, list[int]]]):
    gt.ensure_gguf_new_types()
    tg.ensure_gguf_tq_types()
    return SimpleNamespace(
        fields={k: _Field(v) for k, v in kv.items()},
        tensors=[
            SimpleNamespace(
                name=name,
                tensor_type=T(int(qtype)),
                shape=np.array(dims, dtype=np.int64),
                data=None,
            )
            for name, qtype, dims in tensors
        ],
    )


def _quantize_q8_0(w: np.ndarray) -> np.ndarray:
    """Reference Q8_0 packer for 2D/3D float32 array with last dim divisible by 32 -> uint8 bytes."""
    w = np.asarray(w, dtype=np.float32)
    assert w.shape[-1] % 32 == 0
    lead = w.shape[:-1]
    blocks = w.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 != 0.0)
    qs = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.reshape(*lead, (w.shape[-1] // 32) * 34)


def _to_bf16_u8(w: np.ndarray) -> np.ndarray:
    """Float32 array -> raw BF16 bytes (uint8 with last dim * 2)."""
    t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(torch.bfloat16)
    u16 = t.view(torch.int16).numpy().view(np.uint16)
    return np.ascontiguousarray(u16).view(np.uint8).reshape(*w.shape[:-1], w.shape[-1] * 2)


def _tiny_maya_params() -> dict:
    # 4 blocks covering every combination: M- (GDP + dense), M (GDP alone), *E (DSA + MoE), ME (GDP + MoE)
    return {
        "dim": 64,
        "head_dim": 16,
        "hidden_dim": 128,
        "n_heads": 4,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 96,
        "hybrid_layer_pattern": "M-M*EME",
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {"topk": 32, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "router_bias_space": "score",
            "renorm_strategy": "NORMALIZED_SIGMOID",
        },
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 16,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"lower_bound": None},
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    }


def _tiny_maya_kv(p: dict) -> dict:
    return {
        "general.architecture": "nemochonk",
        "general.name": "tiny-maya-test",
        "nemochonk.block_count": len(p["hybrid_layer_pattern"]),
        "nemochonk.embedding_length": p["dim"],
        "nemochonk.feed_forward_length": p["hidden_dim"],
        "nemochonk.attention.head_count": p["n_heads"],
        "nemochonk.attention.head_count_kv": p["n_kv_heads"],
        "nemochonk.attention.key_length": p["head_dim"],
        "nemochonk.attention.value_length": p["head_dim"],
        "nemochonk.attention.layer_norm_rms_epsilon": p["norm_eps"],
        "nemochonk.expert_count": p["moe"]["num_experts"],
        "nemochonk.expert_used_count": p["moe"]["num_experts_per_tok"],
        "nemochonk.expert_feed_forward_length": p["moe"]["expert_hidden_dim"],
        "nemochonk.expert_shared_count": p["moe"]["num_shared_experts"],
        "nemochonk.expert_weights_scale": p["moe"]["routed_scale"],
        "nemochonk.vocab_size": p["vocab_size"],
        "nemochonk.hybrid_layer_pattern": p["hybrid_layer_pattern"],
        "nemochonk.squared_relu_tanh_clamp_scale": p["squared_relu_tanh_clamp_scale"],
        "nemochonk.params_json": json.dumps(p),
        "nemochonk.params.dim": p["dim"],
        "nemochonk.params.dsa.n_heads": p["dsa"]["n_heads"],
        "nemochonk.params.dsa.head_dim": p["dsa"]["head_dim"],
        "nemochonk.params.dsa.topk": p["dsa"]["topk"],
        "nemochonk.params.dsa.norm_eps": p["dsa"]["norm_eps"],
        "nemochonk.params.gdp.conv_kernel_size": p["gdp"]["conv_kernel_size"],
        "nemochonk.params.gdp.n_qk_heads": p["gdp"]["n_qk_heads"],
        "nemochonk.params.gdp.n_v_heads": p["gdp"]["n_v_heads"],
        "nemochonk.params.gdp.qk_head_dim": p["gdp"]["qk_head_dim"],
        "nemochonk.params.gdp.v_head_dim": p["gdp"]["v_head_dim"],
        "nemochonk.params.gdp.num_householder": p["gdp"]["num_householder"],
        "nemochonk.params.gdp.decay.lower_bound": "null",
        "nemochonk.params.moe.expert_hidden_dim": p["moe"]["expert_hidden_dim"],
        "nemochonk.params.moe.expert_latent_dim": p["moe"]["expert_latent_dim"],
        "nemochonk.params.moe.num_experts": p["moe"]["num_experts"],
        "nemochonk.params.moe.num_experts_per_tok": p["moe"]["num_experts_per_tok"],
        "nemochonk.params.moe.num_shared_experts": p["moe"]["num_shared_experts"],
        "nemochonk.params.moe.routed_scale": p["moe"]["routed_scale"],
        "nemochonk.params.moe.router_bias_space": p["moe"]["router_bias_space"],
        "nemochonk.params.moe.renorm_strategy": p["moe"]["renorm_strategy"],
        "nemochonk.params.residual.wide_residual.num_residuals": 3,
        "nemochonk.params.residual.wide_residual.retention.max_forget": 0.1,
    }


def _add_kv_to_writer(w: gguf.GGUFWriter, kv: dict) -> None:
    for k, v in kv.items():
        if k == "general.architecture":
            continue
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, list):
            w.add_array(k, v)
        else:
            raise TypeError(f"unsupported kv type for {k}: {type(v)}")


def _build_tiny_maya_tensors(p: dict, seed: int = 7) -> tuple[list[tuple[str, np.ndarray, T, tuple[int, ...]]], dict[str, np.ndarray]]:
    """Return (gguf_tensor_specs, expected_fp32_values) for a tiny complete Maya model including qscale/mtp/vision."""
    rng = np.random.default_rng(seed)
    lay = mv.layout_from_kv(_tiny_maya_kv(p))
    dim = p["dim"]
    vocab = p["vocab_size"]
    S = 3
    H, K, V, hh, ck = lay.gdp_heads, lay.gdp_k, lay.gdp_v, lay.gdp_hh, p["gdp"]["conv_kernel_size"]
    nh, hd, nkv = p["n_heads"], p["head_dim"], p["n_kv_heads"]
    ih, idim = p["dsa"]["n_heads"], p["dsa"]["head_dim"]
    E, F, L = lay.n_experts, p["moe"]["expert_hidden_dim"], p["moe"]["expert_latent_dim"]
    dense_F = p["hidden_dim"]

    specs: list[tuple[str, np.ndarray, T, tuple[int, ...]]] = []
    truth: dict[str, np.ndarray] = {}

    def add_bf16(name: str, shape: tuple[int, ...], scale: float = 0.05):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        bf_bytes = _to_bf16_u8(arr)
        bf_val = torch.from_numpy(bf_bytes.view(np.int16).copy()).view(torch.bfloat16).float().numpy().reshape(shape)
        specs.append((name, bf_bytes, T.BF16, shape))
        truth[name] = bf_val

    def add_f32(name: str, shape: tuple[int, ...], scale: float = 0.05):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        specs.append((name, arr, T.F32, shape))
        truth[name] = arr

    def add_q8(name: str, shape: tuple[int, ...], scale: float = 0.05, with_qscale: bool = False):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        qbytes = _quantize_q8_0(arr)
        deq = gguf.quants.dequantize(qbytes, T.Q8_0).astype(np.float32).reshape(shape)
        specs.append((name, qbytes, T.Q8_0, shape))
        truth[name] = deq
        if with_qscale:
            # Tiny MXFP8 scale (~1e-4), matching live Maya-S where blk_max / qscale <= 448.
            qs = np.full((shape[0], shape[1] // 32), 2.0 ** -13, dtype=np.float32)
            specs.append((name[:-len(".weight")] + ".qscale_weight", qs, T.F32, qs.shape))

    add_q8("tok_embeddings.weight", (vocab, dim))
    add_q8("output.weight", (vocab, dim))
    add_bf16("norm.weight", (dim,), scale=1.0)
    add_bf16("wide_residual_readout.read_logit", (S,), scale=0.5)

    for b, (ms, fs) in enumerate(lay.sublayers):
        m = f"layers.{ms}"
        a = f"{m}.attention"
        add_bf16(f"{m}.attention_norm.weight", (dim,), scale=1.0)
        for cname in gw.conn_names(f"{m}.attention_connection"):
            add_bf16(cname, (S,), scale=0.5)
        if lay.recurrent[b]:
            add_q8(f"{a}.wq.weight", (H * K, dim))
            add_q8(f"{a}.wk.weight", (H * hh * K, dim))
            add_q8(f"{a}.wv.weight", (H * hh * V, dim))
            add_q8(f"{a}.wo_gate.weight", (H * V, dim))
            add_q8(f"{a}.wo.weight", (dim, H * V))
            add_bf16(f"{a}.w_decay.weight", (H, dim))
            add_bf16(f"{a}.w_beta.weight", (H * hh, dim))
            add_bf16(f"{a}.q_conv1d.weight", (H * K, ck))
            add_bf16(f"{a}.k_conv1d.weight", (H * hh * K, ck))
            add_bf16(f"{a}.v_conv1d.weight", (H * hh * V, ck))
            add_bf16(f"{a}.decay.A_log", (H,), scale=0.5)
            add_bf16(f"{a}.decay.dt_bias", (H,), scale=0.5)
            add_bf16(f"{a}.o_norm.weight", (H * V,), scale=1.0)
        else:
            add_q8(f"{a}.wq.weight", (nh * hd, dim), with_qscale=True)
            add_bf16(f"{a}.wk.weight", (nkv * hd, dim))
            # Also attach a qscale_weight to a BF16 tensor (matches Maya-S layers.5.attention.wk)
            qs_bf = np.full((nkv * hd, dim // 32), 2.0 ** -12, dtype=np.float32)
            specs.append((f"{a}.wk.qscale_weight", qs_bf, T.F32, qs_bf.shape))
            add_bf16(f"{a}.wv.weight", (nkv * hd, dim))
            add_q8(f"{a}.wo.weight", (dim, nh * hd), with_qscale=True)
            idx = f"{a}.indexer"
            add_bf16(f"{idx}.q_input_norm.weight", (dim,), scale=1.0)
            add_bf16(f"{idx}.q_input_norm.bias", (dim,))
            add_bf16(f"{idx}.k_norm.weight", (idim,), scale=1.0)
            add_bf16(f"{idx}.k_norm.bias", (idim,))
            add_bf16(f"{idx}.wq_b.weight", (ih * idim, dim))
            add_bf16(f"{idx}.wk.weight", (idim, dim))
            add_bf16(f"{idx}.weights_proj.weight", (ih, dim))

        kind = lay.ffn_kind(b)
        if kind == "dense":
            f = f"layers.{fs}"
            add_bf16(f"{f}.ffn_norm.weight", (dim,), scale=1.0)
            for cname in gw.conn_names(f"{f}.ffn_connection"):
                add_bf16(cname, (S,), scale=0.5)
            add_q8(f"{f}.ffn.ffn.w1.weight", (dense_F, dim), with_qscale=True)
            add_q8(f"{f}.ffn.ffn.w2.weight", (dim, dense_F), with_qscale=True)
        elif kind == "moe":
            add_bf16(f"{m}.ffn_norm.weight", (dim,), scale=1.0)
            for cname in gw.conn_names(f"{m}.ffn_connection"):
                add_bf16(cname, (S,), scale=0.5)
            add_bf16(f"{m}.shortcut_moe_reader.read_logit", (S,), scale=0.5)
            add_bf16(f"{m}.shortcut_moe_pre_norm.weight", (dim,), scale=1.0)
            add_bf16(f"{m}.gate.weight", (E, dim))
            add_f32(f"{m}.router_biases", (E,))
            add_bf16(f"{m}.routed_expert_down_proj.weight", (L, dim))
            add_bf16(f"{m}.routed_expert_norm.weight", (L,), scale=1.0)
            add_bf16(f"{m}.routed_expert_up_proj.weight", (dim, L))
            w1_name, w2_name = mv.expert_tensor_names_for_sublayer(ms)
            add_q8(w1_name, (E, F, L))
            add_q8(w2_name, (E, L, F))
            add_q8(f"{m}.shared_experts.w1.weight", (F, dim), with_qscale=True)
            add_q8(f"{m}.shared_experts.w2.weight", (dim, F), with_qscale=True)

    # Add inline MTP + vision tensors that must be cleanly skipped
    mtp_w = np.zeros((dim, dim * 2), dtype=np.float32)
    specs.append(("mtp_linear.weight", _quantize_q8_0(mtp_w), T.Q8_0, (dim, dim * 2)))
    specs.append(("mtp_linear.qscale_weight", np.ones((dim, (dim * 2) // 32), dtype=np.float32), T.F32, (dim, (dim * 2) // 32)))
    specs.append(("mtp_norm.weight", _to_bf16_u8(np.ones((dim,), dtype=np.float32)), T.BF16, (dim,)))
    specs.append(("mtp_layers.0.attention_norm.weight", _to_bf16_u8(np.ones((dim,), dtype=np.float32)), T.BF16, (dim,)))
    specs.append(("vision.patch_conv.weight", _to_bf16_u8(np.zeros((16, 16), dtype=np.float32)), T.BF16, (16, 16)))
    return specs, truth


def _write_gguf(path: Path, kv: dict, specs: list[tuple[str, np.ndarray, T, tuple[int, ...]]]) -> None:
    writer = gguf.GGUFWriter(str(path), kv["general.architecture"])
    _add_kv_to_writer(writer, kv)
    for name, data, qtype, _logical_shape in specs:
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# ---- Part 1: Maya tests ------------------------------------------------------------------------------------------
def test_is_maya_gguf_detection():
    p = _tiny_maya_params()
    kv = _tiny_maya_kv(p)
    maya_r = _header_reader(
        kv,
        [("tok_embeddings.weight", 8, [64, 96]), ("layers.0.attention.wq.weight", 8, [64, 32])],
    )
    assert mv.is_maya_gguf(maya_r) is True

    upstream_nc = _header_reader(
        {"general.architecture": "nemochonk"},
        [("token_embd.weight", 14, [64, 96]), ("blk.0.attn_norm.weight", 0, [64])],
    )
    assert mv.is_maya_gguf(upstream_nc) is False

    m5_r = _header_reader(
        {"general.architecture": "mistral5"},
        [("tok_embeddings.weight", 8, [64, 96])],
    )
    assert mv.is_maya_gguf(m5_r) is False


def test_maya_full_nano_layout_names_shapes_and_skips():
    params = FIXTURE["params"]
    kv = {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": len(params["hybrid_layer_pattern"]),
        "nemochonk.embedding_length": params["dim"],
        "nemochonk.feed_forward_length": params["hidden_dim"],
        "nemochonk.attention.head_count": params["n_heads"],
        "nemochonk.attention.head_count_kv": params["n_kv_heads"],
        "nemochonk.attention.key_length": params["head_dim"],
        "nemochonk.attention.value_length": params["head_dim"],
        "nemochonk.attention.layer_norm_rms_epsilon": params["norm_eps"],
        "nemochonk.expert_count": params["moe"]["num_experts"],
        "nemochonk.expert_used_count": params["moe"]["num_experts_per_tok"],
        "nemochonk.expert_feed_forward_length": params["moe"]["expert_hidden_dim"],
        "nemochonk.expert_shared_count": params["moe"]["num_shared_experts"],
        "nemochonk.expert_weights_scale": params["moe"]["routed_scale"],
        "nemochonk.vocab_size": params["vocab_size"],
        "nemochonk.hybrid_layer_pattern": params["hybrid_layer_pattern"],
        "nemochonk.squared_relu_tanh_clamp_scale": params["squared_relu_tanh_clamp_scale"],
        "nemochonk.params_json": json.dumps(params),
    }
    lay = mv.layout_from_kv(kv)
    assert lay.n_blocks == 40
    assert sum(1 for b in range(lay.n_blocks) if lay.ffn_kind(b) == "moe") == 28
    assert sum(1 for b in range(lay.n_blocks) if lay.ffn_kind(b) == "dense") == 4

    # Build a full 95B Maya header from name_map + qscale_weight + mtp + vision tensors
    dim, S = params["dim"], 3
    g, d, m = params["gdp"], params["dsa"], params["moe"]
    H, K, Vh, r, ck = g["n_v_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
    E, F, L = m["num_experts"], m["expert_hidden_dim"], m["expert_latent_dim"]
    nh, hd, nkv = params["n_heads"], params["head_dim"], params["n_kv_heads"]

    def ne_of(name: str) -> list[int]:
        if name in ("tok_embeddings.weight", "output.weight"):
            return [dim, params["vocab_size"]]
        if name == "norm.weight":
            return [dim]
        if name == "wide_residual_readout.read_logit":
            return [S]
        sub, rest = re.match(r"layers\.(\d+)\.(.+)$", name).groups()
        gdp = params["hybrid_layer_pattern"][int(sub)] == "M"
        if rest.endswith(("read_logit", "write_logit", "retention_logit")):
            return [S]
        if rest == "experts.w1.weight":
            return [L, F, E]
        if rest == "experts.w2.weight":
            return [F, L, E]
        tbl = {
            "attention_norm.weight": [dim], "ffn_norm.weight": [dim],
            "attention.wq.weight": [dim, H * K] if gdp else [dim, nh * hd],
            "attention.wk.weight": [dim, H * r * K] if gdp else [dim, nkv * hd],
            "attention.wv.weight": [dim, H * r * Vh] if gdp else [dim, nkv * hd],
            "attention.wo.weight": [H * Vh, dim] if gdp else [nh * hd, dim],
            "attention.wo_gate.weight": [dim, H * Vh], "attention.w_decay.weight": [dim, H],
            "attention.w_beta.weight": [dim, H * r],
            "attention.q_conv1d.weight": [ck, H * K], "attention.k_conv1d.weight": [ck, H * r * K],
            "attention.v_conv1d.weight": [ck, H * r * Vh],
            "attention.decay.A_log": [H], "attention.decay.dt_bias": [H], "attention.o_norm.weight": [H * Vh],
            "attention.indexer.wq_b.weight": [dim, d["n_heads"] * d["head_dim"]],
            "attention.indexer.wk.weight": [dim, d["head_dim"]],
            "attention.indexer.weights_proj.weight": [dim, d["n_heads"]],
            "attention.indexer.q_input_norm.weight": [dim], "attention.indexer.q_input_norm.bias": [dim],
            "attention.indexer.k_norm.weight": [d["head_dim"]], "attention.indexer.k_norm.bias": [d["head_dim"]],
            "ffn.ffn.w1.weight": [dim, params["hidden_dim"]], "ffn.ffn.w2.weight": [params["hidden_dim"], dim],
            "gate.weight": [dim, E], "router_biases": [E],
            "routed_expert_down_proj.weight": [dim, L], "routed_expert_up_proj.weight": [L, dim],
            "routed_expert_norm.weight": [L], "shortcut_moe_pre_norm.weight": [dim],
            "shared_experts.w1.weight": [dim, F], "shared_experts.w2.weight": [F, dim],
        }
        return tbl[rest]

    tensors: list[tuple[str, int, list[int]]] = []
    for gname, entry in mv.name_map(lay).items():
        ne = ne_of(gname)
        qtype = 21 if entry[0] == "experts" else (8 if len(ne) == 2 and ne[0] % 32 == 0 else 30)
        tensors.append((gname, qtype, ne))
    tensors.append(("layers.5.attention.wq.qscale_weight", 0, [96, 4096]))
    tensors.append(("mtp_layers.0.attention.wq.weight", 8, [3072, 4096]))
    tensors.append(("mtp_linear.weight", 8, [6144, 3072]))
    tensors.append(("vision.layers.0.attention.wq.weight", 30, [2048, 2048]))

    view = mv.MayaRelease(_header_reader(kv, tensors))
    assert view.hparam_mismatches(params) == []
    assert "token_embd.weight" in view.entries
    assert view.raw_tensor_name("token_embd.weight") == "tok_embeddings.weight"
    assert view.matmul_rows("layers.0.attention.q_conv1d.weight") is None
    assert view.matmul_rows("layers.0.attention.wq.weight") == [H * K]
    assert len(view.skipped) == 4
    assert view.stats["skipped_qscale"] == 1
    assert view.stats["skipped_mtp"] == 2
    assert view.stats["skipped_vision"] == 1
    assert view.expert_tensor_names(3) == ("layers.5.experts.w1.weight", "layers.5.experts.w2.weight")
    assert view.expert_tensor_names(5, by_sublayer=True) == ("layers.5.experts.w1.weight", "layers.5.experts.w2.weight")
    assert view.block_of_expert_tensor("layers.5.experts.w1.weight") == 3
    assert view.block_of_expert_tensor("layers.5.experts.w2.weight") == 3
    assert len(view.moe_blocks()) == 28

    # Unknown tensor must fail strictly
    tensors_bad = tensors + [("mystery.tensor.weight", 0, [32])]
    with pytest.raises(KeyError, match="mystery.tensor.weight"):
        mv.MayaRelease(_header_reader(kv, tensors_bad))


def test_maya_binary_gguf_values_qscale_ignored_and_experts_cpu(tmp_path: Path):
    p = _tiny_maya_params()
    kv = _tiny_maya_kv(p)
    specs, truth = _build_tiny_maya_tensors(p)
    path = tmp_path / "tiny-maya.gguf"
    _write_gguf(path, kv, specs)

    reader = open_fast_gguf_reader(path)
    assert mv.is_maya_gguf(reader)
    view = mv.MayaRelease(reader)
    assert view.hparam_mismatches(p) == []
    assert view.stats["skipped_qscale"] > 0
    assert view.stats["skipped_mtp"] > 0
    assert view.stats["skipped_vision"] == 1

    # Verify raw parameters and unscaled weights (qscale_weight MUST NOT shrink BF16 or Q8_0 matrices)
    for name in (
        "tok_embeddings.weight",
        "norm.weight",
        "output.weight",
        "wide_residual_readout.read_logit",
        "layers.0.attention.decay.A_log",
        "layers.0.attention.q_conv1d.weight",
        "layers.1.ffn.ffn.w1.weight",       # Q8_0 with qscale_weight=2^-13
        "layers.3.attention.wq.weight",     # Q8_0 with qscale_weight=2^-13
        "layers.3.attention.wk.weight",     # BF16 with qscale_weight=2^-12
    ):
        got = view.get(name).numpy()
        np.testing.assert_allclose(got, truth[name], atol=1e-6, rtol=1e-6)

    # Verify matrix_rows -> GGUFWeight -> gguf_linear on CPU matches exact unscaled matrix
    for gname in ("layers.3.attention.wq.weight", "layers.3.attention.wk.weight"):
        nrows = view.matmul_rows(gname)[0]
        raw, qtype, cols, scale = view.matrix_rows(gname, 0, nrows)
        assert scale is None
        w = m5lin.GGUFWeight.from_numpy(raw, qtype, nrows, cols, scale, "cpu")
        x = torch.randn(3, cols, dtype=torch.float32)
        y = m5lin.gguf_linear(x, w, "auto", fp32=True)
        y_ref = x @ torch.from_numpy(truth[gname]).t()
        torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)

    # Verify routed experts load via expert_tensor_names() and match truth through Relu2Experts
    assert view.moe_blocks() == [2, 3]
    for blk in view.moe_blocks():
        w1_name, w2_name = view.expert_tensor_names(blk)
        up = m5ex.expert_stage(view.reader, w1_name, view.manifest, device="cpu")
        down = m5ex.expert_stage(view.reader, w2_name, view.manifest, device="cpu")
        relu2 = m5ex.Relu2Experts(up, down, clamp=16.0)
        for e in range(p["moe"]["num_experts"]):
            w1_got, w2_got = relu2.dense(e)
            np.testing.assert_allclose(w1_got.numpy(), truth[w1_name][e], atol=1e-6)
            np.testing.assert_allclose(w2_got.numpy(), truth[w2_name][e], atol=1e-6)
        z = torch.randn(2, p["moe"]["expert_latent_dim"], dtype=torch.float32)
        ids = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
        weights = torch.tensor([[1.2, 1.96], [2.0, 1.16]], dtype=torch.float32)
        out = relu2.run(z, ids, weights)
        assert out.shape == (2, p["moe"]["expert_latent_dim"])
        assert torch.isfinite(out).all()


def test_maya_split_gguf_two_parts(tmp_path: Path):
    p = _tiny_maya_params()
    kv = _tiny_maya_kv(p)
    specs, truth = _build_tiny_maya_tensors(p, seed=11)

    trunk_specs = [s for s in specs if not s[0].startswith(("mtp_", "vision."))]
    tail_specs = [s for s in specs if s[0].startswith(("mtp_", "vision."))]
    total = len(trunk_specs) + len(tail_specs)

    p1 = tmp_path / "tiny-maya-00001-of-00002.gguf"
    p2 = tmp_path / "tiny-maya-00002-of-00002.gguf"
    kv1 = {**kv, "split.no": 0, "split.count": 2, "split.tensors.count": total}
    kv2 = {"general.architecture": "nemochonk", "split.no": 1, "split.count": 2, "split.tensors.count": total}
    _write_gguf(p1, kv1, trunk_specs)
    _write_gguf(p2, kv2, tail_specs)

    reader = gw.open_gguf(p1)
    assert len(reader.parts) == 2
    assert mv.is_maya_gguf(reader)
    view = mv.MayaRelease(reader)
    assert view.stats["skipped_mtp"] > 0
    assert view.stats["skipped_vision"] == 1
    np.testing.assert_allclose(view.get("norm.weight").numpy(), truth["norm.weight"], atol=1e-6)


def test_maya_hparam_mismatches():
    p = _tiny_maya_params()
    kv = _tiny_maya_kv(p)
    assert mv.hparam_mismatches(kv, p) == []

    p_bad = json.loads(json.dumps(p))
    p_bad["dim"] = 999
    p_bad["moe"]["routed_scale"] = 2.0
    bad = mv.hparam_mismatches(kv, p_bad)
    assert any("dim:" in b for b in bad)
    assert any("moe.routed_scale:" in b for b in bad)

    kv_bad = dict(kv)
    kv_bad["nemochonk.params.moe.renorm_strategy"] = "SOFTMAX"
    bad2 = mv.hparam_mismatches(kv_bad, p)
    assert any("moe.renorm_strategy" in b for b in bad2)


# ---- Part 2: Gyro TQ & Hadamard tests ----------------------------------------------------------------------------
def _scalar_dequant_tq_block(block: bytes, ggml_type: int) -> np.ndarray:
    """Independent scalar bit-by-bit reference matching Agention Strata ggml-common-tq.h & tq_states.hpp."""
    kb = {tg.TQ2_T: 8, tg.TQK6: 6, tg.TQK7: 7}[ggml_type]
    nb = 4 * kb
    assert len(block) == 2 + nb
    d = float(np.frombuffer(block[:2], dtype=np.float16)[0])
    qs = block[2:]
    out = np.empty(128, dtype=np.float32)
    lut_f32 = np.asarray(tg.TQ_LUT_F16, dtype=np.uint16).view(np.float16).astype(np.float32)
    for t in range(32):
        if kb == 8:
            st = ((qs[(t + 31) % 32] << 8) | qs[t]) & 0x7FFF
        else:
            off = (31 - t) * kb
            b0 = off >> 3
            w = qs[b0] | (qs[(b0 + 1) % nb] << 8) | (qs[(b0 + 2) % nb] << 16)
            st = (w >> (off & 7)) & 0x7FFF
        h = (st * 0x9E3779B1) & 0xFFFFFFFF
        p0 = h >> 21
        p1 = (h >> 10) & 2047
        out[4 * t + 0] = np.float32(lut_f32[2 * p0 + 0]) * np.float32(d)
        out[4 * t + 1] = np.float32(lut_f32[2 * p0 + 1]) * np.float32(d)
        out[4 * t + 2] = np.float32(lut_f32[2 * p1 + 0]) * np.float32(d)
        out[4 * t + 3] = np.float32(lut_f32[2 * p1 + 1]) * np.float32(d)
    return out


def _dense_sylvester_hadamard(n: int) -> torch.Tensor:
    idx = torch.arange(n, dtype=torch.int64)
    pop = torch.zeros((n, n), dtype=torch.int64)
    bits = idx[:, None] & idx[None, :]
    for shift in range(n.bit_length()):
        pop += (bits >> shift) & 1
    return torch.where((pop & 1) == 1, -1.0, 1.0) / math.sqrt(float(n))


def test_tq_constants_lut_and_gguf_registration():
    assert tg.TQ2_T == 144
    assert tg.TQK6 == 145
    assert tg.TQK7 == 146
    assert tg.TQ_BLOCK == {144: (128, 34), 145: (128, 26), 146: (128, 30)}
    assert tg.TQ_TYPES == frozenset({144, 145, 146})
    assert len(tg.TQ_LUT_F16) == 4096

    raw = struct.pack("<4096H", *tg.TQ_LUT_F16)
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_TQ_LUT_SHA256
    f32 = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    assert np.isfinite(f32).all()

    tg.ensure_gguf_tq_types()
    tg.ensure_gguf_tq_types()  # idempotent
    for val, name in ((144, "TQ2_T"), (145, "TQK6"), (146, "TQK7")):
        member = gguf.GGMLQuantizationType(val)
        assert member.name == name
        assert gguf.GGML_QUANT_SIZES[member] == tg.TQ_BLOCK[val]


@pytest.mark.parametrize("qtype", [tg.TQ2_T, tg.TQK6, tg.TQK7])
def test_dequantize_tq_bit_exact_against_scalar_ref(qtype: int):
    rng = np.random.default_rng(100 + qtype)
    _, bsz = tg.TQ_BLOCK[qtype]
    rows, nb_row = 5, 3
    raw = rng.integers(0, 256, size=(rows, nb_row, bsz), dtype=np.uint8)
    # Include positive, negative, zero, and subnormal fp16 scales
    scales = rng.uniform(-0.15, 0.15, size=(rows, nb_row)).astype(np.float16)
    scales[0, 0] = np.float16(0.0)
    scales[0, 1] = np.float16(6e-8)
    scales[1, 0] = np.float16(-1.25)
    raw[:, :, :2] = scales.view(np.uint8).reshape(rows, nb_row, 2)

    packed_2d = raw.reshape(rows, nb_row * bsz)
    got = tg.dequantize_tq(torch.from_numpy(packed_2d), qtype).numpy()
    ref = np.empty((rows, nb_row * 128), dtype=np.float32)
    for r in range(rows):
        for b in range(nb_row):
            ref[r, 128 * b:128 * (b + 1)] = _scalar_dequant_tq_block(bytes(raw[r, b]), qtype)

    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))
    # Verify optional n_values trim
    trimmed = tg.dequantize_tq(torch.from_numpy(packed_2d), qtype, n_values=200)
    assert trimmed.shape == (rows, 200)
    assert np.array_equal(trimmed.numpy().view(np.uint32), ref[:, :200].view(np.uint32))


def test_fwht_block_128_and_hadamard_rotate_exactness():
    H128 = _dense_sylvester_hadamard(128).to(torch.float32)
    # Verify H128 is symmetric and orthonormal
    torch.testing.assert_close(H128, H128.t(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(H128 @ H128, torch.eye(128), atol=1e-5, rtol=1e-5)

    g = torch.Generator().manual_seed(123)
    for shape in ((128,), (3, 768), (2, 4, 4096)):
        x = torch.randn(shape, generator=g, dtype=torch.float32)
        y = tg.fwht_block_128(x)
        assert y.shape == x.shape and y.dtype == torch.float32

        # Dense reference per 128-element block
        nb = shape[-1] // 128
        y_ref = (x.reshape(*shape[:-1], nb, 128) @ H128.t()).reshape(shape)
        torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)

        # Involution & norm preservation
        torch.testing.assert_close(tg.fwht_block_128(y), x, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)

    # Check exact sign + H_128 order: y = H_128(sign * x), NOT sign * H_128(x)
    x = torch.randn(4, 256, generator=g, dtype=torch.float32)
    s = torch.where(torch.randint(0, 2, (256,), generator=g) == 0, -1.0, 1.0)
    rot = tg.hadamard_rotate(x, s, 128)
    expected = tg.fwht_block_128(x * s)
    wrong_order = tg.fwht_block_128(x) * s
    torch.testing.assert_close(rot, expected, atol=1e-6, rtol=1e-6)
    assert float((rot - wrong_order).abs().max()) > 1.0


def test_parse_prism_hadamard_valid_and_invalid():
    # Absent -> empty map with block_size=0
    empty = tg.parse_prism_hadamard({"general.architecture": "nemochonk"})
    assert isinstance(empty, dict)
    assert len(empty) == 0
    assert empty.block_size == 0
    assert empty.sign_for("blk.3.ffn_up_exps.weight", 768) is None

    # Realistic Gyro-M-Fast explicit metadata
    moe_blks = [3, 4, 5, 7, 8, 9, 10]
    eff = [4096 if i in moe_blks else 0 for i in range(12)]
    names = [f"blk.{b}.ffn_down_exps.weight" for b in moe_blks] + [f"blk.{b}.ffn_up_exps.weight" for b in moe_blks]
    rng = np.random.default_rng(77)
    s768 = rng.choice([-1, 1], size=768).astype(np.int32)
    s4096 = rng.choice([-1, 1], size=4096).astype(np.int32)
    kv = {
        "general.architecture": "nemochonk",
        "nemochonk.moe_latent_size": 768,
        "nemochonk.expert_feed_forward_length": eff,
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": 128,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.sign_mode": "explicit",
        "prism.hadamard.sign_widths": [768, 4096],
        "prism.hadamard.sign_values": np.concatenate([s768, s4096]),
        "prism.hadamard.weight_names": names,
    }
    hmap = tg.parse_prism_hadamard(kv)
    assert isinstance(hmap, dict)
    assert hmap.block_size == 128
    assert len(hmap) == len(names)
    torch.testing.assert_close(hmap["blk.3.ffn_up_exps.weight"], torch.from_numpy(s768.astype(np.float32)))
    torch.testing.assert_close(hmap["blk.3.ffn_down_exps.weight"], torch.from_numpy(s4096.astype(np.float32)))
    assert hmap.sign_for("blk.0.ffn_up.weight", 3072) is None

    # Identity mode
    kv_id = {k: v for k, v in kv.items() if k not in ("prism.hadamard.sign_widths", "prism.hadamard.sign_values")}
    kv_id["prism.hadamard.sign_mode"] = "identity"
    hmap_id = tg.parse_prism_hadamard(kv_id)
    assert hmap_id.block_size == 128
    torch.testing.assert_close(hmap_id["blk.3.ffn_up_exps.weight"], torch.ones(768))

    # Validation failures
    bad_cases = [
        {"prism.hadamard.version": 2},
        {"prism.hadamard.block_size": 96},
        {"prism.hadamard.transform": "dct"},
        {"prism.hadamard.axis": "output-first-dimension"},
        {"prism.hadamard.sign_mode": "random"},
        {"prism.hadamard.inverse_weight_names": ["token_embd.weight"]},
        {"prism.hadamard.weight_names": []},
        {"prism.hadamard.weight_names": ["blk.3.ffn_up_exps.weight", "blk.3.ffn_up_exps.weight"]},
        {"prism.hadamard.sign_widths": [768]},
        {"prism.hadamard.sign_values": [2] * (768 + 4096)},
    ]
    for patch in bad_cases:
        with pytest.raises(ValueError):
            tg.parse_prism_hadamard({**kv, **patch})


@pytest.mark.parametrize("qtype", [tg.TQ2_T, tg.TQK6, tg.TQK7])
def test_gyro_expert_stage_run_dense_and_relu2_equivalence(qtype: int):
    rng = np.random.default_rng(200 + qtype)
    _, bsz = tg.TQ_BLOCK[qtype]
    E, F, L = 4, 256, 256
    raw_up = rng.integers(0, 256, size=(E, F, (L // 128) * bsz), dtype=np.uint8)
    raw_dn = rng.integers(0, 256, size=(E, L, (F // 128) * bsz), dtype=np.uint8)
    for arr in (raw_up, raw_dn):
        nb = arr.shape[-1] // bsz
        sc = rng.uniform(0.01, 0.05, size=(E, arr.shape[1], nb)).astype(np.float16)
        arr.reshape(E, arr.shape[1], nb, bsz)[:, :, :, :2] = sc.view(np.uint8).reshape(E, arr.shape[1], nb, 2)

    s_up = torch.from_numpy(rng.choice([-1.0, 1.0], size=L).astype(np.float32))
    s_dn = torch.from_numpy(rng.choice([-1.0, 1.0], size=F).astype(np.float32))

    up = tg.GyroExpertStage(qtype, torch.from_numpy(raw_up), F, L, sign=s_up, block_size=128)
    dn = tg.GyroExpertStage(qtype, torch.from_numpy(raw_dn), L, F, sign=s_dn, block_size=128)
    assert up.E == E and up.rows == F and up.cols == L
    assert up.nbytes == raw_up.nbytes + L * 4
    assert up.to("cpu") is up

    # Verify run() vs dense() equivalence (including massive spiky channel & padding slot id=-1)
    T_tok, k = 3, 2
    z = torch.randn(T_tok, L, dtype=torch.float32)
    z[:, 17] = 40.0
    ids = torch.tensor([[0, 2], [3, -1], [1, 0]], dtype=torch.int32)
    weights = torch.tensor([[1.5, 1.66], [3.16, 0.0], [1.1, 2.06]], dtype=torch.float32)

    h_run = up.run(z, ids, shared=True)
    assert h_run.shape == (T_tok * k, F)
    assert torch.all(h_run[3] == 0.0)  # padding slot id=-1

    # Compare against effective un-rotated dense(e)
    for slot in range(T_tok * k):
        e = int(ids.reshape(-1)[slot])
        if e < 0:
            continue
        ref = z[slot // k] @ up.dense(e, torch.float32).t()
        torch.testing.assert_close(h_run[slot], ref, atol=1e-4, rtol=1e-4)

    # Forgetting rotation must disagree strongly!
    up_unrot = tg.GyroExpertStage(qtype, torch.from_numpy(raw_up), F, L, sign=None, block_size=0)
    h_wrong = up_unrot.run(z, ids, shared=True)
    rel_err = float((h_run[0] - h_wrong[0]).norm() / h_run[0].norm())
    assert rel_err > 0.5

    # Full Relu2Experts pipeline: Relu2Experts.run (uses dense() on CPU) == manual GyroExpertStage.run chain
    relu2 = m5ex.Relu2Experts(up, dn, clamp=16.0)
    y_relu2 = relu2.run(z, ids, weights)
    pad = ids < 0
    safe = ids.clamp_min(0)
    w_mask = weights.masked_fill(pad, 0.0)
    h_manual = up.run(z, safe, shared=True)
    a_manual = m5ex.clamped_relu2(h_manual, 16.0)
    y_slots = dn.run(a_manual, safe, shared=False)
    y_manual = (y_slots.view(T_tok, k, L) * w_mask[..., None]).sum(dim=1)
    torch.testing.assert_close(y_relu2, y_manual, atol=1e-4, rtol=1e-4)


def test_gyro_binary_gguf_roundtrip_and_sharding(tmp_path: Path):
    tg.ensure_gguf_tq_types()
    rng = np.random.default_rng(303)
    E, F, L = 4, 256, 128
    _, bsz_up = tg.TQ_BLOCK[tg.TQK6]
    _, bsz_dn = tg.TQ_BLOCK[tg.TQK7]

    raw_up = rng.integers(0, 256, size=(E, F, (L // 128) * bsz_up), dtype=np.uint8)
    raw_dn = rng.integers(0, 256, size=(E, L, (F // 128) * bsz_dn), dtype=np.uint8)
    sc_bytes = np.array([0.02], dtype=np.float16).view(np.uint8)
    raw_up[:, :, :2] = sc_bytes
    raw_dn.reshape(E, L, F // 128, bsz_dn)[:, :, :, :2] = sc_bytes

    s_up = rng.choice([-1, 1], size=L).astype(np.int32)
    s_dn = rng.choice([-1, 1], size=F).astype(np.int32)
    kv = {
        "general.architecture": "nemochonk",
        "nemochonk.moe_latent_size": L,
        "nemochonk.expert_feed_forward_length": [0, F],
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": 128,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.sign_mode": "explicit",
        "prism.hadamard.sign_widths": [L, F],
        "prism.hadamard.sign_values": np.concatenate([s_up, s_dn]).tolist(),
        "prism.hadamard.weight_names": ["blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"],
    }
    path = tmp_path / "tiny-gyro.gguf"
    _write_gguf(
        path,
        kv,
        [
            ("blk.1.ffn_up_exps.weight", raw_up, T(tg.TQK6), (E, F, L)),
            ("blk.1.ffn_down_exps.weight", raw_dn, T(tg.TQK7), (E, L, F)),
        ],
    )

    reader = open_fast_gguf_reader(path)
    hmap = tg.parse_prism_hadamard_from_reader(reader)
    assert hmap.block_size == 128
    assert set(hmap.keys()) == {"blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"}

    tmap = {t.name: t for t in reader.tensors}
    up_full = tg.gyro_expert_stage(tmap["blk.1.ffn_up_exps.weight"], hmap)
    up_shard = tg.gyro_expert_stage(tmap["blk.1.ffn_up_exps.weight"], hmap, expert_indices=[1, 3])
    assert up_shard.E == 2
    torch.testing.assert_close(up_shard.dense(0), up_full.dense(1))
    torch.testing.assert_close(up_shard.dense(1), up_full.dense(3))


def test_cuda_source_lut_and_exports_match_python():
    cu_text = tg.SOURCE.read_text(encoding="utf-8")
    m = re.search(r"k_tq_lut_f16\[4096\]\s*=\s*\{(.*?)\};", cu_text, re.S)
    assert m is not None
    cu_vals = tuple(int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1)))
    assert cu_vals == tg.TQ_LUT_F16

    for sym in (
        "tq_gyro_fwht128_sign_bf16",
        "tq_gyro_fwht128_sign_f16",
        "tq_gyro_fwht128_sign_f32",
        "tq_gyro_moe_gemv_bf16",
        "tq_gyro_moe_gemv_f16",
        "tq_gyro_moe_gemv_f32",
        "tq_gyro_moe_gemv_grouped_bf16",
        "tq_gyro_moe_gemv_grouped_f16",
        "tq_gyro_moe_gemv_grouped_f32",
        "tq_gyro_dequant_experts_bf16",
        "tq_gyro_dequant_experts_f16",
        "tq_gyro_dequant_experts_f32",
    ):
        assert f'extern "C" int {sym}(' in cu_text
