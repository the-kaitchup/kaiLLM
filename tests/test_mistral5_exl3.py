# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Mistral 5 / NemoChonk EXL3 support (`vllm_gguf_plugin.mistral5.exl3_view`).

Covers:
  1. `is_mistral5_exl3_dir` detection (positive & negative cases).
  2. Full 40-block HF -> 72-sublayer Mistral release mapping completeness for the exact
     `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3` 95B layout (all 29,728 release tensors
     checked against `tests/data/mistral5_public_ggufs.json` AND Mistral vLLM fork's
     `map_ml5_weight_name`, plus `params_dict()` compatibility with `adapt_config_dict`,
     skipping vision tower and MTP draft tensors, with zero unmapped keys).
  3. Exact CPU dequantization of `embed_tokens.{signs,trellis}` (ExLlamaV3 256-wide rotated
     `mul1` tail-biting ring trellis) across bitrates K=2,3,4,6,8, non-256-aligned hidden sizes,
     multi-chunk streaming & TP vocab row slicing, plus unquantized dense embedding fallback.
  4. `M5EXL3LinearPart` forward (`fp32=False` and `fp32=True`), 128-aligned and non-128-aligned
     row/col slicing, chained slicing, `row_perm` permutation, and dense F16/BF16/F32 parity
     against `exl3_dequant_cpu`.
  5. `M5EXL3ExpertStage` (uniform single-stack AND mixed-bpw / mixed-codebook buckets) +
     `Relu2Experts` forward parity on CPU, including TP/EP contiguous and arbitrary `expert_map`
     sharding via `M5EXL3View.build_experts`.

Run on CPU only (zero GPU touch):
    CUDA_VISIBLE_DEVICES="" /home/ubuntu/quant-mistral5/.venv-gpu/bin/python -m pytest tests/test_mistral5_exl3.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = REPO_ROOT / "runtime-source"
for _p in (str(REPO_ROOT), str(RUNTIME_ROOT), str(RUNTIME_ROOT / "gguf-reader")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vllm_gguf_plugin.exl3.format import (
    CODEBOOK_3INST,
    CODEBOOK_MCG,
    CODEBOOK_MUL1,
    EXL3LayerSpec,
    EXL3ModelIndex,
    exl3_dequant_cpu,
)
from vllm_gguf_plugin.exl3.quant_config import PackedEXL3Part
from vllm_gguf_plugin.mistral5 import describe as describe_m5_params
from vllm_gguf_plugin.mistral5 import is_mistral5_params
from vllm_gguf_plugin.mistral5.experts import Relu2Experts, clamped_relu2, route
from vllm_gguf_plugin.mistral5.exl3_view import (
    ARCH,
    FORMAT_NAME,
    M5EXL3ExpertStage,
    M5EXL3LinearPart,
    M5EXL3View,
    decode_exl3_embedding_rows,
    is_mistral5_exl3_dir,
    open_exl3_view,
)

NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
FIXTURE_PATH = REPO_ROOT / "tests" / "data" / "mistral5_public_ggufs.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rand_trellis(tk: int, tn: int, k_half2: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 1 << 16, size=(tk, tn, k_half2 * 8), dtype=np.uint16).view(np.int16)
    return torch.from_numpy(arr.copy())


def _rand_signs_f16(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.where(torch.rand(shape, generator=gen) > 0.5, 1.0, -1.0).to(torch.float16)


def _make_exl3_tensors(
    prefix: str,
    cols: int,
    rows: int,
    k_half2: int,
    codebook: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    k_pad = ((cols + 127) // 128) * 128
    n_pad = ((rows + 127) // 128) * 128
    out: dict[str, torch.Tensor] = {
        f"{prefix}.trellis": _rand_trellis(k_pad // 16, n_pad // 16, k_half2, seed),
        f"{prefix}.suh": _rand_signs_f16((k_pad,), seed + 1),
        f"{prefix}.svh": _rand_signs_f16((n_pad,), seed + 2),
    }
    if codebook == CODEBOOK_MUL1:
        out[f"{prefix}.mul1"] = torch.tensor(0x83DCD12D - (1 << 32), dtype=torch.int32)
    elif codebook == CODEBOOK_MCG:
        out[f"{prefix}.mcg"] = torch.tensor(0xCBAC1FED - (1 << 32), dtype=torch.int32)
    return out


def _make_packed_part(
    cols: int,
    rows: int,
    k_half2: int,
    codebook: int,
    seed: int,
    *,
    bias: torch.Tensor | None = None,
) -> PackedEXL3Part:
    k_pad = ((cols + 127) // 128) * 128
    n_pad = ((rows + 127) // 128) * 128
    return PackedEXL3Part(
        trellis=_rand_trellis(k_pad // 16, n_pad // 16, k_half2, seed),
        suh=_rand_signs_f16((k_pad,), seed + 1),
        svh=_rand_signs_f16((n_pad,), seed + 2),
        k_half2=k_half2,
        codebook=codebook,
        in_features=cols,
        out_features=rows,
        bias=bias,
    )


def _bitwise_reference_decode_embedding(
    trellis_rows: torch.Tensor,
    signs: torch.Tensor,
    hidden_size: int,
) -> torch.Tensor:
    """Bit-by-bit independent reference matching ExLlamaV3 `test_embedding_table.py`."""
    u_rows, row_words = int(trellis_rows.shape[0]), int(trellis_rows.shape[1])
    groups = int(signs.shape[0])
    dim = 256
    wpg = row_words // groups
    k_bits = (wpg - 1) // 16

    rings = trellis_rows.contiguous().view(u_rows * groups, wpg)
    scales = rings[:, 0].contiguous().view(torch.float16).to(torch.float64)
    words = rings[:, 1:].contiguous().view(torch.uint16).to(torch.int64)
    stream = ((words.unsqueeze(-1) >> torch.arange(16, dtype=torch.int64)) & 1).reshape(
        u_rows * groups, dim * k_bits
    )
    i = torch.arange(dim, dtype=torch.int64).unsqueeze(1)
    m = torch.arange(16, dtype=torch.int64).unsqueeze(0)
    states = (stream[:, ((i - m // k_bits) % dim) * k_bits + (m % k_bits)] << m).sum(dim=-1)

    # mul1 codebook
    prod = (states * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    k_inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    k_bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    cb_vals = ((1024.0 + bsum.numpy().astype(np.float64)) * k_inv + k_bias).astype(np.float16)
    vals = torch.from_numpy(cb_vals.astype(np.float64)) * scales.unsqueeze(1)

    # Sylvester H_256 / sqrt(256)
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / (dim ** 0.5)

    rot = (vals @ h).view(u_rows, groups, dim) * signs.to(torch.float64).unsqueeze(0)
    return rot.reshape(u_rows, groups * dim)[:, :hidden_size].float()


def _write_synthetic_m5_exl3_dir(
    root: Path,
    *,
    pattern: str = "M-M*E",
    quantized_embedding: bool = True,
    fused_conv1d: bool = True,
    lm_prefix: str = "model.language_model",
    include_vision_and_mtp: bool = True,
    mixed_expert_bpw: bool = False,
    emb_k_bits: int = 6,
) -> dict[str, object]:
    """Write a complete, small synthetic Mistral 5 / NemoChonk EXL3 safetensors checkpoint on disk."""
    root.mkdir(parents=True, exist_ok=True)
    dim = 256
    inter = 256
    vocab = 300          # intentionally non-128-multiple to exercise padding/trimming
    n_heads = 4
    n_kv_heads = 1
    head_dim = 64
    gdp_h = 4
    gdp_dk = 64
    gdp_dv = 32
    gdp_p = 3
    gdp_ck = 4
    dsa_h = 4
    dsa_d = 64
    n_exp = 6
    top_k = 2
    exp_f = 256
    exp_l = 128
    s_streams = 3

    cfg = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "vocab_size": vocab,
        "hidden_size": dim,
        "num_hidden_layers": sum(1 for c in pattern if c in "M*"),
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.7.4",
            "bits": 2.12,
            "head_bits": 3,
            "codebook": "mul1",
        },
        "text_config": {
            "model_type": "nemochonk_text",
            "vocab_size": vocab,
            "hidden_size": dim,
            "intermediate_size": inter,
            "num_hidden_layers": sum(1 for c in pattern if c in "M*"),
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "max_position_embeddings": 16384,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
            "hybrid_layer_pattern": pattern,
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "wide_residual_num_streams": s_streams,
            "wide_residual_max_forget": 0.1,
            "gdp_n_qk_heads": gdp_h,
            "gdp_n_v_heads": gdp_h,
            "gdp_qk_head_dim": gdp_dk,
            "gdp_v_head_dim": gdp_dv,
            "gdp_conv_kernel_size": gdp_ck,
            "gdp_num_householder": gdp_p,
            "gdp_decay_lower_bound": None,
            "dsa_topk": 64,
            "dsa_n_heads": dsa_h,
            "dsa_head_dim": dsa_d,
            "dsa_norm_eps": 1e-6,
            "moe_num_experts": n_exp,
            "moe_num_experts_per_tok": top_k,
            "moe_routed_scale": 3.16,
            "moe_expert_hidden_dim": exp_f,
            "moe_num_shared_experts": 1,
            "moe_expert_latent_dim": exp_l,
            "moe_expert_latent_rms_norm": True,
            "moe_router_bias_space": "score",
            "moe_shortcut_pos1": True,
            "unemb_logits_in_fp32": True,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}

    def rbf(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(dtype)

    # Embeddings
    if quantized_embedding:
        groups = (dim + 255) // 256
        wpg = 1 + 16 * emb_k_bits
        rng = np.random.default_rng(77)
        t_emb = rng.integers(0, 1 << 16, size=(vocab, groups * wpg), dtype=np.uint16).view(np.int16)
        t_emb_t = torch.from_numpy(t_emb.copy())
        # Valid positive FP16 scales in word 0 of every group ring
        scales_f16 = (torch.rand((vocab, groups), generator=gen) * 0.08 + 0.01).to(torch.float16)
        t_emb_t.view(vocab, groups, wpg)[:, :, 0] = scales_f16.view(torch.int16)
        tensors[f"{lm_prefix}.embed_tokens.trellis"] = t_emb_t
        tensors[f"{lm_prefix}.embed_tokens.signs"] = _rand_signs_f16((groups, 256), 88)
    else:
        tensors[f"{lm_prefix}.embed_tokens.weight"] = rbf((vocab, dim), torch.bfloat16)

    tensors[f"{lm_prefix}.norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
    tensors[f"{lm_prefix}.wide_residual_readout.read_logit"] = rbf((s_streams,), torch.bfloat16)
    tensors.update(_make_exl3_tensors("lm_head", dim, vocab, k_half2=6, codebook=CODEBOOK_MUL1, seed=900))

    # Parse blocks
    blocks = []
    for ch in pattern:
        if ch in ("M", "*"):
            blocks.append([ch, ""])
        else:
            blocks[-1][1] = ch

    d_q = gdp_h * gdp_dk
    d_k = gdp_h * gdp_p * gdp_dk
    d_v = gdp_h * gdp_p * gdp_dv
    d_o = gdp_h * gdp_dv

    seed_ctr = 1000
    for b, (m_sym, f_sym) in enumerate(blocks):
        pfx = f"{lm_prefix}.layers.{b}"
        tensors[f"{pfx}.attention_norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
        tensors[f"{pfx}.attention_connection.reader.read_logit"] = rbf((s_streams,))
        tensors[f"{pfx}.attention_connection.writer.write_logit"] = rbf((s_streams,))
        tensors[f"{pfx}.attention_connection.writer.retention_logit"] = rbf((s_streams,))

        if m_sym == "M":
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.q_proj", dim, d_q, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.k_proj", dim, d_k, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.v_proj", dim, d_v, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.o_gate_proj", dim, d_o, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.o_proj", d_o, dim, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors[f"{pfx}.mixer.decay_proj.weight"] = rbf((gdp_h, dim), torch.float16)
            tensors[f"{pfx}.mixer.beta_proj.weight"] = rbf((gdp_h * gdp_p, dim), torch.float16)
            tensors[f"{pfx}.mixer.A_log"] = rbf((gdp_h,))
            tensors[f"{pfx}.mixer.dt_bias"] = rbf((gdp_h,))
            tensors[f"{pfx}.mixer.o_norm.weight"] = torch.ones((d_o,), dtype=torch.bfloat16)
            if fused_conv1d:
                tensors[f"{pfx}.mixer.conv1d.weight"] = rbf((d_q + d_k + d_v, 1, gdp_ck))
            else:
                tensors[f"{pfx}.mixer.q_conv1d"] = rbf((d_q, gdp_ck))
                tensors[f"{pfx}.mixer.k_conv1d"] = rbf((d_k, gdp_ck))
                tensors[f"{pfx}.mixer.v_conv1d"] = rbf((d_v, gdp_ck))
        else:
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.q_proj", dim, n_heads * head_dim, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.k_proj", dim, n_kv_heads * head_dim, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.v_proj", dim, n_kv_heads * head_dim, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.mixer.o_proj", n_heads * head_dim, dim, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors[f"{pfx}.mixer.indexer_q_input_norm.weight"] = torch.ones((dim,), dtype=torch.float16)
            tensors[f"{pfx}.mixer.indexer_q_input_norm.bias"] = torch.zeros((dim,), dtype=torch.float16)
            tensors[f"{pfx}.mixer.indexer_k_norm.weight"] = torch.ones((dsa_d,), dtype=torch.float16)
            tensors[f"{pfx}.mixer.indexer_k_norm.bias"] = torch.zeros((dsa_d,), dtype=torch.float16)
            tensors[f"{pfx}.mixer.indexer_wq_b.weight"] = rbf((dsa_h * dsa_d, dim), torch.float16)
            tensors[f"{pfx}.mixer.indexer_wk.weight"] = rbf((dsa_d, dim), torch.float16)
            tensors[f"{pfx}.mixer.indexer_weights_proj.weight"] = rbf((dsa_h, dim), torch.float16)

        if f_sym in ("-", "E"):
            tensors[f"{pfx}.ffn_norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
            tensors[f"{pfx}.ffn_connection.reader.read_logit"] = rbf((s_streams,))
            tensors[f"{pfx}.ffn_connection.writer.write_logit"] = rbf((s_streams,))
            tensors[f"{pfx}.ffn_connection.writer.retention_logit"] = rbf((s_streams,))

        if f_sym == "-":
            tensors.update(_make_exl3_tensors(f"{pfx}.ffn.w1", dim, inter, 8, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.ffn.w2", inter, dim, 8, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
        elif f_sym == "E":
            tensors[f"{pfx}.ffn.shortcut_moe_reader.read_logit"] = rbf((s_streams,))
            tensors[f"{pfx}.ffn.shortcut_moe_pre_norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
            tensors[f"{pfx}.ffn.routed_expert_norm.weight"] = torch.ones((exp_l,), dtype=torch.bfloat16)
            tensors[f"{pfx}.ffn.router_biases"] = rbf((n_exp,), torch.float32)
            tensors[f"{pfx}.ffn.gate.weight"] = rbf((n_exp, dim), torch.float16)
            tensors.update(_make_exl3_tensors(f"{pfx}.ffn.routed_expert_down_proj", dim, exp_l, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.ffn.routed_expert_up_proj", exp_l, dim, 12, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.ffn.shared_w1", dim, exp_f, 8, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            tensors.update(_make_exl3_tensors(f"{pfx}.ffn.shared_w2", exp_f, dim, 8, CODEBOOK_MUL1, seed_ctr)); seed_ctr += 10
            for e in range(n_exp):
                if mixed_expert_bpw:
                    kh2 = (4, 5, 6, 7, 8, 4)[e % 6]
                    cb = (CODEBOOK_MUL1, CODEBOOK_MCG, CODEBOOK_3INST)[e % 3]
                else:
                    kh2 = 4
                    cb = CODEBOOK_MUL1
                tensors.update(_make_exl3_tensors(f"{pfx}.ffn.experts.{e}.w1", exp_l, exp_f, kh2, cb, seed_ctr)); seed_ctr += 10
                tensors.update(_make_exl3_tensors(f"{pfx}.ffn.experts.{e}.w2", exp_f, exp_l, kh2, cb, seed_ctr)); seed_ctr += 10

    if include_vision_and_mtp:
        tensors["model.vision_tower.ln_pre.weight"] = torch.ones((64,), dtype=torch.bfloat16)
        tensors["model.multi_modal_projector.w_in.weight"] = rbf((dim, 64), torch.float16)
        tensors["mtp.norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
        tensors.update(_make_exl3_tensors("mtp.layers.0.mixer.q_proj", dim, dim, 4, CODEBOOK_MUL1, 9999))

    # Split across 2 safetensors shards + model.safetensors.index.json (matches HF multi-shard layout)
    keys = sorted(tensors)
    mid = len(keys) // 2
    s1 = {k: tensors[k] for k in keys[:mid]}
    s2 = {k: tensors[k] for k in keys[mid:]}
    f1 = "model-00001-of-00002.safetensors"
    f2 = "model-00002-of-00002.safetensors"
    save_file(s1, str(root / f1))
    save_file(s2, str(root / f2))
    wmap = {**{k: f1 for k in s1}, **{k: f2 for k in s2}}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
    return {"cfg": cfg, "tensors": tensors}


def _build_nano_95b_header_inventory(*, bpw_exp: int = 4, bpw_head: int = 6):
    """Build the EXACT 121,680-tensor header inventory of `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3`
    (all 40 blocks, 512 experts x 28 MoE layers, 8 DSA blocks, 32 GDP blocks, vision + MTP)."""
    cfg = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "vocab_size": 262144,
        "hidden_size": 3072,
        "num_hidden_layers": 40,
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.7.4",
            "bits": bpw_exp / 2.0 + 0.12,
            "head_bits": bpw_head // 2,
            "codebook": "mul1",
        },
        "text_config": {
            "model_type": "nemochonk_text",
            "vocab_size": 262144,
            "hidden_size": 3072,
            "intermediate_size": 12288,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
            "hybrid_layer_pattern": NANO_PATTERN,
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "wide_residual_num_streams": 3,
            "wide_residual_max_forget": 0.1,
            "gdp_n_qk_heads": 24,
            "gdp_n_v_heads": 24,
            "gdp_qk_head_dim": 128,
            "gdp_v_head_dim": 64,
            "gdp_conv_kernel_size": 4,
            "gdp_num_householder": 3,
            "gdp_decay_lower_bound": None,
            "dsa_topk": 2048,
            "dsa_n_heads": 4,
            "dsa_head_dim": 128,
            "dsa_norm_eps": 1e-6,
            "moe_num_experts": 512,
            "moe_num_experts_per_tok": 10,
            "moe_routed_scale": 3.16,
            "moe_expert_hidden_dim": 4096,
            "moe_num_shared_experts": 1,
            "moe_expert_latent_dim": 768,
            "moe_expert_latent_rms_norm": True,
            "moe_router_bias_space": "score",
            "moe_shortcut_pos1": True,
            "unemb_logits_in_fp32": True,
        },
    }

    all_tensors: dict[str, tuple[str, list[int], str]] = {}
    layers: dict[str, EXL3LayerSpec] = {}
    consumed: set[str] = set()
    sf = "model-00001-of-00004.safetensors"

    def add_raw(name: str, shape: list[int], dtype: str) -> None:
        all_tensors[name] = (sf, shape, dtype)

    def add_exl3(prefix: str, cols: int, rows: int, k_half2: int) -> None:
        tk, tn = cols // 16, rows // 16
        add_raw(f"{prefix}.trellis", [tk, tn, k_half2 * 8], "I16")
        add_raw(f"{prefix}.suh", [cols], "F16")
        add_raw(f"{prefix}.svh", [rows], "F16")
        add_raw(f"{prefix}.mul1", [], "I32")
        layers[prefix] = EXL3LayerSpec(
            prefix=prefix, tk=tk, tn=tn, k_half2=k_half2, codebook=CODEBOOK_MUL1,
            trellis_file=sf, su_key=f"{prefix}.suh", su_file=sf, su_is_packed=False,
            sv_key=f"{prefix}.svh", sv_file=sf, sv_is_packed=False,
        )
        consumed.update((f"{prefix}.trellis", f"{prefix}.suh", f"{prefix}.svh", f"{prefix}.mul1"))

    lm = "model.language_model"
    add_raw(f"{lm}.embed_tokens.trellis", [262144, 1164], "I16")
    add_raw(f"{lm}.embed_tokens.signs", [12, 256], "F16")
    add_raw(f"{lm}.norm.weight", [3072], "BF16")
    add_raw(f"{lm}.wide_residual_readout.read_logit", [3], "BF16")
    add_exl3("lm_head", 3072, 262144, bpw_head)

    blocks = []
    for ch in NANO_PATTERN:
        if ch in ("M", "*"):
            blocks.append([ch, ""])
        else:
            blocks[-1][1] = ch
    assert len(blocks) == 40

    for b, (m_sym, f_sym) in enumerate(blocks):
        pfx = f"{lm}.layers.{b}"
        add_raw(f"{pfx}.attention_norm.weight", [3072], "BF16")
        add_raw(f"{pfx}.attention_connection.reader.read_logit", [3], "BF16")
        add_raw(f"{pfx}.attention_connection.writer.write_logit", [3], "BF16")
        add_raw(f"{pfx}.attention_connection.writer.retention_logit", [3], "BF16")

        if m_sym == "M":
            add_exl3(f"{pfx}.mixer.q_proj", 3072, 3072, 12)
            add_exl3(f"{pfx}.mixer.k_proj", 3072, 9216, 12)
            add_exl3(f"{pfx}.mixer.v_proj", 3072, 4608, 12)
            add_exl3(f"{pfx}.mixer.o_gate_proj", 3072, 1536, 12)
            add_exl3(f"{pfx}.mixer.o_proj", 1536, 3072, 12)
            add_raw(f"{pfx}.mixer.decay_proj.weight", [24, 3072], "F16")
            add_raw(f"{pfx}.mixer.beta_proj.weight", [72, 3072], "F16")
            add_raw(f"{pfx}.mixer.conv1d.weight", [16896, 1, 4], "BF16")
            add_raw(f"{pfx}.mixer.A_log", [24], "BF16")
            add_raw(f"{pfx}.mixer.dt_bias", [24], "BF16")
            add_raw(f"{pfx}.mixer.o_norm.weight", [1536], "BF16")
        else:
            add_exl3(f"{pfx}.mixer.q_proj", 3072, 4096, 12)
            add_exl3(f"{pfx}.mixer.k_proj", 3072, 256, 12)
            add_exl3(f"{pfx}.mixer.v_proj", 3072, 256, 12)
            add_exl3(f"{pfx}.mixer.o_proj", 4096, 3072, 12)
            add_raw(f"{pfx}.mixer.indexer_q_input_norm.weight", [3072], "F16")
            add_raw(f"{pfx}.mixer.indexer_q_input_norm.bias", [3072], "F16")
            add_raw(f"{pfx}.mixer.indexer_k_norm.weight", [128], "F16")
            add_raw(f"{pfx}.mixer.indexer_k_norm.bias", [128], "F16")
            add_raw(f"{pfx}.mixer.indexer_wq_b.weight", [512, 3072], "F16")
            add_raw(f"{pfx}.mixer.indexer_wk.weight", [128, 3072], "F16")
            add_raw(f"{pfx}.mixer.indexer_weights_proj.weight", [4, 3072], "F16")

        if f_sym in ("-", "E"):
            add_raw(f"{pfx}.ffn_norm.weight", [3072], "BF16")
            add_raw(f"{pfx}.ffn_connection.reader.read_logit", [3], "BF16")
            add_raw(f"{pfx}.ffn_connection.writer.write_logit", [3], "BF16")
            add_raw(f"{pfx}.ffn_connection.writer.retention_logit", [3], "BF16")

        if f_sym == "-":
            add_exl3(f"{pfx}.ffn.w1", 3072, 12288, 8)
            add_exl3(f"{pfx}.ffn.w2", 12288, 3072, 8)
        elif f_sym == "E":
            add_raw(f"{pfx}.ffn.shortcut_moe_reader.read_logit", [3], "BF16")
            add_raw(f"{pfx}.ffn.shortcut_moe_pre_norm.weight", [3072], "BF16")
            add_raw(f"{pfx}.ffn.routed_expert_norm.weight", [768], "BF16")
            add_raw(f"{pfx}.ffn.router_biases", [512], "F32")
            add_raw(f"{pfx}.ffn.gate.weight", [512, 3072], "F16")
            add_exl3(f"{pfx}.ffn.routed_expert_down_proj", 3072, 768, 12)
            add_exl3(f"{pfx}.ffn.routed_expert_up_proj", 768, 3072, 12)
            add_exl3(f"{pfx}.ffn.shared_w1", 3072, 4096, 8)
            add_exl3(f"{pfx}.ffn.shared_w2", 4096, 3072, 8)
            for e in range(512):
                add_exl3(f"{pfx}.ffn.experts.{e}.w1", 768, 4096, bpw_exp)
                add_exl3(f"{pfx}.ffn.experts.{e}.w2", 4096, 768, bpw_exp)

    # Vision + MTP keys (must be skipped cleanly)
    add_raw("model.vision_tower.ln_pre.weight", [2048], "BF16")
    add_raw("model.multi_modal_projector.pre_mm_projector_norm.weight", [2048], "BF16")
    add_raw("mtp.norm.weight", [3072], "BF16")
    add_exl3("mtp.layers.0.mixer.q_proj", 3072, 4096, 4)

    non_exl3 = {k: info[0] for k, info in all_tensors.items() if k not in consumed}
    return cfg, EXL3ModelIndex(Path("/tmp"), cfg, layers, non_exl3, [sf]), all_tensors


# ---------------------------------------------------------------------------
# 1. Format detection tests
# ---------------------------------------------------------------------------


def test_is_mistral5_exl3_dir_detection(tmp_path: Path) -> None:
    m5_dir = tmp_path / "m5_exl3"
    _write_synthetic_m5_exl3_dir(m5_dir)
    assert is_mistral5_exl3_dir(m5_dir) is True

    # Plain non-EXL3 NemoChonk directory must return False
    plain_dir = tmp_path / "m5_bf16"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(
        json.dumps({"model_type": "nemochonk", "architectures": ["NemoChonkForConditionalGeneration"]}),
        encoding="utf-8",
    )
    save_file({"model.language_model.norm.weight": torch.ones(16)}, str(plain_dir / "model.safetensors"))
    assert is_mistral5_exl3_dir(plain_dir) is False

    # Non-NemoChonk EXL3 directory (e.g. Qwen3 EXL3) must return False
    qwen_dir = tmp_path / "qwen_exl3"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "quantization_config": {"quant_method": "exl3", "bits": 4.0},
        }),
        encoding="utf-8",
    )
    assert is_mistral5_exl3_dir(qwen_dir) is False

    # Text-only flat config (`nemochonk_text` / `mistral5`) with EXL3 must return True
    flat_dir = tmp_path / "m5_flat_exl3"
    flat_dir.mkdir()
    (flat_dir / "config.json").write_text(
        json.dumps({
            "model_type": "nemochonk_text",
            "quantization_config": {"quant_method": "exl3", "bits": 3.12},
        }),
        encoding="utf-8",
    )
    assert is_mistral5_exl3_dir(flat_dir) is True

    assert is_mistral5_exl3_dir(tmp_path / "does_not_exist") is False


# ---------------------------------------------------------------------------
# 2. Full 40-block HF -> 72-sublayer Mistral release mapping completeness
# ---------------------------------------------------------------------------


def test_full_nano_95b_40_block_to_72_sublayer_mapping_completeness(tmp_path: Path) -> None:
    """Verify every single non-vision, non-MTP tensor from turboderp's 95B Nano layout maps
    1-to-1 to Mistral's 72-sublayer release naming and Mistral's vLLM fork `map_ml5_weight_name`."""
    from vllm_gguf_plugin.mistral5 import exl3_view as ev

    cfg, fake_idx, fake_meta = _build_nano_95b_header_inventory(bpw_exp=4, bpw_head=6)
    fake_idx.model_dir = tmp_path

    with mock.patch.object(ev, "_scan_dir_single_pass", return_value=(fake_idx, fake_meta)):
        view = M5EXL3View(tmp_path)

    assert view.ARCH == ARCH == "mistral5_exl3"
    assert view.format_name == FORMAT_NAME == "exl3"
    assert len(view.blocks) == 40
    assert len(view.pattern) == 72
    assert view.embedding_shape() == (262144, 3072)
    assert view.embedding_type == "EXL3_EMB_K6"
    assert len(view.moe_sublayers()) == 28
    assert len(view.linear_release_names()) == 429
    # Vision + MTP skipped cleanly (7 tensors in synthetic inventory)
    assert len(view.skipped) == 7

    # Collect all release names produced by M5EXL3View
    produced: set[str] = {"tok_embeddings.weight"}
    produced.update(view.float_release_names())
    produced.update(view.linear_release_names())
    for ms in view.moe_sublayers():
        for e in range(view.num_experts):
            produced.add(f"layers.{ms}.experts.{e}.w1.weight")
            produced.add(f"layers.{ms}.experts.{e}.w2.weight")

    # Compare against official Mistral 5 Nano release fixture (exact 29,728 tensors!)
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    expected: set[str] = set()
    for row in fixture["release_names"]:
        pat, idxs = row[0], row[-1]
        for name in ([pat.format(i) for i in idxs] if "{}" in pat else [pat]):
            expected.add(name)
    for ms in fixture["release_expert_layers"]:
        for e in range(fixture["release_experts"]):
            expected.add(f"layers.{ms}.experts.{e}.w1.weight")
            expected.add(f"layers.{ms}.experts.{e}.w2.weight")

    assert produced == expected, (
        f"missing={sorted(expected - produced)[:8]}, extra={sorted(produced - expected)[:8]}"
    )

    # Verify params_dict() is a valid Mistral 5 params.json
    pdict = view.params_dict()
    assert is_mistral5_params(pdict)
    desc = describe_m5_params(pdict)
    assert desc["sublayers"] == 72
    assert desc["gdp_layers"] == 32
    assert desc["attention_layers"] == 8
    assert desc["dense_ffn_layers"] == 4
    assert desc["moe_layers"] == 28
    assert desc["num_experts"] == 512
    expected_sharing = ",".join("full" if c == "*" else "off" for c in NANO_PATTERN)
    assert pdict["dsa"]["sharing"] == expected_sharing
    assert pdict["dsa"]["topk"] == fixture["params"]["dsa"]["topk"]
    assert pdict["dsa"]["n_heads"] == fixture["params"]["dsa"]["n_heads"]
    assert pdict["dsa"]["head_dim"] == fixture["params"]["dsa"]["head_dim"]

    # If Mistral's vLLM fork is installed, verify EVERY release tensor through map_ml5_weight_name
    # AND verify adapt_config_dict accepts params_dict() cleanly!
    try:
        from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
        from vllm.models.mistral.mistral_large5.nvidia.model import map_ml5_weight_name
        from vllm.transformers_utils.configs.mistral import adapt_config_dict
    except ImportError:
        return

    sub_blocks = blocks_of_sublayers(NANO_PATTERN)
    for rname in produced:
        mapped = map_ml5_weight_name(rname, sub_blocks)
        assert mapped is not None, f"map_ml5_weight_name returned None for {rname}"

    adapted = adapt_config_dict(json.loads(json.dumps(pdict)), defaults={}).to_dict()
    assert adapted["model_type"] == "mistral_large5"
    assert adapted["num_hidden_layers"] == 40
    assert adapted["head_dtype"] == "float32"
    assert adapted["index_topk"] == 2048
    assert adapted["n_routed_experts"] == 512
    assert adapted["moe_latent_size"] == 768


def test_unmapped_non_vision_tensor_raises(tmp_path: Path) -> None:
    m5_dir = tmp_path / "bad_m5"
    info = _write_synthetic_m5_exl3_dir(m5_dir)
    # Add an unexpected LM tensor
    tensors = dict(info["tensors"])  # type: ignore[arg-type]
    tensors["model.language_model.mystery_param.weight"] = torch.zeros((4,), dtype=torch.float32)
    save_file(tensors, str(m5_dir / "model-00001-of-00002.safetensors"))
    (m5_dir / "model.safetensors.index.json").unlink()
    (m5_dir / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(KeyError, match="Unmapped Mistral 5 EXL3 tensor"):
        M5EXL3View(m5_dir)


def test_float_weights_fused_and_split_conv1d_and_text_only_prefix(tmp_path: Path) -> None:
    d_fused = tmp_path / "fused"
    info_fused = _write_synthetic_m5_exl3_dir(d_fused, fused_conv1d=True, lm_prefix="model.language_model")
    with open_exl3_view(d_fused) as view:
        floats = dict(view.iter_float_weights())
        assert set(floats) == set(view.float_release_names())
        # Block 0 (sublayer 0) is GDP -> conv1d split into q/k/v [d_q=256, d_k=768, d_v=384] x 4
        conv_src = info_fused["tensors"]["model.language_model.layers.0.mixer.conv1d.weight"].squeeze(1)  # type: ignore[index]
        assert torch.equal(floats["layers.0.attention.q_conv1d.weight"], conv_src[:256])
        assert torch.equal(floats["layers.0.attention.k_conv1d.weight"], conv_src[256 : 256 + 768])
        assert torch.equal(floats["layers.0.attention.v_conv1d.weight"], conv_src[256 + 768 :])
        # Wide-residual retention_logit mapped to canonical release name
        assert "layers.0.attention_connection.writer.discount.retention_logit" in floats
        assert "layers.1.ffn_connection.writer.discount.retention_logit" in floats
        assert "layers.3.ffn_connection.writer.discount.retention_logit" in floats
        assert "layers.3.shortcut_moe_reader.read_logit" in floats
        assert "layers.3.router_biases" in floats

    d_split = tmp_path / "split_text_only"
    info_split = _write_synthetic_m5_exl3_dir(
        d_split, fused_conv1d=False, lm_prefix="model", include_vision_and_mtp=False
    )
    with open_exl3_view(d_split) as view:
        floats = dict(view.iter_float_weights())
        assert torch.equal(
            floats["layers.0.attention.q_conv1d.weight"],
            info_split["tensors"]["model.layers.0.mixer.q_conv1d"],  # type: ignore[index]
        )
        assert torch.equal(
            floats["layers.0.attention.k_conv1d.weight"],
            info_split["tensors"]["model.layers.0.mixer.k_conv1d"],  # type: ignore[index]
        )
        assert torch.equal(
            floats["layers.0.attention.v_conv1d.weight"],
            info_split["tensors"]["model.layers.0.mixer.v_conv1d"],  # type: ignore[index]
        )


# ---------------------------------------------------------------------------
# 3. embed_tokens.{signs,trellis} exact CPU dequantization tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_bits", (2, 3, 4, 6, 8))
@pytest.mark.parametrize("hidden_size", (256, 640))
def test_decode_exl3_embedding_rows_exact_bitwise_parity(k_bits: int, hidden_size: int) -> None:
    vocab = 37
    groups = (hidden_size + 255) // 256
    wpg = 1 + 16 * k_bits
    rng = np.random.default_rng(100 * k_bits + hidden_size)
    raw = rng.integers(0, 1 << 16, size=(vocab, groups * wpg), dtype=np.uint16).view(np.int16)
    trellis = torch.from_numpy(raw.copy())
    gen = torch.Generator().manual_seed(200 * k_bits + hidden_size)
    scales_f16 = (torch.rand((vocab, groups), generator=gen) * 0.1 + 0.005).to(torch.float16)
    trellis.view(vocab, groups, wpg)[:, :, 0] = scales_f16.view(torch.int16)
    signs = _rand_signs_f16((groups, 256), 300 * k_bits + hidden_size)

    got = decode_exl3_embedding_rows(trellis, signs, hidden_size)
    ref = _bitwise_reference_decode_embedding(trellis, signs, hidden_size)
    assert got.shape == (vocab, hidden_size)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


def test_view_embedding_bf16_words_chunked_and_sharded(tmp_path: Path) -> None:
    d_q = tmp_path / "emb_quant"
    info = _write_synthetic_m5_exl3_dir(d_q, quantized_embedding=True, emb_k_bits=6)
    trellis = info["tensors"]["model.language_model.embed_tokens.trellis"]  # type: ignore[index]
    signs = info["tensors"]["model.language_model.embed_tokens.signs"]  # type: ignore[index]
    exact_bf16_words = decode_exl3_embedding_rows(trellis, signs, 256).to(torch.bfloat16).view(torch.int16)
    bitwise_ref_f32 = _bitwise_reference_decode_embedding(trellis, signs, 256)

    with open_exl3_view(d_q) as view:
        assert view.embedding_type == "EXL3_EMB_K6"
        assert view.embedding_shape() == (300, 256)
        full_words = view.embedding_bf16_words(rows_per_chunk=64)
        assert full_words.dtype == torch.int16
        assert full_words.shape == (300, 256)
        # Chunked safetensors streaming matches unchunked decode bit-for-bit
        assert torch.equal(full_words, exact_bf16_words)
        # And matches independent FP64 bitwise oracle within BF16 rounding
        torch.testing.assert_close(full_words.view(torch.bfloat16).float(), bitwise_ref_f32, rtol=1e-2, atol=1e-4)

        # TP vocab shard slice
        shard = view.embedding_bf16_words(row_start=73, row_end=219, rows_per_chunk=31)
        assert shard.shape == (146, 256)
        assert torch.equal(shard, exact_bf16_words[73:219])

        # Empty slice
        empty = view.embedding_bf16_words(row_start=50, row_end=50)
        assert empty.shape == (0, 256) and empty.dtype == torch.int16

    # Plain unquantized BF16 embedding fallback
    d_plain = tmp_path / "emb_plain"
    info_p = _write_synthetic_m5_exl3_dir(d_plain, quantized_embedding=False)
    ref_plain = info_p["tensors"]["model.language_model.embed_tokens.weight"].view(torch.int16)  # type: ignore[index]
    with open_exl3_view(d_plain) as view:
        assert view.embedding_type == "BF16"
        assert torch.equal(view.embedding_bf16_words(), ref_plain)
        assert torch.equal(view.embedding_bf16_words(10, 95), ref_plain[10:95])


# ---------------------------------------------------------------------------
# 4. M5EXL3LinearPart forward & row/col slicing parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codebook", (CODEBOOK_3INST, CODEBOOK_MCG, CODEBOOK_MUL1))
@pytest.mark.parametrize("k_half2", (4, 5, 6, 7, 8))
def test_exl3_linear_part_forward_and_slicing_parity(codebook: int, k_half2: int) -> None:
    cols, rows = 300, 290  # intentionally non-128-multiple
    gen = torch.Generator().manual_seed(1000 + codebook * 31 + k_half2)
    bias = (torch.randn((rows,), generator=gen) * 0.1).to(torch.float32)
    packed = _make_packed_part(cols, rows, k_half2, codebook, seed=500 + codebook * 17 + k_half2, bias=bias)
    part = M5EXL3LinearPart.from_exl3(packed)

    assert part.is_exl3 is True
    assert (part.rows, part.cols) == (rows, cols)
    assert part.nbytes > 0
    assert part.to("cpu") is part

    w_ref = part.dequantize_cpu()
    assert w_ref.shape == (rows, cols) and w_ref.dtype == torch.float32
    w_kn_raw = exl3_dequant_cpu(packed.trellis, packed.suh, packed.svh, k_half2, codebook)
    torch.testing.assert_close(w_ref, w_kn_raw[:cols, :rows].T.float(), rtol=0, atol=0)

    x_bf16 = torch.randn((5, cols), generator=gen, dtype=torch.bfloat16)
    y_bf16 = part(x_bf16, fp32=False)
    ref_bf16 = (x_bf16.double() @ w_ref.double().T + bias.double()).to(torch.bfloat16)
    assert y_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(y_bf16, ref_bf16, rtol=1e-2, atol=1e-2)

    y_fp32 = part(x_bf16, fp32=True)
    ref_fp32 = (x_bf16.double() @ w_ref.double().T + bias.double()).float()
    assert y_fp32.dtype == torch.float32
    torch.testing.assert_close(y_fp32, ref_fp32, rtol=1e-5, atol=1e-5)

    # Row slicing: both 128-aligned and non-128-aligned + chained slicing
    for r0, r1 in ((0, 128), (128, 256), (17, 211)):
        sub = part.slice_rows(r0, r1)
        assert (sub.rows, sub.cols) == (r1 - r0, cols)
        torch.testing.assert_close(sub.dequantize_cpu(), w_ref[r0:r1], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(sub(x_bf16, fp32=True), ref_fp32[:, r0:r1], rtol=1e-5, atol=1e-5)

    chained_r = part.slice_rows(17, 260).slice_rows(120, 190)  # original [137, 207)
    torch.testing.assert_close(chained_r.dequantize_cpu(), w_ref[137:207], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chained_r(x_bf16, fp32=True), ref_fp32[:, 137:207], rtol=1e-5, atol=1e-5)

    # Column slicing: RowParallel sum of shards equals full output!
    c_mid = 133  # intentionally non-128-aligned split
    p_left = part.slice_cols(0, c_mid)
    p_right = part.slice_cols(c_mid, cols)
    assert (p_left.rows, p_left.cols) == (rows, c_mid)
    assert (p_right.rows, p_right.cols) == (rows, cols - c_mid)
    torch.testing.assert_close(p_left.dequantize_cpu(), w_ref[:, :c_mid], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(p_right.dequantize_cpu(), w_ref[:, c_mid:], rtol=1e-5, atol=1e-6)
    y_sum = p_left(x_bf16[:, :c_mid], fp32=True) + p_right(x_bf16[:, c_mid:], fp32=True)
    torch.testing.assert_close(y_sum, ref_fp32, rtol=1e-5, atol=1e-5)

    # Chained col slicing
    chained_c = part.slice_cols(10, 280).slice_cols(125, 200)  # original [135, 210)
    torch.testing.assert_close(chained_c.dequantize_cpu(), w_ref[:, 135:210], rtol=1e-5, atol=1e-6)


def test_linear_part_dense_and_row_perm() -> None:
    gen = torch.Generator().manual_seed(42)
    rows, cols = 72, 256
    perm = torch.randperm(rows, generator=gen)

    # Dense F16 part (like decay_proj / beta_proj / gate / indexer_wk)
    w_f16 = (torch.randn((rows, cols), generator=gen) * 0.1).to(torch.float16)
    dense_part = M5EXL3LinearPart.from_dense(w_f16, row_perm=perm)
    assert dense_part.is_exl3 is False
    assert (dense_part.rows, dense_part.cols) == (rows, cols)
    assert dense_part.nbytes == rows * cols * 2
    x = torch.randn((4, cols), generator=gen, dtype=torch.bfloat16)
    torch.testing.assert_close(dense_part.dequantize_cpu(), w_f16[perm].float(), rtol=0, atol=0)
    torch.testing.assert_close(dense_part(x, fp32=True), x.float() @ w_f16[perm].float().T, rtol=1e-5, atol=1e-5)
    sub_d = dense_part.slice_rows(10, 40).slice_cols(32, 160)
    torch.testing.assert_close(sub_d.dequantize_cpu(), w_f16[perm][10:40, 32:160].float(), rtol=0, atol=0)

    # EXL3 part with row_perm + slice_rows
    packed = _make_packed_part(cols, rows, 6, CODEBOOK_MUL1, seed=777)
    base_w = M5EXL3LinearPart.from_exl3(packed).dequantize_cpu()
    perm_part = M5EXL3LinearPart.from_exl3(packed, row_perm=perm)
    torch.testing.assert_close(perm_part.dequantize_cpu(), base_w[perm], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(perm_part(x, fp32=True), x.float() @ base_w[perm].T, rtol=1e-5, atol=1e-5)
    sub_perm = perm_part.slice_rows(5, 35)
    torch.testing.assert_close(sub_perm.dequantize_cpu(), base_w[perm][5:35], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sub_perm(x, fp32=True), x.float() @ base_w[perm][5:35].T, rtol=1e-5, atol=1e-5)


def test_view_linear_part_direct_shard_loading(tmp_path: Path) -> None:
    d = tmp_path / "m5_lin"
    _write_synthetic_m5_exl3_dir(d)
    gen = torch.Generator().manual_seed(99)
    with open_exl3_view(d) as view:
        # EXL3 lm_head with non-128-aligned TP shard
        assert view.linear_rows("output.weight") == 300
        full_head = view.linear_part("output.weight")
        s0 = view.linear_part("output.weight", r0=0, r1=150)
        s1 = view.linear_part("output.weight", r0=150, r1=300)
        x = torch.randn((3, 256), generator=gen, dtype=torch.bfloat16)
        torch.testing.assert_close(
            torch.cat([s0(x, fp32=True), s1(x, fp32=True)], dim=-1),
            full_head(x, fp32=True),
            rtol=1e-5,
            atol=1e-5,
        )

        # RowParallel EXL3 o_proj column slicing
        full_o = view.linear_part("layers.0.attention.wo.weight")
        o_l = view.linear_part("layers.0.attention.wo.weight", c0=0, c1=64)
        o_r = view.linear_part("layers.0.attention.wo.weight", c0=64, c1=128)
        xo = torch.randn((3, 128), generator=gen, dtype=torch.bfloat16)
        torch.testing.assert_close(
            o_l(xo[:, :64], fp32=True) + o_r(xo[:, 64:], fp32=True),
            full_o(xo, fp32=True),
            rtol=1e-5,
            atol=1e-5,
        )

        # Dense F16 router (`gate.weight`) and GDP `w_decay.weight`
        gate = view.linear_part("layers.3.gate.weight")
        assert not gate.is_exl3 and (gate.rows, gate.cols) == (6, 256)
        assert gate(x, fp32=True).dtype == torch.float32
        decay = view.linear_part("layers.0.attention.w_decay.weight")
        assert not decay.is_exl3 and (decay.rows, decay.cols) == (4, 256)


# ---------------------------------------------------------------------------
# 5. M5EXL3ExpertStage (uniform & mixed-bpw) + Relu2Experts CPU parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mixed_bpw", (False, True))
@pytest.mark.parametrize("round_dtype", (None, torch.bfloat16))
def test_exl3_expert_stage_and_relu2_experts_parity(
    tmp_path: Path, mixed_bpw: bool, round_dtype: torch.dtype | None
) -> None:
    d = tmp_path / f"m5_moe_{int(mixed_bpw)}_{round_dtype}"
    _write_synthetic_m5_exl3_dir(d, pattern="M*E", mixed_expert_bpw=mixed_bpw)

    gen = torch.Generator().manual_seed(321 + int(mixed_bpw))
    with open_exl3_view(d) as view:
        assert view.moe_sublayers() == [1]
        relu2 = view.build_experts(1, clamp=16.0, device="cpu", round_dtype=round_dtype)
        assert isinstance(relu2, Relu2Experts)
        assert isinstance(relu2.up, M5EXL3ExpertStage)
        assert isinstance(relu2.down, M5EXL3ExpertStage)
        assert relu2.up.is_uniform == (not mixed_bpw)
        assert relu2.down.is_uniform == (not mixed_bpw)
        if mixed_bpw:
            assert len(relu2.up.buckets) > 1
        else:
            assert len(relu2.up.buckets) == 1
        assert relu2.up.nbytes > 0 and relu2.down.nbytes > 0
        assert (relu2.E, relu2.F, relu2.L) == (6, 256, 128)

        # Direct stage.run test with shared=True, shared=False, repeated experts, and -1 padding slot
        T, k = 5, 2
        z = torch.randn((T, 128), generator=gen, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 3], [5, 0], [2, -1], [4, 1], [3, 5]], dtype=torch.int32)
        weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [1.0, 0.5], [0.2, 0.8], [0.5, 0.5]], dtype=torch.float32) * 3.16

        # Stage-level direct parity (`shared=True` for w1, `shared=False` for w2)
        h_got = relu2.up.run(z, ids, True)
        h_ref = torch.zeros_like(h_got)
        for t_i in range(T):
            for s_i in range(k):
                e = int(ids[t_i, s_i])
                if e >= 0:
                    w1_f64 = relu2.up.dense(e, torch.float64)
                    h_ref[t_i * k + s_i] = (z[t_i].double() @ w1_f64.T).float()
        torch.testing.assert_close(h_got, h_ref, rtol=1e-5, atol=1e-5)

        # Reference dense oracle per expert (FP64 matmul matching exl3_linear_cpu precision)
        ref_out = torch.zeros((T, 128), dtype=torch.float32)
        for t_i in range(T):
            for s_i in range(k):
                e = int(ids[t_i, s_i])
                if e < 0:
                    continue
                w1_f32, w2_f32 = relu2.dense(e)
                assert w1_f32.shape == (256, 128) and w2_f32.shape == (128, 256)
                w1_f64 = relu2.up.dense(e, torch.float64)
                w2_f64 = relu2.down.dense(e, torch.float64)
                h = (z[t_i].double() @ w1_f64.T).float()
                a = clamped_relu2(h, 16.0, round_dtype)
                if z.dtype in (torch.bfloat16, torch.float16):
                    a = a.to(z.dtype)
                ref_out[t_i] += (a.double() @ w2_f64.T).float() * weights[t_i, s_i]

        got = relu2.run(z, ids, weights)
        assert got.shape == (T, 128) and got.dtype == torch.float32
        torch.testing.assert_close(got, ref_out, rtol=1e-5, atol=1e-5)

        # Float32 input parity against FP32 dense weights too
        z_f32 = z.float()
        ref_f32 = torch.zeros((T, 128), dtype=torch.float32)
        for t_i in range(T):
            for s_i in range(k):
                e = int(ids[t_i, s_i])
                if e < 0:
                    continue
                w1_f32, w2_f32 = relu2.dense(e)
                a = clamped_relu2(z_f32[t_i] @ w1_f32.T, 16.0, round_dtype)
                ref_f32[t_i] += (a @ w2_f32.T) * weights[t_i, s_i]
        torch.testing.assert_close(relu2.run(z_f32, ids, weights), ref_f32, rtol=1e-4, atol=1e-3)

        # Also test forward_routed end-to-end with router logits + bias
        logits = torch.randn((T, 6), generator=gen, dtype=torch.float32)
        bias = torch.randn((6,), generator=gen, dtype=torch.float32) * 0.1
        w_r, ids_r = route(logits, bias, top_k=2, routed_scale=3.16, bias_space="score")
        torch.testing.assert_close(
            relu2.forward_routed(z, logits, bias, top_k=2, routed_scale=3.16, bias_space="score"),
            relu2.run(z, ids_r, w_r),
            rtol=0,
            atol=0,
        )

        # Empty batch T=0
        empty_z = torch.empty((0, 128), dtype=torch.bfloat16)
        empty_ids = torch.empty((0, 2), dtype=torch.int32)
        empty_w = torch.empty((0, 2), dtype=torch.float32)
        assert relu2.run(empty_z, empty_ids, empty_w).shape == (0, 128)


def test_build_experts_tp_and_ep_sharding_parity(tmp_path: Path) -> None:
    d = tmp_path / "m5_moe_shard"
    _write_synthetic_m5_exl3_dir(d, pattern="M*E", mixed_expert_bpw=True)
    gen = torch.Generator().manual_seed(456)
    T = 4
    z = torch.randn((T, 128), generator=gen, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 5], [2, 3], [1, 4], [5, 2]], dtype=torch.int32)
    weights = torch.full((T, 2), 1.58, dtype=torch.float32)

    with open_exl3_view(d) as view:
        full = view.build_experts(1, clamp=16.0, device="cpu", round_dtype=torch.bfloat16)
        ref = full.run(z, ids, weights)

        # 1. Contiguous 2-way shard (TP=2): experts [0,3) and [3,6)
        s0 = view.build_experts(
            1, clamp=16.0, device="cpu", round_dtype=torch.bfloat16,
            expert_indices=range(0, 3), expert_offset=0, global_num_experts=6,
        )
        s1 = view.build_experts(
            1, clamp=16.0, device="cpu", round_dtype=torch.bfloat16,
            expert_indices=range(3, 6), expert_offset=3, global_num_experts=6,
        )
        torch.testing.assert_close(s0.run(z, ids, weights) + s1.run(z, ids, weights), ref, rtol=1e-5, atol=1e-5)

        # 2. Arbitrary non-contiguous EP placement via expert_map
        idx_a = [4, 0, 2]
        map_a = torch.full((6,), -1, dtype=torch.int32)
        for loc, g_e in enumerate(idx_a):
            map_a[g_e] = loc
        idx_b = [5, 1, 3]
        map_b = torch.full((6,), -1, dtype=torch.int32)
        for loc, g_e in enumerate(idx_b):
            map_b[g_e] = loc

        ep_a = view.build_experts(
            1, clamp=16.0, device="cpu", round_dtype=torch.bfloat16,
            expert_indices=idx_a, global_num_experts=6, expert_map=map_a,
        )
        ep_b = view.build_experts(
            1, clamp=16.0, device="cpu", round_dtype=torch.bfloat16,
            expert_indices=idx_b, global_num_experts=6, expert_map=map_b,
        )
        torch.testing.assert_close(ep_a.run(z, ids, weights) + ep_b.run(z, ids, weights), ref, rtol=1e-5, atol=1e-5)
