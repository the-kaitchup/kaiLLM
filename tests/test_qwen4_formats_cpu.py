"""CPU unit tests for Qwen4-35B-A3B extended format decoders (`qwen4_formats`: FITQ, Sushi-STQ, Basalt-STQ)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime-source"))

from vllm_gguf_plugin.qwen4_formats.loader import (  # noqa: E402
    detect_qwen4_ext_format,
    iter_qwen4_fitq_weights,
    iter_qwen4_sushi_stq_weights,
    prepare_qwen4_ext_compat_dir,
)
from vllm_gguf_plugin.qwen4_formats.stq_tables import (  # noqa: E402
    IQ4_NL_KVALUES,
    decode_stq_matrix_bf16,
    dequant_ggml_iq4_nl_rows,
    dequant_ggml_q8_0_rows,
    mlx_affine_dequant_bf16,
    pair1_table_digest,
    spec1_table_digest,
)


def test_codebook_digests_match_beamivalice_sushi() -> None:
    assert spec1_table_digest("spec1-w15") == "37f72431"
    assert spec1_table_digest("spec1-w16") == "a8acacfc"
    assert pair1_table_digest() == "c089b4eb"


def test_pair1_pair_major_and_sushi_order_exact_parity() -> None:
    rng = np.random.default_rng(42)
    N, K, rate_n = 128, 256, 48
    tk, tn = K // 16, N // 16
    tr_sushi = torch.from_numpy(rng.integers(0, 65536, size=(tk, tn, rate_n), dtype=np.uint16))
    tr_pm = tr_sushi.reshape(tk, N // 32, 2, rate_n).permute(1, 0, 2, 3).contiguous()
    su = torch.from_numpy(rng.normal(0.0, 0.03, size=(K,)).astype(np.float16))
    sv = torch.from_numpy(rng.normal(0.0, 1.0, size=(N,)).astype(np.float16))

    w_sushi = decode_stq_matrix_bf16(tr_sushi, su, sv, codebook="pair1", rate_n=rate_n, pair_major=False)
    w_pm = decode_stq_matrix_bf16(tr_pm, su, sv, codebook="pair1", rate_n=rate_n, pair_major=True)
    assert w_sushi.shape == (N, K)
    assert w_sushi.dtype == torch.bfloat16
    assert torch.isfinite(w_sushi).all()
    assert torch.equal(w_sushi, w_pm)


def test_spec1_w15_decode_finite_and_unit_scale() -> None:
    rng = np.random.default_rng(7)
    N, K, rate_n = 128, 128, 96
    tr = torch.from_numpy(rng.integers(0, 65536, size=(K // 16, N // 16, rate_n), dtype=np.uint16))
    su = torch.ones(K, dtype=torch.float16)
    sv = torch.ones(N, dtype=torch.float16)
    w = decode_stq_matrix_bf16(tr, su, sv, codebook="spec1", rate_n=rate_n, window=15, table="spec1-w15")
    assert w.shape == (N, K)
    assert torch.isfinite(w).all()
    std = float(w.float().std())
    assert 0.3 < std < 3.0, f"Unexpected SPEC1 decode std={std}"


def test_mlx_affine_8bit_exact() -> None:
    rng = np.random.default_rng(123)
    N, K, gs = 16, 128, 64
    q_u8 = rng.integers(0, 256, size=(N, K), dtype=np.uint8)
    w_u32 = torch.from_numpy(q_u8.view(np.uint32).copy())
    sc = torch.from_numpy(rng.uniform(0.001, 0.02, size=(N, K // gs)).astype(np.float32)).to(torch.bfloat16)
    bi = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(N, K // gs)).astype(np.float32)).to(torch.bfloat16)
    got = mlx_affine_dequant_bf16(w_u32, sc, bi, bits=8, group_size=gs)
    ref = (
        torch.from_numpy(q_u8.reshape(N, K // gs, gs).astype(np.float32))
        * sc.float().unsqueeze(-1)
        + bi.float().unsqueeze(-1)
    ).reshape(N, K).to(torch.bfloat16)
    assert torch.equal(got, ref)


def test_ggml_q8_0_and_iq4_nl_exact() -> None:
    # Q8_0: 2 blocks (rows=2, cols=32)
    buf = bytearray()
    ref_rows = []
    for s_val, q_val in [(0.5, 10), (0.25, -4)]:
        buf.extend(np.float16(s_val).tobytes())
        buf.extend(np.full(32, q_val, dtype=np.int8).tobytes())
        ref_rows.append(np.full(32, float(np.float16(s_val)) * q_val, dtype=np.float32))
    got = dequant_ggml_q8_0_rows(bytes(buf), 2, 32)
    assert torch.allclose(got.float(), torch.from_numpy(np.stack(ref_rows)), atol=1e-2)

    # IQ4_NL: 1 block (rows=1, cols=32), lo nibble=8 (+1), hi nibble=9 (+13)
    buf4 = bytearray()
    buf4.extend(np.float16(0.5).tobytes())
    buf4.extend(np.full(16, (9 << 4) | 8, dtype=np.uint8).tobytes())
    got4 = dequant_ggml_iq4_nl_rows(bytes(buf4), 1, 32)
    expected = np.concatenate([np.full(16, 0.5 * IQ4_NL_KVALUES[8]), np.full(16, 0.5 * IQ4_NL_KVALUES[9])])
    assert torch.allclose(got4[0].float(), torch.from_numpy(expected.astype(np.float32)), atol=1e-2)


def test_synthetic_sushi_stq_detect_compat_and_iter(tmp_path: Path) -> None:
    pack = tmp_path / "sushi_pack"
    pack.mkdir()
    cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
        "trunk_quant": {"format": "stq", "k": 6, "codebook": "spec1", "window": 15, "codebook_table": "spec1-w15"},
        "expert_quant": {"format": "stq", "k": 4, "codebook": "pair1", "window": 16},
        "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 1, "num_experts": 2},
    }
    (pack / "config.json").write_text(json.dumps(cfg))
    save_file(
        {
            "language_model.model.layers.0.linear_attn.conv1d.weight": torch.zeros((16, 4, 1), dtype=torch.bfloat16),
            "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight": torch.full((16,), 1.25, dtype=torch.bfloat16),
            "language_model.model.layers.0.linear_attn.norm.weight": torch.full((16,), 0.95, dtype=torch.bfloat16),
            "language_model.model.layers.0.mlp.gate.weight": torch.zeros((2, 128), dtype=torch.bfloat16),
            "language_model.model.embed_tokens.weight": torch.zeros((4, 32), dtype=torch.uint32),
            "language_model.model.embed_tokens.scales": torch.ones((4, 2), dtype=torch.bfloat16),
            "language_model.model.embed_tokens.biases": torch.zeros((4, 2), dtype=torch.bfloat16),
        },
        str(pack / "model-trunk.safetensors"),
    )
    save_file(
        {
            "language_model.model.layers.0.self_attn.o_proj.trellis": torch.zeros((8, 8, 96), dtype=torch.uint16),
            "language_model.model.layers.0.self_attn.o_proj.suh": torch.ones(128, dtype=torch.float16),
            "language_model.model.layers.0.self_attn.o_proj.svh": torch.ones(128, dtype=torch.float16),
            "language_model.lm_head.trellis": torch.zeros((8, 8, 96), dtype=torch.uint16),
            "language_model.lm_head.suh": torch.ones(128, dtype=torch.float16),
            "language_model.lm_head.svh": torch.ones(128, dtype=torch.float16),
        },
        str(pack / "trunk-stq.safetensors"),
        metadata={"format": "stq", "codebook": "spec1", "window": "15", "k": "6"},
    )
    save_file(
        {
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.trellis": torch.zeros((2, 8, 8, 64), dtype=torch.uint16),
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.suh": torch.ones((2, 128), dtype=torch.float16),
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.svh": torch.ones((2, 128), dtype=torch.float16),
        },
        str(pack / "layer-0.safetensors"),
        metadata={"format": "stq", "codebook": "pair1", "window": "16", "k": "4"},
    )

    assert detect_qwen4_ext_format(pack) == ("qwen4_sushi_stq", pack)
    compat = prepare_qwen4_ext_compat_dir(pack, tmp_path / "compat", reference_config_path=pack / "config.json")
    assert detect_qwen4_ext_format(compat) == ("qwen4_sushi_stq", pack.resolve())
    c_cfg = json.loads((compat / "config.json").read_text())
    assert c_cfg["model_type"] == "qwen4_exp"
    assert c_cfg["architectures"] == ["Qwen4ExpForConditionalGeneration"]

    yielded = dict(iter_qwen4_sushi_stq_weights(pack, torch.device("cpu")))
    assert yielded["model.language_model.layers.0.linear_attn.conv1d.weight"].shape == (16, 1, 4)
    assert torch.allclose(yielded["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"].float(), torch.full((16,), 0.25), atol=1e-2)
    assert torch.allclose(yielded["model.language_model.layers.0.linear_attn.norm.weight"].float(), torch.full((16,), 0.95), atol=1e-2)
    assert yielded["model.language_model.embed_tokens.weight"].shape == (4, 128)
    assert yielded["model.language_model.layers.0.self_attn.o_proj.weight"].shape == (128, 128)
    assert yielded["lm_head.weight"].shape == (128, 128)
    assert yielded["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"].shape == (128, 128)
    assert yielded["model.language_model.layers.0.mlp.experts.1.gate_proj.weight"].shape == (128, 128)


def test_synthetic_fitq_detect_and_iter(tmp_path: Path) -> None:
    import struct

    fitq_p = tmp_path / "model.fitq"
    # Build minimal FITQ v1 with exact + int8row + plain8 + split gate_up
    payload = bytearray()
    def _add(b: bytes) -> list[int]:
        off = len(payload)
        payload.extend(b)
        return [off, len(b)]

    exact_arr = np.full((8,), 0.5, dtype=np.float32)
    emb_u8 = np.full((4, 16), 138, dtype=np.uint8)  # (138-128)*0.1 = +1.0
    emb_sc = np.full((4,), 0.1, dtype=np.float16)
    gu_arr = np.concatenate([np.ones((4, 8), dtype=np.float32), np.full((4, 8), -2.0, dtype=np.float32)], axis=0)

    hdr = {
        "format": "fitq-1.0",
        "arch": "qwen4x",
        "experts_per_token": 8,
        "tensors": {
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": {
                "kind": "exact", "dtype": "F32", "shape": [8], "parts": {"data": _add(exact_arr.tobytes())},
            },
            "model.language_model.embed_tokens.weight": {
                "kind": "int8row", "shape": [4, 16], "parts": {"u8": _add(emb_u8.tobytes()), "scale": _add(emb_sc.tobytes())},
            },
            "model.language_model.layers.0.mlp.experts.0.gate_up": {
                "kind": "exact", "dtype": "F32", "shape": [8, 8], "parts": {"data": _add(gu_arr.tobytes())},
            },
            "mtp.layers.0.norm.weight": {
                "kind": "exact", "dtype": "F32", "shape": [8], "parts": {"data": _add(exact_arr.tobytes())},
            },
        },
    }
    hb = json.dumps(hdr).encode("utf-8")
    fitq_p.write_bytes(struct.pack("<4sIQ", b"FITQ", 1, len(hb)) + hb + bytes(payload))

    assert detect_qwen4_ext_format(fitq_p) == ("qwen4_fitq", fitq_p)
    assert detect_qwen4_ext_format(tmp_path) == ("qwen4_fitq", fitq_p)
    got = dict(iter_qwen4_fitq_weights(fitq_p, torch.device("cpu")))
    assert "mtp.layers.0.norm.weight" not in got
    assert torch.allclose(got["model.language_model.embed_tokens.weight"].float(), torch.ones((4, 16)), atol=2e-2)
    assert torch.allclose(got["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"], torch.ones((4, 8)))
    assert torch.allclose(got["model.language_model.layers.0.mlp.experts.0.up_proj.weight"], torch.full((4, 8), -2.0))
