# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for `vllm_gguf_plugin.glimmer_formats`."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

from vllm_gguf_plugin.glimmer_formats.cuda_ops import FITQ_CODE_TO_ID
from vllm_gguf_plugin.glimmer_formats.nvfp4_embed import (
    _E2M1_VALS,
    dequant_mxfp4_rows,
    dequant_nvfp4_rows,
)
from vllm_gguf_plugin.glimmer_formats.quant_config import PackedGlimmerPart
from vllm_gguf_plugin.glimmer_formats.readers import (
    HONEY_CENTROIDS,
    _E2M1_LUT,
    _UE4M3_LUT,
    _canon_glimmer_prefix,
    _get_honey_unpack_fn,
    _honey_signs_f16,
    _unpack_nvfp4_planes_chunk,
    detect_glimmer_ext_format,
    prepare_glimmer_ext_compat_dir,
)


def test_canon_glimmer_prefix() -> None:
    assert _canon_glimmer_prefix("model.language_model.layers.0.self_attn.q_proj") == "model.layers.0.self_attn.q_proj"
    assert _canon_glimmer_prefix("model.language_model.layers.5.self_attn.gate_proj") == "model.layers.5.self_attn.output_gate_proj"
    assert _canon_glimmer_prefix("language_model.layers.2.mlp.down_proj.weight") == "model.layers.2.mlp.down_proj"
    assert _canon_glimmer_prefix("lm_head") == "lm_head"


def test_fitq_code_ids() -> None:
    assert set(FITQ_CODE_TO_ID.keys()) == {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}
    assert len(set(FITQ_CODE_TO_ID.values())) == 7


def test_nvfp4_e2m1_and_ue4m3_decode() -> None:
    # Check standard E2M1 positive/negative symmetry
    assert _E2M1_LUT[0] == 0.0
    assert _E2M1_LUT[7] == 6.0
    assert _E2M1_LUT[15] == -6.0
    # Check UE4M3: exp=7, man=0 => 1.0 * 2^0 = 1.0 (byte = 7<<3 = 56)
    assert abs(float(_UE4M3_LUT[56]) - 1.0) < 1e-6
    # exp=8, man=4 => 1.5 * 2^1 = 3.0 (byte = (8<<3)|4 = 68)
    assert abs(float(_UE4M3_LUT[68]) - 3.0) < 1e-6

    # Unpack 1 row x 16 cols with lo=2 (1.0), hi=10 (-1.0), scale=1.0, tensor_scale=2.0
    codes = np.full((1, 8), (10 << 4) | 2, dtype=np.uint8)
    scales = np.full((1, 1), 56, dtype=np.uint8)
    out = _unpack_nvfp4_planes_chunk(codes, scales, 2.0).float().numpy()
    assert out.shape == (1, 16)
    assert np.allclose(out[0, 0::2], 2.0)
    assert np.allclose(out[0, 1::2], -2.0)


def test_basalt_scale_tiles_inverse() -> None:
    R, groups = 256, 16
    orig = np.arange(R * groups, dtype=np.uint32).reshape(R, groups) % 127
    orig_u8 = orig.astype(np.uint8)
    # Forward transform from jesdga95/basalt checkpoint_museglimmer.scale_tiles
    tiled = orig_u8.reshape(R // 128, 4, 32, groups // 4, 4).transpose(0, 3, 2, 1, 4).reshape(-1)
    # Inverse in BasaltStqSource._read_nvfp4_planes
    inv = tiled.reshape(R // 128, groups // 4, 32, 4, 4).transpose(0, 3, 2, 1, 4).reshape(R, groups)
    assert np.array_equal(orig_u8, inv)


def test_honey_signs_and_c_unpack_compile() -> None:
    for k_g, vals in HONEY_CENTROIDS.items():
        assert len(vals) == k_g
        assert all(vals[i] < vals[i + 1] for i in range(k_g - 1))
    s1 = _honey_signs_f16("model.language_model.layers.0.self_attn.q_proj.weight", 6656)
    s2 = _honey_signs_f16("model.language_model.layers.0.self_attn.q_proj.weight", 6656)
    assert s1.shape == (6656,)
    assert s1.dtype == torch.float16
    assert torch.equal(s1, s2)
    assert set(s1.unique().tolist()) == {-1.0, 1.0}
    # Verify portable C E8 unpack library compiles and initializes cleanly
    fn = _get_honey_unpack_fn()
    assert fn is not None


def test_detect_and_compat_dir(tmp_path: Path) -> None:
    # 1. fractional_q4 directory
    d_q4 = tmp_path / "int4"
    d_q4.mkdir()
    (d_q4 / "packed_quant_config.json").write_text('{"language_model": {"group_size": 256}}')
    (d_q4 / "config.json").write_text(json.dumps({
        "text_config": {"model_type": "muse_glimmer_text", "hidden_size": 6656, "vocab_size": 202048}
    }))
    assert detect_glimmer_ext_format(d_q4) == ("fractional_q4", d_q4)
    compat = prepare_glimmer_ext_compat_dir(d_q4, tmp_path / "compat_q4")
    cfg = json.loads((compat / "config.json").read_text())
    assert cfg["architectures"] == ["MuseGlimmerForCausalLM"]
    assert cfg["quantization_config"]["quant_method"] == "glimmer_ext"
    assert cfg["quantization_config"]["format"] == "fractional_q4"

    # 2. FITQ single file with minimal valid header
    fitq_p = tmp_path / "model.fitq"
    hdr = json.dumps({"meta": {"model": {"config": {"model_type": "muse_glimmer_text", "hidden_size": 6656}}}}).encode()
    fitq_p.write_bytes(struct.pack("<4sIQ", b"FITQ", 1, len(hdr)) + hdr)
    assert detect_glimmer_ext_format(fitq_p) == ("fitq", fitq_p)
    compat_f = prepare_glimmer_ext_compat_dir(fitq_p, tmp_path / "compat_fitq")
    assert json.loads((compat_f / "config.json").read_text())["quantization_config"]["format"] == "fitq"

    # 3. Basalt single file
    basalt_p = tmp_path / "test.basalt"
    basalt_p.write_bytes(b"BASALTMF")
    assert detect_glimmer_ext_format(basalt_p) == ("basalt_stq", basalt_p)

    # 4. Honey directory
    d_h = tmp_path / "honey"
    d_h.mkdir()
    (d_h / "honey_e8_codec_manifest.json").write_text('{"tensors": {}}')
    assert detect_glimmer_ext_format(d_h) == ("honey_e8", d_h)

    # 5. Per-file generation_config.json fallback when source lacks one
    tok_fb = tmp_path / "tok_fb"
    tok_fb.mkdir()
    (tok_fb / "generation_config.json").write_text('{"eos_token_id": [200001, 200008]}')
    compat_fb = prepare_glimmer_ext_compat_dir(fitq_p, tmp_path / "compat_fitq_fb", tokenizer_fallback_dir=tok_fb)
    assert json.loads((compat_fb / "generation_config.json").read_text())["eos_token_id"] == [200001, 200008]


def test_nvfp4_and_mxfp4_row_dequant() -> None:
    lut = torch.tensor(_E2M1_VALS, dtype=torch.float32)

    # NVFP4: lo=2 (1.0), hi=12 (-2.0), fp8 scale=2.0, tensor scale=0.5 -> +1.0, -2.0
    packed_nv = torch.full((2, 8), (12 << 4) | 2, dtype=torch.uint8)
    scale_fp8 = torch.full((2, 1), 2.0, dtype=torch.float8_e4m3fn)
    scale_2 = torch.tensor([0.5], dtype=torch.float32)
    out_nv = dequant_nvfp4_rows(packed_nv, scale_fp8, scale_2, lut, torch.bfloat16)
    assert out_nv.shape == (2, 16)
    assert out_nv.dtype == torch.bfloat16
    assert torch.allclose(out_nv[:, 0::2].float(), torch.full((2, 8), 1.0))
    assert torch.allclose(out_nv[:, 1::2].float(), torch.full((2, 8), -2.0))

    # MXFP4: OCP E2M1 + UE8M0 block-32; lo=4 (2.0), hi=14 (-4.0), ue8m0=128 (2^1 = 2.0) -> +4.0, -8.0
    packed_mx = torch.full((3, 16), (14 << 4) | 4, dtype=torch.uint8)
    scale_ue8m0 = torch.full((3, 1), 128, dtype=torch.uint8)
    out_mx = dequant_mxfp4_rows(packed_mx, scale_ue8m0, lut, torch.bfloat16, group_size=32)
    assert out_mx.shape == (3, 32)
    assert out_mx.dtype == torch.bfloat16
    assert torch.allclose(out_mx[:, 0::2].float(), torch.full((3, 16), 4.0))
    assert torch.allclose(out_mx[:, 1::2].float(), torch.full((3, 16), -8.0))


def test_fitq_plain8_part_and_bf16_cache() -> None:
    u8 = torch.tensor([[130, 126, 128, 132], [124, 136, 128, 120]], dtype=torch.uint8)
    s_row = torch.tensor([0.5, 0.25], dtype=torch.float16)
    spec = {
        "kind": "fitq_plain8",
        "out_features": 2,
        "in_features": 4,
        "u8": u8,
        "s_row": s_row,
        "sign_in": None,
        "sign_out": None,
        "rot_in": 1,
        "rot_out": 1,
    }
    x = torch.tensor([[1.0, -1.0, 2.0, 0.5]], dtype=torch.bfloat16)
    part_uncached = PackedGlimmerPart(spec, cache_bf16=False)
    part_cached = PackedGlimmerPart(spec, cache_bf16=True)
    assert part_cached.w_bf16 is not None
    assert part_cached._folded_rotations is True
    assert "u8" not in part_cached._buffers
    y_u = part_uncached.forward_prepared(part_uncached.prep_input(x))
    y_c = part_cached.forward_prepared(part_cached.prep_input(x))
    expected_w = ((u8.float() - 128.0) * s_row.float().unsqueeze(-1)).to(torch.bfloat16)
    y_ref = torch.nn.functional.linear(x, expected_w)
    assert torch.allclose(y_u, y_ref)
    assert torch.allclose(y_c, y_ref)
