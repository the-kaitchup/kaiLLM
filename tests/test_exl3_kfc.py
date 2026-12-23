# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for EXL3-KFC (`spiritbuun`) support: ng2..ng8 PLE, mixed-K MoE,
Qwen4/Muse-Glimmer WeightsMapper & compat bridges, and CLI VRAM sizing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_gguf_plugin.exl3.format import (
    CODEBOOK_MUL1,
    EXL3LayerSpec,
    EXL3ModelIndex,
    exl3_linear_cpu,
    inspect_exl3_dir,
    prepare_exl3_compat_dir,
    scan_exl3_safetensors,
)
from vllm_gguf_plugin.exl3.ngram_trellis import (
    EXL3HostEngramTable,
    _MUL1_LUT_NP,
    dequantize_exl3_ngram_rows,
    load_exl3_ngram_aux_tensors,
    scan_exl3_ngram_file,
)
from vllm_gguf_plugin.exl3.quant_config import (
    EXL3Config,
    EXL3LinearMethod,
    _resolve_packed_subprefixes,
)


def _scalar_ref_exl3n(packed_u8: np.ndarray, k_bits: int, row_dim: int) -> np.ndarray:
    """Direct scalar C-reference translation of `buun-llama-cpp`'s `dequantize_row_exl3n_dim`."""
    n_rows = packed_u8.shape[0]
    out = np.zeros((n_rows, row_dim), dtype=np.float32)
    mask = (1 << k_bits) - 1
    pre_chunks = (15 + k_bits - 1) // k_bits
    for r in range(n_rows):
        words = np.frombuffer(packed_u8[r].tobytes(), dtype="<u2")
        scale = float(words[0:1].view(np.float16)[0])
        if k_bits == 8:
            bts = packed_u8[r, 2:]
            prev = int(bts[row_dim - 1])
            for i in range(row_dim):
                cur = int(bts[i])
                state = cur | (prev << 8)
                prev = cur
                x = (state * 0x83DCD12D) & 0xFFFFFFFF
                s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
                out[r, i] = float(_MUL1_LUT_NP[s]) * scale
        else:
            bits = words[1:]

            def read_chunk(pos: int) -> int:
                b = pos * k_bits
                w = b >> 4
                sh = b & 15
                v = int(bits[w]) >> sh
                if sh + k_bits > 16:
                    v |= int(bits[w + 1]) << (16 - sh)
                return v & mask

            state = 0
            for p in range(pre_chunks, 0, -1):
                state = ((state << k_bits) | read_chunk(row_dim - p)) & 0xFFFF
            for i in range(row_dim):
                state = ((state << k_bits) | read_chunk(i)) & 0xFFFF
                x = (state * 0x83DCD12D) & 0xFFFFFFFF
                s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
                out[r, i] = float(_MUL1_LUT_NP[s]) * scale
    return out


@pytest.mark.parametrize("row_dim", [128, 160])
@pytest.mark.parametrize("k_bits", [2, 3, 4, 5, 6, 7, 8])
def test_exl3_ngram_trellis_dequant_bit_exact(row_dim: int, k_bits: int) -> None:
    rng = np.random.default_rng(1000 + row_dim * 10 + k_bits)
    words = 1 + (row_dim // 16) * k_bits
    n_rows = 16
    raw = rng.integers(0, 256, size=(n_rows, words * 2), dtype=np.uint8)
    # Set sane FP16 scales in word 0 so no NaN/Inf from random bits
    scales = rng.uniform(0.05, 0.5, size=(n_rows, 1)).astype(np.float16)
    raw[:, :2] = scales.view(np.uint8)

    ref = _scalar_ref_exl3n(raw, k_bits, row_dim)
    got = dequantize_exl3_ngram_rows(torch.from_numpy(raw.copy()), k_bits, row_dim, torch.float32).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)

    # Verify per-head bias folding matches [T, n_heads, row_dim] addition
    head_bias = torch.randn((4, row_dim), dtype=torch.float32)
    got_b = dequantize_exl3_ngram_rows(
        torch.from_numpy(raw.copy()), k_bits, row_dim, torch.float32, head_bias=head_bias
    ).numpy()
    ref_b = (ref.reshape(4, 4, row_dim) + head_bias.numpy()[None, :, :]).reshape(n_rows, row_dim)
    np.testing.assert_allclose(got_b, ref_b, rtol=1e-6, atol=1e-6)


def test_exl3_host_engram_table_contiguous_and_sharded(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    rng = np.random.default_rng(42)
    row_dim = 128
    k_bits = 8
    words = 1 + (row_dim // 16) * k_bits  # 65
    n_heads = 4
    shard_rows = 12

    def _rand_shard() -> torch.Tensor:
        raw = rng.integers(0, 256, size=(shard_rows, words * 2), dtype=np.uint8)
        raw[:, :2] = rng.uniform(0.1, 0.4, size=(shard_rows, 1)).astype(np.float16).view(np.uint8)
        return torch.from_numpy(raw.view(np.int16).copy())

    s0, s1, s2 = _rand_shard(), _rand_shard(), _rand_shard()
    head_bias = torch.randn((n_heads, row_dim), dtype=torch.float16)
    head_offsets = torch.tensor([0, 9, 18, 27], dtype=torch.int64)
    head_vocab_sizes = torch.tensor([9, 9, 9, 9], dtype=torch.int64)
    layer_mult = torch.tensor([3, 5, 7], dtype=torch.int64)

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    sf_path = tmp_path / "ngram_embedding.safetensors"
    # Deliberately interleave head_bias between shard_0 and shard_1 to exercise non-contiguous shard path too!
    save_file(
        {
            f"{prefix}.shard_0.trellis": s0,
            f"{prefix}.head_bias": head_bias,
            f"{prefix}.shard_1.trellis": s1,
            f"{prefix}.head_offsets": head_offsets,
            f"{prefix}.shard_2.trellis": s2,
            f"{prefix}.head_vocab_sizes": head_vocab_sizes,
            f"{prefix}.layer_multipliers": layer_mult,
        },
        str(sf_path),
        metadata={"format": "exl3_ngram_trellis", "K": "8", "row_dim": "128"},
    )

    spec = scan_exl3_ngram_file(tmp_path)
    assert spec is not None
    assert spec.k_bits == 8
    assert spec.row_dim == 128
    assert spec.total_rows == 3 * shard_rows
    assert len(spec.shards) == 3

    aux = load_exl3_ngram_aux_tensors(spec)
    assert torch.equal(aux["head_offsets"], head_offsets)
    assert torch.equal(aux["head_vocab_sizes"], head_vocab_sizes)
    assert torch.equal(aux["layer_multipliers"], layer_mult)

    table = EXL3HostEngramTable(spec, head_bias=aux["head_bias"])
    # Gather 2 tokens x 4 heads spanning all 3 shards
    ids = torch.tensor([[0, 11, 13, 35], [5, 12, 24, 30]], dtype=torch.long)
    got = table.gather(ids, device="cpu", dtype=torch.float32)
    assert got.shape == (2, 4, 128)

    all_raw = torch.cat([s0, s1, s2], dim=0).view(torch.uint8)
    picked_ref = all_raw[ids.reshape(-1)]
    expected = dequantize_exl3_ngram_rows(
        picked_ref, 8, 128, torch.float32, head_bias=aux["head_bias"]
    ).reshape(2, 4, 128)
    torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)


def test_exl3_mixed_fractional_k_cpu_reference() -> None:
    """Verify mixed per-expert fractional bitrates K in {2.0, 2.5, 3.0, 3.5, 4.0, 5.0} (mul1)."""
    torch.manual_seed(7)
    x = torch.randn(3, 128, dtype=torch.bfloat16)
    for k_half2 in (4, 5, 6, 7, 8, 10):
        trellis = torch.randint(-32768, 32767, (8, 8, k_half2 * 8), dtype=torch.int16)
        suh = torch.randn(128, dtype=torch.float16) * 0.25
        svh = torch.randn(128, dtype=torch.float16) * 0.25
        y = exl3_linear_cpu(x, trellis, suh, svh, k_half2, CODEBOOK_MUL1, out_features=128)
        assert y.shape == (3, 128)
        assert torch.isfinite(y).all()


def test_apply_vllm_mapper_qwen4_and_muse_glimmer() -> None:
    def _dummy_spec(prefix: str) -> EXL3LayerSpec:
        return EXL3LayerSpec(
            prefix=prefix, tk=8, tn=8, k_half2=8, codebook=CODEBOOK_MUL1,
            trellis_file="m.safetensors", su_key=f"{prefix}.suh", su_file="m.safetensors",
            su_is_packed=False, sv_key=f"{prefix}.svh", sv_file="m.safetensors", sv_is_packed=False,
        )

    class _FakeMapper:
        def __init__(self, prefixes: dict[str, str | None], substrs: dict[str, str | None] | None = None):
            self.prefixes = prefixes
            self.substrs = substrs or {}

        def map_name(self, key: str) -> str | None:
            for s, r in self.substrs.items():
                if s in key:
                    if r is None:
                        return None
                    key = key.replace(s, r, 1)
            for p, r in self.prefixes.items():
                if key.startswith(p):
                    if r is None:
                        return None
                    key = r + key[len(p):]
                    break
            return key

    # Case 1: Qwen4ExpForConditionalGeneration (`lm_head.` -> `language_model.lm_head.`, `mtp.` -> None)
    qcfg = EXL3Config(bits=4, codebook="mul1")
    qcfg.exl3_index = EXL3ModelIndex(
        model_dir=Path("/tmp"),
        config={},
        layers={
            "lm_head": _dummy_spec("lm_head"),
            "model.language_model.layers.0.linear_attn.in_proj_qkv": _dummy_spec("model.language_model.layers.0.linear_attn.in_proj_qkv"),
            "mtp.layers.0.self_attn.q_proj": _dummy_spec("mtp.layers.0.self_attn.q_proj"),
        },
    )
    qcfg.apply_vllm_mapper(
        _FakeMapper(
            prefixes={
                "lm_head.": "language_model.lm_head.",
                "model.language_model.": "language_model.model.",
                "mtp.": None,
            }
        )
    )
    assert "language_model.lm_head" in qcfg.exl3_index.layers
    assert "language_model.model.layers.0.linear_attn.in_proj_qkv" in qcfg.exl3_index.layers
    assert not any("mtp" in k for k in qcfg.exl3_index.layers)

    # Case 2: MuseGlimmerForCausalLM (`.self_attn.gate_proj` -> `.self_attn.output_gate_proj`)
    qcfg2 = EXL3Config(bits=4, codebook="mul1")
    qcfg2.exl3_index = EXL3ModelIndex(
        model_dir=Path("/tmp"),
        config={},
        layers={
            "lm_head": _dummy_spec("lm_head"),
            "model.language_model.layers.0.self_attn.gate_proj": _dummy_spec("model.language_model.layers.0.self_attn.gate_proj"),
            "model.language_model.layers.0.mlp.gate_proj": _dummy_spec("model.language_model.layers.0.mlp.gate_proj"),
        },
    )
    qcfg2.apply_vllm_mapper(
        _FakeMapper(
            prefixes={"model.language_model.": "model."},
            substrs={".self_attn.gate_proj": ".self_attn.output_gate_proj"},
        )
    )
    assert "lm_head" in qcfg2.exl3_index.layers
    assert "model.layers.0.self_attn.output_gate_proj" in qcfg2.exl3_index.layers
    assert "model.layers.0.mlp.gate_proj" in qcfg2.exl3_index.layers


def test_exl3_linear_method_qwen4_in_proj_qkvz_and_qsa_qkv(tmp_path: Path) -> None:
    """Verify EXL3LinearMethod handles 2-spec->4-part `in_proj_qkvz` and 4-part QSA `qkv_proj`."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors: dict[str, torch.Tensor] = {}

    def _add_exl3(prefix: str, in_dim: int, out_dim: int, k_half2: int = 8) -> None:
        tk, tn = in_dim // 16, out_dim // 16
        tensors[f"{prefix}.trellis"] = torch.randint(-32768, 32767, (tk, tn, k_half2 * 8), dtype=torch.int16)
        tensors[f"{prefix}.suh"] = torch.ones(in_dim, dtype=torch.float16)
        tensors[f"{prefix}.svh"] = torch.ones(out_dim, dtype=torch.float16)
        tensors[f"{prefix}.mul1"] = torch.empty(0, dtype=torch.float16)

    # GDN `in_proj_qkvz` (in_proj_qkv = 256+256+512 = 1024, in_proj_z = 512)
    _add_exl3("model.layers.0.linear_attn.in_proj_qkv", 128, 1024, k_half2=8)
    _add_exl3("model.layers.0.linear_attn.in_proj_z", 128, 512, k_half2=7)
    # QSA `qkv_proj` (q=256, k=128, v=128, indexer.index_qk_proj=256)
    _add_exl3("model.layers.3.self_attn.q_proj", 128, 256, k_half2=8)
    _add_exl3("model.layers.3.self_attn.k_proj", 128, 128, k_half2=8)
    _add_exl3("model.layers.3.self_attn.v_proj", 128, 128, k_half2=8)
    _add_exl3("model.layers.3.self_attn.indexer.index_qk_proj", 128, 256, k_half2=8)

    sf = tmp_path / "model.safetensors"
    save_file(tensors, str(sf))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "exl3"}}))

    index = scan_exl3_safetensors(tmp_path)
    packed_map = {
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "qkv_proj": ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"],
    }

    qcfg = EXL3Config(bits=4, codebook="mul1")
    qcfg.exl3_index = index
    qcfg.exl3_device = torch.device("cpu")

    with safe_open(str(sf), framework="pt", device="cpu") as fh:
        qcfg.exl3_handles = {"model.safetensors": fh}

        # 1. `in_proj_qkvz` TP=1 (2 specs -> 4 partition sizes -> 2 fused parts)
        specs_qkvz = _resolve_packed_subprefixes("model.layers.0.linear_attn.in_proj_qkvz", index, packed_map)
        assert specs_qkvz is not None and len(specs_qkvz) == 2
        layer1 = torch.nn.Module()
        layer1.tp_rank, layer1.tp_size = 0, 1
        m1 = EXL3LinearMethod(qcfg, specs_qkvz, prefix="model.layers.0.linear_attn.in_proj_qkvz")
        m1.create_weights(layer1, 128, [256, 256, 512, 512], 128, 1536, torch.bfloat16)
        assert len(layer1.exl3_parts) == 2
        assert layer1.exl3_out_sizes == [1024, 512]
        assert layer1.exl3_can_fast_multi is True

        # 2. `in_proj_qkvz` TP=2 rank=1 (4 exact TP-sliced parts matching Q/K/V/Z layout)
        layer2 = torch.nn.Module()
        layer2.tp_rank, layer2.tp_size = 1, 2
        m2 = EXL3LinearMethod(qcfg, specs_qkvz, prefix="model.layers.0.linear_attn.in_proj_qkvz")
        m2.create_weights(layer2, 128, [128, 128, 256, 256], 128, 1536, torch.bfloat16)
        assert len(layer2.exl3_parts) == 4
        assert layer2.exl3_out_sizes == [128, 128, 256, 256]
        assert layer2.exl3_can_fast_multi is False

        # 3. QSA `qkv_proj`: temporary 3-part QKVParallelLinear AND final 4-part Qwen4ExpQSAQKVIndexerLinear
        specs_qsa = _resolve_packed_subprefixes("model.layers.3.self_attn.qkv_proj", index, packed_map)
        assert specs_qsa is not None and len(specs_qsa) == 4
        layer_tmp3 = torch.nn.Module()
        layer_tmp3.tp_rank, layer_tmp3.tp_size = 0, 1
        m3 = EXL3LinearMethod(qcfg, specs_qsa, prefix="model.layers.3.self_attn.qkv_proj")
        m3.create_weights(layer_tmp3, 128, [256, 128, 128], 128, 512, torch.bfloat16)
        assert len(layer_tmp3.exl3_parts) == 3

        layer_qsa4 = torch.nn.Module()
        layer_qsa4.tp_rank, layer_qsa4.tp_size = 1, 2
        layer_qsa4.num_kv_head_replicas = 2
        m4 = EXL3LinearMethod(qcfg, specs_qsa, prefix="model.layers.3.self_attn.qkv_proj")
        m4.create_weights(layer_qsa4, 128, [128, 128, 128, 256], 128, 768, torch.bfloat16)
        assert len(layer_qsa4.exl3_parts) == 4
        assert layer_qsa4.exl3_out_sizes == [128, 128, 128, 256]
        assert layer_qsa4.exl3_can_fast_multi is False  # > 3 parts uses per-part v4.1b MMA cleanly


def test_prepare_exl3_compat_dir_qwen4_and_muse_glimmer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    # 1. Qwen4 EXL3-KFC (`qwen4_moe` -> `qwen4_exp`)
    q4_dir = tmp_path / "Qwen4-35B-A3B-EXL3-KFC-3.50bpw"
    q4_dir.mkdir()
    q4_cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 40},
        "vision_config": {"model_type": "qwen4_moe_vision", "hidden_size": 1152},
        "quantization_config": {"quant_method": "exl3", "bits": 4, "bpw": 3.5, "codebook": "mul1"},
    }
    (q4_dir / "config.json").write_text(json.dumps(q4_cfg))
    (q4_dir / "ngram_embedding.safetensors").write_bytes(b"placeholder")
    (q4_dir / "tokenizer.json").write_text("{}")

    fam = inspect_exl3_dir(q4_dir)
    assert fam is not None
    assert fam["architecture"] == "qwen4exp"
    assert fam["has_exl3_ngram"] is True
    assert fam["language_model_only"] is True
    assert fam["enable_prefix_caching"] is False

    overlay = prepare_exl3_compat_dir(q4_dir)
    assert overlay != q4_dir
    ov_cfg = json.loads((overlay / "config.json").read_text())
    assert ov_cfg["architectures"] == ["Qwen4ExpForConditionalGeneration"]
    assert ov_cfg["model_type"] == "qwen4_exp"
    assert ov_cfg["text_config"]["model_type"] == "qwen4_exp_text"
    assert ov_cfg["vision_config"]["model_type"] == "qwen4_exp_vision"
    assert (overlay / "ngram_embedding.safetensors").is_symlink()
    # Original untouched!
    assert json.loads((q4_dir / "config.json").read_text())["model_type"] == "qwen4_moe"

    # 2. Muse-Glimmer EXL3-KFC (with EXL3 vision shard -> flattened `muse_glimmer_text`)
    mg_dir = tmp_path / "Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw"
    mg_dir.mkdir()
    mg_cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 4096,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
        },
        "vision_config": {"model_type": "muse_glimmer_vision", "hidden_size": 1536},
        "quantization_config": {"quant_method": "exl3", "bits": 4, "vision_bits": 6},
    }
    (mg_dir / "config.json").write_text(json.dumps(mg_cfg))
    (mg_dir / "model-vision-exl3.safetensors").write_bytes(b"placeholder")

    mg_fam = inspect_exl3_dir(mg_dir)
    assert mg_fam is not None
    assert mg_fam["architecture"] == "muse-glimmer"
    assert mg_fam["language_model_only"] is False  # flattened compat dir has no vision_config

    mg_ov = prepare_exl3_compat_dir(mg_dir)
    assert mg_ov != mg_dir
    mg_ov_cfg = json.loads((mg_ov / "config.json").read_text())
    assert mg_ov_cfg["model_type"] == "muse_glimmer_text"
    assert mg_ov_cfg["architectures"] == ["MuseGlimmerForCausalLM"]
    assert "vision_config" not in mg_ov_cfg
    assert mg_ov_cfg["quantization_config"]["quant_method"] == "exl3"


def test_cli_vram_sizing_excludes_ngram_and_vision_and_detects_kfc_kv(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from kaillm.cli import _estimate_humming_kv_bytes, _safetensors_vram_weight_bytes

    save_file({"model.language_model.embed_tokens.weight": torch.zeros(16, 16, dtype=torch.bfloat16)}, str(tmp_path / "model-00001-of-00001.safetensors"))
    save_file({"model.vision_tower.layers.0.attn.q_proj.trellis": torch.zeros(1024, dtype=torch.int16)}, str(tmp_path / "model-vision-exl3.safetensors"))
    save_file({"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis": torch.zeros(4096, dtype=torch.int16)}, str(tmp_path / "ngram_embedding.safetensors"))

    vram_bytes = _safetensors_vram_weight_bytes(tmp_path)
    assert vram_bytes == 16 * 16 * 2  # excludes BOTH vision shard and ngram_embedding.safetensors!

    # Qwen4 EXL3-KFC KV estimate
    (tmp_path / "config.json").write_text(
        json.dumps({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "full_attention_interval": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_compress_ratio": 4,
            },
            "quantization_config": {"quant_method": "exl3", "bpw": 3.5},
        })
    )
    kv_est, arch = _estimate_humming_kv_bytes(tmp_path, 32768)
    assert arch == "qwen4exp"
    assert kv_est is not None and kv_est[0] > 0


def test_exl3_mixed_bf16_qsa_qkv_and_mtp_offset(tmp_path: Path) -> None:
    """Verify mixed EXL3 + unquantized BF16 fused projection & MTP layer offset remapping (40 -> 0)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors: dict[str, torch.Tensor] = {}

    def _add_exl3(prefix: str, in_dim: int, out_dim: int, k_half2: int = 4) -> None:
        tk, tn = in_dim // 16, out_dim // 16
        tensors[f"{prefix}.trellis"] = torch.randint(-32768, 32767, (tk, tn, k_half2 * 8), dtype=torch.int16)
        tensors[f"{prefix}.suh"] = torch.ones(in_dim, dtype=torch.float16) * 0.1
        tensors[f"{prefix}.svh"] = torch.ones(out_dim, dtype=torch.float16) * 0.1
        tensors[f"{prefix}.mul1"] = torch.empty(0, dtype=torch.float16)

    # EXL3-KFC MTP layer 0: q/k/v are EXL3 while indexer.index_qk_proj is BF16!
    _add_exl3("mtp.layers.0.self_attn.q_proj", 128, 256, k_half2=4)
    _add_exl3("mtp.layers.0.self_attn.k_proj", 128, 128, k_half2=4)
    _add_exl3("mtp.layers.0.self_attn.v_proj", 128, 128, k_half2=4)
    tensors["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"] = torch.randn(256, 128, dtype=torch.bfloat16) * 0.1

    sf = tmp_path / "model.safetensors"
    save_file(tensors, str(sf))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "exl3"}}))

    index = scan_exl3_safetensors(tmp_path)
    packed_map = {"qkv_proj": ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]}
    specs = _resolve_packed_subprefixes(
        "mtp.layers.40.self_attn.qkv_proj", index, packed_map, mtp_layer_offset=40
    )
    assert specs is not None and len(specs) == 4

    qcfg = EXL3Config(bits=4, codebook="mul1")
    qcfg.exl3_index = index
    qcfg.exl3_device = torch.device("cpu")
    qcfg._qwen4_mtp_layer_offset = 40

    with safe_open(str(sf), framework="pt", device="cpu") as fh:
        qcfg.exl3_handles = {"model.safetensors": fh}
        layer = torch.nn.Module()
        layer.tp_rank, layer.tp_size = 0, 1
        meth = EXL3LinearMethod(qcfg, specs, prefix="mtp.layers.40.self_attn.qkv_proj")
        meth.create_weights(layer, 128, [256, 128, 128, 256], 128, 768, torch.bfloat16)
        assert len(layer.exl3_parts) == 4
        assert layer.exl3_can_fast_multi is False
        assert "mtp.layers.0.self_attn.indexer.index_qk_proj.weight" in qcfg.exl3_consumed_unquant_keys

        x = torch.randn(2, 128, dtype=torch.bfloat16)
        y = meth.apply(layer, x)
        assert y.shape == (2, 768)
        assert torch.isfinite(y).all()
        # Verify the BF16 indexer slice matches exact F.linear
        expected_idx = torch.nn.functional.linear(x, tensors["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"])
        torch.testing.assert_close(y[:, 512:], expected_idx, rtol=1e-2, atol=1e-2)
