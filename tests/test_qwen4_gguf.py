# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Qwen4-Exp (`qwen4exp`) GGUF metadata, tensor mapping, Engram, MoE & CLI."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

import gguf  # noqa: E402
from gguf import GGMLQuantizationType as QT  # noqa: E402

from kaillm import cli as kaillm_cli  # noqa: E402
from kaillm.models import resolve_ple  # noqa: E402
from vllm_gguf_plugin import serve as gguf_serve  # noqa: E402
from vllm_gguf_plugin import serving_defaults  # noqa: E402
from vllm_gguf_plugin.qwen4.engram import (  # noqa: E402
    Qwen4GGUFHostNGramEmbedding,
    Qwen4HostEngramTable,
)
from vllm_gguf_plugin.qwen4_metadata import (  # noqa: E402
    peek_gguf_architecture,
    qwen4_config_dict,
    qwen4_eog_ids,
    qwen4_tokenizer_dicts,
    read_gguf_header_full,
    resolve_qwen4_shards,
)
from vllm_gguf_plugin.weight_utils import (  # noqa: E402
    gguf_quant_weights_iterator,
    gguf_tensor_views,
)

_FIXTURE_ENV = os.environ.get("KAILLM_QWEN4_FIXTURE_DIR", "").strip()
FIXTURE_DIR = Path(_FIXTURE_ENV) if _FIXTURE_ENV else None
REAL_HDR1 = (FIXTURE_DIR / "qwen4_hdr1.bin") if FIXTURE_DIR is not None else None
REAL_HDR2 = (FIXTURE_DIR / "qwen4_hdr2.bin") if FIXTURE_DIR is not None else None
REAL_CFG = (FIXTURE_DIR / "qwen4_config.json") if FIXTURE_DIR is not None else None

HAS_REAL_HEADERS = bool(
    REAL_HDR1 is not None
    and REAL_HDR2 is not None
    and REAL_CFG is not None
    and REAL_HDR1.is_file()
    and REAL_HDR2.is_file()
    and REAL_CFG.is_file()
)


def _gguf_dequant_compat(arr: np.ndarray, qtype: QT) -> np.ndarray:
    """Invoke gguf.quants.dequantize safely on both NumPy 1.21 (non-contig split) and 2.x."""
    orig_hsplit = np.hsplit
    orig_split = np.split

    def _contig_hsplit(a, indices_or_sections):
        return [np.ascontiguousarray(part) for part in orig_hsplit(a, indices_or_sections)]

    def _contig_split(a, indices_or_sections, axis=0):
        return [np.ascontiguousarray(part) for part in orig_split(a, indices_or_sections, axis=axis)]

    np.hsplit = _contig_hsplit
    np.split = _contig_split
    try:
        return np.ascontiguousarray(gguf.quants.dequantize(np.ascontiguousarray(arr), qtype))
    finally:
        np.hsplit = orig_hsplit
        np.split = orig_split


def _install_vllm_stubs_if_missing() -> None:
    """Allow importing plugin helpers on minimal CPU environments without vllm installed."""
    if "vllm" in sys.modules:
        return
    try:
        import vllm  # noqa: F401
        return
    except ImportError:
        pass
    import logging

    vllm_mod = types.ModuleType("vllm")
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: logging.getLogger(name)
    vllm_mod.logger = logger_mod
    sys.modules["vllm"] = vllm_mod
    sys.modules["vllm.logger"] = logger_mod


def _write_minimal_gguf(path: Path, kv: dict, tensors: list[tuple[str, tuple[int, ...], QT, bytes]]):
    """Write a valid GGUF v3 file with arbitrary scalar/array/string KV metadata and tensors."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv))

    def pack_str(s: str):
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    for k, (kind, val) in kv.items():
        pack_str(k)
        buf.extend(struct.pack("<I", kind))
        if kind == 8:
            pack_str(val)
        elif kind == 9:
            item_kind, seq = val
            buf.extend(struct.pack("<IQ", item_kind, len(seq)))
            if item_kind == 8:
                for s in seq:
                    pack_str(s)
            else:
                fmt = {4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q"}[item_kind]
                buf.extend(struct.pack("<" + fmt * len(seq), *seq))
        else:
            fmt = {4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q"}[kind]
            buf.extend(struct.pack("<" + fmt, val))

    alignment = 32
    rel = 0
    payloads = []
    for name, dims, qtype, data in tensors:
        pack_str(name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", int(qtype), rel))
        pad = (-len(data)) % alignment
        payloads.append(data + b"\x00" * pad)
        rel += len(data) + pad

    pad_hdr = (-len(buf)) % alignment
    buf.extend(b"\x00" * pad_hdr)
    for p in payloads:
        buf.extend(p)
    path.write_bytes(bytes(buf))


class _FakeReaderTensor:
    def __init__(self, name: str, shape: tuple[int, ...], qtype: QT, data: np.ndarray, data_offset: int = 0):
        self.name = name
        self.shape = np.array(shape, dtype=np.int64)
        self.tensor_type = qtype
        self.data = data
        self.n_bytes = data.nbytes
        self.n_elements = int(np.prod(shape))
        self.data_offset = data_offset

    def _replace(self, **kw):
        out = _FakeReaderTensor(
            kw.get("name", self.name),
            tuple(kw.get("shape", self.shape)),
            kw.get("tensor_type", self.tensor_type),
            kw.get("data", self.data),
            kw.get("data_offset", self.data_offset),
        )
        out.n_bytes = kw.get("n_bytes", out.n_bytes)
        out.n_elements = kw.get("n_elements", out.n_elements)
        return out


class TestQwen4GGUF(unittest.TestCase):
    @unittest.skipUnless(
        HAS_REAL_HEADERS,
        "Real Qwen4 GGUF headers not present (set KAILLM_QWEN4_FIXTURE_DIR)",
    )
    def test_real_qwen4_metadata_matches_hf_config(self):
        self.assertEqual(peek_gguf_architecture(REAL_HDR1), "qwen4exp")
        md, t1, _ = read_gguf_header_full(REAL_HDR1)
        _, t2, _ = read_gguf_header_full(REAL_HDR2)
        self.assertEqual(len(t1), 911)
        self.assertEqual(len(t2), 1)
        self.assertEqual(t2[0]["name"], "per_layer_token_embd.weight")
        self.assertEqual(t2[0]["shape"], (128, 160003584))
        self.assertEqual(t2[0]["tensor_type"], QT.IQ4_NL)

        names = {t["name"] for t in t1 + t2}
        shapes = {t["name"]: t["shape"] for t in t1 + t2}
        cfg = qwen4_config_dict(md, names, shapes)
        ref = json.loads(REAL_CFG.read_text())["text_config"]

        self.assertEqual(cfg["model_type"], "qwen4_exp_text")
        self.assertEqual(cfg["architectures"], ["Qwen4ExpForCausalLM"])
        self.assertEqual(cfg["output_gate_type"], "sigmoid")
        self.assertEqual(cfg["ple_layer_ids"], [2])
        self.assertEqual(cfg["ple_embed_dim"], 2048)
        self.assertEqual(cfg["eos_token_id"], 248044)
        self.assertEqual(cfg["ngram_vocab_size_base"], 10_000_000)
        self.assertEqual(cfg["make_ngram_vocab_size_divisible_by"], 512)
        self.assertEqual(cfg["mtp_num_hidden_layers"], 1)
        self.assertEqual(cfg["layer_types"].count("linear_attention"), 30)
        self.assertEqual(cfg["layer_types"].count("indexed_attention"), 10)
        self.assertTrue(
            all(
                (cfg["layer_types"][i] == "indexed_attention") == (ref["layer_types"][i] == "full_attention")
                for i in range(40)
            )
        )
        for k in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "linear_conv_kernel_dim",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "num_experts",
            "num_experts_per_tok",
            "hc_count",
            "hc_lowrank",
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
            "ngram_size",
            "heads_per_ngram",
            "ple_conv_kernel_size",
            "partial_rotary_factor",
            "rope_parameters",
            "tie_word_embeddings",
            "vocab_size",
        ):
            self.assertEqual(cfg[k], ref[k], f"Mismatch for {k}")
        self.assertAlmostEqual(cfg["rms_norm_eps"], ref["rms_norm_eps"], places=12)

        tok, tok_cfg = qwen4_tokenizer_dicts(md)
        self.assertEqual(len(tok["model"]["vocab"]), 248320)
        self.assertEqual(len(tok["model"]["merges"]), 247587)
        self.assertEqual(len(tok["added_tokens"]), 33)
        self.assertEqual(tok_cfg["eos_token"], "<|im_end|>")
        self.assertEqual(tok_cfg["pad_token"], "<|endoftext|>")
        self.assertIn("<think>", tok_cfg["chat_template"])
        self.assertEqual(qwen4_eog_ids(md), [248044, 248046, 248063, 248064, 248065])

    @unittest.skipUnless(
        HAS_REAL_HEADERS,
        "Real Qwen4 GGUF headers not present (set KAILLM_QWEN4_FIXTURE_DIR)",
    )
    def test_real_912_tensors_100pct_mapped(self):
        _install_vllm_stubs_if_missing()
        from vllm_gguf_plugin.weights_adapter.qwen4 import (
            QWEN4_GEMMA_NORM_SUFFIXES,
            qwen4_fused_row_splits,
            qwen4_indexer_row_concats,
            qwen4_mtp_col_splits,
            qwen4_mtp_name_map,
            qwen4_name_map,
        )

        md, t1, _ = read_gguf_header_full(REAL_HDR1)
        _, t2, _ = read_gguf_header_full(REAL_HDR2)
        all_entries = t1 + t2
        raw_names = {t["name"] for t in all_entries}
        raw_shapes = {t["name"]: t["shape"] for t in all_entries}
        cfg_dict = qwen4_config_dict(md, raw_names, raw_shapes)
        cfg = SimpleNamespace(**cfg_dict)

        # Main model (blk.0..39 + globals, excluding host-mmap Engram table)
        eff = raw_names - {"per_layer_token_embd.weight"}
        row_splits = qwen4_fused_row_splits(cfg, raw_shapes, eff, is_mtp=False)
        row_concats = qwen4_indexer_row_concats(cfg, raw_shapes, eff, is_mtp=False)
        virt = set(eff)
        for src, parts in row_splits.items():
            virt.remove(src)
            virt.update(dst for dst, _ in parts)
        for dst, srcs in row_concats.items():
            for s in srcs:
                virt.remove(s)
            virt.add(dst)

        main_map = qwen4_name_map(cfg.num_hidden_layers, cfg.layer_types, cfg.ple_layer_ids)
        main_virt = {
            n for n in virt if not n.startswith("blk.") or int(n.split(".")[1]) < cfg.num_hidden_layers
        }
        self.assertEqual(set(main_map) - main_virt, set())
        self.assertEqual(main_virt - set(main_map), set())

        # MTP model (blk.40 + output.weight)
        mtp_splits = qwen4_fused_row_splits(cfg, raw_shapes, eff, is_mtp=True, num_mtp_layers=1)
        mtp_concats = qwen4_indexer_row_concats(cfg, raw_shapes, eff, is_mtp=True, num_mtp_layers=1)
        mtp_csplits = qwen4_mtp_col_splits(cfg, raw_shapes, eff)
        virt_mtp = set(eff)
        for src, parts in {**mtp_splits, **mtp_csplits}.items():
            virt_mtp.remove(src)
            virt_mtp.update(dst for dst, _ in parts)
        for dst, srcs in mtp_concats.items():
            for s in srcs:
                virt_mtp.remove(s)
            virt_mtp.add(dst)

        mtp_map = qwen4_mtp_name_map(cfg.num_hidden_layers, 1)
        blk40_virt = {n for n in virt_mtp if n.startswith("blk.40.")} | {"output.weight"}
        self.assertEqual(set(mtp_map) - blk40_virt, set())
        self.assertEqual(blk40_virt - set(mtp_map), set())

        # All 13 GemmaRMSNorm targets match QWEN4_GEMMA_NORM_SUFFIXES; ssm_norm does NOT.
        all_targets = set(main_map.values()) | set(mtp_map.values())
        gemma_targets = {n for n in all_targets if n.endswith(QWEN4_GEMMA_NORM_SUFFIXES)}
        self.assertEqual(len(gemma_targets), (40 * 2 + 1 + 10 * 2 + 10 * 2 + 3) + (2 + 1 + 2 + 2 + 2))
        self.assertFalse(any(n.endswith(".linear_attn.norm.weight") for n in gemma_targets))
        self.assertTrue(any(n.endswith(".linear_attn.norm.weight") for n in all_targets))

    @unittest.skipUnless(
        HAS_REAL_HEADERS,
        "Real Qwen4 GGUF headers not present (set KAILLM_QWEN4_FIXTURE_DIR)",
    )
    def test_real_gemma_norm_offset_in_hdr1_bytes(self):
        _, t1, _ = read_gguf_header_full(REAL_HDR1)
        entry = next(t for t in t1 if t["name"] == "blk.0.hc_attn_norm.weight")
        raw = np.memmap(REAL_HDR1, dtype=np.float32, mode="r", offset=entry["data_offset"], shape=entry["shape"])
        mean_raw = float(np.mean(raw))
        self.assertGreater(mean_raw, 0.5)
        self.assertLess(mean_raw, 1.5)
        self.assertLess(abs(float(np.mean(raw - 1.0))), 0.5)

    def test_gguf_tensor_views_row_concat_and_q4k_col_split(self):
        # row_concats: indexer.q_proj [2048, 512] + indexer.k_proj [2048, 128] -> [2048, 640]
        q_arr = np.arange(512 * 2048 * 2, dtype=np.uint8).reshape(512, 2048 * 2)
        k_arr = (np.arange(128 * 2048 * 2, dtype=np.uint8) + 7).reshape(128, 2048 * 2)
        tq = _FakeReaderTensor("blk.3.indexer.q_proj.weight", (2048, 512), QT.BF16, q_arr)
        tk = _FakeReaderTensor("blk.3.indexer.k_proj.weight", (2048, 128), QT.BF16, k_arr)
        out = list(
            gguf_tensor_views(
                [tq, tk],
                row_concats={
                    "blk.3.indexer.index_qk_proj.weight": (
                        "blk.3.indexer.q_proj.weight",
                        "blk.3.indexer.k_proj.weight",
                    )
                },
            )
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].name, "blk.3.indexer.index_qk_proj.weight")
        self.assertEqual(tuple(out[0].shape), (2048, 640))
        np.testing.assert_array_equal(out[0].data[:512], q_arr)
        np.testing.assert_array_equal(out[0].data[512:], k_arr)

        # col_splits on Q4_K: [512 cols (2 blocks = 288B), 4 rows] -> two [256 cols (144B), 4 rows]
        rng = np.random.default_rng(42)
        eh_q4k = rng.integers(0, 256, size=(4, 2, 144), dtype=np.uint8)
        # Ensure finite FP16 super-block scales (d, dmin at bytes 0..4 of each 144-byte Q4_K block).
        eh_q4k[:, :, :4] = rng.uniform(-1.0, 1.0, size=(4, 2, 2)).astype(np.float16).view(np.uint8)
        eh_q4k = np.ascontiguousarray(eh_q4k.reshape(4, 288))
        teh = _FakeReaderTensor("blk.40.nextn.eh_proj.weight", (512, 4), QT.Q4_K, eh_q4k)
        parts = list(
            gguf_tensor_views(
                [teh],
                col_splits={
                    "blk.40.nextn.eh_proj.weight": (
                        ("blk.40.nextn.fc_embedding.weight", 256),
                        ("blk.40.nextn.fc_hidden.weight", 256),
                    )
                },
            )
        )
        self.assertEqual([p.name for p in parts], [
            "blk.40.nextn.fc_embedding.weight",
            "blk.40.nextn.fc_hidden.weight",
        ])
        self.assertEqual([tuple(p.shape) for p in parts], [(256, 4), (256, 4)])
        full_deq = _gguf_dequant_compat(eh_q4k, QT.Q4_K)
        np.testing.assert_allclose(_gguf_dequant_compat(parts[0].data, QT.Q4_K), full_deq[:, :256], rtol=0, atol=0)
        np.testing.assert_allclose(_gguf_dequant_compat(parts[1].data, QT.Q4_K), full_deq[:, 256:], rtol=0, atol=0)

    def test_weight_utils_preserves_inner_weight_substring(self):
        rng = np.random.default_rng(7)
        w_q8 = np.ascontiguousarray(gguf.quants.quantize(rng.standard_normal((4, 32)).astype(np.float32), QT.Q8_0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hc.gguf"
            _write_minimal_gguf(path, {}, [("output_hc_down.weight", (32, 4), QT.Q8_0, w_q8.tobytes())])
            items = list(
                gguf_quant_weights_iterator(
                    path,
                    {"output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight"},
                )
            )
            self.assertEqual(
                [n for n, _ in items],
                [
                    "model.hyper_connection_mixer.input_mix_weight_down.qweight_type",
                    "model.hyper_connection_mixer.input_mix_weight_down.qweight",
                ],
            )

    def test_host_engram_table_lookup_exact_equivalence(self):
        rng = np.random.default_rng(123)
        rows, dim = 64, 128
        src_f32 = rng.standard_normal((rows, dim)).astype(np.float32) * 0.5
        ids = torch.tensor([[0, 5, 63, 17], [12, 12, 31, 1]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            for qtype in (QT.IQ4_NL, QT.Q8_0, QT.Q5_1, QT.BF16, QT.F16):
                if qtype == QT.BF16:
                    t_bf16 = torch.from_numpy(src_f32).to(torch.bfloat16)
                    raw_bytes = t_bf16.view(torch.uint16).numpy().tobytes()
                    expected_f32 = t_bf16.float()
                elif qtype == QT.F16:
                    t_f16 = torch.from_numpy(src_f32).to(torch.float16)
                    raw_bytes = t_f16.numpy().tobytes()
                    expected_f32 = t_f16.float()
                elif qtype == QT.Q8_0:
                    packed_np = np.ascontiguousarray(gguf.quants.quantize(src_f32, qtype))
                    raw_bytes = packed_np.tobytes()
                    expected_f32 = torch.from_numpy(_gguf_dequant_compat(packed_np, qtype))
                else:
                    # Construct valid random GGML blocks with finite FP16 scales for IQ4_NL / Q5_1.
                    blk_elems, blk_bytes = gguf.GGML_QUANT_SIZES[qtype]
                    n_blks = dim // blk_elems
                    packed_np = rng.integers(0, 256, size=(rows, n_blks, blk_bytes), dtype=np.uint8)
                    n_scales = 2 if qtype == QT.Q5_1 else 1
                    packed_np[:, :, : 2 * n_scales] = (
                        rng.uniform(-1.5, 1.5, size=(rows, n_blks, n_scales)).astype(np.float16).view(np.uint8)
                    )
                    packed_np = np.ascontiguousarray(packed_np.reshape(rows, n_blks * blk_bytes))
                    raw_bytes = packed_np.tobytes()
                    expected_f32 = torch.from_numpy(_gguf_dequant_compat(packed_np, qtype))

                offset = 192
                fpath = Path(tmp) / f"engram_{qtype.name}.bin"
                fpath.write_bytes(b"\xab" * offset + raw_bytes)

                table = Qwen4HostEngramTable(
                    path=str(fpath),
                    offset=offset,
                    nbytes=len(raw_bytes),
                    ggml_type=qtype.name,
                    rows=rows,
                    dim=dim,
                )
                got = table.gather(ids, device="cpu", dtype=torch.float32)
                ref = expected_f32[ids]
                torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)

                empty = table.gather(torch.empty((0, 16), dtype=torch.long), device="cpu", dtype=torch.bfloat16)
                self.assertEqual(tuple(empty.shape), (0, 16, dim))
                self.assertEqual(empty.dtype, torch.bfloat16)

                emb = Qwen4GGUFHostNGramEmbedding(
                    table,
                    num_ngram_heads=4,
                    max_total_tokens=8,
                    params_dtype=torch.float32,
                    device=torch.device("cpu"),
                )
                self.assertEqual(emb.weight.numel(), 0)
                self.assertEqual(emb.org_vocab_size, rows)
                out_emb = emb(ids)
                torch.testing.assert_close(out_emb, ref, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(emb.sync_lookup(ids), ref, rtol=1e-6, atol=1e-6)
                self.assertEqual(emb.dequantize(out_emb, torch.bfloat16).dtype, torch.bfloat16)
                self.assertIs(emb.dequantize(out_emb, torch.float32), out_emb)

    @unittest.skipUnless(
        HAS_REAL_HEADERS,
        "Real Qwen4 GGUF headers not present (set KAILLM_QWEN4_FIXTURE_DIR)",
    )
    def test_real_hdr2_iq4_nl_engram_rows_exact_vs_gguf_dequant(self):
        """Verify Qwen4HostEngramTable matches gguf.quants.dequantize on REAL qwen4_hdr2.bin IQ4_NL rows."""
        _, t2, data_offset = read_gguf_header_full(REAL_HDR2)
        entry = t2[0]
        dim = int(entry["shape"][0])
        self.assertEqual(dim, 128)
        row_bytes = (dim // 32) * 18  # 72 bytes per IQ4_NL row
        avail_rows = (REAL_HDR2.stat().st_size - data_offset) // row_bytes
        self.assertGreater(avail_rows, 10000)
        n_rows = 2048
        table = Qwen4HostEngramTable(
            path=str(REAL_HDR2),
            offset=data_offset,
            nbytes=n_rows * row_bytes,
            ggml_type="IQ4_NL",
            rows=n_rows,
            dim=dim,
        )
        ids = torch.tensor([[0, 1, 7, 42, 511, 1024, 2047]], dtype=torch.long)
        got = table.gather(ids, device="cpu", dtype=torch.float32)
        # Reference via gguf.quants.dequantize directly on raw file bytes.
        raw_file = np.memmap(REAL_HDR2, dtype=np.uint8, mode="r", offset=data_offset, shape=(n_rows, row_bytes))
        sel_raw = np.ascontiguousarray(raw_file[ids.numpy().reshape(-1)])
        ref = torch.from_numpy(_gguf_dequant_compat(sel_raw, QT.IQ4_NL)).reshape(1, -1, dim)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        self.assertTrue(torch.all(torch.isfinite(got)))
        self.assertGreater(float(got.abs().max()), 0.0)

    def test_mixed_dtype_linear_and_moe_dispatch(self):
        _install_vllm_stubs_if_missing()
        from vllm_gguf_plugin.inkling.iq_cuda import can_run_gguf_moe_cuda
        from vllm_gguf_plugin.quantization.utils import is_layer_skipped_gguf

        packed = {"qkv_proj": ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]}
        self.assertFalse(
            is_layer_skipped_gguf(
                "model.layers.3.self_attn.qkv_proj",
                ["model.layers.3.self_attn.indexer.index_qk_proj"],
                packed,
            )
        )
        self.assertTrue(
            is_layer_skipped_gguf(
                "model.layers.3.self_attn.qkv_proj",
                [
                    "model.layers.3.self_attn.q_proj",
                    "model.layers.3.self_attn.k_proj",
                    "model.layers.3.self_attn.v_proj",
                    "model.layers.3.self_attn.indexer.index_qk_proj",
                ],
                packed,
            )
        )

        # Qwen4 shapes (k1=H=2048, k2=I=512) pass 21-format CUDA MoE dispatch for GGUF & ITQ types.
        for qtype_id in (
            int(QT.IQ2_XXS),
            int(QT.IQ2_XS),
            int(QT.IQ2_S),
            int(QT.IQ3_XXS),
            int(QT.IQ4_NL),
            int(QT.Q4_K),
            int(QT.Q6_K),
            int(QT.Q8_0),
            39,  # MXFP4
            40,  # NVFP4
            41,  # Q1_0
            42,  # Q2_0
        ):
            self.assertTrue(can_run_gguf_moe_cuda(qtype_id, 2048), f"Failed k1=2048 qtype={qtype_id}")
            self.assertTrue(can_run_gguf_moe_cuda(qtype_id, 512), f"Failed k2=512 qtype={qtype_id}")

    def test_cpu_offloaded_moe_chunked_exact_equivalence(self):
        """Test chunked CPU-offloaded MoE accumulation math matches full unchunked execution."""
        # Exercise the chunked algorithm directly without importing vllm custom_op decorators.
        import ast

        src = (RUNTIME / "vllm_gguf_plugin/quantization/fused_moe.py").read_text()
        tree = ast.parse(src)
        fn_nodes = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("_stage_and_copy_experts", "_apply_cpu_offloaded_gguf_moe")
        ]
        ns = {
            "torch": torch,
            "RoutedExperts": object,
            "_moe_eager_break": lambda fn: fn,
            "_OFFLOAD_STAGE": {},
        }
        exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "fused_moe.py", "exec"), ns)
        apply_offload = ns["_apply_cpu_offloaded_gguf_moe"]

        torch.manual_seed(0)
        E, H, I, T, K = 32, 16, 8, 12, 4
        w13 = torch.randn(E, 2 * I, H)
        w2 = torch.randn(E, H, I)
        x = torch.randn(T, H)
        topk_ids = torch.stack([torch.randperm(E)[:K] for _ in range(T)])
        topk_weights = torch.softmax(torch.randn(T, K), dim=-1)

        def mock_moe_op(xin, w1_sub, w2_sub, tw, tid, t13, t2, act):
            del t13, t2, act
            out = torch.zeros_like(xin)
            for ti in range(xin.shape[0]):
                for si in range(tid.shape[1]):
                    e = int(tid[ti, si])
                    h = xin[ti] @ w1_sub[e].t()
                    g, u = h[:I], h[I:]
                    y = (torch.nn.functional.silu(g) * u) @ w2_sub[e].t()
                    out[ti] += tw[ti, si] * y
            return out

        layer = SimpleNamespace(
            w13_qweight=w13,
            w2_qweight=w2,
            w13_qweight_type=SimpleNamespace(weight_type=int(QT.F32)),
            w2_qweight_type=SimpleNamespace(weight_type=int(QT.F32)),
            activation=SimpleNamespace(value="silu"),
        )
        ref = mock_moe_op(x, w13, w2, topk_weights, topk_ids, 0, 0, "silu")

        prev = os.environ.get("KAILLM_GGUF_OFFLOAD_EXPERT_CHUNK")
        try:
            os.environ["KAILLM_GGUF_OFFLOAD_EXPERT_CHUNK"] = "64"
            got_single = apply_offload(layer, x, topk_weights, topk_ids, mock_moe_op)
            torch.testing.assert_close(got_single, ref, rtol=1e-5, atol=1e-5)

            os.environ["KAILLM_GGUF_OFFLOAD_EXPERT_CHUNK"] = "5"
            got_chunked = apply_offload(layer, x, topk_weights, topk_ids, mock_moe_op)
            torch.testing.assert_close(got_chunked, ref, rtol=1e-5, atol=1e-5)
        finally:
            if prev is None:
                os.environ.pop("KAILLM_GGUF_OFFLOAD_EXPERT_CHUNK", None)
            else:
                os.environ["KAILLM_GGUF_OFFLOAD_EXPERT_CHUNK"] = prev

    @unittest.skipUnless(
        HAS_REAL_HEADERS,
        "Real Qwen4 GGUF headers not present (set KAILLM_QWEN4_FIXTURE_DIR)",
    )
    def test_cli_auto_kv_and_serving_defaults(self):
        self.assertFalse(kaillm_cli._is_host_engram_only_shard(REAL_HDR1))
        self.assertTrue(kaillm_cli._is_host_engram_only_shard(REAL_HDR2))

        min_32k, _ = kaillm_cli._estimate_kv_bytes(REAL_HDR1, 32768)
        min_64k, target_64k = kaillm_cli._estimate_kv_bytes(REAL_HDR1, 65536)
        min_128k, target_128k = kaillm_cli._estimate_kv_bytes(REAL_HDR1, 131072)
        self.assertGreater(min_32k, 1.0 * (2**30))
        self.assertLess(min_32k, 2.2 * (2**30))
        self.assertGreater(min_64k, 2.0 * (2**30))
        self.assertLess(target_64k, 4.0 * (2**30))
        self.assertGreater(min_128k, 4.0 * (2**30))
        self.assertLess(target_128k, 7.0 * (2**30))

        with tempfile.TemporaryDirectory() as tmp:
            s1 = Path(tmp) / "Qwen4-UD-IQ2_XXS-00001-of-00002.gguf"
            s2 = Path(tmp) / "Qwen4-UD-IQ2_XXS-00002-of-00002.gguf"
            s1.write_bytes(REAL_HDR1.read_bytes())
            os.truncate(s1, int(11.88 * (2**30)))
            s2.write_bytes(REAL_HDR2.read_bytes())
            os.truncate(s2, int(11.52 * (2**30)))

            # On a 24 GiB RTX 3090, excluding host-mmap shard-2 lets 64k context auto-scale cleanly!
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            kv, scaled = kaillm_cli._auto_kv_cache_bytes(
                str(s1), 65536, gpu_3090, 1, [], 2 * (2**30)
            )
            self.assertTrue(scaled)
            self.assertGreaterEqual(kv, min_64k)

            family = serving_defaults.inspect(s1)
            self.assertEqual(family["architecture"], "qwen4exp")
            self.assertEqual(family["mtp_layers"], 1)
            self.assertEqual(family["speculation"], "mtp")
            self.assertIsNone(family["tokenizer"])
            self.assertEqual(family["cudagraph_mode"], "FULL_DECODE_ONLY")

            args = gguf_serve.parser().parse_args([
                str(s1),
                "--kv-cache-memory-bytes", str(kv),
                "--max-model-len", "65536",
            ])
            selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm86"}, "conditional_adapter": None}
            prepared = gguf_serve.prepare_command(args, selected, family=family)
            cmd = prepared["command"]
            self.assertNotIn("--attention-config", cmd)
            self.assertEqual(cmd[cmd.index("--dtype") + 1], "bfloat16")
            self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen3")
            self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "qwen3_xml")
            self.assertEqual(prepared["speculative_method"], "mtp")

            # Turing sm_75 selects exact float16 (never bfloat16)
            selected_75 = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm75"}, "conditional_adapter": None}
            prepared_75 = gguf_serve.prepare_command(args, selected_75, family=family)
            cmd_75 = prepared_75["command"]
            self.assertEqual(cmd_75[cmd_75.index("--dtype") + 1], "float16")

    def test_qsa_select_wrapper_signatures_and_mtp_offset(self):
        """Verify QSA decode/prefill wrapper exact 8-arg & 10-arg bindings and MTP prefix rewrite."""
        from vllm_gguf_plugin.qwen4.runtime_patches import (
            _bind_qsa_decode_args,
            _bind_qsa_prefill_args,
        )

        # Exact 8 positional args from compatible-vllm indexer_qsa.py:440
        dec = _bind_qsa_decode_args("q", "k_cache", "page_table", "vis", 256, 4, 1, "block_idx")
        self.assertEqual(dec, ("q", "k_cache", "page_table", "vis", 256, 4, 1, "block_idx"))

        # Exact 10 positional args from compatible-vllm indexer_qsa.py:455
        pre = _bind_qsa_prefill_args("q", "k_cache", "page_table", "qsl", "vis", 256, 4, 32, "block_idx", 128)
        self.assertEqual(pre, ("q", "k_cache", "page_table", "qsl", "vis", 256, 4, 32, "block_idx", 128))

        # Test get_yaqa_parts MTP layer-offset rewrite (mtp.layers.40.* -> mtp.layers.0.*)
        import ast

        src = (RUNTIME / "vllm_gguf_plugin/quantization/yaqa_linear.py").read_text()
        tree = ast.parse(src)
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_yaqa_parts"
        )
        ns = {}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "yaqa_linear.py", "exec"), ns)
        get_yaqa_parts = ns["get_yaqa_parts"]

        qc = SimpleNamespace(
            compact_gguf=True,
            _qwen4_mtp_layer_offset=40,
            packed_modules_mapping={"qkv_proj": ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]},
            yaqa_sources={
                "mtp.layers.0.self_attn.q_proj.weight": ("s.gguf", "blk.40.attn_q.weight", None),
                "mtp.layers.0.self_attn.k_proj.weight": ("s.gguf", "blk.40.attn_k.weight", None),
                "mtp.layers.0.self_attn.v_proj.weight": ("s.gguf", "blk.40.attn_v.weight", None),
                "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": (
                    "s.gguf",
                    "blk.40.indexer.index_qk_proj.weight",
                    None,
                ),
                "mtp.fc_embedding.weight": ("s.gguf", "blk.40.nextn.fc_embedding.weight", None),
            },
        )
        qkv_parts = get_yaqa_parts(qc, "mtp.layers.40.self_attn.qkv_proj")
        self.assertIsNotNone(qkv_parts)
        self.assertEqual(len(qkv_parts), 4)
        self.assertEqual(qkv_parts[3][0], "mtp.layers.0.self_attn.indexer.index_qk_proj.weight")

        fc_parts = get_yaqa_parts(qc, "mtp.fc_embedding")
        self.assertEqual(len(fc_parts), 1)
        self.assertEqual(fc_parts[0][0], "mtp.fc_embedding.weight")

    def test_sm75_gdn_chunk_prefill_matches_recurrent_vk_layout(self):
        """Verify chunk_gated_delta_rule_sm75 matches exact token-by-token GDN recurrence with [N,HV,V,K] state."""
        import ast

        # Extract pure-PyTorch _gdn_chunk_single_seq & chunk_gated_delta_rule_sm75 without importing triton
        src = (RUNTIME / "vllm_gguf_plugin/qwen4/qsa_sm75.py").read_text()
        tree = ast.parse(src)
        fns = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("_gdn_chunk_single_seq", "chunk_gated_delta_rule_sm75")
        ]
        ns = {"torch": torch}
        exec(compile(ast.Module(body=fns, type_ignores=[]), "qsa_sm75.py", "exec"), ns)
        chunk_sm75 = ns["chunk_gated_delta_rule_sm75"]

        def ref_recurrent_vk(q, k, v, g, beta, init_vk, scale, l2norm):
            """Exact token-by-token GDN reference matching vLLM/native_order_gdn [HV, V, K] state."""
            T, HK, K = k.shape
            HV, V = v.shape[1], v.shape[2]
            rep = HV // HK
            qf = q.float().repeat_interleave(rep, dim=1)
            kf = k.float().repeat_interleave(rep, dim=1)
            vf = v.float()
            gf = g.float()
            bf = beta.float()
            if l2norm:
                qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
                kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
            state = init_vk.float().clone() if init_vk is not None else torch.zeros(HV, V, K)
            outs = []
            for t in range(T):
                dec = torch.exp(gf[t])[:, None, None]
                state = state * dec
                kv = torch.einsum("hvk,hk->hv", state, kf[t])
                delta = (vf[t] - kv) * bf[t][:, None]
                state = state + torch.einsum("hv,hk->hvk", delta, kf[t])
                y = torch.einsum("hvk,hk->hv", state, qf[t]) * scale
                outs.append(y)
            return torch.stack(outs, dim=0).to(q.dtype), state

        torch.manual_seed(7)
        HK, HV, K, V = 4, 8, 16, 16
        scale = K**-0.5

        # Multi-request varlen packed test (len1=70 > chunk_size=64, len2=19 < 64) with FP16 & non-zero init state
        lens = [70, 19]
        total_t = sum(lens)
        q = torch.randn(1, total_t, HK, K, dtype=torch.float16) * 0.5
        k = torch.randn(1, total_t, HK, K, dtype=torch.float16) * 0.5
        v = torch.randn(1, total_t, HV, V, dtype=torch.float16) * 0.5
        g = -torch.rand(1, total_t, HV, dtype=torch.float32) * 0.25
        beta = torch.sigmoid(torch.randn(1, total_t, HV, dtype=torch.float32))
        init_state = torch.randn(2, HV, V, K, dtype=torch.float32) * 0.1
        cu_seqlens = torch.tensor([0, lens[0], total_t], dtype=torch.int32)

        out, final_state = chunk_sm75(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=init_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
        )
        self.assertEqual(out.shape, v.shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(final_state.shape, init_state.shape)

        pos = 0
        for r, L in enumerate(lens):
            ref_y, ref_st = ref_recurrent_vk(
                q[0, pos : pos + L],
                k[0, pos : pos + L],
                v[0, pos : pos + L],
                g[0, pos : pos + L],
                beta[0, pos : pos + L],
                init_state[r],
                scale=scale,
                l2norm=True,
            )
            torch.testing.assert_close(out[0, pos : pos + L], ref_y, rtol=1e-2, atol=2e-3)
            torch.testing.assert_close(final_state[r], ref_st, rtol=1e-4, atol=1e-4)
            pos += L

    @unittest.skipUnless(
        HAS_REAL_HEADERS,
        "Real Qwen4 GGUF headers not present (set KAILLM_QWEN4_FIXTURE_DIR)",
    )
    def test_cli_auto_kv_turing_6gb_with_cpu_expert_offload(self):
        """Verify 6 GB Turing GPU auto-scales exact FP16 KV cleanly using Qwen4 CPU expert offload footprint."""
        with tempfile.TemporaryDirectory() as tmp:
            s1 = Path(tmp) / "Qwen4-UD-IQ2_XXS-00001-of-00002.gguf"
            s2 = Path(tmp) / "Qwen4-UD-IQ2_XXS-00002-of-00002.gguf"
            s1.write_bytes(REAL_HDR1.read_bytes())
            os.truncate(s1, int(11.88 * (2**30)))
            s2.write_bytes(REAL_HDR2.read_bytes())
            os.truncate(s2, int(11.52 * (2**30)))

            gpu_2060 = {"compute_capability": "7.5", "total_memory_MiB": 6144, "name": "RTX 2060"}
            kv, scaled = kaillm_cli._auto_kv_cache_bytes(
                str(s1), 20480, gpu_2060, 1, [], 768 * (2**20)
            )
            self.assertTrue(scaled)
            self.assertGreaterEqual(kv, int(0.95 * (2**30)))
            self.assertLessEqual(kv, int(1.25 * (2**30)))

    def test_cpu_expert_offload_finds_nested_routed_experts_on_6gb_gpu(self):
        """Verify _maybe_plan_cpu_expert_offload tags mlp.experts.routed_experts on 5.62 GiB Turing GPUs."""
        from unittest.mock import patch
        _install_vllm_stubs_if_missing()
        from vllm_gguf_plugin.weights_adapter.qwen4 import Qwen4GGUFAdapter

        class FakeRoutedExperts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w13_qweight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
                self.w2_qweight = torch.nn.Parameter(torch.empty(0), requires_grad=False)

        class FakeFusedMoE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.routed_experts = FakeRoutedExperts()

        class FakeMLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = FakeFusedMoE()

        class FakeLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = FakeMLP()

        class FakeModel(torch.nn.Module):
            def __init__(self, n_layers):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([FakeLayer() for _ in range(n_layers)])

        adapter = Qwen4GGUFAdapter.__new__(Qwen4GGUFAdapter)
        adapter._layer_expert_bytes = {i: 222 * (1 << 20) for i in range(40)}
        fake_model = FakeModel(40)

        # 1. Default auto policy keeps CPU experts pageable (avoids PyTorch's ~15 GiB power-of-2 pinned waste!)
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(int(4.6 * (1 << 30)), int(5.62 * (1 << 30)))),
            patch("vllm_gguf_plugin.weights_adapter.qwen4.effective_host_mem_bytes", return_value=(48 * (1 << 30), 36 * (1 << 30))),
        ):
            adapter._maybe_plan_cpu_expert_offload(fake_model)

        pageable_default = sum(
            1
            for layer in fake_model.model.layers
            if getattr(layer.mlp.experts.routed_experts.w13_qweight, "_kaillm_cpu_offload", False)
            and not getattr(layer.mlp.experts.routed_experts.w13_qweight, "_kaillm_cpu_pin", False)
            and getattr(layer.mlp.experts.routed_experts.w2_qweight, "_kaillm_cpu_offload", False)
            and not getattr(layer.mlp.experts.routed_experts.w2_qweight, "_kaillm_cpu_pin", False)
        )
        self.assertEqual(pageable_default, 40)

        # 2. Explicit KAILLM_QWEN4_EXPERT_PIN=1 opts into pinned CPU experts
        fake_model_pinned = FakeModel(40)
        with (
            patch.dict(os.environ, {"KAILLM_QWEN4_EXPERT_PIN": "1"}),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(int(4.6 * (1 << 30)), int(5.62 * (1 << 30)))),
            patch("vllm_gguf_plugin.weights_adapter.qwen4.effective_host_mem_bytes", return_value=(48 * (1 << 30), 36 * (1 << 30))),
        ):
            adapter._maybe_plan_cpu_expert_offload(fake_model_pinned)

        pinned = sum(
            1
            for layer in fake_model_pinned.model.layers
            if getattr(layer.mlp.experts.routed_experts.w13_qweight, "_kaillm_cpu_pin", False)
            and getattr(layer.mlp.experts.routed_experts.w2_qweight, "_kaillm_cpu_pin", False)
        )
        self.assertEqual(pinned, 40)

        # 3. Verify effective_host_mem_bytes clamps to cgroup v2 memory.max
        from vllm_gguf_plugin.qwen4 import engram as q4_engram

        with (
            patch.object(q4_engram, "_host_mem_total_bytes", return_value=31 * (1 << 30)),
            patch.object(q4_engram, "_host_mem_available_bytes", return_value=28 * (1 << 30)),
            patch.object(
                q4_engram,
                "_read_cgroup_int",
                side_effect=lambda p: 22750953472 if p.endswith("memory.max") else (2 * (1 << 30) if p.endswith("memory.current") else None),
            ),
        ):
            tot, av = q4_engram.effective_host_mem_bytes()
            self.assertEqual(tot, 22750953472)
            self.assertEqual(av, 22750953472 - 2 * (1 << 30))

    def test_evict_gguf_reader_pages_madvise_reclaims_rss(self):
        """Verify _evict_gguf_reader_pages calls madvise(MADV_DONTNEED) on a real np.memmap and drops RssFile."""
        from vllm_gguf_plugin.weight_utils import _evict_gguf_reader_pages

        def rss_file_mib():
            try:
                for line in Path("/proc/self/status").read_text().splitlines():
                    if line.startswith("RssFile:"):
                        return int(line.split()[1]) / 1024.0
            except OSError:
                return None
            return None

        with tempfile.NamedTemporaryFile(delete=True) as f:
            chunk = b"\x5a" * (1 << 20)
            for _ in range(96):
                f.write(chunk)
            f.flush()
            mm_arr = np.memmap(f.name, dtype=np.uint8, mode="r")
            reader = SimpleNamespace(data=mm_arr)
            # Touch every page so Linux faults all 96 MiB into PTEs + RssFile.
            _ = int(mm_arr[::4096].sum())
            before_evict = rss_file_mib()
            ok = _evict_gguf_reader_pages(reader, f.name)
            self.assertTrue(ok)
            after_evict = rss_file_mib()
            if before_evict is not None and after_evict is not None:
                self.assertGreater(before_evict - after_evict, 60.0)
            del reader, mm_arr

    def test_resolve_qwen4_shards_with_ple_single_and_split(self):
        """Verify resolve_qwen4_shards handles KAILLM_QWEN4_PLE on single-file and 2-shard layouts."""
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kv_main = {"general.architecture": (8, "qwen4exp")}
            f32_4 = np.zeros(4, dtype=np.float32).tobytes()
            bf16_engram = np.zeros((4, 32), dtype=np.uint16).tobytes()

            single = root / "Qwen4-chimachima.gguf"
            _write_minimal_gguf(single, kv_main, [("token_embd.weight", (4,), QT.F32, f32_4)])

            s1 = root / "Qwen4-UD-00001-of-00002.gguf"
            s2 = root / "Qwen4-UD-00002-of-00002.gguf"
            _write_minimal_gguf(s1, kv_main, [("token_embd.weight", (4,), QT.F32, f32_4)])
            _write_minimal_gguf(s2, {}, [("per_layer_token_embd.weight", (32, 4), QT.BF16, bf16_engram)])

            ext_ple = root / "Qwen4-engram-BF16.gguf_file"
            _write_minimal_gguf(ext_ple, {}, [("per_layer_token_embd.weight", (32, 4), QT.BF16, bf16_engram)])

            # 1. Without KAILLM_QWEN4_PLE: single returns [single], split returns [s1, s2].
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KAILLM_QWEN4_PLE", None)
                self.assertEqual(resolve_qwen4_shards(single), [single])
                self.assertEqual(resolve_qwen4_shards(s1), [s1, s2])

            # 2. With KAILLM_QWEN4_PLE: appended to single-file; replaces Engram-only shard 2 on split.
            with patch.dict(os.environ, {"KAILLM_QWEN4_PLE": str(ext_ple)}):
                self.assertEqual(resolve_qwen4_shards(single), [single, ext_ple])
                self.assertEqual(resolve_qwen4_shards(s1), [s1, ext_ple])

                # Also works when shard 2 is absent on disk.
                s2.unlink()
                self.assertEqual(resolve_qwen4_shards(s1), [s1, ext_ple])

            # 3. Missing KAILLM_QWEN4_PLE target fails immediately.
            with patch.dict(os.environ, {"KAILLM_QWEN4_PLE": str(root / "missing.gguf_file")}):
                with self.assertRaises(FileNotFoundError):
                    resolve_qwen4_shards(single)

    def test_ple_resolution_cli_env_and_single_file_auto_kv(self):
        """Verify resolve_ple, kaillm CLI --ple -> KAILLM_QWEN4_PLE, serve.py, and single-file auto-KV."""
        from unittest.mock import Mock, patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_ple = root / "Qwen4-35B-A3B-engram-BF16.gguf_file"
            _write_minimal_gguf(
                ext_ple,
                {},
                [("per_layer_token_embd.weight", (128, 4), QT.BF16, np.zeros((4, 128), dtype=np.uint16).tobytes())],
            )
            os.truncate(ext_ple, int(40.96 * (2**30)))

            # Synthetic single-file Qwen4-35B-A3B header (40 layers, 10 QSA, no MTP) ~11.98 GB.
            rec = [i % 4 != 3 for i in range(40)]
            q4_kv = {
                "general.architecture": (8, "qwen4exp"),
                "qwen4exp.block_count": (4, 40),
                "qwen4exp.attention.recurrent_layers": (9, (7, rec)),
                "qwen4exp.attention.head_count_kv": (4, 2),
                "qwen4exp.attention.key_length": (4, 256),
                "qwen4exp.attention.indexer.head_count_kv": (4, 1),
                "qwen4exp.attention.indexer.key_length": (4, 128),
                "qwen4exp.attention.compress_ratios": (9, (4, [0 if r else 4 for r in rec])),
            }
            model = root / "Qwen4-35B-A3B-chimachima-kaiPTQ-Q2_K_S.gguf"
            _write_minimal_gguf(model, q4_kv, [("token_embd.weight", (4,), QT.F32, b"\x00" * 16)])
            os.truncate(model, int(11.16 * (2**30)))

            # 1. resolve_ple: local file, HF repo:path, hf:// URI, dry-run, and traversal rejection.
            self.assertEqual(resolve_ple(str(ext_ple)), os.path.abspath(ext_ple))
            self.assertEqual(
                resolve_ple("unsloth/Qwen4-35B-A3B-GGUF:engram/engram-IQ4_NL.gguf_file", dry_run=True),
                "unsloth/Qwen4-35B-A3B-GGUF:engram/engram-IQ4_NL.gguf_file",
            )
            self.assertEqual(
                resolve_ple("hf://unsloth/Qwen4-35B-A3B-GGUF/engram/engram-BF16.gguf_file", dry_run=True),
                "unsloth/Qwen4-35B-A3B-GGUF:engram/engram-BF16.gguf_file",
            )
            hub_mod = types.ModuleType("huggingface_hub")
            hub_mod.hf_hub_download = Mock(return_value="/cache/engram.gguf_file")
            with patch.dict(sys.modules, {"huggingface_hub": hub_mod}):
                got = resolve_ple("unsloth/Qwen4-35B-A3B-GGUF:engram/engram.gguf_file", revision="rev1")
            self.assertEqual(got, "/cache/engram.gguf_file")
            hub_mod.hf_hub_download.assert_called_once_with(
                repo_id="unsloth/Qwen4-35B-A3B-GGUF",
                filename="engram/engram.gguf_file",
                revision="rev1",
            )
            for bad in (
                str(root / "nope.gguf_file"),
                "unsloth/Qwen4-35B-A3B-GGUF:../escape.gguf_file",
                "unsloth/Qwen4-35B-A3B-GGUF:engram.bin",
            ):
                with self.assertRaises(ValueError):
                    resolve_ple(bad, dry_run=True)

            # 2. kaillm/cli.py: --ple propagation + single-file VRAM sizing excludes 41 GB external Engram!
            self.assertEqual(kaillm_cli._gguf_vram_weight_bytes(model, "qwen4exp"), model.stat().st_size)
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            argv = ["serve", str(model), "--ple", str(ext_ple), "--max-model-len", "65536"]
            args, forwarded = kaillm_cli.parser().parse_known_args(argv)
            with (
                patch.object(kaillm_cli, "payload_root", return_value=RUNTIME),
                patch.object(kaillm_cli, "query_gpu", return_value=gpu_3090),
                patch.object(kaillm_cli, "check_host_compiler", return_value=None),
            ):
                cmd, env = kaillm_cli.prepare_serve(args, forwarded)
            self.assertIn("--ple", cmd)
            self.assertEqual(cmd[cmd.index("--ple") + 1], os.path.abspath(ext_ple))
            self.assertEqual(env["KAILLM_QWEN4_PLE"], os.path.abspath(ext_ple))
            kv = int(cmd[cmd.index("--kv-cache-memory-bytes") + 1])
            self.assertGreater(kv, 2 * (2**30))

            # 3. vllm_gguf_plugin/serve.py: --ple sets KAILLM_QWEN4_PLE; omitted preserves inherited env.
            selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}, "conditional_adapter": None}
            family = serving_defaults.inspect(model)
            self.assertEqual(family["architecture"], "qwen4exp")
            self.assertEqual(family["speculation"], "none")

            s_args = gguf_serve.parser().parse_args([
                str(model), "--kv-cache-memory-bytes", str(kv), "--ple", str(ext_ple),
            ])
            prepared = gguf_serve.prepare_command(s_args, selected, family=family)
            self.assertEqual(prepared["environment"]["KAILLM_QWEN4_PLE"], os.path.abspath(ext_ple))

            selected_inh = {
                "environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120", "KAILLM_QWEN4_PLE": "/env/engram.gguf_file"},
                "conditional_adapter": None,
            }
            s_args_env = gguf_serve.parser().parse_args([str(model), "--kv-cache-memory-bytes", str(kv)])
            prepared_env = gguf_serve.prepare_command(s_args_env, selected_inh, family=family)
            self.assertEqual(prepared_env["environment"]["KAILLM_QWEN4_PLE"], "/env/engram.gguf_file")

    def test_chimachima_itq_moe_adapter_cpu_forward_and_compensator(self):
        """Verify Chimachima itq-moe + ffn_comp_{a,b} adapter validation, Qwen4ITQExperts CPU forward & comp hook."""
        from unittest.mock import patch

        _install_vllm_stubs_if_missing()
        from vllm_gguf_plugin.inkling.comp import LayerCompensator
        from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage
        from vllm_gguf_plugin.qwen4.moe import (
            Qwen4ITQExperts,
            _attach_routed_compensator,
            load_qwen4_itq_and_comp,
        )
        from vllm_gguf_plugin.weights_adapter.qwen4 import Qwen4GGUFAdapter
        from vllm_gguf_plugin.yaqa_gguf import itq_moe_stream_bytes

        rng = np.random.default_rng(2026)
        D, I, E, K = 64, 32, 4, 2
        V_tok = 32
        HC_C, HC_LR = 4, 8
        COMP_R = 8
        H_Q, H_KV, HD = 2, 1, 32
        IDX_Q, IDX_KV, IDX_HD = 1, 1, 16

        def f32_bytes(shape):
            return rng.standard_normal(shape).astype(np.float32).tobytes()

        def bf16_bytes(arr_f32):
            return torch.from_numpy(arr_f32.astype(np.float32)).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()

        def make_itq_stage_tensors(prefix, m, n):
            sb = itq_moe_stream_bytes(m, n, 4, 4)
            stream = rng.integers(-128, 128, size=(E * sb,), dtype=np.int8)
            su = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n,))
            sv = rng.choice(np.array([-1, 1], dtype=np.int8), size=(m,))
            wscale = rng.uniform(0.05, 0.25, size=(E,)).astype(np.float32)
            pos = rng.uniform(0.8, 1.2, size=(E, m)).astype(np.float16)
            comps = {
                "stream": f"{prefix}.stream",
                "su": f"{prefix}.su",
                "sv": f"{prefix}.sv",
                "wscale": f"{prefix}.wscale",
                "table_v4": "itq.table.v4t12",
                "post_output_scale": f"{prefix}.post_output_scale",
            }
            desc = {
                "version": 1,
                "codec": "itq-moe",
                "shape": [E, m, n],
                "L": 16,
                "hash": "mul",
                "layout": "tile16-rowmajor-steps-lsb",
                "V": [4] * E,
                "bps": [4] * E,
                "rotation_in": "block32",
                "rotation_out": "block32",
                "components": comps,
            }
            tensors = [
                (comps["stream"], (E * sb,), QT.I8, stream.tobytes()),
                (comps["su"], (n,), QT.I8, su.tobytes()),
                (comps["sv"], (m,), QT.I8, sv.tobytes()),
                (comps["wscale"], (E,), QT.F32, wscale.tobytes()),
                (comps["post_output_scale"], (m, E), QT.F16, pos.tobytes()),
            ]
            return desc, tensors

        table_v4 = rng.integers(-64, 64, size=(4096, 4), dtype=np.int8)
        gu_desc, gu_tensors = make_itq_stage_tensors("blk.0.ffn_gate_up_exps.itq", 2 * I, D)
        dn_desc, dn_tensors = make_itq_stage_tensors("blk.0.ffn_down_exps.itq", D, I)
        manifest = {
            "version": 1,
            "tensors": {
                "blk.0.ffn_gate_up_exps.weight": gu_desc,
                "blk.0.ffn_down_exps.weight": dn_desc,
            },
        }
        comp_a_f32 = rng.standard_normal((COMP_R, D)).astype(np.float32) * 0.2
        comp_b_f32 = rng.standard_normal((D, COMP_R)).astype(np.float32) * 0.2

        kv = {
            "general.architecture": (8, "qwen4exp"),
            "qwen4exp.block_count": (4, 1),
            "qwen4exp.context_length": (4, 1024),
            "qwen4exp.embedding_length": (4, D),
            "qwen4exp.attention.head_count": (4, H_Q),
            "qwen4exp.attention.head_count_kv": (4, H_KV),
            "qwen4exp.attention.key_length": (4, HD),
            "qwen4exp.attention.layer_norm_rms_epsilon": (6, 1e-6),
            "qwen4exp.attention.recurrent_layers": (9, (7, [False])),
            "qwen4exp.attention.indexer.head_count": (4, IDX_Q),
            "qwen4exp.attention.indexer.head_count_kv": (4, IDX_KV),
            "qwen4exp.attention.indexer.key_length": (4, IDX_HD),
            "qwen4exp.attention.indexer.top_k": (4, 64),
            "qwen4exp.attention.compress_ratios": (9, (4, [4])),
            "qwen4exp.ssm.conv_kernel": (4, 4),
            "qwen4exp.ssm.state_size": (4, 16),
            "qwen4exp.ssm.group_count": (4, 2),
            "qwen4exp.ssm.time_step_rank": (4, 4),
            "qwen4exp.ssm.inner_size": (4, 64),
            "qwen4exp.expert_feed_forward_length": (4, I),
            "qwen4exp.expert_shared_feed_forward_length": (4, I),
            "qwen4exp.expert_count": (4, E),
            "qwen4exp.expert_used_count": (4, K),
            "qwen4exp.hyper_connection.count": (4, HC_C),
            "qwen4exp.hyper_connection.low_rank": (4, HC_LR),
            "qwen4exp.rope.dimension_count": (4, 16),
            "qwen4exp.rope.dimension_sections": (9, (4, [4, 2, 2])),
            "qwen4exp.rope.freq_base": (6, 1000000.0),
            "qwen4exp.ple.layers": (9, (4, [0])),
            "qwen4exp.ple.ngram_size": (4, 3),
            "qwen4exp.ple.heads_per_ngram": (4, 2),
            "qwen4exp.ple.conv_kernel": (4, 4),
            "qwen4exp.embedding_length_per_layer_input": (4, 16),
            "tokenizer.ggml.tokens": (9, (8, [f"t{i}" for i in range(V_tok)])),
            "yaqa.manifest": (8, json.dumps(manifest)),
            "kaillm.inkling.comp.version": (4, 1),
            "kaillm.inkling.comp.rank": (4, COMP_R),
            "kaillm.inkling.comp.pass_rank": (4, 0),
        }

        base_tensors = [
            ("token_embd.weight", (D, V_tok), QT.BF16, bf16_bytes(rng.standard_normal((V_tok, D)))),
            ("output.weight", (D, V_tok), QT.BF16, bf16_bytes(rng.standard_normal((V_tok, D)))),
            ("output_hc_norm.weight", (D,), QT.F32, f32_bytes((D,))),
            ("output_hc_down.weight", (HC_C * D, HC_LR), QT.BF16, bf16_bytes(rng.standard_normal((HC_LR, HC_C * D)))),
            ("output_hc_up.weight", (HC_LR, HC_C * D), QT.BF16, bf16_bytes(rng.standard_normal((HC_C * D, HC_LR)))),
            ("blk.0.hc_attn_norm.weight", (D,), QT.F32, f32_bytes((D,))),
            ("blk.0.hc_attn_down_inject.weight", (HC_C * D, HC_LR + HC_C), QT.BF16, bf16_bytes(rng.standard_normal((HC_LR + HC_C, HC_C * D)))),
            ("blk.0.hc_attn_up.weight", (HC_LR, HC_C * D), QT.BF16, bf16_bytes(rng.standard_normal((HC_C * D, HC_LR)))),
            ("blk.0.hc_ffn_norm.weight", (D,), QT.F32, f32_bytes((D,))),
            ("blk.0.hc_ffn_down_inject.weight", (HC_C * D, HC_LR + HC_C), QT.BF16, bf16_bytes(rng.standard_normal((HC_LR + HC_C, HC_C * D)))),
            ("blk.0.hc_ffn_up.weight", (HC_LR, HC_C * D), QT.BF16, bf16_bytes(rng.standard_normal((HC_C * D, HC_LR)))),
            ("blk.0.attn_q.weight", (D, 2 * H_Q * HD), QT.BF16, bf16_bytes(rng.standard_normal((2 * H_Q * HD, D)))),
            ("blk.0.attn_k.weight", (D, H_KV * HD), QT.BF16, bf16_bytes(rng.standard_normal((H_KV * HD, D)))),
            ("blk.0.attn_v.weight", (D, H_KV * HD), QT.BF16, bf16_bytes(rng.standard_normal((H_KV * HD, D)))),
            ("blk.0.attn_output.weight", (H_Q * HD, D), QT.BF16, bf16_bytes(rng.standard_normal((D, H_Q * HD)))),
            ("blk.0.attn_q_norm.weight", (HD,), QT.F32, f32_bytes((HD,))),
            ("blk.0.attn_k_norm.weight", (HD,), QT.F32, f32_bytes((HD,))),
            ("blk.0.indexer.q_norm.weight", (IDX_HD,), QT.F32, f32_bytes((IDX_HD,))),
            ("blk.0.indexer.k_norm.weight", (IDX_HD,), QT.F32, f32_bytes((IDX_HD,))),
            ("blk.0.indexer.q_proj.weight", (D, IDX_Q * IDX_HD), QT.BF16, bf16_bytes(rng.standard_normal((IDX_Q * IDX_HD, D)))),
            ("blk.0.indexer.k_proj.weight", (D, IDX_KV * IDX_HD), QT.BF16, bf16_bytes(rng.standard_normal((IDX_KV * IDX_HD, D)))),
            ("blk.0.ple_key.weight", (D, D), QT.BF16, bf16_bytes(rng.standard_normal((D, D)))),
            ("blk.0.ple_value.weight", (D, D), QT.BF16, bf16_bytes(rng.standard_normal((D, D)))),
            ("blk.0.ple_norm_key.weight", (D,), QT.F32, f32_bytes((D,))),
            ("blk.0.ple_norm_query.weight", (D,), QT.F32, f32_bytes((D,))),
            ("blk.0.ple_norm_conv.weight", (D,), QT.F32, f32_bytes((D,))),
            ("blk.0.ple_conv1d.weight", (4, D), QT.F32, f32_bytes((D, 4))),
            ("blk.0.ffn_gate_inp.weight", (D, E), QT.F32, f32_bytes((E, D))),
            ("blk.0.ffn_gate_inp_shexp.weight", (D,), QT.F32, f32_bytes((D,))),
            ("blk.0.ffn_gate_shexp.weight", (D, I), QT.BF16, bf16_bytes(rng.standard_normal((I, D)))),
            ("blk.0.ffn_up_shexp.weight", (D, I), QT.BF16, bf16_bytes(rng.standard_normal((I, D)))),
            ("blk.0.ffn_down_shexp.weight", (I, D), QT.BF16, bf16_bytes(rng.standard_normal((D, I)))),
            ("itq.table.v4t12", (4, 4096), QT.I8, table_v4.tobytes()),
            *gu_tensors,
            *dn_tensors,
            ("blk.0.ffn_comp_a.weight", (D, COMP_R), QT.BF16, bf16_bytes(comp_a_f32)),
            ("blk.0.ffn_comp_b.weight", (COMP_R, D), QT.BF16, bf16_bytes(comp_b_f32)),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chima_path = root / "qwen4-chimachima-toy.gguf"
            engram_path = root / "qwen4-engram-toy.gguf_file"
            _write_minimal_gguf(chima_path, kv, base_tensors)
            _write_minimal_gguf(
                engram_path,
                {},
                [("per_layer_token_embd.weight", (16, 64), QT.BF16, bf16_bytes(rng.standard_normal((64, 16))))],
            )

            md, t_entries, _ = read_gguf_header_full(chima_path)
            _, e_entries, _ = read_gguf_header_full(engram_path)
            all_names = {t["name"] for t in t_entries + e_entries}
            all_shapes = {t["name"]: t["shape"] for t in t_entries + e_entries}
            cfg_dict = qwen4_config_dict(md, all_names, all_shapes)

            class _FakeHFConfig(SimpleNamespace):
                def get_text_config(self):
                    return self

            # 1. Missing external Engram raises actionable --ple / KAILLM_QWEN4_PLE error.
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KAILLM_QWEN4_PLE", None)
                hf_cfg_missing = _FakeHFConfig(**cfg_dict)
                adapter_missing = Qwen4GGUFAdapter(hf_cfg_missing)
                with self.assertRaisesRegex(ValueError, r"--ple.*KAILLM_QWEN4_PLE"):
                    adapter_missing.prepare_loading(str(chima_path), SimpleNamespace(hf_config=hf_cfg_missing))

            # 2. With KAILLM_QWEN4_PLE: adapter validates Chimachima itq-moe + compensators cleanly.
            with patch.dict(os.environ, {"KAILLM_QWEN4_PLE": str(engram_path)}):
                hf_cfg = _FakeHFConfig(**cfg_dict)
                adapter = Qwen4GGUFAdapter(hf_cfg)
                spec = adapter.prepare_loading(str(chima_path), SimpleNamespace(hf_config=hf_cfg))

            self.assertTrue(hf_cfg.qwen4_has_itq_moe)
            self.assertEqual(hf_cfg.qwen4_itq_moe_layers, [0])
            self.assertTrue(hf_cfg.qwen4_has_comp)
            self.assertEqual(hf_cfg.qwen4_engram_table["path"], str(engram_path))
            self.assertEqual(spec.weights_source, [str(chima_path)])
            self.assertTrue(spec.yaqa_subset)
            self.assertNotIn("blk.0.ffn_gate_exps.weight", spec.gguf_to_hf_name_map)
            self.assertNotIn("blk.0.ffn_down_exps.weight", spec.gguf_to_hf_name_map)
            self.assertNotIn("blk.0.ffn_comp_a.weight", spec.gguf_to_hf_name_map)
            self.assertNotIn("itq.table.v4t12", spec.gguf_to_hf_name_map)

            # 3. Incomplete itq-moe manifest (missing down stage) is rejected early.
            bad_manifest = {"version": 1, "tensors": {"blk.0.ffn_gate_up_exps.weight": gu_desc}}
            bad_kv = {**kv, "yaqa.manifest": (8, json.dumps(bad_manifest))}
            bad_path = root / "qwen4-chimachima-bad.gguf"
            _write_minimal_gguf(bad_path, bad_kv, base_tensors)
            with patch.dict(os.environ, {"KAILLM_QWEN4_PLE": str(engram_path)}):
                hf_cfg_bad = _FakeHFConfig(**cfg_dict)
                with self.assertRaisesRegex(ValueError, "Incomplete Qwen4 itq-moe"):
                    Qwen4GGUFAdapter(hf_cfg_bad).prepare_loading(
                        str(bad_path), SimpleNamespace(hf_config=hf_cfg_bad)
                    )

            # 4. load_qwen4_itq_and_comp attaches ITQExpertStage + LayerCompensator; verify CPU forward math!
            torch.manual_seed(11)
            gate = torch.nn.Linear(D, E, bias=False, dtype=torch.bfloat16)
            experts = Qwen4ITQExperts(
                num_experts=E,
                top_k=K,
                hidden_size=D,
                intermediate_size=I,
                renormalize=True,
                gate=gate,
                prefix="model.layers.0.mlp.experts",
            )
            fake_layer = SimpleNamespace(mlp=SimpleNamespace(experts=experts))
            fake_model = SimpleNamespace(
                gguf_paths=[str(chima_path)],
                config=hf_cfg,
                model=SimpleNamespace(layers=[fake_layer]),
            )
            n_itq, n_comp = load_qwen4_itq_and_comp(fake_model, torch.device("cpu"))
            self.assertEqual(n_itq, 2)
            self.assertEqual(n_comp, 1)
            self.assertIsInstance(experts.itq_gate_up, ITQExpertStage)
            self.assertIsInstance(experts.itq_down, ITQExpertStage)
            self.assertIsInstance(experts.comp, LayerCompensator)

            x = torch.randn(5, D, dtype=torch.bfloat16)
            got = experts(x)
            self.assertEqual(got.shape, x.shape)
            self.assertEqual(got.dtype, torch.bfloat16)

            # Independent reference calculation using ITQExpertStage dense oracle + SwiGLU + comp.
            logits = gate(x).float()
            probs = torch.softmax(logits, dim=-1)
            tw, tid = torch.topk(probs, K, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)
            ref = torch.zeros(x.shape[0], D, dtype=torch.float32)
            for ti in range(x.shape[0]):
                for si in range(K):
                    e = int(tid[ti, si])
                    h_gu = x[ti].float() @ experts.itq_gate_up._expert(e).t()
                    h_gu = h_gu * experts.itq_gate_up.pos[e]
                    act = (torch.nn.functional.silu(h_gu[:I]) * h_gu[I:]).to(x.dtype).float()
                    y_dn = (act @ experts.itq_down._expert(e).t()) * experts.itq_down.pos[e]
                    ref[ti] += tw[ti, si] * y_dn
            a_bf16 = torch.from_numpy(comp_a_f32).to(torch.bfloat16).float()
            b_bf16 = torch.from_numpy(comp_b_f32).to(torch.bfloat16).float()
            ref = ref + (torch.nn.functional.silu(x.float() @ a_bf16.t()) @ b_bf16.t())
            torch.testing.assert_close(got.float(), ref.to(torch.bfloat16).float(), rtol=1e-2, atol=2e-2)

            # Precomputed router_logits [T, E] and empty batch [0, D] both work cleanly.
            got_pre = experts(x, router_logits=logits)
            torch.testing.assert_close(got_pre, got, rtol=0, atol=0)
            empty_out = experts(torch.empty(0, D, dtype=torch.bfloat16))
            self.assertEqual(tuple(empty_out.shape), (0, D))

            # 5. _attach_routed_compensator wraps stock RoutedExperts (both Tensor and tuple outputs) idempotently.
            class _StockRouted(torch.nn.Module):
                def __init__(self, as_tuple: bool = False):
                    super().__init__()
                    self.as_tuple = as_tuple

                def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor | None = None):
                    del router_logits
                    routed = hidden_states * 0.5
                    return (hidden_states * 0.25, routed) if self.as_tuple else routed

            comp = experts.comp
            stock = _StockRouted(as_tuple=False)
            _attach_routed_compensator(stock, comp)
            _attach_routed_compensator(stock, comp)  # idempotent: must not double-add comp!
            got_stock = stock(x)
            expected_stock = comp((x * 0.5).float(), x.float(), 0).to(x.dtype)
            torch.testing.assert_close(got_stock, expected_stock, rtol=0, atol=0)

            stock_tup = _StockRouted(as_tuple=True)
            _attach_routed_compensator(stock_tup, comp)
            sh_out, rt_out = stock_tup(hidden_states=x)
            torch.testing.assert_close(sh_out, x * 0.25, rtol=0, atol=0)
            torch.testing.assert_close(rt_out, expected_stock, rtol=0, atol=0)

    def test_engram_uva_fallback_pinned_ram_and_sticky_error_clear(self):
        """Verify cudaHostRegister 801 clears sticky CUDA error and falls back to pinned RAM UVA."""
        from unittest.mock import Mock, patch
        from vllm_gguf_plugin.qwen4 import engram as q4_engram

        rows, dim = 8, 32
        offset = 64
        payload = np.arange(rows * dim, dtype=np.uint16).tobytes()
        nbytes = len(payload)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "engram.gguf_file"
            p.write_bytes(b"\xab" * offset + payload)

            real_empty = torch.empty
            empty_calls: list[dict] = []

            def fake_empty(*args, **kwargs):
                if kwargs.get("pin_memory"):
                    empty_calls.append(dict(kwargs))
                    kwargs = {**kwargs, "pin_memory": False}
                return real_empty(*args, **kwargs)

            fake_cudart = SimpleNamespace(
                cudaHostRegister=Mock(return_value=SimpleNamespace(value=801)),
                cudaHostUnregister=Mock(return_value=SimpleNamespace(value=0)),
            )
            fake_torch_utils = types.ModuleType("vllm.utils.torch_utils")
            uva_views: list[torch.Tensor] = []

            def fake_get_uva(t: torch.Tensor) -> torch.Tensor:
                uva_views.append(t)
                return t

            fake_torch_utils.get_accelerator_view_from_cpu_tensor = fake_get_uva
            fake_vllm = types.ModuleType("vllm")
            fake_vllm_utils = types.ModuleType("vllm.utils")

            # 1. cudaHostRegister fails (801) -> clears sticky error -> pinned RAM fallback succeeds.
            table = Qwen4HostEngramTable(str(p), offset, nbytes, "BF16", rows, dim)
            with (
                patch.dict(os.environ, {"KAILLM_QWEN4_ENGRAM_PIN": "auto"}),
                patch.dict(
                    sys.modules,
                    {
                        "vllm": fake_vllm,
                        "vllm.utils": fake_vllm_utils,
                        "vllm.utils.torch_utils": fake_torch_utils,
                    },
                ),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "mem_get_info", return_value=(80 * (1 << 30), 96 * (1 << 30))),
                patch.object(torch.cuda, "cudart", return_value=fake_cudart),
                patch.object(torch.version, "hip", None),  # the CUDA path (ROCm: see the test below)
                patch.object(torch, "empty", side_effect=fake_empty),
                patch.object(q4_engram, "_is_pin_memory_available", return_value=True),
                patch.object(q4_engram, "effective_host_mem_bytes", return_value=(256 * (1 << 30), 128 * (1 << 30))),
                patch.object(q4_engram, "_clear_cuda_last_error") as mock_clear,
            ):
                ok = table.maybe_register_uva(torch.device("cuda:0"))

            self.assertTrue(ok)
            self.assertTrue(table.has_uva)
            self.assertIsNone(table._mmap)
            self.assertIsNotNone(table._pinned_backing)
            self.assertGreaterEqual(mock_clear.call_count, 1)
            self.assertEqual(len(empty_calls), 1)
            self.assertEqual(empty_calls[0].get("device"), "cpu")
            self.assertEqual(len(uva_views), 1)
            self.assertEqual(bytes(table.packed.numpy().tobytes()), payload)

            # 2. Both cudaHostRegister and pinned RAM fallback fail:
            #    auto -> clears sticky error and returns False cleanly; 1 -> raises.
            table_auto = Qwen4HostEngramTable(str(p), offset, nbytes, "BF16", rows, dim)
            with (
                patch.dict(os.environ, {"KAILLM_QWEN4_ENGRAM_PIN": "auto"}),
                patch.dict(
                    sys.modules,
                    {
                        "vllm": fake_vllm,
                        "vllm.utils": fake_vllm_utils,
                        "vllm.utils.torch_utils": fake_torch_utils,
                    },
                ),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "mem_get_info", return_value=(80 * (1 << 30), 96 * (1 << 30))),
                patch.object(torch.cuda, "cudart", return_value=fake_cudart),
                patch.object(torch.version, "hip", None),  # the CUDA path (ROCm: see the test below)
                patch.object(torch, "empty", side_effect=RuntimeError("pin OOM")),
                patch.object(q4_engram, "_is_pin_memory_available", return_value=True),
                patch.object(q4_engram, "effective_host_mem_bytes", return_value=(256 * (1 << 30), 128 * (1 << 30))),
                patch.object(q4_engram, "_clear_cuda_last_error") as mock_clear_auto,
            ):
                ok_auto = table_auto.maybe_register_uva(torch.device("cuda:0"))
            self.assertFalse(ok_auto)
            self.assertFalse(table_auto.has_uva)
            self.assertIsNotNone(table_auto._mmap)
            self.assertGreaterEqual(mock_clear_auto.call_count, 2)

            table_strict = Qwen4HostEngramTable(str(p), offset, nbytes, "BF16", rows, dim)
            with (
                patch.dict(os.environ, {"KAILLM_QWEN4_ENGRAM_PIN": "1"}),
                patch.dict(
                    sys.modules,
                    {
                        "vllm": fake_vllm,
                        "vllm.utils": fake_vllm_utils,
                        "vllm.utils.torch_utils": fake_torch_utils,
                    },
                ),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "cudart", return_value=fake_cudart),
                patch.object(torch.version, "hip", None),  # the CUDA path (ROCm: see the test below)
                patch.object(torch, "empty", side_effect=RuntimeError("pin OOM")),
                patch.object(q4_engram, "_is_pin_memory_available", return_value=True),
                patch.object(q4_engram, "_clear_cuda_last_error") as mock_clear_strict,
            ):
                with self.assertRaises(RuntimeError):
                    table_strict.maybe_register_uva(torch.device("cuda:0"))
            self.assertGreaterEqual(mock_clear_strict.call_count, 2)

    def test_engram_rocm_locked_host_ram(self):
        """On ROCm the table goes into exact-size locked host memory, and the file mapping is never registered:
        ROCm leaves registered pages to the kernel, and every page it moves suspends the GPU queues."""
        from unittest.mock import Mock, patch
        from vllm_gguf_plugin.qwen4 import engram as q4_engram

        rows, dim = 8, 32
        offset = 64
        payload = np.arange(rows * dim, dtype=np.uint16).tobytes()
        nbytes = len(payload)

        class FakeHostBuffer:
            made: list = []

            def __init__(self, size):
                self.tensor = torch.zeros(size, dtype=torch.uint8)
                self.locked, self.lock_error, self.freed = True, "", False
                FakeHostBuffer.made.append(self)

            def free(self):
                self.freed = True

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "engram.gguf_file"
            p.write_bytes(b"\xab" * offset + payload)
            fake_cudart = SimpleNamespace(cudaHostRegister=Mock(return_value=SimpleNamespace(value=0)))
            fake_torch_utils = types.ModuleType("vllm.utils.torch_utils")
            fake_torch_utils.get_accelerator_view_from_cpu_tensor = lambda t: t
            table = Qwen4HostEngramTable(str(p), offset, nbytes, "BF16", rows, dim)
            with (
                patch.dict(os.environ, {"KAILLM_QWEN4_ENGRAM_PIN": "auto"}),
                patch.dict(
                    sys.modules,
                    {
                        "vllm": types.ModuleType("vllm"),
                        "vllm.utils": types.ModuleType("vllm.utils"),
                        "vllm.utils.torch_utils": fake_torch_utils,
                    },
                ),
                patch.object(torch.version, "hip", "7.2.53211"),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "mem_get_info", return_value=(20 * (1 << 30), 24 * (1 << 30))),
                patch.object(torch.cuda, "cudart", return_value=fake_cudart),
                patch.object(q4_engram, "_RocmHostBuffer", FakeHostBuffer),
                patch.object(q4_engram, "_is_pin_memory_available", return_value=True),
                patch.object(q4_engram, "effective_host_mem_bytes", return_value=(64 * (1 << 30), 48 * (1 << 30))),
            ):
                self.assertTrue(table.maybe_register_uva(torch.device("cuda:0")))
            fake_cudart.cudaHostRegister.assert_not_called()
            self.assertEqual(len(FakeHostBuffer.made), 1)
            self.assertEqual(FakeHostBuffer.made[0].tensor.numel(), nbytes)  # the exact size, not a power of two
            self.assertIs(table._host_buffer, FakeHostBuffer.made[0])
            self.assertIsNone(table._mmap)
            self.assertEqual(bytes(table.packed.numpy().tobytes()), payload)
            table._finalizer()
            self.assertTrue(FakeHostBuffer.made[0].freed)

    def test_engram_rocm_one_locked_attempt(self):
        """When the locked load and the file-mapping registration both fail on ROCm, the locked load is not repeated
        (it is the same pinned-RAM fallback that follows the registration on CUDA), and both errors are reported."""
        from unittest.mock import Mock, patch
        from vllm_gguf_plugin.qwen4 import engram as q4_engram

        rows, dim = 8, 32
        payload = np.arange(rows * dim, dtype=np.uint16).tobytes()
        attempts = []

        class NoHostBuffer:
            def __init__(self, size):
                attempts.append(size)
                raise RuntimeError("hipHostMalloc failed with 2")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "engram.gguf_file"
            p.write_bytes(payload)
            fake_cudart = SimpleNamespace(cudaHostRegister=Mock(return_value=SimpleNamespace(value=1)))
            fake_torch_utils = types.ModuleType("vllm.utils.torch_utils")
            fake_torch_utils.get_accelerator_view_from_cpu_tensor = lambda t: t
            modules = {"vllm": types.ModuleType("vllm"), "vllm.utils": types.ModuleType("vllm.utils"),
                       "vllm.utils.torch_utils": fake_torch_utils}
            for policy in ("auto", "1"):
                attempts.clear()
                table = Qwen4HostEngramTable(str(p), 0, len(payload), "BF16", rows, dim)
                with (
                    patch.dict(os.environ, {"KAILLM_QWEN4_ENGRAM_PIN": policy}),
                    patch.dict(sys.modules, modules),
                    patch.object(torch.version, "hip", "7.2.53211"),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(torch.cuda, "mem_get_info", return_value=(20 * (1 << 30), 24 * (1 << 30))),
                    patch.object(torch.cuda, "cudart", return_value=fake_cudart),
                    patch.object(q4_engram, "_RocmHostBuffer", NoHostBuffer),
                    patch.object(q4_engram, "_clear_cuda_last_error"),
                    patch.object(q4_engram, "_is_pin_memory_available", return_value=True),
                    patch.object(q4_engram, "effective_host_mem_bytes", return_value=(64 * (1 << 30), 48 * (1 << 30))),
                ):
                    if policy == "auto":
                        self.assertFalse(table.maybe_register_uva(torch.device("cuda:0")))
                    else:
                        with self.assertRaisesRegex(
                            RuntimeError, "locked host RAM failed .*hipHostMalloc.*registering the file mapping failed"
                        ):
                            table.maybe_register_uva(torch.device("cuda:0"))
                self.assertEqual(attempts, [len(payload)])

    def test_downgrade_cudagraph_mode_for_eager_breaks(self):
        """Verify FULL* cudagraph modes downgrade to PIECEWISE/NONE when eager breaks are required."""
        from unittest.mock import patch
        from vllm_gguf_plugin.qwen4.runtime_patches import (
            _downgrade_cudagraph_mode_for_eager_breaks,
        )

        class _Mode:
            def __init__(self, name: str):
                self.name = name

            def has_full_cudagraphs(self) -> bool:
                return "FULL" in self.name

        M_FULL_DECODE = _Mode("FULL_DECODE_ONLY")
        M_FULL = _Mode("FULL")
        M_PIECEWISE = _Mode("PIECEWISE")
        M_NONE = _Mode("NONE")

        fake_comp_mod = types.ModuleType("vllm.config.compilation")
        fake_comp_mod.CUDAGraphMode = SimpleNamespace(
            FULL_DECODE_ONLY=M_FULL_DECODE,
            FULL=M_FULL,
            PIECEWISE=M_PIECEWISE,
            NONE=M_NONE,
        )
        fake_breakable_mod = types.ModuleType("vllm.compilation.breakable_cudagraph")
        fake_vllm = types.ModuleType("vllm")
        fake_cfg_pkg = types.ModuleType("vllm.config")
        fake_comp_pkg = types.ModuleType("vllm.compilation")

        # 1. Breakable CG enabled: FULL_DECODE_ONLY -> PIECEWISE.
        fake_breakable_mod.is_breakable_cudagraph_enabled = lambda: True
        vcfg = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=M_FULL_DECODE))
        with patch.dict(
            sys.modules,
            {
                "vllm": fake_vllm,
                "vllm.config": fake_cfg_pkg,
                "vllm.config.compilation": fake_comp_mod,
                "vllm.compilation": fake_comp_pkg,
                "vllm.compilation.breakable_cudagraph": fake_breakable_mod,
            },
        ):
            changed = _downgrade_cudagraph_mode_for_eager_breaks(vcfg, "demand-paged test")
            self.assertTrue(changed)
            self.assertIs(vcfg.compilation_config.cudagraph_mode, M_PIECEWISE)
            # Calling again on PIECEWISE is a no-op.
            self.assertFalse(_downgrade_cudagraph_mode_for_eager_breaks(vcfg, "demand-paged test"))

            # 2. Breakable CG disabled: FULL -> NONE.
            fake_breakable_mod.is_breakable_cudagraph_enabled = lambda: False
            vcfg_full = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=M_FULL))
            self.assertTrue(_downgrade_cudagraph_mode_for_eager_breaks(vcfg_full, "demand-paged test"))
            self.assertIs(vcfg_full.compilation_config.cudagraph_mode, M_NONE)
            self.assertFalse(_downgrade_cudagraph_mode_for_eager_breaks(vcfg_full, "demand-paged test"))

    def test_standalone_safetensors_mtp_draft_on_gguf_target(self):
        """Standalone BF16 safetensors MTP drafts must use draft_model_config and drop GGUFConfig."""
        from dataclasses import dataclass
        from unittest.mock import patch
        from vllm_gguf_plugin.qwen4 import runtime_patches as rp

        class _FakeGGUFConfig:
            def get_name(self):
                return "gguf"

        @dataclass
        class _FakeVllmConfig:
            model_config: object
            quant_config: object
            load_config: object
            speculative_config: object

        target_mc = SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(num_hidden_layers=40, mtp_num_hidden_layers=0),
        )
        draft_mc = SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(num_hidden_layers=40, mtp_num_hidden_layers=1),
        )
        spec_cfg = SimpleNamespace(draft_model_config=draft_mc)
        gguf_qcfg = _FakeGGUFConfig()

        # 1. Standalone safetensors draft (load_format="auto"): switches to draft_mc & clears GGUFConfig.
        sa_vcfg = _FakeVllmConfig(
            model_config=target_mc,
            quant_config=gguf_qcfg,
            load_config=SimpleNamespace(load_format="auto"),
            speculative_config=spec_cfg,
        )
        resolved = rp._resolve_standalone_mtp_vllm_config(sa_vcfg)
        self.assertIs(resolved.model_config, draft_mc)
        self.assertIsNone(resolved.quant_config)
        # Original target config must remain unmutated.
        self.assertIs(sa_vcfg.model_config, target_mc)
        self.assertIs(sa_vcfg.quant_config, gguf_qcfg)

        # 2. Embedded GGUF draft (load_format="gguf"): preserves target GGUFConfig unchanged.
        gguf_vcfg = _FakeVllmConfig(
            model_config=target_mc,
            quant_config=gguf_qcfg,
            load_config=SimpleNamespace(load_format="gguf"),
            speculative_config=spec_cfg,
        )
        resolved_gguf = rp._resolve_standalone_mtp_vllm_config(gguf_vcfg)
        self.assertIs(resolved_gguf, gguf_vcfg)

        # 3. End-to-end check on patched Qwen4ExpMultiTokenPredictor & Qwen4ExpMTP __init__.
        seen_pred = {}
        seen_lm_kw = {}

        def _fake_parallel_lm_head(*args, **kwargs):
            seen_lm_kw["kwargs"] = dict(kwargs)
            return SimpleNamespace()

        def _fake_make_draft(vcfg, start_idx):
            return SimpleNamespace(quant_config=None, start_idx=start_idx)

        class _FakePred:
            def __init__(self, *, vllm_config, prefix=""):
                seen_pred["model_config"] = vllm_config.model_config
                seen_pred["quant_config"] = vllm_config.quant_config
                seen_pred["draft_vcfg"] = fake_mtp_mod._make_draft_vllm_config(vllm_config, 40)

        class _FakeMTP:
            packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

            def __init__(self, *, vllm_config, prefix=""):
                self.model = fake_mtp_mod.Qwen4ExpMultiTokenPredictor(vllm_config=vllm_config, prefix="mtp")
                self.lm_head = fake_mtp_mod.ParallelLMHead(248320, 2048, prefix="lm_head")

        fake_model_mod = types.ModuleType("vllm.models.qwen4_exp.nvidia.model")
        fake_model_mod._kaillm_gguf_patched = True
        fake_mtp_mod = types.ModuleType("vllm.models.qwen4_exp.nvidia.mtp")
        fake_mtp_mod.Qwen4ExpMultiTokenPredictor = _FakePred
        fake_mtp_mod.Qwen4ExpMTP = _FakeMTP
        fake_mtp_mod.HyperConnectionConfig = object
        fake_mtp_mod.ParallelLMHead = _fake_parallel_lm_head
        fake_mtp_mod._make_draft_vllm_config = _fake_make_draft
        fake_mtp_mod.configure_quant_config = lambda qcfg, cls: None

        fake_nvidia_pkg = types.ModuleType("vllm.models.qwen4_exp.nvidia")
        fake_nvidia_pkg.model = fake_model_mod
        fake_nvidia_pkg.mtp = fake_mtp_mod

        with patch.dict(
            sys.modules,
            {
                "vllm": types.ModuleType("vllm"),
                "vllm.models": types.ModuleType("vllm.models"),
                "vllm.models.qwen4_exp": types.ModuleType("vllm.models.qwen4_exp"),
                "vllm.models.qwen4_exp.nvidia": fake_nvidia_pkg,
                "vllm.models.qwen4_exp.nvidia.model": fake_model_mod,
                "vllm.models.qwen4_exp.nvidia.mtp": fake_mtp_mod,
            },
        ), patch.object(torch.version, "hip", None):   # the faked modules are the NVIDIA implementation
            rp._patch_quant_embed_and_hc_dtype()

            # Standalone BF16 safetensors draft: no quant_config on ParallelLMHead, draft_mc used.
            seen_pred.clear()
            seen_lm_kw.clear()
            fake_mtp_mod.Qwen4ExpMTP(vllm_config=sa_vcfg)
            self.assertIs(seen_pred["model_config"], draft_mc)
            self.assertIsNone(seen_pred["quant_config"])
            self.assertIsNone(seen_pred["draft_vcfg"].quant_config)
            self.assertNotIn("quant_config", seen_lm_kw["kwargs"])

            # Embedded GGUF draft: quant_config propagated to both draft_vcfg and ParallelLMHead.
            seen_pred.clear()
            seen_lm_kw.clear()
            fake_mtp_mod.Qwen4ExpMTP(vllm_config=gguf_vcfg)
            self.assertIs(seen_pred["quant_config"], gguf_qcfg)
            self.assertIs(seen_pred["draft_vcfg"].quant_config, gguf_qcfg)
            self.assertEqual(getattr(gguf_qcfg, "_qwen4_mtp_layer_offset", None), 40)
            self.assertIs(seen_lm_kw["kwargs"].get("quant_config"), gguf_qcfg)


if __name__ == "__main__":
    unittest.main()
