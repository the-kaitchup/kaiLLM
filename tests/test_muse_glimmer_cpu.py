"""CPU unit tests for Muse Glimmer 1.5 30B GGUF / kaiPTQ ITQ / DFlash-2 support."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)


class MuseGlimmerMetadataTest(unittest.TestCase):
    def _sample_metadata(self, n_layers: int = 8) -> dict:
        sw = [(i % 4 != 3) for i in range(n_layers)]
        return {
            "general.architecture": "muse-glimmer",
            "muse-glimmer.block_count": n_layers,
            "muse-glimmer.embedding_length": 6656,
            "muse-glimmer.feed_forward_length": 19968,
            "muse-glimmer.attention.head_count": 32,
            "muse-glimmer.attention.head_count_kv": 2,
            "muse-glimmer.attention.key_length": 128,
            "muse-glimmer.attention.sliding_window": 2048,
            "muse-glimmer.attention.sliding_window_pattern": sw,
            "muse-glimmer.attention.layer_norm_rms_epsilon": 1e-5,
            "muse-glimmer.context_length": 1048576,
            "muse-glimmer.rope.freq_base": 500000.0,
            "muse-glimmer.logit_scale": 0.19611613,
            "muse-glimmer.final_logit_softcapping": 20.0,
            "general.sampling.temp": 1.0,
            "general.sampling.top_p": 0.95,
            "general.sampling.top_k": 64,
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": ["<bos>", "<eos>", "hello", " world", "<pad>"],
            "tokenizer.ggml.token_type": [3, 3, 1, 1, 3],
            "tokenizer.ggml.merges": ["h e"],
            "tokenizer.ggml.bos_token_id": 0,
            "tokenizer.ggml.eos_token_id": 1,
            "tokenizer.ggml.padding_token_id": 4,
            "tokenizer.ggml.add_bos_token": True,
        }

    def test_config_dict_builds_irope_swa_schedule(self):
        from vllm_gguf_plugin.muse_glimmer_metadata import muse_glimmer_config_dict

        md = self._sample_metadata(n_layers=8)
        cfg = muse_glimmer_config_dict(
            md, {"token_embd.weight", "output.weight"}, yaqa=True, qk_scale_factor=3.87
        )
        self.assertEqual(cfg["model_type"], "muse_glimmer_text")
        self.assertEqual(cfg["architectures"], ["MuseGlimmerForCausalLM"])
        self.assertEqual(
            cfg["layer_types"],
            [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        self.assertEqual(cfg["layer_rope_theta"][3], 0)
        self.assertEqual(cfg["layer_rope_theta"][0], 500000.0)
        self.assertFalse(cfg["tie_word_embeddings"])
        self.assertFalse(cfg["rope_is_neox_style"])
        self.assertTrue(cfg["gguf_yaqa_profile"])
        self.assertEqual(cfg["vocab_size"], 5)

    def test_tokenizer_and_generation_config(self):
        from vllm_gguf_plugin.muse_glimmer_metadata import (
            muse_glimmer_generation_config,
            muse_glimmer_tokenizer_dicts,
        )

        md = self._sample_metadata()
        tok, tok_cfg = muse_glimmer_tokenizer_dicts(md)
        self.assertEqual(len(tok["added_tokens"]), 3)
        self.assertEqual(tok["model"]["vocab"], {"hello": 2, " world": 3})
        self.assertEqual(tok_cfg["bos_token"], "<bos>")
        self.assertEqual(tok_cfg["eos_token"], "<eos>")

        gen = muse_glimmer_generation_config(md)
        self.assertEqual(gen["top_k"], 64)
        self.assertAlmostEqual(gen["top_p"], 0.95, places=4)
        self.assertEqual(gen["eos_token_id"], 1)

    def test_name_map_and_adapter_matches(self):
        from vllm_gguf_plugin.weights_adapter.muse_glimmer import (
            MuseGlimmerGGUFAdapter,
            muse_glimmer_name_map,
        )

        mapping = muse_glimmer_name_map(2)
        self.assertEqual(mapping["token_embd.weight"], "model.embed_tokens.weight")
        self.assertEqual(mapping["output.weight"], "lm_head.weight")
        self.assertEqual(mapping["blk.0.attn_gate.weight"], "model.layers.0.self_attn.output_gate_proj.weight")
        self.assertEqual(mapping["blk.1.ffn_down.weight"], "model.layers.1.mlp.down_proj.weight")

        cfg = types.SimpleNamespace(get_text_config=lambda: types.SimpleNamespace(model_type="muse_glimmer_text"))
        other = types.SimpleNamespace(get_text_config=lambda: types.SimpleNamespace(model_type="qwen3"))
        self.assertTrue(MuseGlimmerGGUFAdapter.matches(cfg))
        self.assertFalse(MuseGlimmerGGUFAdapter.matches(other))

    def test_cpu_pinned_embedding_applies_embed_norm(self):
        import torch
        from vllm_gguf_plugin.weights_adapter.muse_glimmer import (
            MuseGlimmerCPUPinnedBF16Embedding,
        )

        scale = torch.nn.Module()
        scale.forward = lambda x: x * 2.0
        emb = MuseGlimmerCPUPinnedBF16Embedding(8, 4, embed_norm=scale, pin_memory=False)
        emb.weight.data.fill_(1.5)
        out = emb(torch.tensor([0, 3]))
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertTrue(torch.allclose(out.float(), torch.full((2, 4), 3.0)))


class MuseGlimmerCliAndLockTest(unittest.TestCase):
    def test_cli_kv_estimate_muse_glimmer_uses_full_attention_count(self):
        from kaillm import cli

        sw = [(i % 4 != 3) for i in range(52)]
        fake_md = {
            "general.architecture": "muse-glimmer",
            "muse-glimmer.block_count": 52,
            "muse-glimmer.attention.sliding_window_pattern": sw,
            "muse-glimmer.attention.head_count_kv": 2,
            "muse-glimmer.attention.key_length": 128,
        }
        with mock.patch.object(cli, "_read_gguf_kv_header", return_value=fake_md):
            kv_min, kv_target = cli._estimate_kv_bytes(Path("dummy.gguf"), 1024)
        expected_per_tok = int(13 * 2 * 2 * 128 * 2 * 1.35)
        self.assertGreaterEqual(kv_min, expected_per_tok * 1024)
        self.assertGreater(kv_target, kv_min)

    def test_dflash_patch_installs_cleanly_on_fake_modules(self):
        from vllm_gguf_plugin import dflash_patch

        orig_fn = lambda *a, **kw: "orig"
        fake_utils = types.ModuleType("vllm.v1.worker.gpu.spec_decode.dflash.utils")
        fake_utils.load_dflash_model = orig_fn
        fake_spec = types.ModuleType("vllm.v1.worker.gpu.spec_decode.dflash.speculator")
        fake_spec.load_dflash_model = orig_fn

        fake_mods = {
            "vllm": types.ModuleType("vllm"),
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.worker": types.ModuleType("vllm.v1.worker"),
            "vllm.v1.worker.gpu": types.ModuleType("vllm.v1.worker.gpu"),
            "vllm.v1.worker.gpu.spec_decode": types.ModuleType("vllm.v1.worker.gpu.spec_decode"),
            "vllm.v1.worker.gpu.spec_decode.dflash": types.ModuleType("vllm.v1.worker.gpu.spec_decode.dflash"),
            "vllm.v1.worker.gpu.spec_decode.dflash.utils": fake_utils,
            "vllm.v1.worker.gpu.spec_decode.dflash.speculator": fake_spec,
        }
        prev = dflash_patch._INSTALLED
        try:
            dflash_patch._INSTALLED = False
            with mock.patch.dict(sys.modules, fake_mods):
                self.assertTrue(dflash_patch.install())
                self.assertIs(fake_utils.load_dflash_model, dflash_patch._load_dflash_model_gguf_aware)
                self.assertIs(fake_spec.load_dflash_model, dflash_patch._load_dflash_model_gguf_aware)
                # Idempotent second call
                self.assertTrue(dflash_patch.install())
        finally:
            dflash_patch._INSTALLED = prev

    def test_glimmer_runtime_files_match_source_lock(self):
        lock = json.loads((RUNTIME / "source-lock.json").read_text(encoding="utf-8"))["source_files"]
        expected = [
            "deployment/serve.py",
            "vllm_gguf_plugin/config_parser.py",
            "vllm_gguf_plugin/dflash_patch.py",
            "vllm_gguf_plugin/muse_glimmer_metadata.py",
            "vllm_gguf_plugin/plugin.py",
            "vllm_gguf_plugin/serve.py",
            "vllm_gguf_plugin/serving_defaults.py",
            "vllm_gguf_plugin/weights_adapter/__init__.py",
            "vllm_gguf_plugin/weights_adapter/muse_glimmer.py",
        ]
        for rel in expected:
            self.assertIn(rel, lock, f"Missing {rel} in runtime-source/source-lock.json")
            digest = hashlib.sha256((RUNTIME / rel).read_bytes()).hexdigest()
            self.assertEqual(digest, lock[rel], f"SHA-256 mismatch in source-lock.json for {rel}")


if __name__ == "__main__":
    unittest.main()
