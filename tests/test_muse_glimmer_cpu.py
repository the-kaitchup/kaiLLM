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

    def test_prepare_model_releases_replaced_embedding_storage(self):
        import torch
        from vllm_gguf_plugin.weights_adapter.muse_glimmer import (
            MuseGlimmerCPUPinnedBF16Embedding,
            MuseGlimmerGGUFAdapter,
        )

        class _FakeEmbed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones((16, 8), dtype=torch.bfloat16))
                self.embed_norm = torch.nn.Module()
                self.embed_norm.scale = torch.nn.Parameter(torch.tensor([2.0]))

        old_emb = _FakeEmbed()
        inner = torch.nn.Module()
        inner.embed_tokens = old_emb
        model = torch.nn.Module()
        model.model = inner
        model.config = types.SimpleNamespace(vocab_size=16, hidden_size=8)

        adapter = MuseGlimmerGGUFAdapter(model.config)
        adapter._cpu_pinned_bf16_embed = True

        fake_rotary_mod = types.ModuleType("vllm.model_executor.layers.rotary_embedding")
        fake_rotary_mod.get_rope = lambda *a, **kw: None
        fake_mods = {
            "vllm": types.ModuleType("vllm"),
            "vllm.model_executor": types.ModuleType("vllm.model_executor"),
            "vllm.model_executor.layers": types.ModuleType("vllm.model_executor.layers"),
            "vllm.model_executor.layers.rotary_embedding": fake_rotary_mod,
        }
        with (
            mock.patch.dict(sys.modules, fake_mods),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
        ):
            adapter.prepare_model(model)

        self.assertIsInstance(inner.embed_tokens, MuseGlimmerCPUPinnedBF16Embedding)
        # Old embedding weight storage is emptied immediately; reused embed_norm stays intact.
        self.assertEqual(old_emb.weight.numel(), 0)
        self.assertIs(inner.embed_tokens.embed_norm, old_emb.embed_norm)
        self.assertEqual(inner.embed_tokens.embed_norm.scale.numel(), 1)

    def test_compact_gguf_auto_selects_on_16gb_gpu(self):
        import os
        import torch
        from vllm_gguf_plugin.weights_adapter.muse_glimmer import (
            _muse_glimmer_compact_gguf,
        )

        props_16g = types.SimpleNamespace(total_memory=16 * (1024 ** 3))
        props_24g = types.SimpleNamespace(total_memory=24 * (1024 ** 3))
        props_96g = types.SimpleNamespace(total_memory=96 * (1024 ** 3))

        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
        ):
            os.environ.pop("VLLM_GGUF_BACKEND", None)
            with mock.patch.object(torch.cuda, "get_device_properties", return_value=props_16g):
                self.assertTrue(_muse_glimmer_compact_gguf())
            with mock.patch.object(torch.cuda, "get_device_properties", return_value=props_24g):
                self.assertFalse(_muse_glimmer_compact_gguf())
            with mock.patch.object(torch.cuda, "get_device_properties", return_value=props_96g):
                self.assertFalse(_muse_glimmer_compact_gguf())
            # Explicit overrides always win
            os.environ["VLLM_GGUF_BACKEND"] = "humming"
            with mock.patch.object(torch.cuda, "get_device_properties", return_value=props_16g):
                self.assertFalse(_muse_glimmer_compact_gguf())
            os.environ["VLLM_GGUF_BACKEND"] = "compact"
            with mock.patch.object(torch.cuda, "get_device_properties", return_value=props_96g):
                self.assertTrue(_muse_glimmer_compact_gguf())
            os.environ["VLLM_GGUF_BACKEND"] = "auto"
            with mock.patch.object(torch.cuda, "get_device_properties", return_value=props_16g):
                self.assertTrue(_muse_glimmer_compact_gguf())

    def test_itq_prefill_mode_geforce_blackwell_uses_int8_and_frees_bf16_w(self):
        import ast
        import torch
        from vllm_gguf_plugin.quantization import itq

        prev_mode = itq.PREFILL_MODE
        prev_cache = dict(itq._PREFILL_BY_DEVICE)
        try:
            itq.PREFILL_MODE = "auto"
            cases = [
                ((7, 5), "NVIDIA GeForce RTX 2060", "fp16"),
                ((8, 6), "NVIDIA GeForce RTX 3060", "int8"),
                ((8, 9), "NVIDIA GeForce RTX 4090", "int8"),
                ((9, 0), "NVIDIA H100 80GB HBM3", "bf16"),
                ((12, 0), "NVIDIA GeForce RTX 5060 Ti", "int8"),
                ((12, 0), "NVIDIA GeForce RTX 5090", "int8"),
                ((12, 0), "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "bf16"),
                ((12, 1), "NVIDIA GB10", "bf16"),
            ]
            for idx, (cap, name, expected) in enumerate(cases):
                itq._PREFILL_BY_DEVICE.clear()
                with (
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=cap),
                    mock.patch.object(torch.cuda, "get_device_name", return_value=name),
                ):
                    self.assertEqual(itq.prefill_mode(f"cuda:{idx}"), expected, f"Failed for {name} ({cap})")
        finally:
            itq.PREFILL_MODE = prev_mode
            itq._PREFILL_BY_DEVICE.clear()
            itq._PREFILL_BY_DEVICE.update(prev_cache)

        # Ensure the BF16 prefill loop deletes decoded weight `w` before allocating next part
        src = (RUNTIME / "vllm_gguf_plugin" / "quantization" / "itq.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        del_w_found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "w":
                        del_w_found = True
        self.assertTrue(del_w_found, "itq.py BF16 prefill loop must `del w` immediately after matmul")

    def test_dflash_nvfp4_quant_normalization_and_rope_cap_and_deferred_alloc(self):
        import torch
        from vllm_gguf_plugin import dflash_patch

        # 1. Flat ModelOpt exclude_modules -> ignore bridging (including wrapped EAGLEConfig.model)
        inner_cfg = types.SimpleNamespace(
            max_position_embeddings=1048576,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            quantization_config={
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
                "exclude_modules": ["candidate_selector*", "*attention_conv*"],
            },
        )
        outer_cfg = types.SimpleNamespace(
            model=inner_cfg,
            max_position_embeddings=1048576,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            quantization_config=inner_cfg.quantization_config,
        )
        self.assertTrue(dflash_patch._normalize_draft_quant_config(outer_cfg))
        self.assertEqual(
            inner_cfg.quantization_config["ignore"],
            ["candidate_selector*", "*attention_conv*"],
        )
        # Idempotent when ignore already present
        self.assertFalse(dflash_patch._normalize_draft_quant_config(outer_cfg))

        # 2. Unscaled max_position_embeddings capped to max_model_len; scaled RoPE untouched
        self.assertTrue(dflash_patch._cap_draft_max_position_embeddings(outer_cfg, 65536))
        self.assertEqual(outer_cfg.max_position_embeddings, 65536)
        self.assertEqual(inner_cfg.max_position_embeddings, 65536)

        yarn_cfg = types.SimpleNamespace(
            max_position_embeddings=1048576,
            rope_parameters={"rope_type": "yarn", "factor": 4.0},
        )
        self.assertFalse(dflash_patch._cap_draft_max_position_embeddings(yarn_cfg, 65536))
        self.assertEqual(yarn_cfg.max_position_embeddings, 1048576)

        # 3. Deferred vocab allocation: 0 bytes upfront, lazy materialization if loaded
        class _FakeVocab(torch.nn.Module):
            def __init__(self, vocab_size, hidden_size):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.empty((vocab_size, hidden_size), dtype=torch.bfloat16),
                    requires_grad=False,
                )
                self.weight.weight_loader = self._load

            def _load(self, param, loaded_weight):
                param.data.copy_(loaded_weight)

        fake_qwen3_dflash = types.ModuleType("vllm.model_executor.models.qwen3_dflash")
        fake_qwen3_dflash.VocabParallelEmbedding = _FakeVocab
        fake_qwen3_dflash.ParallelLMHead = _FakeVocab
        fake_mods = {
            "vllm": types.ModuleType("vllm"),
            "vllm.model_executor": types.ModuleType("vllm.model_executor"),
            "vllm.model_executor.models": types.ModuleType("vllm.model_executor.models"),
            "vllm.model_executor.models.qwen3_dflash": fake_qwen3_dflash,
        }
        with mock.patch.dict(sys.modules, fake_mods):
            with dflash_patch._defer_shared_vocab_alloc(
                target_device=torch.device("cpu"),
                defer_embed=True,
                defer_lm_head=True,
            ):
                emb = fake_qwen3_dflash.VocabParallelEmbedding(202048, 6656)
                lm = fake_qwen3_dflash.ParallelLMHead(202048, 6656)
                # Zero elements allocated upfront (no 2x 2.69 GiB spike)
                self.assertEqual(emb.weight.numel(), 0)
                self.assertEqual(lm.weight.numel(), 0)
                self.assertFalse(emb.weight.is_meta)

                # If a drafter actually ships weights, lazy weight_loader materializes it
                small = fake_qwen3_dflash.VocabParallelEmbedding(8, 4)
                self.assertEqual(small.weight.numel(), 0)
                src_w = torch.full((8, 4), 3.5, dtype=torch.bfloat16)
                small.weight.weight_loader(small.weight, src_w)
                self.assertEqual(tuple(small.weight.shape), (8, 4))
                self.assertTrue(torch.equal(small.weight.data, src_w))
            # Original classes restored after context exit
            self.assertIs(fake_qwen3_dflash.VocabParallelEmbedding, _FakeVocab)
            self.assertIs(fake_qwen3_dflash.ParallelLMHead, _FakeVocab)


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
            "vllm_gguf_plugin/quantization/itq.py",
            "vllm_gguf_plugin/serve.py",
            "vllm_gguf_plugin/serving_defaults.py",
            "vllm_gguf_plugin/weights_adapter/__init__.py",
            "vllm_gguf_plugin/weights_adapter/muse_glimmer.py",
        ]
        for rel in expected:
            self.assertIn(rel, lock, f"Missing {rel} in runtime-source/source-lock.json")
            digest = hashlib.sha256((RUNTIME / rel).read_bytes()).hexdigest()
            self.assertEqual(digest, lock[rel], f"SHA-256 mismatch in source-lock.json for {rel}")

    def test_serving_defaults_muse_glimmer_backend_auto_and_kv_groups(self):
        import os
        import tempfile
        from vllm_gguf_plugin import serving_defaults

        with tempfile.NamedTemporaryFile(suffix=".gguf") as tmp:
            fake_md = {"general.architecture": "muse-glimmer"}
            fake_names = ["itq.table.0", "token_embd.weight"]
            with (
                mock.patch.object(serving_defaults, "read_header", return_value=(fake_md, fake_names)),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("VLLM_GGUF_BACKEND", None)
                os.environ.pop("KAILLM_KV_GROUPS", None)
                res = serving_defaults.inspect(tmp.name)
                self.assertEqual(res["environment"]["VLLM_GGUF_BACKEND"], "auto")
                self.assertEqual(res["environment"]["KAILLM_KV_GROUPS"], "auto")

                os.environ["VLLM_GGUF_BACKEND"] = "humming"
                os.environ["KAILLM_KV_GROUPS"] = "off"
                res2 = serving_defaults.inspect(tmp.name)
                self.assertEqual(res2["environment"]["VLLM_GGUF_BACKEND"], "humming")
                self.assertEqual(res2["environment"]["KAILLM_KV_GROUPS"], "off")


if __name__ == "__main__":
    unittest.main()
