# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime-source"))
sys.path.insert(0, str(ROOT / "runtime-source/gguf-reader"))

from vllm_gguf_plugin.gemma4_metadata import (  # noqa: E402
    gemma4_config_dict,
    gemma4_eog_ids,
    gemma4_tokenizer_dicts,
)


def _sample_tokens():
    toks = [f"tok_{i}" for i in range(120)]
    toks[0] = "<pad>"
    toks[1] = "<eos>"
    toks[2] = "<bos>"
    toks[3] = "<unk>"
    toks[4] = "<mask>"
    toks[106] = "<turn|>"
    types = [1] * len(toks)
    for idx in (0, 1, 2, 3, 4, 106):
        types[idx] = 3
    return toks, types


class Gemma4MetadataTests(unittest.TestCase):
    def test_e4b_dense_ple_kv_shared_config(self):
        toks, types = _sample_tokens()
        swa_pat = [(i + 1) % 6 != 0 for i in range(42)]
        md = {
            "general.architecture": "gemma4",
            "gemma4.block_count": 42,
            "gemma4.embedding_length": 2560,
            "gemma4.feed_forward_length": 10240,
            "gemma4.attention.head_count": 8,
            "gemma4.attention.head_count_kv": 2,
            "gemma4.attention.key_length": 512,
            "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.sliding_window": 512,
            "gemma4.attention.sliding_window_pattern": swa_pat,
            "gemma4.attention.shared_kv_layers": 18,
            "gemma4.embedding_length_per_layer_input": 256,
            "gemma4.context_length": 131072,
            "gemma4.attention.layer_norm_rms_epsilon": 1e-6,
            "gemma4.final_logit_softcapping": 30.0,
            "gemma4.rope.freq_base": 1000000.0,
            "gemma4.rope.freq_base_swa": 10000.0,
            "gemma4.rope.dimension_count": 512,
            "tokenizer.ggml.tokens": toks,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.bos_token_id": 2,
            "tokenizer.ggml.eos_token_id": 106,
            "tokenizer.ggml.padding_token_id": 0,
            "tokenizer.ggml.unknown_token_id": 3,
            "tokenizer.ggml.merges": ["a b", "c d"],
        }
        tensors = {
            "token_embd.weight",
            "output_norm.weight",
            "rope_freqs.weight",
            "per_layer_token_embd.weight",
            "blk.5.attn_k.weight",
            "blk.5.attn_v.weight",
        }
        cfg = gemma4_config_dict(md, tensors)
        self.assertEqual(cfg["model_type"], "gemma4_text")
        self.assertEqual(cfg["architectures"], ["Gemma4ForCausalLM"])
        self.assertEqual(cfg["num_key_value_heads"], 2)
        self.assertIsNone(cfg["num_global_key_value_heads"])
        self.assertEqual(cfg["head_dim"], 256)
        self.assertEqual(cfg["global_head_dim"], 512)
        self.assertFalse(cfg["attention_k_eq_v"])
        self.assertFalse(cfg["enable_moe_block"])
        self.assertEqual(cfg["num_kv_shared_layers"], 18)
        self.assertEqual(cfg["hidden_size_per_layer_input"], 256)
        self.assertTrue(cfg["tie_word_embeddings"])
        self.assertEqual(cfg["rope_parameters"]["full_attention"]["partial_rotary_factor"], 0.25)
        self.assertEqual(cfg["eos_token_id"], [1, 106])

        tok, tok_cfg = gemma4_tokenizer_dicts(md)
        self.assertEqual(tok["model"]["type"], "BPE")
        self.assertTrue(tok["model"]["byte_fallback"])
        self.assertEqual(tok["model"]["merges"], [["a", "b"], ["c", "d"]])
        self.assertEqual(tok_cfg["bos_token"], "<bos>")
        self.assertEqual(tok_cfg["eot_token"], "<turn|>")
        self.assertEqual(gemma4_eog_ids(md), [1, 106])

    def test_26b_a4b_moe_per_layer_hkv_and_k_eq_v(self):
        toks, types = _sample_tokens()
        swa_pat = [(i + 1) % 6 != 0 for i in range(30)]
        hkv_list = [8 if is_swa else 2 for is_swa in swa_pat]
        md = {
            "general.architecture": "gemma4",
            "gemma4.block_count": 30,
            "gemma4.embedding_length": 2816,
            "gemma4.feed_forward_length": 2112,
            "gemma4.attention.head_count": 16,
            "gemma4.attention.head_count_kv": hkv_list,
            "gemma4.attention.key_length": 512,
            "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.sliding_window": 1024,
            "gemma4.attention.sliding_window_pattern": swa_pat,
            "gemma4.attention.shared_kv_layers": 0,
            "gemma4.embedding_length_per_layer_input": 0,
            "gemma4.expert_count": 128,
            "gemma4.expert_used_count": 8,
            "gemma4.expert_feed_forward_length": 704,
            "gemma4.context_length": 262144,
            "gemma4.attention.layer_norm_rms_epsilon": 1e-6,
            "gemma4.rope.freq_base": 1000000.0,
            "gemma4.rope.freq_base_swa": 10000.0,
            "gemma4.rope.dimension_count": 512,
            "tokenizer.ggml.tokens": toks,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.eos_token_id": 106,
        }
        tensors = {"token_embd.weight", "output_norm.weight", "rope_freqs.weight"}
        for i in range(30):
            tensors.add(f"blk.{i}.attn_k.weight")
            if swa_pat[i]:
                tensors.add(f"blk.{i}.attn_v.weight")
        cfg = gemma4_config_dict(md, tensors)
        self.assertEqual(cfg["num_key_value_heads"], 8)
        self.assertEqual(cfg["num_global_key_value_heads"], 2)
        self.assertTrue(cfg["attention_k_eq_v"])
        self.assertTrue(cfg["enable_moe_block"])
        self.assertEqual(cfg["num_experts"], 128)
        self.assertEqual(cfg["top_k_experts"], 8)
        self.assertEqual(cfg["moe_intermediate_size"], 704)

    def test_gemma4_weight_name_map_and_fused_gate_up_expand(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from vllm_gguf_plugin.weights_adapter.gemma4 import (
            _expand_gemma4_weight,
            gemma4_name_map,
        )

        nmap = gemma4_name_map(30, num_kv_shared_layers=0, enable_moe_block=True, has_ple=False)
        self.assertEqual(nmap["blk.0.layer_output_scale.weight"], "model.layers.0.layer_scalar")
        self.assertEqual(nmap["blk.0.ffn_gate_inp.weight"], "model.layers.0.router.proj.weight")
        self.assertEqual(nmap["blk.0.ffn_gate_inp.scale"], "model.layers.0.router.scale")
        self.assertEqual(nmap["blk.0.ffn_down_exps.scale"], "model.layers.0.router.per_expert_scale")
        self.assertEqual(
            nmap["blk.0.ffn_gate_up_exps.weight"],
            "model.layers.0.experts.0.gate_up_proj.weight",
        )

        # KV-shared layers omit k/v/k_norm mappings cleanly
        nmap_e4b = gemma4_name_map(42, num_kv_shared_layers=18, enable_moe_block=False, has_ple=True)
        self.assertIn("blk.23.attn_k.weight", nmap_e4b)
        self.assertNotIn("blk.24.attn_k.weight", nmap_e4b)
        self.assertEqual(nmap_e4b["per_layer_token_embd.weight"], "model.embed_tokens_per_layer.weight")
        self.assertEqual(nmap_e4b["blk.0.inp_gate.weight"], "model.layers.0.per_layer_input_gate.weight")

        # Fused 3D [E=4, 2*inter=16, bytes=32] gate_up_exps splits cleanly into gate_proj + up_proj
        fused = torch.arange(4 * 16 * 32, dtype=torch.uint8).reshape(4, 16, 32)
        expanded = list(
            _expand_gemma4_weight("model.layers.0.experts.0.gate_up_proj.qweight", fused)
        )
        self.assertEqual(len(expanded), 8)
        names = [n for n, _ in expanded]
        self.assertIn("model.layers.0.experts.0.gate_proj.qweight", names)
        self.assertIn("model.layers.0.experts.0.up_proj.qweight", names)
        self.assertIn("model.layers.0.experts.3.up_proj.qweight", names)
        for _, w in expanded:
            self.assertEqual(tuple(w.shape), (8, 32))
            self.assertEqual(w.dtype, torch.uint8)

        # qweight_type splits cleanly into gate_proj and up_proj
        qtype = torch.tensor(12, dtype=torch.int32)
        qt_exp = list(
            _expand_gemma4_weight("model.layers.0.experts.0.gate_up_proj.qweight_type", qtype)
        )
        self.assertEqual(
            [n for n, _ in qt_exp],
            [
                "model.layers.0.experts.0.gate_proj.qweight_type",
                "model.layers.0.experts.0.up_proj.qweight_type",
            ],
        )

    def test_low_smem_triton_unified_attn_patch(self):
        import types
        from unittest import mock

        # Build a lightweight stub of vllm.v1.attention.ops.triton_unified_attention and test
        # that _patch_triton_unified_attn_low_smem caps TILE_SIZE<=16 & num_stages=1 on 64 KiB GPUs
        # when head_size > 256, while leaving >= 96 KiB GPUs untouched.
        plugin_src = (Path(__file__).resolve().parents[1] / "runtime-source/vllm_gguf_plugin/plugin.py").read_text(encoding="utf-8")
        # Extract and exec just _patch_triton_unified_attn_low_smem to avoid importing full vLLM.
        start = plugin_src.index("def _patch_triton_unified_attn_low_smem")
        end = plugin_src.index("def register(")
        ns = {"wraps": __import__("functools").wraps}
        exec(plugin_src[start:end], ns)
        patch_fn = ns["_patch_triton_unified_attn_low_smem"]

        launches: list[dict] = []

        class _FakeKernel:
            def __getitem__(self, grid):
                def _run(*args, **kwargs):
                    launches.append(dict(kwargs))
                return _run

        def _orig_tile(head_size, sw, elem_sz, is_prefill):
            return 32 if is_prefill else 16

        fake_tua = types.ModuleType("vllm.v1.attention.ops.triton_unified_attention")
        fake_tua._get_tile_size = _orig_tile
        fake_tua.kernel_unified_attention = _FakeKernel()

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_properties=lambda idx: types.SimpleNamespace(
                    shared_memory_per_block_optin=65536 if idx == 0 else 101376,
                    shared_memory_per_block=49152,
                ),
            )
        )
        mods = {
            "vllm": types.ModuleType("vllm"),
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.attention": types.ModuleType("vllm.v1.attention"),
            "vllm.v1.attention.ops": types.ModuleType("vllm.v1.attention.ops"),
            "vllm.v1.attention.ops.triton_unified_attention": fake_tua,
            "torch": fake_torch,
        }
        with mock.patch.dict(sys.modules, mods):
            patch_fn()
            # Device 0 (64 KiB, e.g. sm_75): head_size=512 prefill capped to 16 & num_stages=1
            self.assertEqual(fake_tua._get_tile_size(512, 0, 2, True), 16)
            self.assertEqual(fake_tua._get_tile_size(256, 0, 2, True), 32)
            fake_tua.kernel_unified_attention[(1, 1)](
                query_ptr=types.SimpleNamespace(device=types.SimpleNamespace(index=0)),
                HEAD_SIZE=512,
                HEAD_SIZE_PADDED=512,
                TILE_SIZE=32,
            )
            self.assertEqual(launches[-1]["num_stages"], 1)
            self.assertEqual(launches[-1]["TILE_SIZE"], 16)

            # Device 1 (99 KiB, e.g. sm_80+): untouched!
            fake_tua.kernel_unified_attention[(1, 1)](
                query_ptr=types.SimpleNamespace(device=types.SimpleNamespace(index=1)),
                HEAD_SIZE=512,
                HEAD_SIZE_PADDED=512,
                TILE_SIZE=32,
            )
            self.assertNotIn("num_stages", launches[-1])
            self.assertEqual(launches[-1]["TILE_SIZE"], 32)


class Glm4MetadataTests(unittest.TestCase):
    def test_glm4_config_and_tokenizer_dicts_from_gguf_metadata(self):
        from vllm_gguf_plugin.glm4_metadata import glm4_config_dict, glm4_tokenizer_dicts

        tokens = [f"tok_{i}" for i in range(64)]
        tokens[1] = "<|endoftext|>"
        tokens[2] = "<|user|>"
        tokens[3] = "<|observation|>"
        types = [1] * 64
        types[1] = types[2] = types[3] = 3
        md = {
            "general.architecture": "glm4",
            "glm4.block_count": 40,
            "glm4.embedding_length": 4096,
            "glm4.feed_forward_length": 13696,
            "glm4.attention.head_count": 32,
            "glm4.attention.head_count_kv": 2,
            "glm4.attention.key_length": 128,
            "glm4.attention.value_length": 128,
            "glm4.rope.dimension_count": 64,
            "glm4.rope.freq_base": 10000.0,
            "glm4.attention.layer_norm_rms_epsilon": 1e-5,
            "glm4.context_length": 32768,
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.merges": ["t o", "to k"],
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 1,
            "tokenizer.ggml.padding_token_id": 1,
            "tokenizer.chat_template": "[gMASK]<sop><|user|>{{ content }}",
        }
        tnames = {"token_embd.weight", "output.weight", "blk.0.attn_q.bias"}
        cfg = glm4_config_dict(md, tnames, tensor_shapes={"token_embd.weight": (4096, 151552)})
        self.assertEqual(cfg["model_type"], "glm4")
        self.assertEqual(cfg["architectures"], ["Glm4ForCausalLM"])
        self.assertEqual(cfg["partial_rotary_factor"], 0.5)
        self.assertEqual(cfg["rope_parameters"]["partial_rotary_factor"], 0.5)
        self.assertTrue(cfg["attention_bias"])
        self.assertFalse(cfg["tie_word_embeddings"])
        self.assertEqual(cfg["vocab_size"], 151552)
        self.assertEqual(cfg["eos_token_id"], [1, 2, 3])

        tok, tok_cfg = glm4_tokenizer_dicts(md)
        self.assertEqual(tok["model"]["type"], "BPE")
        self.assertEqual(len(tok["added_tokens"]), 3)
        self.assertIn("[gMASK]<sop>", tok_cfg["chat_template"])


if __name__ == "__main__":
    unittest.main()
