# SPDX-License-Identifier: Apache-2.0
"""Standalone GLM-4 GGUF metadata and tokenizer conversion, without GPU imports."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import gguf

from .qwen35_metadata import read_gguf_metadata, resolve_gguf_shards

_CACHE_VERSION = 1

# Official llama.cpp / tiktoken GLM-4 pre-tokenizer regex (identical to THUDM/GLM-4-9B-0414).
GLM4_PRETOKENIZER = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def glm4_eog_ids(metadata: dict) -> list[int]:
    """Match GLM-4 end-of-generation tokens (<|endoftext|>, <|user|>, <|observation|>, plus GGUF eos)."""
    tokens = metadata.get("tokenizer.ggml.tokens") or []
    names = {"<|endoftext|>", "<|user|>", "<|observation|>"}
    ids = {i for i, token in enumerate(tokens) if token in names}
    eos = metadata.get("tokenizer.ggml.eos_token_id")
    if eos is not None:
        if isinstance(eos, (list, tuple)):
            ids.update(int(x) for x in eos)
        else:
            ids.add(int(eos))
    return sorted(ids)


def glm4_config_dict(
    metadata: dict,
    tensor_names: set[str],
    tensor_shapes: dict[str, tuple[int, ...]] | None = None,
) -> dict:
    """Build a vLLM/Transformers-compatible `glm4` config from a GLM-4 GGUF header."""
    arch = metadata.get("general.architecture")
    if arch != "glm4":
        raise ValueError(f"Expected a glm4 GGUF checkpoint, got {arch!r}")

    prefix = "glm4."

    def required(name: str):
        key = prefix + name
        if key not in metadata:
            raise ValueError(f"Missing required GGUF metadata: {key}")
        return metadata[key]

    num_layers = int(required("block_count"))
    hidden_size = int(required("embedding_length"))
    intermediate_size = int(required("feed_forward_length"))
    num_heads = int(required("attention.head_count"))
    num_kv_heads = int(required("attention.head_count_kv"))
    head_dim = int(metadata.get(prefix + "attention.key_length") or (hidden_size // num_heads))
    rope_dim = int(metadata.get(prefix + "rope.dimension_count") or (head_dim // 2))
    partial_rotary = round(rope_dim / float(head_dim), 6) if 0 < rope_dim < head_dim else 1.0
    rope_theta = float(metadata.get(prefix + "rope.freq_base", 10000.0))
    rms_eps = float(metadata.get(prefix + "attention.layer_norm_rms_epsilon", 1e-5))
    max_pos = int(metadata.get(prefix + "context_length", 32768))

    tokens = metadata.get("tokenizer.ggml.tokens") or []
    vocab_size = len(tokens)
    if tensor_shapes and "token_embd.weight" in tensor_shapes:
        emb_shape = tensor_shapes["token_embd.weight"]
        if len(emb_shape) == 2:
            # GGUF shape is [ne0=hidden_size, ne1=vocab_size]
            vocab_size = max(vocab_size, int(emb_shape[1]))
    if vocab_size <= 0:
        vocab_size = 151552

    has_qkv_bias = any(n.endswith(".attn_q.bias") for n in tensor_names)
    tie_embeddings = "output.weight" not in tensor_names

    eos_ids = glm4_eog_ids(metadata)
    pad_id = metadata.get("tokenizer.ggml.padding_token_id")
    bos_id = metadata.get("tokenizer.ggml.bos_token_id")

    return {
        "architectures": ["Glm4ForCausalLM"],
        "model_type": "glm4",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": max_pos,
        "rms_norm_eps": rms_eps,
        "vocab_size": vocab_size,
        "attention_bias": has_qkv_bias,
        "attention_dropout": 0.0,
        "partial_rotary_factor": partial_rotary,
        "rope_theta": rope_theta,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": rope_theta,
            "partial_rotary_factor": partial_rotary,
        },
        "tie_word_embeddings": tie_embeddings,
        "use_cache": True,
        "torch_dtype": "bfloat16",
        "eos_token_id": eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else 151329),
        "pad_token_id": int(pad_id) if pad_id is not None else 151329,
        **({"bos_token_id": int(bos_id)} if bos_id is not None else {}),
    }


def glm4_tokenizer_dicts(metadata: dict) -> tuple[dict, dict]:
    """Build HuggingFace PreTrainedTokenizerFast JSONs from GLM-4 GGUF byte-level BPE metadata."""
    tokens = metadata["tokenizer.ggml.tokens"]
    types = metadata.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    merges_raw = metadata.get("tokenizer.ggml.merges") or []
    if len(tokens) != len(types):
        raise ValueError("GLM-4 GGUF tokenizer token/type array length mismatch")

    added = [
        {
            "id": i,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": int(token_type) == 3,
        }
        for i, (token, token_type) in enumerate(zip(tokens, types))
        if int(token_type) in (3, 4)
    ]

    bytelevel = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    merges = []
    for m in merges_raw:
        if isinstance(m, str) and " " in m:
            left, right = m.split(" ", 1)
            merges.append([left, right])

    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": GLM4_PRETOKENIZER},
                    "behavior": "Isolated",
                    "invert": False,
                },
                bytelevel,
            ],
        },
        "post_processor": bytelevel,
        "decoder": bytelevel,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": {token: i for i, token in enumerate(tokens)},
            "merges": merges,
        },
    }

    ctx_len = int(metadata.get("glm4.context_length") or 32768)
    tokenizer_config: dict = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": ctx_len,
        "clean_up_tokenization_spaces": False,
        "add_bos_token": bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
        "add_eos_token": bool(metadata.get("tokenizer.ggml.add_eos_token", False)),
        "added_tokens_decoder": {
            str(tok["id"]): {k: v for k, v in tok.items() if k != "id"}
            for tok in added
        },
        "additional_special_tokens": [tok["content"] for tok in added if tok["special"]],
    }
    for role, key in (("bos", "bos"), ("eos", "eos"), ("pad", "padding")):
        token_id = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if token_id is not None and 0 <= int(token_id) < len(tokens):
            tokenizer_config[f"{role}_token"] = tokens[int(token_id)]
    if template := metadata.get("tokenizer.chat_template"):
        tokenizer_config["chat_template"] = template
    return tokenizer, tokenizer_config


def glm4_generation_config(metadata: dict) -> dict:
    config: dict = {"eos_token_id": glm4_eog_ids(metadata)}
    for role, key in (("bos", "bos"), ("pad", "padding")):
        token_id = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if token_id is not None:
            config[f"{role}_token_id"] = int(token_id)
    for target, key in (
        ("temperature", "general.sampling.temp"),
        ("top_p", "general.sampling.top_p"),
        ("top_k", "general.sampling.top_k"),
    ):
        val = metadata.get(key)
        if val is not None:
            config[target] = val
    return config


def prepare_glm4_metadata(model: str | Path) -> str | None:
    """Materialize cached HF config + BPE tokenizer for a local GLM-4 GGUF."""
    path = Path(model)
    if not path.is_file():
        return None
    from .weight_utils import open_fast_gguf_reader

    paths = resolve_gguf_shards(path)
    readers = [open_fast_gguf_reader(shard, include_tokenizer_arrays=(i == 0)) for i, shard in enumerate(paths)]
    metadata = read_gguf_metadata(readers[0])
    if metadata.get("general.architecture") != "glm4":
        return None

    fingerprint = repr(
        (
            _CACHE_VERSION,
            tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths),
        )
    )
    key = hashlib.sha256(fingerprint.encode()).hexdigest()
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    destination = root / "vllm-gguf-glm4" / key
    if (destination / "complete.json").is_file():
        return str(destination)

    tensor_names: set[str] = set()
    tensor_shapes: dict[str, tuple[int, ...]] = {}
    for reader in readers:
        for t in reader.tensors:
            tensor_names.add(t.name)
            tensor_shapes[t.name] = tuple(int(d) for d in t.shape)

    config = glm4_config_dict(metadata, tensor_names, tensor_shapes=tensor_shapes)
    tokenizer, tokenizer_config = glm4_tokenizer_dicts(metadata)
    generation = glm4_generation_config(metadata)

    destination.parent.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock

    with FileLock(str(destination) + ".lock"):
        if (destination / "complete.json").is_file():
            return str(destination)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            (tmp_path / "tokenizer.json").write_text(
                json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8"
            )
            (tmp_path / "tokenizer_config.json").write_text(
                json.dumps(tokenizer_config, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (tmp_path / "generation_config.json").write_text(
                json.dumps(generation, indent=2), encoding="utf-8"
            )
            (tmp_path / "complete.json").write_text(
                json.dumps({"source": str(path.resolve()), "version": _CACHE_VERSION}),
                encoding="utf-8",
            )
            tmp_path.rename(destination)
    return str(destination)
