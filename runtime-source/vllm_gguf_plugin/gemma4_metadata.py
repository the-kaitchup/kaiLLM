# SPDX-License-Identifier: Apache-2.0
"""Standalone Gemma 4 GGUF metadata and tokenizer conversion, without GPU imports."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import gguf

from .qwen35_metadata import read_gguf_metadata, resolve_gguf_shards

_CACHE_VERSION = 1


def gemma4_eog_ids(metadata: dict) -> list[int]:
    """Match Google Gemma 4 end-of-generation tokens (<eos>, <turn|>, plus GGUF eos_token_id)."""
    tokens = metadata.get("tokenizer.ggml.tokens") or []
    names = {"<eos>", "<turn|>"}
    ids = {i for i, token in enumerate(tokens) if token in names}
    eos = metadata.get("tokenizer.ggml.eos_token_id")
    if eos is not None:
        if isinstance(eos, (list, tuple)):
            ids.update(int(x) for x in eos)
        else:
            ids.add(int(eos))
    return sorted(ids)


def _infer_partial_rotary_factor(
    metadata: dict,
    global_head_dim: int,
    tensor_names: set[str],
    rope_freqs_tensor=None,
) -> float:
    """Infer full-attention proportional RoPE partial_rotary_factor from GGUF metadata/rope_freqs."""
    dim_count = metadata.get("gemma4.rope.dimension_count")
    if dim_count is not None and global_head_dim > 0:
        dc = int(dim_count)
        if 0 < dc < global_head_dim:
            return round(dc / float(global_head_dim), 6)
    if rope_freqs_tensor is not None:
        try:
            import numpy as np

            arr = np.asarray(rope_freqs_tensor.data, dtype=np.float32).reshape(-1)
            if arr.size > 0:
                # llama.cpp stores huge sentinel factors (e.g. >= 1e6 / inf) for non-rotated pairs
                # and normal frequency factors (<= 1e5, finite, > 0) for rotated pairs.
                active = int(np.sum(np.isfinite(arr) & (arr > 0.0) & (arr < 1.0e5)))
                if 0 < active < arr.size:
                    return round(active / float(arr.size), 6)
        except Exception:
            pass
    # All Gemma 4 models (E2B, E4B, 26B-A4B, 31B) use proportional RoPE with factor 0.25
    # on global full-attention layers (head_dim=512 -> 128 rotated dims) when rope_freqs.weight
    # is present alongside full-dim rope.dimension_count.
    if "rope_freqs.weight" in tensor_names and global_head_dim >= 512:
        return 0.25
    return 1.0


def gemma4_config_dict(
    metadata: dict,
    tensor_names: set[str],
    tensor_shapes: dict[str, tuple[int, ...]] | None = None,
    rope_freqs_tensor=None,
) -> dict:
    """Build a vLLM/Transformers-compatible `gemma4_text` config from a Gemma 4 GGUF header."""
    arch = metadata.get("general.architecture")
    if arch != "gemma4":
        raise ValueError(f"Expected a gemma4 GGUF checkpoint, got {arch!r}")

    prefix = "gemma4."

    def required(name: str):
        key = prefix + name
        if key not in metadata:
            raise ValueError(f"Missing required GGUF metadata: {key}")
        return metadata[key]

    num_layers = int(required("block_count"))
    hidden_size = int(required("embedding_length"))
    intermediate_size = int(required("feed_forward_length"))
    num_heads = int(required("attention.head_count"))
    if num_layers <= 0 or hidden_size <= 0 or num_heads <= 0:
        raise ValueError("Inconsistent Gemma 4 layer/head dimensions")

    swa_pattern = metadata.get(prefix + "attention.sliding_window_pattern")
    if isinstance(swa_pattern, (list, tuple)) and len(swa_pattern) == num_layers:
        layer_types = [
            "sliding_attention" if bool(is_swa) else "full_attention"
            for is_swa in swa_pattern
        ]
    else:
        layer_types = [
            "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
            for i in range(num_layers)
        ]

    # Gemma 4 GGUFs store `gemma4.attention.head_count_kv` either as a scalar int (E4B/E2B)
    # or as a per-layer int list (26B-A4B: [8,8,8,8,8,2,...]; 31B: [16,16,16,16,16,4,...]).
    raw_hkv = required("attention.head_count_kv")
    if isinstance(raw_hkv, (list, tuple)):
        if len(raw_hkv) != num_layers:
            raise ValueError(
                f"gemma4.attention.head_count_kv length {len(raw_hkv)} != block_count {num_layers}"
            )
        swa_hkvs = [int(raw_hkv[i]) for i, lt in enumerate(layer_types) if lt == "sliding_attention"]
        full_hkvs = [int(raw_hkv[i]) for i, lt in enumerate(layer_types) if lt == "full_attention"]
        num_kv_heads = swa_hkvs[0] if swa_hkvs else int(raw_hkv[0])
        num_global_kv_heads: int | None = full_hkvs[0] if full_hkvs else None
        if num_global_kv_heads == num_kv_heads:
            num_global_kv_heads = None
    else:
        num_kv_heads = int(raw_hkv)
        num_global_kv_heads = None

    global_head_dim = int(required("attention.key_length"))
    head_dim = int(metadata.get(prefix + "attention.key_length_swa") or global_head_dim)
    sliding_window = int(metadata.get(prefix + "attention.sliding_window") or 512)
    num_kv_shared_layers = int(metadata.get(prefix + "attention.shared_kv_layers") or 0)
    ple_dim = int(metadata.get(prefix + "embedding_length_per_layer_input") or 0)

    first_kv_shared = max(0, num_layers - num_kv_shared_layers)
    # Detect `attention_k_eq_v` directly from the GGUF tensor inventory:
    # on 26B-A4B and 31B, non-shared full-attention layers ship `attn_k.weight` without `attn_v.weight`.
    full_non_shared = [
        i for i in range(first_kv_shared) if layer_types[i] == "full_attention"
    ]
    attention_k_eq_v = bool(full_non_shared) and all(
        f"blk.{i}.attn_k.weight" in tensor_names and f"blk.{i}.attn_v.weight" not in tensor_names
        for i in full_non_shared
    )

    # Detect double-wide MLP on KV-shared layers (e.g. Gemma 4 E2B).
    use_double_wide_mlp = False
    if num_kv_shared_layers > 0 and tensor_shapes:
        last_gate = tensor_shapes.get(f"blk.{num_layers - 1}.ffn_gate.weight")
        if last_gate is not None and len(last_gate) == 2:
            # GGUF shape is [in_features, out_features]
            if int(last_gate[1]) == 2 * intermediate_size:
                use_double_wide_mlp = True

    tokens = metadata.get("tokenizer.ggml.tokens") or []
    vocab_size = len(tokens)
    if vocab_size <= 0 and tensor_shapes and "token_embd.weight" in tensor_shapes:
        vocab_size = int(tensor_shapes["token_embd.weight"][-1])

    vocab_size_ple = vocab_size
    if ple_dim > 0 and tensor_shapes and "per_layer_token_embd.weight" in tensor_shapes:
        vocab_size_ple = int(tensor_shapes["per_layer_token_embd.weight"][-1])

    rope_theta_full = float(metadata.get(prefix + "rope.freq_base") or 1000000.0)
    rope_theta_swa = float(metadata.get(prefix + "rope.freq_base_swa") or 10000.0)
    partial_rotary_factor = _infer_partial_rotary_factor(
        metadata, global_head_dim, tensor_names, rope_freqs_tensor=rope_freqs_tensor
    )

    expert_count = int(metadata.get(prefix + "expert_count") or 0)
    enable_moe_block = expert_count > 0

    eos_ids = gemma4_eog_ids(metadata)
    eos_token_id: int | list[int] | None = (
        eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else metadata.get("tokenizer.ggml.eos_token_id"))
    )

    config: dict = {
        "model_type": "gemma4_text",
        "architectures": ["Gemma4ForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "num_global_key_value_heads": num_global_kv_heads,
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "sliding_window": sliding_window,
        "layer_types": layer_types,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attention_k_eq_v": attention_k_eq_v,
        "num_kv_shared_layers": num_kv_shared_layers,
        "use_double_wide_mlp": use_double_wide_mlp,
        "hidden_size_per_layer_input": ple_dim,
        "vocab_size_per_layer_input": vocab_size_ple,
        "hidden_activation": "gelu_pytorch_tanh",
        "max_position_embeddings": int(required("context_length")),
        "rms_norm_eps": float(required("attention.layer_norm_rms_epsilon")),
        "final_logit_softcapping": float(metadata.get(prefix + "final_logit_softcapping") or 30.0),
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": partial_rotary_factor,
                "rope_theta": rope_theta_full,
                "rope_type": "proportional",
            },
            "sliding_attention": {
                "rope_theta": rope_theta_swa,
                "rope_type": "default",
            },
        },
        "tie_word_embeddings": "output.weight" not in tensor_names,
        "enable_moe_block": enable_moe_block,
        "use_cache": True,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id", 2),
        "eos_token_id": eos_token_id,
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id", 0),
    }

    if enable_moe_block:
        moe_inter = int(required("expert_feed_forward_length"))
        config.update({
            "num_experts": expert_count,
            "top_k_experts": int(required("expert_used_count")),
            "moe_intermediate_size": moe_inter,
        })
    else:
        config.update({
            "num_experts": None,
            "top_k_experts": None,
        })
    return config


def gemma4_tokenizer_dicts(metadata: dict) -> tuple[dict, dict]:
    """Build exact HF `tokenizer.json` and `tokenizer_config.json` from Gemma 4 GGUF metadata."""
    tokens = metadata["tokenizer.ggml.tokens"]
    types = metadata.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    merges_raw = metadata.get("tokenizer.ggml.merges") or []
    if len(tokens) != len(types):
        raise ValueError("Gemma 4 GGUF tokenizer tokens/token_type length mismatch")

    added = [
        {
            "id": i,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, (token, token_type) in enumerate(zip(tokens, types))
        if int(token_type) in (3, 4)
    ]

    unk_id = metadata.get("tokenizer.ggml.unknown_token_id", 3)
    unk_token = tokens[int(unk_id)] if (unk_id is not None and 0 <= int(unk_id) < len(tokens)) else "<unk>"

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
        "normalizer": {
            "type": "Replace",
            "pattern": {"String": " "},
            "content": "\u2581",
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {},
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {
                    "type": "Replace",
                    "pattern": {"String": "\u2581"},
                    "content": " ",
                },
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": unk_token,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": {token: i for i, token in enumerate(tokens)},
            "merges": merges,
        },
    }

    ctx_len = int(metadata.get("gemma4.context_length") or 131072)
    tokenizer_config: dict = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": ctx_len,
        "clean_up_tokenization_spaces": False,
        "add_bos_token": bool(metadata.get("tokenizer.ggml.add_bos_token", True)),
        "add_eos_token": bool(metadata.get("tokenizer.ggml.add_eos_token", False)),
        "padding_side": "left",
        "added_tokens_decoder": {
            str(tok["id"]): {k: v for k, v in tok.items() if k != "id"}
            for tok in added
        },
        "additional_special_tokens": [tok["content"] for tok in added],
    }
    for role, key in (
        ("bos", "bos"),
        ("eos", "eos"),
        ("pad", "padding"),
        ("unk", "unknown"),
        ("mask", "mask"),
    ):
        token_id = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if token_id is not None and 0 <= int(token_id) < len(tokens):
            tokenizer_config[f"{role}_token"] = tokens[int(token_id)]
    if "<eos>" in tokens:
        tokenizer_config["eos_token"] = "<eos>"
    if "<turn|>" in tokens:
        tokenizer_config["eot_token"] = "<turn|>"
    if template := metadata.get("tokenizer.chat_template"):
        tokenizer_config["chat_template"] = template
    return tokenizer, tokenizer_config


def gemma4_generation_config(metadata: dict) -> dict:
    config: dict = {"eos_token_id": gemma4_eog_ids(metadata)}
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


def prepare_gemma4_metadata(model: str | Path) -> str | None:
    """Materialize cached HF config + BPE tokenizer for a local Gemma 4 GGUF."""
    path = Path(model)
    if not path.is_file():
        return None
    from .weight_utils import open_fast_gguf_reader

    paths = resolve_gguf_shards(path)
    readers = [open_fast_gguf_reader(shard, include_tokenizer_arrays=(i == 0)) for i, shard in enumerate(paths)]
    metadata = read_gguf_metadata(readers[0])
    if metadata.get("general.architecture") != "gemma4":
        return None

    fingerprint = repr(
        (
            _CACHE_VERSION,
            tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths),
        )
    )
    key = hashlib.sha256(fingerprint.encode()).hexdigest()
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    destination = root / "vllm-gguf-gemma4" / key
    if (destination / "complete.json").is_file():
        return str(destination)

    tensor_names: set[str] = set()
    tensor_shapes: dict[str, tuple[int, ...]] = {}
    rope_freqs_tensor = None
    for reader in readers:
        for t in reader.tensors:
            tensor_names.add(t.name)
            tensor_shapes[t.name] = tuple(int(d) for d in t.shape)
            if t.name == "rope_freqs.weight":
                rope_freqs_tensor = t

    config = gemma4_config_dict(
        metadata,
        tensor_names,
        tensor_shapes=tensor_shapes,
        rope_freqs_tensor=rope_freqs_tensor,
    )
    tokenizer, tokenizer_config = gemma4_tokenizer_dicts(metadata)
    generation = gemma4_generation_config(metadata)

    destination.parent.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock

    with FileLock(str(destination) + ".lock"):
        if (destination / "complete.json").is_file():
            return str(destination)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "config.json").write_text(
                json.dumps(config, indent=2), encoding="utf-8"
            )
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
