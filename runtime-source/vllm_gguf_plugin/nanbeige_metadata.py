# SPDX-License-Identifier: Apache-2.0
"""Standalone Nanbeige (Looped Transformer) metadata and tokenizer from GGUF."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import gguf
import numpy as np
from filelock import FileLock

from .qwen35_metadata import read_gguf_metadata, resolve_gguf_shards
from .yaqa_gguf import read_yaqa_profile

NANBEIGE_METADATA_VERSION = 1
ARCH = "nanbeige"

SAMPLING_KEYS = {
    "general.sampling.temp": "temperature",
    "general.sampling.top_k": "top_k",
    "general.sampling.top_p": "top_p",
    "general.sampling.min_p": "min_p",
    "general.sampling.penalty_repeat": "repetition_penalty",
}


def _first_scalar(val):
    return val[0] if isinstance(val, (list, tuple, np.ndarray)) else val


def nanbeige_config_dict(
    metadata: dict, tensor_names: set[str], *, yaqa: bool = False
) -> dict:
    if metadata.get("general.architecture") != ARCH:
        raise ValueError("Expected a nanbeige GGUF checkpoint")

    def required(name: str):
        key = f"{ARCH}.{name}"
        if key not in metadata:
            raise ValueError(f"Missing required GGUF metadata: {key}")
        return metadata[key]

    n_phys = int(_first_scalar(required("block_count")))
    n_loops = max(1, int(_first_scalar(metadata.get(f"{ARCH}.num_loops", 1))))
    skip_loop_final_norm = bool(
        _first_scalar(metadata.get(f"{ARCH}.skip_loop_final_norm", False))
    )
    hidden_size = int(_first_scalar(required("embedding_length")))
    num_heads = int(_first_scalar(required("attention.head_count")))
    num_kv_heads = int(_first_scalar(required("attention.head_count_kv")))
    head_dim = int(
        _first_scalar(
            metadata.get(f"{ARCH}.attention.key_length", hidden_size // num_heads)
        )
    )
    rope_theta = float(
        _first_scalar(metadata.get(f"{ARCH}.rope.freq_base", 10_000.0))
    )
    raw_vocab = metadata.get(f"{ARCH}.vocab_size")
    vocab_size = (
        int(_first_scalar(raw_vocab))
        if raw_vocab is not None
        else len(metadata["tokenizer.ggml.tokens"])
    )
    tie_word_embeddings = not any(t.startswith("output.") for t in tensor_names)

    return {
        "model_type": ARCH,
        "architectures": ["NanbeigeForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": int(_first_scalar(required("feed_forward_length"))),
        "num_physical_layers": n_phys,
        "num_loops": n_loops,
        "num_hidden_layers": n_phys * n_loops,
        "skip_loop_final_norm": skip_loop_final_norm,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": int(_first_scalar(required("context_length"))),
        "rms_norm_eps": float(_first_scalar(required("attention.layer_norm_rms_epsilon"))),
        "rope_theta": rope_theta,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": rope_theta,
        },
        # llama.cpp LLM_ARCH_NANBEIGE uses LLAMA_ROPE_TYPE_NORM (interleaved pairs).
        "rope_is_neox_style": False,
        "attention_bias": False,
        "tie_word_embeddings": tie_word_embeddings,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
        "gguf_yaqa_profile": bool(yaqa),
    }


def nanbeige_tokenizer_dicts(metadata: dict) -> tuple[dict, dict]:
    """Reconstruct exact HuggingFace tokenizer.json + tokenizer_config.json from GGUF SentencePiece BPE."""
    if metadata.get("tokenizer.ggml.model") != "llama":
        raise ValueError(
            f"Unsupported Nanbeige GGUF tokenizer model: {metadata.get('tokenizer.ggml.model')!r}"
        )
    tokens = list(metadata["tokenizer.ggml.tokens"])
    scores = list(metadata["tokenizer.ggml.scores"])
    types = list(metadata["tokenizer.ggml.token_type"])
    if not (len(tokens) == len(scores) == len(types)):
        raise ValueError("Nanbeige GGUF tokenizer arrays disagree in length")

    # Core SentencePiece BPE vocab: exclude unused PAD (type 5) and added control/user tokens (>2 with type 3/4).
    sp_entries = [
        (i, tok, float(sc), int(ty))
        for i, (tok, sc, ty) in enumerate(zip(tokens, scores, types))
        if int(ty) != 5 and (i <= 2 or int(ty) in (1, 6))
    ]
    vocab = {tok: i for i, tok, _sc, _ty in sp_entries}

    # Exact SentencePiece BPE merge table ordered by descending merge score.
    merges_raw = []
    for i, tok, sc, ty in sp_entries:
        if ty != 1 or len(tok) < 2:
            continue
        for split in range(1, len(tok)):
            left, right = tok[:split], tok[split:]
            if left in vocab and right in vocab:
                merges_raw.append((sc, i, left, right))
    merges_raw.sort(key=lambda item: (-item[0], item[1]))
    merges = [[left, right] for _sc, _i, left, right in merges_raw]

    added = []
    for i, (tok, ty) in enumerate(zip(tokens, types)):
        ty_int = int(ty)
        if ty_int == 3:
            added.append(
                {
                    "id": i,
                    "content": tok,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": i <= 2,
                    "special": True,
                }
            )
        elif ty_int == 4:
            added.append(
                {
                    "id": i,
                    "content": tok,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": True,
                    "special": False,
                }
            )

    bos_id = metadata.get("tokenizer.ggml.bos_token_id")
    eos_id = metadata.get("tokenizer.ggml.eos_token_id")
    unk_id = metadata.get("tokenizer.ggml.unknown_token_id", 0)
    pad_id = metadata.get("tokenizer.ggml.padding_token_id", unk_id)
    add_bos = bool(metadata.get("tokenizer.ggml.add_bos_token", True))
    add_eos = bool(metadata.get("tokenizer.ggml.add_eos_token", False))
    prepend_scheme = str(metadata.get("tokenizer.ggml.metaspace.prepend_scheme", "first"))
    if not bool(metadata.get("tokenizer.ggml.add_space_prefix", True)):
        prepend_scheme = "never"

    post_processor = None
    if add_bos and bos_id is not None:
        bos_tok = tokens[int(bos_id)]
        post_processor = {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": bos_tok, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": bos_tok, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": bos_tok, "type_id": 1}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {
                bos_tok: {"id": bos_tok, "ids": [int(bos_id)], "tokens": [bos_tok]}
            },
        }

    decoders = [
        {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ]
    if prepend_scheme != "never":
        decoders.append({"type": "Strip", "content": " ", "start": 1, "stop": 0})

    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": prepend_scheme,
            "split": False,
        },
        "post_processor": post_processor,
        "decoder": {"type": "Sequence", "decoders": decoders},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": tokens[int(unk_id)] if unk_id is not None else "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }

    tok_cfg = {
        "tokenizer_class": "LlamaTokenizer",
        "bos_token": tokens[int(bos_id)] if bos_id is not None else None,
        "eos_token": tokens[int(eos_id)] if eos_id is not None else None,
        "unk_token": tokens[int(unk_id)] if unk_id is not None else None,
        "pad_token": tokens[int(pad_id)] if pad_id is not None else None,
        "add_bos_token": add_bos,
        "add_eos_token": add_eos,
        "clean_up_tokenization_spaces": bool(
            metadata.get("tokenizer.ggml.clean_spaces", False)
        ),
        "legacy": False,
        "model_max_length": int(
            _first_scalar(metadata.get(f"{ARCH}.context_length", 524_288))
        ),
    }
    if template := metadata.get("tokenizer.chat_template"):
        tok_cfg["chat_template"] = template
    return tokenizer, tok_cfg


def nanbeige_generation_config(metadata: dict) -> dict:
    out: dict = {}
    for key, name in SAMPLING_KEYS.items():
        if key in metadata:
            v = _first_scalar(metadata[key])
            out[name] = int(v) if name == "top_k" else float(v)
    eos_id = metadata.get("tokenizer.ggml.eos_token_id")
    if eos_id is not None:
        out["eos_token_id"] = int(eos_id)
    pad_id = metadata.get("tokenizer.ggml.padding_token_id")
    if pad_id is not None:
        out["pad_token_id"] = int(pad_id)
    return out


def prepare_nanbeige_metadata(
    model: str | Path, cache_dir: str | Path | None = None
) -> str | None:
    """Create local HF metadata + tokenizer directory for a Nanbeige GGUF checkpoint."""
    shards = resolve_gguf_shards(model)
    fingerprint = repr(
        (
            NANBEIGE_METADATA_VERSION,
            [
                (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                for p in shards
            ],
        )
    )
    key = hashlib.sha256(fingerprint.encode()).hexdigest()[:24]
    root = Path(cache_dir or os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    destination = root / "kaillm" / "nanbeige-metadata" / key
    if (destination / "complete.json").is_file():
        return str(destination)

    from .weight_utils import open_fast_gguf_reader

    reader = open_fast_gguf_reader(shards[0], include_tokenizer_arrays=True)
    arch = reader.get_field("general.architecture")
    if arch is None or arch.contents() != ARCH:
        return None

    metadata = read_gguf_metadata(reader)
    profile = read_yaqa_profile(reader)
    has_profile = profile is not None
    tensor_names = {t.name for t in reader.tensors}
    if has_profile:
        tensor_names.update(profile["tensors"].keys())
    for shard in shards[1:]:
        shard_reader = open_fast_gguf_reader(shard)
        shard_profile = read_yaqa_profile(shard_reader)
        has_profile |= shard_profile is not None
        tensor_names.update(t.name for t in shard_reader.tensors)
        if shard_profile is not None:
            tensor_names.update(shard_profile["tensors"].keys())

    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock"):
        if (destination / "complete.json").is_file():
            return str(destination)
        config = nanbeige_config_dict(metadata, tensor_names, yaqa=has_profile)
        tokenizer, tok_cfg = nanbeige_tokenizer_dicts(metadata)
        gen_cfg = nanbeige_generation_config(metadata)
        tmp = Path(tempfile.mkdtemp(prefix=".nanbeige-", dir=destination.parent))
        try:
            (tmp / "config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (tmp / "tokenizer.json").write_text(
                json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8"
            )
            (tmp / "tokenizer_config.json").write_text(
                json.dumps(tok_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if gen_cfg:
                (tmp / "generation_config.json").write_text(
                    json.dumps(gen_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            (tmp / "complete.json").write_text(
                json.dumps(
                    {
                        "source": str(Path(model).resolve()),
                        "version": NANBEIGE_METADATA_VERSION,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp.replace(destination)
        except Exception:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)
            raise
    return str(destination)
