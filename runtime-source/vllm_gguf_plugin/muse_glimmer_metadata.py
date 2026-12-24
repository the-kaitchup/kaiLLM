# SPDX-License-Identifier: Apache-2.0
"""Standalone Muse-Glimmer metadata, config, and tokenizer reconstruction from GGUF."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import gguf
import numpy as np
from filelock import FileLock

from .inkling_metadata import GPT4O_REGEX
from .qwen35_metadata import read_gguf_metadata, resolve_gguf_shards
from .yaqa_gguf import read_yaqa_profile

MUSE_GLIMMER_METADATA_VERSION = 1
ARCH = "muse-glimmer"

SAMPLING_KEYS = {
    "general.sampling.temp": "temperature",
    "general.sampling.top_k": "top_k",
    "general.sampling.top_p": "top_p",
    "general.sampling.min_p": "min_p",
    "general.sampling.penalty_repeat": "repetition_penalty",
}


def _first_scalar(val):
    return val[0] if isinstance(val, (list, tuple, np.ndarray)) else val


def _read_qk_scale_factor(reader: gguf.GGUFReader, default: float = 3.87) -> float:
    """Recover qk_scale_factor from synthesized blk.0.attn_q_norm.weight when present."""
    for tensor in reader.tensors:
        if tensor.name == "blk.0.attn_q_norm.weight":
            arr = np.asarray(tensor.data)
            if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
                vals = arr.view(np.float32).ravel()
                if vals.size > 0 and np.isfinite(vals[0]) and float(vals[0]) > 0.0:
                    return round(float(vals[0]), 6)
            elif tensor.tensor_type == gguf.GGMLQuantizationType.F16:
                vals = arr.view(np.float16).astype(np.float32).ravel()
                if vals.size > 0 and np.isfinite(vals[0]) and float(vals[0]) > 0.0:
                    return round(float(vals[0]), 4)
            break
    return default


def muse_glimmer_config_dict(
    metadata: dict,
    tensor_names: set[str],
    *,
    yaqa: bool = False,
    qk_scale_factor: float = 3.87,
    vocab_size_hint: int | None = None,
) -> dict:
    if metadata.get("general.architecture") != ARCH:
        raise ValueError("Expected a muse-glimmer GGUF checkpoint")

    def required(name: str):
        key = f"{ARCH}.{name}"
        if key not in metadata:
            raise ValueError(f"Missing required GGUF metadata: {key}")
        return metadata[key]

    n_layers = int(_first_scalar(required("block_count")))
    hidden_size = int(_first_scalar(required("embedding_length")))
    num_heads = int(_first_scalar(required("attention.head_count")))
    num_kv_heads = int(_first_scalar(required("attention.head_count_kv")))
    head_dim = int(
        _first_scalar(
            metadata.get(f"{ARCH}.attention.key_length", hidden_size // num_heads)
        )
    )
    rope_theta = float(
        _first_scalar(metadata.get(f"{ARCH}.rope.freq_base", 500_000.0))
    )
    sliding_window = int(
        _first_scalar(metadata.get(f"{ARCH}.attention.sliding_window", 2048))
    )

    raw_pattern = metadata.get(f"{ARCH}.attention.sliding_window_pattern")
    if isinstance(raw_pattern, (list, tuple, np.ndarray)) and len(raw_pattern) == n_layers:
        is_swa = [bool(x) for x in raw_pattern]
    else:
        # Default 3:1 SWA:Full iRoPE pattern (full/NoPE every 4th layer: 3, 7, ..., 51)
        is_swa = [(i % 4 != 3) for i in range(n_layers)]

    layer_types = ["sliding_attention" if swa else "full_attention" for swa in is_swa]
    layer_rope_theta = [rope_theta if swa else 0 for swa in is_swa]

    raw_vocab = metadata.get(f"{ARCH}.vocab_size")
    if raw_vocab is not None:
        vocab_size = int(_first_scalar(raw_vocab))
    elif "tokenizer.ggml.tokens" in metadata:
        vocab_size = len(metadata["tokenizer.ggml.tokens"])
    elif vocab_size_hint is not None and int(vocab_size_hint) > 0:
        vocab_size = int(vocab_size_hint)
    else:
        raise ValueError(
            f"Missing vocab size metadata ({ARCH}.vocab_size / tokenizer.ggml.tokens)"
        )
    tie_word_embeddings = not any(t.startswith("output.") for t in tensor_names)
    output_multiplier = float(
        _first_scalar(metadata.get(f"{ARCH}.logit_scale", 1.0 / (26.0 ** 0.5)))
    )
    softcap_raw = metadata.get(f"{ARCH}.final_logit_softcapping")
    final_logit_softcapping = (
        float(_first_scalar(softcap_raw)) if softcap_raw is not None else None
    )

    bos_id = metadata.get("tokenizer.ggml.bos_token_id")
    eos_id = metadata.get("tokenizer.ggml.eos_token_id")
    pad_id = metadata.get("tokenizer.ggml.padding_token_id")

    return {
        "model_type": "muse_glimmer_text",
        "architectures": ["MuseGlimmerForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": int(_first_scalar(required("feed_forward_length"))),
        "num_hidden_layers": n_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "hidden_activation": "silu",
        "max_position_embeddings": int(_first_scalar(required("context_length"))),
        "rms_norm_eps": float(
            _first_scalar(required("attention.layer_norm_rms_epsilon"))
        ),
        "post_norm_eps": 1e-8,
        "qk_scale_factor": float(qk_scale_factor),
        "output_multiplier": output_multiplier,
        "final_logit_softcapping": final_logit_softcapping,
        "sliding_window": sliding_window,
        "layer_types": layer_types,
        "layer_rope_theta": layer_rope_theta,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": rope_theta,
        },
        # llama.cpp LLM_ARCH_MUSE_GLIMMER uses LLAMA_ROPE_TYPE_NORM (interleaved pairs).
        "rope_is_neox_style": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": tie_word_embeddings,
        "bos_token_id": int(_first_scalar(bos_id)) if bos_id is not None else 200000,
        "eos_token_id": int(_first_scalar(eos_id)) if eos_id is not None else 200001,
        "pad_token_id": int(_first_scalar(pad_id)) if pad_id is not None else 200018,
        "gguf_yaqa_profile": bool(yaqa),
    }


def muse_glimmer_tokenizer_dicts(md: dict) -> tuple[dict, dict]:
    """Reconstruct exact HuggingFace tokenizer.json + tokenizer_config.json from Muse-Glimmer GGUF."""
    if md.get("tokenizer.ggml.model") != "gpt2":
        raise ValueError(
            f"Unsupported Muse-Glimmer GGUF tokenizer model: {md.get('tokenizer.ggml.model')!r}"
        )
    tokens = list(md["tokenizer.ggml.tokens"])
    types = list(md["tokenizer.ggml.token_type"])
    merges = list(md["tokenizer.ggml.merges"])

    added = [
        {
            "id": i,
            "content": t,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": int(ty) == 3,
        }
        for i, (t, ty) in enumerate(zip(tokens, types))
        if int(ty) in (3, 4)
    ]
    vocab = {
        t: i
        for i, (t, ty) in enumerate(zip(tokens, types))
        if int(ty) not in (3, 4)
    }

    bos = md.get("tokenizer.ggml.bos_token_id")
    eos = md.get("tokenizer.ggml.eos_token_id")
    pad = md.get("tokenizer.ggml.padding_token_id")
    add_bos = bool(md.get("tokenizer.ggml.add_bos_token", True))

    post_processor = None
    if add_bos and bos is not None:
        bos_idx = int(_first_scalar(bos))
        bos_tok = tokens[bos_idx]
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
                bos_tok: {"id": bos_tok, "ids": [bos_idx], "tokens": [bos_tok]}
            },
        }

    tok = {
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
                    "pattern": {"Regex": GPT4O_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": post_processor,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": [m.split(" ", 1) for m in merges],
        },
    }

    cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": int(_first_scalar(md.get(f"{ARCH}.context_length", 1 << 20))),
        "add_bos_token": add_bos,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "bos_token": tokens[int(_first_scalar(bos))] if bos is not None else None,
        "eos_token": tokens[int(_first_scalar(eos))] if eos is not None else None,
        "pad_token": tokens[int(_first_scalar(pad))] if pad is not None else None,
    }
    if md.get("tokenizer.chat_template"):
        cfg["chat_template"] = md["tokenizer.chat_template"]
    return tok, cfg


def muse_glimmer_generation_config(md: dict) -> dict:
    out: dict = {}
    for key, name in SAMPLING_KEYS.items():
        if key in md:
            v = _first_scalar(md[key])
            out[name] = int(v) if name == "top_k" else float(v)
    eos_ids = []
    for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"):
        if k in md and md[k] is not None:
            eid = int(_first_scalar(md[k]))
            if eid not in eos_ids:
                eos_ids.append(eid)
    if eos_ids:
        out["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
    if "tokenizer.ggml.bos_token_id" in md and md["tokenizer.ggml.bos_token_id"] is not None:
        out["bos_token_id"] = int(_first_scalar(md["tokenizer.ggml.bos_token_id"]))
    return out


def prepare_muse_glimmer_metadata(
    model: str | Path, cache_dir: str | Path | None = None
) -> Path | None:
    """Write standalone HF config + tokenizer cache directory for a Muse-Glimmer GGUF."""
    from .weight_utils import open_fast_gguf_reader

    shards = resolve_gguf_shards(model)
    readers = [open_fast_gguf_reader(p, include_tokenizer_arrays=(i == 0)) for i, p in enumerate(shards)]
    md = read_gguf_metadata(readers[0])
    if md.get("general.architecture") != ARCH:
        return None

    tensor_names: set[str] = set()
    has_profile = False
    for reader in readers:
        profile = read_yaqa_profile(reader)
        if profile is not None:
            has_profile = True
            tensor_names.update(profile["tensors"].keys())
        tensor_names.update(t.name for t in reader.tensors)

    vocab_hint = None
    for reader in readers:
        for t in reader.tensors:
            if t.name == "token_embd.weight" and len(getattr(t, "shape", ())) >= 2:
                vocab_hint = int(t.shape[1])
                break
        if vocab_hint is not None:
            break
    qk_scale_factor = _read_qk_scale_factor(readers[0])
    key = hashlib.sha256(
        json.dumps(
            [
                str(Path(shards[0]).resolve()),
                [os.path.getsize(s) for s in shards],
                MUSE_GLIMMER_METADATA_VERSION,
                has_profile,
                qk_scale_factor,
            ]
        ).encode()
    ).hexdigest()[:20]
    root = (
        Path(cache_dir or os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "kaillm"
        / "muse-glimmer-metadata"
        / key
    )
    with FileLock(str(root) + ".lock"):
        if (root / "config.json").is_file():
            return root
        root.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".muse-glimmer-", dir=root.parent))
        config = muse_glimmer_config_dict(
            md,
            tensor_names,
            yaqa=has_profile,
            qk_scale_factor=qk_scale_factor,
            vocab_size_hint=vocab_hint,
        )
        tok, tok_cfg = muse_glimmer_tokenizer_dicts(md)
        gen_cfg = muse_glimmer_generation_config(md)
        (tmp / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (tmp / "tokenizer.json").write_text(
            json.dumps(tok, ensure_ascii=False), encoding="utf-8"
        )
        (tmp / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if gen_cfg:
            (tmp / "generation_config.json").write_text(
                json.dumps(gen_cfg, indent=2), encoding="utf-8"
            )
        tmp.replace(root)
    return root
