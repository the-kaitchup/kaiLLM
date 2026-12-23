# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from transformers import PretrainedConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from vllm.transformers_utils.config import HFConfigParser
from vllm.transformers_utils.config_parser_base import ConfigParserBase

from .gguf_utils import (
    check_gguf_file,
    is_gguf,
    is_remote_gguf,
    maybe_patch_hf_config_from_gguf,
    split_remote_gguf,
)
from .qwen35_metadata import (
    configure_qwen35_gguf_norm,
    prepare_qwen35_metadata,
)
from .qwen4_metadata import (
    configure_qwen4_gguf_norm,
    prepare_qwen4_metadata,
)


def _ensure_transformers_gguf_available() -> None:
    """Allow transformers' GGUF loader to work with kaiLLM's vendored gguf-reader (no .dist-info metadata).

    transformers>=5 checks `packaging.version.parse(gguf_version)` inside `is_gguf_available()`,
    which raises `InvalidVersion('N/A')` when `gguf` is imported from kaiLLM's vendored directory
    rather than a pip-installed wheel.
    """
    try:
        import gguf  # noqa: F401
        import transformers.utils.import_utils as iu
    except Exception:
        return
    try:
        if iu.is_gguf_available():
            return
    except Exception:
        pass

    def _always_available(min_version: str = "0.10.0") -> bool:
        return True

    iu.is_gguf_available = _always_available
    for mod_name in (
        "transformers.modeling_gguf_pytorch_utils",
        "transformers.integrations.ggml",
        "transformers.tokenization_utils_base",
        "transformers.configuration_utils",
    ):
        try:
            import sys
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "is_gguf_available"):
                setattr(mod, "is_gguf_available", _always_available)
        except Exception:
            pass


def _build_bpe_tokenizer_from_gguf(metadata: dict, ctx_len: int) -> tuple[dict, dict, dict]:
    """Synthesize HuggingFace PreTrainedTokenizerFast JSONs + generation_config from GGUF BPE metadata."""
    from .glm4_metadata import GLM4_PRETOKENIZER

    tokens = metadata.get("tokenizer.ggml.tokens") or []
    types = metadata.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    merges_raw = metadata.get("tokenizer.ggml.merges") or []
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
    tokenizer_config: dict = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": int(ctx_len),
        "clean_up_tokenization_spaces": False,
        "add_bos_token": bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
        "add_eos_token": bool(metadata.get("tokenizer.ggml.add_eos_token", False)),
        "added_tokens_decoder": {
            str(tok["id"]): {k: v for k, v in tok.items() if k != "id"}
            for tok in added
        },
        "additional_special_tokens": [tok["content"] for tok in added if tok["special"]],
    }
    gen_config: dict = {}
    for role, key in (("bos", "bos"), ("eos", "eos"), ("pad", "padding")):
        token_id = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if token_id is not None:
            tid = int(token_id)
            gen_config[f"{role}_token_id"] = tid
            if 0 <= tid < len(tokens):
                tokenizer_config[f"{role}_token"] = tokens[tid]
    if template := metadata.get("tokenizer.chat_template"):
        tokenizer_config["chat_template"] = template
    return tokenizer, tokenizer_config, gen_config


def _synthesize_fallback_gguf_config(p: Path) -> tuple[dict, dict, dict, dict] | None:
    """Synthesize HF config + BPE tokenizer for standard GGUF architectures unsupported by transformers' gguf_file loader."""
    import gguf as _gguf
    from .qwen35_metadata import read_gguf_metadata, resolve_gguf_shards

    paths = resolve_gguf_shards(p)
    readers = [_gguf.GGUFReader(shard) for shard in paths]
    md = read_gguf_metadata(readers[0])
    arch = str(md.get("general.architecture") or "").lower()
    if arch not in ("granite", "cohere2", "deepseek2"):
        return None
    tensor_names: set[str] = set()
    for r in readers:
        for t in r.tensors:
            tensor_names.add(t.name)

    def _g(suffix: str, default=None):
        return md.get(f"{arch}.{suffix}", default)

    tokens = md.get("tokenizer.ggml.tokens") or []
    vocab_size = int(_g("vocab_size") or len(tokens) or 0)
    hidden = int(_g("embedding_length"))
    inter = int(_g("feed_forward_length"))
    n_layers = int(_g("block_count"))
    n_heads = int(_g("attention.head_count"))
    n_kv = int(_g("attention.head_count_kv") or n_heads)
    ctx_len = int(_g("context_length") or 32768)
    rope_theta = float(_g("rope.freq_base") or 10000.0)
    tie = "output.weight" not in tensor_names
    bos_id = md.get("tokenizer.ggml.bos_token_id")
    eos_id = md.get("tokenizer.ggml.eos_token_id")
    pad_id = md.get("tokenizer.ggml.padding_token_id")

    common: dict = {
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "max_position_embeddings": ctx_len,
        "rope_theta": rope_theta,
        "vocab_size": vocab_size,
        "hidden_act": "silu",
        "tie_word_embeddings": tie,
        "use_cache": True,
        "torch_dtype": "bfloat16",
    }
    if bos_id is not None:
        common["bos_token_id"] = int(bos_id)
    if eos_id is not None:
        common["eos_token_id"] = int(eos_id)
    if pad_id is not None:
        common["pad_token_id"] = int(pad_id)

    if arch == "granite":
        cfg_dict = {
            **common,
            "architectures": ["GraniteForCausalLM"],
            "model_type": "granite",
            "rms_norm_eps": float(_g("attention.layer_norm_rms_epsilon") or 1e-5),
            "attention_multiplier": float(_g("attention.scale") or (1.0 / (hidden // n_heads) ** 0.5)),
            "embedding_multiplier": float(_g("embedding_scale") or 1.0),
            "logits_scaling": float(_g("logit_scale") or 1.0),
            "residual_multiplier": float(_g("residual_scale") or 1.0),
            "attention_bias": any(n.endswith(".attn_q.bias") for n in tensor_names),
            "mlp_bias": False,
        }
    elif arch == "cohere2":
        cfg_dict = {
            **common,
            "architectures": ["Cohere2ForCausalLM"],
            "model_type": "cohere2",
            "layer_norm_eps": float(_g("attention.layer_norm_epsilon") or 1e-5),
            "logit_scale": float(_g("logit_scale") or 0.25),
            "sliding_window": int(_g("attention.sliding_window") or 4096),
            "sliding_window_pattern": 4,
            "use_qk_norm": any(n.endswith(".attn_q_norm.weight") for n in tensor_names),
            "attention_bias": any(n.endswith(".attn_q.bias") for n in tensor_names),
        }
    else:  # deepseek2
        k_len = int(_g("attention.key_length") or 192)
        v_len = int(_g("attention.value_length") or 128)
        rope_dim = int(_g("rope.dimension_count") or 64)
        nope_dim = max(0, k_len - rope_dim)
        q_lora = _g("attention.q_lora_rank")
        kv_lora = int(_g("attention.kv_lora_rank") or 512)
        cfg_dict = {
            **common,
            "architectures": ["DeepseekV2ForCausalLM"],
            "model_type": "deepseek_v2",
            "rms_norm_eps": float(_g("attention.layer_norm_rms_epsilon") or 1e-6),
            "kv_lora_rank": kv_lora,
            "q_lora_rank": int(q_lora) if q_lora is not None else None,
            "qk_nope_head_dim": nope_dim,
            "qk_rope_head_dim": rope_dim,
            "v_head_dim": v_len,
            "n_routed_experts": int(_g("expert_count") or 64),
            "n_shared_experts": int(_g("expert_shared_count") or 2),
            "num_experts_per_tok": int(_g("expert_used_count") or 6),
            "moe_intermediate_size": int(_g("expert_feed_forward_length") or 1408),
            "first_k_dense_replace": int(_g("leading_dense_block_count") or 1),
            "routed_scaling_factor": float(_g("expert_weights_scale") or 1.0),
            "scoring_func": "softmax",
            "topk_method": "greedy",
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": False,
            "attention_bias": False,
        }
        scale_type = str(_g("rope.scaling.type") or "").lower()
        if scale_type == "yarn":
            cfg_dict["rope_parameters"] = {
                "rope_type": "yarn",
                "rope_theta": rope_theta,
                "factor": float(_g("rope.scaling.factor") or 40.0),
                "original_max_position_embeddings": int(_g("rope.scaling.original_context_length") or 4096),
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 0.707,
                "mscale_all_dim": 0.707,
            }
        else:
            cfg_dict["rope_parameters"] = {
                "rope_type": "default",
                "rope_theta": rope_theta,
            }

    tok_json, tok_cfg, gen_cfg = _build_bpe_tokenizer_from_gguf(md, ctx_len)
    return cfg_dict, tok_json, tok_cfg, gen_cfg


def prepare_generic_gguf_metadata(model: str | Path) -> str | None:
    """Materialize cached HF config + tokenizer directly from a standard standalone GGUF file.

    Enables one-click serving of standard GGUF architectures (Llama, Qwen2/3, Gemma2/3/4,
    Mistral, Phi3, Granite, Cohere2, DeepSeek2, etc.) even when only the `.gguf` file was
    downloaded (no adjacent config.json).
    """
    import hashlib
    import json
    import os
    import tempfile
    from filelock import FileLock

    p = Path(model)
    if not p.is_file() or (p.parent / "config.json").is_file():
        return None
    _ensure_transformers_gguf_available()
    fingerprint = repr(("generic-gguf-v5", str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns))
    key = hashlib.sha256(fingerprint.encode()).hexdigest()
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    destination = root / "vllm-gguf-generic" / key
    if (destination / "complete.json").is_file():
        return str(destination)

    cfg = None
    fallback = None
    try:
        from transformers import AutoConfig, AutoTokenizer

        cfg = AutoConfig.from_pretrained(str(p.parent), gguf_file=p.name)
    except Exception:
        fallback = _synthesize_fallback_gguf_config(p)
        if fallback is None:
            return None

    if cfg is not None:
        if not getattr(cfg, "architectures", None):
            mt = getattr(cfg, "model_type", None)
            if mt and mt in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
                cfg.architectures = [MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[mt]]
        try:
            cfg = maybe_patch_hf_config_from_gguf(str(p), cfg)
        except Exception:
            pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock"):
        if (destination / "complete.json").is_file():
            return str(destination)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            tmp_path = Path(tmp)
            if cfg is not None:
                cfg.save_pretrained(str(tmp_path))
                try:
                    tok = AutoTokenizer.from_pretrained(str(p.parent), gguf_file=p.name)
                    tok.save_pretrained(str(tmp_path))
                except Exception:
                    pass
            else:
                cfg_dict, tok_json, tok_cfg, gen_cfg = fallback
                (tmp_path / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
                (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
                (tmp_path / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")
                if gen_cfg:
                    (tmp_path / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")
            (tmp_path / "complete.json").write_text(
                json.dumps({"source": str(p.resolve()), "version": 4}),
                encoding="utf-8",
            )
            tmp_path.rename(destination)
    return str(destination)


class GGUFConfigParser(ConfigParserBase):
    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs,
    ) -> tuple[dict, PretrainedConfig]:
        original_model = model
        resolved_model = self._resolve_config_source(model)
        config_dict, config = HFConfigParser().parse(
            resolved_model,
            trust_remote_code=trust_remote_code,
            revision=revision,
            code_revision=code_revision,
            **kwargs,
        )
        if not is_gguf(original_model) and getattr(config, "dflash_config", None) is not None:
            # An HF draft checkpoint (DFlash / DSpine) next to a GGUF target inherits the target's config
            # format; it keeps its own architectures (the causal-LM mapping below would drop the draft head).
            return config_dict, config

        if config.model_type == "qwen3_moe" and "norm_topk_prob" not in config_dict:
            config_dict["norm_topk_prob"] = True
            config.update({"norm_topk_prob": True})

        if config.model_type == "lfm3":
            model_type = "Lfm3ForCausalLM"
        elif config.model_type == "hy_v4_flash":
            model_type = "HYV4FlashForCausalLM"
        elif config.model_type in ("deepseek_v41", "deepseek_v41_text"):
            model_type = "DeepseekV41ForCausalLM"
        elif config.model_type == "inkling2_loop":
            model_type = "Inkling2LoopForCausalLM"
        elif config.model_type == "nanbeige":
            model_type = "NanbeigeForCausalLM"
        elif config.model_type in ("muse_glimmer", "muse_glimmer_text"):
            model_type = "MuseGlimmerForCausalLM"
        elif config.model_type in ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"):
            # `qwen4_exp` is the multimodal metadata written when a projector sits
            # beside the checkpoint; a text-only checkpoint keeps `qwen4_exp_text`.
            model_type = (
                "Qwen4ExpForConditionalGeneration"
                if getattr(config, "vision_config", None) is not None
                else "Qwen4ExpForCausalLM"
            )
        elif config.model_type in ("qwen3_5_moe_text", "qwen3_5_moe"):
            model_type = "Qwen3_5MoeForCausalLM"
        elif config.model_type in ("gemma4_text", "gemma4"):
            model_type = "Gemma4ForCausalLM"
        elif config.model_type == "qwen4_exp_mtp":
            model_type = "Qwen4ExpMTP"
        elif config.model_type not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
            raise RuntimeError(f"Can't get gguf config for {config.model_type}.")
        else:
            model_type = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[config.model_type]
        config_dict["architectures"] = [model_type]
        config.update({"architectures": [model_type]})

        if is_gguf(original_model):
            config = maybe_patch_hf_config_from_gguf(str(original_model), config)

        if configure_qwen35_gguf_norm(config) or configure_qwen4_gguf_norm(config):
            text_dict = (
                config_dict.setdefault("text_config", {})
                if (config.get_text_config() is not config)
                else config_dict
            )
            text_dict["gguf_gdn_norm_dtype"] = (
                config.get_text_config().gguf_gdn_norm_dtype
            )
            text_dict["gguf_gdn_norm_impl"] = (
                config.get_text_config().gguf_gdn_norm_impl
            )

        return config_dict, config

    @staticmethod
    def _resolve_config_source(model: str | Path) -> str | Path:
        if check_gguf_file(model):
            arch = None
            try:
                from .serving_defaults import read_header

                arch = read_header(model, tensor_names=False)[0].get(
                    "general.architecture"
                )
            except Exception:
                arch = None

            if arch in (None, "qwen4exp", "qwen4moe", "qwen4"):
                if metadata_path := prepare_qwen4_metadata(model):
                    return metadata_path
            if arch in (None, "qwen35", "qwen35moe"):
                if metadata_path := prepare_qwen35_metadata(model):
                    return metadata_path
            if arch in (None, "gemma4"):
                from .gemma4_metadata import prepare_gemma4_metadata

                if metadata_path := prepare_gemma4_metadata(model):
                    return metadata_path
            if arch in (None, "glm4"):
                from .glm4_metadata import prepare_glm4_metadata

                if metadata_path := prepare_glm4_metadata(model):
                    return metadata_path
            if arch in (None, "lfm3"):
                from .lfm3_metadata import prepare_lfm3_metadata

                if metadata_path := prepare_lfm3_metadata(model):
                    return metadata_path
            if arch in (None, "hy_v4_flash"):
                from .hy4_metadata import prepare_hy4_metadata

                if metadata_path := prepare_hy4_metadata(model):
                    return metadata_path
            if arch in (None, "deepseek41"):
                from .deepseek41_metadata import prepare_deepseek41_metadata

                if metadata_path := prepare_deepseek41_metadata(model):
                    return metadata_path
            if arch in (None, "inkling2_loop", "inkling2"):
                from .inkling_metadata import prepare_inkling_metadata

                if metadata_path := prepare_inkling_metadata(model):
                    return metadata_path
            if arch in (None, "nanbeige"):
                from .nanbeige_metadata import prepare_nanbeige_metadata

                if metadata_path := prepare_nanbeige_metadata(model):
                    return metadata_path
            if arch in (None, "muse-glimmer"):
                from .muse_glimmer_metadata import prepare_muse_glimmer_metadata

                if metadata_path := prepare_muse_glimmer_metadata(model):
                    return metadata_path
            if generic_path := prepare_generic_gguf_metadata(model):
                return generic_path
            return Path(model).parent
        if is_remote_gguf(model):
            repo_id, _ = split_remote_gguf(model)
            return repo_id
        return model
