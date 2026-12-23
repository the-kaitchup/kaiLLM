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


def prepare_generic_gguf_metadata(model: str | Path) -> str | None:
    """Materialize cached HF config + tokenizer directly from a standard standalone GGUF file.

    Enables one-click serving of standard GGUF architectures (Llama, Qwen2/3, Gemma2/3/4,
    Mistral, Phi3, DeepSeek2, etc.) even when only the `.gguf` file was downloaded (no adjacent config.json).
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
    fingerprint = repr(("generic-gguf-v3", str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns))
    key = hashlib.sha256(fingerprint.encode()).hexdigest()
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    destination = root / "vllm-gguf-generic" / key
    if (destination / "complete.json").is_file():
        return str(destination)
    try:
        from transformers import AutoConfig, AutoTokenizer

        cfg = AutoConfig.from_pretrained(str(p.parent), gguf_file=p.name)
    except Exception:
        return None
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
            cfg.save_pretrained(str(tmp_path))
            try:
                tok = AutoTokenizer.from_pretrained(str(p.parent), gguf_file=p.name)
                tok.save_pretrained(str(tmp_path))
            except Exception:
                pass
            (tmp_path / "complete.json").write_text(
                json.dumps({"source": str(p.resolve()), "version": 2}),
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
