# SPDX-License-Identifier: Apache-2.0
"""Model-family serving defaults read from the GGUF header (no tensor data is read).

The launcher applies these only to settings the user did not pass explicitly:

* LFM3 GGUFs, and references that are not local files: the qualified LFM3
  tokenizer and the catalog profile, unchanged.
* Qwen3.5-architecture GGUFs (``qwen35``: Qwen3.5, Qwen3.8): the tokenizer, HF
  config and generation settings come from the GGUF itself (the plugin's
  path-only metadata, token-identical to the published tokenizer); the
  LFM3-sized memory plans (Q6 f16 representation, shared BF16 prefill cache)
  are disabled, as in the qualified Qwen3.8 27B runs; when the GGUF carries
  MTP (nextn) layers, MTP speculative decoding is the default, otherwise
  speculation is off unless requested (--spec-tokens selects n-gram drafts).
"""

import json
import os
import re
import struct
from pathlib import Path

LFM3_TOKENIZER = "LiquidAI/LFM3-1.7B"
QWEN35_ENVIRONMENT = {
    "VLLM_GGUF_Q6_PRECISION": "none",
    "VLLM_GGUF_BODY_PREFILL_CACHE": "none",
}

_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
            10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
_SPLIT = re.compile(r"^(?P<stem>.*)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


class _Reader:
    def __init__(self, stream):
        self.stream = stream

    def unpack(self, fmt):
        size = struct.calcsize("<" + fmt)
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("Truncated GGUF header")
        return struct.unpack("<" + fmt, data)[0]

    def string(self):
        return self.stream.read(self.unpack("Q")).decode("utf-8", "replace")

    def skip_string(self):
        self.stream.seek(self.unpack("Q"), 1)

    def value(self, kind):
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            item, count = self.unpack("I"), self.unpack("Q")
            if item == _STRING:
                for _ in range(count):
                    self.skip_string()
            elif item in _SCALARS:
                self.stream.seek(count * struct.calcsize("<" + _SCALARS[item]), 1)
            else:
                raise ValueError("Unsupported GGUF array type")
            return None
        if kind not in _SCALARS:
            raise ValueError("Unsupported GGUF value type")
        return self.unpack(_SCALARS[kind])


def read_header(path, tensor_names=True):
    """Return ({key: scalar or string}, [tensor names]) from a GGUF v2/v3 header."""
    with open(path, "rb", buffering=1 << 20) as stream:
        reader = _Reader(stream)
        if stream.read(4) != b"GGUF" or reader.unpack("I") not in (2, 3):
            raise ValueError("Not a GGUF v2/v3 file")
        tensors, count = reader.unpack("Q"), reader.unpack("Q")
        metadata = {}
        for _ in range(count):
            key = reader.string()
            value = reader.value(reader.unpack("I"))
            if value is not None:
                metadata[key] = value
        names = []
        if tensor_names:
            for _ in range(tensors):
                names.append(reader.string())
                dims = reader.unpack("I")
                stream.seek(8 * dims + 4 + 8, 1)
        return metadata, names


def _shards(path):
    match = _SPLIT.match(path.name)
    if match is None:
        return [path]
    count = int(match["count"])
    return [path.with_name(f"{match['stem']}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


_STANDARD_GGUF_ARCHITECTURES = frozenset({
    "llama",
    "mistral",
    "mistral3",
    "qwen2",
    "qwen2moe",
    "qwen3",
    "qwen3moe",
    "gemma",
    "gemma2",
    "gemma3",
    "glm4",
    "glm4moe",
    "phi3",
    "starcoder2",
    "deepseek2",
    "olmo2",
    "olmoe",
    "cohere",
    "cohere2",
    "command-r",
    "granite",
    "internlm2",
    "minimax-m2",
    "lfm2",
    "gpt-oss",
    "gptoss",
    "gpt2",
    "nemotron",
    "falcon",
    "bloom",
    "stablelm",
})

_DEDICATED_GGUF_ARCHITECTURES = frozenset({
    "lfm3",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "hy_v4_flash",
    "deepseek41",
    "inkling2_loop",
    "inkling2",
    "nanbeige",
    "gemma4",
    "muse-glimmer",
})


_RECURRENT_HYBRID_ARCHS = frozenset({
    "lfm2",
    "lfm3",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "nemotron",
    "inkling2_loop",
    "inkling2",
})

_VLLM_NATIVE_QUANT_METHODS = frozenset({
    "compressed-tensors",
    "fp8",
    "awq",
    "awq_marlin",
    "gptq",
    "gptq_marlin",
    "marlin",
    "modelopt",
    "modelopt_fp4",
    "mxfp4",
    "fp_quant",
    "bitsandbytes",
    "fbgemm_fp8",
    "quark",
    "torchao",
    "auto-round",
    "smoothquant",
})

_HF_MODEL_TYPE_TO_ARCH = {
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3moe",
    "qwen2": "qwen2",
    "qwen2_moe": "qwen2moe",
    "llama": "llama",
    "mistral": "mistral",
    "mistral3": "mistral3",
    "phi3": "phi3",
    "glm4": "glm4",
    "glm4_moe": "glm4moe",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "granite": "granite",
    "cohere2": "cohere2",
    "cohere": "command-r",
    "internlm2": "internlm2",
    "olmo2": "olmo2",
    "olmoe": "olmoe",
    "qwen3_5": "qwen35",
    "qwen3_5_text": "qwen35",
    "qwen4_exp": "qwen4exp",
    "qwen4_moe": "qwen4exp",
    "muse_glimmer": "muse-glimmer",
    "muse_glimmer_text": "muse-glimmer",
}


def inspect_hf_safetensors_dir(path: Path) -> dict | None:
    """Detect a standard or vLLM-native quantized HF safetensors directory.

    Matches `compressed-tensors` (W4A16/W8A8/NVFP4/MXFP4), `fp8`, `awq`,
    `gptq`/Marlin, `modelopt` NVFP4, and unquantized BF16/FP16 safetensors
    directories (excluding Humming and EXL3 directories handled separately).
    """
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        return None
    has_sf = (path / "model.safetensors.index.json").is_file() or any(
        p.name.lower().endswith(".safetensors") and not p.name.lower().startswith("cal_trace")
        for p in path.iterdir()
        if p.is_file()
    )
    if not has_sf:
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    qcfg = cfg.get("quantization_config") or {}
    qm = str(qcfg.get("quant_method") or "").strip().lower() if isinstance(qcfg, dict) else ""
    if qm in ("humming", "exl3") or "exl3_dense" in (qcfg if isinstance(qcfg, dict) else {}):
        return None
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = str(text_cfg.get("model_type") or cfg.get("model_type") or "").strip().lower()
    arch = _HF_MODEL_TYPE_TO_ARCH.get(model_type, model_type or "hf")
    is_vl = "vision_config" in cfg and isinstance(cfg.get("text_config"), dict)
    return {
        "architecture": arch,
        "format": "hf",
        "hf_native": True,
        "hf_quant_method": qm or "bf16",
        "humming": False,
        "exl3": False,
        "mtp_layers": 0,
        "speculation": "none",
        "tokenizer": None,
        "environment": {},
        "itq": False,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "enable_prefix_caching": arch not in _RECURRENT_HYBRID_ARCHS,
        "language_model_only": is_vl,
    }


def inspect(model):
    """Validate a local GGUF, Humming, EXL3, or native HF safetensors target and derive serving defaults."""
    result = {"architecture": None, "format": "gguf", "humming": False,
              "mtp_layers": 0, "speculation": "ngram",
              "tokenizer": LFM3_TOKENIZER, "environment": {}, "itq": False}
    path = Path(str(model)).expanduser()
    if path.is_dir():
        from .act_quant import inspect_humming_dir

        humming_family = inspect_humming_dir(path)
        if humming_family is not None:
            return humming_family
        from .exl3.format import inspect_exl3_dir

        exl3_family = inspect_exl3_dir(path)
        if exl3_family is not None:
            return exl3_family
        hf_family = inspect_hf_safetensors_dir(path)
        if hf_family is not None:
            return hf_family
        return result
    if not path.is_file():
        return result
    metadata, names = read_header(path)
    architecture = metadata.get("general.architecture")
    if architecture is None:
        raise ValueError(f"{path.name} is missing the GGUF general.architecture field")
    if architecture == "inkling2" and "inkling2.num_loops" not in metadata:
        raise ValueError(f"{path.name} uses an unsupported Inkling GGUF layout. "
                         "Choose a fixed-loop Inkling 2 Mini GGUF.")
    if architecture not in _DEDICATED_GGUF_ARCHITECTURES and architecture not in _STANDARD_GGUF_ARCHITECTURES:
        raise ValueError(f"{path.name} declares unsupported GGUF architecture {architecture!r}. "
                         "Supported targets are LFM3, Qwen3.5/Qwen3.8, Qwen4, Hy4 Flash, DeepSeek-V4.1, "
                         "fixed-loop Inkling 2 Mini, Nanbeige, Gemma 4, Muse-Glimmer, and standard GGUF "
                         "architectures (Llama, Qwen2/3, Gemma2/3, Mistral, Phi3, GLM4, DeepSeek2).")
    for shard in _shards(path)[1:]:
        if shard.is_file():
            names += read_header(shard)[1]
    result["architecture"] = architecture
    if architecture in _STANDARD_GGUF_ARCHITECTURES:
        result["speculation"] = "none"
        result["tokenizer"] = None
        result["itq"] = any(name.startswith("itq.table.") for name in names)
        result["environment"] = dict(QWEN35_ENVIRONMENT)
        result["cudagraph_mode"] = "FULL_DECODE_ONLY"
        if architecture not in _RECURRENT_HYBRID_ARCHS:
            result["enable_prefix_caching"] = True
        tpl = metadata.get("tokenizer.chat_template")
        tpl_str = tpl if isinstance(tpl, str) else ""
        model_name_low = str(metadata.get("general.name") or "").lower()
        if "[TOOL_CALLS]" in tpl_str or (architecture == "llama" and "mistral" in model_name_low):
            result["mistral_tool_template"] = True
        if architecture == "llama":
            if result.get("mistral_tool_template"):
                result["tool_parser_override"] = "mistral"
            elif "<|python_tag|>" in tpl_str:
                result["tool_parser_override"] = "llama3_json"
            else:
                # Llama3JsonToolParser requires '<|python_tag|>' in the tokenizer and
                # raises TypeError during vLLM startup otherwise (e.g. non-Llama3 models
                # that export general.architecture='llama').
                result["tool_parser_override"] = False
        return result
    if architecture in ("qwen35", "qwen35moe"):
        layers = int(metadata.get(f"{architecture}.nextn_predict_layers", 0) or 0)
        result["mtp_layers"] = layers if any(".nextn." in name for name in names) else 0
        result["speculation"] = "mtp" if result["mtp_layers"] else "none"
        result["itq"] = any(name.startswith("itq.table.") for name in names)   # kaiPTQ (ITQ trellis) checkpoint
        result["tokenizer"] = None
        result["environment"] = dict(QWEN35_ENVIRONMENT)
        if os.getenv("KAILLM_BENCHMARK_GRAPH_DIR"):
            result["environment"].update(KAILLM_QWEN35_FULL_GRAPHS="1", KAILLM_GDN_SINGLE_SLOT="0", KAILLM_GDN_DEFERRED="0")
    elif architecture == "qwen4exp":
        layers = int(metadata.get("qwen4exp.nextn_predict_layers", 0) or 0)
        result["mtp_layers"] = layers if any(".nextn." in name for name in names) else 0
        result["speculation"] = "mtp" if result["mtp_layers"] else "none"
        result["itq"] = any(name.startswith("itq.table.") for name in names)
        result["tokenizer"] = None
        result["environment"] = dict(QWEN35_ENVIRONMENT)
        full = os.getenv("KAILLM_QWEN4_FULL_GRAPHS") == "1" or bool(os.getenv("KAILLM_BENCHMARK_GRAPH_DIR"))
        result["cudagraph_mode"] = "FULL" if full else os.getenv("KAILLM_QWEN4_CUDAGRAPH_MODE", "FULL_DECODE_ONLY")
        if full:
            result["environment"]["KAILLM_QWEN4_FULL_GRAPHS"] = "1"
    elif architecture == "hy_v4_flash":
        full = os.getenv("KAILLM_HY4_FULL_GRAPHS") == "1" or bool(os.getenv("KAILLM_BENCHMARK_GRAPH_DIR"))
        result.update(speculation="none", tokenizer=None, eager=not full)
        if full:
            result.update(cudagraph_mode="FULL", environment={"KAILLM_HY4_FULL_GRAPHS": "1"})
    elif architecture == "gemma4":
        result["speculation"] = "none"
        result["tokenizer"] = None
        result["itq"] = any(name.startswith("itq.table.") for name in names)
        result["environment"] = dict(QWEN35_ENVIRONMENT)
        result["cudagraph_mode"] = "FULL_DECODE_ONLY"
    elif architecture == "deepseek41":
        result["speculation"] = "none"
        result["tokenizer"] = None
        result["itq"] = any(name.startswith("itq.table.") for name in names) or ("yaqa.manifest" in metadata)
        result["enable_prefix_caching"] = True
        result["max_num_batched_tokens"] = 8192
        # Keep original untouched BF16 token_embd.weight pinned on CPU by default (excluded from GPU VRAM).
        result["environment"] = {**QWEN35_ENVIRONMENT, "KAILLM_HOST_EMBEDDING": "1"}
        full = os.getenv("KAILLM_DEEPSEEK41_FULL_GRAPHS") == "1" or bool(os.getenv("KAILLM_BENCHMARK_GRAPH_DIR"))
        result["cudagraph_mode"] = "FULL" if full else os.getenv("KAILLM_DEEPSEEK41_CUDAGRAPH_MODE", "FULL_DECODE_ONLY")
        if full:
            result["environment"]["KAILLM_DEEPSEEK41_FULL_GRAPHS"] = "1"
    elif architecture in ("inkling2_loop", "inkling2"):
        # Enable the mixed-shape graph backend when a full prefill graph is requested.
        result["speculation"] = "none"
        result["tokenizer"] = None
        full = os.getenv("KAILLM_INKLING_FULL_GRAPHS") == "1" or bool(os.getenv("KAILLM_BENCHMARK_GRAPH_DIR"))
        result["cudagraph_mode"] = "FULL" if full else "FULL_DECODE_ONLY"
        if full:
            result["environment"] = {"KAILLM_INKLING_FULL_GRAPHS": "1"}
        result["itq"] = any(name.startswith("itq.table.") for name in names)
    elif architecture == "nanbeige":
        result["speculation"] = "none"
        result["tokenizer"] = None
        result["itq"] = any(name.startswith("itq.table.") for name in names)
        result["environment"] = {**QWEN35_ENVIRONMENT, "OMP_NUM_THREADS": "1"}
        full = os.getenv("KAILLM_NANBEIGE_FULL_GRAPHS") == "1" or bool(os.getenv("KAILLM_BENCHMARK_GRAPH_DIR"))
        result["cudagraph_mode"] = "FULL" if full else os.getenv("KAILLM_NANBEIGE_CUDAGRAPH_MODE", "FULL_DECODE_ONLY")
    elif architecture == "muse-glimmer":
        result["speculation"] = "none"
        result["tokenizer"] = None
        result["itq"] = any(name.startswith("itq.table.") for name in names) or ("yaqa.manifest" in metadata)
        result["enable_prefix_caching"] = True
        result["max_num_batched_tokens"] = 8192
        requested_backend = os.getenv("VLLM_GGUF_BACKEND", "").strip().lower()
        result["environment"] = {
            **QWEN35_ENVIRONMENT,
            "VLLM_GGUF_BACKEND": requested_backend or "auto",
            "KAILLM_KV_GROUPS": os.getenv("KAILLM_KV_GROUPS", "auto"),
        }
        full = os.getenv("KAILLM_MUSE_GLIMMER_FULL_GRAPHS") == "1" or bool(os.getenv("KAILLM_BENCHMARK_GRAPH_DIR"))
        result["cudagraph_mode"] = "FULL" if full else os.getenv("KAILLM_MUSE_GLIMMER_CUDAGRAPH_MODE", "FULL_DECODE_ONLY")
        if full:
            result["environment"]["KAILLM_MUSE_GLIMMER_FULL_GRAPHS"] = "1"
    return result
