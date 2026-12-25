# SPDX-License-Identifier: Apache-2.0

import os
from functools import wraps
from pathlib import Path

import vllm.engine.arg_utils as arg_utils_module
import vllm.transformers_utils.config as config_module
from vllm.config.load import LoadConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.model_loader import (
    _LOAD_FORMAT_TO_MODEL_LOADER,
    get_model_loader,
    register_model_loader,
)
from vllm.transformers_utils.config import get_config_parser, register_config_parser

from .config_parser import GGUFConfigParser
from .gguf_utils import check_gguf_file, is_gguf, is_remote_gguf, split_remote_gguf
from .loader import GGUFModelLoader
from .quantization import DiffusionGGUFConfig, GGUFConfig
from .qwen35_metadata import (
    configure_qwen35_gguf_norm,
    prepare_qwen35_metadata,
)
from .qwen4_metadata import (
    configure_qwen4_gguf_norm,
    prepare_qwen4_metadata,
)
from .weights_adapter.diffusion.integration import _patch_diffusers_loader

OOTGGUFConfig = GGUFConfig
OOTGGUFModelLoader = GGUFModelLoader


def _is_gguf_reference(model: str | None) -> bool:
    if not model:
        return False
    return model.endswith(".gguf") or is_remote_gguf(model) or is_gguf(model)


def _get_gguf_config_source(
    model: str,
    tokenizer: str | None,
    hf_config_path: str | None,
) -> str:
    if hf_config_path is not None:
        return hf_config_path
    if tokenizer is not None and not _is_gguf_reference(tokenizer):
        return tokenizer
    if is_remote_gguf(model):
        repo_id, _ = split_remote_gguf(model)
        return repo_id
    if check_gguf_file(model):
        return str(Path(model).parent)
    return model


def _patch_engine_args() -> None:
    if getattr(EngineArgs, "_gguf_create_model_config_patched", False):
        return

    original_create_model_config = EngineArgs.create_model_config

    @wraps(original_create_model_config)
    def create_model_config(self, *args, **kwargs):
        if not _is_gguf_reference(self.model) and self.model:
            q4_ext_matched = False
            try:
                from .qwen4_formats.loader import detect_qwen4_ext_format

                if detect_qwen4_ext_format(self.model) is not None:
                    q4_ext_matched = True
                    if self.load_format in ("auto", "qwen4_ext"):
                        self.load_format = "qwen4_ext"
            except Exception:
                pass
            if not q4_ext_matched:
                try:
                    from .glimmer_formats.readers import detect_glimmer_ext_format

                    if detect_glimmer_ext_format(self.model) is not None:
                        if self.quantization in (None, "glimmer_ext"):
                            self.quantization = "glimmer_ext"
                        if self.load_format in ("auto", "glimmer_ext"):
                            self.load_format = "glimmer_ext"
                except Exception:
                    pass
            try:
                from .exl3.format import is_exl3_dir

                if is_exl3_dir(self.model):
                    if self.quantization in (None, "exl3"):
                        self.quantization = "exl3"
                    if self.load_format in ("auto", "exl3"):
                        self.load_format = "exl3"
            except Exception:
                pass
        if _is_gguf_reference(self.model):
            gguf_model = self.model
            metadata_path = None
            metadata_family = "Qwen3.5"
            if check_gguf_file(gguf_model):
                from .native.policy import configure_engine_args

                configure_engine_args(self, gguf_model)
                arch = None
                try:
                    from .serving_defaults import read_header

                    arch = read_header(gguf_model, tensor_names=False)[0].get(
                        "general.architecture"
                    )
                except Exception:
                    arch = None

                if arch in (None, "qwen4exp", "qwen4moe", "qwen4"):
                    metadata_path = prepare_qwen4_metadata(gguf_model)
                    metadata_family = "Qwen4"
                if metadata_path is None and arch in (None, "qwen35", "qwen35moe"):
                    metadata_path = prepare_qwen35_metadata(gguf_model)
                    metadata_family = "Qwen3.5"
                if metadata_path is None and arch in (None, "gemma4"):
                    from .gemma4_metadata import prepare_gemma4_metadata

                    metadata_path = prepare_gemma4_metadata(gguf_model)
                    metadata_family = "Gemma4"
                if metadata_path is None and arch in (None, "glm4"):
                    from .glm4_metadata import prepare_glm4_metadata

                    metadata_path = prepare_glm4_metadata(gguf_model)
                    metadata_family = "GLM4"
                if metadata_path is None and arch in (None, "lfm3"):
                    from .lfm3_metadata import prepare_lfm3_metadata

                    metadata_path = prepare_lfm3_metadata(gguf_model)
                    metadata_family = "LFM3"
                if metadata_path is None and arch in (None, "hy_v4_flash"):
                    from .hy4_metadata import prepare_hy4_metadata

                    hy4_path = prepare_hy4_metadata(gguf_model)
                    metadata_path = str(hy4_path) if hy4_path is not None else None
                    metadata_family = "Hy4"
                if metadata_path is None and arch in (None, "deepseek41"):
                    from .deepseek41_metadata import prepare_deepseek41_metadata

                    ds41_path = prepare_deepseek41_metadata(gguf_model)
                    metadata_path = str(ds41_path) if ds41_path is not None else None
                    metadata_family = "DeepSeek41"
                if metadata_path is None and arch in (None, "inkling2_loop", "inkling2"):
                    from .inkling_metadata import prepare_inkling_metadata

                    inkling_path = prepare_inkling_metadata(gguf_model)
                    metadata_path = str(inkling_path) if inkling_path is not None else None
                    metadata_family = "Inkling"
                if metadata_path is None and arch in (None, "nanbeige"):
                    from .nanbeige_metadata import prepare_nanbeige_metadata

                    metadata_path = prepare_nanbeige_metadata(gguf_model)
                    metadata_family = "Nanbeige"
                if metadata_path is None and arch == "muse-glimmer":
                    from .muse_glimmer_metadata import prepare_muse_glimmer_metadata

                    glimmer_path = prepare_muse_glimmer_metadata(gguf_model)
                    metadata_path = str(glimmer_path) if glimmer_path is not None else None
                    metadata_family = "MuseGlimmer"
                if metadata_path is None:
                    from .config_parser import prepare_generic_gguf_metadata

                    metadata_path = prepare_generic_gguf_metadata(gguf_model)
                    metadata_family = str(arch or "GGUF")
            if metadata_path is not None:
                from .qwen35_defaults import configure_local_qwen35_defaults

                if metadata_family in ("Qwen3.5", "Qwen4"):
                    configure_local_qwen35_defaults(self, model_family=metadata_family)
                elif metadata_family == "LFM3":
                    configure_local_qwen35_defaults(self, model_family="LFM3")
                if self.hf_config_path is None:
                    self.hf_config_path = metadata_path
                if self.tokenizer is None or (
                    isinstance(self.tokenizer, str)
                    and _is_gguf_reference(self.tokenizer)
                ):
                    self.tokenizer = metadata_path
            if self.quantization is None:
                self.quantization = "gguf"
            if self.load_format == "auto":
                self.load_format = "gguf"
            if self.config_format == "auto":
                self.config_format = "gguf"
            if not self.model_weights:
                self.model_weights = gguf_model
            if self.served_model_name is None:
                self.served_model_name = [gguf_model]
            self.model = _get_gguf_config_source(
                gguf_model,
                self.tokenizer if isinstance(self.tokenizer, str) else None,
                self.hf_config_path,
            )
        if os.getenv("VLLM_GGUF_YAQA_QKV_CACHE_MERGE", "0") == "1":
            compilation = self.compilation_config
            compile_mode = (
                compilation.get("mode")
                if isinstance(compilation, dict)
                else getattr(compilation, "mode", None)
            )
            if compile_mode != 0:
                raise ValueError(
                    "QKV cache merge currently requires explicit compilation mode0"
                )
        model_config = original_create_model_config(self, *args, **kwargs)
        from .quantization.native_bf16_sm120 import mode as native_sm120_mode

        if native_sm120_mode() != "none":
            compilation = self.compilation_config
            native_compile_mode = (
                compilation.get("mode")
                if isinstance(compilation, dict)
                else getattr(compilation, "mode", None)
            )
            from .quantization.native_bf16_sm120 import validate_profile

            validate_profile(
                native_compile_mode,
                str(model_config.dtype),
                getattr(self, "max_num_seqs", None),
            )
        if self.quantization == "gguf" or self.load_format == "gguf":
            # Explicit HF config paths and config_format="hf" also load GGUF
            # weights through our adapter. Stamp before engine/AOT cache hashes.
            configure_qwen35_gguf_norm(model_config.hf_config)
            configure_qwen4_gguf_norm(model_config.hf_config)
            model_config.hf_config.get_text_config().gguf_yaqa_gemm = os.getenv(
                "VLLM_GGUF_YAQA_GEMM", "tf32x3"
            )
            model_config.hf_config.get_text_config().gguf_yaqa_head_output = "float32"
            from .quantization.native_bf16_q3 import runtime_marker as q3_marker
            from .quantization.native_bf16_sm120 import runtime_marker as sm120_marker

            model_config.hf_config.get_text_config().gguf_native_sm120_b1 = (
                sm120_marker()
            )
            model_config.hf_config.get_text_config().gguf_native_bf16_q3_head = (
                q3_marker()
            )
            from .quantization.native_head import native_head_cache_marker

            model_config.hf_config.get_text_config().gguf_lfm3_head = (
                native_head_cache_marker()
            )
            from .quantization.native_body import native_body_cache_marker

            model_config.hf_config.get_text_config().gguf_native_body = (
                native_body_cache_marker()
            )
            from .quantization.native_bf16 import runtime_marker as bf16_native_marker

            model_config.hf_config.get_text_config().gguf_native_bf16_adapter = (
                bf16_native_marker()
            )
            from .quantization.q6_precision import runtime_marker as q6_precision_marker

            model_config.hf_config.get_text_config().gguf_q6_precision = (
                q6_precision_marker()
            )
            from .quantization.shared_body_prefill_cache import (
                runtime_marker as body_cache_marker,
            )

            model_config.hf_config.get_text_config().gguf_shared_body_prefill_cache = (
                body_cache_marker()
            )
            from .quantization.yaqa_prefill_cache import (
                runtime_marker as prefill_cache_marker,
            )

            model_config.hf_config.get_text_config().gguf_yaqa_prefill_cache = (
                prefill_cache_marker(
                    parallel=(
                        getattr(self, "tensor_parallel_size", 1),
                        getattr(self, "pipeline_parallel_size", 1),
                        getattr(self, "data_parallel_size", 1) or 1,
                    )
                )
            )
            from .quantization.yaqa_cuda import cuda_k2_runtime_marker

            model_config.hf_config.get_text_config().gguf_yaqa_gemv = (
                cuda_k2_runtime_marker()
            )
            from .quantization.yaqa_mma import register_mma_runtime_marker

            model_config.hf_config.get_text_config().gguf_yaqa_mma = (
                register_mma_runtime_marker()
            )
            import json

            from .quantization.yaqa_residual_mma import (
                runtime_marker as residual_marker,
            )

            original_mma_identity = json.loads(
                model_config.hf_config.get_text_config().gguf_yaqa_mma
            )
            original_mma_target = tuple(
                original_mma_identity.get("architecture", {}).get(
                    "compute_capability", ()
                )
            )
            model_config.hf_config.get_text_config().gguf_yaqa_register_precision = (
                residual_marker(
                    target=original_mma_target
                    if len(original_mma_target) == 2
                    else None
                )
            )
            from .quantization.yaqa_residual_epilogue import (
                runtime_marker as epilogue_marker,
            )

            model_config.hf_config.get_text_config().gguf_yaqa_register_epilogue = (
                epilogue_marker(target=original_mma_target)
            )
            from .quantization.yaqa_grouped import runtime_marker as grouped_marker

            model_config.hf_config.get_text_config().gguf_yaqa_grouped = (
                grouped_marker()
            )
            from .quantization.yaqa_grouped_hin import (
                runtime_marker as grouped_hin_marker,
            )

            model_config.hf_config.get_text_config().gguf_yaqa_grouped_hin = (
                grouped_hin_marker()
            )
            from .quantization.yaqa_grouped_power_input_resource import (
                runtime_marker as grouped_power_resource_marker,
            )

            grouped_text_config = model_config.hf_config.get_text_config()
            grouped_identity = grouped_text_config.gguf_yaqa_grouped_hin
            grouped_text_config.gguf_yaqa_grouped_power_input_resource = (
                grouped_power_resource_marker(
                    target=grouped_identity.get("target"),
                    legacy_identity=grouped_identity.get("library"),
                )
            )
            from .quantization.yaqa_index40 import runtime_marker as index40_marker

            model_config.hf_config.get_text_config().gguf_yaqa_index40 = index40_marker(
                parallel=(
                    getattr(self, "tensor_parallel_size", 1),
                    getattr(self, "pipeline_parallel_size", 1),
                    getattr(self, "data_parallel_size", 1) or 1,
                ),
                activation_dtype=str(model_config.dtype),
                compilation=getattr(self, "compilation_config", None),
            )
            from .quantization.yaqa_prefill import transient_prefill_runtime_marker

            model_config.hf_config.get_text_config().gguf_yaqa_prefill = (
                transient_prefill_runtime_marker()
            )
            from .quantization.yaqa_power import power_hadamard_runtime_marker

            model_config.hf_config.get_text_config().gguf_yaqa_hadamard = (
                power_hadamard_runtime_marker()
            )
            from .quantization.yaqa_power_input_resource import (
                runtime_marker as power_resource_marker,
            )

            power_identity = model_config.hf_config.get_text_config().gguf_yaqa_hadamard
            power_target = tuple(
                power_identity.get("architecture", {}).get("compute_capability", ())
            )
            model_config.hf_config.get_text_config().gguf_yaqa_power_input_resource = (
                power_resource_marker(
                    target=power_target, legacy_identity=power_identity
                )
            )
            from .quantization.yaqa_hin_high_low import (
                runtime_marker as hin_hilo_marker,
            )

            hin_hilo = hin_hilo_marker(target=power_target)
            model_config.hf_config.get_text_config().gguf_yaqa_hin_high_low = hin_hilo
            if hin_hilo["active"]:
                self.additional_config = dict(self.additional_config or {})
                self.additional_config["cudagraph_specialize_prefill"] = True
            from .quantization.yaqa_raw_factor_post import runtime_marker as raw_post_marker

            model_config.hf_config.get_text_config().gguf_yaqa_raw_factor_post = (
                raw_post_marker(target=power_target)
            )
            from .quantization.yaqa_factor_storage import (
                runtime_marker as factor_storage_marker,
            )

            model_config.hf_config.get_text_config().gguf_yaqa_factor_storage = (
                factor_storage_marker(target=power_target)
            )
            from .quantization.lfm3_dual_rms import runtime_marker as dual_rms_marker

            dual_rms = dual_rms_marker(target=power_target)
            model_config.hf_config.get_text_config().gguf_lfm3_dual_rms = dual_rms
            if dual_rms["active"]:
                self.additional_config = dict(self.additional_config or {})
                self.additional_config["cudagraph_specialize_prefill"] = True
            from .quantization.yaqa_scalar import scalar_runtime_marker

            model_config.hf_config.get_text_config().gguf_yaqa_scalar = (
                scalar_runtime_marker()
            )
        if isinstance(self.additional_config, dict) and self.additional_config.get(
            "gguf_native_runtime"
        ):
            from .native.runtime import validate_model_config

            validate_model_config(
                model_config,
                self.additional_config["gguf_native_runtime"]["model_sha256"],
            )
        return model_config

    EngineArgs.create_model_config = create_model_config
    EngineArgs._gguf_create_model_config_patched = True


def _patch_mtp_draft_config() -> None:
    """MTP drafters of GGUF targets read the prepared HF metadata and the same GGUF.

    vLLM builds the MTP draft ModelConfig from the target's model_weights (the raw
    .gguf path), which has no HF config or processor files. Point the draft at the
    target's prepared metadata directory and keep the GGUF as its weights source.
    """
    from vllm.config.speculative import SpeculativeConfig

    if getattr(SpeculativeConfig, "_gguf_mtp_patched", False):
        return
    original = SpeculativeConfig.__post_init__

    @wraps(original)
    def __post_init__(self):
        target = getattr(self, "target_model_config", None)
        weights = getattr(target, "model_weights", None) if target is not None else None
        gguf_target = (
            self.model is None
            and self.method == "mtp"
            and target is not None
            and _is_gguf_reference(weights)
            and not _is_gguf_reference(target.model)
        )
        if gguf_target:
            self.model = target.model
            # A multimodal target hands its metadata dir to the drafter, which only
            # predicts text: point the drafter at the text-only metadata twin.
            try:
                from .qwen4_metadata import text_only_metadata_dir

                text_only = text_only_metadata_dir(self.model)
            except Exception:  # pragma: no cover - other families stay untouched
                text_only = None
            if text_only is not None:
                self.model = text_only
        original(self)
        if gguf_target and getattr(self, "draft_model_config", None) is not None:
            self.draft_model_config.model_weights = weights

    SpeculativeConfig.__post_init__ = __post_init__
    SpeculativeConfig._gguf_mtp_patched = True


def _patch_speculator_probe() -> None:
    if getattr(arg_utils_module, "_gguf_speculator_probe_patched", False):
        return

    original_maybe_override = arg_utils_module.maybe_override_with_speculators

    @wraps(original_maybe_override)
    def maybe_override_with_speculators(model, tokenizer, *args, **kwargs):
        if _is_gguf_reference(model):
            return model, tokenizer, kwargs.get("vllm_speculative_config")
        return original_maybe_override(model, tokenizer, *args, **kwargs)

    arg_utils_module.maybe_override_with_speculators = maybe_override_with_speculators
    config_module.maybe_override_with_speculators = maybe_override_with_speculators
    arg_utils_module._gguf_speculator_probe_patched = True
    config_module._gguf_speculator_probe_patched = True


def _register_omni_diffusion_quantization() -> None:
    try:
        from vllm_omni.quantization import register_quantization_override
    except ImportError:
        return

    register_quantization_override("gguf", lambda **kw: DiffusionGGUFConfig(**kw))


def _patch_triton_unified_attn_low_smem() -> None:
    """Keep wide-head Triton unified attention (e.g. Gemma 4 head_dim=512) within 64 KiB SMEM.

    On GPUs with < 96 KiB opt-in shared memory per block (e.g. Turing sm_75, 64 KiB),
    Triton's default prefill TILE_SIZE=32 and num_stages=3 require 98,304 bytes and fail
    with OutOfResources when head_size > 256. Query device properties lazily inside the
    attention call so registering this patch never initializes CUDA before fork.
    """
    try:
        import vllm.v1.attention.ops.triton_unified_attention as tua
    except Exception:
        return
    if getattr(tua, "_kaillm_low_smem_patched", False):
        return

    import torch

    orig_get_tile_size = tua._get_tile_size
    orig_kernel = tua.kernel_unified_attention
    low_smem_cache: dict[int, bool] = {}

    def _is_low_smem_device(dev: object = None) -> bool:
        if not torch.cuda.is_available():
            return False
        try:
            idx = (
                int(dev.index)
                if hasattr(dev, "index") and dev.index is not None
                else int(torch.cuda.current_device())
            )
        except Exception:
            idx = 0
        cached = low_smem_cache.get(idx)
        if cached is not None:
            return cached
        try:
            props = torch.cuda.get_device_properties(idx)
            optin = getattr(props, "shared_memory_per_block_optin", 0) or getattr(
                props, "shared_memory_per_block", 0
            )
            res = 0 < int(optin) < 98_304
        except Exception:
            res = False
        low_smem_cache[idx] = res
        return res

    @wraps(orig_get_tile_size)
    def _capped_get_tile_size(head_size, sliding_window, element_size, is_prefill):
        tile = orig_get_tile_size(head_size, sliding_window, element_size, is_prefill)
        if head_size > 256 and element_size >= 2 and _is_low_smem_device():
            return min(tile, 16)
        return tile

    class _LowSmemKernelProxy:
        def __getitem__(self, grid):
            launcher = orig_kernel[grid]

            def _launch(*args, **kwargs):
                head_sz = int(
                    kwargs.get("HEAD_SIZE_PADDED", kwargs.get("HEAD_SIZE", 0)) or 0
                )
                q_ptr = kwargs.get("query_ptr")
                dev = getattr(q_ptr, "device", None)
                if head_sz > 256 and _is_low_smem_device(dev):
                    cur_stages = kwargs.get("num_stages")
                    if cur_stages is None or int(cur_stages) > 1:
                        kwargs["num_stages"] = 1
                    cur_tile = kwargs.get("TILE_SIZE")
                    if (
                        cur_tile is not None
                        and int(cur_tile) > 16
                        and not kwargs.get("Q_IS_FP8", False)
                    ):
                        kwargs["TILE_SIZE"] = 16
                return launcher(*args, **kwargs)

            return _launch

        def __getattr__(self, name):
            return getattr(orig_kernel, name)

    tua._get_tile_size = _capped_get_tile_size
    tua.kernel_unified_attention = _LowSmemKernelProxy()
    tua._kaillm_low_smem_patched = True


def _patch_pp_empty_uniform_kv_groups() -> None:
    """Drop remote-stage KVCacheTensors emitted for empty UniformTypeKVCacheSpecs PP groups.

    In upstream vLLM `kv_cache_planning.py`, `_project_kv_cache_groups_to_worker` leaves
    `group.kv_cache_spec.kv_cache_specs` populated when a `UniformTypeKVCacheSpecs` group has
    zero local layers (`group.layer_names == []`) on a pipeline-parallel worker. Then
    `get_kv_cache_config_from_groups` iterates `group_spec.kv_cache_specs.items()` without
    checking `group.layer_names`, emitting a `KVCacheTensor` for remote PP layers that crashes
    `allocate_kv_cache` with `StopIteration`. Because every group aliases from `byte_offset=0`,
    filtering out tensors whose layers are absent from `cfg.kv_cache_groups` is exact.
    """
    try:
        from vllm.v1.core import kv_cache_planning as planning
    except Exception:
        return
    if getattr(planning, "_kaillm_pp_uniform_kv_patched", False):
        return
    orig_get_cfg = getattr(planning, "get_kv_cache_config_from_groups", None)
    if orig_get_cfg is None:
        return

    @wraps(orig_get_cfg)
    def _patched_get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, available_memory):
        cfg = orig_get_cfg(vllm_config, kv_cache_groups, available_memory)
        valid_layers = {
            layer_name
            for group in (getattr(cfg, "kv_cache_groups", None) or ())
            for layer_name in (getattr(group, "layer_names", None) or ())
        }
        tensors = getattr(cfg, "kv_cache_tensors", None)
        if tensors:
            filtered = [t for t in tensors if t.layers and t.layers[0] in valid_layers]
            if len(filtered) != len(tensors):
                cfg.kv_cache_tensors = filtered
        return cfg

    planning.get_kv_cache_config_from_groups = _patched_get_kv_cache_config_from_groups
    planning._kaillm_pp_uniform_kv_patched = True


def _register_exl3_support() -> None:
    """Register native EXL3 (ExLlamaV3 / QTIP trellis) quantization config and loader."""
    try:
        from .exl3.loader import EXL3ModelLoader
        from .exl3.quant_config import EXL3Config

        register_quantization_config("exl3")(EXL3Config)
        if "exl3" not in _LOAD_FORMAT_TO_MODEL_LOADER or not isinstance(
            get_model_loader(LoadConfig(load_format="exl3")), EXL3ModelLoader
        ):
            register_model_loader("exl3")(EXL3ModelLoader)
    except Exception:
        pass


def _register_glimmer_ext_support() -> None:
    """Register Muse-Glimmer extended dense formats (Meta INT4, FITQ 1.0, Basalt STQ, Honey E8) and NVFP4 embed."""
    try:
        from .glimmer_formats.loader import GlimmerExtModelLoader
        from .glimmer_formats.nvfp4_embed import install_modelopt_nvfp4_embedding
        from .glimmer_formats.quant_config import GlimmerExtConfig

        register_quantization_config("glimmer_ext")(GlimmerExtConfig)
        if "glimmer_ext" not in _LOAD_FORMAT_TO_MODEL_LOADER or not isinstance(
            get_model_loader(LoadConfig(load_format="glimmer_ext")), GlimmerExtModelLoader
        ):
            register_model_loader("glimmer_ext")(GlimmerExtModelLoader)
        install_modelopt_nvfp4_embedding()
    except Exception:
        pass


def _register_qwen4_ext_support() -> None:
    """Register Qwen4-35B-A3B extended formats (FITQ 1.0, Sushi-STQ, Basalt v2 MoE STQ)."""
    try:
        from .qwen4_formats.loader import Qwen4ExtModelLoader

        if "qwen4_ext" not in _LOAD_FORMAT_TO_MODEL_LOADER or not isinstance(
            get_model_loader(LoadConfig(load_format="qwen4_ext")), Qwen4ExtModelLoader
        ):
            register_model_loader("qwen4_ext")(Qwen4ExtModelLoader)
    except Exception:
        pass


def register() -> None:
    """Register the out-of-tree GGUF integration."""
    from .deepseek41_registration import register_deepseek41
    from .hy4_registration import register_hy4
    from .inkling_registration import register_inkling
    from .lfm3_registration import register_lfm3
    from .nanbeige_registration import register_nanbeige

    register_lfm3()
    register_hy4()
    register_deepseek41()
    register_inkling()
    register_nanbeige()
    register_quantization_config("gguf")(GGUFConfig)
    _register_exl3_support()
    _register_glimmer_ext_support()
    _register_qwen4_ext_support()
    _register_omni_diffusion_quantization()

    if "gguf" not in _LOAD_FORMAT_TO_MODEL_LOADER or not isinstance(
        get_model_loader(LoadConfig(load_format="gguf")), GGUFModelLoader
    ):
        register_model_loader("gguf")(GGUFModelLoader)

    try:
        parser = get_config_parser("gguf")
    except ValueError:
        parser = None
    if not isinstance(parser, GGUFConfigParser):
        register_config_parser("gguf")(GGUFConfigParser)
    from .native.completion_batch import install_completion_batch_hook
    from .native.runtime import install_scheduler_hook

    install_scheduler_hook()
    install_completion_batch_hook()
    _patch_engine_args()
    _patch_speculator_probe()
    _patch_mtp_draft_config()
    _patch_diffusers_loader()
    _patch_triton_unified_attn_low_smem()
    _patch_pp_empty_uniform_kv_groups()
    from .spec_attention import install as install_spec_attention

    install_spec_attention()

    from .gdn_spec import install as install_gdn_spec

    install_gdn_spec()
    if os.getenv("KAILLM_QWEN35_FULL_GRAPHS") == "1":
        from .qwen35_graph_gdn import install as install_graph_gdn
        install_graph_gdn()

    from .kv_groups import install as install_kv_groups

    install_kv_groups()

    from .memlog import install as install_memlog

    install_memlog()

    from .tq_spec import install as install_tq_spec

    install_tq_spec()

    from .qwen4.runtime_patches import install as install_qwen4

    install_qwen4()

    from .deepseek41.runtime_patches import install as install_deepseek41

    install_deepseek41()

    from .dflash_patch import install as install_dflash

    install_dflash()

    from .consensus import install_consensus_hook

    install_consensus_hook()
