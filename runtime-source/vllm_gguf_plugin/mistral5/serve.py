# SPDX-License-Identifier: Apache-2.0
"""A Mistral 5 GGUF served by Mistral's vLLM fork on kaiLLM's kernels: a mistral5 file (m5-forge Dondon /
Chimachima) or a nemochonk file (upstream llama.cpp's layout: the public GGUFs, m5-forge's nemochonk copies), whole
or split (`gguf-split` parts, given the first).

    make_serve_dir(<release dir>, <serve dir>, gguf=<gguf>)
    KAILLM_RUNTIME_FAMILY=mistral5 KAILLM_MISTRAL5_GGUF=1 vllm serve <serve dir> --tokenizer-mode mistral \
        --config-format mistral --load-format mistral5_gguf --quantization mistral5_gguf ...

With KAILLM_MISTRAL5_GGUF set, the plugin's `register()` registers the `mistral5_gguf` quantization config and model
loader in every vLLM process (the CLI's parser included).  Its value is "1" (serve the GGUF the serve dir records,
`kaillm-gguf.json`) or a GGUF path (in process: `serve.register()`, then `LLM(model=<serve dir>,
tokenizer_mode="mistral", config_format="mistral", load_format="mistral5_gguf", quantization="mistral5_gguf")`).

The serve dir holds the release params.json without `quantization` and `converted` (the release's MXFP8 trunk /
packed-MXFP4 experts recipe, from which the fork infers its own quantization config) and `vision_encoder`
(text-only `MistralLarge5ForCausalLM`), plus tekken.json (`make_serve_dir`).  A nemochonk file's key-values must
match that params.json (`nemochonk_view.hparam_mismatches`).

One serve dir per GGUF and decode mode.  vLLM keys the compiled model it caches (torch.compile, AOT by default) by
the serve dir's path and its own settings, not by the GGUF; the compiled model holds each linear part's GGML type,
rows and columns, and the decode mode, as constants, and nothing checks them when it is loaded again.  So the record
(`make_serve_dir(..., gguf=)`) binds a serve dir to one GGUF: its parts, their [size, mtime_ns] and the decode mode.
`make_serve_dir` refuses to bind a recorded dir to anything else, and the loader refuses a GGUF, a changed file or a
decode mode that differs from the record.  A path in KAILLM_MISTRAL5_GGUF must name the recorded GGUF; on a serve dir
without a record it is served only when vLLM cannot reuse a compiled model (`enforce_eager` or compilation mode
none, or VLLM_DISABLE_COMPILE_CACHE=1).  Never give a serve dir's path to another GGUF while the compile cache
(VLLM_CACHE_ROOT) lives, even after deleting the dir: name serve dirs by their GGUF (e.g. its sha256).

Every tensor stays in its GGUF type; nothing is decoded to BF16 at load and no stored type is degraded (parent,
2026-12-18):
* every GGUF matmul tensor (the linears built with the quant config, and those the fork builds without one: GDP's
  ``w_decay_beta``, the indexer's ``wk_weights_proj``): its GGUF rows on the GPU, run by ``linear.gguf_linear``
  (kaiLLM's ``_fused_mul_mat_gguf`` dispatch; F32 / F16 / BF16 GEMMs in their own dtype), as the m5-forge student
  runs it (``kaillm.mm``).  The head runs on FP32 activations with FP32 logits (``unemb_logits_in_fp32``);
* GDP's fused decay/beta paths read ``w_decay_beta.weight`` as a BF16 matrix (``ll_bf16_gemm`` and the fused decode
  prep), so they are off: decay/beta is the module call, the path the fork takes under piecewise CUDA graphs;
* the router: an FP32 GEMM on its stored type (``gguf_linear(fp32=True)``).  The fork's ``GateLinear`` holds a
  BF16 weight on SM90 / SM100 (its specialized tiers) and FP32 only where it has none (sm_120), so on Hopper it
  would round an F32 router to BF16: the FP32 path it takes on sm_120 is used on every GPU;
* routed experts: kaiLLM's ``Relu2Experts`` over the GPU expert stages (itq-moe or GGML), after the fork's own
  routing (``RoutedExperts`` routes, then calls ``M5ExpertsMethod.apply(topk_weights, topk_ids)``);
* float parameters (norms, the GDP conv, wide-residual logits, router bias, A_log, dt_bias): the fork's own
  parameters, loaded by its ``load_weights`` from the GGUF values (``gguf_weights.transform``); m5-forge only gives
  them types the parameter holds exactly (`sens.applicable`, runtime kaillm);
* token_embd: a BF16 table in pinned host memory, gathered by the GPU (``host_tables.host_alias``), outside the
  on-GPU bytes: the stored bytes of a BF16 table, else the exact dequantization of any other type (gguf-py, on the
  CPU, once at load) rounded to BF16, the fork's embedding dtype.
``KAILLM_MISTRAL5_DECODE_BF16=1`` is the "before" arm: every non-expert matmul tensor (router and head included)
decoded to BF16 at load (kaiLLM's dequantization, times the row scale of the scaled types) and run as a BF16
``F.linear``; the routed experts stay on their kaiLLM stages (BF16 experts of the 95B model do not fit one GPU).
``STATS`` records what the loader placed and the CUDA bytes it holds, per kind.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.model_loader.base_loader import BaseModelLoader

QUANT = "mistral5_gguf"
ENV_GGUF = "KAILLM_MISTRAL5_GGUF"     # "1": the serve dir's GGUF (SERVE_RECORD); a path: that GGUF
ENV_BF16 = "KAILLM_MISTRAL5_DECODE_BF16"
BF16 = 30
SERVE_DROP = ("quantization", "converted", "vision_encoder", "oxil_quant", "sushi_mistral5_pack")    # params.json keys a serve dir drops
SERVE_RECORD = "kaillm-gguf.json"     # the serve dir's checkpoint record (make_serve_dir(..., gguf=...))
STATS: dict = {}                      # what the loader placed where, and the CUDA bytes per kind
_REGISTERED = False
_TARGET_DEVICE = "cuda"


def _checkpoint_dir_parts(root: Path) -> list[str]:
    """Deterministic file list for a non-GGUF Mistral 5 checkpoint directory (EXL3 / OXIL / Sushi)."""
    files: list[Path] = []
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        low = name.lower()
        if low.startswith("cal_trace"):
            continue
        if low.endswith(".safetensors") or name in (
            "config.json",
            "params.json",
            "omlx_oqh.json",
            "MANIFEST",
            "tekken.json",
            "model.safetensors.index.json",
            "consolidated.safetensors.index.json",
        ):
            files.append(p)
    if not files:
        raise ValueError(f"{QUANT}: no safetensors/config files found in directory {root}")
    return [str(p.resolve()) for p in files]


def _checkpoint_parts(path: str | os.PathLike) -> tuple[str, list[str]]:
    """Return ``(kind, parts)`` where kind is ``'dir'`` (EXL3/OXIL/Sushi) or ``'gguf'``."""
    abs_p = Path(os.path.abspath(path))
    if abs_p.is_dir():
        return "dir", _checkpoint_dir_parts(abs_p)
    from . import gguf_weights as gw

    return "gguf", gw.gguf_parts(str(abs_p))


def open_checkpoint_view(path: str | os.PathLike, *, max_forget: float | None = None):
    """Open a Mistral 5 GGUF file (mistral5 / nemochonk / Maya / Gyro) or safetensors directory
    (EXL3 / OXIL-Q3 / OXIL-FITQ / Sushi-STQ) as a unified view."""
    p = Path(path)
    if p.is_dir():
        from . import exl3_view
        if exl3_view.is_mistral5_exl3_dir(p):
            return exl3_view.open_exl3_view(p)
        from . import oxil_view
        if oxil_view.is_mistral5_oxil_dir(p):
            return oxil_view.open_oxil_view(p)
        try:
            from . import sushi_view
            if sushi_view.is_mistral5_sushi_dir(p):
                return sushi_view.open_sushi_view(p)
        except ImportError:
            pass
        raise ValueError(f"{QUANT}: unsupported Mistral 5 checkpoint directory: {p}")
    from . import ampint_view
    if ampint_view.is_ampint_gguf(p):
        return ampint_view.open_ampint_view(p, max_forget=max_forget)
    from . import gguf_weights as gw

    return gw.open_release(path, max_forget=max_forget)


def _load_device() -> str:
    return _TARGET_DEVICE


def _env_gguf() -> str | None:
    """KAILLM_MISTRAL5_GGUF as a GGUF path; None when it is unset or a plain switch (1 / true / yes / on)."""
    from . import gguf_serving_enabled

    v = os.environ.get(ENV_GGUF, "").strip()
    if not gguf_serving_enabled() or v.lower() in ("1", "true", "yes", "on"):
        return None
    return v


def _decode_bf16() -> bool:
    return os.environ.get(ENV_BF16, "0") not in ("", "0")


def gguf_record(gguf: str | os.PathLike, decode_bf16: bool = False) -> dict:
    """The serve dir record of a GGUF (file or split parts) or Mistral 5 checkpoint directory
    (EXL3 / OXIL / Sushi): every part by absolute path, each part's [size, mtime_ns], and decode mode."""
    kind, parts = _checkpoint_parts(gguf)
    files = [[int(st.st_size), int(st.st_mtime_ns)] for st in map(os.stat, parts)]
    if kind == "dir":
        return {"gguf": os.path.abspath(gguf), "kind": "dir", "parts": parts, "files": files, "decode_bf16": bool(decode_bf16)}
    return {"gguf": parts[0], "parts": parts, "files": files, "decode_bf16": bool(decode_bf16)}


def read_record(model_dir: str | os.PathLike | None) -> dict | None:
    """A serve dir's record (`kaillm-gguf.json`), or None."""
    path = None if model_dir is None else Path(model_dir) / SERVE_RECORD
    if path is None or not path.is_file():
        return None
    record = json.loads(path.read_text())
    if not isinstance(record, dict) or not isinstance(record.get("parts"), list):
        raise ValueError(f"{path}: not a {QUANT} serve record")
    return record


def _same_files(a: list, b: list) -> bool:
    return [os.path.realpath(p) for p in a] == [os.path.realpath(p) for p in b]


def _gguf_path(model_dir: str | os.PathLike | None = None, compile_cache: bool = True) -> str:
    """The GGUF a serve dir serves: the one its record names (KAILLM_MISTRAL5_GGUF=1, or a path naming that GGUF),
    unchanged since (same [size, mtime_ns]) and in the recorded decode mode; without a record, KAILLM_MISTRAL5_GGUF's
    path, refused when ``compile_cache`` (vLLM may reuse a model compiled for another GGUF served from this dir)."""
    from . import gguf_weights as gw

    env, record = _env_gguf(), read_record(model_dir)
    if record is None:
        if env is None:
            raise ValueError(f"{QUANT}: set {ENV_GGUF} to the GGUF, or serve a dir made by "
                             f"make_serve_dir(..., gguf=...) with {ENV_GGUF}=1")
        if compile_cache:
            raise ValueError(f"{QUANT}: {ENV_GGUF}={env} on {model_dir}, a serve dir without {SERVE_RECORD}: vLLM "
                             f"keys its compiled-model cache by the serve dir, not by the GGUF, and would reuse a "
                             f"model compiled for another GGUF.  Make a serve dir for this GGUF "
                             f"(make_serve_dir(<release>, <dir>, gguf=...)) and serve it with {ENV_GGUF}=1, or run "
                             f"without the compile cache (enforce_eager, or VLLM_DISABLE_COMPILE_CACHE=1)")
        return env
    bf16 = bool(record.get("decode_bf16", False))
    where = f"{model_dir} serves {record['parts']} (decode_bf16={bf16})"
    if env is not None and not _same_files(_checkpoint_parts(env)[1], record["parts"]):
        raise ValueError(f"{QUANT}: {ENV_GGUF}={env} is not the GGUF {where}: one serve dir per GGUF")
    if bf16 != _decode_bf16():
        raise ValueError(f"{QUANT}: {ENV_BF16}={os.environ.get(ENV_BF16)!r}, and {where}: one serve dir per decode "
                         f"mode (make_serve_dir(..., decode_bf16=...))")
    now = gguf_record(record["gguf"], bf16)
    if not _same_files(now["parts"], record["parts"]) or now["files"] != record.get("files"):
        raise ValueError(f"{QUANT}: the GGUF changed since {where} was recorded ([size, mtime_ns] "
                         f"{record.get('files')} -> {now['files']}): make a serve dir for the new file")
    return str(record["gguf"])


def _compile_cached(model_config=None) -> bool:
    """Whether vLLM may load this model's compiled form from its cache: a torch.compile mode (not `enforce_eager` /
    compilation mode none) with the compile cache on (VLLM_DISABLE_COMPILE_CACHE unset)."""
    from vllm import envs

    if envs.VLLM_DISABLE_COMPILE_CACHE:
        return False
    try:
        from vllm.config import CompilationMode, get_current_vllm_config_or_none
        cfg = get_current_vllm_config_or_none()
    except ImportError:                                     # pragma: no cover - other vLLM versions
        cfg = None
    if cfg is not None and getattr(cfg, "compilation_config", None) is not None:
        return cfg.compilation_config.mode != CompilationMode.NONE
    return not bool(getattr(model_config, "enforce_eager", False))


def _count(kind: str, nbytes: int) -> None:
    b = STATS.setdefault("cuda_bytes", {})
    b[kind] = b.get(kind, 0) + int(nbytes)


class M5GGUFConfig(QuantizationConfig):
    """Quantization config of a mistral5 GGUF: non-expert linears and routed experts on kaiLLM's kernels."""

    def __init__(self, gguf: str | None = None, decode_bf16: bool | None = None):
        super().__init__()
        self.gguf = gguf or _env_gguf()                 # None: the serve dir's GGUF, resolved by the loader
        self.decode_bf16 = _decode_bf16() if decode_bf16 is None else bool(decode_bf16)

    def get_name(self):
        return QUANT

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "M5GGUFConfig":
        return cls(config.get("gguf"), config.get("decode_bf16"))

    def get_quant_method(self, layer: nn.Module, prefix: str):
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, RoutedExperts):
            return M5ExpertsMethod(layer.moe_config, prefix)
        if isinstance(layer, ParallelLMHead):
            return M5LinearMethod(prefix, fp32=True, bf16=self.decode_bf16)
        if isinstance(layer, LinearBase):
            return M5LinearMethod(prefix, fp32=False, bf16=self.decode_bf16)
        return None


def _weight(view, gname: str, g0: int, g1: int):
    """Rows g0:g1 of a GGUF tensor as a CPU ``GGUFWeight`` (its stored bytes, + the row scale of a scaled type), in
    the view's row order (``view.matrix_rows``: a nemochonk file's update-major rows are read back head-major)."""
    from .linear import GGUFWeight
    raw, qtype, cols, scale = view.matrix_rows(gname, g0, g1)
    return GGUFWeight.from_numpy(raw, qtype, g1 - g0, cols, scale, "cpu")


def _decoded_bf16(w) -> torch.Tensor:
    """The "before" arm: a ``GGUFWeight`` decoded to a BF16 matrix (exact dequantization to FP32, times the
    row scale of a scaled type, rounded once to BF16)."""
    from .linear import FLOAT_DTYPES
    if w.qtype in FLOAT_DTYPES:
        return w.data.to(torch.bfloat16)
    if not w.data.is_cuda:
        return w.dequantize_cpu().to(torch.bfloat16)
    from .. import ops
    out = torch.empty(w.rows, w.cols, dtype=torch.bfloat16, device=w.data.device)
    for r0 in range(0, w.rows, 8192):
        r1 = min(w.rows, r0 + 8192)
        v = ops.ggml_dequantize(w.data[r0:r1].contiguous(), w.qtype, r1 - r0, w.cols, torch.float32)
        if w.scale is not None:
            v = v * w.scale[r0:r1, None]
        out[r0:r1] = v.to(torch.bfloat16)
    return out


def _gguf_linear_impl(x: torch.Tensor, data: torch.Tensor, scale: Optional[torch.Tensor], qtype: int, rows: int,
                      cols: int, fp32: bool) -> torch.Tensor:
    from .linear import GGUFWeight, gguf_linear
    return gguf_linear(x, GGUFWeight(data, qtype, rows, cols, scale), "auto", fp32=fp32)


def _gguf_linear_fake(x: torch.Tensor, data: torch.Tensor, scale: Optional[torch.Tensor], qtype: int, rows: int,
                      cols: int, fp32: bool) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], rows), dtype=torch.float32 if fp32 else x.dtype)


def _ops():
    """(`gguf_linear(path="auto")` as one opaque op, kaiLLM's merged-projection concat op).  torch.compile cannot
    trace `gguf_linear`'s TF32 switch; CUDA graphs capture its kernels."""
    from ..quantization import linear as ql          # registers vllm::_fused_mul_mat_gguf, _gguf_concat_projections
    del ql
    if not hasattr(torch.ops.vllm, "mistral5_gguf_linear"):
        from vllm.utils.torch_utils import direct_register_custom_op
        direct_register_custom_op(op_name="mistral5_gguf_linear", op_func=_gguf_linear_impl,
                                  fake_impl=_gguf_linear_fake)
    return torch.ops.vllm.mistral5_gguf_linear, torch.ops.vllm._gguf_concat_projections


def _attach(module: nn.Module, i: int, w, bf16: bool) -> tuple:
    """Part i of a module's weight as buffers (`m5_d<i>`: the GGUF bytes / float matrix, or its BF16 decoding;
    `m5_s<i>`: the row scale) and its static description (qtype, rows, cols); counts its CUDA bytes."""
    if bf16:
        d = _decoded_bf16(w)
        module.register_buffer(f"m5_d{i}", d, persistent=False)
        module.register_buffer(f"m5_s{i}", None, persistent=False)
        return BF16, w.rows, w.cols, d.numel() * 2
    module.register_buffer(f"m5_d{i}", w.data, persistent=False)
    module.register_buffer(f"m5_s{i}", w.scale, persistent=False)
    return w.qtype, w.rows, w.cols, w.nbytes


def _run_parts(module: nn.Module, x: torch.Tensor, fp32: bool, bf16: bool) -> torch.Tensor:
    has_custom = any(item[0] == "custom" for item in module.m5_meta)
    if not x.is_cuda or has_custom:
        from .linear import GGUFWeight, gguf_linear
        ys = []
        custom_parts = getattr(module, "m5_custom_parts", None)
        lin = _ops()[0] if x.is_cuda else None
        for i, item in enumerate(module.m5_meta):
            if item[0] == "custom":
                part = custom_parts[item[1]]
                ys.append(part(x, fp32=fp32))
                continue
            q, rows, cols = item
            d = getattr(module, f"m5_d{i}")
            if bf16:
                y_i = torch.nn.functional.linear(x.to(torch.bfloat16), d)
                ys.append(y_i.float() if fp32 else y_i.to(x.dtype))
            elif x.is_cuda:
                ys.append(lin(x, d, getattr(module, f"m5_s{i}"), q, rows, cols, fp32))
            else:
                ys.append(gguf_linear(x, GGUFWeight(d, q, rows, cols, getattr(module, f"m5_s{i}")), "auto", fp32=fp32))
        y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=-1)
        return y.float() if fp32 else y.to(x.dtype)
    lin, cat = _ops()
    ys = []
    for i, (q, rows, cols) in enumerate(module.m5_meta):
        d = getattr(module, f"m5_d{i}")
        if bf16:
            ys.append(torch.nn.functional.linear(x.to(torch.bfloat16), d))
        else:
            ys.append(lin(x, d, getattr(module, f"m5_s{i}"), q, rows, cols, fp32))
    y = ys[0] if len(ys) == 1 else cat(ys)
    if bf16:
        y = y.float() if fp32 else y.to(x.dtype)
    return y


class M5LinearMethod(LinearMethodBase):
    """A linear module's output rows from GGUF tensor rows (``layer.m5_src`` [(r0, r1, gguf name, g0, g1)], attached
    by ``M5Loader``), kept in their GGUF type as module buffers and run by ``gguf_linear`` (the op
    ``vllm::mistral5_gguf_linear``); fp32: FP32 activations and result."""

    def __init__(self, prefix: str, fp32: bool, bf16: bool):
        self.prefix, self.fp32, self.bf16 = prefix, fp32, bf16

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        layer.m5_rows, layer.m5_cols = int(sum(output_partition_sizes)), int(input_size_per_partition)
        layer.m5_full_cols = int(input_size)
        tp_size = int(getattr(layer, "tp_size", 1))
        tp_rank = int(getattr(layer, "tp_rank", 0))
        if tp_size > 1 and layer.m5_cols < layer.m5_full_cols:
            if layer.m5_cols * tp_size != layer.m5_full_cols:
                raise RuntimeError(f"{self.prefix}: RowParallel input_size {layer.m5_full_cols} != "
                                   f"tp_size {tp_size} * partition {layer.m5_cols}")
            layer.m5_col_range = (tp_rank * layer.m5_cols, (tp_rank + 1) * layer.m5_cols)
        else:
            layer.m5_col_range = None
        layer.m5_pad_rows = 0
        layer.m5_src, layer.m5_custom_src, layer.m5_custom_parts, layer.m5_meta = [], [], None, None

    @classmethod
    def adopt(cls, layer, prefix: str, bf16: bool) -> "M5LinearMethod":
        """Take over a linear the fork built without a quant config (its BF16 weight is dropped unused)."""
        rows, cols = (int(s) for s in layer.weight.shape)
        del layer.weight
        m = cls(prefix, fp32=False, bf16=bf16)
        layer.m5_rows, layer.m5_cols = rows, cols
        full_cols = int(getattr(layer, "input_size", cols))
        layer.m5_full_cols = full_cols
        tp_size = int(getattr(layer, "tp_size", 1))
        tp_rank = int(getattr(layer, "tp_rank", 0))
        if tp_size > 1 and cols < full_cols:
            if cols * tp_size != full_cols:
                raise RuntimeError(f"{prefix}: RowParallel input_size {full_cols} != tp_size {tp_size} * {cols}")
            layer.m5_col_range = (tp_rank * cols, (tp_rank + 1) * cols)
        else:
            layer.m5_col_range = None
        layer.m5_pad_rows = 0
        layer.m5_src, layer.m5_custom_src, layer.m5_custom_parts, layer.m5_meta = [], [], None, None
        layer.quant_method = m
        return m

    def process_weights_after_loading(self, layer) -> None:
        if layer.m5_meta is not None:
            return
        view = M5Loader.VIEW
        custom_src = sorted(getattr(layer, "m5_custom_src", ()))
        if custom_src:
            col_range = getattr(layer, "m5_col_range", None)
            device = _load_device()
            r = 0
            meta = []
            custom_parts = nn.ModuleList()
            for r0, r1, rname, g0, g1 in custom_src:
                if r0 != r:
                    raise RuntimeError(f"{self.prefix}: output rows {r}..{r0} have no source")
                if g1 == g0:
                    continue
                c0, c1 = (col_range[0], col_range[1]) if col_range is not None else (None, None)
                part = view.linear_part(rname, r0=g0, r1=g1, c0=c0, c1=c1, device=device)
                if part.cols != layer.m5_cols:
                    raise RuntimeError(f"{self.prefix}: {rname} has {part.cols} columns, the module {layer.m5_cols}")
                if self.bf16:
                    d = part.dequantize_cpu().to(torch.bfloat16).to(device)
                    layer.register_buffer(f"m5_d{len(meta)}", d, persistent=False)
                    layer.register_buffer(f"m5_s{len(meta)}", None, persistent=False)
                    _count("head" if self.fp32 else "linear", d.numel() * 2)
                    meta.append((BF16, part.rows, part.cols))
                else:
                    custom_parts.append(part)
                    _count("head" if self.fp32 else "linear", part.nbytes)
                    meta.append(("custom", len(custom_parts) - 1, part.rows, part.cols))
                r = r1
            if r != layer.m5_rows and not (self.fp32 and r < layer.m5_rows):
                raise RuntimeError(f"{self.prefix}: checkpoint rows cover {r} of {layer.m5_rows} output rows")
            layer.m5_pad_rows = max(0, layer.m5_rows - r)
            layer.m5_custom_parts = custom_parts if len(custom_parts) else None
            layer.m5_meta = meta
            layer.m5_custom_src = []
            return
        src = sorted(layer.m5_src)
        if not src:
            raise RuntimeError(f"{self.prefix}: no GGUF rows attached by the mistral5_gguf loader")
        col_range = getattr(layer, "m5_col_range", None)
        full_cols = int(getattr(layer, "m5_full_cols", layer.m5_cols))
        device = _load_device()
        r = 0
        meta = []
        for r0, r1, gname, g0, g1 in src:
            if r0 != r:
                raise RuntimeError(f"{self.prefix}: output rows {r}..{r0} have no GGUF source")
            if g1 == g0:
                continue
            w = _weight(view, gname, g0, g1)
            if col_range is not None:
                if w.cols != full_cols:
                    raise RuntimeError(f"{self.prefix}: {gname} has {w.cols} columns, expected {full_cols}")
                w, used_fallback = w.slice_cols(col_range[0], col_range[1], fp32_fallback=self.fp32)
                if used_fallback:
                    STATS.setdefault("col_slice_dequant_fallback", []).append(f"{self.prefix}({gname})")
            elif w.cols != layer.m5_cols:
                raise RuntimeError(f"{self.prefix}: {gname} has {w.cols} columns, the module {layer.m5_cols}")
            q, rows, cols, nbytes = _attach(layer, len(meta), w.to(device), self.bf16)
            _count("head" if self.fp32 else "linear", nbytes)
            meta.append((q, rows, cols))
            r = r1
        if r != layer.m5_rows and not (self.fp32 and r < layer.m5_rows):
            # only the head may have rows without a source: its padded vocabulary, sliced off by the LogitsProcessor
            raise RuntimeError(f"{self.prefix}: GGUF rows cover {r} of {layer.m5_rows} output rows")
        layer.m5_pad_rows = max(0, layer.m5_rows - r)
        layer.m5_meta = meta
        layer.m5_src = []
        # Incrementally evict dead OS page-cache pages for GGUF linear tensors whose rows have
        # finished copying to VRAM so 32 GB hosts avoid boot-time swap spikes during load.
        plan = getattr(M5Loader, "OFFLOAD_PLAN", None)
        refcounts = getattr(M5Loader, "LINEAR_REFCOUNTS", None)
        if plan is not None and plan.active and isinstance(refcounts, dict):
            done_gnames: list[str] = []
            for _, _, gname, _, _ in src:
                rem = refcounts.get(gname, 0) - 1
                if rem <= 0:
                    refcounts.pop(gname, None)
                    done_gnames.append(gname)
                else:
                    refcounts[gname] = rem
            if done_gnames:
                from .offload import evict_gguf_tensor_pagecache

                ev = evict_gguf_tensor_pagecache(view, done_gnames)
                if ev > 0:
                    M5Loader.INCREMENTAL_EVICTED_BYTES = getattr(M5Loader, "INCREMENTAL_EVICTED_BYTES", 0) + ev

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        pad_rows = int(getattr(layer, "m5_pad_rows", 0))
        tp_size = int(getattr(layer, "tp_size", 1))
        if not layer.m5_meta:
            if self.fp32 and pad_rows > 0:
                y = x.new_zeros((*x.shape[:-1], layer.m5_rows), dtype=torch.float32)
            else:
                raise RuntimeError(f"{self.prefix}: no loaded weight parts")
        else:
            y = _run_parts(layer, x, self.fp32, self.bf16)
            if self.fp32 and tp_size > 1 and pad_rows > 0:
                # ParallelLMHead under TP > 1 gathers across ranks, so every rank must return exact m5_rows.
                y = torch.nn.functional.pad(y, (0, pad_rows))
        if bias is not None:
            y = y + bias
        return y


def _resolve_moe_expert_shard(layer, moe_config, num_experts: int, intermediate_size_per_partition: int,
                              global_num_experts: int, global_intermediate_size: int):
    """Return ``(expert_indices, expert_offset, global_E, expert_map, expected_E, expected_F)`` for MoE TP/EP.

    Under TP > 1 (ep_size == 1), shards intact experts across TP ranks rather than splitting F: keeps every
    ITQ block256 rotation and GGML quant block intact while matching vLLM's existing TP all-reduce exactly.
    Under EP > 1, honors ``layer.expert_map`` (contiguous or arbitrary placement) and optionally sub-shards
    across TP ranks if both ep_size > 1 and tp_size > 1.
    """
    from . import experts as ex

    tp_size = int(getattr(moe_config, "tp_size", 1)) if moe_config is not None else 1
    tp_rank = int(getattr(moe_config, "tp_rank", 0)) if moe_config is not None else 0
    ep_size = int(getattr(moe_config, "ep_size", 1)) if moe_config is not None else 1
    ep_rank = int(getattr(moe_config, "ep_rank", 0)) if moe_config is not None else 0

    if tp_size <= 1 and ep_size <= 1:
        return None, 0, None, None, num_experts, intermediate_size_per_partition

    if ep_size > 1:
        emap = getattr(layer, "expert_map", None)
        if emap is not None:
            emap_cpu = emap.detach().cpu().to(torch.int32).reshape(-1)
            local_pairs = sorted((int(loc), g) for g, loc in enumerate(emap_cpu.tolist()) if loc >= 0)
            ep_indices = [g for _, g in local_pairs]
        else:
            e0, e1 = ex.expert_shard_range(global_num_experts, ep_rank, ep_size)
            ep_indices = list(range(e0, e1))
        if tp_size > 1:
            sub0, sub1 = ex.expert_shard_range(len(ep_indices), tp_rank, tp_size)
            indices = ep_indices[sub0:sub1]
        else:
            indices = ep_indices
    else:
        e0, e1 = ex.expert_shard_range(global_num_experts, tp_rank, tp_size)
        indices = list(range(e0, e1))

    if indices and indices == list(range(indices[0], indices[0] + len(indices))):
        return range(indices[0], indices[0] + len(indices)), indices[0], global_num_experts, None, len(indices), global_intermediate_size
    local_map = torch.full((global_num_experts,), -1, dtype=torch.int32)
    for local_i, global_e in enumerate(indices):
        local_map[global_e] = local_i
    return indices, 0, global_num_experts, local_map, len(indices), global_intermediate_size


class M5ExpertsMethod(FusedMoEMethodBase):
    """Routed experts on kaiLLM's ``Relu2Experts`` (GPU expert stages of the GGUF), after the fork's routing."""

    def __init__(self, moe, prefix: str):
        super().__init__(moe)
        self.prefix = prefix
        from .runtime_patches import M5GGUFOverlapTag

        tp_size = int(getattr(moe, "tp_size", 1) or 1) if moe is not None else 1
        if tp_size == 1:
            self.experts_cls = M5GGUFOverlapTag

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype,
                       **extra_weight_attrs):
        layer.m5_block, layer.m5_relu2 = None, None
        layer.m5_shape = (int(num_experts), int(hidden_size), int(intermediate_size_per_partition))
        moe = self.moe
        tp_size = int(getattr(moe, "tp_size", 1)) if moe is not None else 1
        global_E = int(extra_weight_attrs.get("global_num_experts",
                                              getattr(moe, "num_experts", num_experts) if moe is not None else num_experts))
        global_F = int(getattr(moe, "intermediate_size", intermediate_size_per_partition * max(tp_size, 1))
                       if moe is not None else intermediate_size_per_partition)
        layer.m5_global_shape = (global_E, int(hidden_size), global_F)

    def get_fused_moe_quant_config(self, layer):
        return None

    def process_weights_after_loading(self, layer) -> None:
        if layer.m5_relu2 is not None:
            return
        if layer.m5_block is None:
            raise RuntimeError(f"{self.prefix}: no GGUF expert block attached by the mistral5_gguf loader")
        from . import experts as ex
        view = M5Loader.VIEW
        device = _load_device()
        E, L, F = layer.m5_shape
        global_E, _, global_F = getattr(layer, "m5_global_shape", (E, L, F))
        expert_indices, expert_offset, glob_E, emap, exp_E, exp_F = _resolve_moe_expert_shard(
            layer, self.moe, E, F, global_E, global_F
        )
        if emap is not None:
            emap = emap.to(device=device, dtype=torch.int32)
        before = _cuda_bytes()
        if hasattr(view, "build_experts"):
            relu2 = view.build_experts(
                layer.m5_block,
                clamp=M5Loader.CLAMP,
                device=device,
                round_dtype=torch.bfloat16,
                expert_indices=expert_indices,
                expert_offset=expert_offset,
                global_num_experts=glob_E,
                expert_map=emap,
            )
        else:
            up_name, down_name = (
                view.expert_tensor_names(layer.m5_block) if hasattr(view, "expert_tensor_names") else (None, None)
            )
            plan = getattr(M5Loader, "OFFLOAD_PLAN", None)
            if plan is not None and plan.is_block_offloaded(int(layer.m5_block)):
                from .offload import build_offloaded_m5_layer

                relu2 = build_offloaded_m5_layer(
                    view.reader, layer.m5_block, M5Loader.CLAMP, device=device, manifest=view.manifest,
                    round_dtype=torch.bfloat16, plan=plan, expert_indices=expert_indices,
                    expert_offset=expert_offset, global_num_experts=glob_E, expert_map=emap,
                    up_name=up_name, down_name=down_name,
                )
            else:
                relu2 = ex.layer_experts(
                    view.reader, layer.m5_block, M5Loader.CLAMP, device=device, manifest=view.manifest,
                    round_dtype=torch.bfloat16, expert_indices=expert_indices,
                    expert_offset=expert_offset, global_num_experts=glob_E, expert_map=emap,
                    up_name=up_name, down_name=down_name, view=view,
                )
        if (relu2.E, relu2.L, relu2.F) != (exp_E, L, exp_F):
            raise RuntimeError(f"{self.prefix}: GGUF experts {(relu2.E, relu2.L, relu2.F)} != "
                               f"expected {(exp_E, L, exp_F)}")
        _count("experts", _cuda_bytes() - before)
        layer.m5_relu2 = relu2

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        # `shared_experts` is not run here: without a modular kernel (`moe_kernel` None) the fork's runner never
        # orders them MK_INTERNAL_OVERLAPPED, and runs them itself (no overlap, or on its aux stream)
        return layer.m5_relu2.run(x, topk_ids, topk_weights).to(x.dtype)


class M5Router(nn.Module):
    """The MoE router as an FP32 GEMM on its stored weight (GGUFWeight or custom LinearPart)."""

    def __init__(self, w, bf16: bool):
        super().__init__()
        self.bf16 = bf16
        if isinstance(w, nn.Module):
            if bf16:
                dev = next((b.device for b in w.buffers()), torch.device("cpu"))
                d = w.dequantize_cpu().to(torch.bfloat16).to(dev)
                self.register_buffer("m5_d0", d, persistent=False)
                self.register_buffer("m5_s0", None, persistent=False)
                self.nbytes = d.numel() * 2
                self.m5_meta = [(BF16, w.rows, w.cols)]
            else:
                self.m5_custom_parts = nn.ModuleList([w])
                self.nbytes = int(w.nbytes)
                self.m5_meta = [("custom", 0, w.rows, w.cols)]
        else:
            q, rows, cols, self.nbytes = _attach(self, 0, w, bf16)
            self.m5_meta = [(q, rows, cols)]

    def forward(self, x: torch.Tensor):
        return _run_parts(self, x, True, self.bf16), None


def _cuda_bytes() -> int:
    if _load_device() != "cuda" or not torch.cuda.is_available():
        return 0
    torch.cuda.synchronize()
    return int(torch.cuda.memory_allocated())


def make_serve_dir(release: str | Path | None, out: str | Path, gguf: str | Path | None = None,
                   decode_bf16: bool = False) -> Path:
    """A fork model dir for a Mistral 5 checkpoint (GGUF file/split or EXL3/OXIL/Sushi directory):
    the release params.json without `quantization`, `converted`, `vision_encoder` and `oxil_quant`, plus
    `tekken.json` and `kaillm-gguf.json` binding the serve dir to that exact checkpoint."""
    release_p = Path(release) if release is not None else None
    out = Path(out)
    record = None if gguf is None else gguf_record(gguf, decode_bf16)
    old = read_record(out) if out.is_dir() else None
    if record is not None and old is not None and not (
            _same_files(old["parts"], record["parts"]) and old.get("files") == record["files"]
            and old.get("decode_bf16") == record["decode_bf16"]):
        raise ValueError(f"{out} records {old}, not {record}: one serve dir per GGUF and decode mode (vLLM keys "
                         f"its compiled-model cache by the serve dir); make another serve dir")
    out.mkdir(parents=True, exist_ok=True)

    p: dict | None = None
    tekken_src: Path | None = None
    if gguf is not None and Path(gguf).is_dir():
        gdir = Path(gguf)
        if (gdir / "tekken.json").is_file():
            tekken_src = gdir / "tekken.json"
        if (gdir / "params.json").is_file():
            p = json.loads((gdir / "params.json").read_text())
        else:
            view = open_checkpoint_view(gdir)
            try:
                if hasattr(view, "params_dict"):
                    p = dict(view.params_dict())
                if tekken_src is None and hasattr(view, "tekken_path"):
                    tp = view.tekken_path()
                    if tp is not None and Path(tp).is_file():
                        tekken_src = Path(tp)
            finally:
                if hasattr(view, "close"):
                    view.close()
    if p is None:
        if release_p is None or not (release_p / "params.json").is_file():
            raise FileNotFoundError(f"params.json not found in {release_p or gguf}")
        p = json.loads((release_p / "params.json").read_text())
    if tekken_src is None and release_p is not None and (release_p / "tekken.json").is_file():
        tekken_src = release_p / "tekken.json"

    for k in SERVE_DROP:
        p.pop(k, None)
    (out / "params.json").write_text(json.dumps(p, indent=1))
    tok = out / "tekken.json"
    if not tok.exists() and tekken_src is not None and tekken_src.exists():
        try:
            tok.symlink_to(tekken_src)
        except OSError:
            import shutil
            shutil.copy2(tekken_src, tok)
    if record is not None and old is None:
        (out / SERVE_RECORD).write_text(json.dumps(record, indent=1))
    return out


def _unfuse_gdp(mods: dict) -> int:
    """GDP layers: decay/beta through the `w_decay_beta` module (its GGUF type), not the fused BF16-weight paths."""
    n = 0
    for m in mods.values():
        if hasattr(m, "ll_bf16_decay_beta") and hasattr(m, "_use_fused_decode_prep"):
            m.ll_bf16_decay_beta = False
            m._use_fused_decode_prep = lambda metadata=None: False
            n += 1
    return n


def _patch_fused_ar_wide_residual() -> None:
    """Guard Mistral's CuTe DSL symmetric-memory all-reduce against non-P2P/PCIe
    multi-GPU setups (e.g. 2x RTX 5090) where `symm_mem.rendezvous` raises
    `RuntimeError: CUDA driver error: invalid device ordinal` (`cuMemSetAccess`)
    instead of `MnnvlUnavailableError`."""
    try:
        from vllm.models.mistral.mistral_large5.nvidia import (
            all_reduce_wide_residual as ar_mod,
        )
    except Exception:
        return
    orig = getattr(ar_mod, "_get_or_create_workspace", None)
    if orig is None or getattr(orig, "_kaillm_pcie_guarded", False):
        return

    def _safe_get_or_create_workspace(hidden_size: int, num_streams: int):
        try:
            return orig(hidden_size, num_streams)
        except RuntimeError as exc:
            msg = str(exc)
            if any(
                k in msg
                for k in (
                    "cuMemSetAccess",
                    "INVALID_DEVICE",
                    "invalid device",
                    "peer",
                    "symmetric",
                    "P2P",
                    "nvlink",
                )
            ):
                ar_mod.logger.warning(
                    "kaiLLM: fused symmetric-memory all-reduce unavailable on PCIe/non-P2P "
                    "topology (%s); falling back to standard TP all-reduce + Triton.",
                    msg.splitlines()[0],
                )
                try:
                    device_group = ar_mod.get_tp_group().device_group
                    ar_mod._WORKSPACE_CACHE[
                        (id(device_group), hidden_size, num_streams)
                    ] = None
                except Exception:
                    pass
                return None
            raise

    _safe_get_or_create_workspace._kaillm_pcie_guarded = True
    ar_mod._get_or_create_workspace = _safe_get_or_create_workspace


class M5Loader(BaseModelLoader):
    """`load_format="mistral5_gguf"`: the fork model's float parameters from the GGUF through its `load_weights`;
    linears, head, router and routed experts are given their GGUF tensors (rows) to load on the GPU in
    `process_weights_after_loading`; token_embd goes to pinned host memory."""

    VIEW = None
    CLAMP = None
    OFFLOAD_PLAN = None
    LINEAR_REFCOUNTS: dict[str, int] = {}
    INCREMENTAL_EVICTED_BYTES: int = 0

    def create_model(self, *args, **kwargs):
        _patch_fused_ar_wide_residual()
        return super().create_model(*args, **kwargs)

    def load_model(self, vllm_config, model_config):
        try:
            model = super().load_model(vllm_config, model_config)
            plan = M5Loader.OFFLOAD_PLAN
            if plan is not None and plan.active:
                if plan.adaptive_manager is not None:
                    plan.adaptive_manager.attach_to_model(model)
                from .offload import evict_dead_gguf_pagecache

                evicted = evict_dead_gguf_pagecache(M5Loader.VIEW, plan)
                total_ev = max(evicted, getattr(M5Loader, "INCREMENTAL_EVICTED_BYTES", 0))
                if total_ev > 0:
                    STATS["evicted_dead_pagecache_mib"] = round(total_ev / (1024 * 1024), 1)
                    STATS["incremental_evicted_pagecache_mib"] = round(
                        getattr(M5Loader, "INCREMENTAL_EVICTED_BYTES", 0) / (1024 * 1024), 1
                    )
            return model
        finally:
            v = M5Loader.VIEW
            if v is not None and hasattr(v, "close"):
                try:
                    v.close()
                except Exception:
                    pass

    def download_model(self, model_config) -> None:
        pass

    def load_weights(self, model: nn.Module, model_config) -> None:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
        from vllm.models.mistral.mistral_large5.nvidia.model import map_ml5_weight_name

        from . import gguf_weights as gw

        STATS.clear()
        cfg = model.config
        model_dir = getattr(model_config, "model", None)
        gguf_file = _gguf_path(model_dir, compile_cache=_compile_cached(model_config))
        view = open_checkpoint_view(gguf_file, max_forget=getattr(cfg, "wide_residual_max_forget", None))
        _check_params(view, model_dir, gguf_file)
        M5Loader.VIEW = view
        M5Loader.CLAMP = float(cfg.activation_tanh_clamp_scale)
        M5Loader.OFFLOAD_PLAN = None
        M5Loader.LINEAR_REFCOUNTS = {}
        M5Loader.INCREMENTAL_EVICTED_BYTES = 0
        bf16 = _decode_bf16()
        sub = blocks_of_sublayers(cfg.hybrid_layer_pattern)
        stacked = model._packed_weights_mapper().orig_to_new_stacked
        mods = dict(model.named_modules())

        def target(release_name: str):
            """(module, module path, leaf, shard) of a release tensor in the fork model, or None."""
            name = map_ml5_weight_name(release_name, sub)
            if name is None:
                return None
            for k, (new, shard) in stacked.items():
                if name.startswith(k):
                    path = new.rstrip(".")
                    return mods.get(path), path, name[len(k):], shard
            path, _, leaf = name.rpartition(".")
            return mods.get(path), path, leaf, None

        def is_router(t) -> bool:
            return t is not None and t[1].endswith(".gate") and t[2] == "weight"

        def is_matmul(t) -> bool:
            if t is None or t[0] is None or t[2] != "weight":
                return False
            qm = getattr(t[0], "quant_method", None)
            if isinstance(qm, M5LinearMethod):                    # the linears and the head (ParallelLMHead)
                return True
            # a linear the fork builds without the quant config: GDP's w_decay_beta, the indexer's wk_weights_proj
            # (the GDP conv filter, a MergedColumnParallelLinear, is a float parameter applied by the conv kernel)
            return (isinstance(t[0], LinearBase) and isinstance(qm, UnquantizedLinearMethod)
                    and not t[1].endswith(".conv1d"))

        floats, routers, adopted, skipped = [], {}, [], []
        placed = {"linear": 0, "router": 0, "experts": 0, "float": 0}
        is_custom_view = hasattr(view, "iter_float_weights") and hasattr(view, "build_experts")
        if is_custom_view:
            for sublayer in view.moe_sublayers():
                sample = f"layers.{sublayer}.experts.0.w1.weight"
                name = map_ml5_weight_name(sample, sub)
                if name is None:
                    skipped.append(f"layers.{sublayer}.experts")
                    continue
                path = name.rsplit(".", 3)[0]
                hits = [m for p, m in mods.items() if isinstance(m, RoutedExperts) and p.startswith(path)]
                if len(hits) != 1:
                    raise RuntimeError(f"layers.{sublayer}.experts: {len(hits)} RoutedExperts modules under {path}")
                hits[0].m5_block = int(sublayer)
                placed["experts"] += 1
            for rname in view.linear_release_names():
                t = target(rname)
                if t is None:
                    skipped.append(rname)
                    continue
                if is_router(t):
                    routers[t[1]] = rname
                    placed["router"] += 1
                    continue
                if not is_matmul(t):
                    raise RuntimeError(f"{rname}: expected matmul target, got {t[1]}.{t[2]}")
                mod, path, _, shard = t
                if not isinstance(mod.quant_method, M5LinearMethod):
                    M5LinearMethod.adopt(mod, path, bf16)
                    adopted.append(path)
                n_rows = int(view.linear_rows(rname))
                off, local_n, src_g0, src_g1 = _plan_linear_shard(mod, shard, 0, n_rows)
                mod.m5_custom_src.append((off, off + local_n, rname, src_g0, src_g1))
                placed["linear"] += 1
            for rname, val in view.iter_float_weights():
                t = target(rname)
                if t is None:
                    skipped.append(rname)
                    continue
                floats.append((rname, val))
                placed["float"] += 1
        else:
            for gname, entry in view.entries.items():
                kind = entry[0]
                if kind == "experts":
                    sample = view.release_names_of(gname)[0]
                    name = map_ml5_weight_name(sample, sub)
                    if name is None:                                  # not in this model (the MTP drafter's experts)
                        skipped.append(gname)
                        continue
                    path = name.rsplit(".", 3)[0]                     # model.layers.N.mlp.experts
                    hits = [m for p, m in mods.items() if isinstance(m, RoutedExperts) and p.startswith(path)]
                    if len(hits) != 1:
                        raise RuntimeError(f"{gname}: {len(hits)} RoutedExperts modules under {path}")
                    blk = (
                        view.block_of_expert_tensor(gname)
                        if hasattr(view, "block_of_expert_tensor")
                        else int(gname.split(".")[1])
                    )
                    if hits[0].m5_block not in (None, blk):
                        raise RuntimeError(f"{gname}: {path} already has block {hits[0].m5_block}")
                    hits[0].m5_block = blk
                    placed["experts"] += 1
                    continue
                if gname == "token_embd.weight":
                    continue
                names = view.release_names_of(gname)
                tg = [target(n) for n in names]
                if all(t is None for t in tg):                        # not in this model (the MTP drafter)
                    skipped.append(gname)
                    continue
                if any(is_router(t) for t in tg):
                    (mod, path, _, _), = tg
                    routers[path] = gname
                    placed["router"] += 1
                    continue
                mm = [is_matmul(t) for t in tg]
                if any(mm):
                    if not all(mm):
                        raise RuntimeError(f"{gname}: mixes matmul and parameter targets {[t and t[1] for t in tg]}")
                    rows = view.matmul_rows(gname)
                    if rows is None or len(rows) != len(tg):
                        raise RuntimeError(f"{gname}: a {kind} entry cannot feed linear rows")
                    g = 0
                    for (mod, path, _, shard), n in zip(tg, rows):
                        if not isinstance(mod.quant_method, M5LinearMethod):
                            M5LinearMethod.adopt(mod, path, bf16)
                            adopted.append(path)
                        off, local_n, src_g0, src_g1 = _plan_linear_shard(mod, shard, g, n)
                        mod.m5_src.append((off, off + local_n, gname, src_g0, src_g1))
                        M5Loader.LINEAR_REFCOUNTS[gname] = M5Loader.LINEAR_REFCOUNTS.get(gname, 0) + 1
                        g += n
                    placed["linear"] += 1
                    continue
                floats += view.release_values(gname)
                placed["float"] += 1
        unfused = _unfuse_gdp(mods)

        want = {f"{t[1]}.{t[2]}" for t in (target(n) for n, _ in floats) if t is not None}
        loaded = set(model.load_weights(iter(floats)) or ())
        not_loaded = sorted(want - loaded)
        if not_loaded:
            raise RuntimeError(f"the fork did not load {len(not_loaded)} checkpoint float tensors: {not_loaded[:8]}")
        _count("float_params", sum(p.numel() * p.element_size() for n, p in model.named_parameters()
                                   if n in want and p.is_cuda))

        device = _load_device()
        for path, gname in routers.items():
            parent, _, leaf = path.rpartition(".")
            if is_custom_view:
                rw = view.linear_part(gname, device=device)
            else:
                rw = _weight(view, gname, 0, int(view.tensors[gname].shape[1])).to(device)
            router = M5Router(rw, bf16)
            _count("router", router.nbytes)
            setattr(mods[parent], leaf, router)
        _host_embedding(model, view)
        if not is_custom_view:
            from .offload import evict_gguf_tensor_pagecache, plan_m5_offload

            emb_gname = view.raw_tensor_name("token_embd.weight") if hasattr(view, "raw_tensor_name") else "token_embd.weight"
            emb_ev = evict_gguf_tensor_pagecache(view, (emb_gname,))
            if emb_ev > 0:
                M5Loader.INCREMENTAL_EVICTED_BYTES += emb_ev
            M5Loader.OFFLOAD_PLAN = plan_m5_offload(model, view, device=device, decode_bf16=bf16)
            if M5Loader.OFFLOAD_PLAN.active:
                STATS["expert_offload"] = M5Loader.OFFLOAD_PLAN.summary
        # the fork's FP32 head (`head_dtype` float32, params `unemb_logits_in_fp32`) is `torch.mm(h, W.T,
        # out_dtype=float32)` on an unquantized lm_head; M5LinearMethod(fp32=True) computes those FP32 logits itself
        # on the head's stored type (BF16 activations exactly, FP32 accumulation), so the processor calls it directly
        lp = getattr(model, "logits_processor", None)
        if lp is not None and getattr(lp, "head_dtype", None) is not None:
            STATS["head_dtype_cleared"] = str(lp.head_dtype)
            lp.head_dtype = None
        tp_size, tp_rank = _tp_info()
        n_parts = (
            len(getattr(view, "safetensors_files", ()))
            if is_custom_view
            else len(getattr(view.reader, "parts", [0]))
        )
        STATS.update(placed=placed, float_tensors=len(floats), adopted=adopted, skipped=skipped, gdp_unfused=unfused,
                     decode_bf16=bf16, gguf=gguf_file, gguf_arch=view.ARCH, tp_size=tp_size, tp_rank=tp_rank,
                     gguf_parts=n_parts, types=_type_counts(view))
        if hasattr(view, "stats"):
            STATS["snap"] = view.stats.get("snap", {})
            STATS["skipped"] = skipped + list(getattr(view, "skipped", []))
        elif hasattr(view, "skipped"):
            STATS["skipped"] = skipped + list(getattr(view, "skipped", []))
        _log_load()


def _check_params(view, model_dir, path) -> None:
    """Validate a nemochonk / Maya GGUF's key-values against the serve dir's params.json."""
    from . import gguf_weights as gw
    from . import read_params
    if model_dir is None or view.ARCH not in ("nemochonk", "nemochonk_maya", "nemochonk_ampint"):
        return
    params = read_params(model_dir)
    if params is None:
        return
    if hasattr(view, "hparam_mismatches"):
        bad = view.hparam_mismatches(params)
    else:
        from .nemochonk_view import hparam_mismatches
        bad = hparam_mismatches(view.kv, params)
    if bad:
        raise RuntimeError(f"{path} does not match {model_dir}/params.json: " + "; ".join(bad[:6]))


def _type_counts(view) -> dict:
    """Stored quantization/dtype counts of the served tensors: {type: count}."""
    if hasattr(view, "type_counts"):
        return dict(view.type_counts())
    out: dict = {}
    for gname in view.entries:
        t = view.gguf_type(gname)
        out[t] = out.get(t, 0) + 1
    return out


def _tp_info() -> tuple[int, int]:
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            tensor_model_parallel_is_initialized,
        )
        if tensor_model_parallel_is_initialized():
            return int(get_tensor_model_parallel_world_size()), int(get_tensor_model_parallel_rank())
    except Exception:
        pass
    return 1, 0


def _log_load() -> None:
    from vllm.logger import init_logger
    s = {k: STATS.get(k) for k in ("gguf", "gguf_arch", "gguf_parts", "tp_size", "tp_rank", "decode_bf16",
                                   "placed", "types", "snap", "embedding_type", "col_slice_dequant_fallback",
                                   "cuda_bytes")}
    init_logger("vllm.kaillm.mistral5").info("kaiLLM mistral5_gguf load: %s", json.dumps(s, default=str))


def _shard_offset(mod, shard) -> int:
    if shard is None:
        return 0
    if isinstance(shard, str) and hasattr(mod, "_get_shard_offset_mapping"):
        off = mod._get_shard_offset_mapping(shard)
        if off is None:
            raise RuntimeError(f"{type(mod).__name__} has no output offset for shard {shard!r}")
        return int(off)
    sizes = list(getattr(mod, "output_sizes", None) or [])
    if isinstance(shard, str):
        shard = "qkv".index(shard)
    if not sizes or shard >= len(sizes):
        raise RuntimeError(f"{type(mod).__name__} has no output size for shard {shard}")
    tp_size = int(getattr(mod, "tp_size", 1))
    return int(sum(s // tp_size for s in sizes[:shard]))


def _plan_linear_shard(mod, shard, g: int, n: int) -> tuple[int, int, int, int]:
    """Compute ``(local_off, local_n, src_g0, src_g1)`` for a release sub-matrix of ``n`` rows at offset ``g``.

    Supports QKVParallelLinear (including replicated KV heads when total_num_kv_heads < tp_size),
    MergedColumnParallelLinear (including adopted linears and disable_tp=True), ColumnParallelLinear,
    ParallelLMHead (via shard_indices), RowParallelLinear (full rows; cols sliced in process_weights_after_loading),
    and ReplicatedLinear / TP=1.
    """
    tp_size = int(getattr(mod, "tp_size", 1))
    tp_rank = int(getattr(mod, "tp_rank", 0))

    if isinstance(shard, str):
        # QKVParallelLinear (e.g. DSA qkv_proj with total_num_kv_heads=1 -> Q sharded, K/V replicated)
        if hasattr(mod, "_get_shard_offset_mapping") and hasattr(mod, "_get_shard_size_mapping"):
            off = mod._get_shard_offset_mapping(shard)
            local_n = mod._get_shard_size_mapping(shard)
            if off is None or local_n is None:
                raise RuntimeError(f"{type(mod).__name__} has no shard mapping for {shard!r}")
            off, local_n = int(off), int(local_n)
            kv_replicas = int(getattr(mod, "num_kv_head_replicas", 1))
            shard_rank = tp_rank if shard == "q" else tp_rank // kv_replicas
            src_g0 = g + shard_rank * local_n
            src_g1 = src_g0 + local_n
            if src_g1 > g + n:
                raise RuntimeError(f"{type(mod).__name__} shard {shard!r}: slice [{src_g0 - g}, {src_g1 - g}) "
                                   f"exceeds GGUF rows {n}")
            return off, local_n, src_g0, src_g1
        off = _shard_offset(mod, shard)
        return off, n, g, g + n

    if shard is not None:
        # MergedColumnParallelLinear (e.g. GDP wqkv_gate, adopted w_decay_beta / wk_weights_proj)
        sizes = list(getattr(mod, "output_sizes", None) or [])
        if not sizes or shard >= len(sizes):
            raise RuntimeError(f"{type(mod).__name__} has no output size for shard {shard}")
        if sizes[shard] != n:
            raise RuntimeError(f"{type(mod).__name__} shard {shard}: expected {sizes[shard]} rows, got {n}")
        if sizes[shard] % tp_size != 0:
            raise RuntimeError(f"{type(mod).__name__} shard {shard} ({sizes[shard]} rows) not divisible by "
                               f"tp_size={tp_size}")
        local_n = sizes[shard] // tp_size
        off = int(sum(s // tp_size for s in sizes[:shard]))
        src_g0 = g + tp_rank * local_n
        return off, local_n, src_g0, src_g0 + local_n

    # ParallelLMHead (VocabParallelEmbedding subclass)
    si = getattr(mod, "shard_indices", None)
    if si is not None:
        v0, v1 = int(si.org_vocab_start_index), int(si.org_vocab_end_index)
        if v1 > n:
            raise RuntimeError(f"{type(mod).__name__}: shard_indices [{v0}, {v1}) exceeds GGUF rows {n}")
        return 0, v1 - v0, g + v0, g + v1

    # RowParallelLinear: full rows (input columns sliced in process_weights_after_loading)
    if getattr(mod, "m5_col_range", None) is not None:
        return 0, n, g, g + n

    # ColumnParallelLinear (non-stacked, e.g. dense FFN w1, shared_experts.w1)
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    if isinstance(mod, ColumnParallelLinear) and tp_size > 1:
        if n % tp_size != 0:
            raise RuntimeError(f"{type(mod).__name__}: output rows {n} not divisible by tp_size={tp_size}")
        local_n = n // tp_size
        src_g0 = g + tp_rank * local_n
        return 0, local_n, src_g0, src_g0 + local_n

    return 0, n, g, g + n


def _host_embedding(model: nn.Module, view) -> None:
    """token_embd as a BF16 table in pinned host memory, gathered by the GPU (the table is not in the on-GPU bytes):
    supports GGUF `token_embd.weight` and custom directory views (`embedding_bf16_words`: EXL3 trellis,
    OXIL BF16, Sushi FAST6-G1). Under TP > 1, each rank decodes and pins only its VocabParallelEmbedding shard."""
    from ..host_tables import host_alias
    from . import gguf_weights as gw
    emb = getattr(model.model, "embed_tokens", None)
    if emb is None or getattr(emb, "weight", None) is None:
        return
    si = getattr(emb, "shard_indices", None)
    tp_size = int(getattr(emb, "tp_size", 1))
    if hasattr(view, "embedding_bf16_words"):
        vocab, hidden = view.embedding_shape()
        if si is not None and tp_size > 1:
            v0, v1 = int(si.org_vocab_start_index), int(si.org_vocab_end_index)
            local_vocab = v1 - v0
            if hidden != emb.weight.shape[1] or v1 > vocab or local_vocab > emb.weight.shape[0]:
                raise RuntimeError(f"token_embd shard [{v0}, {v1}) of {(vocab, hidden)} does not fit "
                                   f"embed_tokens {tuple(emb.weight.shape)}")
            words = view.embedding_bf16_words(row_start=v0, row_end=v1)
            pad_rows = emb.weight.shape[0] - local_vocab
        else:
            if hidden != emb.weight.shape[1] or vocab > emb.weight.shape[0]:
                raise RuntimeError(f"token_embd {(vocab, hidden)} does not fit embed_tokens {tuple(emb.weight.shape)}")
            words = view.embedding_bf16_words()
            pad_rows = emb.weight.shape[0] - vocab
        STATS["embedding_type"] = str(getattr(view, "embedding_type", "CUSTOM"))
    else:
        t = view.tensors["token_embd.weight"]
        vocab, hidden = int(t.shape[1]), int(t.shape[0])
        if si is not None and tp_size > 1:
            v0, v1 = int(si.org_vocab_start_index), int(si.org_vocab_end_index)
            local_vocab = v1 - v0
            if hidden != emb.weight.shape[1] or v1 > vocab or local_vocab > emb.weight.shape[0]:
                raise RuntimeError(f"token_embd shard [{v0}, {v1}) of {(vocab, hidden)} does not fit "
                                   f"embed_tokens {tuple(emb.weight.shape)}")
            words = gw.bf16_words(t, row_start=v0, row_end=v1)
            pad_rows = emb.weight.shape[0] - local_vocab
        else:
            if hidden != emb.weight.shape[1] or vocab > emb.weight.shape[0]:
                raise RuntimeError(f"token_embd {(vocab, hidden)} does not fit embed_tokens {tuple(emb.weight.shape)}")
            words = gw.bf16_words(t)
            pad_rows = emb.weight.shape[0] - vocab
        STATS["embedding_type"] = view.gguf_type("token_embd.weight")
    if pad_rows > 0:
        words = torch.cat([words, torch.zeros(pad_rows, hidden, dtype=torch.int16)])
    table = host_alias(words).view(torch.bfloat16)
    del emb.weight
    emb.weight = nn.Parameter(table, requires_grad=False)
    STATS["host_embedding_bytes"] = int(words.numel() * 2)


def register() -> None:
    """Register the `mistral5_gguf` quantization config and model loader with vLLM (once per process)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from ..inkling.ggml_types import ensure_gguf_new_types
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.model_loader import register_model_loader
    ensure_gguf_new_types()
    register_quantization_config(QUANT)(M5GGUFConfig)
    register_model_loader(QUANT)(M5Loader)
    _REGISTERED = True
