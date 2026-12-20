# SPDX-License-Identifier: Apache-2.0
"""A Mistral 5 GGUF served by Mistral's vLLM fork on kaiLLM's kernels: a mistral5 file (m5-forge Dondon /
Chimachima) or a nemochonk file (upstream llama.cpp's layout: the public GGUFs, m5-forge's nemochonk copies), whole
or split (`gguf-split` parts, given the first).

    make_serve_dir(<release dir>, <serve dir>, gguf=<gguf>)
    KAILLM_RUNTIME_FAMILY=mistral5 KAILLM_MISTRAL5_GGUF=1 vllm serve <serve dir> --tokenizer-mode mistral \
        --config-format mistral --load-format mistral5_gguf --quantization mistral5_gguf ...

With KAILLM_MISTRAL5_GGUF set, the plugin's `register()` registers the `mistral5_gguf` quantization config and model
loader in every vLLM process (the CLI's parser included).  Its value is "1" (serve the GGUF the serve dir names,
`kaillm-gguf.json`) or a GGUF path (in process: `serve.register()`, then `LLM(model=<serve dir>,
tokenizer_mode="mistral", config_format="mistral", load_format="mistral5_gguf", quantization="mistral5_gguf")`).

The serve dir holds the release params.json without `quantization` and `converted` (the release's MXFP8 trunk /
packed-MXFP4 experts recipe, from which the fork infers its own quantization config) and `vision_encoder`
(text-only `MistralLarge5ForCausalLM`), plus tekken.json (`make_serve_dir`).  A nemochonk file's key-values must
match that params.json (`nemochonk_view.hparam_mismatches`).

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
SERVE_DROP = ("quantization", "converted", "vision_encoder")    # params.json keys a GGUF serve dir leaves out
SERVE_RECORD = "kaillm-gguf.json"     # the serve dir's GGUF (make_serve_dir(..., gguf=...))
STATS: dict = {}                      # what the loader placed where, and the CUDA bytes per kind
_REGISTERED = False


def _env_gguf() -> str | None:
    """KAILLM_MISTRAL5_GGUF as a GGUF path; None when it is unset or a plain switch (1 / true / yes / on)."""
    from . import gguf_serving_enabled

    v = os.environ.get(ENV_GGUF, "").strip()
    if not gguf_serving_enabled() or v.lower() in ("1", "true", "yes", "on"):
        return None
    return v


def _gguf_path(model_dir: str | os.PathLike | None = None) -> str:
    """The GGUF to serve: KAILLM_MISTRAL5_GGUF's path, else the one the serve dir records."""
    p = _env_gguf()
    if p:
        return p
    record = None if model_dir is None else Path(model_dir) / SERVE_RECORD
    if record is not None and record.is_file():
        return str(json.loads(record.read_text())["gguf"])
    raise ValueError(f"{QUANT}: set {ENV_GGUF} to the GGUF, or serve a dir made by make_serve_dir(..., gguf=...) "
                     f"with {ENV_GGUF}=1")


def _decode_bf16() -> bool:
    return os.environ.get(ENV_BF16, "0") not in ("", "0")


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
    """The "before" arm: a GPU ``GGUFWeight`` decoded to a BF16 matrix (kaiLLM's dequantization to FP32, times the
    row scale of a scaled type, rounded once to BF16)."""
    from .. import ops
    from .linear import FLOAT_DTYPES
    if w.qtype in FLOAT_DTYPES:
        return w.data.to(torch.bfloat16)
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
        layer.m5_src, layer.m5_meta = [], None

    @classmethod
    def adopt(cls, layer, prefix: str, bf16: bool) -> "M5LinearMethod":
        """Take over a linear the fork built without a quant config (its BF16 weight is dropped unused)."""
        rows, cols = (int(s) for s in layer.weight.shape)
        del layer.weight
        m = cls(prefix, fp32=False, bf16=bf16)
        layer.m5_rows, layer.m5_cols = rows, cols
        layer.m5_src, layer.m5_meta = [], None
        layer.quant_method = m
        return m

    def process_weights_after_loading(self, layer) -> None:
        if layer.m5_meta is not None:
            return
        view = M5Loader.VIEW
        src = sorted(layer.m5_src)
        if not src:
            raise RuntimeError(f"{self.prefix}: no GGUF rows attached by the mistral5_gguf loader")
        r = 0
        meta = []
        for i, (r0, r1, gname, g0, g1) in enumerate(src):
            if r0 != r:
                raise RuntimeError(f"{self.prefix}: output rows {r}..{r0} have no GGUF source")
            w = _weight(view, gname, g0, g1)
            if w.cols != layer.m5_cols:
                raise RuntimeError(f"{self.prefix}: {gname} has {w.cols} columns, the module {layer.m5_cols}")
            q, rows, cols, nbytes = _attach(layer, i, w.to("cuda"), self.bf16)
            _count("head" if self.fp32 else "linear", nbytes)
            meta.append((q, rows, cols))
            r = r1
        if r != layer.m5_rows and not (self.fp32 and r < layer.m5_rows):
            # only the head may have rows without a source: its padded vocabulary, sliced off by the LogitsProcessor
            raise RuntimeError(f"{self.prefix}: GGUF rows cover {r} of {layer.m5_rows} output rows")
        layer.m5_meta = meta
        layer.m5_src = []

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        y = _run_parts(layer, x, self.fp32, self.bf16)
        if bias is not None:
            y = y + bias
        return y


class M5ExpertsMethod(FusedMoEMethodBase):
    """Routed experts on kaiLLM's ``Relu2Experts`` (GPU expert stages of the GGUF), after the fork's routing."""

    def __init__(self, moe, prefix: str):
        super().__init__(moe)
        self.prefix = prefix

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype,
                       **extra_weight_attrs):
        layer.m5_block, layer.m5_relu2 = None, None
        layer.m5_shape = (int(num_experts), int(hidden_size), int(intermediate_size_per_partition))

    def get_fused_moe_quant_config(self, layer):
        return None

    def process_weights_after_loading(self, layer) -> None:
        if layer.m5_relu2 is not None:
            return
        if layer.m5_block is None:
            raise RuntimeError(f"{self.prefix}: no GGUF expert block attached by the mistral5_gguf loader")
        from . import experts as ex
        view = M5Loader.VIEW
        before = _cuda_bytes()
        relu2 = ex.layer_experts(view.reader, layer.m5_block, M5Loader.CLAMP, device="cuda", manifest=view.manifest,
                                 round_dtype=torch.bfloat16)
        E, L, F = layer.m5_shape
        if (relu2.E, relu2.L, relu2.F) != (E, L, F):
            raise RuntimeError(f"{self.prefix}: GGUF experts {(relu2.E, relu2.L, relu2.F)} != module {(E, L, F)}")
        _count("experts", _cuda_bytes() - before)
        layer.m5_relu2 = relu2

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        # `shared_experts` is not run here: without a modular kernel (`moe_kernel` None) the fork's runner never
        # orders them MK_INTERNAL_OVERLAPPED, and runs them itself (no overlap, or on its aux stream)
        return layer.m5_relu2.run(x, topk_ids, topk_weights).to(x.dtype)


class M5Router(nn.Module):
    """The MoE router as an FP32 GEMM on its stored GGUF type (`GateLinear`'s call convention: (logits, None))."""

    def __init__(self, w, bf16: bool):
        super().__init__()
        self.bf16 = bf16
        q, rows, cols, self.nbytes = _attach(self, 0, w, bf16)
        self.m5_meta = [(q, rows, cols)]

    def forward(self, x: torch.Tensor):
        return _run_parts(self, x, True, self.bf16), None


def _cuda_bytes() -> int:
    torch.cuda.synchronize()
    return int(torch.cuda.memory_allocated())


def make_serve_dir(release: str | Path, out: str | Path, gguf: str | Path | None = None) -> Path:
    """A fork model dir for a GGUF: the release params.json without `quantization`, `converted` and
    `vision_encoder`; tekken.json.  ``gguf`` (a file, or any part of a split GGUF): recorded in `kaillm-gguf.json`
    (absolute paths of every part), the GGUF the loader serves under KAILLM_MISTRAL5_GGUF=1."""
    release, out = Path(release), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = json.loads((release / "params.json").read_text())
    for k in SERVE_DROP:
        p.pop(k, None)
    (out / "params.json").write_text(json.dumps(p, indent=1))
    tok = out / "tekken.json"
    if not tok.exists() and (release / "tekken.json").exists():
        tok.symlink_to(release / "tekken.json")
    if gguf is not None:
        from . import gguf_weights as gw
        parts = gw.gguf_parts(os.path.abspath(gguf))
        (out / SERVE_RECORD).write_text(json.dumps({"gguf": parts[0], "parts": parts}, indent=1))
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


class M5Loader(BaseModelLoader):
    """`load_format="mistral5_gguf"`: the fork model's float parameters from the GGUF through its `load_weights`;
    linears, head, router and routed experts are given their GGUF tensors (rows) to load on the GPU in
    `process_weights_after_loading`; token_embd goes to pinned host memory."""

    VIEW = None
    CLAMP = None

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
        gguf_file = _gguf_path(model_dir)
        view = gw.open_release(gguf_file, max_forget=getattr(cfg, "wide_residual_max_forget", None))
        _check_params(view, model_dir, gguf_file)
        M5Loader.VIEW = view
        M5Loader.CLAMP = float(cfg.activation_tanh_clamp_scale)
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
                blk = int(gname.split(".")[1])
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
                    off = _shard_offset(mod, shard)
                    mod.m5_src.append((off, off + n, gname, g, g + n))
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
            raise RuntimeError(f"the fork did not load {len(not_loaded)} GGUF float tensors: {not_loaded[:8]}")
        _count("float_params", sum(p.numel() * p.element_size() for n, p in model.named_parameters()
                                   if n in want and p.is_cuda))

        for path, gname in routers.items():
            parent, _, leaf = path.rpartition(".")
            router = M5Router(_weight(view, gname, 0, int(view.tensors[gname].shape[1])).to("cuda"), bf16)
            _count("router", router.nbytes)
            setattr(mods[parent], leaf, router)
        _host_embedding(model, view)
        # the fork's FP32 head (`head_dtype` float32, params `unemb_logits_in_fp32`) is `torch.mm(h, W.T,
        # out_dtype=float32)` on an unquantized lm_head; M5LinearMethod(fp32=True) computes those FP32 logits itself
        # on the head's GGUF type (BF16 activations exactly, FP32 accumulation), so the processor calls it directly
        lp = getattr(model, "logits_processor", None)
        if lp is not None and getattr(lp, "head_dtype", None) is not None:
            STATS["head_dtype_cleared"] = str(lp.head_dtype)
            lp.head_dtype = None
        STATS.update(placed=placed, float_tensors=len(floats), adopted=adopted, skipped=skipped, gdp_unfused=unfused,
                     decode_bf16=bf16, gguf=gguf_file, gguf_arch=view.ARCH,
                     gguf_parts=len(getattr(view.reader, "parts", [0])), types=_type_counts(view))
        if hasattr(view, "stats"):
            STATS["snap"] = view.stats["snap"]
            STATS["skipped"] = skipped + list(getattr(view, "skipped", []))
        _log_load()


def _check_params(view, model_dir, path) -> None:
    """A nemochonk file's key-values against the serve dir's params.json (the model the fork builds)."""
    from . import gguf_weights as gw
    from . import read_params
    if view.ARCH == gw.ARCH or model_dir is None:
        return
    params = read_params(model_dir)
    if params is None:
        return
    from .nemochonk_view import hparam_mismatches
    bad = hparam_mismatches(view.kv, params)
    if bad:
        raise RuntimeError(f"{path} does not match {model_dir}/params.json: " + "; ".join(bad[:6]))


def _type_counts(view) -> dict:
    """GGML types of the served tensors: {type: count}."""
    out: dict = {}
    for gname in view.entries:
        t = view.gguf_type(gname)
        out[t] = out.get(t, 0) + 1
    return out


def _log_load() -> None:
    from vllm.logger import init_logger
    s = {k: STATS.get(k) for k in ("gguf", "gguf_arch", "gguf_parts", "placed", "types", "snap", "embedding_type",
                                   "cuda_bytes")}
    init_logger("vllm.kaillm.mistral5").info("kaiLLM mistral5_gguf load: %s", json.dumps(s, default=str))


def _shard_offset(mod, shard) -> int:
    if shard is None:
        return 0
    sizes = list(getattr(mod, "output_sizes", None) or [])
    if isinstance(shard, str):
        shard = "qkv".index(shard)
    if not sizes or shard >= len(sizes):
        raise RuntimeError(f"{type(mod).__name__} has no output size for shard {shard}")
    return int(sum(sizes[:shard]))


def _host_embedding(model: nn.Module, view) -> None:
    """token_embd as a BF16 table in pinned host memory, gathered by the GPU (the table is not in the on-GPU bytes):
    a BF16 table's bytes, or any other type's exact dequantization rounded once to BF16 (``gguf_weights.bf16_words``,
    on the CPU)."""
    from ..host_tables import host_alias
    from . import gguf_weights as gw
    emb = model.model.embed_tokens
    t = view.tensors["token_embd.weight"]
    vocab, hidden = int(t.shape[1]), int(t.shape[0])
    if hidden != emb.weight.shape[1] or vocab > emb.weight.shape[0]:
        raise RuntimeError(f"token_embd {(vocab, hidden)} does not fit embed_tokens {tuple(emb.weight.shape)}")
    words = gw.bf16_words(t)
    STATS["embedding_type"] = view.gguf_type("token_embd.weight")
    if vocab < emb.weight.shape[0]:
        words = torch.cat([words, torch.zeros(emb.weight.shape[0] - vocab, hidden, dtype=torch.int16)])
    table = host_alias(words).view(torch.bfloat16)
    del emb.weight
    emb.weight = nn.Parameter(table, requires_grad=False)
    STATS["host_embedding_bytes"] = int(words.numel() * 2)


def register() -> None:
    """Register the `mistral5_gguf` quantization config and model loader with vLLM (once per process)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.model_loader import register_model_loader
    register_quantization_config(QUANT)(M5GGUFConfig)
    register_model_loader(QUANT)(M5Loader)
    _REGISTERED = True
