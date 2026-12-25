# SPDX-License-Identifier: Apache-2.0
"""Runtime hooks for `compatible-vllm`'s `qwen4_exp` model family.

Keeps `vllm-overrides` untouched by applying minimal, idempotent patches at plugin
registration time:
1. Intercepts `Qwen4ExpNGramEmbedding.__init__` when `config.qwen4_engram_table` is
   set, replacing the 40.96 GB BF16 allocation with `Qwen4GGUFHostNGramEmbedding`
   (0 MiB VRAM host-mmap lookup, UVA-pinned or demand-paged CPU mmap) and loading
   exact GGUF `ple_*` hash buffers.
2. Propagates `quant_config` to `embed_tokens` and `lm_head` in `Qwen4ExpModel`,
   `Qwen4ExpForCausalLM`, `Qwen4ExpMultiTokenPredictor`, and `Qwen4ExpMTP` when
   `quant_config` is `GGUFConfig` (keeps `IQ4_NL` embed + `Q5_K` lm_head quantized,
   saving ~1.4 GiB VRAM).
3. Adds `"indexer.index_qk_proj"` to `Qwen4ExpMTP.packed_modules_mapping["qkv_proj"]`
   so MTP's fused QSA QKV+indexer linear matches `Qwen4ExpForCausalLM`.
4. Enables `sm_75` FP16 & TU116 `NO_TC` safety (`HyperConnectionConfig.params_dtype`,
   FP16 QSA/indexer/cache support, bypassing the false FlashAttention check on sm_75,
   routing QSA kernels to `qsa_sm75`, and `SparseIndexerTopk` torch fallback if
   `persistent_topk` is unsupported on `sm_75`).
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import os
import re
import sys
import threading
from functools import wraps

import numpy as np
import torch

from .engram import Qwen4GGUFHostNGramEmbedding, Qwen4HostEngramTable

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)
_INSTALLED = False
_DFLASH2_ACTIVE = [False]


def _downgrade_cudagraph_mode_for_eager_breaks(vllm_config, reason: str) -> bool:
    """Switch FULL* cudagraph modes to PIECEWISE (or NONE) when eager breaks are required.

    Demand-paged host-mmap Engram prefetch (`supports_prefetch=True`) and CPU-offloaded
    MoE experts rely on `@eager_break_during_capture`, which is only active when
    `CudaGraphManager.use_breakable_cg` is True (i.e. PIECEWISE + `VLLM_USE_BREAKABLE_CUDAGRAPH=1`).
    Under `FULL` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE`, raw `torch.cuda.graph(...)`
    capture runs host-sync D2H copies inside capture and fails.
    """
    comp = getattr(vllm_config, "compilation_config", None)
    mode = getattr(comp, "cudagraph_mode", None)
    if mode is None:
        return False
    has_full = (
        bool(mode.has_full_cudagraphs())
        if hasattr(mode, "has_full_cudagraphs")
        else "FULL" in getattr(mode, "name", str(mode)).upper()
    )
    if not has_full:
        return False
    try:
        from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled

        breakable = bool(is_breakable_cudagraph_enabled())
    except ImportError:
        breakable = os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH", "0") == "1"
    try:
        from vllm.config.compilation import CUDAGraphMode

        target = CUDAGraphMode.PIECEWISE if breakable else CUDAGraphMode.NONE
    except ImportError:
        target = "PIECEWISE" if breakable else "NONE"
    # Vision plus paged Engram can need full eager mode when draft experts spill
    # to host RAM on tight-VRAM GPUs. Opt-in per deployment.
    # CPU-offloaded MoE experts also break inside layer 0's MLP while Qwen4's async
    # Engram prefetch stream is still unjoined until layer 1/2, causing CUDA piecewise
    # capture to fail with cudaErrorStreamCaptureUnjoined (and PCIe-bound MoE streaming
    # gains nothing from piecewise graph capture while consuming precious tight-VRAM headroom).
    if os.getenv("KAILLM_QWEN4_VISION_EAGER") == "1" or (
        "cpu-offloaded moe" in reason.lower()
        and os.getenv("KAILLM_QWEN4_OFFLOAD_PIECEWISE", "0") != "1"
    ):
        target = getattr(type(mode), "NONE", "NONE")
    prev_name = getattr(mode, "name", str(mode))
    new_name = getattr(target, "name", str(target))
    comp.cudagraph_mode = target
    trim_note = ""
    if new_name == "PIECEWISE":
        # PIECEWISE captures ~40 subgraphs per batch size; 20+ capture sizes eat ~0.95 GiB of VRAM
        # on tight <=16 GiB consumer GPUs, starving KV cache. Keep only essential decode sizes.
        try:
            if torch.cuda.is_available():
                _free_b, _total_b = torch.cuda.mem_get_info()
                sizes = list(getattr(comp, "cudagraph_capture_sizes", None) or [])
                if 0 < _total_b <= int(16.5 * (1 << 30)) and len(sizes) > 6:
                    compact_sizes = sorted({s for s in sizes if s in (1, 2, 4, 8)} | {sizes[0]})
                    if not compact_sizes:
                        compact_sizes = sizes[:4]
                    comp.cudagraph_capture_sizes = compact_sizes
                    if hasattr(comp, "max_cudagraph_capture_size"):
                        comp.max_cudagraph_capture_size = max(compact_sizes)
                    trim_note = f" (trimmed capture sizes {len(sizes)} -> {len(compact_sizes)} for <=16 GiB VRAM)"
        except Exception:
            pass
    msg = (
        f"kaiLLM qwen4: {reason}; switching cudagraph_mode "
        f"{prev_name} -> {new_name}{trim_note}"
    )
    print(msg, file=sys.stderr, flush=True)
    logger.info("%s", msg)
    return True


def _is_gguf_quant_config(quant_config) -> bool:
    if quant_config is None:
        return False
    get_name = getattr(quant_config, "get_name", None)
    return callable(get_name) and get_name() == "gguf"


def _is_exl3_quant_config(quant_config) -> bool:
    if quant_config is None:
        return False
    get_name = getattr(quant_config, "get_name", None)
    return callable(get_name) and get_name() == "exl3"


def _patch_ngram_embedding() -> None:
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as mod

    cls = mod.Qwen4ExpNGramEmbedding
    if getattr(cls, "_kaillm_gguf_patched", False):
        return
    orig_init = cls.__init__

    @wraps(orig_init)
    def __init__(
        self,
        config,
        embedding_dim: int,
        ple_dense_layer_id: int,
        max_total_tokens: int,
        *,
        data_parallel_rank: int,
        prefix: str,
        quant_config=None,
        params_dtype: torch.dtype | None = None,
        use_sequence_parallel: bool = False,
    ) -> None:
        table = Qwen4HostEngramTable.from_config(config)
        if table is None:
            orig_init(
                self,
                config,
                embedding_dim,
                ple_dense_layer_id,
                max_total_tokens,
                data_parallel_rank=data_parallel_rank,
                prefix=prefix,
                quant_config=quant_config,
                params_dtype=params_dtype,
                use_sequence_parallel=use_sequence_parallel,
            )
            return

        torch.nn.Module.__init__(self)
        self.use_sequence_parallel = use_sequence_parallel
        self.embedding_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.embedding_dim % self.ngram_heads:
            raise ValueError(
                f"ple_embed_dim ({self.embedding_dim}) not divisible by ngram_heads ({self.ngram_heads})"
            )
        self.head_dim = self.embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 128))

        multipliers = getattr(config, "gguf_ple_layer_multipliers", None)
        if multipliers is None:
            multipliers = cls._make_layer_multipliers(
                ngram_size=self.ngram_size,
                unigram_vocab_size=self.unigram_vocab_size,
                seed=int(getattr(config, "seed", 1234)),
                ple_dense_layer_id=ple_dense_layer_id,
            )
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.long),
            persistent=True,
        )

        sizes = getattr(config, "gguf_ple_head_vocab_sizes", None)
        offsets = getattr(config, "gguf_ple_head_offsets", None)
        if sizes is None or offsets is None:
            sizes, offsets, _ = cls._make_vocab_layout(
                ngram_vocab_size_base=int(config.ngram_vocab_size_base),
                ngram_heads=self.ngram_heads,
                ple_dense_layer_id=ple_dense_layer_id,
            )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )

        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.use_reduce_scatter = False
        self.ngram_embedding = Qwen4GGUFHostNGramEmbedding(
            table,
            num_ngram_heads=self.ngram_heads,
            max_total_tokens=max_total_tokens,
            params_dtype=params_dtype,
        )
        if self.ngram_embedding.supports_prefetch:
            self._prefetch_ids = torch.empty(
                max_total_tokens, self.ngram_heads, dtype=torch.long
            )
        logger.info(
            "Initialized Qwen4 GGUF zero-VRAM host-mmap PLE embedding %s: "
            "type=%s, rows=%d, dim=%d, uva=%s, prefetch=%s",
            f"{prefix}.ngram_embedding",
            table.type,
            table.rows,
            table.dim,
            table.has_uva,
            self.ngram_embedding.supports_prefetch,
        )

    orig_load_weights = getattr(cls, "load_weights", None)
    if callable(orig_load_weights):
        nvfp4_cls = getattr(mod, "Qwen4ExpPLENvFp4EmbeddingMethod", None)
        fp8_cls = getattr(mod, "Qwen4ExpPLEFp8EmbeddingMethod", None)

        def _dequant_mxfp8_shard(
            w_f8: torch.Tensor,
            s_u8: torch.Tensor,
            target_dtype: torch.dtype,
        ) -> torch.Tensor:
            rows, dim = w_f8.shape
            n_groups = s_u8.shape[1]
            blk = dim // n_groups
            dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            out = torch.empty((rows, dim), dtype=target_dtype, device="cpu")
            chunk = 131072 if dev.type == "cuda" else 65536
            one = torch.ones(1, dtype=torch.float32, device=dev)
            nan_val = torch.tensor(float("nan"), dtype=torch.float32, device=dev)
            for r0 in range(0, rows, chunk):
                r1 = min(r0 + chunk, rows)
                wf = w_f8[r0:r1].to(device=dev, dtype=torch.float32).view(r1 - r0, n_groups, blk)
                su = s_u8[r0:r1].to(device=dev)
                scale = torch.ldexp(one, su.to(torch.int32) - 127)
                if bool((su == 255).any()):
                    scale = torch.where(su == 255, nan_val, scale)
                deq = (wf * scale.unsqueeze(-1)).reshape(r1 - r0, dim).to(target_dtype)
                out[r0:r1].copy_(deq, non_blocking=False)
            return out

        @wraps(orig_load_weights)
        def load_weights(self, weights):
            embedding = getattr(self, "ngram_embedding", None)
            method = getattr(embedding, "embedding_method", None)
            param_w = getattr(embedding, "weight", None)
            can_dequant_mxfp8 = (
                param_w is not None
                and param_w.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and (nvfp4_cls is None or not isinstance(method, nvfp4_cls))
                and (fp8_cls is None or not isinstance(method, fp8_cls))
            )
            if not can_dequant_mxfp8:
                return orig_load_weights(self, weights)

            pending_w: dict[int, torch.Tensor] = getattr(self, "_kaillm_mxfp8_pending_w", {})
            pending_s: dict[int, torch.Tensor] = getattr(self, "_kaillm_mxfp8_pending_s", {})
            self._kaillm_mxfp8_pending_w = pending_w
            self._kaillm_mxfp8_pending_s = pending_s
            shard_prefix = "ngram_embedding.shard_"
            target_dtype = param_w.dtype
            logged = getattr(self, "_kaillm_mxfp8_logged", False)

            def _iter_dequant():
                nonlocal logged
                for name, tensor in weights:
                    if name.startswith(shard_prefix):
                        shard_text, _, suffix = name[len(shard_prefix) :].partition(".")
                        if shard_text.isdigit():
                            idx = int(shard_text)
                            if suffix == "weight" and tensor.dtype == torch.float8_e4m3fn:
                                if idx in pending_s:
                                    s_u8 = pending_s.pop(idx)
                                    if not logged:
                                        logged = True
                                        self._kaillm_mxfp8_logged = True
                                        logger.info(
                                            "kaiLLM qwen4 PLE: dequantizing MXFP8 ngram_embedding shards to %s",
                                            target_dtype,
                                        )
                                    yield name, _dequant_mxfp8_shard(tensor, s_u8, target_dtype)
                                else:
                                    pending_w[idx] = tensor
                                continue
                            if suffix == "weight_scale" and tensor.dtype == torch.uint8:
                                if idx in pending_w:
                                    w_f8 = pending_w.pop(idx)
                                    if not logged:
                                        logged = True
                                        self._kaillm_mxfp8_logged = True
                                        logger.info(
                                            "kaiLLM qwen4 PLE: dequantizing MXFP8 ngram_embedding shards to %s",
                                            target_dtype,
                                        )
                                    yield f"{shard_prefix}{idx}.weight", _dequant_mxfp8_shard(w_f8, tensor, target_dtype)
                                else:
                                    pending_s[idx] = tensor
                                continue
                    yield name, tensor

            return orig_load_weights(self, _iter_dequant())

        cls.load_weights = load_weights

    cls.__init__ = __init__
    cls._kaillm_gguf_patched = True


def _is_gguf_draft_load(vllm_config) -> bool:
    """Return True when the MTP draft itself is loaded from a GGUF artifact."""
    load_cfg = getattr(vllm_config, "load_config", None)
    load_fmt = getattr(load_cfg, "load_format", None)
    if load_fmt is None:
        return True
    return str(load_fmt).lower() == "gguf"


def _resolve_standalone_mtp_vllm_config(vllm_config):
    """Switch to `draft_model_config` and drop target `GGUFConfig` for non-GGUF MTP drafts.

    When serving a GGUF target with an external standalone BF16 safetensors MTP draft
    (`draft_load_config={"load_format": "auto"}`), vLLM passes the target's `vllm_config`
    into `Qwen4ExpMTP` / `Qwen4ExpMultiTokenPredictor`. If the target GGUF has a quantized
    `output.weight` (e.g. Q5_K/Q6_K) or omits `nextn_predict_layers` (0 embedded MTP
    layers), keeping the target's `model_config` or `GGUFConfig` breaks draft init/loading.
    """
    if _is_gguf_draft_load(vllm_config):
        return vllm_config
    spec = getattr(vllm_config, "speculative_config", None)
    draft_mc = getattr(spec, "draft_model_config", None) if spec is not None else None
    if draft_mc is None:
        return vllm_config
    if dataclasses.is_dataclass(vllm_config):
        draft_vcfg = dataclasses.replace(vllm_config, model_config=draft_mc)
    else:
        draft_vcfg = copy.copy(vllm_config)
        draft_vcfg.model_config = draft_mc
    if _is_gguf_quant_config(getattr(draft_vcfg, "quant_config", None)):
        draft_vcfg.quant_config = None
    return draft_vcfg


def _is_standalone_non_gguf_mtp(vllm_config) -> bool:
    """Return True when a standalone non-GGUF MTP draft (e.g. BF16 safetensors) is configured."""
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return False
    dlc = getattr(spec, "draft_load_config", None)
    dfmt = getattr(dlc, "load_format", None) if dlc is not None else None
    if dfmt is not None:
        return str(dfmt).lower() != "gguf"
    dmc = getattr(spec, "draft_model_config", None)
    dmodel = str(getattr(dmc, "model", "") or "")
    tmodel = str(getattr(getattr(vllm_config, "model_config", None), "model", "") or "")
    if dmodel and not dmodel.lower().endswith(".gguf") and dmodel != tmodel:
        return True
    return not _is_gguf_draft_load(vllm_config)


def _load_qwen4_residual_perm_tensors(
    vllm_config,
    hidden_size: int,
    hc_count: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return `(perm, inv_perm, inv_p4)` int64 tensors when a permuted Qwen4 target GGUF
    is paired with an unpermuted standalone MTP draft (so MTP sees the unpermuted residual
    stream and `embed_tokens`, and its output is re-permuted for the shared `lm_head`).
    """
    if not _is_standalone_non_gguf_mtp(vllm_config):
        return (None, None, None)

    perm_arr = None
    mc = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(mc, "hf_config", None) if mc is not None else None
    text_cfg = hf_cfg.get_text_config() if (hf_cfg is not None and hasattr(hf_cfg, "get_text_config")) else hf_cfg
    meta_perm = getattr(text_cfg, "qwen4_residual_perm", None)
    if isinstance(meta_perm, (list, tuple, np.ndarray)):
        perm_arr = np.asarray(meta_perm, dtype=np.int64)
    else:
        env_p = os.environ.get("KAILLM_QWEN4_RESIDUAL_PERM", "").strip()
        if env_p and os.path.isfile(env_p):
            perm_arr = np.load(env_p).astype(np.int64)
        elif meta_perm is None:
            # __init__ runs before load_weights(); read qwen4.residual_perm from the
            # target GGUF header directly so standalone MTP auto-bridges with zero env vars.
            tmodel = str(getattr(mc, "model", "") or "")
            if tmodel and os.path.isdir(tmodel):
                comp_p = os.path.join(tmodel, "complete.json")
                if os.path.isfile(comp_p):
                    try:
                        import json as _json
                        tmodel = str(_json.loads(open(comp_p, encoding="utf-8").read()).get("source") or "")
                    except Exception:
                        tmodel = ""
            if tmodel and os.path.exists(tmodel):
                try:
                    import gguf
                    from ..qwen35_metadata import read_gguf_metadata, resolve_gguf_shards

                    shards = resolve_gguf_shards(tmodel)
                    if shards:
                        from ..weight_utils import open_fast_gguf_reader

                        r = open_fast_gguf_reader(shards[0])
                        if "qwen4.residual_perm" in r.fields:
                            md = read_gguf_metadata(r)
                            rp = md.get("qwen4.residual_perm")
                            if rp is not None:
                                perm_arr = np.asarray(rp, dtype=np.int64)
                                if text_cfg is not None:
                                    text_cfg.qwen4_residual_perm = [int(x) for x in perm_arr]
                        elif text_cfg is not None:
                            text_cfg.qwen4_residual_perm = False
                except Exception:
                    pass
    if perm_arr is None or perm_arr.ndim != 1 or perm_arr.size != hidden_size:
        return (None, None, None)

    inv_p = np.argsort(perm_arr).astype(np.int64)
    inv_p4 = np.concatenate([c * hidden_size + inv_p for c in range(hc_count)], axis=0)
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    return (
        torch.from_numpy(perm_arr.copy()).to(dev),
        torch.from_numpy(inv_p.copy()).to(dev),
        torch.from_numpy(inv_p4.copy()).to(dev),
    )


def _is_mtp_prefix(prefix: str) -> bool:
    return bool(prefix) and (prefix.startswith("mtp.") or ".mtp." in prefix)


def _extract_layer_idx(prefix: str) -> int | None:
    m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", prefix)
    return int(m.group(1)) if m is not None else None


def _get_keep_edges() -> int:
    raw = os.environ.get("KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES", "2").strip()
    return max(0, int(raw)) if raw else 2


def _resolve_decode_skip_max_tokens() -> int:
    raw = os.environ.get("KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS", "").strip()
    if raw:
        val = int(raw)
        if val > 0:
            return val
    return 64


def _attn_metadata_has_prefill(meta) -> bool:
    """Return True if any attention/GDN/QSA metadata object reports active prefill."""
    if meta is None:
        return False
    if isinstance(meta, dict):
        seen: set[int] = set()
        for m in meta.values():
            mid = id(m)
            if mid in seen:
                continue
            seen.add(mid)
            if _attn_metadata_has_prefill(m):
                return True
        return False
    if isinstance(meta, (list, tuple)):
        return any(_attn_metadata_has_prefill(item) for item in meta)
    npf = getattr(meta, "num_prefills", None)
    if npf is not None and int(npf) > 0:
        return True
    npt = getattr(meta, "num_prefill_tokens", None)
    if npt is not None and int(npt) > 0:
        return True
    return False


def _is_true_decode_pass(num_tokens: int, max_tokens: int) -> bool:
    """Return True iff the current forward pass is a pure decode/verify pass within `max_tokens`.

    Protects short prefill tail chunks (e.g., final 80-200 tokens of a 16k prompt containing
    the user's question) and `PIECEWISE` CUDA graphs shared with prefill from triggering
    decode-only skips, reduced `top_k`, or dynamic MoE pruning. Pure decode & spec-decode
    verify passes (`FULL` CUDA graph capture or eager with `num_prefills == 0`) return True.
    """
    if max_tokens <= 0 or num_tokens > max_tokens:
        return False
    if max_tokens >= sys.maxsize:
        return True
    try:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if not is_forward_context_available():
            return True
        fc = get_forward_context()
    except Exception:
        return True

    cg_mode = getattr(fc, "cudagraph_runtime_mode", None)
    if cg_mode is not None and getattr(cg_mode, "name", None) == "PIECEWISE":
        return False

    bdesc = getattr(fc, "batch_descriptor", None)
    if bdesc is not None and getattr(bdesc, "is_prefill", None) is True:
        return False

    meta = getattr(fc, "attn_metadata", None)
    if meta is None:
        return True

    meta_id = id(meta)
    cached = getattr(fc, "_kaillm_prefill_cache", None)
    if cached is not None and cached[0] == meta_id:
        return not cached[1]
    has_prefill = _attn_metadata_has_prefill(meta)
    try:
        fc._kaillm_prefill_cache = (meta_id, has_prefill)
    except Exception:
        pass
    return not has_prefill


def _parse_moe_topk_config(config, prefix: str) -> tuple[int, int, int]:
    """Return `(full_top_k, effective_top_k, decode_max_tokens)` for a Qwen4 MoE layer.

    Controlled by:
      - `KAILLM_QWEN4_MTP_MOE_TOPK`: routed expert count for MTP draft (`0..full_top_k`;
        `0` = shared-expert-only MTP with zero routed MoE reads)
      - `KAILLM_QWEN4_MOE_TOPK`: target routed expert count (`0..full_top_k`; `0` skips routed
        experts on decode only while keeping `shared_expert` and full prefill!)
      - `KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES`: number of leading & trailing backbone layers kept
        at full `top_k` (default `2`, i.e. layers `0, 1, N-2, N-1` stay full)
      - `KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS`: when `> 0` (e.g. `64`), apply reduced
        `top_k` only on decode/verify steps (`num_tokens <= threshold`) while keeping full
        `top_k` on prefill chunks (`0` = apply to all tokens when `top_k >= 1`; always >= 64
        when `top_k == 0` on target layers so prefill never drops routed MoE).
    """
    full_k = int(getattr(config, "num_experts_per_tok", 8))
    if _is_mtp_prefix(prefix):
        raw_mtp = os.environ.get("KAILLM_QWEN4_MTP_MOE_TOPK", "").strip()
        if not raw_mtp:
            return full_k, full_k, 0
        req_k = int(raw_mtp)
        if req_k < 0:
            raise ValueError(f"KAILLM_QWEN4_MTP_MOE_TOPK must be >= 0, got {req_k}")
        if req_k >= full_k:
            return full_k, full_k, 0
        return full_k, req_k, 0

    raw_k = os.environ.get("KAILLM_QWEN4_MOE_TOPK", "").strip()
    if not raw_k:
        return full_k, full_k, 0
    req_k = int(raw_k)
    if req_k < 0:
        raise ValueError(f"KAILLM_QWEN4_MOE_TOPK must be >= 0, got {req_k}")
    if req_k >= full_k:
        return full_k, full_k, 0
    layer_idx = _extract_layer_idx(prefix)
    if layer_idx is None:
        return full_k, full_k, 0
    keep_edges = _get_keep_edges()
    num_layers = int(getattr(config, "num_hidden_layers", 40))
    if layer_idx < keep_edges or layer_idx >= num_layers - keep_edges:
        return full_k, full_k, 0
    moe_topk_prefill = os.environ.get("KAILLM_QWEN4_MOE_TOPK_PREFILL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    raw_dec = os.environ.get("KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS", "0").strip()
    decode_max_tokens = 0 if moe_topk_prefill else (max(0, int(raw_dec)) if raw_dec else 0)
    if req_k == 0 and not moe_topk_prefill:
        decode_max_tokens = max(64, decode_max_tokens)
    return full_k, req_k, decode_max_tokens


def _parse_moe_prune_config(config, prefix: str) -> tuple[float, float, int, int]:
    """Return `(prob_thresh, cum_prob, min_k, decode_max_tokens)` for dynamic decode MoE pruning."""
    full_k = int(getattr(config, "num_experts_per_tok", 8))
    if _is_mtp_prefix(prefix):
        return 0.0, 0.0, full_k, 0
    raw_pt = os.environ.get("KAILLM_QWEN4_MOE_PROB_THRESH", "").strip()
    raw_cp = os.environ.get("KAILLM_QWEN4_MOE_CUM_PROB", "").strip()
    prob_thresh = float(raw_pt) if raw_pt else 0.0
    cum_prob = float(raw_cp) if raw_cp else 0.0
    if prob_thresh <= 0.0 and cum_prob <= 0.0:
        return 0.0, 0.0, full_k, 0
    layer_idx = _extract_layer_idx(prefix)
    if layer_idx is None:
        return 0.0, 0.0, full_k, 0
    keep_edges = _get_keep_edges()
    num_layers = int(getattr(config, "num_hidden_layers", 40))
    if layer_idx < keep_edges or layer_idx >= num_layers - keep_edges:
        return 0.0, 0.0, full_k, 0
    raw_min_k = os.environ.get("KAILLM_QWEN4_MOE_MIN_K", "2").strip()
    min_k = max(1, min(full_k, int(raw_min_k) if raw_min_k else 2))
    return prob_thresh, cum_prob, min_k, _resolve_decode_skip_max_tokens()


def _parse_moe_batch_top_e_config(config, prefix: str) -> tuple[int, int]:
    """Return `(batch_top_e, decode_max_tokens)` for decode-only batch expert consolidation.

    Controlled by:
      - `KAILLM_QWEN4_MOE_BATCH_TOP_E`: max unique experts across a decode/verify batch (`0` = off;
        e.g. `48, 32, 24, 16, 12, 8`). Cuts unique experts loaded per layer from up to `222` down
        to `E` across `B=1..8` & high-`K` verify passes while keeping all 40 layers + `top_k` intact!
      - `KAILLM_QWEN4_MOE_BATCH_TOP_E_KEEP_EDGES`: leading/trailing edge layers excluded (default `0`,
        so 4 edge layers do not dominate total HBM traffic).
      - Strictly gated by `_is_true_decode_pass(T, decode_max_tokens)` (prefill & PIECEWISE untouched).
    """
    if _is_mtp_prefix(prefix):
        return 0, 0
    raw_e = os.environ.get("KAILLM_QWEN4_MOE_BATCH_TOP_E", "").strip()
    if not raw_e:
        return 0, 0
    req_e = int(raw_e)
    if req_e <= 0:
        return 0, 0
    num_experts = int(getattr(config, "num_experts", 256))
    if req_e >= num_experts:
        return 0, 0
    layer_idx = _extract_layer_idx(prefix)
    if layer_idx is None:
        return 0, 0
    raw_ke = os.environ.get("KAILLM_QWEN4_MOE_BATCH_TOP_E_KEEP_EDGES", "0").strip()
    keep_edges = max(0, int(raw_ke)) if raw_ke else 0
    num_layers = int(getattr(config, "num_hidden_layers", 40))
    if layer_idx < keep_edges or layer_idx >= num_layers - keep_edges:
        return 0, 0
    raw_dec = os.environ.get("KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS", "").strip()
    decode_max_tokens = int(raw_dec) if (raw_dec and int(raw_dec) > 0) else 512
    return req_e, decode_max_tokens


def _get_active_padding_mask(num_tokens: int, device: torch.device) -> torch.Tensor | None:
    """Return ForwardContext's static GPU `is_padding` bool mask `[num_tokens]` if active."""
    try:
        try:
            import vllm.envs as _venvs

            if not getattr(_venvs, "VLLM_MOE_SKIP_PADDING", True):
                return None
        except Exception:
            pass
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if not is_forward_context_available():
            return None
        is_pad = getattr(get_forward_context(), "is_padding", None)
        if (
            torch.is_tensor(is_pad)
            and is_pad.ndim == 1
            and is_pad.shape[0] == num_tokens
            and is_pad.device == device
        ):
            return is_pad
    except Exception:
        pass
    return None


def _consolidate_router_logits_batch_top_e(
    router_logits: torch.Tensor,
    top_e: int,
    min_experts: int,
) -> torch.Tensor:
    """Restrict a decode/verify batch's MoE routing to the top-`eff_e` batch experts (CUDA-graph-safe).

    Computes per-expert summed softmax mass across non-padding tokens (excluding padded FULL
    CUDA-graph rows via `ForwardContext.is_padding`, zero host syncs), keeps `eff_e = max(min_experts,
    top_e)` experts, and masks all other experts to `-inf` BEFORE standard `top_k` selection &
    renormalization. Padded rows are masked to the exact same `eff_e` experts so zero extra
    experts are ever loaded from HBM.
    """
    num_tokens, num_experts = int(router_logits.shape[0]), int(router_logits.shape[-1])
    eff_e = max(int(min_experts), int(top_e))
    if num_tokens <= 1 or eff_e >= num_experts or (num_tokens * int(min_experts) <= eff_e):
        return router_logits
    probs = torch.softmax(router_logits.float(), dim=-1)
    is_pad = _get_active_padding_mask(num_tokens, router_logits.device)
    if is_pad is not None:
        active = (~is_pad).unsqueeze(-1).to(probs.dtype)
        imp = (probs * active).sum(dim=0)
    else:
        imp = probs.sum(dim=0)
    _, top_e_idx = torch.topk(imp, eff_e, dim=0)
    mask = torch.zeros(num_experts, dtype=torch.bool, device=router_logits.device)
    mask.scatter_(0, top_e_idx, True)
    return router_logits.masked_fill(~mask.unsqueeze(0), float("-inf"))


def _prune_routed_experts_tensor(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    prob_thresh: float = 0.0,
    cum_prob: float = 0.0,
    min_k: int = 2,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe per-token dynamic expert pruning (`-1` sentinel for pruned experts).

    Drops experts with weight `< prob_thresh * max_w` and/or beyond cumulative weight mass
    `cum_prob`, always retaining at least `min_k` highest-weight experts per token. Static
    `[T, K]` shapes and zero host-device syncs; ITQ, GGUF (`iq_cuda`), and Humming MoE
    kernels all natively skip `topk_ids == -1`.
    """
    k = int(topk_weights.shape[-1])
    if k <= 1 or (prob_thresh <= 0.0 and cum_prob <= 0.0):
        return topk_weights, topk_ids
    eff_min_k = max(1, min(int(min_k), k))
    if eff_min_k >= k:
        return topk_weights, topk_ids

    sorted_w, order = torch.sort(topk_weights, dim=-1, descending=True)
    sorted_ids = topk_ids.gather(-1, order)
    rank = torch.arange(k, device=topk_weights.device).unsqueeze(0)
    base_keep = rank < eff_min_k

    keep = base_keep
    if prob_thresh > 0.0:
        w_max = sorted_w[:, :1]
        keep_pt = base_keep | (sorted_w >= (w_max * float(prob_thresh)))
        keep = keep_pt
    if cum_prob > 0.0:
        total = sorted_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        cum_excl = torch.cumsum(sorted_w, dim=-1) - sorted_w
        keep_cp = base_keep | (cum_excl < (total * float(cum_prob)))
        keep = (keep & keep_cp) | base_keep if prob_thresh > 0.0 else keep_cp

    pruned_ids = torch.where(keep, sorted_ids, torch.full_like(sorted_ids, -1))
    pruned_w = torch.where(keep, sorted_w, torch.zeros_like(sorted_w))
    if renormalize:
        denom = pruned_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        pruned_w = pruned_w / denom
    return pruned_w.contiguous(), pruned_ids.contiguous()


def _parse_layer_skip_set(
    env_var: str,
    config,
    *,
    gdn_only: bool = False,
    layer_filter: str | None = None,
    protect_first_last: bool = False,
    allow_ple: bool = False,
) -> frozenset[int]:
    """Parse decode-only layer skip spec (`all`, `keep:N`, `every:N`, `count:M`, or comma list).

    Always protects edge layers (`KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES`, default `2`).
    When `protect_first_last=True` (whole-layer decode skips), layers `0` and `num_layers - 1`
    are ALWAYS protected even when `KEEP_EDGES=0`.
    `layer_filter`: `"gdn"` (or `gdn_only=True`), `"qsa"`, or `"all"`.
    """
    raw = os.environ.get(env_var, "").strip().lower()
    if not raw or raw in ("0", "off", "false", "none"):
        return frozenset()
    num_layers = int(getattr(config, "num_hidden_layers", 40))
    keep_edges = _get_keep_edges()
    if protect_first_last:
        keep_edges = max(1, keep_edges)
    ple_ids = set(int(x) for x in (getattr(config, "ple_layer_ids", None) or ()))
    layer_types = getattr(config, "layer_types", None)
    full_interval = max(1, int(getattr(config, "full_attention_interval", 4) or 4))
    filt = layer_filter if layer_filter is not None else ("gdn" if gdn_only else "all")

    def _is_gdn_layer(i: int) -> bool:
        if layer_types is not None and i < len(layer_types):
            return layer_types[i] == "linear_attention"
        return (i + 1) % full_interval != 0

    eligible: list[int] = []
    for i in range(num_layers):
        if i < keep_edges or i >= num_layers - keep_edges:
            continue
        if (not allow_ple) and (gdn_only or protect_first_last) and ((i + 1) in ple_ids):
            continue
        is_gdn = _is_gdn_layer(i)
        if filt == "gdn" and not is_gdn:
            continue
        if filt == "qsa" and is_gdn:
            continue
        eligible.append(i)

    if not eligible:
        return frozenset()
    if raw == "all":
        return frozenset(eligible)
    if raw.startswith("keep:"):
        keep_n = int(raw.split(":", 1)[1].strip())
        if keep_n <= 0:
            return frozenset(eligible)
        eligible_set = set(eligible)
        # Mandatory kept layers are everything outside `eligible` (edges + protected PLE).
        mandatory = num_layers - len(eligible)
        need = max(0, keep_n - mandatory)
        if need >= len(eligible):
            return frozenset()
        kept: set[int] = set()
        if need > 0:
            # Prefer evenly spaced QSA layers first so decode still attends over full prefill KV.
            elig_qsa = [i for i in eligible if not _is_gdn_layer(i)]
            elig_gdn = [i for i in eligible if _is_gdn_layer(i)]
            q_take = min(need, len(elig_qsa))
            if q_take > 0:
                for k in range(q_take):
                    kept.add(elig_qsa[int((k + 0.5) * len(elig_qsa) / q_take)])
            g_take = need - len(kept)
            if g_take > 0 and elig_gdn:
                g_take = min(g_take, len(elig_gdn))
                for k in range(g_take):
                    kept.add(elig_gdn[int((k + 0.5) * len(elig_gdn) / g_take)])
        return frozenset(i for i in eligible_set if i not in kept)
    if raw.startswith("every:"):
        step = int(raw.split(":", 1)[1].strip())
        if step < 1:
            raise ValueError(f"{env_var}={raw!r}: step must be >= 1")
        return frozenset(c for pos, c in enumerate(eligible) if pos % step == 0)
    if raw.startswith("count:"):
        cnt = int(raw.split(":", 1)[1].strip())
        if cnt <= 0:
            return frozenset()
        m = min(cnt, len(eligible))
        # Spread evenly across depth instead of clumping at start/end.
        return frozenset(eligible[int((i + 0.5) * len(eligible) / m)] for i in range(m))
    chosen: set[int] = set()
    eligible_set = set(eligible)
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        idx = int(tok)
        if idx in eligible_set:
            chosen.add(idx)
    return frozenset(chosen)


def _attach_moe_skip_routed(moe_block, skip_max_tokens: int) -> None:
    """Skip routed MoE on decode (`T <= skip_max_tokens`) while keeping `shared_expert` intact."""
    if skip_max_tokens <= 0 or getattr(moe_block, "_kaillm_skip_routed_wrapped", False):
        return
    orig_fwd = moe_block.forward

    @wraps(orig_fwd)
    def _moe_forward_skip_routed(hidden_states: torch.Tensor, *args, **kwargs):
        if (
            _is_true_decode_pass(hidden_states.shape[0], skip_max_tokens)
            and getattr(moe_block, "tp_size", 1) == 1
            and not getattr(moe_block, "is_sequence_parallel", False)
        ):
            shexp = getattr(moe_block, "shared_expert", None)
            if shexp is not None:
                orig_shape = hidden_states.shape
                return shexp(hidden_states.view(-1, orig_shape[-1])).view(orig_shape)
            return torch.zeros_like(hidden_states)
        return orig_fwd(hidden_states, *args, **kwargs)

    moe_block.forward = _moe_forward_skip_routed
    moe_block._kaillm_skip_routed_wrapped = True


def _attach_moe_dynamic_prune(
    experts_mod,
    *,
    prob_thresh: float,
    cum_prob: float,
    min_k: int,
    decode_max_tokens: int,
    renormalize: bool,
) -> None:
    """Attach decode-only dynamic probability/cumulative-mass pruning to ITQ or stock MoERunner."""
    if (prob_thresh <= 0.0 and cum_prob <= 0.0) or decode_max_tokens <= 0 or experts_mod is None:
        return

    def _prune_fn(topk_weights: torch.Tensor, topk_ids: torch.Tensor):
        return _prune_routed_experts_tensor(
            topk_weights,
            topk_ids,
            prob_thresh=prob_thresh,
            cum_prob=cum_prob,
            min_k=min_k,
            renormalize=renormalize,
        )

    if type(experts_mod).__name__ == "Qwen4ITQExperts":
        experts_mod._kaillm_prune_fn = _prune_fn
        experts_mod._kaillm_prune_max_tokens = int(decode_max_tokens)
        return

    router = getattr(experts_mod, "router", None)
    if router is None or getattr(router, "_kaillm_dynamic_prune_wrapped", False):
        return
    orig_select = getattr(router, "select_experts", None)
    if not callable(orig_select):
        return

    @wraps(orig_select)
    def _select_experts_dynamic_prune(hidden_states: torch.Tensor, *args, **kwargs):
        topk_weights, topk_ids = orig_select(hidden_states, *args, **kwargs)
        if _is_true_decode_pass(hidden_states.shape[0], decode_max_tokens):
            topk_weights, topk_ids = _prune_fn(topk_weights, topk_ids)
        return topk_weights, topk_ids

    router.select_experts = _select_experts_dynamic_prune
    router._kaillm_dynamic_prune_wrapped = True


def _disable_skipped_gdn_kv_cache_spec(layer) -> None:
    """Skip GDN state KV allocation for layers bypassed on BOTH prefill and decode.

    Dynamically checks `layer._kaillm_aux_tap_protected` so standalone drafters (DFlash2)
    that protect a layer before `get_kv_cache_spec` still receive full GDN state cache.
    """
    lin_attn = getattr(layer, "linear_attn", None)
    if lin_attn is None or getattr(lin_attn, "_kaillm_skip_kv_spec_wrapped", False):
        return
    orig_get_spec = getattr(lin_attn, "get_kv_cache_spec", None)
    if not callable(orig_get_spec):
        return

    @wraps(orig_get_spec)
    def _gdn_get_kv_cache_spec_skipped(vllm_config):
        if getattr(layer, "_kaillm_aux_tap_protected", False):
            return orig_get_spec(vllm_config)
        if getattr(lin_attn, "_kai_deferred", None) is not None:
            lin_attn._kai_deferred = None
        return None

    lin_attn.get_kv_cache_spec = _gdn_get_kv_cache_spec_skipped
    lin_attn._kaillm_skip_kv_spec_wrapped = True


def _attach_ple_bypass(
    ple_mod,
    skip_max_tokens: int,
    *,
    skip_kv_spec: bool = False,
) -> None:
    """Bypass `Qwen4ExpPLELayer` (`start_prefetch` + `forward`, and optionally KV spec).

    - Under `KAILLM_QWEN4_SKIP_PLE_ON_DECODE=1`: skips CPU-pinned Engram lookup, PCIe prefetch,
      `kv_proj`, and `ple_conv` on true decode passes (`T <= skip_max_tokens`) while keeping
      full PLE enrichment on prefill.
    - Under `KAILLM_QWEN4_SKIP_PLE_PREFILL=1` (`skip_max_tokens=sys.maxsize, skip_kv_spec=True`):
      bypasses PLE on BOTH prefill and decode and omits the PLE short_conv KV cache group.
    """
    if ple_mod is None or skip_max_tokens <= 0 or getattr(ple_mod, "_kaillm_ple_bypass_wrapped", False):
        return
    orig_fwd = ple_mod.forward
    orig_prefetch = getattr(ple_mod, "start_prefetch", None)

    @wraps(orig_fwd)
    def _ple_forward_bypass(hidden_states, *args, **kwargs):
        if _is_true_decode_pass(int(hidden_states.shape[0]), skip_max_tokens):
            return hidden_states
        return orig_fwd(hidden_states, *args, **kwargs)

    ple_mod.forward = _ple_forward_bypass

    if callable(orig_prefetch):
        @wraps(orig_prefetch)
        def _ple_prefetch_bypass(input_ids, *args, **kwargs):
            if _is_true_decode_pass(int(input_ids.shape[0]), skip_max_tokens):
                return None
            return orig_prefetch(input_ids, *args, **kwargs)

        ple_mod.start_prefetch = _ple_prefetch_bypass

    if skip_kv_spec:
        orig_get_spec = getattr(ple_mod, "get_kv_cache_spec", None)
        if callable(orig_get_spec):
            @wraps(orig_get_spec)
            def _ple_get_kv_cache_spec_skipped(vllm_config):
                return None

            ple_mod.get_kv_cache_spec = _ple_get_kv_cache_spec_skipped

    ple_mod._kaillm_ple_bypass_wrapped = True


def _maybe_register_critical_token_mask(vllm_config) -> None:
    """Pre-build & register the critical-token ConfGate mask before CUDA graph capture."""
    accept_nc = os.environ.get("KAILLM_T2_SPEC_ACCEPT_NONCRIT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    pc_raw = os.environ.get("KAILLM_T2_SPEC_PROTECT_CRITICAL", "").strip().lower()
    want_crit = pc_raw in ("1", "true", "yes", "on") or (
        accept_nc and pc_raw not in ("0", "false", "no", "off")
    )
    if not want_crit:
        return
    try:
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu

        mc = getattr(vllm_config, "model_config", None)
        tcfg = getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)
        vocab_size = int(getattr(tcfg, "vocab_size", 0) or 0)
        if vocab_size <= 0 and mc is not None and hasattr(mc, "get_vocab_size"):
            vocab_size = int(mc.get_vocab_size())
        tok_src = getattr(mc, "tokenizer", None) or getattr(mc, "model", None)
        if vocab_size > 0 and hasattr(rsu, "build_critical_token_mask"):
            mask = rsu.build_critical_token_mask(vocab_size, tok_src)
            rsu.register_spec_critical_token_mask(mask)
    except Exception as exc:
        logger.warning("Failed to pre-register critical-token ConfGate mask: %s", exc)


def _attach_decode_only_gdn_skip(layer, skip_max_tokens: int) -> None:
    """Bypass an entire middle GDN decoder layer on decode (`T <= skip_max_tokens`).

    Preserves HyperConnection residual tuple `(hidden_states, prev_block_output, prev_injection)`
    untouched with zero kernel launches during decode/verify while keeping full prefill exact.
    """
    if skip_max_tokens <= 0 or getattr(layer, "_kaillm_gdn_skip_wrapped", False):
        return
    orig_fwd = layer.forward

    @wraps(orig_fwd)
    def _layer_forward_skip_gdn(
        hidden_states,
        prev_block_output,
        prev_injection,
        positions,
        *args,
        **kwargs,
    ):
        if (
            not getattr(layer, "_kaillm_aux_tap_protected", False)
            and _is_true_decode_pass(hidden_states.shape[0], skip_max_tokens)
            and prev_block_output is not None
            and prev_injection is not None
        ):
            return hidden_states, prev_block_output, prev_injection
        return orig_fwd(
            hidden_states,
            prev_block_output,
            prev_injection,
            positions,
            *args,
            **kwargs,
        )

    layer.forward = _layer_forward_skip_gdn
    layer._kaillm_gdn_skip_wrapped = True


def _attach_decode_only_moe_topk(
    experts_mod,
    *,
    full_k: int,
    low_k: int,
    decode_max_tokens: int,
    renormalize: bool,
) -> None:
    """Wrap `Qwen4ITQExperts` or stock `MoERunner.router` for pass-aware decode-only top-k."""
    if low_k >= full_k or decode_max_tokens <= 0:
        return
    if type(experts_mod).__name__ == "Qwen4ITQExperts":
        if getattr(experts_mod, "_kaillm_decode_topk_wrapped", False):
            return
        orig_fwd = experts_mod.forward

        @wraps(orig_fwd)
        def _itq_forward_decode_topk(hidden_states: torch.Tensor, *args, **kwargs):
            experts_mod.top_k = (
                low_k if _is_true_decode_pass(hidden_states.shape[0], decode_max_tokens) else full_k
            )
            return orig_fwd(hidden_states, *args, **kwargs)

        experts_mod.forward = _itq_forward_decode_topk
        experts_mod._kaillm_decode_topk_wrapped = True
        return

    router = getattr(experts_mod, "router", None)
    if router is None or getattr(router, "_kaillm_decode_topk_wrapped", False):
        return
    orig_select = getattr(router, "select_experts", None)
    if not callable(orig_select):
        return

    @wraps(orig_select)
    def _select_experts_decode_topk(hidden_states: torch.Tensor, *args, **kwargs):
        topk_weights, topk_ids = orig_select(hidden_states, *args, **kwargs)
        if (
            _is_true_decode_pass(hidden_states.shape[0], decode_max_tokens)
            and topk_weights.shape[-1] > low_k
        ):
            topk_weights, sel = torch.topk(topk_weights, low_k, dim=-1)
            topk_ids = topk_ids.gather(-1, sel).contiguous()
            if renormalize:
                denom = topk_weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
                topk_weights = (topk_weights / denom).contiguous()
            else:
                topk_weights = topk_weights.contiguous()
        return topk_weights, topk_ids

    router.select_experts = _select_experts_decode_topk
    router._kaillm_decode_topk_wrapped = True


def _attach_decode_only_moe_batch_top_e(
    experts_mod,
    *,
    batch_top_e: int,
    min_experts: int,
    decode_max_tokens: int,
) -> None:
    """Wrap `Qwen4ITQExperts` or stock `MoERunner.router` for decode-only batch top-E consolidation."""
    if batch_top_e <= 0 or decode_max_tokens <= 0 or experts_mod is None:
        return
    if type(experts_mod).__name__ == "Qwen4ITQExperts":
        experts_mod._kaillm_batch_top_e = int(batch_top_e)
        experts_mod._kaillm_batch_top_e_max_tokens = int(decode_max_tokens)
        return

    router = getattr(experts_mod, "router", None)
    if router is None or getattr(router, "_kaillm_batch_top_e_wrapped", False):
        return
    orig_select = getattr(router, "select_experts", None)
    if not callable(orig_select):
        return
    # Stock `orig_select` selects `router.top_k` experts before any outer top_k truncation;
    # keep at least `max(min_experts, router.top_k)` finite experts so `topk_softmax` never sees -inf.
    eff_min = max(int(min_experts), int(getattr(router, "top_k", min_experts) or min_experts))

    @wraps(orig_select)
    def _select_experts_batch_top_e(
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *args,
        **kwargs,
    ):
        if _is_true_decode_pass(hidden_states.shape[0], decode_max_tokens):
            router_logits = _consolidate_router_logits_batch_top_e(
                router_logits, batch_top_e, eff_min
            )
        return orig_select(hidden_states, router_logits, *args, **kwargs)

    router.select_experts = _select_experts_batch_top_e
    router._kaillm_batch_top_e_wrapped = True


def _patch_quant_embed_and_hc_dtype() -> None:
    from vllm.models.qwen4_exp.nvidia import model as model_mod
    from vllm.models.qwen4_exp.nvidia import mtp as mtp_mod

    if not getattr(model_mod, "_kaillm_gguf_patched", False):
        orig_model_init = model_mod.Qwen4ExpModel.__init__
        orig_causal_init = model_mod.Qwen4ExpForCausalLM.__init__
        orig_causal_load = model_mod.Qwen4ExpForCausalLM.load_weights
        orig_layer_init = model_mod.Qwen4ExpDecoderLayer.__init__
        orig_moe_init = model_mod.Qwen4ExpSparseMoeBlock.__init__
        orig_hc_cfg = model_mod.HyperConnectionConfig

        @wraps(orig_moe_init)
        def moe_init(self, vllm_config, prefix="", reduce_results=True):
            quant_config = vllm_config.quant_config
            config = vllm_config.model_config.hf_text_config
            full_k, eff_k, decode_max_tokens = _parse_moe_topk_config(config, prefix)
            prob_thresh, cum_prob, min_k, prune_max_tokens = _parse_moe_prune_config(config, prefix)
            batch_top_e, bte_max_tokens = _parse_moe_batch_top_e_config(config, prefix)
            is_mtp = _is_mtp_prefix(prefix)
            layer_idx = _extract_layer_idx(prefix)
            skip_moe_layers = (
                frozenset()
                if is_mtp
                else _parse_layer_skip_set("KAILLM_QWEN4_SKIP_MOE_LAYERS", config, gdn_only=False)
            )
            skip_routed_this_layer = (eff_k == 0) or (
                layer_idx is not None and layer_idx in skip_moe_layers
            )
            skip_moe_prefill = os.environ.get("KAILLM_QWEN4_SKIP_MOE_PREFILL", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            skip_max_tokens = 0
            if skip_routed_this_layer:
                skip_max_tokens = (
                    sys.maxsize
                    if (
                        (is_mtp and eff_k == 0)
                        or (not is_mtp and skip_moe_prefill)
                        or (eff_k == 0 and decode_max_tokens == 0)
                    )
                    else max(1, decode_max_tokens or _resolve_decode_skip_max_tokens())
                )
            renormalize = bool(getattr(config, "norm_topk_prob", True))
            use_itq = False
            if (
                _is_gguf_quant_config(quant_config)
                and getattr(config, "qwen4_has_itq_moe", False)
                and not is_mtp
            ):
                itq_layers = getattr(config, "qwen4_itq_moe_layers", None)
                if itq_layers is None:
                    use_itq = True
                else:
                    use_itq = layer_idx is not None and layer_idx in itq_layers
            if use_itq:
                torch.nn.Module.__init__(self)
                from vllm.model_executor.layers.linear import ReplicatedLinear
                from vllm.model_executor.models.qwen3_next import GateLinear, Qwen3NextMLP
                from .moe import Qwen4ITQExperts

                self.tp_size = 1
                self.ep_size = 1
                self.n_routed_experts = config.num_experts
                self.n_logical_experts = config.num_experts
                self.n_redundant_experts = 0
                self.n_physical_experts = config.num_experts
                self.n_local_physical_experts = config.num_experts
                self.is_sequence_parallel = False
                self.is_fused_shared_expert_enabled = False
                self.replicate_shared_expert = True
                self.enable_eplb = False
                self.gate = GateLinear(
                    config.hidden_size, config.num_experts, prefix=f"{prefix}.gate"
                )
                self.shared_expert_gate = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.shared_expert_gate",
                )
                self.shared_expert = Qwen3NextMLP(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.shared_expert_intermediate_size,
                    hidden_act=config.hidden_act,
                    quant_config=quant_config,
                    reduce_results=False,
                    expert_gate=self.shared_expert_gate,
                    is_sequence_parallel=False,
                    disable_tp=True,
                    prefix=f"{prefix}.shared_expert",
                )
                init_k = full_k if (eff_k == 0 or decode_max_tokens > 0) else eff_k
                self.experts = Qwen4ITQExperts(
                    num_experts=config.num_experts,
                    top_k=init_k,
                    hidden_size=config.hidden_size,
                    intermediate_size=config.moe_intermediate_size,
                    renormalize=renormalize,
                    gate=self.gate,
                    prefix=f"{prefix}.experts",
                )
                if 0 < eff_k < full_k and decode_max_tokens > 0:
                    _attach_decode_only_moe_topk(
                        self.experts,
                        full_k=full_k,
                        low_k=eff_k,
                        decode_max_tokens=decode_max_tokens,
                        renormalize=renormalize,
                    )
                if skip_routed_this_layer:
                    _attach_moe_skip_routed(self, skip_max_tokens)
                elif prob_thresh > 0.0 or cum_prob > 0.0:
                    _attach_moe_dynamic_prune(
                        self.experts,
                        prob_thresh=prob_thresh,
                        cum_prob=cum_prob,
                        min_k=min_k,
                        decode_max_tokens=prune_max_tokens,
                        renormalize=renormalize,
                    )
                if not skip_routed_this_layer and batch_top_e > 0:
                    _attach_decode_only_moe_batch_top_e(
                        self.experts,
                        batch_top_e=batch_top_e,
                        min_experts=eff_k if eff_k > 0 else full_k,
                        decode_max_tokens=bte_max_tokens,
                    )
                self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
                return

            if 0 < eff_k < full_k and decode_max_tokens == 0:
                orig_topk_attr = config.num_experts_per_tok
                config.num_experts_per_tok = eff_k
                try:
                    result = orig_moe_init(
                        self, vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
                    )
                finally:
                    config.num_experts_per_tok = orig_topk_attr
            else:
                result = orig_moe_init(
                    self, vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
                )
                if 0 < eff_k < full_k and decode_max_tokens > 0:
                    _attach_decode_only_moe_topk(
                        getattr(self, "experts", None),
                        full_k=full_k,
                        low_k=eff_k,
                        decode_max_tokens=decode_max_tokens,
                        renormalize=renormalize,
                    )
            if skip_routed_this_layer:
                _attach_moe_skip_routed(self, skip_max_tokens)
            elif prob_thresh > 0.0 or cum_prob > 0.0:
                _attach_moe_dynamic_prune(
                    getattr(self, "experts", None),
                    prob_thresh=prob_thresh,
                    cum_prob=cum_prob,
                    min_k=min_k,
                    decode_max_tokens=prune_max_tokens,
                    renormalize=renormalize,
                )
            if not skip_routed_this_layer and batch_top_e > 0:
                _attach_decode_only_moe_batch_top_e(
                    getattr(self, "experts", None),
                    batch_top_e=batch_top_e,
                    min_experts=full_k if decode_max_tokens > 0 else (eff_k if eff_k > 0 else full_k),
                    decode_max_tokens=bte_max_tokens,
                )
            return result

        @wraps(orig_causal_load)
        def causal_load_weights(self, weights):
            captured_bias = []

            def _filter_output_bias():
                for name, tensor in weights:
                    if name == "lm_head.bias":
                        captured_bias.append(tensor)
                        continue
                    yield name, tensor

            loaded = orig_causal_load(self, _filter_output_bias())
            text_cfg = (
                self.config.get_text_config()
                if hasattr(self.config, "get_text_config")
                else self.config
            )
            if hasattr(self, "lm_head"):
                first_param = next(self.lm_head.parameters(), None)
                dev = first_param.device if first_param is not None else torch.device("cpu")
                dtype = getattr(self.config, "dtype", None) or getattr(
                    getattr(self, "model_config", None), "dtype", torch.bfloat16
                )
                if not isinstance(dtype, torch.dtype):
                    dtype = torch.bfloat16
                num_local = getattr(self.lm_head, "num_embeddings_per_partition", None)
                if num_local is None and first_param is not None and first_param.ndim >= 1:
                    num_local = int(first_param.shape[0])
                if num_local is None:
                    num_local = int(getattr(text_cfg, "vocab_size", 0) or 0)
                v_start = int(getattr(self.lm_head, "vocab_start_index", 0) or 0)
                v_end = getattr(self.lm_head, "vocab_end_index", None)
                v_end_i = int(v_end) if v_end is not None else (v_start + int(num_local))

                bias_t = None
                if captured_bias:
                    raw_bias = captured_bias[-1]
                    if num_local and int(raw_bias.numel()) > int(num_local):
                        raw_bias = raw_bias[v_start : v_start + int(num_local)]
                    bias_t = raw_bias.to(device=dev, dtype=dtype).contiguous()
                    loaded.add("lm_head.bias")
                    logger.info(
                        "Loaded optional Qwen4 GGUF output.bias (%d elems, %s, nonzero=%d)",
                        int(bias_t.numel()),
                        str(bias_t.dtype),
                        int((bias_t != 0).sum().item()),
                    )

                lb_spec = os.getenv("KAILLM_LOOP_BREAKER", "").strip()
                if lb_spec and num_local:
                    from ..loop_breaker import apply_loop_breaker_to_bias

                    bias_t, lb_info = apply_loop_breaker_to_bias(
                        bias_t,
                        num_embeddings_per_partition=int(num_local),
                        vocab_start_index=v_start,
                        vocab_end_index=v_end_i,
                        spec=lb_spec,
                        device=dev,
                        dtype=dtype,
                    )
                    if lb_info is not None:
                        logger.info(
                            "Applied Qwen4 --loop-breaker %s (local_tokens=%d, merged_with_baked=%s)",
                            lb_info["normalized"],
                            lb_info["applied_local_tokens"],
                            lb_info["merged_with_baked"],
                        )

                if bias_t is not None:
                    self.lm_head.register_buffer("_kaillm_output_bias", bias_t, persistent=False)
                from .mtp_quant import maybe_quantize_qwen4_target_lm_head

                maybe_quantize_qwen4_target_lm_head(self)
            if _is_gguf_quant_config(getattr(self, "quant_config", None)) and (
                getattr(text_cfg, "qwen4_has_itq_moe", False)
                or getattr(text_cfg, "qwen4_has_comp", False)
            ):
                from .moe import load_qwen4_itq_and_comp

                first_param = next(self.parameters(), None)
                device = first_param.device if first_param is not None else torch.device("cpu")
                n_itq, n_comp = load_qwen4_itq_and_comp(self, device)
                logger.info(
                    "Loaded Qwen4 GGUF/kaiPTQ extensions: itq_stages=%d, compensators=%d",
                    n_itq,
                    n_comp,
                )
            if any(getattr(p, "_kaillm_cpu_offload", False) for p in self.parameters()):
                _downgrade_cudagraph_mode_for_eager_breaks(
                    getattr(self, "_kaillm_vllm_config", None),
                    "CPU-offloaded MoE experts active",
                )
            return loaded

        @wraps(orig_layer_init)
        def layer_init(self, vllm_config, layer_type, *args, prefix="", **kwargs):
            dtype = vllm_config.model_config.dtype
            if dtype != torch.bfloat16:
                def _hc_cfg(*a, **kw):
                    kw["params_dtype"] = dtype
                    return orig_hc_cfg(*a, **kw)
                prev = model_mod.HyperConnectionConfig
                model_mod.HyperConnectionConfig = _hc_cfg
                try:
                    res = orig_layer_init(self, vllm_config, layer_type, *args, prefix=prefix, **kwargs)
                finally:
                    model_mod.HyperConnectionConfig = prev
            else:
                res = orig_layer_init(self, vllm_config, layer_type, *args, prefix=prefix, **kwargs)
            if not _is_mtp_prefix(prefix):
                skip_ple_prefill = os.environ.get("KAILLM_QWEN4_SKIP_PLE_PREFILL", "0").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                skip_ple = skip_ple_prefill or os.environ.get(
                    "KAILLM_QWEN4_SKIP_PLE_ON_DECODE", "0"
                ).strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                if getattr(self, "ple", None) is not None and skip_ple:
                    _attach_ple_bypass(
                        self.ple,
                        sys.maxsize if skip_ple_prefill else _resolve_decode_skip_max_tokens(),
                        skip_kv_spec=skip_ple_prefill,
                    )
                if getattr(self, "ple", None) is None or skip_ple:
                    config = vllm_config.model_config.hf_text_config
                    skip_decode = _parse_layer_skip_set(
                        "KAILLM_QWEN4_SKIP_DECODE_LAYERS",
                        config,
                        layer_filter="all",
                        protect_first_last=True,
                        allow_ple=skip_ple,
                    )
                    skip_gdn = _parse_layer_skip_set(
                        "KAILLM_QWEN4_SKIP_GDN_LAYERS",
                        config,
                        gdn_only=True,
                        protect_first_last=True,
                        allow_ple=skip_ple,
                    )
                    skip_qsa = _parse_layer_skip_set(
                        "KAILLM_QWEN4_SKIP_QSA_LAYERS",
                        config,
                        layer_filter="qsa",
                        protect_first_last=True,
                        allow_ple=skip_ple,
                    )
                    lidx = getattr(self, "layer_idx", None)
                    if lidx is None:
                        lidx = _extract_layer_idx(prefix)
                    if lidx is not None and lidx in (skip_decode | skip_gdn | skip_qsa):
                        skip_layers_prefill = os.environ.get(
                            "KAILLM_QWEN4_SKIP_LAYERS_PREFILL", "0"
                        ).strip().lower() in ("1", "true", "yes", "on")
                        _attach_decode_only_gdn_skip(
                            self,
                            sys.maxsize if skip_layers_prefill else _resolve_decode_skip_max_tokens(),
                        )
                        if skip_layers_prefill:
                            _disable_skipped_gdn_kv_cache_spec(self)
            return res

        @wraps(orig_model_init)
        def model_init(self, *, vllm_config, prefix=""):
            quant_config = vllm_config.quant_config
            dtype = vllm_config.model_config.dtype
            orig_vpe = model_mod.VocabParallelEmbedding
            prev_hc = model_mod.HyperConnectionConfig
            if _is_gguf_quant_config(quant_config):
                def _gguf_vpe(*a, **kw):
                    kw.setdefault("quant_config", quant_config)
                    kw.setdefault("prefix", model_mod.maybe_prefix(prefix, "embed_tokens"))
                    return orig_vpe(*a, **kw)
                model_mod.VocabParallelEmbedding = _gguf_vpe
            if dtype != torch.bfloat16:
                def _hc_cfg(*a, **kw):
                    kw["params_dtype"] = dtype
                    return orig_hc_cfg(*a, **kw)
                model_mod.HyperConnectionConfig = _hc_cfg
            try:
                result = orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                model_mod.VocabParallelEmbedding = orig_vpe
                model_mod.HyperConnectionConfig = prev_hc
            self._kaillm_vllm_config = vllm_config
            _maybe_register_critical_token_mask(vllm_config)
            tcfg = vllm_config.model_config.hf_text_config
            _, _, inv_p4 = _load_qwen4_residual_perm_tensors(
                vllm_config,
                int(getattr(tcfg, "hidden_size", 0) or 0),
                int(getattr(tcfg, "hc_count", 4) or 4),
            )
            self._kaillm_mtp_inv_p4 = inv_p4
            if inv_p4 is not None:
                logger.info(
                    "Qwen4 residual-stream permutation detected: enabled standalone MTP hidden-state bridge (%d dims).",
                    inv_p4.numel(),
                )
            has_local_prefetch_ple = any(
                isinstance(m, Qwen4GGUFHostNGramEmbedding) and m.supports_prefetch
                for m in self.modules()
            )
            pp_size = int(getattr(getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1) or 1)
            engram_pin_off = (
                pp_size > 1
                and getattr(tcfg, "qwen4_engram_table", None) is not None
                and os.environ.get("KAILLM_QWEN4_ENGRAM_PIN", "auto").strip().lower() in ("0", "false", "no", "off")
            )
            if has_local_prefetch_ple or engram_pin_off:
                _downgrade_cudagraph_mode_for_eager_breaks(
                    vllm_config,
                    "demand-paged host-mmap Engram active (UVA unavailable/disabled)",
                )
            return result

        orig_model_forward = getattr(model_mod.Qwen4ExpModel, "forward", None)
        if orig_model_forward is not None:
            @wraps(orig_model_forward)
            def model_forward_with_mtp_unperm(self, *args, **kwargs):
                out = orig_model_forward(self, *args, **kwargs)
                inv_p4 = getattr(self, "_kaillm_mtp_inv_p4", None)
                buf = getattr(self, "_mtp_hidden_buffer", None)
                if inv_p4 is not None and buf is not None and torch.is_tensor(out):
                    if inv_p4.device != buf.device:
                        inv_p4 = inv_p4.to(buf.device)
                        self._kaillm_mtp_inv_p4 = inv_p4
                    n = out.shape[0]
                    buf[:n].copy_(buf[:n].index_select(-1, inv_p4))
                return out

            model_mod.Qwen4ExpModel.forward = model_forward_with_mtp_unperm

        @wraps(orig_causal_init)
        def causal_init(self, *, vllm_config, prefix=""):
            quant_config = vllm_config.quant_config
            orig_lm = model_mod.ParallelLMHead
            if _is_gguf_quant_config(quant_config) or _is_exl3_quant_config(quant_config):
                def _quant_lm(*a, **kw):
                    kw.setdefault("quant_config", quant_config)
                    return orig_lm(*a, **kw)
                model_mod.ParallelLMHead = _quant_lm
            try:
                result = orig_causal_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                model_mod.ParallelLMHead = orig_lm
            self._kaillm_vllm_config = vllm_config
            return result

        orig_compute_logits = getattr(model_mod.Qwen4ExpForCausalLM, "compute_logits", None)
        if orig_compute_logits is not None:
            @wraps(orig_compute_logits)
            def compute_logits_with_bias(self, hidden_states):
                bias = getattr(getattr(self, "lm_head", None), "_kaillm_output_bias", None)
                if bias is not None:
                    return self.logits_processor(self.lm_head, hidden_states, embedding_bias=bias)
                return orig_compute_logits(self, hidden_states)

            model_mod.Qwen4ExpForCausalLM.compute_logits = compute_logits_with_bias

        model_mod.Qwen4ExpSparseMoeBlock.__init__ = moe_init
        model_mod.Qwen4ExpDecoderLayer.__init__ = layer_init
        model_mod.Qwen4ExpModel.__init__ = model_init
        model_mod.Qwen4ExpForCausalLM.__init__ = causal_init
        model_mod.Qwen4ExpForCausalLM.load_weights = causal_load_weights
        model_mod._kaillm_gguf_patched = True

    if not getattr(mtp_mod, "_kaillm_gguf_patched", False):
        # Ensure MTP's fused QSA QKV+indexer linear matches Qwen4ExpForCausalLM.
        if "indexer.index_qk_proj" not in mtp_mod.Qwen4ExpMTP.packed_modules_mapping.get("qkv_proj", []):
            mtp_mod.Qwen4ExpMTP.packed_modules_mapping = {
                **mtp_mod.Qwen4ExpMTP.packed_modules_mapping,
                "qkv_proj": ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"],
            }

        orig_pred_init = mtp_mod.Qwen4ExpMultiTokenPredictor.__init__
        orig_mtp_init = mtp_mod.Qwen4ExpMTP.__init__
        orig_mtp_hc = mtp_mod.HyperConnectionConfig

        @wraps(orig_pred_init)
        def pred_init(self, *, vllm_config, prefix=""):
            target_vllm_config = vllm_config
            vllm_config = _resolve_standalone_mtp_vllm_config(vllm_config)
            dtype = vllm_config.model_config.dtype
            quant_config = vllm_config.quant_config
            prev_hc = mtp_mod.HyperConnectionConfig
            orig_make_draft = mtp_mod._make_draft_vllm_config
            # Keep `self.embed_tokens` unquantized (vLLM replaces it with target's
            # `embed_tokens` right after loading, matching `Qwen3_5MTP`), but ensure
            # `_make_draft_vllm_config` preserves the configured GGUF/YAQA quant_config
            # (`yaqa_sources`, `unquantized_modules`, `compact_gguf`) and records
            # `_qwen4_mtp_layer_offset` for `mtp.layers.<num_layers+idx>` prefix lookup
            # when the MTP draft itself is loaded from GGUF.
            if (
                (_is_gguf_quant_config(quant_config) and _is_gguf_draft_load(vllm_config))
                or _is_exl3_quant_config(quant_config)
            ):
                def _quant_make_draft(vcfg, mtp_start_layer_idx):
                    draft_vcfg = orig_make_draft(vcfg, mtp_start_layer_idx)
                    mtp_mod.configure_quant_config(quant_config, mtp_mod.Qwen4ExpMTP)
                    quant_config._qwen4_mtp_layer_offset = int(mtp_start_layer_idx)
                    draft_vcfg.quant_config = quant_config
                    return draft_vcfg
                mtp_mod._make_draft_vllm_config = _quant_make_draft
            if dtype != torch.bfloat16:
                def _hc_cfg(*a, **kw):
                    kw["params_dtype"] = dtype
                    return orig_mtp_hc(*a, **kw)
                mtp_mod.HyperConnectionConfig = _hc_cfg
            try:
                res = orig_pred_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                mtp_mod._make_draft_vllm_config = orig_make_draft
                mtp_mod.HyperConnectionConfig = prev_hc
            tcfg = target_vllm_config.model_config.hf_text_config
            _, inv_perm, _ = _load_qwen4_residual_perm_tensors(
                target_vllm_config,
                int(getattr(tcfg, "hidden_size", 0) or 0),
                int(getattr(tcfg, "hc_count", 4) or 4),
            )
            self._kaillm_mtp_inv_perm = inv_perm
            return res

        orig_pred_embed = getattr(mtp_mod.Qwen4ExpMultiTokenPredictor, "embed_input_ids", None)
        if orig_pred_embed is not None:
            @wraps(orig_pred_embed)
            def pred_embed_with_unperm(self, input_ids):
                out = orig_pred_embed(self, input_ids)
                inv_p = getattr(self, "_kaillm_mtp_inv_perm", None)
                if inv_p is not None:
                    if inv_p.device != out.device:
                        inv_p = inv_p.to(out.device)
                        self._kaillm_mtp_inv_perm = inv_p
                    out = out.index_select(-1, inv_p)
                return out

            mtp_mod.Qwen4ExpMultiTokenPredictor.embed_input_ids = pred_embed_with_unperm

        @wraps(orig_mtp_init)
        def mtp_init(self, *, vllm_config, prefix=""):
            target_vllm_config = vllm_config
            vllm_config = _resolve_standalone_mtp_vllm_config(vllm_config)
            quant_config = vllm_config.quant_config
            orig_lm = mtp_mod.ParallelLMHead
            if (
                (_is_gguf_quant_config(quant_config) and _is_gguf_draft_load(vllm_config))
                or _is_exl3_quant_config(quant_config)
            ):
                def _quant_lm(*a, **kw):
                    kw.setdefault("quant_config", quant_config)
                    return orig_lm(*a, **kw)
                mtp_mod.ParallelLMHead = _quant_lm
            try:
                res = orig_mtp_init(self, vllm_config=vllm_config, prefix=prefix)
            finally:
                mtp_mod.ParallelLMHead = orig_lm
            tcfg = target_vllm_config.model_config.hf_text_config
            perm, _, _ = _load_qwen4_residual_perm_tensors(
                target_vllm_config,
                int(getattr(tcfg, "hidden_size", 0) or 0),
                int(getattr(tcfg, "hc_count", 4) or 4),
            )
            self._kaillm_mtp_perm = perm
            return res

        orig_mtp_compute_logits = getattr(mtp_mod.Qwen4ExpMTP, "compute_logits", None)
        if orig_mtp_compute_logits is not None:
            @wraps(orig_mtp_compute_logits)
            def mtp_compute_logits_with_perm_and_bias(self, hidden_states, spec_step_idx=0):
                perm = getattr(self, "_kaillm_mtp_perm", None)
                shortlist_ids = getattr(self, "_kaillm_mtp_shortlist_ids", None)
                if shortlist_ids is not None:
                    if perm is not None and getattr(self, "_kaillm_mtp_shortlist_needs_perm", False):
                        if perm.device != hidden_states.device:
                            perm = perm.to(hidden_states.device)
                            self._kaillm_mtp_perm = perm
                        hidden_states = hidden_states.index_select(-1, perm)
                    sbias = (
                        None
                        if getattr(self, "_kaillm_skip_shortlist_bias", False)
                        else getattr(self.lm_head, "_kaillm_shortlist_bias", None)
                    )
                    logits = self.lm_head.quant_method.apply(self.lm_head, hidden_states, bias=sbias)
                    lp = getattr(self, "logits_processor", None)
                    if lp is not None:
                        if getattr(lp, "soft_cap", None) is not None:
                            logits = torch.tanh(logits / lp.soft_cap) * lp.soft_cap
                        if getattr(lp, "scale", 1.0) != 1.0:
                            logits = logits * lp.scale
                    return logits
                if perm is not None and not getattr(self, "_kaillm_mtp_own_lm_head", False):
                    if perm.device != hidden_states.device:
                        perm = perm.to(hidden_states.device)
                        self._kaillm_mtp_perm = perm
                    hidden_states = hidden_states.index_select(-1, perm)
                bias = getattr(self, "_kaillm_mtp_draft_bias", None)
                if bias is None:
                    bias = getattr(getattr(self, "lm_head", None), "_kaillm_output_bias", None)
                if bias is not None:
                    return self.logits_processor(self.lm_head, hidden_states, embedding_bias=bias)
                return orig_mtp_compute_logits(self, hidden_states, spec_step_idx=spec_step_idx)

            mtp_mod.Qwen4ExpMTP.compute_logits = mtp_compute_logits_with_perm_and_bias

        orig_mtp_load_weights = getattr(mtp_mod.Qwen4ExpMTP, "load_weights", None)
        if orig_mtp_load_weights is not None:
            @wraps(orig_mtp_load_weights)
            def mtp_load_weights_with_quant(self, weights):
                loaded = orig_mtp_load_weights(self, weights)
                from .mtp_quant import maybe_quantize_qwen4_mtp

                maybe_quantize_qwen4_mtp(self)
                return loaded

            mtp_mod.Qwen4ExpMTP.load_weights = mtp_load_weights_with_quant

        # Allow quantized standalone MTP draft heads to keep their own quantized lm_head
        # without triggering torch.equal(draft.weight, target.weight) on GGUF ParallelLMHead.
        try:
            from vllm.v1.worker.gpu.spec_decode.eagle import utils as _eagle_utils

            if not getattr(_eagle_utils, "_kaillm_should_share_patched", False):
                _orig_should_share = _eagle_utils._should_share

                @wraps(_orig_should_share)
                def _kaillm_should_share(eagle, flag, draft, target):
                    if flag == "has_own_lm_head" and getattr(eagle, "_kaillm_mtp_own_lm_head", False):
                        return False
                    if draft is not None and target is not None:
                        if not hasattr(draft, "weight") or not hasattr(target, "weight"):
                            return not getattr(eagle, flag, False)
                    return _orig_should_share(eagle, flag, draft, target)

                _eagle_utils._should_share = _kaillm_should_share
                _eagle_utils._kaillm_should_share_patched = True
        except Exception:
            pass

        mtp_mod.Qwen4ExpMultiTokenPredictor.__init__ = pred_init
        mtp_mod.Qwen4ExpMTP.__init__ = mtp_init
        mtp_mod._kaillm_gguf_patched = True


def _bind_qsa_decode_args(
    q,
    k_cache,
    page_table,
    visible_blocks,
    token_topk,
    compress_ratio,
    decode_query_len,
    block_indices,
):
    return (
        q,
        k_cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices,
    )


def _bind_qsa_prefill_args(
    q,
    k_cache,
    page_table,
    query_start_loc,
    visible_blocks,
    token_topk,
    compress_ratio,
    max_query_len,
    block_indices,
    max_seq_len,
):
    return (
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        token_topk,
        compress_ratio,
        max_query_len,
        block_indices,
        max_seq_len,
    )


class _LogitsBudgetEnvs:
    """`vllm.envs` seen by `qsa_indexer` with a smaller `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`.

    `vllm.envs` is cached after start-up, so changing `os.environ` would not reach the
    indexer: its module-level `envs` name is swapped for the duration of one call.
    """

    def __init__(self, base, max_logits_mb: int) -> None:
        self._base = base
        self.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = int(max_logits_mb)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _make_prefill_workspace_guard(idx_ops):
    """Build the OOM policy of `qsa_select_paged_prefill` from the environment."""
    from .prefill_workspace import (
        PrefillWorkspaceGuard,
        minimum_budget_mib,
        prefill_workspace_mode,
        stock_budget_mib,
    )

    def capturing() -> bool:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def empty_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oom = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
    guard = PrefillWorkspaceGuard(
        prefill_workspace_mode(),
        stock_budget_mib(idx_ops.envs),
        minimum_budget_mib(),
        empty_cache=empty_cache,
        oom_types=(oom,),
        capturing=capturing,
    )
    logger.info(
        "Qwen4 QSA prefill workspace: mode=%s, stock budget %d MiB, minimum %d MiB",
        guard.mode,
        guard.default_mib,
        guard.min_mib,
    )
    return guard


def _patch_qsa_sm75() -> None:
    """Allow FP16 & TU116 NO_TC execution in QSA attention, indexer, and caches."""
    from vllm.models.qwen4_exp.common import qsa_cache as cache_mod
    from vllm.models.qwen4_exp.nvidia import indexer_qsa as idx_mod
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as idx_ops

    if getattr(qsa_mod, "_kaillm_sm75_patched", False):
        return

    # 1. Backend supported dtypes: allow float16 alongside bfloat16 (exact FP16 KV on sm_75!).
    if torch.float16 not in qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_dtypes:
        qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_dtypes = [
            *qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_dtypes,
            torch.float16,
        ]
    if "float16" not in qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes:
        qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes = [
            *qsa_mod.Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes,
            "float16",
        ]
    if torch.float16 not in cache_mod.QSAStateBackend.supported_dtypes:
        cache_mod.QSAStateBackend.supported_dtypes = [
            *cache_mod.QSAStateBackend.supported_dtypes,
            torch.float16,
        ]
    if "float16" not in cache_mod.QSAStateBackend.supported_kv_cache_dtypes:
        cache_mod.QSAStateBackend.supported_kv_cache_dtypes = [
            *cache_mod.QSAStateBackend.supported_kv_cache_dtypes,
            "float16",
        ]

    # 2. Qwen4ExpQSAFlashAttentionImpl & Builder: bypass false FlashAttention checks on sm_75 & allow FP16.
    impl_cls = qsa_mod.Qwen4ExpQSAFlashAttentionImpl
    orig_impl_init = impl_cls.__init__
    builder_cls = qsa_mod.Qwen4ExpQSAMetadataBuilder
    orig_builder_init = builder_cls.__init__

    def _run_with_fa_bypass(fn, *args, **kwargs):
        from vllm.v1.attention.backends import flash_attn as fa_mod

        orig_fa_check = qsa_mod.is_flash_attn_varlen_func_available
        orig_fa_ver = getattr(fa_mod, "get_flash_attn_version", None)
        orig_fa_avail = getattr(fa_mod, "is_flash_attn_varlen_func_available", None)
        is_sm75 = torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0)
        # QSA never calls FlashAttention (it uses Triton QSA kernels); sm_75 lacks FA2.
        qsa_mod.is_flash_attn_varlen_func_available = lambda: True
        if is_sm75:
            if orig_fa_ver is not None:
                fa_mod.get_flash_attn_version = lambda *a, **kw: 2
            if orig_fa_avail is not None:
                fa_mod.is_flash_attn_varlen_func_available = lambda: True
        try:
            return fn(*args, **kwargs)
        finally:
            qsa_mod.is_flash_attn_varlen_func_available = orig_fa_check
            if is_sm75:
                if orig_fa_ver is not None:
                    fa_mod.get_flash_attn_version = orig_fa_ver
                if orig_fa_avail is not None:
                    fa_mod.is_flash_attn_varlen_func_available = orig_fa_avail

    @wraps(orig_builder_init)
    def builder_init(self, *args, **kwargs):
        return _run_with_fa_bypass(orig_builder_init, self, *args, **kwargs)

    builder_cls.__init__ = builder_init

    @wraps(orig_impl_init)
    def impl_init(self, *args, **kwargs):
        # Temporarily map "float16" -> "auto" past the upstream kv_cache_dtype guard if needed.
        if len(args) >= 7 and args[6] in ("float16", "half"):
            args = (*args[:6], "auto", *args[7:])
        elif kwargs.get("kv_cache_dtype") in ("float16", "half"):
            kwargs["kv_cache_dtype"] = "auto"
        return _run_with_fa_bypass(orig_impl_init, self, *args, **kwargs)

    impl_cls.__init__ = impl_init

    orig_forward_qsa = impl_cls.forward_qsa

    @wraps(orig_forward_qsa)
    def forward_qsa(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        token_to_req,
        use_prefill_config,
        output_gate,
        output_scale=None,
        output_block_scale=None,
    ):
        use_sm75 = query.dtype == torch.float16 or (
            query.is_cuda and torch.cuda.get_device_capability(query.device) < (8, 0)
        )
        if not use_sm75:
            return orig_forward_qsa(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                token_to_req,
                use_prefill_config,
                output_gate,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
            )
        from .qsa_sm75 import qsa_sparse_paged_attention_sm75

        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens == 0:
            output.zero_()
            return output
        if num_tokens < int(output.shape[0]):
            output[num_tokens:].zero_()
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        qsa_sparse_paged_attention_sm75(
            query[:num_tokens],
            key_cache,
            value_cache,
            layer.topk_indices_buffer[:num_tokens],
            attn_metadata.block_table,
            token_to_req[:num_tokens],
            use_prefill_config,
            output[:num_tokens],
            output_gate=output_gate[:num_tokens],
        )
        return output

    impl_cls.forward_qsa = forward_qsa

    # 3. Qwen4ExpQSAAttention & QSAIndexer: allow FP16 model_config.dtype & disable BF16-only fused prepare.
    orig_qsa_init = qsa_mod.Qwen4ExpQSAAttention.__init__
    orig_idx_init = idx_mod.QSAIndexer.__init__

    @wraps(orig_idx_init)
    def idx_init(self, *, vllm_config, config, layer_id, rotary_emb, quant_config=None, prefix="", **kwargs):
        orig_dtype = vllm_config.model_config.dtype
        if orig_dtype == torch.float16:
            vllm_config.model_config.dtype = torch.bfloat16
            try:
                orig_idx_init(
                    self,
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=layer_id,
                    rotary_emb=rotary_emb,
                    quant_config=quant_config,
                    prefix=prefix,
                    **kwargs,
                )
            finally:
                vllm_config.model_config.dtype = orig_dtype
            self.use_fused_pre_indexer = False
            self.indexer_dtype = torch.float16
            # Ensure QSA key caches use FP16 (not BF16) on sm_75.
            for cache_name in ("raw_key_cache", "compressed_key_cache"):
                cache = getattr(self, cache_name, None)
                if cache is not None and hasattr(cache, "dtype"):
                    cache.dtype = torch.float16
            return
        orig_idx_init(
            self,
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=rotary_emb,
            quant_config=quant_config,
            prefix=prefix,
            **kwargs,
        )

    @wraps(orig_qsa_init)
    def qsa_init(self, *, vllm_config, config, layer_id, quant_config=None, reduce_results=True, prefix="", **kwargs):
        # When fuse_indexer_projection=True (lora_config is None), Qwen4ExpQSAAttention
        # builds throw-away 3-shard QKVParallelLinear & QSAIndexer.index_qk_proj before
        # immediately replacing both with the 4-shard Qwen4ExpQSAQKVIndexerLinear.
        # Skip eager YAQA/compact materialization on those throw-away modules so only the
        # final 4-shard Qwen4ExpQSAQKVIndexerLinear consumes the packed qkv_proj shards.
        skip_temp = vllm_config.lora_config is None and _is_gguf_quant_config(quant_config)
        orig_qkv_cls = qsa_mod.QKVParallelLinear
        orig_idx_cls = qsa_mod.QSAIndexer
        orig_qkv_idx_cls = getattr(qsa_mod, "Qwen4ExpQSAQKVIndexerLinear", None)
        restore_unfused_index_qk: list[tuple[object, str, str]] = []
        # Upstream vLLM 0.34.0 mixed-quant guard: when qkv_proj and
        # indexer.index_qk_proj use different quant_method types (e.g. Humming
        # QKV + ignored BF16 indexer), keep indexer.index_qk_proj unfused.
        # GGUF handles quantized QKV + unquantized/GGUF indexer inside its own
        # fused Qwen4ExpQSAQKVIndexerLinear weight loader, so keep GGUF fused.
        guard_mixed_qkv_indexer = (
            orig_qkv_idx_cls is not None
            and vllm_config.lora_config is None
            and quant_config is not None
            and not _is_gguf_quant_config(quant_config)
        )

        def _make_temp_wrapper(cls):
            def _wrapped(*a, **kw):
                quant_config._qwen4_skip_yaqa_temp = True
                try:
                    return cls(*a, **kw)
                finally:
                    quant_config._qwen4_skip_yaqa_temp = False
            return _wrapped

        def _guarded_qkv_indexer(qkv_proj, index_size, *a, **kw):
            eff_quant = a[0] if a else kw.get("quant_config")
            idx = getattr(self, "indexer", None)
            idx_proj = getattr(idx, "index_qk_proj", None)
            qkv_qm = getattr(qkv_proj, "quant_method", None)
            idx_qm = getattr(idx_proj, "quant_method", None)
            qkv_scheme = getattr(qkv_proj, "scheme", None)
            idx_scheme = getattr(idx_proj, "scheme", None)
            scheme_diff = (type(qkv_scheme) is not type(idx_scheme)) or (
                qkv_scheme is not None and repr(qkv_scheme) != repr(idx_scheme)
            )
            if (
                eff_quant is not None
                and qkv_qm is not None
                and idx_qm is not None
                and (type(qkv_qm) is not type(idx_qm) or scheme_diff)
            ):
                restore_unfused_index_qk.append(
                    (idx_proj, type(qkv_qm).__name__, type(idx_qm).__name__)
                )
                return qkv_proj
            if orig_qkv_pmm is not None and pmm is not None:
                pmm["qkv_proj"] = orig_qkv_pmm
            return orig_qkv_idx_cls(qkv_proj, index_size, *a, **kw)

        def _restore_unfused_if_needed() -> None:
            if not restore_unfused_index_qk:
                return
            idx_proj, qkv_qm_name, idx_qm_name = restore_unfused_index_qk[0]
            idx = getattr(self, "indexer", None)
            if idx is not None and not hasattr(idx, "index_qk_proj"):
                idx.index_qk_proj = idx_proj
            self.fuse_indexer_projection = False
            if hasattr(self, "index_qk_size"):
                delattr(self, "index_qk_size")
            if not getattr(_patch_qsa_sm75, "_logged_unfused_mixed_indexer", False):
                _patch_qsa_sm75._logged_unfused_mixed_indexer = True
                logger.info(
                    "kaiLLM qwen4 QSA: keeping indexer.index_qk_proj unfused for mixed quantization (%s vs %s)",
                    qkv_qm_name,
                    idx_qm_name,
                )

        orig_dtype = vllm_config.model_config.dtype
        pmm = getattr(quant_config, "packed_modules_mapping", None) if guard_mixed_qkv_indexer else None
        orig_qkv_pmm = None
        if (
            isinstance(pmm, dict)
            and isinstance(pmm.get("qkv_proj"), (list, tuple))
            and "indexer.index_qk_proj" in pmm["qkv_proj"]
        ):
            orig_qkv_pmm = pmm["qkv_proj"]
            pmm["qkv_proj"] = [s for s in orig_qkv_pmm if s != "indexer.index_qk_proj"]
        if skip_temp:
            qsa_mod.QKVParallelLinear = _make_temp_wrapper(orig_qkv_cls)
            qsa_mod.QSAIndexer = _make_temp_wrapper(orig_idx_cls)
        if guard_mixed_qkv_indexer:
            qsa_mod.Qwen4ExpQSAQKVIndexerLinear = _guarded_qkv_indexer
        try:
            if orig_dtype == torch.float16:
                vllm_config.model_config.dtype = torch.bfloat16
                try:
                    orig_qsa_init(
                        self,
                        vllm_config=vllm_config,
                        config=config,
                        layer_id=layer_id,
                        quant_config=quant_config,
                        reduce_results=reduce_results,
                        prefix=prefix,
                        **kwargs,
                    )
                finally:
                    vllm_config.model_config.dtype = orig_dtype
                _restore_unfused_if_needed()
                self.kv_cache_torch_dtype = torch.float16
                self.use_fused_qsa_prepare = False
                # orig_qsa_init called QSAIndexer while model_config.dtype was temporarily
                # bfloat16, so enforce FP16 on the indexer and both QSA side caches here too!
                idx = getattr(self, "indexer", None)
                if idx is not None:
                    idx.use_fused_pre_indexer = False
                    idx.indexer_dtype = torch.float16
                    for cache_name in ("raw_key_cache", "compressed_key_cache"):
                        cache = getattr(idx, cache_name, None)
                        if cache is not None and hasattr(cache, "dtype"):
                            cache.dtype = torch.float16
                return
            orig_qsa_init(
                self,
                vllm_config=vllm_config,
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                reduce_results=reduce_results,
                prefix=prefix,
                **kwargs,
            )
            _restore_unfused_if_needed()
        finally:
            if orig_qkv_pmm is not None and pmm is not None:
                pmm["qkv_proj"] = orig_qkv_pmm
            if guard_mixed_qkv_indexer:
                qsa_mod.Qwen4ExpQSAQKVIndexerLinear = orig_qkv_idx_cls
            if skip_temp:
                qsa_mod.QKVParallelLinear = orig_qkv_cls
                qsa_mod.QSAIndexer = orig_idx_cls

    idx_mod.QSAIndexer.__init__ = idx_init
    qsa_mod.Qwen4ExpQSAAttention.__init__ = qsa_init

    # 3b. QSAIndexer.forward: on sm < 80 / FP16 unfused path, or whenever flashinfer.norm is
    # unavailable on the unfused QSA path (e.g. quantized QSA KV cache on sm_86/sm_120 without
    # flashinfer), provide pure-PyTorch FP32 `gemma_rmsnorm` fallback.
    orig_idx_forward = idx_mod.QSAIndexer.forward
    try:
        from flashinfer.norm import gemma_rmsnorm as _fi_gemma_rmsnorm  # noqa: F401

        _has_flashinfer_norm = True
    except Exception:
        _has_flashinfer_norm = False

    def _gemma_rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        return (xf * rrms * (1.0 + weight.float())).to(x.dtype)

    @wraps(orig_idx_forward)
    def idx_forward_safe(self, *args, **kwargs):
        proj = args[0] if args else kwargs.get("projected_qk")
        attn_obj = kwargs.get("attn")
        if attn_obj is None and len(args) >= 4:
            attn_obj = args[3]
        unfused_no_fi = (not _has_flashinfer_norm) and (
            attn_obj is None or not getattr(attn_obj, "use_fused_qsa_prepare", True)
        )
        need_fallback = unfused_no_fi or (
            proj is not None
            and (
                proj.dtype == torch.float16
                or (proj.is_cuda and torch.cuda.get_device_capability(proj.device) < (8, 0))
            )
        )
        if not need_fallback:
            return orig_idx_forward(self, *args, **kwargs)
        import sys
        import types

        orig_fi = sys.modules.get("flashinfer")
        orig_fi_norm = sys.modules.get("flashinfer.norm")
        orig_fn = getattr(orig_fi_norm, "gemma_rmsnorm", None) if orig_fi_norm is not None else None
        if orig_fi_norm is not None:
            orig_fi_norm.gemma_rmsnorm = _gemma_rmsnorm_torch
        else:
            stub_norm = types.ModuleType("flashinfer.norm")
            stub_norm.gemma_rmsnorm = _gemma_rmsnorm_torch
            if orig_fi is None:
                stub_fi = types.ModuleType("flashinfer")
                stub_fi.norm = stub_norm
                sys.modules["flashinfer"] = stub_fi
            sys.modules["flashinfer.norm"] = stub_norm
        try:
            return orig_idx_forward(self, *args, **kwargs)
        finally:
            if orig_fi_norm is not None:
                if orig_fn is not None:
                    orig_fi_norm.gemma_rmsnorm = orig_fn
            else:
                sys.modules.pop("flashinfer.norm", None)
                if orig_fi is None:
                    sys.modules.pop("flashinfer", None)

    idx_mod.QSAIndexer.forward = idx_forward_safe

    # 4. Route QSA indexer scoring & warmup to sm75-safe path on sm < 80 / FP16.
    orig_select_decode = idx_ops.qsa_select_paged_decode
    orig_select_prefill = idx_ops.qsa_select_paged_prefill
    orig_warmup_qsa = qsa_ops.warmup_qsa_sparse_paged_attention
    orig_warmup_idx = idx_ops.warmup_qsa_mqa_paged_decode

    @wraps(orig_warmup_qsa)
    def warmup_qsa_safe(*args, **kwargs):
        if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0):
            return
        return orig_warmup_qsa(*args, **kwargs)

    @wraps(orig_warmup_idx)
    def warmup_idx_safe(*args, **kwargs):
        if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0):
            return
        return orig_warmup_idx(*args, **kwargs)

    @wraps(orig_select_decode)
    def select_decode_safe(*args, **kwargs):
        q = args[0] if args else kwargs["q"]
        if q.dtype != torch.float16 and (not q.is_cuda or torch.cuda.get_device_capability(q.device) >= (8, 0)):
            return orig_select_decode(*args, **kwargs)
        (
            q,
            k_cache,
            page_table,
            visible_blocks,
            token_topk,
            compress_ratio,
            decode_query_len,
            block_indices,
        ) = _bind_qsa_decode_args(*args, **kwargs)
        from .qsa_sm75 import qsa_mqa_logits_sm75

        num_rows = q.shape[0]
        if num_rows == 0:
            return
        block_topk = token_topk // compress_ratio
        columns = page_table.shape[1] * k_cache.shape[1]
        max_cols = max(columns, 1)
        logits = torch.full((num_rows, max_cols), float("-inf"), dtype=torch.float32, device=q.device)
        num_requests = num_rows // decode_query_len
        token_to_req = (
            torch.arange(num_requests, dtype=torch.int32, device=q.device)
            .repeat_interleave(decode_query_len)
        )
        qsa_mqa_logits_sm75(q, k_cache, page_table, token_to_req, visible_blocks, logits)
        k_eff = min(block_topk, max_cols)
        block_ids = torch.topk(logits, k_eff, dim=-1).indices.to(torch.int32)
        in_range = torch.arange(k_eff, device=q.device).unsqueeze(0) < visible_blocks[:num_rows].unsqueeze(1)
        block_ids = torch.where(in_range, block_ids, -1)
        block_indices[:, :k_eff].copy_(block_ids)
        if k_eff < block_topk:
            block_indices[:, k_eff:].fill_(-1)

    prefill_guard = _make_prefill_workspace_guard(idx_ops)

    # `qsa_select_paged_prefill` allocates its two workspaces (logits and top-k) before
    # writing any rows of `block_indices`, so a failed allocation leaves the output buffer
    # untouched and the call can be replayed cleanly with a smaller budget.
    # Re-entrancy guard falls back to the stock budget if a nested call ever occurs.
    prefill_in_flight = False

    def select_prefill_with_budget(budget_mib, args, kwargs):
        nonlocal prefill_in_flight
        if budget_mib is None:
            return orig_select_prefill(*args, **kwargs)
        if prefill_in_flight:
            logger.warning(
                "Qwen4 QSA prefill: re-entrant call, keeping the stock logits workspace"
            )
            return orig_select_prefill(*args, **kwargs)
        stock_envs = idx_ops.envs
        prefill_in_flight = True
        idx_ops.envs = _LogitsBudgetEnvs(stock_envs, budget_mib)
        try:
            return orig_select_prefill(*args, **kwargs)
        finally:
            idx_ops.envs = stock_envs
            prefill_in_flight = False

    @wraps(orig_select_prefill)
    def select_prefill_safe(*args, **kwargs):
        q = args[0] if args else kwargs["q"]
        if q.dtype != torch.float16 and (not q.is_cuda or torch.cuda.get_device_capability(q.device) >= (8, 0)):
            if prefill_guard.mode == "strict":
                return orig_select_prefill(*args, **kwargs)
            return prefill_guard.run(
                lambda budget_mib: select_prefill_with_budget(budget_mib, args, kwargs)
            )
        (
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            token_topk,
            compress_ratio,
            max_query_len,
            block_indices,
            max_seq_len,
        ) = _bind_qsa_prefill_args(*args, **kwargs)
        del max_query_len
        from .qsa_sm75 import qsa_mqa_logits_sm75

        num_rows = q.shape[0]
        if num_rows == 0:
            return
        block_topk = token_topk // compress_ratio
        columns = page_table.shape[1] * k_cache.shape[1]
        seq_blocks = (int(max_seq_len) + compress_ratio - 1) // compress_ratio
        max_cols = min(max(seq_blocks, 1), max(columns, 1))
        logits = torch.full((num_rows, max_cols), float("-inf"), dtype=torch.float32, device=q.device)
        rel_starts = query_start_loc - query_start_loc[0]
        row_idx = torch.arange(num_rows, device=q.device, dtype=rel_starts.dtype)
        token_to_req = torch.searchsorted(rel_starts[1:], row_idx, right=True).clamp_(
            0, max(page_table.shape[0] - 1, 0)
        ).to(torch.int32)
        qsa_mqa_logits_sm75(q, k_cache, page_table, token_to_req, visible_blocks[:num_rows], logits)
        k_eff = min(block_topk, max_cols)
        block_ids = torch.topk(logits, k_eff, dim=-1).indices.to(torch.int32)
        in_range = torch.arange(k_eff, device=q.device).unsqueeze(0) < visible_blocks[:num_rows].unsqueeze(1)
        block_ids = torch.where(in_range, block_ids, -1)
        block_indices[:, :k_eff].copy_(block_ids)
        if k_eff < block_topk:
            block_indices[:, k_eff:].fill_(-1)

    qsa_ops.warmup_qsa_sparse_paged_attention = warmup_qsa_safe
    idx_ops.warmup_qsa_mqa_paged_decode = warmup_idx_safe
    idx_ops.qsa_select_paged_decode = select_decode_safe
    idx_ops.qsa_select_paged_prefill = select_prefill_safe
    qsa_mod._kaillm_sm75_patched = True


def _patch_gdn_sm75() -> None:
    """Route GDN chunk prefill on sm < 80 to pure-PyTorch FP32 cuBLAS (zero Triton tl.dot/mma.sync)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() >= (8, 0):
        return
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    except ImportError:
        return
    if not getattr(gdn, "_kaillm_sm75_gdn_patched", False):
        orig_chunk = getattr(gdn, "fla_chunk_gated_delta_rule", None)
        if orig_chunk is not None:
            @wraps(orig_chunk)
            def chunk_sm75(*args, **kwargs):
                q = args[0] if args else kwargs.get("q")
                if q is not None and q.is_cuda and torch.cuda.get_device_capability(q.device) < (8, 0):
                    from .qsa_sm75 import chunk_gated_delta_rule_sm75

                    return chunk_gated_delta_rule_sm75(*args, **kwargs)
                return orig_chunk(*args, **kwargs)

            gdn.fla_chunk_gated_delta_rule = chunk_sm75
            try:
                from vllm.third_party.flash_linear_attention.ops import chunk as fla_chunk_mod

                if getattr(fla_chunk_mod, "chunk_gated_delta_rule", None) is orig_chunk:
                    fla_chunk_mod.chunk_gated_delta_rule = chunk_sm75
            except ImportError:
                pass
            # Also intercept ChunkGatedDeltaRule.forward_native / forward_cuda if present.
            chunk_op_cls = getattr(gdn, "ChunkGatedDeltaRule", None)
            if chunk_op_cls is not None:
                for meth_name in ("forward_native", "forward_cuda"):
                    orig_m = getattr(chunk_op_cls, meth_name, None)
                    if callable(orig_m):
                        def _make_sm75_meth(fn):
                            @wraps(fn)
                            def _wrapped(self_op, *a, **kw):
                                q = a[0] if a else kw.get("q")
                                if q is not None and q.is_cuda and torch.cuda.get_device_capability(q.device) < (8, 0):
                                    from .qsa_sm75 import chunk_gated_delta_rule_sm75

                                    return chunk_gated_delta_rule_sm75(*a, **kw)
                                return fn(self_op, *a, **kw)
                            return _wrapped
                        setattr(chunk_op_cls, meth_name, _make_sm75_meth(orig_m))
        gdn._kaillm_sm75_gdn_patched = True

    # Skip FLA Triton GDN warmup on sm < 80 so TU116 NO_TC never launches tl.dot kernels at boot.
    try:
        from vllm.model_executor.warmup import qwen_triton_warmup as qtw

        if not getattr(qtw, "_kaillm_sm75_patched", False):
            for attr in dir(qtw):
                if attr.startswith("warmup_") and callable(getattr(qtw, attr)):
                    orig_w = getattr(qtw, attr)

                    def _make_noop(fn):
                        @wraps(fn)
                        def _wrapped(*a, **kw):
                            if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0):
                                return
                            return fn(*a, **kw)
                        return _wrapped

                    setattr(qtw, attr, _make_noop(orig_w))
            qtw._kaillm_sm75_patched = True
    except ImportError:
        pass


def _is_qwen4_draft(model) -> bool:
    return type(model).__name__ == "Qwen4ExpMTP"


def _apply_draft_graph_policy(speculator, cudagraph_mode) -> str | None:
    """Downgrade the draft's CUDA graph managers per `draft_graphs.draft_graph_policy`.

    Only the Qwen4-Exp MTP draft is touched; the target model runner keeps its graphs.
    Returns the policy applied, or None when the speculator is not a Qwen4 draft.
    """
    from .draft_graphs import (
        CAPTURE_ALL,
        DRAFT_EAGER,
        draft_graph_policy,
        module_has_host_experts,
    )

    model = getattr(speculator, "model", None)
    if model is None or not _is_qwen4_draft(model):
        return None
    policy, reason = draft_graph_policy(module_has_host_experts(model))
    if policy == CAPTURE_ALL or not cudagraph_mode:
        return policy
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import (
        SpeculatorCudaGraphManager,
    )

    speculator.prefill_cudagraph_manager = SpeculatorCudaGraphManager(
        speculator.vllm_config,
        speculator.device,
        CUDAGraphMode.NONE,
        speculator.num_speculative_steps + 1,
    )
    if policy == DRAFT_EAGER:
        speculator.decode_cudagraph_manager = SpeculatorCudaGraphManager(
            speculator.vllm_config,
            speculator.device,
            CUDAGraphMode.NONE,
            decode_query_len=1,
        )
    msg = (
        f"kaiLLM qwen4: MTP draft CUDA graphs -> {policy} "
        f"(draft prefill eager{', draft decode eager' if policy == DRAFT_EAGER else ''}; "
        f"target graphs unchanged): {reason}"
    )
    print(msg, file=sys.stderr, flush=True)
    logger.info("%s", msg)
    return policy


def _patch_mtp_draft_cudagraphs() -> None:
    """Hook target-dependent AR speculator: draft CUDA-graph policy + L2 shortlist sampling."""
    from functools import partial

    from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_mod
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as spec_mod

    cls = spec_mod.TargetDependentARSpeculator
    if not getattr(cls, "_kaillm_qwen4_draft_graphs", False):
        orig_init_cg = cls.init_cudagraph_manager

        @wraps(orig_init_cg)
        def init_cudagraph_manager(self, cudagraph_mode):
            orig_init_cg(self, cudagraph_mode)
            _apply_draft_graph_policy(self, cudagraph_mode)

        cls.init_cudagraph_manager = init_cudagraph_manager

        orig_load_model = cls.load_model

        @wraps(orig_load_model)
        def load_model_with_shortlist(self, target_model):
            orig_load_model(self, target_model)
            draft_model = getattr(self, "model", None)
            if draft_model is not None and _is_qwen4_draft(draft_model):
                t_lang = (
                    target_model.get_language_model()
                    if hasattr(target_model, "get_language_model")
                    else target_model
                )
                t_lm_head = getattr(t_lang, "lm_head", None) or getattr(target_model, "lm_head", None)
                from .mtp_quant import (
                    maybe_attach_draft_wait_bias,
                    maybe_build_mtp_shortlist_lm_head,
                )

                sl_res = maybe_build_mtp_shortlist_lm_head(draft_model, target_lm_head=t_lm_head)
                if sl_res is None:
                    maybe_attach_draft_wait_bias(
                        draft_model,
                        target_lm_head=t_lm_head,
                        attr_name="_kaillm_mtp_draft_bias",
                    )
                # Always release any transient shortlist CPU copy stashed on target_lm_head.
                if t_lm_head is not None:
                    for attr in (
                        "_kaillm_shortlist_src_bf16",
                        "_kaillm_shortlist_src_gguf",
                        "_kaillm_shortlist_src_gguf_type",
                        "_kaillm_shortlist_src_ids",
                        "_kaillm_shortlist_src_vocab",
                    ):
                        if hasattr(t_lm_head, attr):
                            delattr(t_lm_head, attr)
                # Enable MTP QSA index-share + O(1) recency append on steps 1..K-1
                # (100% speculator-only: skips K-1 full-context indexer scans & prep).
                if (
                    hasattr(self, "share_mtp_topk_indices")
                    and os.environ.get("KAILLM_QWEN4_MTP_INDEX_SHARE", "1").strip().lower()
                    not in ("0", "off", "false", "no")
                    and int(getattr(getattr(self.vllm_config, "parallel_config", None), "prefill_context_parallel_size", 1) or 1) == 1
                    and hasattr(getattr(draft_model, "model", None), "set_skip_topk")
                    and hasattr(getattr(draft_model, "model", None), "_iter_qsa_attentions")
                ):
                    from .qsa_kv_quant import MTP_TOPK_EXTRA_SLOTS

                    self.share_mtp_topk_indices = True
                    n_alloc = 0
                    for attn in draft_model.model._iter_qsa_attentions():
                        dst_cols = int(attn.indexer.packed_output_width) + MTP_TOPK_EXTRA_SLOTS
                        buf = torch.full(
                            (int(self.max_num_reqs), dst_cols),
                            -1,
                            dtype=torch.int32,
                            device=self.device,
                        )
                        buf[:, -1] = 0
                        attn._kaillm_mtp_decode_topk_buf = buf
                        n_alloc += 1
                    if n_alloc > 0:
                        msg = (
                            f"kaiLLM qwen4 MTP index-share enabled on {n_alloc} QSA layer(s) "
                            f"(+{MTP_TOPK_EXTRA_SLOTS} recency slots; skips indexer on draft steps 1+)."
                        )
                        print(msg, flush=True)
                        logger.info("%s", msg)

        cls.load_model = load_model_with_shortlist

        orig_gen_fused = getattr(cls, "_generate_fused_drafts", None)
        if callable(orig_gen_fused):
            @wraps(orig_gen_fused)
            def _generate_fused_drafts_turbo(
                self,
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                num_speculative_steps,
            ):
                draft_model = getattr(self, "model", None)
                use_turbo = (
                    draft_model is not None
                    and _is_qwen4_draft(draft_model)
                    and bool(getattr(self, "share_mtp_topk_indices", False))
                    and bool(getattr(self, "advance_draft_positions", True))
                    and attn_metadata is not None
                    and int(num_tokens_padded) == int(num_reqs)
                    and int(getattr(getattr(self, "block_tables", None), "cp_size", 1) or 1) == 1
                    and os.environ.get("KAILLM_QWEN4_MTP_FUSED_LOOP", "1").strip().lower()
                    not in ("0", "off", "false", "no")
                )
                qsa_attn = None
                main_meta = None
                raw_meta = None
                decode_topk_buf = None
                main_block_size = 0
                if use_turbo:
                    attns = list(draft_model.model._iter_qsa_attentions())
                    if len(attns) == 1:
                        qsa_attn = attns[0]
                        decode_topk_buf = getattr(qsa_attn, "_kaillm_mtp_decode_topk_buf", None)
                        main_meta = attn_metadata.get(getattr(qsa_attn, "layer_name", ""))
                        raw_prefix = getattr(getattr(getattr(qsa_attn, "indexer", None), "raw_key_cache", None), "prefix", "")
                        raw_meta = attn_metadata.get(raw_prefix)
                        kv_c = getattr(qsa_attn, "kv_cache", None)
                        if torch.is_tensor(kv_c) and kv_c.ndim == 4 and kv_c.shape[2] > 0:
                            main_block_size = int(kv_c.shape[2])
                        else:
                            cc = getattr(getattr(self, "vllm_config", None), "cache_config", None)
                            main_block_size = int(getattr(cc, "block_size", 0) or 0)
                if not (
                    use_turbo
                    and qsa_attn is not None
                    and decode_topk_buf is not None
                    and main_meta is not None
                    and raw_meta is not None
                    and main_block_size > 0
                    and getattr(main_meta, "block_table", None) is not None
                    and getattr(main_meta, "slot_mapping", None) is not None
                    and getattr(raw_meta, "token_to_req", None) is not None
                    and getattr(raw_meta, "logical_positions", None) is not None
                ):
                    return orig_gen_fused(
                        self,
                        num_reqs,
                        num_tokens_padded,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                        cudagraph_runtime_mode,
                        num_speculative_steps,
                    )

                from vllm.v1.attention.backends.utils import PAD_SLOT_ID
                from .qsa_kv_quant import fused_mtp_step_advance, fused_mtp_step_init_meta

                pad_id = int(PAD_SLOT_ID)
                fused_mtp_step_init_meta(
                    self.input_buffers.positions,
                    self.input_buffers.seq_lens,
                    self.input_buffers.query_start_loc,
                    self.idx_mapping,
                    main_meta.block_table,
                    main_meta.slot_mapping,
                    raw_meta.token_to_req,
                    raw_meta.logical_positions,
                    num_reqs=num_reqs,
                    main_block_size=main_block_size,
                    max_model_len=self.max_model_len,
                    decode_topk=decode_topk_buf,
                    current_draft_step=self.current_draft_step,
                    cur_step_val=1,
                    pad_slot_id=pad_id,
                )
                idx_mapping = self.idx_mapping[:num_reqs]
                sample_src_positions = self.sample_src_positions[:num_reqs]
                for step in range(1, num_speculative_steps):
                    self._prepare_eplb_forward(num_reqs)
                    last_hidden_states, hidden_states = self._run_model(
                        num_tokens_padded,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                        cudagraph_runtime_mode,
                    )
                    draft_tokens = self.sample_draft(
                        last_hidden_states[:num_reqs],
                        sample_src_positions,
                        idx_mapping,
                        self.temperature,
                        self.seeds,
                        self.current_draft_step,
                        self.draft_logits,
                    )
                    fused_mtp_step_advance(
                        draft_tokens,
                        self.draft_tokens,
                        hidden_states,
                        self.hidden_states,
                        self.input_buffers.input_ids,
                        self.input_buffers.positions,
                        self.sample_src_positions,
                        self.input_buffers.seq_lens,
                        self.input_buffers.query_start_loc,
                        self.idx_mapping,
                        main_meta.block_table,
                        main_meta.slot_mapping,
                        raw_meta.token_to_req,
                        raw_meta.logical_positions,
                        num_reqs=num_reqs,
                        cur_step_val=step,
                        do_advance=(step < num_speculative_steps - 1),
                        main_block_size=main_block_size,
                        max_model_len=self.max_model_len,
                        decode_topk=decode_topk_buf,
                        current_draft_step=self.current_draft_step,
                        pad_slot_id=pad_id,
                    )

            cls._generate_fused_drafts = _generate_fused_drafts_turbo

        cls._kaillm_qwen4_draft_graphs = True

    try:
        from vllm.v1.worker.gpu.spec_decode.mtp import speculator as mtp_spec_mod

        mtp_spec_cls = getattr(mtp_spec_mod, "MTPSpeculator", None)
        if mtp_spec_cls is not None and not getattr(mtp_spec_cls, "_kaillm_mtp_index_share_patched", False):
            orig_on_prefill_end = mtp_spec_cls.on_prefill_end

            @wraps(orig_on_prefill_end)
            def _on_prefill_end_decode_buf(self, num_reqs: int) -> None:
                draft_model = getattr(self, "model", None)
                if (
                    getattr(self, "share_mtp_topk_indices", False)
                    and int(getattr(self, "num_speculative_steps", 0) or 0) > 1
                    and draft_model is not None
                    and _is_qwen4_draft(draft_model)
                ):
                    from .qsa_kv_quant import compact_mtp_decode_topk

                    compacted_any = False
                    for attn in draft_model.model._iter_qsa_attentions():
                        dst_buf = getattr(attn, "_kaillm_mtp_decode_topk_buf", None)
                        if dst_buf is not None:
                            compact_mtp_decode_topk(
                                attn.topk_indices_buffer,
                                self.last_token_indices,
                                dst_buf,
                                num_reqs,
                            )
                            compacted_any = True
                    if compacted_any:
                        return
                return orig_on_prefill_end(self, num_reqs)

            mtp_spec_cls.on_prefill_end = _on_prefill_end_decode_buf
            mtp_spec_cls._kaillm_mtp_index_share_patched = True
    except Exception:
        pass

    base_cls = base_spec_mod.DraftModelSpeculator
    if not getattr(base_cls, "_kaillm_shortlist_sample_patched", False):
        orig_sample_draft = base_cls.sample_draft

        def _get_draft_recent_buf(spec_self, device: torch.device) -> torch.Tensor:
            from .qsa_kv_quant import _normalize_draft_repeat_window

            raw_w = os.environ.get("KAILLM_QWEN4_MTP_REPEAT_WINDOW", "8").strip()
            win = _normalize_draft_repeat_window(int(raw_w) if raw_w else 8)
            max_reqs = int(getattr(spec_self, "max_num_reqs", 128) or 128)
            buf = getattr(spec_self, "_kaillm_draft_recent_buf", None)
            if (
                buf is None
                or buf.device != device
                or buf.shape[0] < max_reqs
                or buf.shape[1] != win
            ):
                buf = torch.full((max_reqs, win), -1, dtype=torch.int64, device=device)
                spec_self._kaillm_draft_recent_buf = buf
            return buf

        @wraps(orig_sample_draft)
        def sample_draft_with_shortlist(
            self,
            hidden_states,
            sample_src_positions,
            idx_mapping,
            temperature,
            seeds,
            draft_step,
            draft_logits,
            spec_step_idx=0,
            num_steps=1,
        ):
            from .qsa_kv_quant import apply_draft_repeat_penalty, record_draft_recent_token

            draft_model = getattr(self, "model", None)
            shortlist_ids = getattr(draft_model, "_kaillm_mtp_shortlist_ids", None)
            trust_draft_all = os.environ.get("KAILLM_T2_LOSSY_ACCEPT_ALL", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            conf_gate = os.environ.get("KAILLM_T2_SPEC_CONF_GATE", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            ds_raw = os.environ.get("KAILLM_T2_SPEC_DIRECT_SHORTLIST", "").strip().lower()
            direct_shortlist = (
                trust_draft_all
                or ds_raw in ("1", "true", "yes", "on")
                or (conf_gate and ds_raw not in ("0", "false", "no", "off"))
            )
            raw_rpen = os.environ.get("KAILLM_QWEN4_MTP_REPEAT_PENALTY", "0").strip()
            repeat_pen = float(raw_rpen) if raw_rpen else 0.0
            raw_tgreedy = os.environ.get("KAILLM_QWEN4_MTP_TRUST_GREEDY", "1").strip().lower()
            trust_greedy = raw_tgreedy not in ("0", "false", "no", "off")
            raw_ttopk = os.environ.get("KAILLM_QWEN4_MTP_TRUST_TOPK", "0").strip()
            trust_topk = int(raw_ttopk) if raw_ttopk else 0
            raw_ttemp = os.environ.get("KAILLM_QWEN4_MTP_TRUST_TEMP", "0.4").strip()
            trust_temp = max(0.0, float(raw_ttemp)) if raw_ttemp else 0.4
            raw_cg_topk = os.environ.get("KAILLM_QWEN4_MTP_CONFGATE_TOPK", "0").strip()
            confgate_topk = int(raw_cg_topk) if raw_cg_topk else 0
            raw_cg_temp = os.environ.get("KAILLM_QWEN4_MTP_CONFGATE_TEMP", "0.5").strip()
            confgate_temp = max(0.0, float(raw_cg_temp)) if raw_cg_temp else 0.5

            def _sample_topk_clamped(
                cur_logits: torch.Tensor, top_k: int, temp_cap: float
            ) -> torch.Tensor:
                topk_vals, topk_ids = torch.topk(cur_logits, top_k, dim=-1)
                if temp_cap <= 0.0:
                    return topk_ids[:, 0]
                eff_temp = torch.clamp(temperature, max=temp_cap)
                pick = base_spec_mod.gumbel_sample(
                    topk_vals,
                    idx_mapping,
                    eff_temp,
                    seeds,
                    sample_src_positions,
                    apply_temperature=True,
                    is_drafting=True,
                    logits_cache=None,
                    logits_cache_col=None,
                    use_fp64=self.use_fp64_gumbel,
                )
                return topk_ids.gather(-1, pick.unsqueeze(-1)).squeeze(-1)

            def _sample_trust_draft(cur_logits: torch.Tensor) -> torch.Tensor:
                # Under TRUST_DRAFT_ALL, target verification (top_k/top_p) is bypassed on draft
                # tokens; NEVER sample unfiltered T=1.0 across 16k-248k 1-layer MTP logits.
                if (
                    trust_topk > 0
                    and trust_topk < cur_logits.shape[-1]
                    and draft_logits is not None
                    and trust_temp > 0.0
                ):
                    return _sample_topk_clamped(cur_logits, trust_topk, trust_temp)
                if trust_greedy or draft_logits is None:
                    return cur_logits.argmax(dim=-1)
                return base_spec_mod.gumbel_sample(
                    cur_logits,
                    idx_mapping,
                    temperature,
                    seeds,
                    sample_src_positions,
                    apply_temperature=True,
                    is_drafting=True,
                    logits_cache=None,
                    logits_cache_col=None,
                    use_fp64=self.use_fp64_gumbel,
                )

            use_confgate_topk = (
                conf_gate
                and direct_shortlist
                and not trust_draft_all
                and self.draft_watermarker is None
                and draft_logits is not None
                and confgate_topk > 0
            )

            if shortlist_ids is None:
                if repeat_pen <= 0.0 and not (direct_shortlist and self.draft_watermarker is None):
                    return orig_sample_draft(
                        self,
                        hidden_states,
                        sample_src_positions,
                        idx_mapping,
                        temperature,
                        seeds,
                        draft_step,
                        draft_logits,
                        spec_step_idx=spec_step_idx,
                        num_steps=num_steps,
                    )
                logits = self.compute_draft_logits(hidden_states, spec_step_idx)
                use_rpen = repeat_pen > 0.0
                recent_buf = _get_draft_recent_buf(self, logits.device) if use_rpen else None
                if use_rpen and recent_buf is not None:
                    apply_draft_repeat_penalty(logits, idx_mapping, draft_step, recent_buf, repeat_pen)
                if trust_draft_all and self.draft_watermarker is None:
                    sampled = _sample_trust_draft(logits)
                elif use_confgate_topk and confgate_topk < logits.shape[-1]:
                    sampled = _sample_topk_clamped(logits, confgate_topk, confgate_temp)
                elif draft_logits is not None:
                    use_fast_td = direct_shortlist and self.draft_watermarker is None
                    sampler = (
                        base_spec_mod.gumbel_sample
                        if self.draft_watermarker is None
                        else partial(self.draft_watermarker.sample, num_steps=num_steps)
                    )
                    sampled = sampler(
                        logits,
                        idx_mapping,
                        temperature,
                        seeds,
                        sample_src_positions,
                        apply_temperature=True,
                        is_drafting=True,
                        logits_cache=None if use_fast_td else draft_logits,
                        logits_cache_col=None if use_fast_td else draft_step,
                        use_fp64=self.use_fp64_gumbel,
                    )
                else:
                    sampled = logits.argmax(dim=-1)
                if use_rpen and recent_buf is not None:
                    record_draft_recent_token(sampled, idx_mapping, draft_step, recent_buf)
                self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
                return sampled

            # Fast 1-kernel fused shortlist sampling (bias + greedy/Murmur3-Gumbel + shortlist_ids gather):
            # collapses 5 launches + [B, S] bias HBM round-trip into 1 kernel on CUDA!
            can_fused_shortlist = (
                hidden_states.is_cuda
                and (draft_logits is None or (direct_shortlist and self.draft_watermarker is None))
                and not getattr(self, "use_fp64_gumbel", False)
                and repeat_pen <= 0.0
                and not use_confgate_topk
                and not (trust_draft_all and trust_topk > 0)
                and getattr(self, "acceptance_estimator", None) is None
                and os.environ.get("KAILLM_QWEN4_MTP_FUSED_SAMPLE", "1").strip().lower()
                not in ("0", "off", "false", "no")
            )
            if can_fused_shortlist:
                from .qsa_kv_quant import fused_shortlist_sample

                lp = getattr(draft_model, "logits_processor", None)
                has_lp_transform = lp is not None and (
                    getattr(lp, "soft_cap", None) is not None
                    or getattr(lp, "scale", 1.0) != 1.0
                )
                lm_h = getattr(draft_model, "lm_head", None)
                sbias = getattr(lm_h, "_kaillm_shortlist_bias", None) if (lm_h is not None and not has_lp_transform) else None
                if sbias is not None:
                    draft_model._kaillm_skip_shortlist_bias = True
                    try:
                        logits_short = self.compute_draft_logits(hidden_states, spec_step_idx)
                    finally:
                        draft_model._kaillm_skip_shortlist_bias = False
                else:
                    logits_short = self.compute_draft_logits(hidden_states, spec_step_idx)
                if shortlist_ids.device != logits_short.device:
                    shortlist_ids = shortlist_ids.to(logits_short.device)
                    draft_model._kaillm_mtp_shortlist_ids = shortlist_ids
                greedy_env = os.environ.get("KAILLM_QWEN4_MTP_GREEDY_DRAFT", "0").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                force_greedy = (
                    (draft_logits is None)
                    or (trust_draft_all and self.draft_watermarker is None and trust_greedy)
                    or greedy_env
                )
                return fused_shortlist_sample(
                    logits_short,
                    shortlist_ids,
                    idx_mapping,
                    temperature,
                    seeds,
                    sample_src_positions,
                    bias=sbias,
                    force_greedy=force_greedy,
                )

            logits_short = self.compute_draft_logits(hidden_states, spec_step_idx)
            if shortlist_ids.device != logits_short.device:
                shortlist_ids = shortlist_ids.to(logits_short.device)
                draft_model._kaillm_mtp_shortlist_ids = shortlist_ids
            # Fast direct-shortlist sampling (15x smaller than full 248k vocab):
            # skips allocating/scattering full_logits and writing draft_logits under
            # TRUST_DRAFT_ALL, CONF_GATE, or explicit KAILLM_T2_SPEC_DIRECT_SHORTLIST=1!
            if draft_logits is None or (direct_shortlist and self.draft_watermarker is None):
                recent_buf = (
                    _get_draft_recent_buf(self, logits_short.device) if repeat_pen > 0.0 else None
                )
                if recent_buf is not None:
                    apply_draft_repeat_penalty(
                        logits_short, idx_mapping, draft_step, recent_buf, repeat_pen
                    )
                if trust_draft_all and self.draft_watermarker is None:
                    local_idx = _sample_trust_draft(logits_short)
                elif use_confgate_topk and confgate_topk < logits_short.shape[-1]:
                    local_idx = _sample_topk_clamped(logits_short, confgate_topk, confgate_temp)
                elif draft_logits is not None:
                    local_idx = base_spec_mod.gumbel_sample(
                        logits_short,
                        idx_mapping,
                        temperature,
                        seeds,
                        sample_src_positions,
                        apply_temperature=True,
                        is_drafting=True,
                        logits_cache=None,
                        logits_cache_col=None,
                        use_fp64=self.use_fp64_gumbel,
                    )
                else:
                    local_idx = logits_short.argmax(dim=-1)
                if recent_buf is not None:
                    record_draft_recent_token(local_idx, idx_mapping, draft_step, recent_buf)
                sampled = shortlist_ids.index_select(0, local_idx)
                self._maybe_predict_acceptance(logits_short, idx_mapping, draft_step)
                return sampled

            vocab_size = int(getattr(draft_model, "_kaillm_mtp_shortlist_vocab", self.vocab_size))
            full_logits = torch.full(
                (logits_short.shape[0], vocab_size),
                float("-inf"),
                dtype=logits_short.dtype,
                device=logits_short.device,
            )
            full_logits.index_copy_(1, shortlist_ids, logits_short)
            recent_buf = (
                _get_draft_recent_buf(self, full_logits.device) if repeat_pen > 0.0 else None
            )
            if recent_buf is not None:
                apply_draft_repeat_penalty(
                    full_logits, idx_mapping, draft_step, recent_buf, repeat_pen
                )
            sampler = (
                base_spec_mod.gumbel_sample
                if self.draft_watermarker is None
                else partial(self.draft_watermarker.sample, num_steps=num_steps)
            )
            sampled = sampler(
                full_logits,
                idx_mapping,
                temperature,
                seeds,
                sample_src_positions,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=draft_logits,
                logits_cache_col=draft_step,
                use_fp64=self.use_fp64_gumbel,
            )
            if recent_buf is not None:
                record_draft_recent_token(sampled, idx_mapping, draft_step, recent_buf)
            self._maybe_predict_acceptance(full_logits, idx_mapping, draft_step)
            return sampled

        base_cls.sample_draft = sample_draft_with_shortlist
        base_cls._kaillm_shortlist_sample_patched = True


def _patch_trust_draft_fast_verify() -> None:
    """Bypass `(K+1)`-row target `lm_head` & `apply_sampling_params` under `TRUST_DRAFT_ALL`.

    When `KAILLM_T2_LOSSY_ACCEPT_ALL=1` and `KAILLM_T2_SPEC_EXACT_PERIOD=0` (with no logprobs,
    grammar, watermarking, or block verification), draft acceptance depends exclusively on the
    rolling anti-loop history, so only 1 target logit row per request (bonus or loop-broken
    fallback) is ever needed — cutting target `lm_head` & top-p/top-k work by `(K+1)x`!
    """
    from vllm.v1.worker.gpu import model_runner as mr_mod
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu_mod

    if not hasattr(rsu_mod, "trust_draft_fast_verify_plan"):
        return
    runner_cls = mr_mod.GPUModelRunner
    if getattr(runner_cls, "_kaillm_trust_fast_verify_patched", False):
        return
    orig_sample = runner_cls.sample

    @wraps(orig_sample)
    def sample_with_trust_fast_verify(
        self, hidden_states, input_batch, grammar_output, *args, **kwargs
    ):
        trust_all = os.environ.get("KAILLM_T2_LOSSY_ACCEPT_ALL", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        fast_raw = os.environ.get("KAILLM_T2_TRUST_FAST_VERIFY", "").strip().lower()
        protect_stop_explicit = os.environ.get("KAILLM_T2_SPEC_PROTECT_STOP", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if fast_raw:
            fast_en = fast_raw not in ("0", "off", "false", "no")
        else:
            # Respect explicit `KAILLM_T2_SPEC_PROTECT_STOP=1` unless fast-verify is explicitly opted in.
            fast_en = not protect_stop_explicit
        exact_per = int(os.environ.get("KAILLM_T2_SPEC_EXACT_PERIOD", "0") or "0")
        protect_crit = os.environ.get("KAILLM_T2_SPEC_PROTECT_CRITICAL", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        accept_noncrit = os.environ.get("KAILLM_T2_SPEC_ACCEPT_NONCRIT", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        rej = getattr(self, "rejection_sampler", None)
        samp = getattr(self, "sampler", None)
        if (
            trust_all
            and fast_en
            and exact_per <= 0
            and not protect_crit
            and not accept_noncrit
            and getattr(self, "batch_sharder", None) is None
            and getattr(self, "benchmark_graphs", None) is None
            and not getattr(self, "ngram_gpu_match_only", False)
            and not (
                getattr(self, "ngram_gpu_single_active", False)
                and getattr(input_batch, "ngram_single_active", False)
            )
            and grammar_output is None
            and input_batch.num_reqs > 0
            and input_batch.num_draft_tokens > 0
            and rej is not None
            and samp is not None
            and not rej.use_block_verification
            and rej.fly_window_size == 0
            and rej.synthetic_conditional_rates is None
            and rej.watermark_key is None
            and not rej.enable_adaptive_verification
            and not samp.return_sampling_mask
            and not samp.compute_nans
            and samp.sampling_states.max_num_logprobs(input_batch.idx_mapping_np) == NO_LOGPROBS
        ):
            draft_sampled, pos = gather_draft_sampled(
                input_batch.input_ids,
                input_batch.positions,
                input_batch.logits_indices,
                input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos,
                samp.req_states.prefill_len.gpu,
            )
            max_num_reqs = int(samp.sampling_states.temperature.gpu.shape[0])
            (
                sampled,
                accepted_len,
                ban_tok,
                resample_hidden_idx,
                resample_pos,
                resample_tok,
            ) = rsu_mod.trust_draft_fast_verify_plan(
                draft_sampled,
                input_batch.cu_num_logits,
                pos,
                input_batch.idx_mapping,
                input_batch.logits_indices,
                rej.num_speculative_steps,
                max_num_reqs,
            )
            # Compute target lm_head ONLY on the 1 needed row per request ([B, H] vs [B*(K+1), H]).
            sample_hidden_1 = hidden_states.index_select(0, resample_hidden_idx)
            logits_1 = self.model.compute_logits(sample_hidden_1)
            graph_phases = args[0] if args else kwargs.get("graph_phases")
            default_dispatch = getattr(self, "default_dispatch", None)
            if default_dispatch is not None and graph_phases is not None and sample_hidden_1.shape[0] > 0:
                default_dispatch.add(graph_phases, 3)
            # Mask banned loop tokens BEFORE apply_sampling_params so min_p / top_k / top_p exclude them cleanly.
            rsu_mod.mask_banned_logits_(logits_1, ban_tok)
            zero_local_pos = torch.zeros(
                input_batch.num_reqs,
                dtype=input_batch.expanded_local_pos.dtype,
                device=logits_1.device,
            )
            processed_logits = samp.apply_sampling_params(
                logits_1,
                input_batch.idx_mapping,
                input_batch.idx_mapping,
                input_batch.idx_mapping_np,
                resample_pos,
                resample_tok,
                zero_local_pos,
                input_batch.seq_lens_cpu_upper_bound.numpy()[: input_batch.num_reqs],
                skip_top_k_top_p=False,
            )
            resampled_tok = gumbel_sample(
                processed_logits,
                input_batch.idx_mapping,
                samp.sampling_states.temperature.gpu,
                samp.sampling_states.seeds.gpu,
                resample_pos,
                apply_temperature=False,
                is_drafting=False,
                use_fp64=samp.use_fp64_gumbel,
            )
            sampled, num_sampled = rsu_mod.trust_draft_fast_finalize(
                sampled,
                accepted_len,
                resampled_tok,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                draft_sampled,
                pos,
                max_num_reqs,
            )
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                num_sampled,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                samp.req_states.prefill_len.gpu,
            )
            sampler_output = SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                sampling_mask_tensors=None,
            )
            return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

        return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)

    runner_cls.sample = sample_with_trust_fast_verify
    runner_cls._kaillm_trust_fast_verify_patched = True


def _patch_conf_gate_deferred_topp() -> None:
    """Defer `apply_top_k_top_p` from `[B*(K+1), V]` to `[B, V]` under `CONF_GATE=1` + Direct-Shortlist.

    Eliminates the 64-row `_apply_topp_split` cliff on `B=4` (`4*(15+1)=64`) and cuts
    `top_k/top_p` traffic by `(K+1)x` on `B=1/2/4/8` while preserving exact `top_k/top_p`
    on every bonus & resampled token. Opt out with `KAILLM_T2_SPEC_DEFER_TOPP=0`.
    """
    import inspect

    from vllm.config.model import PROCESSED_LOGPROBS_MODES
    from vllm.v1.sample.ops import topk_topp_sampler as _topk_topp_mod
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs_mod

    rs_cls = getattr(rs_mod, "RejectionSampler", None)
    if rs_cls is None or getattr(rs_cls, "_kaillm_defer_topp_patched", False):
        return
    if "deferred_top_k_top_p_fn" not in inspect.signature(rs_mod.rejection_sample).parameters:
        return
    orig_verify = rs_cls._verify

    @wraps(orig_verify)
    def verify_with_deferred_topp(
        self,
        logits,
        draft_logits,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        idx_mapping_np,
        expanded_idx_mapping,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        verify_draft_sampled,
    ):
        conf_gate = (
            os.environ.get("KAILLM_T2_SPEC_CONF_GATE", "0").strip().lower()
            in ("1", "true", "yes", "on")
            or os.environ.get("KAILLM_T2_SPEC_ACCEPT_NONCRIT", "0").strip().lower()
            in ("1", "true", "yes", "on")
        )
        trust_all = os.environ.get("KAILLM_T2_LOSSY_ACCEPT_ALL", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        ds_raw = os.environ.get("KAILLM_T2_SPEC_DIRECT_SHORTLIST", "").strip().lower()
        direct_shortlist = ds_raw not in ("0", "false", "no", "off")
        defer_raw = os.environ.get("KAILLM_T2_SPEC_DEFER_TOPP", "").strip().lower()
        defer_topp = (
            conf_gate
            and not trust_all
            and not _DFLASH2_ACTIVE[0]
            and direct_shortlist
            and defer_raw not in ("0", "false", "no", "off")
            and not self.use_block_verification
            and self.fly_window_size == 0
            and self.synthetic_conditional_rates is None
            and self.watermark_key is None
            and not self.sampler.return_sampling_mask
            and self.sampler.logprobs_mode not in PROCESSED_LOGPROBS_MODES
        )
        if not defer_topp:
            return orig_verify(
                self,
                logits,
                draft_logits,
                draft_sampled,
                pos,
                cu_num_logits,
                idx_mapping,
                idx_mapping_np,
                expanded_idx_mapping,
                expanded_local_pos,
                seq_lens_upper_bound_np,
                verify_draft_sampled,
            )
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            draft_sampled,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            skip_top_k_top_p=True,
        )
        top_k, top_p, has_topp_only_rows = self.sampler.sampling_states.get_top_k_top_p(
            idx_mapping, idx_mapping_np, processed_logits.shape[-1]
        )
        deferred_fn = (
            (
                lambda r_logits: _topk_topp_mod.apply_top_k_top_p(
                    r_logits, top_k, top_p, has_topp_only_rows=has_topp_only_rows
                )
            )
            if (top_k is not None or top_p is not None)
            else None
        )
        sampled, num_sampled = rs_mod.rejection_sample(
            processed_logits,
            None,
            verify_draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            self.sampler.sampling_states.temperature.gpu,
            self.sampler.sampling_states.seeds.gpu,
            self.num_speculative_steps,
            self.synthetic_conditional_rates,
            use_fp64=self.sampler.use_fp64_gumbel,
            use_block_verification=self.use_block_verification,
            fly_window_size=self.fly_window_size,
            fly_entropy_threshold=self.fly_entropy_threshold,
            fly_entropy_top_k=self.fly_entropy_top_k,
            deferred_top_k_top_p_fn=deferred_fn,
        )
        return processed_logits, sampled, num_sampled

    rs_cls._verify = verify_with_deferred_topp
    rs_cls._kaillm_defer_topp_patched = True


def _resolve_qsa_budget_override(config, prefix: str = "") -> int | None:
    """Resolve optional `KAILLM_QWEN4_QSA_BUDGET` / `KAILLM_QWEN4_MTP_QSA_BUDGET` override."""
    if _is_mtp_prefix(prefix):
        raw_mtp = os.environ.get("KAILLM_QWEN4_MTP_QSA_BUDGET", "").strip()
        raw = raw_mtp if raw_mtp else os.environ.get("KAILLM_QWEN4_QSA_BUDGET", "").strip()
        env_name = "KAILLM_QWEN4_MTP_QSA_BUDGET" if raw_mtp else "KAILLM_QWEN4_QSA_BUDGET"
    else:
        raw = os.environ.get("KAILLM_QWEN4_QSA_BUDGET", "").strip()
        env_name = "KAILLM_QWEN4_QSA_BUDGET"
    if not raw:
        return None
    req = int(raw)
    if req <= 0:
        raise ValueError(f"{env_name} must be positive, got {req}")
    default_budget = int(getattr(config, "indexer_budget", 2048))
    compress_ratio = max(1, int(getattr(config, "indexer_compress_ratio", 4)))
    clamped = min(req, default_budget)
    aligned = max(compress_ratio, (clamped // compress_ratio) * compress_ratio)
    return aligned


_ACTIVE_QSA_KV_STATES: dict[tuple[str, int], list[object]] = {}
_ACTIVE_STOCK_QSA_ATTNS: dict[str, list[object]] = {}
_QSA_PREPARE_CTX = threading.local()
_QSA_PREFILL_WINDOW_CTX = threading.local()
_QSA_FRESH_PREFILL_CTX = threading.local()
_QSA_GROUPED_SINGLE_PLAN_CACHE: dict[tuple, tuple] = {}
_QSA_TOPK_WS_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_qsa_topk_workspace(device: torch.device) -> torch.Tensor:
    ws = _QSA_TOPK_WS_CACHE.get(device)
    if ws is None:
        ws = torch.empty((1024 * 1024,), dtype=torch.uint8, device=device)
        _QSA_TOPK_WS_CACHE[device] = ws
    return ws


def _qsa_select_prefill_tight(
    idx_ops,
    orig_select,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
) -> None:
    """Exact-sized prefill indexer scoring + top-k (allocates ~4 MB instead of vLLM's 512 MB!).

    Upstream `qsa_select_paged_prefill` allocates `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (512 MB!)
    on EVERY call even for 64..512 grouped rows, causing severe CUDA allocator churn & sync
    stalls at B=4/8 under `gpu_memory_utilization=0.90`. Calling `_prefill_logits` + `_topk`
    with an exact-sized `logits_workspace` (capped at 64 MB) cuts allocation by 128x-1000x.
    """
    prefill_logits_fn = getattr(idx_ops, "_prefill_logits", None)
    topk_fn = getattr(idx_ops, "_topk", None)
    if not (callable(prefill_logits_fn) and callable(topk_fn)):
        orig_select(
            q, k_cache, page_table, query_start_loc, visible_blocks,
            token_topk, compress_ratio, max_query_len, block_indices, max_seq_len,
        )
        return
    rows = int(q.shape[0])
    if rows == 0:
        return
    cr = max(1, int(compress_ratio))
    raw_cols = (int(max_seq_len) + cr - 1) // cr
    logits_width = ((raw_cols + 63) // 64) * 64
    max_cols = int(page_table.shape[1]) * int(k_cache.shape[1])
    logits_width = min(max(64, logits_width), max_cols)
    max_chunk_bytes = 64 * 1024 * 1024
    rows_per_chunk = max(1, min(rows, max_chunk_bytes // max(1, logits_width * 4)))
    logits_workspace = q.new_empty(rows_per_chunk * logits_width, dtype=torch.float32)
    topk_ws = _get_qsa_topk_workspace(q.device)
    for qs in range(0, rows, rows_per_chunk):
        qe = min(qs + rows_per_chunk, rows)
        sl = slice(qs, qe)
        logits = prefill_logits_fn(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            logits_workspace,
            max_query_len,
            logits_width,
            query_offset=qs,
            num_queries=qe - qs,
        )
        topk_fn(
            logits,
            visible_blocks[sl],
            token_topk,
            cr,
            block_indices[sl],
            topk_ws,
        )


def _build_grouped_prefill_plan(
    query_start_loc: torch.Tensor,
    num_rows: int,
    grp_size: int,
    exact_tail: int,
    cr: int,
) -> tuple | None:
    """Build (or fetch cached) GPU-vectorized grouped_topk prefill schedule.

    - Single-request prefill (`query_start_loc.shape[0] == 2`, 99% of chunks): ZERO `.cpu()`
      syncs, ZERO Python loops, ZERO H2D transfers — cached globally by `(num_rows, ...)`.
    - Multi-request prefill (`shape[0] > 2`): vectorized per-request `torch.arange` (no
      8,192-iter token loop!) and cached once per forward pass across all 10 QSA layers.
    """
    dev = query_start_loc.device
    qsl_dtype = query_start_loc.dtype
    n_reqs = int(query_start_loc.shape[0]) - 1
    if n_reqs <= 0 or num_rows <= 0:
        return None

    if n_reqs == 1:
        ckey = (num_rows, grp_size, exact_tail, cr, dev, qsl_dtype)
        cached = _QSA_GROUPED_SINGLE_PLAN_CACHE.get(ckey)
        if cached is not None:
            return cached
        t_len = min(num_rows, exact_tail)
        p_len = num_rows - t_len
        if p_len <= 0:
            return None
        g_lo = torch.arange(0, p_len, grp_size, dtype=torch.int32, device=dev)
        g_hi = (g_lo + grp_size).clamp_max(p_len)
        n_grp = int(g_lo.shape[0])
        grp_rep_t = ((g_lo + g_hi - 1) // 2).to(torch.long)
        grp_probe_t = torch.where((g_hi - g_lo) >= cr, g_lo + cr - 1, g_lo).to(torch.long)
        grp_qsl_t = torch.tensor([0, n_grp], dtype=qsl_dtype, device=dev)
        max_grp_qlen = n_grp

        if grp_size <= 16:
            sub_lo_t = g_lo
            sub_hi_t = g_hi
            sub_parent_t = torch.arange(n_grp, dtype=torch.int32, device=dev)
        else:
            sub_lo_t = torch.arange(0, p_len, 16, dtype=torch.int32, device=dev)
            sub_hi_t = (sub_lo_t + 16).clamp_max(p_len)
            sub_parent_t = (sub_lo_t // grp_size).to(torch.int32)
        sub_rb_t = torch.zeros_like(sub_lo_t)

        n_tail = t_len
        if n_tail > 0:
            tail_rows_t = torch.arange(p_len, num_rows, dtype=torch.long, device=dev)
            tail_qsl_t = torch.tensor([0, n_tail], dtype=qsl_dtype, device=dev)
            max_tail_qlen = n_tail
        else:
            tail_rows_t = torch.empty((0,), dtype=torch.long, device=dev)
            tail_qsl_t = torch.tensor([0, 0], dtype=qsl_dtype, device=dev)
            max_tail_qlen = 0

        row_idx = torch.arange(num_rows, dtype=torch.int32, device=dev)
        row_is_tail_t = (row_idx >= p_len).to(torch.int32)
        grp_id_per_row = (row_idx // grp_size).clamp_max(n_grp - 1)
        row_src_idx_t = torch.where(row_idx < p_len, grp_id_per_row, row_idx - p_len)
        row_probe_t = torch.where(
            row_idx < p_len,
            grp_probe_t.index_select(0, grp_id_per_row.long()),
            row_idx.to(torch.long),
        )
        plan = (
            n_grp,
            n_tail,
            max_grp_qlen,
            max_tail_qlen,
            grp_rep_t,
            grp_probe_t,
            grp_qsl_t,
            tail_rows_t,
            tail_qsl_t,
            row_is_tail_t,
            row_src_idx_t,
            row_probe_t,
            sub_lo_t,
            sub_hi_t,
            sub_rb_t,
            sub_parent_t,
        )
        if len(_QSA_GROUPED_SINGLE_PLAN_CACHE) >= 32:
            _QSA_GROUPED_SINGLE_PLAN_CACHE.clear()
        _QSA_GROUPED_SINGLE_PLAN_CACHE[ckey] = plan
        return plan

    # Multi-request prefill chunk: cache once per ForwardContext step across all 10 QSA layers
    # (never keyed by raw tensor data_ptr, which vLLM InputBuffers reuses across steps!).
    fc_obj = None
    mkey = (n_reqs, num_rows, grp_size, exact_tail, cr, dev)
    try:
        from vllm.forward_context import get_forward_context as _get_fc

        fc_obj = _get_fc()
        fc_cache = getattr(fc_obj, "_kaillm_qsa_grp_plan", None)
        if fc_cache is not None and fc_cache[0] == mkey:
            return fc_cache[1]
    except Exception:
        fc_obj = None

    qsl_cpu = query_start_loc.detach().cpu().tolist()
    q_base = int(qsl_cpu[0])
    grp_rep_parts: list[torch.Tensor] = []
    grp_probe_parts: list[torch.Tensor] = []
    grp_qsl = [0]
    max_grp_qlen = 0
    sub_lo_parts: list[torch.Tensor] = []
    sub_hi_parts: list[torch.Tensor] = []
    sub_rb_parts: list[torch.Tensor] = []
    sub_parent_parts: list[torch.Tensor] = []
    tail_parts: list[torch.Tensor] = []
    tail_qsl = [0]
    max_tail_qlen = 0

    row_is_tail_t = torch.zeros((num_rows,), dtype=torch.int32, device=dev)
    row_src_idx_t = torch.zeros((num_rows,), dtype=torch.int32, device=dev)
    row_probe_t = torch.arange(num_rows, dtype=torch.long, device=dev)
    g_base = 0
    t_base = 0
    for r in range(n_reqs):
        r_start = int(qsl_cpu[r]) - q_base
        r_end = int(qsl_cpu[r + 1]) - q_base
        q_len = max(0, r_end - r_start)
        t_len = min(q_len, exact_tail)
        p_len = q_len - t_len
        if p_len > 0:
            g_lo = torch.arange(r_start, r_start + p_len, grp_size, dtype=torch.int32, device=dev)
            g_hi = (g_lo + grp_size).clamp_max(r_start + p_len)
            g_cnt = int(g_lo.shape[0])
            g_rep = ((g_lo + g_hi - 1) // 2).to(torch.long)
            g_probe = torch.where((g_hi - g_lo) >= cr, g_lo + cr - 1, g_lo).to(torch.long)
            grp_rep_parts.append(g_rep)
            grp_probe_parts.append(g_probe)
            offs = torch.arange(p_len, dtype=torch.int32, device=dev)
            loc_g = offs // grp_size
            row_src_idx_t[r_start : r_start + p_len] = g_base + loc_g
            row_probe_t[r_start : r_start + p_len] = g_probe.index_select(0, loc_g.long())
            if grp_size <= 16:
                s_lo = g_lo
                s_hi = g_hi
                s_par = torch.arange(g_base, g_base + g_cnt, dtype=torch.int32, device=dev)
            else:
                s_lo = torch.arange(r_start, r_start + p_len, 16, dtype=torch.int32, device=dev)
                s_hi = (s_lo + 16).clamp_max(r_start + p_len)
                s_par = g_base + ((s_lo - r_start) // grp_size).to(torch.int32)
            sub_lo_parts.append(s_lo)
            sub_hi_parts.append(s_hi)
            sub_rb_parts.append(torch.full_like(s_lo, r_start))
            sub_parent_parts.append(s_par)
            g_base += g_cnt
            max_grp_qlen = max(max_grp_qlen, g_cnt)
        else:
            g_cnt = 0
        grp_qsl.append(g_base)

        if t_len > 0:
            t_rows = torch.arange(r_start + p_len, r_end, dtype=torch.long, device=dev)
            tail_parts.append(t_rows)
            row_is_tail_t[r_start + p_len : r_end] = 1
            row_src_idx_t[r_start + p_len : r_end] = torch.arange(
                t_base, t_base + t_len, dtype=torch.int32, device=dev
            )
            t_base += t_len
            max_tail_qlen = max(max_tail_qlen, t_len)
        tail_qsl.append(t_base)

    if g_base == 0:
        return None
    plan = (
        g_base,
        t_base,
        max_grp_qlen,
        max_tail_qlen,
        torch.cat(grp_rep_parts, dim=0),
        torch.cat(grp_probe_parts, dim=0),
        torch.tensor(grp_qsl, dtype=qsl_dtype, device=dev),
        torch.cat(tail_parts, dim=0) if tail_parts else torch.empty((0,), dtype=torch.long, device=dev),
        torch.tensor(tail_qsl, dtype=qsl_dtype, device=dev),
        row_is_tail_t,
        row_src_idx_t,
        row_probe_t,
        torch.cat(sub_lo_parts, dim=0),
        torch.cat(sub_hi_parts, dim=0),
        torch.cat(sub_rb_parts, dim=0),
        torch.cat(sub_parent_parts, dim=0),
    )
    if fc_obj is not None:
        try:
            fc_obj._kaillm_qsa_grp_plan = (mkey, plan)
        except Exception:
            pass
    return plan


def _parse_qsa_prefill_grouped_config(
    token_topk: int, compress_ratio: int
) -> tuple[bool, int, int, int]:
    """Return `(enabled, group_size, exact_tail, eff_block_topk)` for `KAILLM_QWEN4_QSA_PREFILL_MODE=grouped_topk`.

    Chunk-grouped Lightning-Indexer prefill (100% `#375`-clean, preserves LongCtx distant needles):
      - Pools prefix queries into groups of `group_size` (default `16`) using midpoint exact-RoPE
        representative queries (`16x` faster indexer scoring & top-k!) while keeping every
        intra-group causal local block AND keeping the trailing `exact_tail` (default `64`) tokens
        per request at `G=1` (100% token-exact indexing).
      - Pairs with Fresh-BF16 Block-Shared Tensor-Core QSA Prefill (`BLOCK_Q=16`) to eliminate
        quantized-KV dequant overhead on fresh prefill while still writing quantized KV for decode.
    """
    mode = os.environ.get("KAILLM_QWEN4_QSA_PREFILL_MODE", "").strip().lower()
    if mode not in ("grouped_topk", "strided_topk", "chunk_topk", "topk"):
        return False, 0, 0, 0
    cr = max(1, int(compress_ratio))
    block_topk = max(1, int(token_topk) // cr)
    raw_grp = os.environ.get("KAILLM_QWEN4_QSA_PREFILL_GROUP", "16").strip()
    req_grp = int(raw_grp) if raw_grp else 16
    group_size = max(cr, min(64, (req_grp // cr) * cr))
    if group_size <= 0:
        group_size = cr
    raw_tail = os.environ.get("KAILLM_QWEN4_QSA_PREFILL_EXACT_TAIL", "64").strip()
    exact_tail = max(0, int(raw_tail)) if raw_tail else 64
    raw_bud = os.environ.get("KAILLM_QWEN4_QSA_PREFILL_BUDGET", "").strip()
    if raw_bud:
        bud_toks = max(cr, min(int(token_topk), int(raw_bud)))
        eff_block_topk = max(1, bud_toks // cr)
    else:
        eff_block_topk = block_topk
    return True, group_size, exact_tail, eff_block_topk


def _parse_qsa_prefill_window_config(token_topk: int, compress_ratio: int) -> tuple[bool, int, int]:
    """Return `(enabled, window_blocks, sink_blocks)` for `KAILLM_QWEN4_QSA_PREFILL_MODE=window`.

    Pure attention/KV prefill sparsity (ZERO target weight or MoE modification): replaces
    quadratic `O(T^2/4)` prefill compressed-key scoring + top-k sort with deterministic
    leading-sink + sliding-window compressed block selection on prefill only, leaving decode
    on the exact QSA sparse indexer.
    """
    mode = os.environ.get("KAILLM_QWEN4_QSA_PREFILL_MODE", "").strip().lower()
    if mode not in ("window", "sliding", "sliding_window", "sink_window"):
        return False, 0, 0
    cr = max(1, int(compress_ratio))
    block_topk = max(1, int(token_topk) // cr)
    raw_win = os.environ.get("KAILLM_QWEN4_QSA_PREFILL_WINDOW", "").strip()
    win_tokens = int(raw_win) if raw_win else int(token_topk)
    win_blocks = max(1, min(block_topk, win_tokens // cr))
    raw_sink = os.environ.get("KAILLM_QWEN4_QSA_PREFILL_SINK", "64").strip()
    sink_tokens = int(raw_sink) if raw_sink else 64
    sink_blocks = max(0, min(win_blocks // 2, sink_tokens // cr))
    return True, win_blocks, sink_blocks


def _fill_qsa_window_block_indices(
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    window_blocks: int,
    sink_blocks: int,
) -> None:
    """Fill `block_indices[num_prefill, block_topk]` with sink + sliding-window block IDs (CUDA-graph-safe).

    For each row `r` with `v = visible_blocks[r]` and `w = window_blocks`, `s = sink_blocks`:
      - `v <= w`: `[0, 1, ..., v - 1]` followed by `-1`
      - `v > w`:  `[0, ..., s - 1, v - (w - s), ..., v - 1]` followed by `-1`
    Strictly ascending, zero duplicates, all valid IDs in `[0, v - 1]`.
    """
    num_rows, block_topk = int(block_indices.shape[0]), int(block_indices.shape[1])
    if num_rows == 0 or block_topk == 0:
        return
    w = max(1, min(int(window_blocks), block_topk))
    s = max(0, min(int(sink_blocks), w // 2))
    dev = block_indices.device
    vis = visible_blocks[:num_rows].to(device=dev, dtype=torch.int32).unsqueeze(1)
    cols = torch.arange(block_topk, device=dev, dtype=torch.int32).unsqueeze(0)
    eff_cnt = vis.clamp(max=w)
    in_bounds = cols < eff_cnt
    use_window = vis > w
    recent_id = vis - (w - cols)
    picked = torch.where(use_window & (cols >= s), recent_id, cols)
    block_indices.copy_(torch.where(in_bounds, picked, -1))


_NATIVE_PERSISTENT_TOPK_VALUES = (512, 1024, 2048)


def _qsa_topk_compat(
    orig_topk,
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    block_indices: torch.Tensor,
    topk_workspace: torch.Tensor,
) -> None:
    """CUDA-graph-safe wrapper around `qsa_indexer._topk` for arbitrary `KAILLM_QWEN4_QSA_BUDGET`.

    vLLM's `torch.ops._C.persistent_topk` only accepts `k in {512, 1024, 2048}` (i.e.
    `token_topk in {2048, 4096, 8192}` at `compress_ratio=4`). For any smaller budget
    (`1536, 1024, 768, 512, 256, 128`, etc.), run `orig_topk` at the smallest supported
    native `k` (`512`, `1024`, or `2048`), then refine in-place to `block_topk` with
    zero host-device syncs while preserving leading-column valid packing required by
    `_expand_qsa_indices_kernel`.
    """
    block_topk = token_topk // compress_ratio
    if block_topk in _NATIVE_PERSISTENT_TOPK_VALUES or block_topk > 2048:
        orig_topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace)
        return

    num_rows, num_cols = int(logits.shape[0]), int(logits.shape[1])
    if num_rows == 0:
        return
    if num_cols == 0:
        block_indices.fill_(-1)
        return

    native_k = 512 if block_topk < 512 else (1024 if block_topk < 1024 else 2048)
    cand_idx = torch.empty((num_rows, native_k), dtype=torch.int32, device=logits.device)
    orig_topk(logits, visible_blocks, native_k * compress_ratio, compress_ratio, cand_idx, topk_workspace)

    vis = visible_blocks.unsqueeze(1)
    safe_idx = cand_idx.clamp(0, num_cols - 1).long()
    cand_logits = logits.gather(1, safe_idx)
    valid = (cand_idx >= 0) & (cand_idx < vis) & (cand_idx < num_cols)
    safe_cand = torch.where(
        valid,
        cand_logits.nan_to_num(nan=-1.0e30, neginf=-1.0e30),
        float("-inf"),
    )
    sub_pos = torch.topk(safe_cand, block_topk, dim=-1, sorted=False).indices
    picked = cand_idx.gather(1, sub_pos)
    block_indices.copy_(torch.where(vis <= block_topk, cand_idx[:, :block_topk], picked))


def _qsa_ring_capacity(block_size: int, compress_ratio: int, num_speculative_tokens: int) -> int:
    """Return the smallest QSA raw-key ring capacity >= `compress_ratio + K` that
    is a multiple of `compress_ratio` AND divides `block_size`.

    Upstream `QSAKeyStateCache.get_kv_cache_spec` computes `round_up(compress_ratio + K, compress_ratio)`,
    which yields `12` for `K in {5, 6, 7, 8}` (`compress_ratio=4`) and fails `block_size % 12 == 0`
    whenever vLLM's hybrid Mamba/QSA planner picks a non-multiple-of-3 `block_size` (e.g. `1088` for
    FP32 GDN or `544` for BF16 GDN). Stepping to the next divisor of `block_size` (e.g. `16`, matching
    `Glm5NextTailCache`'s power-of-2 ring) satisfies every QSA ring invariant across all `(kv_mode, K)`.
    """
    cr = max(1, int(compress_ratio))
    span = cr + max(0, int(num_speculative_tokens))
    base = ((span + cr - 1) // cr) * cr
    bs = int(block_size)
    if bs > 0 and bs % base == 0:
        return base
    if bs > 0:
        cand = base + cr
        while cand <= bs:
            if bs % cand == 0:
                return cand
            cand += cr
        if bs % cr == 0:
            return bs
    groups = (span + cr - 1) // cr
    pow2_groups = 1 << (groups - 1).bit_length() if groups > 1 else 1
    return cr * pow2_groups


def _patch_qsa_kv_quant() -> None:
    """Install Qwen4 QSA KV cache quantization (`KAILLM_QWEN4_KV_MODE`) & `KAILLM_QWEN4_QSA_BUDGET`.

    Invariants:
      - QSA sparse indexer caches (`raw_key_cache`, `compressed_key_cache`) are NEVER
        quantized here — sparse block selection always runs in exact BF16/FP16.
      - GDN recurrent states are NEVER touched here.
      - When `KAILLM_QWEN4_KV_MODE` is unset or `bf16`, stock QSA executes untouched.
    """
    from vllm.forward_context import get_forward_context
    from vllm.models.qwen4_exp.common import qsa_cache as cache_mod
    from vllm.models.qwen4_exp.nvidia import indexer_qsa as idx_mod
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as idx_ops
    from vllm.platforms import current_platform
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode

    from .qsa_kv_quant import (
        MTP_TOPK_EXTRA_SLOTS,
        QSAKVLayerState,
        build_qsa_kv_config,
        qsa_bf16_exact_fresh_prefill,
        qsa_bf16_grouped_fresh_prefill,
        qsa_kv_config_for_layer,
        qsa_kv_quant_attention,
        qsa_kv_quant_store,
        qsa_paged_grouped_prefill,
        qsa_prepare_main_only_stock,
        qsa_prepare_quant,
        qsa_scatter_grouped_blocks,
        warmup_qsa_kv_quant,
    )

    if getattr(qsa_mod, "_kaillm_kv_quant_patched", False):
        return

    _STOCK_CACHE_DTYPES = ("auto", "bfloat16", "fp8", "fp8_e4m3", "float16")
    _SPEC_FIELDS = {f.name for f in dataclasses.fields(FullAttentionSpec)}
    _CUSTOM_QMODE = getattr(KVQuantMode, "CUSTOM", KVQuantMode.NONE)
    _logged_kv: set[tuple[str, str]] = set()
    _logged_budget = {False: False, True: False}

    # 1. QSAIndexer.__init__: apply optional KAILLM_QWEN4_QSA_BUDGET / KAILLM_QWEN4_MTP_QSA_BUDGET.
    orig_idx_init = idx_mod.QSAIndexer.__init__

    @wraps(orig_idx_init)
    def idx_init_with_budget(self, *, vllm_config, config, layer_id, rotary_emb, quant_config=None, prefix=""):
        orig_idx_init(
            self,
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=rotary_emb,
            quant_config=quant_config,
            prefix=prefix,
        )
        budget = _resolve_qsa_budget_override(config, prefix=prefix)
        if budget is not None and budget != self.token_topk:
            orig_budget = self.token_topk
            self.token_topk = budget
            is_mtp = _is_mtp_prefix(prefix)
            if not _logged_budget[is_mtp]:
                _logged_budget[is_mtp] = True
                logger.info(
                    "kaiLLM qwen4%s QSA budget override: %d -> %d tokens (compress_ratio=%d)",
                    " MTP" if is_mtp else "",
                    orig_budget,
                    budget,
                    self.compress_ratio,
                )

    idx_mod.QSAIndexer.__init__ = idx_init_with_budget

    # 1a. Fused single-launch QSA prepare + quantized KV store + pre-rotated Q hook.
    orig_idx_fwd_quant = idx_mod.QSAIndexer.forward
    orig_idx_qsa_prepare = getattr(idx_mod, "qsa_prepare", None)
    if callable(orig_idx_qsa_prepare):
        @wraps(orig_idx_qsa_prepare)
        def _qsa_prepare_dispatch(*args, **kwargs):
            ctx = getattr(_QSA_PREPARE_CTX, "active", None)
            if ctx is None:
                return orig_idx_qsa_prepare(*args, **kwargs)
            attn_obj, state, t2r, slens, pre_rotate_q, fresh_start_tok = ctx
            kwargs.pop("main_k_scale", None)
            kwargs.pop("main_v_scale", None)
            fresh_k = None
            eff_fresh_start = 0
            if fresh_start_tok >= 0:
                main_qkv = kwargs.get("main_qkv")
                main_kv_cache = kwargs.get("main_kv_cache")
                qsl_arg = args[11] if len(args) > 11 else kwargs.get("query_start_loc")
                if main_qkv is not None and main_kv_cache is not None and qsl_arg is not None:
                    n_tok = int(main_qkv.shape[0])
                    if fresh_start_tok < n_tok:
                        n_fresh = n_tok - fresh_start_tok
                        hk = int(main_kv_cache.shape[2])
                        d = int(state.config.head_dim)
                        hq = int(main_qkv.shape[1]) // (2 * d) - hk
                        fresh_k = torch.empty((n_fresh, hk, d), dtype=torch.bfloat16, device=main_qkv.device)
                        v_off = (2 * hq + hk) * d
                        fresh_v = main_qkv[fresh_start_tok:n_tok, v_off : v_off + hk * d].view(
                            n_fresh, hk, d
                        )
                        req_bases = (
                            (qsl_arg[:-1] - qsl_arg[0] - fresh_start_tok)
                            .to(dtype=torch.int32)
                            .contiguous()
                        )
                        eff_fresh_start = fresh_start_tok
                        _QSA_FRESH_PREFILL_CTX.data = (
                            attn_obj,
                            fresh_start_tok,
                            fresh_k,
                            fresh_v,
                            req_bases,
                        )
            return qsa_prepare_quant(
                *args,
                **kwargs,
                state=state,
                token_to_req=t2r,
                seq_lens=slens,
                pre_rotate_q=pre_rotate_q,
                fresh_k_out=fresh_k,
                fresh_start_tok=eff_fresh_start,
            )

        @wraps(orig_idx_fwd_quant)
        def _idx_forward_fused_quant(self, *args, **kwargs):
            attn_obj = kwargs.get("attn")
            if attn_obj is None and len(args) >= 4:
                attn_obj = args[3]
            state = getattr(attn_obj, "_kaillm_qsa_kv_state", None) if attn_obj is not None else None
            # MTP index-share fast path (steps 1..K-1): skip 100% of indexer norm/RoPE/raw+compressed
            # cache writes, indexer scoring, topk, and expand! Only prepare main Q/K/V + main KV write.
            if (
                getattr(self, "skip_topk", False)
                and attn_obj is not None
                and getattr(attn_obj, "_kaillm_mtp_decode_topk_buf", None) is not None
            ):
                out_arg = args[2] if len(args) >= 3 else kwargs.get("out")
                if not getattr(attn_obj, "use_fused_qsa_prepare", False):
                    if out_arg is not None:
                        return out_arg, None
                else:
                    qkv_arg = kwargs.get("qkv")
                    sm_arg = kwargs.get("slot_mapping")
                    pos_arg = args[1] if len(args) >= 2 else kwargs.get("positions")
                    if qkv_arg is not None and sm_arg is not None and out_arg is not None and pos_arg is not None:
                        n_tok = int(out_arg.shape[0])
                        if n_tok > 0:
                            fc = get_forward_context()
                            meta = fc.attn_metadata
                            if isinstance(meta, list):
                                meta = meta[0]
                            if isinstance(meta, dict):
                                raw_prefix = getattr(getattr(self, "raw_key_cache", None), "prefix", None)
                                raw_meta = meta.get(raw_prefix) if raw_prefix is not None else None
                                if raw_meta is not None:
                                    main_kv = attn_obj.kv_cache.transpose(1, 2)
                                    if state is not None:
                                        t2r_m = getattr(raw_meta, "token_to_req", None) if state.config.uses_shadow_cache else None
                                        slens_m = getattr(raw_meta, "seq_lens", None) if state.config.uses_shadow_cache else None
                                        lpos_m = getattr(raw_meta, "logical_positions", None)
                                        pre_rot = bool(getattr(attn_obj, "_kaillm_qsa_query_pre_rotated", True))
                                        main_outputs = qsa_prepare_quant(
                                            None,
                                            None,
                                            pos_arg[..., :n_tok],
                                            self.rotary_emb.cos_sin_cache,
                                            None,
                                            None,
                                            float(self.q_layernorm.variance_epsilon),
                                            None,
                                            None,
                                            None,
                                            None,
                                            None,
                                            lpos_m[:n_tok] if lpos_m is not None else sm_arg[:n_tok],
                                            None,
                                            None,
                                            None,
                                            compress_ratio=self.compress_ratio,
                                            mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                                            rope_pos_offset=None,
                                            main_qkv=qkv_arg[:n_tok],
                                            main_q_norm_weight=attn_obj.q_norm.weight,
                                            main_k_norm_weight=attn_obj.k_norm.weight,
                                            main_eps=float(attn_obj.q_norm.variance_epsilon),
                                            main_kv_cache=main_kv,
                                            main_slot_mapping=sm_arg[:n_tok],
                                            state=state,
                                            token_to_req=t2r_m,
                                            seq_lens=slens_m,
                                            pre_rotate_q=pre_rot,
                                            fresh_k_out=None,
                                            fresh_start_tok=0,
                                            skip_indexer=True,
                                            _tile_h_q_override=2,
                                        )
                                        return out_arg, main_outputs
                                    if (
                                        getattr(attn_obj, "kv_cache_dtype", "auto") in ("fp8", "fp8_e4m3")
                                        and current_platform.has_device_capability(89)
                                    ):
                                        main_kv = main_kv.view(torch.float8_e4m3fn)
                                    if main_kv.dtype in (torch.bfloat16, torch.float8_e4m3fn):
                                        main_outputs = qsa_prepare_main_only_stock(
                                            pos_arg[..., :n_tok],
                                            self.rotary_emb.cos_sin_cache,
                                            qkv_arg[:n_tok],
                                            attn_obj.q_norm.weight,
                                            attn_obj.k_norm.weight,
                                            float(attn_obj.q_norm.variance_epsilon),
                                            main_kv,
                                            sm_arg[:n_tok],
                                            mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                                            main_k_scale=float(getattr(attn_obj, "_k_scale_float", 1.0) or 1.0),
                                            main_v_scale=float(getattr(attn_obj, "_v_scale_float", 1.0) or 1.0),
                                        )
                                        return out_arg, main_outputs
            if state is None or not getattr(attn_obj, "use_fused_qsa_prepare", False):
                return orig_idx_fwd_quant(self, *args, **kwargs)
            t2r = slens = None
            fresh_start_tok = -1
            allow_fresh = (
                os.environ.get("KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL", "1").strip().lower()
                not in ("0", "false", "no", "off")
            )
            try:
                fc = get_forward_context()
                meta = fc.attn_metadata
                if isinstance(meta, list):
                    meta = meta[0]
                if isinstance(meta, dict):
                    raw_cache = getattr(self, "raw_key_cache", None)
                    raw_prefix = getattr(raw_cache, "prefix", None)
                    side_meta = meta.get(raw_prefix) if raw_prefix is not None else None
                    if side_meta is not None:
                        if state.config.uses_shadow_cache:
                            t2r = getattr(side_meta, "token_to_req", None)
                            slens = getattr(side_meta, "seq_lens", None)
                        n_dec = int(getattr(side_meta, "num_decodes", 1))
                        n_pre = int(getattr(side_meta, "num_prefills", 0))
                        n_pre_tok = int(getattr(side_meta, "num_prefill_tokens", 0))
                        max_q = int(getattr(side_meta, "max_query_len", 0))
                        max_s = int(getattr(side_meta, "max_seq_len", 0))
                        if (
                            allow_fresh
                            and n_pre > 0
                            and n_pre_tok >= 64
                            and max_q > int(getattr(attn_obj, "_max_decode_query_len", 32))
                        ):
                            cached_fs = getattr(fc, "_kaillm_qsa_fresh_start", None)
                            if cached_fs is not None:
                                fresh_start_tok = int(cached_fs)
                            else:
                                if n_dec == 0 and n_pre == 1 and max_q == max_s:
                                    fresh_start_tok = 0
                                else:
                                    main_meta = meta.get(getattr(attn_obj, "layer_name", ""))
                                    s_t = getattr(side_meta, "seq_lens", None)
                                    if s_t is None and main_meta is not None:
                                        s_t = getattr(main_meta, "seq_lens", None)
                                    qsl_t = getattr(side_meta, "query_start_loc", None)
                                    n_act = int(getattr(side_meta, "num_actual_tokens", -1))
                                    if n_dec == 0 and s_t is not None and int(s_t.sum().item()) == n_act:
                                        fresh_start_tok = 0
                                    elif (
                                        n_pre_tok >= 256
                                        and s_t is not None
                                        and qsl_t is not None
                                        and int(qsl_t.shape[0]) >= n_dec + n_pre + 1
                                        and int(s_t.shape[0]) >= n_dec + n_pre
                                    ):
                                        last_r = n_dec + n_pre - 1
                                        q_st = int(qsl_t[last_r].item()) - int(qsl_t[0].item())
                                        q_en = int(qsl_t[last_r + 1].item()) - int(qsl_t[0].item())
                                        s_last = int(s_t[last_r].item())
                                        if q_en == n_act and (q_en - q_st) >= 256 and s_last == (q_en - q_st):
                                            fresh_start_tok = q_st
                                try:
                                    fc._kaillm_qsa_fresh_start = fresh_start_tok
                                except Exception:
                                    pass
            except Exception:
                t2r = slens = None
                fresh_start_tok = -1
            pre_rot = bool(getattr(attn_obj, "_kaillm_qsa_query_pre_rotated", True))
            _QSA_FRESH_PREFILL_CTX.data = None
            prev_ctx = getattr(_QSA_PREPARE_CTX, "active", None)
            _QSA_PREPARE_CTX.active = (attn_obj, state, t2r, slens, pre_rot, fresh_start_tok)
            try:
                return orig_idx_fwd_quant(self, *args, **kwargs)
            finally:
                _QSA_PREPARE_CTX.active = prev_ctx

        idx_mod.qsa_prepare = _qsa_prepare_dispatch
        idx_mod.QSAIndexer.forward = _idx_forward_fused_quant

    # 1b. qsa_indexer._topk: support arbitrary KAILLM_QWEN4_QSA_BUDGET (< 2048, e.g. 1536..128)
    # on top of C++ persistent_topk (which only supports block_topk in {512, 1024, 2048}).
    orig_idx_topk = getattr(idx_ops, "_topk", None)
    if callable(orig_idx_topk) and not getattr(idx_ops, "_kaillm_topk_compat_patched", False):
        @wraps(orig_idx_topk)
        def _topk_compat_wrapper(
            logits,
            visible_blocks,
            token_topk,
            compress_ratio,
            block_indices,
            topk_workspace,
        ):
            _qsa_topk_compat(
                orig_idx_topk,
                logits,
                visible_blocks,
                token_topk,
                compress_ratio,
                block_indices,
                topk_workspace,
            )

        idx_ops._topk = _topk_compat_wrapper
        idx_ops._kaillm_topk_compat_patched = True

    # 1b2. QSA sliding-window + sink prefill (`KAILLM_QWEN4_QSA_PREFILL_MODE=window`):
    # skips quadratic prefill indexer scoring + top-k sort AND tightens the packed tile-loop
    # bound on prefill rows while leaving decode rows 100% on the exact QSA sparse indexer.
    orig_idx_select_prefill = getattr(idx_ops, "qsa_select_paged_prefill", None)
    orig_idx_expand = getattr(idx_ops, "expand_qsa_block_indices", None)
    if (
        callable(orig_idx_select_prefill)
        and callable(orig_idx_expand)
        and not getattr(idx_ops, "_kaillm_prefill_window_patched", False)
    ):
        _logged_prefill_win = [False]
        _logged_prefill_grp = [False]

        @wraps(orig_idx_select_prefill)
        def _qsa_select_paged_prefill_window(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            token_topk,
            compress_ratio,
            max_query_len,
            block_indices,
            max_seq_len,
        ):
            _QSA_PREFILL_WINDOW_CTX.pending = None
            _QSA_PREFILL_WINDOW_CTX.pending_vec = None
            _QSA_PREFILL_WINDOW_CTX.fresh_grouped = None
            _QSA_PREFILL_WINDOW_CTX.paged_lpos = None
            cr = max(1, int(compress_ratio))
            enabled, win_blocks, sink_blocks = _parse_qsa_prefill_window_config(
                int(token_topk), cr
            )
            if enabled:
                _fill_qsa_window_block_indices(visible_blocks, block_indices, win_blocks, sink_blocks)
                _QSA_PREFILL_WINDOW_CTX.pending = (int(block_indices.shape[0]), int(win_blocks))
                if not _logged_prefill_win[0]:
                    _logged_prefill_win[0] = True
                    logger.info(
                        "kaiLLM qwen4 QSA prefill window enabled: window=%d tokens (%d blocks), sink=%d tokens (%d blocks), budget=%d",
                        win_blocks * cr,
                        win_blocks,
                        sink_blocks * cr,
                        sink_blocks,
                        int(token_topk),
                    )
                return

            grp_en, grp_size, exact_tail, eff_block_topk = _parse_qsa_prefill_grouped_config(
                int(token_topk), cr
            )
            num_rows = int(q.shape[0])
            g_blocks = max(1, grp_size // cr)
            k_far = eff_block_topk - g_blocks
            if not grp_en or num_rows <= grp_size * 2 or k_far < 4:
                return orig_idx_select_prefill(
                    q,
                    k_cache,
                    page_table,
                    query_start_loc,
                    visible_blocks,
                    token_topk,
                    compress_ratio,
                    max_query_len,
                    block_indices,
                    max_seq_len,
                )

            plan = _build_grouped_prefill_plan(query_start_loc, num_rows, grp_size, exact_tail, cr)
            if plan is None:
                return orig_idx_select_prefill(
                    q,
                    k_cache,
                    page_table,
                    query_start_loc,
                    visible_blocks,
                    token_topk,
                    compress_ratio,
                    max_query_len,
                    block_indices,
                    max_seq_len,
                )
            (
                n_grp,
                n_tail,
                max_grp_qlen,
                max_tail_qlen,
                grp_rep_t,
                grp_probe_t,
                grp_qsl_t,
                tail_rows_t,
                tail_qsl_t,
                row_is_tail_t,
                row_src_idx_t,
                row_probe_t,
                sub_lo_t,
                sub_hi_t,
                sub_rb_t,
                sub_parent_t,
            ) = plan
            dev = q.device
            grp_vis_lo = (visible_blocks.index_select(0, grp_probe_t) - 1).clamp_min(0)
            grp_blocks = torch.full((n_grp, k_far), -1, dtype=torch.int32, device=dev)
            _qsa_select_prefill_tight(
                idx_ops,
                orig_idx_select_prefill,
                q.index_select(0, grp_rep_t),
                k_cache,
                page_table,
                grp_qsl_t,
                grp_vis_lo,
                k_far * cr,
                cr,
                max_grp_qlen,
                grp_blocks,
                max_seq_len,
            )

            if n_tail > 0:
                tail_vis = visible_blocks.index_select(0, tail_rows_t)
                tail_blocks = torch.full((n_tail, eff_block_topk), -1, dtype=torch.int32, device=dev)
                _qsa_select_prefill_tight(
                    idx_ops,
                    orig_idx_select_prefill,
                    q.index_select(0, tail_rows_t),
                    k_cache,
                    page_table,
                    tail_qsl_t,
                    tail_vis,
                    eff_block_topk * cr,
                    cr,
                    max_tail_qlen,
                    tail_blocks,
                    max_seq_len,
                )
            else:
                tail_blocks = torch.empty((1, eff_block_topk), dtype=torch.int32, device=dev)

            row_vis_lo_t = (visible_blocks.index_select(0, row_probe_t) - 1).clamp_min(0).to(torch.int32)
            eff_vis = qsa_scatter_grouped_blocks(
                row_is_tail_t,
                row_src_idx_t,
                row_vis_lo_t,
                visible_blocks.to(torch.int32),
                grp_blocks,
                tail_blocks,
                block_indices,
                eff_block_topk,
            )
            _QSA_PREFILL_WINDOW_CTX.pending_vec = (num_rows, eff_vis)

            sub_vis_lo_t = grp_vis_lo.index_select(0, sub_parent_t.long()).to(torch.int32)
            _QSA_PREFILL_WINDOW_CTX.fresh_grouped = (
                sub_lo_t,
                sub_hi_t,
                sub_rb_t,
                sub_vis_lo_t,
                sub_parent_t,
                grp_blocks,
                tail_rows_t.to(torch.int32),
                cr,
                num_rows,
            )
            if not _logged_prefill_grp[0]:
                _logged_prefill_grp[0] = True
                logger.info(
                    "kaiLLM qwen4 QSA grouped_topk prefill enabled: group=%d, exact_tail=%d, "
                    "prefill_budget=%d (%d far + %d local blocks), total_budget=%d",
                    grp_size,
                    exact_tail,
                    eff_block_topk * cr,
                    k_far,
                    g_blocks,
                    int(token_topk),
                )

        @wraps(orig_idx_expand)
        def _expand_qsa_block_indices_window(
            block_indices,
            query_positions,
            visible_blocks,
            compress_ratio,
            token_topk,
            out,
        ):
            pending = getattr(_QSA_PREFILL_WINDOW_CTX, "pending", None)
            pending_vec = getattr(_QSA_PREFILL_WINDOW_CTX, "pending_vec", None)
            _QSA_PREFILL_WINDOW_CTX.pending = None
            _QSA_PREFILL_WINDOW_CTX.pending_vec = None
            eff_visible = visible_blocks
            if pending is not None:
                n_pre, win_blocks = pending
                block_topk = int(token_topk) // max(1, int(compress_ratio))
                total_rows = int(visible_blocks.shape[0])
                if 0 < n_pre <= total_rows and win_blocks < block_topk:
                    eff_visible = visible_blocks.clone()
                    eff_visible[total_rows - n_pre:].clamp_(max=win_blocks)
            elif pending_vec is not None:
                n_pre, eff_vec = pending_vec
                total_rows = int(visible_blocks.shape[0])
                if 0 < n_pre <= total_rows and int(eff_vec.shape[0]) == n_pre:
                    eff_visible = visible_blocks.clone()
                    eff_visible[total_rows - n_pre:].copy_(eff_vec.to(visible_blocks.dtype))
                    fg = getattr(_QSA_PREFILL_WINDOW_CTX, "fresh_grouped", None)
                    if fg is not None and n_pre == total_rows:
                        sub_lo_t = fg[0]
                        _QSA_PREFILL_WINDOW_CTX.paged_lpos = query_positions.index_select(
                            0, sub_lo_t.long()
                        ).to(torch.int32)
            return orig_idx_expand(
                block_indices,
                query_positions,
                eff_visible,
                compress_ratio,
                token_topk,
                out,
            )

        idx_ops.qsa_select_paged_prefill = _qsa_select_paged_prefill_window
        idx_ops.expand_qsa_block_indices = _expand_qsa_block_indices_window
        idx_ops._kaillm_prefill_window_patched = True

    # 1c. QSAKeyStateCache.get_kv_cache_spec: guarantee ring capacity divides attention block_size
    # for all speculative token counts K (fixes upstream K=5..8 capacity=12 vs block_size=1088/544).
    key_state_cls = getattr(cache_mod, "QSAKeyStateCache", None)
    if key_state_cls is not None and not getattr(key_state_cls, "_kaillm_ring_align_patched", False):
        orig_ring_spec = key_state_cls.get_kv_cache_spec

        @wraps(orig_ring_spec)
        def ring_spec_aligned(self, vllm_config):
            block_size = int(self.cache_config.block_size)
            compress_ratio = int(self.compress_ratio)
            num_spec = int(getattr(vllm_config, "num_speculative_tokens", 0) or 0)
            capacity = _qsa_ring_capacity(block_size, compress_ratio, num_spec)
            assert block_size % capacity == 0, (
                f"QSA ring capacity {capacity} must divide the attention block size {block_size}"
            )
            return cache_mod.CircularBufferSpec(
                block_size=capacity,
                num_kv_heads=1,
                head_size=self.head_size,
                head_size_v=0,
                dtype=self.dtype,
            )

        key_state_cls.get_kv_cache_spec = ring_spec_aligned
        key_state_cls._kaillm_ring_align_patched = True

    # 1d. QSAMetadataBuilder in-place draft decode metadata update: unlocks vLLM's fused
    # single-graph multi-step drafting (`_generate_fused_drafts`) for QWEN4_EXP_EXP_QSA_STATE,
    # eliminating K eager Python metadata rebuilds (~13-15 ms/step at K=15..31!).
    qsa_meta_builder_cls = getattr(cache_mod, "QSAMetadataBuilder", None)
    if (
        qsa_meta_builder_cls is not None
        and not getattr(qsa_meta_builder_cls, "_kaillm_draft_meta_update_patched", False)
        and os.environ.get("KAILLM_QWEN4_FUSED_DRAFT_META", "1").strip().lower()
        not in ("0", "off", "false", "no")
    ):
        from .qsa_kv_quant import update_qsa_draft_decode_metadata

        orig_qsa_meta_build = qsa_meta_builder_cls.build

        @wraps(orig_qsa_meta_build)
        def _qsa_meta_build_recording(self, common_prefix_len, common_attn_metadata, fast_build=False):
            meta = orig_qsa_meta_build(
                self, common_prefix_len, common_attn_metadata, fast_build=fast_build
            )
            meta._kaillm_common_slot_mapping = common_attn_metadata.slot_mapping
            return meta

        def _qsa_update_draft_decode_metadata(self, metadata) -> None:
            circular_sz = (
                int(self.kv_cache_spec.block_size) if getattr(self, "is_circular_buffer", False) else 0
            )
            update_qsa_draft_decode_metadata(
                metadata,
                storage_block_size=int(self.storage_block_size),
                compress_ratio=int(self.compress_ratio),
                circular_buffer_size=circular_sz,
                common_slot_mapping=getattr(metadata, "_kaillm_common_slot_mapping", None),
            )

        qsa_meta_builder_cls.supports_draft_decode_metadata_update = True
        qsa_meta_builder_cls.build = _qsa_meta_build_recording
        qsa_meta_builder_cls.update_draft_decode_metadata = _qsa_update_draft_decode_metadata
        qsa_meta_builder_cls._kaillm_draft_meta_update_patched = True

    # 2. Qwen4ExpQSAAttention.__init__: activate fp8 or custom packed quantized QSA KV mode
    # (supports per-layer mixed precision via KAILLM_QWEN4_KV_EDGE_MODE / KAILLM_QWEN4_MTP_KV_MODE).
    orig_qsa_init = qsa_mod.Qwen4ExpQSAAttention.__init__

    @wraps(orig_qsa_init)
    def qsa_init_with_kv_quant(
        self,
        *,
        vllm_config,
        config,
        layer_id,
        quant_config=None,
        reduce_results=True,
        prefix="",
    ):
        cache_config = getattr(vllm_config, "cache_config", None)
        orig_cache_dtype = getattr(cache_config, "cache_dtype", "auto") if cache_config is not None else "auto"
        head_dim = int(getattr(config, "head_dim", None) or int(config.hidden_size) // int(config.num_attention_heads))
        kv_cfg = qsa_kv_config_for_layer(
            config,
            layer_id=layer_id,
            prefix=prefix,
            cache_dtype=orig_cache_dtype,
            head_dim=head_dim,
        )
        if kv_cfg.is_fp8 and torch.cuda.is_available() and not current_platform.has_device_capability(89):
            kv_cfg = build_qsa_kv_config("k8v8", head_dim=head_dim)

        # Optional native FP8 QSA Lightning Indexer (`KAILLM_QWEN4_INDEXER_KV_DTYPE=fp8` on sm_89+):
        # 2x faster FP8 Tensor-Core indexer scoring + 2x smaller compressed indexer KV cache!
        idx_dt_env = os.environ.get("KAILLM_QWEN4_INDEXER_KV_DTYPE", "").strip().lower()
        attn_cfg = getattr(vllm_config, "attention_config", None)
        if (
            idx_dt_env in ("fp8", "fp8_e4m3")
            and attn_cfg is not None
            and hasattr(attn_cfg, "indexer_kv_dtype")
            and current_platform.has_device_capability(89)
        ):
            try:
                attn_cfg.indexer_kv_dtype = "fp8"
            except Exception:
                pass
        restore_cache_dtype = False
        if cache_config is not None and (
            orig_cache_dtype not in _STOCK_CACHE_DTYPES
            or kv_cfg.is_bf16
            or kv_cfg.is_custom_packed
        ):
            cache_config.cache_dtype = "auto"
            restore_cache_dtype = True
        try:
            orig_qsa_init(
                self,
                vllm_config=vllm_config,
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                reduce_results=reduce_results,
                prefix=prefix,
            )
        finally:
            if restore_cache_dtype and cache_config is not None:
                cache_config.cache_dtype = orig_cache_dtype

        role = "mtp" if _is_mtp_prefix(prefix) else "qsa"
        self._kaillm_qsa_kv_cfg = kv_cfg
        self._kaillm_qsa_kv_state = None
        if kv_cfg.is_bf16:
            _ACTIVE_STOCK_QSA_ATTNS.setdefault("bf16", []).append(self)
            log_key = (role, "bf16")
            if log_key not in _logged_kv and (
                os.environ.get("KAILLM_QWEN4_KV_EDGE_MODE", "").strip()
                or os.environ.get("KAILLM_QWEN4_MTP_KV_MODE", "").strip()
            ):
                _logged_kv.add(log_key)
                logger.info(
                    "kaiLLM qwen4 QSA KV (%s layer %s) mode=bf16 (1024 B/head, 1.00x; indexer caches BF16)",
                    role,
                    layer_id,
                )
            return

        if kv_cfg.is_fp8:
            if self.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
                self.kv_cache_dtype = "fp8_e4m3"
                self.kv_cache_torch_dtype = torch.uint8
                self.impl.kv_cache_dtype = "fp8_e4m3"
                self.use_fused_qsa_prepare = bool(
                    getattr(self, "use_fused_qk_norm_rope_gate", False)
                    and getattr(getattr(self, "indexer", None), "use_fused_pre_indexer", False)
                    and current_platform.has_device_capability(89)
                )
            _ACTIVE_STOCK_QSA_ATTNS.setdefault("fp8", []).append(self)
            log_key = (role, "fp8")
            if log_key not in _logged_kv:
                _logged_kv.add(log_key)
                logger.info(
                    "kaiLLM qwen4 QSA KV (%s layer %s) mode=fp8 (512 B/head, 2.00x; fused_prepare=%s; indexer caches BF16)",
                    role,
                    layer_id,
                    self.use_fused_qsa_prepare,
                )
            return

        # Custom packed quantized mode (k8v8, k8v4, tq4, tq35, tq3, k4v2, tq25).
        self.kv_cache_dtype = "auto"
        self.impl.kv_cache_dtype = "auto"
        self.kv_cache_torch_dtype = torch.uint8
        allow_fused_prepare = (
            os.environ.get("KAILLM_QWEN4_FUSED_KV_PREPARE", "1").strip().lower()
            not in ("0", "off", "false", "no")
        )
        self.use_fused_qsa_prepare = bool(
            allow_fused_prepare
            and getattr(self, "use_fused_qk_norm_rope_gate", False)
            and getattr(getattr(self, "indexer", None), "use_fused_pre_indexer", False)
            and (
                not torch.cuda.is_available()
                or torch.cuda.get_device_capability() >= (8, 0)
            )
        )
        self._kaillm_qsa_query_pre_rotated = bool(self.use_fused_qsa_prepare)
        max_num_seqs = int(getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 8) or 8)
        state = QSAKVLayerState(
            kv_cfg,
            layer_id=int(layer_id),
            num_kv_heads=int(self.num_kv_heads),
            max_num_seqs=max_num_seqs,
        )
        state._kaillm_qsa_attn = self
        self._kaillm_qsa_kv_state = state
        _ACTIVE_QSA_KV_STATES.setdefault((kv_cfg.mode, kv_cfg.slot_bytes), []).append(state)
        log_key = (role, kv_cfg.mode)
        if log_key not in _logged_kv:
            _logged_kv.add(log_key)
            logger.info(
                "kaiLLM qwen4 QSA KV (%s layer %s) mode=%s (%d B/head, %.2fx compression, sink=%d, recent=%d, "
                "fused_prepare=%s, pre_rotate_q=%s; QSA indexer caches remain BF16)",
                role,
                layer_id,
                kv_cfg.mode,
                kv_cfg.slot_bytes,
                kv_cfg.compression_ratio,
                kv_cfg.sink_tokens,
                kv_cfg.recent_tokens,
                self.use_fused_qsa_prepare,
                self._kaillm_qsa_query_pre_rotated,
            )

    qsa_mod.Qwen4ExpQSAAttention.__init__ = qsa_init_with_kv_quant

    # 3. Qwen4ExpQSAAttention.get_kv_cache_spec: allocate exact packed uint8 pages.
    orig_get_spec = qsa_mod.Qwen4ExpQSAAttention.get_kv_cache_spec

    @wraps(orig_get_spec)
    def get_kv_cache_spec_quant(self, vllm_config):
        kv_cfg = getattr(self, "_kaillm_qsa_kv_cfg", None)
        if kv_cfg is None or not kv_cfg.is_custom_packed:
            return orig_get_spec(self, vllm_config)
        block_size = vllm_config.cache_config.block_size
        if "state_content_bytes" in _SPEC_FIELDS:
            return FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                head_size_v=self.head_dim,
                dtype=torch.uint8,
                state_content_bytes=kv_cfg.slot_bytes,
                kv_quant_mode=_CUSTOM_QMODE,
            )
        return FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=kv_cfg.k_bytes,
            head_size_v=kv_cfg.v_bytes + kv_cfg.meta_bytes,
            dtype=torch.uint8,
            kv_quant_mode=_CUSTOM_QMODE,
        )

    qsa_mod.Qwen4ExpQSAAttention.get_kv_cache_spec = get_kv_cache_spec_quant

    # 4. Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update & forward_qsa hooks.
    impl_cls = qsa_mod.Qwen4ExpQSAFlashAttentionImpl
    orig_do_update = impl_cls.do_kv_cache_update
    orig_forward_qsa = impl_cls.forward_qsa

    @wraps(orig_do_update)
    def do_kv_cache_update_quant(self, layer, key, value, kv_cache, slot_mapping):
        state = getattr(layer, "_kaillm_qsa_kv_state", None)
        if state is None:
            return orig_do_update(self, layer, key, value, kv_cache, slot_mapping)
        lpos = t2r = slens = None
        if state.config.uses_shadow_cache:
            try:
                meta = get_forward_context().attn_metadata
                if isinstance(meta, list):
                    meta = meta[0]
                if isinstance(meta, dict):
                    indexer = getattr(layer, "indexer", None)
                    raw_cache = getattr(indexer, "raw_key_cache", None)
                    raw_prefix = getattr(raw_cache, "prefix", None)
                    side_meta = meta.get(raw_prefix) if raw_prefix is not None else None
                    if side_meta is not None:
                        lpos = getattr(side_meta, "logical_positions", None)
                        t2r = getattr(side_meta, "token_to_req", None)
                        slens = getattr(side_meta, "seq_lens", None)
            except Exception:
                lpos = t2r = slens = None
        qsa_kv_quant_store(
            key,
            value,
            kv_cache,
            slot_mapping,
            state,
            logical_positions=lpos,
            token_to_req=t2r,
            seq_lens=slens,
        )

    @wraps(orig_forward_qsa)
    def forward_qsa_quant(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        token_to_req,
        use_prefill_config,
        output_gate,
        output_scale=None,
        output_block_scale=None,
    ):
        state = getattr(layer, "_kaillm_qsa_kv_state", None)
        fresh_data = getattr(_QSA_FRESH_PREFILL_CTX, "data", None)
        _QSA_FRESH_PREFILL_CTX.data = None
        fresh_grouped = getattr(_QSA_PREFILL_WINDOW_CTX, "fresh_grouped", None)
        _QSA_PREFILL_WINDOW_CTX.fresh_grouped = None
        paged_lpos = getattr(_QSA_PREFILL_WINDOW_CTX, "paged_lpos", None)
        _QSA_PREFILL_WINDOW_CTX.paged_lpos = None
        use_mtp_decode_buf = bool(
            getattr(getattr(layer, "indexer", None), "skip_topk", False)
            and getattr(layer, "_kaillm_mtp_decode_topk_buf", None) is not None
        )
        if state is None:
            allow_blk_prefill = (
                os.environ.get("KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL", "1").strip().lower()
                not in ("0", "false", "no", "off")
            )
            num_tokens_stock = int(attn_metadata.num_actual_tokens)
            if (
                use_mtp_decode_buf
                and num_tokens_stock > 0
                and output_scale is None
                and output_block_scale is None
                and query.dtype == torch.bfloat16
                and self.kv_cache_dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3")
            ):
                key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
                k_sc = v_sc = None
                if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                    if current_platform.has_device_capability(89):
                        key_cache = key_cache.view(torch.float8_e4m3fn)
                        value_cache = value_cache.view(torch.float8_e4m3fn)
                    k_sc = layer._k_scale_float
                    v_sc = layer._v_scale_float
                if num_tokens_stock < int(output.shape[0]):
                    output[num_tokens_stock:].zero_()
                qsa_ops.qsa_sparse_paged_attention(
                    query[:num_tokens_stock],
                    key_cache,
                    value_cache,
                    layer._kaillm_mtp_decode_topk_buf[:num_tokens_stock],
                    attn_metadata.block_table,
                    token_to_req[:num_tokens_stock],
                    False,
                    output[:num_tokens_stock],
                    k_scale=k_sc,
                    v_scale=v_sc,
                    output_gate=output_gate[:num_tokens_stock],
                )
                return output
            if (
                allow_blk_prefill
                and fresh_grouped is not None
                and paged_lpos is not None
                and num_tokens_stock > 0
                and int(fresh_grouped[8]) == num_tokens_stock
                and output_scale is None
                and output_block_scale is None
                and query.dtype == torch.bfloat16
                and self.kv_cache_dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3")
            ):
                key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
                k_sc = v_sc = None
                if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                    if current_platform.has_device_capability(89):
                        key_cache = key_cache.view(torch.float8_e4m3fn)
                        value_cache = value_cache.view(torch.float8_e4m3fn)
                        k_sc = layer._k_scale_float
                        v_sc = layer._v_scale_float
                if key_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn):
                    (
                        sub_lo,
                        sub_hi,
                        _sub_rb,
                        sub_vis_lo,
                        sub_parent,
                        grp_blocks,
                        tail_rows,
                        cr_val,
                        _n_pre_rows,
                    ) = fresh_grouped
                    output.zero_()
                    sub_req = token_to_req[:num_tokens_stock].index_select(0, sub_lo.long()).to(torch.int32)
                    qsa_paged_grouped_prefill(
                        query[:num_tokens_stock],
                        key_cache,
                        value_cache,
                        attn_metadata.block_table,
                        sub_lo,
                        sub_hi,
                        sub_req,
                        paged_lpos,
                        sub_vis_lo,
                        sub_parent,
                        grp_blocks,
                        output=output[:num_tokens_stock],
                        output_gate=output_gate[:num_tokens_stock],
                        k_scale=k_sc,
                        v_scale=v_sc,
                        compress_ratio=cr_val,
                    )
                    if int(tail_rows.numel()) > 0:
                        t_idx = tail_rows.long()
                        tail_out = torch.empty(
                            (int(t_idx.numel()), output.shape[1], output.shape[2]),
                            dtype=output.dtype,
                            device=output.device,
                        )
                        qsa_ops.qsa_sparse_paged_attention(
                            query[:num_tokens_stock].index_select(0, t_idx),
                            key_cache,
                            value_cache,
                            layer.topk_indices_buffer[:num_tokens_stock].index_select(0, t_idx),
                            attn_metadata.block_table,
                            token_to_req[:num_tokens_stock].index_select(0, t_idx),
                            True,
                            tail_out,
                            k_scale=k_sc,
                            v_scale=v_sc,
                            output_gate=output_gate[:num_tokens_stock].index_select(0, t_idx),
                        )
                        output[:num_tokens_stock].index_copy_(0, t_idx, tail_out)
                    return output
            return orig_forward_qsa(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                token_to_req,
                use_prefill_config,
                output_gate,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
            )
        key_is_none = key is None
        del key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("QSA KV quant does not support fused output quantization")
        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens == 0:
            output.zero_()
            return output
        if num_tokens < int(output.shape[0]):
            output[num_tokens:].zero_()
        if (
            fresh_data is not None
            and fresh_data[0] is layer
            and int(fresh_data[1]) + int(fresh_data[2].shape[0]) == num_tokens
        ):
            _, fresh_start_tok, fresh_k, fresh_v, req_bases = fresh_data
            n_fresh = int(fresh_k.shape[0])
            # Leading decode / non-fresh tail rows (mixed B=2..8 batch) keep shadow-protected quant attn.
            if fresh_start_tok > 0:
                qsa_kv_quant_attention(
                    query[:fresh_start_tok],
                    kv_cache,
                    layer.topk_indices_buffer[:fresh_start_tok],
                    attn_metadata.block_table,
                    token_to_req[:fresh_start_tok],
                    fresh_start_tok > 64,
                    state,
                    output=output[:fresh_start_tok],
                    output_gate=output_gate[:fresh_start_tok],
                    query_pre_rotated=bool(
                        getattr(layer, "_kaillm_qsa_query_pre_rotated", False) and key_is_none
                    ),
                )
            q_fr = query[fresh_start_tok:num_tokens]
            o_fr = output[fresh_start_tok:num_tokens]
            g_fr = output_gate[fresh_start_tok:num_tokens]
            used_grp = False
            if fresh_grouped is not None:
                (
                    sub_lo,
                    sub_hi,
                    sub_rb,
                    sub_vis_lo,
                    sub_parent,
                    grp_blocks,
                    tail_rows,
                    cr_val,
                    n_pre_rows,
                ) = fresh_grouped
                num_dec_tok = num_tokens - int(n_pre_rows)
                fresh_rel = fresh_start_tok - num_dec_tok
                if fresh_rel >= 0:
                    if fresh_rel == 0:
                        f_sub_lo, f_sub_hi, f_sub_rb = sub_lo, sub_hi, sub_rb
                        f_sub_vlo, f_sub_par = sub_vis_lo, sub_parent
                        f_tail = tail_rows
                    else:
                        m_sub = sub_lo >= fresh_rel
                        f_sub_lo = sub_lo[m_sub] - fresh_rel
                        f_sub_hi = sub_hi[m_sub] - fresh_rel
                        f_sub_rb = sub_rb[m_sub] - fresh_rel
                        f_sub_vlo = sub_vis_lo[m_sub]
                        f_sub_par = sub_parent[m_sub]
                        f_tail = tail_rows[tail_rows >= fresh_rel] - fresh_rel
                    if int(f_sub_lo.numel()) > 0:
                        qsa_bf16_grouped_fresh_prefill(
                            q_fr,
                            fresh_k,
                            fresh_v,
                            f_sub_lo,
                            f_sub_hi,
                            f_sub_rb,
                            f_sub_vlo,
                            f_sub_par,
                            grp_blocks,
                            output=o_fr,
                            output_gate=g_fr,
                            compress_ratio=cr_val,
                        )
                        if int(f_tail.numel()) > 0:
                            qsa_bf16_exact_fresh_prefill(
                                q_fr,
                                fresh_k,
                                fresh_v,
                                layer.topk_indices_buffer[fresh_start_tok:num_tokens],
                                f_tail,
                                token_to_req[fresh_start_tok:num_tokens],
                                req_bases,
                                output=o_fr,
                                output_gate=g_fr,
                            )
                        used_grp = True
            if not used_grp:
                all_rows = torch.arange(n_fresh, dtype=torch.int32, device=query.device)
                qsa_bf16_exact_fresh_prefill(
                    q_fr,
                    fresh_k,
                    fresh_v,
                    layer.topk_indices_buffer[fresh_start_tok:num_tokens],
                    all_rows,
                    token_to_req[fresh_start_tok:num_tokens],
                    req_bases,
                    output=o_fr,
                    output_gate=g_fr,
                )
            return output
        active_topk_buf = (
            layer._kaillm_mtp_decode_topk_buf[:num_tokens]
            if use_mtp_decode_buf
            else layer.topk_indices_buffer[:num_tokens]
        )
        qsa_kv_quant_attention(
            query[:num_tokens],
            kv_cache,
            active_topk_buf,
            attn_metadata.block_table,
            token_to_req[:num_tokens],
            use_prefill_config,
            state,
            output=output[:num_tokens],
            output_gate=output_gate[:num_tokens],
            query_pre_rotated=bool(
                getattr(layer, "_kaillm_qsa_query_pre_rotated", False) and key_is_none
            ),
        )
        return output

    impl_cls.do_kv_cache_update = do_kv_cache_update_quant
    impl_cls.forward_qsa = forward_qsa_quant

    # 5. Warmup hook: warm EVERY active stock (BF16/FP8) and custom-packed QSA KV mode
    # before CUDA graph capture (upstream qwen4_exp_qsa_warmup only probes the first QSA layer).
    orig_warmup_qsa = qsa_ops.warmup_qsa_sparse_paged_attention

    def _extract_warm_kw(states: list[object]) -> dict[str, object]:
        warm_kw: dict[str, object] = {}
        pre_rot_set: set[bool] = set()
        for st in states:
            attn_ref = getattr(st, "_kaillm_qsa_attn", None)
            if attn_ref is not None:
                pre_rot_set.add(bool(getattr(attn_ref, "_kaillm_qsa_query_pre_rotated", False)))
            if warm_kw:
                continue
            idx_ref = getattr(attn_ref, "indexer", None) if attn_ref is not None else None
            if idx_ref is None:
                continue
            warm_kw["index_n_heads"] = int(getattr(idx_ref, "index_n_heads", 8))
            warm_kw["index_head_dim"] = int(getattr(idx_ref, "index_head_dim", 128))
            warm_kw["compress_ratio"] = int(getattr(idx_ref, "compress_ratio", 4))
            rot = getattr(idx_ref, "rotary_emb", None)
            warm_kw["mrope_section"] = getattr(rot, "mrope_section", None)
            raw_c = getattr(idx_ref, "raw_key_cache", None)
            comp_c = getattr(idx_ref, "compressed_key_cache", None)
            raw_t = getattr(raw_c, "kv_cache", None) if raw_c is not None else None
            comp_t = getattr(comp_c, "kv_cache", None) if comp_c is not None else None
            if torch.is_tensor(raw_t) and raw_t.ndim >= 2 and raw_t.numel() > 0:
                warm_kw["state_ring_size"] = int(raw_t.shape[1])
                warm_kw["state_row_width"] = int(raw_t.shape[-1])
            if torch.is_tensor(comp_t) and comp_t.ndim >= 2 and comp_t.numel() > 0:
                warm_kw["comp_page_size"] = int(comp_t.shape[1])
                warm_kw["indexer_dtype"] = comp_t.dtype
            if raw_c is not None and getattr(raw_c, "rope_position_cache", None) is not None:
                warm_kw["rope_pos_offset"] = getattr(raw_c, "rope_position_offset", None)
        if pre_rot_set:
            # Always warm QUERY_PRE_ROTATED=False too: mixed chunked prefill+decode steps
            # can fall back to unfused prepare (`key_is_none=False`), flipping pre-rotation off.
            pre_rot_set.add(False)
            warm_kw["pre_rotate_modes"] = tuple(sorted(pre_rot_set, reverse=True))
        return warm_kw

    def _collect_selection_widths(attn_refs: list[object], default_width: int) -> list[int]:
        widths: set[int] = set()
        mtp_idx_share = (
            os.environ.get("KAILLM_QWEN4_MTP_INDEX_SHARE", "1").strip().lower()
            not in ("0", "off", "false", "no")
        )
        for attn_ref in attn_refs:
            idx_ref = getattr(attn_ref, "indexer", None)
            if idx_ref is None:
                continue
            w = getattr(idx_ref, "output_width", None)
            if not (isinstance(w, int) and w > 0):
                tk = getattr(idx_ref, "token_topk", None)
                cr_w = int(getattr(idx_ref, "compress_ratio", 4) or 4)
                if isinstance(tk, int) and tk > 0:
                    w = tk + cr_w - 1
            if isinstance(w, int) and w > 0:
                widths.add(w)
                if mtp_idx_share and (
                    getattr(attn_ref, "_kaillm_mtp_decode_topk_buf", None) is not None
                    or _is_mtp_prefix(str(getattr(attn_ref, "layer_name", "") or ""))
                ):
                    widths.add(w + MTP_TOPK_EXTRA_SLOTS)
        return sorted(widths) if widths else [int(default_width)]

    @wraps(orig_warmup_qsa)
    def warmup_qsa_quant(kv_cache, block_table, *, num_query_heads, selection_width):
        dev = kv_cache.device
        results: list[object] = []
        ran_any = False

        # Warm each distinct (stock mode, selection_width) pair (e.g. target vs MTP QSA budgets).
        for _stock_mode, attns in _ACTIVE_STOCK_QSA_ATTNS.items():
            stock_kv = None
            live_attns = []
            for attn_ref in reversed(attns):
                cand = getattr(attn_ref, "kv_cache", None)
                if torch.is_tensor(cand) and cand.numel() > 0 and cand.device == dev:
                    live_attns.append(attn_ref)
                    if stock_kv is None:
                        stock_kv = cand
            if stock_kv is not None:
                for sw in _collect_selection_widths(live_attns, selection_width):
                    res = orig_warmup_qsa(
                        stock_kv,
                        block_table,
                        num_query_heads=num_query_heads,
                        selection_width=sw,
                    )
                    if res:
                        results.extend(res)
                # Warm block-shared paged prefill + scatter kernel for stock BF16/FP8 QSA too!
                try:
                    ref_attn = live_attns[0]
                    hd = int(getattr(ref_attn, "head_dim", 256))
                    cr_w = int(getattr(getattr(ref_attn, "indexer", None), "compress_ratio", 4))
                    kc_w, vc_w = stock_kv.transpose(1, 2).split(hd, dim=-1)
                    if getattr(ref_attn, "kv_cache_dtype", "auto") in ("fp8", "fp8_e4m3") and current_platform.has_device_capability(89):
                        kc_w = kc_w.view(torch.float8_e4m3fn)
                        vc_w = vc_w.view(torch.float8_e4m3fn)
                    if kc_w.dtype in (torch.bfloat16, torch.float8_e4m3fn):
                        q_w = torch.zeros((1, num_query_heads, hd), dtype=torch.bfloat16, device=dev)
                        g_w = torch.zeros_like(q_w)
                        o_w = torch.empty_like(q_w)
                        z1 = torch.zeros((1,), dtype=torch.int32, device=dev)
                        o1 = torch.ones((1,), dtype=torch.int32, device=dev)
                        blk_topk_w = max(1, (selection_width - max(0, cr_w - 1)) // max(1, cr_w))
                        k_far_w = max(4, blk_topk_w - 4)
                        gb1 = torch.full((1, k_far_w), -1, dtype=torch.int32, device=dev)
                        qsa_paged_grouped_prefill(
                            q_w, kc_w, vc_w, block_table, z1, o1, z1, z1, z1, z1, gb1,
                            output=o_w, output_gate=g_w, compress_ratio=cr_w,
                        )
                        bi_w = torch.full((1, blk_topk_w), -1, dtype=torch.int32, device=dev)
                        qsa_scatter_grouped_blocks(z1, z1, z1, z1, gb1, bi_w, bi_w, blk_topk_w)
                        # Warm stock main-only prepare for MTP index-share (zero mid-run JIT!).
                        idx_ref0 = getattr(ref_attn, "indexer", None)
                        rot0 = getattr(idx_ref0, "rotary_emb", None) if idx_ref0 is not None else None
                        cs0 = getattr(rot0, "cos_sin_cache", None) if rot0 is not None else None
                        if torch.is_tensor(cs0) and cs0.device == dev:
                            hkv_w = int(kc_w.shape[2])
                            qkv_w = torch.zeros((1, (2 * num_query_heads + 2 * hkv_w) * hd), dtype=torch.bfloat16, device=dev)
                            nw_w = torch.zeros((hd,), dtype=torch.bfloat16, device=dev)
                            pos_w = torch.zeros((1,), dtype=torch.int64, device=dev)
                            sm_w = torch.full((1,), -1, dtype=torch.int64, device=dev)
                            stock_main_kv = stock_kv.transpose(1, 2)
                            if getattr(ref_attn, "kv_cache_dtype", "auto") in ("fp8", "fp8_e4m3") and current_platform.has_device_capability(89):
                                stock_main_kv = stock_main_kv.view(torch.float8_e4m3fn)
                            qsa_prepare_main_only_stock(
                                pos_w, cs0, qkv_w, nw_w, nw_w, 1e-6, stock_main_kv, sm_w,
                                mrope_section=getattr(rot0, "mrope_section", None),
                            )
                except Exception as exc:
                    logger.warning("qsa_paged_grouped_prefill warmup skipped: %s", exc)
                ran_any = True

        # Warm each distinct custom-packed (mode, slot_bytes, shadow_cfg, selection_width) bucket so
        # differing target/MTP/edge QSA budgets or shadow configs never trigger mid-batch Triton JIT.
        for (_mode, sb), states in _ACTIVE_QSA_KV_STATES.items():
            if not states:
                continue
            live_states = []
            bucket_kv = None
            for st in states:
                attn_ref = getattr(st, "_kaillm_qsa_attn", None)
                cand = getattr(attn_ref, "kv_cache", None) if attn_ref is not None else None
                if (
                    torch.is_tensor(cand)
                    and cand.numel() > 0
                    and cand.device == dev
                    and cand.dtype == torch.uint8
                    and int(cand.shape[-1]) == sb
                ):
                    live_states.append(st)
                    if bucket_kv is None:
                        bucket_kv = cand
            if bucket_kv is None:
                if kv_cache.dtype == torch.uint8 and int(kv_cache.shape[-1]) == sb:
                    bucket_kv = kv_cache
                    live_states = states
                else:
                    continue
            shadow_groups: dict[tuple[int, int], list[object]] = {}
            for st in live_states:
                st_cfg = getattr(st, "config", None)
                skey = (
                    int(getattr(st_cfg, "sink_tokens", 0) or 0),
                    int(getattr(st_cfg, "recent_tokens", 0) or 0),
                )
                shadow_groups.setdefault(skey, []).append(st)
            for grp_states in shadow_groups.values():
                warm_kw = _extract_warm_kw(grp_states)
                bucket_attns = [
                    getattr(st, "_kaillm_qsa_attn", None)
                    for st in grp_states
                    if getattr(st, "_kaillm_qsa_attn", None) is not None
                ]
                for sw in _collect_selection_widths(bucket_attns, selection_width):
                    res = warmup_qsa_kv_quant(
                        bucket_kv,
                        block_table,
                        grp_states,
                        num_query_heads=num_query_heads,
                        selection_width=sw,
                        **warm_kw,
                    )
                    if res:
                        results.extend(res)
            ran_any = True

        if ran_any:
            return tuple(results)
        return orig_warmup_qsa(
            kv_cache,
            block_table,
            num_query_heads=num_query_heads,
            selection_width=selection_width,
        )

    qsa_ops.warmup_qsa_sparse_paged_attention = warmup_qsa_quant
    qsa_mod._kaillm_kv_quant_patched = True


class _UnpermEmbeddingWrapper(torch.nn.Module):
    """Un-permute shared target embeddings for standalone drafters (e.g. DFlash2).

    Wraps `target.embed_tokens` WITHOUT mutating target weights, applying
    `inv_perm` BEFORE DFlash2's `mask_embedding` substitution and
    `input_embedding_scale`. CUDA-graph and `torch.compile` safe.
    """

    def __init__(self, embed_tokens: torch.nn.Module, inv_perm: torch.Tensor) -> None:
        super().__init__()
        self.embed_tokens = embed_tokens
        self.register_buffer("inv_perm", inv_perm, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.embed_tokens(input_ids)
        inv_p = self.inv_perm
        if inv_p.device != out.device:
            inv_p = inv_p.to(out.device)
        return out.index_select(-1, inv_p)


def _resolve_module_device(mod: torch.nn.Module | None) -> torch.device | None:
    if mod is None or not hasattr(mod, "parameters"):
        return None
    for p in mod.parameters():
        if p.device.type != "meta":
            return p.device
    if hasattr(mod, "buffers"):
        for b in mod.buffers():
            if b.device.type != "meta":
                return b.device
    return None


def _get_qwen4_inner_model(model: torch.nn.Module) -> torch.nn.Module:
    parent = model.get_language_model() if hasattr(model, "get_language_model") else model
    return getattr(parent, "model", parent)


def _is_qwen4_exp_target(target_model: torch.nn.Module, vllm_config) -> bool:
    for obj in (target_model, _get_qwen4_inner_model(target_model)):
        if "qwen4exp" in type(obj).__name__.lower():
            return True
    tcfg = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    mtype = str(getattr(tcfg, "model_type", "") or "").lower()
    return mtype in ("qwen4_exp", "qwen4_exp_text")


def _wrap_hc_aux_tap(hc_mod: torch.nn.Module | None, model_ref: torch.nn.Module, tap_idx: int) -> None:
    """Idempotently hook a HyperConnection mixer to record `attn_in_next` aux hidden states."""
    if hc_mod is None or getattr(hc_mod, "_kaillm_aux_tap_wrapped", False):
        return

    def _capture_block_input(block_input: torch.Tensor) -> None:
        taps = getattr(model_ref, "_kaillm_aux_taps", None)
        if taps is None:
            return
        aux_layers = getattr(model_ref, "aux_hidden_state_layers", ())
        if tap_idx not in aux_layers:
            return
        inv_perm = getattr(model_ref, "_kaillm_dflash_inv_perm", None)
        if inv_perm is not None:
            if inv_perm.device != block_input.device:
                inv_perm = inv_perm.to(block_input.device)
                model_ref._kaillm_dflash_inv_perm = inv_perm
            taps[tap_idx] = block_input.index_select(-1, inv_perm)
        else:
            taps[tap_idx] = block_input.clone()

    orig_cam = getattr(hc_mod, "combine_and_mix", None)
    if orig_cam is not None:
        @wraps(orig_cam)
        def _cam_with_tap(*args, **kwargs):
            out_hs, block_input, injection = orig_cam(*args, **kwargs)
            _capture_block_input(block_input)
            return out_hs, block_input, injection

        hc_mod.combine_and_mix = _cam_with_tap

    orig_mix = getattr(hc_mod, "mix", None)
    if orig_mix is not None:
        @wraps(orig_mix)
        def _mix_with_tap(*args, **kwargs):
            out_hs, block_input, injection = orig_mix(*args, **kwargs)
            _capture_block_input(block_input)
            return out_hs, block_input, injection

        hc_mod.mix = _mix_with_tap

    hc_mod._kaillm_aux_tap_wrapped = True


_DFLASH_LAYER_WEIGHT_RE = re.compile(r"^(model\.)?layers\.(\d+)\.(.*)$")
_DFLASH_CASCADE_PREP_CTX = threading.local()


def _resolve_dflash_cascade_config(total_k: int) -> tuple[int, int] | None:
    """Resolve `(step_k, num_blocks)` for Cascaded Multi-Block DFlash2 (`#504` Task 2).

    Runs DFlash2-W4A16 at its exact trained `block_size` (e.g. `8` -> `step_k=7`) across
    `num_blocks = ceil(total_k / step_k)` cascaded blocks captured into ONE FULL CUDA GRAPH,
    feeding block `b`'s last drafted token (`d_{step_k * (b+1)}`) as block `b+1`'s anchor
    and reusing all prior draft KV slots (`[0 .. P + step_k*b - 1]`).
    100% speculator-only (zero target weight mod / zero target pruning).

    Controlled by:
      - `KAILLM_DFLASH_BLOCK_SIZE` / `KAILLM_QWEN4_DFLASH_BLOCK_SIZE` (e.g. `8` -> `step_k=7`)
      - or `KAILLM_DFLASH_CASCADE_BLOCKS` / `KAILLM_DFLASH_NUM_BLOCKS` (e.g. `2`, `3`, `4`)
    Returns `None` when disabled or when `total_k <= step_k` (single block).
    """
    k_tot = int(total_k)
    if k_tot <= 1:
        return None
    raw_bs = (
        os.environ.get("KAILLM_DFLASH_BLOCK_SIZE", "").strip()
        or os.environ.get("KAILLM_QWEN4_DFLASH_BLOCK_SIZE", "").strip()
    )
    if raw_bs:
        bs = int(raw_bs)
        if bs <= 1:
            return None
        step_k = bs - 1
        if step_k >= k_tot:
            return None
        num_blocks = (k_tot + step_k - 1) // step_k
        return (step_k, num_blocks) if num_blocks >= 2 else None

    raw_nb = (
        os.environ.get("KAILLM_DFLASH_CASCADE_BLOCKS", "").strip()
        or os.environ.get("KAILLM_DFLASH_NUM_BLOCKS", "").strip()
        or os.environ.get("KAILLM_QWEN4_DFLASH_CASCADE_BLOCKS", "").strip()
    )
    if not raw_nb:
        return None
    n_blk = int(raw_nb)
    if n_blk < 2:
        return None
    step_k = max(1, (k_tot + n_blk - 1) // n_blk)
    if step_k >= k_tot:
        return None
    num_blocks = (k_tot + step_k - 1) // step_k
    return (step_k, num_blocks) if num_blocks >= 2 else None


def _resolve_dflash_kept_layers(total_layers: int) -> tuple[int, ...] | None:
    """Resolve speculator-only kept layer indices for DFlash / DFlash2 (`#493` Breakthrough B).

    100% speculator-only (NEVER touches target model layers). Controlled by:
      - `KAILLM_DFLASH_KEEP_LAYERS` / `KAILLM_QWEN4_DFLASH_KEEP_LAYERS`: explicit comma-separated
        0-based layer indices to keep (e.g. `"0,1,4"` or `"0,2,4"`).
      - `KAILLM_DFLASH_MAX_LAYERS` / `KAILLM_QWEN4_DFLASH_MAX_LAYERS`: keep `N` layers
        (`1 <= N < total_layers`), selected via `KAILLM_DFLASH_LAYER_SELECT`:
          - `"edges"` (default): `[0, ..., N-2, total_layers-1]` (preserves input + output layers)
          - `"prefix"`: `[0, ..., N-1]`
          - `"even"` / `"strided"`: evenly spaced indices including `0` and `total_layers-1`
    Returns `None` when all layers are kept.
    """
    n_tot = int(total_layers)
    if n_tot <= 1:
        return None
    raw_keep = (
        os.environ.get("KAILLM_DFLASH_KEEP_LAYERS", "").strip()
        or os.environ.get("KAILLM_QWEN4_DFLASH_KEEP_LAYERS", "").strip()
    )
    if raw_keep:
        kept_list = sorted(
            {
                int(tok.strip())
                for tok in raw_keep.split(",")
                if tok.strip() and 0 <= int(tok.strip()) < n_tot
            }
        )
        if not kept_list or len(kept_list) >= n_tot:
            return None
        return tuple(kept_list)

    raw_max = (
        os.environ.get("KAILLM_DFLASH_MAX_LAYERS", "").strip()
        or os.environ.get("KAILLM_QWEN4_DFLASH_MAX_LAYERS", "").strip()
    )
    if not raw_max:
        return None
    max_n = int(raw_max)
    if max_n <= 0 or max_n >= n_tot:
        return None
    select_mode = (
        os.environ.get("KAILLM_DFLASH_LAYER_SELECT", "").strip()
        or os.environ.get("KAILLM_QWEN4_DFLASH_LAYER_SELECT", "edges").strip()
    ).lower()
    if max_n == 1:
        return (0,) if select_mode == "prefix" else (n_tot - 1,)
    if select_mode == "prefix":
        return tuple(range(max_n))
    if select_mode in ("even", "strided"):
        idxs = [round(i * (n_tot - 1) / (max_n - 1)) for i in range(max_n)]
        kept_even = sorted(set(idxs))
        # Ensure exact cardinality max_n even on rounding collisions
        for cand in range(n_tot):
            if len(kept_even) >= max_n:
                break
            if cand not in kept_even:
                kept_even.append(cand)
        return tuple(sorted(kept_even[:max_n]))
    # Default "edges": keep [0 .. max_n-2] + [n_tot-1] (input-ingesting + norm/head-aligned final layer)
    return tuple(list(range(max_n - 1)) + [n_tot - 1])


def _remap_dflash_pruned_layer_weights(weights, orig_to_new: dict[int, int]):
    """Filter pruned DFlash decoder-layer weights and remap kept layer indices to `0..len-1`."""
    for name, tensor in weights:
        m = _DFLASH_LAYER_WEIGHT_RE.match(name)
        if m is not None:
            orig_idx = int(m.group(2))
            if orig_idx not in orig_to_new:
                continue
            prefix_part = m.group(1) or ""
            name = f"{prefix_part}layers.{orig_to_new[orig_idx]}.{m.group(3)}"
        yield name, tensor


def _patch_qwen4_dflash2() -> None:
    """Enable DFlash / DFlash2 speculative decoding on Qwen4Exp targets.

    Implements:
    1. Config validation in `Qwen4ExpForConditionalGenerationConfig.verify_and_update_config`
       to allow `method="dflash"`, auto-default `draft_load_config="auto"` on GGUF targets,
       and auto-default `spec_config.kv_cache_dtype="auto"` so custom target KV modes never
       leak into the DFlash2 drafter.
    2. Full `SupportsEagle3` protocol on BOTH `Qwen4ExpForCausalLM` and
       `Qwen4ExpForConditionalGeneration` with exact `attn_in_next` `[T, hidden_size]`
       single-stream aux hidden state tapping (`(20, 24, 28, 32, 36)` for `target_layer_ids
       = [19, 23, 27, 31, 35]`), decode-skip protection on tapped layers, and CUDA-graph
       safe `(sample_hidden_states, [aux...])` returns from `Qwen4ExpModel.forward`.
    3. `DFlashSpeculator.load_draft_model` hook: isolates draft `quant_config` from target
       GGUF/Humming `quant_config`, bridges `qwen4.residual_perm` (Chimachima ITQ) across
       aux taps + shared `embed_tokens` + shared `lm_head` WITHOUT mutating target weights,
       guards `CONF_GATE` so DFlash2 keeps its fp32 top-16 `draft_logits`, and supports
       optional speculator-only draft `lm_head` shortlisting/quantization via
       `KAILLM_QWEN4_DFLASH_LMHEAD_SHORTLIST` / `KAILLM_QWEN4_DFLASH_LMHEAD_QUANT`.
    """
    from vllm.config.load import LoadConfig
    from vllm.model_executor.models import config as model_cfg_mod
    from vllm.models.qwen4_exp.nvidia import model as model_mod

    # 1. Config verifier: allow method="dflash" + isolate draft load/KV configs on GGUF targets.
    q4_cfg_cls = getattr(model_cfg_mod, "Qwen4ExpForConditionalGenerationConfig", None)
    if q4_cfg_cls is not None and not getattr(q4_cfg_cls, "_kaillm_dflash2_patched", False):
        orig_verify = q4_cfg_cls.verify_and_update_config

        @staticmethod
        def verify_and_update_config_with_dflash(vllm_config) -> None:
            spec_config = getattr(vllm_config, "speculative_config", None)
            is_dflash = spec_config is not None and getattr(spec_config, "method", None) == "dflash"
            par_cfg = getattr(vllm_config, "parallel_config", None)
            pp_size = int(getattr(par_cfg, "pipeline_parallel_size", 1) or 1)
            text_cfg = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
            orig_ple = getattr(text_cfg, "ple_layer_ids", None) if text_cfg is not None else None
            bypass_pp_ple = bool(orig_ple) and pp_size > 1
            if bypass_pp_ple and (
                getattr(par_cfg, "enable_dbo", False)
                or int(getattr(par_cfg, "ubatch_size", 1) or 1) > 1
            ):
                raise NotImplementedError(
                    "Qwen4Exp PLE/QSA does not support dual-batch overlap or microbatching"
                )
            if is_dflash:
                # Run full upstream Qwen3.5 + Qwen4Exp validation while permitting "dflash" and PP>1 PLE.
                spec_config.method = "ngram_gpu"
                if bypass_pp_ple:
                    text_cfg.ple_layer_ids = []
                try:
                    orig_verify(vllm_config)
                finally:
                    spec_config.method = "dflash"
                    if bypass_pp_ple:
                        text_cfg.ple_layer_ids = orig_ple
                load_cfg = getattr(vllm_config, "load_config", None)
                load_fmt = str(getattr(load_cfg, "load_format", "") or "").lower()
                if getattr(spec_config, "draft_load_config", None) is None and "gguf" in load_fmt:
                    spec_config.draft_load_config = LoadConfig(load_format="auto")
                if getattr(spec_config, "kv_cache_dtype", None) is None:
                    spec_config.kv_cache_dtype = "auto"
                return
            if bypass_pp_ple:
                text_cfg.ple_layer_ids = []
                try:
                    orig_verify(vllm_config)
                finally:
                    text_cfg.ple_layer_ids = orig_ple
                return
            orig_verify(vllm_config)

        q4_cfg_cls.verify_and_update_config = verify_and_update_config_with_dflash
        q4_cfg_cls._kaillm_dflash2_patched = True

    # 2. SupportsEagle3 + attn_in_next aux hidden state taps on Qwen4ExpModel + wrappers.
    if not getattr(model_mod, "_kaillm_dflash2_patched", False):

        # Enable vLLM Eagle3/DFlash aux hidden state relay across PP ranks.
        model_mod.Qwen4ExpModel.supports_aux_hidden_states_over_pp = True
        model_mod.Qwen4ExpModel.AUX_HIDDEN_STATE_KEY = "aux_hidden_states_"
        model_mod.Qwen4ExpModel._aux_slot_base_cached = 0
        model_mod.Qwen4ExpModel._aux_upstream_total_cached = 0

        def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
            inner = _get_qwen4_inner_model(self)
            layers_tuple = tuple(int(x) for x in layers)
            inner.aux_hidden_state_layers = layers_tuple
            mod_layers = getattr(inner, "layers", ())
            for lyr in mod_layers:
                if hasattr(lyr, "_kaillm_aux_tap_protected"):
                    lyr._kaillm_aux_tap_protected = False
            n_layers = len(mod_layers)
            start_layer = int(getattr(inner, "start_layer", 0) or 0)
            end_layer = int(getattr(inner, "end_layer", n_layers) or n_layers)
            # Track how many requested aux taps live on earlier PP stages (strictly < start_layer)
            # so vLLM's reserve_aux_intermediate_tensor_slots / relay protocol matches exact slots.
            upstream_count = sum(1 for x in layers_tuple if x < start_layer)
            inner._aux_slot_base_cached = upstream_count
            inner._aux_upstream_total_cached = upstream_count
            local_taps: list[int] = []
            for idx in layers_tuple:
                if start_layer <= idx < end_layer and 0 <= idx < n_layers:
                    lyr = mod_layers[idx]
                    hc_mod = getattr(lyr, "attn_hyper_connection", None)
                    if hc_mod is not None:
                        lyr._kaillm_aux_tap_protected = True
                        _wrap_hc_aux_tap(hc_mod, inner, idx)
                        local_taps.append(idx)
                elif idx == n_layers:
                    mixer = getattr(inner, "hyper_connection_mixer", None)
                    if mixer is not None:
                        _wrap_hc_aux_tap(mixer, inner, idx)
                        local_taps.append(idx)
            inner._kaillm_local_aux_layers = tuple(local_taps)
            # Eagerly resolve & move qwen4.residual_perm inv_perm to target device BEFORE capture.
            vcfg = getattr(inner, "_kaillm_vllm_config", None) or getattr(self, "_kaillm_vllm_config", None)
            if vcfg is not None and layers_tuple:
                tcfg = getattr(getattr(vcfg, "model_config", None), "hf_text_config", None)
                hsize = int(getattr(tcfg, "hidden_size", 0) or 0)
                hc = int(getattr(tcfg, "hc_count", 4) or 4)
                _, inv_perm, _ = _load_qwen4_residual_perm_tensors(vcfg, hsize, hc)
                if inv_perm is not None:
                    dev = _resolve_module_device(inner)
                    if dev is not None and inv_perm.device != dev:
                        inv_perm = inv_perm.to(dev)
                    inner._kaillm_dflash_inv_perm = inv_perm
            logger.info(
                "Qwen4Exp DFlash aux hidden state taps armed: all=%s local=%s upstream=%d (attn_in_next).",
                layers_tuple,
                tuple(local_taps),
                upstream_count,
            )

        def _get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
            inner = _get_qwen4_inner_model(self)
            num_layers = len(getattr(inner, "layers", ()))
            return (2, num_layers // 2, max(0, num_layers - 3))

        for cls_name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"):
            cls = getattr(model_mod, cls_name, None)
            if cls is None:
                continue
            if not hasattr(cls, "has_own_lm_head"):
                cls.has_own_lm_head = False
            if not hasattr(cls, "has_own_embed_tokens"):
                cls.has_own_embed_tokens = False
            cls.supports_eagle3 = True
            cls.set_aux_hidden_state_layers = _set_aux_hidden_state_layers
            cls.get_eagle3_default_aux_hidden_state_layers = _get_eagle3_default_aux_hidden_state_layers

        orig_q4_forward = getattr(model_mod.Qwen4ExpModel, "forward", None)
        if orig_q4_forward is not None:
            @wraps(orig_q4_forward)
            def _q4_forward_with_aux_taps(self, *args, **kwargs):
                aux_layers = getattr(self, "aux_hidden_state_layers", ())
                if not aux_layers:
                    return orig_q4_forward(self, *args, **kwargs)
                taps: dict[int, torch.Tensor] = {}
                self._kaillm_aux_taps = taps
                try:
                    out = orig_q4_forward(self, *args, **kwargs)
                finally:
                    self._kaillm_aux_taps = None
                # Collect any aux hidden states relayed from earlier PP stages.
                inter = kwargs.get("intermediate_tensors")
                if inter is None and len(args) >= 3:
                    inter = args[2]
                upstream_total = int(getattr(self, "_aux_upstream_total_cached", 0) or 0)
                aux_key = getattr(self, "AUX_HIDDEN_STATE_KEY", "aux_hidden_states_")
                local_layers = tuple(getattr(self, "_kaillm_local_aux_layers", aux_layers))
                remote_taps: list[torch.Tensor] = []
                if upstream_total > 0 and inter is not None:
                    inter_map = getattr(inter, "tensors", inter)
                    for slot_i in range(upstream_total):
                        k = f"{aux_key}{slot_i}"
                        if k not in inter_map:
                            raise RuntimeError(
                                f"Missing {k} in Qwen4Exp PP intermediate tensors: {sorted(inter_map)}"
                            )
                        remote_taps.append(inter_map[k])
                local_ordered = [taps[idx] for idx in local_layers if idx in taps]
                if isinstance(out, torch.Tensor):
                    combined = remote_taps + local_ordered
                    if len(combined) != len(aux_layers):
                        missing = [idx for idx in local_layers if idx not in taps]
                        raise RuntimeError(
                            f"Qwen4Exp DFlash aux hidden state tap missing layers {missing} "
                            f"(requested {aux_layers}, remote={len(remote_taps)}, local={sorted(taps)})."
                        )
                    return out, combined
                # Non-last PP stage: pack relayed + locally captured aux taps into IntermediateTensors.
                if hasattr(out, "tensors") and isinstance(out.tensors, dict):
                    for slot_i, t in enumerate(remote_taps):
                        out.tensors[f"{aux_key}{slot_i}"] = t
                    base = int(getattr(self, "_aux_slot_base_cached", 0) or 0)
                    for off_i, t in enumerate(local_ordered):
                        out.tensors[f"{aux_key}{base + off_i}"] = t
                return out

            model_mod.Qwen4ExpModel.forward = _q4_forward_with_aux_taps

        model_mod._kaillm_dflash2_patched = True

    # 3. DFlash2 CandidateSampler.sample: pure greedy bigram walk (and skip unused
    # `_cache_draft_logits`) under `KAILLM_T2_LOSSY_ACCEPT_ALL=1` (`TRUST_GREEDY=1` default).
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as df2_spec_mod
    except ImportError:
        df2_spec_mod = None
    cs_cls = getattr(df2_spec_mod, "CandidateSampler", None) if df2_spec_mod is not None else None
    if cs_cls is not None and not getattr(cs_cls, "_kaillm_trust_greedy_patched", False):
        orig_cs_sample = cs_cls.sample

        @wraps(orig_cs_sample)
        def _cs_sample_with_trust_greedy(
            self,
            candidate_ids,
            scores,
            num_reqs,
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            draft_logits,
            use_fp64,
        ):
            raw_drp = os.environ.get("KAILLM_QWEN4_DFLASH_REPEAT_PENALTY", "0").strip()
            dflash_rpen = float(raw_drp) if raw_drp else 0.0
            if (
                dflash_rpen > 0.0
                and candidate_ids.ndim == 3
                and scores.ndim == 4
                and candidate_ids.shape[1] > 1
            ):
                same_tok = candidate_ids[:, :-1, :, None] == candidate_ids[:, 1:, None, :]
                if candidate_ids.shape[1] > 2:
                    same2 = candidate_ids[:, :-2, 0:1, None] == candidate_ids[:, 2:, None, :]
                    same_tok[:, 1:] = same_tok[:, 1:] | same2
                if candidate_ids.shape[1] > 3:
                    same3 = candidate_ids[:, :-3, 0:1, None] == candidate_ids[:, 3:, None, :]
                    same_tok[:, 2:] = same_tok[:, 2:] | same3
                scores = scores.clone()
                scores[:, 1:] = scores[:, 1:] - same_tok.to(scores.dtype) * dflash_rpen
            trust_all = os.environ.get("KAILLM_T2_LOSSY_ACCEPT_ALL", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            exact_per = int(os.environ.get("KAILLM_T2_SPEC_EXACT_PERIOD", "0") or "0")
            if trust_all and exact_per <= 0:
                raw_dg = os.environ.get("KAILLM_QWEN4_DFLASH_TRUST_GREEDY", "1").strip().lower()
                if raw_dg not in ("0", "false", "no", "off"):
                    return orig_cs_sample(
                        self,
                        candidate_ids,
                        scores,
                        num_reqs,
                        sample_pos,
                        idx_mapping,
                        temperature,
                        seeds,
                        draft_tokens,
                        None,
                        use_fp64,
                    )
                raw_dt = os.environ.get("KAILLM_QWEN4_DFLASH_TRUST_TEMP", "").strip()
                if raw_dt:
                    temperature = torch.clamp(temperature, max=max(0.0, float(raw_dt)))
            return orig_cs_sample(
                self,
                candidate_ids,
                scores,
                num_reqs,
                sample_pos,
                idx_mapping,
                temperature,
                seeds,
                draft_tokens,
                draft_logits,
                use_fp64,
            )

        cs_cls.sample = _cs_sample_with_trust_greedy
        cs_cls._kaillm_trust_greedy_patched = True

    # 3b. DFlash / DFlash2 speculator-only layer pruning (`KAILLM_DFLASH_MAX_LAYERS` / `KEEP_LAYERS`):
    # trims draft decoder layers BEFORE KV cache registration so pruned layers allocate zero KV
    # cache and zero context-KV projection work, and remaps kept checkpoint layer weights cleanly.
    try:
        from vllm.model_executor.models import qwen3_dflash as q3_df_mod
    except ImportError:
        q3_df_mod = None
    if q3_df_mod is not None and not getattr(q3_df_mod, "_kaillm_dflash_prune_patched", False):
        df_model_cls = getattr(q3_df_mod, "DFlashQwen3Model", None)
        df_causal_cls = getattr(q3_df_mod, "DFlashQwen3ForCausalLM", None)
        if df_model_cls is not None and df_causal_cls is not None:
            orig_df_model_init = df_model_cls.__init__
            orig_df_load_weights = df_causal_cls.load_weights
            orig_df_fc_size = getattr(q3_df_mod, "_get_dflash_fc_input_size", None)

            @wraps(orig_df_model_init)
            def _df_model_init_with_prune(self, *, vllm_config, start_layer_id=0, prefix=""):
                spec_cfg = getattr(vllm_config, "speculative_config", None)
                draft_mc = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
                hf_cfg = getattr(draft_mc, "hf_config", None) if draft_mc is not None else None
                orig_num_layers = int(getattr(hf_cfg, "num_hidden_layers", 0) or 0) if hf_cfg is not None else 0
                kept = _resolve_dflash_kept_layers(orig_num_layers) if orig_num_layers > 1 else None
                if kept is None or hf_cfg is None:
                    return orig_df_model_init(
                        self,
                        vllm_config=vllm_config,
                        start_layer_id=start_layer_id,
                        prefix=prefix,
                    )
                orig_layer_types = getattr(hf_cfg, "layer_types", None)
                hf_cfg.num_hidden_layers = len(kept)
                if orig_layer_types is not None and len(orig_layer_types) == orig_num_layers:
                    hf_cfg.layer_types = [orig_layer_types[i] for i in kept]

                def _fc_size_orig(vc):
                    sc = vc.speculative_config
                    assert sc is not None
                    cfg = sc.draft_model_config.hf_config
                    aux = q3_df_mod.get_eagle3_aux_layers_from_config(sc)
                    n_feat = len(aux) if aux else orig_num_layers
                    th = getattr(cfg, "target_hidden_size", None) or cfg.hidden_size
                    return int(th) * int(n_feat)

                if orig_df_fc_size is not None:
                    q3_df_mod._get_dflash_fc_input_size = _fc_size_orig
                orig_to_new = {orig_i: new_i for new_i, orig_i in enumerate(kept)}
                # Propagate any layer-indexed exclusion/ignore patterns from orig_idx -> new_idx
                # BEFORE `map_draft_quant_config` offsets them by `start_layer_id`.
                try:
                    draft_qc = q3_df_mod.get_draft_quant_config(vllm_config)
                    if draft_qc is not None:
                        for attr in ("ignore", "exclude_modules", "modules_to_not_convert"):
                            lst = getattr(draft_qc, attr, None)
                            if not isinstance(lst, list):
                                continue
                            for item in tuple(lst):
                                if not isinstance(item, str):
                                    continue
                                mapped = re.sub(
                                    r"(?<![A-Za-z0-9_.])layers\.(\d+)",
                                    lambda m: (
                                        f"layers.{orig_to_new[int(m.group(1))]}"
                                        if int(m.group(1)) in orig_to_new
                                        else m.group(0)
                                    ),
                                    item,
                                )
                                if mapped != item and mapped not in lst:
                                    lst.append(mapped)
                except Exception:
                    pass
                try:
                    orig_df_model_init(
                        self,
                        vllm_config=vllm_config,
                        start_layer_id=start_layer_id,
                        prefix=prefix,
                    )
                finally:
                    hf_cfg.num_hidden_layers = orig_num_layers
                    if orig_layer_types is not None:
                        hf_cfg.layer_types = orig_layer_types
                    if orig_df_fc_size is not None:
                        q3_df_mod._get_dflash_fc_input_size = orig_df_fc_size
                self._kaillm_dflash_kept_layers = kept
                logger.info(
                    "kaiLLM DFlash2 speculator layer pruning: %d -> %d layers (kept=%s)",
                    orig_num_layers,
                    len(kept),
                    list(kept),
                )

            @wraps(orig_df_load_weights)
            def _df_load_weights_with_prune(self, weights):
                kept = getattr(getattr(self, "model", None), "_kaillm_dflash_kept_layers", None)
                if kept is None:
                    return orig_df_load_weights(self, weights)
                orig_to_new = {orig_i: new_i for new_i, orig_i in enumerate(kept)}
                return orig_df_load_weights(self, _remap_dflash_pruned_layer_weights(weights, orig_to_new))

            df_model_cls.__init__ = _df_model_init_with_prune
            df_causal_cls.load_weights = _df_load_weights_with_prune
            q3_df_mod._kaillm_dflash_prune_patched = True

    # 3c. Cascaded Multi-Block DFlash2 (`KAILLM_DFLASH_BLOCK_SIZE=8` or `KAILLM_DFLASH_CASCADE_BLOCKS=2..4`):
    # keeps DFlashGroupedConv at exact trained `block_size = 1 + step_k` (8) and unrolls `num_blocks`
    # cascaded blocks inside ONE SINGLE FULL CUDA GRAPH with zero host-device syncs!
    try:
        from vllm.model_executor.models import qwen3_dflash2 as q3_df2_mod
    except ImportError:
        q3_df2_mod = None
    if q3_df2_mod is not None and not getattr(q3_df2_mod, "_kaillm_dflash_cascade_patched", False):
        df2_layer_cls = getattr(q3_df2_mod, "DFlash2Qwen3DecoderLayer", None)
        if df2_layer_cls is not None:
            orig_df2_layer_init = df2_layer_cls.__init__

            @wraps(orig_df2_layer_init)
            def _df2_layer_init_with_cascade(self, vllm_config, *args, **kwargs):
                spec_cfg = getattr(vllm_config, "speculative_config", None)
                orig_k = getattr(spec_cfg, "num_speculative_tokens", None) if spec_cfg is not None else None
                cascade = _resolve_dflash_cascade_config(orig_k) if isinstance(orig_k, int) else None
                if cascade is None or spec_cfg is None:
                    return orig_df2_layer_init(self, vllm_config, *args, **kwargs)
                step_k, _ = cascade
                spec_cfg.num_speculative_tokens = step_k
                try:
                    return orig_df2_layer_init(self, vllm_config, *args, **kwargs)
                finally:
                    spec_cfg.num_speculative_tokens = orig_k

            df2_layer_cls.__init__ = _df2_layer_init_with_cascade
            q3_df2_mod._kaillm_dflash_cascade_patched = True

    # 4. DFlashSpeculator.load_draft_model + Cascaded Multi-Block DFlash2 speculator hooks.
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator as df_spec_mod
    except ImportError:
        return

    spec_cls = getattr(df_spec_mod, "DFlashSpeculator", None)
    if spec_cls is None or getattr(spec_cls, "_kaillm_dflash2_patched", False):
        return

    # 4a. Cascaded Multi-Block DFlash2Speculator (__init__, _generate_draft) & DFlashSpeculator (propose)
    df2_spec_cls = getattr(df2_spec_mod, "DFlash2Speculator", None) if df2_spec_mod is not None else None
    if df2_spec_cls is not None and not getattr(df2_spec_cls, "_kaillm_cascade_patched", False):
        from .qsa_kv_quant import advance_dflash_cascade_block

        orig_df2_spec_init = df2_spec_cls.__init__
        orig_df2_gen_draft = df2_spec_cls._generate_draft
        orig_df_propose = spec_cls.propose
        orig_df_prepare_inputs = getattr(df_spec_mod, "prepare_dflash_inputs", None)
        orig_df_build_uniform = getattr(spec_cls, "_build_uniform_attn_metadata", None)

        @wraps(orig_df2_spec_init)
        def _df2_spec_init_with_cascade(self, vllm_config, device):
            orig_df2_spec_init(self, vllm_config, device)
            p_cfg = getattr(vllm_config, "parallel_config", None)
            pcp = int(getattr(p_cfg, "prefill_context_parallel_size", 1) or 1)
            dcp = int(getattr(p_cfg, "decode_context_parallel_size", 1) or 1)
            cascade = (
                _resolve_dflash_cascade_config(self.num_speculative_steps)
                if (pcp == 1 and dcp == 1)
                else None
            )
            if cascade is None:
                self._kaillm_cascade_num_blocks = 1
                self._kaillm_cascade_step_k = int(self.num_speculative_steps)
                return
            step_k, num_blocks = cascade
            total_k = int(self.num_speculative_steps)
            self._kaillm_cascade_step_k = step_k
            self._kaillm_cascade_num_blocks = num_blocks
            # Capture FULL CUDA graphs at exact trained block_size = 1 + step_k (e.g. 8)!
            self.num_query_per_req = 1 + step_k
            take_ks = tuple(min(step_k, total_k - b * step_k) for b in range(num_blocks))
            self._kaillm_cascade_take_ks = take_ks
            self._kaillm_cascade_samplers = [
                df2_spec_mod.CandidateSampler(self.max_num_reqs, tk, self.top_k, device)
                for tk in take_ks
            ]
            self._kaillm_cascade_blk_tokens = [
                torch.empty((self.max_num_reqs, tk), dtype=self.draft_tokens.dtype, device=device)
                for tk in take_ks
            ]
            logger.info(
                "kaiLLM DFlash2 cascaded multi-block enabled: K=%d -> %d blocks x block_size=%d "
                "(take_ks=%s, single FULL CUDA graph)",
                total_k,
                num_blocks,
                1 + step_k,
                list(take_ks),
            )

        @wraps(orig_df2_gen_draft)
        def _df2_gen_draft_cascaded(
            self,
            num_reqs: int,
            num_tokens_padded: int,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode=None,
        ):
            num_blocks = int(getattr(self, "_kaillm_cascade_num_blocks", 1))
            if num_blocks <= 1:
                if cudagraph_runtime_mode is None:
                    return orig_df2_gen_draft(
                        self,
                        num_reqs,
                        num_tokens_padded,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                    )
                return orig_df2_gen_draft(
                    self,
                    num_reqs,
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                )

            step_k = int(self._kaillm_cascade_step_k)
            take_ks = self._kaillm_cascade_take_ks
            samplers = self._kaillm_cascade_samplers
            blk_tok_bufs = self._kaillm_cascade_blk_tokens
            num_sample = num_reqs * step_k
            gids = getattr(self, "draft_kv_cache_group_ids", None)
            can_advance = (
                attn_metadata is not None
                and slot_mappings is not None
                and bool(gids)
            )
            if can_advance:
                sm_list = [self.block_tables.slot_mappings[gid] for gid in gids]
                bt_list = [self.block_tables.input_block_tables[gid] for gid in gids]
                bs_list = [int(self.block_tables.block_sizes[gid]) for gid in gids]
                pad_slot_id = int(getattr(df_spec_mod, "PAD_SLOT_ID", -1))
            else:
                sm_list = bt_list = bs_list = []
                pad_slot_id = -1

            for b in range(num_blocks):
                if b > 0:
                    if not can_advance:
                        break
                    advance_dflash_cascade_block(
                        self.input_buffers.input_ids,
                        self.input_buffers.positions,
                        self.input_buffers.seq_lens,
                        sm_list,
                        bt_list,
                        bs_list,
                        self.sample_pos,
                        blk_tok_bufs[b - 1][:num_reqs],
                        num_reqs=num_reqs,
                        q_per_req=self.num_query_per_req,
                        step_k=step_k,
                        max_model_len=self.max_model_len,
                        pad_slot_id=pad_slot_id,
                    )
                    if getattr(self, "supports_decode_metadata_update", False):
                        self._update_draft_decode_metadata(attn_metadata, num_reqs)

                if cudagraph_runtime_mode is None:
                    last_hidden_states = self._run_model(
                        num_tokens_padded,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                    )
                else:
                    last_hidden_states = self._run_model(
                        num_tokens_padded,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                        cudagraph_runtime_mode,
                    )
                hidden_states = last_hidden_states[self.sample_indices[:num_sample]].view(
                    num_reqs, step_k, -1
                )
                candidate_ids, unary_logits = self.model.compute_candidates(
                    hidden_states.flatten(0, 1)
                )
                candidate_ids = candidate_ids.view(num_reqs, step_k, self.top_k)
                unary_logits = unary_logits.view_as(candidate_ids)
                scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)

                take_k = int(take_ks[b])
                offset = b * step_k
                if take_k < step_k:
                    c_ids = candidate_ids[:, :take_k]
                    sc_blk = scores[:, :take_k]
                    sp_blk = self.sample_pos[:num_sample].view(num_reqs, step_k)[:, :take_k].reshape(-1)
                    im_blk = self.sample_idx_mapping[:num_sample].view(num_reqs, step_k)[:, :take_k].reshape(-1)
                else:
                    c_ids = candidate_ids
                    sc_blk = scores
                    sp_blk = self.sample_pos[:num_sample]
                    im_blk = self.sample_idx_mapping[:num_sample]
                blk_out = blk_tok_bufs[b][:num_reqs]
                dl_blk = (
                    self.draft_logits[:, offset : offset + take_k, :]
                    if self.draft_logits is not None
                    else None
                )
                samplers[b].sample(
                    c_ids,
                    sc_blk,
                    num_reqs,
                    sp_blk,
                    im_blk,
                    self.temperature,
                    self.seeds,
                    blk_out,
                    dl_blk,
                    self.use_fp64_gumbel,
                )
                self.draft_tokens[:num_reqs, offset : offset + take_k].copy_(blk_out)

        if callable(orig_df_prepare_inputs):
            @wraps(orig_df_prepare_inputs)
            def _prepare_dflash_inputs_cascade(*args, **kwargs):
                step_k = getattr(_DFLASH_CASCADE_PREP_CTX, "step_k", None)
                if step_k is not None:
                    if "num_speculative_steps" in kwargs:
                        kwargs["num_speculative_steps"] = int(step_k)
                    elif len(args) > 23:
                        args = list(args)
                        args[23] = int(step_k)
                        args = tuple(args)
                return orig_df_prepare_inputs(*args, **kwargs)

            df_spec_mod.prepare_dflash_inputs = _prepare_dflash_inputs_cascade

        if callable(orig_df_build_uniform):
            @wraps(orig_df_build_uniform)
            def _build_uniform_attn_cascade(self, *args, **kwargs):
                if int(getattr(self, "_kaillm_cascade_num_blocks", 1)) > 1:
                    total_span = 1 + int(self.num_speculative_steps)
                    if "step" in kwargs:
                        kwargs["step"] = max(int(kwargs["step"]), total_span)
                    if hasattr(self, "draft_max_seq_len") and hasattr(self, "max_model_len"):
                        self.draft_max_seq_len = min(
                            int(self.draft_max_seq_len) + int(self.num_speculative_steps),
                            int(self.max_model_len),
                        )
                return orig_df_build_uniform(self, *args, **kwargs)

            spec_cls._build_uniform_attn_metadata = _build_uniform_attn_cascade

        @wraps(orig_df_propose)
        def _df_propose_with_cascade(self, *args, **kwargs):
            if int(getattr(self, "_kaillm_cascade_num_blocks", 1)) <= 1:
                return orig_df_propose(self, *args, **kwargs)
            prev_step_k = getattr(_DFLASH_CASCADE_PREP_CTX, "step_k", None)
            _DFLASH_CASCADE_PREP_CTX.step_k = int(self._kaillm_cascade_step_k)
            try:
                return orig_df_propose(self, *args, **kwargs)
            finally:
                _DFLASH_CASCADE_PREP_CTX.step_k = prev_step_k

        df2_spec_cls.__init__ = _df2_spec_init_with_cascade
        df2_spec_cls._generate_draft = _df2_gen_draft_cascaded
        spec_cls.propose = _df_propose_with_cascade
        df2_spec_cls._kaillm_cascade_patched = True

    orig_load_draft = spec_cls.load_draft_model

    @wraps(orig_load_draft)
    def load_draft_model_with_qwen4_bridge(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        vcfg = getattr(self, "vllm_config", None)
        spec_cfg = getattr(vcfg, "speculative_config", None) if vcfg is not None else None
        load_cfg = getattr(vcfg, "load_config", None) if vcfg is not None else None
        if (
            spec_cfg is not None
            and getattr(spec_cfg, "draft_load_config", None) is None
            and "gguf" in str(getattr(load_cfg, "load_format", "") or "").lower()
        ):
            spec_cfg.draft_load_config = LoadConfig(load_format="auto")

        # Isolate target quant_config (GGUF/Humming) during draft model creation so
        # `initialize_model` never mutates target's `packed_modules_mapping`.
        swapped_quant = False
        prev_quant = getattr(vcfg, "quant_config", None) if vcfg is not None else None
        if vcfg is not None and spec_cfg is not None and prev_quant is not None:
            draft_mc = getattr(spec_cfg, "draft_model_config", None)
            draft_lc = getattr(spec_cfg, "draft_load_config", None) or load_cfg
            draft_qc = None
            if draft_mc is not None and draft_lc is not None:
                try:
                    from vllm.config.vllm import VllmConfig

                    draft_qc = VllmConfig.get_quantization_config(draft_mc, draft_lc)
                except Exception:  # noqa: BLE001 - mock/unit-test configs
                    draft_qc = None
            vcfg.quant_config = draft_qc
            swapped_quant = True

        try:
            dflash_model = orig_load_draft(self, target_model, target_attn_layer_names)
        finally:
            if swapped_quant and vcfg is not None:
                vcfg.quant_config = prev_quant

        _DFLASH2_ACTIVE[0] = True
        os.environ.setdefault("KAILLM_T2_SPEC_DIRECT_SHORTLIST", "0")

        if not _is_qwen4_exp_target(target_model, vcfg):
            return dflash_model

        target_lm = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        target_inner = getattr(target_lm, "model", target_lm)
        target_lm_head = getattr(target_lm, "lm_head", None) or getattr(target_model, "lm_head", None)

        # Resolve Chimachima ITQ `qwen4.residual_perm` (None on GSQ-RCO / Dokidoki / BF16).
        perm: torch.Tensor | None = None
        inv_perm: torch.Tensor | None = None
        if vcfg is not None:
            tcfg = getattr(getattr(vcfg, "model_config", None), "hf_text_config", None)
            hsize = int(getattr(tcfg, "hidden_size", 0) or 0)
            hc = int(getattr(tcfg, "hc_count", 4) or 4)
            perm, inv_perm, _ = _load_qwen4_residual_perm_tensors(vcfg, hsize, hc)

        draft_dev = _resolve_module_device(dflash_model) or _resolve_module_device(target_inner)
        target_dev = _resolve_module_device(target_inner) or draft_dev
        if inv_perm is not None:
            if target_dev is not None and inv_perm.device != target_dev:
                target_inv = inv_perm.to(target_dev)
            else:
                target_inv = inv_perm
            target_inner._kaillm_dflash_inv_perm = target_inv
            if draft_dev is not None and inv_perm.device != draft_dev:
                draft_inv = inv_perm.to(draft_dev)
            else:
                draft_inv = target_inv
            # Wrap shared target embed_tokens WITHOUT mutating target_inner.embed_tokens.
            draft_inner = getattr(dflash_model, "model", None)
            if (
                draft_inner is not None
                and hasattr(draft_inner, "embed_tokens")
                and not getattr(dflash_model, "has_own_embed_tokens", False)
                and not isinstance(draft_inner.embed_tokens, _UnpermEmbeddingWrapper)
            ):
                draft_inner.embed_tokens = _UnpermEmbeddingWrapper(
                    draft_inner.embed_tokens, draft_inv
                )
        if perm is not None:
            if draft_dev is not None and perm.device != draft_dev:
                perm = perm.to(draft_dev)
            dflash_model._kaillm_dflash_perm = perm
            logger.info(
                "Qwen4 residual-stream permutation detected: enabled DFlash2 bridge (%d dims).",
                perm.numel(),
            )

        # Record whether draft had its own unpermuted lm_head BEFORE optional draft shortlist.
        dflash_model._kaillm_dflash_own_lm_head = bool(
            getattr(dflash_model, "has_own_lm_head", False)
        )

        # Optional speculator-only draft lm_head shortlist/quantization (NEVER mutates target_lm_head).
        df_sl_raw = (
            os.environ.get("KAILLM_DFLASH_LMHEAD_SHORTLIST", "").strip()
            or os.environ.get("KAILLM_QWEN4_DFLASH_LMHEAD_SHORTLIST", "0").strip()
        )
        df_sl_size = int(df_sl_raw) if df_sl_raw else 0
        df_qm_raw = (
            os.environ.get("KAILLM_DFLASH_LMHEAD_QUANT", "").strip()
            or os.environ.get("KAILLM_QWEN4_DFLASH_LMHEAD_QUANT", "").strip()
        ).lower()
        if df_qm_raw in ("0", "off", "false", "none"):
            df_qm_raw = ""
        df_sl_res = None
        if df_sl_size > 0 or df_qm_raw:
            from .mtp_quant import maybe_build_mtp_shortlist_lm_head

            df_sl_res = maybe_build_mtp_shortlist_lm_head(
                dflash_model,
                target_lm_head=target_lm_head,
                shortlist_size=df_sl_size,
                quant_mode=df_qm_raw,
                is_dflash=True,
            )
        if df_sl_res is None:
            from .mtp_quant import maybe_attach_draft_wait_bias

            maybe_attach_draft_wait_bias(
                dflash_model,
                target_lm_head=target_lm_head,
                attr_name="_kaillm_dflash_draft_bias",
                is_dflash=True,
            )

        # Wrap `compute_candidates` and `compute_logits` when permutation, shortlist, or bias is active.
        need_head_wrap = (
            perm is not None
            or getattr(dflash_model, "_kaillm_mtp_shortlist_ids", None) is not None
            or getattr(dflash_model, "_kaillm_dflash_draft_bias", None) is not None
            or getattr(getattr(dflash_model, "lm_head", None), "_kaillm_output_bias", None) is not None
        )
        if need_head_wrap:
            def _maybe_perm_hidden(hidden_states: torch.Tensor) -> torch.Tensor:
                p = getattr(dflash_model, "_kaillm_dflash_perm", None)
                if p is not None and (
                    not getattr(dflash_model, "_kaillm_dflash_own_lm_head", False)
                    or getattr(dflash_model, "_kaillm_mtp_shortlist_needs_perm", False)
                ):
                    if p.device != hidden_states.device:
                        p = p.to(hidden_states.device)
                        dflash_model._kaillm_dflash_perm = p
                    return hidden_states.index_select(-1, p)
                return hidden_states

            orig_compute_cands = getattr(dflash_model, "compute_candidates", None)
            if orig_compute_cands is not None and not getattr(
                dflash_model, "_kaillm_dflash_cands_wrapped", False
            ):
                @wraps(orig_compute_cands)
                def _compute_candidates_wrapped(hidden_states: torch.Tensor):
                    hs = _maybe_perm_hidden(hidden_states)
                    sl_ids = getattr(dflash_model, "_kaillm_mtp_shortlist_ids", None)
                    if sl_ids is not None:
                        if sl_ids.device != hs.device:
                            sl_ids = sl_ids.to(hs.device)
                        sbias = getattr(dflash_model.lm_head, "_kaillm_shortlist_bias", None)
                        if sbias is not None and sbias.device != hs.device:
                            sbias = sbias.to(hs.device)
                            dflash_model.lm_head._kaillm_shortlist_bias = sbias
                        local_ids, vals = dflash_model.candidate_logits_processor.get_top_k_tokens(
                            dflash_model.lm_head,
                            hs,
                            dflash_model.model.candidate_selector.top_k,
                            embedding_bias=sbias,
                        )
                        global_ids = sl_ids.index_select(0, local_ids.reshape(-1)).view_as(
                            local_ids
                        ).to(torch.int64)
                        return global_ids, vals
                    bias = getattr(dflash_model, "_kaillm_dflash_draft_bias", None)
                    if bias is None:
                        bias = getattr(getattr(dflash_model, "lm_head", None), "_kaillm_output_bias", None)
                    if bias is not None:
                        if bias.device != hs.device:
                            bias = bias.to(hs.device)
                            dflash_model._kaillm_dflash_draft_bias = bias
                        lm_h = getattr(dflash_model, "lm_head", None)
                        vstart = int(getattr(lm_h, "vocab_start_index", 0) or 0)
                        vlen = int(getattr(lm_h, "num_embeddings_per_partition", 0) or 0)
                        eff_bias = bias[..., vstart : vstart + vlen] if (vlen > 0 and bias.shape[-1] > vlen) else bias
                        return dflash_model.candidate_logits_processor.get_top_k_tokens(
                            dflash_model.lm_head,
                            hs,
                            dflash_model.model.candidate_selector.top_k,
                            embedding_bias=eff_bias,
                        )
                    return orig_compute_cands(hs)

                dflash_model.compute_candidates = _compute_candidates_wrapped
                dflash_model._kaillm_dflash_cands_wrapped = True

            orig_compute_logits = getattr(dflash_model, "compute_logits", None)
            if orig_compute_logits is not None and not getattr(
                dflash_model, "_kaillm_dflash_logits_wrapped", False
            ):
                @wraps(orig_compute_logits)
                def _compute_logits_wrapped(hidden_states: torch.Tensor):
                    hs = _maybe_perm_hidden(hidden_states)
                    sl_ids = getattr(dflash_model, "_kaillm_mtp_shortlist_ids", None)
                    if sl_ids is not None:
                        if sl_ids.device != hs.device:
                            sl_ids = sl_ids.to(hs.device)
                        sbias = getattr(dflash_model.lm_head, "_kaillm_shortlist_bias", None)
                        if sbias is not None and sbias.device != hs.device:
                            sbias = sbias.to(hs.device)
                            dflash_model.lm_head._kaillm_shortlist_bias = sbias
                        logits_short = dflash_model.lm_head.quant_method.apply(
                            dflash_model.lm_head, hs, bias=sbias
                        )
                        lp = getattr(dflash_model, "logits_processor", None)
                        if lp is not None:
                            if getattr(lp, "soft_cap", None) is not None:
                                logits_short = torch.tanh(logits_short / lp.soft_cap) * lp.soft_cap
                            if getattr(lp, "scale", 1.0) != 1.0:
                                logits_short = logits_short * lp.scale
                        full_vocab = int(
                            getattr(dflash_model, "_kaillm_mtp_shortlist_vocab", 0)
                            or getattr(getattr(dflash_model, "config", None), "vocab_size", 0)
                            or logits_short.shape[-1]
                        )
                        full_logits = logits_short.new_full(
                            (logits_short.shape[0], full_vocab), float("-inf")
                        )
                        full_logits.index_copy_(-1, sl_ids, logits_short)
                        return full_logits
                    bias = getattr(dflash_model, "_kaillm_dflash_draft_bias", None)
                    if bias is None:
                        bias = getattr(getattr(dflash_model, "lm_head", None), "_kaillm_output_bias", None)
                    if bias is not None and getattr(dflash_model, "logits_processor", None) is not None:
                        if bias.device != hs.device:
                            bias = bias.to(hs.device)
                            dflash_model._kaillm_dflash_draft_bias = bias
                        lm_h = getattr(dflash_model, "lm_head", None)
                        vstart = int(getattr(lm_h, "vocab_start_index", 0) or 0)
                        vlen = int(getattr(lm_h, "num_embeddings_per_partition", 0) or 0)
                        eff_bias = bias[..., vstart : vstart + vlen] if (vlen > 0 and bias.shape[-1] > vlen) else bias
                        return dflash_model.logits_processor(
                            dflash_model.lm_head, hs, embedding_bias=eff_bias
                        )
                    return orig_compute_logits(hs)

                dflash_model.compute_logits = _compute_logits_wrapped
                dflash_model._kaillm_dflash_logits_wrapped = True

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return dflash_model

    spec_cls.load_draft_model = load_draft_model_with_qwen4_bridge
    spec_cls._kaillm_dflash2_patched = True


def _patch_dense_prefill_tc() -> None:
    """Hook zero-shadow L2-chunked GGUF dense prefill TC (`KAILLM_ACT_QUANT_DENSE_PREFILL_TC`).

    Strictly zero stored weight modification and zero persistent weight shadows:
    reads unchanged packed GGUF wire bytes on the fly when `M >= min_m` (default 256).
    """
    from .dense_prefill_tc import (
        resolve_dense_prefill_tc_min_m,
        resolve_dense_prefill_tc_mode,
        resolve_dense_prefill_tc_n_chunk,
        run_dense_prefill_tc_group,
    )

    logged = {"done": False}
    cfg_cache: dict[tuple[str, str, int], tuple[str, int, int]] = {}

    def _resolve_cached(device: torch.device) -> tuple[str, int, int]:
        raw_mode = os.environ.get("KAILLM_ACT_QUANT_DENSE_PREFILL_TC", "")
        if not raw_mode:
            return "", 256, 2048
        raw_min = os.environ.get("KAILLM_ACT_QUANT_DENSE_PREFILL_MIN_M", "256")
        dev_idx = device.index if device.index is not None else -1
        key = (raw_mode, raw_min, dev_idx)
        cached = cfg_cache.get(key)
        if cached is not None:
            return cached
        mode = resolve_dense_prefill_tc_mode(device)
        min_m = resolve_dense_prefill_tc_min_m() if mode else 256
        n_chunk = resolve_dense_prefill_tc_n_chunk(mode, device) if mode else 2048
        val = (mode, min_m, n_chunk)
        cfg_cache[key] = val
        return val

    def _log_once(mode: str, min_m: int, n_chunk: int) -> None:
        if not logged["done"]:
            logged["done"] = True
            msg = (
                f"kaiLLM dense_prefill_tc active: mode={mode} min_m={min_m} n_chunk={n_chunk} "
                "(zero-shadow ephemeral L2-chunked TC GEMM; 0 persistent weight bytes)."
            )
            print(msg, flush=True)
            logger.info("%s", msg)

    try:
        from ..quantization import native_fused as nf_mod

        if not getattr(nf_mod, "_kaillm_dense_prefill_tc_patched", False):
            orig_mmq_run = nf_mod._mmq_run

            @wraps(orig_mmq_run)
            def _mmq_run_dense_tc(x, weights, types, rows_out, out_f32):
                if not out_f32 and x.ndim == 2:
                    mode, min_m, n_chunk = _resolve_cached(x.device)
                    if mode and int(x.shape[0]) >= min_m:
                        res = run_dense_prefill_tc_group(
                            x,
                            weights,
                            types,
                            rows_out,
                            out_f32=False,
                            out_dtype=torch.bfloat16,
                            mode_override=mode,
                            min_m_override=min_m,
                        )
                        if res is not None:
                            _log_once(mode, min_m, n_chunk)
                            return res
                return orig_mmq_run(x, weights, types, rows_out, out_f32)

            nf_mod._mmq_run = _mmq_run_dense_tc
            nf_mod._kaillm_dense_prefill_tc_patched = True
    except Exception:
        pass

    try:
        from ..quantization import compact as compact_mod

        pgl_cls = getattr(compact_mod, "PackedGGUFLinear", None)
        if pgl_cls is not None and not getattr(pgl_cls, "_kaillm_dense_prefill_tc_patched", False):
            orig_fwd = pgl_cls._forward_original

            @wraps(orig_fwd)
            def _forward_original_dense_tc(self, x, bias=None, *, output_dtype=None):
                if (
                    self.is_quantized
                    and self.role != "vocabulary"
                    and (output_dtype is None or output_dtype == self.dtype)
                    and self.dtype in (torch.bfloat16, torch.float16)
                    and x.dtype == self.dtype
                ):
                    k = int(self.shape[1])
                    rows = int(x.shape[0]) if x.ndim == 2 else (int(x.numel()) // k if k > 0 else 0)
                    if rows >= 32:
                        mode, min_m, n_chunk = _resolve_cached(x.device)
                        if mode and rows >= min_m and int(x.shape[-1]) == k:
                            x2 = x.reshape(-1, k).contiguous()
                            res = run_dense_prefill_tc_group(
                                x2,
                                (self.weight,),
                                (int(self.weight_type),),
                                (int(self.shape[0]),),
                                out_f32=False,
                                mode_override=mode,
                                min_m_override=min_m,
                            )
                            if res is not None:
                                _log_once(mode, min_m, n_chunk)
                                out = res.reshape(*x.shape[:-1], self.shape[0])
                                return out if bias is None else out + bias
                return orig_fwd(self, x, bias, output_dtype=output_dtype)

            pgl_cls._forward_original = _forward_original_dense_tc
            pgl_cls._kaillm_dense_prefill_tc_patched = True
    except Exception:
        pass


def _patch_qwen4_pp_ple() -> None:
    """Allow `pipeline_parallel_size > 1` on `Qwen4Exp` (needed for multi-GPU Chimachima kaiPTQ).

    `Qwen4ExpForCausalLM.requires_raw_input_tokens = True` and vLLM's GPU model runner
    already deliver raw `input_ids`, `query_start_loc`, and `ngram_context` to every PP
    rank, and `Qwen4ExpModel` already implements `SupportsPP` (`make_layers` +
    `IntermediateTensors`). Stock `Qwen4ExpModelState.__init__` only raises because of an
    older assumption that non-first PP ranks dropped `input_ids`.
    """
    for mod_path in (
        "vllm.models.qwen4_exp.nvidia.model_state",
        "vllm.models.qwen4_exp.amd.model_state",
    ):
        try:
            ms_mod = __import__(mod_path, fromlist=["Qwen4ExpModelState"])
        except ImportError:
            continue
        cls = getattr(ms_mod, "Qwen4ExpModelState", None)
        if cls is None or getattr(cls, "_kaillm_pp_ple_patched", False):
            continue
        orig_init = cls.__init__

        def _make_pp_init(_cls, _orig):
            @wraps(_orig)
            def _pp_model_state_init(self, vllm_config, model, encoder_cache, device):
                pp_size = int(
                    getattr(getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1) or 1
                )
                if pp_size <= 1:
                    return _orig(self, vllm_config, model, encoder_cache, device)
                # Call MambaHybridModelState.__init__ with untouched vllm_config, then
                # initialize PLE rollback-safe buffers identically to upstream without the PP=1 guard.
                super(_cls, self).__init__(vllm_config, model, encoder_cache, device)
                config = self.model_config.hf_text_config
                self.uses_ngram_embedding = bool(getattr(config, "ple_layer_ids", None))
                if not self.uses_ngram_embedding:
                    self.ngram_context_len = 0
                    self.ngram_eos_token_id = 0
                    return
                self.ngram_context_len = int(config.ngram_size) - 1
                if self.ngram_context_len <= 0:
                    raise ValueError("N-gram embedding requires context length >= 1.")
                self.ngram_eos_token_id = int(config.eos_token_id)
                self.ngram_context = torch.full(
                    (self.max_num_reqs, self.ngram_context_len),
                    self.ngram_eos_token_id,
                    dtype=torch.int32,
                    device=self.device,
                )
                self.ngram_context_offsets = torch.arange(
                    -self.ngram_context_len,
                    0,
                    dtype=torch.int64,
                    device=self.device,
                )
                self.ple_query_start_loc = torch.zeros(
                    self.max_num_reqs + 1,
                    dtype=torch.int32,
                    device=self.device,
                )
                logger.info(
                    "Qwen4ExpModelState: enabled pipeline_parallel_size=%d with raw input_ids PLE context.",
                    pp_size,
                )

            return _pp_model_state_init

        cls.__init__ = _make_pp_init(cls, orig_init)
        cls._kaillm_pp_ple_patched = True


def install() -> None:
    """Install all Qwen4-Exp GGUF runtime hooks (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        _patch_ngram_embedding()
        _patch_qwen4_pp_ple()
        _patch_quant_embed_and_hc_dtype()
        _patch_qsa_sm75()
        _patch_qsa_kv_quant()
        _patch_gdn_sm75()
    except ImportError:
        # Older vLLM builds without vllm.models.qwen4_exp (e.g. CPU unit-test env).
        return
    try:
        _patch_mtp_draft_cudagraphs()
    except ImportError:
        # vLLM without the model runner v2 target-dependent speculator.
        pass
    try:
        _patch_trust_draft_fast_verify()
    except ImportError:
        pass
    try:
        _patch_conf_gate_deferred_topp()
    except ImportError:
        pass
    try:
        _patch_qwen4_dflash2()
    except ImportError:
        pass
    try:
        _patch_dense_prefill_tc()
    except Exception:
        pass
    try:
        from . import prefill_metrics

        prefill_metrics.install()
    except Exception:  # noqa: BLE001 - a metric must never stop the server from starting
        logger.exception("Qwen4 QSA prefill workspace: metrics not installed")
    _INSTALLED = True
