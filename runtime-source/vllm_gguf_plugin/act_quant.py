# SPDX-License-Identifier: Apache-2.0
"""Unified activation quantization policy & Humming overlay staging for kaiLLM.

Covers all three Qwen4 quantization families across Ampere (sm_80/sm_86),
Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120/sm_121):

  * Dondon / GSQ-RCO / GGUF MoE (`itq=False`, `format="gguf"`):
      - `auto` / `i8_row`     -> `KAILLM_ACT_QUANT_MOE=i8_row`     (universal sm_80+)
      - `i8_hybrid`           -> `KAILLM_ACT_QUANT_MOE=i8_hybrid`  (universal sm_80+)
      - `fp8_row`             -> `KAILLM_ACT_QUANT_MOE=fp8_row`    (sm_89+; auto-degrades to `i8_row` on Ampere)
      - `i4_row` / `i4`       -> `KAILLM_ACT_QUANT_MOE=int4_row`   (sm_75..sm_89; falls back to `mxfp4_row` on sm_100+ / `fp8_row` on sm_90)
      - `mxfp4_row` / `fp4`   -> `KAILLM_ACT_QUANT_MOE=mxfp4_row`  (sm_100+; falls back to `int4_row` on sm_75..sm_89 / `fp8_row` on sm_90)
  * Chimachima / kaiPTQ ITQ (`itq=True`, `format="gguf"`):
      - `auto` / `i8_row`     -> `KAILLM_ITQ_PREFILL_MODE=int8_row`  (universal sm_80+, fused CUDA FWHT+SwiGLU+i8)
      - `fp8_row`             -> `KAILLM_ITQ_PREFILL_MODE=fp8_row`   (sm_89+; auto-degrades to `int8_row` on Ampere)
      - `i4_row` / `i4`       -> `KAILLM_ITQ_PREFILL_MODE=int4_row`  (sm_75..sm_89; falls back to `mxfp4_row` on sm_100+ / `fp8_row` on sm_90)
      - `mxfp4_row` / `fp4`   -> `KAILLM_ITQ_PREFILL_MODE=mxfp4_row` (sm_100+; falls back to `int4_row` on sm_75..sm_89 / `fp8_row` on sm_90)
  * Dokidoki / Humming safetensors (`format="humming"`):
      - `auto` / `i8_moe`     -> Humming MoE-only `int8` `dynamic_token` (`allow_fallback=False`)
      - `fp8_moe`             -> Humming MoE-only `float8e4m3` `dynamic_token` (sm_89+; degrades to `i8_moe` on Ampere)
      - `i8_all`              -> Humming all-layers `int8` `dynamic_token` (`allow_fallback=False`)
      - `fp8_all`             -> Humming all-layers `float8e4m3` `dynamic_token` (sm_89+; degrades to `i8_all` on Ampere)
      - `i4_moe` / `i4_row`   -> Humming MoE-only `int4` `dynamic_token` (sm_75..sm_89, 40/40 Dokidoki MoE layers; degrades `>4b` layers to `int8`)
      - `i4_moe_group`        -> Humming MoE-only `int4` `dynamic_group` (`gs=64/128` matching weights; sm_75..sm_89)
      - `i4_all`              -> Humming all-layers `int4` MoE + `int8` `dynamic_group` dense (sm_75..sm_89)
      - `mxfp4_moe` / `fp4`   -> Humming MoE-only `float4e2m1` on `<=3b` layers, cleanly degrading `4-5b` to `float8e4m3` and `6-8b` to `int8` (sm_100+)
      - `fp4_all`             -> Humming all-layers `float4e2m1` (`<=3b`) / `float8e4m3` (`4-5b`) / `int8` (`6-8b` dense `dynamic_group`) (sm_100+)
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

ACTIVATION_QUANT_MODES = (
    "none",
    "off",
    "auto",
    "i8",
    "int8",
    "i8_row",
    "i8_hybrid",
    "fp8",
    "fp8_row",
    "i8_moe",
    "fp8_moe",
    "i8_all",
    "fp8_all",
    "i4",
    "int4",
    "i4_row",
    "i4_moe",
    "i4_moe_group",
    "i4_all",
    "fp4",
    "mxfp4",
    "fp4_row",
    "mxfp4_row",
    "fp4_moe",
    "mxfp4_moe",
    "fp4_all",
)

SERVING_PLANS = (
    "exact",
    "balanced",
    "fast",
    "speed",
    "max-speed",
    "ultra",
)

_ACT_ALIASES = {
    "off": "none",
    "i8": "i8_row",
    "int8": "i8_row",
    "fp8": "fp8_row",
    "i4": "i4_row",
    "int4": "i4_row",
    "fp4": "mxfp4_row",
    "mxfp4": "mxfp4_row",
    "fp4_row": "mxfp4_row",
    "fp4_moe": "mxfp4_moe",
}

_PLAN_ALIASES = {
    "speed": "fast",
    "ultra": "max-speed",
}

SUPPORTED_COMPUTE_CAPABILITIES = (
    "7.5",
    "8.0",
    "8.6",
    "8.9",
    "9.0",
    "10.0",
    "12.0",
    "12.1",
)

_FP8_MODES = frozenset({"fp8_row", "fp8_moe", "fp8_all"})
_FP8_TO_I8_FALLBACK = {
    "fp8_row": "i8_row",
    "fp8_moe": "i8_moe",
    "fp8_all": "i8_all",
}
_I4_MODES = frozenset({"i4_row", "i4_moe", "i4_moe_group", "i4_all"})
_FP4_MODES = frozenset({"mxfp4_row", "mxfp4_moe", "fp4_all"})
_I4_TO_FP4_FALLBACK = {
    "i4_row": "mxfp4_row",
    "i4_moe": "mxfp4_moe",
    "i4_moe_group": "mxfp4_moe",
    "i4_all": "fp4_all",
}
_I4_TO_FP8_FALLBACK = {
    "i4_row": "fp8_row",
    "i4_moe": "fp8_moe",
    "i4_moe_group": "fp8_moe",
    "i4_all": "fp8_all",
}
_I4_TO_I8_FALLBACK = {
    "i4_row": "i8_row",
    "i4_moe": "i8_moe",
    "i4_moe_group": "i8_moe",
    "i4_all": "i8_all",
}
_FP4_TO_I4_FALLBACK = {
    "mxfp4_row": "i4_row",
    "mxfp4_moe": "i4_moe",
    "fp4_all": "i4_all",
}
_FP4_TO_FP8_FALLBACK = {
    "mxfp4_row": "fp8_row",
    "mxfp4_moe": "fp8_moe",
    "fp4_all": "fp8_all",
}
_FP4_TO_I8_FALLBACK = {
    "mxfp4_row": "i8_row",
    "mxfp4_moe": "i8_moe",
    "fp4_all": "i8_all",
}
_BITS_RE = re.compile(r"(\d+)$")


def parse_capability(capability: str | None) -> tuple[int, int]:
    """Parse a CUDA compute capability string like '8.6' or '12.0'."""
    if not capability:
        return (0, 0)
    parts = str(capability).strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid CUDA compute capability: {capability!r}")
    return (int(parts[0]), int(parts[1]))


def supports_fp8(capability: str | None) -> bool:
    """Return True if the target GPU has native FP8 E4M3 Tensor Cores (Ada sm_89+)."""
    return parse_capability(capability) >= (8, 9)


def supports_int8_tensorcore(capability: str | None) -> bool:
    """Return True if the target GPU supports INT8 Tensor Core MMA (Turing sm_75+)."""
    return parse_capability(capability) >= (7, 5)


def supports_int4_tensorcore(capability: str | None) -> bool:
    """Return True if the target GPU has native INT4 (s4.s4) Tensor Core MMA (sm_75..sm_89)."""
    cap = parse_capability(capability)
    return (7, 5) <= cap < (9, 0)


def supports_fp4_tensorcore(capability: str | None) -> bool:
    """Return True if the target GPU has native FP4 (e2m1/MXFP4) Tensor Core MMA (Blackwell sm_100+)."""
    return parse_capability(capability) >= (10, 0)


def inspect_humming_dir(path: Path) -> dict[str, Any] | None:
    """Inspect a local Humming safetensors checkpoint directory (e.g. Dokidoki).

    Returns a `serving_defaults`-compatible family dictionary if `path` is a
    directory containing a Humming `config.json`, otherwise None.
    """
    if not path.is_dir():
        return None
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    qcfg = cfg.get("quantization_config") or {}
    if qcfg.get("quant_method") != "humming":
        return None

    text_cfg = cfg.get("text_config") or cfg
    model_type = str(cfg.get("model_type") or text_cfg.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    if "qwen4_exp" in model_type or any("Qwen4Exp" in a for a in archs):
        arch = "qwen4exp"
    elif "qwen3_5" in model_type or "qwen35" in model_type:
        arch = "qwen35"
    else:
        arch = model_type or "humming"

    mtp_layers = int(text_cfg.get("num_nextn_predict_layers", 0) or cfg.get("num_nextn_predict_layers", 0) or 0)
    # Check whether safetensors actually include MTP weights before enabling MTP speculation.
    index_path = path / "model.safetensors.index.json"
    has_mtp_weights = False
    has_engram_weights = False
    if index_path.is_file():
        try:
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            has_mtp_weights = any(".mtp." in k or k.startswith("mtp.") for k in wmap)
            has_engram_weights = any("ple_embedding" in k or "ngram_embedding" in k for k in wmap)
        except (OSError, ValueError):
            pass
    effective_mtp = mtp_layers if has_mtp_weights else 0
    has_tokenizer = any((path / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json", "tiktoken.model"))
    return {
        "architecture": arch,
        "format": "humming",
        "humming": True,
        "mtp_layers": effective_mtp,
        "speculation": "mtp" if effective_mtp else "none",
        "tokenizer": str(path) if has_tokenizer else None,
        "environment": {},
        "itq": False,
        "cudagraph_mode": os.getenv("KAILLM_QWEN4_CUDAGRAPH_MODE", "FULL_DECODE_ONLY"),
        "language_model_only": arch == "qwen4exp" and any("ConditionalGeneration" in a for a in archs),
        "has_engram": has_engram_weights,
    }


def _weight_bits(weight_dtype: str | None) -> int | None:
    if not weight_dtype:
        return None
    m = _BITS_RE.search(str(weight_dtype))
    return int(m.group(1)) if m else None


def _resolve_humming_layer_a_dtype(
    req_a_dtype: str,
    weight_dtype: str,
    *,
    has_zero_point: bool,
    group_size: int,
    config_groups_schema: bool,
) -> str:
    """Choose the tightest Humming-compatible activation dtype for a single layer.

    Never alters stored weights — only degrades `a_dtype` when a layer's stored
    weight bit-width/schema cannot legally pair with the requested 4-bit/8-bit
    activation dtype (matching `humming.schema.humming.is_humming_schema_compatible`).
    """
    w_dt = str(weight_dtype or "").strip().lower()
    w_bits = _weight_bits(w_dt)
    is_fp_weight = w_dt.startswith("float")
    eff = req_a_dtype

    if eff == "int4":
        compat_i4 = (
            (not is_fp_weight)
            and (w_bits is not None and w_bits <= 4)
            and (w_bits < 4 or not has_zero_point)
            and (group_size == 0 or group_size >= 64)
        )
        return "int4" if compat_i4 else "int8"

    if eff == "float4e2m1":
        compat_fp4 = (
            w_dt in ("float4e2m1", "float4e0m3")
            or (
                (not is_fp_weight)
                and (w_bits is not None and w_bits <= 3)
                and (w_bits <= 2 or not has_zero_point)
            )
        )
        if compat_fp4:
            return "float4e2m1"
        eff = "float8e4m3"

    if eff == "float8e4m3":
        if config_groups_schema:
            if w_bits is not None and (w_bits >= 6 or (w_bits <= 5 and w_dt.startswith("uint"))):
                return "int8"
        else:
            if w_dt in ("uint6", "uint7", "uint8", "int6", "int7", "int8") or (w_bits is not None and w_bits >= 6):
                return "int8"
            if has_zero_point and w_bits is not None and w_bits >= 5:
                return "int8"
    return eff


def patch_humming_config(
    cfg: dict[str, Any],
    *,
    a_dtype: str,
    scope: str = "moe_only",
    hybrid_dense_group: bool = True,
    moe_group_quant: bool = False,
) -> dict[str, Any]:
    """Patch a Humming `config.json` dict for explicit 4-bit or 8-bit activation quantization.

    Supports both `config_groups` and native Humming top-level + `dynamic` schemas
    (used by Dokidoki 20 GB / 24 GB). Critically sets `allow_fallback=False` and
    `input_scale_dtype='float32'` so vLLM's `check_and_fallback_input_schema` does not
    silently revert group-quantized weights back to WNA16.

    Stored target weights are NEVER modified; incompatible layers cleanly degrade
    `a_dtype` per-layer (`int4` -> `int8` for >4-bit/dense layers; `float4e2m1` ->
    `float8e4m3` for 4-5-bit layers -> `int8` for 6-8-bit layers).

    When `scope='all'` and `hybrid_dense_group=True` (default), dense `uint8 (gs=128)`
    layers use `dynamic_group (gs=128, float32)` while MoE layers default to
    `dynamic_token (float32)` (or `dynamic_group` matching `weight_scale_group_size`
    when `moe_group_quant=True` on `int4` layers with `gs >= 64`).
    """
    if a_dtype not in ("int8", "float8e4m3", "int4", "float4e2m1"):
        raise ValueError(f"Unsupported Humming activation dtype: {a_dtype!r}")
    if scope not in ("moe_only", "all", "dense_only"):
        raise ValueError(f"Unsupported Humming activation quant scope: {scope!r}")

    out = copy.deepcopy(cfg)
    qcfg = out.setdefault("quantization_config", {})
    groups = qcfg.get("config_groups") or {}

    def _is_moe_group(gname: str, g: dict[str, Any]) -> bool:
        gl = gname.lower()
        if "moe" in gl or "expert" in gl:
            return True
        targets = " ".join(str(t) for t in (g.get("targets") or ()))
        return "experts" in targets or "mlp.experts" in targets

    if groups:
        for gname, grp in groups.items():
            if not isinstance(grp, dict):
                continue
            is_moe = _is_moe_group(gname, grp)
            if scope == "moe_only" and not is_moe:
                continue
            if scope == "dense_only" and is_moe:
                continue

            w_dtype = str(grp.get("weight_dtype") or "")
            gs = int(grp.get("group_size", 0) or 0)
            has_zp = bool(grp.get("has_zero_point", False)) or (grp.get("symmetric") is False)
            eff_a = _resolve_humming_layer_a_dtype(
                a_dtype,
                w_dtype,
                has_zero_point=has_zp,
                group_size=gs,
                config_groups_schema=True,
            )

            use_grp = (
                (hybrid_dense_group and (not is_moe) and gs > 0)
                or (moe_group_quant and is_moe and eff_a == "int4" and gs >= 64)
            )
            grp["input_dtype"] = eff_a
            grp["input_quant_mode"] = "dynamic_group" if use_grp else "dynamic_token"
            if use_grp:
                grp["input_scale_group_size"] = gs
            else:
                grp.pop("input_scale_group_size", None)
            grp["input_scale_dtype"] = "float32"
            grp["allow_fallback"] = False
        return out

    # Native Humming top-level + `dynamic` schema (Dokidoki 20 GB / 24 GB)
    base_gs = int(qcfg.get("weight_scale_group_size", 128) or 128)
    base_b = str(qcfg.get("b_dtype", "uint8"))
    base_zp = bool(qcfg.get("has_zero_point", False))

    def _apply_native(d: dict[str, Any], *, is_moe: bool) -> None:
        b_dt = str(d.get("b_dtype", base_b))
        gs = int(d.get("weight_scale_group_size", base_gs) or base_gs)
        has_zp = bool(d.get("has_zero_point", base_zp))
        eff_a = _resolve_humming_layer_a_dtype(
            a_dtype,
            b_dt,
            has_zero_point=has_zp,
            group_size=gs,
            config_groups_schema=False,
        )
        use_grp = (
            (hybrid_dense_group and (not is_moe) and gs > 0)
            or (moe_group_quant and is_moe and eff_a == "int4" and gs >= 64)
        )
        d["a_dtype"] = eff_a
        d["input_quant_mode"] = "dynamic_group" if use_grp else "dynamic_token"
        d["input_scale_group_size"] = gs if use_grp else 0
        d["input_scale_dtype"] = "float32"
        d["allow_fallback"] = False

    def _clear_native(d: dict[str, Any]) -> None:
        for k in ("a_dtype", "input_quant_mode", "input_scale_group_size", "input_scale_dtype"):
            d.pop(k, None)

    if scope in ("all", "dense_only"):
        _apply_native(qcfg, is_moe=False)
    else:
        _clear_native(qcfg)

    dyn = qcfg.get("dynamic") or {}
    for pat, ov in dyn.items():
        if not isinstance(ov, dict) or not str(pat).startswith("+:"):
            continue
        is_moe = "experts" in str(pat)
        if scope == "all":
            _apply_native(ov, is_moe=is_moe)
        elif scope == "moe_only":
            if is_moe:
                _apply_native(ov, is_moe=True)
            else:
                _clear_native(ov)
        elif scope == "dense_only":
            if is_moe:
                ov["input_quant_mode"] = "none"
                ov.pop("a_dtype", None)
                ov.pop("input_scale_group_size", None)
            else:
                _apply_native(ov, is_moe=False)

    return out


def stage_humming_actquant_overlay(
    base_dir: Path,
    *,
    a_dtype: str,
    scope: str,
    moe_group_quant: bool = False,
    cache_root: Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Create (or reuse) a zero-copy symlink overlay directory with patched Humming config.json."""
    base_dir = Path(base_dir).resolve()
    cfg_path = base_dir / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    patched = patch_humming_config(
        raw_cfg,
        a_dtype=a_dtype,
        scope=scope,
        moe_group_quant=moe_group_quant,
    )
    patched_text = json.dumps(patched, indent=2, sort_keys=True) + "\n"

    grp_tag = "-moegrp" if moe_group_quant else ""
    key_src = f"{base_dir}|{a_dtype}|{scope}|{moe_group_quant}|{patched_text}".encode("utf-8")
    digest = hashlib.sha256(key_src).hexdigest()[:12]
    root = cache_root or (Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kaillm/humming-actquant")
    stage_dir = root / f"{base_dir.name}-{a_dtype}-{scope}{grp_tag}-{digest}"
    if dry_run:
        return stage_dir

    stage_dir.mkdir(parents=True, exist_ok=True)
    for entry in base_dir.iterdir():
        if entry.name == "config.json":
            continue
        dst = stage_dir / entry.name
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and dst.resolve() == entry.resolve():
                continue
            dst.unlink()
        dst.symlink_to(entry)
    dst_cfg = stage_dir / "config.json"
    if not dst_cfg.is_file() or dst_cfg.read_text(encoding="utf-8") != patched_text:
        dst_cfg.write_text(patched_text, encoding="utf-8")
    return stage_dir


def resolve_serving_plan(
    plan: str | None,
    *,
    activation_quant: str | None = None,
    family: dict[str, Any],
    capability: str | None,
    model_path: str | Path | None = None,
    cache_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Resolve high-level `--plan` (`exact | balanced | fast | max-speed`) and optional `--act` override.

    - `exact`: exact BF16/FP16 activations (`activation_quant='none'`), zero approximation.
    - `balanced`: near-lossless universal sm_80+ INT8 sweet spot (Dondon fused `i8_row` `MIN_R=384`,
      Chimachima `int8_row` `e_chunk=256`, Dokidoki hybrid `dynamic_group(128)` dense + `dynamic_token` MoE).
    - `fast` / `speed`: peak 8-bit throughput for the target GPU (`MIN_R=256` on Blackwell Dondon for
      +11.4% B=64 decode; `fp8_row` on Hopper/Ada Dondon; `fp8_all` hybrid on sm_89+ Dokidoki; safe INT8 on Ampere).
    - `max-speed` / `ultra`: `--plan fast` plus `--trust-me-bro 1` (opt-in approximate attention/MoE speedups).

    An explicit `--act` / `--activation-quant` always overrides the plan's activation mode.
    """
    raw_plan = (plan or "").strip().lower()
    if raw_plan and raw_plan not in SERVING_PLANS:
        allowed = ", ".join(SERVING_PLANS)
        raise ValueError(f"Unsupported --plan {plan!r}; expected one of: {allowed}")
    canon_plan = _PLAN_ALIASES.get(raw_plan, raw_plan) if raw_plan else None

    is_humming = family.get("format") == "humming" or bool(family.get("humming"))
    is_itq = bool(family.get("itq"))
    cap_t = parse_capability(capability) if capability else (0, 0)

    extra_env: dict[str, str] = {}
    trust_me_bro_default = 0
    plan_act = "none"

    if canon_plan == "exact":
        plan_act = "none"
    elif canon_plan == "balanced":
        plan_act = "auto"
    elif canon_plan in ("fast", "max-speed"):
        if is_humming:
            plan_act = "i8_moe"
        elif is_itq:
            plan_act = "i8_row"
            if not capability or cap_t >= (9, 0):
                extra_env["KAILLM_ITQ_PREFILL_E_CHUNK"] = "128"
        else:
            # Dondon / standard GGUF MoE: on Blackwell sm_120+, fused i8_row + prenorm FP8 +
            # lossless u4_fp8/FP8-MoE MTP peaks at +17–29% PP8k, +7–8% 64k B1 MTP, +30–34% B32 MTP;
            # on Hopper/Ada (8.9-9.0), fp8_row with MIN_R=384 peaks highest without regressing decode.
            if capability and (8, 9) <= cap_t < (10, 0):
                plan_act = "fp8_row"
            else:
                plan_act = "i8_row"
            # Keep MIN_R=2048 (matching c025896 iq_cuda.py) so B=4/8 K=4..31 stays on
            # direct packed-weight grouped_bm8 GEMV instead of all-256-expert TC prefill (#430).
            if capability and cap_t >= (12, 0):
                extra_env["KAILLM_ACT_QUANT_MOE_MIN_R"] = "2048"
        if canon_plan == "max-speed":
            trust_me_bro_default = 1

    eff_act_req = activation_quant if activation_quant is not None else plan_act
    info = resolve_activation_quant(
        eff_act_req,
        family=family,
        capability=capability,
        model_path=model_path,
        cache_root=cache_root,
        dry_run=dry_run,
    )
    if extra_env and info["resolved"] != "none" and activation_quant is None:
        info["environment"].update(extra_env)
    info["plan"] = canon_plan or ("custom" if activation_quant not in (None, "none", "off") else "exact")
    info["trust_me_bro_default"] = trust_me_bro_default
    return info


def resolve_activation_quant(
    mode: str | None,
    *,
    family: dict[str, Any],
    capability: str | None,
    model_path: str | Path | None = None,
    cache_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Resolve `--activation-quant` / `--act` into runtime environment variables or Humming overlay.

    Returns a dictionary:
      {
        "requested": str,
        "resolved": str,
        "environment": dict[str, str],
        "model_override": str | None,
        "fallback_reason": str | None,
      }
    """
    req_raw = (mode or "none").strip().lower()
    if req_raw not in ACTIVATION_QUANT_MODES:
        allowed = ", ".join(ACTIVATION_QUANT_MODES)
        raise ValueError(f"Unsupported --activation-quant/--act mode {mode!r}; expected one of: {allowed}")
    req = _ACT_ALIASES.get(req_raw, req_raw)

    result: dict[str, Any] = {
        "requested": req_raw,
        "resolved": "none",
        "environment": {},
        "model_override": None,
        "fallback_reason": None,
    }
    if req == "none":
        return result

    if capability and not supports_int8_tensorcore(capability):
        raise ValueError(f"Activation quantization requires CUDA compute capability >= 7.5 (got {capability})")

    eff = req
    if eff in _FP8_MODES and capability and not supports_fp8(capability):
        eff = _FP8_TO_I8_FALLBACK[eff]
        result["fallback_reason"] = (
            f"Compute capability {capability} lacks native FP8 E4M3 Tensor Cores; "
            f"falling back from {req_raw!r} to {eff!r}"
        )
    elif eff in _FP4_MODES and capability and not supports_fp4_tensorcore(capability):
        if supports_int4_tensorcore(capability):
            eff = _FP4_TO_I4_FALLBACK[eff]
        elif supports_fp8(capability):
            eff = _FP4_TO_FP8_FALLBACK[eff]
        else:
            eff = _FP4_TO_I8_FALLBACK[eff]
        result["fallback_reason"] = (
            f"Compute capability {capability} lacks native FP4 (MXFP4) Tensor Cores; "
            f"falling back from {req_raw!r} to {eff!r}"
        )
    elif eff in _I4_MODES and capability and not supports_int4_tensorcore(capability):
        if supports_fp4_tensorcore(capability):
            eff = _I4_TO_FP4_FALLBACK[eff]
        elif supports_fp8(capability):
            eff = _I4_TO_FP8_FALLBACK[eff]
        else:
            eff = _I4_TO_I8_FALLBACK[eff]
        result["fallback_reason"] = (
            f"Compute capability {capability} lacks native INT4 (s4.s4) Tensor Cores; "
            f"falling back from {req_raw!r} to {eff!r}"
        )

    is_humming = family.get("format") == "humming" or bool(family.get("humming"))
    is_itq = bool(family.get("itq"))
    has_fp8 = (not capability) or supports_fp8(capability)

    if is_humming:
        # MoE-only dynamic_token INT8 (`i8_moe`) avoids the ~3% B1/B8 dense-group overhead
        # while beating dense+MoE hybrid on both PP8k and B32 under exact BF16 KV.
        # 4-bit modes (`i4_moe`, `i4_moe_group` on sm_75..sm_89; `mxfp4_moe` on sm_100+)
        # quantize activations only with zero target weight modification, cleanly degrading
        # incompatible layers (>4b for int4; >=4b for float4e2m1) inside `patch_humming_config`.
        humming_map = {
            "auto": ("int8", "moe_only", False, "i8_moe"),
            "i8_row": ("int8", "moe_only", False, "i8_moe"),
            "i8_hybrid": ("int8", "all", False, "i8_all"),
            "i8_moe": ("int8", "moe_only", False, "i8_moe"),
            "i8_all": ("int8", "all", False, "i8_all"),
            "fp8_row": ("float8e4m3", "moe_only", False, "fp8_moe"),
            "fp8_moe": ("float8e4m3", "moe_only", False, "fp8_moe"),
            "fp8_all": ("float8e4m3", "all", False, "fp8_all"),
            "i4_row": ("int4", "moe_only", False, "i4_moe"),
            "i4_moe": ("int4", "moe_only", False, "i4_moe"),
            "i4_moe_group": ("int4", "moe_only", True, "i4_moe_group"),
            "i4_all": ("int4", "all", False, "i4_all"),
            "mxfp4_row": ("float4e2m1", "moe_only", False, "mxfp4_moe"),
            "mxfp4_moe": ("float4e2m1", "moe_only", False, "mxfp4_moe"),
            "fp4_all": ("float4e2m1", "all", False, "fp4_all"),
        }
        a_dtype, scope, moe_group_quant, resolved_name = humming_map[eff]
        result["resolved"] = resolved_name
        if model_path is not None and Path(model_path).is_dir():
            overlay = stage_humming_actquant_overlay(
                Path(model_path),
                a_dtype=a_dtype,
                scope=scope,
                moe_group_quant=moe_group_quant,
                cache_root=cache_root,
                dry_run=dry_run,
            )
            result["model_override"] = str(overlay)
        return result

    # Shared GGUF/ITQ speculator-only accelerations (zero target weight modification!):
    #   - Target dense weights stay 100% untouched (NO `KAILLM_ACT_QUANT_DENSE_FP8` weight shadow).
    #   - Lossless MTP draft quantization (`u4_fp8` on sm_89+, `u4` on Ampere; + FP8/INT8 MTP MoE):
    #     0.0000 KL via exact target verification, freeing ~1.9 GB BF16 draft weights.
    if has_fp8:
        result["environment"]["KAILLM_ACT_QUANT_MTP"] = "u4_fp8"
    else:
        result["environment"]["KAILLM_ACT_QUANT_MTP"] = "u4"
    result["environment"]["KAILLM_ACT_QUANT_MTP_MOE"] = "1"

    if is_itq:
        # Chimachima / kaiPTQ ITQ trellis checkpoints (built-in FWHT256):
        # `int8_row` fuses FWHT256 + SwiGLU + FWHT256 + per-row INT8 quantization in CUDA.
        # `mxfp4_row` (sm_100+) and `int4_row` (sm_75..sm_89) execute pure 4-bit activation
        # GEMMs with ephemeral on-the-fly chunk decode (0% stored target weight modification).
        # Raising DECODE_ROWS to 1536 keeps B=32 MTP K=3 (R=1024) on fused ITQ GEMV (+53.8% B32 MTP!).
        if eff in _FP4_MODES:
            result["resolved"] = "mxfp4_row"
            result["environment"]["KAILLM_ITQ_PREFILL_MODE"] = "mxfp4_row"
        elif eff in _I4_MODES:
            result["resolved"] = "int4_row"
            result["environment"]["KAILLM_ITQ_PREFILL_MODE"] = "int4_row"
        elif eff in ("fp8_row", "fp8_moe", "fp8_all"):
            result["resolved"] = "fp8_row"
            result["environment"]["KAILLM_ITQ_PREFILL_MODE"] = "fp8_row"
        else:
            result["resolved"] = "int8_row"
            result["environment"]["KAILLM_ITQ_PREFILL_MODE"] = "int8_row"
        # Match qwen4/moe.py (#446): fused 4-bit TC beats grouped_bm8 past R=768
        # (sm_120 MXFP4 43.9ms vs 45.9ms at R=832), while 8-bit keeps decode_cap=2048.
        if eff in _FP4_MODES or eff in _I4_MODES:
            result["environment"]["KAILLM_ITQ_MOE_DECODE_ROWS"] = "768"
        else:
            result["environment"]["KAILLM_ITQ_MOE_DECODE_ROWS"] = "2048"
        if capability and parse_capability(capability) >= (9, 0):
            result["environment"]["KAILLM_ITQ_PREFILL_E_CHUNK"] = "128"
        return result

    # Standard GGUF MoE (Dondon, GSQ-RCO, Unsloth, suisui, etc.) — Wave 2b zero-staging fused MoE pair!
    if eff in _FP4_MODES:
        result["resolved"] = "mxfp4_row"
        result["environment"]["KAILLM_ACT_QUANT_MOE"] = "mxfp4_row"
    elif eff in _I4_MODES:
        result["resolved"] = "int4_row"
        result["environment"]["KAILLM_ACT_QUANT_MOE"] = "int4_row"
    elif eff in ("fp8_row", "fp8_moe", "fp8_all"):
        result["resolved"] = "fp8_row"
        result["environment"]["KAILLM_ACT_QUANT_MOE"] = "fp8_row"
    elif eff == "i8_hybrid":
        result["resolved"] = "i8_hybrid"
        result["environment"]["KAILLM_ACT_QUANT_MOE"] = "i8_hybrid"
    else:
        result["resolved"] = "i8_row"
        result["environment"]["KAILLM_ACT_QUANT_MOE"] = "i8_row"
    result["environment"]["KAILLM_ACT_QUANT_MOE_FUSED_PAIR"] = "1"
    result["environment"]["KAILLM_ACT_QUANT_MOE_MIN_R"] = "2048"
    return result
