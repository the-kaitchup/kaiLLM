# SPDX-License-Identifier: Apache-2.0
"""10-level `--trust-me-bro` speed optimization ladder for kaiLLM.

Defines Level 0 (exact reference baseline) through Level 10 (maximum aggressive
speed) and resolves concrete runtime flags & environment variables per
`(gpu_capability, checkpoint_format, architecture)`.

Backward compatibility:
  - `--trust-me-bro` (bare flag) defaults to Level 1.
  - Inkling 2 Mini (`inkling2_loop` / `inkling2`) preserves exact legacy Level 1/2/3
    semantics via `KAILLM_TRUST_ME_BRO=1|2|3` (levels 4..10 map legacy Inkling knobs
    to 3 while still recording `KAILLM_TRUST_ME_BRO_LEVEL`).
  - Qwen4-35B-A3B (`qwen4exp`) gets the full 10-level ladder across all three
    checkpoint formats (`chimachima` ITQ GGUF, `gsq-rco`/`dondon` GGUF, and
    `dokidoki` Humming safetensors) and across both Blackwell (`sm_120`, native FP8)
    and Ampere (`sm_86`, native INT8 Tensor Cores + `_C_gguf`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

MAX_TRUST_ME_BRO_LEVEL = 10
MIN_TRUST_ME_BRO_LEVEL = 0

# Canonical Qwen4 QSA KV cache modes (kept in sync with qwen4/qsa_kv_quant.py).
QWEN4_KV_MODES: tuple[str, ...] = (
    "bf16",
    "fp8",
    "k8v8",
    "k8v4",
    "tq4",
    "tq35",
    "tq3",
    "k4v2",
    "tq25",
)

# Exact packed main-QSA KV bytes per (token, kv_head) at head_dim=256 (H_kv=2).
# BF16 QSA indexer side caches remain 320 B/token/layer across all modes.
KV_MODE_MAIN_BYTES_PER_HEAD: dict[str, int] = {
    "bf16": 1024,
    "fp8": 512,
    "k8v8": 528,
    "k8v4": 400,
    "tq4": 272,
    "tq35": 240,
    "tq3": 208,
    "k4v2": 208,
    "tq25": 176,
}

# Relative per-token QSA KV memory footprint vs BF16, accounting for the
# unquantized 320 B/tok/layer BF16 QSA indexer side caches (2048 + 320 = 2368 B base).
KV_MODE_MEMORY_FACTOR: dict[str, float] = {
    mode: round((2 * b_per_head + 320) / (2 * 1024 + 320), 4)
    for mode, b_per_head in KV_MODE_MAIN_BYTES_PER_HEAD.items()
}

# Friendly CLI `--kv-cache-dtype` aliases -> canonical `KAILLM_QWEN4_KV_MODE`.
KV_DTYPE_ALIASES: dict[str, str] = {
    "auto": "bf16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "bf16",
    "float16": "bf16",
    "half": "bf16",
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "qsa_fp8": "fp8",
    "k8v8": "k8v8",
    "qsa_k8v8": "k8v8",
    "int8": "k8v8",
    "q8_0": "k8v8",
    "k8v4": "k8v4",
    "qsa_k8v4": "k8v4",
    "turboquant_k8v4": "k8v4",
    "tq4": "tq4",
    "qsa_tq4": "tq4",
    "turboquant_4bit": "tq4",
    "turboquant_4bit_nc": "tq4",
    "turbo4": "tq4",
    "tq35": "tq35",
    "qsa_tq35": "tq35",
    "turboquant_35bit": "tq35",
    "tq3": "tq3",
    "qsa_tq3": "tq3",
    "turboquant_3bit": "tq3",
    "turbo3": "tq3",
    "k4v2": "k4v2",
    "qsa_k4v2": "k4v2",
    "tq25": "tq25",
    "qsa_tq25": "tq25",
    "turboquant_25bit": "tq25",
    "k3v2": "tq25",
}


def parse_capability(capability: str | None) -> tuple[int, int]:
    """Parse CUDA compute capability string like '12.0' or '8.6'."""
    if not capability:
        return (0, 0)
    parts = str(capability).strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return (0, 0)
    return (int(parts[0]), int(parts[1]))


def supports_fp8_capability(capability: str | None) -> bool:
    """True when GPU has native FP8 E4M3 Tensor Cores (Ada sm_89+ / Hopper / Blackwell)."""
    cap = parse_capability(capability)
    return cap >= (8, 9) if cap != (0, 0) else True


def normalize_kv_mode(raw: str | None, *, capability: str | None = None) -> str:
    """Map `--kv-cache-dtype` or `KAILLM_QWEN4_KV_MODE` into a canonical mode."""
    if not raw:
        return "bf16"
    key = str(raw).strip().lower()
    mode = KV_DTYPE_ALIASES.get(key, key)
    if mode not in QWEN4_KV_MODES:
        return "bf16"
    # On Ampere (sm_80/sm_86) without native FP8 TC, map fp8 -> k8v8 (Hadamard INT8 KV).
    if mode == "fp8" and capability and not supports_fp8_capability(capability):
        return "k8v8"
    return mode


def kv_mode_to_vllm_dtype(kv_mode: str, *, architecture: str | None = None) -> str:
    """Return the `--kv-cache-dtype` flag value to pass to vLLM.

    For Qwen4 (`qwen4exp`), QSA KV quantization (`qsa_kv_quant.py` + `runtime_patches.py`)
    keeps vLLM's top-level `--kv-cache-dtype auto` so vLLM's strict CacheConfig literal
    check never rejects custom QSA modes (`k8v8`, `k8v4`, `tq4`, `tq35`, `tq3`, `tq25`)
    and QSA's sparse indexer keys remain BF16 while QSA K/V blocks are quantized via
    `KAILLM_QWEN4_KV_MODE`.
    """
    if architecture == "qwen4exp":
        return "auto"
    if kv_mode == "fp8":
        return "fp8"
    if kv_mode == "k8v4":
        return "turboquant_k8v4"
    if kv_mode == "tq4":
        return "turboquant_4bit_nc"
    return "auto"


def parse_trust_me_bro_level(raw: int | str | bool | None) -> int:
    """Validate and parse a `--trust-me-bro` level in `0..10`."""
    if raw is None:
        return 0
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, int):
        if MIN_TRUST_ME_BRO_LEVEL <= raw <= MAX_TRUST_ME_BRO_LEVEL:
            return raw
        raise ValueError(
            f"--trust-me-bro level must be between {MIN_TRUST_ME_BRO_LEVEL} and "
            f"{MAX_TRUST_ME_BRO_LEVEL} (got {raw})"
        )
    text = str(raw).strip().lower()
    if text in ("", "0", "off", "none", "false", "exact"):
        return 0
    if text in ("true", "yes", "on"):
        return 1
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --trust-me-bro value {raw!r}; expected integer 0..{MAX_TRUST_ME_BRO_LEVEL}"
        ) from exc
    return parse_trust_me_bro_level(val)


@dataclass(frozen=True)
class TrustMeBroLevelSpec:
    """Concrete resolved configuration for one `--trust-me-bro` level."""

    level: int
    name: str
    label: str
    risk_tier: str
    description: str
    architecture: str
    checkpoint_format: str  # "itq" | "gguf" | "humming"
    capability: str
    activation_quant: str  # passed to act_quant.resolve_activation_quant
    kv_mode: str  # canonical QWEN4_KV_MODES
    vllm_kv_cache_dtype: str
    kv_bytes_factor: float
    kv_sink_tokens: int
    kv_recent_tokens: int
    mamba_cache_dtype: str  # "auto" (FP32) or "bfloat16"
    qsa_budget: int
    moe_topk: int
    spec_mode: str  # "off" | "mtp_lossless" | "mtp_lossy_mild" | "mtp_lossy_medium" | "mtp_lossy_aggressive"
    spec_tokens: int
    spec_fallback: str  # "none" | "ngram"
    loop_breaker: str  # "off" | "hmm3" | "strong"
    legacy_tmb_level: int  # 0..3 for legacy Inkling/rejection_sampler hooks
    environment: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_checkpoint_format(family: dict[str, Any] | None) -> str:
    fam = family or {}
    if fam.get("format") == "humming" or fam.get("humming"):
        return "humming"
    if fam.get("itq"):
        return "itq"
    return "gguf"


def _lossy_spec_env(tier: str) -> dict[str, str]:
    """Return explicit anti-looping relaxed verification env vars for levels 8..10.

    Verified to execute directly on Qwen4 MTP via `VLLM_USE_V2_MODEL_RUNNER=1` ->
    `RejectionSampler` -> `rejection_sampler_utils.rejection_sample` (both greedy
    and probabilistic paths, with 128-token rolling bigram/trigram/5-gram loop guard).
    """
    if tier == "mild":
        return {
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_SPEC_BETA": "1.45",
            "KAILLM_T2_SPEC_MIN_P": "0.0",
            "KAILLM_T2_SPEC_MAX_GAP": "0.7",
            "KAILLM_T2_SPEC_TIGHT_GAP": "0.18",
            "KAILLM_T2_SPEC_CONF_THR": "0.75",
            "KAILLM_T2_SPEC_GREEDY_GAP": "0.15",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "24",
        }
    if tier == "medium":
        return {
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_SPEC_BETA": "2.0",
            "KAILLM_T2_SPEC_MIN_P": "0.01",
            "KAILLM_T2_SPEC_MAX_GAP": "1.25",
            "KAILLM_T2_SPEC_TIGHT_GAP": "0.28",
            "KAILLM_T2_SPEC_CONF_THR": "0.80",
            "KAILLM_T2_SPEC_GREEDY_GAP": "0.35",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "16",
        }
    if tier == "aggressive":
        return {
            "KAILLM_T2_LOSSY_SPEC": "1",
            "KAILLM_T2_SPEC_BETA": "3.2",
            "KAILLM_T2_SPEC_MIN_P": "0.02",
            "KAILLM_T2_SPEC_MAX_GAP": "2.2",
            "KAILLM_T2_SPEC_TIGHT_GAP": "0.40",
            "KAILLM_T2_SPEC_CONF_THR": "0.85",
            "KAILLM_T2_SPEC_GREEDY_GAP": "0.75",
            "KAILLM_T2_SPEC_EXACT_PERIOD": "12",
        }
    return {"KAILLM_T2_LOSSY_SPEC": "0"}


def resolve_qwen4_level(
    level: int,
    *,
    capability: str | None = None,
    checkpoint_format: str = "gguf",
) -> TrustMeBroLevelSpec:
    """Resolve Qwen4-35B-A3B (`qwen4exp`) `--trust-me-bro` level `0..10`.

    Adapts cleanly to both RTX 5090 (`sm_120`, native FP8) and RTX 3090 (`sm_86`,
    native INT8) across Chimachima (`itq`), GSQ-RCO/Dondon (`gguf`), and
    Dokidoki (`humming`).
    """
    lvl = parse_trust_me_bro_level(level)
    cap_str = str(capability or "12.0")
    has_fp8 = supports_fp8_capability(cap_str)
    cap_t = parse_capability(cap_str)
    is_blackwell = cap_t >= (10, 0) or cap_t == (0, 0)
    fmt = checkpoint_format if checkpoint_format in ("itq", "gguf", "humming") else "gguf"

    def _act_moe_only() -> str:
        if fmt == "humming":
            return "fp8_moe" if has_fp8 else "i8_moe"
        # On Blackwell (sm_100+/sm_120) and Ampere (sm_86), fused INT8 (`int8_row`
        # fused FWHT256+SwiGLU for ITQ and zero-staging fused-pair `i8_row` for GGUF)
        # beats `fp8_row` on routed MoE (confirmed on RTX 5090 Chimachima profile #28:
        # fp8_row regressed moe_routed 131.0 -> 138.1 ms). Ada/Hopper GGUF keeps fp8_row.
        if fmt == "gguf" and (8, 9) <= cap_t < (10, 0):
            return "fp8_row"
        return "i8_row"

    def _act_full() -> str:
        if fmt == "humming":
            return "fp8_all" if has_fp8 else "i8_all"
        if fmt == "gguf" and (8, 9) <= cap_t < (10, 0):
            return "fp8_row"
        return "i8_row"

    mtp_quant = "u4_fp8" if has_fp8 else "u4"

    # Base environment that ALWAYS explicitly guards against unintended legacy
    # Inkling side effects (humming.py dense/lm_head down-quant & lossy spec).
    env: dict[str, str] = {
        "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
    }

    if lvl == 0:
        return TrustMeBroLevelSpec(
            level=0,
            name="exact_baseline",
            label="L0 Exact",
            risk_tier="exact",
            description="Exact BF16/FP16 activations, exact BF16 KV cache, QSA budget=2048, speculation off.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant="none",
            kv_mode="bf16",
            vllm_kv_cache_dtype="auto",
            kv_bytes_factor=1.00,
            kv_sink_tokens=0,
            kv_recent_tokens=0,
            mamba_cache_dtype="auto",
            qsa_budget=2048,
            moe_topk=8,
            spec_mode="off",
            spec_tokens=0,
            spec_fallback="none",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment={
                "KAILLM_TRUST_ME_BRO_LEVEL": "0",
                "KAILLM_QWEN4_KV_MODE": "bf16",
                "KAILLM_T2_Q4_DENSE": "0",
                "KAILLM_T2_Q4_LMHEAD": "0",
                "KAILLM_T2_I8_MOE": "0",
                "KAILLM_T2_FP8_MOE": "0",
                "KAILLM_T2_LOSSY_SPEC": "0",
            },
        )

    if lvl == 1:
        # L1: Lossless activations + Lossless MTP K=3 (with quantized draft head -> 0.0000 KL) + BF16 KV.
        env.update({
            "KAILLM_QWEN4_KV_MODE": "bf16",
            "KAILLM_QWEN4_QSA_BUDGET": "2048",
            "KAILLM_QWEN4_MOE_TOPK": "8",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_Q4_DENSE": "0",
            "KAILLM_T2_Q4_LMHEAD": "0",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
            "KAILLM_T2_LOSSY_SPEC": "0",
        })
        return TrustMeBroLevelSpec(
            level=1,
            name="lossless_mtp",
            label="L1 Lossless MTP",
            risk_tier="lossless",
            description=f"Lossless BF16 activations & KV + lossless MTP K=3 ({mtp_quant} draft, 0.0000 KL).",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant="none",
            kv_mode="bf16",
            vllm_kv_cache_dtype="auto",
            kv_bytes_factor=1.00,
            kv_sink_tokens=0,
            kv_recent_tokens=0,
            mamba_cache_dtype="auto",
            qsa_budget=2048,
            moe_topk=8,
            spec_mode="mtp_lossless",
            spec_tokens=3,
            spec_fallback="ngram",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment=env,
        )

    if lvl == 2:
        # L2: Safe MoE-only activation quant + Lossless MTP K=3 (or suffix/ngram fallback) + BF16 KV.
        act_mode = _act_moe_only()
        env.update({
            "KAILLM_QWEN4_KV_MODE": "bf16",
            "KAILLM_QWEN4_QSA_BUDGET": "2048",
            "KAILLM_QWEN4_MOE_TOPK": "8",
            # Keep dense projections exact at L2 (prenorm FP8 starts at L3).
            "KAILLM_ACT_QUANT_DENSE_FP8": "off",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_Q4_DENSE": "0",
            "KAILLM_T2_Q4_LMHEAD": "0",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
            "KAILLM_T2_LOSSY_SPEC": "0",
        })
        return TrustMeBroLevelSpec(
            level=2,
            name="safe_moe_act",
            label="L2 Safe MoE Act",
            risk_tier="near_lossless",
            description=f"Safe MoE activation quant ({act_mode}) + lossless MTP K=3 (ngram fallback) + BF16 KV.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode="bf16",
            vllm_kv_cache_dtype="auto",
            kv_bytes_factor=1.00,
            kv_sink_tokens=0,
            kv_recent_tokens=0,
            mamba_cache_dtype="auto",
            qsa_budget=2048,
            moe_topk=8,
            spec_mode="mtp_lossless",
            spec_tokens=3,
            spec_fallback="ngram",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment=env,
        )

    if lvl == 3:
        # L3: MoE Act + post-RMSNorm dense FP8 prefill (sm_89+) / i8_moe (sm_86) + 8-bit KV + MTP K=3.
        act_mode = _act_moe_only()
        kv_mode = "fp8" if has_fp8 else "k8v8"
        env.update({
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_QWEN4_QSA_BUDGET": "2048",
            "KAILLM_QWEN4_MOE_TOPK": "8",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_Q4_DENSE": "0",
            "KAILLM_T2_Q4_LMHEAD": "0",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
            "KAILLM_T2_LOSSY_SPEC": "0",
        })
        if has_fp8 and fmt != "humming":
            env["KAILLM_ACT_QUANT_DENSE_FP8"] = "prenorm"
            env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "256"
        return TrustMeBroLevelSpec(
            level=3,
            name="kv8_prenorm",
            label=f"L3 KV8 ({kv_mode})",
            risk_tier="near_lossless",
            description=f"MoE act ({act_mode}) + prenorm dense FP8 (sm_89+) + 8-bit QSA KV ({kv_mode}) + lossless MTP K=3.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode=kv_mode,
            vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
            kv_bytes_factor=KV_MODE_MEMORY_FACTOR[kv_mode],
            kv_sink_tokens=16,
            kv_recent_tokens=128,
            mamba_cache_dtype="auto",
            qsa_budget=2048,
            moe_topk=8,
            spec_mode="mtp_lossless",
            spec_tokens=3,
            spec_fallback="ngram",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment=env,
        )

    if lvl == 4:
        # L4: Same Act as L3 + Asymmetric Higher-K-Bit KV (`k8v4` w/ sink+recent guard) + Lossless MTP K=4.
        act_mode = _act_moe_only()
        kv_mode = "k8v4"
        env.update({
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_QWEN4_QSA_BUDGET": "2048",
            "KAILLM_QWEN4_MOE_TOPK": "8",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_Q4_DENSE": "0",
            "KAILLM_T2_Q4_LMHEAD": "0",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
            "KAILLM_T2_LOSSY_SPEC": "0",
        })
        if has_fp8 and fmt != "humming":
            env["KAILLM_ACT_QUANT_DENSE_FP8"] = "prenorm"
            env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "256"
        return TrustMeBroLevelSpec(
            level=4,
            name="kv_k8v4_mtp4",
            label="L4 Asym K8V4",
            risk_tier="near_lossless",
            description=f"Asymmetric higher-K-bit QSA KV (k8v4, sink=16/recent=128) + {act_mode} + lossless MTP K=4.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode=kv_mode,
            vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
            kv_bytes_factor=KV_MODE_MEMORY_FACTOR[kv_mode],
            kv_sink_tokens=16,
            kv_recent_tokens=128,
            mamba_cache_dtype="auto",
            qsa_budget=2048,
            moe_topk=8,
            spec_mode="mtp_lossless",
            spec_tokens=4,
            spec_fallback="ngram",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment=env,
        )

    if lvl == 5:
        # L5: Full Safe Act (protecting HC/routers/indexer/lm_head) + TurboQuant 4-bit (`tq4`) + Lossless MTP K=4.
        act_mode = _act_full()
        kv_mode = "tq4"
        env.update({
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_QWEN4_QSA_BUDGET": "2048",
            "KAILLM_QWEN4_MOE_TOPK": "8",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_Q4_DENSE": "0",
            "KAILLM_T2_Q4_LMHEAD": "0",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
            "KAILLM_T2_LOSSY_SPEC": "0",
        })
        if fmt != "humming":
            if has_fp8:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "nolmhead"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "128"
            else:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "int8_prenorm"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "64"
            if fmt == "gguf" and is_blackwell:
                env["KAILLM_ACT_QUANT_MOE_MIN_R"] = "256"
        return TrustMeBroLevelSpec(
            level=5,
            name="tq4_full_act",
            label="L5 TQ4 + Full Act",
            risk_tier="balanced",
            description=f"Full safe activation quant ({act_mode}, HC/router/indexer/lm_head protected) + TurboQuant 4-bit KV + lossless MTP K=4.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode=kv_mode,
            vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
            kv_bytes_factor=KV_MODE_MEMORY_FACTOR[kv_mode],
            kv_sink_tokens=16,
            kv_recent_tokens=128,
            mamba_cache_dtype="auto",
            qsa_budget=2048,
            moe_topk=8,
            spec_mode="mtp_lossless",
            spec_tokens=4,
            spec_fallback="ngram",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment=env,
        )

    if lvl == 6:
        # L6: Full Safe Act + TurboQuant 3.5-bit (`tq35` w/ 1-bit QJL K residual) + QSA budget=1536 + Lossless MTP K=4.
        act_mode = _act_full()
        kv_mode = "tq35"
        env.update({
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_QWEN4_QSA_BUDGET": "1536",
            "KAILLM_QWEN4_MOE_TOPK": "8",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_Q4_DENSE": "0",
            "KAILLM_T2_Q4_LMHEAD": "0",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
            "KAILLM_T2_LOSSY_SPEC": "0",
        })
        if fmt != "humming":
            if has_fp8:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "nolmhead"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "128"
            else:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "int8_prenorm"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "64"
            if fmt == "gguf" and is_blackwell:
                env["KAILLM_ACT_QUANT_MOE_MIN_R"] = "256"
        return TrustMeBroLevelSpec(
            level=6,
            name="tq35_qsa1536",
            label="L6 TQ3.5 + QSA1536",
            risk_tier="balanced",
            description=f"Full safe activation quant ({act_mode}) + TurboQuant 3.5-bit KV (QJL K residual) + QSA budget=1536 + lossless MTP K=4.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode=kv_mode,
            vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
            kv_bytes_factor=KV_MODE_MEMORY_FACTOR[kv_mode],
            kv_sink_tokens=16,
            kv_recent_tokens=128,
            mamba_cache_dtype="auto",
            qsa_budget=1536,
            moe_topk=8,
            spec_mode="mtp_lossless",
            spec_tokens=4,
            spec_fallback="ngram",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment=env,
        )

    if lvl == 7:
        # L7: Aggressive Act (low MIN_M + lm_head quant / sym4_i8 dense + sym5_i8 lm_head)
        # + Asymmetric K4V2 (208 B/hd, beats symmetric TQ3 on RoPE K fidelity at identical 4.92x size)
        # + QSA 1024 + decode-only MoE top-k 7 (prefill stays full top_k=8!) + Lossless MTP K=5.
        act_mode = _act_full()
        kv_mode = "k4v2"
        env.update({
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "128",
            "KAILLM_QWEN4_QSA_BUDGET": "1024",
            "KAILLM_QWEN4_MOE_TOPK": "7",
            "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "2",
            "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "64",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
            "KAILLM_T2_LOSSY_SPEC": "0",
        })
        if fmt != "humming":
            if has_fp8:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "all"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "64"
                env["KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M"] = "1"
                env["KAILLM_T2_Q4_DENSE"] = "0"
                env["KAILLM_T2_Q4_LMHEAD"] = "1"
                env["KAILLM_T2_LMHEAD_MODE"] = "sym5_i8"
            else:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "int8_all"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "32"
                env["KAILLM_T2_Q4_DENSE"] = "1"
                env["KAILLM_T2_DENSE_MODE"] = "sym4_i8"
                env["KAILLM_T2_Q4_LMHEAD"] = "1"
                env["KAILLM_T2_LMHEAD_MODE"] = "sym5_i8"
            if fmt == "gguf":
                env["KAILLM_ACT_QUANT_MOE_MIN_R"] = "256"
        return TrustMeBroLevelSpec(
            level=7,
            name="k4v2_topk7_aggr_act",
            label="L7 K4V2 + TopK7",
            risk_tier="aggressive",
            description=f"Aggressive act + lm_head quant ({act_mode}) + asymmetric K4V2 KV (4.92x) + QSA 1024 + decode-only MoE top-k 7 + lossless MTP K=5.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode=kv_mode,
            vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
            kv_bytes_factor=KV_MODE_MEMORY_FACTOR[kv_mode],
            kv_sink_tokens=16,
            kv_recent_tokens=128,
            mamba_cache_dtype="auto",
            qsa_budget=1024,
            moe_topk=7,
            spec_mode="mtp_lossless",
            spec_tokens=5,
            spec_fallback="ngram",
            loop_breaker="off",
            legacy_tmb_level=1,
            environment=env,
        )

    if lvl == 8:
        # L8: Aggressive Act + K4V2 (4.92x) + QSA 512 + decode-only MoE top-k 6 (mid) + Mild Relaxed Spec (K=5) + hmm3.
        act_mode = _act_full()
        kv_mode = "k4v2"
        env.update({
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "96",
            "KAILLM_QWEN4_QSA_BUDGET": "512",
            "KAILLM_QWEN4_MOE_TOPK": "6",
            "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "2",
            "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "64",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
        })
        env.update(_lossy_spec_env("mild"))
        if fmt != "humming":
            if has_fp8:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "all"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "64"
                env["KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M"] = "1"
                env["KAILLM_T2_Q4_DENSE"] = "0"
                env["KAILLM_T2_Q4_LMHEAD"] = "1"
                env["KAILLM_T2_LMHEAD_MODE"] = "sym5_i8"
            else:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "int8_all"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "32"
                env["KAILLM_T2_Q4_DENSE"] = "1"
                env["KAILLM_T2_DENSE_MODE"] = "sym4_i8"
                env["KAILLM_T2_Q4_LMHEAD"] = "1"
                env["KAILLM_T2_LMHEAD_MODE"] = "sym5_i8"
            if fmt == "gguf":
                env["KAILLM_ACT_QUANT_MOE_MIN_R"] = "256"
        return TrustMeBroLevelSpec(
            level=8,
            name="k4v2_topk6_mild_spec",
            label="L8 K4V2 + TopK6 + Spec",
            risk_tier="aggressive",
            description=f"Aggressive act ({act_mode}) + K4V2 KV (4.92x) + QSA 512 + decode-only MoE top-k 6 (mid) + mild relaxed MTP K=5 + hmm3.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode=kv_mode,
            vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
            kv_bytes_factor=KV_MODE_MEMORY_FACTOR[kv_mode],
            kv_sink_tokens=16,
            kv_recent_tokens=96,
            mamba_cache_dtype="auto",
            qsa_budget=512,
            moe_topk=6,
            spec_mode="mtp_lossy_mild",
            spec_tokens=5,
            spec_fallback="ngram",
            loop_breaker="hmm3",
            legacy_tmb_level=1,
            environment=env,
        )

    if lvl == 9:
        # L9: Aggressive Act + decode-only MoE top-k 5 (mid layers) + TQ2.5 (QJL) + QSA 256 + Medium Relaxed Spec + hmm3.
        act_mode = _act_full()
        kv_mode = "tq25"
        spec_k = 6 if is_blackwell else 5
        env.update({
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "64",
            "KAILLM_QWEN4_QSA_BUDGET": "256",
            "KAILLM_QWEN4_MOE_TOPK": "5",
            "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "2",
            "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "64",
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_T2_I8_MOE": "0",
            "KAILLM_T2_FP8_MOE": "0",
        })
        env.update(_lossy_spec_env("medium"))
        if fmt != "humming":
            if has_fp8:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "all"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "32"
                env["KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M"] = "1"
                env["KAILLM_T2_Q4_DENSE"] = "0"
                env["KAILLM_T2_Q4_LMHEAD"] = "1"
                env["KAILLM_T2_LMHEAD_MODE"] = "sym4_i8"
            else:
                env["KAILLM_ACT_QUANT_DENSE_FP8"] = "int8_all"
                env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "32"
                env["KAILLM_T2_Q4_DENSE"] = "1"
                env["KAILLM_T2_DENSE_MODE"] = "sym4_i8"
                env["KAILLM_T2_Q4_LMHEAD"] = "1"
                env["KAILLM_T2_LMHEAD_MODE"] = "sym4_i8"
            if fmt == "gguf":
                env["KAILLM_ACT_QUANT_MOE_MIN_R"] = "192"
        return TrustMeBroLevelSpec(
            level=9,
            name="tq25_topk5_med_spec",
            label="L9 TQ2.5 + TopK5",
            risk_tier="extreme",
            description=f"Aggressive act ({act_mode}) + MoE top-k 5 (mid) + TQ2.5 KV (QJL) + QSA 256 + medium relaxed MTP K={spec_k} + hmm3.",
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode=kv_mode,
            vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
            kv_bytes_factor=KV_MODE_MEMORY_FACTOR[kv_mode],
            kv_sink_tokens=16,
            kv_recent_tokens=64,
            mamba_cache_dtype="auto",
            qsa_budget=256,
            moe_topk=5,
            spec_mode="mtp_lossy_medium",
            spec_tokens=spec_k,
            spec_fallback="ngram",
            loop_breaker="hmm3",
            legacy_tmb_level=2,
            environment=env,
        )

    # L10: Full "Trust Me Bro" — max Act quant + MoE top-k 4 (mid) + TQ2.5 + QSA 128
    # + mamba-cache-dtype bfloat16 (guarded) + aggressive relaxed spec (K=7 on Blackwell,
    # staying within MAX_FUSED_GDN_MTP_TOKENS=8; K=6 on Ampere) + loop-breaker strong.
    act_mode = _act_full()
    kv_mode = "tq25"
    spec_k = 7 if is_blackwell else 6
    env.update({
        "KAILLM_QWEN4_KV_MODE": kv_mode,
        "KAILLM_QWEN4_KV_SINK_TOKENS": "8",
        "KAILLM_QWEN4_KV_RECENT_TOKENS": "64",
        "KAILLM_QWEN4_QSA_BUDGET": "128",
        "KAILLM_QWEN4_MOE_TOPK": "4",
        "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "2",
        "KAILLM_ACT_QUANT_MTP": mtp_quant,
        "KAILLM_ACT_QUANT_MTP_MOE": "1",
        "KAILLM_T2_I8_MOE": "0",
        "KAILLM_T2_FP8_MOE": "0",
    })
    env.update(_lossy_spec_env("aggressive"))
    if fmt != "humming":
        if has_fp8:
            env["KAILLM_ACT_QUANT_DENSE_FP8"] = "all"
            env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "16"
            env["KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M"] = "1"
            env["KAILLM_T2_Q4_DENSE"] = "1"
            env["KAILLM_T2_DENSE_MODE"] = "sym4_i8"
            env["KAILLM_T2_Q4_LMHEAD"] = "1"
            env["KAILLM_T2_LMHEAD_MODE"] = "sym4_i8"
        else:
            env["KAILLM_ACT_QUANT_DENSE_FP8"] = "int8_all"
            env["KAILLM_ACT_QUANT_DENSE_FP8_MIN_M"] = "17"
            env["KAILLM_T2_Q4_DENSE"] = "1"
            env["KAILLM_T2_DENSE_MODE"] = "sym4_i8"
            env["KAILLM_T2_Q4_LMHEAD"] = "1"
            env["KAILLM_T2_LMHEAD_MODE"] = "sym4_i8"
        if fmt == "gguf":
            env["KAILLM_ACT_QUANT_MOE_MIN_R"] = "128"
    return TrustMeBroLevelSpec(
        level=10,
        name="max_trust_me_bro",
        label="L10 Max TMB",
        risk_tier="extreme",
        description=f"Full Trust Me Bro: max act ({act_mode}) + MoE top-k 4 (mid) + TQ2.5 KV + QSA 128 + BF16 GDN state + aggressive relaxed MTP K={spec_k} + loop-breaker strong.",
        architecture="qwen4exp",
        checkpoint_format=fmt,
        capability=cap_str,
        activation_quant=act_mode,
        kv_mode=kv_mode,
        vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
        kv_bytes_factor=KV_MODE_MEMORY_FACTOR[kv_mode],
        kv_sink_tokens=8,
        kv_recent_tokens=64,
        mamba_cache_dtype="bfloat16",
        qsa_budget=128,
        moe_topk=4,
        spec_mode="mtp_lossy_aggressive",
        spec_tokens=spec_k,
        spec_fallback="ngram",
        loop_breaker="strong",
        legacy_tmb_level=3,
        environment=env,
    )


def resolve_trust_me_bro(
    level: int | str | bool | None,
    *,
    family: dict[str, Any] | None = None,
    capability: str | None = None,
) -> TrustMeBroLevelSpec:
    """Resolve `--trust-me-bro` level `0..10` for any supported kaiLLM architecture."""
    lvl = parse_trust_me_bro_level(level)
    fam = family or {}
    arch = str(fam.get("architecture") or "qwen4exp")
    fmt = _detect_checkpoint_format(fam)
    cap_str = str(capability or "12.0")

    if arch == "qwen4exp":
        return resolve_qwen4_level(lvl, capability=cap_str, checkpoint_format=fmt)

    # Inkling 2 Mini and other architectures preserve legacy 0..3 behavior cleanly
    # while allowing 0..10 on the CLI.
    legacy = min(lvl, 3)
    if lvl == 0:
        return TrustMeBroLevelSpec(
            level=0,
            name="exact_baseline",
            label="L0 Exact",
            risk_tier="exact",
            description="Exact baseline (no --trust-me-bro approximations).",
            architecture=arch,
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant="none",
            kv_mode="bf16",
            vllm_kv_cache_dtype="auto",
            kv_bytes_factor=1.00,
            kv_sink_tokens=0,
            kv_recent_tokens=0,
            mamba_cache_dtype="auto",
            qsa_budget=0,
            moe_topk=0,
            spec_mode="off",
            spec_tokens=0,
            spec_fallback="none",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment={"KAILLM_TRUST_ME_BRO_LEVEL": "0"},
        )
    tier_map = {
        1: ("inkling_tmb1", "L1 Balanced", "near_lossless", "Quest256 sparse attn + FP8/INT8 prefill MoE + W4A8/W5A8 dense & lm_head + exact spec."),
        2: ("inkling_tmb2", "L2 Aggressive", "aggressive", "Quest112 sparse attn + pass-aware MoE top-k + W4A8 lm_head + calibrated lossy spec."),
        3: ("inkling_tmb3", "L3 Wild", "extreme", "Quest64 sparse attn + aggressive MoE top-k + W4A8 drafter + wild anti-looping lossy spec."),
    }
    name, label, risk, desc = tier_map[legacy]
    return TrustMeBroLevelSpec(
        level=lvl,
        name=name if lvl <= 3 else f"{name}_l{lvl}",
        label=label if lvl <= 3 else f"L{lvl} (legacy {legacy})",
        risk_tier=risk,
        description=desc,
        architecture=arch,
        checkpoint_format=fmt,
        capability=cap_str,
        activation_quant="none",
        kv_mode="bf16",
        vllm_kv_cache_dtype="auto",
        kv_bytes_factor=1.00,
        kv_sink_tokens=0,
        kv_recent_tokens=0,
        mamba_cache_dtype="auto",
        qsa_budget=0,
        moe_topk=0,
        spec_mode="off",
        spec_tokens=0,
        spec_fallback="none",
        loop_breaker="off",
        legacy_tmb_level=legacy,
        environment={"KAILLM_TRUST_ME_BRO_LEVEL": str(lvl)},
    )


def estimate_qwen4_kv_factor(
    kv_mode: str | None,
    *,
    capability: str | None = None,
) -> float:
    """Return relative per-token QSA KV memory factor vs BF16 (1.00 = exact BF16)."""
    canon = normalize_kv_mode(kv_mode, capability=capability)
    return KV_MODE_MEMORY_FACTOR.get(canon, 1.00)


def all_levels(
    *,
    family: dict[str, Any] | None = None,
    capability: str | None = None,
) -> list[TrustMeBroLevelSpec]:
    """Return resolved specs for all 11 points (L0 exact + L1..L10)."""
    return [
        resolve_trust_me_bro(i, family=family, capability=capability)
        for i in range(MIN_TRUST_ME_BRO_LEVEL, MAX_TRUST_ME_BRO_LEVEL + 1)
    ]


def format_ladder_markdown(
    *,
    family: dict[str, Any] | None = None,
    capability: str | None = None,
) -> str:
    """Render a compact Markdown summary table of Levels 0..10 for a (model, GPU) pair."""
    specs = all_levels(family=family, capability=capability)
    lines = [
        "| Level | Name | Risk | Act Quant | KV Mode (Factor) | QSA Budget | MoE Top-K | Speculation | Loop Breaker |",
        "|---:|---|---|---|---:|---:|---:|---|---|",
    ]
    for s in specs:
        spec_str = "off" if s.spec_tokens == 0 else f"{s.spec_mode} (K={s.spec_tokens})"
        lines.append(
            f"| L{s.level} | `{s.name}` | {s.risk_tier} | `{s.activation_quant}` | "
            f"`{s.kv_mode}` ({s.kv_bytes_factor:.2f}x) | {s.qsa_budget} | {s.moe_topk} | "
            f"{spec_str} | `{s.loop_breaker}` |"
        )
    return "\n".join(lines)
