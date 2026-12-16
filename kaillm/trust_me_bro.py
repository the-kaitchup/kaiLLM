# SPDX-License-Identifier: Apache-2.0
"""10-level `--trust-me-bro` speed optimization ladder for kaiLLM.

Defines `Base` (`level=0`, stock lossless MTP K=3 baseline — NOT a speed level)
plus 10 distinct, empirically DP-spaced speed levels (`L1..L10`) spanning from
near-lossless confidence-gated speculation (`L1`, ~1.35-1.45x) up to maximum
trust-draft depth-skipped speed (`L10`, >=10.8x-11.8x Decode B=1, 15x-31.7x B=8)
across both Blackwell (`sm_120`, RTX 5090) and Ampere (`sm_86`, RTX 3090) and
all three Qwen4-35B-A3B checkpoint formats (`itq` Chimachima, `gguf` GSQ-RCO,
and `humming` Dokidoki).

All Qwen4 levels keep FP32 FlashInfer GDN recurrent states (`mamba_cache_dtype="auto"`,
`mamba_ssm_cache_dtype="auto"`) and protect prefill chunks cleanly (`DECODE_MAX_TOKENS=512`,
true decode-only gating).

Backward compatibility:
  - `--trust-me-bro` (bare flag) defaults to Level 1.
  - `--trust-me-bro 0 --spec-tokens 0` measures the optional No-MTP reference (`Ref`).
  - Inkling 2 Mini (`inkling2_loop` / `inkling2`) preserves exact legacy Level 1/2/3
    semantics via `KAILLM_TRUST_ME_BRO=1|2|3` (levels 4..10 map legacy Inkling knobs
    to 3 while still recording `KAILLM_TRUST_ME_BRO_LEVEL`).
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
    check never rejects custom QSA modes (`k8v8`, `k8v4`, `tq4`, `tq35`, `tq3`, `k4v2`,
    `tq25`) and QSA's sparse indexer keys remain BF16 while QSA K/V blocks are quantized
    via `KAILLM_QWEN4_KV_MODE` (+ optional `KAILLM_QWEN4_KV_EDGE_MODE`).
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
    if text in ("", "0", "off", "none", "false", "exact", "base"):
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
    """Concrete resolved configuration for `Base` (`level=0`) or `--trust-me-bro 1..10`."""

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
    mamba_ssm_cache_dtype: str  # "auto" (FP32 FlashInfer GDN)
    qsa_budget: int
    moe_topk: int
    spec_mode: str  # "off" | "mtp_lossless" | "mtp_confgate_*" | "mtp_trust_draft"
    spec_tokens: int
    spec_fallback: str  # "none" | "ngram"
    loop_breaker: str  # "off" | "hmm3" | "strong"
    legacy_tmb_level: int  # 0 for Qwen4 (explicit env vars); 0..3 for legacy Inkling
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


def estimate_qwen4_kv_factor(
    kv_mode: str | None,
    *,
    capability: str | None = None,
    edge_mode: str | None = None,
    edge_layers: int = 1,
    total_qsa_layers: int = 10,
) -> float:
    """Return relative per-token QSA KV memory factor vs BF16 (1.00 = exact BF16).

    Accounts for both the unquantized 320 B/tok/layer BF16 QSA indexer side caches
    and optional layer-adaptive PM-KVQ edge protection (`KAILLM_QWEN4_KV_EDGE_MODE`),
    which keeps `min(2 * edge_layers, total_qsa_layers)` edge QSA layers at `edge_mode`
    and the remaining interior QSA layers at `kv_mode`.
    """
    canon = normalize_kv_mode(kv_mode, capability=capability)
    base_b = KV_MODE_MAIN_BYTES_PER_HEAD.get(canon, 1024)
    if edge_mode and edge_layers > 0 and total_qsa_layers > 0:
        edge_canon = normalize_kv_mode(edge_mode, capability=capability)
        edge_b = KV_MODE_MAIN_BYTES_PER_HEAD.get(edge_canon, base_b)
        n_edge = min(2 * int(edge_layers), int(total_qsa_layers))
        n_mid = max(0, int(total_qsa_layers) - n_edge)
        avg_b = (n_mid * base_b + n_edge * edge_b) / float(total_qsa_layers)
        return round((2.0 * avg_b + 320.0) / (2.0 * 1024.0 + 320.0), 4)
    return KV_MODE_MEMORY_FACTOR.get(canon, 1.00)


def _confgate_env(
    *,
    conf_thr: str,
    tight_gap: str,
    max_gap: str,
    greedy_gap: str,
    beta: str,
) -> dict[str, str]:
    """Return Confidence-Gated Direct-Shortlist relaxed verification env vars (L1..L3).

    Runs directly on Qwen4 MTP via `RejectionSampler` -> `rejection_sampler_utils.py`:
    - Protects confident target predictions (`p_max >= conf_thr`) with tight gap tolerance.
    - Skips full-vocab draft softmax scans via `DIRECT_SHORTLIST=1`.
    - Keeps exact `rep3_same | pingpong4 | cyc3_rep | cyc4_rep` anti-loop guards active
      while dropping aggressive bigram blocking (`NO_BI_GUARD=1`, `EXACT_PERIOD=0`).
    """
    return {
        "KAILLM_T2_LOSSY_SPEC": "1",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1",
        "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
        "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
        "KAILLM_T2_SPEC_CONF_THR": conf_thr,
        "KAILLM_T2_SPEC_TIGHT_GAP": tight_gap,
        "KAILLM_T2_SPEC_MAX_GAP": max_gap,
        "KAILLM_T2_SPEC_GREEDY_GAP": greedy_gap,
        "KAILLM_T2_SPEC_BETA": beta,
    }


def _trust_draft_env() -> dict[str, str]:
    """Return Trust-Draft 1-row fast-verify env vars (L4..L10)."""
    return {
        "KAILLM_T2_LOSSY_SPEC": "1",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
        "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
    }


def resolve_qwen4_level(
    level: int,
    *,
    capability: str | None = None,
    checkpoint_format: str = "gguf",
) -> TrustMeBroLevelSpec:
    """Resolve Qwen4-35B-A3B (`qwen4exp`) `Base` (`0`) and `--trust-me-bro 1..10`.

    Empirically DP-spaced across RTX 5090 (`sm_120`, native FP8) and RTX 3090 (`sm_86`,
    native INT8) and uniform across all three checkpoint formats:
      - `itq`: Chimachima 12GB (ITQ trellis GGUF, embedded Q8_0 MTP)
      - `gguf`: GSQ-RCO IQ3_XXS / standard GGUF (embedded Q4_K MTP)
      - `humming`: Dokidoki 20GB (pure Humming safetensors + standalone MTP draft)
    """
    lvl = parse_trust_me_bro_level(level)
    cap_str = str(capability or "12.0")
    has_fp8 = supports_fp8_capability(cap_str)
    cap_t = parse_capability(cap_str)
    fmt = checkpoint_format if checkpoint_format in ("itq", "gguf", "humming") else "gguf"

    def _act_fast() -> str:
        if fmt == "humming":
            return "fp8_moe" if has_fp8 else "i8_moe"
        # On Blackwell (sm_100+/sm_120) and Ampere (sm_86), fused INT8 (`i8_row`)
        # strictly beats `fp8_row` on routed MoE (verified on RTX 5090 Chimachima).
        # Ada/Hopper GGUF keeps `fp8_row`.
        if fmt == "gguf" and (8, 9) <= cap_t < (10, 0):
            return "fp8_row"
        return "i8_row"

    mtp_quant = "u4_fp8" if has_fp8 else "u4"

    # Explicit guard rails across ALL levels: disable legacy Inkling T2 hooks so
    # Qwen4 Phase 2B env vars remain the sole source of truth and LMHEAD FP8 never
    # triggers below M=16.
    base_guards: dict[str, str] = {
        "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
        "KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M": "16",
        "KAILLM_T2_Q4_DENSE": "0",
        "KAILLM_T2_Q4_LMHEAD": "0",
        "KAILLM_T2_I8_MOE": "0",
        "KAILLM_T2_FP8_MOE": "0",
    }

    if lvl == 0:
        # Base (NOT a speed level): stock Lossless MTP K=3 + exact BF16 KV + exact activations.
        # Pass `--spec-tokens 0` alongside `--trust-me-bro 0` for the optional No-MTP Ref.
        env = {
            **base_guards,
            "KAILLM_QWEN4_KV_MODE": "bf16",
            "KAILLM_QWEN4_QSA_BUDGET": "2048",
            "KAILLM_QWEN4_MOE_TOPK": "8",
            "KAILLM_T2_LOSSY_SPEC": "0",
            "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        }
        return TrustMeBroLevelSpec(
            level=0,
            name="base_lossless_mtp",
            label="Base Lossless MTP",
            risk_tier="exact",
            description="Stock baseline: exact BF16 activations & KV cache, QSA budget=2048, MoE top_k=8, FP32 GDN, lossless MTP K=3.",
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
            mamba_ssm_cache_dtype="auto",
            qsa_budget=2048,
            moe_topk=8,
            spec_mode="mtp_lossless",
            spec_tokens=3,
            spec_fallback="none",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment=env,
        )

    act_mode = _act_fast()

    # Shared prefill dense FP8 acceleration on sm_89+ (non-humming); off on Ampere sm_86.
    dense_fast: dict[str, str] = {}
    if fmt != "humming":
        dense_fast = {
            "KAILLM_ACT_QUANT_DENSE_FP8": "prenorm" if has_fp8 else "off",
            "KAILLM_ACT_QUANT_DENSE_FP8_MIN_M": "16",
        }

    def _mtp_env(
        *,
        moe_topk: int,
        qsa_budget: int,
        lmhead_quant: str,
        shortlist: int,
        repeat_penalty: str,
    ) -> dict[str, str]:
        return {
            "KAILLM_ACT_QUANT_MTP": mtp_quant,
            "KAILLM_ACT_QUANT_MTP_MOE": "1",
            "KAILLM_QWEN4_MTP_MOE_QUANT": "q4_0",
            "KAILLM_QWEN4_MTP_DENSE_MODE": "sym4_i8",
            "KAILLM_QWEN4_MTP_MOE_TOPK": str(moe_topk),
            "KAILLM_QWEN4_MTP_QSA_BUDGET": str(qsa_budget),
            "KAILLM_QWEN4_MTP_LMHEAD_QUANT": lmhead_quant,
            "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": str(shortlist),
            "KAILLM_QWEN4_MTP_REPEAT_PENALTY": repeat_penalty,
        }

    def _lmhead_env(quant: str) -> dict[str, str]:
        return {
            "KAILLM_QWEN4_LMHEAD_QUANT": quant,
            "KAILLM_T2_Q5_LM_HEAD": "1",
        }

    def _build(
        *,
        name: str,
        label: str,
        risk_tier: str,
        description: str,
        kv_mode: str,
        kv_edge_mode: str | None,
        sink: int,
        recent: int,
        qsa_budget: int,
        moe_topk: int,
        spec_mode: str,
        spec_tokens: int,
        loop_breaker: str,
        lmhead_quant: str,
        mtp_cfg: dict[str, str],
        verify_env: dict[str, str],
        extra_env: dict[str, str] | None = None,
        sym4_dense: bool = False,
    ) -> TrustMeBroLevelSpec:
        env = {
            **base_guards,
            **dense_fast,
            **_lmhead_env(lmhead_quant),
            **mtp_cfg,
            **verify_env,
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": str(sink),
            "KAILLM_QWEN4_KV_RECENT_TOKENS": str(recent),
            "KAILLM_QWEN4_QSA_BUDGET": str(qsa_budget),
            "KAILLM_QWEN4_MOE_TOPK": str(moe_topk),
            "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
        }
        if kv_edge_mode:
            env["KAILLM_QWEN4_KV_EDGE_MODE"] = kv_edge_mode
        if sym4_dense and fmt != "humming":
            env["KAILLM_ACT_QUANT_DENSE"] = "sym4_i8"
        if extra_env:
            env.update(extra_env)
        return TrustMeBroLevelSpec(
            level=lvl,
            name=name,
            label=label,
            risk_tier=risk_tier,
            description=description,
            architecture="qwen4exp",
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant=act_mode,
            kv_mode=kv_mode,
            vllm_kv_cache_dtype=kv_mode_to_vllm_dtype(kv_mode, architecture="qwen4exp"),
            kv_bytes_factor=estimate_qwen4_kv_factor(
                kv_mode, capability=cap_str, edge_mode=kv_edge_mode
            ),
            kv_sink_tokens=sink,
            kv_recent_tokens=recent,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            qsa_budget=qsa_budget,
            moe_topk=moe_topk,
            spec_mode=spec_mode,
            spec_tokens=spec_tokens,
            spec_fallback="ngram",
            loop_breaker=loop_breaker,
            legacy_tmb_level=0,
            environment=env,
        )

    # ------------------------------------------------------------------
    # L1..L3: Full-40L Confidence-Gated Direct-Shortlist Quality Tiers
    # ------------------------------------------------------------------
    if lvl == 1:
        # L1 (~1.35-1.45x B=1, 85-95% LongCtx): PM-KVQ k4v2+edge k8v4, QSA=512, top_k=5,
        # sharp MTP(k8, u4-32k, rpen=0), ConfGate(0.85, tight=0.35, gap=1.8/0.5), K=6.
        return _build(
            name="confgate_k6_k4v2",
            label="L1 ConfGate K6",
            risk_tier="near_lossless",
            description=(
                f"Full-40L {act_mode} + PM-KVQ k4v2 (edge k8v4) + QSA 512 + MoE top_k=5 + u4 lm_head "
                "+ sharp Q4 MTP K=6 + gentle ConfGate + hmm3."
            ),
            kv_mode="k4v2",
            kv_edge_mode="k8v4",
            sink=16,
            recent=128,
            qsa_budget=512,
            moe_topk=5,
            spec_mode="mtp_confgate_gentle",
            spec_tokens=6,
            loop_breaker="hmm3",
            lmhead_quant="u4",
            mtp_cfg=_mtp_env(moe_topk=8, qsa_budget=1024, lmhead_quant="u4", shortlist=32768, repeat_penalty="0"),
            verify_env=_confgate_env(conf_thr="0.85", tight_gap="0.35", max_gap="1.8", greedy_gap="0.5", beta="2.0"),
        )

    if lvl == 2:
        # L2 (~1.7-1.9x B=1, 70-85% LongCtx): p42 + PM-KVQ (tq25 + edge k4v2 = 5.61x main KV),
        # QSA=256, Full-40L top_k=4, sharp MTP(k8, u4-32k, rpen=0), ConfGate(0.88, tight=0.35, gap=2.5/1.2), K=8.
        return _build(
            name="confgate_k8_pmkvq",
            label="L2 ConfGate K8",
            risk_tier="balanced",
            description=(
                f"Full-40L {act_mode} + PM-KVQ tq25 (edge k4v2, 5.61x KV) + QSA 256 + MoE top_k=4 + u4 lm_head "
                "+ sharp Q4 MTP K=8 + balanced ConfGate + hmm3."
            ),
            kv_mode="tq25",
            kv_edge_mode="k4v2",
            sink=16,
            recent=128,
            qsa_budget=256,
            moe_topk=4,
            spec_mode="mtp_confgate_balanced",
            spec_tokens=8,
            loop_breaker="hmm3",
            lmhead_quant="u4",
            mtp_cfg=_mtp_env(moe_topk=8, qsa_budget=1024, lmhead_quant="u4", shortlist=32768, repeat_penalty="0"),
            verify_env=_confgate_env(conf_thr="0.88", tight_gap="0.35", max_gap="2.5", greedy_gap="1.2", beta="3.0"),
        )

    if lvl == 3:
        # L3 (~2.2-2.5x B=1, 35-55% LongCtx): p43 + PM-KVQ (tq25 + edge k4v2), QSA=256,
        # Full-40L top_k=4 + BTE=48, MTP(k4, u4-16k, rpen=1.15 anti-loop), ConfGate(0.92, tight=0.55, gap=3.0/1.5), K=11.
        return _build(
            name="confgate_k11_bte48",
            label="L3 ConfGate K11",
            risk_tier="balanced",
            description=(
                f"Full-40L {act_mode} + PM-KVQ tq25 (edge k4v2) + QSA 256 + MoE top_k=4 + BTE=48 + u4 lm_head "
                "+ Q4 MTP K=11 + fast ConfGate + hmm3."
            ),
            kv_mode="tq25",
            kv_edge_mode="k4v2",
            sink=16,
            recent=128,
            qsa_budget=256,
            moe_topk=4,
            spec_mode="mtp_confgate_fast",
            spec_tokens=11,
            loop_breaker="hmm3",
            lmhead_quant="u4",
            mtp_cfg=_mtp_env(moe_topk=4, qsa_budget=1024, lmhead_quant="u4", shortlist=16384, repeat_penalty="1.15"),
            verify_env=_confgate_env(conf_thr="0.92", tight_gap="0.55", max_gap="3.0", greedy_gap="1.5", beta="4.5"),
            extra_env={"KAILLM_QWEN4_MOE_BATCH_TOP_E": "48"},
        )

    # ------------------------------------------------------------------
    # L4..L10: Progressive Depth-Skipped Trust-Draft Turbo -> Max TMB (>=10x)
    # ------------------------------------------------------------------
    if lvl == 4:
        # L4 (~3.0-3.4x B=1): keep:30 layers + K=10 + top_k=3 + PM-KVQ (tq25 + edge k4v2) + QSA=256
        # + u4 lm_head (NO sym4_i8 dense so L4 stays identical across ITQ/GGUF/Humming!).
        return _build(
            name="turbo_keep30_k10",
            label="L4 Turbo K10",
            risk_tier="fast",
            description=(
                f"Turbo depth keep:30 + {act_mode} + PM-KVQ tq25 (edge k4v2) + QSA 256 + MoE top_k=3 + u4 lm_head "
                "+ Q4 MTP(k2, u4-16k) K=10 + trust-draft + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode="k4v2",
            sink=16,
            recent=96,
            qsa_budget=256,
            moe_topk=3,
            spec_mode="mtp_trust_draft",
            spec_tokens=10,
            loop_breaker="strong",
            lmhead_quant="u4",
            mtp_cfg=_mtp_env(moe_topk=2, qsa_budget=512, lmhead_quant="u4", shortlist=16384, repeat_penalty="2.5"),
            verify_env=_trust_draft_env(),
            extra_env={"KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:30"},
            sym4_dense=False,
        )

    if lvl == 5:
        # L5 (~3.6-4.4x B=1): p44 — keep:24 layers + K=12 + top_k=3 + tq25 + QSA=256 + u4 lm_head.
        return _build(
            name="turbo_keep24_k12",
            label="L5 Turbo K12",
            risk_tier="fast",
            description=(
                f"Turbo depth keep:24 + {act_mode} + tq25 KV + QSA 256 + MoE top_k=3 + u4 lm_head "
                "+ Q4 MTP(k2, u4-16k) K=12 + trust-draft + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            sink=16,
            recent=96,
            qsa_budget=256,
            moe_topk=3,
            spec_mode="mtp_trust_draft",
            spec_tokens=12,
            loop_breaker="strong",
            lmhead_quant="u4",
            mtp_cfg=_mtp_env(moe_topk=2, qsa_budget=512, lmhead_quant="u4", shortlist=16384, repeat_penalty="2.5"),
            verify_env=_trust_draft_env(),
            extra_env={"KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:24"},
            sym4_dense=True,
        )

    if lvl == 6:
        # L6 (~5.2-5.9x B=1): merged p45/p08 — keep:18 layers + K=15 + top_k=2 + tq25 + QSA=192 + u4 lm_head.
        return _build(
            name="turbo_keep18_k15",
            label="L6 Turbo K15",
            risk_tier="aggressive",
            description=(
                f"Turbo depth keep:18 + {act_mode} + tq25 KV + QSA 192 + MoE top_k=2 + u4 lm_head "
                "+ Q4 MTP(k2, u4-16k) K=15 + trust-draft + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            sink=16,
            recent=64,
            qsa_budget=192,
            moe_topk=2,
            spec_mode="mtp_trust_draft",
            spec_tokens=15,
            loop_breaker="strong",
            lmhead_quant="u4",
            mtp_cfg=_mtp_env(moe_topk=2, qsa_budget=512, lmhead_quant="u4", shortlist=16384, repeat_penalty="2.5"),
            verify_env=_trust_draft_env(),
            extra_env={"KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:18"},
            sym4_dense=True,
        )

    if lvl == 7:
        # L7 (~6.6-7.2x B=1): keep:12 layers + K=17 + top_k=2 + tq25 + QSA=192 + u4 lm_head + MTP(k1).
        return _build(
            name="hyper_keep12_k17",
            label="L7 Hyper K17",
            risk_tier="aggressive",
            description=(
                f"Hyper depth keep:12 + {act_mode} + tq25 KV + QSA 192 + MoE top_k=2 + u4 lm_head "
                "+ nano Q4 MTP(k1, u4-16k) K=17 + trust-draft + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            sink=16,
            recent=64,
            qsa_budget=192,
            moe_topk=2,
            spec_mode="mtp_trust_draft",
            spec_tokens=17,
            loop_breaker="strong",
            lmhead_quant="u4",
            mtp_cfg=_mtp_env(moe_topk=1, qsa_budget=128, lmhead_quant="u4", shortlist=16384, repeat_penalty="2.5"),
            verify_env=_trust_draft_env(),
            extra_env={"KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:12"},
            sym4_dense=True,
        )

    if lvl == 8:
        # L8 (~8.0-8.6x B=1): p09-class — keep:9 layers + K=20 + top_k=2 + tq25 + QSA=128 + u4 lm_head + MTP(k1).
        return _build(
            name="hyper_keep9_k20",
            label="L8 Hyper K20",
            risk_tier="extreme",
            description=(
                f"Hyper depth keep:9 + {act_mode} + tq25 KV + QSA 128 + MoE top_k=2 + u4 lm_head "
                "+ nano Q4 MTP(k1, u4-16k) K=20 + trust-draft + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            sink=16,
            recent=64,
            qsa_budget=128,
            moe_topk=2,
            spec_mode="mtp_trust_draft",
            spec_tokens=20,
            loop_breaker="strong",
            lmhead_quant="u4",
            mtp_cfg=_mtp_env(moe_topk=1, qsa_budget=128, lmhead_quant="u4", shortlist=16384, repeat_penalty="2.5"),
            verify_env=_trust_draft_env(),
            extra_env={"KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:9"},
            sym4_dense=True,
        )

    if lvl == 9:
        # L9 (~9.6-10.3x B=1): p10 — keep:6 layers + K=23 + top_k=2 (edges=1) + tq25 + QSA=128 + u3 lm_head.
        return _build(
            name="ultra_keep6_k23",
            label="L9 Ultra K23",
            risk_tier="extreme",
            description=(
                f"Ultra depth keep:6 + {act_mode} + tq25 KV + QSA 128 + MoE top_k=2 (edges=1) + u3 lm_head "
                "+ nano Q4 MTP(k1, u4-16k) K=23 + trust-draft + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            sink=8,
            recent=64,
            qsa_budget=128,
            moe_topk=2,
            spec_mode="mtp_trust_draft",
            spec_tokens=23,
            loop_breaker="strong",
            lmhead_quant="u3",
            mtp_cfg=_mtp_env(moe_topk=1, qsa_budget=128, lmhead_quant="u4", shortlist=16384, repeat_penalty="2.5"),
            verify_env=_trust_draft_env(),
            extra_env={
                "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:6",
                "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "1",
            },
            sym4_dense=True,
        )

    # L10 (11.5x B=1 / 31.2x B=8 on RTX 5090; 11.8x B=1 / 14.8x B=8 on RTX 3090):
    # p12 — keep:4 layers + K=31 + top_k=1 (edges=1) + SKIP_PLE_ON_DECODE + tq25 + QSA=64 + u3 lm_head + FP32 GDN!
    return _build(
        name="max_tmb_keep4_k31",
        label="L10 Max TMB K31",
        risk_tier="extreme",
        description=(
            f"Max Trust Me Bro: depth keep:4 + skip PLE + {act_mode} + tq25 KV + QSA 64 + MoE top_k=1 (edges=1) "
            "+ u3 lm_head + nano Q4 MTP(k1, u3-16k) K=31 + FP32 GDN + trust-draft + strong loop-breaker."
        ),
        kv_mode="tq25",
        kv_edge_mode=None,
        sink=8,
        recent=64,
        qsa_budget=64,
        moe_topk=1,
        spec_mode="mtp_trust_draft",
        spec_tokens=31,
        loop_breaker="strong",
        lmhead_quant="u3",
        mtp_cfg=_mtp_env(moe_topk=1, qsa_budget=64, lmhead_quant="u3", shortlist=16384, repeat_penalty="2.5"),
        verify_env=_trust_draft_env(),
        extra_env={
            "KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:4",
            "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "1",
            "KAILLM_QWEN4_SKIP_PLE_ON_DECODE": "1",
        },
        sym4_dense=True,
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
            label="Base Exact",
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
            mamba_ssm_cache_dtype="auto",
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
        mamba_ssm_cache_dtype="auto",
        qsa_budget=0,
        moe_topk=0,
        spec_mode="off",
        spec_tokens=0,
        spec_fallback="none",
        loop_breaker="off",
        legacy_tmb_level=legacy,
        environment={"KAILLM_TRUST_ME_BRO_LEVEL": str(lvl)},
    )


def all_levels(
    *,
    family: dict[str, Any] | None = None,
    capability: str | None = None,
) -> list[TrustMeBroLevelSpec]:
    """Return resolved specs for all 11 points (Base + L1..L10)."""
    return [
        resolve_trust_me_bro(i, family=family, capability=capability)
        for i in range(MIN_TRUST_ME_BRO_LEVEL, MAX_TRUST_ME_BRO_LEVEL + 1)
    ]


def format_ladder_markdown(
    *,
    family: dict[str, Any] | None = None,
    capability: str | None = None,
) -> str:
    """Render a plain-English Markdown summary table of Base + L1..L10 with strictly one value per cell."""
    specs = all_levels(family=family, capability=capability)
    lines = [
        "| Level | Profile | Risk Tier | Activation Quant | KV Cache | KV Edge | KV Factor | QSA Budget | MoE Top-K | Decode Layers | Speculation Mode | Spec Tokens | Loop Breaker |",
        "|---|---|---|---|---|---|---:|---:|---:|---|---|---:|---|",
    ]
    for s in specs:
        lvl_tag = "Base" if s.level == 0 else f"L{s.level}"
        kv_edge = s.environment.get("KAILLM_QWEN4_KV_EDGE_MODE") or "-"
        dec_layers = s.environment.get("KAILLM_QWEN4_SKIP_DECODE_LAYERS") or "all:40"
        lines.append(
            f"| {lvl_tag} | `{s.name}` | {s.risk_tier} | `{s.activation_quant}` | "
            f"`{s.kv_mode}` | `{kv_edge}` | {s.kv_bytes_factor:.2f}x | {s.qsa_budget} | "
            f"{s.moe_topk} | `{dec_layers}` | `{s.spec_mode}` | {s.spec_tokens} | `{s.loop_breaker}` |"
        )
    return "\n".join(lines)
