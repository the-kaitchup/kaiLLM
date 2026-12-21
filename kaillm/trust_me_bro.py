# SPDX-License-Identifier: Apache-2.0
"""10-level `--trust-me-bro` pure 3-axis speed optimization ladder for kaiLLM.

Defines `Base` (`level=0`, stock lossless MTP K=3 baseline — NOT a speed level)
plus 10 distinct, empirically verified speed levels (`L1..L10`) spanning from
near-lossless KV + 8-bit activation + tight ConfGate (`L1`) up to full 4-bit
MXFP4/INT4 activation + TurboQuant 2.5-bit KV + windowed QSA prefill + tiered
high-K speculation (`L10`) across Blackwell (`sm_120`, RTX 5090) and Ampere
(`sm_86`, RTX 3090) and all three Qwen4-35B-A3B checkpoint formats (`itq`
Chimachima, `gguf` GSQ-RCO, and `humming` Dokidoki).

Core invariants (strictly enforced across ALL 66 `(cap × format × level)` specs):
  - **ZERO target weight modification & ZERO persistent weight shadows**:
    Every target checkpoint keeps 100% of its exact original weights untouched
    (Chimachima ITQ + Q6_K, GSQ-RCO IQ3_XXS + Q6_K, Dokidoki Humming + BF16).
    Weight quantization/shortlisting is allowed **ONLY** on speculators/drafters
    (MTP, DFlash2).
  - **ZERO target model pruning**: All 40 target layers, all MoE `top_k=8`
    experts, all GDN/QSA layers, and all PLE/Engram paths execute unconditionally
    in both prefill and decode (`KAILLM_QWEN4_MOE_TOPK=8`, zero `SKIP_*` flags).
  - **Pure 3-Axis Optimization Only**:
      1. Axis A (Pure Activation-Only Quant & Zero-Shadow Prefill TC): MoE
         `i8_row -> mxfp4_row` (`sm_100+`) / `i4_row` (`sm_75..sm_89`) +
         zero-shadow ephemeral L2-chunked `KAILLM_ACT_QUANT_DENSE_PREFILL_TC`
         (`off` Base/L1 -> `bf16` L2 -> `auto` [`fp8` 5090 / `int8` 3090] L3..L10,
         `MIN_M=256`, 0 persistent weight bytes; skipped automatically on Humming);
         Humming `fp8_moe/i8_moe -> fp8_all/i8_all -> mxfp4_moe/i4_moe`.
      2. Axis B (Pure KV Cache, Recurrent State & LongCtx-Safe QSA Attention):
         FP32 FlashInfer GDN (`mamba_cache_dtype="auto"`,
         `mamba_ssm_cache_dtype="auto"`) with bit-exact `KAILLM_GDN_SINGLE_SLOT=1`,
         QSA KV `bf16 -> k8v4 -> k4v2/k8v4 -> tq25/k4v2 -> tq25` (`KV_SINK=16`,
         `KV_RECENT >= 64`), decode `QSA_BUDGET 2048 -> 128`, Fresh-BF16 TC QSA
         prefill (`KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL=1`), `fp8` indexer KV
         (`sm_89+`), and LongCtx-safe progressive `grouped_topk` prefill
         (`exact` Base/L1 -> `G=4` L2 -> `G=8` L3..L4 -> `G=16` L5..L8 ->
         `G=24` L9 -> `G=32` L10, `EXACT_TAIL=64`; NEVER `window`!).
      3. Axis C (MTP Turbo 1-CG / DFlash2-W4A16 & Bounded Tiered Verification):
         Sharp `MTP_MOE_TOPK=8` (`q4_0` 2-kernel fused draft MoE, `u4` W4A16
         draft dense, `u4` 32k->16k shortlisted draft `lm_head`, O(1) MTP QSA
         Index-Share, 1-kernel step loop & sampler, `WAIT_PENALTY=2.5`) or
         `DFlash2-W4A16 K<=7` on Dokidoki Humming, paired with bounded
         `CRIT_MODE=all -> math_key_stop -> math_stop -> digits_stop`
         (`PROTECT_STOP=1`, `PROTECT_CRITICAL=1`, `PROTECT_HESITATION=1`),
         zero-distortion 3-token repeat guard (no `MTP_REPEAT_PENALTY`), and
         `loop_breaker=strong`.

Backward compatibility:
  - `--trust-me-bro` (bare flag) defaults to Level 1.
  - `--trust-me-bro 0 --spec-tokens 0` measures the optional No-MTP reference (`Ref`).
  - Inkling 2 Mini (`inkling2_loop` / `inkling2`) preserves exact legacy Level 1/2/3
    semantics via `KAILLM_TRUST_ME_BRO=1|2|3`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

MAX_TRUST_ME_BRO_LEVEL = 10
MIN_TRUST_ME_BRO_LEVEL = 0

# Single switch controlling speculator/drafter-only compression (target weights
# are NEVER modified regardless of this flag).
_ALLOW_DRAFT_QUANT: bool = True

# Canonical multi-speculator backends & default Qwen4-35B-A3B DFlash2 drafters.
SPECULATOR_METHODS: tuple[str, ...] = ("mtp", "dflash", "ngram_gpu", "ngram", "none")
DFLASH2_DEFAULT_MODEL = "quant-mind/Qwen4-35B-A3B-DFlash2-W4A16"
DFLASH2_BF16_MODEL = "RadixArk/Qwen4-35B-A3B-Dflash2"


def speculator_display_name(spec_method: str | None, spec_tokens: int | None = None) -> str:
    """Plain-English single-cell label for the active speculator backend."""
    if spec_tokens is not None and int(spec_tokens) <= 0:
        return "Off"
    m = str(spec_method or "none").strip().lower()
    if m in ("", "none", "off"):
        return "Off"
    if m == "mtp":
        return "MTP"
    if m in ("dflash", "dflash2"):
        return "DFlash2"
    if m == "dspark":
        return "DSpark"
    if m == "ngram_gpu":
        return "NgramGPU"
    if m == "ngram":
        return "Ngram"
    return m


def build_speculative_config(
    spec_method: str | None,
    spec_tokens: int,
    *,
    spec_model: str | None = None,
    lookup_min: int = 2,
    lookup_max: int = 5,
) -> dict[str, Any] | None:
    """Construct a valid vLLM `--speculative-config` dict for `mtp`, `dflash`, `ngram_gpu`, or `ngram`."""
    m = str(spec_method or "none").strip().lower()
    k = int(spec_tokens or 0)
    if k <= 0 or m in ("", "none", "off"):
        return None
    if m == "mtp":
        cfg: dict[str, Any] = {"method": "mtp", "num_speculative_tokens": k}
        if spec_model:
            cfg["model"] = str(spec_model)
        return cfg
    if m in ("dflash", "dflash2"):
        model_ref = str(spec_model or DFLASH2_DEFAULT_MODEL)
        return {
            "method": "dflash",
            "model": model_ref,
            "num_speculative_tokens": k,
            "draft_load_config": {"load_format": "auto"},
        }
    if m in ("ngram_gpu", "ngram"):
        return {
            "method": m,
            "num_speculative_tokens": k,
            "prompt_lookup_min": int(lookup_min),
            "prompt_lookup_max": int(lookup_max),
        }
    raise ValueError(f"Unsupported speculator method {spec_method!r}; expected one of {SPECULATOR_METHODS}")


def estimate_dflash_vram_bytes(
    spec_model: str | None = None,
    *,
    max_num_seqs: int = 8,
) -> int:
    """Estimate total GPU VRAM for Qwen4 DFlash2 drafter weights + 5x sw=2048 BF16 KV + scratch.

    DFlash2-W4A16 (`quant-mind/Qwen4-35B-A3B-DFlash2-W4A16`): ~0.38 GiB weights.
    DFlash2-BF16 (`RadixArk/Qwen4-35B-A3B-Dflash2`): ~0.79 GiB weights.
    Sliding-window KV (`5` layers × `2048` tokens × `5.1 KB/tok` ≈ `52 MiB/seq` capped at
    `max_num_seqs` + ~256 MiB graph/activation scratch). Notably drops MTP's 11th QSA layer!
    """
    mib = 1024 * 1024
    ref = str(spec_model or DFLASH2_DEFAULT_MODEL).lower()
    is_bf16 = ("bf16" in ref or "radixark" in ref) and not any(
        tok in ref for tok in ("w4", "int4", "q4", "gptq", "awq", "fp8")
    )
    weight_bytes = 810 * mib if is_bf16 else 400 * mib
    # 5 layers * 2048 window * ~5.1 KiB/tok (~10.5 MiB/seq across 5 layers) + 256 MiB CG scratch
    sw_kv_bytes = min(max(int(max_num_seqs), 1), 16) * 24 * mib
    return weight_bytes + sw_kv_bytes + 256 * mib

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
    spec_mode: str  # "off" | "mtp_lossless" | "mtp_confgate_*" | "mtp_trust_draft" | "dflash_*" | "ngram_gpu"
    spec_tokens: int
    spec_fallback: str  # "none" | "ngram" | "ngram_gpu"
    loop_breaker: str  # "off" | "hmm3" | "strong"
    legacy_tmb_level: int  # 0 for Qwen4 (explicit env vars); 0..3 for legacy Inkling
    environment: dict[str, str] = field(default_factory=dict)
    spec_method: str = "mtp"  # "mtp" | "dflash" | "ngram_gpu" | "none"
    spec_model: str | None = None  # optional external draft/DFlash2 repo or path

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
    crit_mode: str = "all",
    crit_gap: str = "0.0",
    conf_thr: str | None = None,
    tight_gap: str | None = None,
    max_gap: str | None = None,
    greedy_gap: str | None = None,
    beta: str | None = None,
    accept_noncrit: bool = False,
    noncrit_gap: str | None = None,
    exact_period: str = "16",
) -> dict[str, str]:
    """Return Bounded Tiered Critical-Token ConfGate verification env vars (L1..L10).

    Runs directly on Qwen4 MTP / DFlash2 via `RejectionSampler` -> `rejection_sampler_utils.py`:
    - Protects stop tokens (`PROTECT_STOP=1`) and critical tokens (`PROTECT_CRITICAL=1`,
      `CRIT_MODE=all` on L1..L2 -> `math_stop` with bounded `CRIT_GAP` on L3..L10).
    - Relies on the zero-distortion 3-token repeat guard (`prev1|prev2|prev3`) instead of
      distorting logit repeat penalties (`MTP_REPEAT_PENALTY` is never enabled).
    - Keeps `KAILLM_T2_LOSSY_ACCEPT_ALL="0"` strictly across all levels (no blind trust-draft).
    - Skips full-vocab draft softmax scans on MTP via `DIRECT_SHORTLIST=1` (automatically
      overridden to `"0"` by `serve.py` when running DFlash2 or NgramGPU).
    """
    env: dict[str, str] = {
        "KAILLM_T2_LOSSY_SPEC": "1",
        "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
        "KAILLM_T2_SPEC_CONF_GATE": "1",
        "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
        "KAILLM_T2_SPEC_NO_BI_GUARD": "1",
        "KAILLM_T2_SPEC_EXACT_PERIOD": exact_period,
        "KAILLM_T2_SPEC_PROTECT_STOP": "1",
        "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
        "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
        "KAILLM_T2_SPEC_CRIT_MODE": crit_mode,
        "KAILLM_T2_SPEC_CRIT_GAP": crit_gap,
    }
    if accept_noncrit:
        env["KAILLM_T2_SPEC_ACCEPT_NONCRIT"] = "1"
        if noncrit_gap is not None:
            env["KAILLM_T2_SPEC_NONCRIT_GAP"] = noncrit_gap
    else:
        if conf_thr is not None:
            env["KAILLM_T2_SPEC_CONF_THR"] = conf_thr
        if tight_gap is not None:
            env["KAILLM_T2_SPEC_TIGHT_GAP"] = tight_gap
        if max_gap is not None:
            env["KAILLM_T2_SPEC_MAX_GAP"] = max_gap
        if greedy_gap is not None:
            env["KAILLM_T2_SPEC_GREEDY_GAP"] = greedy_gap
        if beta is not None:
            env["KAILLM_T2_SPEC_BETA"] = beta
    return env


def resolve_qwen4_level(
    level: int,
    *,
    capability: str | None = None,
    checkpoint_format: str = "gguf",
) -> TrustMeBroLevelSpec:
    """Resolve Qwen4-35B-A3B (`qwen4exp`) `Base` (`0`) and `--trust-me-bro 1..10`.

    Pure 3-axis ladder — target checkpoint weights and target model architecture
    (40 layers, MoE top_k=8, GDN/QSA, PLE/Engram) are 100% untouched across ALL
    levels. Adapts cleanly across RTX 5090 (`sm_120`), RTX 3090 (`sm_86`), and
    all three checkpoint formats:
      - `itq`: Chimachima 12GB (ITQ trellis GGUF, embedded Q8_0 MTP)
      - `gguf`: GSQ-RCO IQ3_XXS / standard GGUF (embedded Q4_K MTP)
      - `humming`: Dokidoki 20GB (pure Humming safetensors + DFlash2 / standalone MTP)
    """
    lvl = parse_trust_me_bro_level(level)
    cap_str = str(capability or "12.0")
    has_fp8 = supports_fp8_capability(cap_str)
    cap_t = parse_capability(cap_str)
    is_blackwell = cap_t >= (10, 0) if cap_t != (0, 0) else True
    has_int4_tc = (7, 5) <= cap_t < (9, 0)
    fmt = checkpoint_format if checkpoint_format in ("itq", "gguf", "humming") else "gguf"

    def _act_for_level(lv: int) -> str:
        if lv == 0:
            return "none"
        if fmt == "humming":
            # compatible-vllm's HummingMoEMethod supports 8-bit dynamic activations
            # (fp8_moe/fp8_all on sm_89+, i8_moe/i8_all on sm_86); 4-bit MoE activations
            # (mxfp4_moe/i4_moe) are unsupported by Humming schema.
            if lv <= 2:
                return "fp8_moe" if has_fp8 else "i8_moe"
            return "fp8_all" if has_fp8 else "i8_all"

        # GGUF (GSQ-RCO) & ITQ (Chimachima):
        #   - L1..L3: universal fused INT8 MoE (`i8_row`; `fp8_row` on Ada/Hopper GGUF)
        #   - L4: `mxfp4_row` on Blackwell (sm_100+), `i8_row` on Ampere (sm_86)
        #   - L5..L10: 4-bit activation quant (`mxfp4_row` on sm_100+, `i4_row` on sm_75..sm_89)
        if lv <= 3:
            if fmt == "gguf" and (8, 9) <= cap_t < (10, 0):
                return "fp8_row"
            return "i8_row"
        if lv == 4:
            if is_blackwell:
                return "mxfp4_row"
            if fmt == "gguf" and (8, 9) <= cap_t < (10, 0):
                return "fp8_row"
            return "i8_row"
        if is_blackwell:
            return "mxfp4_row"
        if has_int4_tc:
            return "i4_row"
        return "fp8_row" if has_fp8 else "i8_row"

    mtp_quant = "u4_fp8" if has_fp8 else "u4"

    # Explicit guard rails across ALL levels: ZERO target weight re-quantization,
    # ZERO persistent dense/lm_head weight shadows, ZERO target MoE/layer pruning!
    base_guards: dict[str, str] = {
        "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
        "KAILLM_ACT_QUANT_DENSE_FP8": "off",
        "KAILLM_ACT_QUANT_DENSE_HADAMARD": "0",
        "KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M": "16",
        "KAILLM_QWEN4_MOE_TOPK": "8",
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
            spec_method="mtp",
            spec_model=None,
        )

    act_mode = _act_for_level(lvl)

    def _mtp_env(
        *,
        qsa_budget: int,
        shortlist: int,
        wait_penalty: str = "2.5",
    ) -> dict[str, str]:
        # MTP Turbo 1-CG (8fe501a): sharp MTP_MOE_TOPK=8, 2-kernel fused Q4_0 MoE,
        # W4A16 u4 draft dense (drops 6 Triton quant launches/step), u4 shortlisted
        # draft lm_head, O(1) MTP QSA Index-Share, 1-kernel step loop & sampler.
        # No MTP_REPEAT_PENALTY: relies on zero-distortion 3-token repeat guard.
        cfg: dict[str, str] = {
            "KAILLM_QWEN4_MTP_MOE_TOPK": "8",
            "KAILLM_QWEN4_MTP_QSA_BUDGET": str(qsa_budget),
            "KAILLM_QWEN4_MTP_WAIT_PENALTY": str(wait_penalty),
            "KAILLM_QWEN4_MTP_INDEX_SHARE": "1",
            "KAILLM_QWEN4_MTP_FUSED_LOOP": "1",
            "KAILLM_QWEN4_MTP_FUSED_Q4_MOE": "1",
            "KAILLM_QWEN4_MTP_FUSED_SAMPLE": "1",
        }
        if _ALLOW_DRAFT_QUANT:
            cfg.update({
                "KAILLM_ACT_QUANT_MTP": mtp_quant,
                "KAILLM_ACT_QUANT_MTP_MOE": "1",
                "KAILLM_QWEN4_MTP_MOE_QUANT": "q4_0",
                "KAILLM_QWEN4_MTP_DENSE_MODE": "u4",
                "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u4",
                "KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": str(shortlist),
            })
        else:
            # Strictly disable even MTP draft weight re-quantization (overrides act_quant.py default).
            cfg["KAILLM_ACT_QUANT_MTP"] = "off"
            cfg["KAILLM_ACT_QUANT_MTP_MOE"] = "0"
        return cfg

    def _build(
        *,
        name: str,
        label: str,
        risk_tier: str,
        description: str,
        kv_mode: str,
        kv_edge_mode: str | None,
        recent: int,
        qsa_budget: int,
        dense_prefill_tc: str | None,
        qsa_prefill_group: int | None,
        spec_mode: str,
        spec_tokens: int,
        mtp_shortlist: int,
        wait_penalty: str,
        verify_env: dict[str, str],
        spec_method: str = "mtp",
        spec_model: str | None = None,
    ) -> TrustMeBroLevelSpec:
        env: dict[str, str] = {
            **base_guards,
            **_mtp_env(qsa_budget=qsa_budget, shortlist=mtp_shortlist, wait_penalty=wait_penalty),
            **verify_env,
            "KAILLM_GDN_SINGLE_SLOT": "1",
            "KAILLM_QWEN4_KV_MODE": kv_mode,
            "KAILLM_QWEN4_KV_SINK_TOKENS": "16",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": str(recent),
            "KAILLM_QWEN4_QSA_BUDGET": str(qsa_budget),
            "KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL": "1",
            "KAILLM_QWEN4_INDEXER_KV_DTYPE": "fp8",
        }
        if fmt == "itq":
            env["KAILLM_ITQ_FUSED_COMBINE"] = "1"
        if dense_prefill_tc and fmt in ("itq", "gguf"):
            # Zero-shadow ephemeral L2-chunked dense prefill TC GEMM (ad739f6):
            # 0 persistent weight bytes, M >= 256 only (decode/verify CGs untouched).
            env["KAILLM_ACT_QUANT_DENSE_PREFILL_TC"] = dense_prefill_tc
            env["KAILLM_ACT_QUANT_DENSE_PREFILL_MIN_M"] = "256"
        if qsa_prefill_group is not None:
            # LongCtx-safe grouped_topk QSA prefill (d2c992c): exact_tail=64 preserves
            # distant Lightning-Indexer hits while cutting prefill indexer cost 4x-32x.
            env["KAILLM_QWEN4_QSA_PREFILL_MODE"] = "grouped_topk"
            env["KAILLM_QWEN4_QSA_PREFILL_GROUP"] = str(qsa_prefill_group)
            env["KAILLM_QWEN4_QSA_PREFILL_EXACT_TAIL"] = "64"
            env["KAILLM_QWEN4_QSA_PREFILL_BUDGET"] = str(qsa_budget)
        if kv_edge_mode:
            env["KAILLM_QWEN4_KV_EDGE_MODE"] = kv_edge_mode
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
            kv_sink_tokens=16,
            kv_recent_tokens=recent,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            qsa_budget=qsa_budget,
            moe_topk=8,
            spec_mode=spec_mode,
            spec_tokens=spec_tokens,
            spec_fallback="ngram",
            loop_breaker="strong",
            legacy_tmb_level=0,
            environment=env,
            spec_method=spec_method,
            spec_model=spec_model,
        )

    # ------------------------------------------------------------------
    # L1..L3: Near-Lossless -> Balanced Pure 3-Axis Tiers (Full 40L, top_k=8)
    # Use calibrated critical-token-protected NonCrit ConfGate (`crit_gap=0.0` exact
    # match on every critical token, `exact_period=0`) so BOTH embedded MTP and DFlash2
    # gain real accepted tokens starting at L1 instead of stalling below Base.
    # ------------------------------------------------------------------
    if lvl == 1:
        return _build(
            name="pure_cg15_k4_k8v4",
            label="L1 Pure NC3.0 K4",
            risk_tier="near_lossless",
            description=(
                f"Full-40L top_k=8 {act_mode} + GDN1 (FP32) + k8v4 KV + QSA 1024 (exact prefill + freshBF16 + fp8idx) "
                "+ MTP-Turbo/DFlash2 K=4 Crit(all,0.0) NonCrit(3.0) + strong loop-breaker."
            ),
            kv_mode="k8v4",
            kv_edge_mode=None,
            recent=128,
            qsa_budget=1024,
            dense_prefill_tc=None,
            qsa_prefill_group=None,
            spec_mode="mtp_confgate_crit_all_15",
            spec_tokens=4,
            mtp_shortlist=32768,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="all", crit_gap="0.0",
                accept_noncrit=True, noncrit_gap="3.0", exact_period="0",
            ),
        )

    if lvl == 2:
        return _build(
            name="pure_cg25_k6_k4v2",
            label="L2 Pure NC4.0 K6",
            risk_tier="near_lossless",
            description=(
                f"Full-40L top_k=8 {act_mode} + DenseTC(bf16) + GDN1 (FP32) + PM-KVQ k4v2/k8v4 + QSA 768 (grouped_topk G=4) "
                "+ MTP-Turbo/DFlash2 K=6 Crit(math_key_stop,0.0) NonCrit(4.0) + strong loop-breaker."
            ),
            kv_mode="k4v2",
            kv_edge_mode="k8v4",
            recent=128,
            qsa_budget=768,
            dense_prefill_tc="bf16",
            qsa_prefill_group=4,
            spec_mode="mtp_confgate_mks_25",
            spec_tokens=6,
            mtp_shortlist=32768,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="math_key_stop", crit_gap="0.0",
                accept_noncrit=True, noncrit_gap="4.0", exact_period="0",
            ),
        )

    if lvl == 3:
        return _build(
            name="pure_cg35_k8_mks0",
            label="L3 Pure NC4.5 K8",
            risk_tier="balanced",
            description=(
                f"Full-40L top_k=8 {act_mode} + DenseTC(auto) + GDN1 (FP32) + PM-KVQ k4v2/k8v4 "
                "+ QSA 512 (grouped_topk G=8) + MTP-Turbo/DFlash2 K=8 Crit(math_key_stop,0.0) NonCrit(4.5) + strong loop-breaker."
            ),
            kv_mode="k4v2",
            kv_edge_mode="k8v4",
            recent=128,
            qsa_budget=512,
            dense_prefill_tc="auto",
            qsa_prefill_group=8,
            spec_mode="mtp_confgate_mks_35",
            spec_tokens=8,
            mtp_shortlist=32768,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="math_key_stop", crit_gap="0.0",
                accept_noncrit=True, noncrit_gap="4.5", exact_period="0",
            ),
        )

    # ------------------------------------------------------------------
    # L4..L10: Progressive 4-bit Activation + Zero-Shadow DenseTC(auto) + TQ2.5 KV
    # + LongCtx-Safe grouped_topk(G=8..32) + MTP-Turbo(u4,k8,16k) K=10..31!
    # Strictly floored at QSA >= 128, KV_RECENT >= 64, KV_SINK=16, FP32 GDN, top_k=8!
    # ------------------------------------------------------------------
    if lvl == 4:
        return _build(
            name="pure_nc50_k10_tq25",
            label="L4 Pure NC5.0 K10",
            risk_tier="fast",
            description=(
                f"Full-40L top_k=8 {act_mode} + DenseTC(auto) + GDN1 (FP32) + PM-KVQ tq25/k4v2 "
                "+ QSA 384 (grouped_topk G=8) + MTP-Turbo(u4,k8,16k) K=10 Crit(math_key_stop,0.0) NonCrit(5.0) + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode="k4v2",
            recent=96,
            qsa_budget=384,
            dense_prefill_tc="auto",
            qsa_prefill_group=8,
            spec_mode="mtp_noncrit_50_mks00",
            spec_tokens=10,
            mtp_shortlist=16384,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="math_key_stop", crit_gap="0.0",
                accept_noncrit=True, noncrit_gap="5.0", exact_period="0",
            ),
        )

    if lvl == 5:
        return _build(
            name="pure_nc65_k12_tq25",
            label="L5 Pure NC6.5 K12",
            risk_tier="fast",
            description=(
                f"Full-40L top_k=8 {act_mode} + DenseTC(auto) + GDN1 (FP32) + PM-KVQ tq25/k4v2 "
                "+ QSA 256 (grouped_topk G=16) + MTP-Turbo(u4,k8,16k) K=12 Crit(math_stop,0.5) NonCrit(6.5) + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode="k4v2",
            recent=96,
            qsa_budget=256,
            dense_prefill_tc="auto",
            qsa_prefill_group=16,
            spec_mode="mtp_noncrit_65_ms05",
            spec_tokens=12,
            mtp_shortlist=16384,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="math_stop", crit_gap="0.5",
                accept_noncrit=True, noncrit_gap="6.5", exact_period="0",
            ),
        )

    if lvl == 6:
        return _build(
            name="pure_nc75_k14_tq25",
            label="L6 Pure NC7.5 K14",
            risk_tier="aggressive",
            description=(
                f"Full-40L top_k=8 {act_mode} + DenseTC(auto) + GDN1 (FP32) + tq25 KV "
                "+ QSA 256 (grouped_topk G=16) + MTP-Turbo(u4,k8,16k) K=14 Crit(math_stop,1.0) NonCrit(7.5) + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            recent=64,
            qsa_budget=256,
            dense_prefill_tc="auto",
            qsa_prefill_group=16,
            spec_mode="mtp_noncrit_75_ms10",
            spec_tokens=14,
            mtp_shortlist=16384,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="math_stop", crit_gap="1.0",
                accept_noncrit=True, noncrit_gap="7.5", exact_period="0",
            ),
        )

    if lvl == 7:
        return _build(
            name="pure_nc80_k16_digits",
            label="L7 Pure Digits K16",
            risk_tier="aggressive",
            description=(
                f"Full-40L top_k=8 {act_mode} + DenseTC(auto) + GDN1 (FP32) + tq25 KV "
                "+ QSA 192 (grouped_topk G=16) + MTP-Turbo(u4,k8,16k) K=16 Crit(digits_stop,0.0) NonCrit(8.0) + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            recent=64,
            qsa_budget=192,
            dense_prefill_tc="auto",
            qsa_prefill_group=16,
            spec_mode="mtp_noncrit_80_ds00",
            spec_tokens=16,
            mtp_shortlist=16384,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="digits_stop", crit_gap="0.0",
                accept_noncrit=True, noncrit_gap="8.0", exact_period="0",
            ),
        )

    if lvl == 8:
        return _build(
            name="pure_nc88_k20_digits",
            label="L8 Pure Digits K20",
            risk_tier="extreme",
            description=(
                f"Full-40L top_k=8 {act_mode} + DenseTC(auto) + GDN1 (FP32) + tq25 KV "
                "+ QSA 160 (grouped_topk G=16) + MTP-Turbo(u4,k8,16k) K=20 Crit(digits_stop,0.25) NonCrit(8.8) + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            recent=64,
            qsa_budget=160,
            dense_prefill_tc="auto",
            qsa_prefill_group=16,
            spec_mode="mtp_noncrit_88_ds025",
            spec_tokens=20,
            mtp_shortlist=16384,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="digits_stop", crit_gap="0.25",
                accept_noncrit=True, noncrit_gap="8.8", exact_period="0",
            ),
        )

    if lvl == 9:
        return _build(
            name="pure_nc95_k24_digits",
            label="L9 Pure Digits K24",
            risk_tier="extreme",
            description=(
                f"Full-40L top_k=8 {act_mode} + DenseTC(auto) + GDN1 (FP32) + tq25 KV "
                "+ QSA 128 (grouped_topk G=24) + MTP-Turbo(u4,k8,16k) K=24 Crit(digits_stop,0.5) NonCrit(9.5) + strong loop-breaker."
            ),
            kv_mode="tq25",
            kv_edge_mode=None,
            recent=64,
            qsa_budget=128,
            dense_prefill_tc="auto",
            qsa_prefill_group=24,
            spec_mode="mtp_noncrit_95_ds05",
            spec_tokens=24,
            mtp_shortlist=16384,
            wait_penalty="2.5",
            verify_env=_confgate_env(
                crit_mode="digits_stop", crit_gap="0.5",
                accept_noncrit=True, noncrit_gap="9.5", exact_period="0",
            ),
        )

    # L10: Max coherent pure 3-axis TMB (QSA >= 128, KV_RECENT >= 64, grouped_topk G=32, FP32 GDN, top_k=8!)
    return _build(
        name="pure_nc110_k31_digits",
        label="L10 Pure Max K31",
        risk_tier="extreme",
        description=(
            f"Max Pure 3-Axis TMB: Full-40L top_k=8 {act_mode} + DenseTC(auto) + GDN1 (FP32) "
            "+ tq25 KV + QSA 128 (grouped_topk G=32) + MTP-Turbo(u4,k8,16k) K=31 Crit(digits_stop,1.0) NonCrit(11.0) + strong loop-breaker."
        ),
        kv_mode="tq25",
        kv_edge_mode=None,
        recent=64,
        qsa_budget=128,
        dense_prefill_tc="auto",
        qsa_prefill_group=32,
        spec_mode="mtp_noncrit_110_ds10",
        spec_tokens=31,
        mtp_shortlist=16384,
        wait_penalty="2.5",
        verify_env=_confgate_env(
            crit_mode="digits_stop", crit_gap="1.0",
            accept_noncrit=True, noncrit_gap="11.0", exact_period="0",
        ),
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
    has_generic_mtp = bool(fam.get("mtp_layers", 0)) or str(fam.get("speculation", "")).lower() == "mtp"
    gen_spec_method = "mtp" if has_generic_mtp else "none"
    gen_spec_tokens = 4 if has_generic_mtp else 0
    gen_spec_mode = "mtp_lossless" if has_generic_mtp else "off"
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
            spec_mode=gen_spec_mode,
            spec_tokens=gen_spec_tokens,
            spec_fallback="none",
            loop_breaker="off",
            legacy_tmb_level=0,
            environment={"KAILLM_TRUST_ME_BRO_LEVEL": "0"},
            spec_method=gen_spec_method,
            spec_model=None,
        )
    no_weight_mod = {
        "KAILLM_ACT_QUANT_DENSE_FP8": "off",
        "KAILLM_ACT_QUANT_DENSE_HADAMARD": "0",
        "KAILLM_T2_Q4_DENSE": "0",
        "KAILLM_T2_Q4_LMHEAD": "0",
        "KAILLM_T2_TOP_K": "8",
        "KAILLM_T2_LOOP_TOP_K": "8",
        "KAILLM_T2_PRUNE_RATIO": "0.0",
    }

    if arch in ("inkling2_loop", "inkling2"):
        # Pure 3-axis Inkling ladder (ZERO target weight re-quantization, ZERO MoE pruning):
        # combines Quest sparse attention + on-the-fly INT8/FP8 MoE activations + model-agnostic
        # critical-token ConfGate speculative verification on DSpark.
        tier_map = {
            1: (
                "inkling_tmb1",
                "L1 Balanced",
                "near_lossless",
                "Quest256 sparse attn + INT8/FP8 MoE activations + calibrated ConfGate-all DSpark spec (0% weight mod).",
                {
                    **no_weight_mod,
                    "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
                    "KAILLM_T2_LOSSY_SPEC": "1",
                    "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
                    "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
                    "KAILLM_T2_SPEC_CRIT_MODE": "all",
                    "KAILLM_T2_SPEC_NONCRIT_GAP": "6.0",
                    "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
                    "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
                    "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
                },
            ),
            2: (
                "inkling_tmb2",
                "L2 Aggressive",
                "aggressive",
                "Quest112 sparse attn + INT8/FP8 MoE activations + ConfGate math_key_stop DSpark spec (0% weight mod).",
                {
                    **no_weight_mod,
                    "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
                    "KAILLM_T2_LOSSY_SPEC": "1",
                    "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
                    "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
                    "KAILLM_T2_SPEC_CRIT_MODE": "math_key_stop",
                    "KAILLM_T2_SPEC_NONCRIT_GAP": "10.0",
                    "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
                    "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
                    "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
                },
            ),
            3: (
                "inkling_tmb3",
                "L3 Wild",
                "extreme",
                "Quest64 sparse attn + INT8/FP8 MoE activations + ConfGate digits_stop DSpark K=6 spec (0% weight mod).",
                {
                    **no_weight_mod,
                    "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
                    "KAILLM_T2_LOSSY_SPEC": "1",
                    "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
                    "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
                    "KAILLM_T2_SPEC_CRIT_MODE": "digits_stop",
                    "KAILLM_T2_SPEC_NONCRIT_GAP": "14.0",
                    "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
                    "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
                    "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
                },
            ),
        }
        name, label, risk, desc, ink_env = tier_map[legacy]
        return TrustMeBroLevelSpec(
            level=lvl,
            name=name if lvl <= 3 else f"{name}_l{lvl}",
            label=label if lvl <= 3 else f"L{lvl} (legacy {legacy})",
            risk_tier=risk,
            description=desc,
            architecture=arch,
            checkpoint_format=fmt,
            capability=cap_str,
            activation_quant="fp8_row" if parse_capability(cap_str) >= (8, 9) else "i8_row",
            kv_mode="bf16",
            vllm_kv_cache_dtype="auto",
            kv_bytes_factor=1.00,
            kv_sink_tokens=0,
            kv_recent_tokens=0,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            qsa_budget=0,
            moe_topk=8,
            spec_mode="off",
            spec_tokens=0,
            spec_fallback="none",
            loop_breaker="off",
            legacy_tmb_level=legacy,
            environment=ink_env,
            spec_method="none",
            spec_model=None,
        )

    # Model-agnostic GGUF/dense/hybrid ladder (Qwen3.5/3.8, DaisyRose, Nanbeige, LFM3, Hy4, Llama, Qwen3, Gemma3):
    # - Zero target weight modification and zero MoE pruning across ALL levels.
    # - Never forces slow Triton INT8 chunked prefill over fast native compact CUDA kernels on sm_86;
    #   enables FP8 dense prefill TC only on sm_89+ where native FP8 Tensor Cores win.
    # - Uses universal model-agnostic MTP draft scaling (K=4 -> 6 -> 8 -> 10) + critical-token ConfGate
    #   lossy verification (`all -> math_key_stop -> digits_stop`) + FP8 KV on sm_89+ + MoE act-quant.
    cap_t = parse_capability(cap_str)
    has_fp8 = cap_t >= (8, 9)
    act_q = "fp8_row" if has_fp8 else "i8_row"
    kv_m_l2 = "fp8" if has_fp8 else "bf16"
    vllm_kv_l2 = "fp8" if has_fp8 else "auto"
    gen_no_weight_mod = {
        **no_weight_mod,
        "KAILLM_T2_I8_MOE": "0",
        "KAILLM_T2_FP8_MOE": "0",
    }
    if has_fp8:
        gen_no_weight_mod["KAILLM_ACT_QUANT_DENSE_PREFILL_TC"] = "fp8"
        gen_no_weight_mod["KAILLM_ACT_QUANT_DENSE_PREFILL_MIN_M"] = "256"

    gen_map = {
        1: (
            "generic_tmb1_fast",
            "L1 ConfGate-All + ActQuant",
            "near_lossless",
            f"mbt=8192 + {act_q} MoE + {'FP8 dense prefill TC + ' if has_fp8 else ''}K=6 MTP ConfGate-all (0% weight mod).",
            act_q,
            "bf16",
            "auto",
            1.00,
            6 if has_generic_mtp else 0,
            {
                **gen_no_weight_mod,
                "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
                "KAILLM_ACT_QUANT_MOE": act_q,
                "KAILLM_T2_LOSSY_SPEC": "1",
                "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
                "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
                "KAILLM_T2_SPEC_CRIT_MODE": "all",
                "KAILLM_T2_SPEC_NONCRIT_GAP": "6.0",
                "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
                "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
                "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
            },
        ),
        2: (
            "generic_tmb2_balanced",
            "L2 ConfGate-MathKey + KV",
            "balanced",
            f"mbt=2048/8192 + {act_q} + {kv_m_l2} KV + K=7 MTP ConfGate math_key_stop (0% weight mod).",
            act_q,
            kv_m_l2,
            vllm_kv_l2,
            0.54 if kv_m_l2 == "fp8" else 1.00,
            7 if has_generic_mtp else 0,
            {
                **gen_no_weight_mod,
                "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
                "KAILLM_ACT_QUANT_MOE": act_q,
                "KAILLM_T2_LOSSY_SPEC": "1",
                "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
                "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
                "KAILLM_T2_SPEC_CRIT_MODE": "math_key_stop",
                "KAILLM_T2_SPEC_NONCRIT_GAP": "10.0",
                "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
                "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
                "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
            },
        ),
        3: (
            "generic_tmb3_max",
            "L3 ConfGate-Digits + Max",
            "aggressive",
            f"mbt=8192 + {act_q} + {kv_m_l2} KV + K=10 MTP ConfGate digits_stop (0% weight mod).",
            act_q,
            kv_m_l2,
            vllm_kv_l2,
            0.54 if kv_m_l2 == "fp8" else 1.00,
            10 if has_generic_mtp else 0,
            {
                **gen_no_weight_mod,
                "KAILLM_TRUST_ME_BRO_LEVEL": str(lvl),
                "KAILLM_ACT_QUANT_MOE": act_q,
                "KAILLM_T2_LOSSY_SPEC": "1",
                "KAILLM_T2_SPEC_ACCEPT_NONCRIT": "1",
                "KAILLM_T2_SPEC_PROTECT_CRITICAL": "1",
                "KAILLM_T2_SPEC_CRIT_MODE": "digits_stop",
                "KAILLM_T2_SPEC_NONCRIT_GAP": "14.0",
                "KAILLM_T2_SPEC_CRIT_GAP": "0.0",
                "KAILLM_T2_SPEC_PROTECT_HESITATION": "1",
                "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
            },
        ),
    }
    name, label, risk, desc, g_act, g_kvm, g_vkv, g_kvf, g_spec_k, g_env = gen_map[legacy]
    return TrustMeBroLevelSpec(
        level=lvl,
        name=name if lvl <= 3 else f"{name}_l{lvl}",
        label=label if lvl <= 3 else f"L{lvl} (legacy {legacy})",
        risk_tier=risk,
        description=desc,
        architecture=arch,
        checkpoint_format=fmt,
        capability=cap_str,
        activation_quant=g_act,
        kv_mode=g_kvm,
        vllm_kv_cache_dtype=g_vkv,
        kv_bytes_factor=g_kvf,
        kv_sink_tokens=0,
        kv_recent_tokens=0,
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="auto",
        qsa_budget=0,
        moe_topk=0,
        spec_mode=("mtp_lossy" if has_generic_mtp else "off"),
        spec_tokens=g_spec_k,
        spec_fallback="none",
        loop_breaker="off",
        legacy_tmb_level=legacy,
        environment=g_env,
        spec_method=gen_spec_method,
        spec_model=None,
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
    """Render two crisp <=8-column plain-English Markdown tables of Base + L1..L10
    with strictly one value per cell."""
    specs = all_levels(family=family, capability=capability)
    lines = [
        "#### Table 1 — Activation, Zero-Shadow Dense Prefill TC, KV Cache & QSA",
        "",
        "| Level | Profile | Activation Quant | Dense Prefill TC | KV Cache | KV Factor | QSA Budget | QSA Prefill |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for s in specs:
        lvl_tag = "Base" if s.level == 0 else f"L{s.level}"
        dense_tc = s.environment.get("KAILLM_ACT_QUANT_DENSE_PREFILL_TC") or "off"
        qsa_grp = s.environment.get("KAILLM_QWEN4_QSA_PREFILL_GROUP")
        qsa_pf = f"grouped_G{qsa_grp}" if qsa_grp else "exact"
        lines.append(
            f"| {lvl_tag} | `{s.name}` | `{s.activation_quant}` | `{dense_tc}` | "
            f"`{s.kv_mode}` | {s.kv_bytes_factor:.2f}x | {s.qsa_budget} | `{qsa_pf}` |"
        )
    lines.extend([
        "",
        "#### Table 2 — Speculator, Verification Mode & Guardrails",
        "",
        "| Level | Risk Tier | KV Edge | MoE Top-K | Speculator | Spec Tokens | Verification Mode | Loop Breaker |",
        "|---|---|---|---:|---|---:|---|---|",
    ])
    for s in specs:
        lvl_tag = "Base" if s.level == 0 else f"L{s.level}"
        kv_edge = s.environment.get("KAILLM_QWEN4_KV_EDGE_MODE") or "-"
        spec_lbl = speculator_display_name(s.spec_method, s.spec_tokens)
        lines.append(
            f"| {lvl_tag} | {s.risk_tier} | `{kv_edge}` | {s.moe_topk} | "
            f"{spec_lbl} | {s.spec_tokens} | `{s.spec_mode}` | `{s.loop_breaker}` |"
        )
    return "\n".join(lines)
