# Auto-Tune (`kaillm autotune`) & `--trust-me-bro` Guide

Automatically find the fastest speed/quality profile for **your exact GPU and model**, or follow the repeatable protocol below when qualifying a new model family. Back to the [README](../README.md) · [How kaiLLM works](how-it-works.md).

## Quick start (for users)

You don't need to tune flags by hand — kaiLLM can benchmark and cache the best profile for your GPU automatically:

```bash
# Quick auto-tune (~20–60 min) and save results to ~/.cache/kaillm/autotune/
kaillm autotune /path/to/model.gguf --mode quick

# Launch with the best cached profile under a strict quality budget (ΔKL <= 0.02, EAR >= 0.95)
kaillm serve /path/to/model.gguf --autotune --autotune-apply --autotune-budget 0.02 --autotune-min-ear 0.95
```

- **How it stays safe:** Every candidate level keeps 100% of the model's original stored weights untouched (no target weight modification or layer pruning) and must pass short-context, long-context, and sanity checks before it can be selected.
- **One-click setup:** `./setup.sh`, `START-HERE.bat`, and `kaillm deploy` offer **Auto-tune** as an optional checkbox (pass `--no-autotune` to skip it and start immediately).
- **Manual `--trust-me-bro` levels:** You can also pass `--trust-me-bro 1` (balanced) through higher levels directly to `kaillm serve` on supported checkpoints; omitting it runs unmodified default decoding.

---

## Developer & Agent Protocol

The sections below define the **self-contained, repeatable protocol and agent prompt** for discovering, validating, and producing the 10-level `--trust-me-bro` (`Base` + `L1..L10`) Pareto speed tables for **any future `(model, GPU)` pair** in kaiLLM.

Use this either automatically via `kaillm autotune <model>` or by handing the prompt in Section 1 to a coding/benchmarking agent with GPU access.

---

## 1. Copy-Paste Agent Prompt (Any Future `(model, GPU)` Pair)

```text
You are running the kaiLLM `--autotune` & 10-level `--trust-me-bro` discovery campaign for:
- Model: {MODEL_PATH_OR_HF_SPEC}
- Optional External PLE/Engram: {PLE_PATH_OR_NONE}
- Target GPU: {GPU_NAME} ({COMPUTE_CAPABILITY}, {VRAM_GB} GB VRAM)
- Target Workload: Batch = 1, 2, 4, 8 at {PROMPT_TOKENS} in / {DECODE_TOKENS} out (default 8k in / 64k out, max-model-len 73728)

Follow the 5-Phase kaiLLM Pure 3-Axis Autotune Protocol in `docs/AUTOTUNE_AGENT_METHOD.md`:
1. Phase 0 (Recon): Run `kaillm doctor` and `kaillm autotune {MODEL} --dry-run`. Verify checkpoint format (ITQ/GGUF/Humming), active VRAM weight bytes, `lm_head` & dense weight dtypes, MTP/DFlash2/Engram presence, native CUDA extensions (`_C_gguf` / `kai_moe_i4` on `sm_86`, MXFP4/FP8 TC on `sm_120`, `humming` schema compatibility), and theoretical bandwidth ceiling (`BW_GBps / active_weight_GB`).
2. Phase 1 (Amdahl Profile on `Base` = Lossless MTP): Serve `Base` (`--trust-me-bro 0`, stock lossless MTP `K=3` where supported + exact BF16 KV + exact activations; plus optional `No-MTP Ref` via `--spec-tokens 0`), capture real CUDA-graphed `PP8k` Prefill and `B=1/2/4/8` Decode microsecond breakdown (speculator draft + `lm_head` vs target verify: routed MoE, GDN dense/state, QSA attn/KV, target `lm_head`, shared expert, HC, Engram, rejection sampler). Identify the top bottlenecks before tuning.
3. Phase 2 (Pure 3-Axis Candidate Screening & Sanity-Gated 10-Level Spacing): Run fast candidate screening across ONLY the 3 pure axes (ZERO target weight modification, ZERO target pruning!):
   - Axis A (Pure Activation-Only Quant & Zero-Shadow Prefill TC): MoE `i8_row -> mxfp4_row` (`sm_100+`) / `i4_row` (`sm_75..sm_89`) + `KAILLM_ITQ_FUSED_COMBINE=1` + zero-shadow ephemeral L2-chunked `KAILLM_ACT_QUANT_DENSE_PREFILL_TC` (`off` L1 -> `bf16` L2 -> `auto` [`fp8` 5090 / `int8` 3090] L3..L10, `MIN_M=256`, 0 persistent weight bytes; skipped on Humming; NEVER `pure_i8_tok_prenorm` which adds decode overhead!); Humming `fp8_moe/i8_moe -> fp8_all/i8_all -> mxfp4_moe/i4_moe`. Keep `DECODE_ROWS=2048` / `MOE_MIN_R=2048` so `B=1..8` verify stays on direct packed-weight `grouped_bm8`.
   - Axis B (Pure KV Cache, Recurrent State & LongCtx-Safe QSA Attention): FP32 FlashInfer GDN (`mamba_ssm_cache_dtype=auto`, NEVER `bfloat16`!) with bit-exact `KAILLM_GDN_SINGLE_SLOT=1`, QSA KV `bf16 -> k8v4 -> k4v2/k8v4 -> tq25/k4v2 -> tq25` (`KV_SINK=16`, `KV_RECENT >= 64`), decode `QSA_BUDGET 2048 -> 128` (strictly floored `>= 128`), Fresh-BF16 TC QSA prefill (`KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL=1`), `fp8` indexer KV (`sm_89+`), and LongCtx-safe progressive `grouped_topk` prefill (`exact` Base/L1 -> `G=4` L2 -> `G=8` L3..L4 -> `G=16` L5..L8 -> `G=24` L9 -> `G=32` L10, `EXACT_TAIL=64`; NEVER `QSA_PREFILL_MODE=window`, which blinds 16k–57k long-context recall!).
   - Axis C (MTP Turbo 1-CG / DFlash2-W4A16 & Bounded Tiered Verification): Sharp `MTP_MOE_TOPK=8` (`q4_0` 2-kernel fused draft MoE, `u4` W4A16 draft dense, `u4` `32k -> 16k` shortlist, O(1) MTP QSA Index-Share, 1-kernel step loop & sampler, `WAIT_PENALTY=2.5`) or `DFlash2-W4A16 K<=7` (`u4/32k..16k`, `DIRECT_SHORTLIST=0`, `WAIT_PENALTY=2.5`) or `NgramGPU` (`0 MB`), paired with bounded tiered `CRIT_MODE=all -> math_key_stop -> math_stop -> digits_stop` (`PROTECT_STOP=1`, `PROTECT_CRITICAL=1`, `PROTECT_HESITATION=1`), zero-distortion 3-token repeat guard (NO `MTP_REPEAT_PENALTY`!), and `--loop-breaker strong`.
   Every level `L1..L10` MUST pass the 6-item `T=0.0` Sanity Gate (`>= 4/6` on GSM8K + JSON + Tool + Instruction) before entering the locked ladder.
4. Phase 3 (3-Stage Quality & Token-Efficiency Gate):
   - Stage 1A: Paired FP64 ΔKL@10 (vs Base) and EAR@10 (vs BF16) with 95% bootstrap CI on fast teacher-forced suites (`hc2`, `hc2-L`, `voxel-dev`).
   - Stage 1B: Long-context (16k / 32k / 57k) paired KLD/EAR vs Base + **60-point discriminative `LongCtx` suite** (`var_chain`, `ledger_agg`, `state_override`, `freq_audit` — replaces saturated single-needle!).
   - Stage 2: 34-item agentic/schema/tool/loop proxy measuring pass rate, truncation/loop rate, `hmm`/`wait` hesitation counts, strict penalty-only **Token Efficiency** (`min(1.0, Base_tokens / level_tokens)` — NEVER grants a `>1.0x` speedup bonus for shorter/truncated outputs, ALWAYS penalizes token inflation!), and **Effective Decode tok/s** (`raw_tok_s * min(1.0, token_efficiency)`).
   - Stage 3: Spot-check top 2–3 Pareto winners on a real downstream benchmark slice to rule out silent accuracy collapse.
5. Phase 4 & 5 (Preemption-Free Speed Matrix & Deliverables): Run a multi-batch warmup (B=1 + B=4) to eliminate cold Triton JIT spikes, measure Batch 1, 2, 4, 8 at 8k-in/64k-out with `num_preemptions_total == 0` verified via `/metrics`, explicitly separating **Prefill (`PP8k` B=1..8)** and **Decode (`TG` B=1..8 + `Speedup vs Base` + `Speedup vs No-MTP`)**, extract the 2D Pareto frontier on `(effective_decode_tok_s, max(ΔKL_short, ΔKL_long))`, save `~/.cache/kaillm/autotune/<gpu>__<model>.json`, and output **strictly one-value-per-cell**, plain-English Markdown + CSV + HTML Pareto tables.

Hard Rules (Automatic Block on Any Violation):
- **STRICT ZERO TARGET WEIGHT MODIFICATION & ZERO PERSISTENT WEIGHT SHADOWS**: Every target checkpoint keeps 100% of its original stored weights untouched. Weight quantization/shortlisting is allowed **ONLY** on speculators/drafters (`MTP`, `DFlash2`). Never set `KAILLM_QWEN4_LMHEAD_QUANT`, `KAILLM_T2_Q5_LM_HEAD`, `KAILLM_T2_Q4_DENSE`, `KAILLM_T2_Q4_LMHEAD`, `KAILLM_ACT_QUANT_DENSE_FP8 != off`, `KAILLM_ACT_QUANT_DENSE_HADAMARD != 0`, or `pres_i8_*`/`pres_fp8_*` dense shadows (only zero-shadow ephemeral L2-chunked `KAILLM_ACT_QUANT_DENSE_PREFILL_TC=bf16|auto` at `M >= 256` with `0` persistent bytes is cleared).
- **STRICT ZERO TARGET PRUNING**: All 40 target layers, all MoE `top_k=8` experts, all GDN/QSA layers, and all PLE/Engram paths execute unconditionally in both prefill and decode. Never set `KAILLM_QWEN4_MOE_TOPK < 8`, `SKIP_DECODE_LAYERS`, `SKIP_MOE_*`, `MOE_BATCH_TOP_E`, `MOE_PROB_THRESH`, `MOE_CUM_PROB`, `MOE_PRUNE_PREFILL`, `SKIP_GDN_LAYERS`, `SKIP_QSA_LAYERS`, `SKIP_PLE_*`, or `SKIP_LAYERS_PREFILL`.
- **NO USELESS LEVELS**: Every level `L1..L10` must pass `Sanity >= 4/6` with coherent text AND retain real 16k–57k long-context recall. Never ship `QSA_PREFILL_MODE=window` (destroys 16k–57k LongCtx!), unbounded `NONCRIT_GAP=-1`, `CRIT_MODE=stop`, `TRUST_DRAFT_ALL=1`, `QSA_BUDGET < 128`, `KV_RECENT < 64`, `KV_SINK < 16`, or `MTP_REPEAT_PENALTY > 0`.
- **FP32 GDN EVERYWHERE**: NEVER use `--mamba-ssm-cache-dtype bfloat16` (causes severe acceptance-length stall and reasoning collapse); always keep FP32 FlashInfer GDN (`auto`) with bit-exact `KAILLM_GDN_SINGLE_SLOT=1`.
- **PREEMPTION & FORMATTING HYGIENE**: NEVER report speed from `num_preemptions_total > 0` without flagging it invalid. NEVER pack two values into one table cell. NEVER grant `>1.0x` Token Efficiency bonuses (`TE <= 1.000` always).
```

---

## 2. The 5-Phase Repeatable Protocol

### Phase 0 — Hardware & Checkpoint Reconnaissance (Zero Guesswork)
Run:
```bash
kaillm doctor
kaillm autotune <MODEL> --max-model-len 73728 --dry-run
```
Record:
1. **GPU identity**: compute capability (`sm_120`, `sm_86`, etc.), total/free VRAM, FP4/MXFP4 TC support (`sm_100+`), INT4 TC support (`sm_75..sm_89`), FP8 E4M3 TC support (`sm_89+`), INT8 TC support (`sm_75+`), and peak DRAM bandwidth `BW` (e.g., 1792 GB/s on RTX 5090, 936 GB/s on RTX 3090).
2. **Checkpoint properties**:
   - Format: `itq` (kaiPTQ trellis GGUF), `gguf` (standard/GSQ-RCO/Unsloth GGUF), or `humming` (safetensors).
   - On-GPU weight bytes (excluding CPU-offloaded PLE/Engram tables) vs available VRAM.
   - Speculation capability: embedded MTP head (`mtp_layers > 0`) vs standalone `DFlash2-W4A16` (`0.38 GiB`, drops MTP's 11th QSA layer — ideal for 20 GB Dokidoki on 24 GB RTX 3090!) vs standalone MTP draft vs zero-VRAM `ngram_gpu`.
3. **Host RAM & Engram Pinning**: Auto-detect available host RAM respecting container cgroup v2/v1 limits (`min(cgroup_avail, MemAvailable)`). For Qwen4 with a 41 GiB BF16 PLE/Engram table, set `KAILLM_QWEN4_ENGRAM_PIN=1` (`FULL_DECODE_ONLY` CUDA graphs, peak decode speed) whenever available host RAM `>= 110 GiB`, and fall back to `KAILLM_QWEN4_ENGRAM_PIN=0` (demand-paged host mmap) on tighter containers (`< 110 GiB`). Keep `ENGRAM_PIN` uniform across `Base` and `L1..L10` for apples-to-apples comparisons.
4. **Roofline ceiling**: `max_B1_tok_s_roofline ≈ BW / active_bytes_per_token`. Compare `Base` B=1 decode against this ceiling to determine whether the workload is weight-BW bound, KV-BW bound, prefill-compute bound, or verification-step bound.

---

### Phase 1 — Amdahl Profiling on `Base` (Lossless MTP Baseline)
Start `Base` (`--trust-me-bro 0`, stock lossless MTP `K=3` where supported + exact BF16 KV + exact activations; plus optional `No-MTP Ref` via `--trust-me-bro 0 --spec-tokens 0`):
- `activation_quant=none`, `kv_mode=bf16`, full sparse-attention budget (`2048`), full MoE `top_k=8`, FP32 FlashInfer GDN state (`auto`), standard 2-slot GDN.
- Measure:
  - Prompt processing throughput (`PP8k` at `B=1, 2, 4, 8`, tok/s)
  - Decode throughput at `B=1, 2, 4, 8` (at both short context and 8k→64k long context)
  - Component time split (via CUDA events / PyTorch profiler on 10 steady-state steps):
    1. Routed MoE projections (direct packed-weight `grouped_bm8` for decode/verify `R <= 2048` vs 4-bit MXFP4/INT4 TC prefill `R > 2048`)
    2. QSA attention + KV cache reads/writes (decode sparse budget + windowed prefill + packed KV quantization)
    3. Recurrent GDN/Mamba layers (keep FP32 `mamba_ssm_cache_dtype=auto` + `KAILLM_GDN_SINGLE_SLOT=1` + phased CUDA `kai_gdn_deferred` up to `T=32`)
    4. Dense projections (`pure_i8_tok_prenorm` ephemeral INT8 on `Q8_0` GGUF/ITQ; native Humming overlay on Dokidoki) & target `lm_head` (untouched!)
    5. Speculator draft (`MTP blk.40` or `DFlash2-W4A16`) + rejection sampler verification
- **Decision rule**: Climb ONLY along the 3 pure axes (Activation-Only Quant + KV/Recurrent/QSA + Speculator/Bounded Verification), keeping **100% of target weights untouched and 100% of target layers/experts (`top_k=8`) active**.

---

### Phase 2 — Empirical Pure 3-Axis Screening & Sanity-Gated 10-Level Ladder Discovery
**Never hardcode unverified levels or sacrifice coherence for fake raw tok/s.** Instead:
1. Define **`Base` (`--trust-me-bro 0`)** as **Lossless MTP (`K=3` where supported) + exact BF16 KV + exact activations** (optionally recording an exact `No-MTP Ref` for absolute speedup context).
2. Screen candidates across the 3 pure axes (~3–4 min/candidate: non-cached 8k Prefill `B=1/4/8`, Decode `B=1/2/4/8`, plus 6-item `T=0.0` Sanity Gate):
   - **Axis A — Pure Activation-Only Quantization & Zero-Shadow Prefill TC (0% target weight mod, 0 shadows)**:
     - ITQ (Chimachima) & GGUF (GSQ-RCO): `i8_row` (`L1..L3`) → `mxfp4_row` (`sm_100+` `L4..L10`) / `i4_row` (`sm_75..sm_89` `L5..L10`) with fused direct chunk decoders (`KAILLM_ITQ_FUSED_COMBINE=1` on ITQ) + zero-shadow ephemeral L2-chunked `KAILLM_ACT_QUANT_DENSE_PREFILL_TC` (`off` Base/L1 → `bf16` L2 → `auto` [`fp8` 5090 / `int8` 3090] L3..L10, `MIN_M=256`, `0` persistent bytes, works across all 19 GGML/IQ formats; NEVER `pure_i8_tok_prenorm`!). Always keep `DECODE_ROWS=2048` / `MOE_MIN_R=2048` so `B=1..8` verify stays on direct packed-weight `grouped_bm8`.
     - Humming (Dokidoki 20 GB): `fp8_moe`/`i8_moe` (`L1..L2`) → `fp8_all`/`i8_all` (`L3`) → `mxfp4_moe` (`sm_100+`, `fp4+fp8`) / `i4_moe_group` (`L4` `sm_86`) → `i4_moe` (`L5..L10` `sm_86`, native INT4 MMA on all 40/40 Dokidoki MoE layers!).
   - **Axis B — Pure KV Cache, Recurrent State & LongCtx-Safe QSA Attention**:
     - `KAILLM_GDN_SINGLE_SLOT=1` (bit-exact, halves GDN VRAM, auto-disabled by `serve.py` if `--enable-prefix-caching`/`--consensus`) + **FP32 FlashInfer GDN (`auto`) everywhere** (NEVER `bfloat16`!).
     - Layer-adaptive PM-KVQ single-launch fused KV compression: `k8v4` (`L1`) → `k4v2` w/ `k8v4` edges (`L2..L3`) → `tq25` w/ `k4v2` edges (`L4..L5`) → uniform `tq25` (`L6..L10`), strictly keeping **`KV_SINK=16`** and **`KV_RECENT >= 64`** (`128 → 96 → 64`).
     - Decode `QSA_BUDGET`: `1024 → 768 → 512 → 384 → 256 → 256 → 192 → 160 → 128 → 128` (**strictly floored `>= 128`**).
     - **LongCtx-Safe Progressive `grouped_topk` QSA Prefill (`d2c992c`)**: `KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL=1` + `KAILLM_QWEN4_INDEXER_KV_DTYPE=fp8` (`sm_89+`) + `exact` (`Base/L1`) → `grouped_topk` (`G=4` L2 → `G=8` L3..L4 → `G=16` L5..L8 → `G=24` L9 → `G=32` L10, `EXACT_TAIL=64`). NEVER enable `KAILLM_QWEN4_QSA_PREFILL_MODE=window` (blinds 16k–57k recall: `93.3% -> 1.7%`!).
   - **Axis C — MTP Turbo 1-CG / DFlash2-W4A16 & Bounded Tiered Verification**:
     - **MTP Turbo 1-CG (`8fe501a`)**: sharp `MTP_MOE_TOPK=8`, 2-kernel fused `q4_0` MoE (`mtp_q4_0_moe.cu`), `u4` W4A16 draft dense (eliminates 6 Triton quant launches/step), `u4` `32k → 16k` shortlist, O(1) MTP QSA Index-Share, 1-kernel step loop & sampler (`45 → 20` kernels/step), `WAIT_PENALTY=2.5`, NO `MTP_REPEAT_PENALTY`.
     - On models without embedded MTP (Dokidoki 20 GB), pair cleanly with **`--dflash quant-mind/Qwen4-35B-A3B-DFlash2-W4A16`** (optimal 1-block `K <= 7`, `u4/32k..16k`, `DIRECT_SHORTLIST=0`, `WAIT_PENALTY=2.5`, `0.38 GiB` VRAM, drops MTP's 11th QSA layer!).
     - Strictly bounded tiered verification (`KAILLM_T2_LOSSY_ACCEPT_ALL=0`, `PROTECT_STOP=1`, `PROTECT_CRITICAL=1`, `PROTECT_HESITATION=1`, `--loop-breaker strong`):
       - `L1`: `CRIT_MODE=all:0.0`, `EXACT_PERIOD=16`, `ConfGate(1.5)`, `K=4`
       - `L2..L3`: `CRIT_MODE=math_key_stop:0.0` (protects JSON keys `.`/`_` + digits/ops/stop), `EXACT_PERIOD=16`, `ConfGate(2.5 → 3.5)`, `K=6 → 8`
       - `L4`: `CRIT_MODE=math_key_stop:0.0`, `ACCEPT_NONCRIT=1`, `NC(5.0)`, `K=10`
       - `L5..L6`: `CRIT_MODE=math_stop:0.5 → 1.0`, `NC(6.5 → 7.5)`, `K=12 → 14`
       - `L7..L10`: `CRIT_MODE=digits_stop:0.0 → 1.0` (protects `0-9` digits + stop/`</think>` + hesitation), `NC(8.0 → 11.0)`, `K=16 → 20 → 24 → 31` (`K=7` on DFlash2).
3. Run **`autotune.select_spaced_10_levels()`** (exact Uniform Log-Speedup DP over the strict 2D Pareto frontier) to confirm zero dominated or redundant levels and verify every level passes `Sanity >= 4/6`.

#### Reference Locked Qwen4-35B-A3B Pure 3-Axis Ladder (`kaillm/trust_me_bro.py`, 0% Target Weight Mod, 0% Target Pruning)

##### Table A — Activation, Zero-Shadow Dense Prefill TC, KV Cache & QSA (`<= 8` cols)

| Level | Profile | Act (`sm_120`) | Act (`sm_86`) | Dense TC | KV Cache | QSA Budget | QSA Prefill |
|---|---|---|---|---|---|---:|---|
| Base | `base_lossless_mtp` | `none` | `none` | `off` | `bf16` | 2048 | `exact` |
| L1 | `pure_cg15_k4_k8v4` | `i8_row` | `i8_row` | `off` | `k8v4` | 1024 | `exact` |
| L2 | `pure_cg25_k6_k4v2` | `i8_row` | `i8_row` | `bf16` | `k4v2` | 768 | `grouped_G4` |
| L3 | `pure_cg35_k8_mks0` | `i8_row` | `i8_row` | `auto` | `k4v2` | 512 | `grouped_G8` |
| L4 | `pure_nc50_k10_tq25` | `mxfp4_row` | `i8_row` | `auto` | `tq25` | 384 | `grouped_G8` |
| L5 | `pure_nc65_k12_tq25` | `mxfp4_row` | `i4_row` | `auto` | `tq25` | 256 | `grouped_G16` |
| L6 | `pure_nc75_k14_tq25` | `mxfp4_row` | `i4_row` | `auto` | `tq25` | 256 | `grouped_G16` |
| L7 | `pure_nc80_k16_digits` | `mxfp4_row` | `i4_row` | `auto` | `tq25` | 192 | `grouped_G16` |
| L8 | `pure_nc88_k20_digits` | `mxfp4_row` | `i4_row` | `auto` | `tq25` | 160 | `grouped_G16` |
| L9 | `pure_nc95_k24_digits` | `mxfp4_row` | `i4_row` | `auto` | `tq25` | 128 | `grouped_G24` |
| L10 | `pure_nc110_k31_digits` | `mxfp4_row` | `i4_row` | `auto` | `tq25` | 128 | `grouped_G32` |

##### Table B — KV Guardrails, MTP Turbo & Bounded Verification (`<= 8` cols)

| Level | KV Edge | KV Recent | MoE Top-K | MTP K | Crit Mode | Crit Gap | Verify Gate |
|---|---|---:|---:|---:|---|---:|---|
| Base | - | 0 | 8 | 3 | `off` | - | Lossless |
| L1 | - | 128 | 8 | 4 | `all` | 0.0 | `CG(1.5)` |
| L2 | `k8v4` | 128 | 8 | 6 | `math_key_stop` | 0.0 | `CG(2.5)` |
| L3 | `k8v4` | 128 | 8 | 8 | `math_key_stop` | 0.0 | `CG(3.5)` |
| L4 | `k4v2` | 96 | 8 | 10 | `math_key_stop` | 0.0 | `NC(5.0)` |
| L5 | `k4v2` | 96 | 8 | 12 | `math_stop` | 0.5 | `NC(6.5)` |
| L6 | - | 64 | 8 | 14 | `math_stop` | 1.0 | `NC(7.5)` |
| L7 | - | 64 | 8 | 16 | `digits_stop` | 0.0 | `NC(8.0)` |
| L8 | - | 64 | 8 | 20 | `digits_stop` | 0.25 | `NC(8.8)` |
| L9 | - | 64 | 8 | 24 | `digits_stop` | 0.5 | `NC(9.5)` |
| L10 | - | 64 | 8 | 31 | `digits_stop` | 1.0 | `NC(11.0)` |

*All `L1..L10`: FP32 GDN (`auto`) + `KAILLM_GDN_SINGLE_SLOT=1` + `FRESH_BF16_PREFILL=1` + `INDEXER_KV_DTYPE=fp8` (`sm_89+`) + `KV_SINK=16` + MTP Turbo 1-CG (`MTP_MOE_TOPK=8`, `u4` dense, `q4_0` fused MoE, `u4/32k..16k`, `WAIT_PENALTY=2.5`, `PROTECT_HESITATION=1`) + `loop_breaker=strong` + all 40 target layers untouched. For Humming (`Dokidoki 20 GB`), Activation Quant adapts automatically to `fp8_moe -> fp8_all -> mxfp4_moe` (`sm_120`) / `i8_moe -> i8_all -> i4_moe_group -> i4_moe` (`sm_86`), omits `DENSE_PREFILL_TC`, and pairs with `--dflash` (`DFlash2-W4A16`, optimal 1-block `K <= 7`, `DIRECT_SHORTLIST=0`, `WAIT_PENALTY=2.5`).*

**Architecture Adaptation Rules for Future Models**:
- **No embedded MTP head**: Use `--dflash <drafter>` (parallel dense drafter, minimal VRAM) or standalone MTP; if neither exists, fall back cleanly to zero-VRAM `--spec-method ngram_gpu` alongside pure activation quant, KV quantization, and sparse/windowed attention.
- **Dense (non-MoE) models**: Apply Axis A via pure dynamic activation quantization (`pure_i8_tok_prenorm` / Humming `dynamic_token`/`dynamic_group`) with zero persistent weight shadows, paired with Axis B (KV quant + sparse/windowed attention) and Axis C (speculator + bounded critical-token verification).
- **Ampere (`sm_80`/`sm_86`) vs Ada/Hopper (`sm_89`/`sm_90`) vs Blackwell (`sm_100+`)**: Automatically select `i4_row`/`i4_moe` (`sm_75..sm_89`), `fp8_row`/`fp8_moe` (`sm_89..sm_90`), or `mxfp4_row`/`mxfp4_moe` (`sm_100+`); `k8v8` vs `fp8` for 8-bit KV; `u4` vs `u4_fp8` for MTP draft; and GPU-tuned top-end `K`.

---

### Phase 3 — 3-Stage Fast Quality & Token-Efficiency Validation

Every feasible level is validated through three escalating stages (via `run_fast_val.py`):

1. **Stage 1A — Short Teacher-Forced Fidelity (≈1–2 min/level)**:
   - Compute exact FP64 top-10 renormalized **EAR@10 (vs BF16)** and **ΔKL@10 (vs Base)** with **paired 95% bootstrap CI** across `hc2`, `hc2-L`, and `voxel-dev`.
   - Formula (exact match with `kindex-eval/score_fidelity.py`):
     $$\text{EAR}(p, q) = \min\!\Big(1, \sum_{i \in \text{top-}k} \min(p_i, q_i)\Big), \qquad \text{KLD}(p \| q) = \max\!\Big(0, \sum_{i \in \text{top-}k} p_i (\log p_i - \log q_i)\Big)$$
2. **Stage 1B — Long-Context Fidelity & 60-Point Discriminative `LongCtx` Suite (≈1–2 min/level)**:
   - Teacher-forced paired `Long KLD` / `Long EAR` vs Base at **16k, 32k, and 57k** prefix lengths.
   - **60-point deterministic `LongCtx` suite** (`4 families × {16k, 32k, 57k}`, replacing trivial single-needle which saturates at 100%):
     - `var_chain` (4 pts/len): 8-hop out-of-order arithmetic pointer chain + decoy chains + mid-chain `OVERRIDE`.
     - `ledger_agg` (4 pts/len): 20 scattered `LEDGER_EVENT` records across 5%–95% depth requiring exact count, sum, max-ID, and regional delta.
     - `state_override` (6 pts/len): 6 chronological config keys across 5%–95% depth with lookalike decoys, `DRAFT_IGNORE`, late `SUPERSEDES`, and `REVERT` (preserving early 5%–15% `SET` recall).
     - `freq_audit` (6 pts/len): 24 scattered `AUDIT_ERR` records across 5 classes + 8 `AUDIT_INFO` decoys requiring exact per-class counts and `most_frequent`.
3. **Stage 2 — 34-Item Agentic, Schema, Tool & Loop Proxy (≈2–4 min/level)**:
   - **Suite A (12 items)**: Flat-key JSON schema compliance under strict formatting constraints.
   - **Suite B (10 items)**: Multi-turn mock-tool debugging episodes.
   - **Suite C (12 items)**: Concise multi-step reasoning tasks.
   - Computes `val_acc`, `loop_rate`, `hmm`/`wait` hesitation counts, authentic natural-EOS `Chat MTP Len`, and **strict penalty-only Token Efficiency** (`min(1.0, Base_tokens / level_tokens)` — never grants a `>1.0x` speedup bonus for shorter/truncated outputs even when `loop_breaker` is enabled, while strictly penalizing token inflation `< 1.0`):
     $$\text{Effective Decode tok/s}(L, B) = \text{Raw Decode tok/s}(L, B) \times \min\!\Big(1.0,\ \text{TokenEfficiency}(L)\Big)$$
4. **Stage 3 — Targeted Real-Eval Spot Check**:
   - Run the top 2–3 Pareto-optimal levels on a full downstream benchmark slice (`kindex-eval` / coding / GPQA / long-context eval) before publishing final defaults.

---

### Phase 4 — Preemption-Free Speed Matrix (`B = 1, 2, 4, 8` at `8k in / 64k out`)

Run `run_speed_matrix.py` against each feasible level:
- **Multi-batch JIT warmup**: Warm up BOTH single-stream (`B=1`, 4608-tok prompt -> 64 out) AND concurrent multi-batch (`B=4`, 2048-tok prompts -> 32 out) before timing so `PP B=2/4/8` and batched MXFP4/INT4/QSA Triton kernels have zero cold JIT spikes.
- **Realistic non-repeating prompts**: Deterministic 8,192-token prompts built from distinct CPython stdlib source + prose chunks per concurrent stream (prevents synthetic prefix-cache cheating and artificial n-gram spikes!).
- **Strict streaming metrics**:
  - `TTFT_all` (time until all `B` concurrent requests emit their first token) → `PP8k = (B * 8192) / TTFT_all`
  - Sustained decode throughput across the trajectory (checkpointed at 4k, 8k, 16k, 32k, 48k, 64k generated tokens; supports `--decode-tokens 65536` for official full 8k→64k runs and `--decode-tokens 2048` / `--mode quick` for rapid autotune screening).
  - Scrape `/metrics` before & after EVERY batch size:
    - Assert `Δ vllm:num_preemptions_total == 0`. If `> 0`, mark that `(level, batch)` cell as `PREEMPT` (never mix preempted thrashing into valid speed curves!).
    - Extract `mtp_accept_rate` and `mtp_mean_accept_len`.
  - Sample `nvidia-smi` peak VRAM (`peak_vram_mib`).

---

### Phase 5 — Pareto Frontier, Cache Persistence & `--apply`

1. **Pareto Dominance**: A valid level `A` (`status == "ok"`, `preemptions == 0`) is Pareto-optimal for batch `B` iff no other valid level `B'` has both `EffectiveTokS(B') ≥ EffectiveTokS(A)` and `MaxKLD(B') ≤ MaxKLD(A)` with at least one strict inequality.
2. **Cache Persistence**: Write the profile to:
   ```text
   ~/.cache/kaillm/autotune/<gpu_slug>__<model_slug>.json
   ```
3. **Automated Serving Selection**:
   ```bash
   # Explore & cache all 10 levels, then render Markdown + CSV tables:
   kaillm autotune <MODEL> --ple <ENGRAM> --max-model-len 73728 --out ./autotune_tables

   # Automatically pick and launch the fastest level with ΔKL <= 0.02 and EAR >= 0.95:
   kaillm serve <MODEL> --ple <ENGRAM> --max-model-len 73728 \
       --autotune --autotune-apply --autotune-budget 0.02 --autotune-min-ear 0.95
   ```
4. **Promoting Findings to `kaillm/trust_me_bro.py`**: If a level is strictly dominated or fails the Sanity Gate across tested checkpoints on a GPU class, refine its pure 3-axis knob combination in `kaillm/trust_me_bro.py`, re-verify with Stages 1–2 and `tests/test_trust_me_bro_10.py`, and regenerate `runtime-source/source-lock.json` whenever any file under `runtime-source/` changes.
