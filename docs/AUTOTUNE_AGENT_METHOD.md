# kaiLLM `--autotune` & 10-Level `--trust-me-bro` Repeatable Agent Method

This document defines the **self-contained, repeatable protocol and agent prompt** for discovering, validating, and producing the 10-level `--trust-me-bro` (`Base` + `L1..L10`) Pareto speed tables for **any future `(model, GPU)` pair** in kaiLLM.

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
   - Axis A (Pure Activation-Only Quant): MoE `i8_row -> mxfp4_row` (`sm_100+`) / `i4_row` (`sm_75..sm_89`) + `KAILLM_ITQ_FUSED_COMBINE=1` + `KAILLM_ACT_QUANT_DENSE=pure_i8_tok_prenorm` on `Q8_0` GGUF/ITQ dense (ephemeral on-the-fly INT8 activations via bit-exact `repack_gguf`, zero weight shadows); Humming `fp8_moe/i8_moe -> fp8_all/i8_all -> mxfp4_moe/i4_moe`. Keep `DECODE_ROWS=2048` / `MOE_MIN_R=2048` so `B=1..8` verify stays on direct packed-weight `grouped_bm8`.
   - Axis B (Pure KV Cache, Recurrent State & QSA Attention): FP32 FlashInfer GDN (`mamba_ssm_cache_dtype=auto`, NEVER `bfloat16`!) with bit-exact `KAILLM_GDN_SINGLE_SLOT=1`, QSA KV `bf16 -> k8v4 -> k4v2/k8v4 -> tq25/k4v2 -> tq25` (`KV_SINK=16`, `KV_RECENT >= 64`), decode `QSA_BUDGET 2048 -> 128` (strictly floored `>= 128`), and full exact QSA prefill (NEVER `QSA_PREFILL_MODE=window`, which blinds 16k–57k long-context recall!).
   - Axis C (Speculator-Only Optimization & Bounded Tiered Verification): Sharp `MTP_MOE_TOPK=8` (`q4_0` draft MoE, `sym4_i8` draft dense, `u4` `32k -> 16k` shortlist) or `DFlash2-W4A16 K=7` (`u4/32k..16k`, `DIRECT_SHORTLIST=0`) or `NgramGPU` (`0 MB`), paired with bounded tiered `CRIT_MODE=all -> math_stop` (protecting digits, arithmetic ops, JSON/XML structure `{}<>":`, and stop tokens; `CRIT_GAP=0.0..2.0`, `NONCRIT_GAP=4.0..8.5`), `PROTECT_STOP=1`, zero-distortion 3-token repeat guard (NO `MTP_REPEAT_PENALTY`!), and `--loop-breaker strong`.
   Every level `L1..L10` MUST pass the 6-item `T=0.0` Sanity Gate (`>= 4/6` on GSM8K + JSON + Tool + Instruction) before entering the locked ladder.
4. Phase 3 (3-Stage Quality & Token-Efficiency Gate):
   - Stage 1A: Paired FP64 ΔKL@10 (vs Base) and EAR@10 (vs BF16) with 95% bootstrap CI on fast teacher-forced suites (`hc2`, `hc2-L`, `voxel-dev`).
   - Stage 1B: Long-context (16k / 32k / 57k) paired KLD/EAR vs Base + **60-point discriminative `LongCtx` suite** (`var_chain`, `ledger_agg`, `state_override`, `freq_audit` — replaces saturated single-needle!).
   - Stage 2: 34-item agentic/schema/tool/loop proxy measuring pass rate, truncation/loop rate, `hmm`/`wait` hesitation counts, strict penalty-only **Token Efficiency** (`min(1.0, Base_tokens / level_tokens)` — NEVER grants a `>1.0x` speedup bonus for shorter/truncated outputs, ALWAYS penalizes token inflation!), and **Effective Decode tok/s** (`raw_tok_s * min(1.0, token_efficiency)`).
   - Stage 3: Spot-check top 2–3 Pareto winners on a real downstream benchmark slice to rule out silent accuracy collapse.
5. Phase 4 & 5 (Preemption-Free Speed Matrix & Deliverables): Run a multi-batch warmup (B=1 + B=4) to eliminate cold Triton JIT spikes, measure Batch 1, 2, 4, 8 at 8k-in/64k-out with `num_preemptions_total == 0` verified via `/metrics`, explicitly separating **Prefill (`PP8k` B=1..8)** and **Decode (`TG` B=1..8 + `Speedup vs Base` + `Speedup vs No-MTP`)**, extract the 2D Pareto frontier on `(effective_decode_tok_s, max(ΔKL_short, ΔKL_long))`, save `~/.cache/kaillm/autotune/<gpu>__<model>.json`, and output **strictly one-value-per-cell**, plain-English Markdown + CSV + HTML Pareto tables.

Hard Rules (Automatic Block on Any Violation):
- **STRICT ZERO TARGET WEIGHT MODIFICATION & ZERO PERSISTENT WEIGHT SHADOWS**: Every target checkpoint keeps 100% of its original stored weights untouched. Weight quantization/shortlisting is allowed **ONLY** on speculators/drafters (`MTP`, `DFlash2`). Never set `KAILLM_QWEN4_LMHEAD_QUANT`, `KAILLM_T2_Q5_LM_HEAD`, `KAILLM_T2_Q4_DENSE`, `KAILLM_T2_Q4_LMHEAD`, `KAILLM_ACT_QUANT_DENSE_FP8 != off`, `KAILLM_ACT_QUANT_DENSE_HADAMARD != 0`, or `pres_i8_*`/`pres_fp8_*` dense shadows (only pure activation-only `pure_i8_{tok,grp}[_prenorm]` on `Q8_0` GGUF/ITQ dense is cleared).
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
   - **Axis A — Pure Activation-Only Quantization (0% target weight mod, 0 shadows)**:
     - ITQ (Chimachima) & GGUF (GSQ-RCO): `i8_row` (`L1..L3`) → `mxfp4_row` (`sm_100+` `L4..L10`) / `i4_row` (`sm_75..sm_89` `L5..L10`) with fused direct chunk decoders (`KAILLM_ITQ_FUSED_COMBINE=1` on ITQ) + `KAILLM_ACT_QUANT_DENSE=pure_i8_tok_prenorm` (`L3..L10`, bit-exact `repack_gguf` on `Q8_0` only, skips `Q4_K`/`Q6_K` automatically). Always keep `DECODE_ROWS=2048` / `MOE_MIN_R=2048` so `B=1..8` verify stays on direct packed-weight `grouped_bm8` instead of all-256-expert TC!
     - Humming (Dokidoki 20 GB): `fp8_moe`/`i8_moe` (`L1..L2`) → `fp8_all`/`i8_all` (`L3`) → `mxfp4_moe` (`sm_100+`, `fp4+fp8`) / `i4_moe_group` (`L4` `sm_86`) → `i4_moe` (`L5..L10` `sm_86`, native INT4 MMA on all 40/40 Dokidoki MoE layers!).
   - **Axis B — Pure KV Cache, Recurrent State & QSA Attention**:
     - `KAILLM_GDN_SINGLE_SLOT=1` (bit-exact, halves GDN VRAM, auto-disabled by `serve.py` if `--enable-prefix-caching`/`--consensus`) + **FP32 FlashInfer GDN (`auto`) everywhere** (NEVER `bfloat16`!).
     - Layer-adaptive PM-KVQ single-launch fused KV compression: `k8v4` (`L1`) → `k4v2` w/ `k8v4` edges (`L2..L3`) → `tq25` w/ `k4v2` edges (`L4..L5`) → uniform `tq25` (`L6..L10`), strictly keeping **`KV_SINK=16`** and **`KV_RECENT >= 64`** (`128 → 96 → 64`).
     - Decode `QSA_BUDGET`: `1024 → 768 → 512 → 384 → 256 → 256 → 192 → 160 → 128 → 128` (**strictly floored `>= 128`**: `QSA <= 64` + `KV_RECENT <= 48` starves reasoning/JSON/tool prompts on both GPUs!).
     - **Full Exact QSA Prefill everywhere**: NEVER enable `KAILLM_QWEN4_QSA_PREFILL_MODE=window` — live 60-pt `LongCtx` proved windowed QSA prefill blinds 16k/32k/57k retrieval (`93.3% -> 1.7%`). Prefill acceleration comes cleanly from 8-bit/4-bit activation quantization (`i8_row`, `pure_i8_tok_prenorm`, `mxfp4_row`/`i4_row`).
   - **Axis C — Speculator-Only Optimization & Bounded Tiered Verification**:
     - Sharp `MTP_MOE_TOPK=8` (`q4_0` draft MoE, `sym4_i8` draft dense, `u4` `32k → 16k` shortlist, `MTP_QSA_BUDGET == qsa_budget >= 128`, `WAIT_PENALTY=1.5..1.6`) — NEVER prune draft to `MTP_MOE_TOPK=0` or `u3/8k`, and NEVER enable `MTP_REPEAT_PENALTY` (rely on the zero-distortion 3-token repeat guard `prev1|prev2|prev3` in `_rejection_kernel`!).
     - On models without embedded MTP (e.g., Dokidoki 20 GB on 24 GB RTX 3090), pair seamlessly with **`--dflash quant-mind/Qwen4-35B-A3B-DFlash2-W4A16`** (`K=7`, `u4/32k..16k`, `DIRECT_SHORTLIST=0`, `0.38 GiB` VRAM, drops MTP's 11th QSA layer!).
     - Strictly bounded tiered verification (`KAILLM_T2_LOSSY_ACCEPT_ALL=0`, `PROTECT_STOP=1`, `PROTECT_CRITICAL=1`, `--loop-breaker strong`):
       - `L1..L2`: `CRIT_MODE=all`, `CRIT_GAP=0.0`, `EXACT_PERIOD=16`, `ConfGate(1.5 → 2.5)`
       - `L3`: `CRIT_MODE=math_stop` (protects digits, ops, JSON/XML `{}<>":`, and stop tokens), `CRIT_GAP=0.0`, `EXACT_PERIOD=16`, `ConfGate(3.5)`
       - `L4..L10`: `CRIT_MODE=math_stop`, `CRIT_GAP=0.0 → 2.0`, `ACCEPT_NONCRIT=1`, bounded `NONCRIT_GAP=4.0 → 8.5` (NEVER unbounded `-1`!).
     - GPU-aware high-`K` cap: `K = 4..20` on Blackwell (`sm_120`) and `K = 4..16` on Ampere (`sm_86`, matching `sm_86`'s `AL ~ 15–16` ceiling).
3. Run **`autotune.select_spaced_10_levels()`** (exact Uniform Log-Speedup DP over the strict 2D Pareto frontier) to confirm zero dominated or redundant levels and verify every level passes `Sanity >= 4/6`.

#### Reference Locked Qwen4-35B-A3B Pure 3-Axis Ladder (`kaillm/trust_me_bro.py`, Zero Target Weight Mod, Zero Target Pruning)

| Level | Profile (`sm_120`) | Act Quant (`sm_120` \| `sm_86` ITQ/GGUF) | Dense Act (ITQ/GGUF) | KV Cache | KV Edge | KV Recent | QSA Budget | QSA Prefill | MoE Top-K | Spec K (`sm_120` \| `sm_86`) | Crit Mode / Gap | Verify Gate |
|---|---|---|---|---|---|---:|---:|---|---:|---|---|---|
| Base | `base_lossless_mtp` | `none` \| `none` | `none` | `bf16` | - | 0 | 2048 | `full` | 8 | 3 \| 3 | off | Lossless |
| L1 | `pure_cg15_k4_k8v4` | `i8_row` \| `i8_row` | `none` | `k8v4` | - | 128 | 1024 | `full` | 8 | 4 \| 4 | `all` / `0.0` | `CG(1.5)` |
| L2 | `pure_cg25_k6_k4v2` | `i8_row` \| `i8_row` | `none` | `k4v2` | `k8v4` | 128 | 768 | `full` | 8 | 6 \| 6 | `all` / `0.0` | `CG(2.5)` |
| L3 | `pure_cg35_k8_mathstop0` | `i8_row` \| `i8_row` | `pure_i8_tok_prenorm` | `k4v2` | `k8v4` | 128 | 512 | `full` | 8 | 8 \| 8 | `math_stop` / `0.0` | `CG(3.5)` |
| L4 | `pure_nc40_k10_tq25` | `mxfp4_row` \| `i8_row` | `pure_i8_tok_prenorm` | `tq25` | `k4v2` | 96 | 384 | `full` | 8 | 10 \| 10 | `math_stop` / `0.0` | `NC(4.0)` |
| L5 | `pure_nc50_k12_tq25` | `mxfp4_row` \| `i4_row` | `pure_i8_tok_prenorm` | `tq25` | `k4v2` | 96 | 256 | `full` | 8 | 12 \| 12 | `math_stop` / `0.4` | `NC(5.0)` |
| L6 | `pure_nc60_k13_tq25` | `mxfp4_row` \| `i4_row` | `pure_i8_tok_prenorm` | `tq25` | - | 64 | 256 | `full` | 8 | 13 \| 13 | `math_stop` / `0.8` | `NC(6.0)` |
| L7 | `pure_nc65_k14_tq25` | `mxfp4_row` \| `i4_row` | `pure_i8_tok_prenorm` | `tq25` | - | 64 | 192 | `full` | 8 | 14 \| 14 | `math_stop` / `1.2` | `NC(6.5)` |
| L8 | `pure_nc72_k16_tq25` | `mxfp4_row` \| `i4_row` | `pure_i8_tok_prenorm` | `tq25` | - | 64 | 160 | `full` | 8 | 16 \| 15 | `math_stop` / `1.5` | `NC(7.2)` |
| L9 | `pure_nc80_k18_tq25` | `mxfp4_row` \| `i4_row` | `pure_i8_tok_prenorm` | `tq25` | - | 64 | 128 | `full` | 8 | 18 \| 16 | `math_stop` / `1.8` | `NC(8.0)` |
| L10 | `pure_nc85_k20_tq25` | `mxfp4_row` \| `i4_row` | `pure_i8_tok_prenorm` | `tq25` | - | 64 | 128 | `full` | 8 | 20 \| 16 | `math_stop` / `2.0` | `NC(8.5)` |

*All `L1..L10`: FP32 GDN (`auto`) + `KAILLM_GDN_SINGLE_SLOT=1` + `KV_SINK=16` + `MTP_MOE_TOPK=8` (`q4_0`, `u4/32k..16k`, no `rpen`) + `loop_breaker=strong` + all 40 target layers untouched. For Humming (`Dokidoki 20 GB`), Activation Quant adapts automatically to `fp8_moe -> fp8_all -> mxfp4_moe` (`sm_120`) / `i8_moe -> i8_all -> i4_moe_group -> i4_moe` (`sm_86`, 40/40 MoE native INT4 MMA), omits `KAILLM_ACT_QUANT_DENSE`, and pairs with `--dflash` (`K=7`, `DIRECT_SHORTLIST=0`) or standalone MTP.*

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
