# kaiLLM `--autotune` & 10-Level `--trust-me-bro` Repeatable Agent Method

This document defines the **self-contained, repeatable protocol and agent prompt** for discovering, validating, and producing the 10-level `--trust-me-bro` (`L0..L10`) Pareto speed tables for **any future `(model, GPU)` pair** in kaiLLM.

Use this either automatically via `kaillm autotune <model>` or by handing the prompt in Section 1 to a coding/benchmarking agent with GPU access.

---

## 1. Copy-Paste Agent Prompt (Any Future `(model, GPU)` Pair)

```text
You are running the kaiLLM `--autotune` & 10-level `--trust-me-bro` discovery campaign for:
- Model: {MODEL_PATH_OR_HF_SPEC}
- Optional External PLE/Engram: {PLE_PATH_OR_NONE}
- Target GPU: {GPU_NAME} ({COMPUTE_CAPABILITY}, {VRAM_GB} GB VRAM)
- Target Workload: Batch = 1, 2, 4, 8 at {PROMPT_TOKENS} in / {DECODE_TOKENS} out (default 8k in / 64k out, max-model-len 73728)

Follow the 5-Phase kaiLLM Autotune Protocol in `docs/AUTOTUNE_AGENT_METHOD.md`:
1. Phase 0 (Recon): Run `kaillm doctor` and `kaillm autotune {MODEL} --dry-run`. Verify checkpoint format (ITQ/GGUF/Humming), active VRAM weight bytes, `lm_head` & dense weight dtypes, MTP/Engram presence, native CUDA extensions (`_C_gguf` on sm_86, FP8 TC on sm_89+), and theoretical bandwidth ceiling (`BW_GBps / active_weight_GB`).
2. Phase 1 (Amdahl Profile on `Base` = Lossless MTP): Serve `Base` (`--trust-me-bro 0`, lossless MTP `K=3` where supported + exact BF16 KV + exact activations; plus optional `No-MTP Ref`), capture real CUDA-graphed `PP8k` Prefill and `B=1/2/4/8` Decode microsecond breakdown (MTP draft `blk.40` + `lm_head` vs target verify: MoE routed, GDN dense/state, QSA attn/KV, target `lm_head`, shared expert, HC, Engram, rejection sampler). Identify the top bottlenecks before tuning.
3. Phase 2 (Fast Candidate Screening & Geometric 10-Level Spacing): Run `probe_candidates.py` (~60–90s/candidate across 12–25 single-axis + stacked approximate levers: ultra-fast MTP drafter + shortlist `lm_head`, fused quantized KV, QSA budget pruning, decode-only MoE `top_k` / dynamic `prob_thresh` / `SKIP_MOE_LAYERS`, whole-layer `SKIP_GDN_LAYERS`, target `lm_head` & dense quant, and confidence-gated aggressive lossy speculation `K=4..32`). Run `autotune.select_spaced_10_levels()` (exact Uniform Log-Speedup DP) to drop flat/dominated configs and space **`L1..L10` geometrically** above `Base` all the way to **`L10 >= 10x`**!
4. Phase 3 (3-Stage Quality & Token-Efficiency Gate):
   - Stage 1A: Paired FP64 ΔKL@10 (vs Base) and EAR@10 (vs BF16) with 95% bootstrap CI on fast teacher-forced suites (`hc2`, `hc2-L`, `voxel-dev`).
   - Stage 1B: Long-context (16k / 32k / 57k) paired KLD/EAR vs Base + **60-point discriminative `LongCtx` suite** (`var_chain`, `ledger_agg`, `state_override`, `freq_audit` — replaces saturated single-needle!).
   - Stage 2: 34-item agentic/schema/tool/loop proxy measuring pass rate, truncation/loop rate, `hmm`/`wait` hesitation counts, strict penalty-only **Token Efficiency** (`min(1.0, Base_tokens / level_tokens)` — NEVER grants a `>1.0x` speedup bonus for shorter/truncated outputs, ALWAYS penalizes token inflation!), and **Effective Decode tok/s** (`raw_tok_s * token_efficiency`).
   - Stage 3: Spot-check top 2–3 Pareto winners on a real downstream benchmark slice to rule out silent accuracy collapse.
5. Phase 4 & 5 (Preemption-Free Speed Matrix & Deliverables): Measure Batch 1, 2, 4, 8 at 8k-in/64k-out with `num_preemptions_total == 0` verified via `/metrics`, explicitly separating **Prefill (`PP8k` B=1..8)** and **Decode (`TG` B=1..8 + `Speedup vs Base` + `Speedup vs No-MTP`)**, extract the 2D Pareto frontier on `(effective_decode_tok_s, max(ΔKL_short, ΔKL_long))`, save `~/.cache/kaillm/autotune/<gpu>__<model>.json`, and output **strictly one-value-per-cell**, plain-English Markdown + CSV + HTML Pareto tables.

Hard Rules:
- **Target model weight modification is strictly forbidden**; weight quantization/shortlisting is allowed **ONLY** on speculators/drafters (MTP, standalone draft models, etc.). Never re-quantize target `lm_head`, target dense, or target MoE weights (`KAILLM_QWEN4_LMHEAD_QUANT`, `KAILLM_T2_Q5_LM_HEAD`, `KAILLM_ACT_QUANT_DENSE`, `KAILLM_T2_Q4_*` must stay off/unset!).
- NEVER report a speed number from a run with `num_preemptions_total > 0` without flagging it invalid.
- NEVER pack two values into one table cell (no slashes or parenthetical speedups inside numeric cells); separate Decode+Quality and Prefill tables cleanly.
- NEVER count lossless MTP as a Trust-Me-Bro level: `Base` = Lossless MTP, `L1..L10` = 10 distinct geometrically spaced lossy levels with zero flat/redundant steps.
- NEVER use BF16 for GDN/Mamba recurrent states (causes severe long-context CoT collapse; keep FP32 or FP16!).
- NEVER report raw tok/s without strict penalty-only Token Efficiency (`<= 1.0`) and Effective Decode tok/s (`Raw × min(1.0, Token Efficiency)`).
- NEVER quantize sensitive control paths (routers, Hyper-Connections, sparse attention BF16 indexers, attention sinks) without explicit ablation proof.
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
1. **GPU identity**: compute capability (`sm_120`, `sm_86`, etc.), total/free VRAM, FP8 E4M3 Tensor Core support (`cap >= 8.9`), INT8 Tensor Core support (`cap >= 7.5`), and peak DRAM bandwidth `BW` (e.g., 1792 GB/s on RTX 5090, 936 GB/s on RTX 3090).
2. **Checkpoint properties**:
   - Format: `itq` (kaiPTQ trellis GGUF), `gguf` (standard/GSQ-RCO/Unsloth GGUF), or `humming` (safetensors).
   - On-GPU weight bytes (excluding CPU-offloaded PLE/Engram tables) vs available VRAM.
   - Speculation capability: embedded MTP head (`mtp_layers > 0`) vs standalone draft vs non-MTP (`ngram`/`suffix` fallback).
3. **Host RAM & Engram Pinning**: Auto-detect available host RAM respecting container cgroup v2/v1 limits (`min(cgroup_avail, MemAvailable)`). For Qwen4 with a 41 GiB BF16 PLE/Engram table, set `KAILLM_QWEN4_ENGRAM_PIN=1` (`FULL_DECODE_ONLY` CUDA graphs, peak decode speed) whenever available host RAM `>= 110 GiB`, and fall back to `KAILLM_QWEN4_ENGRAM_PIN=0` (demand-paged host mmap) on tighter containers (`< 110 GiB`). Keep `ENGRAM_PIN` uniform across L0..L10 for apples-to-apples comparisons.
4. **Roofline ceiling**: `max_B1_tok_s_roofline ≈ BW / active_bytes_per_token`. Compare L0 B=1 decode against this ceiling to see whether the bottleneck is weight bandwidth, KV-cache bandwidth, compute (prefill / high batch), or CPU/kernel-launch overhead.

---

### Phase 1 — Amdahl Profiling on `Base` (Lossless MTP Baseline)
Start `Base` (`--trust-me-bro 0`, lossless MTP `K=3` where supported + exact BF16 KV + exact activations; plus optional `No-MTP Ref` via `--trust-me-bro 0 --spec-tokens 0`):
- `activation_quant=none`, `kv_mode=bf16`, full sparse-attention budget (`2048`), full MoE `top_k=8`, FP32 FlashInfer GDN state (`auto`).
- Measure:
  - Prompt processing throughput (`PP8k` at `B=1, 2, 4, 8`, tok/s)
  - Decode throughput at `B=1, 2, 4, 8` (at both short context and 8k→64k long context)
  - Component time split (via CUDA events / PyTorch profiler on 10 steady-state steps):
    1. MoE expert projections (gate/up/down)
    2. Attention + KV cache reads/writes (scales strongly with context & batch!)
    3. Recurrent/GDN/Mamba layers (keep FP32 `mamba_ssm_cache_dtype=auto` — never FP16/BF16!)
    4. Dense projections & `lm_head` (target + MTP draft)
    5. Host-offloaded Engram/PLE lookup + CPU scheduling + rejection sampler overhead
- **Decision rule**: Order optimizations by Amdahl share × quality preservation while keeping **target checkpoint weights 100% untouched** (weight quantization/shortlisting is permitted ONLY on speculators/drafters like MTP or standalone draft models!). Start with **exact lossless acceleration (`L1`, `k8v4` KV + `i8_row` act quant + lossless MTP `K=5`)**, then **Full-40L Confidence-Gated Direct-Shortlist (`L2..L3`)** combining PM-KVQ layer-adaptive KV (`k4v2`/`tq25` + protected edge QSA layers), `MOE_TOPK=6..5`, and periodic exact verification (`EXACT_PERIOD=16/12`), then escalate through **progressive depth-skipped Trust-Draft (`L4..L10`, `keep:30 → keep:4`, `K=10 → 31`)** up to **`>=10x–11.5x` Decode B=1** — while keeping FP32 GDN states and prefill chunks (`DECODE_MAX_TOKENS=512`) 100% protected!

---

### Phase 2 — Empirical Candidate Screening & Geometric 10-Level Ladder Discovery
**Never hardcode 10 guessed levels without empirical spacing** (guessed ladders often produce flat clusters with `<5%` step gains). Instead:
1. Define **`Base` (`--trust-me-bro 0`)** as **Lossless MTP (`K=3` where supported) + exact BF16 KV + exact activations** (optionally recording an exact `No-MTP Ref` for absolute speedup context).
2. Run fast candidate screening (`probe_candidates.py`, ~60–90s/candidate: non-cached 8k Prefill, B=1/4/8 short Decode, 8-window Stage 1A ΔKL, and 16k 20-point `LongCtx`) over 12–25 orthogonal + stacked approximate configurations spanning:
   - **Ultra-fast speculator/drafter acceleration (draft-only!)**: weight quantization & vocabulary shortlisting are strictly confined to speculators/drafters (MTP `blk.40`: `Q4_0` + `sym4_i8` draft dense + `MTP_MOE_TOPK=8→1` + `MTP_QSA_BUDGET=1024→64` + `MTP_LMHEAD_QUANT=u4→u3` + `MTP_LMHEAD_SHORTLIST=32768→16384`, or standalone draft models), unlocking `K=5..31` with ZERO target weight modification!
   - **Layer-adaptive PM-KVQ single-launch fused KV compression**: `k8v4` (`2.56x`) → `k4v2` (`edge=k8v4`) → `tq25` (`edge=k4v2`, `5.61x` main KV compression with protected edge QSA layers `3` & `39`) → uniform `tq25` (`5.82x`), zero extra KV cache groups and zero preemption!
   - **Dynamic activation precision (zero target weight modification!)**: fused `i8_row` / `fp8_moe` MoE activation quant and `prenorm` dense FP8 prefill activations (`MIN_M=16` on `sm_89+`), keeping **target checkpoint weights 100% untouched** and **FP32 FlashInfer GDN recurrent states everywhere — NEVER BF16 or FP16!**
   - **Decode-only MoE & Depth Pruning** (prefill chunks stay 100% full 40L `top_k=8` via true decode-only gating!): `MOE_TOPK` `8→1` and contiguous depth pruning `SKIP_DECODE_LAYERS=keep:30→keep:4` (+ `SKIP_PLE_ON_DECODE=1` at `L10`). Never bypass isolated GDN layers inside HyperConnection stacks (`SKIP_GDN_LAYERS` collapses residual streams).
   - **Lossless (`L1`) → Confidence-Gated (`L2..L3`) → Trust-Draft 1-Row Verify (`L4..L10`)**: `K=5..31` with `NO_BI_GUARD=1` (preserving exact `rep3_same | pingpong4 | cyc3_rep | cyc4_rep` cycle guards), `EXACT_PERIOD=16/12` on `L2..L3`, and `--loop-breaker strong`.
3. Run **`autotune.select_spaced_10_levels()`** (exact Uniform Log-Speedup Dynamic Programming over the strict 2D Pareto frontier):
   - Automatically filters out OOM, preempted, dominated, and CoT-inflated (`token_efficiency < 0.70`) configs.
   - Anchors at `Base` and the fastest valid Pareto point (**target: `L10 >= 10x`**), drops flat/redundant clusters, and chooses **10 strictly monotonic levels `L1..L10`** with uniform geometric step ratios (flagging any remaining speed gaps to fill with intermediate probes!).

#### Reference Locked Qwen4-35B-A3B Ladder (`kaillm/trust_me_bro.py`, Unified RTX 5090 + RTX 3090, Zero Target Weight Modification)

| Level | Profile | KV Cache | KV Edge | QSA Budget | MoE Top-K | Decode Layers | Spec Mode | Spec K | Loop Breaker |
|---|---|---|---|---:|---:|---|---|---:|---|
| Base | `base_lossless_mtp` | `bf16` | - | 2048 | 8 | `all:40` | `mtp_lossless` | 3 | `off` |
| L1 | `lossless_k5_k8v4` | `k8v4` | - | 1024 | 8 | `all:40` | `mtp_lossless` | 5 | `off` |
| L2 | `confgate_k6_k4v2` | `k4v2` | `k8v4` | 512 | 6 | `all:40` | `mtp_confgate_gentle` | 6 | `strong` |
| L3 | `confgate_k8_pmkvq` | `tq25` | `k4v2` | 256 | 5 | `all:40` | `mtp_confgate_balanced` | 8 | `strong` |
| L4 | `turbo_keep30_k10` | `tq25` | `k4v2` | 256 | 3 | `keep:30` | `mtp_trust_draft` | 10 | `strong` |
| L5 | `turbo_keep24_k12` | `tq25` | - | 256 | 3 | `keep:24` | `mtp_trust_draft` | 12 | `strong` |
| L6 | `turbo_keep18_k15` | `tq25` | - | 192 | 2 | `keep:18` | `mtp_trust_draft` | 15 | `strong` |
| L7 | `hyper_keep12_k17` | `tq25` | - | 192 | 2 | `keep:12` | `mtp_trust_draft` | 17 | `strong` |
| L8 | `hyper_keep9_k20` | `tq25` | - | 128 | 2 | `keep:9` | `mtp_trust_draft` | 20 | `strong` |
| L9 | `ultra_keep6_k23` | `tq25` | - | 128 | 2 | `keep:6` | `mtp_trust_draft` | 23 | `strong` |
| L10 | `max_tmb_keep4_k31` | `tq25` | - | 64 | 1 | `keep:4` | `mtp_trust_draft` | 31 | `strong` |

**Architecture Adaptation Rules for Future Models**:
- **No MTP head**: `Base` is exact lossless serving; L1+ explores suffix/ngram prompt-lookup fallback alongside KV compression, `lm_head` runtime quant, sparse budget pruning, and decode-only MoE/layer skipping.
- **Dense (non-MoE) models**: Replace MoE pruning knobs with post-RMSNorm FFN/QKV FP8/INT8, wider KV quantization steps, sparse attention budgets, and progressive depth/layer skipping.
- **Ampere (`sm_80`/`sm_86`) vs Ada/Hopper/Blackwell (`sm_89+`)**: Automatically substitute `i8_row`/`i8_moe`/`i8_all` for `fp8_*`, `k8v8` for `fp8` KV, and `u4` for `u4_fp8` MTP draft.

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
- **Realistic non-repeating prompts**: Deterministic 8,192-token prompts built from distinct CPython stdlib source + prose chunks per concurrent stream (prevents synthetic prefix-cache cheating and artificial n-gram spikes!).
- **Strict streaming metrics**:
  - `TTFT_all` (time until all `B` concurrent requests emit their first token) → `PP8k = (B * 8192) / TTFT_all`
  - Sustained decode throughput across the trajectory (checkpointed at 8k, 16k, 32k, 48k, 64k generated tokens; supports `--decode-tokens 65536` for official full 8k→64k runs and `--decode-tokens 2048` / `--mode quick` for rapid autotune screening).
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
4. **Promoting Findings to `kaillm/trust_me_bro.py`**: If a level is strictly dominated across all tested checkpoints on a GPU class (e.g., slower AND higher ΔKL than its neighbor), refine its knob combination in `kaillm/trust_me_bro.py`, re-verify with Stages 1–2 and `tests/test_trust_me_bro_10.py`, and regenerate `runtime-source/source-lock.json` if any file under `runtime-source/` changed.
