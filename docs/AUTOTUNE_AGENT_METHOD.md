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
1. Phase 0 (Recon): Run `kaillm doctor` and `kaillm autotune {MODEL} --dry-run`. Verify checkpoint format (ITQ/GGUF/Humming), active VRAM weight bytes, MTP/Engram presence, native CUDA extensions (`_C_gguf` on sm_86, FP8 TC on sm_89+), and theoretical bandwidth ceiling (`BW_GBps / active_weight_GB`).
2. Phase 1 (Amdahl Profile on L0): Serve L0 exact baseline (`--trust-me-bro 0`), capture PP8k and B=1/2/4/8 decode timings plus kernel breakdown (MoE GEMV/GEMM, attention + KV reads, recurrent/GDN state, lm_head, Engram, launch overhead). Identify the top 2 bottlenecks at B=1 and B=8 before tuning.
3. Phase 2 (Candidate Ladder & Pruning): Sweep L0..L10 (`--trust-me-bro 0..10`), adapting architecture-specific knobs (act quant dtype, KV quant mode, sparse attention budget, MoE top-k, MTP draft length K, relaxed verification, loop-breaker, recurrent state dtype) to the GPU's compute capability and VRAM headroom. Mark infeasible OOM levels cleanly without wasting retries.
4. Phase 3 (3-Stage Quality & Token-Efficiency Gate):
   - Stage 1A: Paired FP64 ΔKL@10 and EAR@10 with 95% bootstrap CI vs L0 & BF16 ref on fast teacher-forced suites (`hc2`, `hc2-L`, `voxel-dev`).
   - Stage 1B: Long-context (16k–64k) paired KLD/EAR vs L0 + deterministic multi-needle passkey retrieval (exposes KV/RoPE/sink drift hidden by short prompts).
   - Stage 2: 34-item agentic/schema/tool/loop proxy measuring pass rate, truncation/loop rate, `hmm`/`wait` hesitation counts, **Token Efficiency** (`L0_total_tokens / level_total_tokens`), and **Effective tok/s** (`raw_tok_s * token_efficiency`).
   - Stage 3: Spot-check top 2–3 Pareto winners on a real downstream benchmark slice to rule out silent accuracy collapse.
5. Phase 4 & 5 (Preemption-Free Speed Matrix & Deliverables): Measure Batch 1, 2, 4, 8 at 8k-in/64k-out with `num_preemptions_total == 0` verified via `/metrics`, record peak VRAM and MTP accept rate, extract the 2D Pareto frontier on `(effective_tok_s, max(ΔKL_short, ΔKL_long))`, save `~/.cache/kaillm/autotune/<gpu>__<model>.json`, and output Markdown + CSV + HTML Pareto tables.

Hard Rules:
- NEVER report a speed number from a run with `num_preemptions_total > 0` without flagging it invalid.
- NEVER report raw tok/s without Token Efficiency and Effective tok/s (lossy tweaks that trigger verbose loops are net slower!).
- NEVER silently enable lossy speculative acceptance on L0..L7 (`KAILLM_T2_LOSSY_SPEC=0` must be verified).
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

### Phase 1 — Amdahl Profiling on L0 (Exact Baseline)
Start L0 exact baseline (`--trust-me-bro 0`):
- `activation_quant=none`, `kv_mode=bf16`, full sparse-attention budget (`2048`), full MoE `top_k`, speculation `off`.
- Measure:
  - Prompt processing throughput (`PP8k`, tok/s)
  - Decode throughput at `B=1, 2, 4, 8` (at both short context and 8k→64k long context)
  - Component time split (via CUDA events / PyTorch profiler on 10 steady-state steps):
    1. MoE expert projections (gate/up/down)
    2. Attention + KV cache reads/writes (scales strongly with context & batch!)
    3. Recurrent/GDN/Mamba layers
    4. Dense projections & `lm_head`
    5. Host-offloaded Engram/PLE lookup + CPU scheduling overhead
- **Decision rule**: Order optimizations by Amdahl share × safety. Always harvest **zero-KL** wins first (L1 lossless MTP + quantized draft), then **near-lossless MoE activation quant** (L2), then **KV bandwidth/capacity compression** (L3–L6, critical for `B=4/8` at 64k and tight 24 GB VRAM!), then **aggressive dense/lm_head quant + sparse budget** (L7), then **anti-looping relaxed speculation + MoE top-k pruning + BF16 recurrent state** (L8–L10).

---

### Phase 2 — Canonical 10-Level `--trust-me-bro` Ladder Design
Each level `L0..L10` must be a **monotonic, interpretable, self-contained operating point**:

| Level | Tier | Core Knobs Added | Quality Target |
|---:|---|---|---|
| **L0** | Exact | BF16 act, BF16 KV, QSA 2048, top-k 8, spec off | Reference (`ΔKL = 0.0000`, `EAR = 1.0000`) |
| **L1** | Lossless | Lossless MTP `K=3` (`u4_fp8`/`u4` draft) | `ΔKL ≤ 0.0005`, `EAR ≥ 0.999` |
| **L2** | Near-lossless | Safe MoE-only act quant (`fp8_row`/`fp8_moe` on `sm_89+`, `i8_row`/`i8_moe` on `sm_86`) + MTP `K=3` | `ΔKL ≤ 0.003`, `EAR ≥ 0.985` |
| **L3** | Near-lossless | + post-RMSNorm dense FP8 (`sm_89+`) + **8-bit KV** (`fp8` on `sm_89+`, `k8v8` on `sm_86`, sink=16/recent=128) | `ΔKL ≤ 0.006`, `EAR ≥ 0.975`, Needle `100%` |
| **L4** | Near-lossless | + **Asymmetric higher-K-bit KV** (`k8v4`, sink=16/recent=128) + lossless MTP `K=4` | `ΔKL ≤ 0.010`, `EAR ≥ 0.965`, Needle `≥ 95%` |
| **L5** | Balanced | + Full safe act quant (`nolmhead`/`fp8_all`/`i8_all`, protecting HC/routers/indexers/lm_head) + **TurboQuant 4-bit KV (`tq4`)** + MTP `K=4` | `ΔKL ≤ 0.018`, `EAR ≥ 0.950`, Needle `≥ 95%` |
| **L6** | Balanced | + **TurboQuant 3.5-bit KV (`tq35` w/ 1-bit QJL K residual)** + QSA budget `1536` + MTP `K=4` | `ΔKL ≤ 0.025`, `EAR ≥ 0.935`, Needle `≥ 90%` |
| **L7** | Aggressive | + Aggressive act + `lm_head` quant (`sym5_i8` / `all` low `MIN_M`) + **Asymmetric K4V2 KV** (4.92×, beats symmetric TQ3 at same bytes) + QSA `1024` + decode-only mid-layer MoE `top_k=7` + lossless MTP `K=5` | `ΔKL ≤ 0.045`, `EAR ≥ 0.900`, Needle `≥ 85%` |
| **L8** | Aggressive (Consensus-Ready) | + **Asymmetric K4V2 KV** + QSA `512` + decode-only mid-layer MoE `top_k=6` + **Mild anti-looping relaxed spec** (`K=5`, `beta=1.45`, `exact_period=24`) + `--loop-breaker hmm3` | Modest single-sample drop OK; coherent, TokEff `≥ 1.00x` |
| **L9** | Extreme (Consensus-Ready) | + Decode-only mid-layer MoE `top_k=5` + **TQ2.5 KV (QJL)** + QSA `256` + **Medium relaxed spec** (`K=5..6`, `beta=2.0`) + `hmm3` | Strong multi-batch throughput for future `--consensus`; LoopRate `< 15%` |
| **L10** | Extreme | Max act + mid-layer MoE `top_k=4` + **TQ2.5** + QSA `128` + guarded `--mamba-cache-dtype bfloat16` + **Aggressive relaxed spec** (`K=6..7`, `beta=3.2`) + `--loop-breaker strong` | Max preemption-free throughput; coherent non-looping output |

**Architecture Adaptation Rules for Future Models**:
- **No MTP head**: L1 becomes lossless prompt-lookup `ngram` / `suffix` (opt-in via `KAILLM_QWEN4_NGRAM_FALLBACK=1`) or exact pass-through; L8–L10 rely on KV compression + sparse budget + MoE top-k + loop-breaker instead of lossy MTP.
- **Dense (non-MoE) models**: Replace MoE activation quant & MoE top-k knobs with post-RMSNorm FFN/QKV FP8/INT8, wider KV quantization steps (`fp8 → k8v4 → tq4 → tq35 → tq3 → tq25`), and sparse/Quest attention budgets.
- **Ampere (`sm_80`/`sm_86`) vs Ada/Hopper/Blackwell (`sm_89+`)**: Automatically substitute `i8_row`/`i8_moe`/`i8_all` for `fp8_*`, `k8v8` (Hadamard INT8) for `fp8` KV, and `u4` for `u4_fp8` MTP draft.

---

### Phase 3 — 3-Stage Fast Quality & Token-Efficiency Validation

Every feasible level is validated through three escalating stages (via `run_fast_val.py`):

1. **Stage 1A — Short Teacher-Forced Fidelity (≈1–2 min/level)**:
   - Compute exact FP64 top-10 renormalized **EAR@10** and **ΔKL@10** with **paired 95% bootstrap CI** against both L0 and BF16 references across `hc2`, `hc2-L`, and `voxel-dev`.
   - Formula (exact match with `kindex-eval/score_fidelity.py`):
     $$\text{EAR}(p, q) = \min\!\Big(1, \sum_{i \in \text{top-}k} \min(p_i, q_i)\Big), \qquad \text{KLD}(p \| q) = \max\!\Big(0, \sum_{i \in \text{top-}k} p_i (\log p_i - \log q_i)\Big)$$
2. **Stage 1B — Long-Context Fidelity & Needle Retrieval (≈2–3 min/level)**:
   - Teacher-forced paired KLD/EAR at **16k, 32k, and 57k** prefix lengths (compared against L0's saved top-10 logprobs) — catches KV-quantization RoPE phase distortion and value-outlier collapse that short prompts completely miss!
   - Deterministic multi-needle passkey retrieval at 16k/32k/57k (`needle_acc ∈ [0, 1]`).
3. **Stage 2 — 34-Item Agentic, Schema, Tool & Loop Proxy (≈2–4 min/level)**:
   - **Suite A (12 items)**: Flat-key JSON schema compliance under strict formatting constraints.
   - **Suite B (10 items)**: Multi-turn mock-tool debugging episodes.
   - **Suite C (12 items)**: Concise multi-step reasoning tasks.
   - Computes:
     - `val_acc`: overall pass rate (`0..1`) and `val_acc_retention = val_acc / L0_val_acc`
     - `loop_rate`: fraction of items hitting max_tokens truncation or repetitive reasoning loops
     - `hesitation_count`: occurrences of `"Hmm"`, `"Wait"`, etc.
     - **Token Efficiency**:
       $$\text{TokenEfficiency}(L) = \frac{\text{TotalCompletionTokens}(L_0)}{\text{TotalCompletionTokens}(L)}$$
     - **Effective Throughput**:
       $$\text{Effective tok/s}(L, B) = \text{Raw tok/s}(L, B) \times \text{TokenEfficiency}(L)$$
       *(If a level increases raw tok/s by +15% but bloats chain-of-thought length by +25%, its Token Efficiency is `0.80x` and Effective tok/s is `0.92x` — strictly slower for real users! Conversely, `--loop-breaker hmm3` cuts hesitation bloat and can achieve `TokenEfficiency > 1.05x`!)*
4. **Stage 3 — Targeted Real-Eval Spot Check**:
   - Run the top 2–3 Pareto-optimal levels (e.g., balanced winner, fast winner, max-speed winner) on a full downstream benchmark slice (`kindex-eval` / coding / GPQA / long-context eval) before publishing final defaults.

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
