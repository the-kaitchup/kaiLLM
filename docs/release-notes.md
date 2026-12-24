# Release Notes

Chronological changelog of kaiLLM releases, hardware optimizations, and newly supported model formats. For current setup instructions, start with the [README](../README.md) or [Install guide](install.md).

[Dec 24](#december-24-2026) · [Dec 23](#december-23-2026) · [Dec 22](#december-22-2026) · [Dec 21](#december-21-2026) · [Dec 18](#december-18-2026) · [Dec 14](#december-14-2026) · [Dec 9](#december-9-2026) · [Dec 6](#december-6-2026) · [Dec 3](#december-3-2026) · [Dec 2](#december-2-2026) · [Nov 27](#november-27-2026) · [0.1.0rc3–rc6](#kaillm-010rc6)

---

# December 24, 2026

- **Adaptive MoE hot-expert VRAM cache, hybrid miss backend & small-GPU 64k-output code benchmarks.**
  Added a generalized per-layer adaptive hot-expert VRAM cache (`adaptive_expert_cache.py`: TinyLFU admission, LRU-K eviction, unified transient scratch slots, shadow-slot double-buffered async promotion, and hybrid VRAM + PCIe UVA + CPU miss backend) across Mistral 5, Inkling 2 Mini, Qwen4, generic GGUF MoEs, and EXL3 MoEs. On 16 GB RTX 4060 Ti (`NemoChonk Nano 95B-A7B`), adaptive caching lifts B=1 decode from `12.65` to **`21.12 tok/s`** (`+67.0%`) and B=4 from `16.23` to **`28.73 tok/s`** (`+77.0%`). Verified full 8k-in / 64k-out B=1 code decode on `Inkling 2 Mini Chimachima Q1_0_S` across 8–12 GB GPUs: **RTX 4060 (8 GB)** `45.8 tok/s` (GPU + CPU offload), **RTX 3060 (12 GB)** `53.8` / `81.9 tok/s` (Standard / DSpark), **RTX 3080 (10 GB)** `88.4` / `150.2 tok/s`, and **RTX 4070 SUPER (12 GB)** `86.6` / `177.8 tok/s`. [Speed tables](../speed.md#gpu-4070s-1-model-inkling)
- **Zero-CUDA Windows laptop support (Intel Arc / AMD Radeon / CPU).**
  `START-HERE.bat` and `install.ps1` now automatically detect Windows laptops without an NVIDIA GPU, install lightweight Python dependencies plus the official prebuilt Windows Vulkan `llama-server.exe` binary (with automatic AVX2 CPU fallback), correct Windows 11 Lunar Lake's `128 MB` WMI iGPU stub reporting (`Intel Arc 140V (16GB)`), and filter the catalog to compatible standard GGUFs. [Windows guide](windows.md#windows-laptops-without-an-nvidia-gpu)
- **Expanded Mistral 5 Nano checkpoint format support.**
  Added native kaiLLM support for **Project Maya** GGUFs (`Maya-S`/`Maya-M`/`Maya-L`), **Agention Gyro TQ** (`TQ2_T`, `TQK6`, `TQK7` with Hadamard rotation), **Mistral 5 EXL3**, **OXIL-Q3 & OXIL-Q2.5-FITQ**, and **Sushi-STQ** (`1.75bpw`/`2.75bpw`) safetensors packs. [Mistral 5 guide](mistral5.md)

# December 23, 2026

- **EXL3 v4.1b Tensor-Core MMA & native EXL3-KFC (`spiritbuun`) support.**
  Replaced dequant-to-HBM EXL3 GEMM with zero-`W_hat` in-register `mma.sync.m16n8k16` Tensor-Core kernels (`exl3_cuda.cu` v4.1b, `sm_80+`, Linux & Windows), added zero-VRAM host-mmap `exl3_ngram_trellis` (`ng2`–`ng8`) PLE / Engram decoding, per-expert mixed fractional bitrates, `TP=2` multi-GPU support, and automatic built-in `c93e56` EXL3 MTP speculative decoding. Verified live on RTX 5090: `Qwen4-35B-A3B-EXL3-KFC-3.50bpw` reaches **`322.1 tok/s` B=1** (`200.2 tok/s` code) with built-in MTP and `16.5 GiB` VRAM; `Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw` loads in `2.49 s` (`16.7 GiB` VRAM). [EXL3 & EXL3-KFC](models.md#exl3--exl3-kfc)
- **Generic frictionless CPU+VRAM offloading (`cpu_offload.py`).**
  kaiLLM now treats total memory as **GPU VRAM + usable host RAM** across standard GGUF MoEs, EXL3 MoEs, EXL3 Dense models, and generic HF safetensors checkpoints (`--cpu-offload-gb`), automatically spilling excess layers to CPU RAM with a brief notice while keeping full-VRAM options ranked first in `kaillm deploy`.
- **vLLM-native HF safetensors pass-through, 3× faster GGUF cold boot, RTX 40xx adaptive `MMQ_X`, `hf_xet` downloads & one-click Mistral 5.**
  Auto-detects standard Hugging Face `FP8`, `AWQ`, `GPTQ`, `NVFP4`, and `BF16` repos and serves them directly via vLLM with automatic prefix caching; adds `FastGGUFReader` (`~3×` faster cold boot across generic HF GGUFs including Gemma 3, Granite, Cohere2, and DeepSeek2); adds adaptive `MMQ_X = 4/8/16/32` on RTX 40xx (`643.0 agg tok/s` B=8 on RTX 4090 Llama-3.1-8B Q4_K_M); prefers `hf_xet` multi-stream downloads in `kaillm deploy`; and wires one-click `kaillm serve` / `kaillm deploy` for Mistral 5 Nano Preview.
- **Muse Glimmer 1.5 30B (`muse-glimmer`) GGUF, `kaiPTQ` ITQ, DFlash-2 & 16 GB GPU fixes (#10).**
  Added native serving across Dondon (`Q3_K_S`), Chimachima (`IQ2_M`), and public GGUFs with automatic host-pinned BF16 `token_embd`, optional DFlash-2 (BF16 and NVFP4) speculative decoding, and 16 GB GPU memory fixes (compact backend default, freed GPU `token_embd` buffer, deferred DFlash allocations, and GeForce Blackwell INT8 ITQ prefill). [Glimmer guide](glimmer.md)

# December 22, 2026

- **One-click deployment (`./setup.sh`, `START-HERE.bat`, `kaillm deploy`), native Gemma 4 & GLM-4 GGUF, multi-GPU Chimachima (`PP>1` + DFlash2), and preinstalled FlashInfer JIT cache.**
  Added GPU-aware interactive deployment sized for up to 262k context with custom `--repo owner/repo [--gguf ...]` Hugging Face browsing, automatic multi-GPU parallelism (`--device 0,1`), default `Auto-tune` + `--consensus auto` toggles, native Gemma 4 (E2B/E4B/26B-A4B/31B) and GLM-4 GGUF support, live-verified `PP=2` Qwen4 Chimachima on `2× RTX 5060 Ti 16 GB`, and arch-matched `flashinfer-jit-cache` installation.

# December 21, 2026

- **Mistral 5 Nano Preview (`mistral5` / `nemochonk`).**
  Added serving for `mistralai/NemoChonk-Nano-95B-A7B-Preview` across the official checkpoint, Chimachima/Dondon, and public GGUFs (GPU-validated on RTX PRO 6000 and GH200), plus experimental multi-GPU (`TP>1`), Ampere, B200/B300, and DGX Spark support. [Mistral 5 guide](mistral5.md)

# December 18, 2026

- **DeepSeek-V4.1-Flash-1214 (`deepseek41`).**
  Added TP4 serving across Chimachima `ITQ-MoE`, Dondon GGUFs, and Unsloth `UD-IQ1_S`/`UD-IQ1_M` with rank-local expert sharding, zero-VRAM host Engram (`--ple`), CPU BF16 embeddings, numeric `reasoning_effort`, and `deepseek_v41` reasoning/tool parsers. On [4× RTX PRO 6000](../speed.md#gpu-pro-6000-4), `UD-IQ1_S` reaches `71.5 tok/s` at `c=1` and `725.3 tok/s` at `c=64`.

# December 14, 2026

- **Serving plans (`--plan`), activation quantization (`--act`), unified `--consensus`, and native Windows support.**
  Added `--plan exact|balanced|fast|max-speed`, `--act auto|i8|fp8|none`, quantized MTP draft weights, automatic free-VRAM KV sizing (up to `+32%` prefill and `+55%` batched MTP decode on RTX PRO 6000), unified zero-execution `--consensus` for coding and long HTML artifacts, and experimental native Windows x86-64 support (`install.ps1`). [Benchmarks](../speed.md#gpu-pro-6000-1-qwen4-actquant) · [Consensus](../consensus.md) · [Windows guide](windows.md)

# December 9, 2026

- **Nanbeige4.3-3B looped transformer (`nanbeige`), custom Blackwell BF16 GEMV/QKV/SwiGLU kernels, and `--tensor-parallel-size`.**
  Added end-to-end serving for [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`NanbeigeConfig`, `NanbeigeForCausalLM`, `nanbeige_metadata.py`, `nanbeige_registration.py`, `weights_adapter/nanbeige.py`) across BF16, stock GGML, and ITQ/`itqvocab` kaiPTQ GGUF checkpoints: 22 physical decoder layers executed over 2 sequential loops (44 logical layers with distinct per-loop paged KV caches), `LLAMA_ROPE_TYPE_NORM` (`rope_is_neox_style=False`) matching `llama.cpp` without load-time Q/K unpermutation, `262,144` max context, default `qwen3` reasoning and `qwen3_xml` tool-call parsers, and `preserve_thinking` multi-turn support.
- **Custom Blackwell (`sm_120`) BF16 decode kernels (`nanbeige_bf16_cuda.cu`).**
  Added split-K4 BF16 GEMV, fused `bf16_qkv_split`, and fused `bf16_gate_up_silu_split` CUDA kernels for `M <= 8` decode (inspecting `yaqa_parts`, `gguf_compact`, `qweight`, and `weight`), plus unconcatenated QKV and `gate_up` compact matmul paths for higher batch sizes and prefill. On 1× RTX 5090 (exact BF16 KV, `kaillm serve` HTTP vs. `llama-server` build `279ba5e`), `Nanbeige4.3-3B-BF16.gguf` reaches **111.5 tok/s** B=1 (**1.08×** vs. `llama-server` `103.4`, and faster than raw `llama-bench` `109.9`), **744.3** B=8 (**1.30×**), **2,796.5** B=32 (**2.25×**), **5,077.3** B=64 (**3.57×**), and **10,911 tok/s** PP2048 (**1.15×** vs. `llama-bench` `9,497`); `Nanbeige4.3-3B-Q4_K_M.gguf` reaches **236.3 tok/s** B=1 (**1.24×** vs. `llama-server` `190.5`), **1,123.8** B=8 (**1.17×**), **3,958.2** B=32 (**2.48×**), and **5,848.0** B=64 (**3.51×**). See [speed.md](../speed.md#nanbeige43-3b).
- **Multi-GPU `--tensor-parallel-size` and per-GPU automatic KV-cache sizing.**
  Added `--tensor-parallel-size` forwarding in `kaillm/cli.py` and `serve.py`, fixed `_auto_kv_cache_bytes` to compute per-GPU KV memory cleanly across TP ranks, routed non-YAQA unquantized / `TP>1` stock GGML projections past single-GPU packed-YAQA guards in `quantization/config.py`, and wired `all_gather` support in `NanbeigeForCausalLM.compute_logits`. On 2× RTX 5090 (`TP=2`), BF16 serves full `262,144`-token context with `280,016`–`285,968` exact BF16 KV tokens.
- **Verified parity & CPU tests.**
  201/201 tensors match HF BF16 bitwise (`last_pos_kl = 2e-8` vs. pure-PyTorch HF BF16); 30/30 CPU unit tests (`tests/test_nanbeige_cpu.py` + CLI/launcher/checkout/native asset suites) pass cleanly.

# December 6, 2026

- **Experimental single-pass consensus decoding (`--consensus`).** Added opt-in single-pass batched multi-stream parallel decoding (`--consensus [N]`, default `N=5`) that runs `N` diverse `T=1.0`-centered streams in parallel on one GPU with shared prompt prefill and selects one winning response via DeepConf/CISC confidence-weighted voting (structured/MC answers) or AST-guarded code-normalized MBR (code/open-ended outputs), with early quorum stopping, a straggler deadline, and catastrophic-only live loop protection. This feature is **experimental** and has **not been tested with an external standardized eval/agent harness**. On custom in-repo slices (`T=1.0, top_p=1.0`, exact BF16 KV + exact `--dspark K=5`), `--consensus` lifts combined coding pass@1 across 6.5 GB `dondon Q2_K_XXS` (`K=5`) and 5.0 GB `chimachima Q1_0_XS` (`K=7`) from `62.8%` to `66.4%` (`150/226`, `22W/14L`), cuts 32k truncations by 38% (`45 → 28`), and hits `100%` (`56/56`) on Easy LiveCodeBench, while staying within sampling noise on GPQA Diamond `N=75` (`86.7%` vs `85.3%` on `dondon`; `85.3%` vs `89.3%` on `Q1_0_XS`, `100%` clean stops) at `~1.6–3.1×` wall-clock latency. See [consensus.md](../consensus.md) for architecture details, flags, caveats, and full tables vs 20 GB unquantized BF16.

# December 3, 2026

Cross-architecture Inkling 2 Mini optimization release spanning Blackwell (`sm_120` RTX 5090, `sm_121` DGX Spark GB10) and Ampere (`sm_86` RTX 3090 24 GB, RTX 3080 10 GB, and RTX 3050 6 GB), strictly preserving an exact BF16 KV cache across every GPU, track, and `--trust-me-bro` level.

![Inkling 2 Mini RTX 3090 exact throughput](images/rtx3090-exact-throughput.png)

- **RTX 3090 (`sm_86`, 24 GB) 3-track optimization & native Ampere INT8 Tensor Core (`W8A8`) GGUF MoE prefill.** Added 82-SM attention split schedules, hybrid `_C_gguf.ggml_moe_a8_vec` (`dp4a`) + `iq_cuda` decode routing, concurrent ITQ+NVFP4 side-stream (`sm >= 80`), 24 GB shared prefill workspaces (`ec=64/128` ITQ, `ec=32/64` GGUF), Triton BF16 Tensor-Core DSpark verify attention (`1.7–5.2×` in CUDA graphs), and native Ampere `sm_86` INT8 Tensor Core (`W8A8`) GGUF MoE prefill (`*_decode_i8_chunk` + `_grouped_moe_i8_kernel` across all 22 formats, `1.95–2.60×` speedup vs FP16, `cos=0.99988–0.99997`) under `--trust-me-bro`. Exact decoding on RTX 3090 improves `+52%–54%` at B1 and `+59%–62%` prefill on `Chimachima Q2_K_XXS` (`3,714` pf, `110.1/111.4` B1, `416.8` B16, `99.4` over 64k) and `UD-Q4_K_M` (`2,729` pf, `97.4` B1, `201.5` B8), and `+45%` B1 / `+24%` prefill on `Dondon Q2_K_XXS` (`126.5` B1, `361.8` B16), all within `< 0.1%` 16k exact PPL (`+0.090%/-0.058%`, `-0.052%/+0.056%`, `-0.004%/-0.050%`). Under `--trust-me-bro 3`, `Dondon Q2_K_XXS` reaches **5,746 tok/s** prefill and **156.1 / 364.5 / 650.4 tok/s** (B1 / B4 / B24), `Chimachima Q2_K_XXS` hits **726.6 tok/s** B24, `UD-Q4_K_M` jumps **2.71×** prefill (`4,659 tok/s`), and `--dspark` reaches **201.1 / 352.9 tok/s** lossless coding (`Q2_K_XS` B1g / B4g), **416.0 tok/s** L3 `K=6` B4 coding, and **192.9 tok/s** over 65,536 coding tokens.
- **Inkling serving UX: automatic long-context KV sizing, default chat parsers, and prefix caching / KV offload.** `kaillm/cli.py` now inspects the GGUF header and automatically scales default `--kv-cache-memory-bytes` when `--max-model-len > 8192` is requested without an explicit KV size (keeping 2/4 GiB defaults unchanged at `<= 8192`, booting `Q3_K_M --max-model-len 131072` out-of-the-box at `6.88 GiB` / `1.44×` concurrency on RTX 3090, and failing fast with an actionable message if VRAM is insufficient). `serve.py` defaults `--reasoning-parser inkling` and `--enable-auto-tool-choice --tool-call-parser inkling` for Inkling's standard chat template (respecting all overrides and `--reasoning-parser none`), exposes `--enable-prefix-caching` (`5.5–7.3×` 8k multi-turn and `25–27×` 16k shared-prefix TTFT speedup, plus verified `--kv-offloading-size 8` compatibility when `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is unset), and fixes `inkling/decode_fused.py` (`can_fuse_conv_verify`) to use `md.slots()[:n]` so `--dspark` works with aligned prefix caching.

- **Triton Tensor-Core Split-K paged draft attention & 4-bit Markov head (`--dspark`).** Replaced boolean-masked draft SDPA with `_flash_draft_local_tc` (`dspark_attention.py`, zero KV copy), cutting 3-layer draft attention by **19.4×** at batch 1 (`450.5 → 23.3 us`) and **9.8×** at batch 4 (`492.7 → 50.4 us`) on RTX 5090 (**9.6× / 5.8×** on DGX Spark), paired with fused `markov_gru_step_256` and `KAILLM_DSPARK_MARKOV_BITS=4`. On RTX 5090, lossless `--dspark --spec-tokens 5` rises to **363.0 / 438.4 tok/s** (sampled / greedy coding B1, `Chimachima Q2_K_XS`, `+10.1%` sampled, `+17.5%` at 57k) and **283.2 / 348.7 tok/s** (`+21.2%` sampled) on `UD-Q4_K_M`.
- **Inlined ITQ `(4,4)` decode & concurrent hybrid ITQ+NVFP4 side-stream.** Moved `case 4:` (55–72% of `gate_up` experts in `Chimachima Q2_K_XXS`) out of `__noinline__` rare dispatch, added race-free `itq_moe_gemv_all_fast` with concurrent NVFP4 side-stream overlap (`KAILLM_ITQ_HYBRID_STREAM=1` default on Blackwell, `0` on Ampere), and locked `BM8_MIN_R=1024` across all 21 GGUF quant types. On RTX 5090 exact mode, `Chimachima Q2_K_XXS` rises to **193.9 / 196.2 tok/s** B1 (`+12.0% / +12.6%`), **846.6 / 873.8 tok/s** B16, **1,047.8 / 1,079.6 tok/s** B32, and **166.1 / 167.5 tok/s** at 57k context (Prose / Coding).
- **DGX Spark (`sm_121` GB10) L2-aware tuning & batch-64 exact serving.** Enabled `sm_121` in `blackwell.py`, eliminated 48-SM attention wave quantization (`B>=32` `S=4`, `B=1` global `S=16`), tuned L2-resident FP16 GGUF expert chunking (`e_chunk=2` for 2304×2304 fits 24 MiB L2, `+19–25%`), full INT8 ITQ decode, and Zipfian per-type `GROUPED_MIN_R`. Exact prefill jumps **3.15×** on `Chimachima Q2_K_XXS` (`729 → 2,296 tok/s`), **10.8×** on `Dondon Q2_K_XXS` (`166.6 → 1,795 tok/s`, decode **3.22×** `18.1 → 58.2 tok/s`), and **2.86×** on `UD-Q4_K_M` (`612 → 1,751 tok/s`). All seven Inkling checkpoints—including 22 GB `UD-Q8_K_XL`—serve 64 concurrent 8k requests (`238.8–380.9 tok/s` burst) on exact BF16 KV with zero OOMs.
- **Ampere `sm_86` exact-only optimizations (RTX 3080 10 GB).** Enabled `sm_86` in `blackwell.py` with 68-SM warm attention split schedules, 85 MiB shared prefill workspace chunking (`ec=16/32` ITQ, `ec=8/16` GGUF), exact `bf16` ITQ prefill default, per-type Ampere `GROUPED_MIN_R`, and `params.clear()` + host embedding VRAM recovery (`+577–653 MiB`). Exact decoding on RTX 3080 jumps **2.00×** prefill / **+52%** B1 decode on `Chimachima Q2_K_XXS` (`859 → 1,715` pf, `65.8 → 100.3` B1, plus newly unlocked B4 `210.9/215.0` and 57k `82.7/83.8`), **+31%** B1 / **+25%** 57k on `Dondon Q2_K_XXS`, and unlocks 100%-GPU `Chimachima Q2_K_XS` (`1,999` pf / `105.3` B1), `Dondon Q2_K_XS`, 8.6 GB `UD-Q2_K_XL`, and lossless `--dspark K=5` (`156.1` sampled / `209.0` greedy coding B1, `3.12×` vs stock T1).
- **Exact CPU-RAM expert offloading & host embeddings (`inkling/expert_offload.py`, `inkling_offload_cuda.cu`).** On low-VRAM GPUs where stock `main` boots 0 of 5 models (all OOM on a 6 GB RTX 3050), two-phase post-Humming live VRAM measurement, Looped-First partial-layer placement (pinning Inkling's 3×-visited looped core `L6..17` first), untied pinned-host zero-copy `embed_tokens`, a persistent AVX2+FMA+F16C CUDA-Graph HostNode engine supporting all 21 GGML formats + hybrid ITQ/NVFP4 with 30 ms adaptive spin-then-sleep (eliminating CPU C6/P-state wakeup stalls), and fused double-buffered async PCIe DMA prefill (99.8% of PCIe x4 wire speed) unlock all six Inkling checkpoints with exact BF16 KV cache: `Chimachima Q2_K_XXS` reaches **408–464 tok/s** prefill, **17.6 / 19.6 tok/s** 8k B1 (Prose / Coding), **15.1 / 16.1 tok/s** zero-queuing B4, and **8.2 / 9.3 tok/s** at 57k BF16 context; 16 GB `UD-Q4_K_M` runs exact on 6.1 GB VRAM at **198 tok/s** prefill and **7.75 tok/s** B1 (**8.1×** faster than zero-copy PCIe). Unified-memory systems (GB10) read `/proc/meminfo` `MemAvailable` and skip automatic offloading.
- **3-level `--trust-me-bro 1|2|3` with hard 5-gram anti-looping lossy speculation.** Extended `--trust-me-bro` to levels `1` (balanced, exact spec verify default), `2` (Quest112, pass-aware MoE top-k `5/6`, W4A8 `lm_head`, calibrated lossy spec), and `3` (Quest64, MoE top-k `4/5`, W4A8 drafter, wild lossy spec `K=6`). Added a `LOSSY_MODE`-only 128-token rolling history ring buffer in `rejection_sampler_utils.py` with exact first step, bigram/trigram exact fallback, and hard 5-gram loop-breaking (`0/8` loops, `4/4` valid Python AST, `3/3` 57k code needle on RTX 5090 L3 `K=6`; `rep8_late=0.0` across full 65,536-token prose runs at `230.2 tok/s` on 5090 and `61.4 tok/s` on Spark; `378.2 tok/s` over 65,536 coding tokens on 5090).
- **Verified exactness (`< 0.1%` 16k PPL across all 4 GPUs).** Multi-prompt 16,376-token exact PPL proofs pass `< 0.1%` on both Prose and Coding across ITQ and GGUF MoE backends on RTX 5090 (`+0.015% / +0.051%` `Chimachima Q2_K_XXS`, `+0.056% / -0.078%` `UD-Q4_K_M`), DGX Spark (`+0.094% / -0.005%`, `-0.062% / +0.005%`), RTX 3080 (`+0.030% / +0.094%`, `-0.020% / -0.030%`), and RTX 3050 with CPU-RAM offload (`+0.065% / +0.088%` `Chimachima Q2_K_XXS`, `-0.035% / -0.057%` `Dondon Q2_K_XXS`, `+0.025% / +0.073%` 16 GB `UD-Q4_K_M`).

# December 2, 2026

Broad Inkling 2 Mini kernel, memory, and batching optimizations for Blackwell GPUs (RTX 5090 and RTX 5080), keeping an exact BF16 KV cache across all modes.

- **Universal 21-format CUDA MoE kernels.** Native decode GEMV, expert-grouped `BM=4` GEMV, and L2-chunked FP16 prefill kernels for all Inkling GGUF quantizations: `NVFP4`, `MXFP4`, `Q1_0`, `Q2_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q4_0`, `Q5_0`, `Q8_0`, and `Q2_K`–`Q6_K`. On RTX 5090 (8,192-token prose prompts, exact mode), `Dondon Q2_K_XS` rises from 1,094 to 9,945 prefill tok/s and 57.0 to 203.6 batch-1 decode tok/s; `UD-Q2_K_XL` rises from 1,583 to 9,911 prefill tok/s and 72.3 to 206.2 decode tok/s.
- **Super-fused hybrid ITQ + NVFP4 MoE pipeline.** Fused post-routing and combine CUDA kernels with in-place NVFP4 combine remove the second FP32 intermediate buffer for hybrid checkpoints such as `Chimachima Q2_K_XXS`. On RTX 5080 16 GB, exact-mode prefill improves +50% (3,831 to 5,756 tok/s), batch-1 decode +17% (119.6 to 139.6 tok/s), and peak VRAM drops by 680 MiB.
- **Fused same-input dense projections.** Concatenates compatible attention projections sharing the same normalized input at load time for both quantized Humming weights and unquantized BF16 layers (`FusedBF16Linear`, used on `UD-Q8_K_XL`).
- **High-batch and speculative-verification kernels.** Extended fused Inkling controller kernels to `T <= 32` (warp-parallel blend, bank-conflict-free shared memory), exact fused routing to `T <= 24`, high-batch attention KV splits for `B > 16`, and quant-width-aware `BM=4` MoE dispatch. On RTX 5090, `Chimachima Q2_K_XXS` reaches 791.7 tok/s at batch 16 (+20%) and 917.1 tok/s at batch 32 in exact mode; lossless `--dspark --spec-tokens 3` on `Chimachima Q2_K_XS` reaches 341.5 tok/s at batch 4 (+19.5%). On RTX 5080 16 GB, `Chimachima Q2_K_XXS` reaches 455.2 tok/s at batch 12 (+6.7%).
- **Opt-in `--trust-me-bro` mode.** Strict no-op when omitted and always keeps an exact BF16 KV cache. Enables Quest sparse global attention on exact BF16 KV (up to +43% at 57,344-token context), auto-scaled FP8 prefill MoE, W4A8/W5A8 INT8 quantization for dense projections and untied `lm_head`, and Quest-in-Verify with exact speculative verification under `--dspark`. On RTX 5090, `Chimachima Q2_K_XXS` reaches 992.7 tok/s at batch 32, `UD-Q8_K_XL` improves +45% prefill / +43% 57k decode with lower peak VRAM, and `Chimachima Q2_K_XS` full 65,536-token outputs reach 202.9 / 473.3 tok/s (plain, batch 1 / 4) and 214.3 / 410.8 tok/s (`--dspark --spec-tokens 3`, batch 1 / 4).
- **Opt-in lossy speculative decoding (`KAILLM_T2_LOSSY_SPEC=1`).** Off by default under `--trust-me-bro --dspark`; when enabled, relaxes speculative rejection sampling via ratio boost (`KAILLM_T2_SPEC_BETA`), target probability floor (`KAILLM_T2_SPEC_MIN_P`), log-prob gap (`KAILLM_T2_SPEC_MAX_GAP`), and greedy tolerance (`KAILLM_T2_SPEC_GREEDY_GAP`). Reaches up to 232.1 / 596.2 tok/s (`Chimachima Q2_K_XS`, `K=4`, `beta=5.0`) and 252.5 / 533.8 tok/s (`Dondon Q2_K_XS`, `K=3`, `beta=5.0`) at batch 1 / 4 on RTX 5090, and 200.9–208.3 tok/s at batch 1 on RTX 5080, at the trade-off of shifting outputs toward the drafter and increasing late-stage repetition risk over 64k unconditional prose runs at high `beta`.
- **Non-Blackwell fallback fix.** Fixed missing fallback imports and output dtype propagation in `InklingExperts.forward` when `KAILLM_INKLING_BLACKWELL_FAST=0`.

# November 27, 2026

- Linux x86-64 installs from a source checkout use its serving code with a
  checksum-verified binary and dependency base.
- The default LFM3 chat configuration supports OpenAI-compatible function
  calling. Streamed and complete responses expose thinking separately from
  the final answer.
- With the bundled CUDA 13.0 and a GCC 16 or newer default, the launcher can
  select an installed compatible compiler pair. The installer and
  `kaillm doctor` report the configuration.
- Local GGUFs with unsupported architecture or Inkling layout fail during
  header inspection, before the engine starts.
- Added an [Inkling source installer for DGX Spark](install.md#dgx-spark), an
  optional DSpark-5 draft cache window, and opt-in parallel projections
  for single-request Dondon XS plain decoding.
- Added opt-in Inkling Chimachima XS verification on RTX 5090
  (`KAILLM_INKLING_CHIMA_XS_ROW_STABLE_DS5=1`) and Dondon M prefill and
  verification kernels on RTX PRO 6000
  (`KAILLM_INKLING_DONDON_IQ_PREFILL=1` and `KAILLM_INKLING_DONDON_IQ_VERIFY=1`).
  These options target a single request with BF16 KV, DSpark-5, a 73,728-token
  context, and 512-token prefill chunks.

# kaiLLM 0.1.0rc6

ITQ tensors at 3.5 and 4 bits per weight, for the v2.0 LFM3 chimachima checkpoints.

- kaiPTQ checkpoints can now contain ITQ tensors at 3.5 and 4 bits per weight:
  2 weights per step, at 7 or 8 bits per step. The v2.0 750 MB and 1000 MB
  checkpoints in
  [kaitchup/LFM3-1.7B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/LFM3-1.7B-chimachima-kaiPTQ)
  use them and need this release. The kernels are prebuilt for compute
  capability 8.6 and 12.0.
- Everything else is unchanged from 0.1.0rc5.

# kaiLLM 0.1.0rc5

Qwen3.8 27B kaiPTQ checkpoints, which also run on the RTX 3060, and DSpine speculative decoding.

- kaiPTQ checkpoints can now contain ITQ tensors: trellis codes, as in QTIP,
  decoded with an integer table, from 1.25 to 3 bits per weight. Each step
  decodes 4 weights from a 12-bit table, or 2 weights from a 10-bit table of
  int8 pairs. The decode, GEMV and prefill kernels are prebuilt for compute
  capability 8.6 and 12.0, so the first server start doesn't compile them.
- Qwen3.8 kaiPTQ checkpoints run on the RTX 3060 (compute capability 8.6).
  Plain Qwen3.5 and Qwen3.8 GGUFs are still qualified on Blackwell only.
- The first one, Q2_K_XXS in
  [kaitchup/Qwen3.8-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen3.8-27B-chimachima-kaiPTQ),
  is 6.73 GB, the same file size as unsloth's UD-IQ1_M. Its KL divergence to
  the BF16 model on held-out reasoning traces and code is 57% lower. On the
  RTX 3060, kaiLLM runs it 14% faster at batch 1 and 34% faster at batch 8
  than llama.cpp runs UD-IQ1_M, and prefills 83% faster. On the RTX Pro 6000,
  it is 3% slower at batch 1, but 84% faster at batch 8, 132% faster at
  batch 16, and it prefills 54% faster.
- DSpine speculative decoding with `--dspine`, one sequence at a time:
  kaiLLM serves a DSpine drafter next to a Qwen3.8 27B GGUF. The chimachima
  repository has a 4-bit copy of Tencent's drafter, and a drafter in Tencent's
  own format is converted once to the same 4-bit weights. In a chat with
  thinking, it makes the Q2_K_XXS checkpoint 1.85× faster on the RTX Pro 6000
  and 1.92× faster on the RTX 3060. On GPUs with 16 GB or less, `--dspine`
  defaults to a 1 GiB KV cache and 512-token prefill chunks: with the larger
  defaults, the server went past 12 GB and decoding got about 4x slower.
- The installer now works from a clone of the repository: it imported the
  clone's kaillm folder instead of the installed package and failed at its
  last step.
- MTP speculative decoding now uses the same verification paths as DSpine:
  split-KV attention sized for each verification length, and vLLM's fused GDN
  path up to 16 tokens. I didn't measure the 0.1.0rc4 MTP figures again with
  this release.
- unsloth's UD-IQ1_M runs, but kaiLLM's kernels for the IQ1_M and IQ2 formats
  aren't optimized yet: llama.cpp is much faster with it.

# kaiLLM 0.1.0rc4

The weights now stay quantized in VRAM, as with llama.cpp.

- The serving defaults no longer keep any persistent dequantized or repacked
  copy of the weights: no BF16 prefill cache, no Marlin repack, no F16 copy of
  Q6_K weights and no CPU RAM cache. Weights are dequantized on the fly, inside
  the kernels or one matrix at a time for prefill. The weights loaded in VRAM
  are within 1% of the GGUF file size on the A40 and RTX 5090. With 0.1.0rc3,
  the 500 MB chimachima checkpoint took 4.88 GiB of VRAM.
- YAQA prefill without the BF16 cache: kaiLLM decodes the YAQA weights of one
  matrix at a time, then multiplies them with cuBLAS (FP16 inputs, FP32
  output). The kaiPTQ checkpoints themselves are unchanged, but their prefill is
  slower than with 0.1.0rc3.
- RTX 3060 and A40 (compute capability 8.6): the resident small-batch decode
  path for YAQA is off, since it needed the full dequantized weight cache.
- The short-context speed figures were measured again with this release, against llama.cpp 93cf736, on the RTX 3060,
  A40, RTX 5090 and RTX Pro 6000. On the RTX 3060, this llama.cpp is much
  faster at batch 8 and 16 than the build I used for the earlier figures, so
  the gains listed below for 0.1.0rc3 are smaller against it.

# kaiLLM 0.1.0rc3

Highly experimental GGUF and mixed YAQA/GGUF serving built on vLLM, using parts
of llama.cpp/ggml. Optimized for LFM3 on RTX 3060, A40 and RTX 5090, and for
Qwen3.8 27B on RTX Pro 6000.

- Qwen3.5/Qwen3.8 GGUF support (Gated DeltaNet + attention), qualified on
  Blackwell (compute capability 12.0). The tokenizer, config and chat template
  come from the GGUF itself. GGUFs with MTP layers use MTP speculative decoding
  by default, with 4 draft tokens up to 8 concurrent sequences; `--spec-tokens`
  turns speculation on or off at any capacity.
- Qwen3.8 27B (unsloth UD-Q4_K_XL and UD-Q2_K_XL) on an RTX Pro 6000: faster
  than llama.cpp at batches 1, 2, 8 and 16, with and without speculative
  decoding.
- suisui on the RTX 3060: +9.6% to +15.4% at batch 1 and +116% to +125% at batch 16
  compared with llama.cpp.
- Shared GGUF paths: every GGML format with a Q8_1 dot product, including the
  legacy Q4_0/Q4_1/Q5_0/Q5_1 formats, runs through fused native decode kernels
  (one activation preparation per projection group) and fused MMQ for larger
  batches and prefill. Activation block sums now use the quantized values, as
  in current llama.cpp, which lowers the quantization error of Q4_0, Q4_1, Q5_x,
  Q4_K and Q5_K matrices.
- Lower CPU overhead when pinned host memory is unavailable.

The llama.cpp benchmark baseline was not optimized. See the README for
the measured gains and slowdowns.

Qwen3.5/Qwen3.8 on Ampere GPUs, and RTX 5080 and RTX 3090 qualification are planned.
