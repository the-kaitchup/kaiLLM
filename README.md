![kaiLLM banner](docs/images/kaillm-banner.png)

*Engine by [vLLM](https://github.com/vllm-project/vllm) · GGUF fuel by [llama.cpp](https://github.com/ggml-org/llama.cpp) · Duct tape & CUDA kernels by kaiLLM.*

# kaiLLM

kaiLLM is an experimental inference engine for GGUF and kaiPTQ models on
NVIDIA GPUs. It uses vLLM for batching, parts of llama.cpp and ggml for GGUF
inference, and exposes an OpenAI-compatible API.

[Support GPU testing](https://buymeacoffee.com/kaitchup) ·
[The Kaitchup newsletter](https://kaitchup.substack.com/subscribe)

## Updates

- **December 23, 2026 · Pass 3: EXL3 v4.1b Tensor-Core MMA, native EXL3-KFC (`spiritbuun`) + `ng8` PLE + built-in `c93e56` MTP (`322.1 tok/s` B=1), generic frictionless CPU+VRAM offloading, multi-GPU EXL3/Mistral 5 (`TP=2`), and unified Quality-vs-Speed Pareto sweep.**
  - **Native EXL3-KFC (`spiritbuun`) support (`Qwen4-35B-A3B` & `Muse-Glimmer-1.5-30B`):** Added zero-VRAM host-mmap `exl3_ngram_trellis` (`ng2`–`ng8`) PLE / Engram decoding (`exl3/ngram_trellis.py`, bit-exact vs `buun-llama-cpp` with per-head `head_bias` folding), per-expert mixed fractional `K ∈ {2.0..5.0}` MoE dispatch, 4-part QSA `qkv_proj` + 2-spec→4-partition GDN `in_proj_qkvz`, mixed EXL3+BF16 fused projections, non-mutating `qwen4_moe`/`muse_glimmer_text` config bridges, and **automatic built-in `c93e56` EXL3 MTP speculative decoding**. Live verified on RTX 5090 (32 GB): `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw` loads in `13.5s` (`16.5 GiB` VRAM, `20.8 GB` `ng8` PLE at `0 MiB` VRAM), reaching **`322.1 tok/s` B=1** (`200.2 tok/s` code, `+2.02×` over `159.6 tok/s` base) & **`336.9 agg tok/s` B=4**; `spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw` (30B dense) loads in `2.49s` (`16.7 GiB` VRAM), `41.5` B=1 / `154.9` B=4. [EXL3 & EXL3-KFC serving + credits](#native-exl3-exllamav3--qtip--exl3-kfc-safetensors)
  - **EXL3 v4.1b in-register Tensor-Core MMA (`exl3_cuda.cu` v4.1b, `sm_80+`, Linux & Windows):** Replaced dequant-to-HBM GEMM with zero-`W_hat` in-register `mma.sync.m16n8k16` kernels (`exl3_mma_kw8`, `exl3_mma_multi`, `exl3_moe_mma_grouped`, CUDA-graph-safe `exl3_moe_mma_decode_grouped`), verified live on Ampere (`RTX 3090`, `sm_86`) and Blackwell (`RTX 5090`, `sm_120`), including `EXL3 TP=2` and `Mistral 5 Nano TP=2` on `2× RTX 5090`.
  - **Generic frictionless CPU+VRAM offloading (`cpu_offload.py`):** kaiLLM now treats total memory as **`GPU VRAM + usable host RAM`** across standard GGUF MoEs, EXL3 MoEs, EXL3 Dense models, and generic HF/safetensors checkpoints (`--cpu-offload-gb`), automatically spilling excess layers to CPU RAM with a light `"slower than full-VRAM"` warning and preferring full-VRAM models in `kaillm deploy`. Live verified on RTX 5090 (`Qwen3-30B-A3B-exl3` auto-offloaded 27/48 MoE layers → `5.62 GiB` VRAM; `Qwen3-8B-exl3` auto-offloaded 25/36 dense layers → `2.60 GiB` VRAM).
  - **Unified 6-Config Quality-vs-Speed Pareto Sweep (`Qwen3-8B` on RTX 5090, `GPQA-50` + `LCB-48` + `B=1/B=4/B=8` + `4k` prefill):** `GGUF Q4_K_M` (`233.3` B=1, `1,287.5` B=8, `50.0%` GPQA-50, `20.83%` LCB-48) strictly dominates `HF FP8` (`151.5` B=1, `1,172.2` B=8, `48.0%` GPQA-50, `14.58%` LCB-48) on every axis; `EXL3 4.0bpw` hits `56.0%` GPQA-50 / `20.83%` LCB-48 in a `26s` cold boot; and `EXL3 4.0bpw + --consensus 4` (vote-free, verifier-free `critique`) peaks at **`56.0%` GPQA-50** and **`25.00%` LCB-48** (`+10.42 pts` over HF FP8).
  - **Broadened `FastGGUFReader` & Issue #10 Muse Glimmer 16 GB fixes:** Rolled `FastGGUFReader` out across all ~25 bespoke adapters/metadata paths and merged Issue #10 (`-2.5 GiB` `token_embd` spike fix, deferred DFlash-2 `embed_tokens`/`lm_head`, ModelOpt `exclude_modules` bridge, and GeForce Blackwell INT8 ITQ prefill).

- **December 23, 2026 · Pass 2: vLLM-native HF safetensors pass-through, 3× faster generic GGUF cold boot, EXL3 v3 MoE (`+81%` B=1 / `+42%` B=8), adaptive `MMQ_X` on RTX 40xx (`643 tok/s` B=8), `hf_xet` deploy + auto prefix caching, and one-click Mistral 5 Nano.**
  - **vLLM-native HF safetensors pass-through (`FP8`, `AWQ`, `GPTQ`/Marlin, `compressed-tensors`, `modelopt` NVFP4, `BF16`):** `kaillm serve` and `kaillm deploy` now auto-detect standard Hugging Face safetensors repos and delegate directly to vLLM's native loaders/kernels (`--load-format auto`, no forced `--quantization gguf` or `TRITON_ATTN`) with automatic prefix caching. Live verified on RTX PRO 6000 (`Qwen/Qwen3-8B-FP8`: **7/7**, `128.8` B=1, `926.2` B=8, `15,743` cold / `21,290` cached 4k prefill) and RTX 4090 (`Qwen/Qwen3-8B-AWQ`: `141.9` B=1, `1,047.4` B=8, `8,055` cold / `34,005` cached 4k prefill, `4.22×` TTFT speedup).
  - **~3× faster generic HF GGUF cold startup (`167s → 57s` on RTX 4090 `Llama-3.1-8B-Instruct Q4_K_M`):** Added `read_gguf_header_fast(..., include_tokenizer_arrays=False)` + `FastGGUFReader` (eliminating redundant `gguf.GGUFReader` full-vocab parses across metadata/YAQA/adapter/weight paths) and direct native BPE/config synthesis (`llama`/`llama3`, `qwen2`, `qwen2moe`, `qwen3`, `qwen3moe`, `granite`, `cohere2`, `deepseek2`). Cold config+tokenizer resolution dropped `16s → 2s`, model loading dropped `28.3s → 10.4s`, passing **7/7** live.
  - **EXL3 v3 kernels (`exl3_cuda.cu` v3) — `+81%` MoE B=1 & `+42%` MoE B=8:** Added vectorized 4-warp `uint4` tile reconstruction, batched multi-expert `exl3_reconstruct_batch_c`, single-kernel fused mid-stage `exl3_moe_mid_act_had_c` (eliminating 3 VRAM round-trips), batched Tensor-Core MoE prefill, and zero-cat strided dense QKV/gate_up (`exl3_linear_multi`). On RTX PRO 6000 (`Qwen3-30B-A3B-exl3 @ 3.0bpw`, **7/7**): B=1 jumped `73.1 → 132.2 tok/s` (`+80.8%`), B=8 jumped `331.3 → 470.7 agg tok/s` (`+42.1%`), 4k prefill jumped `2,194 → 3,697 tok/s`, and 18k needle prefill dropped to `6.09s`. On RTX 4090 (`Qwen3-8B-exl3 @ 4.0bpw`): B=1 lifted `114.2 → 121.5 tok/s`, B=8 `469.2 → 483.2 agg tok/s`, cached 4k prefill `29,781 tok/s` (`4.86×`). [EXL3 serving & credits](#native-exl3-exllamav3--qtip-trellis-safetensors)
  - **RTX 40xx (`sm_89`) adaptive `MMQ_X = 4/8/16/32` (`+16%` B=8, within `1.6%` of `llama-server`):** Replaced hardcoded `MMQ_X = 4` across all 10 CUDA MMQ types in `mmq.cuh` with adaptive `MMQ_X = 4/8/16/32` specialization (reading weights once from HBM across B=8 instead of 2×) + `new_empty` output allocations and `_cuda_gemm_kernel_available` dispatch in `compact.py`. Lifted RTX 4090 `Llama-3.1-8B-Instruct Q4_K_M` (**7/7**) to `152.4 tok/s` B=1 (ahead of `llama-server` `147.8`) and `643.0 agg tok/s` B=8 (`+16.0%` over Pass 1 `554.1`, `+27.1%` over prior `506.0`, `98.3%` of `llama-server` `653.9`).
  - **Fast `hf_xet` downloads in `kaillm deploy` & auto prefix caching:** `deploy.py` now prefers `huggingface_hub.hf_hub_download` (`hf_xet` multi-stream + zero-copy hardlink; measured `4.92 GB` in `17.0s` = `290 MB/s` on RTX 4090), and `--enable-prefix-caching` is enabled by default for pure-attention GGUF, EXL3, and native HF models (`4.2–7.8×` cached 4k prefill TTFT speedup; recurrent/GDN/Mamba hybrids stay off by default).
  - **One-click Mistral 5 Nano Preview (`kaillm serve` / `kaillm deploy`):** Added `kaillm/mistral5_launcher.py` + `mistral5-nano-chimachima` (`29.5 GB`) catalog entry. `kaillm serve` auto-detects `nemochonk`/`mistral5` GGUFs, lazily bootstraps the isolated Mistral 5 vLLM fork venv, wires `vllm_gguf_plugin`, fetches `params.json`/`tekken.json`, builds the serve directory, and launches end-to-end (**7/7 PASSED** live on RTX PRO 6000). [Mistral 5 one-click](#mistral-5-nano-preview-mistral-vllm-fork)
- **December 23, 2026 · Native EXL3 (`--quantization exl3`), long-tail zero-flag HF GGUFs (`Gemma 3`, `Granite`, `Cohere2`, `DeepSeek2`), and RTX 40xx (`sm_89`) decode tuning.**
  - **Native EXL3 serving & one-click deploy:** Added clean-room native support for [ExLlamaV3](https://github.com/turboderp/exllamav3) / [QTIP](https://github.com/Cornell-RelaxML/qtip) trellis safetensors checkpoints (`--quantization exl3 --load-format exl3`, zero `exllamav3` runtime dependency) with self-contained CUDA kernels (`exl3_cuda.cu` v2: `uint4` vectorized tile loads, compile-time templated `3inst`/`mcg`/`mul1` codebooks, integer `1–8` & half-integer `1.5–7.5` bpw, `suh`/`svh` + legacy packed `su`/`sv`, dense + MoE, TP slicing, and CUDA graphs). Live verified **7/7** on RTX PRO 6000 (`Qwen3-8B @ 4.0bpw`: `101.6` B=1, `445.3` B=8, `9,345` 4k prefill; `Qwen3-30B-A3B @ 3.0bpw` 128-expert MoE: `73.1` B=1, `331.3` B=8) and RTX 4090 (`Qwen3-8B @ 4.0bpw`: `114.2` B=1, `469.2` B=8, `5,907` 4k prefill, `49s` cold boot). [EXL3 serving & credits](#native-exl3-exllamav3--qtip-trellis-safetensors)
  - **RTX 40xx (`sm_89`) batched decode & startup:** Added data-driven hybrid `mmvq`/`mmq`/`dense_mma` dispatch on `sm < 10.0` and compact geometric decode-only graph capture sizes, lifting RTX 4090 `Llama-3.1-8B-Instruct Q4_K_M` to `151.8 tok/s` B=1 (ahead of `llama-server` `147.8`) and `554.1 agg tok/s` B=8 (`+9.5%` over prior kaiLLM `506.0`).
  - **Long-tail zero-flag HF GGUF & catalog hardening:** Added fallback GGUF config + BPE tokenizer synthesis, chunked dequant for unquantized embeddings/MLA `kv_b_proj`, MLA RoPE/attention guards, container-safe UVA fallback for Muse Glimmer CPU embeddings, and catalog entries for Muse Glimmer 1.5 30B (Chimachima `IQ2_M` + Dondon `Q3_K_S` with DFlash-2). Live verified zero-flag on `Gemma 3`, `Granite 3.2 8B` (`7/7`), `Cohere2 Command-R7B`, `DeepSeek-Coder-V2-Lite` MLA+MoE (`7/7`), `Muse Glimmer 1.5` (`7/7` plain + DFlash-2), and `Mistral 5 Nano Preview` (`7/7`).
- **December 23, 2026 · Muse Glimmer 1.5 30B (`muse-glimmer`) GGUF, `kaiPTQ` ITQ, and DFlash-2.**
  Added native serving for [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
  across [Dondon](https://huggingface.co/kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF) (`Q3_K_S`),
  [Chimachima](https://huggingface.co/kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ) (`IQ2_M` ITQ `V=2, t=10`),
  and public GGUFs (Unsloth, `ggml-org`, `bartowski`, `ISTA-DASLab` GSQ-RCO),
  with standalone GGUF metadata/tokenizer reconstruction, CPU-pinned BF16 `token_embd` (UVA, `0 B` VRAM),
  fused ITQ dense MLP decode, `3:1` SWA/full-attention KV estimation, and non-GGUF DFlash-2 speculative decoding
  (`meta-models/Muse-Glimmer-1.5-30B-assistant`, validated on RTX PRO 6000 at `262k` context).
  [Glimmer guide](docs/glimmer.md) · [Serving settings](#muse-glimmer-15-30b-gguf-kaiptq-itq-and-dflash-2)
- **December 22, 2026 · One-click deployment, native Gemma 4 & GLM-4 GGUF, multi-GPU Chimachima (`PP>1` + DFlash2), preinstalled FlashInfer JIT cache, and general GGUF decode kernels.**
  - **One-click deploy (`./setup.sh` / `START-HERE.bat` / `kaillm deploy`):** GPU-aware catalog (`Chimachima → Dondon → Public`) sized to maximize VRAM at `262k` context, custom `--repo owner/repo [--gguf Q4_K_M]` Hugging Face GGUF/Humming browsing, automatic multi-GPU parallelism (`--device 0,1`: `--pipeline-parallel-size N` for packed Chimachima kaiPTQ including DFlash2 aux-state PP relay, `--tensor-parallel-size N` for standard GGUFs), and `Auto-tune` + `--consensus auto` checked by default.
  - **Native Gemma 4 & standard HF GGUF (`gemma4`, `glm4`, `llama`, `phi3`, `mistral`):** Full support for Gemma 4 E2B/E4B/26B-A4B/31B (including Turing `sm_75`), native GLM-4 GGUF metadata, interleaved `LLAMA_ROPE_TYPE_NORM` + `rope_freqs.weight` / `partial_rotary_factor` / LongRoPE support, and exact BF16 KV defaults for public HF GGUFs.
  - **Multi-GPU `Qwen4-35B-A3B Chimachima kaiPTQ` (`PP=2` + `DFlash2`):** Live verified **7/7** on `2× RTX 5060 Ti 16 GB` (`Q3_K_S`, `262k` context, `712k` KV tokens, `140.5 tok/s` exact B=1, `194.2 tok/s` B=1 at `L1` `ΔKL=0.0087` and `393.3 tok/s` B=8 at `L2` `ΔKL=0.0083`, `0` preemptions).
  - **Zero-dependency arch-matched FlashInfer JIT cache & RTX 40xx/50xx kernels:** `install.sh` installs only `flashinfer-jit-cache` + matching arch provider wheel, auto-prunes stale checkout venvs, prebuilds relocation-safe GGUF MMA kernels, enables `_C_gguf` `dp4a` + dense CUDA fast paths on `sm_89`/`sm_80`, and adds `BM=16` dense MMA + fused Triton MoE epilogues.
- **December 21, 2026 · Mistral 5 Nano Preview (`mistral5` / `nemochonk`).**
  Added serving for `mistralai/NemoChonk-Nano-95B-A7B-Preview` on Mistral's vLLM fork across
  the official checkpoint, Chimachima/Dondon, and public GGUFs (validated on RTX PRO 6000 and
  GH200), plus experimental multi-GPU (`tp > 1`), Ampere, B200/B300, and DGX Spark support
  (CPU-tested only). [Mistral 5 guide](docs/mistral5.md) · [Serving settings](#mistral-5-nano-preview-mistral-vllm-fork)
- **December 18, 2026 · DeepSeek-V4.1-Flash-1214 (`deepseek41`).**
  Added TP4 serving for `DeepSeek-V4.1-Flash-1214` across Chimachima `ITQ-MoE`,
  Dondon GGUFs, and Unsloth `UD-IQ1_S`/`UD-IQ1_M` with rank-local expert
  sharding, zero-VRAM host Engram (`--ple`), CPU BF16 embeddings (UVA), numeric
  `reasoning_effort`, and `deepseek_v41` reasoning/tool parsers. On
  [4× RTX PRO 6000](speed.md#gpu-pro-6000-4), `UD-IQ1_S` reaches `71.5 tok/s`
  at `c=1`, `725.3 tok/s` at `c=64`, and `1.82×` higher aggregate
  generated-token throughput (`1.77×` wall-time speedup) than `llama-server` at
  `c=32`. [Serving settings](#deepseek-v41-flash-1214-tp4-and-external-engram)
- **December 14, 2026 · Serving plans (`--plan`), activation quantization (`--act`), unified `--consensus`, and native Windows support.**
  Added `--plan exact|balanced|fast|max-speed`, `--act auto|i8|fp8|none`,
  lossless MTP draft quantization, and automatic free-VRAM KV sizing across
  Dondon, Chimachima, and Dokidoki (exact BF16 KV cache only; up to `+32%`
  prefill and `+55%` batched MTP decode on RTX PRO 6000). Updated `--consensus`
  with a unified zero-execution selector for coding and long HTML artifacts, and
  added experimental native Windows x86-64 support (`install.ps1`).
  [8k/64k benchmarks](speed.md#gpu-pro-6000-1-qwen4-actquant) ·
  [Consensus results](consensus.md) ·
  [Windows guide](docs/windows.md)
- **December 9, 2026 · Nanbeige4.3-3B (`nanbeige` looped transformer) and `--tensor-parallel-size`.**
  Added native serving for [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
  (BF16, stock GGML, and kaiPTQ ITQ/`itqvocab`, `262k` context) with custom
  Blackwell BF16 GEMV/QKV/SwiGLU kernels, default `qwen3` reasoning and
  `qwen3_xml` tool parsers, and multi-GPU `--tensor-parallel-size`. On 1× RTX
  5090 (exact BF16 KV), kaiLLM beats `llama-server` across batch sizes on both
  BF16 (`111.5` B=1, up to `3.6×` at B=64) and `Q4_K_M` (`236.3` B=1, up to
  `3.5×` at B=64).
  [RTX 5090](speed.md#nanbeige43-3b) ·
  [Release notes](docs/release-notes.md#december-9-2026)
- **December 6, 2026 · Experimental `--consensus` single-pass parallel decoding.**
  Added opt-in `--consensus [N]` (`N=5` default), an **experimental** feature
  that batches `N` diverse `T=1.0`-centered streams in a single GPU pass and
  selects one answer via confidence-weighted voting or AST-guarded code MBR.
  It has **not been tested with an external standardized harness**; on custom
  in-repo slices (`T=1.0`, exact BF16 KV + `--dspark K=5`), it improves
  combined quantized coding pass@1 (`62.8% → 66.4%`, `22W/14L`), cuts 32k
  truncations by 38%, and stays within noise on GPQA Diamond (`N=75`) at
  `1.6–3.1×` latency.
  [Consensus guide & results](consensus.md) ·
  [Release notes](docs/release-notes.md#december-6-2026)

<details>
<summary>Older updates (December 5, 2026 and earlier)</summary>

- **December 5, 2026 · Qwen4-35B-A3B (`chimachima` & `dondon`), `--ple`, native MTP, and Turing `sm_75`.**
  Added full `Qwen4-35B-A3B` (`qwen4exp`) serving across Blackwell (`sm_120`),
  Ampere (`sm_86`), and Turing (`sm_75`, including 6 GB GPUs with pageable CPU
  expert offload) for
  [Chimachima](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ),
  [Dondon](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF), and
  2-shard Unsloth GGUFs with zero-VRAM host Engram (`--ple`), native MTP
  (`K=3`), and default `qwen3` reasoning/tool parsers. On RTX PRO 6000 (BF16
  KV), Chimachima reaches `230.3 tok/s` B=1 MTP (`239.5` on Dondon), `746.5`
  B=8 MTP, and `20,194 tok/s` prefill; on RTX 3090, `UD-IQ2_XXS` reaches
  `161.1 tok/s` B=1 MTP and `290.2 tok/s` B=4.
  [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) ·
  [RTX 3090](speed.md#gpu-3090-1-model-qwen4) ·
  [RTX 2060](speed.md#gpu-2060-1-model-qwen4) ·
  [GTX 1660 SUPER](speed.md#gpu-1660s-1-model-qwen4)
- **December 3, 2026 · RTX 3090 3-track optimizations & Inkling serving UX.**
  Added 82-SM RTX 3090 (`sm_86`) exact BF16 KV kernels (`+45%–54%` B1,
  `+24%–62%` prefill, `<0.1%` 16k PPL), native Ampere INT8 Tensor Core
  (`W8A8`) GGUF MoE prefill under `--trust-me-bro 1|2|3` (up to `5,746 tok/s`
  prefill, `726.6 tok/s` B24, and `192.9 tok/s` over 64k coding tokens with
  `--dspark K=6`). Also added automatic long-context KV sizing, built-in
  `--reasoning-parser inkling` / `--tool-call-parser inkling` defaults, and
  opt-in `--enable-prefix-caching` (`5.5–27×` multi-turn TTFT speedup).
  [Release notes](docs/release-notes.md#december-3-2026) ·
  [RTX 3090](speed.md#gpu-3090-1-inkling-dec3)
- **December 3, 2026 · Cross-architecture Inkling 2 Mini optimizations (RTX 5090, DGX Spark, RTX 3080, RTX 3050).**
  Added Triton Tensor-Core draft attention (`19.4×` faster on RTX 5090),
  inlined ITQ decode with hybrid NVFP4 side-stream overlap, GB10 batch-64 exact
  serving, and automatic Looped-First CPU-RAM expert offloading on 6–10 GB
  Ampere GPUs—all keeping exact BF16 KV. Also extended
  [`--trust-me-bro 1|2|3`](#opt-in-approximate-optimizations---trust-me-bro) with
  a hard 5-gram anti-looping lossy speculation guard.
  [Release notes](docs/release-notes.md#december-3-2026) ·
  [RTX 5090](speed.md#gpu-5090-1-model-inkling) ·
  [DGX Spark](speed.md#gpu-dgx-spark-1-model-inkling) ·
  [RTX 3080](speed.md#gpu-3080-1-model-inkling) ·
  [RTX 3050](speed.md#gpu-3050-1-model-inkling)
- **December 3, 2026 · Inkling 2 Mini Chimachima `Q1_0_XS` (4.7 GB).**
  Added dense low-rank MoE compensator kernels (`kaillm.inkling.comp` v1) for
  [Chimachima](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ)
  `Q1_0_XS`, cutting 16k exact PPL by `-0.77%` prose / `-0.99%` code for
  `32 MiB` VRAM. On a 6 GB RTX 3050 with exact BF16 KV and CPU-RAM offload,
  `Q1_0_XS` keeps `84.8%` of layer visits in VRAM and reaches `25.5 / 26.7 tok/s`
  exact B=1 (`28.2 tok/s` coding with lossless `--dspark K=5`).
  [RTX 3050 results](speed.md#gpu-3050-1-model-inkling)
- **December 2, 2026 · Available on `main`.** Faster Inkling 2 Mini serving on
  Blackwell with CUDA MoE kernels for 21 formats, fused ITQ and NVFP4 experts,
  and faster dense projections, routing, and attention at higher batch sizes.
  Added [`--trust-me-bro`](#opt-in-approximate-optimizations---trust-me-bro) for
  approximate inference with BF16 KV. [Release notes](docs/release-notes.md#december-2-2026)
- **December 1, 2026 · Available on `main`.** New Inkling 2 Mini expert and
  attention kernels for RTX 5090 and RTX PRO 6000.
  `KAILLM_INKLING_BLACKWELL_FAST=0` disables the Blackwell fast paths.
  [RTX 5090 results](speed.md#gpu-5090-1-model-inkling) ·
  [RTX PRO 6000 results](speed.md#gpu-pro-6000-1-model-inkling)
- **December 1, 2026 · Available on `main`.** Faster Inkling 2 Mini on RTX 30-series
  GPUs with compute capability 8.6. The update adds INT8 prefill kernels, faster
  expert decode, an FP8 KV option, and lower start-up memory. `bash install.sh`
  builds the GGUF CUDA extension. [Inkling on RTX 30-series GPUs](docs/inkling-rtx3060.md) ·
  [RTX 3060 results](speed.md#gpu-3060-1-model-inkling)
- **November 30, 2026 · Available on `main`.** Support for the new Inkling 2 Mini
  files: [Chimachima](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ)
  and [Dondon](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF) `Q2_K_XXS`
  (6.5 GB) and `Q2_K_S` (8 GB). ITQ expert tensors can now keep some experts in
  their original NVFP4 format next to the trellis-coded ones. Chimachima `Q2_K_XXS`
  needs this (119 of its experts stay in NVFP4); the other three files already ran
  on `main`. Inkling's compiled glue kernels now use fixed configurations, so the
  same GPU gives the same results on every run. Also merged: faster IQ2_XXS and
  IQ2_XS dot products in the CUDA GGUF kernels, with bit-identical outputs
  ([#2](https://github.com/the-kaitchup/kaiLLM/pull/2), by ELVISIO119).
- **November 27, 2026 · Available on `main`.** Inkling DSpark and expert-kernel
  improvements on RTX 5090, RTX PRO 6000, and DGX Spark, plus LFM3 tool calling
  and separate reasoning output. The Linux x86-64 installer now uses the
  serving code from `main`. [Release notes](docs/release-notes.md#november-27-2026)
- **0.1.0rc6.** Added 3.5- and 4-bit ITQ tensors for LFM3 Chimachima v2.
  [Release notes](docs/release-notes.md#kaillm-010rc6)
- **0.1.0rc5.** Added Qwen3.8 27B kaiPTQ support on RTX 3060 and DSpine
  speculative decoding. [Release notes](docs/release-notes.md#kaillm-010rc5)
- **0.1.0rc4.** Kept weights in their quantized form in VRAM during serving.
  [Release notes](docs/release-notes.md#kaillm-010rc4)
- **0.1.0rc3.** Added Qwen3.5 and Qwen3.8 GGUF serving with native MTP on
  Blackwell. [Release notes](docs/release-notes.md#kaillm-010rc3)

</details>

## Speed

Check the [GPU benchmark tables](speed.md) for measured performance and
configuration limits on your GPU. The [checkpoint index](speed.md#checkpoint-files)
links to the exact files used.

Batch-one decode highlights (65,536 output tokens per request unless noted):

| GPU | Checkpoint | Input and mode | Decode (tok/s) |
|---|---|---|---:|
| [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) | Qwen4-35B-A3B kaiPTQ `IQ2_XXS` | plain (256 tok) / MTP `K=3` (8×512 greedy, BF16 KV, host Engram) | 170.5 / 230.3 |
| [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) | Qwen4-35B-A3B kaiPTQ `Q3_K_S` | plain (256 tok) / MTP `K=3` (8×512 greedy, BF16 KV, host Engram) | 167.4 / 216.2 |
| [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) | Qwen4-35B-A3B Dondon `IQ2_XXS` | plain (256 tok) / MTP `K=3` (8×512 greedy, BF16 KV, host Engram) | 189.9 / 239.5 |
| [RTX 5090](speed.md#nanbeige43-3b) | Nanbeige4.3-3B `Q4_K_M` | plain HTTP (128 tok, exact BF16 KV) | 236.3 |
| [RTX 5090](speed.md#nanbeige43-3b) | Nanbeige4.3-3B `BF16` | plain HTTP (128 tok, exact BF16 KV) | 111.5 |
| [RTX 5090](speed.md#gpu-5090-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XS` | 4,096 prose / code tokens, exact, temperature 1.0 | 179.9 / 181.0 |
| [RTX 5090](speed.md#gpu-5090-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XS` | 4,096 prose / code tokens, `--trust-me-bro 3 --dspark --spec-tokens 6` | 230.2 / 378.2 |
| [RTX 5080](speed.md#gpu-5080-1-inkling-dec2) | Inkling 2 Mini kaiPTQ `Q2_K_XXS` | 4,096 prose tokens, exact, temperature 1.0 | 119.6 |
| [RTX 5080](speed.md#gpu-5080-1-model-lfm) | LFM3 1.7B `QAD-Q4_0` | 8,192 code tokens, plain, greedy | 366.0 |
| [RTX 3090](speed.md#gpu-3090-1-model-qwen4) | Qwen4-35B-A3B Unsloth `UD-IQ2_XXS` | 256 tok greedy, plain / embedded MTP `K=3` (BF16 KV, host Engram) | 131.6 / 161.1 |
| [RTX 3090](speed.md#gpu-3090-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XXS` | 4,096 prose / code tokens, exact, temperature 1.0 | 99.4 / 99.4 |
| [RTX 3090](speed.md#gpu-3090-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XS` | 4,096 prose / code tokens, `--trust-me-bro 3 --dspark --spec-tokens 6` | 79.2 / 192.9 |
| [DGX Spark](speed.md#gpu-dgx-spark-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XXS` | 4,096 prose tokens, exact, temperature 1.0 | 45.4 |
| [DGX Spark](speed.md#gpu-dgx-spark-1-inkling-dec3) | Inkling 2 Mini kaiPTQ `Q2_K_XS` | 4,096 prose tokens, `--trust-me-bro 3 --dspark --spec-tokens 6` | 61.4 |

## Models

I focused mainly on GPU coverage. Speed optimizations are ongoing. If you
have a favorite AI agent, it can help make kaiLLM faster.

The GPU links open the corresponding results in the speed report.

| Model | Checkpoints timed in kaiLLM | GPUs with kaiLLM measurements |
|---|---|---|
| **LFM3 1.7B** | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (QAD-Q4_0) · [kaitchup/LFM3-1.7B-suisui-GGUF](https://huggingface.co/kaitchup/LFM3-1.7B-suisui-GGUF) (Q4_0_XS) · [kaitchup/LFM3-1.7B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/LFM3-1.7B-chimachima-kaiPTQ) (ITQ 750 MB) | [RTX 3090](speed.md#gpu-3090-1-model-lfm) · [RTX 5070 Ti](speed.md#gpu-5070-ti-1-model-lfm) · [RTX 5080](speed.md#gpu-5080-1-model-lfm) · [RTX 5090](speed.md#gpu-5090-1-model-lfm) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-lfm) |
| **DaisyRose 27B** | [kaitchup/DaisyRose-27B-dondon-GGUF](https://huggingface.co/kaitchup/DaisyRose-27B-dondon-GGUF) (IQ2_M) · [kaitchup/DaisyRose-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/DaisyRose-27B-chimachima-kaiPTQ) (Q2_K_XS) | [RTX 3090](speed.md#gpu-3090-1-model-daisy) · [RTX 5090](speed.md#gpu-5090-1-model-daisy) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-daisy) |
| **Qwen3.8 27B** | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (UD-Q2_K_XL) · [kaitchup/Qwen3.8-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen3.8-27B-chimachima-kaiPTQ) (Q2_K_XXS) | [RTX 3090](speed.md#gpu-3090-1-model-qwen) · [RTX 5080](speed.md#gpu-5080-1-model-qwen) · [RTX 5090](speed.md#gpu-5090-1-model-qwen) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen) |
| **Inkling 2 Mini** | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (UD-IQ1_M, UD-Q2_K_XL, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL, UD-Q8_K_XL) · [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) (IQ4_NL) · [kaitchup/Inkling-2-Mini-dondon-GGUF](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF) (Q2_K_XXS, Q2_K_XS, Q2_K_S, Q3_K_S, Q3_K_M) · [kaitchup/Inkling-2-Mini-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ) (Q1_0_XS, Q2_K_XXS, Q2_K_XS, Q2_K_S, Q3_K_S, Q3_K_M) | [GTX 1660 SUPER](speed.md#gpu-1660s-1-model-inkling) · [RTX 2060](speed.md#gpu-2060-1-model-inkling) · [RTX 3050](speed.md#gpu-3050-1-model-inkling) · [RTX 3060](speed.md#gpu-3060-1-model-inkling) · [RTX 3080](speed.md#gpu-3080-1-model-inkling) · [RTX 3090](speed.md#gpu-3090-1-model-inkling) · [RTX 5070 Ti](speed.md#gpu-5070-ti-1-model-inkling) · [RTX 5080](speed.md#gpu-5080-1-model-inkling) · [RTX 5090](speed.md#gpu-5090-1-model-inkling) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-inkling) · [DGX Spark](speed.md#gpu-dgx-spark-1-model-inkling) |
| **Hy4 Flash** | [Xylolabs/Hy4-flash-GGUF](https://huggingface.co/Xylolabs/Hy4-flash-GGUF) (IQ2_M-E4) | [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-hy4) |
| **Qwen4-35B-A3B** | [kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) (IQ2_XXS, IQ2_XS, Q2_K_S, Q3_K_S) · [kaitchup/Qwen4-35B-A3B-dondon-GGUF](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) (IQ2_XXS, IQ2_XS, Q2_K_S, Q3_K_S) · [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (UD-IQ1_S, UD-IQ2_XXS, UD-Q2_K_XL, UD-Q4_K_XL, 2-shard) | [GTX 1660 SUPER](speed.md#gpu-1660s-1-model-qwen4) · [RTX 2060](speed.md#gpu-2060-1-model-qwen4) · [RTX 3090](speed.md#gpu-3090-1-model-qwen4) · 2× RTX 5060 Ti (`PP=2`) · [RTX PRO 6000](speed.md#gpu-pro-6000-1-model-qwen4) |
| **Gemma 4** | [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) (E2B/E4B PLE + KV-sharing) · [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) (MoE, UD-Q3_K_XL) · [unsloth/gemma-4-31B-it-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) (31B dense) | GTX 1660 SUPER (`sm_75`, 6 GB) · 2× RTX 5060 Ti (`TP=2`, `sm_120`) |
| **Nanbeige4.3-3B** | [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) (BF16, Q4_K_M) | [RTX 5090](speed.md#nanbeige43-3b) |
| **DeepSeek-V4.1-Flash-1214** | [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) (UD-IQ1_S, UD-IQ1_M) · Chimachima `ITQ-MoE` · Dondon GGUF | [4× RTX PRO 6000](speed.md#gpu-pro-6000-4) |
| **Muse Glimmer 1.5 30B** | [kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF](https://huggingface.co/kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF) (`Q3_K_S`) · [kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ) (`IQ2_M`) · Unsloth / `ggml-org` / `bartowski` / `ISTA-DASLab` GGUFs | RTX PRO 6000 (`262k`, DFlash-2) |

Earlier measurements cover LFM3 on RTX 3060 and A40 and Qwen3.8 Chimachima
on RTX 3060. [Earlier short-context benchmarks](speed.md#earlier-short-context-benchmarks)

kaiLLM supports standard GGUF types such as K-quants and IQ formats, plus
kaiPTQ checkpoints that mix GGUF, YAQA, QTIP, or ITQ tensors in a `.gguf` file.
kaiPTQ checkpoints require a compatible runtime.

## Install

### One-Click Deployment (Windows & Linux)

The fastest way to install kaiLLM, download the best model for your GPU, and start serving:

- **Windows 10/11:** Double-click **`START-HERE.bat`** in File Explorer (or run `powershell -ExecutionPolicy Bypass -File .\install.ps1 -Deploy`). Missing Python 3.12 is installed automatically for your user account without admin rights.
- **Linux (x86-64 & DGX Spark):**
  ```bash
  git clone --branch feat/trust-me-bro-10-autotune https://github.com/the-kaitchup/kaiLLM.git
  cd kaiLLM
  ./setup.sh
  ```
- **Already installed:** Run `kaillm deploy` anytime (or `./setup.sh --check` / `START-HERE.bat --check` to preview recommendations without downloading).

What the one-click installer does automatically:
1. Detects your NVIDIA GPU(s), VRAM, host RAM, and disk space and matches the exact (or nearest) kaiLLM-optimized GPU profile. On multi-GPU hosts (`--device 0,1`), automatically selects `--pipeline-parallel-size N` for packed Chimachima kaiPTQ models (with DFlash2 PP relay on Qwen4) and `--tensor-parallel-size N` for standard GGUFs.
2. Prompts you to pick a model ranked strictly as **Chimachima (kaiPTQ) → Dondon (GGUF) → other public checkpoints**, automatically selecting the version that maximizes GPU memory utilization at **262k context** (or the largest context below 262k). You can also enter **`c`** (or paste any `owner/repo`, Hugging Face URL, or local `.gguf` — or pass `--repo owner/repo [--gguf Q4_K_M]`, e.g. `unsloth/gemma-4-26B-A4B-it-GGUF`) to browse and pick any GGUF directly from Hugging Face.
3. Enables two options by default (both toggleable before starting):
   - **`[x]` Auto-tune checkpoint** — optimizes kaiLLM (`--trust-me-bro`) for your exact `(GPU, model)` config (warns that full auto-tuning can take a few hours; results are cached for instant future launches).
   - **`[x]` Consensus decoding** — enables zero-execution consensus with **`--consensus auto`**, automatically adjusting stream count `N` (`1..5`) to available KV cache memory.
4. Installs the isolated runtime + arch-matched precompiled FlashInfer JIT cache (`sm80`/`sm89`/`sm90a`/`sm100a`/`sm120f` on Linux), downloads all required shards/Engram/drafter files (resumable), writes a standalone `run-kaillm.sh` / `run-kaillm.bat` launcher, and starts the OpenAI-compatible server on `http://127.0.0.1:8000/v1`.

### Manual Linux x86-64 Install

Install Python 3.9 or newer, a C++ compiler, and an NVIDIA driver compatible
with CUDA 13.
Install from `main` to use the current serving code with a checksum-verified
binary and dependency base.

```bash
git clone --branch main https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
bash install.sh
~/.local/bin/kaillm doctor
```

**Native Windows (x86-64, experimental):** See [docs/windows.md](docs/windows.md) for prerequisites (CUDA 13 Toolkit, Visual Studio Build Tools, native Windows vLLM wheel) and PowerShell installation via `powershell -ExecutionPolicy Bypass -File .\install.ps1`.

The installer prepares an isolated Python 3.12 environment for the checked-out
source. The first server start may take several minutes to prepare kernels
and CUDA graphs. The launcher lives at `~/.local/bin/kaillm`.
`kaillm --version` also shows the checkout fingerprint alongside the package version.
For GPU-less container or CI builds targeting RTX 30-series or Turing GPUs, set
`KAILLM_CUDA_CAPABILITY=8.6` (or `7.5`) when running `bash install.sh`.

Ordinary Qwen3.5/Qwen3.8 GGUFs use compute capability 12.0 by default.
The Qwen3.8 27B Chimachima Q2_K_XXS also runs on the 12 GB RTX 3060.

### DGX Spark

Fixed-loop Inkling runs on one GB10 with a source build. Use Linux AArch64,
CPython 3.12, a CUDA toolkit with `sm_121` and NVRTC support, and a Python
environment with CUDA-enabled PyTorch and native vLLM built from
`f3871c3cbf8a608f7ee833ec4c2c5277f77bee41`. Run the installer in that environment.

```bash
git clone --branch main https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
bash install.sh
~/.local/share/kaillm/spark/bin/kaillm doctor
```

### CUDA host compiler on rolling Linux

The bundled CUDA 13.0 compiler supports GCC through version 15. If a build
reports `unsupported GNU version`, select an installed compatible GCC and G++
pair before starting kaiLLM. [NVIDIA CUDA 13.0 compiler requirements](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-linux/index.html#host-compiler-support-policy)

```bash
export NVCC_CCBIN=/usr/bin/g++-14 CC=/usr/bin/gcc-14
export CXX=/usr/bin/g++-14 CUDAHOSTCXX=/usr/bin/g++-14
kaillm doctor
```

## Serve a model

Pass a Hugging Face repository and GGUF filename or a local path.

```bash
# Hugging Face checkpoint
kaillm serve kaitchup/LFM3-1.7B-suisui-GGUF:LFM3-1.7B-suisui-Q4_0_XS.gguf
# Local checkpoint
kaillm serve /path/to/model.gguf
```

The server defaults to `127.0.0.1:8000`, model name `kaillm`, eight concurrent
sequence slots, and an 8,192-token context. Use `--device`, `--max-num-seqs`,
and `--max-model-len` to select the GPU, concurrency, and context size.
Keep all shards of a split GGUF in the same directory and serve the first
local shard.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kaillm","messages":[{"role":"user","content":"What is 6 + 7?"}],"max_tokens":256}'
```

### Qwen4-35B-A3B and external Engram (`--ple` / `KAILLM_QWEN4_PLE`)

Single-file `Qwen4-35B-A3B` checkpoints (`chimachima` kaiPTQ and `dondon` GGUF)
keep the host-mmap PLE/Engram table (`per_layer_token_embd.weight`, 0 MiB VRAM)
in a separate `.gguf_file` / `.gguf` file. Pass it with `--ple` (local path or
Hugging Face `owner/repo:path/to/engram.gguf_file`) or `KAILLM_QWEN4_PLE`:

```bash
# Chimachima kaiPTQ (ITQ routed experts + BF16 dense MLP compensators) with --ple
kaillm serve kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ:Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S.gguf \
  --ple unsloth/Qwen4-35B-A3B-GGUF:engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file

# Dondon stock GGUF with local Engram via KAILLM_QWEN4_PLE
KAILLM_QWEN4_PLE=/path/to/Qwen4-35B-A3B-engram-BF16.gguf_file \
  kaillm serve /path/to/Qwen4-35B-A3B-dondon-Q3_K_S.gguf
```

Split 2-shard Qwen4 GGUFs (where shard 2 holds the Engram table) work out of
the box without `--ple`, and `--ple` / `KAILLM_QWEN4_PLE` overrides shard 2 if
set. Reasoning (`--reasoning-parser qwen3`) and tool calling
(`--enable-auto-tool-choice --tool-call-parser qwen3_xml`) are enabled by
default for the GGUF's Qwen4 chat template.

### DeepSeek-V4.1-Flash-1214 (TP4 and external Engram)

`deepseek41` defaults to `--enable-prefix-caching` and
`--max-num-batched-tokens 8192`. Pass `--ple` for split checkpoints that store
the host-mmap `IQ4_NL` Engram table separately (omit `--ple` for Unsloth GGUFs
that bundle `per_layer_token_embd.weight` in their final shard):

```bash
kaillm serve /path/to/model-00001-of-00003.gguf \
  --ple /path/to/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --tensor-parallel-size 4 --max-model-len 393216 --max-num-seqs 64 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

Recommended sampling: `reasoning_effort=50`, `temperature=1.0`, `top_p=1.0`,
`top_k=-1`, `min_p=0.0`.

### Muse Glimmer 1.5 30B (GGUF, kaiPTQ ITQ, and DFlash-2)

`muse-glimmer` checkpoints (`dondon` GGUF, `chimachima` `kaiPTQ` ITQ `V=2, t=10`,
and public GGUFs) automatically keep `token_embd.weight` pinned in host RAM
(`0 B` VRAM) and support optional BF16 DFlash-2 speculative decoding with
[`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant):

```bash
kaillm serve kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ:Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --max-model-len 262144 --kv-cache-dtype auto \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}' \
  --extra-vllm-args '["--language-model-only","--dtype","bfloat16","--trust-remote-code"]'
```

See [docs/glimmer.md](docs/glimmer.md) for Dondon/Chimachima commands and sampling notes.

### Native EXL3 (ExLlamaV3 / QTIP / EXL3-KFC safetensors)

kaiLLM natively detects and serves [ExLlamaV3](https://github.com/turboderp/exllamav3) and **`spiritbuun` EXL3-KFC** trellis-quantized safetensors checkpoints (`--quantization exl3 --load-format exl3`) using self-contained CUDA kernels (`exl3_cuda.cu` v4.1b, in-register `sm_80+` Tensor-Core `mma.sync.m16n8k16` GEMM) with **no `exllamav3` Python dependency**. Supported features include dense and MoE architectures, integer (`1–8`) and half-integer (`1.5–7.5`) bitrates, per-expert mixed fractional bitrates (`K ∈ {2.0..5.0}`), all three procedural codebooks (`3inst`, `mcg`, `mul1`), `suh`/`svh` and legacy packed `su`/`sv` Hadamard sign vectors, zero-VRAM host-mmap `exl3_ngram_trellis` (`ng2`–`ng8`) Qwen4 PLE tables (`ngram_embedding.safetensors`), built-in on-policy distilled `c93e56` EXL3 MTP speculative decoding, tensor-parallel slicing (`TP=2+`), automatic CPU+VRAM offloading, and `FULL_DECODE_ONLY` CUDA graphs.

```bash
# Serve a local EXL3 checkpoint directory (auto-detects EXL3 from config.json / *.trellis)
kaillm serve /path/to/Qwen3-8B-exl3 --max-model-len 32768

# Or deploy directly from a Hugging Face EXL3 repo branch (e.g. 4.0bpw / 3.0bpw)
kaillm deploy --repo turboderp/Qwen3-8B-exl3 --revision 4.0bpw --no-autotune

# One-command EXL3-KFC (spiritbuun): auto-enables zero-VRAM ng8 PLE + built-in c93e56 MTP
kaillm serve spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw --max-model-len 32768
kaillm serve spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw --max-model-len 32768
```

Verified live with `smoke_robustness.py` and EXL3-KFC live checks (EXL3 v4.1b MMA kernels):

| GPU | Checkpoint | Load / Boot | VRAM | B=1 (tok/s) | B=4 / B=8 agg (tok/s) | Prefill Cold / Cached (tok/s) |
|---|---|---|---:|---:|---:|---:|
| RTX 5090 (`sm_120`) | `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw` (base, `ng8` PLE) | 12.1s / 30s | 16.1 GiB | 159.6 | 313.6 *(B=4)* | 6,733 / — |
| RTX 5090 (`sm_120`) | `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw` (**auto `c93e56` MTP**) | 13.5s / 35s | 16.5 GiB | **322.1** *(200.2 code)* | **336.9** *(B=4)* | — |
| RTX 5090 (`sm_120`) | `spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw` (30B dense) | 2.49s / 10s | 16.7 GiB | 41.5 | 154.9 *(B=4)* | 1,576 / — |
| RTX 5090 (`sm_120`) | `turboderp/Qwen3-8B-exl3 @ 4.0bpw` (dense, v4.1b) | 26s | 5.2 GiB | 110.5 | 428.6 / 823.6 | 8,428 / **40,648** *(4.82×)* |
| RTX PRO 6000 (`sm_120`) | `turboderp/Qwen3-30B-A3B-exl3 @ 3.0bpw` (128-expert MoE) | 137s (incl. DL) | 12.6 GiB | **132.2** | 470.7 *(B=8)* | 3,697 / — |
| RTX 4090 (`sm_89`) | `turboderp/Qwen3-8B-exl3 @ 4.0bpw` (dense) | 49s | 5.2 GiB | **121.5** | 483.2 *(B=8)* | 6,126 / **29,781** *(4.86×)* |

**EXL3 & EXL3-KFC format & algorithm credits:** Native EXL3 and EXL3-KFC support in kaiLLM is made possible by the format, bitshift trellis packing layout, and procedural codebook specifications (`3inst`, `mcg`, `mul1`) defined by **[ExLlamaV3](https://github.com/turboderp/exllamav3)** (`turboderp/exllamav3`, MIT License), the trellis-coded quantization + 128-point Sylvester Hadamard incoherence framework introduced by **[QTIP](https://github.com/Cornell-RelaxML/qtip)** (Tseng et al., 2024, *"QTIP: Quantization with Trellises and Incoherence Processing"*), and the **EXL3-KFC** mixed-`K` / `exl3_ngram_trellis` (`ng2`–`ng8`) specification and reference layout documented by **[`spiritbuun/buun-llama-cpp`](https://github.com/spiritbuun/buun-llama-cpp)** (MIT License).

### Mistral 5 Nano Preview (Mistral vLLM fork)

Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) runs via **one-click `kaillm serve` or `kaillm deploy`** — kaiLLM auto-detects `nemochonk` / `mistral5` GGUFs, lazily bootstraps the isolated Mistral 5 vLLM fork (`Mistral5-NemoChonk-Preview`, commit `16916ca8d`), wires `vllm_gguf_plugin`, fetches `params.json` + `tekken.json`, creates a deterministic serve directory, and launches:

```bash
# One-click serve directly from Hugging Face (or a local .gguf path)
kaillm serve kaitchup/NemoChonk-Nano-95B-A7B-Preview-chimachima-kaiPTQ:NemoChonk-Nano-95B-A7B-Preview-chimachima-29.5GB.gguf \
  --max-model-len 65536
```

**Validation status:** One-click `kaillm serve` of `Chimachima 29.5 GB` (**7/7 PASSED**), the official checkpoint on RTX PRO 6000 (`sm_120`, 262k context), and GGUF kernels on RTX PRO 6000 and GH200 (`sm_90`) are GPU-validated. Multi-GPU (`--tensor-parallel-size` / `--enable-expert-parallel`), Ampere (`sm_80`/`sm_86`), datacenter Blackwell (`sm_100`/`sm_103`), and DGX Spark (`sm_121`) are **CPU-tested only and not yet GPU-validated**. See [docs/mistral5.md](docs/mistral5.md) for manual setup, `make_serve_dir`, and architecture notes.

### Serving plans and dynamic activation quantization (`--plan`, `--act`)

Pass `--plan exact|balanced|fast|max-speed` (or explicit `--act auto|i8|fp8|none`)
to `kaillm serve` to tune speed vs. exactness across Ampere, Hopper, and
Blackwell GPUs while always keeping an **exact BF16 KV cache** (no KV cache
quantization) and automatic free-VRAM KV sizing:

- **`--plan exact` (default):** Untouched BF16/FP16 activations across all layers.
- **`--plan balanced`:** Universal `sm_80+` near-lossless 8-bit sweet spot —
  fused `i8_row` MoE (Dondon), `int8_row` + `DECODE_ROWS=1536` (Chimachima),
  MoE-only `i8_moe` (Dokidoki), smooth post-RMSNorm `prenorm` FP8 dense on
  `sm_89+` (`+0.0009` `voxel` KL delta), and lossless MTP draft quantization
  (`0.0000 KL`, freeing `~1.9 GB` BF16 MTP weights). On RTX PRO 6000 (`8k/64k`,
  exact BF16 KV), delivers `+16%–32%` `PP8k`, `+6%–11%` `8k`/`64k` B=1 MTP
  decode, and `+30%–55%` `8k` B=32 MTP decode.
- **`--plan fast` (`--plan speed`):** Peak 8-bit throughput per GPU architecture
  (`MIN_R=256` on Blackwell Dondon, `fp8_row` on Hopper/Ada, safe INT8 fallback
  on Ampere).
- **`--plan max-speed` (`--plan ultra`):** `--plan fast` plus `--trust-me-bro 1`.

```bash
# Balanced 8-bit activation quant + lossless MTP quant (exact BF16 KV, auto KV sizing)
kaillm serve /path/to/Qwen4-35B-A3B-dondon-Q3_K_S.gguf --ple /path/to/engram.gguf_file --plan balanced
```
See the [verified 8k/64k plain & MTP tables](speed.md#gpu-pro-6000-1-qwen4-actquant).

### Speculative decoding

| Target | Drafter | Default |
|---|---|---|
| LFM3 | Built-in n-gram | Draft length depends on configured concurrency |
| GGUF with a native MTP head | Built-in MTP | Four draft tokens through eight concurrent slots, off above eight |
| Qwen3.8 27B | Optional DSpine | Seven draft tokens with one sequence |
| Inkling 2 Mini on a qualified build | Optional DSpark | Five draft tokens |

Set `--spec-tokens 0` to disable automatic n-gram or MTP drafting. Plain
serving uses no `--dspine` or `--dspark` flag. For an explicit drafter,
`--spec-tokens` controls the number of draft tokens.

With DSpine on GPUs with 16 GB or less, the launcher defaults to a 1 GiB KV
cache and 512-token prefill chunks.

```bash
kaillm serve kaitchup/Qwen3.8-27B-chimachima-kaiPTQ:Qwen3.8-27B-chimachima-Q2_K_XXS.gguf --max-num-seqs 1 \
  --dspine kaitchup/Qwen3.8-27B-chimachima-kaiPTQ:dspine-b16-int4
```

```bash
kaillm serve /path/to/Inkling.gguf --max-num-seqs 1 --dspark /path/to/drafter.gguf
```

### Exact CPU-RAM expert offloading (low-VRAM GPUs)

On low-VRAM discrete GPUs where an Inkling 2 Mini checkpoint plus its exact BF16
KV cache exceeds VRAM (for example, 6 GB RTX 3050 or large checkpoints on 10 GB
RTX 3080), kaiLLM automatically enables Looped-First CPU-RAM expert offloading
(`KAILLM_EXPERT_OFFLOAD=auto`) while keeping an exact BF16 KV cache. After
repacking dense Humming weights and measuring live free VRAM, kaiLLM keeps
Inkling's 3×-visited looped core (`L6..17`, 75% of MoE visits) in VRAM first,
splits the boundary layer at per-expert granularity, and runs offloaded experts
via a persistent AVX2+FMA+F16C CUDA-Graph HostNode engine during decode and
fused double-buffered async PCIe DMA during prefill. Setting
`KAILLM_HOST_EMBEDDING=1` moves untied `embed_tokens` (190–926 MiB) to pinned
zero-copy host memory to free an extra VRAM layer. Unified-memory systems such
as DGX Spark skip automatic CPU offloading unless explicitly forced.
[RTX 3050 results](speed.md#gpu-3050-1-model-inkling) ·
[RTX 3080 results](speed.md#gpu-3080-1-model-inkling)

**Generic frictionless CPU+VRAM offloading (`KAILLM_CPU_OFFLOAD=auto`):** Beyond Inkling and Qwen4, kaiLLM treats total available memory as **`GPU VRAM + usable host RAM`** across standard GGUF MoEs, EXL3 MoEs, EXL3 Dense models, and native HF/safetensors checkpoints (`--cpu-offload-gb`). Whenever a checkpoint exceeds GPU VRAM, kaiLLM automatically offloads only the excess layers/experts to CPU RAM (keeping attention, routers, and KV cache on GPU) and prints a brief notice that generation will be slower than full-VRAM execution; `kaillm deploy` still ranks full-VRAM checkpoints ahead of CPU-offloaded ones. Override with `KAILLM_CPU_OFFLOAD=0` (disable) or `KAILLM_CPU_OFFLOAD=1` (force).

### Opt-in approximate optimizations (`--trust-me-bro`)

Pass `--trust-me-bro [1|2|3]` (bare `--trust-me-bro` defaults to `1`) to
`kaillm serve` on Inkling 2 Mini checkpoints on Blackwell and Ampere (RTX 3090)
GPUs to enable opt-in approximate speedups while always keeping an exact BF16
KV cache:

- **Level 1 (`--trust-me-bro` or `--trust-me-bro 1`, balanced):** CUDA-fused
  Quest256 BF16 sparse global attention, auto-scaled FP8 prefill MoE on Blackwell
  (native INT8 Tensor Core `W8A8` GGUF prefill MoE on Ampere `sm_86`), W4A8/W5A8
  INT8 dense and untied `lm_head` projections, and exact speculative
  verification under `--dspark` (`KAILLM_T2_LOSSY_SPEC=0` by default). Preserves
  100% 57k exact-copy prose recall on RTX 5090 with `+0.96%` prose / `+0.05%`
  coding PPL delta.
- **Level 2 (`--trust-me-bro 2`, aggressive):** Tighter Quest112 sparse global
  attention, CUDA-fused pass-aware MoE top-k (`5` inner loop / `6` outer), W4A8
  `lm_head`, and calibrated anti-looping lossy `--dspark` verification (`K=5`,
  `draft_temp_scale=0.75`).
- **Level 3 (`--trust-me-bro 3`, max speed):** Quest64 sparse global attention,
  pass-aware MoE top-k (`4` inner loop / `5` outer), W4A8 drafter linears, and
  wild anti-looping lossy `--dspark` verification (default `K=6`,
  `draft_temp_scale=0.55`).

Without `--trust-me-bro`, all approximate paths stay off and exact serving
behavior is unchanged (`< 0.1%` 16k PPL delta verified across all four GPUs).

#### Anti-looping lossy speculative decoding (`KAILLM_T2_LOSSY_SPEC=1`)

Enabled by default at `--trust-me-bro 2` and `3` under `--dspark` (and opt-in
at level `1` via `KAILLM_T2_LOSSY_SPEC=1`), Triton-fused relaxed speculative
verification combines ratio boost (`KAILLM_T2_SPEC_BETA`), confidence-gated
log-probability gaps (`KAILLM_T2_SPEC_MAX_GAP`, `KAILLM_T2_SPEC_TIGHT_GAP`,
`KAILLM_T2_SPEC_CONF_THR`), greedy logit tolerance (`KAILLM_T2_SPEC_GREEDY_GAP`),
and a CUDA-graph-safe 128-token rolling history ring buffer with exact
bigram/trigram fallback and hard 5-gram loop-breaking (`lossy_ban_tok`). When
lossy mode is off, the rejection sampler takes the exact unmodified path with
zero overhead.

**Speed & quality impact:** On RTX 5090 (`Chimachima Q2_K_XS`), `--trust-me-bro 3 --dspark --spec-tokens 6`
reaches **235.5 / 456.2 tok/s** on sampled prose (B1 / B4), **442.4 / 792.8 tok/s**
on sampled coding (B1 / B4; **531.1 tok/s** B1 at L2 `K=5`), and **230.2 / 378.2 tok/s**
over full 65,536-token prose / coding generations (`rep8_late=0.0` on prose,
`0/8` loops and `4/4` valid Python AST on 768-token evals, `3/3` 57k code
needle). On DGX Spark, L3 `K=6` reaches **60.2 / 135.7 tok/s** prose and
**187.7 / 215.9 tok/s** coding (`61.4 tok/s`, `rep8_late=0.0` over 65,536
tokens). Trade-offs: outputs shift toward the drafter's distribution, and 57k
exact-copy prose recall moves from `100%` (Exact / L1) to `76.6%` (L2) and
`58.4%` (L3).
[RTX 5090 results](speed.md#gpu-5090-1-inkling-dec3) ·
[DGX Spark results](speed.md#gpu-dgx-spark-1-inkling-dec3) ·
[RTX 5080 results](speed.md#gpu-5080-1-inkling-dec2)

### Experimental: single-pass consensus decoding (`--consensus`)

Pass `--consensus [N]` (default `N=5`) to `kaillm serve` to fan out each
`/v1/chat/completions` request into `N` diverse parallel streams in a single
batched GPU pass (sharing prompt prefill and working alongside `--dspark`/MTP),
returning one selected answer via a unified zero-execution selector (confidence-weighted
voting for structured/MC outputs, AST-guarded code MBR for coding, and static
HTML/WebGL hygiene + framing selection for long HTML artifacts). On Qwen4-35B-A3B
LiveCodeBench `v6` (`175` problems, zero execution), `--consensus` lifts BF16
`76.57% → 85.14%` (`+8.57 pp` at `N=8`) and 8 GB `dondon` `54.29% → 60.57%`
(`+6.29 pp` already at `N=2`), with `6/6` clean 3D Voxel HTML scenes. See
**[consensus.md](consensus.md)** for full details, flags, and caveats.

```bash
kaillm serve /path/to/Qwen4-35B-A3B-dondon-IQ2_XXS.gguf \
  --ple /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --consensus 2
```

### Inkling chat parsers, auto-KV sizing, and prefix caching

- **Automatic KV sizing for long context:** For default `--max-model-len <= 8192`,
  `kaillm serve` keeps the existing 2 GiB (`sm_86`) / 4 GiB (`sm_120`/`sm_121`)
  KV reservation. When `--max-model-len > 8192` is requested without an explicit
  `--kv-cache-memory-bytes`, the launcher reads the GGUF header and scales the
  BF16 KV reservation automatically to fit the requested context within available
  VRAM (for example, `6.88 GiB` for 131k on `Q3_K_M` on an RTX 3090, or raising
  an actionable error before engine startup if VRAM is insufficient).
- **Default reasoning & tool parsing:** With the GGUF's standard Inkling chat
  template, `kaillm serve` enables `--reasoning-parser inkling` and
  `--enable-auto-tool-choice --tool-call-parser inkling` automatically, cleanly
  separating `reasoning` / `reasoning_content`, visible `content`, and structured
  `tool_calls` in both streaming and non-streaming `/v1/chat/completions`
  responses. Pass `--reasoning-parser none`, `--no-enable-auto-tool-choice`, or
  custom parser flags to override.
- **Multi-turn prefix caching & CPU KV offload:** Pass `--enable-prefix-caching`
  to enable vLLM automatic prefix caching (vLLM aligns Inkling's short-conv
  cache automatically), cutting multi-turn 8k TTFT by `5.5–7.3×` and 16k
  shared-prefix TTFT by `25–27×` in both plain and `--dspark` serving. For
  multi-session host-RAM KV caching, vLLM's CPU offloading also works with
  `--enable-prefix-caching --extra-vllm-args '["--kv-offloading-size","8"]'`
  (ensure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is unset).

### LFM3 tools and reasoning

The current source accepts function schemas in `tools` and returns structured
`tool_calls` with the standard LFM3 chat template. Thinking is returned
separately from final content in both streaming and complete responses. Read
`reasoning` or `reasoning_content`. Set
`chat_template_kwargs.enable_thinking=false` for direct answers or
`include_reasoning=false` to omit thinking from the response. Disable automatic
tool choice with `--no-enable-auto-tool-choice`. For custom templates, select
matching parsers via `--tool-call-parser` and `--reasoning-parser`.
[Release notes](docs/release-notes.md#november-27-2026)

## License and acknowledgments

kaiLLM uses Apache-2.0. Third-party components retain their own licenses.
[License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Thanks to the [vLLM](https://github.com/vllm-project/vllm),
[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp),
[ExLlamaV3](https://github.com/turboderp/exllamav3) (MIT — EXL3 trellis format
& procedural codebooks), [QTIP](https://github.com/Cornell-RelaxML/qtip) (Tseng
et al., 2024 — trellis quantization & Hadamard incoherence processing),
[`spiritbuun/buun-llama-cpp`](https://github.com/spiritbuun/buun-llama-cpp) (MIT —
EXL3-KFC mixed-`K` & `exl3_ngram_trellis` `ng2`–`ng8` specification),
[Strata](https://github.com/Cintu07/strata) (Apache-2.0 — memory-hierarchy MoE
expert caching, frequency-gated TinyLFU admission & LRU-K eviction inspiration
for kaiLLM's per-layer adaptive hot-expert VRAM cache), PyTorch,
Humming, and model-author communities.
