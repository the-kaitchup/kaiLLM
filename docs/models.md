# Which Model? Sizes, Versions, and What Fits

This page helps you pick a model that fits your GPU or laptop, explains the checkpoint formats kaiLLM supports, and gives ready-to-copy `kaillm serve` commands. Back to the [README](../README.md#models).

> **On this page:** [Pick by memory](#pick-by-memory) · [Checkpoint formats](#checkpoint-formats) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Inkling 2 Mini](#inkling-2-mini) · [Muse Glimmer 1.5](#muse-glimmer-15-30b) · [Mistral 5 Nano](#mistral-5-nano-preview) · [DeepSeek-V4.1-Flash](#deepseek-v41-flash-1214) · [Qwen3.8 & DaisyRose 27B](#qwen38-27b--daisyrose-27b) · [Gemma 4, Nanbeige, LFM3 & Hy4](#gemma-4-nanbeige43-3b-lfm3--hy4-flash) · [EXL3 & EXL3-KFC](#exl3--exl3-kfc) · [Any Hugging Face model](#any-hugging-face-model)

---

## Pick by memory

Not sure where to start? Run **`kaillm deploy --check`** to see tailored recommendations for your exact machine, or use this quick chart:

| Your computer | Recommended models | Notes |
| --- | --- | --- |
| **Windows laptop (Intel Arc / AMD / CPU, 16–32 GB RAM)** | **Inkling 2 Mini** Dondon `Q2_K_XXS`–`Q3_K_S` (6.5–10 GB)<br>**Qwen4-35B-A3B** Dondon `IQ2_XXS`–`Q2_K_S` (9.9–13.9 GB)<br>**LFM3 1.7B** `QAD-Q4_0` (1.1 GB) | Uses standard GGUFs on Vulkan / AVX2. No CUDA needed. [Windows guide](windows.md) |
| **6–8 GB NVIDIA GPU** *(GTX 1660S, RTX 2060, 3050, 4060)* | **Inkling 2 Mini** Chimachima `Q1_0_XS` / `Q1_0_S` / `Q2_K_XXS` (5.0–6.5 GB)<br>**Gemma 4** E2B / E4B GGUF<br>**Nanbeige4.3-3B** `Q4_K_M` (2.8 GB) | Automatic GPU + CPU offload handles 64k+ output on 8 GB GPUs. |
| **10–12 GB NVIDIA GPU** *(RTX 3060, 3080, 4070 SUPER)* | **Inkling 2 Mini** Chimachima `Q1_0_S`–`Q2_K_S` (5.9–8.0 GB) + DSpark<br>**Qwen4-35B-A3B** Chimachima `IQ2_XXS` (9.9 GB)<br>**Qwen3.8 27B** Chimachima `Q2_K_XXS` (6.7 GB) | Full GPU for Inkling `Q1_0_S` at 64k output; `150–178 tok/s` with DSpark. |
| **16 GB NVIDIA GPU** *(RTX 4060 Ti, 4070 Ti SUPER, 5060 Ti, 5070 Ti, 5080)* | **Qwen4-35B-A3B** Chimachima `IQ2_XS` / `Q2_K_S` (11.9–13.9 GB)<br>**Muse Glimmer 1.5 30B** Chimachima `IQ2_M` (11.5 GB VRAM) + NVFP4 DFlash-2<br>**Inkling 2 Mini** Chimachima `Q3_K_S` / `Q3_K_M` (10–12 GB) | Also runs **Mistral 5 Nano** `29.5 GB` smoothly via adaptive GPU + CPU expert cache. |
| **24 GB NVIDIA GPU** *(RTX 3090, 4090)* | **Qwen4-35B-A3B** Chimachima `Q3_K_S` (17.9 GB) or EXL3-KFC `3.50bpw` (16.5 GB)<br>**Muse Glimmer 1.5 30B** Dondon `Q3_K_S` (13.3 GB VRAM) or EXL3-KFC `4.35bpw`<br>**Inkling 2 Mini** Unsloth `UD-Q4_K_XL` (17.6 GB) | Plenty of room for 128k–262k context and speculative decoding. |
| **32 GB NVIDIA GPU** *(RTX 5090)* | **Qwen4-35B-A3B** EXL3-KFC `3.50bpw` (16.5 GB, `322 tok/s` MTP) or Dondon `Q5_K_S` (25.9 GB)<br>**Mistral 5 Nano** Chimachima `29.5 GB`<br>**Muse Glimmer 1.5 30B** + BF16 DFlash-2 | Runs nearly every single-GPU model at full speed and long context. |
| **48–96 GB / Multi-GPU / DGX Spark** | **Mistral 5 Nano** `29.5 GB`–`60 GB` (full GPU, 262k context)<br>**DeepSeek-V4.1-Flash-1214** (`TP=4`, up to 393k context)<br>**Hy4 Flash** `Q1_K_S`–`Q3_K_XXS` (37.8–64.9 GB) | Automatic multi-GPU via `--device 0,1` in `kaillm deploy`. |

> **Tip:** If a model is larger than your GPU's VRAM, kaiLLM automatically uses **GPU VRAM + system RAM** together and lets you know when CPU offloading is active.

---

## Checkpoint formats

| Format | What it is | Hardware |
| --- | --- | --- |
| **Chimachima (`kaiPTQ`)** | High-efficiency mixed-precision `.gguf` files (trellis/ITQ + GGUF) tuned for maximum quality per GB | NVIDIA GPUs |
| **Dondon & Public GGUFs** | Standard `.gguf` checkpoints (`kaitchup` Dondon, Unsloth, ISTA-DASLab GSQ-RCO, `ggml-org`, `bartowski`) | NVIDIA GPUs & Windows Vulkan/CPU laptops |
| **EXL3 & EXL3-KFC** | Trellis safetensors checkpoints ([ExLlamaV3](https://github.com/turboderp/exllamav3) / [`spiritbuun`](https://github.com/spiritbuun/buun-llama-cpp)) — native CUDA kernels, zero extra install | NVIDIA GPUs (`sm_80+`, RTX 30/40/50) |
| **Standard HF Safetensors** | Native `FP8`, `AWQ`, `GPTQ`, `NVFP4`, and `BF16` Hugging Face repos (served directly via vLLM) | NVIDIA GPUs |
| **Mistral 5 Packs** | Project Maya, Gyro TQ, EXL3, OXIL-Q3 / FITQ, and Sushi-STQ | NVIDIA GPUs ([Mistral 5 guide](mistral5.md)) |

---

## Qwen4-35B-A3B

A fast 35B Mixture-of-Experts model (3B active parameters per token). Single-file Chimachima and Dondon checkpoints keep the large Engram table in system RAM (`0 MB` GPU VRAM) via `--ple`. Split 2-shard Unsloth GGUFs bundle the Engram in shard 2 and need no `--ple` flag.

```bash
# Chimachima kaiPTQ (best quality per GB) + zero-VRAM host Engram
kaillm serve kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ:Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S.gguf \
  --ple unsloth/Qwen4-35B-A3B-GGUF:engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file

# Dondon standard GGUF (also works on Windows Vulkan/CPU laptops)
kaillm serve kaitchup/Qwen4-35B-A3B-dondon-GGUF:Qwen4-35B-A3B-dondon-Q3_K_S.gguf \
  --ple unsloth/Qwen4-35B-A3B-GGUF:engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file

# EXL3-KFC (auto-enables zero-VRAM ng8 Engram + built-in MTP speculative decoding)
kaillm serve spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw --max-model-len 32768
```

Reasoning (`qwen3`) and tool calling (`qwen3_xml`) are enabled automatically. Built-in MTP speculative decoding runs by default (disable with `--spec-tokens 0`).

---

## Inkling 2 Mini

A compact, fast Mixture-of-Experts model that runs everywhere from 6 GB GPUs up to RTX 5090 and DGX Spark.

```bash
# Standard launch (8–12 GB GPUs)
kaillm serve kaitchup/Inkling-2-Mini-chimachima-kaiPTQ:Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_S.gguf \
  --kv-cache-dtype fp8 --max-model-len 75776

# With optional DSpark speculative draft model (faster coding & reasoning)
kaillm serve /path/to/Inkling-2-Mini.gguf --max-num-seqs 1 --dspark /path/to/dspark-drafter.gguf
```

- Reasoning and tool-call parsers (`inkling`) are enabled automatically.
- Long contexts (`--max-model-len > 8192`) automatically size the KV cache to fit your GPU.
- See [Inkling on 12 GB RTX 30-series GPUs](inkling-rtx3060.md) for RTX 3060 tips.

---

## Muse Glimmer 1.5 30B

Strong 30B dense model with 262k context. Embeddings stay in system RAM automatically (saving ~2.7 GB VRAM), and optional DFlash-2 speculative decoding speeds up generation on 16 GB+ GPUs.

```bash
# 24 GB+ GPUs
kaillm serve kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ:Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B --max-model-len 262144

# EXL3-KFC (30B dense, ~16.7 GB VRAM)
kaillm serve spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw --max-model-len 32768
```

See the full **[Muse Glimmer 1.5 guide](glimmer.md)** for 16 GB GPU settings and DFlash-2 speculative decoding.

---

## Mistral 5 Nano Preview

Frontier 95B Mixture-of-Experts model (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) with 7B active parameters. One command handles everything — including automatically preparing the isolated Mistral 5 runtime and adaptive hot-expert VRAM cache on 16–32 GB GPUs.

```bash
kaillm serve kaitchup/NemoChonk-Nano-95B-A7B-Preview-chimachima-kaiPTQ:NemoChonk-Nano-95B-A7B-Preview-chimachima-29.5GB.gguf \
  --max-model-len 65536
```

Supports Chimachima, Dondon, public GGUFs, official MXFP4, Project Maya, Gyro TQ, EXL3, OXIL-Q3/FITQ, and Sushi-STQ. See the **[Mistral 5 guide](mistral5.md)**.

---

## DeepSeek-V4.1-Flash-1214

Multi-GPU serving (`--tensor-parallel-size 4`) with zero-VRAM host Engram (`--ple`), prefix caching enabled by default, and built-in `deepseek_v41` reasoning and tool-call parsers.

```bash
kaillm serve /path/to/model-00001-of-00003.gguf \
  --ple /path/to/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --tensor-parallel-size 4 --max-model-len 393216 --max-num-seqs 64 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

Omit `--ple` for Unsloth GGUFs that bundle the Engram table in their final shard. Recommended sampling: `reasoning_effort=50`, `temperature=1.0`, `top_p=1.0`, `top_k=-1`, `min_p=0.0`.

---

## Qwen3.8 27B & DaisyRose 27B

Strong 27B dense models with ultra-compact Chimachima checkpoints (`6.73 GB`) that run even on 12 GB cards like the RTX 3060.

```bash
# Qwen3.8 27B Chimachima with optional DSpine speculative decoding
kaillm serve kaitchup/Qwen3.8-27B-chimachima-kaiPTQ:Qwen3.8-27B-chimachima-Q2_K_XXS.gguf \
  --max-num-seqs 1 --dspine kaitchup/Qwen3.8-27B-chimachima-kaiPTQ:dspine-b16-int4
```

On GPUs with 16 GB VRAM or less, `--dspine` automatically trims the default KV cache to 1 GiB and prefill chunks to 512 tokens so everything fits comfortably.

---

## Gemma 4, Nanbeige4.3-3B, LFM3 & Hy4 Flash

- **Gemma 4 (E2B, E4B, 26B-A4B MoE, 31B dense):** Browse and deploy directly with `kaillm deploy --repo unsloth/gemma-4-26B-A4B-it-GGUF`.
- **Nanbeige4.3-3B:** Looped transformer with 262k context (`2.0–8.3 GB`), built-in `qwen3` reasoning and `qwen3_xml` tools.
- **LFM3 1.7B:** Ultra-lightweight (`0.74–1.49 GB`), built-in n-gram drafting, structured tools, and separate thinking output (`chat_template_kwargs.enable_thinking=false` for direct answers).
  ```bash
  kaillm serve kaitchup/LFM3-1.7B-suisui-GGUF:LFM3-1.7B-suisui-Q4_0_XS.gguf
  ```
- **Hy4 Flash:** High-capacity MoE (`37.8–64.9 GB`, Dondon `Q1_K_S`–`Q3_K_XXS` and Xylolabs `IQ2_M-E4`) for multi-GPU or 64–96 GB workstation cards.

---

## EXL3 & EXL3-KFC

kaiLLM natively serves [ExLlamaV3](https://github.com/turboderp/exllamav3) and **`spiritbuun` EXL3-KFC** trellis safetensors checkpoints on NVIDIA GPUs (`sm_80+`, RTX 30/40/50) with self-contained Tensor-Core CUDA kernels and **no `exllamav3` package required**. Supports dense and MoE models, integer (`1–8`) and fractional (`1.5–7.5`) bitrates, multi-GPU (`TP=2+`), automatic CPU+VRAM offloading, zero-VRAM host `ng2`–`ng8` Engram tables, and built-in MTP speculative decoding.

```bash
# Serve a local EXL3 checkpoint folder (format auto-detected)
kaillm serve /path/to/Qwen3-8B-exl3 --max-model-len 32768

# Deploy directly from a Hugging Face EXL3 branch (e.g. 4.0bpw or 3.0bpw)
kaillm deploy --repo turboderp/Qwen3-8B-exl3 --revision 4.0bpw --no-autotune

# One-command EXL3-KFC (auto-enables zero-VRAM host Engram + built-in MTP)
kaillm serve spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw --max-model-len 32768
kaillm serve spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw --max-model-len 32768
```

Measured speeds (native EXL3 v4.1b Tensor-Core kernels):

| GPU | Checkpoint | Boot / VRAM | B=1 (tok/s) | B=4 / B=8 agg (tok/s) | 4k Prefill Cold / Cached |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 5090 | `Qwen4-35B-A3B-EXL3-KFC-3.50bpw` (standard) | 30 s / 16.1 GiB | 159.6 | 313.6 *(B=4)* | 6,733 / — |
| RTX 5090 | `Qwen4-35B-A3B-EXL3-KFC-3.50bpw` (**built-in MTP**) | 35 s / 16.5 GiB | **322.1** *(200.2 code)* | **336.9** *(B=4)* | — |
| RTX 5090 | `Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw` (30B dense) | 10 s / 16.7 GiB | 41.5 | 154.9 *(B=4)* | 1,576 / — |
| RTX 5090 | `Qwen3-8B-exl3 @ 4.0bpw` (dense) | 26 s / 5.2 GiB | 110.5 | 428.6 / 823.6 | 8,428 / **40,648** |
| RTX PRO 6000 | `Qwen3-30B-A3B-exl3 @ 3.0bpw` (128-expert MoE) | 137 s / 12.6 GiB | **132.2** | 470.7 *(B=8)* | 3,697 / — |
| RTX 4090 | `Qwen3-8B-exl3 @ 4.0bpw` (dense) | 49 s / 5.2 GiB | **121.5** | 483.2 *(B=8)* | 6,126 / **29,781** |

---

## Any Hugging Face model

You aren't limited to the built-in catalog. Pass any standard Hugging Face GGUF (`Llama 3`, `Qwen3`, `Gemma 3/4`, `GLM-4`, `Phi-3`, `Granite`, `Cohere2`, `DeepSeek2`, `Mistral`) or standard safetensors model (`FP8`, `AWQ`, `GPTQ`, `NVFP4`, `BF16`):

```bash
# Interactive GGUF browser for any Hugging Face repo
kaillm deploy --repo unsloth/Llama-3.1-8B-Instruct-GGUF

# Or jump directly to a specific quant or native HF FP8/AWQ repo
kaillm deploy --repo unsloth/Llama-3.1-8B-Instruct-GGUF --gguf Q4_K_M --no-autotune
kaillm serve Qwen/Qwen3-8B-FP8 --max-model-len 32768
```
