<p align="center">
  <img src="docs/images/kaillm-banner.png" alt="kaiLLM" width="860">
</p>

<h3 align="center">Run powerful local AI models on your own computer.</h3>
<p align="center">Chat, code, and serve fast local models through an OpenAI-compatible API — no account needed.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#connect-your-tools">Connect</a> ·
  <a href="#benchmarks">Benchmarks</a> · <a href="#help">Help</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 license"></a>
  <a href="https://buymeacoffee.com/kaitchup"><img src="https://img.shields.io/badge/Support_GPU_testing-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support GPU testing on Buy Me a Coffee"></a>
  <a href="https://kaitchup.substack.com/subscribe"><img src="https://img.shields.io/badge/The_Kaitchup-Newsletter-FF6719?logo=substack&logoColor=fff" alt="The Kaitchup newsletter"></a>
</p>

**Free, open source, and yours to run.** kaiLLM runs GGUF, kaiPTQ, EXL3 / EXL3-KFC, and standard Hugging Face models at high speed on NVIDIA GPUs (Linux & Windows) — and also runs standard GGUFs on Windows laptops with Intel Arc, AMD Radeon, or CPU. Powered by [vLLM](https://github.com/vllm-project/vllm), [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), and custom CUDA kernels.

## Models

Click any model below to see versions, sizes, and what fits your computer.

<details>
<summary><b>Qwen4-35B-A3B</b> — fast 35B MoE coding & reasoning model (6 GB–96 GB GPUs)</summary>

| Version | Size | Best for |
| --- | --- | --- |
| **Chimachima (kaiPTQ)** · `IQ2_XXS`, `IQ2_XS`, `Q2_K_S`, `Q3_K_S` | 9.9–17.9 GB | 12–24 GB GPUs (best quality per GB) |
| **Dondon (GGUF)** · `IQ2_XXS` to `Q5_K_S` | 9.9–25.9 GB | 12–32 GB GPUs & Windows laptops |
| **EXL3-KFC (`spiritbuun`)** · `3.50bpw` | ~16.5 GB VRAM | 24–32 GB GPUs (built-in MTP + zero-VRAM host Engram) |
| **Dokidoki (Humming)** · `20GB` | 21.9 GB | 24–32 GB GPUs |
| **Public GGUFs** · ISTA-DASLab GSQ-RCO, Unsloth (`UD-IQ1_S` to `UD-Q8_K_XL`) | 9.8–40.5 GB | 6 GB+ GPUs (automatic CPU offload when larger than VRAM) |

Built-in extras: **Zero-VRAM host Engram** (`--ple`, lives in system RAM) and **automatic MTP speculative decoding**.

```bash
kaillm serve kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ:Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S.gguf \
  --ple unsloth/Qwen4-35B-A3B-GGUF:engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
```

[Chimachima](https://huggingface.co/kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ) · [Dondon](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) · [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [All model options](docs/models.md#qwen4-35b-a3b)

</details>

<details>
<summary><b>Inkling 2 Mini</b> — compact, ultra-fast coding & reasoning MoE (6 GB–24 GB GPUs)</summary>

| Version | Size | Best for |
| --- | --- | --- |
| **Chimachima (kaiPTQ)** · `Q1_0_XS`, `Q1_0_S`, `Q2_K_XXS`, `Q2_K_S`, `Q3_K_S`, `Q3_K_M` | 5.0–12.0 GB | 6–16 GB GPUs (64k+ output on 8–12 GB cards) |
| **Dondon (GGUF)** · `Q2_K_XXS`, `Q2_K_S`, `Q3_K_S`, `Q3_K_M` | 6.5–11.7 GB | 8–16 GB GPUs & Windows laptops |
| **Public GGUFs** · Unsloth (`UD-Q2_K_XL` to `UD-Q8_K_XL`), `ggml-org` (`IQ4_NL`, `Q8_0`) | 9.1–27.8 GB | 12–32 GB GPUs |

Optional companion: **DSpark speculative draft model** (`--dspark`, 0.40 GB) for faster coding and reasoning replies.

```bash
kaillm serve kaitchup/Inkling-2-Mini-chimachima-kaiPTQ:Inkling-2-Mini-chimachima-kaiPTQ-Q2_K_XXS.gguf
```

[Chimachima](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ) · [Dondon](https://huggingface.co/kaitchup/Inkling-2-Mini-dondon-GGUF) · [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [RTX 30-series guide](docs/inkling-rtx3060.md)

</details>

<details>
<summary><b>Muse Glimmer 1.5 30B</b> — strong 30B dense model with 262k context (16 GB+ GPUs)</summary>

| Version | Size | Best for |
| --- | --- | --- |
| **Chimachima (kaiPTQ)** · `IQ2_M` | 14.2 GB (11.5 GB VRAM) | 16–24 GB GPUs |
| **Dondon (GGUF)** · `Q3_K_S` | 16.0 GB (13.3 GB VRAM) | 16–24 GB GPUs |
| **EXL3-KFC (`spiritbuun`)** · `4.35bpw` | 16.7 GB VRAM | 24–32 GB GPUs |
| **Public GGUFs** · Unsloth, `ggml-org`, `bartowski`, ISTA-DASLab GSQ-RCO | 10–20 GB | 16–32 GB GPUs |

Built-in extras: Embeddings stay in system RAM automatically (saving ~2.7 GB VRAM), plus optional **DFlash-2** speculative decoding.

```bash
kaillm serve kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ:Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B --max-model-len 65536
```

[Muse Glimmer guide](docs/glimmer.md) · [Chimachima](https://huggingface.co/kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ) · [Dondon](https://huggingface.co/kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF)

</details>

<details>
<summary><b>Mistral 5 Nano Preview (95B-A7B)</b> — frontier 95B MoE with adaptive VRAM cache (16 GB+ GPUs)</summary>

| Version | Size | Best for |
| --- | --- | --- |
| **Chimachima (kaiPTQ)** · `29.5GB` | 29.5 GB | 16–32 GB GPUs (auto GPU + CPU offload) or 48–96 GB full GPU |
| **Dondon & Public GGUFs** · standard GGUF, Project Maya, Gyro TQ | 29–60 GB | 16–96 GB GPUs |
| **Safetensors Packs** · EXL3, OXIL-Q3 / OXIL-FITQ, Sushi-STQ, Official MXFP4 | 25–60 GB | 24–96 GB GPUs & multi-GPU (`TP=2+`) |

One-command launch automatically prepares the isolated Mistral 5 runtime and adaptive hot-expert VRAM cache.

```bash
kaillm serve kaitchup/NemoChonk-Nano-95B-A7B-Preview-chimachima-kaiPTQ:NemoChonk-Nano-95B-A7B-Preview-chimachima-29.5GB.gguf \
  --max-model-len 65536
```

[Mistral 5 guide](docs/mistral5.md) · [Chimachima](https://huggingface.co/kaitchup/NemoChonk-Nano-95B-A7B-Preview-chimachima-kaiPTQ)

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash-1214</b> — large MoE for multi-GPU workstations</summary>

| Version | Best for |
| --- | --- |
| **Chimachima, Dondon & Unsloth** (`UD-IQ1_S`, `UD-IQ1_M`) | Multi-GPU hosts (`--tensor-parallel-size 4`, up to 393k context) |

Keeps the Engram table in system RAM (`--ple`, 0 MB VRAM) with built-in `deepseek_v41` reasoning and tool-call parsers.

```bash
kaillm serve /path/to/model-00001-of-00003.gguf \
  --ple /path/to/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --tensor-parallel-size 4 --max-model-len 393216
```

[Multi-GPU details](docs/models.md#deepseek-v41-flash-1214) · [4× RTX PRO 6000 benchmarks](speed.md#gpu-pro-6000-4)

</details>

<details>
<summary><b>Qwen3.8 27B &amp; DaisyRose 27B</b> — strong dense 27B models (8–24 GB GPUs)</summary>

| Model | Versions | Size |
| --- | --- | --- |
| **Qwen3.8 27B** | Chimachima (`Q2_K_XXS`, `Q2_K_XS`), Unsloth (`UD-Q2_K_XL`, `UD-Q4_K_XL`), SLQ (`Q6_K`) | 6.7–23.7 GB |
| **DaisyRose 27B** | Chimachima (`Q2_K_XXS`, `Q2_K_XS`), Dondon (`IQ2_M`) | 6.7–10.4 GB |

Supports optional **DSpine** speculative decoding on Qwen3.8 27B (`--dspine`). [Commands & sizes](docs/models.md#qwen38-27b--daisyrose-27b)

</details>

<details>
<summary><b>Gemma 4, Nanbeige4.3-3B, LFM3 1.7B, Hy4 Flash &amp; Any Hugging Face Model</b></summary>

| Model / Format | Examples | Notes |
| --- | --- | --- |
| **Gemma 4** | E2B, E4B, 26B-A4B MoE, 31B dense (`unsloth/gemma-4-*-GGUF`) | Runs from 6 GB GPUs up to multi-GPU |
| **Nanbeige4.3-3B** | `BF16`, `Q4_K_M`, Chimachima `Q3_K_S`/`Q4_K_S` (2.0–8.3 GB) | Fast looped transformer with 262k context |
| **LFM3 1.7B** | `QAD-Q4_0`, Suisui `Q4_0_XS`, Chimachima `750MB`/`1500MB` | Ultra-lightweight, built-in reasoning & tools |
| **Hy4 Flash** | Dondon `Q1_K_S`–`Q3_K_XXS`, Xylolabs `IQ2_M-E4` (37.8–64.9 GB) | Multi-GPU & high-VRAM cards |
| **Any HF GGUF, EXL3, or Safetensors** | Llama 3, Qwen3, Granite, Cohere2, DeepSeek2, EXL3 (`turboderp`), FP8 / AWQ / GPTQ / BF16 | Auto-detected by `kaillm serve` and `kaillm deploy --repo` |

```bash
# Serve any Hugging Face GGUF, EXL3, or FP8/AWQ safetensors repo directly:
kaillm deploy --repo unsloth/gemma-4-26B-A4B-it-GGUF
kaillm serve spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw --max-model-len 32768
kaillm deploy --repo turboderp/Qwen3-8B-exl3 --revision 4.0bpw --no-autotune
```

[Full model & format guide](docs/models.md)

</details>

Not sure what fits your computer? **[Choose a model by GPU & RAM →](docs/models.md#pick-by-memory)**

## Install

### One-click setup (recommended)

**Windows 10 / 11** *(NVIDIA GPUs and Intel Arc / AMD / CPU laptops)*

Download or clone this repository and double-click **`START-HERE.bat`** — or run in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Deploy
```

Missing Python 3.12 is installed automatically for your user account (no administrator rights needed).

**Linux** *(x86-64 NVIDIA GPUs & DGX Spark)*

```bash
git clone https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
./setup.sh
```

**Already installed?** Run `kaillm deploy` anytime to pick or switch models, `kaillm deploy --check` to preview recommendations without downloading, or `kaillm serve <model>` to start a specific checkpoint directly.

What one-click setup does for you:
1. **Detects your hardware** (GPU, VRAM, system RAM, and disk space — including multi-GPU setups and non-NVIDIA Windows laptops).
2. **Recommends the best model that fits** (or lets you paste any Hugging Face repo or local `.gguf` file).
3. **Handles setup & optional boosts** — installs the isolated runtime, downloads model files (resumable), and lets you toggle **Auto-tune** and **Consensus decoding** before starting.
4. **Saves a quick launcher** (`run-kaillm.sh` / `run-kaillm.bat`) and starts your local OpenAI-compatible server on `http://127.0.0.1:8000/v1`.

[Full install guide](docs/install.md) · [Windows guide](docs/windows.md) · [DGX Spark](docs/install.md#dgx-spark) · [Troubleshooting](docs/troubleshooting.md)

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 & GTX 16 series** · Linux & Windows | [Install guide](docs/install.md) · [Windows CUDA](docs/windows.md#windows-pc-with-an-nvidia-gpu) |
| **NVIDIA RTX PRO 6000, Hopper (H100 / GH200) & Multi-GPU** · Linux | [Install & multi-GPU guide](docs/install.md#multi-gpu) |
| **NVIDIA DGX Spark (GB10)** · Linux ARM64 | [DGX Spark setup](docs/install.md#dgx-spark) |
| **Windows Laptops without NVIDIA (Intel Arc 140V, AMD Radeon, CPU)** · Windows 10/11 | [Windows laptop guide](docs/windows.md#windows-laptops-without-an-nvidia-gpu) |

If a model is larger than your GPU's VRAM, kaiLLM automatically keeps the busiest parts on the GPU and overflows the rest to your system RAM — printing a short note that generation will be slower than full-VRAM execution. [How GPU + RAM sharing works →](docs/how-it-works.md)

## Connect your tools

Once kaiLLM is running, connect **OpenCode, Claude Code, Cline, Continue, Cursor, Codex CLI, Open WebUI**, or any OpenAI-compatible client:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
OPENAI_API_KEY=local-kaillm
# Model name: kaillm
```

Quick test from your terminal:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kaillm","messages":[{"role":"user","content":"What is 6 + 7?"}],"max_tokens":128}'
```

Reasoning and tool calling work out of the box for supported models (Qwen4, Inkling 2 Mini, Muse Glimmer 1.5, Mistral 5, DeepSeek-V4.1, Nanbeige4.3, LFM3).

## Benchmarks

Consumer GPU highlight — **Inkling 2 Mini Chimachima `Q1_0_S`** generating **65,536 tokens of code** from an 8,192-token prompt at batch size 1:

![Inkling 2 Mini Chimachima Q1_0_S — B=1 Code Decode (8k Input, 64k Output)](docs/images/inkling-q1s-64k-small-gpu-b1-code.png)

Selected single-user (batch 1) decode speeds across GPUs:

| GPU | Model & checkpoint | Mode | Decode (tok/s) |
| --- | --- | --- | ---: |
| [RTX 4060 (8 GB)](speed.md#gpu-4060-1-model-inkling) | Inkling 2 Mini Chimachima `Q1_0_S` | Standard, FP8 KV, GPU + CPU offload (64k code out) | 45.8 |
| [RTX 3080 (10 GB)](speed.md#gpu-3080-1-model-inkling) | Inkling 2 Mini Chimachima `Q1_0_S` | Standard / Speculative DSpark (64k code out) | 88.4 / 150.2 |
| [RTX 4070 SUPER (12 GB)](speed.md#gpu-4070s-1-model-inkling) | Inkling 2 Mini Chimachima `Q1_0_S` | Standard / Speculative DSpark (64k code out) | 86.6 / 177.8 |
| [RTX 3090 (24 GB)](speed.md#gpu-3090-1-model-qwen4) | Qwen4-35B-A3B Unsloth `UD-IQ2_XXS` | Standard / Built-in MTP | 131.6 / 161.1 |
| [RTX 5090 (32 GB)](docs/models.md#exl3--exl3-kfc) | Qwen4-35B-A3B EXL3-KFC `3.50bpw` | Standard / Built-in MTP | 159.6 / 322.1 |
| [RTX PRO 6000 (96 GB)](speed.md#gpu-pro-6000-1-model-qwen4) | Qwen4-35B-A3B Chimachima `IQ2_XXS` | Standard / Built-in MTP | 170.5 / 230.3 |

**[Browse all GPU benchmark tables →](speed.md)**

<a id="help"></a>

## Help & Guides

[All guides](docs/README.md) · [Choose a model](docs/models.md) · [Install guide](docs/install.md) · [How it works](docs/how-it-works.md) · [Consensus decoding](consensus.md) · [Auto-tune guide](docs/AUTOTUNE_AGENT_METHOD.md) · [Troubleshooting](docs/troubleshooting.md) · [Release notes](docs/release-notes.md)

## Support & License

- [Support GPU testing (Buy Me a Coffee)](https://buymeacoffee.com/kaitchup) · [The Kaitchup newsletter](https://kaitchup.substack.com/subscribe)
- Licensed under [Apache-2.0](LICENSE) · [Third-party notices & credits](THIRD_PARTY_NOTICES.md)

Thanks to the [vLLM](https://github.com/vllm-project/vllm), [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), [ExLlamaV3](https://github.com/turboderp/exllamav3), [QTIP](https://github.com/Cornell-RelaxML/qtip), [`spiritbuun/buun-llama-cpp`](https://github.com/spiritbuun/buun-llama-cpp), [Strata](https://github.com/Cintu07/strata), [Project Maya](https://github.com/mw00/project-maya), [OXIL](https://github.com/zach0028/oxil), [Sushi-STQ](https://github.com/beamivalice/sushi), PyTorch, Humming, and open-weights model communities.
