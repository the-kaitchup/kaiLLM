# kaiLLM Guides

**New here? Start with [Install & Serve](install.md) or [Choose a Model](models.md).** One command detects your hardware, picks a model that fits, and starts a local OpenAI-compatible server.

## Use kaiLLM

| I want to… | Guide |
| --- | --- |
| Install kaiLLM or start a server | [Install & serve guide](install.md) |
| Pick a model for my GPU or laptop | [Models, sizes & what fits](models.md) |
| Install on Windows (NVIDIA GPU or Intel Arc / AMD / CPU laptop) | [Windows guide](windows.md) |
| Understand GPU + RAM offloading, speculation & serving plans | [How kaiLLM works](how-it-works.md) |
| Improve answer quality without running tests | [Consensus decoding](../consensus.md) |
| Check measured speeds on my GPU | [GPU benchmarks](../speed.md) |
| Fix an install, memory, or startup issue | [Troubleshooting](troubleshooting.md) |

## Model guides

| Model | Guide |
| --- | --- |
| **Muse Glimmer 1.5 30B** (16 GB+ GPUs & DFlash-2) | [Muse Glimmer guide](glimmer.md) |
| **Mistral 5 Nano Preview (95B-A7B)** (GGUF, Maya, Gyro, EXL3, OXIL, Sushi) | [Mistral 5 guide](mistral5.md) |
| **Inkling 2 Mini on 12 GB RTX 30-series GPUs** | [RTX 30-series guide](inkling-rtx3060.md) |
| **Qwen4-35B-A3B, DeepSeek-V4.1, Qwen3.8, Gemma 4, EXL3 & more** | [All models & commands](models.md) |

## Hardware guides

| Hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 & GTX 16** (Linux & Windows) | [Install guide](install.md) · [Windows guide](windows.md#windows-pc-with-an-nvidia-gpu) |
| **NVIDIA RTX PRO 6000, Hopper & Multi-GPU** (Linux) | [Multi-GPU serving](install.md#multi-gpu) |
| **NVIDIA DGX Spark (GB10)** (Linux ARM64) | [DGX Spark setup](install.md#dgx-spark) |
| **Windows Laptops without NVIDIA (Intel Arc, AMD Radeon, CPU)** | [Windows laptop guide](windows.md#windows-laptops-without-an-nvidia-gpu) |

## Advanced & History

- [Auto-tune & 10-level `--trust-me-bro` method](AUTOTUNE_AGENT_METHOD.md) — automated tuning CLI and repeatable agent protocol
- [Release notes](release-notes.md) — full changelog and historical updates
- [Third-party notices & licenses](../THIRD_PARTY_NOTICES.md)
