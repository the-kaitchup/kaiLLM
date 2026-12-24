# Install & Serve kaiLLM

This page covers installing kaiLLM on Linux, Windows, and DGX Spark, starting your first model, and connecting your apps. Back to the [README](../README.md#install).

## Quick start

| My computer | Best path |
| --- | --- |
| **Windows 10/11** (NVIDIA GPU, Intel Arc, AMD Radeon, or CPU) | Double-click **`START-HERE.bat`** ([Windows guide](windows.md)) |
| **Linux x86-64** (NVIDIA GPU) | Clone the repo and run **`./setup.sh`** ([steps below](#one-click-linux-setup)) |
| **NVIDIA DGX Spark** (Linux ARM64) | Run **`bash install.sh`** inside a CUDA Python 3.12 env ([steps below](#dgx-spark)) |
| **Already installed** | Run **`kaillm deploy`** to pick a model, or **`kaillm serve <model>`** |

---

## One-click Linux setup

**Requirements:** Python 3.9+, a C++ compiler (`g++`), and an NVIDIA driver compatible with CUDA 13.

```bash
git clone https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
./setup.sh
```

On first run, `./setup.sh` detects your GPU(s), VRAM, system RAM, and disk space, installs kaiLLM into an isolated Python 3.12 environment, recommends the best fitting models (or lets you enter any Hugging Face repo or local `.gguf` file), downloads the files with resume support, saves a reusable `run-kaillm.sh` script, and starts your server at `http://127.0.0.1:8000/v1`.

Useful flags for `./setup.sh` and `kaillm deploy`:

| Flag | What it does |
| --- | --- |
| `--check` | Preview hardware detection and recommended models without downloading anything |
| `--yes` (`-y`) | Accept the recommended defaults automatically |
| `--setup` | Re-run model selection even if you already have a saved setup |
| `--repo owner/repo` | Browse and pick a GGUF, EXL3, or safetensors model from any Hugging Face repo |
| `--gguf Q4_K_M` | Pick a specific quantization inside `--repo` |
| `--device 0,1` | Use specific GPU(s) (auto-enables multi-GPU parallelism when multiple IDs are given) |
| `--no-autotune` | Skip the optional multi-hour checkpoint auto-tuning step |
| `--no-consensus` | Disable consensus decoding (runs single-stream decoding) |

---

## Manual Linux install

If you prefer installing only the `kaillm` CLI without the interactive wizard:

```bash
git clone https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
bash install.sh
~/.local/bin/kaillm doctor
```

- The launcher is installed at `~/.local/bin/kaillm`. Run `kaillm --version` to verify the install.
- The first server start may take a few minutes to compile CUDA kernels and capture CUDA graphs. Subsequent starts reuse the cache and boot quickly.
- For GPU-less container builds targeting RTX 30-series or Turing GPUs, pass `KAILLM_CUDA_CAPABILITY=8.6` (or `7.5`) when running `bash install.sh`.

### Rolling Linux distributions (GCC 16+)

The bundled CUDA 13.0 compiler supports GCC up to version 15. If a build reports `unsupported GNU version`, point kaiLLM at an installed GCC 14 or 15 pair:

```bash
export NVCC_CCBIN=/usr/bin/g++-14 CC=/usr/bin/gcc-14 CXX=/usr/bin/g++-14 CUDAHOSTCXX=/usr/bin/g++-14
kaillm doctor
```

---

## DGX Spark

DGX Spark (GB10, Linux ARM64) uses a source build inside a Python 3.12 environment with CUDA (`sm_121` + NVRTC), CUDA-enabled PyTorch, and native vLLM (`f3871c3cbf8a608f7ee833ec4c2c5277f77bee41`):

```bash
git clone https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
bash install.sh
~/.local/share/kaillm/spark/bin/kaillm doctor
```

Unified memory on DGX Spark is automatically detected so kaiLLM skips unnecessary CPU offloading.

---

## Serving a model directly

Pass either a Hugging Face `owner/repo:filename.gguf`, a Hugging Face repo ID, or a local file/directory path:

```bash
# Hugging Face GGUF
kaillm serve kaitchup/LFM3-1.7B-suisui-GGUF:LFM3-1.7B-suisui-Q4_0_XS.gguf

# Local GGUF (for split GGUFs, keep all shards in one folder and pass shard 1)
kaillm serve /path/to/model.gguf

# Hugging Face native safetensors (FP8, AWQ, GPTQ, BF16) or EXL3-KFC
kaillm serve Qwen/Qwen3-8B-FP8 --max-model-len 32768
kaillm serve spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw --max-model-len 32768
```

Common flags for `kaillm serve`:

| Flag | Default | What it controls |
| --- | --- | --- |
| `--host` / `--port` | `127.0.0.1` / `8000` | Server bind address and port |
| `--served-model-name` | `kaillm` | Model name used in API requests |
| `--max-model-len` | `8192` | Maximum context length (prompt + response tokens) |
| `--max-num-seqs` | `8` | Maximum simultaneous requests |
| `--kv-cache-dtype` | `auto` | Set `fp8` to fit longer context in tight VRAM |
| `--device` | `0` | GPU ID(s), e.g. `0` or `0,1` |
| `--ple` | *(none)* | External host-RAM Engram file (Qwen4 / DeepSeek-V4.1) |
| `--plan` | `exact` | Speed/quality preset: `exact`, `balanced`, `fast`, `max-speed` |
| `--spec-tokens` | *(auto)* | Number of speculative draft tokens (`0` disables automatic drafting) |
| `--consensus [N]` | *(off)* | Run `N` parallel streams per request and pick the best answer ([guide](../consensus.md)) |
| `--dry-run` | *(off)* | Print the resolved command without starting the server |

---

## Multi-GPU

On Linux systems with multiple NVIDIA GPUs:

- **One-click deploy:** Pass `--device 0,1` to `./setup.sh` or `kaillm deploy`. kaiLLM automatically chooses pipeline parallelism (`--pipeline-parallel-size`) for packed Chimachima kaiPTQ models and tensor parallelism (`--tensor-parallel-size`) for standard GGUF / EXL3 / safetensors models.
- **Manual serve:** Pass `--tensor-parallel-size N` or `--pipeline-parallel-size N` with `--device 0,1,...` directly to `kaillm serve`.

*(Multi-GPU parallelism uses NCCL and is supported on Linux; Windows supports single-GPU serving.)*

---

## Serving plans & speculative decoding

### Speed presets (`--plan`)

If you want extra speed on Ampere, Hopper, or Blackwell GPUs while keeping a full BF16 KV cache:

| Plan | What it does |
| --- | --- |
| `--plan exact` *(default)* | Untouched activations across all layers |
| `--plan balanced` | Near-lossless 8-bit activation quantization + quantized MTP draft weights (good default speed boost on RTX 40/50/PRO 6000) |
| `--plan fast` | Higher-throughput 8-bit settings tuned per GPU architecture |
| `--plan max-speed` | `--plan fast` plus `--trust-me-bro 1` |

```bash
kaillm serve /path/to/Qwen4-35B-A3B-dondon-Q3_K_S.gguf --ple /path/to/engram.gguf_file --plan balanced
```

### Speculative decoding

| Model | Draft helper | How to use |
| --- | --- | --- |
| **Qwen4-35B-A3B & EXL3-KFC** | Built-in MTP | Automatic (disable with `--spec-tokens 0`) |
| **LFM3 1.7B** | Built-in n-gram | Automatic (disable with `--spec-tokens 0`) |
| **Inkling 2 Mini** | Optional DSpark (`0.40 GB`) | Add `--dspark /path/to/drafter.gguf` |
| **Muse Glimmer 1.5 30B** | Optional DFlash-2 | See [Muse Glimmer guide](glimmer.md#speculative-decoding-dflash-2) |
| **Qwen3.8 27B** | Optional DSpine | Add `--dspine kaitchup/Qwen3.8-27B-chimachima-kaiPTQ:dspine-b16-int4` |

---

## Connect your apps

Point any OpenAI-compatible client (OpenCode, Claude Code, Cline, Continue, Cursor, Codex CLI, Open WebUI, or the OpenAI Python SDK) at your local server:

- **Base URL:** `http://127.0.0.1:8000/v1`
- **API Key:** `local-kaillm` *(any non-empty string works)*
- **Model name:** `kaillm` *(or whatever you passed to `--served-model-name`)*

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kaillm","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":128}'
```

For multi-turn chat speedups, pure-attention GGUF, EXL3, and native HF models enable prefix caching automatically. For Inkling 2 Mini, add `--enable-prefix-caching` to speed up repeated long-context turns.
