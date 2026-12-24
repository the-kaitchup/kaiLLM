# Mistral 5 Nano Preview (95B-A7B)

Run [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) in kaiLLM with **one command** — supporting Chimachima, Dondon, public GGUFs, Project Maya, Gyro TQ, EXL3, OXIL-Q3/FITQ, Sushi-STQ, and the official MXFP4 checkpoint. Back to the [README](../README.md#models).

## Quick start (one-click)

`kaillm serve` and `kaillm deploy` automatically detect Mistral 5 checkpoints, set up the isolated Mistral 5 vLLM fork environment on first launch, fetch `params.json` + `tekken.json`, and start the server:

```bash
# Serve directly from Hugging Face (29.5 GB Chimachima)
kaillm serve kaitchup/NemoChonk-Nano-95B-A7B-Preview-chimachima-kaiPTQ:NemoChonk-Nano-95B-A7B-Preview-chimachima-29.5GB.gguf \
  --max-model-len 65536

# Or serve any local Mistral 5 GGUF or quantized safetensors folder (EXL3, OXIL, Sushi)
kaillm serve /path/to/mistral5-checkpoint --max-model-len 65536
```

- **First run note:** The very first launch bootstraps an isolated Mistral 5 runtime environment (`~/.local/share/kaillm/mistral5/venv`) and takes a few minutes. Every run after that reuses it immediately.
- **16–32 GB GPUs:** When the checkpoint exceeds GPU VRAM, kaiLLM automatically enables the **per-layer adaptive hot-expert VRAM cache** (keeping the busiest experts in VRAM and streaming misses from system RAM — tested at `21.1–23.4 tok/s` B=1 and `28.7 tok/s` B=4 on a 16 GB RTX 4060 Ti!).

---

## Supported formats

| Format | Examples | Notes |
| --- | --- | --- |
| **Chimachima (`kaiPTQ`)** | `kaitchup/NemoChonk-Nano-95B-A7B-Preview-chimachima-kaiPTQ` (`29.5 GB`) | Recommended for 16–96 GB GPUs |
| **Dondon & standard GGUF** | Standard `.gguf` and split GGUF shards | Pass shard 1 for split GGUFs |
| **Project Maya GGUF** | `Maya-S-IQ2_M`, `Maya-M-IQ3_S`, `Maya-L-MXFP4` | Native Mistral release tensor layout read in place |
| **Agention Gyro TQ GGUF** | `TQ2_T`, `TQK6`, `TQK7` with Hadamard rotation | Native CUDA MoE kernels |
| **EXL3 safetensors** | `turboderp` / EXL3 trellis checkpoints | Local folder with `config.json` + `.trellis` |
| **OXIL-Q3 & OXIL-Q2.5-FITQ** | `oxil-engine` safetensors packs | 3-bit affine & FITQ trellis CUDA kernels |
| **Sushi-STQ safetensors** | `1.75bpw` / `2.75bpw` (`Xylolabs` / `beamster`) | Native CUDA decode & prefill kernels |
| **Official MXFP4** | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Supports MTP speculative decoding |

---

## Request tips

- **Reasoning depth:** Put `reasoning_effort` (`"low"`, `"high"`, or `"max"`) at the **top level** of your request JSON body (not inside `chat_template_kwargs`).
- **Recommended sampling:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005`.
- **Reasoning & tools:** `--reasoning-parser mistral` and `--tool-call-parser mistral` are wired automatically.

---

## Supported GPUs

| GPU | Architecture | Min `nvcc` | Status | Notes |
| --- | --- | --- | --- | --- |
| RTX PRO 6000 / 5090 | `sm_120` | `13.0+` | **GPU-validated** | 262k context on RTX PRO 6000; `TP=2` on 2× RTX 5090 |
| RTX 4060 Ti / 4090 (Ada) | `sm_89` | `12.x+` | **GPU-validated** | Validated with adaptive hot-expert VRAM cache on 16 GB RTX 4060 Ti |
| GH200 / Hopper | `sm_90` | `12.x+` | **GPU-validated** | Validated on GH200 |
| B100 / B200 / B300 | `sm_100` / `sm_103` | `12.9+` | Experimental | CPU-tested only |
| DGX Spark (GB10) | `sm_121` | `13.0+` | Experimental | CPU-tested only; requires Mistral's `aarch64` fork |
| Ampere (A100, RTX 3090, etc.) | `sm_80` / `sm_86` | `12.x+` | Experimental | CPU-tested only; supports `--tensor-parallel-size` |

## Good to know

- `token_embd` is automatically pinned in host RAM (saving GPU VRAM).
- Split GGUFs work automatically — just point `kaillm serve` at the first shard.
- Quantized GGUF/pack serving skips vision encoder and inline MTP tensors so text-only serving uses minimal VRAM.

---

<details>
<summary><b>Manual setup via Mistral's vLLM fork (advanced)</b></summary>

If you prefer managing the fork environment yourself instead of using one-click `kaillm serve`:

### 1. Install the fork &amp; expose kaiLLM's plugin

Install [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) in its own Python environment, then link `vllm_gguf_plugin`:

```bash
mkdir -p /path/to/kaillm-runtime/kaillm_gguf_plugin-0.1.0.dist-info
ln -s /path/to/kaiLLM/runtime-source/vllm_gguf_plugin /path/to/kaillm-runtime/vllm_gguf_plugin
printf '[vllm.general_plugins]\nkaillm_gguf = vllm_gguf_plugin:register\n' \
  > /path/to/kaillm-runtime/kaillm_gguf_plugin-0.1.0.dist-info/entry_points.txt
```

### 2. Prepare a serve directory (GGUF / quant pack)

Download `params.json` and `tekken.json` from the official checkpoint, then run (one serve directory per checkpoint):

```bash
PYTHONPATH=/path/to/kaillm-runtime python -c '
from vllm_gguf_plugin.mistral5.serve import make_serve_dir
make_serve_dir("/path/to/NemoChonk-Nano-95B-A7B-Preview", "/path/to/serve-dir", gguf="/path/to/model.gguf")
'
```

### 3. Start the server

```bash
# Quantized checkpoint
export KAILLM_RUNTIME_FAMILY=mistral5 KAILLM_MISTRAL5_GGUF=1 PYTHONPATH=/path/to/kaillm-runtime
python -m vllm.entrypoints.cli.main serve /path/to/serve-dir \
  --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral --config-format mistral \
  --load-format mistral5_gguf --quantization mistral5_gguf \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 262144

# Official MXFP4 checkpoint (with MTP speculative decoding)
export KAILLM_RUNTIME_FAMILY=mistral5 PYTHONPATH=/path/to/kaillm-runtime
python -m vllm.entrypoints.cli.main serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 262144
```

You can also point `kaillm serve` at an existing fork venv by setting `KAILLM_MISTRAL5_VENV=/path/to/venv`.

</details>
