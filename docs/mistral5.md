# Mistral 5 Nano Preview

Run Mistral 5 Nano Preview ([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) — the official checkpoint, Chimachima/Dondon, or public GGUFs — on [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) using kaiLLM's plugin.

> **Note:** The `kaillm serve` CLI does not support Mistral 5 yet; launch it through Mistral's vLLM fork below.

## Serving a GGUF

### Step 1 — Setup

1. Install [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (commit `16916ca8d`) in its own Python environment.
2. Expose kaiLLM's plugin (`runtime-source/vllm_gguf_plugin` + `entry_points.txt`) on `PYTHONPATH`:

```bash
mkdir -p /path/to/kaillm-runtime/kaillm_gguf_plugin-0.1.0.dist-info
ln -s /path/to/kaiLLM/runtime-source/vllm_gguf_plugin /path/to/kaillm-runtime/vllm_gguf_plugin
printf '[vllm.general_plugins]\nkaillm_gguf = vllm_gguf_plugin:register\n' \
  > /path/to/kaillm-runtime/kaillm_gguf_plugin-0.1.0.dist-info/entry_points.txt
```

### Step 2 — Prepare a serve directory

Download `params.json` and `tekken.json` from the official checkpoint into a folder, then create a serve directory for your GGUF (run in the fork's Python environment):

```bash
PYTHONPATH=/path/to/kaillm-runtime python -c '
from vllm_gguf_plugin.mistral5.serve import make_serve_dir
make_serve_dir("/path/to/NemoChonk-Nano-95B-A7B-Preview", "/path/to/serve-dir", gguf="/path/to/model.gguf")
'
```

Use one serve directory per GGUF (vLLM caches compiled graphs by serve-directory path).

### Step 3 — Start the server

```bash
export KAILLM_RUNTIME_FAMILY=mistral5 KAILLM_MISTRAL5_GGUF=1 PYTHONPATH=/path/to/kaillm-runtime
python -m vllm.entrypoints.cli.main serve /path/to/serve-dir \
  --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral --config-format mistral \
  --load-format mistral5_gguf --quantization mistral5_gguf \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 262144
```

**Request tips:**
- Put `reasoning_effort` (`"low"`, `"high"`, or `"max"`) at the top level of the request body (not in `chat_template_kwargs`).
- Recommended sampling: `temperature=1.0`, `top_p=1.0`, `min_p=0.005`.

## Serving the official checkpoint

To serve the official MXFP4 checkpoint instead of a GGUF (with MTP speculative decoding):

```bash
export KAILLM_RUNTIME_FAMILY=mistral5 PYTHONPATH=/path/to/kaillm-runtime
python -m vllm.entrypoints.cli.main serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 262144
```

## Supported GPUs

| GPU | Arch | Min `nvcc` | Status | Notes |
|---|---|---|---|---|
| RTX PRO 6000 / 5090 | `sm_120` | `13.0+` | GPU-validated | Validated on RTX PRO 6000 (262k context) |
| GH200 / Hopper | `sm_90` | `12.x+` | GPU-validated | Validated on GH200 |
| B100 / B200 / B300 | `sm_100` / `sm_103` | `12.9+` | Experimental | CPU-tested only |
| DGX Spark (GB10) | `sm_121` | `13.0+` | Experimental | CPU-tested only; requires Mistral's `aarch64` fork + conservative KV sizing for 128 GB UMA |
| Ampere (A100, RTX 3090, etc.) | `sm_80` / `sm_86` | `12.x+` | Experimental | CPU-tested only; supports `--tensor-parallel-size` |

## Good to know

- `token_embd` is automatically pinned in host RAM (outside GPU VRAM).
- Split GGUFs work automatically — pass any shard path to `make_serve_dir`.
- GGUF serving skips MTP drafter weights (omit `--speculative-config`).
