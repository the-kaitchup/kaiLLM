# Troubleshooting

Quick fixes for common install, memory, and startup issues. Back to the [README](../README.md#help).

## Always start here: `kaillm doctor`

Before digging in, run:

```bash
kaillm doctor
```

It prints your detected GPU (NVIDIA CUDA, Windows Vulkan, or CPU), driver/compute capability, runtime status, and compiler configuration without loading any model.

---

## Common issues & fixes

### The first server start feels stuck or takes several minutes

**This is normal on the first run.** kaiLLM compiles GPU-specific CUDA/Triton kernels and captures CUDA graphs once, then caches them on disk (`~/.cache/kaillm` on Linux, `%LOCALAPPDATA%\kaillm\cache` on Windows). Every launch after the first boots in seconds.

### CUDA Out of Memory (OOM) during startup

kaiLLM automatically detects startup OOMs and retries with a slightly lower `--gpu-memory-utilization` and context length. If it still runs out of memory (common when a desktop, browser, or game is using 1–2 GB of VRAM):

1. Lower the context length or use an FP8 KV cache:
   ```bash
   kaillm serve <model> --max-model-len 32768 --kv-cache-dtype fp8
   ```
2. Reduce the prefill chunk size on 6–12 GB GPUs to cut startup peak memory by ~1.5 GB:
   ```bash
   kaillm serve <model> --max-num-batched-tokens 1024
   ```
3. Or pick a smaller checkpoint with `kaillm deploy --setup` (or check [which model fits](models.md#pick-by-memory)).

### Linux: `unsupported GNU version! gcc versions later than 15 are not supported`

Rolling Linux distributions (Arch, Fedora Rawhide, etc.) may default to GCC 16+, while CUDA 13.0 supports up to GCC 15. Install GCC 14 or 15 and point kaiLLM at it:

```bash
export NVCC_CCBIN=/usr/bin/g++-14 CC=/usr/bin/gcc-14 CXX=/usr/bin/g++-14 CUDAHOSTCXX=/usr/bin/g++-14
kaillm doctor
```

### Windows: `START-HERE.bat` or `install.ps1` asks for a vLLM wheel

On NVIDIA Windows PCs, PyPI does not always host a prebuilt Windows vLLM wheel for every Python/CUDA version. Download a matching native Windows wheel (for example from [`SystemPanic/vllm-windows`](https://github.com/SystemPanic/vllm-windows)) and pass it explicitly:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Deploy --vllm-wheel C:\path\to\vllm-cp312-win_amd64.whl --vllm-no-deps
```

### Windows laptop: Intel Arc 140V shows `128 MB` in Windows Settings

Windows WMI reports only the `128 MB` dedicated stub for Lunar Lake / Intel Arc iGPUs even though the GPU shares 16 GB of fast unified memory. kaiLLM detects this automatically and sizes models against your full shared GPU memory. Make sure your Intel/AMD Vulkan driver is up to date via Windows Update, then run `kaillm doctor`.

### Windows: `cl.exe` or `nvcc.exe` not found (NVIDIA mode)

Only NVIDIA CUDA mode needs these (Windows laptops without NVIDIA do **not** need CUDA Toolkit or Visual Studio). On an NVIDIA Windows PC:
- Install **CUDA Toolkit 13.x** and ensure `CUDA_PATH` is set.
- Install **Visual Studio 2022/2026 Build Tools** with the **"Desktop development with C++"** workload, or run from an **x64 Native Tools Command Prompt for VS**.
- If MSVC is installed in a custom path, set `NVCC_CCBIN=C:\path\to\cl.exe`.

### Mistral 5 Nano takes a few minutes on its very first run

Mistral 5 Nano runs inside an isolated environment using Mistral's vLLM fork. The first time you run `kaillm serve` on a Mistral 5 checkpoint, kaiLLM automatically bootstraps `uv`, sets up the isolated venv, and fetches `params.json` + `tekken.json`. Later launches reuse that environment immediately. See [docs/mistral5.md](mistral5.md).

### I want to switch models or redo one-click setup

Run the setup wizard again with `--setup`:

```bash
# Linux
./setup.sh --setup
# or, if already installed:
kaillm deploy --setup
```

```powershell
# Windows
.\START-HERE.bat --setup
```

### A model isn't accepting tool calls or is outputting `<think>` tags inline

For supported families (Qwen4, Inkling 2 Mini, Muse Glimmer 1.5, Mistral 5, DeepSeek-V4.1, Nanbeige4.3, LFM3), kaiLLM enables matching reasoning and tool-call parsers automatically. For custom Hugging Face GGUFs with custom chat templates, pass `--reasoning-parser` and `--tool-call-parser` explicitly (or `--reasoning-parser none` to turn off thinking separation).

---

Still stuck? Open an issue on [GitHub Issues](https://github.com/the-kaitchup/kaiLLM/issues) and include the output of `kaillm doctor` plus your exact launch command.
