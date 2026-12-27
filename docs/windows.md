# kaiLLM on Windows

Run kaiLLM natively on **Windows 10 / 11 (64-bit x86-64)** — no WSL2 required. Back to the [README](../README.md#install).

## Quick start

| Your Windows PC | What you need | How to start |
| --- | --- | --- |
| **Laptop without NVIDIA** *(Intel Arc 140V, AMD Radeon, Intel Iris/UHD, CPU)* | Nothing extra — drivers from Windows Update are enough | Double-click **`START-HERE.bat`** ([steps below](#windows-laptops-without-an-nvidia-gpu)) |
| **PC with NVIDIA GPU** *(GTX 16 / RTX 20 / 30 / 40 / 50)* | NVIDIA CUDA 13 driver, CUDA Toolkit 13, VS Build Tools (C++), native Windows vLLM wheel | Double-click **`START-HERE.bat`** ([steps below](#windows-pc-with-an-nvidia-gpu)) |

Requires 64-bit **Python 3.10+** (**3.12 recommended**): install once via `winget install Python.Python.3.12` or [python.org/downloads/windows/](https://www.python.org/downloads/windows/) (check *"Add python.exe to PATH"*), then double-click **`START-HERE.bat`**.

---

## Windows laptops without an NVIDIA GPU

If you have an **Intel Core Ultra / Arc 140V**, **AMD Radeon**, **Intel Iris/UHD**, or **CPU-only** Windows laptop, kaiLLM detects it automatically and switches to **Zero-CUDA mode**:

- Installs lightweight pure-Python dependencies plus the official prebuilt Windows Vulkan binary (`llama-server.exe`, ~31 MB, with automatic AVX2 CPU fallback).
- **No NVIDIA GPU, no 3 GB CUDA PyTorch download, no CUDA Toolkit, and no Visual Studio Build Tools needed.**
- Automatically handles Windows 11 Lunar Lake's `128 MB` WMI reporting quirk so `Intel Arc 140V (16GB)` uses its full shared GPU memory, and spills excess MoE layers cleanly to system RAM when needed.

### Steps

1. Make sure your Intel or AMD graphics driver is up to date (Windows Update drivers work out of the box).
2. Double-click **`START-HERE.bat`** in File Explorer, or run in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Deploy
```

Or install the CLI first and pick a model manually:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
kaillm doctor
kaillm deploy
kaillm serve kaitchup/Inkling-2-Mini-dondon-GGUF:Inkling-2-Mini-dondon-Q3_K_S.gguf
```

> **Model note:** Zero-CUDA laptop mode runs standard **GGUF** checkpoints (Dondon, Unsloth, `ggml-org`, and any Hugging Face `.gguf` repo). CUDA-only Chimachima `kaiPTQ`, Humming, and EXL3 formats require an NVIDIA GPU and are automatically filtered out by `kaillm deploy`.

---

## Windows PC with an NVIDIA GPU

### Prerequisites

1. **NVIDIA Game Ready or Studio Driver** supporting CUDA 13.0+.
2. **CUDA Toolkit 13.x for Windows** (with `CUDA_PATH` or `CUDA_HOME` set).
3. **Visual Studio 2022 or 2026 Build Tools** with the **"Desktop development with C++"** workload (used to compile kaiLLM's CUDA kernels).
4. **Native Windows vLLM wheel** matching Python 3.12 + PyTorch CUDA 13 (for example from [`SystemPanic/vllm-windows`](https://github.com/SystemPanic/vllm-windows)).

### One-click setup (recommended)

Double-click **`START-HERE.bat`** or run from PowerShell:

```powershell
# Interactive setup & launch
.\START-HERE.bat

# Preview recommendations without downloading anything
.\START-HERE.bat --check

# Pass a local Windows vLLM wheel explicitly if needed
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Deploy --vllm-wheel C:\path\to\vllm-cp312-win_amd64.whl --vllm-no-deps
```

`START-HERE.bat` detects your NVIDIA GPU and VRAM, recommends the best fitting checkpoint (Chimachima → Dondon → Public, or any custom Hugging Face `--repo`), lets you toggle **Auto-tune** and **Consensus decoding**, downloads all model files, writes a double-clickable **`run-kaillm.bat`**, and starts your local server at `http://127.0.0.1:8000/v1`.

### Manual PowerShell install

Run from PowerShell (or an **x64 Native Tools Command Prompt for VS** so `cl.exe` is on `PATH`):

```powershell
# Preview detected toolchain (nvcc.exe, cl.exe, nvidia-smi)
powershell -ExecutionPolicy Bypass -File .\install.ps1 --dry-run

# Install using a local native Windows vLLM wheel
powershell -ExecutionPolicy Bypass -File .\install.ps1 --vllm-wheel C:\path\to\vllm-cp312-win_amd64.whl --vllm-no-deps

# Or install from a Windows wheel index
powershell -ExecutionPolicy Bypass -File .\install.ps1 --vllm-index https://your-windows-wheel-index/simple
```

This creates an isolated environment under `%LOCALAPPDATA%\kaillm\venv`, writes `%LOCALAPPDATA%\kaillm\bin\kaillm.cmd`, builds optional CUDA extensions on Turing/Ampere GPUs when `nvcc.exe` + `cl.exe` are present, and runs `kaillm doctor`.

---

## Everyday usage

```powershell
# Check detected hardware and toolchain
kaillm doctor

# Preview launch command without starting
kaillm serve C:\models\Qwen4-35B-A3B-dondon-IQ2_XXS.gguf --dry-run

# Start an OpenAI-compatible server
kaillm serve C:\models\Qwen4-35B-A3B-dondon-IQ2_XXS.gguf ^
  --ple C:\models\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file ^
  --max-model-len 32768 --port 8000
```

### Helpful environment variables

| Variable | When to set it |
| --- | --- |
| `CUDA_PATH` / `CUDA_HOME` | Point to CUDA Toolkit 13.x root (e.g. `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0`) |
| `NVCC_CCBIN` | Explicit path to MSVC `cl.exe` if not auto-discovered via `PATH` or `vswhere.exe` |
| `KAILLM_CUDA_CAPABILITY` | Override compute capability (e.g. `8.6`, `12.0`) for GPU-less builds |
| `XDG_CACHE_HOME` | Change kernel cache folder (defaults to `%LOCALAPPDATA%\kaillm\cache`) |

---

## Known Windows limitations

- **Single-GPU only:** Multi-GPU parallelism (`--tensor-parallel-size > 1` / `--pipeline-parallel-size > 1`) requires NCCL (Linux-only).
- **Linux-only caches skipped automatically:** `/dev/shm` tmpfs prefill caches and Linux FlashInfer JIT cache wheels are skipped cleanly on Windows.
- **WDDM driver overhead:** On consumer NVIDIA cards under Windows WDDM, kernel launch overhead can be slightly higher than Linux; CUDA graph capture mitigates most decode overhead.

---

<details>
<summary><b>Technical details &amp; verification status (for developers)</b></summary>

### Cross-platform OS &amp; compiler layer
- **OS compatibility (`kaillm/_platform.py`, `vllm_gguf_plugin/native/platform_compat.py`):** Uses `subprocess.run` (clean Ctrl+C), `msvcrt.locking`, `nvcuda.dll` / `cudart64_*.dll`, `GlobalMemoryStatusEx` (Engram RAM sizing), `os.add_dll_directory()` across all 45 native kernel loaders, `os.pathsep`, and `CREATE_NEW_PROCESS_GROUP` + `taskkill /F /T`.
- **JIT compilation (`yaqa_cuda.py`, `cuda_toolchain.py`, `gguf_extension.py`, `cuda_host_compiler.py`, `expert_offload.py`):** Auto-discovers `nvcc.exe` and `cl.exe` (`vswhere.exe`), stages `.cu` sources with `__declspec(dllexport)` without modifying frozen Linux `.cu` SHA-256 hashes, builds `.dll` with `-Xcompiler=/MD,/O2,/EHsc`, and ports `inkling_offload_cuda.cu` to `<windows.h>` + `cl.exe /LD /arch:AVX2`.

### Verification matrix

| Component | Status | Notes |
| --- | --- | --- |
| Zero-CUDA laptop detection, WMI Lunar Lake `128 MB` fix & Vulkan `llama-server.exe` launcher | **Unit-tested** | Mocked `win32` & Vulkan unit suite |
| Cross-platform Python modules, `kaillm doctor`, `serve --dry-run`, `nvcc.exe`/`cl.exe` discovery & `__declspec(dllexport)` staging | **Verified** | AST scan + mocked `win32` suite (`tests/test_windows_compat.py`) |
| Native MSVC DLL compilation, `_C_gguf.pyd` build & live `vllm-windows` CUDA replay | **Needs physical Windows NVIDIA host** | Depends on upstream Windows vLLM wheel ABI + WDDM driver |
| Linux zero-regression suite | **Verified** | All Linux unit tests pass unchanged |

</details>
