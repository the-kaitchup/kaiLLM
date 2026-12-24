# Native Windows Support for kaiLLM

This document describes how to install, build, and run **kaiLLM** natively on **Windows 10/11 (x86-64)** without WSL2 across **two modes**:

1. **Zero-CUDA Laptop / iGPU Mode (Intel Arc / Lunar Lake / AMD Radeon / CPU-only):** Automatically detected when no NVIDIA GPU is present. Installs lightweight pure-Python dependencies + the official prebuilt `ggml-org/llama.cpp` Windows Vulkan binary (`llama-server.exe`, ~31 MB, with automatic AVX2 CPU fallback) — **no NVIDIA GPU, no 3 GB CUDA PyTorch, no CUDA Toolkit, and no MSVC Build Tools required**.
2. **NVIDIA CUDA Mode (Turing `sm_75`, Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120`):** Uses PyTorch CUDA 13 + native Windows vLLM wheel + kaiLLM's CUDA/Triton kernels.

---

## 1. Prerequisites

### Option A — Windows 10/11 Laptop without NVIDIA GPU (Intel Arc 140V, AMD Radeon, Intel Iris/UHD, CPU)

1. **Windows 10 / 11 (64-bit x86-64)** with current Intel/AMD Vulkan graphics drivers (Windows Update drivers work out of the box on Intel Core Ultra / Lunar Lake).
2. **Python 3.10–3.13 (64-bit)** — installed automatically per-user by `START-HERE.bat` if missing.
3. That's it! No CUDA Toolkit, no Visual Studio Build Tools, and no WSL2 needed.

```powershell
# One-click interactive setup & launch (double-click START-HERE.bat or run):
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Deploy

# Or install CLI first, inspect detected Intel Arc / AMD Vulkan GPU, then deploy/serve:
powershell -ExecutionPolicy Bypass -File .\install.ps1
kaillm doctor
kaillm deploy
kaillm serve kaitchup/Inkling-2-Mini-dondon-GGUF:Inkling-2-Mini-dondon-Q3_K_S.gguf
```

> **Note:** On Intel Arc / AMD Vulkan / CPU laptops, kaiLLM serves standard GGUF checkpoints (Dondon GGUF, Unsloth GGUF, and any Hugging Face `.gguf` repo) with automatic `-ngl`, hybrid `--n-cpu-moe` CPU-RAM spill, `q8_0` KV cache, and Windows 11 Lunar Lake `128 MB` WMI iGPU memory correction (`Intel Arc 140V (16GB)`). CUDA-only Chimachima ITQ/YAQA, Humming, and EXL3 formats require an NVIDIA GPU and are automatically filtered out by `kaillm deploy`.

### Option B — NVIDIA CUDA GPU

1. **Windows 10 / 11 (64-bit x86-64)** with an NVIDIA GPU (Turing `sm_75`, Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120`).
2. **NVIDIA Game Ready or Studio Driver** supporting CUDA 13.0+.
3. **CUDA Toolkit 13.x for Windows** (`nvcc.exe`, `cudart64_13.dll`, `cudart.lib`), with `CUDA_PATH` or `CUDA_HOME` set.
4. **Visual Studio 2022 or 2026 Build Tools** with the **"Desktop development with C++"** workload (`cl.exe`, Windows SDK) — required for JIT-compiling kaiLLM's CUDA kernels (`.dll`) and optional `_C_gguf.pyd` extension.
5. **Python 3.12** (64-bit) and optionally [`uv`](https://docs.astral.sh/uv/).
6. **Native Windows vLLM wheel** (for example from [`SystemPanic/vllm-windows`](https://github.com/SystemPanic/vllm-windows) matching Python 3.12 + PyTorch CUDA 13).

---

## 2. One-Click Deployment & Manual Installation

### One-Click (Recommended)

Double-click **`START-HERE.bat`** in File Explorer (or run from PowerShell):

```powershell
.\START-HERE.bat
# Or preview GPU recommendations and planned command without modifying disk:
.\START-HERE.bat --check
# Or via install.ps1:
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Deploy
```

`START-HERE.bat` automatically installs 64-bit Python 3.12 (per-user via `winget` / `python.org`, no admin needed) if missing, detects your NVIDIA GPU and VRAM, recommends models in **Chimachima → Dondon → Public** order sized for **262k context** (or max below 262k), supports custom Hugging Face GGUF repositories (`--repo owner/repo [--gguf Q4_K_M]`, including native Gemma 4 E2B/E4B/26B-A4B/31B GGUFs), offers **Auto-tune** (checked by default, with a multi-hour time warning) and **Consensus** (checked by default, auto-adjusted `N`), downloads all model shards, writes a double-clickable `run-kaillm.bat`, and launches the server. Pass `--vllm-wheel C:\path\to\vllm-cp312-win_amd64.whl` if PyPI lacks a prebuilt Windows vLLM wheel for your Python/CUDA version.

### Manual PowerShell Installation

Run from a PowerShell terminal (or an **x64 Native Tools Command Prompt for VS** so `cl.exe` is on `PATH`):

```powershell
# Preview the installation plan and detected toolchain (nvcc.exe, cl.exe, nvidia-smi):
powershell -ExecutionPolicy Bypass -File .\install.ps1 --dry-run

# Install using a local native Windows vLLM wheel:
powershell -ExecutionPolicy Bypass -File .\install.ps1 --vllm-wheel C:\path\to\vllm-cp312-win_amd64.whl --vllm-no-deps

# Or install from a Windows wheel index:
powershell -ExecutionPolicy Bypass -File .\install.ps1 --vllm-index https://your-windows-wheel-index/simple
```

The installer:
1. Creates an isolated virtual environment under `%LOCALAPPDATA%\kaillm\venv`.
2. Installs PyTorch CUDA 13.0 Windows wheels (`requirements-torch.txt`) and Windows-filtered runtime dependencies (`requirements-windows.txt`, substituting `triton-windows` and omitting Linux-only `uvloop`, `nccl`, `nvshmem`, `cufile`).
3. Overlays `runtime-source/` (`vllm_gguf_plugin`, `deployment`, `gguf-reader`) into the environment.
4. Writes a managed `%LOCALAPPDATA%\kaillm\bin\kaillm.cmd` wrapper.
5. Builds `_C_gguf.pyd` on Turing/Ampere GPUs if `nvcc.exe` and `cl.exe` are available (otherwise cleanly falls back to Triton kernels).
6. Runs `kaillm doctor` to verify GPU detection and toolchain configuration.

---

## 3. Usage

```powershell
# Inspect installation, GPU compute capability, nvcc.exe, and MSVC cl.exe:
kaillm doctor

# Dry-run launch configuration without starting the server:
kaillm serve C:\models\Qwen4-35B-A3B-dondon-IQ2_XXS.gguf --dry-run

# Start an OpenAI-compatible server:
kaillm serve C:\models\Qwen4-35B-A3B-dondon-IQ2_XXS.gguf ^
  --ple C:\models\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file ^
  --max-model-len 32768 --port 8000
```

### Useful Windows Environment Variables

| Variable | Purpose |
|---|---|
| `CUDA_PATH` / `CUDA_HOME` | Path to CUDA Toolkit 13.x root (e.g. `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0`) |
| `NVCC_CCBIN` | Explicit path to MSVC `cl.exe` if not on `PATH` and not auto-discovered via `vswhere.exe` |
| `KAILLM_CUDA_CAPABILITY` | Override compute capability (e.g. `8.6`, `12.0`) for GPU-less builds |
| `XDG_CACHE_HOME` | Override JIT kernel cache location (defaults to `%LOCALAPPDATA%\kaillm\cache`) |

---

## 4. What Changed Under the Hood

- **Cross-platform OS layer (`kaillm/_platform.py`, `vllm_gguf_plugin/native/platform_compat.py`):**
  - Replaces `os.execve` with `subprocess.run` on Windows so Ctrl+C, exit codes, and console I/O behave cleanly.
  - Replaces `fcntl.flock` with `msvcrt.locking` on Windows.
  - Uses `nvcuda.dll` / `cudart64_*.dll` instead of `libcuda.so.1` / `libcudart.so.*`.
  - Uses `GlobalMemoryStatusEx` instead of `/proc/meminfo` for Qwen4 Engram RAM auto-sizing.
  - Registers CUDA and library directories via `os.add_dll_directory()` before `ctypes.CDLL()` across all 45 native kernel loaders.
  - Fixes hardcoded `:` `PATH` separators to `os.pathsep`.
  - Replaces `os.killpg` / `start_new_session` in `cpu_fit.py` with `CREATE_NEW_PROCESS_GROUP` + `taskkill /F /T`.
- **CUDA & C++ JIT Compilation (`yaqa_cuda.py`, `cuda_toolchain.py`, `gguf_extension.py`, `cuda_host_compiler.py`, `expert_offload.py`):**
  - Discovers `nvcc.exe` and MSVC `cl.exe` (via `PATH` or `vswhere.exe`).
  - Stages `.cu` sources on Windows with `__declspec(dllexport)` on every `extern "C"` API (preserving exact Linux SHA-256 hashes of all frozen `.cu` files).
  - Builds `.dll` with `-Xcompiler=/MD,/O2,/EHsc` and `-L<cuda_lib_x64> -lcudart` (instead of `-fPIC` / `-rpath`), and skips the Linux glibc-2.43 `rsqrtf` header patch on MSVC.
  - Ports `inkling_offload_cuda.cu` from `<dlfcn.h>` to `<windows.h>` (`GetModuleHandleA` / `LoadLibraryA` / `GetProcAddress`) + `cl.exe /LD /arch:AVX2`.
  - Builds `_C_gguf.pyd` with MSVC flags `/O2 /std:c++17`.
- **Linux Zero-Regression Guarantee:** All Linux paths (`os.execve`, `fcntl.flock`, `libcuda.so.1`, `.so`, `-fPIC`, glibc header probe, frozen `.cu` hashes) remain untouched.

---

## 5. Verification Matrix (Verified vs. Requires Physical Windows GPU Host)

| Component | Status | Notes |
|---|---|---|
| Cross-platform Python modules (zero unguarded POSIX imports) | **Verified** | Automated AST scan + mocked `win32` unit suite (`tests/test_windows_compat.py`) |
| `kaillm doctor`, `kaillm serve --dry-run`, `cli.py`, `deployment/serve.py` | **Verified** | Tested on Linux + mocked Windows (`win32`, `os.pathsep`, `subprocess.run`) |
| `nvcc.exe` / `cl.exe` / `vswhere.exe` discovery & Windows `nvcc --shared` command generation | **Verified** | Unit-tested in `tests/test_windows_compat.py` |
| Automatic `__declspec(dllexport)` staging across all 54 `extern "C"` C++/CUDA files | **Verified** | Verified on all 54 repo `.cu`/`.cpp` files; frozen Linux `.cu` SHA-256 unchanged |
| `inkling_offload_cuda.cu` cross-platform bridge (`<dlfcn.h>` / `<windows.h>`) | **Linux compiled; Windows MSVC unverified** | Compiled & symbol-checked with `g++` on Linux; MSVC `cl.exe` compile needs Windows host |
| End-to-end `nvcc.exe` + MSVC `cl.exe` DLL compilation & `_C_gguf.pyd` build | **Unverified (needs Windows GPU host)** | Requires physical Windows x64 + CUDA 13 + VS Build Tools |
| Live `vllm-windows` + `triton-windows` server inference & CUDA graph replay | **Unverified (needs Windows GPU host)** | Depends on upstream Windows vLLM wheel ABI + WDDM/TCC driver behavior |
| Linux regression suite | **Verified** | All existing Linux unit tests pass with zero regressions |

### Known Windows-Specific Limitations
- **Canonical tmpfs CPU cache (`VLLM_GGUF_YAQA_PREFILL_CPU_CACHE=ram-bf16-v1`)**: Disabled by default (`none`); explicitly enabling it raises a clear error on Windows because it requires Linux `/dev/shm` tmpfs.
- **Multi-GPU Tensor/Pipeline Parallelism (`--tensor-parallel-size > 1` / `--pipeline-parallel-size > 1`)**: Requires NCCL (Linux-only); single-GPU (`TP=1`, `PP=1`) is supported on Windows.
- **Arch-matched FlashInfer JIT cache wheels (`kaillm/flashinfer_cache.py`)**: Published by FlashInfer for Linux `manylinux_2_28` only; skipped cleanly on Windows.
- **Native Linux prebuilt release bundle (`install_native_runtime.py` / `patchelf` / `ld-linux`)**: Not used on Windows; `install.ps1` uses a standard Python 3.12 venv + native Windows wheels.
- **WDDM vs. TCC CUDA Graph overhead**: On consumer GeForce GPUs under Windows WDDM, kernel launch overhead can be higher than Linux; CUDA Graph capture (`FULL_DECODE_ONLY` / `FULL`) mitigates most decode overhead.
