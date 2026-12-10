# AMD GPUs with ROCm (RDNA 3)

kaiLLM serves on AMD Radeon RX 7900-series GPUs (`gfx1100`) with ROCm.
It was measured with Qwen4-35B-A3B Chimachima and Inkling 2 Mini Chimachima
on a Radeon RX 7900 XTX 24 GB.
The ROCm target uses vLLM's AMD Qwen4 implementation, kaiLLM's own kernels
compiled for the GPU with `hipcc`, and decode kernels written for RDNA 3. The
NVIDIA-only paths stay off: tensor-core MMA, `cp.async`, programmatic
dependent launch and compact GGUF.

## What it needs

- Linux x86-64 with the `amdgpu` driver and ROCm 7.1 or newer.
  You need `hipcc`, rocBLAS and hipBLASLt, and the GPU must appear under
  `/sys/class/kfd`.
- A CPython 3.12 environment with ROCm PyTorch (tested: 2.14.1+rocm7.2).
- vLLM built in that environment for the GPU, from
  `f3871c3cbf8a608f7ee833ec4c2c5277f77bee41`, the commit the CUDA releases
  pin.
- For Qwen4, a locked-memory limit that covers the Engram table (11 GiB):
  `ulimit -l unlimited`, or a `memlock` line in `/etc/security/limits.d/`.
  Without it the table still loads, but unlocked (see below).

```bash
uv venv --python 3.12 ~/kaillm-rocm && source ~/kaillm-rocm/bin/activate
uv pip install torch==2.14.1+rocm7.2 triton-rocm==3.8.0 --index-url https://download.pytorch.org/whl/rocm7.2
printf 'torch==2.14.1+rocm7.2\ntriton-rocm==3.8.0\n' > rocm-constraints.txt
git clone https://github.com/vllm-project/vllm.git && cd vllm
git checkout f3871c3cbf8a608f7ee833ec4c2c5277f77bee41
uv pip install -r requirements/common.txt -c ../rocm-constraints.txt
uv pip uninstall triton   # PyPI's Triton, pulled in by the common requirements
VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS=6 \
  uv pip install --no-deps --no-build-isolation -e .
```

Notes for Ubuntu's own ROCm packages (`hipcc` 7.1 with LLVM 21):

- Point the build at Ubuntu's layout:
  `ROCM_PATH=/usr HIP_PATH=/usr HIP_CLANG_PATH=/usr/lib/llvm-21/bin HIP_DEVICE_LIB_PATH=/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode`.
- Install `libhipblaslt-dev`.
- Ubuntu doesn't package hipSPARSELt. PyTorch's ROCm wheel ships the library,
  so a small CMake file can point the `roc::hipsparselt` target at it, passed
  with `CMAKE_ARGS="-DCMAKE_PROJECT_INCLUDE_BEFORE=..."`:

  ```cmake
  if(NOT TARGET roc::hipsparselt)
    add_library(roc::hipsparselt SHARED IMPORTED GLOBAL)
    set_target_properties(roc::hipsparselt PROPERTIES IMPORTED_LOCATION
      "<venv>/lib/python3.12/site-packages/torch/lib/libhipsparselt.so")
  endif()
  ```


## Install

Run the installer with that environment active:

```bash
git clone --branch main https://github.com/the-kaitchup/kaiLLM.git
cd kaiLLM
bash install.sh
~/.local/share/kaillm/rocm/bin/kaillm doctor
```

On a machine with an AMD GPU and no NVIDIA GPU, `install.sh` runs
`tools/install_rocm.py`, which follows the DGX Spark installer:

1. It takes the portable Python of the pinned release.
2. It adds vLLM's ROCm extensions from the environment and the checked-out
   runtime sources.
3. It builds the GGUF extension for the GPU with `hipcc`.
4. It writes a receipt of the native files, which the launcher checks before
   every start.

The native kernels (ITQ, experts, Inkling's fused glue, attention and
compensator kernels) are compiled for the GPU on first use and cached under
`~/.cache/vllm_gguf_plugin/hip`. The first start of a model therefore takes a
few minutes longer.

The installer leaves `humming` out: its kernels are CUDA programs, and vLLM's
probe of the package logged a failed import at every start.

## How the port works

- **Kernels.** kaiLLM's CUDA kernel sources compile unchanged.
  `native/kernels/hip/` comes first on the include path: there,
  `<cuda_runtime.h>` and the other CUDA headers resolve to `hip_compat.cuh`,
  which maps the CUDA names onto HIP.
  - The CUDA compute capability reads as 0.0, so every sm_80+/sm_90+ path stays
    off.
  - `__dp4a` is RDNA 3's `v_dot4_i32_iu8`.
  - `<cuda_fp8.h>`: the FP8 E4M3 storage type and CUDA's conversion to it
    (round to nearest even, saturating at 448).
  - `__ldg` for the bfloat16 types, which HIP's own overloads leave out.
  - Two sources carry an AMD branch where they used NVIDIA assembly:
    `inkling_attn_cuda.cu` (a streaming-load hint, a plain load on AMD) and
    `inkling_iq_moe.cu` (the IQ4_NL codebook lookup, the same 16 values
    selected with shifts).
  - `__fmul_rn`, `__fadd_rn` and `__fdiv_rn` keep CUDA's no-FMA rounding.
  - The kernels need 32-lane wavefronts, so gfx11xx and gfx12xx only.
- **No true16.** LLVM 21 (ROCm 7.1) miscompiles gfx11 code that uses 16-bit
  register halves. It writes the high half of a register while a 16-bit load
  into the low half is still in flight, so results are wrong and change from
  run to run. kaiLLM's HIP builds pass
  `-Xclang -target-feature -Xclang -real-true16`.
- **The fused kernels.** `KAILLM_INKLING_BLACKWELL_FAST` is on by default on
  RDNA 3 and later, as on the NVIDIA architectures it was written for. An AMD
  GPU has no tensor cores for the CUDA kernels, so the paths that need
  `mma.sync` stay off. Decode runs on kernels written for RDNA 3
  (`native/kernels/*_rdna.cu`):
  - Inkling's controller (fused norm and int8 quantization, the output for
    1-3 tokens, and prompts above 32 tokens tiled over the tokens with the
    decode arithmetic), the depth mix in one launch, the router top-k,
    combine + conv and the compensator.
  - Decode attention with splits sized for RDNA 3, the gate applied in the
    reduce, and a one-barrier reduce.
  - The ITQ expert GEMV with only the active codebook in LDS, and WMMA
    without LDS staging when few rows go to an expert. Qwen4's experts use
    the same kernels, with a one-wave top-8 router and its hyper-connection
    linears on a Q8_0 GEMV.
  - GGUF matvecs that decode each weight block once for up to 4 vectors and
    take several rows per wave; MoE layers on the int8 dot-product kernels;
    projections of one input fused at load.

  Triton's own GEMMs are different: on RDNA 3 `tl.dot` runs on WMMA, so they
  keep the tiles of a GPU with matrix hardware (with the no-tensor-core
  tiles, reading a 3,000-token Inkling prompt took 6.8 s instead of 2.8 s).
  ITQ prefill uses the exact BF16 Triton GEMM by default.
  `KAILLM_INKLING_BLACKWELL_FAST=0` selects the portable paths, and
  `KAILLM_GGUF_DP4A_DECODE=0` the BF16 MoE decode.
- **Prefix caching for Inkling.** With `--enable-prefix-caching`, the short
  conv's state at a prompt's last cacheable block boundary, and at a prefix
  that requests share, is written inside the step. The scheduler then does
  not end a step at those points. `KAILLM_INKLING_CONV_CHECKPOINTS` (0, 1
  or 2) is 2 by default on ROCm and 0 elsewhere.
- **Speculative decoding.** `--dspark` quantizes the drafter's linears and
  output head for RDNA 3, and by default drafts only while one request runs:
  with more requests, a draft costs more than it saves.
- **Triton kernels that update state in place.** Inkling's short-conv kernels
  shift a history in place. Triton gave the load of the token row and the
  stores to the state different thread layouts and moved values between them
  through shared memory around a barrier. On AMD GPUs a barrier does not
  wait for other threads' pending loads, so a store could overtake the load
  of the value it replaces, and the history came out wrong, differently
  from run to run (most calls with 32 requests). Under ROCm these kernels
  use one thread layout for every tensor, so each element is loaded and
  stored by one thread. A kernel that reads and writes the same buffer
  needs the same care on AMD GPUs.
- **Qwen4.** The runtime patches select vLLM's `qwen4_exp/amd` modules.
  - QSA runs vLLM's Triton sparse attention instead of FlashAttention.
  - The Engram table (10.7 GiB, IQ4_NL) stays in host memory, where the GPU
    reads it directly; it uses no VRAM. On ROCm it is copied into
    exact-size `hipHostMalloc` memory and locked with `mlock`, instead of
    registering the file mapping as on CUDA. ROCm does not pin host memory
    it maps for the GPU: the kernel can still reclaim, swap or migrate the
    pages. Each time it does, the driver suspends all of the process's GPU
    queues until it has revalidated the range. With the registered file
    mapping that was 3 s for three memory compactions and 20 s for one
    burst of memory pressure. Locked, on transparent huge pages (which
    compaction leaves alone), it was 8 ms and 0 ms.
    `vm.compact_unevictable_allowed=0` also keeps compaction off locked
    pages.
- **Environment.** The launcher sets `ROCPROFILER_REGISTER_ENABLED=0`.
  PyTorch's ROCm wheels load rocprofiler-sdk, which intercepts every HIP API
  call. Here it corrupted host memory once long prefills ran alongside
  replayed decode graphs: a second long prompt crashed the engine.
- **One hardware queue.** The launcher sets `GPU_MAX_HW_QUEUES=1`. At HIP's
  default of 4, a decode step used two hardware queues that wait on each
  other. The GPU has 4 compute pipes with 2 queue slots each for
  applications, and the firmware scheduler (MES) chooses the slots. When it
  put both queues on one pipe, the pipe time-sliced between them and decode
  ran at 39.7 instead of 64.8 tokens/s. That happened at random, after a
  restart, after a queue suspension, or with other GPU programs on the
  card. With one queue, decode was 64.7-64.9 tokens/s in every layout
  tried. Prefill and single-request decode are unchanged; 4 parallel
  requests are about 1.5 % slower (125 instead of 127 tokens/s), and
  outputs are identical.

## Results

Radeon RX 7900 XTX 24 GB, set below stock: a 272 W power limit (the board's
default is 303 W) and the core clock capped at 2,000 MHz. Host: Ryzen 5 3600,
32 GB DDR4, Ubuntu 26.04, ROCm 7.2 PyTorch. One GPU, a fresh installation.
Every server ran
`kaillm serve MODEL --max-num-seqs 4 --enable-prefix-caching --kv-cache-memory-bytes 2147483648`.
Decode rates come from raw completions at temperature 1.0 with fixed seeds:
tokens 40-340 of each answer over their time. Prompt times run to the first
token, for prompts the cache has not seen.

| Cell | Inkling 2 Mini `Q2_K_XS` | Qwen4-35B-A3B `IQ2_XS` (5 Dec upload) | Qwen4-35B-A3B `IQ2_XS` (7 Dec upload) |
|---|---:|---:|---:|
| Decode, 1 request | 96.7 tok/s | 103.3 tok/s | 95.7 tok/s |
| Decode, 4 requests | 222.8 tok/s | 244.5 tok/s | 230.9 tok/s |
| Prompts of four sizes (below), to the first token | 0.15 / 0.22 / 0.51 / 1.02 s | 0.11 / 0.20 / 0.49 / 0.88 s | 0.11 / 0.20 / 0.50 / 0.89 s |
| VRAM in use after start / at the end | 10.4 / 14.1 GiB | 13.0 / 14.8 GiB | 13.9 / 15.7 GiB |

The prompts are the same texts: 71 / 471 / 1,512 / 2,997 tokens for
Inkling and 77 / 421 / 1,314 / 2,586 for Qwen4.
Both Qwen4 files are Chimachima kaiPTQ, served with `--ple` and the
10.7 GiB `IQ4_NL` Engram table in host memory.

- **Speculative decoding.** Inkling with `--dspark` and one draft token:
  long answers at 97.4 tok/s and short ones at 106.6, against 97.2 and
  101.9 without drafts. With 4 requests it decodes at 210.4 tok/s, because
  drafting stops above one request. Two draft tokens are no faster.
- **Outputs.** Two fresh installations give bit-identical outputs for
  both models with the same Triton cache. Two of Qwen4's GDN prefill
  kernels are autotuned by Triton; when another cache holds other winners,
  Qwen4's rounding moves (a mean next-token KL of about 2e-3), but its
  speed does not. Requests that join and leave mid-answer, compared with the
  same requests alone, differ by a mean next-token KL of 1.1e-3 (Inkling)
  and 3.9e-3 (Qwen4). For Inkling, continuations from the prefix cache
  follow the fresh ones on 549-, 1,160- and 1,721-token prompts, with a
  mean KL of 2.0e-3, 3.0e-3 and 2.9e-4.
- **Start-up.** Inkling `Q2_K_XS`: config under 1 s, model load 14.3 s,
  ready with one draft token in 43 s on a warm start.
- **Tests.** `tests/gpu`: all pass (`test_hy4_moe_kernel` needs a Hy4
  GGUF). Unit tests: all pass but
  `test_evict_gguf_reader_pages_madvise_reclaims_rss`, which fails the same
  way on main on this machine.
- **Not measured.** Quality benchmarks with the RDNA 3 kernels; `Q1_0_XS`,
  `Q1_0_S` and the larger files.

### Qwen4-35B-A3B Dondon

`Qwen4-35B-A3B-dondon-GGUF` `IQ2_XS` (8 Dec upload; standard GGUF experts:
`IQ2_XXS`, `IQ1_M`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`), the same server settings
and the same Engram table: decode 80.7 tok/s for one request and 220.3 for
four. Its prompts take longer than the Chimachima files': 0.77 / 0.76 /
1.53 / 2.32 s to the first token for the four prompt sizes. VRAM in use
13.9 GiB after the start, 15.8 GiB at the end.
