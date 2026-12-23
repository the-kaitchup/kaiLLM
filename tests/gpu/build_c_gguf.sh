#!/usr/bin/env bash
# Build kaiLLM's GGUF CUDA extension (vllm_gguf_plugin/csrc: GGML MMVQ / MMQ / MoE kernels) against a kaiLLM runtime's
# torch, for this GPU's architecture; the dev plugin's setup.py recipe.  The rc5 runtime payload does not ship it.
#   bash tests/gpu/build_c_gguf.sh <runtime venv python> <output dir>     (CPU only; ~20 s for one architecture)
# Set TORCH_CUDA_ARCH_LIST (e.g. 10.0, 10.3, 12.0, 12.1) for GPU-free builds across x86_64 and aarch64.
# Use: KAILLM_HY4_C_GGUF=<output dir>/vllm_gguf_plugin/_C_gguf.abi3.so with tests/gpu/hy4_env.sh.
set -eu
PY=${1:?usage: build_c_gguf.sh <python> <outdir>}; OUT=${2:?usage: build_c_gguf.sh <python> <outdir>}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SP=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
if [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then
  export CUDA_HOME
elif [ -x "$SP/nvidia/cu13/bin/nvcc" ]; then
  export CUDA_HOME=$SP/nvidia/cu13
elif [ -x /usr/local/cuda/bin/nvcc ]; then
  export CUDA_HOME=/usr/local/cuda
fi
export PATH=$(dirname "$PY"):$PATH
if [ -n "${CUDA_HOME:-}" ]; then
  export PATH=$CUDA_HOME/bin:$PATH
  HOST_ARCH=$(uname -m)
  case "$HOST_ARCH" in
    arm64) HOST_ARCH=aarch64 ;;
    amd64) HOST_ARCH=x86_64 ;;
  esac
  for libdir in \
    "$CUDA_HOME/lib" \
    "$CUDA_HOME/lib64" \
    "$CUDA_HOME/targets/${HOST_ARCH}-linux/lib" \
    "$CUDA_HOME/targets/sbsa-linux/lib"; do
    if [ -d "$libdir" ]; then
      export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
  done
fi
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}
export MAX_JOBS=${MAX_JOBS:-4}
# Verify minimum nvcc version for Blackwell targets (SM10x >= 12.9, SM12x >= 13.0) before launching setup.py.
if [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then
  NVCC_BIN="$CUDA_HOME/bin/nvcc"
else
  NVCC_BIN=$(command -v nvcc || true)
fi
[ -n "$NVCC_BIN" ] || { echo "build_c_gguf.sh: nvcc not found (set CUDA_HOME)" >&2; exit 1; }
REQ_NUM=0
REQ_LABEL=""
case ";$TORCH_CUDA_ARCH_LIST;" in
  *12.0*|*12.1*) REQ_NUM=1300; REQ_LABEL="13.0" ;;
  *10.0*|*10.3*) REQ_NUM=1209; REQ_LABEL="12.9" ;;
esac
NVCC_RC=0
NVCC_OUT=$("$NVCC_BIN" --version 2>&1) || NVCC_RC=$?
NVCC_VER=$(printf '%s\n' "$NVCC_OUT" | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | tail -1)
if [ "$REQ_NUM" -gt 0 ]; then
  if [ "$NVCC_RC" -ne 0 ] || [ -z "$NVCC_VER" ]; then
    echo "build_c_gguf.sh: TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST requires nvcc >= $REQ_LABEL, but could not parse version from $NVCC_BIN (rc=$NVCC_RC)" >&2
    exit 1
  fi
  NVCC_MAJ=${NVCC_VER%%.*}
  NVCC_MIN=${NVCC_VER#*.}
  NVCC_NUM=$((10#$NVCC_MAJ * 100 + 10#$NVCC_MIN))
  if [ "$NVCC_NUM" -lt "$REQ_NUM" ]; then
    echo "build_c_gguf.sh: TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST requires nvcc >= $REQ_LABEL (found $NVCC_VER at $NVCC_BIN)" >&2
    exit 1
  fi
fi
if [ "${BUILD_C_GGUF_DRY_RUN:-0}" = "1" ]; then
  printf 'CUDA_HOME=%s\nNVCC=%s\nNVCC_VER=%s\nTORCH_CUDA_ARCH_LIST=%s\nMAX_JOBS=%s\nLD_LIBRARY_PATH=%s\n' \
    "${CUDA_HOME:-}" "$NVCC_BIN" "$NVCC_VER" "$TORCH_CUDA_ARCH_LIST" "$MAX_JOBS" "${LD_LIBRARY_PATH:-}"
  exit 0
fi
rm -rf "$OUT"; mkdir -p "$OUT/vllm_gguf_plugin"
cp -r "$ROOT/runtime-source/vllm_gguf_plugin/csrc" "$OUT/vllm_gguf_plugin/"
cat > "$OUT/setup.py" <<'PY'
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
setup(name="c_gguf", ext_modules=[CUDAExtension(
    name="vllm_gguf_plugin._C_gguf",
    sources=["vllm_gguf_plugin/csrc/torch_bindings.cpp", "vllm_gguf_plugin/csrc/gguf/gguf_kernel.cu"],
    include_dirs=["vllm_gguf_plugin/csrc", "vllm_gguf_plugin/csrc/gguf"], py_limited_api=True,
    extra_compile_args={"cxx": ["-O3", "-std=c++17"],
                        "nvcc": ["-O3", "-std=c++17", "--use_fast_math", "-DUSE_CUDA"]})],
    cmdclass={"build_ext": BuildExtension})
PY
cd "$OUT" && "$PY" setup.py build_ext --inplace > build.log 2>&1
ls "$OUT"/vllm_gguf_plugin/_C_gguf*.so
