#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
kaillm_source_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $(uname -s) == Linux && ( $(uname -m) == aarch64 || $(uname -m) == arm64 ) ]]; then
  exec python3 "$kaillm_source_dir/tools/install_spark.py" "$@"
fi
# AMD GPUs under ROCm: an RDNA 3 or later GPU in the amdgpu KFD topology (amdkfd also lists CPU nodes, and older
# or integrated GPUs) and no NVIDIA driver loaded. Run with the python3 of the ROCm PyTorch and vLLM environment
# (docs/rocm.md).
rocm_gpu() {
  local properties
  for properties in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [[ -f $properties ]] || continue
    awk '$1 == "gfx_target_version" { g = $2 } $1 == "simd_count" { s = $2 } END { exit !(g >= 110000 && s > 0) }' \
      "$properties" && return 0
  done
  return 1
}
if [[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] && rocm_gpu \
    && [[ ! -e /proc/driver/nvidia/version ]] && ! nvidia-smi -L >/dev/null 2>&1; then
  exec python3 "$kaillm_source_dir/tools/install_rocm.py" "$@"
fi
if [[ -d "$kaillm_source_dir/dist" && -x "$kaillm_source_dir/vendor/uv/uv" ]]; then
  exec bash "$kaillm_source_dir/tools/install_bundle.sh" "$@"
fi
if ! command -v python3 >/dev/null 2>&1; then
  printf '%s\n' 'Python 3 is required to install the kaiLLM checkout. Alternatively, unpack a complete release archive and run its install.sh.' >&2
  exit 1
fi
exec python3 "$kaillm_source_dir/tools/install_checkout.py" "$@"
