#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# kaiLLM One-Click Linux Deployment.
# First run: detects your GPU, recommends the best Chimachima/Dondon/Public model maximizing VRAM
# at up to 262k context, installs kaiLLM, downloads the model, optionally auto-tunes, and starts
# the local OpenAI-compatible server with auto-adjusted Consensus decoding.
# Later runs: jumps straight into starting your saved model (pass --setup to reconfigure).
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

find_python() {
  for cand in python3 python3.12 python3.11 python3.10; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
        printf '%s\n' "$cand"
        return 0
      fi
    fi
  done
  return 1
}

PY=""
if ! PY=$(find_python); then
  printf '%s\n' "Python 3.9+ is required for kaiLLM one-click setup." >&2
  if command -v apt-get >/dev/null 2>&1; then
    printf '%s\n' "Install it with: sudo apt-get update && sudo apt-get install -y python3" >&2
  elif command -v dnf >/dev/null 2>&1; then
    printf '%s\n' "Install it with: sudo dnf install -y python3" >&2
  elif command -v pacman >/dev/null 2>&1; then
    printf '%s\n' "Install it with: sudo pacman -S python" >&2
  fi
  exit 1
fi

export PYTHONUTF8=1
exec "$PY" "$SCRIPT_DIR/tools/deploy.py" "$@"
