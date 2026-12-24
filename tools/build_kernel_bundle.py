#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CLI wrapper to build, inspect, and hydrate arch-tagged kaiLLM native kernel release bundles."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kaillm.kernel_bundle import main


if __name__ == "__main__":
    raise SystemExit(main())
