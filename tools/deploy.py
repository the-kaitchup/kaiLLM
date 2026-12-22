#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bootstrap wrapper for one-click Windows (START-HERE.bat) and Linux (setup.sh) deployment."""

from __future__ import annotations

from pathlib import Path
import sys

# Avoid CPython 3.12 WMI thread access violation on locked-down Windows hosts (Strata DIAG-WINHOST-0216).
if sys.platform == "win32":
    sys.modules["_wmi"] = None

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from kaillm.deploy import main  # noqa: E402

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        raise SystemExit(1)
