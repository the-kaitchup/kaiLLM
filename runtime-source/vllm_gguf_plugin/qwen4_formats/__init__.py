# SPDX-License-Identifier: Apache-2.0
"""Multi-format extended loaders for Qwen4-35B-A3B (`qwen4_fitq`, `qwen4_sushi_stq`, `qwen4_basalt_stq`)."""

from .loader import (
    Qwen4ExtModelLoader,
    detect_qwen4_ext_format,
    prepare_qwen4_ext_compat_dir,
)

__all__ = [
    "Qwen4ExtModelLoader",
    "detect_qwen4_ext_format",
    "prepare_qwen4_ext_compat_dir",
]
