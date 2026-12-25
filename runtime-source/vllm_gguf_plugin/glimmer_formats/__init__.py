# SPDX-License-Identifier: Apache-2.0
"""Extended multi-format dense serving support for Muse-Glimmer-1.5-30B (INT4/FITQ/Basalt-STQ/Honey-E8)."""

from .loader import GlimmerExtModelLoader
from .quant_config import GlimmerExtConfig
from .readers import (
    detect_glimmer_ext_format,
    open_glimmer_ext_source,
    prepare_glimmer_ext_compat_dir,
)

__all__ = [
    "GlimmerExtConfig",
    "GlimmerExtModelLoader",
    "detect_glimmer_ext_format",
    "open_glimmer_ext_source",
    "prepare_glimmer_ext_compat_dir",
]
