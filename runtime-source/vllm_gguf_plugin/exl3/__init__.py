# SPDX-License-Identifier: Apache-2.0
"""Native EXL3 (ExLlamaV3 / QTIP trellis) quantization support for kaiLLM."""

from .format import (
    EXL3LayerSpec,
    EXL3ModelIndex,
    CODEBOOK_3INST,
    CODEBOOK_MCG,
    CODEBOOK_MUL1,
    exl3_dequant_cpu,
    exl3_linear_cpu,
    inspect_exl3_dir,
    is_exl3_dir,
    scan_exl3_safetensors,
    unpack_bitfield_signs,
)

__all__ = [
    "CODEBOOK_3INST",
    "CODEBOOK_MCG",
    "CODEBOOK_MUL1",
    "EXL3LayerSpec",
    "EXL3ModelIndex",
    "exl3_dequant_cpu",
    "exl3_linear_cpu",
    "inspect_exl3_dir",
    "is_exl3_dir",
    "scan_exl3_safetensors",
    "unpack_bitfield_signs",
]
