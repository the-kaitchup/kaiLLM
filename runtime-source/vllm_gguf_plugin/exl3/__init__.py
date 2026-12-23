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
    prepare_exl3_compat_dir,
    scan_exl3_safetensors,
    unpack_bitfield_signs,
)
from .ngram_trellis import (
    EXL3HostEngramTable,
    EXL3NGramSpec,
    dequantize_exl3_ngram_rows,
    scan_exl3_ngram_file,
)

__all__ = [
    "CODEBOOK_3INST",
    "CODEBOOK_MCG",
    "CODEBOOK_MUL1",
    "EXL3HostEngramTable",
    "EXL3LayerSpec",
    "EXL3ModelIndex",
    "EXL3NGramSpec",
    "dequantize_exl3_ngram_rows",
    "exl3_dequant_cpu",
    "exl3_linear_cpu",
    "inspect_exl3_dir",
    "is_exl3_dir",
    "prepare_exl3_compat_dir",
    "scan_exl3_ngram_file",
    "scan_exl3_safetensors",
    "unpack_bitfield_signs",
]
