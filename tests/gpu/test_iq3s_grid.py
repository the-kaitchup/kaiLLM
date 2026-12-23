# SPDX-License-Identifier: Apache-2.0
"""IQ3_S in the GGUF CUDA kernels (csrc/gguf: dequantize.cuh, the vecdotq.cuh dot product of MMVQ and MoE-vec) vs
libggml, llama.cpp's CPU reference (`ggml_get_type_traits(GGML_TYPE_IQ3_S)->to_float`), on random IQ3_S blocks:
  1. ggml_dequantize to float32 == libggml's to_float, bit for bit;
  2. ggml_mul_mat_vec_a8 (MMVQ) and ggml_moe_a8_vec (MoE-vec) on integer activations with a +-127 in every 32-value
     block, whose Q8_1 quantization is exact (d = 1, q = x), vs float64 products with libggml's weights: max error
     < 1e-6 of max |reference| (the kernels' FP32 block products and sums);
  3. the same kernels on random normal activations vs float64 (Q8_1 rounding of the activations): < 1e-2 (measured
     5.5e-3 MMVQ, 4.4e-3 MoE-vec on sm_90; the old grid gives 1.8e-2 and 1.4e-2).
The grid these kernels used before (iq3xs_grid, levels 4..62 with scale d * (0.5 + s) / 2) fails all three (7.3% of
the values differ in 1, 2.2e-2 in 2): its level 62 is 4 x 15.5 where libggml's is 4 x 15, so the weights on that
level decode 3.3% too large.
GPU only, < 0.5 GB, seconds.

    KAILLM_HY4_C_GGUF=<_C_gguf build> LIB_GGML=<llama.cpp build>/bin/libggml-base.so timeout 600 $PY tests/gpu/test_iq3s_grid.py
"""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np
import torch

IQ3_S, BLOCK_BYTES = 21, 110          # GGML_TYPE_IQ3_S; block_iq3_s = d (f16) + qs[64] + qh[8] + signs[32] + scales[4]
ROWS, COLS, E, T, K = 1024, 4096, 8, 5, 3


class _TypeTraits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                ("from_float_ref", ctypes.c_void_p)]


def libggml_to_float(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    lib = ctypes.CDLL(os.environ["LIB_GGML"])
    lib.ggml_get_type_traits.restype = ctypes.POINTER(_TypeTraits)
    lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
    tr = lib.ggml_get_type_traits(IQ3_S).contents
    assert tr.type_name == b"iq3_s" and tr.type_size == BLOCK_BYTES and tr.blck_size == 256, tr.type_name
    fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float)
    src = np.ascontiguousarray(raw, dtype=np.uint8)
    out = np.empty((rows, cols), dtype=np.float32)
    fn(src.ctypes.data, out.ctypes.data, rows * cols)
    return out


def random_blocks(n_rows: int, gen: torch.Generator) -> torch.Tensor:
    """Random IQ3_S bytes with a sane scale (f16 d = 0.01 at bytes 0-1 of every block)."""
    nb = COLS // 256
    b = torch.randint(0, 256, (n_rows, nb, BLOCK_BYTES), generator=gen, dtype=torch.uint8)
    b[..., :2] = torch.full((n_rows, nb), 0.01, dtype=torch.float16).view(torch.uint8).reshape(n_rows, nb, 2)
    return b.reshape(n_rows, nb * BLOCK_BYTES)


def exact_q8_inputs(n: int, gen: torch.Generator) -> torch.Tensor:
    """Integers in [-127, 127] with a +-127 in every 32-value block: Q8_1 keeps them exactly (d = 1, q = x)."""
    x = torch.randint(-127, 128, (n, COLS), generator=gen).float()
    x.view(n, COLS // 32, 32)[:, :, 0] = 127.0 * torch.where(torch.rand(n, COLS // 32, generator=gen) < 0.5, -1.0, 1.0)
    return x


def rel(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.double() - want).abs().max() / want.abs().max())


def main() -> int:
    torch.ops.load_library(os.environ["KAILLM_HY4_C_GGUF"])
    gen = torch.Generator().manual_seed(0)
    dev = torch.device("cuda")
    fails = []

    # 1. dequantize, bit for bit
    raw = random_blocks(ROWS, gen)
    want = torch.from_numpy(libggml_to_float(raw.numpy(), ROWS, COLS))
    got = torch.ops._C_gguf.ggml_dequantize(raw.to(dev), IQ3_S, ROWS, COLS, torch.float32).cpu()
    n_diff = int((got != want).sum())
    print(f"dequantize vs libggml: {n_diff} of {want.numel()} values differ")
    if n_diff:
        fails.append("dequantize")

    # 2-3. MMVQ and MoE-vec dot products
    W64 = want.double()
    raw_e = random_blocks(E * ROWS, gen)
    We64 = torch.from_numpy(libggml_to_float(raw_e.numpy(), E * ROWS, COLS)).double().reshape(E, ROWS, COLS)
    ids = torch.randint(0, E, (T, K), generator=gen, dtype=torch.int32)
    for label, x, tol in (("exact Q8_1 inputs", exact_q8_inputs(T, gen), 1e-6),
                          ("random normal inputs", torch.randn(T, COLS, generator=gen), 1e-2)):
        y = torch.ops._C_gguf.ggml_mul_mat_vec_a8(raw.to(dev), x.to(dev), IQ3_S, ROWS).cpu()
        r_mmvq = rel(y, x.double() @ W64.T)
        ye = torch.ops._C_gguf.ggml_moe_a8_vec(x.to(dev), raw_e.reshape(E, ROWS, -1).to(dev), ids.to(dev), K, IQ3_S,
                                               ROWS, T).cpu().reshape(T, K, ROWS)
        ref_e = torch.einsum("tc,tkrc->tkr", x.double(), We64[ids.long()])
        r_moe = rel(ye, ref_e)
        print(f"{label}: MMVQ rel {r_mmvq:.2e}, MoE-vec rel {r_moe:.2e} (bound {tol:g})")
        if not (r_mmvq < tol and r_moe < tol):
            fails.append(label)
    print("FAIL: " + ", ".join(fails) if fails else "PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
