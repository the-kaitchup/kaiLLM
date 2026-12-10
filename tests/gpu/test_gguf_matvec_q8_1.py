# SPDX-License-Identifier: Apache-2.0
"""The GGUF matvec op (ops.ggml_mul_mat_vec_a8) on the quantized 2-D tensors of a GGUF, a few per type:
- its output is allocated without a zero fill, so every element must be written by the kernel: the op runs on memory
  that held two different fill values just before, and both results must be the same bits;
- with the input quantized once (ops.ggml_quantize_q8_1) and passed in, the result is the same bits;
- every row of a several-row input gives the bits it gives as a one-row input;
- quantization.linear.share_q8_1: declared inputs give the same bits through _fused_mul_mat_gguf and are quantized
  once; a tensor that was not declared (a copy, or a new tensor after the declared one died) never takes another
  tensor's quantization.
GPU only.

    $PY tests/gpu/test_gguf_matvec_q8_1.py FILE.gguf [PER_TYPE]
"""

from __future__ import annotations

import sys

import numpy as np
import torch


def same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16),
                                                                      b.contiguous().view(torch.int16))


def on_filled_memory(fn, shape, dtype, value):
    """fn() run right after a block of the result's size held `value`: (result, whether it landed on that block)."""
    for _ in range(8):
        t = torch.full(shape, value, dtype=dtype, device="cuda")
        ptr = t.data_ptr()
        del t
        y = fn()
        if y.data_ptr() == ptr:
            return y, True
        del y
    return fn(), False


def main():
    import gguf
    from vllm_gguf_plugin import ops
    from vllm_gguf_plugin.inkling import blackwell
    from vllm_gguf_plugin.quantization import linear
    from vllm_gguf_plugin.quantization.utils import IMATRIX_QUANT_TYPES, MMVQ_QUANT_TYPES
    path = sys.argv[1]
    per_type = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if not ops._cuda_kernel_available("ggml_mul_mat_vec_a8_pre"):
        print("FAIL: this build of the GGUF extension has no ggml_mul_mat_vec_a8_pre")
        return 1
    reader = gguf.GGUFReader(path)
    torch.manual_seed(0)
    seen: dict = {}
    bad = checked = reused = 0
    for t in reader.tensors:
        tt = int(t.tensor_type)
        shape = tuple(reversed([int(x) for x in t.shape]))
        if (len(shape) != 2 or t.tensor_type not in MMVQ_QUANT_TYPES or ".itq." in t.name
                or t.name.startswith("token_embd") or seen.get(tt, 0) >= per_type
                or not ops._cuda_kernel_available("ggml_mul_mat_vec_a8", tt)):
            continue
        seen[tt] = seen.get(tt, 0) + 1
        rows, cols = shape
        w = torch.from_numpy(np.array(t.data, copy=True)).reshape(rows, -1).cuda()
        for T in (1, 2, 3, 6, 8):
            x = (torch.randn(T, cols) * 0.5).cuda().to(torch.bfloat16)
            ref = ops.ggml_mul_mat_vec_a8(w, x, tt, rows)
            plain = lambda: ops.ggml_mul_mat_vec_a8(w, x, tt, rows)              # noqa: E731
            lo, hit_lo = on_filled_memory(plain, (T, rows), torch.bfloat16, 1.0)
            hi, hit_hi = on_filled_memory(plain, (T, rows), torch.bfloat16, -3.0)
            quant = ops.ggml_quantize_q8_1(x)
            pre = ops.ggml_mul_mat_vec_a8(w, x, tt, rows, quant)
            # each row of activations gives what it gives alone (several rows may share a wave's weight decode)
            alone = all(same_bits(ops.ggml_mul_mat_vec_a8(w, x[i:i + 1].contiguous(), tt, rows), ref[i:i + 1])
                        for i in range(T))
            # the linear layer takes the matvec kernels up to a row count that depends on the type and the size
            if t.tensor_type in IMATRIX_QUANT_TYPES:
                matvec = T <= (8 if rows > 5120 else 16)
            else:
                matvec = T <= (2 if rows > 5120 else 6)
                if torch.version.hip and blackwell.is_rocm_rdna(x.device):
                    # AMD RDNA 3: the matvec kernels up to the dequantize + GEMM threshold
                    matvec = matvec or T < linear._RDNA_DEQUANT_MIN_ROWS
            linear.share_q8_1(())
            base = linear._fused_mul_mat_gguf(x, w, tt)
            linear.share_q8_1([x])
            shared = [linear._fused_mul_mat_gguf(x, w, tt) for _ in range(2)]
            entry = linear._Q8_1_SHARED.get(id(x))
            once = (entry is not None and entry[1] is not None) == (matvec and bool(torch.version.hip))
            other = x.clone()
            stranger = linear._shared_q8_1(other) is None
            linear.share_q8_1(())
            cleared = not linear._Q8_1_SHARED
            good = (alone and same_bits(lo, ref) and same_bits(hi, ref) and same_bits(pre, ref)
                    and same_bits(shared[0], base)
                    and same_bits(shared[1], base) and (not matvec or same_bits(base, ref)) and once and stranger
                    and cleared and bool(torch.isfinite(ref.float()).all()))
            checked += 1
            reused += hit_lo and hit_hi
            bad += not good
            if not good or T == 1:
                print(f"{t.name:36s} {t.tensor_type.name:8s} {shape} T={T}: "
                      f"rows as alone {alone}, "
                      f"filled memory {same_bits(lo, ref) and same_bits(hi, ref)} (reused {hit_lo and hit_hi}), "
                      f"quantized once {same_bits(pre, ref)}, shared {same_bits(shared[0], base)} / "
                      f"{same_bits(shared[1], base)} (quantization kept as expected {once}), undeclared copy left "
                      f"alone {stranger}"
                      f"{'' if good else '  BAD'}", flush=True)
        del w
    if checked == 0:
        print("FAIL: no quantized 2-D tensor with a matvec kernel in this file")
        return 1
    if reused < checked // 2:
        print(f"FAIL: the result landed on the filled block in only {reused} of {checked} cases; the fill check "
              f"proves nothing")
        return 1
    print(f"{checked} cases over {len(seen)} types ({reused} on the filled block), {bad} bad")
    print("PASS" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
