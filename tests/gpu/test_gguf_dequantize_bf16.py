# SPDX-License-Identifier: Apache-2.0
"""The GGUF dequantization kernels in BF16 (ops.ggml_dequantize(..., torch.bfloat16)), which the linear layer uses
when it multiplies a dequantized weight by a GEMM (prompts on GPUs where that beats mmq), on the quantized tensors of
a GGUF, a few per type:
  1. every element within 1e-3 of the tensor's largest magnitude (test_inkling_gguf_ops_shapes.py's bound for the
     float32 kernels: they compute in half precision) plus one BF16 step of gguf-py's float32 dequantization; the
     share of elements that are that value rounded to BF16 exactly is printed;
  2. finite, and the same bits over 5 calls;
  3. the linear layer's product at 9, 40 and 300 rows against float64 products of the same BF16 activations and
     gguf-py's weights: max relative error < 5e-2 (test_inkling_gguf_ops_shapes.py's bound), printed next to the
     error of the mmq kernel on the same rows (ops.ggml_mul_mat_a8, where the type has one).
GPU only.

    $PY tests/gpu/test_gguf_dequantize_bf16.py FILE.gguf [PER_TYPE]
"""

from __future__ import annotations

import sys

import numpy as np
import torch


def main():
    import gguf
    from vllm_gguf_plugin import ops
    from vllm_gguf_plugin.inkling import ggml_types as G
    from vllm_gguf_plugin.quantization.linear import _fused_mul_mat_gguf
    from vllm_gguf_plugin.quantization.utils import DEQUANT_TYPES, MMQ_QUANT_TYPES
    path = sys.argv[1]
    per_type = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    reader = gguf.GGUFReader(path)
    torch.manual_seed(0)
    seen: dict = {}
    bad = checked = 0
    for t in reader.tensors:
        tt = int(t.tensor_type)
        shape = tuple(reversed([int(x) for x in t.shape]))
        if (t.tensor_type not in DEQUANT_TYPES or tt in G.NEW_TYPES or ".itq." in t.name or len(shape) != 2
                or seen.get(tt, 0) >= per_type or shape[0] * shape[1] > (1 << 28)):
            continue
        seen[tt] = seen.get(tt, 0) + 1
        rows, cols = shape
        ref32 = torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).reshape(shape).astype(np.float32))
        ref = ref32.to(torch.bfloat16).cuda()
        q = torch.from_numpy(np.array(t.data, copy=True)).reshape(rows, -1).cuda()
        got = ops.ggml_dequantize(q, tt, rows, cols, torch.bfloat16)
        finite = bool(torch.isfinite(got.float()).all())
        same = float((got.view(torch.int16) == ref.view(torch.int16)).float().mean())
        # one BF16 step: 2^-7 of the value's own power of two
        step = torch.pow(2.0, torch.floor(torch.log2(ref.float().abs().clamp_min(1e-30))) - 7)
        bound = 1e-3 * float(ref32.abs().max()) + step
        near = bool(((got.float() - ref32.cuda()).abs() <= bound).all()) if finite else False
        worst = float(((got.float() - ref32.cuda()).abs().max() / ref32.abs().max()).item()) if finite else float("inf")
        stable = all(torch.equal(ops.ggml_dequantize(q, tt, rows, cols, torch.bfloat16).view(torch.int16),
                                 got.view(torch.int16)) for _ in range(5))
        line = (f"{t.name:36s} {t.tensor_type.name:8s} {shape}: finite {finite}, exactly rounded {100 * same:.1f} %, "
                f"max error {worst:.1e} of the largest weight (within the bound {near}), same bits over 5 calls "
                f"{stable}")
        good = finite and near and stable
        if not t.name.startswith("token_embd"):
            dense = ref32.double().cuda()
            for T in (9, 40, 300):
                x = (torch.randn(T, cols) * 0.5).cuda().to(torch.bfloat16)
                y = _fused_mul_mat_gguf(x, q, tt)
                want = x.double() @ dense.t()
                rel = float((y.double() - want).abs().max() / want.abs().max().clamp_min(1e-30))
                row_ok = bool(torch.isfinite(y.float()).all())
                good &= rel < 5e-2 and row_ok
                line += f"; T={T} rel {rel:.1e}"
                if t.tensor_type in MMQ_QUANT_TYPES:
                    ym = ops.ggml_mul_mat_a8(q, x, tt, rows)
                    line += f" (mmq {float((ym.double() - want).abs().max() / want.abs().max()):.1e})"
        checked += 1
        bad += not good
        print(line + ("" if good else "  BAD"), flush=True)
        del q, got, ref
    if checked == 0:
        print("FAIL: no quantized 2-D tensor in this file")
        return 1
    print(f"{checked} tensors over {len(seen)} types, {bad} bad")
    print("PASS" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
