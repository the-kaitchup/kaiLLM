# SPDX-License-Identifier: Apache-2.0
"""CPU unit & integration tests for Mistral 5 Sushi-STQ support (`sushi_view.py` + `m5_sushi_kernels.cu`).

Covers:
  * Constant table integrity (`EBCH128_Q_U16`, `BOOK_G1C_SIGNED_I8`, `PAIR1_TABLE` canonical digest `c089b4eb`).
  * `FAST6-G1` (`FAST6-V2-G1-EBCH12-C2K`) bit-exact decode against scalar Zig `decodeBlock128` formula,
    `sm64_fwht128_v1` rotation, `M5Fast6G1LinearPart` forward, row slicing, and 128-aligned / unaligned TP col slicing.
  * `FAST8` (`G=128` & `G=64`) decode, `M5Fast8LinearPart` forward, row slicing, and TP col slicing.
  * `M5DenseLinearPart` forward (`bf16`/`f16`/`f32`, `fp32=True`, bias) and slicing.
  * `PAIR1` STQ trellis decoding across all 21 rates (`n=24..64`), Sushi's Zig reference test vectors
    (signed WHT + paired `w1`/`w2` dense-matrix parity), multi-bucket ragged pruned widths (`h_e <= F`),
    `SushiPair1ExpertStage` + `Relu2Experts` forward parity, padding slots (`ids == -1`), and TP/EP sharding.
  * `M5SushiView` & `is_mistral5_sushi_dir` on synthetic safetensors checkpoints matching both
    `Xylolabs/...-1.75bpw` (`FAST8` embed/output + `MANIFEST`) and `beamster/...-2.75bpw` (`FAST6-G1` embed/output
    + `.mistral5-stq` + `__metadata__.sushi_m5_provenance`), plus negative detection on stock MXFP8/MXFP4 checkpoints.
  * CUDA kernel C ABI symbol parity check against `native/kernels/m5_sushi_kernels.cu` (CPU-only, no GPU usage).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest
import torch

_RUNTIME_SRC = Path(__file__).resolve().parents[1] / "runtime-source"
if str(_RUNTIME_SRC) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_SRC))

from vllm_gguf_plugin.mistral5 import experts as m5_experts  # noqa: E402
from vllm_gguf_plugin.mistral5 import sushi_view as sv  # noqa: E402


# ---------------------------------------------------------------------------
# Independent scalar reference implementations (direct transcription of Zig)
# ---------------------------------------------------------------------------


def _zig_decode_block128_scalar(blk_u32: list[int], meta_u16: int) -> list[int]:
    """Direct scalar transcription of `beamivalice/sushi` `fast6_g1_tables.zig:decodeBlock128`."""
    lut_base = (meta_u16 & 15) << 7
    code12 = (meta_u16 >> 4) & 0xFFF
    out = [0] * 128
    for sub16 in range(8):
        mask16 = sv.ebch128_sub16_mask(code12, sub16)
        h0 = blk_u32[sub16 * 2]
        h1 = blk_u32[sub16 * 2 + 1]
        l4 = blk_u32[16 + sub16]
        for j in range(16):
            hw = h0 if j < 8 else h1
            q4 = (hw >> ((j & 7) * 4)) & 15
            l2 = (l4 >> (j * 2)) & 3
            p = (mask16 >> j) & 1
            out[sub16 * 16 + j] = int(sv.BOOK_G1C_SIGNED_I8[lut_base | (p << 6) | (l2 << 4) | q4])
    return out


def _zig_pair_window_scalar(tile_u16: np.ndarray, j: int) -> int:
    """Direct scalar transcription of `mistral5_pair1_moe.zig:pairWindow`."""
    n = int(tile_u16.size)
    raw_u32 = np.ascontiguousarray(tile_u16, dtype=np.uint16).view(np.uint32)
    end = ((j + 1) * n) // 8
    last = (end - 1) // 32
    prev = (n // 2 - 1) if last == 0 else (last - 1)
    lo = int(raw_u32[last])
    hi = int(raw_u32[prev])
    shift = 32 * (last + 1) - end
    if shift == 0:
        return lo & 0xFFFFFFFF
    return ((lo >> shift) | ((hi << (32 - shift)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _zig_tensor_core_perm() -> list[int]:
    """Direct scalar transcription of Sushi `format.tensorCorePerm` (length 256)."""
    perm = [0] * 256
    for j in range(128):
        t = j // 4
        q = j % 4
        col = (t // 4) + (0 if q < 2 else 8)
        row_base = (t % 4) * 2 + (0 if (q & 1) == 0 else 8)
        perm[2 * j + 0] = row_base * 16 + col
        perm[2 * j + 1] = (row_base + 1) * 16 + col
    return perm


def _zig_pair1_project_scalar(
    x_in: np.ndarray,
    trellis_pm_u16: np.ndarray,
    suh_f16: np.ndarray,
    svh_f16: np.ndarray,
    rate_n: int,
    out_dim: int,
) -> np.ndarray:
    """Direct scalar transcription of `mistral5_pair1_moe.zig:CpuMatrix.project`."""
    in_dim = int(x_in.size)
    x = sv.fwht128_np(x_in.astype(np.float32) * suh_f16.astype(np.float32))
    y = np.zeros((out_dim,), dtype=np.float32)
    perm = _zig_tensor_core_perm()
    it = in_dim // 16
    ot = out_dim // 16
    flat = np.ascontiguousarray(trellis_pm_u16, dtype=np.uint16).reshape(-1)
    for o in range(ot):
        for k in range(it):
            start = ((o // 2 * it + k) * 2 + (o % 2)) * rate_n
            tile_u16 = flat[start : start + rate_n]
            tile_f32 = [0.0] * 256
            for j in range(128):
                cw16 = _zig_pair_window_scalar(tile_u16, j) & 0xFFFF
                w0, w1 = sv.pair1_decode_pair_scalar(cw16, rate_n)
                tile_f32[perm[2 * j + 0]] = w0
                tile_f32[perm[2 * j + 1]] = w1
            for p_idx, w_val in enumerate(tile_f32):
                y[o * 16 + (p_idx % 16)] += x[k * 16 + (p_idx // 16)] * np.float32(w_val)
    return sv.fwht128_np(y) * svh_f16.astype(np.float32)


def _rand_fast6_g1(rng: np.random.Generator, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    kw = sv.words_for_k(cols)
    w_u32 = rng.integers(0, 1 << 32, size=(rows, kw), dtype=np.uint64).astype(np.uint32)
    # Zero out unused padding halfwords in trailing meta words (matching packer)
    g_cnt = cols // 128
    tail_u16 = np.ascontiguousarray(w_u32[:, 24 * g_cnt :]).view(np.uint16)
    tail_u16[:, g_cnt:] = 0
    w_u32[:, 24 * g_cnt :] = tail_u16.view(np.uint32)
    sc = (rng.uniform(0.002, 0.05, size=(1, rows))).astype(np.float32)
    return torch.from_numpy(w_u32.view(np.int32).copy()), torch.from_numpy(sc)


def _rand_fast8(rng: np.random.Generator, rows: int, cols: int, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    w_i8 = rng.integers(-127, 128, size=(rows, cols), dtype=np.int8)
    sc_f16 = rng.uniform(0.002, 0.04, size=(cols // group_size, rows)).astype(np.float16)
    return torch.from_numpy(w_i8.copy()), torch.from_numpy(sc_f16.copy())


def _rand_pair1_group(
    rng: np.random.Generator,
    count: int,
    in_dim: int,
    out_dim: int,
    rate_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trellis_pm = rng.integers(
        0, 65536, size=(count, out_dim // 32, in_dim // 16, 2, rate_n), dtype=np.uint16
    )
    suh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(count, in_dim)) * rng.uniform(
        0.04, 0.12, size=(count, in_dim)
    ).astype(np.float16)
    svh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(count, out_dim)) * rng.uniform(
        0.5, 1.5, size=(count, out_dim)
    ).astype(np.float16)
    return trellis_pm, suh.astype(np.float16), svh.astype(np.float16)


# ---------------------------------------------------------------------------
# 1. Constant tables & math primitives
# ---------------------------------------------------------------------------


def test_constant_table_digests():
    q_sha = hashlib.sha256(np.array(sv.EBCH128_Q_U16, dtype="<u2").tobytes()).hexdigest()[:16]
    b_sha = hashlib.sha256(sv.BOOK_G1C_SIGNED_I8.tobytes()).hexdigest()[:16]
    assert q_sha == "cf3d35e95f9c021b"
    assert b_sha == "6497cc94227a52ec"
    assert sv.pair1_table_digest() == sv.PAIR1_CANONICAL_DIGEST == "c089b4eb"
    assert len(sv.PAIR1_TABLE) == len(sv.PAIR1_RATES) == 21


def test_words_for_k_bijection():
    known = {128: 26, 256: 50, 384: 74, 512: 98, 768: 148, 1536: 294, 3072: 588, 4096: 784, 12288: 2352}
    for k, expected_kw in known.items():
        assert sv.words_for_k(k) == expected_kw
        assert sv.k_from_words(expected_kw) == k
    for g in range(1, 129):
        k = g * 128
        kw = sv.words_for_k(k)
        assert sv.k_from_words(kw) == k
    # Invalid k_words must return None
    for bad in (0, 1, 24, 25, 27, 28, 49, 51, 99, 122, 123, 147, 149):
        assert sv.k_from_words(bad) is None


def test_sm64_signs_and_fwht128_properties():
    # Scalar vs vectorized SplitMix64 signs, including non-zero col_offset
    for off in (0, 128, 384, 2944):
        vec = sv.sm64_signs_np(256, col_offset=off)
        ref = np.array([sv.sm64_sign_scalar(off + k) for k in range(256)], dtype=np.float32)
        np.testing.assert_array_equal(vec, ref)

    # Sushi Zig exact WHT test vector (mistral5_pair1_moe.zig:426-432)
    x = np.zeros((128,), dtype=np.float32)
    x[1] = 2.0
    signs = np.ones((128,), dtype=np.float16)
    signs[1] = np.float16(-1.0)
    y = sv.fwht128_np(x * signs.astype(np.float32))
    expected = np.array([-2.0 * sv.HAD_SCALE if i % 2 == 0 else 2.0 * sv.HAD_SCALE for i in range(128)], dtype=np.float32)
    np.testing.assert_allclose(y, expected, atol=1e-7, rtol=0.0)

    # Involution & orthogonality of H_128 in both numpy and torch
    rng = np.random.default_rng(7)
    a = rng.standard_normal((5, 384)).astype(np.float32)
    b = rng.standard_normal((5, 384)).astype(np.float32)
    ha_np = sv.fwht128_np(a)
    ha_pt = sv.fwht128_torch(torch.from_numpy(a)).numpy()
    np.testing.assert_allclose(ha_np, ha_pt, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(sv.fwht128_np(ha_np), a, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose((ha_np * sv.fwht128_np(b)).sum(axis=-1), (a * b).sum(axis=-1), atol=1e-4, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. FAST6-G1, FAST8, and Dense Linear Parts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cols", [128, 256, 384, 768])
def test_fast6_g1_decode_bit_exact_against_zig_scalar(cols: int):
    rng = np.random.default_rng(100 + cols)
    rows = 5
    w_i32, _ = _rand_fast6_g1(rng, rows, cols)
    got_q = sv.fast6_g1_decode_q_cpu(w_i32, cols)
    assert got_q.shape == (rows, cols) and got_q.dtype == np.int8

    w_u32 = w_i32.numpy().view(np.uint32)
    g_cnt = cols // 128
    for r in range(rows):
        meta_u16 = w_u32[r, 24 * g_cnt :].view(np.uint16)
        for g in range(g_cnt):
            blk = [int(v) for v in w_u32[r, g * 24 : (g + 1) * 24]]
            ref_blk = _zig_decode_block128_scalar(blk, int(meta_u16[g]))
            np.testing.assert_array_equal(got_q[r, g * 128 : (g + 1) * 128], np.array(ref_blk, dtype=np.int8))


def test_fast6_g1_linear_part_forward_and_tp_slicing():
    rng = np.random.default_rng(2026)
    rows, cols = 32, 512
    w_i32, sc = _rand_fast6_g1(rng, rows, cols)
    part = sv.M5Fast6G1LinearPart(w_i32, sc)
    assert (part.rows, part.cols) == (rows, cols)
    assert part.nbytes == rows * sv.words_for_k(cols) * 4 + rows * 4

    w_ref = part.dequantize_cpu()
    assert w_ref.shape == (rows, cols) and w_ref.dtype == torch.float32

    # Forward parity: M=0, M=1, M=5 (2D & 3D), BF16 & F32 & fp32=True
    x0 = torch.empty((0, cols), dtype=torch.bfloat16)
    assert part(x0).shape == (0, rows) and part(x0).dtype == torch.bfloat16
    assert part(x0, fp32=True).dtype == torch.float32

    x_f32 = torch.from_numpy(rng.standard_normal((2, 3, cols)).astype(np.float32))
    y_f32 = part(x_f32, fp32=True)
    y_ref = x_f32 @ w_ref.T
    torch.testing.assert_close(y_f32, y_ref, atol=2e-4, rtol=1e-4)

    x_bf16 = x_f32.to(torch.bfloat16)
    y_bf16 = part(x_bf16, fp32=False)
    assert y_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(y_bf16.float(), (x_bf16.float() @ w_ref.T).to(torch.bfloat16).float(), atol=5e-3, rtol=1e-2)

    # Row slicing
    r_sl = part.slice_rows(7, 23)
    assert isinstance(r_sl, sv.M5Fast6G1LinearPart) and (r_sl.rows, r_sl.cols) == (16, cols)
    torch.testing.assert_close(r_sl.dequantize_cpu(), w_ref[7:23], atol=1e-6, rtol=1e-6)

    # 128-aligned TP column slicing (verifies col_offset tracking for sm64_sign!)
    c_left = part.slice_cols(0, 256)
    c_right = part.slice_cols(256, 512)
    assert isinstance(c_left, sv.M5Fast6G1LinearPart) and c_left.col_offset == 0
    assert isinstance(c_right, sv.M5Fast6G1LinearPart) and c_right.col_offset == 256
    torch.testing.assert_close(c_left.dequantize_cpu(), w_ref[:, :256], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(c_right.dequantize_cpu(), w_ref[:, 256:], atol=1e-6, rtol=1e-6)
    # RowParallel TP sum identity
    tp_sum = c_left(x_f32[..., :256], fp32=True) + c_right(x_f32[..., 256:], fp32=True)
    torch.testing.assert_close(tp_sum, y_ref, atol=2e-4, rtol=1e-4)
    # Chained aligned column slice: [256:512] -> [128:256] == global [384:512]
    c_chained = c_right.slice_cols(128, 256)
    assert isinstance(c_chained, sv.M5Fast6G1LinearPart) and c_chained.col_offset == 384
    torch.testing.assert_close(c_chained.dequantize_cpu(), w_ref[:, 384:512], atol=1e-6, rtol=1e-6)

    # Unaligned column slicing -> exact M5DenseLinearPart fallback
    c_unaligned_bf16 = part.slice_cols(64, 192, fp32_fallback=False)
    c_unaligned_f32 = part.slice_cols(64, 192, fp32_fallback=True)
    assert isinstance(c_unaligned_bf16, sv.M5DenseLinearPart) and c_unaligned_bf16.weight.dtype == torch.bfloat16
    assert isinstance(c_unaligned_f32, sv.M5DenseLinearPart) and c_unaligned_f32.weight.dtype == torch.float32
    torch.testing.assert_close(c_unaligned_f32.dequantize_cpu(), w_ref[:, 64:192], atol=0.0, rtol=0.0)
    torch.testing.assert_close(c_unaligned_f32(x_f32[..., 64:192], fp32=True), x_f32[..., 64:192] @ w_ref[:, 64:192].T, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("group_size", [128, 64])
def test_fast8_linear_part_forward_and_tp_slicing(group_size: int):
    rng = np.random.default_rng(300 + group_size)
    rows, cols = 24, 384
    w_i8, sc_f16 = _rand_fast8(rng, rows, cols, group_size=group_size)
    part = sv.M5Fast8LinearPart(w_i8, sc_f16)
    assert part.group_size == group_size and part.dtype_label == f"FAST8_G{group_size}"
    w_ref = part.dequantize_cpu()

    x = torch.from_numpy(rng.standard_normal((4, cols)).astype(np.float32))
    torch.testing.assert_close(part(x, fp32=True), x @ w_ref.T, atol=2e-4, rtol=1e-4)

    # Row slice & 128-aligned TP col slice (with non-zero col_offset)
    r_sl = part.slice_rows(4, 18)
    torch.testing.assert_close(r_sl.dequantize_cpu(), w_ref[4:18], atol=1e-6, rtol=1e-6)

    c0 = part.slice_cols(0, 128)
    c1 = part.slice_cols(128, 384)
    assert isinstance(c0, sv.M5Fast8LinearPart) and c0.col_offset == 0
    assert isinstance(c1, sv.M5Fast8LinearPart) and c1.col_offset == 128
    torch.testing.assert_close(c0.dequantize_cpu(), w_ref[:, :128], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(c1.dequantize_cpu(), w_ref[:, 128:], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(c0(x[:, :128], fp32=True) + c1(x[:, 128:], fp32=True), x @ w_ref.T, atol=2e-4, rtol=1e-4)

    # Unaligned col slice fallback
    cu = part.slice_cols(32, 160, fp32_fallback=True)
    assert isinstance(cu, sv.M5DenseLinearPart)
    torch.testing.assert_close(cu.dequantize_cpu(), w_ref[:, 32:160], atol=0.0, rtol=0.0)


def test_dense_linear_part():
    rng = np.random.default_rng(42)
    w = torch.from_numpy(rng.standard_normal((16, 64)).astype(np.float32)).to(torch.bfloat16)
    b = torch.from_numpy(rng.standard_normal((16,)).astype(np.float32)).to(torch.bfloat16)
    part = sv.M5DenseLinearPart(w, bias=b)
    x = torch.from_numpy(rng.standard_normal((3, 64)).astype(np.float32)).to(torch.bfloat16)
    y_fp32 = part(x, fp32=True)
    assert y_fp32.dtype == torch.float32
    torch.testing.assert_close(y_fp32, x.float() @ w.float().T + b.float(), atol=1e-4, rtol=1e-4)

    p_r = part.slice_rows(4, 12)
    torch.testing.assert_close(p_r(x, fp32=True), y_fp32[:, 4:12], atol=1e-4, rtol=1e-4)
    p_c0 = part.slice_cols(0, 32)
    p_c1 = part.slice_cols(32, 64)
    assert p_c0.bias is not None and p_c1.bias is None
    torch.testing.assert_close(p_c0(x[:, :32], fp32=True) + p_c1(x[:, 32:], fp32=True), y_fp32, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. PAIR1 STQ Trellis decoding & SushiPair1ExpertStage + Relu2Experts
# ---------------------------------------------------------------------------


def test_pair1_window_consistency_all_21_rates():
    """Matches Sushi `mistral5_pair1_moe.zig:testPairWindows` across all 21 even rates n=24..64."""
    words = np.array([((i + 7) * 0x7F4A) & 0xFFFF for i in range(64)], dtype=np.uint16)
    for n in sv.PAIR1_RATES:
        tile = words[:n]
        for stride in (1, 2):
            for j in range(stride, 128):
                bits = _zig_pair_window_scalar(tile, j)
                shift = ((j + 1) * n) // 8 - ((j + 1 - stride) * n) // 8
                cw = (bits >> shift) & 0xFFFF
                want = _zig_pair_window_scalar(tile, j - stride) & 0xFFFF
                assert cw == want, f"window mismatch at n={n}, stride={stride}, j={j}"


@pytest.mark.parametrize("rate_n", list(sv.PAIR1_RATES))
def test_pair1_decode_inner_bit_exact_all_21_rates(rate_n: int):
    rng = np.random.default_rng(1000 + rate_n)
    in_dim, out_dim = 128, 128
    trellis_pm, suh, svh = _rand_pair1_group(rng, 1, in_dim, out_dim, rate_n)
    x = rng.standard_normal((in_dim,)).astype(np.float32)

    # Compare vectorized decode + dense projection against exact Zig scalar project!
    y_zig = _zig_pair1_project_scalar(x, trellis_pm[0], suh[0], svh[0], rate_n, out_dim)
    w_dense = sv.pair1_dequant_cpu(trellis_pm[0], suh[0], svh[0], in_dim, out_dim, rate_n).numpy()
    y_dense = w_dense @ x
    np.testing.assert_allclose(y_dense, y_zig, atol=2e-4, rtol=1e-4)

    # Also verify stage CPU path agrees bit-near-exact with Zig scalar project
    stage = sv.SushiPair1ExpertStage.from_experts(
        [torch.from_numpy(trellis_pm[0])],
        [torch.from_numpy(suh[0])],
        [torch.from_numpy(svh[0])],
        [in_dim],
        [out_dim],
        [rate_n],
        rows=out_dim,
        cols=in_dim,
    )
    y_stage = stage.run(torch.from_numpy(x[None, :]), torch.tensor([[0]], dtype=torch.int32), shared=True)[0].numpy()
    np.testing.assert_allclose(y_stage, y_zig, atol=1e-5, rtol=1e-5)


def test_pair1_zig_paired_w1_w2_vector():
    """Exact transcription of Sushi `mistral5_pair1_moe.zig:439-476` paired w1/w2 test vector (n=36)."""
    n = 36
    x = np.array([float(i % 7) - 3.0 for i in range(128)], dtype=np.float32)
    packed_pm = []
    suhs = []
    svhs = []
    for side in (0, 1):
        plain = np.array([((i + 31) * (side + 9) * 0x17BD) & 0xFFFF for i in range(64 * n)], dtype=np.uint16)
        pm = np.empty((64 * n,), dtype=np.uint16)
        for i in range(64 * n):
            k = (i // n) // 8
            o = (i // n) % 8
            pm[((o // 2 * 8 + k) * 2 + (o % 2)) * n + (i % n)] = plain[i]
        packed_pm.append(pm.reshape(4, 8, 2, n))
        suhs.append(np.array([-1.0 if (i % 3 == side) else 1.0 for i in range(128)], dtype=np.float16))
        svhs.append(np.array([-0.0625 if (i % 5 == side) else 0.0625 for i in range(128)], dtype=np.float16))

    # Independent scalar reference (exact Zig `expertRef`)
    h_ref = _zig_pair1_project_scalar(x, packed_pm[0], suhs[0], svhs[0], n, 128)
    h_act = m5_experts.clamped_relu2(torch.from_numpy(h_ref), clamp=16.0, round_dtype=torch.bfloat16).to(torch.bfloat16).float().numpy()
    y_ref = _zig_pair1_project_scalar(h_act, packed_pm[1], suhs[1], svhs[1], n, 128)
    assert abs(float(y_ref[0])) > 0.0

    up = sv.SushiPair1ExpertStage.from_experts(
        [torch.from_numpy(packed_pm[0])], [torch.from_numpy(suhs[0])], [torch.from_numpy(svhs[0])],
        [128], [128], [n], rows=128, cols=128,
    )
    down = sv.SushiPair1ExpertStage.from_experts(
        [torch.from_numpy(packed_pm[1])], [torch.from_numpy(suhs[1])], [torch.from_numpy(svhs[1])],
        [128], [128], [n], rows=128, cols=128,
    )
    relu2 = m5_experts.Relu2Experts(up=up, down=down, clamp=16.0, round_dtype=torch.bfloat16)
    y_got = relu2.run(
        torch.from_numpy(x[None, :]).to(torch.bfloat16),
        torch.tensor([[0]], dtype=torch.int32),
        torch.tensor([[1.0]], dtype=torch.float32),
    )[0].numpy()
    # x is exact integers in [-3, 3], exact in bf16
    np.testing.assert_allclose(y_got, y_ref, atol=1e-4, rtol=1e-4)


def test_sushi_pair1_stage_ragged_pruned_and_tp_sharding():
    """Mixed rates + pruned widths h_e < F + padding slots (-1) + TP contiguous & expert_map sharding."""
    rng = np.random.default_rng(777)
    latent = 128
    max_hidden = 384
    # 6 experts across 3 ragged (hidden, n1, n2) configs
    configs = [
        (128, 24, 24),
        (256, 32, 28),
        (384, 44, 36),
        (256, 52, 48),
        (128, 60, 56),
        (384, 64, 62),
    ]
    w1_t, w1_su, w1_sv, w1_in, w1_out, w1_n = [], [], [], [], [], []
    w2_t, w2_su, w2_sv, w2_in, w2_out, w2_n = [], [], [], [], [], []
    for h_e, n1, n2 in configs:
        t1, su1, sv1 = _rand_pair1_group(rng, 1, latent, h_e, n1)
        t2, su2, sv2 = _rand_pair1_group(rng, 1, h_e, latent, n2)
        w1_t.append(torch.from_numpy(t1[0])); w1_su.append(torch.from_numpy(su1[0])); w1_sv.append(torch.from_numpy(sv1[0]))
        w1_in.append(latent); w1_out.append(h_e); w1_n.append(n1)
        w2_t.append(torch.from_numpy(t2[0])); w2_su.append(torch.from_numpy(su2[0])); w2_sv.append(torch.from_numpy(sv2[0]))
        w2_in.append(h_e); w2_out.append(latent); w2_n.append(n2)

    up = sv.SushiPair1ExpertStage.from_experts(w1_t, w1_su, w1_sv, w1_in, w1_out, w1_n, rows=max_hidden, cols=latent)
    down = sv.SushiPair1ExpertStage.from_experts(w2_t, w2_su, w2_sv, w2_in, w2_out, w2_n, rows=latent, cols=max_hidden)
    # Must NOT have a `.data` attribute so Relu2Experts._run always calls stage.run()
    assert getattr(up, "data", None) is None and getattr(down, "data", None) is None
    assert up.nbytes > 0 and down.nbytes > 0

    relu2 = m5_experts.Relu2Experts(up=up, down=down, clamp=16.0, round_dtype=None)
    assert (relu2.E, relu2.L, relu2.F) == (6, latent, max_hidden)

    # Dense zero-padding check on pruned expert 0 (h_e=128 < 384)
    w1_e0, w2_e0 = relu2.dense(0)
    assert w1_e0.shape == (max_hidden, latent) and w2_e0.shape == (latent, max_hidden)
    assert float(w1_e0[128:, :].abs().max()) == 0.0
    assert float(w2_e0[:, 128:].abs().max()) == 0.0

    # Forward parity with padding slot (-1) and duplicate expert IDs
    z = torch.from_numpy(rng.standard_normal((4, latent)).astype(np.float32))
    ids = torch.tensor([[0, 2, -1], [5, 1, 5], [3, 4, 0], [-1, 2, 1]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4, 99.0], [0.3, 0.5, 0.2], [0.2, 0.3, 0.5], [10.0, 0.7, 0.3]], dtype=torch.float32)
    y_got = relu2.run(z, ids, weights)

    # Scalar reference via dense matrices
    y_ref = torch.zeros((4, latent), dtype=torch.float32)
    for t_idx in range(4):
        for s_idx in range(3):
            e = int(ids[t_idx, s_idx].item())
            if e < 0:
                continue
            w1_d, w2_d = relu2.dense(e)
            h = z[t_idx] @ w1_d.T
            a = m5_experts.clamped_relu2(h, clamp=16.0, round_dtype=None)
            y_ref[t_idx] += weights[t_idx, s_idx] * (a @ w2_d.T)
    torch.testing.assert_close(y_got, y_ref, atol=5e-4, rtol=5e-4)

    # Empty batch check
    assert relu2.run(z[:0], ids[:0], weights[:0]).shape == (0, latent)

    # Contiguous TP=2 sharding (ranks own [0,1,2] and [3,4,5])
    r0 = m5_experts.Relu2Experts(
        up=up.slice_experts(range(0, 3)),
        down=down.slice_experts(range(0, 3)),
        clamp=16.0, round_dtype=None, expert_offset=0, global_num_experts=6,
    )
    r1 = m5_experts.Relu2Experts(
        up=up.slice_experts(range(3, 6)),
        down=down.slice_experts(range(3, 6)),
        clamp=16.0, round_dtype=None, expert_offset=3, global_num_experts=6,
    )
    torch.testing.assert_close(r0.run(z, ids, weights) + r1.run(z, ids, weights), y_got, atol=1e-5, rtol=1e-5)

    # Non-contiguous expert_map sharding (even vs odd expert ids)
    even_ids, odd_ids = [0, 2, 4], [1, 3, 5]
    emap_even = torch.tensor([0, -1, 1, -1, 2, -1], dtype=torch.int32)
    emap_odd = torch.tensor([-1, 0, -1, 1, -1, 2], dtype=torch.int32)
    re_even = m5_experts.Relu2Experts(
        up=up.slice_experts(even_ids), down=down.slice_experts(even_ids),
        clamp=16.0, round_dtype=None, global_num_experts=6, expert_map=emap_even,
    )
    re_odd = m5_experts.Relu2Experts(
        up=up.slice_experts(odd_ids), down=down.slice_experts(odd_ids),
        clamp=16.0, round_dtype=None, global_num_experts=6, expert_map=emap_odd,
    )
    torch.testing.assert_close(re_even.run(z, ids, weights) + re_odd.run(z, ids, weights), y_got, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. Synthetic M5SushiView checkpoints (1.75bpw & 2.75bpw schemas + negative)
# ---------------------------------------------------------------------------


def _build_synthetic_sushi_dir(
    root: Path,
    *,
    variant: str,  # "1.75bpw" or "2.75bpw"
    include_index: bool = True,
    include_pair1_meta: bool = True,
    pair1_meta_stride: int = 4,
    include_vision_and_mtp: bool = True,
) -> dict:
    """Create a realistic miniature 2-block (`M-*E`, 3 sublayers) Mistral 5 Sushi-STQ safetensors dir."""
    from safetensors.numpy import save_file

    rng = np.random.default_rng(1234 if variant == "1.75bpw" else 5678)
    dim = 256
    hidden_dim = 256
    vocab = 64
    num_experts = 6
    exp_latent = 128
    exp_hidden = 256
    streams = 3
    # GDP: 2 heads, qk_head_dim=64, v_head_dim=64, hh=3 -> q=128, k=384, v=384, o_gate=128, decay=2, beta=6
    gdp_h, gdp_qk, gdp_v, gdp_hh = 2, 64, 64, 3
    # DSA: 2 heads, 1 kv head, head_dim=128 -> q=256, k=128, v=128, indexer: 2 heads * 64 = 128
    dsa_heads, dsa_kv, head_dim = 2, 1, 128
    idx_heads, idx_dim = 2, 64

    emb_codec = "fast8" if variant == "1.75bpw" else "fast6_g1"
    out_codec = "fast8" if variant == "1.75bpw" else "fast6_g1"

    params = {
        "dim": dim,
        "n_layers": 4,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": dsa_heads,
        "n_kv_heads": dsa_kv,
        "vocab_size": vocab,
        "norm_eps": 1e-5,
        "hybrid_layer_pattern": "M-*E",
        "squared_relu_tanh_clamp_scale": 16.0,
        "quantization": {"format": "mxfp8"},
        "converted": True,
        "vision_encoder": {"hidden_size": 128},
        "gdp": {
            "n_qk_heads": gdp_h,
            "n_v_heads": gdp_h,
            "qk_head_dim": gdp_qk,
            "v_head_dim": gdp_v,
            "conv_kernel_size": 4,
            "num_householder": gdp_hh,
        },
        "dsa": {"topk": 16, "n_heads": idx_heads, "head_dim": idx_dim, "norm_eps": 1e-6},
        "moe": {
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "num_shared_experts": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": exp_hidden,
            "expert_latent_dim": exp_latent,
            "router_bias_space": "score",
        },
        "residual": {"wide_residual": {"num_residuals": streams, "retention": {"max_forget": 0.1}}},
        "sushi_mistral5_pack": {
            "format": "mistral5_stq_v1",
            "expert_format": "pair1",
            "trunk_codec": "fast6_g1",
            "output_codec": out_codec,
            "embedding_codec": emb_codec,
            "vision_codec": "fast8",
            "codebook": "pair1",
            "codebook_table": "pair1-w16-v1",
            "window": 16,
            "tile_order": "pair_major",
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (root / "tekken.json").write_text("{}", encoding="utf-8")
    if variant == "1.75bpw":
        (root / "MANIFEST").write_text("deadbeef  consolidated-00001.safetensors\n", encoding="utf-8")
    else:
        (root / ".mistral5-stq").write_text("pair1\n", encoding="utf-8")

    shard1: dict[str, np.ndarray] = {}
    shard2: dict[str, np.ndarray] = {}

    def add_f6(dst: dict[str, np.ndarray], prefix: str, r: int, c: int):
        w, s = _rand_fast6_g1(rng, r, c)
        dst[f"{prefix}.weight"] = w.numpy()
        dst[f"{prefix}.scales"] = s.numpy()

    def add_f8(dst: dict[str, np.ndarray], prefix: str, r: int, c: int):
        w, s = _rand_fast8(rng, r, c, group_size=128)
        dst[f"{prefix}.weight"] = w.numpy()
        dst[f"{prefix}.scales"] = s.numpy()

    def add_bf16(dst: dict[str, np.ndarray], key: str, shape: tuple[int, ...]):
        arr = rng.standard_normal(shape).astype(np.float32)
        # Store as F32 or F16 in numpy save_file (safetensors.numpy handles F32/F16; use torch save_file for BF16!)
        dst[key] = arr

    # Embeddings & output head (shard 1)
    if emb_codec == "fast8":
        add_f8(shard1, "tok_embeddings", vocab, dim)
    else:
        add_f6(shard1, "tok_embeddings", vocab, dim)
    if out_codec == "fast8":
        add_f8(shard1, "output", vocab, dim)
    else:
        add_f6(shard1, "output", vocab, dim)
    add_bf16(shard1, "norm.weight", (dim,))
    add_bf16(shard1, "wide_residual_readout.read_logit", (streams,))

    # Sublayer 0: GDP mixer (`M`) -> shard 1
    p0 = "layers.0"
    add_bf16(shard1, f"{p0}.attention_norm.weight", (dim,))
    add_bf16(shard1, f"{p0}.attention_connection.reader.read_logit", (streams,))
    add_bf16(shard1, f"{p0}.attention_connection.writer.write_logit", (streams,))
    add_bf16(shard1, f"{p0}.attention_connection.writer.discount.retention_logit", (streams,))
    add_f6(shard1, f"{p0}.attention.wq", gdp_h * gdp_qk, dim)
    add_f6(shard1, f"{p0}.attention.wk", gdp_h * gdp_hh * gdp_qk, dim)
    add_f6(shard1, f"{p0}.attention.wv", gdp_h * gdp_hh * gdp_v, dim)
    add_f6(shard1, f"{p0}.attention.wo_gate", gdp_h * gdp_v, dim)
    add_f6(shard1, f"{p0}.attention.wo", dim, gdp_h * gdp_v)
    add_f6(shard1, f"{p0}.attention.w_decay", gdp_h, dim)
    add_f6(shard1, f"{p0}.attention.w_beta", gdp_h * gdp_hh, dim)
    add_bf16(shard1, f"{p0}.attention.q_conv1d.weight", (gdp_h * gdp_qk, 4))
    add_bf16(shard1, f"{p0}.attention.k_conv1d.weight", (gdp_h * gdp_hh * gdp_qk, 4))
    add_bf16(shard1, f"{p0}.attention.v_conv1d.weight", (gdp_h * gdp_hh * gdp_v, 4))
    add_bf16(shard1, f"{p0}.attention.decay.A_log", (gdp_h,))
    add_bf16(shard1, f"{p0}.attention.decay.dt_bias", (gdp_h,))
    add_bf16(shard1, f"{p0}.attention.o_norm.weight", (gdp_v,))

    # Sublayer 1: Dense FFN (`-`) -> shard 1
    p1 = "layers.1"
    add_bf16(shard1, f"{p1}.ffn_norm.weight", (dim,))
    add_bf16(shard1, f"{p1}.ffn_connection.reader.read_logit", (streams,))
    add_bf16(shard1, f"{p1}.ffn_connection.writer.write_logit", (streams,))
    add_bf16(shard1, f"{p1}.ffn_connection.writer.discount.retention_logit", (streams,))
    add_f6(shard1, f"{p1}.ffn.ffn.w1", hidden_dim, dim)
    add_f6(shard1, f"{p1}.ffn.ffn.w2", dim, hidden_dim)

    # Sublayer 2: DSA mixer (`*`) + MoE (`E`) -> shard 2
    p2 = "layers.2"
    add_bf16(shard2, f"{p2}.attention_norm.weight", (dim,))
    add_bf16(shard2, f"{p2}.attention_connection.reader.read_logit", (streams,))
    add_bf16(shard2, f"{p2}.attention_connection.writer.write_logit", (streams,))
    add_bf16(shard2, f"{p2}.attention_connection.writer.discount.retention_logit", (streams,))
    add_f6(shard2, f"{p2}.attention.wq", dsa_heads * head_dim, dim)
    add_f6(shard2, f"{p2}.attention.wk", dsa_kv * head_dim, dim)
    add_f6(shard2, f"{p2}.attention.wv", dsa_kv * head_dim, dim)
    add_f6(shard2, f"{p2}.attention.wo", dim, dsa_heads * head_dim)
    add_f6(shard2, f"{p2}.attention.indexer.wq_b", idx_heads * idx_dim, dim)
    # Exact unquantized linears (stored as float)
    add_bf16(shard2, f"{p2}.attention.indexer.wk.weight", (idx_dim, dim))
    add_bf16(shard2, f"{p2}.attention.indexer.weights_proj.weight", (idx_heads, dim))
    add_bf16(shard2, f"{p2}.attention.indexer.q_input_norm.weight", (idx_dim,))
    add_bf16(shard2, f"{p2}.attention.indexer.q_input_norm.bias", (idx_dim,))
    add_bf16(shard2, f"{p2}.attention.indexer.k_norm.weight", (idx_dim,))
    add_bf16(shard2, f"{p2}.attention.indexer.k_norm.bias", (idx_dim,))

    add_bf16(shard2, f"{p2}.ffn_norm.weight", (dim,))
    add_bf16(shard2, f"{p2}.ffn_connection.reader.read_logit", (streams,))
    add_bf16(shard2, f"{p2}.ffn_connection.writer.write_logit", (streams,))
    add_bf16(shard2, f"{p2}.ffn_connection.writer.discount.retention_logit", (streams,))
    add_bf16(shard2, f"{p2}.shortcut_moe_reader.read_logit", (streams,))
    add_bf16(shard2, f"{p2}.shortcut_moe_pre_norm.weight", (dim,))
    add_bf16(shard2, f"{p2}.routed_expert_norm.weight", (exp_latent,))
    add_bf16(shard2, f"{p2}.router_biases", (num_experts,))
    add_bf16(shard2, f"{p2}.gate.weight", (num_experts, dim))
    add_f6(shard2, f"{p2}.routed_expert_down_proj", exp_latent, dim)
    add_f6(shard2, f"{p2}.routed_expert_up_proj", dim, exp_latent)
    add_f6(shard2, f"{p2}.shared_experts.w1", exp_hidden, dim)
    add_f6(shard2, f"{p2}.shared_experts.w2", dim, exp_hidden)

    # PAIR1 MoE groups g0..g2: total count = 2 + 3 + 1 = 6 experts, ragged widths & mixed rates!
    if pair1_meta_stride == 4:
        group_defs = [(2, 256, 32, 24), (3, 128, 40, 32), (1, 256, 52, 44)]
    else:
        group_defs = [(2, 256, 32, 32), (3, 128, 40, 40), (1, 256, 52, 52)]

    if include_pair1_meta:
        if pair1_meta_stride == 4:
            pm = np.array(group_defs, dtype=np.uint32)
        else:
            pm = np.array([(c, h, n1) for c, h, n1, _ in group_defs], dtype=np.uint32)
        shard2[f"{p2}.experts.pair1_meta"] = pm

    for g_idx, (cnt, h_e, n1, n2) in enumerate(group_defs):
        t1, su1, sv1 = _rand_pair1_group(rng, cnt, exp_latent, h_e, n1)
        t2, su2, sv2 = _rand_pair1_group(rng, cnt, h_e, exp_latent, n2)
        shard2[f"{p2}.experts.g{g_idx}.w1.trellis_pm"] = t1
        shard2[f"{p2}.experts.g{g_idx}.w1.suh"] = su1
        shard2[f"{p2}.experts.g{g_idx}.w1.svh"] = sv1
        shard2[f"{p2}.experts.g{g_idx}.w2.trellis_pm"] = t2
        shard2[f"{p2}.experts.g{g_idx}.w2.suh"] = su2
        shard2[f"{p2}.experts.g{g_idx}.w2.svh"] = sv2

    # Vision & MTP tensors (must be skipped cleanly)
    skipped_expected: list[str] = []
    if include_vision_and_mtp:
        for vk, shp in (
            ("vision_encoder.patch_conv.weight", (128, 3, 14, 14)),
            ("vision_encoder.ln_pre.weight", (128,)),
            ("pre_mm_projector_norm.weight", (128,)),
            ("patch_merger.merging_layer.weight", (128, 128)),
            ("vision_language_adapter.w_in.weight", (dim, 128)),
            ("mtp_norm.weight", (dim,)),
            ("mtp_linear.weight", (dim, dim * 2)),
            ("mtp_layers.0.attention_norm.weight", (dim,)),
        ):
            add_bf16(shard2, vk, shp)
            skipped_expected.append(vk)

    meta1 = {"sushi_m5_provenance": "m5-pair1-v3-test"} if variant == "2.75bpw" else {}
    f1 = "consolidated-00001-of-00002.safetensors"
    f2 = "consolidated-00002-of-00002.safetensors"
    save_file(shard1, str(root / f1), metadata=meta1)
    save_file(shard2, str(root / f2), metadata=meta1)

    if include_index:
        wm = {k: f1 for k in shard1}
        wm.update({k: f2 for k in shard2})
        (root / "consolidated.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wm}, indent=2),
            encoding="utf-8",
        )

    return {
        "shard1": shard1,
        "shard2": shard2,
        "group_defs": group_defs,
        "skipped_expected": sorted(skipped_expected),
        "dim": dim,
        "vocab": vocab,
        "exp_latent": exp_latent,
        "exp_hidden": exp_hidden,
    }


@pytest.mark.parametrize(
    "variant,include_index,include_pair1_meta,stride",
    [
        ("1.75bpw", True, True, 4),
        ("2.75bpw", True, True, 4),
        ("2.75bpw", False, True, 3),
        ("1.75bpw", False, False, 4),
    ],
)
def test_m5_sushi_view_end_to_end(
    tmp_path: Path,
    variant: str,
    include_index: bool,
    include_pair1_meta: bool,
    stride: int,
):
    model_dir = tmp_path / f"sushi_{variant}_{include_index}_{include_pair1_meta}_{stride}"
    info = _build_synthetic_sushi_dir(
        model_dir,
        variant=variant,
        include_index=include_index,
        include_pair1_meta=include_pair1_meta,
        pair1_meta_stride=stride,
    )

    assert sv.is_mistral5_sushi_dir(model_dir)

    with sv.open_sushi_view(model_dir) as view:
        assert view.ARCH == "mistral5_sushi"
        assert view.format_name == "sushi-stq"
        assert view.tekken_path() == model_dir / "tekken.json"

        # params_dict strips quantization / converted / vision_encoder / sushi_mistral5_pack
        pdict = view.params_dict()
        for dropped in ("quantization", "converted", "vision_encoder", "sushi_mistral5_pack"):
            assert dropped not in pdict
        assert pdict["dim"] == info["dim"]
        assert pdict["hybrid_layer_pattern"] == "M-*E"

        # Vision & MTP skipped cleanly
        assert sorted(view.skipped) == info["skipped_expected"]

        # Float weights include conv1d and exclude all linears / embeddings / experts / vision / mtp
        floats = dict(view.iter_float_weights())
        assert "norm.weight" in floats
        assert "wide_residual_readout.read_logit" in floats
        assert "layers.0.attention.q_conv1d.weight" in floats
        assert "layers.0.attention.k_conv1d.weight" in floats
        assert "layers.0.attention.v_conv1d.weight" in floats
        assert "layers.0.attention.decay.A_log" in floats
        assert "layers.2.router_biases" in floats
        assert not any(k.startswith(("vision_", "patch_merger.", "pre_mm_", "mtp_")) for k in floats)

        # Linear release names exclude conv1d & tok_embeddings, include FAST6-G1, FAST8/FAST6 output, & BF16/F32 exact linears
        lin_names = set(view.linear_release_names())
        assert "layers.0.attention.q_conv1d.weight" not in lin_names
        assert "tok_embeddings.weight" not in lin_names
        assert "output.weight" in lin_names
        assert "layers.0.attention.wq.weight" in lin_names
        assert "layers.1.ffn.ffn.w1.weight" in lin_names
        assert "layers.2.gate.weight" in lin_names
        assert "layers.2.attention.indexer.wk.weight" in lin_names
        assert "layers.2.attention.indexer.weights_proj.weight" in lin_names

        # Check linear_part + row/col slicing parity
        p_wq = view.linear_part("layers.0.attention.wq.weight")
        assert isinstance(p_wq, sv.M5Fast6G1LinearPart)
        assert (p_wq.rows, p_wq.cols) == (view.linear_rows("layers.0.attention.wq.weight"), view.linear_cols("layers.0.attention.wq.weight"))
        p_wq_rc = view.linear_part("layers.0.attention.wq.weight", r0=16, r1=80, c0=128, c1=256)
        assert isinstance(p_wq_rc, sv.M5Fast6G1LinearPart) and p_wq_rc.col_offset == 128
        torch.testing.assert_close(p_wq_rc.dequantize_cpu(), p_wq.dequantize_cpu()[16:80, 128:256], atol=1e-6, rtol=1e-6)

        p_out = view.linear_part("output.weight")
        if variant == "1.75bpw":
            assert isinstance(p_out, sv.M5Fast8LinearPart)
        else:
            assert isinstance(p_out, sv.M5Fast6G1LinearPart)
        p_out_col = view.linear_part("output.weight", r0=8, r1=32, c0=128, c1=256)
        torch.testing.assert_close(p_out_col.dequantize_cpu(), p_out.dequantize_cpu()[8:32, 128:256], atol=1e-6, rtol=1e-6)

        p_gate = view.linear_part("layers.2.gate.weight")
        assert isinstance(p_gate, sv.M5DenseLinearPart)

        # Embeddings: shape, type, full + sliced + chunked bit-exact BF16 words
        assert view.embedding_shape() == (info["vocab"], info["dim"])
        assert view.embedding_type == ("FAST8_G128" if variant == "1.75bpw" else "FAST6_G1")
        emb_full = view.embedding_bf16_words(rows_per_chunk=16)
        assert emb_full.shape == (info["vocab"], info["dim"]) and emb_full.dtype == torch.int16
        emb_slice = view.embedding_bf16_words(row_start=10, row_end=35, rows_per_chunk=7)
        assert torch.equal(emb_slice, emb_full[10:35])
        assert view.embedding_bf16_words(row_start=5, row_end=5).shape == (0, info["dim"])

        if variant == "1.75bpw":
            emb_ref = sv.fast8_dequant_cpu(
                info["shard1"]["tok_embeddings.weight"],
                info["shard1"]["tok_embeddings.scales"],
            ).to(torch.bfloat16).view(torch.int16)
        else:
            emb_ref = sv.fast6_g1_dequant_cpu(
                info["shard1"]["tok_embeddings.weight"],
                info["shard1"]["tok_embeddings.scales"],
            ).to(torch.bfloat16).view(torch.int16)
        assert torch.equal(emb_full, emb_ref)

        # MoE PAIR1 experts: group reconstruction, full & TP-sharded forward parity
        assert view.moe_sublayers() == [2]
        groups = view.moe_group_specs(2)
        assert len(groups) == 3
        assert [(g.expert_start, g.count, g.hidden_dim) for g in groups] == [(0, 2, 256), (2, 3, 128), (5, 1, 256)]

        # Both keyword `clamp=None` and positional `clamp=16.0` must work
        relu2 = view.build_experts(2, clamp=None, round_dtype=None)
        relu2_pos = view.build_experts(2, 16.0, "cpu", None)
        assert (relu2.E, relu2.L, relu2.F) == (6, info["exp_latent"], info["exp_hidden"])
        assert (relu2_pos.E, relu2_pos.L, relu2_pos.F) == (6, info["exp_latent"], info["exp_hidden"])

        # Verify expert 3 (belongs to g1, slot 1, hidden_dim=128) matches raw shard2 g1 tensors directly!
        s2 = info["shard2"]
        g1_n1 = info["group_defs"][1][2]
        w1_e3_ref = sv.pair1_dequant_cpu(
            s2["layers.2.experts.g1.w1.trellis_pm"][1],
            s2["layers.2.experts.g1.w1.suh"][1],
            s2["layers.2.experts.g1.w1.svh"][1],
            info["exp_latent"], 128, g1_n1,
        )
        w1_e3_got, w2_e3_got = relu2.dense(3)
        torch.testing.assert_close(w1_e3_got[:128, :], w1_e3_ref, atol=0.0, rtol=0.0)
        assert float(w1_e3_got[128:, :].abs().max()) == 0.0
        assert float(w2_e3_got[:, 128:].abs().max()) == 0.0

        # TP-sharded build_experts across 2 ranks (split right across group g1!)
        rng_x = np.random.default_rng(99)
        z = torch.from_numpy(rng_x.standard_normal((3, info["exp_latent"])).astype(np.float32))
        ids = torch.tensor([[0, 3], [2, 5], [1, 4]], dtype=torch.int32)
        wts = torch.tensor([[0.7, 0.3], [0.4, 0.6], [0.5, 0.5]], dtype=torch.float32)

        y_full = relu2.run(z, ids, wts)
        r0 = view.build_experts(2, round_dtype=None, expert_indices=range(0, 3), expert_offset=0, global_num_experts=6)
        r1 = view.build_experts(2, round_dtype=None, expert_indices=range(3, 6), expert_offset=3, global_num_experts=6)
        torch.testing.assert_close(r0.run(z, ids, wts) + r1.run(z, ids, wts), y_full, atol=1e-5, rtol=1e-5)

        tc = view.type_counts()
        assert tc.get("FAST6_G1", 0) > 0
        assert any(k.startswith("PAIR1_N") for k in tc)


def test_is_mistral5_sushi_dir_negative_cases(tmp_path: Path):
    from safetensors.numpy import save_file

    # 1. Non-existent or empty directory
    assert not sv.is_mistral5_sushi_dir(tmp_path / "does_not_exist")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert not sv.is_mistral5_sushi_dir(empty)

    # 2. Stock MXFP8/MXFP4 Mistral 5 directory must NOT be detected as Sushi-STQ
    stock = tmp_path / "stock_m5"
    stock.mkdir()
    (stock / "params.json").write_text(
        json.dumps({"dim": 256, "vocab_size": 64, "hybrid_layer_pattern": "M-*E", "quantization": {"format": "mxfp8"}}),
        encoding="utf-8",
    )
    save_file(
        {
            "tok_embeddings.weight": np.zeros((64, 256), dtype=np.float16),
            "layers.0.attention.wq.weight": np.zeros((256, 256), dtype=np.uint8),
            "layers.0.attention.wq.qscale_weight": np.ones((256, 8), dtype=np.uint8),
            "layers.2.experts.0.w1.weight": np.zeros((256, 64), dtype=np.uint8),
        },
        str(stock / "consolidated-00001.safetensors"),
    )
    assert not sv.is_mistral5_sushi_dir(stock)

    # 3. Non-Mistral5 model with params.json
    other = tmp_path / "other_model"
    other.mkdir()
    (other / "params.json").write_text(json.dumps({"dim": 256, "n_layers": 2}), encoding="utf-8")
    save_file({"w.weight": np.zeros((4, 4), dtype=np.float32)}, str(other / "model.safetensors"))
    assert not sv.is_mistral5_sushi_dir(other)


# ---------------------------------------------------------------------------
# 5. CUDA kernel C ABI export verification (CPU-only static check)
# ---------------------------------------------------------------------------


def test_cuda_kernel_abi_exports_match_bindings():
    cu_path = sv._KERNEL_SRC
    assert cu_path.is_file(), f"Missing CUDA kernel source: {cu_path}"
    src = cu_path.read_text(encoding="utf-8")
    exported = set(re.findall(r'extern\s+"C"\s+SUSHI_API\s+int\s+(\w+)\s*\(', src))
    expected = {
        "sushi_sm64_fwht128_bf16",
        "sushi_sm64_fwht128_f32",
        "sushi_fast6_g1_dequant_bf16",
        "sushi_fast6_g1_dequant_rot_bf16",
        "sushi_fast6_g1_gemv_bf16",
        "sushi_fast6_g1_gemv_f32",
        "sushi_fast8_dequant_bf16",
        "sushi_fast8_dequant_rot_bf16",
        "sushi_fast8_gemv_bf16",
        "sushi_fast8_gemv_f32",
        "sushi_pair1_moe_had_in_bf16",
        "sushi_pair1_moe_had_in_f32",
        "sushi_pair1_moe_had_out_f32",
        "sushi_pair1_moe_gemv_core",
        "sushi_pair1_moe_gemv_bf16",
        "sushi_pair1_moe_gemv_f32",
        "sushi_pair1_moe_dequant_bf16",
        "sushi_pair1_moe_dequant_f16",
    }
    assert exported == expected
