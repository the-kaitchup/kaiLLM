# SPDX-License-Identifier: Apache-2.0
"""CPU unit and integration tests for Mistral 5 OXIL-Q3 and OXIL-Q2.5-FITQ support.

Run without touching the GPU:
    CUDA_VISIBLE_DEVICES="" /home/ubuntu/quant-mistral5/.venv-gpu/bin/python -m pytest tests/test_mistral5_oxil.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file as st_save_np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vllm_gguf_plugin.mistral5.experts import Relu2Experts, clamped_relu2, route  # noqa: E402
from vllm_gguf_plugin.mistral5.oxil_view import (  # noqa: E402
    ARCH,
    FITQ_CENTRE,
    FITQ_CODE_ID_TO_NAME,
    FITQ_CODE_NAME_TO_ID,
    FITQ_STEP_K0,
    FITQ_STEP_K1,
    FITQ_SYAV_K,
    FITQ_TILE_WORDS,
    M5DenseLinearPart,
    M5MXFP8LinearPart,
    M5OxilView,
    OxilAffineExpertStage,
    OxilFITQExpertStage,
    decode_fitq_ring_np,
    decode_fitq_tiles_repacked_np,
    dequantize_fitq_matrix_cpu,
    dequantize_mxfp8_cpu,
    fwht_block,
    is_mistral5_oxil_dir,
    pack_fitq_signs,
    pack_oxil_q3_cpu,
    quantize_mxfp8_cpu,
    repack_fitq_tile_words,
    unpack_fitq_signs,
    unpack_oxil_q3_cpu,
    unrepack_fitq_tile_words,
)


# ====================================================================================================
# Independent scalar reference helpers (for bit-exact oracle verification)
# ====================================================================================================

def _scalar_fp8_e4m3fn(b: int) -> float:
    s = -1.0 if (b & 0x80) else 1.0
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 15 and m == 7:
        return 0.0
    if e == 0:
        return float(np.float32(s * m * (2.0 ** -9)))
    return float(np.float32(s * (1.0 + m / 8.0) * (2.0 ** (e - 7))))


def _scalar_ue8m0(e: int) -> float:
    if e == 0 or e == 255:
        return 0.0
    return float(np.float32(2.0 ** (e - 127)))


def _scalar_q3_dequant(qweight: np.ndarray, scales: np.ndarray, biases: np.ndarray, cols: int, gs: int) -> np.ndarray:
    rows = qweight.shape[0]
    out = np.empty((rows, cols), dtype=np.float32)
    n_triplets = cols // 8
    for r in range(rows):
        for t in range(n_triplets):
            u24 = (
                int(qweight[r, 3 * t])
                | (int(qweight[r, 3 * t + 1]) << 8)
                | (int(qweight[r, 3 * t + 2]) << 16)
            )
            g = (t * 8) // gs
            sc = float(scales[r, g])
            bi = float(biases[r, g])
            for j in range(8):
                q = (u24 >> (3 * j)) & 7
                out[r, t * 8 + j] = np.float32(q * sc + bi)
    return out


def _hadamard_matrix(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def _simulate_cuda_fitq_load_and_step(repacked: np.ndarray, rows: int, cols: int, cid: int) -> np.ndarray:
    """Pure Python mirror of ``m5_oxil_moe.cu`` ``fitq_load_group_words`` + ``fitq_step_d``
    directly on repacked uint32 words to prove bit-exactness of the CUDA indexing & math."""
    u32 = lambda x: int(x) & 0xFFFFFFFF
    w_words = FITQ_TILE_WORDS[cid]
    n_tiles = rows // 16
    k_tiles = cols // 16
    out = np.empty((rows, cols), dtype=np.uint8)
    n_cg = (k_tiles + 31) // 32

    for tr in range(n_tiles):
        tr_base = tr * k_tiles * w_words
        for cg in range(n_cg):
            tile_off = cg * 32
            gw = min(32, k_tiles - tile_off)
            grp_base = tr_base + tile_off * w_words

            def ld_u4(plane: int, tc: int) -> tuple[int, int, int, int]:
                off = grp_base + (plane * gw + tc) * 4
                return (
                    int(repacked[off]),
                    int(repacked[off + 1]),
                    int(repacked[off + 2]),
                    int(repacked[off + 3]),
                )

            for tc in range(gw):
                for g in range(4):
                    c = [0] * 7
                    f = [0] * 8
                    if cid == 7:
                        if g == 0:
                            c0 = ld_u4(0, tc)
                            c2 = ld_u4(2, tc)
                            c[0], c[1], c[2], c[3] = c2[3], c0[0], c0[1], c0[2]
                        elif g == 1:
                            c0, c1 = ld_u4(0, tc), ld_u4(1, tc)
                            c[0], c[1], c[2], c[3] = c0[2], c0[3], c1[0], c1[1]
                        elif g == 2:
                            c1, c2 = ld_u4(1, tc), ld_u4(2, tc)
                            c[0], c[1], c[2], c[3] = c1[1], c1[2], c1[3], c2[0]
                        else:
                            c2 = ld_u4(2, tc)
                            c[0], c[1], c[2], c[3] = c2[0], c2[1], c2[2], c2[3]
                    else:
                        lead = ld_u4(g, tc)
                        if cid == 0:
                            prev = ld_u4((g + 3) & 3, tc)
                            c[0], c[1], c[2], c[3], c[4] = prev[3], lead[0], lead[1], lead[2], lead[3]
                        elif cid == 1:
                            e4 = ld_u4(4, tc)
                            prev = e4[3] if g == 0 else e4[g - 1]
                            cur5 = e4[g]
                            c[0], c[1], c[2], c[3], c[4], c[5] = prev, lead[0], lead[1], lead[2], lead[3], cur5
                        elif cid == 2:
                            e_cur = ld_u4(4 + (g >> 1), tc)
                            e_prv = ld_u4(4 + (((g + 3) & 3) >> 1), tc)
                            c[0] = e_prv[3] if (g & 1) == 0 else e_prv[1]
                            c[1], c[2], c[3], c[4] = lead
                            c[5] = e_cur[0] if (g & 1) == 0 else e_cur[2]
                            c[6] = e_cur[1] if (g & 1) == 0 else e_cur[3]
                        elif cid == 3:
                            f[0], f[1], f[2], f[3] = lead
                            if g == 0:
                                c0, c2 = ld_u4(4, tc), ld_u4(6, tc)
                                c[0], c[1], c[2], c[3] = c2[3], c0[0], c0[1], c0[2]
                            elif g == 1:
                                c0, c1 = ld_u4(4, tc), ld_u4(5, tc)
                                c[0], c[1], c[2], c[3] = c0[2], c0[3], c1[0], c1[1]
                            elif g == 2:
                                c1, c2 = ld_u4(5, tc), ld_u4(6, tc)
                                c[0], c[1], c[2], c[3] = c1[1], c1[2], c1[3], c2[0]
                            else:
                                c2 = ld_u4(6, tc)
                                c[0], c[1], c[2], c[3] = c2
                        elif cid == 4:
                            f[0], f[1], f[2], f[3] = lead
                            cg4 = ld_u4(4 + g, tc)
                            pr4 = ld_u4(4 + ((g + 3) & 3), tc)
                            c[0], c[1], c[2], c[3], c[4] = pr4[3], cg4[0], cg4[1], cg4[2], cg4[3]
                        elif cid == 5:
                            f[0], f[1], f[2], f[3] = lead
                            if g == 0:
                                a, b, p9 = ld_u4(4, tc), ld_u4(5, tc), ld_u4(9, tc)
                                f[4], f[5] = a[0], a[1]
                                c[0], c[1], c[2], c[3], c[4] = p9[3], a[2], a[3], b[0], b[1]
                            elif g == 1:
                                a, b = ld_u4(5, tc), ld_u4(6, tc)
                                f[4], f[5] = a[2], a[3]
                                c[0], c[1], c[2], c[3], c[4] = a[1], b[0], b[1], b[2], b[3]
                            elif g == 2:
                                a, b, p6 = ld_u4(7, tc), ld_u4(8, tc), ld_u4(6, tc)
                                f[4], f[5] = a[0], a[1]
                                c[0], c[1], c[2], c[3], c[4] = p6[3], a[2], a[3], b[0], b[1]
                            else:
                                a, b = ld_u4(8, tc), ld_u4(9, tc)
                                f[4], f[5] = a[2], a[3]
                                c[0], c[1], c[2], c[3], c[4] = a[1], b[0], b[1], b[2], b[3]
                        else:  # cid == 6
                            fhi = ld_u4(4 + 2 * g, tc)
                            cg6 = ld_u4(5 + 2 * g, tc)
                            pr6 = ld_u4(5 + 2 * ((g + 3) & 3), tc)
                            f[0], f[1], f[2], f[3] = lead
                            f[4], f[5], f[6], f[7] = fhi
                            c[0], c[1], c[2], c[3], c[4] = pr6[3], cg6[0], cg6[1], cg6[2], cg6[3]

                    for s in range(16):
                        p = s & 3
                        if cid == 0:
                            wi, sh = (s + 1) >> 2, ((s + 1) & 3) * 8
                            win = c[wi] if sh == 0 else u32((c[wi] << sh) | (c[wi + 1] >> (32 - sh)))
                            r1 = u32(win * FITQ_SYAV_K[p])
                            y = r1 & 0x87878787
                            d = u32(u32(y + u32(y << 4)) + r1)
                        elif cid == 1:
                            bit = 10 * (s + 1)
                            wi, sh = bit >> 5, bit & 31
                            win = c[wi] if sh == 0 else u32((c[wi] << sh) | (c[wi + 1] >> (32 - sh)))
                            r1 = u32(win * FITQ_SYAV_K[p])
                            y = r1 & 0x87878787
                            d = u32(u32(y + u32(y << 4)) + r1)
                        elif cid == 2:
                            bit = 12 * (s + 1)
                            wi, sh = bit >> 5, bit & 31
                            win = c[wi] if sh == 0 else u32((c[wi] << sh) | (c[wi + 1] >> (32 - sh)))
                            r1 = u32(win * FITQ_SYAV_K[p])
                            y = r1 & 0x87878787
                            d = u32(u32(y + u32(y << 4)) + r1)
                        elif cid == 3:
                            bit = 8 + 6 * (s + 1)
                            wi, sh = bit >> 5, bit & 31
                            win = ((c[wi] >> (8 - sh)) & 0x00FFFFFF) if sh <= 8 else (
                                u32((c[wi] << sh) | (c[wi + 1] >> (32 - sh))) >> 8
                            )
                            a = u32(win * FITQ_STEP_K0[p])
                            cv = u32((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F))
                            fv = (f[s >> 2] >> (2 * p)) & 0x03030303
                            d = u32(cv + u32(fv << 2))
                        elif cid == 4:
                            wi, sh = (s + 1) >> 2, ((s + 1) & 3) * 8
                            win = c[wi] if sh == 0 else u32((c[wi] << sh) | (c[wi + 1] >> (32 - sh)))
                            a = u32(win * FITQ_STEP_K0[p])
                            b = u32(win * FITQ_STEP_K1[p])
                            cv = u32((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F))
                            fv = (f[s >> 2] >> (2 * p)) & 0x03030303
                            d = u32(cv + u32(fv << 2))
                        elif cid == 5:
                            wi, sh = (s + 1) >> 2, ((s + 1) & 3) * 8
                            win = c[wi] if sh == 0 else u32((c[wi] << sh) | (c[wi + 1] >> (32 - sh)))
                            a = u32(win * FITQ_STEP_K0[p])
                            b = u32(win * FITQ_STEP_K1[p])
                            cv = u32((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F))
                            fb = 0 if s < 8 else 3
                            u0, u1, u2 = f[fb], f[fb + 1], f[fb + 2]
                            m = s & 7
                            if m == 0:
                                fv = u0 & 0x07070707
                            elif m == 1:
                                fv = (u0 >> 3) & 0x07070707
                            elif m == 2:
                                fv = u1 & 0x07070707
                            elif m == 3:
                                fv = (u1 >> 3) & 0x07070707
                            elif m == 4:
                                fv = u2 & 0x07070707
                            elif m == 5:
                                fv = (u2 >> 3) & 0x07070707
                            elif m == 6:
                                fv = ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)
                            else:
                                fv = ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)
                            d = u32(u32(cv << 2) + u32(u32(fv << 3) - fv))
                        elif cid == 7:
                            bit = 8 + 6 * (s + 1)
                            wi, sh = bit >> 5, bit & 31
                            win = ((c[wi] >> (8 - sh)) & 0x00FFFFFF) if sh <= 8 else (
                                u32((c[wi] << sh) | (c[wi + 1] >> (32 - sh))) >> 8
                            )
                            r1 = u32(win * FITQ_SYAV_K[p])
                            y = r1 & 0x87878787
                            d = u32(u32(y + u32(y << 4)) + r1)
                        else:  # cid == 6
                            wi, sh = (s + 1) >> 2, ((s + 1) & 3) * 8
                            win = c[wi] if sh == 0 else u32((c[wi] << sh) | (c[wi + 1] >> (32 - sh)))
                            a = u32(win * FITQ_STEP_K0[p])
                            b = u32(win * FITQ_STEP_K1[p])
                            cv = u32((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F))
                            fv = (f[s >> 1] >> (4 * (s & 1))) & 0x0F0F0F0F
                            d = u32(u32(cv << 2) + fv + u32(fv << 1))

                        r_abs = tr * 16 + g * 4 + (s >> 2)
                        c_abs = (tile_off + tc) * 16 + p * 4
                        out[r_abs, c_abs] = d & 0xFF
                        out[r_abs, c_abs + 1] = (d >> 8) & 0xFF
                        out[r_abs, c_abs + 2] = (d >> 16) & 0xFF
                        out[r_abs, c_abs + 3] = (d >> 24) & 0xFF
    return out


# ====================================================================================================
# 1. MXFP8 & Dense LinearPart tests
# ====================================================================================================

def test_mxfp8_exact_e4m3fn_and_ue8m0_all_256_values():
    # Every byte pattern 0..255 for FP8 E4M3FN at scale 1.0 (e8m0=127)
    w_all = torch.arange(256, dtype=torch.uint8).reshape(1, 256)
    s_one = torch.full((1, 8), 127, dtype=torch.uint8)
    got = dequantize_mxfp8_cpu(w_all, s_one).reshape(-1).tolist()
    exp = [_scalar_fp8_e4m3fn(b) for b in range(256)]
    assert got == exp
    assert got[0x38] == 1.0
    assert got[0xB8] == -1.0
    assert got[0x7E] == 448.0
    assert got[0xFE] == -448.0
    assert got[0x7F] == 0.0 and got[0xFF] == 0.0

    # Every byte pattern 0..255 for UE8M0 at FP8 weight 1.0 (0x38)
    w_one = torch.full((256, 32), 0x38, dtype=torch.uint8)
    s_all = torch.arange(256, dtype=torch.uint8).reshape(256, 1)
    got_s = dequantize_mxfp8_cpu(w_one, s_all)[:, 0].tolist()
    exp_s = [_scalar_ue8m0(e) for e in range(256)]
    assert got_s == exp_s
    assert got_s[0] == 0.0
    assert got_s[127] == 1.0
    assert got_s[128] == 2.0
    assert got_s[126] == 0.5
    assert got_s[255] == 0.0


def test_mxfp8_linear_part_forward_and_tp_slicing():
    torch.manual_seed(42)
    rows, cols = 48, 128
    w_orig = torch.randn(rows, cols) * 1.5
    w_u8, s_u8 = quantize_mxfp8_cpu(w_orig)
    part = M5MXFP8LinearPart(w_u8, s_u8)

    assert (part.rows, part.cols) == (rows, cols)
    assert part.nbytes == rows * cols + rows * (cols // 32)
    w_ref = part.dequantize_cpu()
    assert torch.allclose(w_ref, w_orig, atol=0.15, rtol=0.12)

    # Forward in BF16, F16, F32 and fp32=True (2D, 3D, and empty)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        x = torch.randn(2, 5, cols, dtype=dt)
        y = part(x, fp32=False)
        assert y.shape == (2, 5, rows) and y.dtype == dt
        ref = (x.float() @ w_ref.t()).to(dt)
        assert torch.equal(y, ref)
        y32 = part(x, fp32=True)
        assert y32.shape == (2, 5, rows) and y32.dtype == torch.float32
        assert torch.allclose(y32, x.float() @ w_ref.t(), atol=1e-5, rtol=1e-5)

    empty = part(torch.empty(0, cols, dtype=torch.bfloat16))
    assert empty.shape == (0, rows) and empty.dtype == torch.bfloat16

    # RowParallel / ColumnParallel TP slicing: row slice + aligned col slice + unaligned col slice
    x = torch.randn(4, cols, dtype=torch.float32)
    full_y = part(x, fp32=True)

    r_lo = part.slice_rows(0, 16)
    r_hi = part.slice_rows(16, rows)
    assert isinstance(r_lo, M5MXFP8LinearPart) and isinstance(r_hi, M5MXFP8LinearPart)
    assert torch.allclose(torch.cat([r_lo(x, fp32=True), r_hi(x, fp32=True)], dim=-1), full_y, atol=1e-6)

    # Aligned column slice (32-col aligned -> stays MXFP8, zero re-quantization)
    c_lo = part.slice_cols(0, 64)
    c_hi = part.slice_cols(64, cols)
    assert isinstance(c_lo, M5MXFP8LinearPart) and isinstance(c_hi, M5MXFP8LinearPart)
    assert torch.allclose(c_lo(x[:, :64], fp32=True) + c_hi(x[:, 64:], fp32=True), full_y, atol=1e-5)

    # Unaligned column slice (not divisible by 32 -> exact CPU dequant fallback to M5DenseLinearPart)
    u_lo = part.slice_cols(0, 20, fp32_fallback=True)
    u_hi = part.slice_cols(20, cols, fp32_fallback=True)
    assert isinstance(u_lo, M5DenseLinearPart) and isinstance(u_hi, M5DenseLinearPart)
    assert torch.allclose(u_lo(x[:, :20], fp32=True) + u_hi(x[:, 20:], fp32=True), full_y, atol=1e-5)


def test_dense_linear_part_forward_and_slicing():
    torch.manual_seed(7)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    part = M5DenseLinearPart(w)
    assert (part.rows, part.cols, part.nbytes) == (32, 64, 32 * 64 * 2)
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    y = part(x, fp32=False)
    assert y.dtype == torch.bfloat16
    assert torch.allclose(y.float(), x.float() @ w.float().t(), atol=1e-2, rtol=1e-2)
    y32 = part(x, fp32=True)
    assert y32.dtype == torch.float32
    assert torch.allclose(y32, x.float() @ w.float().t(), atol=1e-5, rtol=1e-5)
    assert torch.equal(part.slice_rows(4, 12).dequantize_cpu(), w[4:12].float())
    assert torch.equal(part.slice_cols(8, 24).dequantize_cpu(), w[:, 8:24].float())


# ====================================================================================================
# 2. OXIL-Q3 3-bit affine tests
# ====================================================================================================

@pytest.mark.parametrize("gs,sb_dtype", [(64, torch.bfloat16), (32, torch.float16), (128, torch.bfloat16)])
def test_oxil_q3_bit_unpacking_parity(gs: int, sb_dtype: torch.dtype):
    rng = np.random.default_rng(100 + gs)
    rows, cols = 16, 128
    qweight = rng.integers(0, 256, size=(rows, (cols // 8) * 3), dtype=np.uint8)
    scales_t = (torch.from_numpy(rng.uniform(0.01, 0.5, size=(rows, cols // gs)).astype(np.float32))).to(sb_dtype)
    biases_t = (torch.from_numpy(rng.uniform(-1.0, 1.0, size=(rows, cols // gs)).astype(np.float32))).to(sb_dtype)

    got = unpack_oxil_q3_cpu(torch.from_numpy(qweight), scales_t, biases_t, cols=cols, group_size=gs)
    ref = torch.from_numpy(
        _scalar_q3_dequant(qweight, scales_t.float().numpy(), biases_t.float().numpy(), cols, gs)
    )
    assert torch.equal(got, ref)


def test_oxil_q3_pack_unpack_and_stage_relu2_parity():
    torch.manual_seed(123)
    E, F, L = 6, 64, 128
    w1_f = torch.randn(E, F, L) * 0.4
    w2_f = torch.randn(E, L, F) * 0.4
    qw1, sc1, bi1 = pack_oxil_q3_cpu(w1_f, group_size=64)
    qw2, sc2, bi2 = pack_oxil_q3_cpu(w2_f, group_size=64)

    up = OxilAffineExpertStage(qw1, sc1, bi1, F, L, group_size=64)
    down = OxilAffineExpertStage(qw2, sc2, bi2, L, F, group_size=64)
    assert up.E == E and (up.rows, up.cols) == (F, L)
    assert up.nbytes == qw1.numel() + sc1.numel() * 2 + bi1.numel() * 2

    # Direct stage run with shared=True, shared=False, padding slot (-1), and empty batch
    z = torch.randn(3, L, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2, -1], [5, 1, 2], [0, 0, 4]], dtype=torch.int32)
    h = up.run(z, ids, shared=True)
    assert h.shape == (9, F) and h.dtype == torch.float32
    assert torch.equal(h[2], torch.zeros(F))
    for t in range(3):
        for s in range(3):
            e = int(ids[t, s])
            if e >= 0:
                ref = z[t].float() @ up.dense(e).t()
                assert torch.allclose(h[t * 3 + s], ref, atol=1e-5, rtol=1e-5)

    assert up.run(torch.empty(0, L), torch.empty(0, 2, dtype=torch.int32), shared=True).shape == (0, F)

    # Full Relu2Experts end-to-end parity against exact scalar FP32 reference
    experts = Relu2Experts(up, down, clamp=16.0)
    logits = torch.randn(3, E)
    rbias = torch.randn(E) * 0.1
    weights, r_ids = route(logits, rbias, top_k=2, routed_scale=3.16)
    out = experts.run(z, r_ids, weights)

    ref_out = torch.zeros(3, L, dtype=torch.float32)
    for t in range(3):
        for s in range(2):
            e = int(r_ids[t, s])
            w1_e, w2_e = experts.dense(e)
            mid = clamped_relu2(z[t].float() @ w1_e.t(), clamp=16.0)
            if z.dtype in (torch.bfloat16, torch.float16):
                mid = mid.to(z.dtype).float()
            ref_out[t] += float(weights[t, s]) * (mid @ w2_e.t())
    assert torch.allclose(out, ref_out, atol=1e-4, rtol=1e-4)

    # Sharded TP/EP Relu2Experts sums identically across 2 ranks
    up0 = OxilAffineExpertStage(qw1[:3], sc1[:3], bi1[:3], F, L, group_size=64)
    dn0 = OxilAffineExpertStage(qw2[:3], sc2[:3], bi2[:3], L, F, group_size=64)
    up1 = OxilAffineExpertStage(qw1[3:], sc1[3:], bi1[3:], F, L, group_size=64)
    dn1 = OxilAffineExpertStage(qw2[3:], sc2[3:], bi2[3:], L, F, group_size=64)
    ex0 = Relu2Experts(up0, dn0, clamp=16.0, expert_offset=0, global_num_experts=E)
    ex1 = Relu2Experts(up1, dn1, clamp=16.0, expert_offset=3, global_num_experts=E)
    assert torch.allclose(ex0.run(z, r_ids, weights) + ex1.run(z, r_ids, weights), out, atol=1e-5, rtol=1e-5)


# ====================================================================================================
# 3. OXIL-FITQ v1.0 / oQh v2 tests (official §6.8 vectors, repack, FWHT, mixed-code MoE)
# ====================================================================================================

# Official FITQ v1.0 §6.8 test vectors (from oxil/crates/oxil-models/tests/fixtures/fitq/section_6_8_vectors.txt)
_FITQ_BASE_WORDS = [
    0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
    0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
    0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
    0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9, 0xEA8E0D84, 0x4CED9B7B, 0x0FD213FA, 0xF803D0AC,
    0xC0D42547, 0xCBE00859, 0x9782E8AC, 0x9876B107, 0x8498B3AC, 0xCF42219A, 0xE555A062, 0x7A60D10E,
    0x686504EE, 0xD7ECB2D2, 0x776C9329, 0x4431F40D, 0x2CBD43F5, 0x1CB79314, 0x3479EBBE, 0x28CBC819,
]

_FITQ_SPEC_256 = [
    ("t2",   16, 32953, 0x0043D88E, [18, 167, 117, 147, 24, 207, 108, 84],
     0x3C99E99B, [0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD, 0xBE87C7B6]),
    ("t2p5", 20, 31815, 0x003F11F1, [148, 86, 115, 106, 90, 81, 219, 165],
     0x3CA84241, [0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B, 0x3F22568A, 0x3E876E60]),
    ("t3",   24, 33981, 0x0040FF36, [246, 172, 230, 149, 124, 140, 148, 104],
     0x3CAB35F1, [0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7]),
    ("t3p5", 28,  5395, 0x000A6906, [6, 14, 24, 21, 13, 13, 39, 31],
     0x3E14F4B8, [0xBF3A2642, 0xBEADBD4F, 0x3E14EB69, 0x00000000, 0xBEC68F36, 0xBEC68F36, 0x3F5F611D, 0x3EF83304]),
    ("t4",   32,  7444, 0x000E8E63, [32, 31, 20, 36, 16, 31, 45, 43],
     0x3DF62ACF, [0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092]),
    ("t5",   40, 29464, 0x00395CEA, [110, 134, 108, 163, 78, 108, 139, 131],
     0x3D073D59, [0xBD4ACF58, 0x3E5BB5F4, 0xBD92794E, 0x3F089D72, 0xBECDA073, 0xBD92794E, 0x3E8A05FF, 0x3E39E8BB]),
    ("t6",   48, 29236, 0x0038D490, [102, 110, 116, 167, 91, 120, 156, 160],
     0x3D16A4F8, [0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF]),
]


@pytest.mark.parametrize("code_name,n_words,exp_sum,exp_check,q_prefix,unit_bits,w_bits", _FITQ_SPEC_256)
def test_fitq_section_6_8_official_vectors(code_name, n_words, exp_sum, exp_check, q_prefix, unit_bits, w_bits):
    words = np.array(_FITQ_BASE_WORDS[:n_words], dtype=np.uint32)
    q = decode_fitq_ring_np(words, 256, code_name)
    assert q.tolist()[:8] == q_prefix
    assert int(q.astype(np.uint64).sum()) == exp_sum
    got_check = int(np.sum((np.arange(1, 257, dtype=np.uint64) * q.astype(np.uint64))) & 0xFFFFFFFF)
    assert got_check == exp_check

    # Verify rotated weight fp32 bits at srow = 0x3555 (float16)
    unit = np.uint32(unit_bits).view(np.float32)
    srow = np.uint16(0x3555).view(np.float16).astype(np.float32)
    cid = FITQ_CODE_NAME_TO_ID[code_name]
    centre = np.float32(FITQ_CENTRE[cid])
    got_w = [int(((np.float32(qv) - centre) * unit * srow).view(np.uint32)) for qv in q[:8]]
    assert got_w == w_bits


def test_fitq_all_zero_invariant_all_8_codes():
    for cid, name in FITQ_CODE_ID_TO_NAME.items():
        q = decode_fitq_ring_np(np.zeros(FITQ_TILE_WORDS[cid], dtype=np.uint32), 256, cid)
        assert np.all(q == 0), f"{name}: all-zero tile must decode to all zeros"


@pytest.mark.parametrize("cid", [7, 0, 1, 2, 3, 4, 5, 6])
def test_fitq_repack_unrepack_and_cuda_load_step_bit_exact(cid: int):
    rng = np.random.default_rng(1000 + cid)
    # Include K=768 (48 tiles = 32 + 16 partial col-group, matching Mistral 5 w1!)
    for rows, cols in [(16, 48), (32, 768)]:
        n_tiles, k_tiles = rows // 16, cols // 16
        w_words = FITQ_TILE_WORDS[cid]
        canonical = rng.integers(0, 0xFFFFFFFF, size=(n_tiles, k_tiles, w_words), dtype=np.uint32)
        repacked = repack_fitq_tile_words(canonical, rows, cols, cid)
        rt = unrepack_fitq_tile_words(repacked, rows, cols, cid)
        assert np.array_equal(rt, canonical)

        # Verify CUDA fitq_load_group_words + fitq_step_d exact mirror matches canonical decode bit-for-bit!
        if (rows, cols) == (16, 48):
            q_ref = decode_fitq_tiles_repacked_np(repacked, rows, cols, cid)
            q_cuda = _simulate_cuda_fitq_load_and_step(repacked, rows, cols, cid)
            assert np.array_equal(q_cuda, q_ref), f"CUDA step mismatch for code_id={cid}"


def test_fitq_sign_packing_and_fwht_orthogonality():
    rng = np.random.default_rng(77)
    for n in (16, 32, 768, 4096):
        flags = rng.integers(0, 2, size=n, dtype=np.uint8)
        words = pack_fitq_signs(flags)
        unpacked = unpack_fitq_signs(words, n)
        expected = np.where(flags != 0, -1.0, 1.0).astype(np.float32)
        assert np.array_equal(unpacked, expected)

    # Reject non-zero unused tail bits (§5.5)
    with pytest.raises(ValueError, match="unused high sign bits"):
        unpack_fitq_signs(np.array([0x00010000], dtype=np.uint32), 16)

    # FWHT matches explicit Kronecker Hadamard matrix and is involutory (H @ H == I)
    for blk in (1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        cols = max(blk, 128) if blk <= 128 else blk
        x = torch.randn(2, cols, dtype=torch.float64)
        y = fwht_block(x, blk)
        x_back = fwht_block(y, blk)
        assert torch.allclose(x_back, x, atol=1e-12, rtol=1e-12)
        if blk <= 256:
            H = torch.from_numpy(_hadamard_matrix(blk))
            ref = (x.reshape(2, cols // blk, blk) @ H.t()).reshape(2, cols)
            assert torch.allclose(y, ref, atol=1e-12, rtol=1e-12)


def _make_random_fitq_stage(
    codes: list[int],
    rows: int,
    cols: int,
    rot_in: int,
    rot_out: int,
    shared_isign: bool,
    seed: int,
) -> OxilFITQExpertStage:
    rng = np.random.default_rng(seed)
    E = len(codes)
    n_tiles = (rows // 16) * (cols // 16)
    word_parts = []
    offsets = [0]
    for cid in codes:
        canon = rng.integers(0, 0xFFFFFFFF, size=(n_tiles * FITQ_TILE_WORDS[cid],), dtype=np.uint32)
        rep = repack_fitq_tile_words(canon, rows, cols, cid)
        word_parts.append(rep)
        offsets.append(offsets[-1] + rep.size)
    words_slab = torch.from_numpy(np.concatenate(word_parts).view(np.int32).copy())
    rscale = torch.from_numpy(rng.uniform(0.002, 0.02, size=(E, rows)).astype(np.float32))
    if rot_in > 1:
        n_is = 1 if shared_isign else E
        is_arr = np.stack([pack_fitq_signs(rng.integers(0, 2, size=cols)) for _ in range(n_is)], axis=0)
        isign = torch.from_numpy(is_arr.view(np.int32).copy())
    else:
        isign = None
    if rot_out > 1:
        os_arr = np.stack([pack_fitq_signs(rng.integers(0, 2, size=rows)) for _ in range(E)], axis=0)
        osign = torch.from_numpy(os_arr.view(np.int32).copy())
    else:
        osign = None
    return OxilFITQExpertStage(
        words=words_slab,
        rscale=rscale,
        isign=isign,
        osign=osign,
        expert_codes=torch.tensor(codes, dtype=torch.uint8),
        word_offsets=torch.tensor(offsets, dtype=torch.int64),
        rows=rows,
        cols=cols,
        rot_in=rot_in,
        rot_out=rot_out,
        shared_isign=shared_isign,
    )


def test_fitq_mixed_code_stage_and_relu2_parity():
    # Heterogeneous codes across experts: t1p5(7), t2(0), t2p5(1), t3(2), t3p5(3), t4(4)
    codes_w1 = [7, 0, 1, 2, 3, 4]
    codes_w2 = [1, 2, 4, 3, 0, 7]
    F, L = 256, 256  # multiples of 128 and 256
    up = _make_random_fitq_stage(codes_w1, F, L, rot_in=256, rot_out=128, shared_isign=True, seed=11)
    down = _make_random_fitq_stage(codes_w2, L, F, rot_in=256, rot_out=128, shared_isign=False, seed=22)

    assert up.uniform_code == -1
    assert up.shared_isign is True
    assert down.shared_isign is False
    assert up.E == 6 and (up.rows, up.cols) == (F, L)

    # Verify direct stage run matches exact dense(e) matmul across all 6 heterogeneous codes
    torch.manual_seed(9)
    z = torch.randn(4, L, dtype=torch.float32)
    ids = torch.tensor([[0, 3, -1], [1, 4, 2], [5, 0, 4], [2, 5, 1]], dtype=torch.int32)
    h = up.run(z, ids, shared=True)
    assert h.shape == (12, F) and h.dtype == torch.float32
    assert torch.equal(h[2], torch.zeros(F))
    for t in range(4):
        for s in range(3):
            e = int(ids[t, s])
            if e >= 0:
                ref = z[t] @ up.dense(e).t()
                assert torch.allclose(h[t * 3 + s], ref, atol=1e-4, rtol=1e-4), f"w1 mismatch for expert {e} code {codes_w1[e]}"

    # Full Relu2Experts forward parity against scalar dense(e) oracle
    experts = Relu2Experts(up, down, clamp=16.0)
    logits = torch.randn(4, 6)
    weights, r_ids = route(logits, None, top_k=2, routed_scale=3.16)
    y = experts.run(z, r_ids, weights)

    ref_y = torch.zeros(4, L, dtype=torch.float32)
    for t in range(4):
        for s in range(2):
            e = int(r_ids[t, s])
            w1_e, w2_e = experts.dense(e)
            mid = clamped_relu2(z[t] @ w1_e.t(), clamp=16.0)
            ref_y[t] += float(weights[t, s]) * (mid @ w2_e.t())
    assert torch.allclose(y, ref_y, atol=1e-3, rtol=1e-3)


def test_fitq_stage_unrotated_and_t5_t6_codes():
    # Cover t5(5), t6(6) and rot_in=1 / rot_out=1 degenerate modes
    stage = _make_random_fitq_stage([5, 6], rows=32, cols=64, rot_in=1, rot_out=1, shared_isign=True, seed=55)
    x = torch.randn(2, 64, dtype=torch.float32)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    y = stage.run(x, ids, shared=True)
    for t in range(2):
        for s in range(2):
            e = int(ids[t, s])
            assert torch.allclose(y[t * 2 + s], x[t] @ stage.dense(e).t(), atol=1e-4, rtol=1e-4)


# ====================================================================================================
# 4. Synthetic end-to-end M5OxilView checkpoint tests (OXIL-Q3-MTP and OXIL-Q2.5-FITQ-MTP schemas)
# ====================================================================================================

def _mini_params(oxil_quant: dict | None = None) -> dict:
    p = {
        "dim": 64,
        "n_layers": 4,
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 32,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "hybrid_layer_pattern": "M-*E",  # sublayers: 0=GDP, 1=DenseFFN, 2=DSA+MoE (sublayer 2)
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"activation": "softplus", "lower_bound": None},
        },
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": True},
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 256,
            "num_shared_experts": 1,
            "expert_latent_dim": 256,
            "router_bias_space": "score",
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
        "mtp": {"n_layers": 1, "depth": 3},
        "vision_encoder": {"hidden_size": 32},
    }
    if oxil_quant is not None:
        p["oxil_quant"] = oxil_quant
    return p


def _bf16_np(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()


def _save_safetensors_pt(tensors: dict[str, torch.Tensor], path: Path) -> None:
    from safetensors.torch import save_file as st_save_pt

    st_save_pt(tensors, str(path))


def _build_synthetic_oxil_dir(tmp_path: Path, mode: str, *, include_oxil_quant: bool = True, include_oqh_json: bool = True) -> tuple[Path, dict]:
    """Create a 2-shard synthetic Mistral 5 OXIL checkpoint matching HF OXIL-Q3-MTP / OXIL-Q2.5-FITQ-MTP."""
    root = tmp_path / f"m5_{mode}"
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    D, H_FFN, V, E, L, F = 64, 128, 32, 4, 256, 256
    shard1: dict[str, torch.Tensor] = {}
    shard2: dict[str, torch.Tensor] = {}
    ground_truth: dict[str, torch.Tensor] = {}

    def add_mxfp8(dst: dict, prefix: str, rows: int, cols: int):
        w = torch.randn(rows, cols) * 0.5
        wu8, su8 = quantize_mxfp8_cpu(w)
        dst[f"{prefix}.weight"] = wu8
        dst[f"{prefix}.weight_scale"] = su8
        ground_truth[f"{prefix}.weight"] = dequantize_mxfp8_cpu(wu8, su8)

    # Trunk float parameters + dense linears + MXFP8 linears (exact HF key schema)
    shard1["norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    shard1["wide_residual_readout.read_logit"] = torch.tensor([0.1, -0.2, 0.3], dtype=torch.bfloat16)
    add_mxfp8(shard1, "output", V, D)
    emb = torch.randn(V, D, dtype=torch.bfloat16)
    shard2["tok_embeddings.weight"] = emb
    ground_truth["tok_embeddings.weight"] = emb

    # Sublayer 0: GDP
    shard1["layers.0.attention_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    shard1["layers.0.attention_connection.reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.0.attention_connection.writer.write_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.0.attention_connection.writer.discount.retention_logit"] = torch.ones(3, dtype=torch.bfloat16)
    shard1["layers.0.attention.decay.A_log"] = torch.zeros(2, dtype=torch.bfloat16)
    shard1["layers.0.attention.decay.dt_bias"] = torch.zeros(2, dtype=torch.bfloat16)
    shard1["layers.0.attention.q_conv1d.weight"] = torch.randn(64, 4, dtype=torch.bfloat16)
    shard1["layers.0.attention.k_conv1d.weight"] = torch.randn(192, 4, dtype=torch.bfloat16)
    shard1["layers.0.attention.v_conv1d.weight"] = torch.randn(192, 4, dtype=torch.bfloat16)
    shard1["layers.0.attention.o_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
    shard1["layers.0.attention.w_decay.weight"] = torch.randn(2, D, dtype=torch.bfloat16)
    shard1["layers.0.attention.w_beta.weight"] = torch.randn(6, D, dtype=torch.bfloat16)
    add_mxfp8(shard1, "layers.0.attention.wq", 64, D)
    add_mxfp8(shard1, "layers.0.attention.wk", 192, D)
    add_mxfp8(shard1, "layers.0.attention.wv", 192, D)
    add_mxfp8(shard1, "layers.0.attention.wo_gate", 64, D)
    add_mxfp8(shard1, "layers.0.attention.wo", D, 64)

    # Sublayer 1: Dense FFN
    shard1["layers.1.ffn_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    shard1["layers.1.ffn_connection.reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.1.ffn_connection.writer.write_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.1.ffn_connection.writer.discount.retention_logit"] = torch.ones(3, dtype=torch.bfloat16)
    add_mxfp8(shard1, "layers.1.ffn.ffn.w1", H_FFN, D)
    add_mxfp8(shard1, "layers.1.ffn.ffn.w2", D, H_FFN)

    # Sublayer 2: DSA + Shortcut MoE
    shard1["layers.2.attention_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    shard1["layers.2.attention_connection.reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.2.attention_connection.writer.write_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.2.attention_connection.writer.discount.retention_logit"] = torch.ones(3, dtype=torch.bfloat16)
    add_mxfp8(shard1, "layers.2.attention.wq", 64, D)
    add_mxfp8(shard1, "layers.2.attention.wk", 32, D)
    add_mxfp8(shard1, "layers.2.attention.wv", 32, D)
    add_mxfp8(shard1, "layers.2.attention.wo", D, 64)
    shard1["layers.2.attention.indexer.q_input_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    shard1["layers.2.attention.indexer.q_input_norm.bias"] = torch.zeros(D, dtype=torch.bfloat16)
    shard1["layers.2.attention.indexer.k_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
    shard1["layers.2.attention.indexer.k_norm.bias"] = torch.zeros(32, dtype=torch.bfloat16)
    add_mxfp8(shard1, "layers.2.attention.indexer.wq_b", 64, D)
    shard1["layers.2.attention.indexer.wk.weight"] = torch.randn(32, D, dtype=torch.bfloat16)
    shard1["layers.2.attention.indexer.weights_proj.weight"] = torch.randn(2, D, dtype=torch.bfloat16)
    shard1["layers.2.ffn_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    shard1["layers.2.ffn_connection.reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.2.ffn_connection.writer.write_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.2.ffn_connection.writer.discount.retention_logit"] = torch.ones(3, dtype=torch.bfloat16)
    shard1["layers.2.shortcut_moe_pre_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    shard1["layers.2.shortcut_moe_reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.2.gate.weight"] = torch.randn(E, D, dtype=torch.bfloat16)
    shard1["layers.2.router_biases"] = torch.randn(E, dtype=torch.float32)
    shard1["layers.2.routed_expert_down_proj.weight"] = torch.randn(L, D, dtype=torch.bfloat16)
    shard1["layers.2.routed_expert_norm.weight"] = torch.ones(L, dtype=torch.bfloat16)
    shard1["layers.2.routed_expert_up_proj.weight"] = torch.randn(D, L, dtype=torch.bfloat16)
    add_mxfp8(shard1, "layers.2.shared_experts.w1", 128, D)
    add_mxfp8(shard1, "layers.2.shared_experts.w2", D, 128)

    # Skipped vision & MTP tensors (exact HF naming)
    shard2["vision_encoder.blocks.0.attn.wq.weight"] = torch.zeros(32, 32, dtype=torch.bfloat16)
    shard2["mtp_layers.0.attention_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    shard2["mtp_layers.0.experts.0.w1.weight"] = torch.zeros(F, L // 2, dtype=torch.uint8)
    shard2["mtp_layers.0.experts.0.w1.weight_scale"] = torch.full((F, L // 32), 127, dtype=torch.uint8)
    shard2["mtp_linear.weight"] = torch.zeros(D, 2 * D, dtype=torch.uint8)
    shard2["mtp_linear.weight_scale"] = torch.full((D, (2 * D) // 32), 127, dtype=torch.uint8)
    shard2["mtp_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)

    oqh_tensors: dict[str, dict[str, str]] = {}
    if mode == "q3":
        for e in range(E):
            w1 = torch.randn(F, L) * 0.3
            w2 = torch.randn(L, F) * 0.3
            qw1, s1, b1 = pack_oxil_q3_cpu(w1, group_size=64)
            qw2, s2, b2 = pack_oxil_q3_cpu(w2, group_size=64)
            shard1[f"layers.2.experts.{e}.w1.qweight"] = qw1
            shard1[f"layers.2.experts.{e}.w1.scales"] = s1
            shard1[f"layers.2.experts.{e}.w1.biases"] = b1
            shard1[f"layers.2.experts.{e}.w2.qweight"] = qw2
            shard1[f"layers.2.experts.{e}.w2.scales"] = s2
            shard1[f"layers.2.experts.{e}.w2.biases"] = b2
            ground_truth[f"e{e}.w1"] = unpack_oxil_q3_cpu(qw1, s1, b1, cols=L, group_size=64)
            ground_truth[f"e{e}.w2"] = unpack_oxil_q3_cpu(qw2, s2, b2, cols=F, group_size=64)
        oxil_q = {"experts_format": "affine_q3_gs64", "bits": 3, "group_size": 64} if include_oxil_quant else None
    elif mode == "fitq":
        # Shared w1 isign across all experts (rot_in=256), per-expert w2 isign (rot_in=256), mixed codes!
        shared_w1_isign = pack_fitq_signs(rng.integers(0, 2, size=L)).reshape(1, L // 32)
        w1_codes = ["t2p5", "t2", "t2p5", "t3"]
        w2_codes = ["t3", "t2p5", "t3", "t4"]
        for e in range(E):
            for proj, rows, cols, cname, is_arr in [
                ("w1", F, L, w1_codes[e], shared_w1_isign),
                ("w2", L, F, w2_codes[e], pack_fitq_signs(rng.integers(0, 2, size=F)).reshape(1, F // 32)),
            ]:
                cid = FITQ_CODE_NAME_TO_ID[cname]
                n_tiles = (rows // 16) * (cols // 16)
                canon = rng.integers(0, 0xFFFFFFFF, size=(n_tiles * FITQ_TILE_WORDS[cid],), dtype=np.uint32)
                rep = repack_fitq_tile_words(canon, rows, cols, cid)
                wcols = (cols * FITQ_TILE_WORDS[cid]) // 256
                rs = rng.uniform(0.005, 0.02, size=(rows,)).astype(np.float32)
                os_arr = pack_fitq_signs(rng.integers(0, 2, size=rows)).reshape(rows // 128, 4)
                p = f"layers.2.experts.{e}.{proj}"
                shard1[f"{p}.tq_words"] = torch.from_numpy(rep.reshape(rows, wcols).copy())
                shard1[f"{p}.tq_rscale"] = torch.from_numpy(rs.copy())
                shard1[f"{p}.tq_isign"] = torch.from_numpy(is_arr.copy())
                shard1[f"{p}.tq_osign"] = torch.from_numpy(os_arr.copy())
                oqh_tensors[p] = {"code": cname}
                ground_truth[f"e{e}.{proj}"] = dequantize_fitq_matrix_cpu(
                    rep, rs, is_arr, os_arr, rows, cols, cid, rot_in=cols, rot_out=128
                )
        oxil_q = {"experts_format": "fitq_oqh_v2", "shared_w1_isign": True} if include_oxil_quant else None
    else:
        raise ValueError(mode)

    s1_name = "consolidated-00001-of-00002.safetensors"
    s2_name = "consolidated-00002-of-00002.safetensors"
    _save_safetensors_pt(shard1, root / s1_name)
    _save_safetensors_pt(shard2, root / s2_name)

    wm = {k: s1_name for k in shard1}
    wm.update({k: s2_name for k in shard2})
    (root / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": wm}, indent=2))
    (root / "params.json").write_text(json.dumps(_mini_params(oxil_q), indent=2))
    (root / "tekken.json").write_text("{}")
    if mode == "fitq" and include_oqh_json:
        (root / "omlx_oqh.json").write_text(json.dumps({"version": 2, "tensors": oqh_tensors}, indent=2))
    return root, ground_truth


@pytest.mark.parametrize("mode,expected_fmt", [("q3", "oxil-q3"), ("fitq", "oxil-fitq")])
def test_m5_oxil_view_end_to_end(tmp_path: Path, mode: str, expected_fmt: str):
    root, gt = _build_synthetic_oxil_dir(tmp_path, mode)
    assert is_mistral5_oxil_dir(root) is True

    with M5OxilView(root) as view:
        assert view.ARCH == ARCH == "mistral5_oxil"
        assert view.format_name == expected_fmt
        assert view.params_dict()["dim"] == 64
        assert view.tekken_path() == root / "tekken.json"

        # Skips vision_encoder.* and mtp_* cleanly
        assert any(k.startswith("vision_encoder.") for k in view.skipped)
        assert any(k.startswith("mtp_layers.") for k in view.skipped)

        # Float weights include norms, wide-residual logits, conv1d, router_biases; exclude linears/scales/experts/mtp/vision
        floats = dict(view.iter_float_weights())
        assert list(floats.keys()) == view.float_release_names()
        assert "norm.weight" in floats
        assert "wide_residual_readout.read_logit" in floats
        assert "layers.0.attention.q_conv1d.weight" in floats
        assert "layers.2.router_biases" in floats
        assert "output.weight" not in floats
        assert "output.weight_scale" not in floats
        assert "tok_embeddings.weight" not in floats
        assert not any(k.startswith(("vision_encoder.", "mtp_")) for k in floats)
        assert not any(".experts." in k for k in floats)

        # Linear release names & parts (both MXFP8 and Dense)
        lin_names = set(view.linear_release_names())
        assert {
            "output.weight",
            "layers.0.attention.wq.weight",
            "layers.0.attention.w_decay.weight",
            "layers.1.ffn.ffn.w1.weight",
            "layers.2.gate.weight",
            "layers.2.shared_experts.w1.weight",
            "layers.2.routed_expert_down_proj.weight",
            "layers.2.attention.indexer.wq_b.weight",
            "layers.2.attention.indexer.wk.weight",
        }.issubset(lin_names)
        assert "layers.0.attention.q_conv1d.weight" not in lin_names
        assert view.linear_rows("output.weight") == 32
        assert view.linear_rows("layers.2.gate.weight") == 4

        head_part = view.linear_part("output.weight", device="cpu")
        assert isinstance(head_part, M5MXFP8LinearPart)
        assert head_part.dtype_label == head_part.qtype_name == "MXFP8"
        assert torch.equal(head_part.dequantize_cpu(), gt["output.weight"])
        head_slice = view.linear_part("output.weight", r0=4, r1=20, c0=32, c1=64)
        assert isinstance(head_slice, M5MXFP8LinearPart)
        assert torch.equal(head_slice.dequantize_cpu(), gt["output.weight"][4:20, 32:64])
        # Unaligned col slice through linear_part
        head_unaligned = view.linear_part("output.weight", r0=0, r1=8, c0=4, c1=20)
        assert isinstance(head_unaligned, M5DenseLinearPart)
        assert head_unaligned.dtype_label == "BF16"
        assert torch.allclose(head_unaligned.dequantize_cpu(), gt["output.weight"][0:8, 4:20], atol=1e-2, rtol=1e-2)

        gate_part = view.linear_part("layers.2.gate.weight")
        assert isinstance(gate_part, M5DenseLinearPart)
        assert gate_part.rows == 4 and gate_part.cols == 64
        assert gate_part.dtype_label == "BF16"

        tc = view.type_counts()
        assert tc["MXFP8"] >= 10
        assert tc["OXIL_FITQ" if mode == "fitq" else "OXIL_Q3"] == 2

        # Embeddings (full and TP row-sliced)
        assert view.embedding_shape() == (32, 64)
        assert view.embedding_type == "BF16"
        words_full = view.embedding_bf16_words()
        assert words_full.dtype == torch.int16 and words_full.shape == (32, 64)
        assert torch.equal(words_full.view(torch.bfloat16), gt["tok_embeddings.weight"])
        words_sub = view.embedding_bf16_words(row_start=8, row_end=24)
        assert torch.equal(words_sub.view(torch.bfloat16), gt["tok_embeddings.weight"][8:24])

        # MoE sublayers & build_experts (positional + keyword args)
        assert view.moe_sublayers() == [2]
        ex = view.build_experts(2, 16.0, "cpu")
        assert isinstance(ex, Relu2Experts)
        assert (ex.E, ex.F, ex.L) == (4, 256, 256)
        assert ex.up.nbytes > 0 and ex.down.nbytes > 0
        if mode == "fitq":
            assert isinstance(ex.up, OxilFITQExpertStage)
            assert isinstance(ex.down, OxilFITQExpertStage)
            assert ex.up.shared_isign is True
            assert ex.down.shared_isign is False
            assert ex.up.uniform_code == -1  # mixed codes across experts
        else:
            assert isinstance(ex.up, OxilAffineExpertStage)
            assert isinstance(ex.down, OxilAffineExpertStage)

        for e in range(4):
            w1_d, w2_d = ex.dense(e)
            assert torch.allclose(w1_d, gt[f"e{e}.w1"], atol=1e-5, rtol=1e-5)
            assert torch.allclose(w2_d, gt[f"e{e}.w2"], atol=1e-5, rtol=1e-5)

        # TP/EP contiguous expert subset build_experts matches full experts to FP32 precision
        z = torch.randn(2, 256) * 0.25
        ids = torch.tensor([[0, 3], [2, 1]], dtype=torch.int32)
        wts = torch.tensor([[1.5, 1.66], [2.0, 1.16]], dtype=torch.float32)
        full_out = ex.run(z, ids, wts)
        ex_r0 = view.build_experts(2, expert_indices=range(0, 2), expert_offset=0, global_num_experts=4)
        ex_r1 = view.build_experts(2, expert_indices=range(2, 4), expert_offset=2, global_num_experts=4)
        for e in range(4):
            w1_f, w2_f = ex.dense(e)
            w1_p, w2_p = (ex_r0 if e < 2 else ex_r1).dense(e % 2)
            assert torch.equal(w1_f, w1_p) and torch.equal(w2_f, w2_p)
        part_sum = ex_r0.run(z, ids, wts) + ex_r1.run(z, ids, wts)
        norm_err = float((part_sum - full_out).abs().max() / full_out.abs().max().clamp(min=1.0))
        assert norm_err < 1e-5, f"contiguous sharding normalized error {norm_err}"

        # Arbitrary non-contiguous EP placement via expert_map ([0, 2] on rank 0, [1, 3] on rank 1)
        emap0 = torch.tensor([0, -1, 1, -1], dtype=torch.int32)
        emap1 = torch.tensor([-1, 0, -1, 1], dtype=torch.int32)
        ex_m0 = view.build_experts(2, expert_indices=[0, 2], global_num_experts=4, expert_map=emap0)
        ex_m1 = view.build_experts(2, expert_indices=[1, 3], global_num_experts=4, expert_map=emap1)
        map_sum = ex_m0.run(z, ids, wts) + ex_m1.run(z, ids, wts)
        map_err = float((map_sum - full_out).abs().max() / full_out.abs().max().clamp(min=1.0))
        assert map_err < 1e-5, f"expert_map sharding normalized error {map_err}"


def test_detection_edge_cases_and_validation(tmp_path: Path):
    # 1. OXIL-Q3 detected even without oxil_quant metadata in params.json
    q3_dir, _ = _build_synthetic_oxil_dir(tmp_path / "no_meta_q3", "q3", include_oxil_quant=False)
    assert is_mistral5_oxil_dir(q3_dir) is True

    # 2. OXIL-FITQ detected even without omlx_oqh.json or oxil_quant (pure .tq_words header detection)
    fitq_dir, _ = _build_synthetic_oxil_dir(
        tmp_path / "no_oqh_fitq", "fitq", include_oxil_quant=False, include_oqh_json=False
    )
    assert is_mistral5_oxil_dir(fitq_dir) is True
    with M5OxilView(fitq_dir) as v:
        assert v.format_name == "oxil-fitq"
        ex = v.build_experts(2)
        assert ex.E == 4

    # 3. Native Mistral 5 MXFP4/MXFP8 checkpoint must NOT be detected as OXIL
    native_dir = tmp_path / "native_m5"
    native_dir.mkdir()
    (native_dir / "params.json").write_text(json.dumps(_mini_params()))
    _save_safetensors_pt(
        {
            "tok_embeddings.weight": torch.zeros(32, 64, dtype=torch.bfloat16),
            "layers.2.experts.0.w1.weight": torch.zeros(64, 32, dtype=torch.uint8),
            "layers.2.experts.0.w1.weight_scale": torch.full((64, 2), 127, dtype=torch.uint8),
        },
        native_dir / "consolidated-00001-of-00001.safetensors",
    )
    assert is_mistral5_oxil_dir(native_dir) is False
    with pytest.raises(ValueError, match="no OXIL-Q3"):
        M5OxilView(native_dir)

    # 4. Legacy oQh v1 refused cleanly
    v1_dir = tmp_path / "oqh_v1"
    v1_dir.mkdir()
    (v1_dir / "params.json").write_text(json.dumps(_mini_params()))
    (v1_dir / "omlx_oqh.json").write_text(json.dumps({"version": 1, "tensors": {}}))
    _save_safetensors_pt({"norm.weight": torch.ones(64, dtype=torch.bfloat16)}, v1_dir / "consolidated.safetensors")
    assert is_mistral5_oxil_dir(v1_dir) is False

    # 5. Mismatched omlx_oqh.json code vs tq_words shape raises ValueError
    bad_dir, _ = _build_synthetic_oxil_dir(tmp_path / "bad_oqh", "fitq")
    oqh_path = bad_dir / "omlx_oqh.json"
    doc = json.loads(oqh_path.read_text())
    doc["tensors"]["layers.2.experts.0.w1"]["code"] = "t4"  # actual shape is t2p5
    oqh_path.write_text(json.dumps(doc))
    with M5OxilView(bad_dir) as v:
        with pytest.raises(ValueError, match="declares t4.*implies t2p5"):
            v.build_experts(2)
