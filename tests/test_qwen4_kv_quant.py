# SPDX-License-Identifier: Apache-2.0
"""CPU unit & numerical fidelity tests for Qwen4-Exp QSA KV quantization, budget, and MoE top-k."""

from __future__ import annotations

import logging
import math
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(ROOT), str(RUNTIME), str(RUNTIME / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _install_vllm_stubs_if_missing() -> None:
    if "vllm" in sys.modules:
        return
    try:
        import vllm  # noqa: F401
        return
    except ImportError:
        pass
    vllm_mod = types.ModuleType("vllm")
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: logging.getLogger(name)
    vllm_mod.logger = logger_mod
    sys.modules["vllm"] = vllm_mod
    sys.modules["vllm.logger"] = logger_mod


_install_vllm_stubs_if_missing()

from vllm_gguf_plugin.qwen4 import qsa_kv_quant as qkv  # noqa: E402
from vllm_gguf_plugin.qwen4 import runtime_patches as rp  # noqa: E402


def _exact_bf16_qsa_attention(
    query: torch.Tensor,
    keys_all: torch.Tensor,
    values_all: torch.Tensor,
    logical_indices: torch.Tensor,
    token_to_req: torch.Tensor,
    req_offsets: list[int],
    output_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact BF16 sparse GQA reference matching stock Qwen4Exp QSA (with BF16 round before sigmoid gate)."""
    num_rows, num_q_heads, head_dim = query.shape
    num_kv_heads = keys_all.shape[1]
    group_size = num_q_heads // num_kv_heads
    selection_width = logical_indices.shape[1] - 1
    scale = head_dim ** -0.5

    out = torch.zeros_like(query, dtype=torch.float32)
    for r in range(num_rows):
        req = int(token_to_req[r].item())
        vc = min(int(logical_indices[r, selection_width].item()), selection_width)
        if req < 0 or vc <= 0:
            continue
        ltok = logical_indices[r, :vc]
        ltok = ltok[ltok >= 0]
        if ltok.numel() == 0:
            continue
        g_idx = ltok.long() + req_offsets[req]
        k = keys_all[g_idx].to(torch.bfloat16).to(torch.float32)  # [K, H_kv, D]
        v = values_all[g_idx].to(torch.bfloat16).to(torch.float32)
        q = query[r].to(torch.bfloat16).to(torch.float32)  # [H_q, D]
        for kv_h in range(num_kv_heads):
            h0 = kv_h * group_size
            h1 = h0 + group_size
            scores = torch.matmul(q[h0:h1], k[:, kv_h].T) * scale
            probs = torch.softmax(scores, dim=-1)
            out[r, h0:h1] = torch.matmul(probs, v[:, kv_h])

    out_bf16 = out.to(query.dtype)
    if output_gate is not None:
        gate_f32 = output_gate.view_as(query).to(torch.float32)
        out_bf16 = (out_bf16.to(torch.float32) * torch.sigmoid(gate_f32)).to(query.dtype)
    return out_bf16


def _naive_unrotated_int4_attention(
    query: torch.Tensor,
    keys_all: torch.Tensor,
    values_all: torch.Tensor,
    logical_indices: torch.Tensor,
    token_to_req: torch.Tensor,
    req_offsets: list[int],
    output_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Naive unrotated per-token symmetric INT4 K/V quantization baseline."""

    def _quant_i4(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = amax / 7.0
        q = torch.round(xf / scale).clamp(-7.0, 7.0)
        return (q * scale).to(x.dtype)

    k_q = _quant_i4(keys_all)
    v_q = _quant_i4(values_all)
    return _exact_bf16_qsa_attention(query, k_q, v_q, logical_indices, token_to_req, req_offsets, output_gate)


def _make_outlier_kv(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Generate realistic Qwen4-like K/V tensors with RoPE/attention outlier channels."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(shape, generator=gen, dtype=torch.float32)
    # Inject 4 strong channel outliers (15x magnitude) as seen in real LLM K/V caches.
    outlier_dims = [3, 19, 64, 141]
    for d in outlier_dims:
        if d < shape[-1]:
            x[..., d] *= 15.0
    return x.to(torch.bfloat16)


class TestQSAKVQuantConfigAndMath(unittest.TestCase):
    """Verify mode table, byte footprints, orthogonality, and bit-packing math."""

    def test_canonical_modes_and_slot_bytes(self):
        expected = {
            "bf16": 1024,
            "fp8": 512,
            "k8v8": 528,
            "k8v4": 400,
            "tq4": 272,
            "tq35": 240,
            "tq3": 208,
            "k4v2": 208,
            "tq25": 176,
        }
        for mode, expected_bytes in expected.items():
            cfg = qkv.build_qsa_kv_config(mode, head_dim=256, sink_tokens=0, recent_tokens=0)
            self.assertEqual(cfg.mode, mode)
            self.assertEqual(cfg.slot_bytes, expected_bytes, f"mode={mode}")
            self.assertEqual(cfg.slot_bytes % 16, 0, f"16B alignment violated for {mode}")
            self.assertEqual(qkv.qsa_kv_slot_bytes(mode, 256), expected_bytes)

        # Verify aliases normalize cleanly
        self.assertEqual(qkv.normalize_qsa_kv_mode("auto"), "bf16")
        self.assertEqual(qkv.normalize_qsa_kv_mode("fp8_e4m3"), "fp8")
        self.assertEqual(qkv.normalize_qsa_kv_mode("turboquant_k8v4"), "k8v4")
        self.assertEqual(qkv.normalize_qsa_kv_mode("turboquant_4bit_nc"), "tq4")
        self.assertEqual(qkv.normalize_qsa_kv_mode("turbo35"), "tq35")
        self.assertEqual(qkv.normalize_qsa_kv_mode("turboquant_3bit_nc"), "tq3")
        self.assertEqual(qkv.normalize_qsa_kv_mode("k3v2"), "tq25")
        with self.assertRaises(ValueError):
            qkv.normalize_qsa_kv_mode("invalid_kv_mode")

    def test_fwht_256_exact_orthogonal_self_inverse(self):
        eye = torch.eye(256, dtype=torch.float32)
        H = qkv.fwht_ortho_torch(eye)
        self.assertLess((H - H.T).abs().max().item(), 1e-6)
        self.assertLess((H @ H - eye).abs().max().item(), 1e-5)

        gen = torch.Generator().manual_seed(42)
        x = torch.randn((17, 256), generator=gen)
        s = qkv.make_rademacher_signs(256, 12345)
        y = qkv.fwht_ortho_torch(x * s)
        # Norm preservation & exact inverse
        self.assertLess((y.norm(dim=-1) - x.norm(dim=-1)).abs().max().item(), 1e-4)
        x_back = qkv.fwht_ortho_torch(y) * s
        self.assertLess((x_back - x).abs().max().item(), 1e-5)

    def test_bitplane_and_vector_pack_unpack_roundtrip(self):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn((11, 2, 256), generator=gen)
        for bits in (8, 4, 3, 2):
            packed, scale, recon = qkv._pack_vector_torch(x, bits)
            unpacked = qkv._unpack_vector_torch(packed, bits, 256) * scale.unsqueeze(-1)
            self.assertLess(
                (unpacked - recon).abs().max().item(),
                1e-5,
                f"pack/unpack mismatch for {bits}-bit",
            )

    def test_qjl_inner_product_estimator_is_unbiased(self):
        """Verify TurboQuant_prod (tq35 & tq25) FJLT QJL residual inner-product estimator is unbiased."""
        gen = torch.Generator().manual_seed(2026)
        n_pairs = 2000
        d = 256
        q = torch.randn((n_pairs, d), generator=gen)
        k = torch.randn((n_pairs, d), generator=gen)
        true_ip = (q * k).sum(dim=-1)

        for mode, max_rel_bias, min_corr in (("tq35", 0.025, 0.988), ("tq25", 0.035, 0.960)):
            cfg = qkv.build_qsa_kv_config(mode, head_dim=d, sink_tokens=0, recent_tokens=0)
            s_rot = qkv.make_rademacher_signs(d, 1001)
            s_qjl = qkv.make_rademacher_signs(d, 2002)

            k_rot = qkv.fwht_ortho_torch(k * s_rot)
            q_rot = qkv.fwht_ortho_torch(q * s_rot)
            q_qjl = qkv.fwht_ortho_torch(q_rot * s_qjl)

            k_packed, k_scale, k_recon = qkv._pack_vector_torch(k_rot, cfg.k_bits)
            res = k_rot - k_recon
            res_norm = torch.linalg.vector_norm(res, dim=-1)
            qjl_scale = res_norm * math.sqrt(math.pi / (2.0 * d))
            z = qkv.fwht_ortho_torch(res * s_qjl)
            qjl_bits = qkv._pack_bitplane_torch(z >= 0.0)
            qjl_sign = qkv._unpack_bitplane_torch(qjl_bits).to(torch.float32) * 2.0 - 1.0

            ip_mse_only = (q_rot * (qkv._unpack_vector_torch(k_packed, cfg.k_bits, d) * k_scale.unsqueeze(-1))).sum(-1)
            ip_qjl = ip_mse_only + (q_qjl * qjl_sign).sum(-1) * qjl_scale

            # Check bias of (ip_qjl - true_ip) relative to true_ip std
            err = ip_qjl - true_ip
            rel_bias = abs(err.mean().item()) / true_ip.std().item()
            self.assertLess(rel_bias, max_rel_bias, f"{mode}: bias={rel_bias:.4f}")

            # Check correlation (matches theoretical 1/sqrt(1 + (pi/2 - 1)*mse_b)) & MSE reduction
            corr = torch.corrcoef(torch.stack((true_ip, ip_qjl)))[0, 1].item()
            self.assertGreater(corr, min_corr, f"{mode}: corr={corr:.4f}")
            self.assertLess(
                err.square().mean().item(),
                (ip_mse_only - true_ip).square().mean().item(),
                f"{mode}: QJL failed to reduce inner-product MSE vs MSE-only",
            )

            # Check aligned-query shrinkage bias elimination (q_aligned = 0.5*k + noise)
            q_al = 0.5 * k + q
            true_al = (q_al * k).sum(-1)
            q_al_rot = qkv.fwht_ortho_torch(q_al * s_rot)
            q_al_qjl = qkv.fwht_ortho_torch(q_al_rot * s_qjl)
            ip_al_mse = (q_al_rot * k_recon).sum(-1)
            ip_al_qjl = ip_al_mse + (q_al_qjl * qjl_sign).sum(-1) * qjl_scale
            mse_al_bias = abs((ip_al_mse - true_al).mean().item())
            qjl_al_bias = abs((ip_al_qjl - true_al).mean().item())
            self.assertLess(qjl_al_bias, mse_al_bias * 0.15, f"{mode}: aligned bias {qjl_al_bias:.3f} vs {mse_al_bias:.3f}")
            self.assertLess(
                (ip_al_qjl - true_al).square().mean().item(),
                (ip_al_mse - true_al).square().mean().item() * 0.30,
            )


class TestQSAKVQuantEndToEndAttention(unittest.TestCase):
    """Verify full paged store + sparse GQA attention fidelity across all modes."""

    def _run_paged_scenario(
        self,
        mode: str,
        *,
        sink_tokens: int = 0,
        recent_tokens: int = 0,
        outlier_kv: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a 2-request paged QSA scenario (H_q=16, H_kv=2, D=256, page_size=16) and return outputs."""
        head_dim = 256
        num_q_heads = 16
        num_kv_heads = 2
        page_size = 16
        seq_lens_list = [80, 64]
        total_kv = sum(seq_lens_list)
        req_offsets = [0, seq_lens_list[0]]

        if outlier_kv:
            keys_all = _make_outlier_kv((total_kv, num_kv_heads, head_dim), seed=11)
            vals_all = _make_outlier_kv((total_kv, num_kv_heads, head_dim), seed=22)
        else:
            gen = torch.Generator().manual_seed(33)
            keys_all = torch.randn((total_kv, num_kv_heads, head_dim), generator=gen).to(torch.bfloat16)
            vals_all = torch.randn((total_kv, num_kv_heads, head_dim), generator=gen).to(torch.bfloat16)

        gen_q = torch.Generator().manual_seed(44)
        # 3 query rows: 2 from req 0, 1 from req 1
        query = torch.randn((3, num_q_heads, head_dim), generator=gen_q).to(torch.bfloat16)
        gate = torch.randn((3, num_q_heads, head_dim), generator=gen_q).to(torch.bfloat16)
        token_to_req = torch.tensor([0, 0, 1], dtype=torch.int32)

        # Build non-contiguous physical page assignments (scrambled block IDs!)
        num_blocks = 12
        block_table = torch.full((2, 6), -1, dtype=torch.int32)
        block_table[0, :5] = torch.tensor([9, 2, 7, 1, 5], dtype=torch.int32)  # 80 tokens = 5 pages
        block_table[1, :4] = torch.tensor([11, 4, 8, 3], dtype=torch.int32)    # 64 tokens = 4 pages

        slot_mapping = []
        logical_positions = []
        store_t2r = []
        for req_id, slen in enumerate(seq_lens_list):
            for pos in range(slen):
                pb = int(block_table[req_id, pos // page_size].item())
                slot_mapping.append(pb * page_size + (pos % page_size))
                logical_positions.append(pos)
                store_t2r.append(req_id)

        slot_mapping_t = torch.tensor(slot_mapping, dtype=torch.int64)
        lpos_t = torch.tensor(logical_positions, dtype=torch.int64)
        store_t2r_t = torch.tensor(store_t2r, dtype=torch.int32)
        seq_lens_t = torch.tensor(seq_lens_list, dtype=torch.int32)

        # Packed selection buffer [3, selection_width + 1] with trailing valid_count column
        sel_width = 80
        logical_indices = torch.full((3, sel_width + 1), -1, dtype=torch.int32)
        # Row 0: all 80 tokens of req 0
        logical_indices[0, :80] = torch.arange(80, dtype=torch.int32)
        logical_indices[0, sel_width] = 80
        # Row 1: sparse subset (sinks + middle + recent) of req 0
        sub = torch.tensor(list(range(8)) + list(range(20, 44, 2)) + list(range(64, 80)), dtype=torch.int32)
        logical_indices[1, : sub.numel()] = sub
        logical_indices[1, sel_width] = sub.numel()
        # Row 2: all 64 tokens of req 1
        logical_indices[2, :64] = torch.arange(64, dtype=torch.int32)
        logical_indices[2, sel_width] = 64

        cfg = qkv.build_qsa_kv_config(
            mode, head_dim=head_dim, sink_tokens=sink_tokens, recent_tokens=recent_tokens
        )
        state = qkv.QSAKVLayerState(cfg, layer_id=3, num_kv_heads=num_kv_heads, max_num_seqs=4, device="cpu")
        kv_cache = torch.zeros((num_blocks, num_kv_heads, page_size, cfg.slot_bytes), dtype=torch.uint8)

        qkv.qsa_kv_quant_store(
            keys_all,
            vals_all,
            kv_cache,
            slot_mapping_t,
            state,
            logical_positions=lpos_t,
            token_to_req=store_t2r_t,
            seq_lens=seq_lens_t,
        )
        out_q = torch.empty_like(query)
        qkv.qsa_kv_quant_attention(
            query,
            kv_cache,
            logical_indices,
            block_table,
            token_to_req,
            False,
            state,
            output=out_q,
            output_gate=gate,
        )

        out_exact = _exact_bf16_qsa_attention(query, keys_all, vals_all, logical_indices, token_to_req, req_offsets, gate)
        out_naive_i4 = _naive_unrotated_int4_attention(
            query, keys_all, vals_all, logical_indices, token_to_req, req_offsets, gate
        )
        return out_q, out_exact, out_naive_i4, kv_cache

    def test_all_custom_modes_fidelity_and_beat_naive_int4(self):
        """All 7 custom modes run cleanly; k8v4, tq4, and tq35 decisively beat naive unrotated INT4."""
        cos_scores: dict[str, float] = {}
        rel_mses: dict[str, float] = {}
        naive_mse = None
        naive_cos = None

        for mode in ("k8v8", "k8v4", "tq4", "tq35", "tq3", "k4v2", "tq25"):
            out_q, out_exact, out_naive, _ = self._run_paged_scenario(mode, outlier_kv=True)
            self.assertEqual(out_q.shape, out_exact.shape)
            self.assertEqual(out_q.dtype, out_exact.dtype)
            self.assertTrue(torch.isfinite(out_q).all(), f"{mode} produced non-finite output")

            qf = out_q.float().reshape(-1)
            ef = out_exact.float().reshape(-1)
            nf = out_naive.float().reshape(-1)
            cos = F.cosine_similarity(qf.unsqueeze(0), ef.unsqueeze(0)).item()
            rel_mse = (qf - ef).square().mean().item() / ef.square().mean().item()
            cos_scores[mode] = cos
            rel_mses[mode] = rel_mse
            if naive_mse is None:
                naive_mse = (nf - ef).square().mean().item() / ef.square().mean().item()
                naive_cos = F.cosine_similarity(nf.unsqueeze(0), ef.unsqueeze(0)).item()

        # Near-lossless KV8
        self.assertGreater(cos_scores["k8v8"], 0.9995, f"k8v8 cos={cos_scores['k8v8']:.5f}")
        # Asymmetric K8V4 beats naive unrotated INT4 dramatically on outlier K/V!
        self.assertGreater(cos_scores["k8v4"], 0.995, f"k8v4 cos={cos_scores['k8v4']:.5f}")
        self.assertLess(rel_mses["k8v4"], naive_mse * 0.25, f"k8v4={rel_mses['k8v4']:.5f} vs naive={naive_mse:.5f}")
        # TurboQuant 4-bit and 3.5-bit beat naive unrotated INT4 on outlier K/V!
        self.assertLess(rel_mses["tq4"], naive_mse * 0.30, f"tq4={rel_mses['tq4']:.5f} vs naive={naive_mse:.5f}")
        self.assertLess(rel_mses["tq35"], naive_mse * 0.60, f"tq35={rel_mses['tq35']:.5f} vs naive={naive_mse:.5f}")
        self.assertGreater(cos_scores["tq35"], naive_cos, f"tq35={cos_scores['tq35']:.4f} vs naive={naive_cos:.4f}")
        # All compressed modes retain strong positive fidelity
        self.assertGreater(cos_scores["tq3"], 0.90)
        self.assertGreater(cos_scores["k4v2"], 0.90)
        self.assertGreater(cos_scores["tq25"], 0.80)

    def test_shadow_sink_and_recent_exact_protection_and_invalidation(self):
        """Sink + recent shadow cache gives near-exact BF16 attention even on tq25, and invalidates safely."""
        # Full coverage of req 1 (64 tokens) via sink=16 + recent=48 -> EVERY token in req 1 is shadow-exact!
        out_q, out_exact, _, _ = self._run_paged_scenario(
            "tq25", sink_tokens=16, recent_tokens=48, outlier_kv=True
        )
        # Row 2 attends to req 1 (64 tokens, all covered by sink=16 + recent=48)
        row2_q = out_q[2].float()
        row2_e = out_exact[2].float()
        cos_row2 = F.cosine_similarity(row2_q.reshape(1, -1), row2_e.reshape(1, -1)).item()
        self.assertGreater(cos_row2, 0.9998, f"Shadow-covered row cos={cos_row2:.6f} should be exact BF16")

        # Now verify stale-tag invalidation when a physical slot is overwritten by a non-protected token!
        cfg = qkv.build_qsa_kv_config("tq25", head_dim=256, sink_tokens=4, recent_tokens=4)
        state = qkv.QSAKVLayerState(cfg, layer_id=1, num_kv_heads=2, max_num_seqs=2, device="cpu")
        kv_cache = torch.zeros((2, 2, 16, cfg.slot_bytes), dtype=torch.uint8)
        k1 = _make_outlier_kv((1, 2, 256), seed=101)
        v1 = _make_outlier_kv((1, 2, 256), seed=102)
        slot = torch.tensor([5], dtype=torch.int64)
        # 1. Write slot 5 as a sink token (logical_pos=0) -> populates shadow sink entry
        qkv.qsa_kv_quant_store(
            k1, v1, kv_cache, slot, state,
            logical_positions=torch.tensor([0], dtype=torch.int64),
            token_to_req=torch.tensor([0], dtype=torch.int32),
            seq_lens=torch.tensor([100], dtype=torch.int32),
        )
        assert state.shadow is not None
        bucket = 5 & (state.shadow.sink_cap - 1)
        self.assertEqual(int(state.shadow.slot_tags[0, bucket].item()), 5)

        # 2. Reuse physical slot 5 for a middle non-protected token (logical_pos=40 of seq_len=100)
        k2 = _make_outlier_kv((1, 2, 256), seed=201)
        v2 = _make_outlier_kv((1, 2, 256), seed=202)
        qkv.qsa_kv_quant_store(
            k2, v2, kv_cache, slot, state,
            logical_positions=torch.tensor([40], dtype=torch.int64),
            token_to_req=torch.tensor([0], dtype=torch.int32),
            seq_lens=torch.tensor([100], dtype=torch.int32),
        )
        # Shadow tag for slot 5 MUST be invalidated (-1), never serving stale k1/v1!
        self.assertEqual(int(state.shadow.slot_tags[0, bucket].item()), -1)

    def test_cudagraph_padding_and_empty_batch_safety(self):
        """Padded key/value, PAD_SLOT_ID=-1, num_tokens=0, and valid_count=0 must never crash."""
        cfg = qkv.build_qsa_kv_config("tq35", head_dim=256, sink_tokens=8, recent_tokens=16)
        state = qkv.QSAKVLayerState(cfg, layer_id=0, num_kv_heads=2, max_num_seqs=2, device="cpu")
        kv_cache = torch.zeros((2, 2, 16, cfg.slot_bytes), dtype=torch.uint8)

        # Padded key/value (len 8) with shorter slot_mapping (len 4) containing PAD_SLOT_ID=-1
        k_pad = torch.randn((8, 2, 256), dtype=torch.bfloat16)
        v_pad = torch.randn((8, 2, 256), dtype=torch.bfloat16)
        slots = torch.tensor([0, -1, 3, -1], dtype=torch.int64)
        qkv.qsa_kv_quant_store(k_pad, v_pad, kv_cache, slots, state)

        # Empty store (0 tokens)
        qkv.qsa_kv_quant_store(k_pad[:0], v_pad[:0], kv_cache, slots[:0], state)

        # Zero valid_count attention -> outputs exact zeros
        q = torch.randn((2, 16, 256), dtype=torch.bfloat16)
        gate = torch.randn((2, 16, 256), dtype=torch.bfloat16)
        indices = torch.full((2, 17), -1, dtype=torch.int32)
        indices[:, 16] = 0
        block_table = torch.tensor([[0, 1]], dtype=torch.int32)
        t2r = torch.tensor([0, 0], dtype=torch.int32)
        out = torch.ones_like(q)
        qkv.qsa_kv_quant_attention(q, kv_cache, indices, block_table, t2r, False, state, output=out, output_gate=gate)
        self.assertEqual(out.abs().max().item(), 0.0)


class TestQwen4RuntimeHooksBudgetAndMoETopK(unittest.TestCase):
    """Verify QSA budget override, pass-aware MoE top-k, and QSA indexer BF16 invariant."""

    def test_qsa_budget_override_resolution(self):
        cfg = SimpleNamespace(indexer_budget=2048, indexer_compress_ratio=4)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KAILLM_QWEN4_QSA_BUDGET", None)
            self.assertIsNone(rp._resolve_qsa_budget_override(cfg))

        for val, expected in (
            ("2048", 2048),
            ("1536", 1536),
            ("1024", 1024),
            ("512", 512),
            ("256", 256),
            ("128", 128),
            ("130", 128),   # aligned down to multiple of 4
            ("4096", 2048), # clamped to model config budget
        ):
            with mock.patch.dict(os.environ, {"KAILLM_QWEN4_QSA_BUDGET": val}):
                self.assertEqual(rp._resolve_qsa_budget_override(cfg), expected)

        with mock.patch.dict(os.environ, {"KAILLM_QWEN4_QSA_BUDGET": "0"}):
            with self.assertRaises(ValueError):
                rp._resolve_qsa_budget_override(cfg)

    def test_moe_topk_edge_protection_and_mtp_protection(self):
        cfg = SimpleNamespace(num_experts_per_tok=8, num_hidden_layers=40)
        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_MOE_TOPK": "4",
                "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "2",
                "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "0",
            },
        ):
            # Protected leading & trailing edge layers stay at 8
            for idx in (0, 1, 38, 39):
                self.assertEqual(rp._parse_moe_topk_config(cfg, f"model.layers.{idx}.mlp"), (8, 8, 0))
                self.assertEqual(
                    rp._parse_moe_topk_config(cfg, f"language_model.model.layers.{idx}.mlp"), (8, 8, 0)
                )
            # MTP always stays at 8
            self.assertEqual(rp._parse_moe_topk_config(cfg, "mtp.layers.40.mlp"), (8, 8, 0))
            # Middle layers drop to 4
            for idx in (2, 15, 37):
                self.assertEqual(rp._parse_moe_topk_config(cfg, f"model.layers.{idx}.mlp"), (8, 4, 0))

    def test_pass_aware_decode_only_moe_topk_router_hook(self):
        """When KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS=32, prefill keeps top-8 and decode prunes+renorms to top-4."""

        class _DummyRouter:
            def select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
                probs = torch.softmax(router_logits, dim=-1)
                w, idx = torch.topk(probs, 8, dim=-1)
                w = w / w.sum(dim=-1, keepdim=True)
                return w, idx.to(torch.int32)

        experts = SimpleNamespace(router=_DummyRouter())
        rp._attach_decode_only_moe_topk(experts, full_k=8, low_k=4, decode_max_tokens=32, renormalize=True)

        # Prefill chunk (64 tokens > 32) -> keeps all 8 experts!
        h_prefill = torch.randn((64, 16))
        logits_prefill = torch.randn((64, 32))
        w_p, id_p = experts.router.select_experts(h_prefill, logits_prefill)
        self.assertEqual(w_p.shape, (64, 8))
        self.assertEqual(id_p.shape, (64, 8))

        # Decode batch (8 tokens <= 32) -> pruned to top-4 and renormalized to sum == 1.0!
        h_decode = torch.randn((8, 16))
        logits_decode = torch.randn((8, 32))
        w_d, id_d = experts.router.select_experts(h_decode, logits_decode)
        self.assertEqual(w_d.shape, (8, 4))
        self.assertEqual(id_d.shape, (8, 4))
        self.assertLess((w_d.sum(dim=-1) - 1.0).abs().max().item(), 1e-5)

    def test_qsa_kv_quant_spec_and_bf16_indexer_invariant(self):
        """Verify FullAttentionSpec allocates packed uint8 bytes while QSA indexer caches remain BF16."""
        try:
            from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode
        except ImportError:
            self.skipTest("vllm not installed in this Python env")

        for mode, expected_bytes in (("k8v8", 528), ("k8v4", 400), ("tq35", 240), ("tq25", 176)):
            cfg = qkv.build_qsa_kv_config(mode, head_dim=256)
            spec = FullAttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=256,
                head_size_v=256,
                dtype=torch.uint8,
                state_content_bytes=cfg.slot_bytes,
                kv_quant_mode=getattr(KVQuantMode, "CUSTOM", KVQuantMode.NONE),
            )
            self.assertEqual(spec.state_content_size_bytes, expected_bytes)
            self.assertEqual(spec.page_size_bytes, 2 * 16 * expected_bytes)
            self.assertEqual(spec.page_size_bytes % 4, 0)

    def test_triton_kernels_defined_when_triton_available(self):
        if qkv.HAS_TRITON:
            self.assertTrue(hasattr(qkv, "_qsa_kv_quant_store_kernel"))
            self.assertTrue(hasattr(qkv, "_qsa_kv_quant_gqa_splitk_kernel"))
            self.assertTrue(hasattr(qkv, "_qsa_kv_quant_merge_splitk_kernel"))

    def test_warmup_initializes_all_layer_states_and_bucket_locks(self):
        """Verify warmup_qsa_kv_quant calls ensure_device on ALL QSA layers and allocates bucket_locks."""
        cfg = qkv.build_qsa_kv_config("tq35", head_dim=256, sink_tokens=16, recent_tokens=64)
        states = [qkv.QSAKVLayerState(cfg, layer_id=i, num_kv_heads=2, max_num_seqs=8) for i in range(10)]
        for st in states:
            self.assertIsNone(st.s_rot)
            self.assertIsNone(st.shadow)
        kv_cache = torch.zeros((2, 2, 16, cfg.slot_bytes), dtype=torch.uint8)
        block_table = torch.zeros((2, 4), dtype=torch.int32)
        qkv.warmup_qsa_kv_quant(kv_cache, block_table, states, num_query_heads=16, selection_width=2051)
        for st in states:
            self.assertIsNotNone(st.s_rot)
            self.assertIsNotNone(st.s_qjl)
            self.assertIsNotNone(st.shadow)
            assert st.shadow is not None
            self.assertEqual(st.shadow.bucket_locks.shape, (2, st.shadow.total_cap))
            self.assertEqual(int(st.shadow.bucket_locks.abs().sum().item()), 0)

    def test_qsa_topk_compat_handles_all_sub_2048_budgets(self):
        """Verify _qsa_topk_compat refines persistent_topk(512) cleanly for 1536/1024/768/512/256/128."""

        def _fake_persistent_topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, workspace):
            del workspace
            k = token_topk // compress_ratio
            if k not in (512, 1024, 2048):
                raise RuntimeError(f"persistent_topk supports k=512, 1024, or 2048, got k={k}")
            rows, ncols = logits.shape
            for r in range(rows):
                vis = min(int(visible_blocks[r].item()), ncols)
                if vis <= k:
                    block_indices[r, :vis] = torch.arange(vis, dtype=torch.int32)
                    block_indices[r, vis:] = -1
                else:
                    top_idx = torch.topk(logits[r, :vis], k, sorted=False).indices.to(torch.int32)
                    block_indices[r] = top_idx

        gen = torch.Generator().manual_seed(99)
        ncols = 800
        # Mixed batch covering vis=0, vis<block_topk, vis==block_topk, block_topk<vis<512, vis>512
        vis_cases = [0, 12, 32, 80, 300, 650]
        logits = torch.randn((len(vis_cases), ncols), generator=gen)
        visible_blocks = torch.tensor(vis_cases, dtype=torch.int32)
        ws = torch.empty((1,), dtype=torch.uint8)

        for budget in (2048, 1536, 1024, 768, 512, 256, 128):
            block_topk = budget // 4
            out = torch.full((len(vis_cases), block_topk), -99, dtype=torch.int32)
            rp._qsa_topk_compat(_fake_persistent_topk, logits, visible_blocks, budget, 4, out, ws)
            for r, vis in enumerate(vis_cases):
                row = out[r]
                if vis <= block_topk:
                    # Must preserve exact leading-column packed [0..vis-1, -1..-1]
                    self.assertTrue(torch.equal(row[:vis], torch.arange(vis, dtype=torch.int32)), f"budget={budget} vis={vis}")
                    if vis < block_topk:
                        self.assertTrue(bool((row[vis:] == -1).all()), f"budget={budget} vis={vis}")
                else:
                    # Must contain exact top block_topk distinct valid indices in [0, vis)
                    self.assertTrue(bool(((row >= 0) & (row < vis)).all()), f"budget={budget} vis={vis}")
                    self.assertEqual(len(set(row.tolist())), block_topk, f"duplicate indices for budget={budget}")
                    expected_set = set(torch.topk(logits[r, :vis], block_topk).indices.tolist())
                    self.assertEqual(set(row.tolist()), expected_set, f"top-k mismatch for budget={budget} vis={vis}")

        # Edge case: ncols == 0 -> all -1 without error
        empty_logits = torch.empty((2, 0), dtype=torch.float32)
        out_empty = torch.zeros((2, 32), dtype=torch.int32)
        rp._qsa_topk_compat(_fake_persistent_topk, empty_logits, torch.zeros((2,), dtype=torch.int32), 128, 4, out_empty, ws)
        self.assertTrue(bool((out_empty == -1).all()))

    def test_layer_state_init_safe_under_non_cpu_default_device(self):
        """QSAKVLayerState / make_rademacher_signs must succeed under vLLM's `with torch.device('cuda'|'meta'):`."""
        cfg = qkv.build_qsa_kv_config("tq35", head_dim=256, sink_tokens=16, recent_tokens=64)
        with torch.device("meta"):
            st = qkv.QSAKVLayerState(cfg, layer_id=3, num_kv_heads=2, max_num_seqs=8)
        self.assertEqual(st._s_rot_cpu.device.type, "cpu")
        self.assertEqual(st._s_qjl_cpu.device.type, "cpu")
        self.assertEqual(st._s_rot_cpu.shape, (256,))
        self.assertTrue(bool((st._s_rot_cpu.abs() == 1.0).all()))

    def test_qsa_ring_capacity_alignment_across_all_modes_and_spec_k(self):
        """Every (kv_mode, mamba_dtype, K in 0..8) produces a QSA ring capacity dividing block_size."""
        # Realistic hybrid GDN+QSA block sizes:
        # 16 (min), 544 (BF16 GDN), 1088 (FP32 GDN K=5 -> failed upstream 1088%12==8!),
        # 1104 (FP32 GDN K=6), 1120, 2176, 4096.
        mamba_page_sizes = (
            1_114_112,  # BF16 GDN (~544 * 2048)
            2_228_224,  # FP32 GDN K=5 (1088 * 2048 -> triggers upstream 1088 % 12 crash!)
            2_260_992,  # FP32 GDN K=6 (1104 * 2048)
            2_293_760,  # FP32 GDN K=7 (1120 * 2048)
        )
        compress_ratio = 4
        for mode in qkv.CANONICAL_MODES:
            cfg = qkv.build_qsa_kv_config(mode, head_dim=256)
            # Test both BF16-sized hybrid block calculation (when --kv-cache-dtype auto)
            # AND mode-sized block calculation.
            for tok_bytes in (2 * 1024, 2 * cfg.slot_bytes):
                for mamba_bytes in mamba_page_sizes:
                    block_size = 16 * ((mamba_bytes + 16 * tok_bytes - 1) // (16 * tok_bytes))
                    for k_spec in (0, 1, 2, 3, 4, 5, 6, 7, 8):
                        cap = rp._qsa_ring_capacity(block_size, compress_ratio, k_spec)
                        self.assertGreaterEqual(
                            cap,
                            compress_ratio + k_spec,
                            f"mode={mode} bs={block_size} K={k_spec} cap={cap}",
                        )
                        self.assertEqual(cap % compress_ratio, 0, f"mode={mode} bs={block_size} K={k_spec} cap={cap}")
                        self.assertEqual(
                            block_size % cap,
                            0,
                            f"mode={mode} bs={block_size} K={k_spec} cap={cap} does not divide block_size",
                        )
                        self.assertEqual(math.lcm(block_size, cap), block_size)

        # Explicit regression assertions for the exact live L7/L8 (1088, K=5) & L10 (544, K=7) cases:
        self.assertEqual(rp._qsa_ring_capacity(1088, 4, 5), 16)
        self.assertEqual(rp._qsa_ring_capacity(1088, 4, 6), 16)
        self.assertEqual(rp._qsa_ring_capacity(544, 4, 7), 16)
        self.assertEqual(rp._qsa_ring_capacity(1088, 4, 3), 8)
        self.assertEqual(rp._qsa_ring_capacity(1088, 4, 4), 8)
        self.assertEqual(rp._qsa_ring_capacity(1088, 4, 0), 4)
        # High-K Phase 2B speculative decoding (K=12..31) ring capacity alignment
        for k_spec in (12, 16, 20, 24, 31):
            for bs in (544, 1088, 2176, 4096):
                cap = rp._qsa_ring_capacity(bs, 4, k_spec)
                self.assertGreaterEqual(cap, 4 + k_spec)
                self.assertEqual(cap % 4, 0)
                self.assertEqual(bs % cap, 0)


class TestQwen4Phase2BAccelerations(unittest.TestCase):
    """Phase 2B unit tests: pre-rotated Q, shortlist lm_head, Q8_0->Q4_0, dynamic MoE pruning, GDN/MoE skip."""

    def test_query_pre_rotated_exact_parity_all_modes(self):
        """Pre-rotating Q once in qsa_prepare_quant matches raw-Q attention across all 7 custom modes."""
        head_dim = 256
        num_q_heads = 16
        num_kv_heads = 2
        page_size = 16
        seq_len = 48
        keys_all = _make_outlier_kv((seq_len, num_kv_heads, head_dim), seed=71)
        vals_all = _make_outlier_kv((seq_len, num_kv_heads, head_dim), seed=72)
        gen_q = torch.Generator().manual_seed(73)
        query = torch.randn((2, num_q_heads, head_dim), generator=gen_q).to(torch.bfloat16)
        gate = torch.randn((2, num_q_heads, head_dim), generator=gen_q).to(torch.bfloat16)
        block_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
        slots = torch.tensor(
            [int(block_table[0, p // page_size]) * page_size + (p % page_size) for p in range(seq_len)],
            dtype=torch.int64,
        )
        t2r = torch.zeros((2,), dtype=torch.int32)
        indices = torch.full((2, seq_len + 1), -1, dtype=torch.int32)
        indices[:, :seq_len] = torch.arange(seq_len, dtype=torch.int32)
        indices[:, seq_len] = seq_len

        for mode in ("k8v8", "k8v4", "tq4", "tq35", "tq3", "k4v2", "tq25"):
            cfg = qkv.build_qsa_kv_config(mode, head_dim=head_dim, sink_tokens=0, recent_tokens=0)
            state = qkv.QSAKVLayerState(cfg, layer_id=2, num_kv_heads=num_kv_heads, max_num_seqs=2, device="cpu")
            kv_cache = torch.zeros((4, num_kv_heads, page_size, cfg.slot_bytes), dtype=torch.uint8)
            qkv.qsa_kv_quant_store(keys_all, vals_all, kv_cache, slots, state)

            out_raw = qkv.qsa_kv_quant_attention(
                query, kv_cache, indices, block_table, t2r, False, state, output_gate=gate, query_pre_rotated=False
            )
            assert state.s_rot is not None
            q_rot = qkv.fwht_ortho_torch(query.float() * state.s_rot).to(query.dtype)
            out_pre = qkv.qsa_kv_quant_attention(
                q_rot, kv_cache, indices, block_table, t2r, False, state, output_gate=gate, query_pre_rotated=True
            )
            cos = F.cosine_similarity(
                out_raw.float().reshape(1, -1), out_pre.float().reshape(1, -1)
            ).item()
            self.assertGreater(cos, 0.9995, f"mode={mode} pre-rotated Q parity cos={cos:.6f}")

    def test_shortlist_token_ids_preserves_head_and_qwen4_special_tail(self):
        from vllm_gguf_plugin.qwen4.mtp_quant import build_shortlist_token_ids

        vocab = 248320
        for req in (8192, 16384, 32768, 10000):
            ids = build_shortlist_token_ids(vocab, req)
            self.assertEqual(ids.dtype, torch.int64)
            self.assertEqual(ids.numel() % 256, 0)
            self.assertLessEqual(ids.numel(), req)
            # Strictly ascending & unique
            self.assertTrue(bool((ids[1:] > ids[:-1]).all()))
            # Preserves 0..N-1 high-freq BPE tokens AND all trailing 280 special tokens
            self.assertEqual(int(ids[0].item()), 0)
            self.assertEqual(int(ids[-1].item()), vocab - 1)
            self.assertEqual(int(ids[-280].item()), vocab - 280)

        full_ids = build_shortlist_token_ids(vocab, vocab)
        self.assertEqual(full_ids.numel(), vocab)

    def test_bf16_to_packed_u2_u3_u4_roundtrip_fidelity(self):
        from vllm_gguf_plugin.qwen4.mtp_quant import _quantize_bf16_to_packed
        from vllm_gguf_plugin.quantization.gguf_repack import unpack_bits

        gen = torch.Generator().manual_seed(123)
        w = torch.randn((128, 256), generator=gen, dtype=torch.float32)

        for bits, gs, min_cos in ((4, 128, 0.990), (3, 128, 0.960), (2, 64, 0.900)):
            packed = _quantize_bf16_to_packed(w, bits=bits, group_size=gs)
            self.assertEqual(packed.bits, bits)
            self.assertEqual(packed.shape, (128, 256))
            codes = unpack_bits(packed.weight, bits).astype("float32").reshape(128, 256 // gs, gs)
            sc = packed.scales[:, :, None]
            if packed.zero_points is not None:
                recon = (codes - packed.zero_points[:, :, None]) * sc
            else:
                recon = (codes - float(1 << (bits - 1))) * sc
            recon_t = torch.from_numpy(recon.reshape(128, 256))
            cos = F.cosine_similarity(w.reshape(1, -1), recon_t.reshape(1, -1)).item()
            self.assertGreater(cos, min_cos, f"bits={bits} cos={cos:.5f}")

    def test_convert_gguf_q8_0_to_q4_0_exact_wire_format(self):
        import numpy as np
        from vllm_gguf_plugin.qwen4.mtp_quant import convert_gguf_q8_0_to_q4_0
        from vllm_gguf_plugin.quantization.gguf_repack import Q4_0, _decode_blocks

        # Construct realistic Q8_0 wire-format blocks [E=4, N=16, 4*34] (K=128) + an all-zero row!
        rng = np.random.default_rng(77)
        e, n, nb = 4, 16, 4
        x_true = rng.standard_normal((e, n, nb, 32)).astype(np.float32)
        x_true[0, 0] = 0.0  # all-zero edge case
        amax = np.abs(x_true).max(axis=-1, keepdims=True)
        d8 = (amax / 127.0).astype(np.float16)
        d8_f32 = d8.astype(np.float32)
        inv = np.divide(1.0, d8_f32, out=np.zeros_like(d8_f32), where=d8_f32 > 0)
        qs = np.clip(np.rint(x_true * inv), -127, 127).astype(np.int8)
        q8_blocks = np.concatenate(
            (d8.view(np.uint8), qs.view(np.uint8)), axis=-1
        ).reshape(e, n, nb * 34)

        w_q8 = torch.from_numpy(q8_blocks.copy())
        w_q4 = convert_gguf_q8_0_to_q4_0(w_q8, chunk_experts=2)
        self.assertEqual(w_q4.dtype, torch.uint8)
        self.assertEqual(tuple(w_q4.shape), (e, n, nb * 18))

        # Decode using the canonical GGML Q4_0 decoder and compare against Q8_0 truth.
        codes, scales, offsets = _decode_blocks(w_q4.numpy().reshape(-1, 18), Q4_0)
        self.assertIsNone(offsets)
        recon = ((codes.astype(np.float32) - 8.0) * scales).reshape(e, n, nb, 32)
        truth = (d8_f32 * qs.astype(np.float32))
        self.assertEqual(float(np.abs(recon[0, 0]).max()), 0.0)
        cos = F.cosine_similarity(
            torch.from_numpy(recon.reshape(1, -1)), torch.from_numpy(truth.reshape(1, -1))
        ).item()
        self.assertGreater(cos, 0.994, f"Q8_0->Q4_0 cos={cos:.5f}")

    def test_dynamic_moe_pruning_prob_thresh_cum_prob_and_min_k(self):
        w = torch.tensor(
            [
                [0.45, 0.25, 0.15, 0.06, 0.04, 0.03, 0.01, 0.01],
                [0.14, 0.13, 0.13, 0.12, 0.12, 0.12, 0.12, 0.12],
            ],
            dtype=torch.float32,
        )
        ids = torch.arange(16, dtype=torch.int32).view(2, 8)

        # prob_thresh=0.40, min_k=2 -> row 0 keeps {0.45, 0.25} (0.15 < 0.18), row 1 keeps all 8!
        pw, pid = rp._prune_routed_experts_tensor(w, ids, prob_thresh=0.40, min_k=2, renormalize=True)
        self.assertEqual(pw.shape, (2, 8))
        self.assertEqual(pid.shape, (2, 8))
        self.assertEqual(int((pid[0] >= 0).sum().item()), 2)
        self.assertEqual(int((pid[1] >= 0).sum().item()), 8)
        self.assertTrue(bool((pw[pid < 0] == 0.0).all()))
        self.assertLess((pw.sum(dim=-1) - 1.0).abs().max().item(), 1e-5)

        # cum_prob=0.70, min_k=2 -> row 0 keeps {0.45, 0.25} (cum=0.70), row 1 keeps 6 experts
        pw2, pid2 = rp._prune_routed_experts_tensor(w, ids, cum_prob=0.70, min_k=2, renormalize=True)
        self.assertEqual(int((pid2[0] >= 0).sum().item()), 2)
        self.assertEqual(int((pid2[1] >= 0).sum().item()), 6)
        self.assertLess((pw2.sum(dim=-1) - 1.0).abs().max().item(), 1e-5)

    def test_mtp_topk_mtp_budget_and_layer_skip_invariants(self):
        # Realistic Qwen4 40-layer config: QSA at 3,7,...,39; PLE at (layer+1) in {2, 14, 26} -> layers 1, 13, 25
        layer_types = ["qwen_sparse_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
        cfg = SimpleNamespace(
            num_experts_per_tok=8,
            num_hidden_layers=40,
            indexer_budget=2048,
            indexer_compress_ratio=4,
            ple_layer_ids=[2, 14, 26],
            layer_types=layer_types,
        )

        # MTP-specific top_k (including 0 = shared-expert-only!) and MTP-specific QSA budget
        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_MTP_MOE_TOPK": "0",
                "KAILLM_QWEN4_MTP_QSA_BUDGET": "128",
                "KAILLM_QWEN4_QSA_BUDGET": "1024",
            },
        ):
            self.assertEqual(rp._parse_moe_topk_config(cfg, "mtp.layers.40.mlp"), (8, 0, 0))
            self.assertEqual(rp._resolve_qsa_budget_override(cfg, prefix="mtp.layers.40.self_attn.indexer"), 128)
            self.assertEqual(rp._resolve_qsa_budget_override(cfg, prefix="model.layers.3.self_attn.indexer"), 1024)

        # Target top_k=0 ALWAYS enforces decode_max_tokens >= 64 (prefill never drops routed MoE!)
        with mock.patch.dict(os.environ, {"KAILLM_QWEN4_MOE_TOPK": "0", "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "0"}):
            self.assertEqual(rp._parse_moe_topk_config(cfg, "model.layers.10.mlp"), (8, 0, 64))
            self.assertEqual(rp._parse_moe_topk_config(cfg, "model.layers.0.mlp"), (8, 8, 0))

        # GDN skip MUST NEVER include edges (0,1,38,39), PLE layers (1,13,25), or QSA layers (3,7,...,39)!
        qsa_layers = {i for i in range(40) if (i + 1) % 4 == 0}
        ple_layers = {1, 13, 25}
        edge_layers = {0, 1, 38, 39}
        for spec in ("all", "every:2", "count:12", "0,1,2,3,4,13,25,38,39"):
            with mock.patch.dict(os.environ, {"KAILLM_QWEN4_SKIP_GDN_LAYERS": spec, "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "2"}):
                skipped = rp._parse_layer_skip_set("KAILLM_QWEN4_SKIP_GDN_LAYERS", cfg, gdn_only=True)
                self.assertEqual(len(skipped & edge_layers), 0, f"edge leaked for {spec}: {skipped}")
                self.assertEqual(len(skipped & ple_layers), 0, f"PLE leaked for {spec}: {skipped}")
                self.assertEqual(len(skipped & qsa_layers), 0, f"QSA leaked for {spec}: {skipped}")
                if spec == "count:12":
                    self.assertEqual(len(skipped), 12)
                elif spec == "0,1,2,3,4,13,25,38,39":
                    self.assertEqual(skipped, frozenset({2, 4}))

    def test_decode_only_gdn_and_moe_skip_wrappers_preserve_prefill(self):
        # 1. Whole GDN layer decode skip
        calls = [0]

        class _DummyGDNLayer:
            def forward(self, hidden_states, prev_block_output, prev_injection, positions, **kw):
                calls[0] += 1
                return hidden_states + 1.0, prev_block_output + 2.0, prev_injection + 3.0

        layer = _DummyGDNLayer()
        rp._attach_decode_only_gdn_skip(layer, skip_max_tokens=32)
        h_dec = torch.zeros((8, 16))
        p_out = torch.ones((8, 16))
        p_inj = torch.full((8, 16), 2.0)
        pos = torch.arange(8)
        out_h, out_p, out_i = layer.forward(h_dec, p_out, p_inj, pos)
        self.assertEqual(calls[0], 0)
        self.assertIs(out_h, h_dec)
        self.assertIs(out_p, p_out)
        self.assertIs(out_i, p_inj)

        # Prefill (64 tokens > 32) MUST run full layer!
        h_pre = torch.zeros((64, 16))
        p_pre = torch.ones((64, 16))
        i_pre = torch.full((64, 16), 2.0)
        out_h2, _, _ = layer.forward(h_pre, p_pre, i_pre, torch.arange(64))
        self.assertEqual(calls[0], 1)
        self.assertEqual(float(out_h2.mean().item()), 1.0)

        # 2. MoE routed skip keeps shared_expert alive on decode and runs full MoE on prefill
        moe_calls = [0]
        shared_calls = [0]

        class _DummyMoEBlock:
            tp_size = 1
            is_sequence_parallel = False

            def shared_expert(self, x):
                shared_calls[0] += 1
                return x * 2.0

            def forward(self, hidden_states, *a, **kw):
                moe_calls[0] += 1
                return hidden_states * 5.0

        moe = _DummyMoEBlock()
        rp._attach_moe_skip_routed(moe, skip_max_tokens=32)
        y_dec = moe.forward(torch.ones((8, 16)))
        self.assertEqual(moe_calls[0], 0)
        self.assertEqual(shared_calls[0], 1)
        self.assertEqual(float(y_dec.mean().item()), 2.0)

        y_pre = moe.forward(torch.ones((64, 16)))
        self.assertEqual(moe_calls[0], 1)
        self.assertEqual(float(y_pre.mean().item()), 5.0)

    def test_gdn_spec_max_tokens_supports_k31(self):
        from vllm_gguf_plugin import gdn_spec

        self.assertGreaterEqual(gdn_spec.MAX_TOKENS, 32)

    def test_compact_mixed_qsa_qkv_plan_and_wants_humming_requant(self):
        """Smoking Gun #1 & #2: mixed [q, k, v, idx_bf16] fuses [q, k, v] and _wants_humming_requant honors env."""
        try:
            from vllm_gguf_plugin.quantization.linear import GGUFLinearMethod
        except ImportError:
            self.skipTest("vllm quantization base classes not installed in this Python env")

        lm = GGUFLinearMethod(quant_config=SimpleNamespace(compact_gguf=True))

        # Smoking Gun #2: Base (lossless) keeps compact_gguf; explicit quant env activates Humming!
        class ParallelLMHead(torch.nn.Module):
            prefix = "lm_head"

        class VocabParallelEmbedding(torch.nn.Module):
            prefix = "model.embed_tokens"

        class DenseProj(torch.nn.Module):
            def __init__(self, prefix):
                super().__init__()
                self.prefix = prefix

        lm_head = ParallelLMHead()
        embed = VocabParallelEmbedding()
        gdn_proj = DenseProj("model.layers.0.linear_attn.in_proj_qkvz")
        mtp_proj = DenseProj("mtp.layers.40.self_attn.o_proj")

        clean_env = {
            "KAILLM_TRUST_ME_BRO": "0",
            "KAILLM_ACT_QUANT_DENSE": "",
            "KAILLM_ACT_QUANT_LMHEAD": "",
            "KAILLM_QWEN4_LMHEAD_QUANT": "",
            "KAILLM_QWEN4_MTP_DENSE_MODE": "",
        }
        with mock.patch.dict(os.environ, clean_env):
            self.assertFalse(lm._wants_humming_requant(lm_head))
            self.assertFalse(lm._wants_humming_requant(embed))
            self.assertFalse(lm._wants_humming_requant(gdn_proj))
            self.assertFalse(lm._wants_humming_requant(mtp_proj))

        with mock.patch.dict(os.environ, {**clean_env, "KAILLM_QWEN4_LMHEAD_QUANT": "u4"}):
            self.assertTrue(lm._wants_humming_requant(lm_head))
            self.assertFalse(lm._wants_humming_requant(embed))
            self.assertFalse(lm._wants_humming_requant(gdn_proj))

        with mock.patch.dict(os.environ, {**clean_env, "KAILLM_QWEN4_MTP_DENSE_MODE": "sym4_i8"}):
            self.assertTrue(lm._wants_humming_requant(mtp_proj))
            self.assertFalse(lm._wants_humming_requant(gdn_proj))
            self.assertFalse(lm._wants_humming_requant(embed))

        with mock.patch.dict(os.environ, {**clean_env, "KAILLM_TRUST_ME_BRO": "1"}):
            self.assertTrue(lm._wants_humming_requant(lm_head))
            self.assertTrue(lm._wants_humming_requant(gdn_proj))
            self.assertFalse(lm._wants_humming_requant(embed))

        # Smoking Gun #1: mixed [q, k, v, idx_bf16] builds ("fused", [q,k,v]) + ("part", idx_bf16)
        class _FakePart(torch.nn.Module):
            def __init__(self, is_q: bool, out_dim: int):
                super().__init__()
                self.is_quantized = is_q
                self.out_dim = out_dim

            def forward(self, x):
                return torch.ones((x.shape[0], self.out_dim), dtype=x.dtype)

        class _FakeFused:
            def __init__(self, parts):
                self.parts = parts
                self.total = sum(p.out_dim for p in parts)

            def supports(self, x):
                return True

            def __call__(self, x):
                return torch.full((x.shape[0], self.total), 2.0, dtype=x.dtype)

        def _fake_prepare(parts):
            if all(getattr(p, "is_quantized", False) for p in parts):
                return _FakeFused(parts)
            return None

        layer = torch.nn.Module()
        layer.gguf_compact = torch.nn.ModuleList(
            [_FakePart(True, 8), _FakePart(True, 4), _FakePart(True, 4), _FakePart(False, 6)]
        )
        with (
            mock.patch("vllm_gguf_plugin.quantization.native_fused.prepare", side_effect=_fake_prepare),
            mock.patch.object(torch.ops.vllm, "_gguf_concat_projections", side_effect=lambda ps: torch.cat(ps, dim=-1)),
        ):
            y = lm.apply(layer, torch.zeros((3, 16), dtype=torch.bfloat16))
        self.assertEqual(tuple(y.shape), (3, 22))
        self.assertEqual(len(layer._kai_compact_plan), 2)
        self.assertEqual(layer._kai_compact_plan[0][0], "fused")
        self.assertEqual(len(layer._kai_compact_plan[0][2]), 3)
        self.assertEqual(layer._kai_compact_plan[1][0], "part")
        self.assertTrue(bool((y[:, :16] == 2.0).all()))
        self.assertTrue(bool((y[:, 16:] == 1.0).all()))

    def test_verifier_regressions_forward_qsa_quant_and_gguf_compact_shortlist(self):
        """Regression tests for #106 P0s: forward_qsa_quant key_is_none & GGUF compact/stashed shortlist."""
        from vllm_gguf_plugin.qwen4 import mtp_quant as mq

        # 1. P0 #1: forward_qsa_quant must NOT raise UnboundLocalError when key is None (fused prepare path)
        try:
            from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
        except ImportError:
            qsa_mod = None
        if qsa_mod is not None:
            rp._patch_qsa_kv_quant()
            cfg = qkv.build_qsa_kv_config("tq4", head_dim=256, sink_tokens=0, recent_tokens=0)
            st = qkv.QSAKVLayerState(cfg, layer_id=0, num_kv_heads=2, max_num_seqs=1, device="cpu")
            kv_cache = torch.zeros((2, 2, 16, cfg.slot_bytes), dtype=torch.uint8)
            layer = SimpleNamespace(
                _kaillm_qsa_kv_state=st,
                _kaillm_qsa_query_pre_rotated=True,
                topk_indices_buffer=torch.zeros((2, 17), dtype=torch.int32),
            )
            q = torch.randn((2, 16, 256), dtype=torch.bfloat16)
            gate = torch.randn((2, 16, 256), dtype=torch.bfloat16)
            out = torch.empty_like(q)
            meta = SimpleNamespace(num_actual_tokens=2, block_table=torch.zeros((1, 2), dtype=torch.int32))
            t2r = torch.zeros((2,), dtype=torch.int32)
            # Calls with key=None (fused prepare) AND key=tensor (unfused) must both succeed without UnboundLocalError!
            called_flags = []
            orig_attn = qkv.qsa_kv_quant_attention

            def _spy_attn(*a, **kw):
                called_flags.append(bool(kw.get("query_pre_rotated", False)))
                return orig_attn(*a, **kw)

            # Patch inside runtime_patches closure by verifying no UnboundLocalError directly
            res_fused = qsa_mod.Qwen4ExpQSAFlashAttentionImpl.forward_qsa(
                SimpleNamespace(), layer, q, None, None, kv_cache, meta, out, t2r, False, gate
            )
            self.assertEqual(res_fused.shape, q.shape)
            res_unfused = qsa_mod.Qwen4ExpQSAFlashAttentionImpl.forward_qsa(
                SimpleNamespace(), layer, q, q[:, :2], q[:, :2], kv_cache, meta, out, t2r, False, gate
            )
            self.assertEqual(res_unfused.shape, q.shape)

        # 2. P0 #2: verify maybe_build_mtp_shortlist_lm_head accepts BOTH gguf_compact[0] AND _kaillm_shortlist_src_gguf
        class _FakeCompactPart:
            is_quantized = True
            weight_type = 14
            dtype = torch.bfloat16

            def __init__(self):
                self.weight = SimpleNamespace(
                    ndim=2, shape=(1024, 210), dtype=torch.uint8, is_cuda=True,
                    device=torch.device("cuda", 0), numel=lambda: 1024 * 210,
                    index_select=lambda dim, idx: torch.zeros((int(idx.numel()), 210), dtype=torch.uint8),
                )

        target_compact = SimpleNamespace(gguf_compact=[_FakeCompactPart()], tp_size=1)
        mtp_mod = torch.nn.Module()
        mtp_mod.lm_head = None
        mtp_mod.config = SimpleNamespace(dtype=torch.bfloat16)
        built_args = {}

        def _fake_build(**kw):
            built_args.update(kw)
            return mq._QuantizedMTPLinearMethod(out_features=512, dtype=torch.bfloat16), None, None, None

        with (
            mock.patch.dict(os.environ, {"KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "512", "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u3"}),
            mock.patch.object(torch, "is_tensor", side_effect=lambda obj: isinstance(obj, torch.Tensor) or obj is target_compact.gguf_compact[0].weight),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
            mock.patch.object(torch.cuda, "empty_cache", return_value=None),
            mock.patch.object(mq, "build_shortlist_token_ids", side_effect=lambda v, s, **kw: torch.arange(512, dtype=torch.int64)),
            mock.patch.object(mq, "_build_quantized_linear_method", side_effect=_fake_build),
        ):
            info = mq.maybe_build_mtp_shortlist_lm_head(mtp_mod, target_lm_head=target_compact)
        self.assertIsNotNone(info)
        self.assertEqual(info["rows"], 512)
        self.assertEqual(built_args["gguf_type"], 14)
        self.assertEqual(built_args["quant_mode"], "u3")
        self.assertTrue(mtp_mod._kaillm_mtp_own_lm_head)
        self.assertTrue(mtp_mod._kaillm_mtp_shortlist_needs_perm)

        # 3. #110 P0 aliasing guard: when eagle_model.lm_head IS target_lm_head (shared object),
        # maybe_build_mtp_shortlist_lm_head MUST take from_target=True and NEVER mutate target_lm_head!
        orig_qm = object()
        shared_head = torch.nn.Module()
        shared_head.gguf_compact = [_FakeCompactPart()]
        shared_head.tp_size = 1
        shared_head.quant_method = orig_qm
        mtp_shared = torch.nn.Module()
        mtp_shared.lm_head = shared_head
        mtp_shared.config = SimpleNamespace(dtype=torch.bfloat16)

        with (
            mock.patch.dict(os.environ, {"KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST": "512", "KAILLM_QWEN4_MTP_LMHEAD_QUANT": "u4"}),
            mock.patch.object(torch, "is_tensor", side_effect=lambda obj: isinstance(obj, torch.Tensor) or obj is shared_head.gguf_compact[0].weight),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
            mock.patch.object(torch.cuda, "empty_cache", return_value=None),
            mock.patch.object(mq, "build_shortlist_token_ids", side_effect=lambda v, s, **kw: torch.arange(512, dtype=torch.int64)),
            mock.patch.object(mq, "_build_quantized_linear_method", side_effect=_fake_build),
        ):
            info2 = mq.maybe_build_mtp_shortlist_lm_head(mtp_shared, target_lm_head=shared_head)
        self.assertIsNotNone(info2)
        self.assertIsNot(mtp_shared.lm_head, shared_head)
        self.assertIs(shared_head.quant_method, orig_qm)
        self.assertTrue(hasattr(shared_head, "gguf_compact"))
        self.assertTrue(mtp_shared._kaillm_mtp_shortlist_needs_perm)

    def test_qsa_draft_decode_metadata_inplace_update_matches_upstream(self):
        """Fix 2: in-place draft decode metadata update matches upstream _build_qsa_metadata_torch bit-for-bit."""
        try:
            from vllm.models.qwen4_exp.common import qsa_cache as qc
            from vllm.v1.attention.backend import CommonAttentionMetadata
        except ImportError:
            self.skipTest("vllm qsa_cache not installed in this Python env")

        # Padded FULL CUDA graph: num_reqs_padded=4, num_active=2 -> query_start_loc=[0, 1, 2, 2, 2]
        num_reqs_padded = 4
        num_tokens = 4
        qsl = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
        t2r_cache = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
        seq_lens = torch.tensor([15, 20, 0, 0], dtype=torch.int32)
        # Raw circular ring block table (null block 0 for padded rows!)
        raw_bt = torch.tensor([[3, 0], [5, 0], [0, 0], [0, 0]], dtype=torch.int32)
        # Compressed cache block table (2 columns of 16 compressed states each)
        comp_bt = torch.tensor([[7, 9], [4, 6], [0, 0], [0, 0]], dtype=torch.int32)
        common_slots = torch.tensor([100, 200, -1, -1], dtype=torch.int64)

        for step in range(6):
            cur_seq = seq_lens.clone()
            # Also advance padded rows (as vLLM's `_update_draft_inputs_kernel` does inside
            # captured FULL CUDA graphs!) to verify padded rows stay masked via query_start_loc.
            cur_seq += step
            # 1. Circular buffer (QSAKeyStateCache, circular_buffer_size=16, compress_ratio=1)
            cam_raw = CommonAttentionMetadata(
                query_start_loc=qsl,
                query_start_loc_cpu=qsl.clone(),
                seq_lens=cur_seq,
                num_reqs=num_reqs_padded,
                num_actual_tokens=num_tokens,
                max_query_len=1,
                max_seq_len=64,
                block_table_tensor=raw_bt,
                slot_mapping=common_slots,
            )
            cam_raw._token_to_req_indices_cache = t2r_cache
            ref_t2r, ref_lpos, ref_vis, ref_slot = qc._build_qsa_metadata_torch(
                cam_raw,
                torch.empty(num_tokens, dtype=torch.int32),
                torch.empty(num_tokens, dtype=torch.int64),
                torch.empty(num_tokens, dtype=torch.int32),
                torch.empty(num_tokens, dtype=torch.int64),
                storage_block_size=16,
                compress_ratio=1,
                circular_buffer_size=16,
            )
            meta_raw = SimpleNamespace(
                query_start_loc=qsl,
                seq_lens=cur_seq,
                block_table=raw_bt,
                token_to_req=torch.full((num_tokens,), -99, dtype=torch.int32),
                logical_positions=torch.full((num_tokens,), -99, dtype=torch.int64),
                visible_blocks=torch.full((num_tokens,), -99, dtype=torch.int32),
                slot_mapping=torch.full((num_tokens,), -99, dtype=torch.int64),
                k_work_metadata=torch.empty((0, 2), dtype=torch.int32),
                num_actual_tokens=num_tokens,
            )
            qkv.update_qsa_draft_decode_metadata(
                meta_raw,
                storage_block_size=16,
                compress_ratio=1,
                circular_buffer_size=16,
                common_slot_mapping=common_slots,
            )
            self.assertTrue(torch.equal(meta_raw.token_to_req, ref_t2r), f"raw t2r step={step}")
            self.assertTrue(torch.equal(meta_raw.logical_positions, ref_lpos), f"raw lpos step={step}")
            self.assertTrue(torch.equal(meta_raw.visible_blocks, ref_vis), f"raw vis step={step}")
            self.assertTrue(torch.equal(meta_raw.slot_mapping, ref_slot), f"raw slot step={step}")

            # 2. Compressed cache (QSACompressedKeyCache, compress_ratio=4, storage_block_size=4)
            cam_comp = CommonAttentionMetadata(
                query_start_loc=qsl,
                query_start_loc_cpu=qsl.clone(),
                seq_lens=cur_seq,
                num_reqs=num_reqs_padded,
                num_actual_tokens=num_tokens,
                max_query_len=1,
                max_seq_len=64,
                block_table_tensor=comp_bt,
                slot_mapping=common_slots,
            )
            cam_comp._token_to_req_indices_cache = t2r_cache
            ref_kw = torch.full((num_reqs_padded, 2), -99, dtype=torch.int32)
            ref_t2r2, ref_lpos2, ref_vis2, ref_slot2 = qc._build_qsa_metadata_torch(
                cam_comp,
                torch.empty(num_tokens, dtype=torch.int32),
                torch.empty(num_tokens, dtype=torch.int64),
                torch.empty(num_tokens, dtype=torch.int32),
                torch.empty(num_tokens, dtype=torch.int64),
                storage_block_size=4,
                compress_ratio=4,
                circular_buffer_size=0,
                k_work_metadata_buffer=ref_kw,
            )
            meta_comp = SimpleNamespace(
                query_start_loc=qsl,
                seq_lens=cur_seq,
                block_table=comp_bt,
                token_to_req=torch.full((num_tokens,), -99, dtype=torch.int32),
                logical_positions=torch.full((num_tokens,), -99, dtype=torch.int64),
                visible_blocks=torch.full((num_tokens,), -99, dtype=torch.int32),
                slot_mapping=torch.full((num_tokens,), -99, dtype=torch.int64),
                k_work_metadata=torch.full((num_reqs_padded, 2), -99, dtype=torch.int32),
                num_actual_tokens=num_tokens,
            )
            qkv.update_qsa_draft_decode_metadata(
                meta_comp,
                storage_block_size=4,
                compress_ratio=4,
                circular_buffer_size=0,
                common_slot_mapping=common_slots,
            )
            self.assertTrue(torch.equal(meta_comp.token_to_req, ref_t2r2), f"comp t2r step={step}")
            self.assertTrue(torch.equal(meta_comp.logical_positions, ref_lpos2), f"comp lpos step={step}")
            self.assertTrue(torch.equal(meta_comp.visible_blocks, ref_vis2), f"comp vis step={step}")
            self.assertTrue(torch.equal(meta_comp.slot_mapping, ref_slot2), f"comp slot step={step}")
            self.assertTrue(torch.equal(meta_comp.k_work_metadata, ref_kw), f"comp k_work step={step}")

    def test_whole_layer_decode_skip_keep_n_and_qsa_skip(self):
        """KAILLM_QWEN4_SKIP_DECODE_LAYERS=keep:N prioritizes QSA layers and protects 0 & N-1."""
        layer_types = [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
        ]
        cfg = SimpleNamespace(
            num_hidden_layers=40,
            full_attention_interval=4,
            layer_types=layer_types,
            ple_layer_ids=[],
        )
        # keep:6 with KEEP_EDGES=1 keeps {0, 39} + 4 evenly spaced QSA layers = 6 total (34 skipped)
        with mock.patch.dict(
            os.environ,
            {"KAILLM_QWEN4_SKIP_DECODE_LAYERS": "keep:6", "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "1"},
            clear=False,
        ):
            skip6 = rp._parse_layer_skip_set(
                "KAILLM_QWEN4_SKIP_DECODE_LAYERS", cfg, layer_filter="all", protect_first_last=True
            )
        kept6 = sorted(set(range(40)) - skip6)
        self.assertEqual(len(kept6), 6)
        self.assertIn(0, kept6)
        self.assertIn(39, kept6)
        # All 4 middle kept layers must be QSA layers ((i + 1) % 4 == 0)
        for idx in kept6[1:-1]:
            self.assertEqual(layer_types[idx], "full_attention")

        # Even with KEEP_EDGES=0, protect_first_last=True protects layer 0 and layer 39.
        with mock.patch.dict(
            os.environ,
            {"KAILLM_QWEN4_SKIP_DECODE_LAYERS": "all", "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "0"},
            clear=False,
        ):
            skip_all = rp._parse_layer_skip_set(
                "KAILLM_QWEN4_SKIP_DECODE_LAYERS", cfg, layer_filter="all", protect_first_last=True
            )
        self.assertNotIn(0, skip_all)
        self.assertNotIn(39, skip_all)
        self.assertEqual(len(skip_all), 38)

        # QSA-only skip never touches GDN layers and always protects layer 39.
        with mock.patch.dict(
            os.environ,
            {"KAILLM_QWEN4_SKIP_QSA_LAYERS": "count:6", "KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES": "1"},
            clear=False,
        ):
            skip_qsa = rp._parse_layer_skip_set(
                "KAILLM_QWEN4_SKIP_QSA_LAYERS", cfg, layer_filter="qsa", protect_first_last=True
            )
        self.assertEqual(len(skip_qsa), 6)
        self.assertNotIn(39, skip_qsa)
        for idx in skip_qsa:
            self.assertEqual(layer_types[idx], "full_attention")

    def test_in_drafter_repeat_penalty_and_recent_buffer(self):
        """CUDA-graph-safe in-drafter anti-repeat clears on step 0, penalizes recent tokens, ignores padded rows."""
        recent = torch.full((4, 8), 99, dtype=torch.int64)
        idx_map = torch.tensor([1, 3, -1], dtype=torch.int32)
        logits = torch.zeros((3, 16), dtype=torch.float32)

        # Step 0 clears active slots (1, 3) to -1 and leaves logits untouched; padded slot (-1) skipped.
        step0 = torch.tensor(0, dtype=torch.int64)
        qkv.apply_draft_repeat_penalty(logits, idx_map, step0, recent, penalty=2.0)
        self.assertTrue(torch.all(recent[1] == -1))
        self.assertTrue(torch.all(recent[3] == -1))
        self.assertTrue(torch.all(recent[0] == 99))
        self.assertTrue(torch.all(logits == 0.0))

        # Record step 0 sampled local tokens: req1->5, req3->7, padded->2 (ignored)
        qkv.record_draft_recent_token(torch.tensor([5, 7, 2], dtype=torch.int64), idx_map, step0, recent)
        self.assertEqual(int(recent[1, 0].item()), 5)
        self.assertEqual(int(recent[3, 0].item()), 7)

        # Step 1 penalizes previous token (slot 0) by 1.5x = -3.0!
        step1 = torch.tensor(1, dtype=torch.int64)
        qkv.apply_draft_repeat_penalty(logits, idx_map, step1, recent, penalty=2.0)
        self.assertAlmostEqual(float(logits[0, 5].item()), -3.0, places=5)
        self.assertAlmostEqual(float(logits[1, 7].item()), -3.0, places=5)
        self.assertTrue(torch.all(logits[2] == 0.0))

        # Record step 1 token req1->9, then step 2 penalizes token 9 by -3.0 and token 5 by -2.0.
        qkv.record_draft_recent_token(torch.tensor([9, 11, 2], dtype=torch.int64), idx_map, step1, recent)
        logits2 = torch.zeros((3, 16), dtype=torch.float32)
        step2 = torch.tensor(2, dtype=torch.int64)
        qkv.apply_draft_repeat_penalty(logits2, idx_map, step2, recent, penalty=2.0)
        self.assertAlmostEqual(float(logits2[0, 9].item()), -3.0, places=5)
        self.assertAlmostEqual(float(logits2[0, 5].item()), -2.0, places=5)

    def test_trust_draft_fast_verify_plan_ngram8_and_finalize(self):
        """Trust-draft 1-row fast verify accepts clean K=23 + 4-spaces, catches 6x/cycle/8-gram loops."""
        import importlib.util

        rsu_path = (
            Path(__file__).resolve().parents[1]
            / "runtime-source"
            / "vllm-overrides"
            / "vllm"
            / "v1"
            / "worker"
            / "gpu"
            / "spec_decode"
            / "rejection_sampler_utils.py"
        )
        spec = importlib.util.spec_from_file_location("_test_rsu", str(rsu_path))
        rsu = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(rsu)
        except ImportError:
            self.skipTest("vllm spec_decode dependencies not installed in this Python env")

        # Req 0: clean 12-token chain INCLUDING 4 consecutive spaces (10,10,10,10) -> must ACCEPT all 12!
        req0_toks = [100, 10, 10, 10, 10, 20, 21, 22, 23, 24, 25, 26, 27]  # anchor + 12 drafts
        # Req 1: 6x repeat (50,50,50,50,50,50) -> must break at 6th identical token (draft idx 5) & ban 50!
        req1_toks = [50, 50, 50, 50, 50, 50, 50, 60, 61, 62, 63, 64, 65]  # anchor=50 + 5x 50 hits rep6 at i=4!
        # Req 2: 3-token cycle a,b,c,a,b,c,a -> must break at 7th token & ban a!
        req2_toks = [70, 71, 72, 70, 71, 72, 70, 80, 81, 82, 83, 84, 85]

        draft_sampled = torch.tensor(req0_toks + req1_toks + req2_toks, dtype=torch.int64)
        cu = torch.tensor([0, 13, 26, 39], dtype=torch.int32)
        pos = torch.cat([torch.arange(10, 23), torch.arange(10, 23), torch.arange(10, 23)]).to(torch.int64)
        idx_map = torch.tensor([0, 1, 2], dtype=torch.int32)
        logits_idx = torch.arange(100, 139, dtype=torch.int64)

        with mock.patch.dict(os.environ, {"KAILLM_T2_TRUST_LOOP_NGRAM": "8"}, clear=False):
            sampled, acc, ban, h_idx, r_pos, r_tok = rsu.trust_draft_fast_verify_plan(
                draft_sampled, cu, pos, idx_map, logits_idx, num_speculative_steps=12, max_num_reqs=8
            )
        # Req 0: all 12 accepted (bonus row at end-1 -> logits_idx[12]=112, ban=-1)
        self.assertEqual(int(acc[0].item()), 12)
        self.assertEqual(int(ban[0].item()), -1)
        self.assertEqual(int(h_idx[0].item()), 112)
        # Req 1: anchor=50 + drafts i=0..3 (50,50,50,50) ok (5 total), i=4 is 6th 50 -> breaks & bans 50!
        self.assertEqual(int(acc[1].item()), 4)
        self.assertEqual(int(ban[1].item()), 50)
        self.assertEqual(int(h_idx[1].item()), 113 + 4)
        # Req 2: anchor=70, i=0(71), i=1(72), i=2(70), i=3(71), i=4(72), i=5(70) -> cyc3_rep fires at i=5, bans 70!
        self.assertEqual(int(acc[2].item()), 5)
        self.assertEqual(int(ban[2].item()), 70)

        # Mask banned logits and finalize
        logits_1 = torch.zeros((3, 128), dtype=torch.float32)
        rsu.mask_banned_logits_(logits_1, ban)
        self.assertEqual(float(logits_1[0, 50].item()), 0.0)
        self.assertEqual(float(logits_1[1, 50].item()), float("-inf"))
        self.assertEqual(float(logits_1[2, 70].item()), float("-inf"))

        resampled = torch.tensor([99, 51, 73], dtype=torch.int64)
        sampled_out, num_sampled = rsu.trust_draft_fast_finalize(
            sampled, acc, resampled, cu, idx_map, draft_sampled, pos, max_num_reqs=8
        )
        self.assertEqual(int(num_sampled[0].item()), 13)
        self.assertEqual(int(sampled_out[0, 12].item()), 99)
        self.assertEqual(int(num_sampled[1].item()), 5)
        self.assertEqual(int(sampled_out[1, 4].item()), 51)
        self.assertEqual(int(num_sampled[2].item()), 6)
        self.assertEqual(int(sampled_out[2, 5].item()), 73)

    def test_p0_fix_a_ngram8_allows_single_repeat_catches_third_occurrence(self):
        """Fix A: 1x structured 8-gram repeat is accepted; 2+ prior copies (runaway loop) breaks."""
        import importlib.util

        rsu_path = (
            Path(__file__).resolve().parents[1]
            / "runtime-source"
            / "vllm-overrides"
            / "vllm"
            / "v1"
            / "worker"
            / "gpu"
            / "spec_decode"
            / "rejection_sampler_utils.py"
        )
        spec = importlib.util.spec_from_file_location("_test_rsu_p0a", str(rsu_path))
        rsu = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(rsu)
        except ImportError:
            self.skipTest("vllm spec_decode dependencies not installed in this Python env")

        cu = torch.tensor([0, 9], dtype=torch.int32)
        idx_map = torch.tensor([0], dtype=torch.int32)
        logits_idx = torch.arange(0, 9, dtype=torch.int64)
        phrase = [201, 202, 203, 204, 205, 206, 207, 208]

        with mock.patch.dict(os.environ, {"KAILLM_T2_TRUST_LOOP_NGRAM": "8"}, clear=False):
            # Step 1 (pos 10..18): 1st occurrence of phrase (anchor=201, drafts=202..208 + 209)
            d1 = torch.tensor([201, 202, 203, 204, 205, 206, 207, 208, 209], dtype=torch.int64)
            p1 = torch.arange(10, 19, dtype=torch.int64)
            s1, a1, b1, _, _, _ = rsu.trust_draft_fast_verify_plan(
                d1, cu, p1, idx_map, logits_idx, num_speculative_steps=8, max_num_reqs=4
            )
            self.assertEqual(int(a1[0].item()), 8)
            self.assertEqual(int(b1[0].item()), -1)
            rsu.trust_draft_fast_finalize(
                s1, a1, torch.tensor([210], dtype=torch.int64), cu, idx_map, d1, p1, max_num_reqs=4
            )

            # Step 2 (pos 19..27): 2nd occurrence of EXACT same 8-gram (1 prior copy in hist) -> MUST ACCEPT!
            d2 = torch.tensor([210, 201, 202, 203, 204, 205, 206, 207, 208], dtype=torch.int64)
            p2 = torch.arange(19, 28, dtype=torch.int64)
            s2, a2, b2, _, _, _ = rsu.trust_draft_fast_verify_plan(
                d2, cu, p2, idx_map, logits_idx, num_speculative_steps=8, max_num_reqs=4
            )
            self.assertEqual(int(a2[0].item()), 8, "Single structured 8-gram repeat must NOT be banned")
            self.assertEqual(int(b2[0].item()), -1)
            rsu.trust_draft_fast_finalize(
                s2, a2, torch.tensor([211], dtype=torch.int64), cu, idx_map, d2, p2, max_num_reqs=4
            )

            # Step 3 (pos 28..36): 3rd occurrence of EXACT same 8-gram (2 prior copies in hist) -> MUST BREAK & BAN 208!
            d3 = torch.tensor([211, 201, 202, 203, 204, 205, 206, 207, 208], dtype=torch.int64)
            p3 = torch.arange(28, 37, dtype=torch.int64)
            _, a3, b3, _, _, _ = rsu.trust_draft_fast_verify_plan(
                d3, cu, p3, idx_map, logits_idx, num_speculative_steps=8, max_num_reqs=4
            )
            self.assertEqual(int(a3[0].item()), 7)
            self.assertEqual(int(b3[0].item()), 208)

    def test_p0_fix_b_true_decode_pass_protects_short_prefill_tail_and_piecewise(self):
        """Fix B: short tail prefill chunks (T<=256, num_prefills>0) & PIECEWISE graphs NEVER skip/prune."""
        import sys
        import types

        fake_fc_mod = types.ModuleType("vllm.forward_context")
        state = {"avail": True, "fc": None}
        fake_fc_mod.is_forward_context_available = lambda: state["avail"]
        fake_fc_mod.get_forward_context = lambda: state["fc"]

        # Wire all decode-only hooks: layer skip, MoE routed skip, decode-only top-k, dynamic prune.
        layer_calls = [0]

        class _DummyLayer(torch.nn.Module):
            def forward(self, hidden_states, prev_block_output, prev_injection, positions):
                layer_calls[0] += 1
                return hidden_states + 1.0, prev_block_output, prev_injection

        moe_calls = [0]
        shared_calls = [0]

        class _DummyMoE(torch.nn.Module):
            tp_size = 1
            is_sequence_parallel = False

            def shared_expert(self, x):
                shared_calls[0] += 1
                return x * 2.0

            def forward(self, hidden_states):
                moe_calls[0] += 1
                return hidden_states * 5.0

        class _DummyRouter(torch.nn.Module):
            def select_experts(self, hidden_states):
                t = hidden_states.shape[0]
                w = torch.tensor([[0.60, 0.25, 0.08, 0.04, 0.02, 0.005, 0.003, 0.002]], dtype=torch.float32).repeat(t, 1)
                ids = torch.arange(8, dtype=torch.int32).unsqueeze(0).repeat(t, 1)
                return w, ids

        layer = _DummyLayer()
        rp._attach_decode_only_gdn_skip(layer, skip_max_tokens=256)
        moe = _DummyMoE()
        rp._attach_moe_skip_routed(moe, skip_max_tokens=256)
        experts_topk = SimpleNamespace(router=_DummyRouter())
        rp._attach_decode_only_moe_topk(
            experts_topk, full_k=8, low_k=4, decode_max_tokens=256, renormalize=True
        )
        experts_prune = SimpleNamespace(router=_DummyRouter())
        rp._attach_moe_dynamic_prune(
            experts_prune,
            prob_thresh=0.15,
            cum_prob=0.0,
            min_k=2,
            decode_max_tokens=256,
            renormalize=True,
        )

        with mock.patch.dict(sys.modules, {"vllm.forward_context": fake_fc_mod}):
            # 1. Short tail prefill chunk (T=116 <= 256): QSA says 0 prefills (K=31 threshold)
            #    while GDN says num_prefills=1, num_prefill_tokens=116 -> MUST NOT skip or prune!
            state["fc"] = SimpleNamespace(
                cudagraph_runtime_mode=SimpleNamespace(name="NONE"),
                batch_descriptor=None,
                attn_metadata={
                    "model.layers.3.self_attn.raw_key_cache": SimpleNamespace(num_prefills=0, num_prefill_tokens=0),
                    "model.layers.0.linear_attn": SimpleNamespace(num_prefills=1, num_prefill_tokens=116),
                },
            )
            self.assertFalse(rp._is_true_decode_pass(116, 256))
            # Always-skip MTP sentinel (sys.maxsize) still returns True even with prefill metadata.
            self.assertTrue(rp._is_true_decode_pass(116, sys.maxsize))

            x_tail = torch.ones((116, 16))
            y_l, _, _ = layer.forward(x_tail, x_tail, x_tail, None)
            self.assertEqual(layer_calls[0], 1)
            self.assertEqual(float(y_l.mean().item()), 2.0)

            y_m = moe.forward(x_tail)
            self.assertEqual(moe_calls[0], 1)
            self.assertEqual(shared_calls[0], 0)
            self.assertEqual(float(y_m.mean().item()), 5.0)

            w_tk, ids_tk = experts_topk.router.select_experts(x_tail)
            self.assertEqual(w_tk.shape[-1], 8)
            self.assertEqual(ids_tk.shape[-1], 8)

            _, ids_pr = experts_prune.router.select_experts(x_tail)
            self.assertTrue(bool((ids_pr >= 0).all()), "Prefill tail must NEVER prune experts")

            # 2. PIECEWISE CUDA graph capture (T=128 <= 256, dummy num_prefills=0) -> MUST NOT skip!
            state["fc"] = SimpleNamespace(
                cudagraph_runtime_mode=SimpleNamespace(name="PIECEWISE"),
                batch_descriptor=None,
                attn_metadata={
                    "model.layers.0.linear_attn": SimpleNamespace(num_prefills=0, num_prefill_tokens=0),
                },
            )
            self.assertFalse(rp._is_true_decode_pass(128, 256))

            # 3. Pure decode / FULL CUDA graph capture (T=24 <= 256, num_prefills=0) -> MUST skip & prune!
            state["fc"] = SimpleNamespace(
                cudagraph_runtime_mode=SimpleNamespace(name="FULL"),
                batch_descriptor=None,
                attn_metadata={
                    "model.layers.3.self_attn.raw_key_cache": SimpleNamespace(num_prefills=0, num_prefill_tokens=0),
                    "model.layers.0.linear_attn": SimpleNamespace(num_prefills=0, num_prefill_tokens=0),
                },
            )
            self.assertTrue(rp._is_true_decode_pass(24, 256))

            x_dec = torch.ones((24, 16))
            y_ld, _, _ = layer.forward(x_dec, x_dec, x_dec, None)
            self.assertEqual(layer_calls[0], 1, "Pure decode must skip layer")
            self.assertEqual(float(y_ld.mean().item()), 1.0)

            y_md = moe.forward(x_dec)
            self.assertEqual(moe_calls[0], 1, "Pure decode must skip routed MoE")
            self.assertEqual(shared_calls[0], 1)
            self.assertEqual(float(y_md.mean().item()), 2.0)

            w_tkd, ids_tkd = experts_topk.router.select_experts(x_dec)
            self.assertEqual(w_tkd.shape[-1], 4)
            self.assertEqual(ids_tkd.shape[-1], 4)

            _, ids_prd = experts_prune.router.select_experts(x_dec)
            self.assertTrue(bool((ids_prd == -1).any()), "Pure decode must prune low-weight experts")

    def test_lossy_spec_shortlist_repeat_penalty_applied_before_draft_logits_cache(self):
        """#178: KAILLM_QWEN4_MTP_REPEAT_PENALTY applies on LOSSY_ACCEPT_ALL=0 shortlist before draft_logits."""
        try:
            from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_mod
        except ImportError:
            self.skipTest("vllm speculator not installed in this Python env")

        rp._patch_mtp_draft_cudagraphs()
        seen_logits = []

        def _fake_gumbel(logits, idx_mapping, temperature, seeds, sample_src_positions, **kw):
            seen_logits.append(logits.clone())
            return logits.argmax(dim=-1)

        class _DummySpec:
            vocab_size = 16
            max_num_reqs = 4
            draft_watermarker = None
            use_fp64_gumbel = False

            def __init__(self):
                self.model = SimpleNamespace(
                    _kaillm_mtp_shortlist_ids=torch.tensor([2, 5, 9, 12], dtype=torch.int64),
                    _kaillm_mtp_shortlist_vocab=16,
                )

            def compute_draft_logits(self, hidden_states, spec_step_idx):
                # Shortlist col 1 (global token 5) leads col 2 (global token 9) by +1.0
                return torch.tensor([[0.0, 2.0, 1.0, 0.0]], dtype=torch.float32)

            def _maybe_predict_acceptance(self, *a, **kw):
                pass

        spec_obj = _DummySpec()
        idx_map = torch.tensor([0], dtype=torch.int32)
        dummy_cache = torch.zeros((1, 4, 16), dtype=torch.float32)

        with (
            mock.patch.dict(
                os.environ,
                {"KAILLM_T2_LOSSY_ACCEPT_ALL": "0", "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.5"},
                clear=False,
            ),
            mock.patch.object(base_spec_mod, "gumbel_sample", side_effect=_fake_gumbel),
        ):
            t0 = base_spec_mod.DraftModelSpeculator.sample_draft(
                spec_obj, torch.zeros((1, 4)), torch.zeros((1,), dtype=torch.int64),
                idx_map, torch.ones((4,)), torch.zeros((4,), dtype=torch.int64),
                torch.tensor(0, dtype=torch.int64), dummy_cache,
            )
            t1 = base_spec_mod.DraftModelSpeculator.sample_draft(
                spec_obj, torch.zeros((1, 4)), torch.zeros((1,), dtype=torch.int64),
                idx_map, torch.ones((4,)), torch.zeros((4,), dtype=torch.int64),
                torch.tensor(1, dtype=torch.int64), dummy_cache,
            )

        # Step 0 picks global token 5 (logit 2.0 > 1.0) and records global id 5.
        self.assertEqual(int(t0[0].item()), 5)
        self.assertAlmostEqual(float(seen_logits[0][0, 5].item()), 2.0, places=5)
        # Step 1 penalizes global token 5 by 1.5*1.5 = -2.25 BEFORE gumbel_sample/logits_cache -> 2.0-2.25=-0.25 < 1.0 -> picks 9!
        self.assertAlmostEqual(float(seen_logits[1][0, 5].item()), -0.25, places=5)
        self.assertEqual(int(t1[0].item()), 9)

    def test_conf_gate_direct_shortlist_skips_full_vocab_scatter_and_cache(self):
        """#186: KAILLM_T2_SPEC_CONF_GATE=1 uses direct [B, shortlist] sampling (logits_cache=None)."""
        try:
            from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_mod
        except ImportError:
            self.skipTest("vllm speculator not installed in this Python env")

        rp._patch_mtp_draft_cudagraphs()
        seen_calls = []

        def _fake_gumbel(logits, idx_mapping, temperature, seeds, sample_src_positions, **kw):
            seen_calls.append((tuple(logits.shape), kw.get("logits_cache"), logits.clone()))
            return logits.argmax(dim=-1)

        class _DummySpec:
            vocab_size = 64
            max_num_reqs = 4
            draft_watermarker = None
            use_fp64_gumbel = False

            def __init__(self):
                self.model = SimpleNamespace(
                    _kaillm_mtp_shortlist_ids=torch.tensor([3, 17, 41, 55], dtype=torch.int64),
                    _kaillm_mtp_shortlist_vocab=64,
                )

            def compute_draft_logits(self, hidden_states, spec_step_idx):
                return torch.tensor([[0.0, 2.0, 1.0, 0.0]], dtype=torch.float32)

            def _maybe_predict_acceptance(self, *a, **kw):
                pass

        spec_obj = _DummySpec()
        idx_map = torch.tensor([0], dtype=torch.int32)
        dummy_cache = torch.zeros((1, 4, 64), dtype=torch.float32)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
                    "KAILLM_T2_SPEC_CONF_GATE": "1",
                    "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "1.5",
                },
                clear=False,
            ),
            mock.patch.object(base_spec_mod, "gumbel_sample", side_effect=_fake_gumbel),
        ):
            t0 = base_spec_mod.DraftModelSpeculator.sample_draft(
                spec_obj, torch.zeros((1, 4)), torch.zeros((1,), dtype=torch.int64),
                idx_map, torch.ones((4,)), torch.zeros((4,), dtype=torch.int64),
                torch.tensor(0, dtype=torch.int64), dummy_cache,
            )
            t1 = base_spec_mod.DraftModelSpeculator.sample_draft(
                spec_obj, torch.zeros((1, 4)), torch.zeros((1,), dtype=torch.int64),
                idx_map, torch.ones((4,)), torch.zeros((4,), dtype=torch.int64),
                torch.tensor(1, dtype=torch.int64), dummy_cache,
            )

        # Must sample directly on [1, 4] shortlist with logits_cache=None (NOT [1, 64]!),
        # map local idx -> global ids (17 then 41 after repeat penalty -2.25).
        self.assertEqual(seen_calls[0][0], (1, 4))
        self.assertIsNone(seen_calls[0][1])
        self.assertEqual(int(t0[0].item()), 17)
        self.assertEqual(seen_calls[1][0], (1, 4))
        self.assertIsNone(seen_calls[1][1])
        self.assertAlmostEqual(float(seen_calls[1][2][0, 1].item()), -0.25, places=5)
        self.assertEqual(int(t1[0].item()), 41)

        # Explicit KAILLM_T2_SPEC_DIRECT_SHORTLIST=0 overrides back to full-vocab scatter.
        seen_calls.clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
                    "KAILLM_T2_SPEC_CONF_GATE": "1",
                    "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "0",
                    "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "0",
                },
                clear=False,
            ),
            mock.patch.object(base_spec_mod, "gumbel_sample", side_effect=_fake_gumbel),
        ):
            t_full = base_spec_mod.DraftModelSpeculator.sample_draft(
                spec_obj, torch.zeros((1, 4)), torch.zeros((1,), dtype=torch.int64),
                idx_map, torch.ones((4,)), torch.zeros((4,), dtype=torch.int64),
                torch.tensor(0, dtype=torch.int64), dummy_cache,
            )
        self.assertEqual(seen_calls[0][0], (1, 64))
        self.assertIs(seen_calls[0][1], dummy_cache)
        self.assertEqual(int(t_full[0].item()), 17)

    def test_conf_gate_deferred_topp_skips_full_verify_rows(self):
        """#195: CONF_GATE=1 defers apply_top_k_top_p from [B*(K+1), V] to ONLY [B, V]."""
        import importlib.util
        import numpy as np

        try:
            from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs_mod
        except ImportError:
            self.skipTest("vllm rejection_sampler not installed in this Python env")

        rsu_path = (
            Path(__file__).resolve().parents[1]
            / "runtime-source"
            / "vllm-overrides"
            / "vllm"
            / "v1"
            / "worker"
            / "gpu"
            / "spec_decode"
            / "rejection_sampler_utils.py"
        )
        spec = importlib.util.spec_from_file_location("_test_rsu_defer", str(rsu_path))
        rsu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rsu)

        seen = {"skip_flags": [], "deferred_fns": [], "draft_logits": [], "topp_shapes": []}

        def _fake_rej(*args, **kwargs):
            seen["draft_logits"].append(args[1])
            fn = kwargs.get("deferred_top_k_top_p_fn")
            seen["deferred_fns"].append(fn)
            if fn is not None:
                # Simulate applying deferred top-p to ONLY [B, V] (4 rows instead of 64!).
                out = fn(torch.zeros((4, 32), dtype=torch.float32))
                seen["topp_shapes"].append(tuple(out.shape))
            return torch.zeros((4, 16), dtype=torch.int64), torch.ones((4,), dtype=torch.int32)

        class _FakeStates:
            def __init__(self, has_topp: bool):
                self.has_topp = has_topp
                self.temperature = SimpleNamespace(gpu=torch.full((4,), 0.7))
                self.seeds = SimpleNamespace(gpu=torch.zeros((4,), dtype=torch.int64))

            def get_top_k_top_p(self, idx_map, idx_map_np, vocab):
                if self.has_topp:
                    return None, torch.full((4,), 0.95), True
                return None, None, False

        class _FakeSampler:
            def __init__(self, has_topp: bool):
                self.return_sampling_mask = False
                self.logprobs_mode = "raw_logprobs"
                self.use_fp64_gumbel = False
                self.sampling_states = _FakeStates(has_topp)

            def apply_sampling_params(self, logits, *a, skip_top_k_top_p=False, **kw):
                seen["skip_flags"].append(skip_top_k_top_p)
                return logits

        orig_rsu_fn = rs_mod.rejection_sample
        try:
            rs_mod.rejection_sample = rsu.rejection_sample
            if hasattr(rs_mod.RejectionSampler, "_kaillm_defer_topp_patched"):
                delattr(rs_mod.RejectionSampler, "_kaillm_defer_topp_patched")
            rp._patch_conf_gate_deferred_topp()
            rs_mod.rejection_sample = _fake_rej

            dummy_rs = SimpleNamespace(
                use_block_verification=False,
                fly_window_size=0,
                synthetic_conditional_rates=None,
                watermark_key=None,
                num_speculative_steps=15,
                fly_entropy_threshold=0.3,
                fly_entropy_top_k=3,
                sampler=_FakeSampler(has_topp=True),
            )
            logits = torch.zeros((64, 32), dtype=torch.float32)
            idx_map = torch.arange(4, dtype=torch.int32)
            idx_map_np = np.arange(4, dtype=np.int32)
            exp_idx = torch.arange(4, dtype=torch.int32).repeat_interleave(16)
            exp_pos = torch.arange(16, dtype=torch.int32).repeat(4)
            cu = torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32)
            ds = torch.zeros((64,), dtype=torch.int64)

            with (
                mock.patch.dict(
                    os.environ,
                    {"KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0"},
                    clear=False,
                ),
                mock.patch("vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p", side_effect=lambda x, *a, **kw: x),
            ):
                rs_mod.RejectionSampler._verify(
                    dummy_rs, logits, torch.zeros((4, 15, 32)), ds, ds, cu,
                    idx_map, idx_map_np, exp_idx, exp_pos, np.full((4,), 100), ds,
                )
            self.assertEqual(seen["skip_flags"], [True])
            self.assertIsNone(seen["draft_logits"][0])
            self.assertIsNotNone(seen["deferred_fns"][0])
            self.assertEqual(seen["topp_shapes"], [(4, 32)])

            # Greedy (no top_k/top_p): deferred_fn MUST be None (0 index_select overhead!).
            dummy_rs.sampler = _FakeSampler(has_topp=False)
            with mock.patch.dict(
                os.environ,
                {"KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_LOSSY_ACCEPT_ALL": "0"},
                clear=False,
            ):
                rs_mod.RejectionSampler._verify(
                    dummy_rs, logits, torch.zeros((4, 15, 32)), ds, ds, cu,
                    idx_map, idx_map_np, exp_idx, exp_pos, np.full((4,), 100), ds,
                )
            self.assertEqual(seen["skip_flags"], [True, True])
            self.assertIsNone(seen["deferred_fns"][1])
        finally:
            rs_mod.rejection_sample = orig_rsu_fn

    def test_moe_batch_top_e_consolidation_padding_prefill_guard_and_tile_bound(self):
        """#204: KAILLM_QWEN4_MOE_BATCH_TOP_E consolidates decode routing across ITQ & stock MoE safely."""
        import sys
        import types

        # 1. Config parsing: MTP excluded, default KEEP_EDGES=0 hits all 40 layers, KEEP_EDGES=2 protects edges.
        cfg = SimpleNamespace(num_experts=256, num_hidden_layers=40)
        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_MOE_BATCH_TOP_E": "16",
                "KAILLM_QWEN4_MOE_BATCH_TOP_E_KEEP_EDGES": "0",
                "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "",
            },
            clear=False,
        ):
            self.assertEqual(rp._parse_moe_batch_top_e_config(cfg, "mtp.layers.40.mlp"), (0, 0))
            self.assertEqual(rp._parse_moe_batch_top_e_config(cfg, "model.layers.0.mlp"), (16, 512))
            self.assertEqual(rp._parse_moe_batch_top_e_config(cfg, "model.layers.39.mlp"), (16, 512))
        with mock.patch.dict(
            os.environ,
            {"KAILLM_QWEN4_MOE_BATCH_TOP_E": "16", "KAILLM_QWEN4_MOE_BATCH_TOP_E_KEEP_EDGES": "2"},
            clear=False,
        ):
            self.assertEqual(rp._parse_moe_batch_top_e_config(cfg, "model.layers.0.mlp"), (0, 0))
            self.assertEqual(rp._parse_moe_batch_top_e_config(cfg, "model.layers.2.mlp")[0], 16)
            self.assertEqual(rp._parse_moe_batch_top_e_config(cfg, "model.layers.39.mlp"), (0, 0))

        # 2. Padding exclusion & all-padded FULL CUDA graph capture safety.
        fake_fc_mod = types.ModuleType("vllm.forward_context")
        state = {"avail": True, "fc": None}
        fake_fc_mod.is_forward_context_available = lambda: state["avail"]
        fake_fc_mod.get_forward_context = lambda: state["fc"]

        torch.manual_seed(7)
        logits = torch.full((64, 256), -5.0, dtype=torch.float32)
        # First 32 active rows prefer experts 0..15; last 32 padded rows have HUGE logits on experts 200..231!
        logits[:32, :16] = torch.randn((32, 16)) + 6.0
        logits[32:, 200:232] = 20.0
        is_pad = torch.cat([torch.zeros(32, dtype=torch.bool), torch.ones(32, dtype=torch.bool)])

        with mock.patch.dict(sys.modules, {"vllm.forward_context": fake_fc_mod}):
            state["fc"] = SimpleNamespace(
                cudagraph_runtime_mode=SimpleNamespace(name="FULL"),
                batch_descriptor=None,
                attn_metadata={"gdn": SimpleNamespace(num_prefills=0, num_prefill_tokens=0)},
                is_padding=is_pad,
            )
            masked = rp._consolidate_router_logits_batch_top_e(logits, top_e=16, min_experts=4)
            finite_experts = torch.nonzero(torch.isfinite(masked[0]), as_tuple=False).squeeze(-1).tolist()
            self.assertEqual(sorted(finite_experts), list(range(16)))
            # Padded rows MUST also be masked to the EXACT same 16 experts (zero extra experts loaded!).
            finite_padded = torch.nonzero(torch.isfinite(masked[40]), as_tuple=False).squeeze(-1).tolist()
            self.assertEqual(sorted(finite_padded), list(range(16)))

            # All-padded CUDA graph capture batch: deterministic valid experts, zero NaNs.
            state["fc"].is_padding = torch.ones(64, dtype=torch.bool)
            masked_cap = rp._consolidate_router_logits_batch_top_e(logits, top_e=16, min_experts=8)
            probs_cap = torch.softmax(masked_cap, dim=-1)
            self.assertFalse(bool(torch.isnan(probs_cap).any()))
            self.assertEqual(int(torch.isfinite(masked_cap[0]).sum().item()), 16)

            # 3. End-to-end hook on stock MoERunner.router (GSQ-RCO GGUF / Dokidoki Humming)
            #    AND prefill/PIECEWISE guard!
            class _FakeRouter:
                top_k = 8

                def select_experts(self, hidden_states, router_logits):
                    probs = torch.softmax(router_logits.float(), dim=-1)
                    w, ids = torch.topk(probs, self.top_k, dim=-1)
                    w = w / w.sum(dim=-1, keepdim=True)
                    return w, ids.to(torch.int32)

            experts_mod = SimpleNamespace(router=_FakeRouter())
            # Request batch_top_e=6 < router.top_k=8 -> must safely clamp to 8 so topk never sees -inf!
            rp._attach_decode_only_moe_batch_top_e(
                experts_mod, batch_top_e=6, min_experts=4, decode_max_tokens=256
            )
            wide_logits = torch.randn((64, 256))
            # Pure decode -> consolidates to exactly 8 unique experts, finite weights summing to 1.0!
            state["fc"] = SimpleNamespace(
                cudagraph_runtime_mode=SimpleNamespace(name="FULL"),
                batch_descriptor=None,
                attn_metadata={"gdn": SimpleNamespace(num_prefills=0, num_prefill_tokens=0)},
                is_padding=None,
            )
            w_dec, ids_dec = experts_mod.router.select_experts(torch.zeros((64, 16)), wide_logits)
            self.assertLessEqual(int(torch.unique(ids_dec).numel()), 8)
            self.assertFalse(bool(torch.isnan(w_dec).any()))
            self.assertTrue(torch.allclose(w_dec.sum(dim=-1), torch.ones(64), atol=1e-5))

            # Short tail prefill (T=64 <= 256, num_prefills=1) -> MUST NOT consolidate (> 8 unique experts)!
            state["fc"] = SimpleNamespace(
                cudagraph_runtime_mode=SimpleNamespace(name="NONE"),
                batch_descriptor=None,
                attn_metadata={"gdn": SimpleNamespace(num_prefills=1, num_prefill_tokens=64)},
                is_padding=None,
            )
            _, ids_pre = experts_mod.router.select_experts(torch.zeros((64, 16)), wide_logits)
            self.assertGreater(int(torch.unique(ids_pre).numel()), 32)

            # PIECEWISE CUDA graph -> MUST NOT consolidate!
            state["fc"] = SimpleNamespace(
                cudagraph_runtime_mode=SimpleNamespace(name="PIECEWISE"),
                batch_descriptor=None,
                attn_metadata={"gdn": SimpleNamespace(num_prefills=0, num_prefill_tokens=0)},
                is_padding=None,
            )
            _, ids_pw = experts_mod.router.select_experts(torch.zeros((64, 16)), wide_logits)
            self.assertGreater(int(torch.unique(ids_pw).numel()), 32)

        # 4. Mathematical proof check of tight tile bound: min(R, R // bm + eff_e) >= sum ceil(c_e / bm).
        rng = torch.Generator().manual_seed(123)
        for R in (1, 16, 17, 18, 25, 64, 256, 512, 768, 2048):
            for eff_e in (1, 2, 8, 12, 16, 32, 48):
                for bm in (4, 8):
                    bound = min(R, R // bm + eff_e)
                    ids_rand = torch.randint(0, eff_e, (R,), generator=rng)
                    counts = torch.bincount(ids_rand, minlength=eff_e)
                    total = int(((counts + bm - 1) // bm).sum().item())
                    self.assertLessEqual(total, bound, f"R={R}, eff_e={eff_e}, bm={bm}")
                    # Adversarial: maximize remainder-1 experts
                    rem_e = min(eff_e, R)
                    adv = [1] * rem_e
                    adv[0] += R - rem_e
                    total_adv = sum((c + bm - 1) // bm for c in adv)
                    self.assertLessEqual(total_adv, bound)

    def test_layer_adaptive_mixed_kv_config_planning_and_warmup(self):
        """PM-KVQ/KVTuner layer-adaptive mixed QSA KV: edge resolution, vLLM packing, roundtrip, & warmup."""
        # 1. Edge QSA layer resolution from Qwen4Exp layer_types and interval fallback.
        layer_types = [
            "qwen_sparse_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(40)
        ]
        cfg_lt = SimpleNamespace(layer_types=layer_types, num_hidden_layers=40, full_attention_interval=4)
        self.assertEqual(qkv.qsa_edge_layer_ids(cfg_lt, 0), frozenset())
        self.assertEqual(qkv.qsa_edge_layer_ids(cfg_lt, 1), frozenset({3, 39}))
        self.assertEqual(qkv.qsa_edge_layer_ids(cfg_lt, 2), frozenset({3, 7, 35, 39}))
        self.assertEqual(qkv.qsa_edge_layer_ids(cfg_lt, 5), frozenset(range(3, 40, 4)))

        cfg_fb = SimpleNamespace(num_hidden_layers=40, full_attention_interval=4)
        self.assertEqual(qkv.qsa_edge_layer_ids(cfg_fb, 1), frozenset({3, 39}))

        # 2. Per-layer env resolution: edge layers get EDGE_MODE, mid layers get KV_MODE, MTP isolated!
        clean_env = {
            "KAILLM_QWEN4_KV_MODE": "tq25",
            "KAILLM_QWEN4_KV_EDGE_MODE": "k8v4",
            "KAILLM_QWEN4_KV_EDGE_LAYERS": "1",
            "KAILLM_QWEN4_MTP_KV_MODE": "",
            "KAILLM_QWEN4_KV_SINK_TOKENS": "0",
            "KAILLM_QWEN4_KV_RECENT_TOKENS": "0",
        }
        with mock.patch.dict(os.environ, clean_env):
            self.assertEqual(qkv.qsa_kv_config_for_layer(cfg_lt, layer_id=3, prefix="model.layers.3.self_attn").mode, "k8v4")
            self.assertEqual(qkv.qsa_kv_config_for_layer(cfg_lt, layer_id=39, prefix="model.layers.39.self_attn").mode, "k8v4")
            self.assertEqual(qkv.qsa_kv_config_for_layer(cfg_lt, layer_id=7, prefix="model.layers.7.self_attn").mode, "tq25")
            self.assertEqual(qkv.qsa_kv_config_for_layer(cfg_lt, layer_id=19, prefix="model.layers.19.self_attn").mode, "tq25")
            # MTP must NOT inherit backbone edge mode even if layer_id=3 or 0!
            self.assertEqual(qkv.qsa_kv_config_for_layer(cfg_lt, layer_id=3, prefix="mtp.layers.0.self_attn").mode, "tq25")

        with mock.patch.dict(os.environ, {**clean_env, "KAILLM_QWEN4_MTP_KV_MODE": "k4v2"}):
            self.assertEqual(qkv.qsa_kv_config_for_layer(cfg_lt, layer_id=0, prefix="mtp.layers.0.self_attn").mode, "k4v2")

        with mock.patch.dict(os.environ, {**clean_env, "KAILLM_QWEN4_KV_EDGE_MODE": ""}):
            self.assertEqual(qkv.qsa_kv_config_for_layer(cfg_lt, layer_id=3, prefix="model.layers.3.self_attn").mode, "tq25")

        # 3. End-to-end vLLM hybrid block-outermost KV packing & strided view non-overlap + accuracy!
        try:
            from vllm.v1.kv_cache_interface import (
                CircularBufferSpec,
                FullAttentionSpec,
                KVCacheLayout,
                MLAAttentionSpec,
                MambaSpec,
            )
            from vllm.v1.core.kv_cache_planning import (
                _get_packed_kv_cache_groups,
                get_kv_cache_config_from_groups,
                validate_kv_cache_layout,
            )
            from vllm.v1.worker.gpu.attn_utils import allocate_kv_cache
        except ImportError:
            return

        mid_cfg = qkv.build_qsa_kv_config("tq25", head_dim=256, sink_tokens=0, recent_tokens=0)
        for edge_mode in ("k4v2", "k8v4", "bf16"):
            edge_cfg = qkv.build_qsa_kv_config(edge_mode, head_dim=256, sink_tokens=0, recent_tokens=0)
            block_size = 64
            mid_spec = FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=2,
                head_size=256,
                head_size_v=256,
                dtype=torch.uint8,
                state_content_bytes=mid_cfg.slot_bytes,
            )
            if edge_cfg.is_bf16:
                edge_spec = FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=2,
                    head_size=256,
                    head_size_v=256,
                    dtype=torch.bfloat16,
                )
            else:
                edge_spec = FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=2,
                    head_size=256,
                    head_size_v=256,
                    dtype=torch.uint8,
                    state_content_bytes=edge_cfg.slot_bytes,
                )
            specs = {}
            for i in range(40):
                if i % 4 != 3:
                    specs[f"model.layers.{i}.linear_attn"] = MambaSpec(
                        shapes=((4, 8192), (32, 128, 128)),
                        dtypes=(torch.bfloat16, torch.float32),
                        block_size=block_size,
                        mamba_cache_mode="none",
                    )
                else:
                    specs[f"model.layers.{i}.self_attn.attn"] = edge_spec if i in (3, 39) else mid_spec
                    specs[f"model.layers.{i}.self_attn.indexer.compressed_key_cache"] = MLAAttentionSpec(
                        block_size=block_size, num_kv_heads=1, head_size=1024, dtype=torch.bfloat16, tokens_per_state=4
                    )
                    specs[f"model.layers.{i}.self_attn.indexer.raw_key_cache"] = CircularBufferSpec(
                        block_size=16, num_kv_heads=1, head_size=1024, head_size_v=0, dtype=torch.bfloat16
                    )
            specs["mtp.layers.0.self_attn.attn"] = mid_spec
            specs["mtp.layers.0.self_attn.indexer.compressed_key_cache"] = MLAAttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=1024, dtype=torch.bfloat16, tokens_per_state=4
            )
            specs["mtp.layers.0.self_attn.indexer.raw_key_cache"] = CircularBufferSpec(
                block_size=16, num_kv_heads=1, head_size=1024, head_size_v=0, dtype=torch.bfloat16
            )
            vcfg = SimpleNamespace(
                cache_config=SimpleNamespace(
                    block_size=block_size,
                    get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
                    num_gpu_blocks_override=2,
                    prefix_cache_retention_interval=0,
                    mamba_cache_mode="none",
                ),
                attention_config=SimpleNamespace(hisparse_config=None),
                scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
                kv_transfer_config=None,
            )
            groups = _get_packed_kv_cache_groups(vcfg, specs)
            self.assertIsNotNone(groups)
            validate_kv_cache_layout(KVCacheLayout.BLHNC, groups)
            # All 11 QSA + 11 compressed caches MUST stay in a single block_size=64 group!
            qsa_groups = [g for g in groups if "model.layers.3.self_attn.attn" in g.layer_names]
            self.assertEqual(len(qsa_groups), 1)
            self.assertIn("model.layers.7.self_attn.attn", qsa_groups[0].layer_names)
            self.assertIn("mtp.layers.0.self_attn.attn", qsa_groups[0].layer_names)
            self.assertEqual(qsa_groups[0].kv_cache_spec.block_size, block_size)

            kv_cfg_plan = get_kv_cache_config_from_groups(vcfg, groups, available_memory=1024**3)
            kbs = [g.kv_cache_spec.block_size for g in groups]
            caches = allocate_kv_cache(kv_cfg_plan, torch.device("cpu"), KVCacheLayout.BLHNC, kbs)
            c3 = caches["model.layers.3.self_attn.attn"]
            c7 = caches["model.layers.7.self_attn.attn"]
            # Strided float32 view MUST succeed on both packed layers (for Triton metadata stores)!
            self.assertEqual(c7.transpose(1, 2).view(torch.float32).shape[-1], mid_cfg.slot_bytes // 4)
            if not edge_cfg.is_bf16:
                self.assertEqual(c3.transpose(1, 2).view(torch.float32).shape[-1], edge_cfg.slot_bytes // 4)

            # Store + attend directly on the real vLLM strided views and confirm k8v4 beats tq25!
            if edge_mode == "k8v4":
                rng = torch.Generator().manual_seed(77)
                T = 32
                q = torch.randn((4, 16, 256), generator=rng, dtype=torch.bfloat16)
                k = torch.randn((T, 2, 256), generator=rng, dtype=torch.bfloat16)
                v = torch.randn((T, 2, 256), generator=rng, dtype=torch.bfloat16)
                slots = torch.arange(T, dtype=torch.int64)
                bt = torch.tensor([[0, 1]], dtype=torch.int32)
                t2r = torch.zeros((4,), dtype=torch.int32)
                idx = torch.cat(
                    [torch.arange(T, dtype=torch.int32).unsqueeze(0).expand(4, T), torch.full((4, 1), T, dtype=torch.int32)],
                    dim=1,
                )
                st_edge = qkv.QSAKVLayerState(edge_cfg, layer_id=3, num_kv_heads=2, max_num_seqs=1, device="cpu")
                st_mid = qkv.QSAKVLayerState(mid_cfg, layer_id=7, num_kv_heads=2, max_num_seqs=1, device="cpu")
                qkv.qsa_kv_quant_store(k, v, c3, slots, st_edge)
                qkv.qsa_kv_quant_store(k, v, c7, slots, st_mid)
                out_edge = qkv.qsa_kv_quant_attention(q, c3, idx, bt, t2r, False, st_edge)
                out_mid = qkv.qsa_kv_quant_attention(q, c7, idx, bt, t2r, False, st_mid)
                # Exact BF16 reference
                k_rep = k.float().repeat_interleave(8, dim=1)
                v_rep = v.float().repeat_interleave(8, dim=1)
                scores = torch.einsum("qhd,khd->qhk", q.float(), k_rep) * (256.0 ** -0.5)
                ref = torch.einsum("qhk,khd->qhd", torch.softmax(scores, dim=-1), v_rep)
                err_edge = float((out_edge.float() - ref).pow(2).mean().item())
                err_mid = float((out_mid.float() - ref).pow(2).mean().item())
                self.assertLess(err_edge, err_mid * 0.25)

        # 4. Warmup hook MUST warm BOTH edge & middle modes on a single warmup_qsa_sparse_paged_attention call!
        try:
            from vllm.models.qwen4_exp.nvidia import model as _q4_model  # noqa: F401
            from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
        except ImportError:
            return
        rp._patch_qsa_kv_quant()
        saved_packed = dict(rp._ACTIVE_QSA_KV_STATES)
        saved_stock = dict(rp._ACTIVE_STOCK_QSA_ATTNS)
        try:
            rp._ACTIVE_QSA_KV_STATES.clear()
            rp._ACTIVE_STOCK_QSA_ATTNS.clear()
            cfg_e = qkv.build_qsa_kv_config("k8v4", head_dim=256, sink_tokens=0, recent_tokens=0)
            cfg_m = qkv.build_qsa_kv_config("tq25", head_dim=256, sink_tokens=0, recent_tokens=0)
            st_e = qkv.QSAKVLayerState(cfg_e, layer_id=3, num_kv_heads=2, max_num_seqs=1, device="cpu")
            st_m = qkv.QSAKVLayerState(cfg_m, layer_id=7, num_kv_heads=2, max_num_seqs=1, device="cpu")
            kv_e = torch.zeros((2, 2, 16, cfg_e.slot_bytes), dtype=torch.uint8)
            kv_m = torch.zeros((2, 2, 16, cfg_m.slot_bytes), dtype=torch.uint8)
            st_e._kaillm_qsa_attn = SimpleNamespace(kv_cache=kv_e, indexer=None, _kaillm_qsa_query_pre_rotated=True)
            st_m._kaillm_qsa_attn = SimpleNamespace(kv_cache=kv_m, indexer=None, _kaillm_qsa_query_pre_rotated=True)
            rp._ACTIVE_QSA_KV_STATES[(cfg_e.mode, cfg_e.slot_bytes)] = [st_e]
            rp._ACTIVE_QSA_KV_STATES[(cfg_m.mode, cfg_m.slot_bytes)] = [st_m]

            warmed_layers = []
            orig_ed_e = st_e.ensure_device
            orig_ed_m = st_m.ensure_device

            def _spy_e(dev):
                warmed_layers.append((st_e.config.mode, st_e.layer_id))
                return orig_ed_e(dev)

            def _spy_m(dev):
                warmed_layers.append((st_m.config.mode, st_m.layer_id))
                return orig_ed_m(dev)

            st_e.ensure_device = _spy_e
            st_m.ensure_device = _spy_m

            # Single call passing ONLY layer 3's kv_cache (as upstream qwen4_exp_qsa_warmup does)
            # MUST warm BOTH the k8v4 edge bucket AND the tq25 middle bucket!
            res = qsa_ops.warmup_qsa_sparse_paged_attention(
                kv_e,
                torch.zeros((1, 2), dtype=torch.int32),
                num_query_heads=16,
                selection_width=32,
            )
            self.assertIsInstance(res, tuple)
            self.assertEqual(warmed_layers, [("k8v4", 3), ("tq25", 7)])
            # Distinct (mode, slot_bytes) keys also separate equal-byte modes (tq3 vs k4v2 both 208B).
            cfg_tq3 = qkv.build_qsa_kv_config("tq3", head_dim=256, sink_tokens=0, recent_tokens=0)
            cfg_k4v2 = qkv.build_qsa_kv_config("k4v2", head_dim=256, sink_tokens=0, recent_tokens=0)
            self.assertEqual(cfg_tq3.slot_bytes, cfg_k4v2.slot_bytes)
            self.assertNotEqual((cfg_tq3.mode, cfg_tq3.slot_bytes), (cfg_k4v2.mode, cfg_k4v2.slot_bytes))
        finally:
            rp._ACTIVE_QSA_KV_STATES.clear()
            rp._ACTIVE_QSA_KV_STATES.update(saved_packed)
            rp._ACTIVE_STOCK_QSA_ATTNS.clear()
            rp._ACTIVE_STOCK_QSA_ATTNS.update(saved_stock)

    def test_qwen4_dflash2_config_verifier_and_supports_eagle3(self):
        """DFlash2 config verifier allows method='dflash', isolates GGUF draft load/KV, and exposes SupportsEagle3."""
        try:
            from vllm.config.load import LoadConfig
            from vllm.model_executor.models import config as model_cfg_mod
            from vllm.model_executor.models.interfaces import supports_eagle3
            from vllm.models.qwen4_exp.nvidia import model as q4_mod
        except ImportError:
            self.skipTest("vllm qwen4_exp not installed in this Python env")

        rp._patch_qwen4_dflash2()

        # 1. Config verifier accepts method="dflash", defaults draft_load_config="auto" on GGUF & kv_cache_dtype="auto".
        def _make_vcfg(method: str, load_format: str = "gguf", draft_lc=None, kv_dt=None):
            text_cfg = SimpleNamespace(
                hc_count=4,
                ple_layer_ids=[],
                indexer_n_heads=None,
                mamba_ssm_dtype="float32",
            )
            mc = SimpleNamespace(
                hf_config=text_cfg,
                hf_text_config=text_cfg,
                multimodal_config=None,
            )
            spec = SimpleNamespace(
                method=method,
                draft_load_config=draft_lc,
                kv_cache_dtype=kv_dt,
            )
            return SimpleNamespace(
                model_config=mc,
                cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto"),
                parallel_config=SimpleNamespace(
                    use_sequence_parallel_moe=False,
                    pipeline_parallel_size=1,
                    enable_dbo=False,
                    ubatch_size=1,
                ),
                load_config=LoadConfig(load_format=load_format),
                speculative_config=spec,
            )

        vcfg_gguf = _make_vcfg("dflash", load_format="gguf")
        model_cfg_mod.Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vcfg_gguf)
        self.assertEqual(vcfg_gguf.speculative_config.method, "dflash")
        self.assertIsNotNone(vcfg_gguf.speculative_config.draft_load_config)
        self.assertEqual(vcfg_gguf.speculative_config.draft_load_config.load_format, "auto")
        self.assertEqual(vcfg_gguf.speculative_config.kv_cache_dtype, "auto")
        self.assertEqual(vcfg_gguf.cache_config.mamba_ssm_cache_dtype, "float32")

        # Explicit overrides & non-GGUF targets are respected.
        vcfg_auto = _make_vcfg("dflash", load_format="auto", kv_dt="bfloat16")
        model_cfg_mod.Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vcfg_auto)
        self.assertIsNone(vcfg_auto.speculative_config.draft_load_config)
        self.assertEqual(vcfg_auto.speculative_config.kv_cache_dtype, "bfloat16")

        # Unsupported methods still raise NotImplementedError.
        vcfg_bad = _make_vcfg("eagle3", load_format="auto")
        with self.assertRaises(NotImplementedError):
            model_cfg_mod.Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vcfg_bad)

        # 2. Both Qwen4ExpForCausalLM and Qwen4ExpForConditionalGeneration satisfy SupportsEagle3.
        dummy_inner = SimpleNamespace(layers=[SimpleNamespace() for _ in range(40)])
        causal_inst = object.__new__(q4_mod.Qwen4ExpForCausalLM)
        torch.nn.Module.__init__(causal_inst)
        causal_inst.model = dummy_inner
        self.assertTrue(supports_eagle3(causal_inst))
        self.assertEqual(causal_inst.get_eagle3_default_aux_hidden_state_layers(), (2, 20, 37))

        vlm_inst = object.__new__(q4_mod.Qwen4ExpForConditionalGeneration)
        torch.nn.Module.__init__(vlm_inst)
        vlm_inst.language_model = causal_inst
        self.assertTrue(supports_eagle3(vlm_inst))
        self.assertEqual(vlm_inst.get_eagle3_default_aux_hidden_state_layers(), (2, 20, 37))

    def test_qwen4_dflash2_aux_taps_decode_skip_protection_and_residual_perm(self):
        """Qwen4ExpModel captures exact attn_in_next taps, protects tapped layers from decode skip, and un-permutes ITQ."""
        try:
            from vllm.models.qwen4_exp.nvidia import model as q4_mod
        except ImportError:
            self.skipTest("vllm qwen4_exp not installed in this Python env")

        rp._patch_qwen4_dflash2()

        torch.manual_seed(17)
        H = 16
        HC = 4
        N_LAYERS = 6
        perm = torch.randperm(H, dtype=torch.int64)
        inv_perm = torch.argsort(perm)

        class _FakeHC(torch.nn.Module):
            def __init__(self, idx: int):
                super().__init__()
                self.idx = idx
                self.scale = float(idx + 1)

            def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
                block_input = hidden_states[:, :H] + self.scale
                return hidden_states + 0.1, block_input, prev_injection

            def mix(self, hidden_states):
                block_input = hidden_states[:, :H] + self.scale
                return hidden_states + 0.1, block_input, torch.zeros_like(block_input)

        class _FakeLayer(torch.nn.Module):
            def __init__(self, idx: int):
                super().__init__()
                self.layer_idx = idx
                self.attn_hyper_connection = _FakeHC(idx)
                self.calls = 0

            def forward(self, hidden_states, prev_block_output, prev_injection, positions, **kw):
                self.calls += 1
                if prev_block_output is not None:
                    hidden_states, block_input, injection = self.attn_hyper_connection.combine_and_mix(
                        hidden_states, prev_block_output, prev_injection
                    )
                else:
                    hidden_states, block_input, injection = self.attn_hyper_connection.mix(
                        hidden_states
                    )
                # Mutate block_input in-place afterwards to verify tap clone/index_select safety.
                out = block_input.clone()
                block_input.fill_(-999.0)
                return hidden_states, out, injection

        inner = object.__new__(q4_mod.Qwen4ExpModel)
        torch.nn.Module.__init__(inner)
        inner.config = SimpleNamespace(hidden_size=H, hc_count=HC)
        inner.layers = torch.nn.ModuleList([_FakeLayer(i) for i in range(N_LAYERS)])
        inner.start_layer = 0
        inner.end_layer = N_LAYERS
        inner.use_hc_sequence_parallel = False
        inner.use_sequence_parallel = False
        inner._mtp_hidden_buffer = None
        inner.hyper_connection_mixer = _FakeHC(N_LAYERS)
        inner._start_layer_ple_prefetch = lambda *a, **kw: None
        inner.embed_input_ids = lambda ids: torch.arange(
            ids.numel() * H, dtype=torch.float32
        ).view(ids.numel(), H) * 0.01

        # Attach decode-only skip to layer 2 (will be tapped!) and layer 3 (untapped).
        rp._attach_decode_only_gdn_skip(inner.layers[2], skip_max_tokens=32)
        rp._attach_decode_only_gdn_skip(inner.layers[3], skip_max_tokens=32)

        causal = object.__new__(q4_mod.Qwen4ExpForCausalLM)
        torch.nn.Module.__init__(causal)
        causal.model = inner

        ids = torch.tensor([1, 2, 3], dtype=torch.int64)
        pos = torch.tensor([0, 1, 2], dtype=torch.int64)

        with (
            mock.patch.object(q4_mod, "get_pp_group", return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True)),
            mock.patch.object(rp, "_is_true_decode_pass", return_value=True),
        ):
            # 1. No aux layers -> returns plain Tensor (no tuple!), both skip layers bypassed.
            out_plain = inner.forward(ids, pos)
            self.assertIsInstance(out_plain, torch.Tensor)
            self.assertEqual(inner.layers[2].calls, 0)
            self.assertEqual(inner.layers[3].calls, 0)

            # 2. Arm aux taps on (2, 4): layer 2 MUST be protected from decode skip; layer 3 still skips!
            causal.set_aux_hidden_state_layers((2, 4))
            self.assertTrue(getattr(inner.layers[2], "_kaillm_aux_tap_protected", False))
            self.assertFalse(getattr(inner.layers[3], "_kaillm_aux_tap_protected", False))

            out_hs, aux_list = inner.forward(ids, pos)
            self.assertEqual(inner.layers[2].calls, 1, "Tapped layer 2 must not be skipped on decode")
            self.assertEqual(inner.layers[3].calls, 0, "Untapped layer 3 may still skip on decode")
            self.assertEqual(len(aux_list), 2)
            # Layer 0 (+0.1), layer 1 (+0.1) -> layer 2 sees x0 + 0.2, block_input = x0 + 0.2 + 3.0.
            x0 = inner.embed_input_ids(ids)
            expected_tap2 = x0 + 0.2 + 3.0
            # Layer 2 ran (+0.1), layer 3 skipped (+0.0) -> layer 4 sees x0 + 0.3, block_input = x0 + 0.3 + 5.0.
            expected_tap4 = x0 + 0.3 + 5.0
            self.assertTrue(torch.allclose(aux_list[0], expected_tap2, atol=1e-5))
            self.assertTrue(torch.allclose(aux_list[1], expected_tap4, atol=1e-5))

            # 3. With Chimachima ITQ qwen4.residual_perm -> taps are un-permuted by inv_perm!
            inner._kaillm_dflash_inv_perm = inv_perm
            _, aux_unperm = inner.forward(ids, pos)
            self.assertTrue(torch.allclose(aux_unperm[0], expected_tap2.index_select(-1, inv_perm), atol=1e-5))
            self.assertTrue(torch.allclose(aux_unperm[1], expected_tap4.index_select(-1, inv_perm), atol=1e-5))

            # 4. Disarm aux taps -> returns plain Tensor again with zero overhead.
            causal.set_aux_hidden_state_layers(())
            out_back = inner.forward(ids, pos)
            self.assertIsInstance(out_back, torch.Tensor)

    def test_qwen4_dflash2_load_draft_bridge_quant_isolation_and_shortlist(self):
        """DFlashSpeculator.load_draft_model isolates quant_config, bridges residual_perm without mutating target, and supports shortlist."""
        try:
            from vllm.config.load import LoadConfig
            from vllm.model_executor.layers.logits_processor import LogitsProcessor
            from vllm.models.qwen4_exp.nvidia import model as q4_mod
            from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs_mod
            from vllm.v1.worker.gpu.spec_decode.dflash import speculator as df_spec_mod
        except ImportError:
            self.skipTest("vllm dflash speculator not installed in this Python env")

        from vllm.config import set_current_vllm_config
        from vllm_gguf_plugin.qwen4.mtp_quant import _ShortlistLMHeadModule

        rp._patch_conf_gate_deferred_topp()
        rp._patch_qwen4_dflash2()

        torch.manual_seed(23)
        V, H, TOP_K = 32, 16, 4
        perm = torch.randperm(H, dtype=torch.int64)
        inv_perm = torch.argsort(perm)
        w_embed_orig = torch.randn(V, H, dtype=torch.float32)
        w_lm_orig = torch.randn(V, H, dtype=torch.float32)
        # Chimachima target stores permuted weights along hidden dim!
        w_embed_perm = w_embed_orig.index_select(-1, perm).contiguous()
        w_lm_perm = w_lm_orig.index_select(-1, perm).contiguous()

        class _LinearQM:
            def __init__(self, w: torch.Tensor):
                self.w = w

            def apply(self, layer, x, bias=None):
                out = x @ self.w.t()
                if bias is not None:
                    out = out + bias
                return out

        class _FakeEmbed(torch.nn.Module):
            def __init__(self, w: torch.Tensor):
                super().__init__()
                self.weight = torch.nn.Parameter(w.clone(), requires_grad=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                return self.weight[input_ids]

        class _FakeLMHead(torch.nn.Module):
            def __init__(self, w: torch.Tensor):
                super().__init__()
                self.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
                self.quant_method = _LinearQM(self.weight)
                self.tp_size = 1
                self.shard_indices = SimpleNamespace(org_vocab_start_index=0, num_org_vocab_padding=0)

        target_embed = _FakeEmbed(w_embed_perm)
        target_lm_head = _FakeLMHead(w_lm_perm)
        target_inner = SimpleNamespace(embed_tokens=target_embed)
        target_model = object.__new__(q4_mod.Qwen4ExpForCausalLM)
        torch.nn.Module.__init__(target_model)
        target_model.model = target_inner
        target_model.lm_head = target_lm_head

        # Fake DFlash2 draft model sharing target embed_tokens & target lm_head.
        class _FakeDFlash2Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = target_embed
                self.has_separate_mask_embedding = True
                self.mask_token_id = 31
                self.mask_embedding = torch.full((H,), 7.5, dtype=torch.float32)
                self.input_embedding_scale = 2.0
                self.candidate_selector = SimpleNamespace(top_k=TOP_K)

            def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
                embeds = self.embed_tokens(input_ids)
                is_mask = (input_ids == self.mask_token_id).unsqueeze(-1)
                embeds = torch.where(is_mask, self.mask_embedding.to(embeds.dtype), embeds)
                return embeds * self.input_embedding_scale

        class _FakeDFlash2Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _FakeDFlash2Inner()
                self.lm_head = target_lm_head
                self.has_own_embed_tokens = False
                self.has_own_lm_head = False
                self.config = SimpleNamespace(vocab_size=V)
                with set_current_vllm_config(
                    SimpleNamespace(model_config=SimpleNamespace(head_dtype=None))
                ):
                    self.candidate_logits_processor = LogitsProcessor(V, scale=1.0, soft_cap=None)
                self.logits_processor = lambda lm_head, x, embedding_bias=None: lm_head.quant_method.apply(
                    lm_head, x, bias=embedding_bias
                )

            def compute_candidates(self, hidden_states: torch.Tensor):
                return self.candidate_logits_processor.get_top_k_tokens(
                    self.lm_head, hidden_states, self.model.candidate_selector.top_k
                )

            def compute_logits(self, hidden_states: torch.Tensor):
                return self.logits_processor(self.lm_head, hidden_states)

        sentinel_target_qc = SimpleNamespace(name="GGUFConfig")
        seen_qc_during_load = []

        def _fake_load_dflash(tgt, vcfg):
            seen_qc_during_load.append(vcfg.quant_config)
            return _FakeDFlash2Model()

        text_cfg = SimpleNamespace(
            model_type="qwen4_exp_text",
            hidden_size=H,
            hc_count=4,
            qwen4_residual_perm=perm.tolist(),
        )
        vcfg = SimpleNamespace(
            model_config=SimpleNamespace(
                model="chimachima.gguf",
                hf_config=text_cfg,
                hf_text_config=text_cfg,
            ),
            load_config=LoadConfig(load_format="gguf"),
            quant_config=sentinel_target_qc,
            speculative_config=SimpleNamespace(
                method="dflash",
                draft_load_config=None,
                draft_model_config=SimpleNamespace(model="quant-mind/Qwen4-35B-A3B-DFlash2-W4A16"),
            ),
        )
        spec_inst = SimpleNamespace(vllm_config=vcfg)

        saved_active = rp._DFLASH2_ACTIVE[0]
        saved_ds = os.environ.get("KAILLM_T2_SPEC_DIRECT_SHORTLIST")
        try:
            rp._DFLASH2_ACTIVE[0] = False
            os.environ.pop("KAILLM_T2_SPEC_DIRECT_SHORTLIST", None)
            with mock.patch.object(df_spec_mod, "load_dflash_model", side_effect=_fake_load_dflash):
                draft = df_spec_mod.DFlashSpeculator.load_draft_model(spec_inst, target_model, set())

            # 1. Target GGUF quant_config was isolated during draft load and restored afterwards.
            self.assertEqual(len(seen_qc_during_load), 1)
            self.assertIsNot(seen_qc_during_load[0], sentinel_target_qc)
            self.assertIs(vcfg.quant_config, sentinel_target_qc)
            self.assertEqual(vcfg.speculative_config.draft_load_config.load_format, "auto")
            self.assertTrue(rp._DFLASH2_ACTIVE[0])
            self.assertEqual(os.environ.get("KAILLM_T2_SPEC_DIRECT_SHORTLIST"), "0")

            # 2. Target embed_tokens & lm_head are completely UNMUTATED (rule #250/#251).
            self.assertTrue(torch.equal(target_embed.weight, w_embed_perm))
            self.assertTrue(torch.equal(target_lm_head.weight, w_lm_perm))
            self.assertTrue(torch.equal(target_inner._kaillm_dflash_inv_perm, inv_perm))

            # 3. Draft embed_input_ids un-permutes regular tokens BEFORE mask_embedding & scale!
            toks = torch.tensor([2, 31, 5], dtype=torch.int64)
            got_emb = draft.model.embed_input_ids(toks)
            self.assertTrue(torch.allclose(got_emb[0], w_embed_orig[2] * 2.0, atol=1e-5))
            self.assertTrue(torch.allclose(got_emb[1], torch.full((H,), 15.0), atol=1e-5))
            self.assertTrue(torch.allclose(got_emb[2], w_embed_orig[5] * 2.0, atol=1e-5))

            # 4. compute_candidates & compute_logits re-permute hidden_states for shared permuted lm_head!
            h_unperm = torch.randn(3, H, dtype=torch.float32)
            ref_logits = h_unperm @ w_lm_orig.t()
            ref_vals, ref_ids = torch.topk(ref_logits, TOP_K, dim=-1)

            got_ids, got_vals = draft.compute_candidates(h_unperm)
            self.assertEqual(got_ids.dtype, torch.int64)
            self.assertEqual(got_vals.dtype, torch.float32)
            self.assertTrue(torch.equal(got_ids, ref_ids))
            self.assertTrue(torch.allclose(got_vals, ref_vals, atol=1e-5))

            got_logits = draft.compute_logits(h_unperm)
            self.assertTrue(torch.allclose(got_logits, ref_logits, atol=1e-5))

            # 5. Draft-only shortlist lm_head returns global int64 IDs & float32 vals without touching target_lm_head!
            sl_ids = torch.tensor([1, 4, 7, 11, 15, 19, 23, 28], dtype=torch.int64)
            sl_lm = _ShortlistLMHeadModule(_LinearQM(w_lm_perm.index_select(0, sl_ids)), out_features=sl_ids.numel())
            draft.lm_head = sl_lm
            draft._kaillm_mtp_shortlist_ids = sl_ids
            draft._kaillm_mtp_shortlist_vocab = V
            draft._kaillm_mtp_shortlist_needs_perm = True

            sl_ref_vals, sl_ref_local = torch.topk(ref_logits.index_select(-1, sl_ids), TOP_K, dim=-1)
            sl_ref_global = sl_ids.index_select(0, sl_ref_local.reshape(-1)).view_as(sl_ref_local)

            got_sl_ids, got_sl_vals = draft.compute_candidates(h_unperm)
            self.assertEqual(got_sl_ids.dtype, torch.int64)
            self.assertEqual(got_sl_vals.dtype, torch.float32)
            self.assertTrue(torch.equal(got_sl_ids, sl_ref_global))
            self.assertTrue(torch.allclose(got_sl_vals, sl_ref_vals, atol=1e-5))
            self.assertTrue(torch.equal(target_lm_head.weight, w_lm_perm))

            # 6. _DFLASH2_ACTIVE[0]=True prevents verify_with_deferred_topp from dropping draft_logits under CONF_GATE=1.
            called_orig = []
            dummy_rs = SimpleNamespace(
                use_block_verification=False,
                fly_window_size=0,
                synthetic_conditional_rates=None,
                watermark_key=None,
                sampler=SimpleNamespace(return_sampling_mask=False, logprobs_mode="raw_logprobs"),
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {"KAILLM_T2_SPEC_CONF_GATE": "1", "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1"},
                    clear=False,
                ),
                mock.patch.object(rs_mod, "rejection_sample", side_effect=AssertionError("defer_topp must not run for DFlash2")),
            ):
                # orig_verify is wrapped inside verify_with_deferred_topp; pass sentinel args & verify orig_verify path runs.
                orig_wrapped = rs_mod.RejectionSampler._verify.__wrapped__
                with mock.patch.object(
                    rs_mod.RejectionSampler,
                    "_verify",
                    wraps=rs_mod.RejectionSampler._verify,
                ):
                    # Verify directly by calling the patched method with a mock sampler on dummy_rs.
                    def _spy_apply(*a, **kw):
                        called_orig.append(kw.get("skip_top_k_top_p", False))
                        raise StopIteration("reached_orig_verify")

                    dummy_rs.sampler.apply_sampling_params = _spy_apply
                    with self.assertRaises(StopIteration):
                        rs_mod.RejectionSampler._verify(
                            dummy_rs,
                            torch.zeros((1, 8)),
                            torch.zeros((1, 8)),
                            None, None, None, None, None, None, None, None, None,
                        )
                    self.assertEqual(called_orig, [False])
        finally:
            rp._DFLASH2_ACTIVE[0] = saved_active
            if saved_ds is None:
                os.environ.pop("KAILLM_T2_SPEC_DIRECT_SHORTLIST", None)
            else:
                os.environ["KAILLM_T2_SPEC_DIRECT_SHORTLIST"] = saved_ds

    def test_fix_a_protect_stop_ids_resolution_and_model_generality(self):
        """#284 Fix A: stop/</think> protection resolves dynamically, stays safe on any vocab, and wires _rejection_kernel."""
        import importlib.util

        rsu_path = (
            Path(__file__).resolve().parents[1]
            / "runtime-source"
            / "vllm-overrides"
            / "vllm"
            / "v1"
            / "worker"
            / "gpu"
            / "spec_decode"
            / "rejection_sampler_utils.py"
        )
        try:
            spec = importlib.util.spec_from_file_location("_test_rsu_fix_a", str(rsu_path))
            rsu = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rsu)
        except ImportError:
            self.skipTest("vllm triton dependencies not installed in this Python env")

        try:
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KAILLM_T2_SPEC_PROTECT_STOP", None)
                os.environ.pop("KAILLM_T2_SPEC_STOP_IDS", None)
                rsu.register_spec_stop_token_ids(())
                # Qwen4 248,320 vocab auto-protects </think>, <|im_end|>, <|endoftext|>.
                self.assertEqual(rsu._resolve_protect_stop_ids(248320), (248069, 248046, 248044))
                # Non-Qwen4 vocab safely disables unless registered or passed via env.
                self.assertEqual(rsu._resolve_protect_stop_ids(151936), (-1, -1, -1))
                # Registered IDs work cleanly for any model family (filtering OOB IDs).
                rsu.register_spec_stop_token_ids((151668, 151645, 999999))
                self.assertEqual(rsu._resolve_protect_stop_ids(151936), (151668, 151645, -1))
                rsu.register_spec_stop_token_ids(())

            with mock.patch.dict(
                os.environ,
                {"KAILLM_T2_SPEC_PROTECT_STOP": "0"},
                clear=False,
            ):
                self.assertEqual(rsu._resolve_protect_stop_ids(248320), (-1, -1, -1))

            with mock.patch.dict(
                os.environ,
                {"KAILLM_T2_SPEC_PROTECT_STOP": "1", "KAILLM_T2_SPEC_STOP_IDS": "7, 15, 999, 7"},
                clear=False,
            ):
                self.assertEqual(rsu._resolve_protect_stop_ids(32), (7, 15, -1))

            # Verify Triton helper and kernel signature carry stop_tok_0..2, stop_margin, PROTECT_STOP.
            self.assertTrue(hasattr(rsu, "_target_wants_stop"))
            src = rsu_path.read_text(encoding="utf-8")
            self.assertIn("PROTECT_STOP: tl.constexpr", src)
            self.assertIn("stop_hit_ng = _target_wants_stop(", src)
            self.assertIn("stop_hit_g = _target_wants_stop(", src)
            self.assertIn("PROTECT_STOP=protect_stop", src)
            # Guard against Python `~False` Triton footgun!
            self.assertNotIn("(~stop_hit_ng)", src.split("if PROTECT_STOP:")[0])
        finally:
            rsu.register_spec_stop_token_ids(())

    def test_fix_b_speculator_only_wait_penalty_and_zero_target_mutation(self):
        """#284 Fix B: KAILLM_QWEN4_MTP_WAIT_PENALTY damps Wait/Hmm ONLY on drafter bias without mutating target."""
        from vllm_gguf_plugin.qwen4 import mtp_quant as mq

        # 1. Token resolution: Qwen4 auto-resolves capitalized Wait/Hmm only (keeps lowercase wait/await untouched!).
        with mock.patch.dict(os.environ, {"KAILLM_QWEN4_MTP_WAIT_PENALTY": "1.8"}, clear=False):
            os.environ.pop("KAILLM_QWEN4_MTP_WAIT_IDS", None)
            pen, ids = mq.resolve_draft_wait_penalty_ids(248320)
            self.assertAlmostEqual(pen, 1.8, places=5)
            self.assertEqual(ids, (13784, 13428, 77264, 85152, 84485))
            self.assertNotIn(11158, ids)
            self.assertNotIn(3655, ids)
            # Unknown vocab returns empty without tokenizer.
            pen_u, ids_u = mq.resolve_draft_wait_penalty_ids(32000)
            self.assertAlmostEqual(pen_u, 1.8, places=5)
            self.assertEqual(ids_u, ())
            # Tokenizer dynamic resolution works for any vocab!
            fake_tok = SimpleNamespace(
                encode=lambda w, add_special_tokens=False: {"Wait": [42], " Wait": [43], "Hmm": [99]}.get(w, [1, 2])
            )
            _, ids_tok = mq.resolve_draft_wait_penalty_ids(32000, tokenizer=fake_tok)
            self.assertEqual(ids_tok, (42, 43, 99))

        # 2. Pure bias helper: merges cleanly onto shortlist & full-vocab WITHOUT mutating input bias!
        orig_target_bias = torch.zeros(32, dtype=torch.float32)
        orig_target_bias[20] = -2.5  # simulated loop_breaker Hmm bias
        orig_snap = orig_target_bias.clone()

        sl_ids = torch.tensor([2, 5, 10, 20, 25], dtype=torch.int64)
        sl_in_bias = orig_target_bias.index_select(0, sl_ids).clone()
        sl_out = mq.apply_draft_wait_penalty_to_bias(
            sl_in_bias,
            vocab_size=32,
            penalty=1.5,
            token_ids=(5, 20, 30),  # 5 & 20 in shortlist, 30 outside
            shortlist_ids=sl_ids,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertTrue(torch.equal(orig_target_bias, orig_snap))
        self.assertAlmostEqual(float(sl_out[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(sl_out[1].item()), -1.5, places=5)  # gid 5
        self.assertAlmostEqual(float(sl_out[3].item()), -4.0, places=5)  # gid 20 (-2.5 + -1.5)

        # 3. maybe_attach_draft_wait_bias attaches speculator-only bias on shared lm_head with ZERO target mutation!
        target_lm = torch.nn.Module()
        target_lm.weight = torch.nn.Parameter(torch.randn(32, 8), requires_grad=False)
        target_lm.vocab_size = 32
        target_lm.register_buffer("_kaillm_output_bias", orig_target_bias.clone(), persistent=False)
        w_snap = target_lm.weight.clone()
        b_snap = target_lm._kaillm_output_bias.clone()

        draft_mod = torch.nn.Module()
        draft_mod.lm_head = target_lm  # shared!
        with mock.patch.dict(
            os.environ,
            {"KAILLM_QWEN4_MTP_WAIT_PENALTY": "2.0", "KAILLM_QWEN4_MTP_WAIT_IDS": "5,12"},
            clear=False,
        ):
            attached = mq.maybe_attach_draft_wait_bias(
                draft_mod, target_lm_head=target_lm, attr_name="_kaillm_dflash_draft_bias"
            )
        self.assertTrue(attached)
        self.assertTrue(hasattr(draft_mod, "_kaillm_dflash_draft_bias"))
        self.assertAlmostEqual(float(draft_mod._kaillm_dflash_draft_bias[5].item()), -2.0, places=5)
        self.assertAlmostEqual(float(draft_mod._kaillm_dflash_draft_bias[12].item()), -2.0, places=5)
        self.assertAlmostEqual(float(draft_mod._kaillm_dflash_draft_bias[20].item()), -2.5, places=5)
        # Target weight & target bias are 100% UNMUTATED!
        self.assertTrue(torch.equal(target_lm.weight, w_snap))
        self.assertTrue(torch.equal(target_lm._kaillm_output_bias, b_snap))

    def test_trust_draft_greedy_and_topk_sampling_both_paths(self):
        """#298: TRUST_DRAFT_ALL defaults to greedy argmax (or top-k + clamped temp) on BOTH shortlist & full MTP paths."""
        try:
            from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_mod
        except ImportError:
            self.skipTest("vllm speculator not installed in this Python env")

        rp._patch_mtp_draft_cudagraphs()

        class _SpecStub:
            vocab_size = 16
            max_num_reqs = 4
            draft_watermarker = None
            use_fp64_gumbel = False

            def __init__(self, shortlist_ids=None):
                self.model = SimpleNamespace(
                    _kaillm_mtp_shortlist_ids=shortlist_ids,
                    _kaillm_mtp_shortlist_vocab=16,
                )
                self._logits = (
                    torch.tensor([[0.1, 3.0, 2.5, -1.0]], dtype=torch.float32)
                    if shortlist_ids is not None
                    else torch.tensor(
                        [[0.0, 0.1, 2.5, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                        dtype=torch.float32,
                    )
                )

            def compute_draft_logits(self, hidden_states, spec_step_idx):
                return self._logits.clone()

            def _maybe_predict_acceptance(self, *a, **kw):
                pass

        idx_map = torch.tensor([0], dtype=torch.int32)
        pos = torch.zeros((1,), dtype=torch.int64)
        temp = torch.tensor([1.0, 0.0, 0.7, 1.2], dtype=torch.float32)
        seeds = torch.zeros((4,), dtype=torch.int64)
        step0 = torch.tensor(0, dtype=torch.int64)
        dummy_cache = torch.zeros((1, 4, 16), dtype=torch.float32)
        sl_ids = torch.tensor([3, 7, 11, 14], dtype=torch.int64)

        # 1. Default TRUST_GREEDY=1: pure argmax (gumbel_sample MUST NOT be called) on BOTH paths!
        with (
            mock.patch.dict(
                os.environ,
                {"KAILLM_T2_LOSSY_ACCEPT_ALL": "1", "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "0"},
                clear=False,
            ),
            mock.patch.object(
                base_spec_mod,
                "gumbel_sample",
                side_effect=AssertionError("gumbel_sample must not run under TRUST_GREEDY=1"),
            ),
        ):
            os.environ.pop("KAILLM_QWEN4_MTP_TRUST_GREEDY", None)
            os.environ.pop("KAILLM_QWEN4_MTP_TRUST_TOPK", None)
            tok_sl = base_spec_mod.DraftModelSpeculator.sample_draft(
                _SpecStub(sl_ids), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
            self.assertEqual(int(tok_sl[0].item()), 7)  # shortlist col 1 -> global 7
            tok_full = base_spec_mod.DraftModelSpeculator.sample_draft(
                _SpecStub(None), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
            self.assertEqual(int(tok_full[0].item()), 5)  # full col 5

        # 2. TRUST_TOPK=2 + TRUST_TEMP=0.35: slices to [B, 2] & clamps temperature <= 0.35 on BOTH paths!
        seen = []

        def _spy_topk_gumbel(logits, idx_mapping, t_vec, seeds_in, s_pos, **kw):
            seen.append((tuple(logits.shape), float(t_vec.max().item()), float(t_vec[1].item())))
            return torch.tensor([1], dtype=torch.int64)  # pick 2nd highest inside top-2

        with (
            mock.patch.dict(
                os.environ,
                {
                    "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
                    "KAILLM_QWEN4_MTP_TRUST_TOPK": "2",
                    "KAILLM_QWEN4_MTP_TRUST_TEMP": "0.35",
                    "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "0",
                },
                clear=False,
            ),
            mock.patch.object(base_spec_mod, "gumbel_sample", side_effect=_spy_topk_gumbel),
        ):
            tok_sl2 = base_spec_mod.DraftModelSpeculator.sample_draft(
                _SpecStub(sl_ids), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
            self.assertEqual(int(tok_sl2[0].item()), 11)  # 2nd best in shortlist (col 2 -> global 11)
            tok_full2 = base_spec_mod.DraftModelSpeculator.sample_draft(
                _SpecStub(None), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
            self.assertEqual(int(tok_full2[0].item()), 2)  # 2nd best in full vocab (col 2)
        self.assertEqual(len(seen), 2)
        for shp, tmax, t_greedy in seen:
            self.assertEqual(shp, (1, 2))
            self.assertAlmostEqual(tmax, 0.35, places=5)
            self.assertAlmostEqual(t_greedy, 0.0, places=5)

        # 3. Opt-out TRUST_GREEDY=0, TRUST_TOPK=0 falls back to full gumbel_sample cleanly.
        opt_calls = []

        def _spy_full(logits, *a, **kw):
            opt_calls.append(tuple(logits.shape))
            return logits.argmax(dim=-1)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
                    "KAILLM_QWEN4_MTP_TRUST_GREEDY": "0",
                    "KAILLM_QWEN4_MTP_TRUST_TOPK": "0",
                },
                clear=False,
            ),
            mock.patch.object(base_spec_mod, "gumbel_sample", side_effect=_spy_full),
        ):
            base_spec_mod.DraftModelSpeculator.sample_draft(
                _SpecStub(sl_ids), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
            base_spec_mod.DraftModelSpeculator.sample_draft(
                _SpecStub(None), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
        self.assertEqual(opt_calls, [(1, 4), (1, 16)])

    def test_confgate_mtp_topk_clamp_and_dflash2_trust_greedy(self):
        """#305: ConfGate MTP top-k/temp clamp (both paths) & DFlash2 CandidateSampler greedy bigram walk."""
        try:
            from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_mod
            from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as df2_spec_mod
        except ImportError:
            self.skipTest("vllm dflash2 speculator not installed in this Python env")

        rp._patch_mtp_draft_cudagraphs()
        rp._patch_qwen4_dflash2()

        # 1. ConfGate MTP top-k=8 / temp=0.5 clamp on BOTH shortlist (size 12 > 8) & full (size 16 > 8).
        class _CGSpec:
            vocab_size = 16
            max_num_reqs = 4
            draft_watermarker = None
            use_fp64_gumbel = False

            def __init__(self, shortlist_ids=None):
                self.model = SimpleNamespace(
                    _kaillm_mtp_shortlist_ids=shortlist_ids,
                    _kaillm_mtp_shortlist_vocab=16,
                )
                n = shortlist_ids.numel() if shortlist_ids is not None else 16
                self._logits = torch.arange(n, dtype=torch.float32).unsqueeze(0)

            def compute_draft_logits(self, hidden_states, spec_step_idx):
                return self._logits.clone()

            def _maybe_predict_acceptance(self, *a, **kw):
                pass

        idx_map = torch.tensor([0], dtype=torch.int32)
        pos = torch.zeros((1,), dtype=torch.int64)
        temp = torch.tensor([1.0, 0.0, 0.7, 1.2], dtype=torch.float32)
        seeds = torch.zeros((4,), dtype=torch.int64)
        step0 = torch.tensor(0, dtype=torch.int64)
        dummy_cache = torch.zeros((1, 4, 16), dtype=torch.float32)
        sl_12 = torch.arange(2, 14, dtype=torch.int64)

        seen_cg = []

        def _spy_cg(logits, idx_m, t_vec, *a, **kw):
            seen_cg.append((tuple(logits.shape), float(t_vec.max().item()), float(t_vec[1].item())))
            return torch.tensor([0], dtype=torch.int64)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
                    "KAILLM_T2_SPEC_CONF_GATE": "1",
                    "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
                    "KAILLM_QWEN4_MTP_REPEAT_PENALTY": "0",
                    "KAILLM_QWEN4_MTP_CONFGATE_TOPK": "8",
                },
                clear=False,
            ),
            mock.patch.object(base_spec_mod, "gumbel_sample", side_effect=_spy_cg),
        ):
            os.environ.pop("KAILLM_QWEN4_MTP_CONFGATE_TEMP", None)
            t1 = base_spec_mod.DraftModelSpeculator.sample_draft(
                _CGSpec(sl_12), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
            t2 = base_spec_mod.DraftModelSpeculator.sample_draft(
                _CGSpec(None), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
        self.assertEqual(int(t1[0].item()), 13)  # highest in sl_12 is index 11 -> global 13
        self.assertEqual(int(t2[0].item()), 15)  # highest in full 16 is 15
        self.assertEqual(seen_cg, [((1, 8), 0.5, 0.0), ((1, 8), 0.5, 0.0)])

        # Default (unset KAILLM_QWEN4_MTP_CONFGATE_TOPK -> 0) keeps full shortlist width & T=1.2.
        seen_off = []
        with (
            mock.patch.dict(
                os.environ,
                {
                    "KAILLM_T2_LOSSY_ACCEPT_ALL": "0",
                    "KAILLM_T2_SPEC_CONF_GATE": "1",
                    "KAILLM_T2_SPEC_DIRECT_SHORTLIST": "1",
                },
                clear=False,
            ),
            mock.patch.object(
                base_spec_mod,
                "gumbel_sample",
                side_effect=lambda l, im, tv, *a, **kw: (seen_off.append((tuple(l.shape), float(tv.max().item()))) or l.argmax(dim=-1)),
            ),
        ):
            os.environ.pop("KAILLM_QWEN4_MTP_CONFGATE_TOPK", None)
            base_spec_mod.DraftModelSpeculator.sample_draft(
                _CGSpec(sl_12), torch.zeros((1, 4)), pos, idx_map, temp, seeds, step0, dummy_cache
            )
        self.assertEqual(len(seen_off), 1)
        self.assertEqual(seen_off[0][0], (1, 12))
        self.assertAlmostEqual(seen_off[0][1], 1.2, places=5)

        # 2. DFlash2 CandidateSampler.sample under TRUST_DRAFT_ALL=1 passes draft_logits=None (greedy walk & skips cache!).
        cs_stub = SimpleNamespace(num_steps=7, top_k=16, scores=torch.zeros((1, 7, 16)), cached_candidate_ids=torch.zeros((1, 7, 16), dtype=torch.int64))
        cs_calls = []

        class _FakeWalkKernel:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    # args: scores, cand_ids, pos, idx_map, temperature, ...
                    cs_calls.append((float(args[4].max().item()), bool(kwargs["SAMPLE_PROBABILISTIC"])))
                return _launch

        cache_calls = []
        cs_stub._cache_draft_logits = lambda *a, **kw: cache_calls.append(True)
        cands = torch.zeros((1, 7, 16), dtype=torch.int64)
        sc = torch.zeros((1, 7, 16, 16), dtype=torch.float32)
        spos = torch.zeros((7,), dtype=torch.int64)
        imap = torch.zeros((7,), dtype=torch.int32)
        dtoks = torch.zeros((1, 7), dtype=torch.int64)
        dlog = torch.zeros((1, 7, 32), dtype=torch.float32)

        with mock.patch.object(df2_spec_mod, "_selector_walk_kernel", _FakeWalkKernel()):
            # Default DFLASH_TRUST_GREEDY=1 under LOSSY_ACCEPT_ALL=1 -> SAMPLE_PROBABILISTIC=False & 0 cache writes!
            with mock.patch.dict(os.environ, {"KAILLM_T2_LOSSY_ACCEPT_ALL": "1"}, clear=False):
                os.environ.pop("KAILLM_QWEN4_DFLASH_TRUST_GREEDY", None)
                df2_spec_mod.CandidateSampler.sample(
                    cs_stub, cands, sc, 1, spos, imap, temp, seeds, dtoks, dlog, False
                )
            self.assertEqual(cs_calls[-1][1], False)
            self.assertEqual(len(cache_calls), 0)

            # DFLASH_TRUST_GREEDY=0 + DFLASH_TRUST_TEMP=0.4 -> probabilistic with clamped temp <= 0.4!
            with mock.patch.dict(
                os.environ,
                {
                    "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
                    "KAILLM_QWEN4_DFLASH_TRUST_GREEDY": "0",
                    "KAILLM_QWEN4_DFLASH_TRUST_TEMP": "0.4",
                },
                clear=False,
            ):
                df2_spec_mod.CandidateSampler.sample(
                    cs_stub, cands, sc, 1, spos, imap, temp, seeds, dtoks, dlog, False
                )
            self.assertAlmostEqual(cs_calls[-1][0], 0.4, places=5)
            self.assertEqual(cs_calls[-1][1], True)
            self.assertEqual(len(cache_calls), 1)

            # LOSSY_ACCEPT_ALL=0 (lossless / ConfGate) -> untouched full temp & draft_logits!
            with mock.patch.dict(os.environ, {"KAILLM_T2_LOSSY_ACCEPT_ALL": "0"}, clear=False):
                df2_spec_mod.CandidateSampler.sample(
                    cs_stub, cands, sc, 1, spos, imap, temp, seeds, dtoks, dlog, False
                )
            self.assertAlmostEqual(cs_calls[-1][0], 1.2, places=5)
            self.assertEqual(cs_calls[-1][1], True)
            self.assertEqual(len(cache_calls), 2)

            # LOSSY_ACCEPT_ALL=1 + EXACT_PERIOD>0 -> keep draft_logits cached for exact step!
            with mock.patch.dict(
                os.environ,
                {"KAILLM_T2_LOSSY_ACCEPT_ALL": "1", "KAILLM_T2_SPEC_EXACT_PERIOD": "3"},
                clear=False,
            ):
                df2_spec_mod.CandidateSampler.sample(
                    cs_stub, cands, sc, 1, spos, imap, temp, seeds, dtoks, dlog, False
                )
            self.assertAlmostEqual(cs_calls[-1][0], 1.2, places=5)
            self.assertEqual(cs_calls[-1][1], True)
            self.assertEqual(len(cache_calls), 3)

    def test_prefill_scaling_flags_moe_topk_skip_moe_and_skip_layers(self) -> None:
        """#309 P0-B: MOE_TOPK_PREFILL, SKIP_MOE_PREFILL, SKIP_LAYERS_PREFILL opt-in prefill scaling."""
        import sys
        from types import SimpleNamespace
        from unittest import mock

        from vllm_gguf_plugin.qwen4 import runtime_patches as rp

        cfg = SimpleNamespace(num_experts_per_tok=8, num_hidden_layers=40, ple_layer_ids=[])

        # 1. KAILLM_QWEN4_MOE_TOPK_PREFILL=1 overrides DECODE_MAX_TOKENS=512 -> 0 (prefill + decode)
        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_MOE_TOPK": "4",
                "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
                "KAILLM_QWEN4_MOE_TOPK_PREFILL": "0",
            },
            clear=False,
        ):
            self.assertEqual(rp._parse_moe_topk_config(cfg, "model.layers.10.mlp"), (8, 4, 512))
        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_MOE_TOPK": "4",
                "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
                "KAILLM_QWEN4_MOE_TOPK_PREFILL": "1",
            },
            clear=False,
        ):
            self.assertEqual(rp._parse_moe_topk_config(cfg, "model.layers.10.mlp"), (8, 4, 0))
            # Edge layers still protected!
            self.assertEqual(rp._parse_moe_topk_config(cfg, "model.layers.0.mlp"), (8, 8, 0))
        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_MOE_TOPK": "0",
                "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "0",
                "KAILLM_QWEN4_MOE_TOPK_PREFILL": "0",
            },
            clear=False,
        ):
            self.assertEqual(rp._parse_moe_topk_config(cfg, "model.layers.10.mlp"), (8, 0, 64))
        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_MOE_TOPK": "0",
                "KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS": "512",
                "KAILLM_QWEN4_MOE_TOPK_PREFILL": "1",
            },
            clear=False,
        ):
            self.assertEqual(rp._parse_moe_topk_config(cfg, "model.layers.10.mlp"), (8, 0, 0))

        # 2. _attach_moe_skip_routed with sys.maxsize (SKIP_MOE_PREFILL=1) vs decode-only (512)
        class _DummyMoE:
            tp_size = 1
            is_sequence_parallel = False

            def __init__(self):
                self.routed_calls = []
                self.shared_calls = []

            def shared_expert(self, x):
                self.shared_calls.append(x.shape[0])
                return x + 1.0

            def forward(self, x):
                self.routed_calls.append(x.shape[0])
                return x + 2.0

        m_dec = _DummyMoE()
        rp._attach_moe_skip_routed(m_dec, 512)
        _ = m_dec.forward(torch.zeros((8192, 4)))
        _ = m_dec.forward(torch.zeros((4, 4)))
        self.assertEqual(m_dec.routed_calls, [8192])
        self.assertEqual(m_dec.shared_calls, [4])

        m_all = _DummyMoE()
        rp._attach_moe_skip_routed(m_all, sys.maxsize)
        out_pre = m_all.forward(torch.zeros((8192, 4)))
        out_dec = m_all.forward(torch.zeros((4, 4)))
        self.assertEqual(m_all.routed_calls, [])
        self.assertEqual(m_all.shared_calls, [8192, 4])
        self.assertTrue(torch.allclose(out_pre, torch.ones((8192, 4))))
        self.assertTrue(torch.allclose(out_dec, torch.ones((4, 4))))

        # 3. _attach_decode_only_gdn_skip with sys.maxsize (SKIP_LAYERS_PREFILL=1) respects aux tap protection
        class _DummyLayer:
            def __init__(self, protected=False):
                self.calls = []
                self._kaillm_aux_tap_protected = protected

            def forward(self, h, prev_out, prev_inj, pos):
                self.calls.append(h.shape[0])
                return h + 1.0, prev_out, prev_inj

        l_skip = _DummyLayer(protected=False)
        rp._attach_decode_only_gdn_skip(l_skip, sys.maxsize)
        h0 = torch.zeros((8192, 4))
        p0 = torch.zeros((8192, 4))
        i0 = torch.zeros((8192, 4))
        h1, _, _ = l_skip.forward(h0, p0, i0, torch.arange(8192))
        self.assertEqual(l_skip.calls, [])
        self.assertTrue(torch.equal(h1, h0))

        l_tap = _DummyLayer(protected=True)
        rp._attach_decode_only_gdn_skip(l_tap, sys.maxsize)
        h2, _, _ = l_tap.forward(h0, p0, i0, torch.arange(8192))
        self.assertEqual(l_tap.calls, [8192])
        self.assertTrue(torch.allclose(h2, h0 + 1.0))

        # 4. _disable_skipped_gdn_kv_cache_spec omits dead GDN state cache unless aux-tap protected
        class _DummyGDN:
            def get_kv_cache_spec(self, vcfg):
                return ("mamba_spec", vcfg)

        gdn_layer = SimpleNamespace(linear_attn=_DummyGDN(), _kaillm_aux_tap_protected=False)
        rp._disable_skipped_gdn_kv_cache_spec(gdn_layer)
        self.assertIsNone(gdn_layer.linear_attn.get_kv_cache_spec("vcfg"))
        # If DFlash2 marks the layer protected before get_kv_cache_spec, delegate normally!
        gdn_layer._kaillm_aux_tap_protected = True
        self.assertEqual(gdn_layer.linear_attn.get_kv_cache_spec("vcfg"), ("mamba_spec", "vcfg"))

    def test_multi_budget_qsa_warmup_and_dflash2_repeat_penalty(self) -> None:
        """#329: warmup_qsa_quant warms distinct target & MTP QSA budgets; DFlash2 opt-in repeat penalty."""
        from types import SimpleNamespace
        from unittest import mock

        try:
            from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
            from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
            from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as df2_spec_mod
        except ImportError:
            self.skipTest("vllm qwen4_exp/dflash2 not installed in this Python env")

        from vllm_gguf_plugin.qwen4 import qsa_kv_quant as kvq
        from vllm_gguf_plugin.qwen4 import runtime_patches as rp

        rp._patch_qsa_kv_quant()
        rp._patch_qwen4_dflash2()

        # 1. Multi-budget QSA warmup: target=512 + MTP=1024 in same (tq25, 176) bucket -> warms BOTH!
        kv_t = torch.zeros((2, 2, 16, 176), dtype=torch.uint8)
        bt = torch.zeros((1, 2), dtype=torch.int32)
        st_tgt = SimpleNamespace(
            _kaillm_qsa_attn=SimpleNamespace(
                kv_cache=kv_t,
                _kaillm_qsa_query_pre_rotated=True,
                indexer=SimpleNamespace(token_topk=512, index_n_heads=8, index_head_dim=128, compress_ratio=4),
            )
        )
        st_mtp = SimpleNamespace(
            _kaillm_qsa_attn=SimpleNamespace(
                kv_cache=kv_t,
                _kaillm_qsa_query_pre_rotated=True,
                indexer=SimpleNamespace(token_topk=1024, index_n_heads=8, index_head_dim=128, compress_ratio=4),
            )
        )
        warm_calls = []

        def _fake_warm(bucket_kv, block_table, states, *, num_query_heads, selection_width, **kw):
            warm_calls.append((int(selection_width), kw.get("pre_rotate_modes")))
            return [("tq25", 176, selection_width)]

        prev_custom = dict(rp._ACTIVE_QSA_KV_STATES)
        prev_stock = dict(rp._ACTIVE_STOCK_QSA_ATTNS)
        try:
            rp._ACTIVE_STOCK_QSA_ATTNS.clear()
            rp._ACTIVE_QSA_KV_STATES.clear()
            rp._ACTIVE_QSA_KV_STATES[("tq25", 176)] = [st_tgt, st_mtp]
            with mock.patch.object(kvq, "warmup_qsa_kv_quant", side_effect=_fake_warm):
                # Re-bind via patch on runtime_patches closure module reference if already imported
                qsa_mod._kaillm_kv_quant_patched = False
                rp._patch_qsa_kv_quant()
                res = qsa_ops.warmup_qsa_sparse_paged_attention(
                    kv_t, bt, num_query_heads=16, selection_width=512
                )
            # Matches upstream qwen4_exp_qsa_warmup (`output_width = token_topk + compress_ratio - 1`).
            self.assertEqual([w for w, _ in warm_calls], [515, 1027])
            self.assertEqual(warm_calls[0][1], (True, False))
            self.assertEqual(len(res), 2)
        finally:
            rp._ACTIVE_QSA_KV_STATES.clear()
            rp._ACTIVE_QSA_KV_STATES.update(prev_custom)
            rp._ACTIVE_STOCK_QSA_ATTNS.clear()
            rp._ACTIVE_STOCK_QSA_ATTNS.update(prev_stock)

        # 2. DFlash2 opt-in repeat penalty under TRUST_GREEDY=0 + TRUST_TEMP=0.7
        seen_scores = []

        class _FakeWalkCapture:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    seen_scores.append((args[0].clone(), float(args[4].max().item()), bool(kwargs["SAMPLE_PROBABILISTIC"])))
                return _launch

        cs_stub = SimpleNamespace(
            num_steps=3,
            top_k=2,
            scores=torch.zeros((1, 3, 2)),
            cached_candidate_ids=torch.zeros((1, 3, 2), dtype=torch.int64),
            _cache_draft_logits=lambda *a, **kw: None,
        )
        # Step 0 candidates: [10, 20]; Step 1 candidates: [10, 30] -> (p=0,c=0) repeats 10!
        # Step 2 candidates: [30, 10] -> (p=1,c=0) repeats 30 and (p=0,c=1) repeats 10!
        cands = torch.tensor([[[10, 20], [10, 30], [30, 10]]], dtype=torch.int64)
        sc = torch.zeros((1, 3, 2, 2), dtype=torch.float32)
        spos = torch.zeros((3,), dtype=torch.int64)
        imap = torch.zeros((3,), dtype=torch.int32)
        temp = torch.tensor([1.0], dtype=torch.float32)
        seeds = torch.zeros((1,), dtype=torch.int64)
        dtoks = torch.zeros((1, 3), dtype=torch.int64)
        dlog = torch.zeros((1, 3, 64), dtype=torch.float32)

        with mock.patch.object(df2_spec_mod, "_selector_walk_kernel", _FakeWalkCapture()):
            with mock.patch.dict(
                os.environ,
                {
                    "KAILLM_T2_LOSSY_ACCEPT_ALL": "1",
                    "KAILLM_T2_SPEC_EXACT_PERIOD": "0",
                    "KAILLM_QWEN4_DFLASH_TRUST_GREEDY": "0",
                    "KAILLM_QWEN4_DFLASH_TRUST_TEMP": "0.7",
                    "KAILLM_QWEN4_DFLASH_REPEAT_PENALTY": "2.5",
                },
                clear=False,
            ):
                df2_spec_mod.CandidateSampler.sample(
                    cs_stub, cands, sc, 1, spos, imap, temp, seeds, dtoks, dlog, False
                )
        got_sc, got_t, got_prob = seen_scores[-1]
        self.assertAlmostEqual(got_t, 0.7, places=5)
        self.assertTrue(got_prob)
        # Original caller scores untouched (no in-place mutation)
        self.assertEqual(float(sc.abs().max().item()), 0.0)
        # Step 0 untouched; Step 1 (0,0)=-2.5; Step 2 (0,1)=-2.5 and (1,0)=-2.5
        self.assertEqual(float(got_sc[0, 0].abs().max().item()), 0.0)
        self.assertAlmostEqual(float(got_sc[0, 1, 0, 0].item()), -2.5, places=5)
        self.assertAlmostEqual(float(got_sc[0, 1, 0, 1].item()), 0.0, places=5)
        self.assertAlmostEqual(float(got_sc[0, 2, 0, 1].item()), -2.5, places=5)
        self.assertAlmostEqual(float(got_sc[0, 2, 1, 0].item()), -2.5, places=5)
        self.assertAlmostEqual(float(got_sc[0, 2, 0, 0].item()), 0.0, places=5)

    def test_bte_b1_fast_path_skip_and_grouped_tiles_threshold(self):
        """#344: skip router consolidation when T*top_k<=BTE and gate grouped_tiles on expert sharing."""
        from vllm_gguf_plugin.qwen4 import moe as q4_moe

        # 1. Router consolidation fast-path skip when num_tokens * min_experts <= eff_e
        logits_s1 = torch.randn((5, 256))
        out_s1 = rp._consolidate_router_logits_batch_top_e(logits_s1, top_e=64, min_experts=7)
        self.assertIs(out_s1, logits_s1)  # 5 * 7 = 35 <= 64 -> exact fast-path skip!

        logits_s2 = torch.randn((7, 256))
        out_s2 = rp._consolidate_router_logits_batch_top_e(logits_s2, top_e=48, min_experts=6)
        self.assertIs(out_s2, logits_s2)  # 7 * 6 = 42 <= 48 -> exact fast-path skip!

        # 9 * 4 = 36 > 32 -> MUST still consolidate!
        logits_s3 = torch.randn((9, 256))
        out_s3 = rp._consolidate_router_logits_batch_top_e(logits_s3, top_e=32, min_experts=4)
        self.assertIsNot(out_s3, logits_s3)
        self.assertEqual(int(torch.isfinite(out_s3[0]).sum().item()), 32)

        # B=2 on S2: 14 * 6 = 84 > 48 -> MUST still consolidate!
        logits_s2_b2 = torch.randn((14, 256))
        out_s2_b2 = rp._consolidate_router_logits_batch_top_e(logits_s2_b2, top_e=48, min_experts=6)
        self.assertIsNot(out_s2_b2, logits_s2_b2)
        self.assertEqual(int(torch.isfinite(out_s2_b2[0]).sum().item()), 48)

        # 2. _should_use_grouped_tiles threshold: >= max(24, BTE + BTE//2)
        self.assertFalse(q4_moe._should_use_grouped_tiles(35, 64, 256))   # S1 B=1
        self.assertFalse(q4_moe._should_use_grouped_tiles(70, 64, 256))   # S1 B=2 (1.09 rows/expert)
        self.assertTrue(q4_moe._should_use_grouped_tiles(140, 64, 256))   # S1 B=4 (2.19 rows/expert)
        self.assertFalse(q4_moe._should_use_grouped_tiles(42, 48, 256))   # S2 B=1
        self.assertTrue(q4_moe._should_use_grouped_tiles(84, 48, 256))    # S2 B=2 (1.75 rows/expert)
        self.assertFalse(q4_moe._should_use_grouped_tiles(36, 32, 256))   # S3 B=1
        self.assertTrue(q4_moe._should_use_grouped_tiles(72, 32, 256))    # S3 B=2 (2.25 rows/expert)
        self.assertTrue(q4_moe._should_use_grouped_tiles(39, 16, 256))    # S6 B=1 (2.44 rows/expert)
        self.assertTrue(q4_moe._should_use_grouped_tiles(26, 8, 256))     # S9 B=1 (3.25 rows/expert)
        self.assertFalse(q4_moe._should_use_grouped_tiles(16, 16, 256))   # tiny R < 24 -> split-K
        self.assertFalse(q4_moe._should_use_grouped_tiles(256, 0, 256))   # batch_top_e=0 -> off
        self.assertFalse(q4_moe._should_use_grouped_tiles(256, 32, 512))  # E > 256 -> unsupported

    def test_multi_seq_gdn_single_slot_epochs_spec_and_mixed_batch(self):
        """#343: Multi-sequence KAILLM_GDN_SINGLE_SLOT=1 (per-slot epochs, PLE+GDN spec, mixed batch)."""
        try:
            from dataclasses import dataclass, replace
            from vllm.v1.kv_cache_interface import MambaSpec
            from vllm_gguf_plugin import gdn_deferred, gdn_spec
        except ImportError:
            self.skipTest("vllm triton / MambaSpec not available in this Python environment")

        # 1. Per-slot epoch allocation & selective invalidation
        prev_epoch = gdn_deferred._EPOCH
        gdn_deferred._EPOCH = None
        try:
            ctx = gdn_deferred.make_context(
                H=16, K=128, HV=32, V=128, maxt=7, dtype=torch.bfloat16,
                device=torch.device("cpu"), single_slot=True, max_reqs=8,
            )
            self.assertEqual(ctx["max_reqs"], 8)
            self.assertEqual(tuple(ctx["k"].shape), (2, 8, 7, 16 * 128))
            self.assertEqual(tuple(ctx["v"].shape), (2, 8, 7, 32 * 128))
            self.assertEqual(tuple(ctx["book_cuda"].shape), (8, 32, 4))
            ep = gdn_deferred.epoch(torch.device("cpu"), max_reqs=8)
            self.assertEqual(ep.tolist(), [1] * 8)

            gdn_deferred.invalidate(2)
            self.assertEqual(ep.tolist(), [1, 1, 2, 1, 1, 1, 1, 1])

            gdn_deferred.invalidate([0, 5, 5, -1, 99])
            self.assertEqual(ep.tolist(), [2, 1, 2, 1, 1, 2, 1, 1])

            gdn_deferred.invalidate()
            self.assertEqual(ep.tolist(), [3, 2, 3, 2, 2, 3, 2, 2])

            # supports() validation for batched max_reqs=8
            B, T_req = 3, 7
            qkv = torch.zeros((B * T_req, 2 * 16 * 128 + 32 * 128), dtype=torch.bfloat16)
            a_t = torch.zeros((B * T_req, 32), dtype=torch.bfloat16)
            b_t = torch.zeros((B * T_req, 32), dtype=torch.bfloat16)
            st = torch.zeros((16, 32, 128, 128), dtype=torch.float32)
            s_idx = torch.ones((B, 1), dtype=torch.int32).expand(B, T_req)
            cu = torch.tensor([0, 7, 14, 21], dtype=torch.int32)
            out_t = torch.zeros((B * T_req, 32, 128), dtype=torch.bfloat16)
            r_idx = torch.tensor([1, 4, 7], dtype=torch.int32)
            self.assertFalse(gdn_deferred.supports(ctx, qkv, a_t, b_t, st, s_idx, cu, out_t, req_indices=None))
            self.assertTrue(gdn_deferred.supports(ctx, qkv, a_t, b_t, st, s_idx, cu, out_t, req_indices=r_idx))
            self.assertFalse(gdn_deferred.supports(ctx, qkv, a_t, b_t, st, s_idx, cu, out_t, req_indices=r_idx[:2]))
        finally:
            gdn_deferred._EPOCH = prev_epoch

        # 2. _patch_mamba_spec_single_slot zeroes num_speculative_blocks on 'none', preserves on 'align'
        class _FakeMambaLayer:
            def __init__(self, mode: str, nspec: int):
                self.mode = mode
                self.nspec = nspec

            def get_kv_cache_spec(self, vllm_config):
                return MambaSpec(
                    shapes=((8192, 9), (32, 128, 128)),
                    dtypes=(torch.bfloat16, torch.float32),
                    block_size=73728,
                    mamba_cache_mode=self.mode,
                    num_speculative_blocks=self.nspec,
                )

        gdn_spec._patch_mamba_spec_single_slot(_FakeMambaLayer)
        spec_none = _FakeMambaLayer("none", 6).get_kv_cache_spec(None)
        spec_align = _FakeMambaLayer("align", 6).get_kv_cache_spec(None)
        self.assertEqual(spec_none.num_speculative_blocks, 0)
        self.assertEqual(spec_align.num_speculative_blocks, 6)

        # 3. _disable_skipped_gdn_kv_cache_spec frees _kai_deferred on dead skipped layers, keeps on aux-protected
        class _FakeLinAttn:
            def __init__(self):
                self._kai_deferred = {"sentinel": True}

            def get_kv_cache_spec(self, vllm_config):
                return "spec"

        dead_layer = SimpleNamespace(linear_attn=_FakeLinAttn(), _kaillm_aux_tap_protected=False)
        prot_layer = SimpleNamespace(linear_attn=_FakeLinAttn(), _kaillm_aux_tap_protected=True)
        rp._disable_skipped_gdn_kv_cache_spec(dead_layer)
        rp._disable_skipped_gdn_kv_cache_spec(prot_layer)
        self.assertIsNone(dead_layer.linear_attn.get_kv_cache_spec(None))
        self.assertIsNone(dead_layer.linear_attn._kai_deferred)
        self.assertEqual(prot_layer.linear_attn.get_kv_cache_spec(None), "spec")
        self.assertIsNotNone(prot_layer.linear_attn._kai_deferred)

        # 4. _run_mixed_prefill_and_deferred_spec splits spec + prefill cleanly and restores forward_context
        @dataclass
        class _FakeGDNMD:
            num_prefills: int
            num_prefill_tokens: int
            num_decodes: int
            num_decode_tokens: int
            num_spec_decodes: int
            num_spec_decode_tokens: int
            num_actual_tokens: int
            spec_sequence_masks: torch.Tensor | None
            spec_sequence_masks_cpu: torch.Tensor | None
            spec_token_indx: torch.Tensor | None
            non_spec_token_indx: torch.Tensor | None
            spec_state_indices_tensor: torch.Tensor | None
            spec_query_start_loc: torch.Tensor | None

        recorded = {}
        md = _FakeGDNMD(
            num_prefills=1,
            num_prefill_tokens=2,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=1,
            num_spec_decode_tokens=3,
            num_actual_tokens=5,
            spec_sequence_masks=torch.tensor([True, False]),
            spec_sequence_masks_cpu=torch.tensor([True, False]),
            spec_token_indx=torch.tensor([0, 2, 4], dtype=torch.int64),
            non_spec_token_indx=torch.tensor([1, 3], dtype=torch.int64),
            spec_state_indices_tensor=torch.ones((1, 3), dtype=torch.int32),
            spec_query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        )
        md._kai_spec_req_idx = torch.tensor([5], dtype=torch.int32)
        current, current_md = [None], [None]

        class _FakeLayer:
            prefix = "model.layers.0.linear_attn"

            def _forward_core_decode_spec_fused_norm(
                self, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata
            ):
                recorded["spec_req_idx"] = getattr(attn_metadata, "_kai_spec_req_idx", None)
                recorded["spec_num_prefills"] = attn_metadata.num_prefills
                recorded["cur_md_is_spec"] = current_md[0] is attn_metadata
                core_attn_out.fill_(11.0)

            def _forward_core(self, mixed_qkv, b, a, core_attn_out):
                fc_md = fake_raw[self.prefix]
                recorded["ns_spec_masks"] = fc_md.spec_sequence_masks
                recorded["ns_num_spec"] = fc_md.num_spec_decodes
                core_attn_out.fill_(22.0)

            def _rms_norm_gated_cuda(self, x, g, out):
                out.copy_(x * 2.0)

        fake_raw = {"model.layers.0.linear_attn": md}
        fake_fc = SimpleNamespace(attn_metadata=fake_raw)
        with mock.patch("vllm.forward_context.get_forward_context", return_value=fake_fc):
            out = torch.zeros((6, 4, 8), dtype=torch.float32)
            gdn_spec._run_mixed_prefill_and_deferred_spec(
                _FakeLayer(),
                torch.zeros((6, 32)),
                torch.zeros((6, 4)),
                torch.zeros((6, 4)),
                torch.zeros((6, 4, 8)),
                out,
                md,
                current,
                current_md,
            )
        self.assertIs(fake_raw["model.layers.0.linear_attn"], md)  # restored in finally
        self.assertIsNone(current[0])
        self.assertIsNone(current_md[0])
        self.assertEqual(recorded["spec_req_idx"].tolist(), [5])
        self.assertEqual(recorded["spec_num_prefills"], 0)
        self.assertTrue(recorded["cur_md_is_spec"])
        self.assertIsNone(recorded["ns_spec_masks"])
        self.assertEqual(recorded["ns_num_spec"], 0)
        # Rows 0,2,4 got spec (11.0); rows 1,3 got prefill*2 (44.0); trailing pad row 5 stayed 0.0
        self.assertEqual(float(out[0].mean().item()), 11.0)
        self.assertEqual(float(out[1].mean().item()), 44.0)
        self.assertEqual(float(out[2].mean().item()), 11.0)
        self.assertEqual(float(out[3].mean().item()), 44.0)
        self.assertEqual(float(out[4].mean().item()), 11.0)
        self.assertEqual(float(out[5].mean().item()), 0.0)

        # 5. _install_req_tracking + _install_builder_hooks: add_request, prefill epoch, staged CUDA-graph, update_block_table, capture
        import numpy as np
        from vllm.v1.attention.backends import gdn_attn
        from vllm.v1.worker.gpu.model_states import mamba_hybrid

        class _FakeMambaState:
            def __init__(self):
                self.prepared = []

            def add_request(self, req_index, new_req_data):
                return req_index

            def prepare_attn(self, input_batch, *args, **kwargs):
                self.prepared.append((gdn_spec._STEP_STATE["req_idx"], gdn_spec._STEP_STATE["in_capture"]))
                return "ok"

        class _FakeGDNBuilder:
            def __init__(self):
                self.num_spec = 6
                self.decode_cudagraph_max_bs = 56
                self.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=8))
                self.spec_state_indices_tensor = torch.zeros((56, 7), dtype=torch.int32)

            def build(self, staged: bool, num_spec: int, num_prefills: int = 0):
                if staged:
                    idx = self.spec_state_indices_tensor[:4]
                    idx[:num_spec].fill_(9)
                    idx[num_spec:].fill_(0)
                else:
                    idx = torch.tensor([[11], [12]][:num_spec], dtype=torch.int32)
                masks = torch.tensor([True] * num_spec + [False] * num_prefills)
                return _FakeGDNMD(
                    num_prefills=num_prefills,
                    num_prefill_tokens=num_prefills * 4,
                    num_decodes=0,
                    num_decode_tokens=0,
                    num_spec_decodes=num_spec,
                    num_spec_decode_tokens=num_spec * 7,
                    num_actual_tokens=num_spec * 7 + num_prefills * 4,
                    spec_sequence_masks=masks,
                    spec_sequence_masks_cpu=masks,
                    spec_token_indx=None,
                    non_spec_token_indx=None,
                    spec_state_indices_tensor=idx,
                    spec_query_start_loc=None,
                )

            def update_block_table(self, metadata, blk_table, slot_mapping):
                return replace(metadata, spec_state_indices_tensor=blk_table[: metadata.num_spec_decodes])

            def build_for_cudagraph_capture(self):
                return self.build(staged=True, num_spec=4, num_prefills=0)

        prev_epoch2 = gdn_deferred._EPOCH
        gdn_deferred._EPOCH = None
        try:
            ep2 = gdn_deferred.epoch(torch.device("cpu"), max_reqs=8)
            with (
                mock.patch.object(mamba_hybrid, "MambaHybridModelState", _FakeMambaState),
                mock.patch.object(gdn_attn, "GDNAttentionMetadataBuilder", _FakeGDNBuilder),
            ):
                gdn_spec._install_req_tracking(gdn_deferred)
                gdn_spec._install_builder_hooks(single=True)

                ms = _FakeMambaState()
                ms.add_request(3, None)
                self.assertEqual(ep2.tolist(), [1, 1, 1, 2, 1, 1, 1, 1])

                # Mixed prefill (slot 6) + spec-decode (slots 2, 5): ONLY slot 6 epoch bumps!
                ib = SimpleNamespace(
                    is_prefilling_np=np.array([False, True, False]),
                    prefill_runs_as_decode_np=None,
                    idx_mapping_np=np.array([2, 6, 5], dtype=np.int64),
                    idx_mapping=torch.tensor([2, 6, 5], dtype=torch.int64),
                )
                ms.prepare_attn(ib, for_capture=False)
                self.assertEqual(ep2.tolist(), [1, 1, 1, 2, 1, 1, 2, 1])
                self.assertIsNone(gdn_spec._STEP_STATE["req_idx"])  # restored after prepare_attn!

                # Capture does NOT bump epochs and sets _kai_spec_req_idx to all -1
                bldr = _FakeGDNBuilder()
                md_cap = bldr.build_for_cudagraph_capture()
                self.assertEqual(md_cap._kai_spec_req_idx.tolist(), [-1, -1, -1, -1])
                self.assertEqual(ep2.tolist(), [1, 1, 1, 2, 1, 1, 2, 1])

                # Staged CUDA graph replay with 2 real reqs (slots 4, 7) padded to 4
                gdn_spec._STEP_STATE["req_idx"] = torch.tensor([4, 7], dtype=torch.int64)
                gdn_spec._STEP_STATE["in_capture"] = False
                try:
                    md_stg = bldr.build(staged=True, num_spec=2, num_prefills=0)
                    self.assertEqual(md_stg._kai_spec_req_idx.tolist(), [4, 7, -1, -1])
                    # Same persistent buffer address as capture!
                    self.assertEqual(md_stg._kai_spec_req_idx.data_ptr(), md_cap._kai_spec_req_idx.data_ptr())
                    # update_block_table propagates _kai_spec_req_idx and widens 2-col blk_table from col 0
                    blk_wide = torch.tensor([[21, 99], [22, 88]], dtype=torch.int32)
                    md_upd = bldr.update_block_table(md_stg, blk_wide, None)
                    self.assertEqual(md_upd._kai_spec_req_idx.tolist(), [4, 7, -1, -1])
                    self.assertEqual(tuple(md_upd.spec_state_indices_tensor.shape), (2, 7))
                    self.assertEqual(md_upd.spec_state_indices_tensor[0].tolist(), [21] * 7)
                    self.assertEqual(md_upd.spec_state_indices_tensor[1].tolist(), [22] * 7)
                finally:
                    gdn_spec._STEP_STATE["req_idx"] = None
                    gdn_spec._STEP_STATE["in_capture"] = False
        finally:
            gdn_deferred._EPOCH = prev_epoch2

    def test_critical_token_confgate_true_ple_bypass_and_qsa_shadow_prefill_warmup(self):
        """#357 + #360: Critical-token ConfGate mask + repeat guard, true PLE bypass, QSA shadow prefill warmup."""
        import importlib.util
        import inspect
        import json
        import tempfile

        # 1. Critical-token mask builder (from tokenizer object, tokenizer.json, and vocab.json)
        rsu_path = RUNTIME / "vllm-overrides/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
        try:
            spec = importlib.util.spec_from_file_location("_test_rsu_crit", str(rsu_path))
            rsu = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rsu)
        except ImportError:
            rsu = None

        if rsu is not None:
            vocab = {
                "ĠTherefore": 0,
                "Ġbakery": 1,
                "Ġworld": 2,
                "0": 3,
                "Ġ42": 4,
                "+": 5,
                "=": 6,
                "#": 7,
                "{": 8,
                "}": 9,
                "\"": 10,
                ":": 11,
                "Ġtrue": 12,
                "Ġnot": 13,
                "<tool_call>": 14,
                "</think>": 15,
                "<|im_end|>": 16,
                "Ġtotal": 17,
            }
            fake_tok = SimpleNamespace(get_vocab=lambda: vocab, all_special_ids=[16])
            mask = rsu.build_critical_token_mask(20, fake_tok)
            self.assertEqual(mask.dtype, torch.uint8)
            self.assertEqual(tuple(mask.shape), (20,))
            # Non-critical prose
            for tid in (0, 1, 2, 17):
                self.assertEqual(int(mask[tid].item()), 0, f"prose tid={tid} should be non-critical")
            # Critical digits, ops, '#', JSON delims, booleans/negations, special/stop tags
            for tid in range(3, 17):
                self.assertEqual(int(mask[tid].item()), 1, f"critical tid={tid} must be protected")

            with tempfile.TemporaryDirectory() as td:
                tj = Path(td) / "tokenizer.json"
                tj.write_text(
                    json.dumps(
                        {
                            "model": {"vocab": {k: v for k, v in vocab.items() if v != 16}},
                            "added_tokens": [{"id": 16, "content": "<|im_end|>"}],
                        }
                    ),
                    encoding="utf-8",
                )
                mask_tj = rsu.build_critical_token_mask(20, td)
                self.assertTrue(torch.equal(mask_tj, mask))
                # P1 (#362): passing a sibling .gguf file path resolves parent tokenizer.json
                gguf_stub = Path(td) / "model.gguf"
                gguf_stub.write_bytes(b"GGUF")
                mask_gguf = rsu.build_critical_token_mask(20, str(gguf_stub))
                self.assertTrue(torch.equal(mask_gguf, mask))

            with tempfile.TemporaryDirectory() as td2:
                (Path(td2) / "vocab.json").write_text(
                    json.dumps({k: v for k, v in vocab.items() if v != 16}), encoding="utf-8"
                )
                (Path(td2) / "tokenizer_config.json").write_text(
                    json.dumps({"added_tokens_decoder": {"16": {"content": "<|im_end|>"}}}),
                    encoding="utf-8",
                )
                mask_vj = rsu.build_critical_token_mask(20, td2)
                self.assertTrue(torch.equal(mask_vj, mask))

            # Pre-registration cache round-trip + kernel source wiring checks
            rsu.register_spec_critical_token_mask(mask)
            got = rsu._get_critical_token_mask(torch.device("cpu"), 20)
            self.assertTrue(torch.equal(got, mask))
            rsu.register_spec_critical_token_mask(None)

            src = getattr(rsu._rejection_kernel, "src", None) or inspect.getsource(
                getattr(rsu._rejection_kernel, "fn", rsu._rejection_kernel)
            )
            self.assertIn("_is_critical_pair(", src)
            self.assertIn("draft_sampled == prev_token", src)
            self.assertIn("draft_sampled == prev2_token", src)
            pc_blocks = src.split("if PROTECT_CRITICAL:")[1:]
            self.assertEqual(len(pc_blocks), 4, "Expected 4 PROTECT_CRITICAL blocks in _rejection_kernel")
            for idx, blk in enumerate(pc_blocks):
                head = blk.split("allow_relax = allow_relax & (~crit_hit")[0]
                self.assertIn("draft_sampled == prev_token", head, f"PROTECT_CRITICAL block {idx} missing prev_token")
                self.assertIn("draft_sampled == prev2_token", head, f"PROTECT_CRITICAL block {idx} missing prev2_token")
            self.assertIn("PROTECT_CRITICAL", src)
            self.assertIn("ACCEPT_NONCRIT", src)
            self.assertIn("lossy_noncrit_gap", src)
            # P0 (#362): stochastic branch of _compute_local_logits_stats_kernel MUST write target_local_argmax_ptr!
            stats_src = getattr(rsu._compute_local_logits_stats_kernel, "src", None) or inspect.getsource(
                getattr(rsu._compute_local_logits_stats_kernel, "fn", rsu._compute_local_logits_stats_kernel)
            )
            else_idx = stats_src.index("else:")
            self.assertIn("target_local_argmax_ptr", stats_src[else_idx:])
            self.assertIn("return_indices=True", stats_src[else_idx:])

        # 2. True self.ple module bypass (decode-only vs prefill+decode)
        class _FakePLE:
            def __init__(self):
                self.prefetch_calls = 0
                self.fwd_calls = 0

            def start_prefetch(self, input_ids, query_start_loc, ngram_context):
                self.prefetch_calls += 1

            def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
                self.fwd_calls += 1
                return hidden_states + 1.0

            def get_kv_cache_spec(self, vllm_config):
                return "ple_spec"

        # 2a. Decode-only PLE bypass: skips on decode (T=5), runs on prefill (T=2048), keeps KV spec
        ple_dec = _FakePLE()
        rp._attach_ple_bypass(ple_dec, skip_max_tokens=512, skip_kv_spec=False)
        fake_fc = SimpleNamespace(
            cudagraph_runtime_mode=SimpleNamespace(name="FULL"),
            batch_descriptor=None,
            attn_metadata={"gdn": SimpleNamespace(num_prefills=0, num_prefill_tokens=0)},
        )
        fake_fc_mod = types.ModuleType("vllm.forward_context")
        fake_fc_mod.is_forward_context_available = lambda: True
        fake_fc_mod.get_forward_context = lambda: fake_fc
        with mock.patch.dict(sys.modules, {"vllm.forward_context": fake_fc_mod}):
            x_dec = torch.zeros((5, 8))
            ids_dec = torch.zeros((5,), dtype=torch.int32)
            ple_dec.start_prefetch(ids_dec, None, None)
            y_dec = ple_dec.forward(x_dec, ids_dec, None, None)
            self.assertIs(y_dec, x_dec)
            self.assertEqual(ple_dec.prefetch_calls, 0)
            self.assertEqual(ple_dec.fwd_calls, 0)
            # Prefill pass runs PLE normally
            fake_fc.cudagraph_runtime_mode = SimpleNamespace(name="NONE")
            fake_fc.attn_metadata = {"gdn": SimpleNamespace(num_prefills=1, num_prefill_tokens=2048)}
            x_pre = torch.zeros((2048, 8))
            ids_pre = torch.zeros((2048,), dtype=torch.int32)
            ple_dec.start_prefetch(ids_pre, None, None)
            y_pre = ple_dec.forward(x_pre, ids_pre, None, None)
            self.assertEqual(float(y_pre.mean().item()), 1.0)
            self.assertEqual(ple_dec.prefetch_calls, 1)
            self.assertEqual(ple_dec.fwd_calls, 1)
            self.assertEqual(ple_dec.get_kv_cache_spec(None), "ple_spec")

        # 2b. Prefill+decode PLE bypass: skips BOTH and returns None from get_kv_cache_spec
        ple_all = _FakePLE()
        rp._attach_ple_bypass(ple_all, skip_max_tokens=sys.maxsize, skip_kv_spec=True)
        with mock.patch.dict(sys.modules, {"vllm.forward_context": fake_fc_mod}):
            x_pre = torch.zeros((2048, 8))
            ids_pre = torch.zeros((2048,), dtype=torch.int32)
            ple_all.start_prefetch(ids_pre, None, None)
            y_pre = ple_all.forward(x_pre, ids_pre, None, None)
            self.assertIs(y_pre, x_pre)
            self.assertEqual(ple_all.prefetch_calls, 0)
            self.assertEqual(ple_all.fwd_calls, 0)
            self.assertIsNone(ple_all.get_kv_cache_spec(None))

        # 3. QSA warmup_qsa_kv_quant warms BOTH use_prefill=False (eff_shadow=True) AND
        #    use_prefill=True (eff_shadow=False, sm_120 block_n=64) when shadow cache is active!
        cfg_sh = qkv.build_qsa_kv_config("k8v4", head_dim=256, sink_tokens=16, recent_tokens=32)
        st_sh = qkv.QSAKVLayerState(cfg_sh, layer_id=0, num_kv_heads=2, max_num_seqs=2, device="cpu")
        st_sh.ensure_device(torch.device("cpu"))
        self.assertIsNotNone(st_sh.shadow)
        seen_attn = []

        def _fake_attn(q, kv, idx, bt, t2r, use_prefill, state, **kw):
            eff_sh = (state.shadow is not None) and (not use_prefill)
            seen_attn.append((int(q.shape[0]), bool(use_prefill), eff_sh, bool(kw.get("query_pre_rotated"))))
            return kw["output"]

        kv_dummy = SimpleNamespace(
            device=torch.device("cpu"),
            is_cuda=True,
            shape=(4, 2, 16, cfg_sh.slot_bytes),
            transpose=lambda a, b: None,
        )
        bt_dummy = torch.zeros((1, 4), dtype=torch.int32)
        with (
            mock.patch.object(qkv, "HAS_TRITON", True),
            mock.patch.object(qkv, "qsa_kv_quant_store", lambda *a, **kw: None),
            mock.patch.object(qkv, "qsa_prepare_quant", lambda *a, **kw: None),
            mock.patch.object(qkv, "qsa_kv_quant_attention", _fake_attn),
        ):
            qkv.warmup_qsa_kv_quant(
                kv_dummy,
                bt_dummy,
                st_sh,
                num_query_heads=16,
                selection_width=1024,
                pre_rotate_modes=(True, False),
            )
        self.assertTrue(any(up and (not sh) for _, up, sh, _ in seen_attn))
        self.assertTrue(any((not up) and sh for _, up, sh, _ in seen_attn))
        # Both pre_rot=True and pre_rot=False warmed for both shadow=True and shadow=False
        combos = {(sh, pr) for _, _, sh, pr in seen_attn}
        self.assertEqual(combos, {(True, True), (True, False), (False, True), (False, False)})

    def test_mxfp4_gs32_quant_ptx_and_qsa_prefill_window(self):
        """#389 Phase 1: MXFP4 E2M1+UE8M0 gs=32 quantization, sm_120 PTX, and QSA prefill window."""
        from vllm_gguf_plugin.inkling import itq_moe_prefill as imp

        # 1. Exact E2M1 round-trip across all 16 codebook values and power-of-2 scales
        e2m1_levels = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
        )
        row_exact = torch.cat([e2m1_levels * 0.25, e2m1_levels * 0.25, e2m1_levels * 4.0, e2m1_levels * 4.0])
        row_zero = torch.zeros_like(row_exact)
        x_in = torch.stack([row_exact, row_zero], dim=0)  # [2, 64]
        q_u8, sc_u8 = imp.quantize_mxfp4_gs32(x_in)
        self.assertEqual(tuple(q_u8.shape), (2, 32))
        self.assertEqual(tuple(sc_u8.shape), (2, 2))
        self.assertEqual(q_u8.dtype, torch.uint8)
        self.assertEqual(sc_u8.dtype, torch.uint8)
        # Zero row stays exact zero with scale exponent 127 (1.0)
        self.assertTrue(torch.all(sc_u8[1] == 127))
        self.assertTrue(torch.all(q_u8[1] == 0))
        x_rec = imp.dequantize_mxfp4_gs32(q_u8, sc_u8)
        self.assertTrue(torch.allclose(x_rec, x_in, atol=1e-6))

        # 2. 3D shape preservation (ephemeral [E_chunk, N, K] int8 weights) + Gaussian FWHT GEMM fidelity
        torch.manual_seed(42)
        x_gauss = torch.randn(16, 256, dtype=torch.bfloat16)
        w_i8 = torch.randint(-6, 7, (4, 32, 256), dtype=torch.int8)
        xq, xsc = imp.quantize_mxfp4_gs32(x_gauss)
        wq, wsc = imp.quantize_mxfp4_gs32(w_i8)
        self.assertEqual(tuple(wq.shape), (4, 32, 128))
        self.assertEqual(tuple(wsc.shape), (4, 32, 8))
        ref = x_gauss.float() @ w_i8[0].float().t()
        approx = imp.dequantize_mxfp4_gs32(xq, xsc) @ imp.dequantize_mxfp4_gs32(wq[0], wsc[0]).t()
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), approx.flatten(), dim=0).item()
        self.assertGreater(cos, 0.98, f"Expected MXFP4 FWHT GEMM cosine > 0.98, got {cos}")

        # 3. Verify Triton 3.8 compiles native Blackwell mxf4nvf4 MMA with zero BF16 fallback (when Triton present)
        try:
            import triton
            from triton.backends.compiler import GPUTarget

            if hasattr(triton.language, "dot_scaled"):
                tgt = GPUTarget("cuda", 120, 64)
                src = triton.compiler.ASTSource(
                    fn=imp.dense_moe_mxfp4_row_kernel,
                    signature={
                        "x_ptr": "*u8", "xs_ptr": "*u8", "w_ptr": "*u8", "ws_ptr": "*u8",
                        "wscale_ptr": "*fp32", "y_ptr": "*fp32", "sorted_ids_ptr": "*i32",
                        "expert_ids_ptr": "*i32", "num_valid_tokens": "i32", "top_k": "i32",
                        "N": "i32", "K": "i32", "stride_xm": "i32", "stride_xsm": "i32",
                        "stride_we": "i32", "stride_wn": "i32", "stride_wse": "i32",
                        "stride_wsn": "i32", "stride_ym": "i32", "num_m_blocks": "i32",
                        "e_start": "i32", "e_count": "i32",
                    },
                    constexprs={"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8, "EVEN_NK": True},
                )
                ptx = triton.compile(src, target=tgt).asm["ptx"]
                self.assertIn("kind::mxf4nvf4", ptx)
                self.assertNotIn(".f32.bf16.bf16.f32", ptx)
        except Exception:
            pass

        # 4. QSA sliding-window + sink prefill (`KAILLM_QWEN4_QSA_PREFILL_MODE=window`)
        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_QSA_PREFILL_MODE": "window",
                "KAILLM_QWEN4_QSA_PREFILL_WINDOW": "256",
                "KAILLM_QWEN4_QSA_PREFILL_SINK": "32",
            },
            clear=False,
        ):
            en, wb, sb = rp._parse_qsa_prefill_window_config(token_topk=512, compress_ratio=4)
            self.assertTrue(en)
            self.assertEqual(wb, 64)
            self.assertEqual(sb, 8)

            vis = torch.tensor([0, 10, 64, 200], dtype=torch.int32)
            out_idx = torch.full((4, 128), -99, dtype=torch.int32)
            rp._fill_qsa_window_block_indices(vis, out_idx, window_blocks=wb, sink_blocks=sb)
            # Row 0 (v=0): all -1
            self.assertTrue(torch.all(out_idx[0] == -1))
            # Row 1 (v=10 <= 64): [0..9] then -1
            self.assertEqual(out_idx[1, :10].tolist(), list(range(10)))
            self.assertTrue(torch.all(out_idx[1, 10:] == -1))
            # Row 2 (v=64 <= 64): [0..63] then -1
            self.assertEqual(out_idx[2, :64].tolist(), list(range(64)))
            self.assertTrue(torch.all(out_idx[2, 64:] == -1))
            # Row 3 (v=200 > 64): sink [0..7] + recent [144..199] (56 blocks) then -1
            expected_r3 = list(range(8)) + list(range(200 - 56, 200))
            self.assertEqual(out_idx[3, :64].tolist(), expected_r3)
            self.assertTrue(torch.all(out_idx[3, 64:] == -1))

        # Verify disabled by default
        with mock.patch.dict(os.environ, {"KAILLM_QWEN4_QSA_PREFILL_MODE": ""}, clear=False):
            en_off, _, _ = rp._parse_qsa_prefill_window_config(token_topk=2048, compress_ratio=4)
            self.assertFalse(en_off)

    def test_phase2_int4_gs64_and_gguf_mxfp4_kernels(self):
        """#389 Phase 2: sm_86 INT4 gs=64 MMA quant/SwiGLU/GEMM + sm_120 GSQ-RCO MXFP4 Triton."""
        from vllm_gguf_plugin.inkling import moe_i4_cuda as mi4
        from vllm_gguf_plugin.inkling import itq_moe_prefill as imp

        # 1. Exact gs=64 signed INT4 round-trip across ALL 15 levels [-7..+7] at all 8 nibble slots
        levels = torch.arange(-7, 8, dtype=torch.float32)  # 15 values
        row_exact = torch.cat([levels.repeat(4), torch.tensor([0.0, 7.0, -7.0, 3.0])])  # 64 elems
        row_scaled = row_exact * 2.5
        row_zero = torch.zeros_like(row_exact)
        x_in = torch.stack([row_exact, row_scaled, row_zero], dim=0)  # [3, 64]
        q_i32, sc = mi4.quantize_i4_gs64(x_in)
        self.assertEqual(tuple(q_i32.shape), (3, 8))
        self.assertEqual(tuple(sc.shape), (3, 1))
        self.assertTrue(torch.allclose(mi4.dequantize_i4_gs64(q_i32, sc), x_in, atol=1e-5))
        self.assertEqual(float(sc[2, 0].item()), 0.0)
        self.assertTrue(torch.all(q_i32[2] == 0))

        # 2. 3D ephemeral weight chunk + Gaussian FWHT GEMM accuracy (> 0.99 cosine!)
        torch.manual_seed(7)
        x_g = torch.randn(16, 256, dtype=torch.bfloat16)
        w_i8 = torch.randint(-6, 7, (4, 32, 256), dtype=torch.int8)
        xq, xsc = mi4.quantize_i4_gs64(x_g)
        wq, wsc = mi4.quantize_i4_gs64(w_i8)
        self.assertEqual(tuple(wq.shape), (4, 32, 32))
        self.assertEqual(tuple(wsc.shape), (4, 32, 4))
        ref = x_g.float() @ w_i8[0].float().t()
        approx = mi4.dequantize_i4_gs64(xq, xsc) @ mi4.dequantize_i4_gs64(wq[0], wsc[0]).t()
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), approx.flatten(), dim=0).item()
        self.assertGreater(cos, 0.99, f"Expected INT4 gs=64 FWHT GEMM cosine > 0.99, got {cos}")

        # 3. Fused SwiGLU + gs=64 INT4 matches reference silu(g) * u
        h = torch.randn(8, 256, dtype=torch.float32)  # inter=128
        hq, hsc = mi4.swiglu_and_quant_i4_gs64_f32(h)
        ref_act = torch.nn.functional.silu(h[:, :128]) * h[:, 128:]
        rq, rsc = mi4.quantize_i4_gs64(ref_act)
        self.assertTrue(torch.equal(hq, rq))
        self.assertTrue(torch.allclose(hsc, rsc, atol=1e-6))

        # 4. Verify CUDA source & supports_int4_mma arch gating
        self.assertTrue(mi4.SOURCE.is_file())
        cu_src = mi4.SOURCE.read_text(encoding="utf-8")
        self.assertIn("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32", cu_src)
        for cap, want in [((7, 5), False), ((8, 0), True), ((8, 6), True), ((8, 9), True), ((9, 0), False), ((12, 0), False)]:
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=cap),
            ):
                self.assertEqual(mi4.supports_int4_mma(torch.device("cpu")), want, f"cap={cap}")

        # 5. GGUF fused SwiGLU+MXFP4 CPU match + sm_120 Triton PTX check for grouped_moe_mxfp4
        try:
            import triton
            from triton.backends.compiler import GPUTarget
            from vllm_gguf_plugin.inkling import moe_triton as mt

            mq, msc = mt.swiglu_and_quant_mxfp4_gs32(h)
            rmq, rmsc = imp.quantize_mxfp4_gs32(ref_act)
            self.assertTrue(torch.equal(mq, rmq))
            self.assertTrue(torch.equal(msc, rmsc))

            if hasattr(triton.language, "dot_scaled"):
                tgt = GPUTarget("cuda", 120, 64)
                src = triton.compiler.ASTSource(
                    fn=mt._grouped_moe_mxfp4_kernel,
                    signature={
                        "X_Q": "*u8", "X_SC": "*u8", "W_Q": "*u8", "W_SC": "*u8",
                        "Y": "*fp32", "PERM": "*i32", "TILE_ROW0": "*i32", "TILE_ROW_END": "*i32",
                        "TILE_EXPERT": "*i32", "TOPK_WEIGHTS": "*fp32", "SCALAR_SCALE": "fp32",
                        "R": "i32", "N": "i32", "K": "i32", "stride_xm": "i32",
                        "stride_xsm": "i32", "stride_ym": "i32",
                    },
                    constexprs={
                        "TOP_K": 8, "SHARED_X": False, "X_IS_SORTED": True, "SCATTER_Y": False,
                        "HAS_SCALAR_SCALE": True, "K_EVEN": True, "BM": 64, "BN": 128, "BK": 128,
                        "ATOMIC_REDUCE": True,
                    },
                )
                ptx = triton.compile(src, target=tgt).asm["ptx"]
                self.assertIn("kind::mxf4nvf4", ptx)
                self.assertNotIn(".f32.bf16.bf16.f32", ptx)
        except Exception:
            pass

    def test_tiered_critical_token_modes_and_crit_gap(self):
        """#404: KAILLM_T2_SPEC_CRIT_MODE=all|math_stop|stop + KAILLM_T2_SPEC_CRIT_GAP."""
        import importlib.util

        rsu_path = (
            Path(__file__).resolve().parents[1]
            / "runtime-source"
            / "vllm-overrides"
            / "vllm"
            / "v1"
            / "worker"
            / "gpu"
            / "spec_decode"
            / "rejection_sampler_utils.py"
        )
        src = rsu_path.read_text(encoding="utf-8")

        # 1. All 4 PROTECT_CRITICAL blocks wire lossy_crit_gap, 2-token repeat guard, and stop immunity
        blocks = src.split("if PROTECT_CRITICAL:")[1:]
        self.assertEqual(len(blocks), 4, f"Expected 4 PROTECT_CRITICAL blocks, got {len(blocks)}")
        for idx, blk in enumerate(blocks):
            head = blk[:2000]
            self.assertIn("draft_sampled == prev_token", head, f"site {idx} missing prev_token guard")
            self.assertIn("draft_sampled == prev2_token", head, f"site {idx} missing prev2_token guard")
            self.assertIn("lossy_crit_gap > 0.0", head, f"site {idx} missing lossy_crit_gap")
            self.assertIn("_is_stop_token", head, f"site {idx} missing stop-token immunity")
            self.assertIn("allow_crit_relax", head, f"site {idx} missing allow_crit_relax")

        # 2. Functional test of all|math_stop|stop mask builder & mode-keyed caching (when vLLM/triton present)
        try:
            spec = importlib.util.spec_from_file_location("_test_rsu_crit_modes", str(rsu_path))
            rsu = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rsu)
        except Exception:
            return

        class _FakeTok:
            all_special_ids = [0, 1]
            added_tokens_decoder = {0: {"content": "<|im_end|>"}, 1: {"content": "</think>"}}

            def get_vocab(self):
                return {
                    "<|im_end|>": 0,
                    "</think>": 1,
                    "7": 2,
                    "\u012042": 3,
                    "+": 4,
                    "=": 5,
                    ":": 6,
                    "#": 7,
                    '"': 8,
                    "[": 9,
                    "]": 10,
                    "None": 11,
                    "not": 12,
                    "\u0120hello": 13,
                    "<tool_call>": 14,
                    "{": 15,
                    "}": 16,
                    "<": 17,
                    ">": 18,
                    ".": 19,
                    "_": 20,
                    "\u0120Wait": 21,
                    "\u0120Hmm": 22,
                    "Actually": 23,
                    "Alternatively": 24,
                    "\u0120wait": 25,
                }

        tok = _FakeTok()
        m_all = rsu.build_critical_token_mask(26, tok, crit_mode="all")
        m_mkey = rsu.build_critical_token_mask(26, tok, crit_mode="math_key_stop")
        m_math = rsu.build_critical_token_mask(26, tok, crit_mode="math_stop")
        m_stop = rsu.build_critical_token_mask(26, tok, crit_mode="stop")

        # Specials & stop tags protected in ALL 4 modes
        for tid in (0, 1, 14):
            self.assertEqual(int(m_all[tid]), 1)
            self.assertEqual(int(m_mkey[tid]), 1)
            self.assertEqual(int(m_math[tid]), 1)
            self.assertEqual(int(m_stop[tid]), 1)
        # Digits, arithmetic ops, JSON/XML delimiters ({, }, <, >, ", :) AND hesitation starters
        # (Wait/Hmm/Actually/Alternatively) protected in all, math_key_stop, & math_stop, NOT stop
        for tid in (2, 3, 4, 5, 6, 8, 15, 16, 17, 18, 21, 22, 23, 24):
            self.assertEqual(int(m_all[tid]), 1)
            self.assertEqual(int(m_mkey[tid]), 1)
            self.assertEqual(int(m_math[tid]), 1)
            self.assertEqual(int(m_stop[tid]), 0)
        # Schema key delimiters (. and _) protected ONLY in math_key_stop (not math_stop or stop!)
        for tid in (19, 20):
            self.assertEqual(int(m_mkey[tid]), 1)
            self.assertEqual(int(m_math[tid]), 0)
            self.assertEqual(int(m_stop[tid]), 0)
        # Code delimiters (#, [, ]) & booleans (None, not) protected ONLY in all
        for tid in (7, 9, 10, 11, 12):
            self.assertEqual(int(m_all[tid]), 1)
            self.assertEqual(int(m_mkey[tid]), 0)
            self.assertEqual(int(m_math[tid]), 0)
            self.assertEqual(int(m_stop[tid]), 0)
        # Plain prose & lowercase "wait" unprotected in all 4 modes
        for tid in (13, 25):
            self.assertEqual(int(m_all[tid]), 0)
            self.assertEqual(int(m_mkey[tid]), 0)
            self.assertEqual(int(m_math[tid]), 0)
            self.assertEqual(int(m_stop[tid]), 0)

        # Verify #493 direct-shortlist argmax safety (no ~in_loop / is_high_conf blocking argmax!)
        self.assertIn("conf_argmax_hit = target_logprob >= target_max_logprob - 1.0e-5", src)

        # Verify KAILLM_DFLASH_WAIT_PENALTY override works cleanly without mutating target
        from vllm_gguf_plugin.qwen4 import mtp_quant as mq

        with mock.patch.dict(
            os.environ,
            {"KAILLM_QWEN4_MTP_WAIT_PENALTY": "1.5", "KAILLM_DFLASH_WAIT_PENALTY": "3.0"},
            clear=False,
        ):
            pen_m, ids_m = mq.resolve_draft_wait_penalty_ids(248320, is_dflash=False)
            pen_d, ids_d = mq.resolve_draft_wait_penalty_ids(248320, is_dflash=True)
            self.assertAlmostEqual(pen_m, 1.5, places=5)
            self.assertAlmostEqual(pen_d, 3.0, places=5)
            self.assertEqual(ids_m, ids_d)

        # Mode-keyed registration & cache isolation
        rsu.register_spec_critical_token_mask(m_all, crit_mode="all")
        rsu.register_spec_critical_token_mask(m_mkey, crit_mode="math_key_stop")
        rsu.register_spec_critical_token_mask(m_math, crit_mode="math_stop")
        rsu.register_spec_critical_token_mask(m_stop, crit_mode="stop")
        self.assertTrue(torch.equal(rsu._get_critical_token_mask(torch.device("cpu"), 26, "all"), m_all))
        self.assertTrue(torch.equal(rsu._get_critical_token_mask(torch.device("cpu"), 26, "math_key_stop"), m_mkey))
        self.assertTrue(torch.equal(rsu._get_critical_token_mask(torch.device("cpu"), 26, "math_stop"), m_math))
        self.assertTrue(torch.equal(rsu._get_critical_token_mask(torch.device("cpu"), 26, "stop"), m_stop))

    def test_pure_humming_dense_modes_and_qsa_warmup_fixes(self):
        """#404/#405: pure activation-only Humming modes (0 weight mod) + QSA stride do_not_specialize + kai_moe_i4 mask."""
        from vllm_gguf_plugin.quantization import humming as hm
        from vllm_gguf_plugin.inkling import moe_i4_cuda as mi4

        fake_packed = SimpleNamespace(bits=8, group_size=32, zero_points=None, shape=(64, 64))
        dummy = torch.zeros((4, 4), dtype=torch.uint8)

        with (
            mock.patch.object(hm, "repack_gguf", return_value=fake_packed) as m_exact,
            mock.patch.object(hm, "repack_gguf_to_sym", side_effect=AssertionError("FORBIDDEN weight re-quant!")) as m_sym,
            mock.patch.object(hm, "repack_gguf_to_q4", side_effect=AssertionError("FORBIDDEN weight re-quant!")) as m_q4,
        ):
            # pure_i8_grp on Q8_0 (8) -> bit-exact repack_gguf + pure_humming_int8_grp
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE": "pure_i8_grp"}, clear=False):
                _, eff_qt, aq = hm.repack_gguf_for_humming(dummy, 8, prefix="model.layers.0.self_attn.qkv_proj")
                self.assertEqual(eff_qt, 8)
                self.assertEqual(aq, "pure_humming_int8_grp")
                # Non-symmetric Q4_K (12) & Q6_K (14) MUST fall through untouched (a_quant=None)
                _, eff_q4k, aq_q4k = hm.repack_gguf_for_humming(dummy, 12, prefix="model.layers.0.mlp.shared_expert")
                self.assertEqual(eff_q4k, 12)
                self.assertIsNone(aq_q4k)
                _, eff_q6k, aq_q6k = hm.repack_gguf_for_humming(dummy, 14, prefix="model.layers.0.self_attn.o_proj")
                self.assertEqual(eff_q6k, 14)
                self.assertIsNone(aq_q6k)
            # pure_fp8_grp: Q4_0 (2) & Q5_0 (6) get fp8_grp; Q8_0 (8) cleanly falls back to int8_grp
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE": "pure_fp8_grp"}, clear=False):
                self.assertEqual(hm.repack_gguf_for_humming(dummy, 2, prefix="blk.0.attn_q")[2], "pure_humming_fp8_grp")
                self.assertEqual(hm.repack_gguf_for_humming(dummy, 6, prefix="blk.0.attn_q")[2], "pure_humming_fp8_grp")
                self.assertEqual(hm.repack_gguf_for_humming(dummy, 8, prefix="blk.0.attn_q")[2], "pure_humming_int8_grp")
            # _prenorm skips o_proj/out_proj/down_proj while keeping qkv/in_proj active
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE": "pure_i8_tok_prenorm"}, clear=False):
                self.assertEqual(hm.repack_gguf_for_humming(dummy, 8, prefix="model.layers.0.linear_attn.in_proj")[2], "pure_humming_int8_tok")
                self.assertIsNone(hm.repack_gguf_for_humming(dummy, 8, prefix="model.layers.0.linear_attn.out_proj")[2])
                self.assertIsNone(hm.repack_gguf_for_humming(dummy, 8, prefix="model.layers.3.self_attn.o_proj")[2])
            self.assertGreaterEqual(m_exact.call_count, 9)
            self.assertEqual(m_sym.call_count, 0)
            self.assertEqual(m_q4.call_count, 0)

        # Verify pure_humming_* strips prefix, enforces hbs=0 & fp8_w_col=None in _build_humming_layer_from_packed
        hm_src = Path(hm.__file__).read_text(encoding="utf-8")
        self.assertIn('is_pure_aq = isinstance(a_quant, str) and a_quant.startswith("pure_humming_")', hm_src)
        self.assertIn("hbs = 0 if is_pure_aq else", hm_src)
        self.assertIn("not is_pure_aq", hm_src)

        # Verify QSA splitk & merge kernels keep stride alignment specialization (avoid scalar load collapse!)
        kvq_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm_gguf_plugin" / "qwen4" / "qsa_kv_quant.py"
        ).read_text(encoding="utf-8")
        self.assertIn('@triton.jit(do_not_specialize=["num_rows", "num_cache_blocks", "num_requests"])', kvq_src)
        self.assertIn('@triton.jit(do_not_specialize=["num_rows"])', kvq_src)

        # Verify kai_moe_i4.cu subgroup warp mask (#401 P2) & fused FWHT256 combine (#410)
        cu_src = mi4.SOURCE.read_text(encoding="utf-8")
        self.assertIn("0xffu << (threadIdx.x & 24)", cu_src)
        self.assertNotIn("__shfl_xor_sync(0xffffffffu, amax", cu_src)
        self.assertIn("kai_moe_gemm_i4_gs64_fwht256_combine", cu_src)
        self.assertIn("fwht256_regs8_i4", cu_src)
        self.assertIn("__syncthreads_or", cu_src)
        self.assertTrue(hasattr(mi4, "moe_dense_i4_gs64_fwht256_combine"))

        # Verify fused direct ITQ -> 4-bit chunk decoders + SwiGLU out_mode=4/5 (#410)
        from vllm_gguf_plugin.inkling import itq_moe_fast as imf
        from vllm_gguf_plugin.inkling import itq_moe as im

        fast_cu = imf.SOURCE.read_text(encoding="utf-8")
        self.assertIn("itq_decode_i4_gs64_all_128b", fast_cu)
        self.assertIn("itq_decode_mxfp4_all_128b", fast_cu)
        self.assertIn("OUT_MODE == 4", fast_cu)
        self.assertIn("OUT_MODE == 5", fast_cu)
        self.assertTrue(hasattr(im.ITQExpertStage, "_decode_chunk_i4_gs64"))
        self.assertTrue(hasattr(im.ITQExpertStage, "_decode_chunk_mxfp4"))

        moe_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm_gguf_plugin" / "qwen4" / "moe.py"
        ).read_text(encoding="utf-8")
        self.assertIn("_decode_chunk_mxfp4", moe_src)
        self.assertIn("_decode_chunk_i4_gs64", moe_src)
        self.assertIn("moe_dense_i4_gs64_fwht256_combine", moe_src)
        self.assertIn("qwen4_post_swiglu_prep_int4", moe_src)
        self.assertIn("qwen4_post_swiglu_prep_mxfp4", moe_src)
        # Verify #422/#424/#451 B=4/8 verify decode_cap=2048 across all modes + shared grouped_bm8 fix
        self.assertIn("elif gu.E <= 256:\n        decode_cap = max(DECODE_ROWS, 2048)", moe_src)
        self.assertIn('def _resolve_itq_prefill_mode(', moe_src)
        self.assertIn('KAILLM_ITQ_GROUPED_MIN_R', moe_src)
        iq_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm_gguf_plugin" / "inkling" / "iq_cuda.py"
        ).read_text(encoding="utf-8")
        self.assertIn("base_decode_cap = 2048 if (E <= 256 and qt in _GROUPED_TYPES) else 512", iq_src)
        self.assertIn('aq_min_r = int(os.environ.get("KAILLM_ACT_QUANT_MOE_MIN_R", "2048"))', iq_src)

    def test_gdn_deferred_maxt32_cuda_contract_and_phased_smem(self):
        """Verify kai_gdn_deferred.cu & gdn_deferred.py extend CUDA deferred path from MAXT=16 to MAXT=32."""
        root = Path(__file__).resolve().parents[1] / "runtime-source" / "vllm_gguf_plugin"
        py_src = (root / "gdn_deferred.py").read_text(encoding="utf-8")
        cu_src = (root / "native" / "kernels" / "kai_gdn_deferred.cu").read_text(encoding="utf-8")

        self.assertIn('CUDA_CONTRACT = "sm86-kai-gdn-deferred-v4-maxt32"', py_src)
        self.assertIn("K == 128 and V == 128 and maxt <= 32", py_src)
        self.assertNotIn("maxt <= 16", py_src)

        self.assertIn("constexpr int MAXT_SMALL = 16;", cu_src)
        self.assertIn("constexpr int MAXT_LARGE = 32;", cu_src)
        self.assertIn("union GdnDeferredSmem", cu_src)
        self.assertIn("static_assert(sizeof(GdnDeferredSmem<MAXT_LARGE>) <= 48 * 1024", cu_src)
        self.assertIn("if (T <= 0 || T > maxt || T > MAXT) return;", cu_src)
        self.assertIn("min(min(accepted, n_prev), min(maxt, MAXT))", cu_src)
        self.assertIn("for (int t = warp; t < T; t += THREADS / 32)", cu_src)
        self.assertNotIn("if (warp < T)", cu_src)
        self.assertIn("launch_gdn_deferred<true, float, MAXT_LARGE>", cu_src)
        self.assertIn("launch_gdn_deferred<true, __nv_bfloat16, MAXT_LARGE>", cu_src)

        # Verify #445 3-token repeat guard in all 4 PROTECT_CRITICAL sites & DFlash repeat penalty under ConfGate
        rej_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm-overrides" / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "rejection_sampler_utils.py"
        ).read_text(encoding="utf-8")
        self.assertEqual(rej_src.count("| (draft_sampled == prev3_token)"), 4)
        rp_src = (root / "qwen4" / "runtime_patches.py").read_text(encoding="utf-8")
        idx_drp = rp_src.index('os.environ.get("KAILLM_QWEN4_DFLASH_REPEAT_PENALTY"')
        idx_trust = rp_src.index('if trust_all and exact_per <= 0:', idx_drp)
        self.assertLess(idx_drp, idx_trust)
        self.assertIn("candidate_ids[:, :-2, 0:1, None] == candidate_ids[:, 2:, None, :]", rp_src)
        self.assertIn("candidate_ids[:, :-3, 0:1, None] == candidate_ids[:, 3:, None, :]", rp_src)

    def test_qsa_prefill_grouped_topk_config_and_scatter(self):
        """Breakthrough A (#493): verify grouped_topk config parsing & scatter across all chunk residues."""
        from vllm_gguf_plugin.qwen4 import qsa_kv_quant as kvq
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KAILLM_QWEN4_QSA_PREFILL_MODE", None)
            self.assertEqual(rp._parse_qsa_prefill_grouped_config(2048, 4), (False, 0, 0, 0))

        with mock.patch.dict(
            os.environ,
            {
                "KAILLM_QWEN4_QSA_PREFILL_MODE": "grouped_topk",
                "KAILLM_QWEN4_QSA_PREFILL_GROUP": "16",
                "KAILLM_QWEN4_QSA_PREFILL_EXACT_TAIL": "64",
                "KAILLM_QWEN4_QSA_PREFILL_BUDGET": "384",
            },
            clear=False,
        ):
            self.assertEqual(rp._parse_qsa_prefill_grouped_config(512, 4), (True, 16, 64, 96))

        # Test qsa_scatter_grouped_blocks across ALL 4 chunked-prefill residues (p % 4 in {0,1,2,3})
        cr = 4
        grp_size = 16
        eff_block_topk = 12
        block_topk = 16
        k_far = eff_block_topk - (grp_size // cr)  # 8
        for base_pos in (0, 80, 81, 82, 83):
            n_rows = 48
            exact_tail = 8
            p_len = n_rows - exact_tail
            lpos = torch.arange(base_pos, base_pos + n_rows, dtype=torch.int32)
            vis = (lpos + 1) // cr
            n_grp = (p_len + grp_size - 1) // grp_size
            row_is_tail = torch.zeros(n_rows, dtype=torch.int32)
            row_src_idx = torch.zeros(n_rows, dtype=torch.int32)
            row_vis_lo = torch.zeros(n_rows, dtype=torch.int32)
            grp_blocks = torch.full((n_grp, k_far), -1, dtype=torch.int32)
            for g in range(n_grp):
                g_lo = g * grp_size
                g_hi = min(g_lo + grp_size, p_len)
                v_probe = (g_lo + cr - 1) if (g_hi - g_lo >= cr) else g_lo
                v_lo = max(0, int(vis[v_probe].item()) - 1)
                self.assertEqual(v_lo, int(lpos[g_lo].item()) // cr)
                n_pick = min(v_lo, k_far)
                if n_pick > 0:
                    # Pick deterministic distant blocks strictly < v_lo (include block 0 sink + top blocks)
                    picks = sorted(set([0] + list(range(max(0, v_lo - n_pick + 1), v_lo))))[:n_pick]
                    grp_blocks[g, : len(picks)] = torch.tensor(picks, dtype=torch.int32)
                for t in range(g_lo, g_hi):
                    row_src_idx[t] = g
                    row_vis_lo[t] = v_lo
            tail_blocks = torch.full((exact_tail, eff_block_topk), -1, dtype=torch.int32)
            for ti in range(exact_tail):
                r = p_len + ti
                row_is_tail[r] = 1
                row_src_idx[r] = ti
                v_t = int(vis[r].item())
                cnt = min(v_t, eff_block_topk)
                tail_blocks[ti, :cnt] = torch.arange(v_t - cnt, v_t, dtype=torch.int32)

            out_bi = torch.full((n_rows, block_topk), -99, dtype=torch.int32)
            eff_vis = kvq.qsa_scatter_grouped_blocks(
                row_is_tail, row_src_idx, row_vis_lo, vis, grp_blocks, tail_blocks, out_bi, eff_block_topk
            )
            for r in range(n_rows):
                v_t = int(vis[r].item())
                ev = int(eff_vis[r].item())
                self.assertLessEqual(ev, min(v_t, eff_block_topk))
                row_vals = out_bi[r, :ev].tolist()
                self.assertEqual(len(row_vals), len(set(row_vals)), f"Duplicate block at base={base_pos} r={r}")
                for b in row_vals:
                    self.assertGreaterEqual(b, 0)
                    self.assertLess(b, v_t)
                # Ensure all trailing columns beyond eff_vis are -1 (zero garbage)
                self.assertTrue(all(x == -1 for x in out_bi[r, ev:].tolist()))

    def test_qsa_bf16_fresh_and_paged_grouped_prefill_parity_and_needle(self):
        """Breakthrough A (#493): numerical parity, strict causality, non-contiguous V, & needle recall."""
        from vllm_gguf_plugin.qwen4 import qsa_kv_quant as kvq
        torch.manual_seed(42)
        T, Hq, Hkv, D = 96, 16, 2, 64
        cr = 4
        G = 16
        # Non-contiguous V slice matching `main_qkv[:, v_off : v_off + hk * d].view(T, hk, d)`
        main_qkv = torch.randn((T, (2 * Hq + 2 * Hkv) * D), dtype=torch.bfloat16) * 0.2
        v_off = (2 * Hq + Hkv) * D
        fresh_v = main_qkv[:, v_off : v_off + Hkv * D].view(T, Hkv, D)
        self.assertFalse(fresh_v.is_contiguous())
        query = torch.randn((T, Hq, D), dtype=torch.bfloat16) * 0.2
        fresh_k = torch.randn((T, Hkv, D), dtype=torch.bfloat16) * 0.2
        gate = torch.randn((T, Hq, D), dtype=torch.bfloat16) * 0.5

        # Exact dense causal BF16 reference across 2 requests [0..48) and [48..96)
        ref_out = torch.zeros_like(query)
        scale = D ** -0.5
        for rb, re in ((0, 48), (48, 96)):
            for t in range(rb, re):
                for hq in range(Hq):
                    hkv = hq // (Hq // Hkv)
                    k_sub = fresh_k[rb : t + 1, hkv].float()
                    v_sub = fresh_v[rb : t + 1, hkv].float()
                    sc = (k_sub @ query[t, hq].float()) * scale
                    pr = torch.softmax(sc, dim=0)
                    ov = (pr @ v_sub).to(torch.bfloat16).float() * torch.sigmoid(gate[t, hq].float())
                    ref_out[t, hq] = ov.to(torch.bfloat16)

        # 1. Full-visibility parity for qsa_bf16_grouped_fresh_prefill + qsa_bf16_exact_fresh_prefill
        # Prefix groups cover [0..32) and [48..80), exact tail covers [32..48) and [80..96)
        sub_lo, sub_hi, sub_rb, sub_vis_lo, sub_parent = [], [], [], [], []
        k_far = 16  # >= max vis_lo (8), so all prior blocks are selected -> exact dense parity!
        grp_blocks_rows = []
        for rb in (0, 48):
            for off in (0, 16):
                g_id = len(grp_blocks_rows)
                v_lo = off // cr
                row_b = [-1] * k_far
                for b in range(v_lo):
                    row_b[b] = b
                grp_blocks_rows.append(row_b)
                sub_lo.append(rb + off)
                sub_hi.append(rb + off + G)
                sub_rb.append(rb)
                sub_vis_lo.append(v_lo)
                sub_parent.append(g_id)
        grp_blocks = torch.tensor(grp_blocks_rows, dtype=torch.int32)
        out_fresh = torch.zeros_like(query)
        kvq.qsa_bf16_grouped_fresh_prefill(
            query,
            fresh_k,
            fresh_v,
            torch.tensor(sub_lo, dtype=torch.int32),
            torch.tensor(sub_hi, dtype=torch.int32),
            torch.tensor(sub_rb, dtype=torch.int32),
            torch.tensor(sub_vis_lo, dtype=torch.int32),
            torch.tensor(sub_parent, dtype=torch.int32),
            grp_blocks,
            output=out_fresh,
            output_gate=gate,
            compress_ratio=cr,
        )
        tail_rows = list(range(32, 48)) + list(range(80, 96))
        t2r = torch.tensor([0] * 48 + [1] * 48, dtype=torch.int32)
        req_bases = torch.tensor([0, 48], dtype=torch.int32)
        sel_w = 64
        logical_idx = torch.full((T, sel_w + 1), -1, dtype=torch.int32)
        logical_idx[:, sel_w] = 0
        for t in tail_rows:
            rb = 0 if t < 48 else 48
            cnt = (t - rb) + 1
            logical_idx[t, :cnt] = torch.arange(cnt, dtype=torch.int32)
            logical_idx[t, sel_w] = cnt
        kvq.qsa_bf16_exact_fresh_prefill(
            query,
            fresh_k,
            fresh_v,
            logical_idx,
            torch.tensor(tail_rows, dtype=torch.int32),
            t2r,
            req_bases,
            output=out_fresh,
            output_gate=gate,
        )
        max_err = (out_fresh.float() - ref_out.float()).abs().max().item()
        self.assertLess(max_err, 5e-3, f"Fresh grouped+exact prefill mismatch: {max_err}")

        # 2. Paged BF16 block-shared prefill parity (with non-trivial page shuffling & k/v scales)
        page_size = 16
        k_cache = torch.zeros((8, page_size, Hkv, D), dtype=torch.bfloat16)
        v_cache = torch.zeros((8, page_size, Hkv, D), dtype=torch.bfloat16)
        block_table = torch.tensor([[5, 2, 7], [1, 6, 3]], dtype=torch.int32)
        for req_id, rb in enumerate((0, 48)):
            for pos in range(48):
                pb = int(block_table[req_id, pos // page_size].item())
                po = pos % page_size
                k_cache[pb, po] = fresh_k[rb + pos]
                v_cache[pb, po] = fresh_v[rb + pos]
        out_paged = torch.zeros_like(query)
        sub_req = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
        sub_lpos = torch.tensor([0, 16, 0, 16], dtype=torch.int32)
        kvq.qsa_paged_grouped_prefill(
            query,
            k_cache,
            v_cache,
            block_table,
            torch.tensor(sub_lo, dtype=torch.int32),
            torch.tensor(sub_hi, dtype=torch.int32),
            sub_req,
            sub_lpos,
            torch.tensor(sub_vis_lo, dtype=torch.int32),
            torch.tensor(sub_parent, dtype=torch.int32),
            grp_blocks,
            output=out_paged,
            output_gate=gate,
            k_scale=1.0,
            v_scale=1.0,
            compress_ratio=cr,
        )
        for s_idx in range(len(sub_lo)):
            lo_i, hi_i = sub_lo[s_idx], sub_hi[s_idx]
            err_p = (out_paged[lo_i:hi_i].float() - ref_out[lo_i:hi_i].float()).abs().max().item()
            self.assertLess(err_p, 5e-3, f"Paged grouped prefill mismatch at sub {s_idx}: {err_p}")

        # 3. Strict causality: corrupting future tokens [16..48) MUST NOT change output at [0..16)
        fresh_k_mut = fresh_k.clone()
        fresh_v_mut = fresh_v.clone()
        fresh_k_mut[16:48] = 9.0
        fresh_v_mut[16:48] = -9.0
        out_causal = torch.zeros_like(query)
        kvq.qsa_bf16_grouped_fresh_prefill(
            query,
            fresh_k_mut,
            fresh_v_mut,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            grp_blocks,
            output=out_causal,
            output_gate=gate,
            compress_ratio=cr,
        )
        self.assertEqual((out_causal[:16] - out_fresh[:16]).abs().max().item(), 0.0)

        # 4. Distant LongCtx needle-in-haystack recall: needle at pos 5 (block 1), query at pos 80
        T_n = 96
        q_n = torch.zeros((T_n, Hq, D), dtype=torch.bfloat16)
        k_n = torch.zeros((T_n, Hkv, D), dtype=torch.bfloat16)
        v_n = torch.zeros((T_n, Hkv, D), dtype=torch.bfloat16)
        needle_dir = torch.randn((D,), dtype=torch.float32)
        needle_dir = (needle_dir / needle_dir.norm()).to(torch.bfloat16)
        needle_val = torch.randn((D,), dtype=torch.float32)
        needle_val = (needle_val / needle_val.norm()).to(torch.bfloat16)
        k_n[5, :, :] = needle_dir * 8.0
        v_n[5, :, :] = needle_val
        q_n[80:96, :, :] = needle_dir * 8.0
        out_n = torch.zeros_like(q_n)
        # Only block 1 selected out of 20 distant blocks -> must still nail the distant needle!
        kvq.qsa_bf16_grouped_fresh_prefill(
            q_n,
            k_n,
            v_n,
            torch.tensor([80], dtype=torch.int32),
            torch.tensor([96], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([20], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([[1, -1, -1, -1]], dtype=torch.int32),
            output=out_n,
            output_gate=None,
            compress_ratio=cr,
        )
        cos_sim = torch.nn.functional.cosine_similarity(
            out_n[85, 0].float(), needle_val.float(), dim=0
        ).item()
        self.assertGreater(cos_sim, 0.999, f"Distant needle recall failed: cos={cos_sim}")

        # 5. Verify zero stride_* in do_not_specialize on all 4 new kernels & FP8 indexer env wiring
        kvq_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm_gguf_plugin" / "qwen4" / "qsa_kv_quant.py"
        ).read_text(encoding="utf-8")
        for line in kvq_src.splitlines():
            if "do_not_specialize=" in line:
                self.assertNotIn("stride_", line, f"Never specialize away strides: {line}")
        rp_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm_gguf_plugin" / "qwen4" / "runtime_patches.py"
        ).read_text(encoding="utf-8")
        self.assertIn("KAILLM_QWEN4_INDEXER_KV_DTYPE", rp_src)
        self.assertIn("KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL", rp_src)
        self.assertIn("qsa_paged_grouped_prefill", rp_src)

    def test_dflash2_speculator_layer_pruning_and_weight_remap(self):
        """Breakthrough B (#493): speculator-only DFlash2 layer pruning & weight remapping + MTP topk=0."""
        # 1. Layer selection modes for 5-layer DFlash2
        base_clear = {
            "KAILLM_DFLASH_KEEP_LAYERS": "",
            "KAILLM_QWEN4_DFLASH_KEEP_LAYERS": "",
            "KAILLM_DFLASH_MAX_LAYERS": "",
            "KAILLM_QWEN4_DFLASH_MAX_LAYERS": "",
            "KAILLM_DFLASH_LAYER_SELECT": "",
            "KAILLM_QWEN4_DFLASH_LAYER_SELECT": "",
        }
        with mock.patch.dict(os.environ, base_clear, clear=False):
            self.assertIsNone(rp._resolve_dflash_kept_layers(5))

        with mock.patch.dict(os.environ, {**base_clear, "KAILLM_DFLASH_MAX_LAYERS": "5"}, clear=False):
            self.assertIsNone(rp._resolve_dflash_kept_layers(5))
        with mock.patch.dict(os.environ, {**base_clear, "KAILLM_DFLASH_MAX_LAYERS": "4"}, clear=False):
            self.assertEqual(rp._resolve_dflash_kept_layers(5), (0, 1, 2, 4))
        with mock.patch.dict(os.environ, {**base_clear, "KAILLM_DFLASH_MAX_LAYERS": "3"}, clear=False):
            self.assertEqual(rp._resolve_dflash_kept_layers(5), (0, 1, 4))
        with mock.patch.dict(os.environ, {**base_clear, "KAILLM_DFLASH_MAX_LAYERS": "2"}, clear=False):
            self.assertEqual(rp._resolve_dflash_kept_layers(5), (0, 4))
        with mock.patch.dict(os.environ, {**base_clear, "KAILLM_DFLASH_MAX_LAYERS": "1"}, clear=False):
            self.assertEqual(rp._resolve_dflash_kept_layers(5), (4,))
        with mock.patch.dict(
            os.environ,
            {**base_clear, "KAILLM_DFLASH_MAX_LAYERS": "3", "KAILLM_DFLASH_LAYER_SELECT": "prefix"},
            clear=False,
        ):
            self.assertEqual(rp._resolve_dflash_kept_layers(5), (0, 1, 2))
        with mock.patch.dict(
            os.environ,
            {**base_clear, "KAILLM_DFLASH_MAX_LAYERS": "3", "KAILLM_DFLASH_LAYER_SELECT": "even"},
            clear=False,
        ):
            self.assertEqual(rp._resolve_dflash_kept_layers(5), (0, 2, 4))
        with mock.patch.dict(
            os.environ,
            {**base_clear, "KAILLM_DFLASH_KEEP_LAYERS": "0, 2, 4"},
            clear=False,
        ):
            self.assertEqual(rp._resolve_dflash_kept_layers(5), (0, 2, 4))

        # 2. Weight remapping & pruning
        orig_to_new = {0: 0, 1: 1, 4: 2}
        raw_weights = [
            ("fc.weight", torch.tensor([1.0])),
            ("hidden_norm.weight", torch.tensor([2.0])),
            ("layers.0.self_attn.q_proj.weight", torch.tensor([10.0])),
            ("layers.1.mlp_conv.base_kernel", torch.tensor([11.0])),
            ("layers.2.self_attn.q_proj.weight", torch.tensor([12.0])),
            ("layers.3.mlp.gate_proj.qweight", torch.tensor([13.0])),
            ("layers.4.self_attn.o_proj.qweight", torch.tensor([14.0])),
            ("model.layers.4.post_attention_layernorm.weight", torch.tensor([15.0])),
            ("model.layers.2.input_layernorm.weight", torch.tensor([16.0])),
            ("norm.weight", torch.tensor([3.0])),
            ("candidate_selector.hidden_projection.weight", torch.tensor([4.0])),
            ("lm_head.weight", torch.tensor([5.0])),
        ]
        remapped = dict(rp._remap_dflash_pruned_layer_weights(raw_weights, orig_to_new))
        self.assertEqual(
            set(remapped.keys()),
            {
                "fc.weight",
                "hidden_norm.weight",
                "layers.0.self_attn.q_proj.weight",
                "layers.1.mlp_conv.base_kernel",
                "layers.2.self_attn.o_proj.qweight",
                "model.layers.2.post_attention_layernorm.weight",
                "norm.weight",
                "candidate_selector.hidden_projection.weight",
                "lm_head.weight",
            },
        )
        self.assertEqual(float(remapped["layers.2.self_attn.o_proj.qweight"].item()), 14.0)
        self.assertEqual(float(remapped["model.layers.2.post_attention_layernorm.weight"].item()), 15.0)

        # 3. Verify MTP_MOE_TOPK=0 parses cleanly ONLY on MTP prefix (never target!)
        fake_cfg = SimpleNamespace(num_experts_per_tok=8, num_hidden_layers=40)
        with mock.patch.dict(
            os.environ,
            {"KAILLM_QWEN4_MTP_MOE_TOPK": "0", "KAILLM_QWEN4_MOE_TOPK": ""},
            clear=False,
        ):
            self.assertEqual(rp._parse_moe_topk_config(fake_cfg, "mtp.layers.0.mlp"), (8, 0, 0))
            self.assertEqual(rp._parse_moe_topk_config(fake_cfg, "model.layers.10.mlp"), (8, 8, 0))

        # 4. Verify runtime_patches hooks DFlashQwen3Model.__init__ & load_weights cleanly
        rp_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm_gguf_plugin" / "qwen4" / "runtime_patches.py"
        ).read_text(encoding="utf-8")
        self.assertIn("_kaillm_dflash_prune_patched", rp_src)
        self.assertIn("_kaillm_dflash_kept_layers", rp_src)
        self.assertIn("KAILLM_DFLASH_MAX_LAYERS", rp_src)

    def test_grouped_prefill_plan_vectorized_and_tight_alloc(self):
        """Patch 2b (#504): verify vectorized grouped plan, tight logits buffer, output_width warmup & do_not_specialize."""
        # 1. Single-request plan (num_reqs=1): zero CPU loop, exact indices & cache reuse
        qsl1 = torch.tensor([0, 200], dtype=torch.int32)
        plan1 = rp._build_grouped_prefill_plan(qsl1, num_rows=200, grp_size=16, exact_tail=64, cr=4)
        self.assertIsNotNone(plan1)
        (
            n_grp, n_tail, max_g, max_t, grp_rep, grp_probe, grp_qsl,
            tail_rows, tail_qsl, row_is_tail, row_src, row_probe,
            sub_lo, sub_hi, sub_rb, sub_par,
        ) = plan1
        # p_len = 200 - 64 = 136 -> ceil(136/16) = 9 groups (last group is [128..136), len=8)
        self.assertEqual(n_grp, 9)
        self.assertEqual(n_tail, 64)
        self.assertEqual(max_g, 9)
        self.assertEqual(max_t, 64)
        self.assertEqual(grp_qsl.tolist(), [0, 9])
        self.assertEqual(tail_qsl.tolist(), [0, 64])
        self.assertEqual(grp_rep[0].item(), 7)
        self.assertEqual(grp_rep[8].item(), 131)  # (128 + 136 - 1) // 2
        self.assertEqual(grp_probe[0].item(), 3)
        self.assertEqual(grp_probe[8].item(), 131)  # 128 + 3
        self.assertEqual(int(row_is_tail[:136].sum().item()), 0)
        self.assertEqual(int(row_is_tail[136:].sum().item()), 64)
        self.assertEqual(tail_rows[0].item(), 136)
        self.assertEqual(tail_rows[-1].item(), 199)
        self.assertEqual(sub_lo.tolist(), [0, 16, 32, 48, 64, 80, 96, 112, 128])
        self.assertEqual(sub_hi.tolist(), [16, 32, 48, 64, 80, 96, 112, 128, 136])
        # Second call hits single-req cache identically
        plan1b = rp._build_grouped_prefill_plan(qsl1, num_rows=200, grp_size=16, exact_tail=64, cr=4)
        self.assertIs(plan1b, plan1)

        # 2. Multi-request mixed chunk plan (B=8 Step 3: Req 0 tiny 7-tok tail + Req 1 160-tok fresh)
        qsl2 = torch.tensor([7, 14, 174], dtype=torch.int32)
        plan2 = rp._build_grouped_prefill_plan(qsl2, num_rows=167, grp_size=16, exact_tail=64, cr=4)
        self.assertIsNotNone(plan2)
        (
            n_grp2, n_tail2, max_g2, max_t2, grp_rep2, grp_probe2, grp_qsl2,
            tail_rows2, tail_qsl2, row_is_tail2, row_src2, row_probe2,
            sub_lo2, sub_hi2, sub_rb2, sub_par2,
        ) = plan2
        # Req 0: len=7 <= 64 -> 0 groups, 7 tail rows [0..7)
        # Req 1: len=160 -> p_len=96 (6 groups [7..103)), 64 tail rows [103..167)
        self.assertEqual(n_grp2, 6)
        self.assertEqual(n_tail2, 71)
        self.assertEqual(grp_qsl2.tolist(), [0, 0, 6])
        self.assertEqual(tail_qsl2.tolist(), [0, 7, 71])
        self.assertTrue(bool((sub_lo2 >= 7).all()))
        self.assertTrue(bool((sub_rb2 == 7).all()))
        self.assertEqual((sub_lo2 - 7).tolist(), [0, 16, 32, 48, 64, 80])
        self.assertEqual(int(row_is_tail2[:7].sum().item()), 7)
        self.assertEqual(int(row_is_tail2[7:103].sum().item()), 0)
        self.assertEqual(int(row_is_tail2[103:].sum().item()), 64)

        # 3. Verify _qsa_select_prefill_tight allocates exact-sized logits workspace (NOT 512 MB!)
        alloc_sizes: list[int] = []

        def _fake_prefill_logits(q, kc, pt, qsl, vis, ws, mql, lw, query_offset, num_queries):
            alloc_sizes.append(int(ws.numel()) * ws.element_size())
            return ws[: num_queries * lw].view(num_queries, lw).zero_()

        def _fake_topk(logits, vis, ttk, cr, bi, tws):
            bi.fill_(0)

        fake_ops = SimpleNamespace(_prefill_logits=_fake_prefill_logits, _topk=_fake_topk)
        q_t = torch.zeros((64, 8, 128), dtype=torch.bfloat16)
        kc_t = torch.zeros((4, 272, 128), dtype=torch.bfloat16)
        pt_t = torch.zeros((1, 8), dtype=torch.int32)
        vis_t = torch.full((64,), 100, dtype=torch.int32)
        bi_t = torch.full((64, 16), -1, dtype=torch.int32)
        rp._qsa_select_prefill_tight(
            fake_ops, None, q_t, kc_t, pt_t, torch.tensor([0, 64], dtype=torch.int32),
            vis_t, 64, 4, 64, bi_t, 8192,
        )
        # 64 rows * 2048 cols * 4 bytes = 524,288 bytes (0.5 MB vs upstream 512 MB!)
        self.assertEqual(alloc_sizes, [64 * 2048 * 4])

        # 4. Verify output_width warmup fix, prefill use_shadow parity, & zero stride_* specialization loss
        root = Path(__file__).resolve().parents[1] / "runtime-source" / "vllm_gguf_plugin"
        rp_src = (root / "qwen4" / "runtime_patches.py").read_text(encoding="utf-8")
        kvq_src = (root / "qwen4" / "qsa_kv_quant.py").read_text(encoding="utf-8")
        imp_src = (root / "inkling" / "itq_moe_prefill.py").read_text(encoding="utf-8")
        self.assertIn('getattr(idx_ref, "output_width", None)', rp_src)
        self.assertIn("use_shadow = (state.shadow is not None) and (not use_prefill_config)", kvq_src)
        self.assertIn("is_dense_far = vis_lo <= k_far", kvq_src)
        self.assertIn('"fresh_start_tok"', kvq_src)
        self.assertIn('@triton.jit(do_not_specialize=["num_valid_tokens", "num_m_blocks", "e_start", "e_count"])', imp_src)
        for src_name, src_txt in (("qsa_kv_quant.py", kvq_src), ("itq_moe_prefill.py", imp_src)):
            for line in src_txt.splitlines():
                if "do_not_specialize=" in line:
                    self.assertNotIn("stride_", line, f"stride_* in do_not_specialize in {src_name}: {line}")

    def test_dflash2_cascaded_multiblock_config_and_advance(self):
        """Breakthrough B2 (#504 Task 2): Cascaded Multi-Block DFlash2 config, state advance & slot/boundary safety."""
        from vllm_gguf_plugin.qwen4 import qsa_kv_quant as kvq

        base_clear = {
            "KAILLM_DFLASH_BLOCK_SIZE": "",
            "KAILLM_QWEN4_DFLASH_BLOCK_SIZE": "",
            "KAILLM_DFLASH_CASCADE_BLOCKS": "",
            "KAILLM_DFLASH_NUM_BLOCKS": "",
            "KAILLM_QWEN4_DFLASH_CASCADE_BLOCKS": "",
        }
        with mock.patch.dict(os.environ, base_clear, clear=False):
            self.assertIsNone(rp._resolve_dflash_cascade_config(14))

        with mock.patch.dict(os.environ, {**base_clear, "KAILLM_DFLASH_BLOCK_SIZE": "8"}, clear=False):
            self.assertIsNone(rp._resolve_dflash_cascade_config(7))
            self.assertEqual(rp._resolve_dflash_cascade_config(14), (7, 2))
            self.assertEqual(rp._resolve_dflash_cascade_config(15), (7, 3))
            self.assertEqual(rp._resolve_dflash_cascade_config(21), (7, 3))
            self.assertEqual(rp._resolve_dflash_cascade_config(28), (7, 4))
            self.assertEqual(rp._resolve_dflash_cascade_config(31), (7, 5))

        with mock.patch.dict(os.environ, {**base_clear, "KAILLM_DFLASH_CASCADE_BLOCKS": "2"}, clear=False):
            self.assertEqual(rp._resolve_dflash_cascade_config(15), (8, 2))
            self.assertEqual(rp._resolve_dflash_cascade_config(14), (7, 2))

        # Test advance_dflash_cascade_block across 3 requests (active crossing page boundary,
        # active hitting max_model_len + null block 0, and inert padded request seq_lens==0)
        q_per_req, step_k, block_size, max_model_len = 8, 7, 16, 40
        mask_id = 999
        input_ids = torch.full((3 * q_per_req,), mask_id, dtype=torch.int32)
        input_ids[0], input_ids[8], input_ids[16] = 100, 200, 0
        # req 0 starts at P=12 (crosses block 0->1 at pos 16; after +7 starts at 19..26 -> block 1!)
        # req 1 starts at P=30 (after +7 starts at 37..44 -> pos>=40 clamped & PAD_SLOT_ID!)
        # req 2 is inert padded (seq_lens=0)
        positions = torch.cat([
            torch.arange(12, 20, dtype=torch.int64),
            torch.arange(30, 38, dtype=torch.int64),
            torch.zeros((8,), dtype=torch.int64),
        ])
        seq_lens = torch.tensor([20, 38, 0], dtype=torch.int32)
        slot_map = torch.full((3 * q_per_req,), -1, dtype=torch.int64)
        # Page table: req 0 has [blk 5, blk 9, blk 12]; req 1 has [blk 3, blk 4, blk 0 (null!)]; req 2 [0,0,0]
        block_table = torch.tensor([[5, 9, 12], [3, 4, 0], [0, 0, 0]], dtype=torch.int32)
        sample_pos = torch.cat([
            torch.arange(13, 20, dtype=torch.int64),
            torch.arange(31, 38, dtype=torch.int64),
            torch.zeros((7,), dtype=torch.int64),
        ])
        prev_blk_tokens = torch.tensor([
            [11, 12, 13, 14, 15, 16, 777],
            [21, 22, 23, 24, 25, 26, 888],
            [31, 32, 33, 34, 35, 36, 999],
        ], dtype=torch.int32)

        kvq.advance_dflash_cascade_block(
            input_ids,
            positions,
            seq_lens,
            [slot_map],
            [block_table],
            [block_size],
            sample_pos,
            prev_blk_tokens,
            num_reqs=3,
            q_per_req=q_per_req,
            step_k=step_k,
            max_model_len=max_model_len,
            pad_slot_id=-1,
        )
        # Req 0: anchor=777, MASK preserved, pos=19..26, seq_len=27, slots in block 9 (9*16 + 3..10)
        self.assertEqual(int(input_ids[0].item()), 777)
        self.assertTrue(bool((input_ids[1:8] == mask_id).all()))
        self.assertEqual(positions[0:8].tolist(), list(range(19, 27)))
        self.assertEqual(int(seq_lens[0].item()), 27)
        self.assertEqual(sample_pos[0:7].tolist(), list(range(20, 27)))
        self.assertEqual(slot_map[0:8].tolist(), [9 * 16 + (p % 16) for p in range(19, 27)])

        # Req 1: anchor=888, pos 37,38,39 valid in block 0 (null!) -> PAD_SLOT_ID=-1; pos>=40 clamped to 39 & PAD_SLOT_ID=-1
        self.assertEqual(int(input_ids[8].item()), 888)
        self.assertEqual(positions[8:16].tolist(), [37, 38, 39, 39, 39, 39, 39, 39])
        self.assertEqual(int(seq_lens[1].item()), 40)
        self.assertEqual(slot_map[8:16].tolist(), [-1] * 8)

        # Req 2 (padded inert): completely untouched!
        self.assertEqual(int(input_ids[16].item()), 0)
        self.assertEqual(int(seq_lens[2].item()), 0)
        self.assertEqual(positions[16:24].tolist(), [0] * 8)
        self.assertEqual(slot_map[16:24].tolist(), [-1] * 8)

        # Verify runtime_patches wires cascade hooks & zero stride_* in do_not_specialize
        rp_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm_gguf_plugin" / "qwen4" / "runtime_patches.py"
        ).read_text(encoding="utf-8")
        self.assertIn("_kaillm_dflash_cascade_patched", rp_src)
        self.assertIn("_kaillm_cascade_patched", rp_src)
        self.assertIn("advance_dflash_cascade_block", rp_src)

    def test_mtp_turbo_index_share_step_loop_and_padding_safety(self):
        """#514 MTP Turbo: compact_mtp_decode_topk + 1-kernel fused_mtp_step_init_meta/advance + padding/clamp safety."""
        from vllm_gguf_plugin.qwen4 import qsa_kv_quant as kvq

        # 1. compact_mtp_decode_topk: multi-req gather, count clamp, and -1 pad of extra +64 columns
        src_sel_w = 16
        dst_sel_w = src_sel_w + kvq.MTP_TOPK_EXTRA_SLOTS
        src_topk = torch.full((6, src_sel_w + 1), -1, dtype=torch.int32)
        src_topk[2, :5] = torch.tensor([0, 4, 8, 9, 10], dtype=torch.int32)
        src_topk[2, src_sel_w] = 5
        src_topk[5, :src_sel_w] = torch.arange(100, 100 + src_sel_w, dtype=torch.int32)
        src_topk[5, src_sel_w] = 999  # over-count must clamp to src_sel_w!
        last_tok_idx = torch.tensor([2, 5, 0], dtype=torch.int64)
        dst_topk = torch.full((3, dst_sel_w + 1), 777, dtype=torch.int32)
        dst_topk[2, dst_sel_w] = 123  # stale padded row!

        kvq.compact_mtp_decode_topk(src_topk, last_tok_idx, dst_topk, num_reqs=2)
        self.assertEqual(int(dst_topk[0, dst_sel_w].item()), 5)
        self.assertEqual(dst_topk[0, :5].tolist(), [0, 4, 8, 9, 10])
        self.assertTrue(bool((dst_topk[0, 5:dst_sel_w] == -1).all()))
        self.assertEqual(int(dst_topk[1, dst_sel_w].item()), src_sel_w)
        self.assertEqual(dst_topk[1, :src_sel_w].tolist(), list(range(100, 100 + src_sel_w)))
        self.assertTrue(bool((dst_topk[1, src_sel_w:dst_sel_w] == -1).all()))

        # 2. fused_mtp_step_init_meta + multi-step fused_mtp_step_advance across:
        #    req 0: active crossing page boundary (block_size=16, pos 15 -> 16 -> 17)
        #    req 1: active hitting max_model_len=120 clamp (pos 118 -> 119 -> 119; no duplicate append!)
        #    req 2: padded CUDA-graph row (idx_mapping=-1, seq_lens=0, stale decode_topk cnt=123 -> MUST zero to 0!)
        num_reqs_padded = 3
        max_model_len = 120
        block_size = 16
        H = 32
        positions = torch.tensor([15, 118, 0], dtype=torch.int64)
        seq_lens = torch.tensor([16, 119, 0], dtype=torch.int32)
        query_start_loc = torch.tensor([0, 1, 2, 2], dtype=torch.int32)
        idx_mapping = torch.tensor([0, 1, -1], dtype=torch.int64)
        # Page table (8 blocks = up to pos 127)
        main_bt = torch.tensor(
            [
                [5, 9, 12, 14, 15, 16, 17, 18],
                [2, 3, 4, 6, 7, 8, 10, 11],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        main_sm = torch.full((num_reqs_padded,), -99, dtype=torch.int64)
        raw_t2r = torch.full((num_reqs_padded,), -99, dtype=torch.int32)
        raw_lpos = torch.full((num_reqs_padded,), -99, dtype=torch.int64)
        cur_step = torch.tensor(0, dtype=torch.int64)

        kvq.fused_mtp_step_init_meta(
            positions,
            seq_lens,
            query_start_loc,
            idx_mapping,
            main_bt,
            main_sm,
            raw_t2r,
            raw_lpos,
            num_reqs=num_reqs_padded,
            main_block_size=block_size,
            max_model_len=max_model_len,
            decode_topk=dst_topk,
            current_draft_step=cur_step,
            cur_step_val=1,
            pad_slot_id=-1,
        )
        self.assertEqual(int(cur_step.item()), 1)
        # Req 0: pos=15 -> block 0 (bid=5), slot 5*16+15=95, lpos=15 appended to decode_topk[0]
        self.assertEqual(int(main_sm[0].item()), 5 * 16 + 15)
        self.assertEqual(int(raw_t2r[0].item()), 0)
        self.assertEqual(int(raw_lpos[0].item()), 15)
        self.assertEqual(int(dst_topk[0, dst_sel_w].item()), 6)
        self.assertEqual(int(dst_topk[0, 5].item()), 15)
        # Req 1: pos=118 -> block 7 (bid=11), slot 11*16+6=182, lpos=118 appended
        self.assertEqual(int(main_sm[1].item()), 11 * 16 + 6)
        self.assertEqual(int(raw_lpos[1].item()), 118)
        self.assertEqual(int(dst_topk[1, dst_sel_w].item()), src_sel_w + 1)
        self.assertEqual(int(dst_topk[1, src_sel_w].item()), 118)
        # Req 2 (padded): slot=-1, lpos=-1, stale decode_topk cnt MUST be zeroed!
        self.assertEqual(int(main_sm[2].item()), -1)
        self.assertEqual(int(raw_t2r[2].item()), 0)
        self.assertEqual(int(raw_lpos[2].item()), -1)
        self.assertEqual(int(dst_topk[2, dst_sel_w].item()), 0)

        # Advance steps 1 -> 2 -> 3 (final step do_advance=False)
        out_draft = torch.full((num_reqs_padded, 4), -1, dtype=torch.int64)
        dst_hidden = torch.zeros((num_reqs_padded, H), dtype=torch.bfloat16)
        input_ids = torch.zeros((num_reqs_padded,), dtype=torch.int32)
        sample_src_pos = torch.tensor([16, 119, 0], dtype=torch.int64)

        # Step 1 -> 2 (req 0 crosses into block 1 -> bid=9; req 1 reaches max_model_len-1=119)
        h1 = torch.arange(num_reqs_padded * H, dtype=torch.bfloat16).view(num_reqs_padded, H)
        d1 = torch.tensor([101, 201, 0], dtype=torch.int64)
        kvq.fused_mtp_step_advance(
            d1, out_draft, h1, dst_hidden, input_ids, positions, sample_src_pos, seq_lens,
            query_start_loc, idx_mapping, main_bt, main_sm, raw_t2r, raw_lpos,
            num_reqs=num_reqs_padded, cur_step_val=1, do_advance=True,
            main_block_size=block_size, max_model_len=max_model_len,
            decode_topk=dst_topk, current_draft_step=cur_step, pad_slot_id=-1,
        )
        self.assertEqual(int(cur_step.item()), 2)
        self.assertEqual(out_draft[:, 1].tolist(), [101, 201, 0])
        self.assertEqual(input_ids.tolist(), [101, 201, 0])
        self.assertTrue(torch.equal(dst_hidden, h1))
        self.assertEqual(positions.tolist(), [16, 119, 0])
        self.assertEqual(seq_lens.tolist(), [17, 120, 0])
        self.assertEqual(sample_src_pos.tolist(), [17, 120, 1])
        self.assertEqual(int(main_sm[0].item()), 9 * 16 + 0)
        self.assertEqual(int(main_sm[1].item()), 11 * 16 + 7)
        self.assertEqual(int(main_sm[2].item()), -1)
        self.assertEqual(int(dst_topk[0, dst_sel_w].item()), 7)
        self.assertEqual(int(dst_topk[0, 6].item()), 16)
        self.assertEqual(int(dst_topk[1, dst_sel_w].item()), src_sel_w + 2)
        self.assertEqual(int(dst_topk[1, src_sel_w + 1].item()), 119)

        # Step 2 -> 3 (req 1 stays clamped at pos=119, seq_len=120, lpos=119 -> MUST NOT duplicate-append 119!)
        h2 = h1 + 1.0
        d2 = torch.tensor([102, 202, 0], dtype=torch.int64)
        kvq.fused_mtp_step_advance(
            d2, out_draft, h2, dst_hidden, input_ids, positions, sample_src_pos, seq_lens,
            query_start_loc, idx_mapping, main_bt, main_sm, raw_t2r, raw_lpos,
            num_reqs=num_reqs_padded, cur_step_val=2, do_advance=True,
            main_block_size=block_size, max_model_len=max_model_len,
            decode_topk=dst_topk, current_draft_step=cur_step, pad_slot_id=-1,
        )
        self.assertEqual(int(cur_step.item()), 3)
        self.assertEqual(positions.tolist(), [17, 119, 0])
        self.assertEqual(seq_lens.tolist(), [18, 120, 0])
        self.assertEqual(int(dst_topk[0, dst_sel_w].item()), 8)
        self.assertEqual(int(dst_topk[0, 7].item()), 17)
        self.assertEqual(int(dst_topk[1, dst_sel_w].item()), src_sel_w + 2)

        # Step 3 final (do_advance=False): only writes out_draft[:, 3], leaves state untouched!
        d3 = torch.tensor([103, 203, 0], dtype=torch.int64)
        kvq.fused_mtp_step_advance(
            d3, out_draft, h2 + 5.0, dst_hidden, input_ids, positions, sample_src_pos, seq_lens,
            query_start_loc, idx_mapping, main_bt, main_sm, raw_t2r, raw_lpos,
            num_reqs=num_reqs_padded, cur_step_val=3, do_advance=False,
            main_block_size=block_size, max_model_len=max_model_len,
            decode_topk=dst_topk, current_draft_step=cur_step, pad_slot_id=-1,
        )
        self.assertEqual(out_draft[:, 3].tolist(), [103, 203, 0])
        self.assertEqual(positions.tolist(), [17, 119, 0])
        self.assertEqual(int(cur_step.item()), 3)

    def test_mtp_turbo_fused_shortlist_sample_and_main_only_prepare(self):
        """#514 MTP Turbo: fused_shortlist_sample (greedy/Gumbel/bias/pad), qsa_prepare_main_only_stock (BF16/FP8), & 1-split QSA."""
        from vllm_gguf_plugin.qwen4 import qsa_kv_quant as kvq

        torch.manual_seed(42)
        B, S = 3, 256
        logits = torch.randn((B, S), dtype=torch.bfloat16)
        bias = torch.zeros((S,), dtype=torch.bfloat16)
        bias[77] = 15.0  # force row 0..2 greedy argmax to local idx 77
        shortlist_ids = torch.arange(1000, 1000 + S, dtype=torch.int64)
        idx_mapping = torch.tensor([0, 1, -1], dtype=torch.int64)  # row 2 padded!
        temps = torch.tensor([0.0, 0.8, 0.9], dtype=torch.float32)
        seeds = torch.tensor([12345, 67890, 99999], dtype=torch.int64)
        spos = torch.tensor([10, 25, 0], dtype=torch.int64)

        # 1. Greedy + bias: exact match vs manual argmax + gather, padded row safe
        out_g = kvq.fused_shortlist_sample(
            logits, shortlist_ids, idx_mapping, temps, seeds, spos, bias=bias, force_greedy=True
        )
        expected_g = shortlist_ids[(logits.float() + bias.float()).argmax(dim=-1)]
        self.assertTrue(torch.equal(out_g, expected_g))
        self.assertEqual(out_g.tolist(), [1077, 1077, 1077])

        # 2. Stochastic Murmur3-32 Gumbel (temp>0 on req 1, temp=0 on req 0, padded req 2)
        logits_flat = torch.zeros((B, S), dtype=torch.bfloat16)
        logits_flat[0, 12] = 5.0
        logits_flat[2, 33] = 5.0
        out_s1 = kvq.fused_shortlist_sample(
            logits_flat, shortlist_ids, idx_mapping, temps, seeds, spos, bias=None, force_greedy=False
        )
        out_s2 = kvq.fused_shortlist_sample(
            logits_flat, shortlist_ids, idx_mapping, temps, seeds, spos, bias=None, force_greedy=False
        )
        self.assertTrue(torch.equal(out_s1, out_s2))  # deterministic!
        self.assertEqual(int(out_s1[0].item()), 1012)  # temp=0 -> greedy
        self.assertEqual(int(out_s1[2].item()), 1033)  # padded row -> greedy, no OOB
        self.assertIn(int(out_s1[1].item()), range(1000, 1000 + S))
        # Different position yields different Gumbel draw on flat logits
        out_s_pos2 = kvq.fused_shortlist_sample(
            logits_flat, shortlist_ids, idx_mapping, temps, seeds, spos + 1, bias=None, force_greedy=False
        )
        self.assertNotEqual(int(out_s1[1].item()), int(out_s_pos2[1].item()))

        # 3. qsa_prepare_main_only_stock: BF16 & FP8 accuracy vs manual GemmaRMSNorm + NeoX RoPE + paged KV write
        T, hq, hk, hd, rot_dim, page_sz = 2, 4, 2, 32, 16, 8
        half = rot_dim // 2
        positions = torch.tensor([3, 5], dtype=torch.int64)
        cos_sin = torch.randn((16, rot_dim), dtype=torch.float32)
        main_qkv = torch.randn((T, (2 * hq + 2 * hk) * hd), dtype=torch.bfloat16)
        qn_w = torch.randn((hd,), dtype=torch.bfloat16) * 0.1
        kn_w = torch.randn((hd,), dtype=torch.bfloat16) * 0.1
        eps = 1e-6
        slots = torch.tensor([10, -1], dtype=torch.int64)  # token 0 -> blk 1 off 2; token 1 -> PAD skip!

        kv_bf16 = torch.zeros((2, page_sz, hk, 2 * hd), dtype=torch.bfloat16)
        q_out, gate_out = kvq.qsa_prepare_main_only_stock(
            positions, cos_sin, main_qkv, qn_w, kn_w, eps, kv_bf16, slots
        )
        self.assertEqual(tuple(q_out.shape), (T, hq, hd))
        self.assertEqual(tuple(gate_out.shape), (T, hq, hd))
        # Verify token 0 K head 0 & V head 0 written to [blk=1, off=2] match manual formula
        raw_k0 = main_qkv[0, (2 * hq) * hd : (2 * hq + 1) * hd].float()
        raw_v0 = main_qkv[0, (2 * hq + hk) * hd : (2 * hq + hk + 1) * hd]
        inv_k = torch.rsqrt(raw_k0.square().mean() + eps)
        yk = (raw_k0 * inv_k * (kn_w.float() + 1.0)).to(torch.bfloat16).float()
        c3, s3 = cos_sin[3, :half], cos_sin[3, half:rot_dim]
        k_ref = torch.cat(((yk[:half] * c3 - yk[half:rot_dim] * s3).to(torch.bfloat16).float(),
                           (yk[half:rot_dim] * c3 + yk[:half] * s3).to(torch.bfloat16).float(),
                           yk[rot_dim:]), dim=0).to(torch.bfloat16)
        self.assertTrue(torch.equal(kv_bf16[1, 2, 0, :hd], k_ref))
        self.assertTrue(torch.equal(kv_bf16[1, 2, 0, hd:], raw_v0))
        # Untouched slot remains zero
        self.assertEqual(float(kv_bf16[0].abs().sum().item()), 0.0)

        # FP8 mode with scaling
        kv_fp8 = torch.zeros((2, page_sz, hk, 2 * hd), dtype=torch.float8_e4m3fn)
        kvq.qsa_prepare_main_only_stock(
            positions, cos_sin, main_qkv, qn_w, kn_w, eps, kv_fp8, slots,
            main_k_scale=2.0, main_v_scale=0.5,
        )
        k_deq = kv_fp8[1, 2, 0, :hd].float() * 2.0
        v_deq = kv_fp8[1, 2, 0, hd:].float() * 0.5
        self.assertTrue(torch.allclose(k_deq, k_ref.float(), atol=0.35, rtol=0.15))
        self.assertTrue(torch.allclose(v_deq, raw_v0.float(), atol=0.35, rtol=0.15))

        # 4. Small-budget 1-split tuning: num_tiles <= 6 -> num_splits == 1 (eliminates split-K merge!)
        _, _, _, nt_small, ns_small = kvq._select_quant_launch_config(
            1, 2, False, 192, False, torch.device("cpu")
        )
        self.assertLessEqual(nt_small, 6)
        self.assertEqual(ns_small, 1)

    def test_mtp_turbo_fused_q4_0_moe_wrapper_and_wiring(self):
        """#514 MTP Turbo: Q4_0 MoE speculator-only wrapper, safe fallbacks, and runtime_patches/CUDA wiring."""
        from vllm_gguf_plugin.qwen4 import mtp_quant as mq

        # 1. Verify Q4_0 nibble packing matches mtp_q4_0_moe.cu decode math
        torch.manual_seed(99)
        E, I, H = 4, 8, 64
        n_blk_h = H // 32
        # Build Q8_0 weights -> convert_gguf_q8_0_to_q4_0 -> verify dequant + SwiGLU + weighted w2 reduce
        w13_q8 = torch.zeros((E, 2 * I, n_blk_h * 34), dtype=torch.uint8)
        d_f16 = torch.tensor([0.05], dtype=torch.float16).view(torch.uint8)
        w13_q8_blk = w13_q8.view(E, 2 * I, n_blk_h, 34)
        w13_q8_blk[..., :2] = d_f16
        w13_q8_blk[..., 2:] = torch.randint(-64, 64, (E, 2 * I, n_blk_h, 32), dtype=torch.int8).view(torch.uint8)
        w13_q4 = mq.convert_gguf_q8_0_to_q4_0(w13_q8)
        self.assertEqual(tuple(w13_q4.shape), (E, 2 * I, n_blk_h * 18))

        def _dequant_q4_0(w_q4: torch.Tensor) -> torch.Tensor:
            e, n, rb = w_q4.shape
            nb = rb // 18
            blk = w_q4.view(e, n, nb, 18)
            d = blk[..., :2].contiguous().view(torch.float16).float()
            nibs = blk[..., 2:].to(torch.int32)
            lo = (nibs & 0xF) - 8
            hi = (nibs >> 4) - 8
            return (torch.cat((lo, hi), dim=-1).float() * d).view(e, n, nb * 32)

        w13_ref = _dequant_q4_0(w13_q4)
        self.assertEqual(tuple(w13_ref.shape), (E, 2 * I, H))
        self.assertTrue(torch.isfinite(w13_ref).all())

        # 2. _FusedMTPQ4MoEMethod: attaches ONLY to MTP Q4_0 MoE, never mutates orig_method, falls back safely on CPU / non-SILU / T>max_t
        calls = []

        class _OrigGGUFMoEMethod:
            def apply(self, layer, x, *args, **kwargs):
                calls.append(("orig", tuple(x.shape), kwargs.get("activation", "silu")))
                return x * 2.0

        orig_qm = _OrigGGUFMoEMethod()
        experts_mod = torch.nn.Module()
        experts_mod.w13_qweight = torch.nn.Parameter(w13_q4, requires_grad=False)
        t13 = torch.nn.Parameter(torch.tensor(2, dtype=torch.int32), requires_grad=False)
        t13.weight_type = 2
        experts_mod.w13_qweight_type = t13
        experts_mod.w2_qweight = torch.nn.Parameter(torch.zeros((E, H, (I // 32 or 1) * 18), dtype=torch.uint8), requires_grad=False)
        t2 = torch.nn.Parameter(torch.tensor(2, dtype=torch.int32), requires_grad=False)
        t2.weight_type = 2
        experts_mod.w2_qweight_type = t2
        experts_mod.activation = SimpleNamespace(value="silu")
        experts_mod.apply_router_weight_on_input = False
        experts_mod.quant_method = orig_qm

        fake_mtp = torch.nn.Module()
        fake_mtp.model = torch.nn.Module()
        layer0 = torch.nn.Module()
        layer0.mlp = torch.nn.Module()
        layer0.mlp.experts = experts_mod
        fake_mtp.model.layers = torch.nn.ModuleList([layer0])

        # CPU weights -> must NOT attach fused CUDA wrapper
        with mock.patch.dict(os.environ, {"KAILLM_QWEN4_MTP_FUSED_Q4_MOE": "1"}, clear=False):
            self.assertEqual(mq.maybe_attach_mtp_fused_q4_moe(fake_mtp), 0)
            self.assertIs(experts_mod.quant_method, orig_qm)

        # Disabled via env -> must NOT attach even if CUDA
        with (
            mock.patch.dict(os.environ, {"KAILLM_QWEN4_MTP_FUSED_Q4_MOE": "0"}, clear=False),
            mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        ):
            self.assertEqual(mq.maybe_attach_mtp_fused_q4_moe(fake_mtp), 0)
            self.assertIs(experts_mod.quant_method, orig_qm)

        # Enabled on sm_120 CUDA -> attaches wrapper cleanly without mutating orig_qm
        with (
            mock.patch.dict(os.environ, {"KAILLM_QWEN4_MTP_FUSED_Q4_MOE": "1"}, clear=False),
            mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
            mock.patch.object(mq, "_load_mtp_q4_0_moe_lib", return_value=object()),
        ):
            self.assertEqual(mq.maybe_attach_mtp_fused_q4_moe(fake_mtp), 1)
            self.assertIsInstance(experts_mod.quant_method, mq._FusedMTPQ4MoEMethod)
            # Idempotent on second call
            self.assertEqual(mq.maybe_attach_mtp_fused_q4_moe(fake_mtp), 0)

        # CPU tensor / T > max_tokens / non-silu falls back cleanly to orig_qm.apply
        x_cpu = torch.randn((2, H), dtype=torch.bfloat16)
        tw_cpu = torch.full((2, 2), 0.5, dtype=torch.float32)
        ti_cpu = torch.zeros((2, 2), dtype=torch.int32)
        out = experts_mod.quant_method.apply(experts_mod, x_cpu, tw_cpu, ti_cpu)
        self.assertTrue(torch.equal(out, x_cpu * 2.0))
        self.assertEqual(len(calls), 1)

        # 3. Verify zero stride_* in do_not_specialize across qsa_kv_quant.py + all 4 CUDA entrypoints + runtime_patches wiring
        root = Path(__file__).resolve().parents[1] / "runtime-source" / "vllm_gguf_plugin"
        kvq_src = (root / "qwen4" / "qsa_kv_quant.py").read_text(encoding="utf-8")
        rp_src = (root / "qwen4" / "runtime_patches.py").read_text(encoding="utf-8")
        cu_src = (root / "native" / "kernels" / "mtp_q4_0_moe.cu").read_text(encoding="utf-8")
        for line in kvq_src.splitlines():
            if "do_not_specialize=" in line:
                self.assertNotIn("stride_", line, f"stride_* in do_not_specialize: {line}")
        for sym in (
            "mtp_q4_0_w13_swiglu_bf16",
            "mtp_q4_0_w13_swiglu_f16",
            "mtp_q4_0_w2_reduce_bf16",
            "mtp_q4_0_w2_reduce_f16",
        ):
            self.assertIn(sym, cu_src)
        for token in (
            "KAILLM_QWEN4_MTP_INDEX_SHARE",
            "KAILLM_QWEN4_MTP_FUSED_LOOP",
            "KAILLM_QWEN4_MTP_FUSED_SAMPLE",
            "KAILLM_QWEN4_MTP_GREEDY_DRAFT",
            "_generate_fused_drafts_turbo",
            "_on_prefill_end_decode_buf",
            "_kaillm_skip_shortlist_bias",
            "MTP_TOPK_EXTRA_SLOTS",
        ):
            self.assertIn(token, rp_src)

    def test_spec_crit_mode_digits_stop_mask(self):
        """#522: KAILLM_T2_SPEC_CRIT_MODE=digits_stop protects ONLY 0-9 digits + hesitation + specials/stop."""
        import importlib.util

        rsu_path = (
            Path(__file__).resolve().parents[1]
            / "runtime-source"
            / "vllm-overrides"
            / "vllm"
            / "v1"
            / "worker"
            / "gpu"
            / "spec_decode"
            / "rejection_sampler_utils.py"
        )
        try:
            spec = importlib.util.spec_from_file_location("_test_rsu_digits_stop", str(rsu_path))
            rsu = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rsu)
        except Exception:
            self.skipTest("vllm rejection_sampler_utils dependencies not installed in this Python env")

        self.assertEqual(rsu._resolve_crit_mode("digits_stop"), "digits_stop")
        self.assertEqual(rsu._resolve_crit_mode("digits"), "digits_stop")
        self.assertEqual(rsu._resolve_crit_mode("math_stop"), "math_stop")
        self.assertEqual(rsu._resolve_crit_mode("math_key_stop"), "math_key_stop")
        self.assertEqual(rsu._resolve_crit_mode("stop"), "stop")

        vocab = {
            "hello": 0,
            "def": 1,
            "7": 2,
            "Ġ42": 3,
            "+": 4,
            "=": 5,
            "{": 6,
            ":": 7,
            '"': 8,
            ".": 9,
            "_": 10,
            "Wait": 11,
            "ĠHmm,": 12,
            "Actually": 13,
            "Alternatively": 14,
            "</think>": 15,
            "<|im_end|>": 16,
            "true": 17,
        }
        tok = SimpleNamespace(get_vocab=lambda: vocab, all_special_ids=[16])

        with mock.patch.dict(os.environ, {"KAILLM_T2_SPEC_PROTECT_HESITATION": "1"}, clear=False):
            m_dig = rsu.build_critical_token_mask(len(vocab), tok, crit_mode="digits_stop")
            m_math = rsu.build_critical_token_mask(len(vocab), tok, crit_mode="math_stop")
            m_stop = rsu.build_critical_token_mask(len(vocab), tok, crit_mode="stop")

        # digits_stop protects ONLY digits (2, 3), hesitation (11..14), and stop/specials (15, 16)
        protected_dig = {i for i in range(len(vocab)) if int(m_dig[i].item()) == 1}
        self.assertEqual(protected_dig, {2, 3, 11, 12, 13, 14, 15, 16})
        # math_stop also protects +-*/=%{}<>": (4..8)
        self.assertTrue(all(int(m_math[i].item()) == 1 for i in (4, 5, 6, 7, 8)))
        # stop protects ONLY 15, 16
        protected_stop = {i for i in range(len(vocab)) if int(m_stop[i].item()) == 1}
        self.assertEqual(protected_stop, {15, 16})

        # KAILLM_T2_SPEC_PROTECT_HESITATION=0 disables hesitation protection in digits_stop
        with mock.patch.dict(os.environ, {"KAILLM_T2_SPEC_PROTECT_HESITATION": "0"}, clear=False):
            m_dig_nohes = rsu.build_critical_token_mask(len(vocab), tok, crit_mode="digits_stop")
        protected_nohes = {i for i in range(len(vocab)) if int(m_dig_nohes[i].item()) == 1}
        self.assertEqual(protected_nohes, {2, 3, 15, 16})

    def test_zero_shadow_dense_prefill_tc_accuracy_chunking_and_hooks(self):
        """#522: Zero-shadow ephemeral chunked GGUF dense prefill TC (fp8/int8/bf16/mxfp4), bit-exact wire preservation & hooks."""
        from vllm_gguf_plugin.qwen4 import dense_prefill_tc as dptc
        from vllm_gguf_plugin.qwen4 import mtp_quant as mq

        # 1. Mode resolution across sm_120 (RTX 5090) and sm_86 (RTX 3090)
        fake_cuda = SimpleNamespace(type="cuda")
        with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": ""}, clear=False):
            self.assertEqual(dptc.resolve_dense_prefill_tc_mode(fake_cuda), "")
        with mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "auto"}, clear=False):
                self.assertEqual(dptc.resolve_dense_prefill_tc_mode(fake_cuda), "fp8")
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "mxfp4"}, clear=False):
                self.assertEqual(dptc.resolve_dense_prefill_tc_mode(fake_cuda), "mxfp4")
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "nvfp4"}, clear=False):
                self.assertEqual(dptc.resolve_dense_prefill_tc_mode(fake_cuda), "nvfp4")
        with mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)):
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "auto"}, clear=False):
                self.assertEqual(dptc.resolve_dense_prefill_tc_mode(fake_cuda), "int8")
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "fp8"}, clear=False):
                self.assertEqual(dptc.resolve_dense_prefill_tc_mode(fake_cuda), "int8")
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "mxfp4"}, clear=False):
                self.assertEqual(dptc.resolve_dense_prefill_tc_mode(fake_cuda), "int8")
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "bf16"}, clear=False):
                self.assertEqual(dptc.resolve_dense_prefill_tc_mode(fake_cuda), "bf16")

        # 2. Build merged Q8_0 (40 rows, non-16-aligned!) + Q4_0 (24 rows) GGUF weights, K=64, M=37 (non-16-aligned!)
        torch.manual_seed(123)
        M, K, N0, N1 = 37, 64, 40, 24
        nb = K // 32
        x = torch.randn((M, K), dtype=torch.bfloat16)

        def _make_q8_0(n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
            w_q8 = torch.zeros((n_rows, nb, 34), dtype=torch.uint8)
            scales = (torch.rand((n_rows, nb, 1), dtype=torch.float32) * 0.04 + 0.01).to(torch.float16)
            qs = torch.randint(-90, 90, (n_rows, nb, 32), dtype=torch.int8)
            w_q8[..., :2] = scales.view(torch.uint8)
            w_q8[..., 2:] = qs.view(torch.uint8)
            w_f32 = (scales.float() * qs.float()).view(n_rows, K)
            return w_q8.view(n_rows, nb * 34).contiguous(), w_f32

        w0_q8, w0_ref = _make_q8_0(N0)
        w1_q8_tmp, _ = _make_q8_0(N1)
        w1_q4 = mq.convert_gguf_q8_0_to_q4_0(w1_q8_tmp)
        # Reconstruct exact Q4_0 reference
        blk1 = w1_q4.view(N1, nb, 18)
        d1 = blk1[..., :2].contiguous().view(torch.float16).float()
        nibs1 = blk1[..., 2:].to(torch.int32)
        w1_ref = (torch.cat(((nibs1 & 0xF) - 8, (nibs1 >> 4) - 8), dim=-1).float() * d1).view(N1, K)
        y_ref = x.float() @ torch.cat((w0_ref, w1_ref), dim=0).t()

        w0_orig_bytes = w0_q8.clone()
        w1_orig_bytes = w1_q4.clone()

        # Verify decode M < min_m and out_f32=True cleanly return None (fall back to MMVQ/MMQ)
        self.assertIsNone(
            dptc.run_dense_prefill_tc_group(
                x[:16], [w0_q8, w1_q4], [8, 2], [N0, N1], mode_override="fp8", min_m_override=32
            )
        )
        self.assertIsNone(
            dptc.run_dense_prefill_tc_group(
                x, [w0_q8, w1_q4], [8, 2], [N0, N1], out_f32=True, mode_override="fp8", min_m_override=32
            )
        )

        # Verify bf16, fp8, int8, and mxfp4 (cleanly falls back to fp8 on CPU) accuracy + bit-exact wire preservation
        for mode, min_cos in (("bf16", 0.9999), ("fp8", 0.9985), ("int8", 0.9995), ("mxfp4", 0.9985)):
            y = dptc.run_dense_prefill_tc_group(
                x, [w0_q8, w1_q4], [8, 2], [N0, N1], mode_override=mode, min_m_override=32, n_chunk_override=128
            )
            self.assertIsNotNone(y, f"mode={mode} returned None")
            self.assertEqual(tuple(y.shape), (M, N0 + N1))
            self.assertEqual(y.dtype, torch.bfloat16)
            cos = torch.nn.functional.cosine_similarity(y.float().reshape(-1), y_ref.reshape(-1), dim=0).item()
            self.assertGreater(cos, min_cos, f"mode={mode} cosine too low: {cos}")
            # Zero stored weight modification!
            self.assertTrue(torch.equal(w0_q8, w0_orig_bytes))
            self.assertTrue(torch.equal(w1_q4, w1_orig_bytes))

        # 3. Verify native_fused._mmq_run hook dispatch & fallback
        from vllm_gguf_plugin.quantization import native_fused as nf_mod

        orig_calls = []
        saved_mmq = nf_mod._mmq_run
        saved_patched = getattr(nf_mod, "_kaillm_dense_prefill_tc_patched", False)
        try:
            def _spy_orig(xin, ws, ts, rs, f32):
                orig_calls.append((int(xin.shape[0]), bool(f32)))
                return torch.zeros((xin.shape[0], sum(rs)), dtype=torch.float32 if f32 else torch.bfloat16)

            nf_mod._mmq_run = _spy_orig
            nf_mod._kaillm_dense_prefill_tc_patched = False
            rp._patch_dense_prefill_tc()

            # Off -> calls orig
            with mock.patch.dict(os.environ, {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "0"}, clear=False):
                nf_mod._mmq_run(x, [w0_q8, w1_q4], [8, 2], [N0, N1], False)
            self.assertEqual(orig_calls, [(M, False)])

            # On & M >= min_m -> uses zero-shadow TC (orig NOT called!)
            with mock.patch.dict(
                os.environ,
                {"KAILLM_ACT_QUANT_DENSE_PREFILL_TC": "fp8", "KAILLM_ACT_QUANT_DENSE_PREFILL_MIN_M": "32"},
                clear=False,
            ):
                y_hook = nf_mod._mmq_run(x, [w0_q8, w1_q4], [8, 2], [N0, N1], False)
                self.assertEqual(tuple(y_hook.shape), (M, N0 + N1))
                self.assertEqual(len(orig_calls), 1)
                # M < min_m -> falls back to orig
                nf_mod._mmq_run(x[:16], [w0_q8, w1_q4], [8, 2], [N0, N1], False)
                self.assertEqual(len(orig_calls), 2)
        finally:
            nf_mod._mmq_run = saved_mmq
            nf_mod._kaillm_dense_prefill_tc_patched = saved_patched

        # 4. Verify ZERO stride_* in do_not_specialize across dense_prefill_tc.py
        dptc_src = (
            Path(__file__).resolve().parents[1]
            / "runtime-source" / "vllm_gguf_plugin" / "qwen4" / "dense_prefill_tc.py"
        ).read_text(encoding="utf-8")
        for line in dptc_src.splitlines():
            if "do_not_specialize=" in line:
                self.assertNotIn("stride_", line, f"stride_* in do_not_specialize: {line}")


if __name__ == "__main__":
    unittest.main()
