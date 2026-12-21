# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for the target-weight-untouched Phase 2B 10-level
`--trust-me-bro` ladder, CLI wiring, Dokidoki standalone MTP auto-fill,
compressed PM-KVQ auto-sizing, and `gguf_extension.load_cuda_toolchain` fix."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime-source"
for p in (str(RUNTIME), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from kaillm import cli, gguf_extension, trust_me_bro as tmb
from vllm_gguf_plugin import serve


def _gguf_str(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_qwen4_gguf(path: Path, *, pad_bytes: int = 0) -> None:
    entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _gguf_str("qwen4exp")),
        ("qwen4exp.block_count", 4, struct.pack("<I", 41)),
        ("qwen4exp.nextn_predict_layers", 4, struct.pack("<I", 1)),
        ("qwen4exp.full_attention_interval", 4, struct.pack("<I", 4)),
        ("qwen4exp.attention.head_count_kv", 4, struct.pack("<I", 2)),
        ("qwen4exp.attention.key_length", 4, struct.pack("<I", 256)),
        ("qwen4exp.attention.indexer.head_count_kv", 4, struct.pack("<I", 1)),
        ("qwen4exp.attention.indexer.key_length", 4, struct.pack("<I", 128)),
        ("qwen4exp.embedding_length", 4, struct.pack("<I", 2048)),
    ]
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
    for key, kind, payload in entries:
        buf += _gguf_str(key) + struct.pack("<I", kind) + payload
    path.write_bytes(bytes(buf))
    if pad_bytes > len(buf):
        os.truncate(path, pad_bytes)


class TrustMeBro10Tests(unittest.TestCase):
    def test_qwen4_all_11_levels_zero_target_weight_mod_and_zero_pruning(self):
        expected_kv = ["bf16", "k8v4", "k4v2", "k4v2", "tq25", "tq25", "tq25", "tq25", "tq25", "tq25", "tq25"]
        expected_edge = [None, None, "k8v4", "k8v4", "k4v2", "k4v2", None, None, None, None, None]
        expected_qsa = [2048, 1024, 768, 512, 384, 256, 256, 192, 160, 128, 128]
        expected_recent = [0, 128, 128, 128, 96, 96, 64, 64, 64, 64, 64]
        expected_topk = [8] * 11
        expected_lb = ["off"] + ["strong"] * 10
        expected_k = [3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 31]
        expected_qsa_grp = [None, None, "4", "8", "8", "16", "16", "16", "16", "24", "32"]
        expected_dense_tc = [None, None, "bf16", "auto", "auto", "auto", "auto", "auto", "auto", "auto", "auto"]
        expected_act = {
            ("itq", "12.0"): ["none", "i8_row", "i8_row", "i8_row", "mxfp4_row", "mxfp4_row", "mxfp4_row", "mxfp4_row", "mxfp4_row", "mxfp4_row", "mxfp4_row"],
            ("itq", "8.6"): ["none", "i8_row", "i8_row", "i8_row", "i8_row", "i4_row", "i4_row", "i4_row", "i4_row", "i4_row", "i4_row"],
            ("gguf", "12.0"): ["none", "i8_row", "i8_row", "i8_row", "mxfp4_row", "mxfp4_row", "mxfp4_row", "mxfp4_row", "mxfp4_row", "mxfp4_row", "mxfp4_row"],
            ("gguf", "8.6"): ["none", "i8_row", "i8_row", "i8_row", "i8_row", "i4_row", "i4_row", "i4_row", "i4_row", "i4_row", "i4_row"],
            ("humming", "12.0"): ["none", "fp8_moe", "fp8_moe", "fp8_all", "fp8_all", "fp8_all", "fp8_all", "fp8_all", "fp8_all", "fp8_all", "fp8_all"],
            ("humming", "8.6"): ["none", "i8_moe", "i8_moe", "i8_all", "i8_all", "i8_all", "i8_all", "i8_all", "i8_all", "i8_all", "i8_all"],
        }
        forbidden_target_keys = (
            "KAILLM_QWEN4_QSA_KV_DTYPE",
            "KAILLM_QWEN4_LMHEAD_QUANT",
            "KAILLM_T2_Q5_LM_HEAD",
            "KAILLM_ACT_QUANT_LMHEAD",
            "KAILLM_ACT_QUANT_DENSE",
            "KAILLM_QWEN4_SKIP_MOE_LAYERS",
            "KAILLM_QWEN4_SKIP_MOE_PREFILL",
            "KAILLM_QWEN4_MOE_BATCH_TOP_E",
            "KAILLM_QWEN4_MOE_PROB_THRESH",
            "KAILLM_QWEN4_MOE_CUM_PROB",
            "KAILLM_QWEN4_MOE_PRUNE_PREFILL",
            "KAILLM_QWEN4_SKIP_DECODE_LAYERS",
            "KAILLM_QWEN4_SKIP_LAYERS_PREFILL",
            "KAILLM_QWEN4_SKIP_GDN_LAYERS",
            "KAILLM_QWEN4_SKIP_QSA_LAYERS",
            "KAILLM_QWEN4_SKIP_PLE_ON_DECODE",
            "KAILLM_QWEN4_SKIP_PLE_PREFILL",
            "KAILLM_QWEN4_MTP_REPEAT_PENALTY",
            "KAILLM_ITQ_PREFILL_MIN_R",
            "KAILLM_QWEN4_QSA_PREFILL_WINDOW",
        )

        for fmt in ("itq", "gguf", "humming"):
            fam = {
                "architecture": "qwen4exp",
                "format": "humming" if fmt == "humming" else "gguf",
                "humming": fmt == "humming",
                "itq": fmt == "itq",
            }
            for cap in ("12.0", "8.6"):
                specs = tmb.all_levels(family=fam, capability=cap)
                self.assertEqual(len(specs), 11)
                self.assertEqual([s.activation_quant for s in specs], expected_act[(fmt, cap)])
                self.assertEqual([s.kv_mode for s in specs], expected_kv)
                self.assertEqual([s.environment.get("KAILLM_QWEN4_KV_EDGE_MODE") for s in specs], expected_edge)
                self.assertEqual([s.qsa_budget for s in specs], expected_qsa)
                self.assertEqual([s.kv_recent_tokens for s in specs], expected_recent)
                self.assertEqual([s.moe_topk for s in specs], expected_topk)
                self.assertEqual([s.spec_tokens for s in specs], expected_k)
                self.assertEqual([s.loop_breaker for s in specs], expected_lb)
                self.assertEqual([s.environment.get("KAILLM_QWEN4_QSA_PREFILL_GROUP") for s in specs], expected_qsa_grp)

                # Base (0) is strictly lossless!
                self.assertEqual(specs[0].spec_mode, "mtp_lossless")
                self.assertEqual(specs[0].environment.get("KAILLM_T2_LOSSY_SPEC"), "0")
                self.assertEqual(specs[0].environment.get("KAILLM_T2_LOSSY_ACCEPT_ALL"), "0")
                self.assertEqual(specs[0].activation_quant, "none")
                self.assertNotIn("KAILLM_ACT_QUANT_MTP", specs[0].environment)
                self.assertNotIn("KAILLM_GDN_SINGLE_SLOT", specs[0].environment)
                self.assertNotIn("KAILLM_QWEN4_QSA_PREFILL_MODE", specs[0].environment)

                # L1..L3: Bounded Critical-Token NonCrit ConfGate (`crit_gap=0.0` exact on critical tokens)
                expected_cm_13 = {1: "all", 2: "math_key_stop", 3: "math_key_stop"}
                expected_nc_13 = {1: "3.0", 2: "4.0", 3: "4.5"}
                for lvl in (1, 2, 3):
                    env = specs[lvl].environment
                    self.assertEqual(env.get("KAILLM_T2_LOSSY_SPEC"), "1")
                    self.assertEqual(env.get("KAILLM_T2_LOSSY_ACCEPT_ALL"), "0")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_CONF_GATE"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_DIRECT_SHORTLIST"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_NO_BI_GUARD"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_PROTECT_STOP"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_PROTECT_CRITICAL"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_PROTECT_HESITATION"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_CRIT_MODE"), expected_cm_13[lvl])
                    self.assertEqual(env.get("KAILLM_T2_SPEC_CRIT_GAP"), "0.0")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_EXACT_PERIOD"), "0")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_ACCEPT_NONCRIT"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_NONCRIT_GAP"), expected_nc_13[lvl])

                # L4..L10: Bounded math_key_stop -> math_stop -> digits_stop + NonCrit(5.0..11.0)!
                expected_cm_410 = {
                    4: "math_key_stop", 5: "math_stop", 6: "math_stop",
                    7: "digits_stop", 8: "digits_stop", 9: "digits_stop", 10: "digits_stop",
                }
                expected_cg = {4: "0.0", 5: "0.5", 6: "1.0", 7: "0.0", 8: "0.25", 9: "0.5", 10: "1.0"}
                expected_nc = {4: "5.0", 5: "6.5", 6: "7.5", 7: "8.0", 8: "8.8", 9: "9.5", 10: "11.0"}
                for lvl in range(4, 11):
                    env = specs[lvl].environment
                    self.assertEqual(env.get("KAILLM_T2_LOSSY_SPEC"), "1")
                    self.assertEqual(env.get("KAILLM_T2_LOSSY_ACCEPT_ALL"), "0")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_CONF_GATE"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_PROTECT_STOP"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_PROTECT_CRITICAL"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_PROTECT_HESITATION"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_CRIT_MODE"), expected_cm_410[lvl])
                    self.assertEqual(env.get("KAILLM_T2_SPEC_CRIT_GAP"), expected_cg[lvl])
                    self.assertEqual(env.get("KAILLM_T2_SPEC_ACCEPT_NONCRIT"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_NONCRIT_GAP"), expected_nc[lvl])
                    self.assertGreater(float(env["KAILLM_T2_SPEC_NONCRIT_GAP"]), 0.0)

                # HARD RULES (#375/#376/#533): ZERO target weight mod, ZERO persistent shadows,
                # ZERO pruning, FP32 GDN, QSA >= 128, KV_RECENT >= 64, KV_SINK=16, MTP-Turbo!
                for s in specs:
                    env = s.environment
                    for fk in forbidden_target_keys:
                        self.assertNotIn(fk, env, f"Forbidden target key {fk} in {fmt}/{cap}/L{s.level}")
                    self.assertEqual(env.get("KAILLM_ACT_QUANT_DENSE_FP8"), "off")
                    self.assertEqual(env.get("KAILLM_ACT_QUANT_DENSE_HADAMARD"), "0")
                    self.assertEqual(env.get("KAILLM_QWEN4_MOE_TOPK"), "8")
                    self.assertEqual(env.get("KAILLM_T2_Q4_DENSE"), "0")
                    self.assertEqual(env.get("KAILLM_T2_Q4_LMHEAD"), "0")
                    self.assertEqual(env.get("KAILLM_T2_I8_MOE"), "0")
                    self.assertEqual(env.get("KAILLM_T2_FP8_MOE"), "0")
                    self.assertEqual(s.mamba_cache_dtype, "auto")
                    self.assertEqual(s.mamba_ssm_cache_dtype, "auto")
                    self.assertEqual(s.legacy_tmb_level, 0)
                    self.assertEqual(s.vllm_kv_cache_dtype, "auto")
                    self.assertGreaterEqual(int(env.get("KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M", "0")), 16)
                    self.assertGreaterEqual(s.qsa_budget, 128)
                    exp_tc = None if fmt == "humming" else expected_dense_tc[s.level]
                    self.assertEqual(env.get("KAILLM_ACT_QUANT_DENSE_PREFILL_TC"), exp_tc)
                    if exp_tc is not None:
                        self.assertEqual(env.get("KAILLM_ACT_QUANT_DENSE_PREFILL_MIN_M"), "256")
                    self.assertNotEqual(env.get("KAILLM_QWEN4_QSA_PREFILL_MODE"), "window")

                for lvl in range(1, 11):
                    env = specs[lvl].environment
                    self.assertEqual(env.get("KAILLM_GDN_SINGLE_SLOT"), "1")
                    self.assertEqual(env.get("KAILLM_QWEN4_KV_SINK_TOKENS"), "16")
                    self.assertGreaterEqual(int(env["KAILLM_QWEN4_KV_RECENT_TOKENS"]), 64)
                    self.assertEqual(env.get("KAILLM_QWEN4_QSA_FRESH_BF16_PREFILL"), "1")
                    self.assertEqual(env.get("KAILLM_QWEN4_INDEXER_KV_DTYPE"), "fp8")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_MOE_TOPK"), "8")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_DENSE_MODE"), "u4")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_WAIT_PENALTY"), "2.5")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_INDEX_SHARE"), "1")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_FUSED_LOOP"), "1")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_FUSED_Q4_MOE"), "1")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_FUSED_SAMPLE"), "1")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_QSA_BUDGET"), str(specs[lvl].qsa_budget))
                    if fmt == "itq":
                        self.assertEqual(env.get("KAILLM_ITQ_FUSED_COMBINE"), "1")
                    else:
                        self.assertNotIn("KAILLM_ITQ_FUSED_COMBINE", env)
                    if lvl == 1:
                        self.assertNotIn("KAILLM_QWEN4_QSA_PREFILL_MODE", env)
                    else:
                        self.assertEqual(env.get("KAILLM_QWEN4_QSA_PREFILL_MODE"), "grouped_topk")
                        self.assertEqual(env.get("KAILLM_QWEN4_QSA_PREFILL_EXACT_TAIL"), "64")
                        self.assertEqual(env.get("KAILLM_QWEN4_QSA_PREFILL_BUDGET"), str(specs[lvl].qsa_budget))

    def test_draft_quant_toggle_disables_all_draft_weight_quant_cleanly(self):
        fam = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": True}
        with mock.patch.object(tmb, "_ALLOW_DRAFT_QUANT", False):
            for lvl in range(1, 11):
                s = tmb.resolve_trust_me_bro(lvl, family=fam, capability="12.0")
                self.assertEqual(s.environment.get("KAILLM_ACT_QUANT_MTP"), "off")
                self.assertEqual(s.environment.get("KAILLM_ACT_QUANT_MTP_MOE"), "0")
                self.assertNotIn("KAILLM_QWEN4_MTP_MOE_QUANT", s.environment)
                self.assertNotIn("KAILLM_QWEN4_MTP_DENSE_MODE", s.environment)
                self.assertNotIn("KAILLM_QWEN4_MTP_LMHEAD_QUANT", s.environment)
                self.assertNotIn("KAILLM_QWEN4_MTP_LMHEAD_SHORTLIST", s.environment)

    def test_exact_kv_memory_factors_match_kv_kernel_contract(self):
        # Verify exact bytes from kv-kernel-dev contract (#21): (2*b_per_head + 320) / 2368
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("bf16"), 1.0, places=4)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("fp8", capability="12.0"), 1344 / 2368, places=3)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("fp8", capability="8.6"), 1376 / 2368, places=3)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("k8v4"), 1120 / 2368, places=3)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("tq4"), 864 / 2368, places=3)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("tq35"), 800 / 2368, places=3)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("tq3"), 736 / 2368, places=3)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("k4v2"), 736 / 2368, places=3)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("tq25"), 672 / 2368, places=3)
        # Layer-adaptive PM-KVQ (8/10 tq25 + 2/10 k4v2 -> 182.4 B/head -> 0.2892)
        self.assertAlmostEqual(tmb.estimate_qwen4_kv_factor("tq25", edge_mode="k4v2"), (2 * 182.4 + 320) / 2368, places=4)
        # Alias k3v2 -> tq25
        self.assertEqual(tmb.normalize_kv_mode("k3v2"), "tq25")

    def test_inkling_backward_compatibility(self):
        fam = {"architecture": "inkling2_loop", "format": "gguf", "itq": True}
        self.assertEqual(tmb.resolve_trust_me_bro(0, family=fam).legacy_tmb_level, 0)
        self.assertEqual(tmb.resolve_trust_me_bro(1, family=fam).legacy_tmb_level, 1)
        self.assertEqual(tmb.resolve_trust_me_bro(2, family=fam).legacy_tmb_level, 2)
        self.assertEqual(tmb.resolve_trust_me_bro(3, family=fam).legacy_tmb_level, 3)
        self.assertEqual(tmb.resolve_trust_me_bro(10, family=fam).legacy_tmb_level, 3)

    def test_serve_prepare_command_all_levels_qwen4_5090_and_3090(self):
        chima = {"architecture": "qwen4exp", "format": "gguf", "humming": False, "itq": True, "speculation": "mtp", "mtp_layers": 1}
        p = serve.parser()

        for cap, arch_env in (("12.0", "sm120"), ("8.6", "sm86")):
            selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": arch_env}, "conditional_adapter": None}
            for lvl in range(0, 11):
                argv = serve._normalize_argv([
                    "chima.gguf", "--trust-me-bro", str(lvl), "--compute-capability", cap, "--dry-run"
                ])
                args = p.parse_args(argv)
                prep = serve.prepare_command(args, selected, family=chima)
                self.assertEqual(prep["trust_me_bro_level"], lvl)
                self.assertEqual(prep["command"][prep["command"].index("--kv-cache-dtype") + 1], "auto")
                self.assertEqual(prep["mamba_cache_dtype"], "auto")
                self.assertEqual(prep["command"][prep["command"].index("--mamba-cache-dtype") + 1], "auto")
                self.assertNotIn("--mamba-ssm-cache-dtype", prep["command"])
                self.assertNotIn("KAILLM_TRUST_ME_BRO", prep["environment"])
                self.assertNotIn("KAILLM_QWEN4_LMHEAD_QUANT", prep["environment"])
                self.assertEqual(prep["moe_topk"], 8)
                self.assertEqual(prep["speculative_method"], "mtp")
                if lvl == 0:
                    self.assertEqual(prep["num_speculative_tokens"], 3)
                    self.assertEqual(prep["activation_quant"], "none")
                    self.assertEqual(prep["qwen4_kv_mode"], "bf16")
                    self.assertEqual(prep["loop_breaker"], "off")
                    self.assertNotIn("KAILLM_ACT_QUANT_DENSE", prep["environment"])
                elif lvl == 1:
                    self.assertEqual(prep["num_speculative_tokens"], 4)
                    self.assertEqual(prep["qwen4_kv_mode"], "k8v4")
                    self.assertEqual(prep["loop_breaker"], "hmm3:2.5")
                    self.assertEqual(prep["environment"]["KAILLM_GDN_SINGLE_SLOT"], "1")
                elif lvl == 3:
                    self.assertEqual(prep["num_speculative_tokens"], 8)
                    self.assertEqual(prep["qwen4_kv_mode"], "k4v2")
                    self.assertEqual(prep["environment"]["KAILLM_QWEN4_KV_EDGE_MODE"], "k8v4")
                    self.assertNotIn("KAILLM_ACT_QUANT_DENSE", prep["environment"])
                    self.assertEqual(prep["environment"]["KAILLM_ACT_QUANT_DENSE_PREFILL_TC"], "auto")
                    self.assertEqual(prep["environment"]["KAILLM_QWEN4_QSA_PREFILL_MODE"], "grouped_topk")
                    self.assertEqual(prep["environment"]["KAILLM_QWEN4_QSA_PREFILL_GROUP"], "8")
                    self.assertEqual(prep["loop_breaker"], "hmm3:2.5")
                elif lvl == 10:
                    self.assertEqual(prep["num_speculative_tokens"], 31)
                    self.assertEqual(prep["loop_breaker"], "hmm3:2.5")
                    self.assertEqual(prep["moe_topk"], 8)
                    self.assertEqual(prep["qsa_budget"], 128)
                    self.assertEqual(prep["activation_quant"], "mxfp4_row" if cap == "12.0" else "int4_row")
                    self.assertEqual(prep["environment"]["KAILLM_QWEN4_QSA_PREFILL_MODE"], "grouped_topk")
                    self.assertEqual(prep["environment"]["KAILLM_QWEN4_QSA_PREFILL_GROUP"], "32")
                    self.assertEqual(prep["environment"]["KAILLM_T2_SPEC_CRIT_MODE"], "digits_stop")
                    self.assertNotIn("KAILLM_QWEN4_SKIP_DECODE_LAYERS", prep["environment"])
                    self.assertNotIn("KAILLM_QWEN4_SKIP_PLE_ON_DECODE", prep["environment"])

            # Optional Ref (No-MTP baseline) via `--trust-me-bro 0 --spec-tokens 0`
            ref_argv = serve._normalize_argv([
                "chima.gguf", "--trust-me-bro", "0", "--spec-tokens", "0", "--compute-capability", cap, "--dry-run"
            ])
            prep_ref = serve.prepare_command(p.parse_args(ref_argv), selected, family=chima)
            self.assertEqual(prep_ref["num_speculative_tokens"], 0)
            self.assertIsNone(prep_ref["speculative_method"])

    def test_serve_dokidoki_standalone_mtp_autofill_and_kv_override(self):
        doki = {"architecture": "qwen4exp", "format": "humming", "humming": True, "itq": False, "speculation": "none", "mtp_layers": 0}
        p = serve.parser()
        selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}, "conditional_adapter": None}
        ext_spec = json.dumps({"method": "mtp", "model": "/models/qwen4-mtp-draft-1207"})

        args_b0 = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "0", "--speculative-config", ext_spec, "--compute-capability", "12.0", "--dry-run"
        ]))
        prep_b0 = serve.prepare_command(args_b0, selected, family=doki)
        self.assertEqual(prep_b0["speculative_method"], "mtp")
        self.assertEqual(prep_b0["num_speculative_tokens"], 3)

        args_l6 = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "6", "--speculative-config", ext_spec, "--compute-capability", "12.0", "--dry-run"
        ]))
        prep_l6 = serve.prepare_command(args_l6, selected, family=doki)
        self.assertEqual(prep_l6["speculative_method"], "mtp")
        self.assertEqual(prep_l6["num_speculative_tokens"], 14)
        self.assertNotIn("KAILLM_ACT_QUANT_DENSE", prep_l6["environment"])
        self.assertNotIn("KAILLM_ACT_QUANT_DENSE_PREFILL_TC", prep_l6["environment"])

        args_ref = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "0", "--speculative-config", ext_spec, "--spec-tokens", "0",
            "--compute-capability", "12.0", "--dry-run"
        ]))
        prep_ref = serve.prepare_command(args_ref, selected, family=doki)
        self.assertIsNone(prep_ref["speculative_method"])
        self.assertEqual(prep_ref["num_speculative_tokens"], 0)

        args_kv = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "3", "--kv-cache-dtype", "tq4", "--compute-capability", "12.0", "--dry-run"
        ]))
        prep_kv = serve.prepare_command(args_kv, selected, family=doki)
        self.assertEqual(prep_kv["qwen4_kv_mode"], "tq4")
        self.assertEqual(prep_kv["environment"]["KAILLM_QWEN4_KV_MODE"], "tq4")
        self.assertNotIn("KAILLM_QWEN4_KV_EDGE_MODE", prep_kv["environment"])
        self.assertEqual(prep_kv["command"][prep_kv["command"].index("--kv-cache-dtype") + 1], "auto")

        args_l2 = p.parse_args(serve._normalize_argv(["doki_dir", "--trust-me-bro", "2", "--compute-capability", "12.0", "--dry-run"]))
        prep_default = serve.prepare_command(args_l2, selected, family=doki)
        self.assertIsNone(prep_default["speculative_method"])
        with mock.patch.dict(os.environ, {"KAILLM_QWEN4_NGRAM_FALLBACK": "1"}):
            prep_ng = serve.prepare_command(args_l2, selected, family=doki)
            self.assertEqual(prep_ng["speculative_method"], "ngram")
            self.assertEqual(prep_ng["num_speculative_tokens"], 4)

    def test_cli_auto_kv_scales_for_qwen4_compressed_tmb_levels_and_base_mtp_scratch(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "qwen4_heavy.gguf"
            _write_qwen4_gguf(model, pad_bytes=int(16.5 * 2**30))
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 24300, "name": "RTX 3090"}
            payload = ROOT / "runtime-source"

            def _prep(argv):
                norm = cli._normalize_cli_argv(argv)
                args, fwd = cli.parser().parse_known_args(norm)
                with mock.patch.object(cli, "payload_root", return_value=payload), \
                     mock.patch.object(cli, "query_gpu", return_value=gpu_3090), \
                     mock.patch.object(cli, "check_host_compiler", return_value=None):
                    return cli.prepare_serve(args, fwd)

            with self.assertRaises(ValueError):
                _prep(["serve", str(model), "--max-model-len", "73728", "--trust-me-bro", "0"])

            def _est_kv(argv, gpu_info=gpu_3090):
                norm = cli._normalize_cli_argv(argv)
                args, fwd = cli.parser().parse_known_args(norm)
                cap = gpu_info["compute_capability"]
                base_kv = (2 if cap in ("7.5", "8.6") else 4) * 2**30
                est, _ = cli._auto_kv_cache_bytes(
                    args.model, args.max_model_len, gpu_info, 1, fwd, base_kv,
                    trust_me_bro=getattr(args, "trust_me_bro", None), capability=cap,
                )
                return est

            cmd_l5, _ = _prep(["serve", str(model), "--max-model-len", "73728", "--trust-me-bro", "5"])
            self.assertIn("--trust-me-bro", cmd_l5)
            self.assertEqual(cmd_l5[cmd_l5.index("--trust-me-bro") + 1], "5")
            self.assertNotIn("--kv-cache-memory-bytes", cmd_l5)
            self.assertEqual(cmd_l5[cmd_l5.index("--gpu-memory-utilization") + 1], "0.90")
            kv_l5 = _est_kv(["serve", str(model), "--max-model-len", "73728", "--trust-me-bro", "5"])
            self.assertGreaterEqual(kv_l5, 1 * 2**30)

            light = Path(tmp) / "qwen4_light.gguf"
            _write_qwen4_gguf(light, pad_bytes=int(12.5 * 2**30))
            cmd_base, _ = _prep(["serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "0"])
            kv_base = _est_kv(["serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "0"])
            kv_ref = _est_kv(["serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "0", "--spec-tokens", "0"])
            self.assertGreater(kv_ref - kv_base, 1024 * 2**20)
            # Base (level 0) should not force --max-num-batched-tokens 8192; L1..L10 should!
            self.assertNotIn("--max-num-batched-tokens", cmd_base)
            self.assertIn("--max-num-batched-tokens", cmd_l5)
            self.assertEqual(cmd_l5[cmd_l5.index("--max-num-batched-tokens") + 1], "8192")
            # Explicit user override must be preserved.
            cmd_l5_custom, _ = _prep(["serve", str(model), "--max-model-len", "73728", "--trust-me-bro", "5", "--max-num-batched-tokens", "4096"])
            self.assertEqual(cmd_l5_custom[cmd_l5_custom.index("--max-num-batched-tokens") + 1], "4096")

            # Verify 32 GiB RTX 5090 reserves full 1792 MiB MTP scratch (prevents CUDACachingAllocator stalls)
            gpu_5090 = {"compute_capability": "12.0", "total_memory_MiB": 32607, "free_memory_MiB": 32100, "name": "RTX 5090"}
            with mock.patch.object(cli, "payload_root", return_value=payload), \
                 mock.patch.object(cli, "query_gpu", return_value=gpu_5090), \
                 mock.patch.object(cli, "check_host_compiler", return_value=None):
                a_m, f_m = cli.parser().parse_known_args(cli._normalize_cli_argv([
                    "serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "1"
                ]))
                cmd_5090_mtp, _ = cli.prepare_serve(a_m, f_m)
            kv_5090_mtp = _est_kv(["serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "1"], gpu_5090)
            kv_5090_ref = _est_kv(["serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "1", "--spec-tokens", "0"], gpu_5090)
            self.assertGreaterEqual(kv_5090_ref - kv_5090_mtp, 1600 * 2**20)
            self.assertEqual(cmd_5090_mtp[cmd_5090_mtp.index("--max-num-batched-tokens") + 1], "8192")

    def test_bare_trust_me_bro_cli_normalization(self):
        norm = cli._normalize_cli_argv(["serve", "model.gguf", "--trust-me-bro", "--port", "9000"])
        args, _fwd = cli.parser().parse_known_args(norm)
        self.assertEqual(args.trust_me_bro, 1)
        self.assertEqual(args.port, 9000)

        norm0 = cli._normalize_cli_argv(["serve", "model.gguf", "--trust-me-bro", "0"])
        args0, _ = cli.parser().parse_known_args(norm0)
        self.assertEqual(args0.trust_me_bro, 0)

        norm10 = cli._normalize_cli_argv(["serve", "model.gguf", "--trust-me-bro", "10"])
        args10, _ = cli.parser().parse_known_args(norm10)
        self.assertEqual(args10.trust_me_bro, 10)

    def test_gguf_extension_load_cuda_toolchain_handles_relative_import(self):
        mod = gguf_extension.load_cuda_toolchain(RUNTIME)
        self.assertTrue(hasattr(mod, "select_cuda_headers"))
        self.assertTrue(hasattr(mod, "compile_probe"))

    def test_yaqa_residual_epilogue_mma_sha_matches_yaqa_mma_file(self):
        import hashlib
        from vllm_gguf_plugin.quantization import yaqa_raw_factor_post as yrfp
        from vllm_gguf_plugin.quantization import yaqa_residual_epilogue as yre

        qdir = RUNTIME / "vllm_gguf_plugin/quantization"
        actual = hashlib.sha256((qdir / "yaqa_mma.py").read_bytes()).hexdigest()
        self.assertEqual(yre.MMA_SHA, actual)
        for fname, expected in yrfp.POST_PINS.items():
            self.assertEqual(expected, hashlib.sha256((qdir / fname).read_bytes()).hexdigest())

    def test_ladder_markdown_renders_base_and_all_10_levels_one_value_per_cell(self):
        fam = {"architecture": "qwen4exp", "format": "gguf", "itq": True}
        md = tmb.format_ladder_markdown(family=fam, capability="12.0")
        self.assertIn("| Base |", md)
        for lvl in range(1, 11):
            self.assertIn(f"| L{lvl} |", md)
        self.assertIn("| Spec Tokens |", md)
        self.assertNotIn("(K=", md)
        for line in md.splitlines():
            if line.startswith("|") and line.endswith("|"):
                ncols = len([c for c in line.strip("|").split("|")])
                self.assertLessEqual(ncols, 8, f"Table row exceeds 8 columns ({ncols}): {line}")

    def test_serve_prepends_cu13_nvrtc_and_high_k_exact_cudagraphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_dir = Path(tmp) / "site-packages"
            cu13_lib = site_dir / "nvidia" / "cu13" / "lib64"
            cu13_lib.mkdir(parents=True)
            env = {"LD_LIBRARY_PATH": "/usr/local/cuda/lib64"}
            serve._prepend_nvrtc_lib_dirs(env, extra_site_roots=[site_dir])
            parts = env["LD_LIBRARY_PATH"].split(":")
            self.assertEqual(parts[0], str(cu13_lib.resolve()))
            self.assertEqual(parts[-1], "/usr/local/cuda/lib64")
            serve._prepend_nvrtc_lib_dirs(env, extra_site_roots=[site_dir])
            self.assertEqual(env["LD_LIBRARY_PATH"].split(":").count(str(cu13_lib.resolve())), 1)

        fam = {
            "architecture": "qwen4exp", "format": "gguf", "itq": True,
            "mtp_layers": 1, "speculation": "mtp", "cudagraph_mode": "FULL_DECODE_ONLY",
            "environment": {},
        }
        selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}, "conditional_adapter": None}
        args = serve.parser().parse_args([
            "/tmp/fake.gguf", "--max-model-len", "73728", "--max-num-seqs", "8",
            "--spec-tokens", "31", "--compute-capability", "12.0",
        ])
        prep = serve.prepare_command(args, selected, family=fam)
        caps = prep["capture_sizes"]
        self.assertEqual(caps, [1, 2, 3, 4, 5, 6, 7, 8, 32, 64, 96, 128, 160, 192, 224, 256])

    def test_multi_speculator_dflash_and_ngram_gpu_plumbing_and_vram_accounting(self):
        doki = {"architecture": "qwen4exp", "format": "humming", "humming": True, "itq": False, "speculation": "none", "mtp_layers": 0}
        p = serve.parser()
        selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}, "conditional_adapter": None}

        # 1. --dflash builds multi-batch DFlash2 speculative config, defaults to optimal 1-block K<=7
        #    (unless explicit --spec-tokens or KAILLM_DFLASH_CASCADE_BLOCKS is set), forces
        #    DIRECT_SHORTLIST=0, and applies DFlash2 u4 lm_head shortlist (32k L1..L3, 16k L4..L10)
        args_df = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "3", "--dflash", tmb.DFLASH2_DEFAULT_MODEL,
            "--max-num-seqs", "8", "--compute-capability", "12.0", "--dry-run",
        ]))
        prep_df = serve.prepare_command(args_df, selected, family=doki)
        self.assertEqual(prep_df["speculative_method"], "dflash")
        self.assertEqual(prep_df["speculative_model"], tmb.DFLASH2_DEFAULT_MODEL)
        self.assertEqual(prep_df["num_speculative_tokens"], 7)
        self.assertEqual(prep_df["environment"]["KAILLM_T2_SPEC_DIRECT_SHORTLIST"], "0")
        self.assertEqual(prep_df["environment"]["KAILLM_QWEN4_DFLASH_LMHEAD_QUANT"], "u4")
        self.assertEqual(prep_df["environment"]["KAILLM_DFLASH_LMHEAD_QUANT"], "u4")
        self.assertEqual(prep_df["environment"]["KAILLM_QWEN4_DFLASH_LMHEAD_SHORTLIST"], "32768")
        self.assertEqual(prep_df["environment"]["KAILLM_DFLASH_LMHEAD_SHORTLIST"], "32768")
        self.assertEqual(prep_df["environment"]["KAILLM_DFLASH_WAIT_PENALTY"], "2.5")

        args_df6 = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "6", "--dflash", tmb.DFLASH2_DEFAULT_MODEL,
            "--max-num-seqs", "8", "--compute-capability", "8.6", "--dry-run",
        ]))
        prep_df6 = serve.prepare_command(args_df6, {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm86"}, "conditional_adapter": None}, family=doki)
        self.assertEqual(prep_df6["activation_quant"], "i8_all")
        self.assertEqual(prep_df6["num_speculative_tokens"], 7)
        self.assertEqual(prep_df6["environment"]["KAILLM_T2_SPEC_DIRECT_SHORTLIST"], "0")
        self.assertEqual(prep_df6["environment"]["KAILLM_QWEN4_DFLASH_LMHEAD_SHORTLIST"], "16384")
        self.assertEqual(prep_df6["environment"]["KAILLM_DFLASH_LMHEAD_SHORTLIST"], "16384")

        # Explicit --spec-tokens 21 still works for cascaded multi-block DFlash2
        args_df_cas = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "10", "--dflash", tmb.DFLASH2_DEFAULT_MODEL,
            "--spec-tokens", "21", "--max-num-seqs", "8", "--compute-capability", "12.0", "--dry-run",
        ]))
        prep_df_cas = serve.prepare_command(args_df_cas, selected, family=doki)
        self.assertEqual(prep_df_cas["num_speculative_tokens"], 21)

        # 2. --spec-method ngram_gpu builds 0-VRAM GPU prompt-lookup spec config
        args_ng = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "1", "--spec-method", "ngram_gpu",
            "--compute-capability", "12.0", "--dry-run",
        ]))
        prep_ng = serve.prepare_command(args_ng, selected, family=doki)
        self.assertEqual(prep_ng["speculative_method"], "ngram_gpu")
        self.assertEqual(prep_ng["num_speculative_tokens"], 4)
        self.assertEqual(prep_ng["environment"]["KAILLM_T2_SPEC_DIRECT_SHORTLIST"], "0")

        # 3. cli.py VRAM accounting: DFlash2-W4A16 & ngram_gpu free VRAM vs MTP on 24 GB RTX 3090
        with tempfile.TemporaryDirectory() as tmp:
            chima = Path(tmp) / "chima.gguf"
            _write_qwen4_gguf(chima, pad_bytes=int(13.0 * 2**30))
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 24300, "name": "RTX 3090"}
            payload = ROOT / "runtime-source"

            def _kv_bytes(argv):
                norm = cli._normalize_cli_argv(argv)
                args, fwd = cli.parser().parse_known_args(norm)
                est, _ = cli._auto_kv_cache_bytes(
                    args.model, args.max_model_len, gpu_3090, 1, fwd, 2 * 2**30,
                    trust_me_bro=getattr(args, "trust_me_bro", None), capability="8.6",
                )
                return est

            kv_mtp = _kv_bytes(["serve", str(chima), "--max-model-len", "73728", "--trust-me-bro", "1"])
            kv_df_w4 = _kv_bytes(["serve", str(chima), "--max-model-len", "73728", "--trust-me-bro", "1", "--dflash", tmb.DFLASH2_DEFAULT_MODEL])
            kv_df_bf16 = _kv_bytes(["serve", str(chima), "--max-model-len", "73728", "--trust-me-bro", "1", "--dflash", tmb.DFLASH2_BF16_MODEL])
            kv_ngram = _kv_bytes(["serve", str(chima), "--max-model-len", "73728", "--trust-me-bro", "1", "--spec-method", "ngram_gpu"])
            # W4A16 DFlash2 leaves >400 MiB more KV than BF16 DFlash2 & >400 MiB more than MTP scratch;
            # 0-VRAM ngram_gpu leaves strictly most KV!
            self.assertGreater(kv_ngram, kv_df_w4)
            self.assertGreater(kv_df_w4, kv_df_bf16)
            self.assertGreater(kv_df_w4, kv_mtp)


if __name__ == "__main__":
    unittest.main()
