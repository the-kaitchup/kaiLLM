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
    def test_qwen4_all_11_levels_zero_target_weight_requant(self):
        expected_kv = ["bf16", "k8v4", "k4v2", "tq25", "tq25", "tq25", "tq25", "tq25", "tq25", "tq25", "tq25"]
        expected_edge = [None, None, "k8v4", "k4v2", "k4v2", None, None, None, None, None, None]
        expected_qsa = [2048, 1024, 512, 256, 256, 256, 192, 192, 128, 128, 64]
        expected_topk = [8, 8, 6, 5, 3, 3, 2, 2, 2, 2, 1]
        expected_k = [3, 5, 6, 8, 10, 12, 15, 17, 20, 23, 31]
        expected_lb = ["off", "off", "strong", "strong", "strong", "strong", "strong", "strong", "strong", "strong", "strong"]
        expected_skip = [None, None, None, None, "keep:30", "keep:24", "keep:18", "keep:12", "keep:9", "keep:6", "keep:4"]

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
                self.assertEqual([s.kv_mode for s in specs], expected_kv)
                self.assertEqual([s.environment.get("KAILLM_QWEN4_KV_EDGE_MODE") for s in specs], expected_edge)
                self.assertEqual([s.qsa_budget for s in specs], expected_qsa)
                self.assertEqual([s.moe_topk for s in specs], expected_topk)
                self.assertEqual([s.spec_tokens for s in specs], expected_k)
                self.assertEqual([s.loop_breaker for s in specs], expected_lb)
                self.assertEqual([s.environment.get("KAILLM_QWEN4_SKIP_DECODE_LAYERS") for s in specs], expected_skip)

                # Base (0) and L1 (1) are strictly LOSSLESS verification!
                for lvl in (0, 1):
                    self.assertEqual(specs[lvl].spec_mode, "mtp_lossless")
                    self.assertEqual(specs[lvl].environment.get("KAILLM_T2_LOSSY_SPEC"), "0")
                    self.assertEqual(specs[lvl].environment.get("KAILLM_T2_LOSSY_ACCEPT_ALL"), "0")
                self.assertEqual(specs[0].activation_quant, "none")
                self.assertNotIn("KAILLM_ACT_QUANT_MTP", specs[0].environment)

                # L2..L3: Full-40L Confidence-Gated Direct-Shortlist with exact_period > 0 + Fix A/B stop/wait guards
                for lvl in (2, 3):
                    env = specs[lvl].environment
                    self.assertEqual(env.get("KAILLM_T2_LOSSY_SPEC"), "1")
                    self.assertEqual(env.get("KAILLM_T2_LOSSY_ACCEPT_ALL"), "0")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_CONF_GATE"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_DIRECT_SHORTLIST"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_NO_BI_GUARD"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_PROTECT_STOP"), "1")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_WAIT_PENALTY"), "1.5")
                    self.assertGreater(int(env.get("KAILLM_T2_SPEC_EXACT_PERIOD", "0")), 0)

                # L4..L10: Progressive depth-skipped Trust-Draft + Fix A/B stop/wait guards
                for lvl in range(4, 11):
                    env = specs[lvl].environment
                    self.assertEqual(env.get("KAILLM_T2_LOSSY_SPEC"), "1")
                    self.assertEqual(env.get("KAILLM_T2_LOSSY_ACCEPT_ALL"), "1")
                    self.assertEqual(env.get("KAILLM_T2_SPEC_PROTECT_STOP"), "1")
                    self.assertEqual(env.get("KAILLM_QWEN4_MTP_WAIT_PENALTY"), "1.8")
                for lvl in (9, 10):
                    self.assertEqual(specs[lvl].environment.get("KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES"), "1")
                self.assertEqual(specs[10].environment.get("KAILLM_QWEN4_SKIP_PLE_ON_DECODE"), "1")

                # HARD RULE: ZERO target checkpoint weight re-quantization across ALL 11 levels!
                for s in specs:
                    self.assertNotIn("KAILLM_QWEN4_LMHEAD_QUANT", s.environment)
                    self.assertNotIn("KAILLM_T2_Q5_LM_HEAD", s.environment)
                    self.assertNotIn("KAILLM_ACT_QUANT_DENSE", s.environment)
                    self.assertEqual(s.environment.get("KAILLM_T2_Q4_DENSE"), "0")
                    self.assertEqual(s.environment.get("KAILLM_T2_Q4_LMHEAD"), "0")
                    self.assertEqual(s.environment.get("KAILLM_T2_I8_MOE"), "0")
                    self.assertEqual(s.environment.get("KAILLM_T2_FP8_MOE"), "0")
                    # FP32 FlashInfer GDN everywhere, legacy_tmb_level=0 everywhere, vLLM auto KV everywhere
                    self.assertEqual(s.mamba_cache_dtype, "auto")
                    self.assertEqual(s.mamba_ssm_cache_dtype, "auto")
                    self.assertEqual(s.legacy_tmb_level, 0)
                    self.assertEqual(s.vllm_kv_cache_dtype, "auto")
                    self.assertGreaterEqual(int(s.environment.get("KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M", "0")), 16)
                    self.assertNotIn("KAILLM_QWEN4_SKIP_GDN_LAYERS", s.environment)

                for lvl in range(1, 11):
                    self.assertEqual(specs[lvl].environment.get("KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS"), "512")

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
                self.assertNotIn("KAILLM_ACT_QUANT_DENSE", prep["environment"])
                self.assertEqual(prep["speculative_method"], "mtp")
                if lvl == 0:
                    self.assertEqual(prep["num_speculative_tokens"], 3)
                    self.assertEqual(prep["activation_quant"], "none")
                    self.assertEqual(prep["qwen4_kv_mode"], "bf16")
                    self.assertEqual(prep["loop_breaker"], "off")
                elif lvl == 1:
                    self.assertEqual(prep["num_speculative_tokens"], 5)
                    self.assertEqual(prep["qwen4_kv_mode"], "k8v4")
                    self.assertEqual(prep["loop_breaker"], "off")
                elif lvl == 3:
                    self.assertEqual(prep["num_speculative_tokens"], 8)
                    self.assertEqual(prep["qwen4_kv_mode"], "tq25")
                    self.assertEqual(prep["environment"]["KAILLM_QWEN4_KV_EDGE_MODE"], "k4v2")
                    self.assertEqual(prep["loop_breaker"], "hmm3:2.5")
                elif lvl == 10:
                    self.assertEqual(prep["num_speculative_tokens"], 31)
                    self.assertEqual(prep["loop_breaker"], "hmm3:2.5")
                    self.assertEqual(prep["moe_topk"], 1)
                    self.assertEqual(prep["qsa_budget"], 64)
                    self.assertEqual(prep["environment"]["KAILLM_QWEN4_SKIP_DECODE_LAYERS"], "keep:4")
                    self.assertEqual(prep["environment"]["KAILLM_QWEN4_SKIP_PLE_ON_DECODE"], "1")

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
        self.assertEqual(prep_l6["num_speculative_tokens"], 15)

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

            cmd_l5, _ = _prep(["serve", str(model), "--max-model-len", "73728", "--trust-me-bro", "5"])
            self.assertIn("--trust-me-bro", cmd_l5)
            self.assertEqual(cmd_l5[cmd_l5.index("--trust-me-bro") + 1], "5")
            kv_l5 = int(cmd_l5[cmd_l5.index("--kv-cache-memory-bytes") + 1])
            self.assertGreaterEqual(kv_l5, 1 * 2**30)

            light = Path(tmp) / "qwen4_light.gguf"
            _write_qwen4_gguf(light, pad_bytes=int(12.5 * 2**30))
            cmd_base, _ = _prep(["serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "0"])
            cmd_ref, _ = _prep(["serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "0", "--spec-tokens", "0"])
            kv_base = int(cmd_base[cmd_base.index("--kv-cache-memory-bytes") + 1])
            kv_ref = int(cmd_ref[cmd_ref.index("--kv-cache-memory-bytes") + 1])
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
                a_r, f_r = cli.parser().parse_known_args(cli._normalize_cli_argv([
                    "serve", str(light), "--max-model-len", "73728", "--trust-me-bro", "1", "--spec-tokens", "0"
                ]))
                cmd_5090_ref, _ = cli.prepare_serve(a_r, f_r)
            kv_5090_mtp = int(cmd_5090_mtp[cmd_5090_mtp.index("--kv-cache-memory-bytes") + 1])
            kv_5090_ref = int(cmd_5090_ref[cmd_5090_ref.index("--kv-cache-memory-bytes") + 1])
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

        # 1. --dflash builds multi-batch DFlash2 speculative config and inherits K<=7 from --trust-me-bro
        args_df = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "3", "--dflash", tmb.DFLASH2_DEFAULT_MODEL,
            "--max-num-seqs", "8", "--compute-capability", "12.0", "--dry-run",
        ]))
        prep_df = serve.prepare_command(args_df, selected, family=doki)
        self.assertEqual(prep_df["speculative_method"], "dflash")
        self.assertEqual(prep_df["speculative_model"], tmb.DFLASH2_DEFAULT_MODEL)
        self.assertEqual(prep_df["num_speculative_tokens"], 7)

        # 2. --spec-method ngram_gpu builds 0-VRAM GPU prompt-lookup spec config
        args_ng = p.parse_args(serve._normalize_argv([
            "doki_dir", "--trust-me-bro", "1", "--spec-method", "ngram_gpu",
            "--compute-capability", "12.0", "--dry-run",
        ]))
        prep_ng = serve.prepare_command(args_ng, selected, family=doki)
        self.assertEqual(prep_ng["speculative_method"], "ngram_gpu")
        self.assertEqual(prep_ng["num_speculative_tokens"], 5)

        # 3. cli.py VRAM accounting: DFlash2-W4A16 & ngram_gpu free VRAM vs MTP on 24 GB RTX 3090
        with tempfile.TemporaryDirectory() as tmp:
            chima = Path(tmp) / "chima.gguf"
            _write_qwen4_gguf(chima, pad_bytes=int(13.0 * 2**30))
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 24300, "name": "RTX 3090"}
            payload = ROOT / "runtime-source"

            def _kv_bytes(argv):
                norm = cli._normalize_cli_argv(argv)
                args, fwd = cli.parser().parse_known_args(norm)
                with mock.patch.object(cli, "payload_root", return_value=payload), \
                     mock.patch.object(cli, "query_gpu", return_value=gpu_3090), \
                     mock.patch.object(cli, "check_host_compiler", return_value=None):
                    cmd, _ = cli.prepare_serve(args, fwd)
                return int(cmd[cmd.index("--kv-cache-memory-bytes") + 1])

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
