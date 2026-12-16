# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for the 10-level `--trust-me-bro` ladder, CLI wiring,
compressed QSA KV auto-sizing, and `gguf_extension.load_cuda_toolchain` fix."""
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
    def test_qwen4_all_11_levels_across_gpus_and_formats(self):
        expected_kv_sm120 = ["bf16", "bf16", "bf16", "fp8", "k8v4", "tq4", "tq35", "k4v2", "k4v2", "tq25", "tq25"]
        expected_kv_sm86 = ["bf16", "bf16", "bf16", "k8v8", "k8v4", "tq4", "tq35", "k4v2", "k4v2", "tq25", "tq25"]
        expected_qsa = [2048, 2048, 2048, 2048, 2048, 2048, 1536, 1024, 512, 256, 128]
        expected_topk = [8, 8, 8, 8, 8, 8, 8, 7, 6, 5, 4]
        expected_lb = ["off", "off", "off", "off", "off", "off", "off", "off", "hmm3", "hmm3", "strong"]

        for fmt in ("itq", "gguf", "humming"):
            fam = {
                "architecture": "qwen4exp",
                "format": "humming" if fmt == "humming" else "gguf",
                "humming": fmt == "humming",
                "itq": fmt == "itq",
            }
            for cap, exp_kv in (("12.0", expected_kv_sm120), ("8.6", expected_kv_sm86)):
                specs = tmb.all_levels(family=fam, capability=cap)
                self.assertEqual(len(specs), 11)
                self.assertEqual([s.kv_mode for s in specs], exp_kv)
                self.assertEqual([s.qsa_budget for s in specs], expected_qsa)
                self.assertEqual([s.moe_topk for s in specs], expected_topk)
                self.assertEqual([s.loop_breaker for s in specs], expected_lb)

                # Strict guard: L0..L7 must NEVER silently enable lossy spec!
                for lvl in range(0, 8):
                    self.assertEqual(specs[lvl].environment.get("KAILLM_T2_LOSSY_SPEC"), "0")
                # L8..L10 explicitly enable calibrated anti-looping lossy spec
                for lvl in (8, 9, 10):
                    self.assertEqual(specs[lvl].environment.get("KAILLM_T2_LOSSY_SPEC"), "1")
                    self.assertIn("KAILLM_T2_SPEC_EXACT_PERIOD", specs[lvl].environment)
                # L0..L6 must NEVER set legacy KAILLM_TRUST_ME_BRO (blocks hidden Inkling MoE hooks!)
                for lvl in range(0, 7):
                    self.assertEqual(specs[lvl].legacy_tmb_level, 0)
                    self.assertEqual(specs[lvl].environment.get("KAILLM_T2_Q4_DENSE"), "0")
                    self.assertEqual(specs[lvl].environment.get("KAILLM_T2_Q4_LMHEAD"), "0")
                self.assertEqual(specs[7].legacy_tmb_level, 1)
                self.assertEqual(specs[8].legacy_tmb_level, 1)
                self.assertEqual(specs[9].legacy_tmb_level, 2)
                self.assertEqual(specs[10].legacy_tmb_level, 3)
                # All levels block legacy T2 MoE hooks so act_quant.py stays sole MoE quantizer
                for s in specs:
                    self.assertEqual(s.environment.get("KAILLM_T2_I8_MOE"), "0")
                    self.assertEqual(s.environment.get("KAILLM_T2_FP8_MOE"), "0")
                # L7..L10 preserve edge MoE layers at full top_k=8; L7..L9 prune decode-only (prefill exact!)
                for lvl in (7, 8, 9, 10):
                    self.assertEqual(specs[lvl].environment.get("KAILLM_QWEN4_MOE_TOPK_KEEP_EDGES"), "2")
                for lvl in (7, 8, 9):
                    self.assertEqual(specs[lvl].environment.get("KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS"), "64")
                self.assertNotIn("KAILLM_QWEN4_MOE_TOPK_DECODE_MAX_TOKENS", specs[10].environment)
                # L10 uses guarded BF16 GDN state; L0..L9 keep auto (FP32)
                for lvl in range(0, 10):
                    self.assertEqual(specs[lvl].mamba_cache_dtype, "auto")
                self.assertEqual(specs[10].mamba_cache_dtype, "bfloat16")
                # Every Qwen4 level keeps vLLM --kv-cache-dtype auto (qsa_kv_quant handles KAILLM_QWEN4_KV_MODE)
                for s in specs:
                    self.assertEqual(s.vllm_kv_cache_dtype, "auto")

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
                if lvl == 0:
                    self.assertEqual(prep["num_speculative_tokens"], 0)
                    self.assertIsNone(prep["speculative_method"])
                    self.assertEqual(prep["activation_quant"], "none")
                    self.assertEqual(prep["qwen4_kv_mode"], "bf16")
                    self.assertNotIn("KAILLM_TRUST_ME_BRO", prep["environment"])
                else:
                    self.assertGreater(prep["num_speculative_tokens"], 0)
                    self.assertEqual(prep["speculative_method"], "mtp")
                if lvl <= 6:
                    # L0..L6 must NOT export legacy KAILLM_TRUST_ME_BRO (strict L1 lossless invariant!)
                    self.assertNotIn("KAILLM_TRUST_ME_BRO", prep["environment"])
                else:
                    self.assertIn("KAILLM_TRUST_ME_BRO", prep["environment"])
                if lvl == 2:
                    # L2 keeps dense BF16 exact even on sm_120
                    self.assertEqual(prep["environment"]["KAILLM_ACT_QUANT_DENSE_FP8"], "off")
                if lvl == 8:
                    self.assertEqual(prep["loop_breaker"], "hmm3:2")
                    self.assertEqual(prep["environment"]["KAILLM_T2_LOSSY_SPEC"], "1")
                if lvl == 10:
                    self.assertEqual(prep["loop_breaker"], "hmm3:2.5")
                    self.assertEqual(prep["moe_topk"], 4)
                    self.assertEqual(prep["qsa_budget"], 128)
                    self.assertEqual(prep["mamba_cache_dtype"], "bfloat16")
                    self.assertEqual(prep["command"][prep["command"].index("--mamba-cache-dtype") + 1], "bfloat16")

    def test_serve_standalone_kv_mode_and_dokidoki_ngram_fallback(self):
        doki = {"architecture": "qwen4exp", "format": "humming", "humming": True, "itq": False, "speculation": "none", "mtp_layers": 0}
        p = serve.parser()
        selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}, "conditional_adapter": None}

        # Standalone --kv-cache-dtype tq4 translates to KAILLM_QWEN4_KV_MODE=tq4 + vLLM --kv-cache-dtype auto
        args = p.parse_args(["doki_dir", "--kv-cache-dtype", "tq4", "--compute-capability", "12.0", "--dry-run"])
        prep = serve.prepare_command(args, selected, family=doki)
        self.assertEqual(prep["qwen4_kv_mode"], "tq4")
        self.assertEqual(prep["environment"]["KAILLM_QWEN4_KV_MODE"], "tq4")
        self.assertEqual(prep["command"][prep["command"].index("--kv-cache-dtype") + 1], "auto")

        # Non-MTP Dokidoki defaults safely to spec=None at L2, and enables ngram when opted in
        args_l2 = p.parse_args(serve._normalize_argv(["doki_dir", "--trust-me-bro", "2", "--compute-capability", "12.0", "--dry-run"]))
        prep_default = serve.prepare_command(args_l2, selected, family=doki)
        self.assertIsNone(prep_default["speculative_method"])
        with mock.patch.dict(os.environ, {"KAILLM_QWEN4_NGRAM_FALLBACK": "1"}):
            prep_ng = serve.prepare_command(args_l2, selected, family=doki)
            self.assertEqual(prep_ng["speculative_method"], "ngram")
            self.assertEqual(prep_ng["num_speculative_tokens"], 3)

    def test_cli_auto_kv_scales_for_qwen4_compressed_tmb_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 16.5 GiB GGUF on 24 GiB RTX 3090 at 73,728 context:
            # BF16 (L0) needs ~2.84 GiB KV but ~2.8 GiB free with overhead -> still raises if 16.8 GiB!
            # L5 (tq4, 0.365x KV + 1.31 GiB MTP scratch) fits cleanly and auto-sizes to ~1.25 GiB!
            model = Path(tmp) / "qwen4_heavy.gguf"
            _write_qwen4_gguf(model, pad_bytes=int(16.8 * 2**30))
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

    def test_ladder_markdown_renders_all_levels(self):
        fam = {"architecture": "qwen4exp", "format": "gguf", "itq": True}
        md = tmb.format_ladder_markdown(family=fam, capability="12.0")
        for lvl in range(0, 11):
            self.assertIn(f"| L{lvl} |", md)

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
            # Idempotent on repeated call (no duplicate entries)
            serve._prepend_nvrtc_lib_dirs(env, extra_site_roots=[site_dir])
            self.assertEqual(env["LD_LIBRARY_PATH"].split(":").count(str(cu13_lib.resolve())), 1)

        # High-K (K=24, B=8) FULL_DECODE_ONLY captures exact {1..8} | {q*25} (16 graphs, zero padding!)
        fam = {
            "architecture": "qwen4exp", "format": "gguf", "itq": True,
            "mtp_layers": 1, "speculation": "mtp", "cudagraph_mode": "FULL_DECODE_ONLY",
            "environment": {},
        }
        selected = {"environment": {"VLLM_GGUF_YAQA_CUDA_ARCH": "sm120"}, "conditional_adapter": None}
        args = serve.parser().parse_args([
            "/tmp/fake.gguf", "--max-model-len", "73728", "--max-num-seqs", "8",
            "--spec-tokens", "24", "--compute-capability", "12.0",
        ])
        prep = serve.prepare_command(args, selected, family=fam)
        caps = prep["capture_sizes"]
        self.assertEqual(caps, [1, 2, 3, 4, 5, 6, 7, 8, 25, 50, 75, 100, 125, 150, 175, 200])


if __name__ == "__main__":
    unittest.main()
