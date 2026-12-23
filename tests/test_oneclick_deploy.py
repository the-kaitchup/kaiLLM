# SPDX-License-Identifier: Apache-2.0
"""Unit tests for one-click Windows/Linux deployment, GPU-aware catalog, and auto Consensus N."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from kaillm import catalog, cli, deploy, models  # noqa: E402


class OneClickDeployTests(unittest.TestCase):
    def _hw(self, name: str, cap: str, vram_mib: int | None, ram_gib: float = 64.0) -> catalog.HardwareProfile:
        with mock.patch.object(catalog, "available_host_ram_gib", return_value=ram_gib):
            return catalog.detect_hardware(
                gpu_override={"name": name, "compute_capability": cap, "total_memory_MiB": vram_mib}
            )

    def test_rtx3090_promotes_chimachima_and_maximizes_vram_at_262k(self):
        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        self.assertEqual(hw.matched_gpu_profile, "RTX 3090")
        self.assertTrue(hw.exact_gpu_match)
        recs = catalog.recommend_models(hw)
        by_fam = {r.entry.family_id: r for r in recs}

        # Qwen4-35B-A3B: Chimachima Q3_K_S (17.85 GB) maximizes 24 GB VRAM at full 262k context!
        q4 = by_fam["qwen4-35b-a3b"]
        self.assertEqual(q4.entry.tier, "chimachima")
        self.assertEqual(q4.entry.id, "qwen4-chimachima-q3_k_s")
        self.assertEqual(q4.target_context, 262_144)
        self.assertEqual(q4.auto_consensus_n, 3)
        self.assertTrue(q4.use_dflash)

        # Inkling 2 Mini: Chimachima Q2_K_S (8.0 GB) maximizes exact BF16 context at 192k + N=3 on 24 GB
        ink = by_fam["inkling-2-mini"]
        self.assertEqual(ink.entry.tier, "chimachima")
        self.assertEqual(ink.entry.id, "inkling-chimachima-q2_k_s")
        self.assertEqual(ink.target_context, 196_608)
        self.assertEqual(ink.kv_mode, "auto")
        self.assertGreaterEqual(ink.auto_consensus_n, 2)
        self.assertTrue(ink.use_dspark)

        # Q3_K_M (12.0 GB) also fits cleanly on 24 GB at 128k exact BF16 (matching cli.py's 7.88 GiB KV)
        q3m = catalog.evaluate_checkpoint_fit(catalog.find_checkpoint_by_id("inkling-chimachima-q3_k_m"), hw)
        self.assertTrue(q3m.fits)
        self.assertEqual(q3m.target_context, 131_072)
        self.assertEqual(q3m.kv_mode, "auto")

    def test_rtx3060_12gb_maximizes_context_below_262k_without_oom(self):
        hw = self._hw("NVIDIA GeForce RTX 3060", "8.6", 12288)
        recs = catalog.recommend_models(hw)
        by_fam = {r.entry.family_id: r for r in recs}
        q4 = by_fam["qwen4-35b-a3b"]
        self.assertEqual(q4.entry.tier, "chimachima")
        self.assertEqual(q4.entry.id, "qwen4-chimachima-iq2_xxs")
        self.assertGreaterEqual(q4.target_context, 16_384)
        self.assertLess(q4.target_context, 262_144)
        # Tight 12 GB GPU auto-disables multi-stream consensus (N=1) to prevent OOM
        self.assertEqual(q4.auto_consensus_n, 1)

    def test_rtx5090_and_pro6000_tier_promotion_chimachima_then_dondon_then_public(self):
        hw_5090 = self._hw("NVIDIA GeForce RTX 5090", "12.0", 32768)
        recs_5090 = {r.entry.family_id: r for r in catalog.recommend_models(hw_5090)}
        self.assertEqual(recs_5090["qwen4-35b-a3b"].entry.tier, "chimachima")
        self.assertGreaterEqual(recs_5090["qwen4-35b-a3b"].auto_consensus_n, 4)
        self.assertEqual(recs_5090["inkling-2-mini"].entry.id, "inkling-chimachima-q3_k_m")
        self.assertEqual(recs_5090["inkling-2-mini"].target_context, 262_144)

        # RTX PRO 6000 96 GB: Hy4 Flash has NO Chimachima -> must promote Dondon (largest fitting at 262k)
        hw_pro = self._hw("NVIDIA RTX PRO 6000 Blackwell", "12.0", 98304, ram_gib=256.0)
        recs_pro = {r.entry.family_id: r for r in catalog.recommend_models(hw_pro)}
        hy4 = recs_pro["hy4-flash"]
        self.assertEqual(hy4.entry.tier, "dondon")
        self.assertEqual(hy4.entry.id, "hy4-dondon-q3_k_xxs")
        self.assertEqual(hy4.target_context, 262_144)

        # Synthetic fallback to public when neither chimachima nor dondon exists
        public_only = (
            catalog.CheckpointEntry(
                id="toy-pub-large", family_id="toy", family_name="Toy", family_description="Toy",
                variant_label="Public Large", tier="public", architecture="lfm3",
                repo_id="org/toy", primary_file="toy-lg.gguf",
                vram_weight_bytes=int(10 * 1e9), disk_bytes=int(10 * 1e9),
                native_context_len=262_144, supported_capabilities=("8.6",),
            ),
            catalog.CheckpointEntry(
                id="toy-pub-small", family_id="toy", family_name="Toy", family_description="Toy",
                variant_label="Public Small", tier="public", architecture="lfm3",
                repo_id="org/toy", primary_file="toy-sm.gguf",
                vram_weight_bytes=int(4 * 1e9), disk_bytes=int(4 * 1e9),
                native_context_len=262_144, supported_capabilities=("8.6",),
            ),
        )
        hw_3090 = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        with mock.patch.object(catalog, "MODEL_CATALOG", public_only):
            toy_recs = catalog.recommend_models(hw_3090)
        self.assertEqual(len(toy_recs), 1)
        self.assertEqual(toy_recs[0].entry.id, "toy-pub-large")
        self.assertEqual(toy_recs[0].entry.tier, "public")

    def test_nearest_gpu_match_for_unlisted_gpu(self):
        hw = self._hw("NVIDIA GeForce RTX 4080 SUPER", "8.9", 16384)
        self.assertFalse(hw.exact_gpu_match)
        self.assertIn(hw.matched_gpu_profile, ("RTX 5070 Ti", "RTX 5080"))
        recs = catalog.recommend_models(hw)
        self.assertTrue(any(r.entry.family_id == "qwen4-35b-a3b" for r in recs))

    def test_dgx_spark_gb10_only_recommends_supported_inkling(self):
        hw = self._hw("NVIDIA GB10", "12.1", None, ram_gib=128.0)
        recs = catalog.recommend_models(hw)
        self.assertEqual([r.entry.family_id for r in recs], ["inkling-2-mini"])
        self.assertEqual(recs[0].entry.tier, "chimachima")

    def test_auto_consensus_n_scales_with_kv_memory(self):
        bpt = 9_000.0
        n_tiny, _ = cli.compute_auto_consensus_n(int(0.8 * 2**30), bpt, 262_144, architecture="qwen4exp")
        n_tight, _ = cli.compute_auto_consensus_n(int(1.4 * 2**30), bpt, 262_144, architecture="qwen4exp")
        n_med, _ = cli.compute_auto_consensus_n(int(3.0 * 2**30), bpt, 262_144, architecture="qwen4exp")
        n_hi, _ = cli.compute_auto_consensus_n(int(6.0 * 2**30), bpt, 262_144, architecture="qwen4exp")
        n_max, _ = cli.compute_auto_consensus_n(int(12.0 * 2**30), bpt, 262_144, architecture="qwen4exp")
        self.assertEqual(n_tiny, 1)
        self.assertEqual(n_tight, 2)
        self.assertEqual(n_med, 3)
        self.assertEqual(n_hi, 4)
        self.assertEqual(n_max, 5)

    def test_cli_replaces_consensus_auto_flag(self):
        self.assertTrue(cli._has_consensus_auto(["--consensus", "auto"]))
        self.assertTrue(cli._has_consensus_auto(["--consensus=auto"]))
        self.assertEqual(cli._replace_consensus_arg(["--foo", "--consensus", "auto", "--bar"], 4),
                         ["--foo", "--consensus", "4", "--bar"])
        self.assertEqual(cli._replace_consensus_arg(["--consensus=auto", "--bar"], 1), ["--bar"])

    def test_defaults_both_autotune_and_consensus_checked_with_hours_warning(self):
        ap = deploy.build_parser()
        parsed = ap.parse_args([])
        self.assertTrue(parsed.autotune)
        self.assertTrue(parsed.consensus)
        self.assertEqual(parsed.consensus_n, "auto")
        self.assertEqual(parsed.context, 262_144)

        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        fit = catalog.recommend_models(hw)[0]
        buf = io.StringIO()
        # Simulate toggling option 1 off, then back on, then pressing Enter
        with mock.patch("sys.stdout", buf), mock.patch.object(deploy, "_prompt_input", side_effect=["1", "1", ""]):
            auto_on, mode, cons_on = deploy._prompt_options(
                fit, hw, deploy._Style(False),
                autotune_enabled=True, autotune_mode="full", consensus_enabled=True, non_interactive=False,
            )
        out = buf.getvalue()
        self.assertTrue(auto_on)
        self.assertTrue(cons_on)
        self.assertEqual(mode, "full")
        self.assertIn("[x] 1. Auto-tune checkpoint", out)
        self.assertIn("hours", out.lower())
        self.assertIn("[x] 2. Consensus decoding", out)
        self.assertIn("N=3", out)

    def test_launch_scripts_windows_and_linux(self):
        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        fit = catalog.recommend_models(hw)[0]
        paths = {
            "model_path": "/models/qwen4.gguf",
            "ple_path": None,
            "dflash_path": "/models/dflash2",
            "dspark_path": None,
            "tokenizer_path": None,
        }
        s_args, s_env = deploy.build_serve_spec(fit, paths, enable_consensus=True, consensus_n="auto", hw=hw)
        self.assertIn("--consensus", s_args)
        self.assertIn("auto", s_args)
        self.assertIn("--no-enable-prefix-caching", s_args)
        self.assertIn("--max-model-len", s_args)
        self.assertIn("262144", s_args)
        self.assertEqual(s_env["KAILLM_CONSENSUS_NO_MAJORITY"], "1")

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sh = deploy.write_launch_script(
                tdir, "/home/u/.local/bin/kaillm", s_args, s_env, model_label="Qwen4 Chimachima", is_windows=False
            )
            self.assertEqual(sh.name, "run-kaillm.sh")
            sh_txt = sh.read_text(encoding="utf-8")
            self.assertIn("exec /home/u/.local/bin/kaillm serve", sh_txt)
            self.assertIn("--consensus auto", sh_txt)

            bat = deploy.write_launch_script(
                tdir, r"C:\Users\u\AppData\Local\kaillm\bin\kaillm.cmd", s_args, s_env,
                model_label="Qwen4 Chimachima", is_windows=True,
            )
            self.assertEqual(bat.name, "run-kaillm.bat")
            bat_bytes = bat.read_bytes()
            self.assertIn(b"\r\n", bat_bytes)
            bat_txt = bat.read_text(encoding="utf-8")
            self.assertIn('set "PYTHONUTF8=1"', bat_txt)
            self.assertIn("--consensus auto", bat_txt)

            cfg_p = deploy.save_deployment({"schema": deploy.DEPLOYMENT_SCHEMA, "checkpoint_id": fit.entry.id}, tdir / "dep.json")
            loaded = deploy.load_saved_deployment(cfg_p)
            self.assertEqual(loaded["checkpoint_id"], fit.entry.id)

    def test_deploy_check_json_is_pure_valid_json(self):
        sim = json.dumps({"name": "NVIDIA GeForce RTX 3090", "compute_capability": "8.6", "total_memory_MiB": 24576})
        out = subprocess.check_output(
            [sys.executable, str(PROJECT / "tools/deploy.py"), "--check", "--json", "--simulate-gpu", sim],
            text=True,
        )
        data = json.loads(out)
        self.assertEqual(data["schema"], deploy.DEPLOYMENT_SCHEMA)
        self.assertTrue(data["defaults"]["autotune"])
        self.assertTrue(data["defaults"]["consensus"])
        self.assertEqual(data["defaults"]["consensus_n"], "auto")
        self.assertEqual(data["selected"]["entry"]["id"], "qwen4-chimachima-q3_k_s")
        self.assertEqual(data["selected"]["target_context"], 262_144)

    def test_resolve_model_fetches_all_split_shards(self):
        fetched: list[str] = []

        def fake_dl(repo_id, filename, revision="main"):
            fetched.append(filename)
            return f"/cache/{filename}"

        fake_hub = mock.MagicMock(hf_hub_download=fake_dl)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
            out = models.resolve_model(
                "kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ:Q3_K_S/Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S-00001-of-00002.gguf"
            )
        self.assertTrue(out.endswith("00001-of-00002.gguf"))
        self.assertEqual(len(fetched), 2)
        self.assertTrue(fetched[1].endswith("00002-of-00002.gguf"))

    def test_builtin_paired_kl_and_ear_exact_and_diverged(self):
        import math
        from kaillm import autotune

        pos_base = [
            {"a": -0.1, "b": -2.3, "c": -4.0},
            {"x": -0.2, "y": -1.7, "z": -3.5},
        ]
        kl_same, ear_same = autotune._paired_kl_and_ear(pos_base, pos_base)
        self.assertEqual(kl_same, 0.0)
        self.assertEqual(ear_same, 1.0)

        # True Gibbs-inequality KL on small perturbation P=(0.5,0.5) vs Q=(0.55,0.45) is ~0.00503 (NOT inflated 10x)
        p50 = [{"a": math.log(0.5), "b": math.log(0.5)}]
        q55 = [{"a": math.log(0.55), "b": math.log(0.45)}]
        kl_small, ear_small = autotune._paired_kl_and_ear(p50, q55)
        self.assertAlmostEqual(kl_small, 0.00503, places=4)
        self.assertEqual(ear_small, 1.0)

        pos_shifted = [
            {"a": -0.12, "b": -2.2, "c": -4.0},
            {"y": -0.2, "x": -1.7, "z": -3.5},  # argmax flipped
        ]
        kl_div, ear_div = autotune._paired_kl_and_ear(pos_base, pos_shifted)
        self.assertGreater(kl_div, 0.0)
        self.assertEqual(ear_div, 0.5)

    def test_build_serve_spec_preserves_tmb_dflash_spec_tokens(self):
        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        fit = catalog.recommend_models(hw)[0]
        paths = deploy.download_checkpoint_bundle(fit, Path("/tmp/kaillm-test-models"), dry_run=True)
        args_l0, _ = deploy.build_serve_spec(fit, paths, trust_me_bro_level=0, hw=hw)
        self.assertIn("--spec-tokens", args_l0)
        args_l1, _ = deploy.build_serve_spec(fit, paths, trust_me_bro_level=1, hw=hw)
        self.assertIn("--trust-me-bro", args_l1)
        self.assertIn("--dflash", args_l1)
        self.assertNotIn("--spec-tokens", args_l1)

    def test_inkling_autotune_defaults_to_four_distinct_levels(self):
        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        ink = [r for r in catalog.recommend_models(hw) if r.entry.family_id == "inkling-2-mini"][0]
        paths = deploy.download_checkpoint_bundle(ink, Path("/tmp/kaillm-test-models"), dry_run=True)
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            deploy._run_autotune_step(
                Path(sys.executable),
                paths,
                ink,
                device="0",
                host="127.0.0.1",
                port=8000,
                mode="full",
                st=deploy._Style(False),
                dry_run=True,
            )
        self.assertIn("--levels 0,1,2,3", buf.getvalue())
        self.assertIn("--dspark", buf.getvalue())

    def test_custom_hf_repo_normalization_and_gguf_discovery(self):
        self.assertEqual(
            deploy.normalize_hf_repo_id("https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ/tree/main"),
            "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ",
        )
        self.assertEqual(deploy.normalize_hf_repo_id("hf://owner/repo-gguf"), "owner/repo-gguf")
        self.assertEqual(deploy.normalize_hf_repo_id("owner/repo"), "owner/repo")
        self.assertIsNone(deploy.normalize_hf_repo_id("not-a-repo"))
        self.assertIsNone(deploy.normalize_hf_repo_id("/tmp/local.gguf"))

        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        fake_files = [
            ("README.md", 2048),
            ("mmproj-BF16.gguf", 900_000_000),
            ("dspark-Inkling-2-Mini-Q8_0.gguf", 400_000_000),
            ("Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_M.gguf", 12_000_000_000),
            ("Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_S.gguf", 10_800_000_000),
            ("Inkling-2-Mini-chimachima-kaiPTQ-Q8_0.gguf", 26_000_000_000),
        ]
        cands = deploy.discover_hf_gguf_candidates(
            "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", hw, files=fake_files
        )
        # Excludes mmproj & dspark; ranks full-VRAM fitting Q3_K_M #1, Q3_K_S #2,
        # and CPU+VRAM offloaded Q8_0 (26 GB on 24 GB VRAM + 64 GB RAM) #3 with a light warning.
        self.assertEqual(len(cands), 3)
        self.assertTrue(cands[0].fits)
        self.assertFalse(cands[0].uses_cpu_offload)
        self.assertIn("Q3_K_M", cands[0].entry.primary_file)
        self.assertTrue(cands[0].use_dspark)
        self.assertEqual(cands[0].entry.companion_drafter.path, "dspark-Inkling-2-Mini-Q8_0.gguf")
        self.assertTrue(cands[1].fits)
        self.assertFalse(cands[1].uses_cpu_offload)
        self.assertIn("Q3_K_S", cands[1].entry.primary_file)
        self.assertTrue(cands[2].fits)
        self.assertTrue(cands[2].uses_cpu_offload)
        self.assertTrue(any("slower than full-VRAM" in w for w in cands[2].warnings))
        self.assertIn("Q8_0", cands[2].entry.primary_file)

        # Split Qwen4 GGUF groups shards and separates shard 2 host Engram
        q4_files = [
            ("Q3_K_S/Qwen4-35B-A3B-Q3_K_S-00001-of-00002.gguf", 17_850_000_000),
            ("Q3_K_S/Qwen4-35B-A3B-Q3_K_S-00002-of-00002.gguf", 11_520_000_000),
        ]
        q4_cands = deploy.discover_hf_gguf_candidates("owner/Qwen4-35B-A3B-custom", hw, files=q4_files)
        self.assertEqual(len(q4_cands), 1)
        self.assertTrue(q4_cands[0].fits)
        self.assertEqual(len(q4_cands[0].entry.extra_files), 1)
        self.assertEqual(q4_cands[0].entry.host_engram_bytes, 11_520_000_000)
        self.assertTrue(q4_cands[0].use_dflash)

    def test_interactive_custom_repo_picker_and_local_gguf(self):
        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        fake_files = [
            ("Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_M.gguf", 12_000_000_000),
            ("Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_S.gguf", 10_800_000_000),
            ("dspark-Inkling-2-Mini-Q8_0.gguf", 400_000_000),
        ]
        with (
            mock.patch.object(deploy, "_list_hf_repo_files", return_value=fake_files),
            mock.patch("builtins.input", side_effect=["c", "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", "2"]),
            mock.patch("sys.stdout", io.StringIO()),
        ):
            picked = deploy._prompt_model_choice(
                hw,
                deploy._Style(False),
                max_context_cap=262_144,
                non_interactive=False,
                requested_model=None,
            )
        self.assertIn("Q3_K_S", picked.entry.primary_file)
        self.assertTrue(picked.use_dspark)

        # Local .gguf path skips downloading in download_checkpoint_bundle
        with tempfile.TemporaryDirectory() as tmp:
            local_gguf = Path(tmp) / "custom-7b-Q4_K_M.gguf"
            local_gguf.write_bytes(b"GGUF" + b"\x00" * 1024)
            ev = deploy.build_local_gguf_fit(local_gguf, hw)
            self.assertTrue(ev.fits)
            paths = deploy.download_checkpoint_bundle(ev, Path(tmp) / "cache", dry_run=False)
            self.assertEqual(Path(paths["model_path"]).resolve(), local_gguf.resolve())

    def test_preflight_auto_adjusts_settings_and_suggests_smaller_model(self):
        from dataclasses import replace as dc_replace

        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        q3m_entry = catalog.find_checkpoint_by_id("inkling-chimachima-q3_k_m")
        # Simulate stale/over-optimistic 262k target (like custom GGUF or busy GPU)
        fit_262k = dc_replace(catalog.evaluate_checkpoint_fit(q3m_entry, hw), target_context=262_144)
        paths = deploy.download_checkpoint_bundle(fit_262k, Path("/tmp/kaillm-test-models"), dry_run=True)

        # Fake live cli.py dry-run probe: rejects >131072, accepts <=131072
        def fake_probe(_py, s_args, _s_env, cwd=None):
            ctx_idx = s_args.index("--max-model-len") + 1
            ctx = int(s_args[ctx_idx])
            if ctx > 131_072:
                return False, "kaillm: Requested --max-model-len 262144 needs about 13.62 GiB of KV cache, but only 7.88 GiB is estimated available"
            return True, ""

        adj_fit, _adj_paths, _tmb, note, err = deploy.auto_adjust_fit_settings(
            Path(sys.executable),
            fit_262k,
            paths,
            host="127.0.0.1",
            port=8000,
            device="0",
            enable_consensus=True,
            consensus_n="auto",
            trust_me_bro_level=None,
            hw=hw,
            dry_run_probe=fake_probe,
        )
        self.assertIsNotNone(adj_fit)
        self.assertEqual(adj_fit.target_context, 131_072)
        self.assertIn("128k", note)
        self.assertIn("13.62 GiB", err)

        # Alternative model suggestions must put smaller same-family checkpoint (Q2_K_S, 192k) first!
        alts = deploy.find_alternative_checkpoints(fit_262k, hw)
        self.assertTrue(alts)
        self.assertEqual(alts[0].entry.id, "inkling-chimachima-q2_k_s")
        self.assertEqual(alts[0].target_context, 196_608)

        # Interactive recovery: user picks option [2] to switch to smaller suggested model (Q2_K_S)
        with (
            mock.patch("builtins.input", return_value="2"),
            mock.patch.object(deploy, "download_checkpoint_bundle", return_value={"model_path": "/cache/q2ks.gguf", "ple_path": None, "dflash_path": None, "dspark_path": "/cache/dspark.gguf", "tokenizer_path": None}),
            mock.patch("sys.stdout", io.StringIO()),
        ):
            rec_fit, rec_paths, rec_tmb = deploy._preflight_validate_and_recover(
                Path(sys.executable),
                fit_262k,
                paths,
                target_models_dir=Path("/tmp/kaillm-test-models"),
                host="127.0.0.1",
                port=8000,
                device="0",
                enable_consensus=True,
                consensus_n="auto",
                trust_me_bro_level=None,
                hw=hw,
                st=deploy._Style(False),
                non_interactive=False,
                dry_run_probe=fake_probe,
            )
        self.assertEqual(rec_fit.entry.id, "inkling-chimachima-q2_k_s")
        self.assertEqual(rec_paths["model_path"], "/cache/q2ks.gguf")
        self.assertEqual(rec_tmb, 0)

        # If tuned --trust-me-bro 3 fails validation, auto-adjust falls back to L0 exact first!
        def fail_tmb_probe(_py, s_args, _s_env, cwd=None):
            if "--trust-me-bro" in s_args:
                return False, "kaillm: Requested --max-model-len 131072 needs extra workspace"
            return True, ""

        adj2, _, tmb2, note2, _ = deploy.auto_adjust_fit_settings(
            Path(sys.executable),
            catalog.evaluate_checkpoint_fit(q3m_entry, hw),
            paths,
            host="127.0.0.1",
            port=8000,
            device="0",
            enable_consensus=True,
            consensus_n="auto",
            trust_me_bro_level=3,
            hw=hw,
            dry_run_probe=fail_tmb_probe,
        )
        self.assertIsNotNone(adj2)
        self.assertEqual(tmb2, 0)
        self.assertIn("L0", note2)

    def test_vllm_native_profiling_and_qwen38_repo_filtering(self):
        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)
        # Filter out imatrix & MTP auxiliary GGUFs from custom HF repos (e.g. Unsloth Qwen3.8 27B)
        fake_qwen38 = [
            ("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 1_400_000_000),
            ("imatrix_unsloth.gguf", 12_000_000),
            ("Qwen3.8-27B-UD-Q2_K_XL.gguf", 9_900_000_000),
        ]
        cands = deploy.discover_hf_gguf_candidates("unsloth/Qwen3.8-27B-GGUF", hw, files=fake_qwen38)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].entry.primary_file, "Qwen3.8-27B-UD-Q2_K_XL.gguf")

        # Generic non-Qwen4/non-Inkling TMB levels use model-agnostic ConfGate + MTP K scaling,
        # avoid slower sm_86 Triton INT8 dense prefill over native compact CUDA, enable FP8 dense TC on sm_89+,
        # and enforce zero target weight modification & zero MoE pruning across Inkling + generic models!
        from kaillm import trust_me_bro
        spec_l1 = trust_me_bro.resolve_trust_me_bro(
            1, family={"architecture": "qwen35", "speculation": "mtp", "mtp_layers": 1}, capability="8.6"
        )
        self.assertNotIn("KAILLM_ACT_QUANT_DENSE_PREFILL_TC", spec_l1.environment)
        self.assertEqual(spec_l1.spec_tokens, 6)
        self.assertEqual(spec_l1.environment.get("KAILLM_T2_SPEC_ACCEPT_NONCRIT"), "1")
        self.assertEqual(spec_l1.environment.get("KAILLM_T2_Q4_DENSE"), "0")
        self.assertEqual(spec_l1.environment.get("KAILLM_T2_Q4_LMHEAD"), "0")
        spec_l1_5090 = trust_me_bro.resolve_trust_me_bro(
            1, family={"architecture": "qwen35", "speculation": "mtp", "mtp_layers": 1}, capability="12.0"
        )
        self.assertEqual(spec_l1_5090.environment.get("KAILLM_ACT_QUANT_DENSE_PREFILL_TC"), "fp8")
        spec_l3 = trust_me_bro.resolve_trust_me_bro(
            3, family={"architecture": "qwen35", "speculation": "mtp", "mtp_layers": 1}, capability="8.6"
        )
        self.assertEqual(spec_l3.loop_breaker, "off")
        self.assertEqual(spec_l3.spec_tokens, 10)
        self.assertEqual(spec_l3.environment.get("KAILLM_T2_SPEC_CRIT_MODE"), "digits_stop")
        self.assertEqual(spec_l3.environment.get("KAILLM_T2_Q4_DENSE"), "0")

        ink_l2 = trust_me_bro.resolve_trust_me_bro(2, family={"architecture": "inkling2_loop"}, capability="8.6")
        self.assertEqual(ink_l2.environment.get("KAILLM_T2_Q4_DENSE"), "0")
        self.assertEqual(ink_l2.environment.get("KAILLM_T2_TOP_K"), "8")
        self.assertEqual(ink_l2.environment.get("KAILLM_T2_PRUNE_RATIO"), "0.0")
        self.assertEqual(ink_l2.environment.get("KAILLM_T2_SPEC_CRIT_MODE"), "math_key_stop")

        # Unsloth Inkling repo prefers dspark-Inkling-2-Mini-Q8_0.gguf over Q8_0_Old & BF16
        ink_unsloth_files = [
            ("dspark-Inkling-2-Mini-Q8_0_Old.gguf", 400_000_000),
            ("dspark-Inkling-2-Mini-Q8_0.gguf", 500_000_000),
            ("dspark/dspark-Inkling-2-Mini-BF16.gguf", 650_000_000),
            ("Inkling-2-Mini-UD-Q2_K_XL.gguf", 9_140_000_000),
        ]
        ink_cands = deploy.discover_hf_gguf_candidates("unsloth/Inkling-2-Mini-GGUF", hw, files=ink_unsloth_files)
        self.assertEqual(len(ink_cands), 1)
        self.assertEqual(ink_cands[0].entry.companion_drafter.path, "dspark-Inkling-2-Mini-Q8_0.gguf")

        # Non-kaiPTQ Qwen3.8 on sm_86 gets KAILLM_ALLOW_QWEN35_SM86=1 + --no-enable-prefix-caching
        q38_fit = cands[0]
        q38_paths = deploy.download_checkpoint_bundle(q38_fit, Path("/tmp/kaillm-test-models"), dry_run=True)
        q38_args, q38_env = deploy.build_serve_spec(q38_fit, q38_paths, enable_consensus=True, consensus_n="auto", hw=hw)
        self.assertEqual(q38_env.get("KAILLM_ALLOW_QWEN35_SM86"), "1")
        self.assertIn("--no-enable-prefix-caching", q38_args)

        # Fallback suggestions for a failing custom qwen35 GGUF prioritize same-architecture Chimachima first!
        alts = deploy.find_alternative_checkpoints(q38_fit, hw)
        self.assertTrue(alts)
        self.assertEqual(alts[0].entry.architecture, "qwen35")
        self.assertEqual(alts[0].entry.tier, "chimachima")

        # Verify vllm_gguf_plugin.__init__ defines the text-only Qwen3.5/Qwen3.8 MTP patch
        init_src = (PROJECT / "runtime-source/vllm_gguf_plugin/__init__.py").read_text(encoding="utf-8")
        self.assertIn("def _patch_qwen35_text_only_mtp", init_src)
        self.assertIn("qwen3_5_mtp", init_src)

    def test_robustness_audit_fixes_port_baseline_refinement_and_humming_repo(self):
        import socket
        import struct
        from kaillm import autotune

        hw = self._hw("NVIDIA GeForce RTX 3090", "8.6", 24576)

        # 1. Port collision guard in autotune picks a free port when preferred port is busy
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            busy_port = srv.getsockname()[1]
            free_port = autotune._pick_free_port("127.0.0.1", busy_port)
            self.assertNotEqual(free_port, busy_port)
            self.assertGreater(free_port, 0)

        # 2. Incomplete split shards are skipped; 1-shard Qwen4 GGUF attaches companion PLE;
        #    Humming safetensors repos without .gguf files are discovered cleanly.
        incomplete_files = [
            ("Model-Q4_K_M-00001-of-00002.gguf", 5_000_000_000),  # missing shard 2!
            ("Model-Q3_K_S.gguf", 4_000_000_000),
        ]
        cands_inc = deploy.discover_hf_gguf_candidates("owner/some-gguf", hw, files=incomplete_files)
        self.assertEqual([c.entry.primary_file for c in cands_inc], ["Model-Q3_K_S.gguf"])

        q4_single_files = [
            ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf", 15_500_000_000),
            ("engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", 11_520_000_000),
        ]
        q4_cands = deploy.discover_hf_gguf_candidates("owner/Qwen4-35B-A3B-test", hw, files=q4_single_files)
        self.assertEqual(len(q4_cands), 1)
        self.assertIsNotNone(q4_cands[0].entry.companion_ple)
        self.assertEqual(q4_cands[0].entry.companion_ple.path, "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")

        humming_files = [
            ("config.json", 4096),
            ("model-00001-of-00002.safetensors", 16_000_000_000),
            ("model-00002-of-00002.safetensors", 14_000_000_000),
        ]
        hum_cands = deploy.discover_hf_gguf_candidates("kaitchup/Qwen4-35B-A3B-Dokidoki-Humming", hw, files=humming_files)
        self.assertEqual(len(hum_cands), 1)
        self.assertTrue(hum_cands[0].entry.is_directory)
        self.assertEqual(hum_cands[0].entry.architecture, "qwen4exp")

        # 3. Post-download header refinement replaces guessed 'gguf' with real GGUF architecture & context
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mystery_model.gguf"
            def _s(text: str) -> bytes:
                b = text.encode("utf-8")
                return struct.pack("<Q", len(b)) + b
            entries = [
                ("general.architecture", 8, _s("qwen35")),
                ("qwen35.context_length", 4, struct.pack("<I", 65536)),
                ("qwen35.block_count", 4, struct.pack("<I", 65)),
                ("qwen35.nextn_predict_layers", 4, struct.pack("<I", 1)),
            ]
            # Also write 1 real non-nextn tensor so _gguf_has_nextn_tensors returns False (stripped MTP!)
            t_name = _s("blk.0.attn_q.weight") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<IQ", 0, 0)
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, len(entries)))
            for k, kind, payload in entries:
                buf += _s(k) + struct.pack("<I", kind) + payload
            buf += t_name
            p.write_bytes(bytes(buf))
            self.assertFalse(cli._gguf_has_nextn_tensors(p))

            raw_fit = deploy.build_local_gguf_fit(p, hw)
            self.assertEqual(raw_fit.entry.architecture, "gguf")
            refined = deploy._refine_fit_from_local_checkpoint(raw_fit, {"model_path": str(p)}, hw)
            self.assertEqual(refined.entry.architecture, "qwen35")
            self.assertEqual(refined.entry.native_context_len, 65536)
            self.assertLessEqual(refined.target_context, 65536)

        # 4. Windows .bat escapes '%' in environment variables
        with tempfile.TemporaryDirectory() as tmp:
            bat = deploy.write_launch_script(
                Path(tmp), r"C:\kaillm\kaillm.cmd", ["serve", "m.gguf"],
                {"FOO": "100%FAST"}, model_label="Test", is_windows=True,
            )
            self.assertIn('set "FOO=100%%FAST"', bat.read_text(encoding="utf-8"))

        # 5. Dense GGUFs on <=28 GiB GPUs keep default max_num_batched_tokens (do not waste 1.6 GiB KV on 8192)
        with tempfile.TemporaryDirectory() as tmp:
            p_dense = Path(tmp) / "dense_qwen35.gguf"
            def _s2(text: str) -> bytes:
                b = text.encode("utf-8")
                return struct.pack("<Q", len(b)) + b
            entries2 = [
                ("general.architecture", 8, _s2("qwen35")),
                ("qwen35.context_length", 4, struct.pack("<I", 262144)),
                ("qwen35.block_count", 4, struct.pack("<I", 64)),
            ]
            buf2 = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries2)))
            for k, kind, payload in entries2:
                buf2 += _s2(k) + struct.pack("<I", kind) + payload
            p_dense.write_bytes(bytes(buf2))

            payload = Path(tmp) / "payload"
            (payload / "venv/bin").mkdir(parents=True)
            (payload / "venv/bin/python").write_text("", encoding="utf-8")
            (payload / "deployment").mkdir(parents=True)
            (payload / "deployment/serve.py").write_text("", encoding="utf-8")

            gpu_24g = {"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 24100, "name": "RTX 3090"}
            gpu_32g = {"compute_capability": "12.0", "total_memory_MiB": 32607, "free_memory_MiB": 32000, "name": "RTX 5090"}
            with mock.patch.object(cli, "payload_root", return_value=payload), \
                 mock.patch.object(cli, "check_host_compiler", return_value=None):
                with mock.patch.object(cli, "query_gpu", return_value=gpu_24g):
                    a24, f24 = cli.parser().parse_known_args(cli._normalize_cli_argv([
                        "serve", str(p_dense), "--max-model-len", "73728", "--trust-me-bro", "1"
                    ]))
                    cmd24, _ = cli.prepare_serve(a24, f24)
                    self.assertNotIn("--max-num-batched-tokens", cmd24)
                with mock.patch.object(cli, "query_gpu", return_value=gpu_32g):
                    a32, f32 = cli.parser().parse_known_args(cli._normalize_cli_argv([
                        "serve", str(p_dense), "--max-model-len", "73728", "--trust-me-bro", "1"
                    ]))
                    cmd32, _ = cli.prepare_serve(a32, f32)
                    self.assertIn("--max-num-batched-tokens", cmd32)
                    self.assertEqual(cmd32[cmd32.index("--max-num-batched-tokens") + 1], "8192")

        # 6. autotune log KV parser + deploy profiled-KV reconciliation + cli._serve_with_auto_adjust
        sample_log = (
            "(EngineCore pid=1) INFO [gpu_worker.py:766] Available KV cache memory: 10.18 GiB\n"
            "(EngineCore pid=1) INFO [kv_cache_utils.py:1101] GPU KV cache size: 104,476 tokens, Maximum concurrency: 1.42x\n"
        )
        avail_gib, kv_toks = autotune._parse_kv_profile_from_log(sample_log)
        self.assertAlmostEqual(avail_gib, 10.18, places=2)
        self.assertEqual(kv_toks, 104476)

        ink_fit = next(r for r in deploy.recommend_models(hw) if r.entry.architecture == "inkling2_loop")
        big_ctx_fit = deploy._dc_replace(ink_fit, target_context=196_608, auto_consensus_n=3)
        reconciled, note = deploy._reconcile_fit_with_profiled_kv(big_ctx_fit, 104_476)
        self.assertEqual(reconciled.target_context, 98_304)
        self.assertIsNotNone(note)
        unchanged, note_ok = deploy._reconcile_fit_with_profiled_kv(big_ctx_fit, 215_000)
        self.assertEqual(unchanged.target_context, 196_608)
        self.assertIsNone(note_ok)

        # Simulated vLLM startup KV-OOM -> cli._serve_with_auto_adjust steps 196608 -> 122880 and succeeds!
        seen_cmds: list[list[str]] = []
        class _FakeProc:
            def __init__(self, lines, rc):
                self.stdout = iter(lines)
                self._rc = rc
            def wait(self, timeout=None):
                return self._rc
            def poll(self):
                return self._rc
            def terminate(self):
                pass
            def kill(self):
                pass

        def _fake_popen(cmd, **_kw):
            seen_cmds.append(list(cmd))
            if len(seen_cmds) == 1:
                return _FakeProc([
                    "ValueError: To serve at least one request with the model's max seq len (196608), "
                    "10.34 GiB KV cache is needed, which is larger than the available KV cache memory (7.84 GiB). "
                    "Based on the available memory, the estimated maximum model length is 130912.\n"
                ], 1)
            return _FakeProc(["INFO: Application startup complete.\n"], 0)

        with mock.patch.object(cli.subprocess, "Popen", side_effect=_fake_popen), \
             mock.patch("time.sleep"):
            rc = cli._serve_with_auto_adjust(
                ["python", "serve.py", "--max-model-len", "196608"],
                {},
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(seen_cmds), 2)
        self.assertEqual(seen_cmds[1][seen_cmds[1].index("--max-model-len") + 1], "122880")

        # 7. Root error extraction + all-failed autotune fails fast instead of silent "Deployment ready!"
        bad_log = "compiling driver.c\ndriver.c:9:10: fatal error: Python.h: No such file or directory\n"
        self.assertIn("Python.h", autotune._extract_log_root_error(bad_log))
        self.assertEqual(autotune._extract_cli_opt(["--kv-cache-dtype", "fp8", "--dspark", "x"], "--kv-cache-dtype"), "fp8")
        self.assertEqual(autotune._extract_cli_opt(["--kv-cache-dtype=fp8"], "--kv-cache-dtype"), "fp8")

        fake_all_fail_prof = {
            "gpu": {"name": "RTX 5070 Ti", "compute_capability": "12.0"},
            "model": {"name": "Inkling.gguf", "checkpoint_format": "itq", "has_mtp": False},
            "mode": "quick",
            "max_model_len": 73728,
            "levels": [
                {"level": 0, "name": "exact_baseline", "status": "failed", "error": "fatal error: Python.h",
                 "spec": {"kv_mode": "fp8", "spec_method": "dspark", "spec_tokens": 5}},
            ],
        }
        md = autotune.render_markdown_table(fake_all_fail_prof)
        self.assertIn("Lossless DSpark `K=5` + `fp8` KV", md)
        self.assertIn("| Base | `exact_baseline` | `-` | `fp8` |", md)

        ns_fail = cli.parser().parse_args(["autotune", "dummy.gguf", "--levels", "0"])
        with mock.patch.object(autotune, "run_autotune", return_value=(fake_all_fail_prof, Path("/tmp/p.json"))):
            self.assertEqual(autotune.run_autotune_cli(ns_fail, []), 1)

        with mock.patch.object(deploy.subprocess, "run", return_value=mock.Mock(returncode=1)):
            with self.assertRaises(RuntimeError):
                deploy._run_autotune_step(
                    Path("python3"),
                    {"model_path": "/tmp/m.gguf", "ple_path": None, "tokenizer_path": None, "dflash_path": None, "dspark_path": None},
                    ink_fit,
                    device="0", host="127.0.0.1", port=8000, mode="quick",
                    st=deploy._Style(False), dry_run=False,
                )

    def test_multi_gpu_pipeline_parallel_flags_and_vram_scaling(self):
        from kaillm import autotune, catalog, trust_me_bro

        hw2 = catalog.HardwareProfile(
            os_name="Linux", arch="x86_64",
            gpu_name="NVIDIA GeForce RTX 3090, NVIDIA GeForce RTX 3090",
            compute_capability="8.6",
            total_vram_mib=24576, free_vram_mib=24200, gpu_count=2,
            host_ram_gib=64.0, disk_free_gib=200.0,
            matched_gpu_profile="RTX 3090", exact_gpu_match=True,
        )
        recs = catalog.recommend_models(hw2)
        q4 = recs[0]
        # On multi-GPU, Qwen4 promotes Chimachima kaiPTQ using --pipeline-parallel-size 2 (TP=1 per stage).
        self.assertEqual(q4.entry.architecture, "qwen4exp")
        self.assertEqual(q4.entry.tier, "chimachima")
        paths = {"model_path": "/tmp/q4.gguf", "ple_path": None, "tokenizer_path": None, "dflash_path": None, "dspark_path": None}
        args, _env = deploy.build_serve_spec(q4, paths, device="0,1", hw=hw2)
        self.assertIn("--pipeline-parallel-size", args)
        self.assertEqual(args[args.index("--pipeline-parallel-size") + 1], "2")
        self.assertNotIn("--tensor-parallel-size", args)

        # Qwen4 Dondon GGUF & Inkling Dondon GGUF on multi-GPU still use --tensor-parallel-size 2.
        q4_don = catalog.evaluate_checkpoint_fit(catalog.find_checkpoint_by_id("qwen4-dondon-q3_k_s"), hw2)
        args_tp, _env_tp = deploy.build_serve_spec(q4_don, paths, device="0,1", hw=hw2)
        self.assertIn("--tensor-parallel-size", args_tp)
        self.assertEqual(args_tp[args_tp.index("--tensor-parallel-size") + 1], "2")
        self.assertNotIn("--pipeline-parallel-size", args_tp)

        ink = next(r for r in recs if r.entry.family_id == "inkling-2-mini")
        self.assertEqual(ink.entry.tier, "dondon")
        args_ink, _ = deploy.build_serve_spec(ink, paths, device="0,1", hw=hw2)
        self.assertIn("--tensor-parallel-size", args_ink)
        self.assertEqual(args_ink[args_ink.index("--tensor-parallel-size") + 1], "2")

        # Packed YAQA/ITQ non-Qwen4 models (e.g. Qwen3.8 Chimachima) also use --pipeline-parallel-size 2.
        q38 = next(r for r in recs if r.entry.family_id == "qwen3.8-27b")
        args_pp, _env_pp = deploy.build_serve_spec(q38, paths, device="0,1", hw=hw2)
        self.assertIn("--pipeline-parallel-size", args_pp)
        self.assertEqual(args_pp[args_pp.index("--pipeline-parallel-size") + 1], "2")

        gpu2 = autotune.detect_gpu_profile(
            device="0,1",
            gpu_override={"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 24000, "name": "RTX 3090, RTX 3090"},
        )
        self.assertEqual(gpu2.gpu_count, 2)
        self.assertTrue(gpu2.slug.startswith("2x_"))
        big_mod = autotune.ModelProfile(
            path="/tmp/big.gguf", name="big.gguf", slug="big",
            architecture="hy_v4_flash", checkpoint_format="gguf",
            vram_weight_bytes=int(36 * 1024**3), has_mtp=False, mtp_layers=0,
            has_engram=False, ple_path=None, language_model_only=False,
        )
        spec0 = trust_me_bro.resolve_qwen4_level(0, capability="8.6")
        feas2 = autotune.estimate_level_feasibility(spec0, gpu2, big_mod, max_model_len=32768, max_num_seqs=4)
        self.assertTrue(feas2["feasible"], f"36 GiB model must be feasible on 2x24 GiB: {feas2}")

        # Verify run_autotune with --kv-cache-dtype fp8 override works cleanly (normalize_kv_mode imported)
        with tempfile.TemporaryDirectory() as tmp:
            prof, _ = autotune.run_autotune(
                "unsloth/gemma-4-26B-A4B-it-GGUF:gemma-4-26B-A4B-it-UD-IQ4_NL.gguf",
                capability="8.9",
                levels=[0, 1],
                extra_serve_args=["--kv-cache-dtype", "fp8"],
                cache_dir=Path(tmp),
                dry_run=True,
                force=True,
            )
            self.assertEqual(prof["levels"][0]["spec"]["kv_mode"], "fp8")

    def test_oversized_custom_repo_auto_adjusts_or_fails_fast_never_ctx_zero(self):
        hw12 = catalog.HardwareProfile(
            os_name="Linux", arch="x86_64",
            gpu_name="NVIDIA GeForce RTX 3060", compute_capability="8.6",
            total_vram_mib=12288, free_vram_mib=11800, gpu_count=1,
            host_ram_gib=32.0, disk_free_gib=120.0,
            matched_gpu_profile="RTX 3060", exact_gpu_match=True,
        )
        big_e = catalog.CheckpointEntry(
            id="custom-big-bf16", family_id="qwen3-30b", family_name="Qwen3-30B",
            family_description="test", variant_label="Qwen3-30B-BF16.gguf",
            tier="public", architecture="qwen3_moe", repo_id="unsloth/Qwen3-30B-A3B-GGUF",
            primary_file="Qwen3-30B-BF16.gguf", vram_weight_bytes=int(60 * 10**9),
            disk_bytes=int(60 * 10**9), native_context_len=32768,
        )
        offload_e = catalog.CheckpointEntry(
            id="custom-mid-q8", family_id="qwen3-30b", family_name="Qwen3-30B",
            family_description="test", variant_label="Qwen3-30B-Q8_0.gguf",
            tier="public", architecture="qwen3_moe", repo_id="unsloth/Qwen3-30B-A3B-GGUF",
            primary_file="Qwen3-30B-Q8_0.gguf", vram_weight_bytes=int(30 * 10**9),
            disk_bytes=int(30 * 10**9), native_context_len=32768,
        )
        small_e = catalog.CheckpointEntry(
            id="custom-small-iq2", family_id="qwen3-30b", family_name="Qwen3-30B",
            family_description="test", variant_label="Qwen3-30B-IQ2_XXS.gguf",
            tier="public", architecture="qwen3_moe", repo_id="unsloth/Qwen3-30B-A3B-GGUF",
            primary_file="Qwen3-30B-IQ2_XXS.gguf", vram_weight_bytes=int(8.5 * 10**9),
            disk_bytes=int(8.5 * 10**9), native_context_len=32768,
        )
        ev_big = catalog.evaluate_checkpoint_fit(big_e, hw12)
        ev_offload = catalog.evaluate_checkpoint_fit(offload_e, hw12)
        ev_small = catalog.evaluate_checkpoint_fit(small_e, hw12)
        # 60 GB exceeds 12 GB VRAM + 32 GB RAM pool; 30 GB fits via CPU+VRAM offload; 8.5 GB fits in VRAM
        self.assertFalse(ev_big.fits)
        self.assertTrue(ev_offload.fits)
        self.assertTrue(ev_offload.uses_cpu_offload)
        self.assertTrue(ev_small.fits)
        self.assertFalse(ev_small.uses_cpu_offload)

        # Case 1: requested --gguf BF16 exceeds total VRAM+RAM pool, smaller IQ2_XXS in same repo fits -> auto-adjust!
        with mock.patch.object(deploy, "discover_hf_gguf_candidates", return_value=[ev_small, ev_big]):
            picked = deploy._prompt_custom_repo_choice(
                hw12, deploy._Style(False),
                max_context_cap=262144, non_interactive=True,
                initial_input="unsloth/Qwen3-30B-A3B-GGUF", requested_gguf="BF16",
            )
            self.assertEqual(picked.entry.id, "custom-small-iq2")
            self.assertGreater(picked.target_context, 0)

        # Case 2: NO quant in repo fits total VRAM+RAM pool -> fail fast with ValueError + catalog recommendation!
        with mock.patch.object(deploy, "discover_hf_gguf_candidates", return_value=[ev_big]):
            with self.assertRaises(ValueError) as ctx_err:
                deploy._prompt_custom_repo_choice(
                    hw12, deploy._Style(False),
                    max_context_cap=262144, non_interactive=True,
                    initial_input="unsloth/Qwen3-30B-A3B-GGUF", requested_gguf="BF16",
                )
            self.assertIn("Recommended models", str(ctx_err.exception))

        # Case 3: Defensive guard ensures build_serve_spec never emits --max-model-len 0
        paths = {"model_path": "/tmp/m.gguf", "ple_path": None, "tokenizer_path": None, "dflash_path": None, "dspark_path": None}
        args, _env = deploy.build_serve_spec(ev_big, paths, hw=hw12)
        self.assertGreaterEqual(int(args[args.index("--max-model-len") + 1]), 4096)

    def test_tight_12gb_vram_util_auto_adjust_and_autotune_base_tq4_fallback(self):
        from kaillm import autotune, cli, trust_me_bro

        # 1. estimate_level_feasibility & Base tq4 auto-fallback on 12 GiB RTX 3060 for 9.25 GiB Qwen4 IQ2_XXS
        gpu12 = autotune.detect_gpu_profile(
            device="0",
            gpu_override={
                "compute_capability": "8.6",
                "total_memory_MiB": 12288,
                "free_memory_MiB": 11900,
                "name": "NVIDIA GeForce RTX 3060",
            },
        )
        mod_iq2 = autotune.ModelProfile(
            path="/tmp/Qwen4-35B-A3B-chimachima-kaiPTQ-IQ2_XXS-00001-of-00002.gguf",
            name="Qwen4-35B-A3B-chimachima-kaiPTQ-IQ2_XXS-00001-of-00002.gguf",
            slug="qwen4_iq2_xxs",
            architecture="qwen4exp",
            checkpoint_format="itq",
            vram_weight_bytes=int(9.25 * 1024**3),
            has_mtp=True,
            mtp_layers=1,
            has_engram=True,
            ple_path=None,
            language_model_only=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(autotune, "detect_gpu_profile", return_value=gpu12), \
                 mock.patch.object(autotune, "detect_model_profile", return_value=mod_iq2):
                prof, _ = autotune.run_autotune(
                    "kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ:IQ2_XXS/Qwen4-35B-A3B-chimachima-kaiPTQ-IQ2_XXS-00001-of-00002.gguf",
                    levels=[0, 1, 2, 5],
                    max_model_len=32768,
                    cache_dir=Path(tmp),
                    dry_run=True,
                    force=True,
                )
            by_lvl = {int(e["level"]): e for e in prof["levels"]}
            self.assertTrue(by_lvl[0]["feasibility"]["feasible"], f"Base should auto-fallback to tq4: {by_lvl[0]}")
            self.assertEqual(by_lvl[0]["spec"]["kv_mode"], "tq4")
            self.assertTrue(by_lvl[1]["feasibility"]["feasible"])
            self.assertTrue(by_lvl[2]["feasibility"]["feasible"])
            self.assertTrue(by_lvl[5]["feasibility"]["feasible"])

        # 2. _serve_with_auto_adjust bumps --gpu-memory-utilization 0.90 -> 0.95 on "No available memory for the cache blocks"
        calls: list[list[str]] = []

        class _FakeProc:
            def __init__(self, lines, rc):
                self.stdout = iter(lines)
                self._rc = rc
            def wait(self, timeout=None):
                return self._rc
            def poll(self):
                return self._rc

        def _fake_popen(cmd, **_kw):
            calls.append(list(cmd))
            if len(calls) == 1:
                return _FakeProc(["ValueError: No available memory for the cache blocks.\n"], 1)
            return _FakeProc(["INFO: Application startup complete.\n"], 0)

        with mock.patch.object(cli.subprocess, "Popen", side_effect=_fake_popen), \
             mock.patch("time.sleep", return_value=None):
            rc = cli._serve_with_auto_adjust(
                ["python", "serve.py", "m.gguf", "--gpu-memory-utilization", "0.90", "--max-model-len", "32768"],
                {},
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][calls[1].index("--gpu-memory-utilization") + 1], "0.95")

    def test_6gb_budget_gpu_promotes_dondon_cpu_offload_and_aligns_cli_overhead(self):
        # On 6 GB GTX 1660 SUPER (sm_75), Qwen4 Chimachima IQ2_XXS has no ITQ CPU offload,
        # so catalog must promote Qwen4 Dondon IQ2_XXS (real host-RAM expert offload), while
        # 12 GB RTX 3060 still promotes Chimachima IQ2_XXS.
        hw6 = self._hw("NVIDIA GeForce GTX 1660 SUPER", "7.5", 6144, ram_gib=64.0)
        recs6 = {r.entry.family_id: r for r in catalog.recommend_models(hw6)}
        self.assertIn("qwen4-35b-a3b", recs6)
        q4_6 = recs6["qwen4-35b-a3b"]
        self.assertTrue(q4_6.entry.id.startswith("qwen4-dondon-"))
        self.assertEqual(q4_6.entry.tier, "dondon")
        self.assertTrue(q4_6.uses_cpu_offload)

        # build_serve_spec must emit --spec-tokens 0 for Qwen4 CPU-offload on 6 GB GPU so MTP does not OOM
        s_args6, _ = deploy.build_serve_spec(
            q4_6,
            {"model_path": "/m/q4.gguf", "ple_path": None, "dflash_path": None, "dspark_path": None, "tokenizer_path": None},
            enable_consensus=False,
            hw=hw6,
        )
        self.assertIn("--spec-tokens", s_args6)
        self.assertEqual(s_args6[s_args6.index("--spec-tokens") + 1], "0")

        # Verify cli._auto_kv_cache_bytes uses 1.1 GiB overhead on <= 10 GiB GPUs (matching catalog.py)
        fake_md = {
            "general.architecture": "gemma4",
            "gemma4.block_count": 42,
            "gemma4.attention.head_count": 8,
            "gemma4.attention.head_count_kv": [2] * 42,
            "gemma4.attention.key_length": 512,
            "gemma4.attention.shared_kv_layers": 18,
            "gemma4.context_length": 131072,
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gemma-4-E4B-it-Q3_K_S.gguf"
            p.write_bytes(b"GGUF")
            with mock.patch.object(cli, "_read_gguf_kv_header", return_value=fake_md), \
                 mock.patch.object(cli, "_gguf_vram_weight_bytes", return_value=int(3.60 * 1024**3)):
                kv_bytes, changed = cli._auto_kv_cache_bytes(
                    str(p),
                    8192,
                    {"compute_capability": "7.5", "total_memory_MiB": 6144, "free_memory_MiB": 5754},
                    1,
                    [],
                    256 * 1024**2,
                )
        self.assertTrue(changed)
        self.assertGreaterEqual(kv_bytes, 448 * 1024**2)


if __name__ == "__main__":
    unittest.main()
