# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `kaillm.autotune`, Pareto frontier selection, profile cache,
and unified benchmark/validation/table-rendering scripts."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(os.environ.get("KAILLM_AUTOTUNE_SCRIPTS_DIR") or (ROOT / "scripts"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaillm import autotune, cli, trust_me_bro as tmb


def _load_module(name: str, path: Path):
    if not path.is_file():
        raise unittest.SkipTest(f"Optional external autotune script not present: {path.name}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_profile() -> dict:
    gpu = autotune.detect_gpu_profile(
        gpu_override={"compute_capability": "12.0", "total_memory_MiB": 32768, "free_memory_MiB": 32500, "name": "RTX 5090"}
    )
    model = autotune.ModelProfile(
        path="/tmp/chimachima.gguf",
        name="Qwen4-35B-A3B-chimachima-Q2_K_S.gguf",
        slug="qwen4_chimachima",
        architecture="qwen4exp",
        checkpoint_format="itq",
        vram_weight_bytes=13 * 2**30,
        has_mtp=True,
        mtp_layers=1,
        has_engram=True,
        ple_path=None,
        language_model_only=True,
    )
    fam = model.as_family()
    # Craft 6 illustrative levels:
    #   L0: exact baseline 100 tok/s, KL=0.0, EAR=1.0, tokens=10000
    #   L1: lossless MTP 170 tok/s, KL=0.0002, EAR=0.999, tokens=10000 -> Pareto!
    #   L3: FP8 KV + prenorm 210 tok/s, KL=0.004, EAR=0.985, tokens=10000 -> Pareto!
    #   L5: TQ4 235 tok/s, KL=0.015, EAR=0.96, tokens=10000 -> Pareto!
    #   L7: raw 260 tok/s, BUT verbose bloat (tokens=15000 -> tok_eff=0.667 -> eff=173.3 tok/s), KL=0.035 -> DOMINATED by L3!
    #   L8: raw 275 tok/s, hmm3 cuts bloat (tokens=9000 -> tok_eff=1.111 -> eff=305.6 tok/s), KL=0.045 -> Pareto!
    #   L9: preemptions=2 -> EXCLUDED from Pareto & selection!
    raw_rows = [
        (0, "ok", {"1": 100.0, "2": 180.0, "4": 310.0, "8": 520.0}, 0.0, 1.0, 0.0, 1.0, 0.94, 10000, 0),
        (1, "ok", {"1": 170.0, "2": 290.0, "4": 480.0, "8": 710.0}, 0.0002, 0.999, 0.0002, 1.0, 0.94, 10000, 0),
        (3, "ok", {"1": 210.0, "2": 370.0, "4": 640.0, "8": 1020.0}, 0.004, 0.985, 0.005, 1.0, 0.94, 10000, 0),
        (5, "ok", {"1": 235.0, "2": 420.0, "4": 740.0, "8": 1210.0}, 0.015, 0.960, 0.014, 0.97, 0.91, 10000, 0),
        (7, "ok", {"1": 260.0, "2": 440.0, "4": 760.0, "8": 1240.0}, 0.035, 0.920, 0.038, 0.92, 0.88, 15000, 0),
        (8, "ok", {"1": 275.0, "2": 480.0, "4": 830.0, "8": 1350.0}, 0.045, 0.910, 0.042, 0.92, 0.88, 9000, 0),
        (9, "preemption", {"1": 295.0, "2": 500.0, "4": 860.0, "8": 1400.0}, 0.060, 0.880, 0.065, 0.85, 0.82, 9500, 2),
    ]
    entries = []
    for lvl, status, b_map, kl_s, ear_s, kl_l, needle, acc, toks, preempt in raw_rows:
        spec = tmb.resolve_trust_me_bro(lvl, family=fam, capability="12.0")
        entries.append({
            "level": lvl,
            "name": spec.name,
            "label": spec.label,
            "risk_tier": spec.risk_tier,
            "spec": spec.to_dict(),
            "status": status,
            "peak_vram_mib": 21500.0,
            "preemptions": preempt,
            "pp8k_tok_s": 5000.0 + lvl * 250.0,
            "batch_tok_s": b_map,
            "kld_short": kl_s,
            "ear_short": ear_s,
            "kld_long": kl_l,
            "ear_long": ear_s,
            "needle_acc": needle,
            "val_acc": acc,
            "val_total_tokens": toks,
            "token_efficiency": None,
        })
    autotune.annotate_pareto_and_derived(entries, target_batch=1)
    profile = {
        "schema_version": autotune.SCHEMA_VERSION,
        "generated_at": "2026-12-15T22:00:00+00:00",
        "mode": "full",
        "max_model_len": 73728,
        "batches": [1, 2, 4, 8],
        "gpu": gpu.to_dict(),
        "model": model.to_dict(),
        "levels": entries,
    }
    profile["recommended_levels"] = autotune.compute_recommended_tiers(profile, target_batch=1)
    return profile


class AutotuneTests(unittest.TestCase):
    def test_parse_levels_and_batches(self):
        self.assertEqual(autotune.parse_levels("0-10"), list(range(11)))
        self.assertEqual(autotune.parse_levels("0,1,3-5,10"), [0, 1, 3, 4, 5, 10])
        self.assertEqual(autotune.parse_batches("1,2,4,8"), [1, 2, 4, 8])
        with self.assertRaises(ValueError):
            autotune.parse_levels("11")
        with self.assertRaises(ValueError):
            autotune.parse_levels("5-2")

    def test_feasibility_shows_vram_relief_from_kv_compression(self):
        gpu_3090 = autotune.detect_gpu_profile(
            gpu_override={"compute_capability": "8.6", "total_memory_MiB": 24576, "free_memory_MiB": 24300, "name": "RTX 3090"}
        )
        doki = autotune.ModelProfile(
            path="/tmp/doki",
            name="Qwen4-35B-A3B-dokidoki-20GB",
            slug="doki20",
            architecture="qwen4exp",
            checkpoint_format="humming",
            vram_weight_bytes=int(19.5 * 2**30),
            has_mtp=False,
            mtp_layers=0,
            has_engram=True,
            ple_path=None,
            language_model_only=True,
        )
        fam = doki.as_family()
        f0 = autotune.estimate_level_feasibility(
            tmb.resolve_trust_me_bro(0, family=fam, capability="8.6"), gpu_3090, doki, max_model_len=73728, max_num_seqs=8
        )
        f5 = autotune.estimate_level_feasibility(
            tmb.resolve_trust_me_bro(5, family=fam, capability="8.6"), gpu_3090, doki, max_model_len=73728, max_num_seqs=8
        )
        # TQ2.5 at L5 drops 1-seq 73k KV bytes by >3x vs BF16 Base!
        self.assertLess(f5["est_kv_1seq_gib"], f0["est_kv_1seq_gib"] * 0.40)
        # Also verify Chimachima 12GB L10 (K=31, FP32 GDN) is feasible on 24 GB RTX 3090!
        chima = autotune.ModelProfile(
            path="/tmp/chima.gguf", name="Chimachima", slug="chima", architecture="qwen4exp",
            checkpoint_format="itq", vram_weight_bytes=int(13.4 * 2**30), has_mtp=True,
            mtp_layers=1, has_engram=True, ple_path=None, language_model_only=True,
        )
        f10_3090 = autotune.estimate_level_feasibility(
            tmb.resolve_trust_me_bro(10, family=chima.as_family(), capability="8.6"),
            gpu_3090, chima, max_model_len=73728, max_num_seqs=8,
        )
        self.assertTrue(f10_3090["feasible"])
        self.assertGreaterEqual(f10_3090["max_feasible_batch"], 8)
        # Verify DFlash2-W4A16 & ngram_gpu feasibility pricing (drops MTP 11th QSA layer -> smaller 1-seq KV!)
        from dataclasses import replace
        sp_mtp = tmb.resolve_trust_me_bro(1, family=chima.as_family(), capability="8.6")
        sp_df = replace(sp_mtp, spec_method="dflash", spec_model=tmb.DFLASH2_DEFAULT_MODEL, spec_tokens=7)
        sp_ng = replace(sp_mtp, spec_method="ngram_gpu", spec_model=None, spec_tokens=5)
        fm = autotune.estimate_level_feasibility(sp_mtp, gpu_3090, chima, max_model_len=73728, max_num_seqs=8)
        fd = autotune.estimate_level_feasibility(sp_df, gpu_3090, chima, max_model_len=73728, max_num_seqs=8)
        fn = autotune.estimate_level_feasibility(sp_ng, gpu_3090, chima, max_model_len=73728, max_num_seqs=8)
        self.assertLess(fd["est_kv_1seq_gib"], fm["est_kv_1seq_gib"])
        self.assertGreater(fn["est_available_kv_gib"], fd["est_available_kv_gib"])
        # Verify KAILLM_GDN_SINGLE_SLOT=1 halves GDN recurrent state VRAM vs Base (slot=2)!
        sp_base = tmb.resolve_trust_me_bro(0, family=chima.as_family(), capability="8.6")
        fb = autotune.estimate_level_feasibility(sp_base, gpu_3090, chima, max_model_len=73728, max_num_seqs=8)
        sp_gdn1 = replace(sp_base, environment={**sp_base.environment, "KAILLM_GDN_SINGLE_SLOT": "1"})
        fg1 = autotune.estimate_level_feasibility(sp_gdn1, gpu_3090, chima, max_model_len=73728, max_num_seqs=8)
        self.assertLess(fg1["est_gdn_gib"], fb["est_gdn_gib"] * 0.55)
        self.assertGreater(fg1["est_available_kv_gib"], fb["est_available_kv_gib"])

    def test_pareto_frontier_token_efficiency_and_budget_selection(self):
        prof = _synthetic_profile()
        by_lvl = {e["level"]: e for e in prof["levels"]}

        # L7 has raw 260 tok/s, but 15k tokens vs 10k baseline -> tok_eff = 0.6667 -> eff = 173.33 tok/s
        # L3 has eff = 210.0 tok/s AND lower KL (0.005 vs 0.038), so L7 MUST be dominated!
        self.assertAlmostEqual(by_lvl[7]["token_efficiency"], 10000 / 15000, places=3)
        self.assertFalse(by_lvl[7]["pareto_optimal"])
        # L9 had preemptions=2 -> excluded from Pareto!
        self.assertFalse(by_lvl[9]["pareto_optimal"])
        # L0, L1, L3, L5, L8 are all Pareto-optimal!
        for lvl in (0, 1, 3, 5, 8):
            self.assertTrue(by_lvl[lvl]["pareto_optimal"], f"Expected L{lvl} Pareto-optimal")

        # L8 generated fewer tokens (9k vs 10k -> raw 1.111x), BUT strict penalty semantics cap
        # token_efficiency at <= 1.000 (no bonus for short/premature stops!) -> eff B=1 = 275.0 tok/s
        self.assertAlmostEqual(by_lvl[8]["raw_token_efficiency"], 10000 / 9000, places=3)
        self.assertEqual(by_lvl[8]["token_efficiency"], 1.0)
        self.assertAlmostEqual(by_lvl[8]["batch_effective_tok_s"]["1"], 275.0, places=1)

        # Budget-constrained selection
        self.assertEqual(autotune.select_best_level(prof, max_kld=0.001)["level"], 1)
        self.assertEqual(autotune.select_best_level(prof, max_kld=0.006)["level"], 3)
        self.assertEqual(autotune.select_best_level(prof, max_kld=0.02)["level"], 5)
        self.assertEqual(autotune.select_best_level(prof, max_kld=0.05)["level"], 8)
        # Unconstrained still rejects preempted L9 and selects L8!
        self.assertEqual(autotune.select_best_level(prof)["level"], 8)

    def test_cache_roundtrip_and_table_rendering(self):
        prof = _synthetic_profile()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cache" / "rtx5090__chima.json"
            autotune.save_profile(prof, p)
            loaded = autotune.load_profile(p)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["schema_version"], autotune.SCHEMA_VERSION)
            self.assertEqual(loaded["recommended_levels"]["balanced_kl02"], 5)

            md = autotune.render_markdown_table(loaded)
            csv_txt = autotune.render_csv_table(loaded)
            self.assertIn("| L5 |", md)
            self.assertIn("| Base |", md)
            self.assertIn("Table 1 — Configuration", md)
            self.assertIn("Table 2 — Effective Decode Throughput", md)
            self.assertIn("Table 3 — Speedups & Raw Decode Throughput", md)
            self.assertIn("Table 4 — Prefill Throughput & Runtime Health", md)
            self.assertIn("Table 5 — Accuracy, LongCtx Quality & Natural-Chat Diversity", md)
            self.assertIn("Effective Decode B=1", md)
            self.assertIn("Raw Decode B=1", md)
            self.assertIn("| Speculator |", md)
            self.assertIn("LongCtx Acc", md)
            self.assertIn("★", md)
            for line in md.splitlines():
                if line.startswith("|") and line.endswith("|"):
                    ncols = len([c for c in line.strip("|").split("|")])
                    self.assertLessEqual(ncols, 8, f"Autotune table exceeds 8 cols ({ncols}): {line}")
            self.assertIn("token_efficiency", csv_txt)
            self.assertIn("prefill_b1_tok_s", csv_txt)
            self.assertIn("long_ctx_acc", csv_txt)
            self.assertIn("pure_nc65_k12_tq25", csv_txt)

    def test_cli_autotune_dry_run_and_render_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli.main([
                "autotune",
                "kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ:Qwen4-35B-A3B-chimachima-kaiPTQ-Q2_K_S.gguf",
                "--compute-capability", "8.6",
                "--levels", "0,1,3,5,10",
                "--out", tmp,
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            out_files = list(Path(tmp).glob("*.md"))
            self.assertEqual(len(out_files), 1)
            self.assertIn("L10", out_files[0].read_text(encoding="utf-8"))

    def test_fast_val_fp64_metrics_and_bootstrap(self):
        fv = _load_module("run_fast_val", SCRIPTS_DIR / "run_fast_val.py")
        # Identical distributions -> EAR = 1.0, KLD = 0.0
        ids = [10, 20, 30]
        lps = [-0.5, -1.2, -2.5]
        ear, kld = fv.fp64_ear_kld_from_logprobs(ids, lps, {10: -0.5, 20: -1.2, 30: -2.5})
        self.assertAlmostEqual(ear, 1.0, places=6)
        self.assertAlmostEqual(kld, 0.0, places=6)

        # Shifted distribution -> EAR < 1.0, KLD > 0.0
        ear2, kld2 = fv.fp64_ear_kld_from_logprobs(ids, lps, {10: -2.0, 20: -0.4, 30: -2.5})
        self.assertLess(ear2, 0.9)
        self.assertGreater(kld2, 0.1)

        # Paired bootstrap CI
        ci = fv.paired_bootstrap_ci([0.02, 0.03, 0.04, 0.05], [0.01, 0.01, 0.01, 0.01])
        self.assertAlmostEqual(ci["mean_delta"], 0.025, places=4)
        self.assertGreater(ci["ci95_lo"], 0.0)
        self.assertLessEqual(ci["ci95_lo"], ci["ci95_hi"])
        # _server_root strips trailing /v1 for /tokenize & /detokenize
        self.assertEqual(fv._server_root("http://127.0.0.1:8000/v1/"), "http://127.0.0.1:8000")
        self.assertEqual(fv._server_root("http://127.0.0.1:8000"), "http://127.0.0.1:8000")

    def test_speed_matrix_disjoint_prompts_across_batches(self):
        sm = _load_module("run_speed_matrix", SCRIPTS_DIR / "run_speed_matrix.py")
        self.assertEqual(sm._server_root("http://127.0.0.1:8000/v1"), "http://127.0.0.1:8000")
        # Offline fallback path (server unreachable -> disjoint char slices + unique batch_tag/nonce)
        p_b1 = sm.build_distinct_prompts("http://127.0.0.1:1", "kaillm", 1, 256, batch_tag="B1", offset_seed=1)
        p_b2 = sm.build_distinct_prompts("http://127.0.0.1:1", "kaillm", 2, 256, batch_tag="B2", offset_seed=2)
        all_prefixes = [p[0][:120] for p in p_b1 + p_b2]
        self.assertEqual(len(set(all_prefixes)), 3)
        # Unique 8-gram diversity ratio distinguishes authentic prose from repetition loops
        authentic = " ".join(f"token_{i}" for i in range(60))
        looping = ("repeat pattern alpha beta gamma delta epsilon zeta " * 20)
        self.assertEqual(sm.unique_ngram_ratio(authentic, n=8), 1.0)
        self.assertLess(sm.unique_ngram_ratio(looping, n=8), 0.15)

    def test_token_efficiency_paired_ci_gates_lossless_noise(self):
        fv = _load_module("run_fast_val", SCRIPTS_DIR / "run_fast_val.py")
        base_items = [{"id": f"t{i}", "completion_tokens": 1000 + (i % 3) * 100} for i in range(20)]
        # Noisy half-up/half-down items (1.0 lies inside 95% CI -> gated to 1.0)
        noisy_items = [{"id": f"t{i}", "completion_tokens": (800 if i % 2 == 0 else 1250) + (i % 3) * 100} for i in range(20)]
        ci_noisy = fv.paired_token_efficiency_ci(noisy_items, base_items)
        self.assertFalse(ci_noisy["significant"])
        self.assertEqual(ci_noisy["gated_tok_eff"], 1.0)
        # Consistent 25% token reduction -> NEVER gets >1.0x bonus (strictly capped at 1.000!)
        tight_items = [{"id": f"t{i}", "completion_tokens": int((1000 + (i % 3) * 100) * 0.75)} for i in range(20)]
        ci_tight = fv.paired_token_efficiency_ci(tight_items, base_items)
        self.assertGreater(ci_tight["raw_tok_eff"], 1.30)
        self.assertEqual(ci_tight["gated_tok_eff"], 1.0)
        # Consistent 35% token inflation -> strictly penalized (< 0.75)!
        bloated_items = [{"id": f"t{i}", "completion_tokens": int((1000 + (i % 3) * 100) * 1.35)} for i in range(20)]
        ci_bloated = fv.paired_token_efficiency_ci(bloated_items, base_items)
        self.assertTrue(ci_bloated["significant"])
        self.assertLess(ci_bloated["gated_tok_eff"], 0.75)

    def test_host_ram_cgroup_detection_and_engram_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v2_max = root / "memory.max"
            v2_cur = root / "memory.current"
            meminfo = root / "meminfo"
            # Host reports 512 GiB free, but cgroup v2 caps container at 98 GiB (2 GiB used -> 96 GiB avail)
            meminfo.write_text("MemTotal:       536870912 kB\nMemAvailable:   524288000 kB\n", encoding="utf-8")
            v2_max.write_text(str(98 * 2**30), encoding="utf-8")
            v2_cur.write_text(str(2 * 2**30), encoding="utf-8")
            ram_tight = autotune.detect_available_host_ram_gib(
                cgroup_v2_max=v2_max, cgroup_v2_cur=v2_cur,
                cgroup_v1_max=root / "none1", cgroup_v1_cur=root / "none2",
                proc_meminfo=meminfo,
            )
            self.assertAlmostEqual(ram_tight, 96.0, places=1)
            self.assertEqual(autotune.recommended_engram_pin(ram_tight), "0")

            # Unlimited cgroup ("max") falls back cleanly to MemAvailable (500 GiB >= 110 GiB -> pin=1)
            v2_max.write_text("max\n", encoding="utf-8")
            ram_big = autotune.detect_available_host_ram_gib(
                cgroup_v2_max=v2_max, cgroup_v2_cur=v2_cur,
                cgroup_v1_max=root / "none1", cgroup_v1_cur=root / "none2",
                proc_meminfo=meminfo,
            )
            self.assertAlmostEqual(ram_big, 500.0, places=1)
            self.assertEqual(autotune.recommended_engram_pin(ram_big), "1")

    def test_render_tables_end_to_end_md_csv_html(self):
        rt = _load_module("render_tables", SCRIPTS_DIR / "render_tables.py")
        prof = _synthetic_profile()
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            out_dir = Path(tmp) / "tables"
            res_dir.mkdir()
            autotune.save_profile(prof, res_dir / "rtx5090__chima.json")
            rc = rt.main(["--results-dir", str(res_dir), "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "all_tables.md").is_file())
            self.assertTrue((out_dir / "all_results.csv").is_file())
            self.assertTrue((out_dir / "all_tables.html").is_file())
            html_txt = (out_dir / "all_tables.html").read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", html_txt)
            self.assertIn("★ Pareto", html_txt)

    def test_near_lossless_upward_token_efficiency_clamp_and_b8_footer(self):
        gpu = autotune.detect_gpu_profile(
            gpu_override={"compute_capability": "12.0", "total_memory_MiB": 32768, "free_memory_MiB": 32500, "name": "RTX 5090"}
        )
        model = autotune.ModelProfile(
            path="/tmp/chimachima.gguf",
            name="Qwen4-35B-A3B-Chimachima-12GB",
            slug="qwen4_chimachima",
            architecture="qwen4exp",
            checkpoint_format="itq",
            vram_weight_bytes=0,
            has_mtp=True,
            mtp_layers=1,
            has_engram=True,
            ple_path=None,
            language_model_only=True,
        )
        fam = model.as_family()
        rows = [
            # (lvl, b_map, b_st, b_pre, kld_s, kld_l, ear_s, acc, raw_te, ci_sig)
            (0, {"1": 178.0, "8": 809.0}, {}, {"1": 0, "8": 1}, 0.0, 0.0, 0.9075, 0.735, 1.0, False),
            (2, {"1": 482.6}, {"8": "kv_exceeds_vram"}, {"1": 0}, 0.0, 0.0023, 0.9078, 0.735, 1.22, True),
            (4, {"1": 473.8, "8": 1560.9}, {}, {"1": 0, "8": 0}, 0.0013, 0.0022, 0.9070, 0.765, 1.35, True),
            (9, {"1": 579.1, "8": 1982.3}, {}, {"1": 0, "8": 0}, 0.0309, 0.0207, 0.8920, 0.735, 1.25, True),
            (10, {"1": 650.5, "8": 2195.1}, {}, {"1": 0, "8": 0}, 0.2522, 0.1443, 0.8126, 0.647, 0.589, True),
        ]
        entries = []
        for lvl, b_map, b_st, b_pre, ks, kl, ear, acc, raw_te, sig in rows:
            sp = tmb.resolve_trust_me_bro(lvl, family=fam, capability="12.0")
            sp_d = sp.to_dict()
            if lvl in (2, 4):
                # Explicitly test upward-noise clamp when loop_breaker is off
                sp_d["loop_breaker"] = "off"
            entries.append({
                "level": lvl,
                "name": sp.name,
                "label": sp.label,
                "risk_tier": sp.risk_tier,
                "spec": sp_d,
                "status": "ok",
                "peak_vram_mib": 30000.0,
                "preemptions": sum(b_pre.values()),
                "batch_preemptions": b_pre,
                "batch_status": b_st,
                "batch_tok_s": b_map,
                "kld_short": ks,
                "ear_short": ear,
                "kld_long": kl,
                "ear_long": 1.0 if lvl == 0 else (0.998 if lvl <= 4 else 0.96),
                "needle_acc": 1.0,
                "val_acc": acc,
                "raw_token_efficiency": raw_te,
                "token_efficiency": raw_te if sig else 1.0,
                "token_efficiency_ci95": {
                    "n": 34,
                    "significant": sig,
                    "raw_tok_eff": raw_te,
                    "ci95_hi": 0.72 if raw_te < 0.7 else 1.40,
                },
            })
        autotune.annotate_pareto_and_derived(entries, target_batch=1)
        by_lvl = {e["level"]: e for e in entries}
        # L4 upward noise 1.35x strictly capped at 1.0x!
        self.assertEqual(by_lvl[4]["token_efficiency"], 1.0)
        self.assertAlmostEqual(by_lvl[4]["raw_token_efficiency"], 1.35, places=2)
        # L9 (even with loop_breaker=strong & raw_te=1.25x!) strictly capped at 1.0x -> Eff B=1 = 579.1!
        self.assertEqual(by_lvl[9]["token_efficiency"], 1.0)
        self.assertAlmostEqual(by_lvl[9]["batch_effective_tok_s"]["1"], 579.1, places=1)
        self.assertTrue(by_lvl[9]["pareto_optimal"])
        # L10 genuine CoT inflation (0.589x) preserved -> Eff B=1 = 383.1 < L9's 579.1 -> NOT Pareto!
        self.assertAlmostEqual(by_lvl[10]["token_efficiency"], 0.589, places=3)
        self.assertFalse(by_lvl[10]["pareto_optimal"])

        prof = {
            "schema_version": autotune.SCHEMA_VERSION,
            "mode": "full",
            "max_model_len": 73728,
            "gpu": gpu.to_dict(),
            "model": model.to_dict(),
            "levels": entries,
        }
        prof["recommended_levels"] = autotune.compute_recommended_tiers(prof, target_batch=1)
        self.assertEqual(prof["recommended_levels"]["near_lossless_kl005"], 2)
        self.assertEqual(prof["recommended_levels"]["consensus_ready"], 9)
        self.assertEqual(prof["recommended_levels"]["max_speed"], 9)

        md = autotune.render_markdown_table(prof)
        # Unknown weight (0 bytes) omitted cleanly; B=8 zero-preemption footer surfaces L4 over KV-OOM L2!
        self.assertNotIn("0.00 GiB", md)
        self.assertIn("Recommended operating points (Decode B=8, zero-preemption)", md)
        self.assertIn("`near_lossless_kl005` → **L4**", md)

    def test_long_ctx_60pt_suite_generation_and_grading(self):
        fv = _load_module("run_fast_val", SCRIPTS_DIR / "run_fast_val.py")
        hay_ids = list(range(1, 20000))
        # Deterministic word-level mock tokenizer/detokenizer for offline unit test
        vocab: dict[str, int] = {}
        rev: dict[int, str] = {}

        def _tok(txt: str) -> list[int]:
            out = []
            for w in txt.split(" "):
                if w not in vocab:
                    tid = 100000 + len(vocab)
                    vocab[w] = tid
                    rev[tid] = w
                out.append(vocab[w])
            return out

        def _detok(ids: list[int]) -> str:
            return " ".join(rev.get(i, f"h{i}") for i in ids)

        total_pts = 0
        for L in (16384, 32768, 57344):
            for fam in fv.LONG_CTX_FAMILIES:
                spec = fv._build_long_ctx_spec(fam, L)
                total_pts += spec["points"]
                prompt = fv._scatter_spec_into_prompt(spec, hay_ids, tokenize_fn=_tok, detokenize_fn=_detok)
                self.assertIsNotNone(prompt)
                # Every expected record must survive scattering into the prompt
                for _, rec in spec["placements"]:
                    self.assertIn(rec, prompt)

                # Perfect JSON response (even wrapped in prose + markdown fence) scores full points
                resp_ok = "Step-by-step check complete.\n```json\n" + json.dumps(spec["expected"]) + "\n```"
                g_ok = fv.grade_long_ctx_response(fam, spec["expected"], resp_ok)
                self.assertEqual(g_ok["earned"], spec["points"])
                self.assertEqual(g_ok["total"], spec["points"])

                # Partial corruption earns exact partial credit
                bad = dict(spec["expected"])
                first_k = next(iter(bad))
                bad[first_k] = -999999 if isinstance(bad[first_k], int) else "WRONG"
                g_part = fv.grade_long_ctx_response(fam, spec["expected"], json.dumps(bad))
                self.assertEqual(g_part["earned"], spec["points"] - 1)

                # Truncated/unparseable response scores 0 cleanly
                g_zero = fv.grade_long_ctx_response(fam, spec["expected"], "Thinking... truncated before JSON")
                self.assertEqual(g_zero["earned"], 0)
        # Exactly 60 partial-credit points across 3 lengths x 4 families (20 per length)!
        self.assertEqual(total_pts, 60)

    def test_select_spaced_10_levels_dp_drops_flat_and_dominated(self):
        base = {
            "id": "base", "name": "base", "level": 0, "status": "ok",
            "batch_tok_s": {"1": 450.0, "8": 1400.0}, "preemptions": 0,
            "kld_short": 0.10, "delta_kld_short": 0.0, "token_efficiency": 1.0,
        }
        # 18 candidates spanning 1.04x..3.20x over Base:
        #   - 5 clustered flat points around 1.04x..1.09x
        #   - 10 well-spaced Pareto points from 1.15x..3.20x
        #   - 1 dominated point (slower AND worse KL)
        #   - 1 preempted point (fast, but preemptions=2)
        #   - 1 CoT-inflated cliff (raw 3.6x, but tok_eff=0.58 -> excluded!)
        cands = []
        raw_specs = [
            ("flat_a", 468.0, 0.0005, 1.0, 0),
            ("flat_b", 473.0, 0.0008, 1.0, 0),
            ("flat_c", 479.0, 0.0011, 1.0, 0),
            ("flat_d", 485.0, 0.0014, 1.0, 0),
            ("p1", 518.0, 0.002, 1.0, 0),   # 1.15x
            ("p2", 585.0, 0.004, 1.0, 0),   # 1.30x
            ("dom", 560.0, 0.012, 1.0, 0),  # dominated by p2!
            ("p3", 660.0, 0.007, 1.0, 0),   # 1.47x
            ("p4", 745.0, 0.011, 1.0, 0),   # 1.66x
            ("p5", 840.0, 0.016, 1.0, 0),   # 1.87x
            ("p6", 945.0, 0.022, 1.0, 0),   # 2.10x
            ("p7", 1060.0, 0.030, 1.0, 0),  # 2.36x
            ("p8", 1190.0, 0.042, 1.0, 0),  # 2.64x
            ("p9", 1315.0, 0.058, 1.0, 0),  # 2.92x
            ("p10", 1440.0, 0.080, 1.0, 0), # 3.20x
            ("preempt_bad", 1520.0, 0.050, 1.0, 2),
            ("cot_cliff", 1620.0, 0.150, 0.58, 0),
        ]
        for cid, spd, dkl, te, pre in raw_specs:
            cands.append({
                "id": cid, "name": cid, "status": "ok",
                "batch_tok_s": {"1": spd}, "preemptions": pre,
                "delta_kld_short": dkl, "token_efficiency": te,
            })

        res = autotune.select_spaced_10_levels(base, cands, n_levels=10, target_batch=1, min_step_gain=0.05)
        picked_ids = [e["id"] for e in res["selected"]]
        self.assertEqual(len(picked_ids), 10)
        # DP must drop flat_a..flat_d, dominated, preempted, and CoT-cliff -> picks exact p1..p10!
        self.assertEqual(picked_ids, [f"p{i}" for i in range(1, 11)])
        self.assertGreater(res["min_step_ratio"], 1.08)
        self.assertAlmostEqual(res["max_speedup"], 3.2, places=2)
        self.assertEqual(res["flat_steps"], [])

        # Check gap detection when middle points are missing
        sparse_cands = [c for c in cands if c["id"] in ("p1", "p2", "p8", "p10")]
        res_gap = autotune.select_spaced_10_levels(base, sparse_cands, n_levels=4, target_batch=1)
        self.assertTrue(len(res_gap["gaps"]) >= 1)

    def test_phase2b_probe_pool_and_probe_script_markdown(self):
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
        for fmt, cap in (("itq", "12.0"), ("gguf", "8.6"), ("humming", "12.0"), ("humming", "8.6")):
            fam = {"architecture": "qwen4exp", "format": "humming" if fmt == "humming" else "gguf",
                   "humming": fmt == "humming", "itq": fmt == "itq", "mtp_layers": 0 if fmt == "humming" else 1}
            pool = autotune.build_phase2b_probe_pool(family=fam, capability=cap)
            self.assertGreaterEqual(len(pool), 12)
            self.assertEqual(pool[0]["id"], "base")
            self.assertNotIn("KAILLM_ACT_QUANT_MTP", pool[0]["environment"])
            # Confirm 100% #375/#376/#533 compliance: ZERO target weight mod, ZERO target pruning,
            # full top_k=8, FP32 GDN, QSA >= 128, bounded noncrit_gap > 0, never window prefill!
            for c in pool:
                env = c["environment"]
                self.assertGreaterEqual(int(env["KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M"]), 16)
                self.assertIn("KAILLM_QWEN4_KV_MODE", env)
                self.assertEqual(env.get("KAILLM_ACT_QUANT_DENSE_FP8"), "off")
                self.assertEqual(env.get("KAILLM_ACT_QUANT_DENSE_HADAMARD"), "0")
                self.assertEqual(env.get("KAILLM_QWEN4_MOE_TOPK"), "8")
                self.assertEqual(env.get("KAILLM_T2_Q4_DENSE"), "0")
                self.assertEqual(env.get("KAILLM_T2_Q4_LMHEAD"), "0")
                self.assertEqual(c.get("mamba_ssm_cache_dtype"), "auto")
                self.assertGreaterEqual(int(c["qsa_budget"]), 128)
                self.assertNotEqual(env.get("KAILLM_QWEN4_QSA_PREFILL_MODE"), "window")
                if "KAILLM_T2_SPEC_NONCRIT_GAP" in env:
                    self.assertGreater(float(env["KAILLM_T2_SPEC_NONCRIT_GAP"]), 0.0)
                if "KAILLM_ACT_QUANT_DENSE_PREFILL_TC" in env:
                    self.assertNotEqual(fmt, "humming")
                    self.assertIn(env["KAILLM_ACT_QUANT_DENSE_PREFILL_TC"], {"bf16", "auto", "fp8", "int8"})
                for fk in forbidden_target_keys:
                    self.assertNotIn(fk, env, f"Forbidden target flag {fk} in {c['id']}")
                self.assertLessEqual(int(c["spec_tokens"]), 31)

        pc = _load_module("probe_candidates", SCRIPTS_DIR / "probe_candidates.py")
        if str(ROOT / "runtime-source") not in sys.path:
            sys.path.insert(0, str(ROOT / "runtime-source"))
        from vllm_gguf_plugin import serve as _serve
        serve_parser = _serve.parser()
        for c in pool:
            argv = pc.build_probe_serve_argv(c, model="/tmp/m.gguf", max_model_len=73728, max_num_seqs=8)
            self.assertIn("--spec-tokens", argv)
            self.assertNotIn("--num-speculative-tokens", argv)
            parsed = serve_parser.parse_args(argv[4:])
            self.assertEqual(parsed.model, "/tmp/m.gguf")
        # Confirm DFlash2 & NgramGPU probe candidates exist in pool and parse cleanly!
        c_ids = {c["id"] for c in pool}
        self.assertIn("df01_dflash_lossless_k7_k8v4", c_ids)
        self.assertIn("ng01_ngram_gpu_lossless_k5_k8v4", c_ids)
        # Also verify native --mamba-ssm-cache-dtype flag parses directly in serve.py!
        parsed_ssm = serve_parser.parse_args(["/tmp/m.gguf", "--mamba-ssm-cache-dtype", "float16"])
        self.assertEqual(parsed_ssm.mamba_ssm_cache_dtype, "float16")
        base = {"id": "base", "status": "ok", "batch_tok_s": {"1": 400.0}, "pp8k_tok_s": 10000.0, "preemptions": 0, "delta_kld_short": 0.0}
        c1 = {"id": "p01", "status": "ok", "batch_tok_s": {"1": 520.0}, "pp8k_tok_s": 12000.0, "preemptions": 0, "delta_kld_short": 0.002}
        sp = autotune.select_spaced_10_levels(base, [c1], n_levels=1)
        md = pc.render_probe_markdown(base, [c1], sp)
        self.assertIn("| `base` | Base |", md)
        self.assertIn("| `p01` | L1 |", md)
        self.assertIn("LongCtx 16k", md)

    def test_stop_server_handles_slow_sigkill_teardown_without_raising(self):
        import subprocess
        from unittest import mock

        class _StubProc:
            def __init__(self):
                self.pid = 999999
                self.terminated = False
                self.killed = False
                self.wait_calls = []

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                raise subprocess.TimeoutExpired(cmd=["kaillm", "serve"], timeout=timeout or 0.0)

        proc = _StubProc()
        with mock.patch("kaillm.autotune.os.getpgid", side_effect=ProcessLookupError):
            autotune._stop_server(proc, term_timeout_s=0.1, kill_timeout_s=0.2)
        self.assertTrue(proc.terminated)
        self.assertTrue(proc.killed)
        self.assertEqual(proc.wait_calls, [0.1, 0.2])

        # Also verify process-group killpg is invoked when child owns its own session pgid
        proc2 = _StubProc()
        with mock.patch("kaillm.autotune.os.getpgid", return_value=proc2.pid), \
             mock.patch("kaillm.autotune.os.killpg") as m_killpg:
            autotune._stop_server(proc2, term_timeout_s=0.1, kill_timeout_s=0.2)
        self.assertEqual(m_killpg.call_count, 2)
        self.assertEqual(proc2.wait_calls, [0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
