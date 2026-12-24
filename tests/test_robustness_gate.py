# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the automated pre-release cross-model robustness gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import robustness_gate as rg


class RobustnessGateTests(unittest.TestCase):
    def test_profiles_cover_all_six_distinct_serving_paths(self):
        expected = {"inkling", "qwen4", "glimmer", "mistral5", "exl3_kfc", "public_hf"}
        for profile in ("small-gpu", "blackwell"):
            cases = rg.select_cases(profile)
            self.assertEqual({c.name for c in cases}, expected)
            for c in cases:
                target, extra, deploy_id = rg.resolve_case_target(c)
                self.assertTrue(target)
                self.assertTrue(deploy_id)
                self.assertIsInstance(extra, list)

    def test_case_filter_and_unknown_rejection(self):
        subset = rg.select_cases("small-gpu", "inkling,public_hf")
        self.assertEqual([c.name for c in subset], ["inkling", "public_hf"])
        with self.assertRaises(ValueError):
            rg.select_cases("small-gpu", "does_not_exist")

    def test_uniq4_and_rep16_distinguishes_healthy_vs_looping_text(self):
        healthy = (
            "def lru_cache(capacity: int):\n"
            "    store = {}\n"
            "    order = []\n"
            "    def get(key): return store.get(key)\n"
            "    def put(key, val): store[key] = val\n"
            "    return get, put\n"
        )
        u4_ok, r16_ok = rg.uniq4_and_rep16(healthy)
        self.assertGreater(u4_ok, 0.85)
        self.assertLessEqual(r16_ok, 2)

        looped = ("the quick brown fox jumps over " * 20).strip()
        u4_bad, r16_bad = rg.uniq4_and_rep16(looped)
        self.assertLess(u4_bad, 0.20)
        self.assertGreater(r16_bad, 10)

    def test_parse_kv_tokens_from_log(self):
        log = "INFO: GPU KV cache size: 196,915 tokens\nINFO: ready\n"
        self.assertEqual(rg.parse_kv_tokens_from_log(log), 196915)
        self.assertIsNone(rg.parse_kv_tokens_from_log("no kv line"))

    def test_dry_run_emits_valid_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as td:
            j_out = Path(td) / "gate.json"
            m_out = Path(td) / "gate.md"
            rc = rg.main([
                "--profile", "blackwell",
                "--cases", "inkling,exl3_kfc,public_hf",
                "--dry-run",
                "--json-out", str(j_out),
                "--md-out", str(m_out),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertEqual(rep["total"], 3)
            self.assertEqual(rep["passed"], 3)
            self.assertEqual(rep["failed"], 0)
            md = m_out.read_text(encoding="utf-8")
            self.assertIn("`inkling`", md)
            self.assertIn("`exl3_kfc`", md)
            self.assertIn("`public_hf`", md)


if __name__ == "__main__":
    unittest.main()
