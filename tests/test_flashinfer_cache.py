# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from unittest.mock import patch

from kaillm import autotune, flashinfer_cache


class FlashInferCacheTests(unittest.TestCase):
    def test_provider_mapping_covers_consumer_and_datacenter_gpus(self):
        self.assertEqual(flashinfer_cache.provider_for_capability("8.0"), "sm80")
        self.assertEqual(flashinfer_cache.provider_for_capability("8.6"), "sm80")
        self.assertEqual(flashinfer_cache.provider_for_capability("8.9"), "sm89")
        self.assertEqual(flashinfer_cache.provider_for_capability("9.0"), "sm90a")
        self.assertEqual(flashinfer_cache.provider_for_capability("10.0"), "sm100a")
        self.assertEqual(flashinfer_cache.provider_for_capability("12.0"), "sm120f")
        self.assertEqual(flashinfer_cache.provider_for_capability("12.1"), "sm121a")
        self.assertIsNone(flashinfer_cache.provider_for_capability("7.5"))
        self.assertIsNone(flashinfer_cache.provider_for_capability("invalid"))

    def test_missing_packages_installs_only_shim_and_matching_arch(self):
        missing = flashinfer_cache.missing_packages(
            "0.7.2", "cu130", ["12.0"], installed={}
        )
        self.assertEqual(
            missing,
            [
                "flashinfer-jit-cache==0.7.2+cu130",
                "flashinfer-jit-cache-sm120f==0.7.2+cu130",
            ],
        )

    def test_missing_packages_skips_already_installed_and_turing(self):
        self.assertEqual(
            flashinfer_cache.missing_packages(
                "0.7.2",
                "cu130",
                ["8.6"],
                installed={
                    "flashinfer-jit-cache": "0.7.2+cu130",
                    "flashinfer-jit-cache-sm80": "0.7.2.post1+cu130",
                },
            ),
            [],
        )
        self.assertEqual(
            flashinfer_cache.missing_packages("0.7.2", "cu130", ["7.5"], installed={}),
            [],
        )

    def test_ensure_installed_skips_when_flashinfer_absent_or_opted_out(self):
        with patch.dict(os.environ, {"KAILLM_SKIP_FLASHINFER_CACHE": "1"}):
            state, _ = flashinfer_cache.ensure_installed()
            self.assertEqual(state, "skipped")
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(flashinfer_cache, "detect_flashinfer_version", return_value=None),
        ):
            os.environ.pop("KAILLM_SKIP_FLASHINFER_CACHE", None)
            state, _ = flashinfer_cache.ensure_installed()
            self.assertEqual(state, "skipped")


class PairedTokenEfficiencyCITests(unittest.TestCase):
    def test_strict_penalty_semantics(self):
        # Consistent 25% inflation -> significant penalty (< 1.0)
        ci = autotune._paired_token_efficiency_ci(
            [100, 120, 90, 110, 80, 100, 95, 105],
            [125, 150, 115, 140, 100, 125, 120, 130],
        )
        self.assertIsNotNone(ci)
        self.assertTrue(ci["significant"])
        self.assertLess(ci["gated_tok_eff"], 0.85)
        self.assertLess(ci["ci95_hi"], 1.0)

        # Shorter outputs NEVER grant a >1.0 bonus
        ci_short = autotune._paired_token_efficiency_ci(
            [120, 130, 110, 140, 100, 120, 115, 125],
            [90, 100, 85, 110, 80, 95, 90, 100],
        )
        self.assertIsNotNone(ci_short)
        self.assertEqual(ci_short["gated_tok_eff"], 1.0)

        # Single-prompt mild noise across 8 prompts (sum 800 vs 820 -> 0.9756, CI spans 1.0) -> 1.0
        ci_noise = autotune._paired_token_efficiency_ci(
            [100, 100, 100, 100, 100, 100, 100, 100],
            [120, 98, 102, 99, 101, 100, 100, 100],
        )
        self.assertIsNotNone(ci_noise)
        self.assertFalse(ci_noise["significant"])
        self.assertEqual(ci_noise["gated_tok_eff"], 1.0)


if __name__ == "__main__":
    unittest.main()
