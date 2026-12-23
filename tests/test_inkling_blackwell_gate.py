"""The Blackwell switch (inkling/blackwell.py): on for compute capability 12.0 only by default, main's paths elsewhere."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from vllm_gguf_plugin.inkling import blackwell


def cuda(index=0):
    return SimpleNamespace(type="cuda", index=index)


class BlackwellGate(unittest.TestCase):
    def setUp(self):
        blackwell._capability.cache_clear()
        blackwell._device_name.cache_clear()

    def tearDown(self):
        blackwell._capability.cache_clear()
        blackwell._device_name.cache_clear()

    def check(self, capability, env=None):
        blackwell._capability.cache_clear()
        with patch.object(torch.cuda, "get_device_capability", return_value=capability), \
                patch.dict("os.environ", env or {}, clear=True):
            return blackwell.enabled(cuda())

    def test_auto_is_compute_capability_7_5_8_6_12_0_and_12_1(self):
        for capability in ((7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)):
            with self.subTest(capability=capability, mode="default"):
                self.assertTrue(self.check(capability))
            with self.subTest(capability=capability, mode="auto"):
                self.assertTrue(self.check(capability, {blackwell.ENV: "auto"}))
        for capability in ((6, 1), (7, 0), (11, 0)):
            with self.subTest(capability=capability):
                self.assertFalse(self.check(capability))

    def test_turing_and_tensor_core_detection(self):
        cases = (
            ((7, 5), "NVIDIA GeForce RTX 2060", True, True),
            ((7, 5), "Tesla T4", True, True),
            ((7, 5), "Quadro RTX 4000", True, True),
            ((7, 5), "NVIDIA GeForce GTX 1660 SUPER", True, False),
            ((7, 5), "NVIDIA GeForce GTX 1650 Ti", True, False),
            ((7, 5), "NVIDIA T1000", True, False),
            ((8, 6), "NVIDIA GeForce RTX 3090", False, True),
        )
        for cap, name, exp_turing, exp_tc in cases:
            with self.subTest(cap=cap, name=name):
                blackwell._capability.cache_clear()
                blackwell._device_name.cache_clear()
                with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                        patch.object(torch.cuda, "get_device_name", return_value=name), \
                        patch.dict("os.environ", {}, clear=True):
                    self.assertEqual(blackwell.is_turing(cuda()), exp_turing)
                    self.assertEqual(blackwell.has_tensor_cores(cuda()), exp_tc)

    def test_trust_me_bro_levels(self):
        for raw, expected in (("", 0), ("0", 0), ("1", 1), ("2", 2), ("3", 3), ("9", 3), ("true", 1)):
            with patch.dict("os.environ", {"KAILLM_TRUST_ME_BRO": raw}, clear=True):
                self.assertEqual(blackwell.trust_me_bro_level(), expected)

    def test_overrides(self):
        self.assertFalse(self.check((12, 0), {blackwell.ENV: "0"}))
        self.assertFalse(self.check((10, 3), {blackwell.ENV: "0"}))
        for capability, expected in (
            ((8, 6), True), ((8, 9), True), ((9, 0), True),
            ((10, 0), True), ((10, 3), True), ((12, 0), True), ((12, 1), True),
            ((7, 0), False), ((11, 0), False),
        ):
            with self.subTest(capability=capability):
                self.assertEqual(self.check(capability, {blackwell.ENV: "1"}), expected)

    def test_off_while_a_row_stable_verifier_mode_is_enabled(self):
        for name in blackwell.VERIFIER_ENVS:
            for mode in ("auto", "1"):
                with self.subTest(name=name, mode=mode):
                    self.assertFalse(self.check((12, 0), {blackwell.ENV: mode, name: "1"}))
        self.assertTrue(self.check((12, 0), {"KAILLM_INKLING_CHIMA_XS_ROW_STABLE_DS5": "0"}))
        self.assertTrue(self.check((12, 0), {"KAILLM_SPARK_DSPARK5_DRAFT_WINDOW": "1"}))

    def test_off_without_a_cuda_device(self):
        self.assertFalse(blackwell.enabled(torch.zeros(1)))
        self.assertFalse(blackwell.enabled(torch.device("cpu")))
        blackwell._capability.cache_clear()
        with patch.object(torch.cuda, "get_device_capability", side_effect=RuntimeError("no GPU")):
            self.assertFalse(blackwell.enabled(cuda()))
            self.assertFalse(blackwell.enabled(SimpleNamespace(device=torch.device("cuda", 0))))


if __name__ == "__main__":
    unittest.main()
