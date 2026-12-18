import asyncio
from types import SimpleNamespace
import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = ROOT / "runtime-source"
if str(RUNTIME_SRC) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SRC))

from vllm_gguf_plugin import consensus as cs


def _fake_chat_resp(content: str, *, req_id: str = "chatcmpl-1", finish_reason: str = "stop"):
    choice = SimpleNamespace(
        index=0,
        message=SimpleNamespace(content=content, reasoning=None, reasoning_content=None, tool_calls=None),
        finish_reason=finish_reason,
        stop_reason=None,
        logprobs=None,
    )
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=50, total_tokens=60)
    return SimpleNamespace(id=req_id, created=0, model="kaillm", choices=[choice], usage=usage)


class TestCodeVerifyCascade(unittest.TestCase):
    def test_extract_stdio_and_verify(self):
        prompt = (
            "Read two integers A and B and print A+B.\n\n"
            "Sample Input 1\n2 3\n\n"
            "Sample Output 1\n5\n\n"
            "Sample Input 2\n10 20\n\n"
            "Sample Output 2\n30\n"
        )
        spec = cs.extract_prompt_code_examples(prompt)
        self.assertIsNotNone(spec)
        self.assertEqual(spec["kind"], "stdio")
        self.assertEqual(len(spec["cases"]), 2)

        ok_res = cs.verify_python_candidate("a, b = map(int, input().split())\nprint(a + b)\n", spec)
        self.assertEqual(ok_res["passed"], 2)
        self.assertEqual(ok_res["verifiable"], 2)

        bad_res = cs.verify_python_candidate("a, b = map(int, input().split())\nprint(a - b)\n", spec)
        self.assertEqual(bad_res["passed"], 0)
        self.assertIn("wrong output", bad_res["detail"])

    def test_extract_leetcode_func_and_verify(self):
        prompt = (
            "Given an array nums and target, return indices.\n\n"
            "Example 1:\nInput: nums = [2,7,11,15], target = 9\nOutput: [0,1]\n\n"
            "Example 2:\nInput: nums = [3,2,4], target = 6\nOutput: [1,2]\n\n"
            "```python\nclass Solution:\n    def twoSum(self, nums, target):\n        pass\n```\n"
        )
        spec = cs.extract_prompt_code_examples(prompt)
        self.assertIsNotNone(spec)
        self.assertEqual(spec["kind"], "func")
        self.assertEqual(spec["method_hint"], "twoSum")

        good_code = (
            "class Solution:\n"
            "    def twoSum(self, nums, target):\n"
            "        seen = {}\n"
            "        for i, x in enumerate(nums):\n"
            "            if target - x in seen:\n"
            "                return [seen[target - x], i]\n"
            "            seen[x] = i\n"
        )
        res = cs.verify_python_candidate(good_code, spec)
        self.assertEqual(res["passed"], 2)
        self.assertEqual(res["verifiable"], 2)

    def test_non_coding_mcq_returns_none(self):
        mcq = "Which particle mediates the strong nuclear force?\nA) Photon\nB) Gluon\nC) Boson\nD) Graviton\n"
        self.assertIsNone(cs.extract_prompt_code_examples(mcq))

    def test_cascade_fast_pass_launches_single_stream(self):
        prompt = "Print double.\nSample Input 1\n4\nSample Output 1\n8\n"
        req = SimpleNamespace(
            messages=[{"role": "user", "content": prompt}],
            model="kaillm",
            temperature=1.0,
            top_p=0.95,
            stream=False,
            request_id="req-fast",
            tools=None,
        )
        calls = []

        async def fake_original(_self, sub_req, _raw):
            calls.append(sub_req.request_id)
            return _fake_chat_resp("```python\nprint(int(input()) * 2)\n```", req_id=sub_req.request_id)

        cfg = cs.ConsensusConfig(streams=4, strategy="auto", portfolio="diverse", top_logprobs=0, stream_internal=False)
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_original, req, None, cfg, is_chat=True)
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(stats["streams_launched"], 1)
        self.assertEqual(stats["early_stop"], "code_cascade_fast_pass")
        self.assertEqual(stats["code_verify_passed"], 1)
        self.assertIn("* 2", resp.choices[0].message.content)

    def test_cascade_escalates_on_failure_and_cancels_slow_sibling(self):
        prompt = "Print triple.\nSample Input 1\n4\nSample Output 1\n12\n"
        req = SimpleNamespace(
            messages=[{"role": "user", "content": prompt}],
            model="kaillm",
            temperature=1.0,
            top_p=0.95,
            stream=False,
            request_id="req-esc",
            tools=None,
        )
        cancelled_slow = False

        async def fake_original(_self, sub_req, _raw):
            nonlocal cancelled_slow
            rid = sub_req.request_id
            if rid.endswith("-c0"):
                return _fake_chat_resp("```python\nprint(int(input()) * 2)\n```", req_id=rid)
            if rid.endswith("-c1"):
                # Repair stream gets follow-up error message and solves fast
                self.assertEqual(len(sub_req.messages), 3)
                await asyncio.sleep(0.02)
                return _fake_chat_resp("```python\nprint(int(input()) * 3)\n```", req_id=rid)
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled_slow = True
                raise
            return _fake_chat_resp("```python\nprint(0)\n```", req_id=rid)

        cfg = cs.ConsensusConfig(streams=3, strategy="auto", portfolio="diverse", top_logprobs=0, stream_internal=False)
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_original, req, None, cfg, is_chat=True)
        )
        self.assertTrue(cancelled_slow)
        self.assertEqual(stats["early_stop"], "code_cascade_rescue_pass")
        self.assertEqual(stats["winner_index"], 1)
        self.assertIn("* 3", resp.choices[0].message.content)


if __name__ == "__main__":
    unittest.main()
