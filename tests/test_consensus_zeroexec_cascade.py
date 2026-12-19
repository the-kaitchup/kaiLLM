import asyncio
from types import SimpleNamespace
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = ROOT / "runtime-source"
if str(RUNTIME_SRC) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SRC))

from vllm_gguf_plugin import consensus as cs


def _fake_resp(content: str, *, req_id: str = "chatcmpl-1", comp_tokens: int = 1000, finish_reason: str = "stop"):
    choice = SimpleNamespace(
        index=0,
        message=SimpleNamespace(content=content, reasoning=None, reasoning_content=None, tool_calls=None),
        finish_reason=finish_reason,
        stop_reason=None,
        logprobs=None,
    )
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=comp_tokens, total_tokens=100 + comp_tokens)
    return SimpleNamespace(id=req_id, created=0, model="kaillm", choices=[choice], usage=usage)


class TestZeroExecCodingConsensus(unittest.TestCase):
    def test_ast_quorum_cancels_slow_straggler(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Solve sum of array in Python."}],
            model="kaillm",
            temperature=0.7,
            top_p=0.95,
            stream=False,
            request_id="req-astq",
            tools=None,
        )
        cancelled_slow = False

        async def fake_orig(_self, sub_req, _raw):
            nonlocal cancelled_slow
            rid = sub_req.request_id
            if rid.endswith("-c0"):
                code0 = (
                    "```python\n"
                    "def solve(arr):\n"
                    "    total = 0\n"
                    "    for value in arr:\n"
                    "        if value > 0:\n"
                    "            total += value\n"
                    "    return total\n"
                    "```"
                )
                return _fake_resp(code0, req_id=rid, comp_tokens=500)
            if rid.endswith("-c1"):
                await asyncio.sleep(0.01)
                code1 = (
                    "```python\n"
                    "def solve(arr):\n"
                    "    total = 0\n"
                    "    for val in arr:\n"
                    "        if val > 0:\n"
                    "            total += val\n"
                    "    return total\n"
                    "```"
                )
                return _fake_resp(code1, req_id=rid, comp_tokens=600)
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled_slow = True
                raise
            return _fake_resp("```python\nprint(0)\n```", req_id=rid, comp_tokens=90000)

        cfg = cs.ConsensusConfig(streams=3, strategy="auto", early_stop=True, top_logprobs=0, stream_internal=False)
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_orig, req, None, cfg, is_chat=True)
        )
        self.assertTrue(cancelled_slow)
        self.assertEqual(stats["early_stop"], "code_ast_quorum")
        self.assertEqual(stats["streams_completed"], 2)
        self.assertIn("total +=", resp.choices[0].message.content)

    def test_confidence_cascade_fast_pass_runs_one_stream(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Solve sum of array in Python."}],
            model="kaillm",
            temperature=0.7,
            top_p=0.95,
            stream=False,
            request_id="req-cfast",
            tools=None,
        )
        calls = []

        async def fake_orig(_self, sub_req, _raw):
            calls.append(sub_req.request_id)
            return _fake_resp("```python\ndef solve(a):\n    return sum(a)\n```", req_id=sub_req.request_id, comp_tokens=8000)

        cfg = cs.ConsensusConfig(
            streams=3, strategy="auto", confidence_cascade=True, cascade_max_tok=22000,
            top_logprobs=0, stream_internal=False,
        )
        _, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_orig, req, None, cfg, is_chat=True)
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(stats["streams_launched"], 1)
        self.assertEqual(stats["early_stop"], "confidence_cascade_fast_pass")

    def test_confidence_cascade_escalates_on_long_stage1(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Hard DP problem in Python."}],
            model="kaillm",
            temperature=0.7,
            top_p=0.95,
            stream=False,
            request_id="req-cesc",
            tools=None,
            chat_template_kwargs={"reasoning_effort": "xhigh"},
        )
        efforts = {}

        async def fake_orig(_self, sub_req, _raw):
            rid = sub_req.request_id
            efforts[rid] = (sub_req.chat_template_kwargs or {}).get("reasoning_effort")
            if rid.endswith("-c0"):
                return _fake_resp("```python\ndef solve(a):\n    return 1\n```", req_id=rid, comp_tokens=35000)
            return _fake_resp("```python\ndef solve(a):\n    return sum(a)\n```", req_id=rid, comp_tokens=6000)

        cfg = cs.ConsensusConfig(
            streams=3, strategy="auto", confidence_cascade=True, cascade_max_tok=22000,
            cascade_rescue_effort="high", top_logprobs=0, stream_internal=False,
        )
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_orig, req, None, cfg, is_chat=True)
        )
        self.assertEqual(stats["streams_launched"], 3)
        self.assertEqual(efforts["req-cesc-c0"], "xhigh")
        self.assertEqual(efforts["req-cesc-c1"], "high")
        self.assertIn("sum(a)", resp.choices[0].message.content)

    def test_request_override_preserves_cascade_and_judge_fields(self):
        base = cs.ConsensusConfig(
            streams=5,
            code_ast_quorum=0.75,
            confidence_cascade=True,
            cascade_max_tok=10000,
            cascade_min_conf=8.3,
            cascade_stage1_effort="high",
            cascade_rescue_effort="high",
            cascade_stream_max_tok=32768,
            code_self_judge=True,
        )
        req = SimpleNamespace(vllm_xargs=None)
        eff = cs._request_override_config(req, None, base)
        self.assertTrue(eff.confidence_cascade)
        self.assertEqual(eff.cascade_max_tok, 10000)
        self.assertAlmostEqual(eff.cascade_min_conf, 8.3)
        self.assertEqual(eff.cascade_stage1_effort, "high")
        self.assertEqual(eff.cascade_rescue_effort, "high")
        self.assertEqual(eff.cascade_stream_max_tok, 32768)
        self.assertAlmostEqual(eff.code_ast_quorum, 0.75)
        self.assertTrue(eff.code_self_judge)

    def test_think_budget_graceful_conclude_preserves_prompt_tokens(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Solve hard DP in Python."}],
            model="kaillm",
            temperature=1.0,
            top_p=0.95,
            max_tokens=96000,
            stream=False,
            request_id="req-tb",
            tools=None,
            chat_template_kwargs={"reasoning_effort": "xhigh"},
        )

        async def fake_orig(_self, sub_req, _raw):
            rid = sub_req.request_id
            if "-judge-conclude-" in rid:
                return _fake_resp("```python\ndef solve(x):\n    return x + 1\n```", req_id=rid, comp_tokens=120)
            # Simulate stream hitting think_budget mid-reasoning (content empty, finish_reason=length)
            choice = SimpleNamespace(
                index=0,
                message=SimpleNamespace(content="", reasoning="Let me derive the DP recurrence...", reasoning_content="Let me derive the DP recurrence...", tool_calls=None),
                finish_reason="length",
                stop_reason=None,
                logprobs=None,
            )
            usage = SimpleNamespace(prompt_tokens=321, completion_tokens=28000, total_tokens=28321)
            return SimpleNamespace(id=rid, created=0, model="kaillm", choices=[choice], usage=usage)

        cfg = cs.ConsensusConfig(
            streams=3, strategy="auto", confidence_cascade=True, cascade_max_tok=14000,
            think_budget_tok=28000, top_logprobs=0, stream_internal=False,
        )
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_orig, req, None, cfg, is_chat=True)
        )
        self.assertEqual(resp.usage.prompt_tokens, 321)
        self.assertGreater(resp.usage.completion_tokens, 28000)
        self.assertEqual(resp.choices[0].finish_reason, "stop")
        self.assertIn("def solve(x):", resp.choices[0].message.content)

    def test_inverted_band_escalates_short_and_fast_passes_clean_long(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Solve in Python."}],
            model="kaillm",
            temperature=0.8,
            top_p=0.95,
            max_tokens=120000,
            stream=False,
            request_id="req-inv",
            tools=None,
        )
        # 1) Clean long (>32k) -> single stream (no 3x monster bloat!)
        calls_long = []
        async def fake_long(_self, sub_req, _raw):
            calls_long.append(sub_req.request_id)
            return _fake_resp("```python\ndef solve(a):\n    return sum(a)\n```", req_id=sub_req.request_id, comp_tokens=65000)

        cfg = cs.ConsensusConfig(
            streams=3, strategy="auto", confidence_cascade=True, cascade_mode="inverted_band",
            cascade_max_tok=32000, top_logprobs=0, stream_internal=False,
        )
        _, stats_l = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_long, req, None, cfg, is_chat=True)
        )
        self.assertEqual(len(calls_long), 1)
        self.assertEqual(stats_l["early_stop"], "inverted_band_long_pass")

        # 2) Clean short (<=32k) -> escalates to 3 streams with adaptive cap!
        caps = {}
        async def fake_short(_self, sub_req, _raw):
            caps[sub_req.request_id] = sub_req.max_tokens
            if sub_req.request_id.endswith("-c0"):
                return _fake_resp("```python\ndef solve(a):\n    return 0\n```", req_id=sub_req.request_id, comp_tokens=3000)
            return _fake_resp("```python\ndef solve(a):\n    return sum(a)\n```", req_id=sub_req.request_id, comp_tokens=3200)

        resp_s, stats_s = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_short, req, None, cfg, is_chat=True)
        )
        self.assertEqual(stats_s["streams_launched"], 3)
        self.assertEqual(caps["req-inv-c0"], 120000)
        self.assertEqual(caps["req-inv-c1"], 16000)
        self.assertIn("sum(a)", resp_s.choices[0].message.content)

    def test_audit_gated_fast_passes_clean_and_escalates_flagged(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Check geometric sequence in Python."}],
            model="kaillm",
            temperature=0.8,
            top_p=0.95,
            max_tokens=120000,
            stream=False,
            request_id="req-aud",
            tools=None,
        )
        # 1) Clean audit (NO_BUGS in 30 tok) -> single stream fast-pass!
        calls_clean = []
        async def fake_clean(_self, sub_req, _raw):
            rid = sub_req.request_id
            calls_clean.append(rid)
            if "-judge-audit-" in rid:
                return _fake_resp("NO_BUGS", req_id=rid, comp_tokens=30)
            return _fake_resp("```python\ndef ok(a):\n    return a[1]*a[1] == a[0]*a[2]\n```", req_id=rid, comp_tokens=500)

        cfg = cs.ConsensusConfig(
            streams=5, strategy="auto", confidence_cascade=True, cascade_mode="audit_gated",
            cascade_max_tok=32000, code_self_judge=True, top_logprobs=0, stream_internal=False,
        )
        _, st_c = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_clean, req, None, cfg, is_chat=True)
        )
        self.assertEqual(st_c["streams_launched"], 1)
        self.assertEqual(st_c["early_stop"], "static_audit_pass")

        # 2) Long (>32k) solution with definite bug fixed by auditor -> returns fixed code with exact prompt_tokens!
        async def fake_long_fix(_self, sub_req, _raw):
            rid = sub_req.request_id
            if "-judge-audit-" in rid:
                return _fake_resp("Bug: swapped indices.\n```python\ndef ok(a):\n    return a[1]*a[1] == a[0]*a[2]\n```", req_id=rid, comp_tokens=400)
            return _fake_resp("```python\ndef ok(a):\n    return a[0]*a[1] == a[1]*a[2]\n```", req_id=rid, comp_tokens=45000)

        resp_f, st_f = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_long_fix, req, None, cfg, is_chat=True)
        )
        self.assertEqual(st_f["streams_launched"], 1)
        self.assertEqual(st_f["early_stop"], "static_audit_long_fix")
        self.assertEqual(resp_f.usage.prompt_tokens, 100)
        self.assertIn("a[1]*a[1]", resp_f.choices[0].message.content)

    def test_dryrun_critique_judge_includes_unified_diff_and_high_effort(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Check if a is a geometric progression of length N."}],
            model="kaillm",
            temperature=0.8,
            top_p=0.95,
            max_tokens=120000,
            stream=False,
            request_id="req-dryrun",
            tools=None,
            chat_template_kwargs={"reasoning_effort": "xhigh"},
        )
        seen_judge_reqs = []

        async def fake_fn(_self, sub_req, _raw):
            rid = sub_req.request_id
            if "-judge-code" in rid:
                seen_judge_reqs.append(sub_req)
                return _fake_resp("Mental dry-run on [1,2,4]: Candidate 1 fails, Candidate 2 passes. \\boxed{2}", req_id=rid, comp_tokens=600)
            if rid.endswith("-c0") or rid.endswith("-c1"):
                return _fake_resp("```python\ndef ok(a):\n    return all(a[i]*a[0] == a[i]*a[1] for i in range(len(a)-1))\n```", req_id=rid, comp_tokens=2000)
            return _fake_resp("```python\ndef ok(a):\n    return all(a[i+1]*a[0] == a[i]*a[1] for i in range(len(a)-1))\n```", req_id=rid, comp_tokens=2100)

        cfg = cs.ConsensusConfig(
            streams=3, strategy="auto", confidence_cascade=True, cascade_mode="inverted_band",
            cascade_max_tok=32000, code_self_judge=True, code_judge_mode="dryrun_critique",
            code_judge_effort="high", code_judge_max_tok=8192, code_ast_quorum=0.999,
            top_logprobs=0, stream_internal=False,
        )
        eff = cs._request_override_config(req, None, cfg)
        self.assertEqual(eff.code_judge_mode, "dryrun_critique")
        self.assertEqual(eff.code_judge_effort, "high")
        self.assertEqual(eff.code_judge_max_tok, 8192)

        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_fn, req, None, eff, is_chat=True)
        )
        self.assertEqual(len(seen_judge_reqs), 1)
        jreq = seen_judge_reqs[0]
        self.assertEqual(jreq.max_tokens, 8192)
        self.assertEqual(jreq.chat_template_kwargs.get("reasoning_effort"), "high")
        jprompt = jreq.messages[0]["content"]
        self.assertIn("Mental Dry-Run", jprompt)
        self.assertIn("Exact Code Differences", jprompt)
        self.assertIn("```diff", jprompt)
        self.assertIn("a[i+1]*a[0]", resp.choices[0].message.content)

    def test_inverted_band_long_audit_flags_and_rescues(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Solve hard ARC problem in Python."}],
            model="kaillm",
            temperature=0.8,
            top_p=0.95,
            max_tokens=120000,
            stream=False,
            request_id="req-longaud",
            tools=None,
        )
        calls = []

        async def fake_fn(_self, sub_req, _raw):
            rid = sub_req.request_id
            calls.append(rid)
            if "-judge-audit-" in rid:
                # Hesitated past clean_max_tok -> flagged -> should spawn +1 rescue stream!
                return _fake_resp("NO_BUGS", req_id=rid, comp_tokens=1200)
            if "-judge-code" in rid:
                return _fake_resp("Candidate 2 passes dry-run. \\boxed{2}", req_id=rid, comp_tokens=500)
            if rid.endswith("-c0"):
                return _fake_resp("```python\ndef solve(n):\n    return n - 1\n```", req_id=rid, comp_tokens=45000)
            return _fake_resp("```python\ndef solve(n):\n    return n + 1\n```", req_id=rid, comp_tokens=30000)

        cfg = cs.ConsensusConfig(
            streams=5, strategy="auto", confidence_cascade=True, cascade_mode="inverted_band",
            cascade_max_tok=32000, long_band_audit=True, audit_mode="dryrun", audit_effort="medium",
            audit_clean_max_tok=800, code_self_judge=True, code_judge_mode="dryrun_critique",
            code_judge_effort="high", top_logprobs=0, stream_internal=False,
        )
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_fn, req, None, cfg, is_chat=True)
        )
        # Only +1 rescue stream launched (not +4!) on >32k long flagged problem
        self.assertEqual(stats["streams_launched"], 2)
        self.assertIn("return n + 1", resp.choices[0].message.content)

    def test_critique_no_majority_picks_verified_minority_without_vote_counts(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Which option is correct? (A) 1 (B) 2 (C) 3 (D) 4"}],
            model="kaillm",
            temperature=1.0,
            top_p=1.0,
            max_tokens=16384,
            stream=False,
            request_id="req-gpqa-nomaj",
            tools=None,
        )
        seen_prompts = []

        async def fake_fn(_self, sub_req, _raw):
            rid = sub_req.request_id
            if "-judge-critique" in rid:
                seen_prompts.append(sub_req.messages[0]["content"])
                # Candidate 1 is B (unique), Candidate 2 is A (deduped from 2 streams, ZERO vote count shown!)
                # Verify first-principles judge can choose minority answer B!
                prompt_txt = sub_req.messages[0]["content"]
                pick_idx = "1" if "### Candidate 1\nProposed final answer: B" in prompt_txt else "2"
                return _fake_resp(f"Derivation for B is exact; A has a sign error. \\boxed{{{pick_idx}}}", req_id=rid, comp_tokens=300)
            if rid.endswith("-c0"):
                return _fake_resp("Wrong sign derivation -> Answer: (A)", req_id=rid, comp_tokens=400)
            if rid.endswith("-c1"):
                return _fake_resp("Same wrong shortcut -> Answer: (A)", req_id=rid, comp_tokens=420)
            return _fake_resp("Exact derivation -> Answer: (B)", req_id=rid, comp_tokens=450)

        cfg = cs.ConsensusConfig(
            streams=3, strategy="critique", portfolio="canonical", early_stop=True,
            no_majority=True, code_judge_effort="high", code_judge_max_tok=8192,
            top_logprobs=0, stream_internal=False,
        )
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_fn, req, None, cfg, is_chat=True)
        )
        # Never early-stopped on majority quorum; all 3 completed; judge saw ZERO vote counts and picked minority (B)!
        self.assertEqual(stats["streams_completed"], 3)
        self.assertNotEqual(stats["early_stop"], "quorum_consensus")
        self.assertEqual(len(seen_prompts), 1)
        self.assertNotIn("agreeing", seen_prompts[0])
        self.assertNotIn("2/3", seen_prompts[0])
        self.assertIn("(B)", resp.choices[0].message.content)

    def test_long_audit_finalizer_recovers_fix_after_think_cap(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Return N+1 in Python."}],
            model="kaillm",
            temperature=1.0,
            top_p=1.0,
            max_tokens=120000,
            stream=False,
            request_id="req-audfin",
            tools=None,
        )

        async def fake_fn(_self, sub_req, _raw):
            rid = sub_req.request_id
            if "-judge-audit-fin-" in rid:
                return _fake_resp("```python\ndef solve(n):\n    return n + 1\n```", req_id=rid, comp_tokens=90)
            if "-judge-audit-" in rid:
                choice = SimpleNamespace(
                    index=0,
                    message=SimpleNamespace(content="", reasoning="Counterexample n=2 gives 1 instead of 3; must return n+1.", reasoning_content="Counterexample n=2 gives 1 instead of 3; must return n+1.", tool_calls=None),
                    finish_reason="length",
                    stop_reason=None,
                    logprobs=None,
                )
                usage = SimpleNamespace(prompt_tokens=100, completion_tokens=16384, total_tokens=16484)
                return SimpleNamespace(id=rid, created=0, model="kaillm", choices=[choice], usage=usage)
            return _fake_resp("```python\ndef solve(n):\n    return n - 1\n```", req_id=rid, comp_tokens=60000)

        cfg = cs.ConsensusConfig(
            streams=3, strategy="critique", confidence_cascade=True, cascade_mode="inverted_band",
            cascade_max_tok=48000, long_band_audit_fix_only=True, audit_mode="dryrun",
            audit_effort="high", audit_max_tok=16384, top_logprobs=0, stream_internal=False,
        )
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_fn, req, None, cfg, is_chat=True)
        )
        self.assertEqual(stats["early_stop"], "static_audit_long_fix")
        self.assertIn("return n + 1", resp.choices[0].message.content)

    def test_static_ast_linter_catches_nameerror_and_heapq_arity_with_zero_fp(self):
        bad_undef = "```python\ndef solve(arr):\n    return bisect_right(arr, 5)\n```"
        info1 = cs.analyze_python_code(bad_undef)
        self.assertTrue(info1["ast_ok"])
        self.assertTrue(any("bisect_right" in e for e in info1["static_errors"]))

        bad_arity = "```python\nimport heapq as hq\ndef solve():\n    q = []\n    hq.heappush((1, 2))\n```"
        info2 = cs.analyze_python_code(bad_arity)
        self.assertTrue(any("heappush" in e for e in info2["static_errors"]))

        good_code = (
            "```python\nfrom typing import List\nimport heapq\n"
            "def solve(nums: List[int]) -> int:\n"
            "    q = []\n    for x in nums:\n        heapq.heappush(q, x)\n"
            "    return sum(v for v in q if v > 0)\n```"
        )
        info3 = cs.analyze_python_code(good_code)
        self.assertEqual(info3["static_errors"], [])

    def test_code_judge_zeroexec_repair_fallback_when_all_candidates_buggy(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Return N+1 in Python."}],
            model="kaillm",
            temperature=1.0,
            top_p=1.0,
            max_tokens=262144,
            stream=False,
            request_id="req-repair",
            tools=None,
        )

        async def fake_fn(_self, sub_req, _raw):
            rid = sub_req.request_id
            if "-judge-code" in rid:
                return _fake_resp(
                    "Both candidates have off-by-one bugs. Repaired:\n```python\ndef solve(n):\n    return n + 1\n```",
                    req_id=rid, comp_tokens=250,
                )
            if rid.endswith("-c0"):
                return _fake_resp("```python\ndef solve(n):\n    return n - 1\n```", req_id=rid, comp_tokens=500)
            return _fake_resp("```python\ndef solve(n):\n    return n + 2\n```", req_id=rid, comp_tokens=600)

        cfg = cs.ConsensusConfig(
            streams=2, strategy="auto", code_self_judge=True, code_judge_mode="dryrun_critique",
            code_judge_effort="high", code_judge_max_tok=8192, top_logprobs=0, stream_internal=False,
        )
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_fn, req, None, cfg, is_chat=True)
        )
        self.assertEqual(stats["early_stop"], "code_judge_repair")
        self.assertIn("return n + 1", resp.choices[0].message.content)

    def test_tiered_band_long_reasoning_audit_vote_free_avoids_5x_monster(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Hard physics MCQ? (A) 1 (B) 2 (C) 3 (D) 4"}],
            model="kaillm",
            temperature=1.0,
            top_p=1.0,
            max_tokens=262144,
            stream=False,
            request_id="req-gpqa-long",
            tools=None,
        )

        async def fake_fn(_self, sub_req, _raw):
            rid = sub_req.request_id
            if "-judge-reas-audit-" in rid:
                return _fake_resp("Proven sign error in factor of 2. Final Answer: \\boxed{B}", req_id=rid, comp_tokens=900)
            return _fake_resp("Very long derivation... Answer: (C)", req_id=rid, comp_tokens=120000)

        cfg = cs.ConsensusConfig(
            streams=5, strategy="critique", no_majority=True, confidence_cascade=True,
            cascade_mode="tiered_inverted_band", cascade_tier1_tok=24000, cascade_max_tok=48000,
            cascade_tier3_tok=48000, long_band_audit_fix_only=True, audit_effort="high",
            audit_max_tok=16384, top_logprobs=0, stream_internal=False,
        )
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_fn, req, None, cfg, is_chat=True)
        )
        # Launched ONLY 1 monster stream (NOT 5x120k!), audited vote-free, fixed C -> B!
        self.assertEqual(stats["streams_launched"], 1)
        self.assertEqual(stats["early_stop"], "static_audit_long_fix")
        self.assertEqual(stats["winner_answer"], "B")
        self.assertIn("\\boxed{B}", resp.choices[0].message.content)

    def test_critique_lowconf_single_answer_audit_vote_free(self):
        req = SimpleNamespace(
            messages=[{"role": "user", "content": "Tricky chemistry MCQ? (A) X (B) Y (C) Z (D) W"}],
            model="kaillm",
            temperature=1.0,
            top_p=1.0,
            max_tokens=262144,
            stream=False,
            request_id="req-gpqa-lowconf",
            tools=None,
        )

        async def fake_fn(_self, sub_req, _raw):
            rid = sub_req.request_id
            if "-judge-reas-audit-" in rid:
                return _fake_resp("Complementary color trap proven. Final Answer: \\boxed{D}", req_id=rid, comp_tokens=600)
            return _fake_resp("Short uncertain shortcut -> Answer: (C)", req_id=rid, comp_tokens=900)

        cfg = cs.ConsensusConfig(
            streams=3, strategy="critique", no_majority=True, reasoning_audit_conf_thresh=6.2,
            audit_effort="high", audit_max_tok=8192, top_logprobs=0, stream_internal=False,
        )
        resp, stats = asyncio.run(
            cs._run_consensus_batch(SimpleNamespace(model_config=None), fake_fn, req, None, cfg, is_chat=True)
        )
        # Single-trace DeepConf is 0.0 (< 6.2) -> vote-free skeptical audit triggered & fixed C -> D!
        self.assertEqual(stats["early_stop"], "reasoning_lowconf_audit_fix")
        self.assertEqual(stats["winner_answer"], "D")


if __name__ == "__main__":
    unittest.main()
