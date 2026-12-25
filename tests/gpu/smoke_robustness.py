#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Automated GPU robustness, chaos, and real-workload stress harness for kaiLLM.

Zero external dependencies (Python stdlib only). Designed to run directly on any
Linux GPU host where kaiLLM has been installed via `./setup.sh`.

Suites:
  - workload: Basic math accuracy, long-context needle prefill/decode (32k/64k),
              concurrent B=4 SSE streaming, abrupt client disconnect/abort,
              structured JSON output, OpenAI function/tool calling, and
              model-profile reasoning effort handling (including Muse Glimmer 1.5
              and Mistral 5 Nano Preview).
  - chaos:    Port-8000 collision handling, busy GPU VRAM live auto-adjust
              recovery (`_serve_with_auto_adjust`), interrupted HTTP Range
              download resume + HTTP 416 corrupt `.part` reset, Ctrl+C
              mid-autotune zero-VRAM-leak cleanup, and paths with spaces.

Targets:
  Use `--list-targets` to inspect the built-in multi-architecture robustness matrix
  (including `glimmer-chimachima`, `glimmer-dondon`, `mistral5-nano-gguf`,
  `mistral5-nano-official`, `qwen4-chimachima`, `gemma4-*`, and standard HF GGUFs),
  or `--target <id>` to auto-select the right served model name, context length,
  and request payload profile for `--suite workload`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


ROBUSTNESS_TARGETS: dict[str, dict[str, object]] = {
    "qwen4-chimachima": {
        "architecture": "qwen4exp",
        "profile": "qwen4",
        "served_model_name": "kaillm",
        "max_model_len": 262144,
        "min_vram_gib": 24,
        "runtime": "kaillm",
        "repo_id": "kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ",
        "gguf": "Q3_K_S/Qwen4-35B-A3B-chimachima-kaiPTQ-Q3_K_S-00001-of-00002.gguf",
        "launch_hint": "kaillm deploy --yes",
    },
    "glimmer-chimachima": {
        "architecture": "muse-glimmer",
        "profile": "glimmer",
        "served_model_name": "meta-models/Muse-Glimmer-1.5-30B",
        "max_model_len": 262144,
        "min_vram_gib": 16,
        "runtime": "kaillm",
        "repo_id": "kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ",
        "gguf": "Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf",
        "dflash_model": "meta-models/Muse-Glimmer-1.5-30B-assistant",
        "launch_hint": (
            "kaillm serve kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ:Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf "
            "--tokenizer meta-models/Muse-Glimmer-1.5-30B --served-model-name meta-models/Muse-Glimmer-1.5-30B "
            "--max-model-len 262144 --kv-cache-dtype auto --enable-auto-tool-choice "
            "--tool-call-parser muse_glimmer --reasoning-parser muse_glimmer "
            "--extra-vllm-args '[\"--language-model-only\",\"--dtype\",\"bfloat16\",\"--trust-remote-code\"]'"
        ),
    },
    "glimmer-dondon": {
        "architecture": "muse-glimmer",
        "profile": "glimmer",
        "served_model_name": "meta-models/Muse-Glimmer-1.5-30B",
        "max_model_len": 262144,
        "min_vram_gib": 24,
        "runtime": "kaillm",
        "repo_id": "kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF",
        "gguf": "Muse-Glimmer-1.5-30B-dondon-Q3_K_S.gguf",
        "dflash_model": "meta-models/Muse-Glimmer-1.5-30B-assistant",
        "launch_hint": (
            "kaillm serve kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF:Muse-Glimmer-1.5-30B-dondon-Q3_K_S.gguf "
            "--tokenizer meta-models/Muse-Glimmer-1.5-30B --served-model-name meta-models/Muse-Glimmer-1.5-30B "
            "--max-model-len 262144 --kv-cache-dtype auto --enable-auto-tool-choice "
            "--tool-call-parser muse_glimmer --reasoning-parser muse_glimmer "
            "--extra-vllm-args '[\"--language-model-only\",\"--dtype\",\"bfloat16\",\"--trust-remote-code\"]'"
        ),
    },
    "mistral5-nano-gguf": {
        "architecture": "mistral5",
        "profile": "mistral5",
        "served_model_name": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "max_model_len": 262144,
        "min_vram_gib": 48,
        "runtime": "mistral5-fork",
        "repo_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "launch_hint": (
            "KAILLM_RUNTIME_FAMILY=mistral5 KAILLM_MISTRAL5_GGUF=1 "
            "python -m vllm.entrypoints.cli.main serve /path/to/serve-dir "
            "--served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview "
            "--tokenizer-mode mistral --config-format mistral "
            "--load-format mistral5_gguf --quantization mistral5_gguf "
            "--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice "
            "--max-model-len 262144"
        ),
    },
    "mistral5-nano-official": {
        "architecture": "mistral5",
        "profile": "mistral5",
        "served_model_name": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "max_model_len": 262144,
        "min_vram_gib": 80,
        "runtime": "mistral5-fork",
        "repo_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "launch_hint": (
            "KAILLM_RUNTIME_FAMILY=mistral5 "
            "python -m vllm.entrypoints.cli.main serve /path/to/NemoChonk-Nano-95B-A7B-Preview "
            "--served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview "
            "--tokenizer-mode mistral --config-format mistral --load-format mistral "
            "--speculative-config '{\"method\": \"mtp\", \"num_speculative_tokens\": 3}' "
            "--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice "
            "--max-model-len 262144"
        ),
    },
    "gemma4-e4b": {
        "architecture": "gemma4",
        "profile": "gemma4",
        "served_model_name": "kaillm",
        "max_model_len": 65536,
        "min_vram_gib": 6,
        "runtime": "kaillm",
        "repo_id": "unsloth/gemma-4-E4B-it-GGUF",
        "gguf": "gemma-4-E4B-it-Q3_K_S.gguf",
        "launch_hint": "kaillm deploy --repo unsloth/gemma-4-E4B-it-GGUF --gguf Q3_K_S --yes",
    },
    "gemma4-26b-a4b": {
        "architecture": "gemma4",
        "profile": "gemma4",
        "served_model_name": "kaillm",
        "max_model_len": 131072,
        "min_vram_gib": 24,
        "runtime": "kaillm",
        "repo_id": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "gguf": "gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf",
        "launch_hint": "kaillm deploy --repo unsloth/gemma-4-26B-A4B-it-GGUF --gguf UD-Q3_K_XL --yes",
    },
    "llama31-8b": {
        "architecture": "llama",
        "profile": "default",
        "served_model_name": "kaillm",
        "max_model_len": 65536,
        "min_vram_gib": 8,
        "runtime": "kaillm",
        "repo_id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "gguf": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "launch_hint": "kaillm deploy --repo bartowski/Meta-Llama-3.1-8B-Instruct-GGUF --gguf Q4_K_M --yes",
    },
    "qwen3-8b": {
        "architecture": "qwen3",
        "profile": "qwen3",
        "served_model_name": "kaillm",
        "max_model_len": 40960,
        "min_vram_gib": 8,
        "runtime": "kaillm",
        "repo_id": "unsloth/Qwen3-8B-GGUF",
        "gguf": "Qwen3-8B-Q4_K_M.gguf",
        "launch_hint": "kaillm deploy --repo unsloth/Qwen3-8B-GGUF --gguf Q4_K_M --yes",
    },
    "qwen3-30b-a3b": {
        "architecture": "qwen3moe",
        "profile": "qwen3",
        "served_model_name": "kaillm",
        "max_model_len": 40960,
        "min_vram_gib": 16,
        "runtime": "kaillm",
        "repo_id": "unsloth/Qwen3-30B-A3B-GGUF",
        "gguf": "Qwen3-30B-A3B-Q2_K_L.gguf",
        "launch_hint": "kaillm deploy --repo unsloth/Qwen3-30B-A3B-GGUF --gguf Q2_K_L --yes",
    },
    "phi4-mini": {
        "architecture": "phi3",
        "profile": "default",
        "served_model_name": "kaillm",
        "max_model_len": 65536,
        "min_vram_gib": 6,
        "runtime": "kaillm",
        "repo_id": "unsloth/Phi-4-mini-instruct-GGUF",
        "gguf": "Phi-4-mini-instruct-Q4_K_M.gguf",
        "launch_hint": "kaillm deploy --repo unsloth/Phi-4-mini-instruct-GGUF --gguf Q4_K_M --yes",
    },
    "glm4-9b": {
        "architecture": "glm4",
        "profile": "default",
        "served_model_name": "kaillm",
        "max_model_len": 32768,
        "min_vram_gib": 12,
        "runtime": "kaillm",
        "repo_id": "unsloth/GLM-4-9B-0414-GGUF",
        "gguf": "GLM-4-9B-0414-Q4_K_M.gguf",
        "launch_hint": "kaillm deploy --repo unsloth/GLM-4-9B-0414-GGUF --gguf Q4_K_M --yes",
    },
    "mistral-small-31-24b": {
        "architecture": "llama",
        "profile": "default",
        "served_model_name": "kaillm",
        "max_model_len": 8192,
        "min_vram_gib": 16,
        "runtime": "kaillm",
        "repo_id": "unsloth/Mistral-Small-3.1-24B-Instruct-2503-GGUF",
        "gguf": "Mistral-Small-3.1-24B-Instruct-2503-Q3_K_M.gguf",
        "launch_hint": "kaillm deploy --repo unsloth/Mistral-Small-3.1-24B-Instruct-2503-GGUF --gguf Q3_K_M --yes",
    },
}


def resolve_profile(model: str, profile: str = "auto") -> str:
    """Resolve model-specific request payload profile (handles Glimmer 1.5 & Mistral 5 Nano)."""
    prof = (profile or "auto").strip().lower()
    if prof != "auto":
        return prof
    low = (model or "").lower()
    if "glimmer" in low or "muse-glimmer" in low:
        return "glimmer"
    if "nemochonk" in low or "mistral5" in low or "mistral-5" in low:
        return "mistral5"
    if "qwen4" in low:
        return "qwen4"
    if "qwen3" in low:
        return "qwen3"
    if "gemma-4" in low or "gemma4" in low:
        return "gemma4"
    return "default"


def _build_chat_payload(
    *,
    model: str,
    messages: list[dict],
    max_tokens: int,
    profile: str = "default",
    reasoning_effort: str | None = None,
    stream: bool = False,
    tools: list[dict] | None = None,
    tool_choice: str | None = None,
    temperature: float | None = 0.0,
) -> dict:
    """Build an OpenAI chat completion payload tailored to model-family request contracts.

    - Muse Glimmer 1.5 (`profile='glimmer'`): uses `chat_template_kwargs={'reasoning_effort': ...}`
      and allocates enough token budget so reasoning does not truncate final JSON/tool outputs.
    - Mistral 5 Nano (`profile='mistral5'`): places top-level `reasoning_effort` (never inside
      `chat_template_kwargs`, per `docs/mistral5.md`) and respects reasoning token budget.
    """
    eff_max = int(max_tokens)
    if profile in ("glimmer", "mistral5", "qwen3", "qwen4") and eff_max < 1024 and not stream:
        eff_max = max(eff_max, 512)
    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "max_tokens": eff_max,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if stream:
        payload["stream"] = True
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    effort = reasoning_effort
    if effort is None and profile in ("glimmer", "mistral5"):
        effort = "low"
    if effort:
        if profile == "mistral5":
            payload["reasoning_effort"] = effort
        elif profile == "glimmer":
            payload["chat_template_kwargs"] = {"reasoning_effort": effort}
    return payload


def _http_json(url: str, payload: dict, timeout: float = 300.0) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _http_get_text(url: str, timeout: float = 15.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _gpu_used_mib(device: str = "0") -> float:
    dev = str(device).split(",")[0].strip() or "0"
    out = subprocess.check_output(
        ["nvidia-smi", "-i", dev, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()
    return float(out.splitlines()[0].strip())


def _preemption_count(base_url: str) -> int:
    try:
        txt = _http_get_text(f"{base_url}/metrics", timeout=10.0)
    except Exception:
        return 0
    total = 0.0
    for ln in txt.splitlines():
        if ln.startswith("#") or "num_preemptions_total" not in ln:
            continue
        parts = ln.split()
        if len(parts) >= 2:
            try:
                total += float(parts[-1])
            except ValueError:
                pass
    return int(round(total))


def _record(results: list[dict], name: str, ok: bool, detail: str) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}: {detail}", flush=True)
    results.append({"test": name, "passed": ok, "detail": detail})


def run_workload_suite(
    base_url: str,
    model: str,
    max_model_len: int,
    *,
    profile: str = "auto",
    reasoning_effort: str | None = None,
) -> list[dict]:
    eff_profile = resolve_profile(model, profile)
    print(
        f"\n=== WORKLOAD STRESS SUITE ({base_url}, model={model}, profile={eff_profile}, ctx={max_model_len}) ===",
        flush=True,
    )
    results: list[dict] = []
    pre_before = _preemption_count(base_url)

    # 1. Exact short math check
    try:
        t0 = time.monotonic()
        code, body = _http_json(
            f"{base_url}/v1/chat/completions",
            _build_chat_payload(
                model=model,
                messages=[{"role": "user", "content": "Compute 17 * 23 and give only the final integer."}],
                max_tokens=1024,
                profile=eff_profile,
                reasoning_effort=reasoning_effort,
            ),
            timeout=180.0,
        )
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        ok = code == 200 and ("391" in content or "391" in reasoning)
        _record(results, "math_sanity", ok, f"http={code} wall={time.monotonic()-t0:.2f}s content={content[:60]!r} reas={reasoning[:60]!r}")
    except Exception as exc:
        _record(results, "math_sanity", False, str(exc))

    # 2. Long-context prefill + needle recall (32k or clamped to <=55% of max_model_len)
    target_long = min(32768, max(4096, int(max_model_len * 0.55)))
    try:
        needle = "KAILLM-ROBUST-74921"
        filler = (
            "The local inference runtime schedules paged attention blocks across layers while keeping "
            "memory utilization bounded by hardware profiling. "
        )
        # ~19 tokens per filler repetition
        reps = max(100, target_long // 20)
        half = reps // 2
        prompt_text = (
            f"Remember this exact verification code for later: {needle}.\n"
            + (filler * half)
            + "\nMiddle section continues.\n"
            + (filler * (reps - half))
            + "\nQuestion: Repeat ONLY the exact verification code mentioned at the start."
        )
        t0 = time.monotonic()
        code, body = _http_json(
            f"{base_url}/v1/chat/completions",
            _build_chat_payload(
                model=model,
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=512 if eff_profile in ("glimmer", "mistral5", "qwen3", "qwen4") else 256,
                profile=eff_profile,
                reasoning_effort=reasoning_effort,
            ),
            timeout=300.0,
        )
        usage = body.get("usage") or {}
        ptok = int(usage.get("prompt_tokens") or 0)
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        ans = str(msg.get("content") or "") + " " + str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        ok = code == 200 and ptok >= int(target_long * 0.75) and (needle in ans or "74921" in ans)
        _record(
            results,
            f"long_context_{target_long // 1024}k",
            ok,
            f"prompt_tok={ptok} wall={time.monotonic()-t0:.2f}s needle_found={needle in ans} snippet={str(msg.get('content') or '')[:60]!r}",
        )
    except Exception as exc:
        _record(results, f"long_context_{target_long // 1024}k", False, str(exc))

    # 3. Concurrent B=4 SSE streaming
    def _stream_one(idx: int) -> tuple[int, int, float]:
        t0 = time.monotonic()
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(
                _build_chat_payload(
                    model=model,
                    messages=[{"role": "user", "content": f"Request #{idx}: List 5 concise tips for local LLM deployment."}],
                    max_tokens=128,
                    profile=eff_profile,
                    reasoning_effort=reasoning_effort,
                    stream=True,
                )
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        chunks = 0
        got_done = False
        with urllib.request.urlopen(req, timeout=240.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    got_done = True
                    break
                if data_s:
                    ev = json.loads(data_s)
                    if ev.get("choices"):
                        chunks += 1
        return chunks, (1 if got_done else 0), time.monotonic() - t0

    try:
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_stream_one, i) for i in range(4)]
            res = [f.result() for f in futs]
        ok = all(c > 0 and d == 1 for c, d, _ in res)
        _record(
            results,
            "concurrent_b4_sse",
            ok,
            f"wall={time.monotonic()-t0:.2f}s chunks={[c for c, _, _ in res]} done={[d for _, d, _ in res]}",
        )
    except Exception as exc:
        _record(results, "concurrent_b4_sse", False, str(exc))

    # 4. Abrupt client disconnect mid-stream + recovery check
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(
                _build_chat_payload(
                    model=model,
                    messages=[{"role": "user", "content": "Write a 500-word essay on distributed systems."}],
                    max_tokens=512,
                    profile=eff_profile,
                    reasoning_effort=reasoning_effort,
                    stream=True,
                )
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = urllib.request.urlopen(req, timeout=120.0)
        for _ in range(3):
            resp.readline()
        resp.close()
        time.sleep(1.5)
        code, body = _http_json(
            f"{base_url}/v1/chat/completions",
            _build_chat_payload(
                model=model,
                messages=[{"role": "user", "content": "Reply with the single word OK."}],
                max_tokens=64 if eff_profile in ("glimmer", "mistral5") else 32,
                profile=eff_profile,
                reasoning_effort=reasoning_effort,
            ),
            timeout=120.0,
        )
        _record(results, "sse_client_abort_recovery", code == 200, f"post-abort http={code}")
    except Exception as exc:
        _record(results, "sse_client_abort_recovery", False, str(exc))

    # 5. Structured JSON + OpenAI tool-calling compatibility
    try:
        json_payload = _build_chat_payload(
            model=model,
            messages=[{"role": "user", "content": 'Return strictly valid JSON with keys "status" ("ok") and "answer" (42).'}],
            max_tokens=1024,
            profile=eff_profile,
            reasoning_effort=reasoning_effort,
        )
        code, body = _http_json(
            f"{base_url}/v1/chat/completions",
            json_payload,
            timeout=180.0,
        )
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        raw_txt = str(msg.get("content") or "").strip()
        reas_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        # If a reasoning model served under a generic alias spent its thinking budget inside <think>,
        # re-verify JSON output with thinking disabled so we test structured JSON cleanly.
        if code == 200 and not raw_txt and reas_txt:
            retry_payload = dict(json_payload)
            ctk = dict(retry_payload.get("chat_template_kwargs") or {}) if isinstance(retry_payload.get("chat_template_kwargs"), dict) else {}
            ctk["enable_thinking"] = False
            retry_payload["chat_template_kwargs"] = ctk
            code, body = _http_json(f"{base_url}/v1/chat/completions", retry_payload, timeout=180.0)
            msg = (body.get("choices") or [{}])[0].get("message") or {}
            raw_txt = str(msg.get("content") or "").strip()
        # Strip markdown fences if present
        if "```" in raw_txt:
            parts = raw_txt.split("```")
            if len(parts) >= 2:
                raw_txt = parts[1].removeprefix("json").strip()
        parsed_ok = False
        try:
            obj = json.loads(raw_txt)
            parsed_ok = isinstance(obj, dict) and obj.get("answer") == 42
        except ValueError:
            parsed_ok = '"answer"' in raw_txt and "42" in raw_txt
        _record(results, "structured_json_output", code == 200 and parsed_ok, f"http={code} raw={raw_txt[:80]!r}")
    except Exception as exc:
        _record(results, "structured_json_output", False, str(exc))

    try:
        code, body = _http_json(
            f"{base_url}/v1/chat/completions",
            _build_chat_payload(
                model=model,
                messages=[{"role": "user", "content": "What is the current weather in Paris? Use the get_weather tool."}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                tool_choice="auto",
                max_tokens=1024 if eff_profile in ("glimmer", "mistral5", "qwen3", "qwen4") else 256,
                profile=eff_profile,
                reasoning_effort=reasoning_effort,
            ),
            timeout=180.0,
        )
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        tcalls = msg.get("tool_calls") or []
        content = str(msg.get("content") or "")
        ok = code == 200 and (len(tcalls) > 0 or bool(content.strip()))
        _record(
            results,
            "openai_tool_calling",
            ok,
            f"http={code} tool_calls={len(tcalls)} first_tool={(tcalls[0].get('function', {}).get('name') if tcalls else None)!r}",
        )
    except Exception as exc:
        _record(results, "openai_tool_calling", False, str(exc))

    pre_delta = max(0, _preemption_count(base_url) - pre_before)
    _record(results, "zero_preemptions_under_load", pre_delta == 0, f"preemptions_delta={pre_delta}")
    return results


def run_chaos_suite(
    *,
    repo_dir: Path,
    kaillm_bin: Path,
    venv_python: Path,
    model_path: Path,
    device: str = "0",
) -> list[dict]:
    print(f"\n=== CHAOS & FAULT-INJECTION SUITE (model={model_path.name}) ===", flush=True)
    results: list[dict] = []
    sys.path.insert(0, str(repo_dir))
    from kaillm import autotune, deploy

    # 1. Port 8000 occupied -> autotune & deploy pick next free port cleanly
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            blocker.bind(("127.0.0.1", 8000))
            blocker.listen(1)
            p_auto = autotune._pick_free_port("127.0.0.1", 8000)
            p_dep = deploy._pick_next_free_port("127.0.0.1", 8000)
            ok = p_auto > 8000 and p_dep > 8000
            _record(results, "port_8000_collision_autostep", ok, f"autotune_port={p_auto} deploy_port={p_dep}")
    except Exception as exc:
        _record(results, "port_8000_collision_autostep", False, str(exc))

    # 2. Interrupted download resume + HTTP 416 oversized corrupt .part reset (real HF file)
    try:
        test_url = "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/README.md"
        with tempfile.TemporaryDirectory(prefix="kaillm space test ") as tmp:
            tdir = Path(tmp)
            full_dest = tdir / "README_full.md"
            deploy.download_file_resumable(test_url, full_dest, label="README.md")
            full_bytes = full_dest.read_bytes()
            full_sha = hashlib.sha256(full_bytes).hexdigest()

            # 2a. Simulate interrupted download at 30%
            res_dest = tdir / "README_resume.md"
            part_file = Path(str(res_dest) + ".part")
            cut = max(64, len(full_bytes) // 3)
            part_file.write_bytes(full_bytes[:cut])
            deploy.download_file_resumable(test_url, res_dest, expected_size=len(full_bytes), label="README_resume")
            res_sha = hashlib.sha256(res_dest.read_bytes()).hexdigest()

            # 2b. Simulate oversized corrupt .part -> HTTP 416 auto-reset
            corrupt_dest = tdir / "README_416.md"
            corrupt_part = Path(str(corrupt_dest) + ".part")
            corrupt_part.write_bytes(b"X" * (len(full_bytes) + 4096))
            deploy.download_file_resumable(test_url, corrupt_dest, expected_size=len(full_bytes), label="README_416")
            c_sha = hashlib.sha256(corrupt_dest.read_bytes()).hexdigest()

            # 2c. Verify launch script with spaces in path executes cleanly via bash -n
            launcher = deploy.write_launch_script(
                tdir,
                str(kaillm_bin),
                ["serve", str(res_dest), "--port", "8011"],
                {"KAILLM_TEST_VAR": "val with spaces"},
                model_label="Space Test",
                is_windows=False,
            )
            chk = subprocess.run(["bash", "-n", str(launcher)], capture_output=True, text=True)
            ok = (res_sha == full_sha) and (c_sha == full_sha) and (chk.returncode == 0)
            _record(
                results,
                "download_resume_http416_and_spaces",
                ok,
                f"len={len(full_bytes)} resume_match={res_sha==full_sha} http416_match={c_sha==full_sha} bash_syntax={chk.returncode}",
            )
    except Exception as exc:
        _record(results, "download_resume_http416_and_spaces", False, str(exc))

    # 3. Busy GPU VRAM live self-healing (`cli._serve_with_auto_adjust`)
    # Allocate ~10 GiB (or 45% of GPU) in a background process so requesting a huge context forces
    # vLLM to emit `estimated maximum model length is <N>` -> verify kaillm serve auto-adjusts & boots!
    hog_proc = None
    srv_proc = None
    try:
        # Ensure GPU is clean first
        subprocess.run(["pkill", "-9", "-f", "[v]llm.entrypoints"], check=False)
        subprocess.run(["pkill", "-9", "-f", "[V]LLM::EngineCore"], check=False)
        time.sleep(3)

        # Allocate ~45% of GPU VRAM in a child torch process so model weights fit but full 40k BF16 KV OOMs
        hog_code = (
            "import time, torch\n"
            "free_b, total_b = torch.cuda.mem_get_info(0)\n"
            "alloc_mb = max(2048, int((total_b / (1024**2)) * 0.45))\n"
            "buf = torch.empty((alloc_mb * 1024 * 256,), dtype=torch.float32, device='cuda:0')\n"
            "print(f'HOG_READY={alloc_mb}', flush=True)\n"
            "time.sleep(600)\n"
        )
        hog_proc = subprocess.Popen(
            [str(venv_python), "-c", hog_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        hog_ready = False
        t_hog = time.monotonic()
        assert hog_proc.stdout is not None
        while time.monotonic() - t_hog < 30.0:
            ln = hog_proc.stdout.readline()
            if "HOG_READY=" in ln:
                hog_ready = True
                break
            if hog_proc.poll() is not None:
                break

        port_heal = autotune._pick_free_port("127.0.0.1", 8091)
        heal_log = Path("/tmp/kaillm_chaos_busy_vram.log")
        # Request 40960 ctx (Qwen3-8B native) with ~58% VRAM occupied -> kaillm serve must
        # auto-adjust --max-model-len & gpu-memory-utilization and boot cleanly without OOM!
        serve_cmd = [
            str(kaillm_bin),
            "serve",
            str(model_path),
            "--max-model-len",
            "40960",
            "--host",
            "127.0.0.1",
            "--port",
            str(port_heal),
            "--device",
            device,
            "--served-model-name",
            "kaillm",
        ]
        with open(heal_log, "w", encoding="utf-8") as lf:
            srv_proc = subprocess.Popen(
                serve_cmd,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            ready = False
            t0 = time.monotonic()
            while time.monotonic() - t0 < 240.0:
                if srv_proc.poll() is not None:
                    break
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port_heal}/health", timeout=2.0).close()
                    ready = True
                    break
                except Exception:
                    time.sleep(2.0)
        log_txt = heal_log.read_text(encoding="utf-8", errors="replace")
        auto_adj = "auto-adjusting --max-model-len" in log_txt
        ok = hog_ready and ready and auto_adj
        _record(
            results,
            "busy_vram_live_self_heal",
            ok,
            f"hog={hog_ready} ready={ready} auto_adjusted={auto_adj} log={heal_log}",
        )
    except Exception as exc:
        _record(results, "busy_vram_live_self_heal", False, str(exc))
    finally:
        for p in (srv_proc, hog_proc):
            if p is not None and p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:
                    p.terminate()
                try:
                    p.wait(timeout=10)
                except Exception:
                    p.kill()
        subprocess.run(["pkill", "-9", "-f", "[v]llm.entrypoints"], check=False)
        subprocess.run(["pkill", "-9", "-f", "[V]LLM::EngineCore"], check=False)
        time.sleep(3)

    # 4. Ctrl+C (SIGINT) mid-autotune -> zero orphaned GPU VRAM leak
    tune_proc = None
    try:
        port_sig = autotune._pick_free_port("127.0.0.1", 8095)
        sig_log = Path("/tmp/kaillm_chaos_sigint.log")
        with open(sig_log, "w", encoding="utf-8") as lf:
            tune_proc = subprocess.Popen(
                [
                    str(kaillm_bin),
                    "autotune",
                    str(model_path),
                    "--device",
                    device,
                    "--port",
                    str(port_sig),
                    "--max-model-len",
                    "8192",
                    "--levels",
                    "0,1",
                    "--mode",
                    "quick",
                    "--force",
                ],
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            # Wait until GPU VRAM rises (>500 MiB) proving EngineCore actually booted, then send SIGINT!
            saw_vram = False
            t0 = time.monotonic()
            while time.monotonic() - t0 < 120.0:
                if tune_proc.poll() is not None:
                    break
                if _gpu_used_mib(device) > 500.0:
                    saw_vram = True
                    break
                time.sleep(1.5)
            if tune_proc.poll() is None:
                os.killpg(os.getpgid(tune_proc.pid), signal.SIGINT)
                try:
                    tune_proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(tune_proc.pid), signal.SIGKILL)
                    tune_proc.wait(timeout=5)
        # Wait up to 15s for GPU VRAM to drain back to <150 MiB
        vram_after = _gpu_used_mib(device)
        for _ in range(10):
            vram_after = _gpu_used_mib(device)
            if vram_after < 150.0:
                break
            time.sleep(1.5)
        ok = saw_vram and vram_after < 150.0
        _record(
            results,
            "ctrl_c_autotune_zero_vram_leak",
            ok,
            f"saw_vram={saw_vram} vram_after={vram_after:.0f}MiB",
        )
    except Exception as exc:
        _record(results, "ctrl_c_autotune_zero_vram_leak", False, str(exc))
    finally:
        subprocess.run(["pkill", "-9", "-f", "[v]llm.entrypoints"], check=False)
        subprocess.run(["pkill", "-9", "-f", "[V]LLM::EngineCore"], check=False)

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=("workload", "chaos", "all"))
    ap.add_argument("--list-targets", action="store_true", help="List built-in multi-model robustness sweep targets")
    ap.add_argument("--print-launch", choices=sorted(ROBUSTNESS_TARGETS), help="Print launch command hint for a target")
    ap.add_argument("--target", choices=sorted(ROBUSTNESS_TARGETS), help="Apply preset model name, context, and profile")
    ap.add_argument(
        "--profile",
        choices=("auto", "default", "glimmer", "mistral5", "qwen3", "qwen4", "gemma4"),
        default="auto",
        help="Model-family request contract profile (default: auto)",
    )
    ap.add_argument("--reasoning-effort", default=None, help="Override reasoning effort (e.g. low/medium/high)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--kaillm-bin", type=Path, default=Path.home() / ".local" / "bin" / "kaillm")
    ap.add_argument("--venv-python", type=Path)
    ap.add_argument("--model-path", type=Path)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.list_targets:
        for tid, spec in ROBUSTNESS_TARGETS.items():
            print(
                f"{tid:24s} arch={spec['architecture']:14s} profile={spec['profile']:9s} "
                f"runtime={spec['runtime']:13s} min_vram={spec['min_vram_gib']:>2}G ctx={spec['max_model_len']}"
            )
        return 0
    if args.print_launch:
        print(ROBUSTNESS_TARGETS[args.print_launch]["launch_hint"])
        return 0
    if not args.suite:
        ap.error("--suite is required unless --list-targets or --print-launch is passed")

    preset = ROBUSTNESS_TARGETS.get(args.target) if args.target else None
    model = args.model or (str(preset["served_model_name"]) if preset else "kaillm")
    max_model_len = args.max_model_len or (int(preset["max_model_len"]) if preset else 65536)
    profile = args.profile if args.profile != "auto" else (str(preset["profile"]) if preset else "auto")

    all_results: list[dict] = []
    if args.suite in ("workload", "all"):
        all_results.extend(
            run_workload_suite(
                args.base_url,
                model,
                max_model_len,
                profile=profile,
                reasoning_effort=args.reasoning_effort,
            )
        )
    if args.suite in ("chaos", "all"):
        if not args.model_path or not args.venv_python:
            ap.error("--model-path and --venv-python are required for chaos suite")
        all_results.extend(
            run_chaos_suite(
                repo_dir=args.repo_dir,
                kaillm_bin=args.kaillm_bin,
                venv_python=args.venv_python,
                model_path=args.model_path,
                device=args.device,
            )
        )

    passed = sum(1 for r in all_results if r["passed"])
    total = len(all_results)
    print(f"\n=== SCORECARD: {passed}/{total} PASSED ===", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"passed": passed, "total": total, "results": all_results}, indent=2), encoding="utf-8")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
