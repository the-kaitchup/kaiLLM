#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Automated pre-release cross-model GPU robustness gate for kaiLLM.

Validates six distinct serving paths end-to-end with zero manual tuning flags:
  1. `qwen4`     — Qwen4-35B-A3B (Chimachima / Dondon + zero-VRAM Engram PLE + GDN + MTP)
  2. `inkling`   — Inkling 2 Mini (Chimachima Q1_0_S ITQ looped MoE)
  3. `glimmer`   — Muse Glimmer 1.5 30B (dense Chimachima / Dondon)
  4. `mistral5`  — NemoChonk Nano 95B-A7B (Mistral 5 isolated runtime + adaptive cache)
  5. `exl3_kfc`  — Native EXL3-KFC (`spiritbuun`, ng8 PLE + mixed-K trellis + auto MTP)
  6. `public_hf` — Public HF GGUF MoE (`Qwen/Qwen3-30B-A3B-GGUF`, generic adaptive cache)

Supports `--profile small-gpu` (10-16 GB consumer GPUs) and `--profile blackwell` (32-96 GB),
writes structured JSON + Markdown pass/fail reports, and exits non-zero on any regression.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaillm.catalog import find_checkpoint_by_id


@dataclass(frozen=True)
class GateCase:
    name: str
    path_kind: str
    profile: str
    catalog_id: str | None = None
    hf_repo: str | None = None
    hf_file: str | None = None
    max_model_len: int = 16384
    extra_serve_args: tuple[str, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()
    min_b1_tps: float = 1.0
    check_b4: bool = True
    boot_timeout_s: int = 900


PROFILES: dict[str, tuple[GateCase, ...]] = {
    "small-gpu": (
        GateCase(
            name="inkling",
            path_kind="Inkling ITQ looped MoE",
            profile="small-gpu",
            catalog_id="inkling-chimachima-q1_0_s",
            max_model_len=73728,
            extra_serve_args=("--kv-cache-dtype", "fp8"),
            min_b1_tps=8.0,
        ),
        GateCase(
            name="qwen4",
            path_kind="Qwen4 GGUF + Engram PLE",
            profile="small-gpu",
            catalog_id="qwen4-chimachima-iq2_xxs",
            max_model_len=16384,
            min_b1_tps=3.0,
        ),
        GateCase(
            name="glimmer",
            path_kind="Muse Glimmer 30B dense",
            profile="small-gpu",
            catalog_id="glimmer-chimachima-iq2_m",
            max_model_len=8192,
            min_b1_tps=2.0,
            check_b4=False,
        ),
        GateCase(
            name="mistral5",
            path_kind="Mistral 5 Nano isolated fork",
            profile="small-gpu",
            catalog_id="mistral5-nano-chimachima",
            max_model_len=8192,
            min_b1_tps=1.5,
            check_b4=False,
            boot_timeout_s=1200,
        ),
        GateCase(
            name="exl3_kfc",
            path_kind="EXL3-KFC trellis + ng8 PLE",
            profile="small-gpu",
            hf_repo="spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw",
            max_model_len=8192,
            min_b1_tps=2.0,
            check_b4=False,
        ),
        GateCase(
            name="public_hf",
            path_kind="Public HF GGUF MoE (adaptive cache)",
            profile="small-gpu",
            hf_repo="Qwen/Qwen3-30B-A3B-GGUF",
            hf_file="Qwen3-30B-A3B-Q4_K_M.gguf",
            max_model_len=16384,
            min_b1_tps=5.0,
        ),
    ),
    "blackwell": (
        GateCase(
            name="inkling",
            path_kind="Inkling ITQ looped MoE",
            profile="blackwell",
            catalog_id="inkling-chimachima-q1_0_s",
            max_model_len=73728,
            extra_serve_args=("--kv-cache-dtype", "fp8"),
            min_b1_tps=50.0,
        ),
        GateCase(
            name="qwen4",
            path_kind="Qwen4 GGUF + Engram PLE",
            profile="blackwell",
            catalog_id="qwen4-chimachima-q2_k_s",
            max_model_len=32768,
            min_b1_tps=40.0,
        ),
        GateCase(
            name="glimmer",
            path_kind="Muse Glimmer 30B dense",
            profile="blackwell",
            catalog_id="glimmer-chimachima-iq2_m",
            max_model_len=32768,
            min_b1_tps=20.0,
        ),
        GateCase(
            name="mistral5",
            path_kind="Mistral 5 Nano isolated fork",
            profile="blackwell",
            catalog_id="mistral5-nano-chimachima",
            max_model_len=16384,
            min_b1_tps=4.0,
            boot_timeout_s=1200,
        ),
        GateCase(
            name="exl3_kfc",
            path_kind="EXL3-KFC trellis + ng8 PLE + MTP",
            profile="blackwell",
            hf_repo="spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw",
            max_model_len=32768,
            min_b1_tps=80.0,
        ),
        GateCase(
            name="public_hf",
            path_kind="Public HF GGUF MoE",
            profile="blackwell",
            hf_repo="Qwen/Qwen3-30B-A3B-GGUF",
            hf_file="Qwen3-30B-A3B-Q4_K_M.gguf",
            max_model_len=32768,
            min_b1_tps=40.0,
        ),
    ),
}


@dataclass
class CaseResult:
    name: str
    path_kind: str
    profile: str
    status: str = "FAIL"  # "PASS" | "FAIL" | "SKIP" | "DRY_RUN"
    model_target: str = ""
    deploy_check_ok: bool | None = None
    boot_seconds: float | None = None
    kv_tokens: int | None = None
    peak_vram_mib: int | None = None
    math_ok: bool | None = None
    math_reply: str = ""
    non_degenerate_ok: bool | None = None
    uniq4_ratio: float | None = None
    max_rep16: int | None = None
    b1_tps: float | None = None
    b4_agg_tps: float | None = None
    notes: list[str] = field(default_factory=list)
    error: str = ""


def uniq4_and_rep16(text: str) -> tuple[float, int]:
    """Compute 4-gram uniqueness ratio and max 16-char window repetition count to catch garbled loops."""
    words = text.split()
    if len(words) < 8:
        chars = list(text.strip())
        if len(chars) < 8:
            return (0.0 if not chars else 1.0), 1
        grams = [tuple(chars[i : i + 4]) for i in range(len(chars) - 3)]
    else:
        grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    uniq4 = len(set(grams)) / float(max(1, len(grams)))

    s = re.sub(r"\s+", " ", text.strip())
    max_rep = 1
    if len(s) >= 32:
        counts: dict[str, int] = {}
        for i in range(len(s) - 15):
            w = s[i : i + 16]
            c = counts.get(w, 0) + 1
            counts[w] = c
            if c > max_rep:
                max_rep = c
    return round(uniq4, 4), int(max_rep)


def parse_kv_tokens_from_log(log_text: str) -> int | None:
    matches = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log_text)
    if not matches:
        return None
    return int(matches[-1].replace(",", ""))


def query_gpu_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        vals = [int(ln.strip()) for ln in out.splitlines() if ln.strip().isdigit()]
        return max(vals) if vals else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def query_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        return out.splitlines()[0] if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "no-gpu"


def resolve_case_target(case: GateCase, download_dir: Path | None = None) -> tuple[str, list[str], str]:
    """Resolve model serve argument, extra serve flags (e.g. `--ple`), and deploy-check ID."""
    extra = list(case.extra_serve_args)
    if case.catalog_id:
        entry = find_checkpoint_by_id(case.catalog_id)
        if entry is None:
            raise ValueError(f"Unknown catalog checkpoint id: {case.catalog_id}")
        # Check if already present under download_dir
        if download_dir is not None:
            local_primary = download_dir / entry.repo_id.replace("/", "--") / entry.primary_file
            if local_primary.exists():
                if entry.companion_ple is not None:
                    local_ple = download_dir / entry.companion_ple.repo_id.replace("/", "--") / entry.companion_ple.path
                    if local_ple.is_file() and "--ple" not in extra:
                        extra.extend(["--ple", str(local_ple)])
                return str(local_primary), extra, entry.id
        # Fall back to repo:file or repo directly (or HF download during run)
        spec = f"{entry.repo_id}:{entry.primary_file}" if not entry.is_directory else entry.repo_id
        return spec, extra, entry.id

    if case.hf_repo:
        if download_dir is not None and case.hf_file:
            cand = download_dir / case.hf_repo.replace("/", "--") / case.hf_file
            if cand.is_file():
                return str(cand), extra, case.hf_repo
        target = f"{case.hf_repo}:{case.hf_file}" if case.hf_file else case.hf_repo
        return target, extra, case.hf_repo
    raise ValueError(f"GateCase {case.name} has neither catalog_id nor hf_repo")


def ensure_local_model(case: GateCase, download_dir: Path) -> tuple[str, list[str]]:
    """Download required HF checkpoint files into `download_dir` if missing and return `(model_arg, extra_flags)`."""
    download_dir.mkdir(parents=True, exist_ok=True)
    extra = list(case.extra_serve_args)

    def _hf_download(repo_id: str, filename: str | None, revision: str = "main", is_dir: bool = False) -> Path:
        from huggingface_hub import hf_hub_download, snapshot_download

        repo_dir = download_dir / repo_id.replace("/", "--")
        repo_dir.mkdir(parents=True, exist_ok=True)
        if is_dir or filename is None:
            snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(repo_dir))
            return repo_dir
        out_p = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, local_dir=str(repo_dir))
        return Path(out_p)

    if case.catalog_id:
        entry = find_checkpoint_by_id(case.catalog_id)
        if entry is None:
            raise ValueError(f"Unknown catalog_id: {case.catalog_id}")
        if entry.is_directory:
            local_p = _hf_download(entry.repo_id, None, revision=entry.revision, is_dir=True)
            model_arg = str(local_p / entry.primary_file) if entry.primary_file else str(local_p)
        else:
            local_p = _hf_download(entry.repo_id, entry.primary_file, revision=entry.revision)
            for ef in entry.extra_files:
                _hf_download(entry.repo_id, ef, revision=entry.revision)
            model_arg = str(local_p)
        if entry.companion_ple is not None and "--ple" not in extra:
            ple_p = _hf_download(entry.companion_ple.repo_id, entry.companion_ple.path, revision=entry.companion_ple.revision)
            extra.extend(["--ple", str(ple_p)])
        return model_arg, extra

    assert case.hf_repo is not None
    if case.hf_file:
        local_p = _hf_download(case.hf_repo, case.hf_file)
        return str(local_p), extra
    local_p = _hf_download(case.hf_repo, None, is_dir=True)
    return str(local_p), extra


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_ready(proc: subprocess.Popen[str], base_url: str, timeout_s: int, log_path: Path) -> tuple[float, int | None]:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    peak_vram = query_gpu_vram_mib()
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{tail}")
        v = query_gpu_vram_mib()
        if v is not None and (peak_vram is None or v > peak_vram):
            peak_vram = v
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
                if resp.status == 200:
                    return round(time.monotonic() - t0, 1), peak_vram
        except OSError:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server did not become healthy within {timeout_s}s")


def _stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait(timeout=10)
    time.sleep(2.0)


def _served_model_id(base_url: str) -> str:
    data = _http_json(f"{base_url}/v1/models", timeout=15)
    items = data.get("data") or []
    if items and isinstance(items[0], dict) and items[0].get("id"):
        return str(items[0]["id"])
    return "default"


def run_case(
    case: GateCase,
    *,
    kaillm_bin: str,
    download_dir: Path,
    log_dir: Path,
    port: int,
    dry_run: bool = False,
    skip_deploy_check: bool = False,
) -> CaseResult:
    res = CaseResult(name=case.name, path_kind=case.path_kind, profile=case.profile)
    preview_target, preview_extra, deploy_id = resolve_case_target(case, download_dir=download_dir)
    res.model_target = preview_target

    if dry_run:
        res.status = "DRY_RUN"
        res.notes.append(f"cmd: {kaillm_bin} serve {preview_target} --max-model-len {case.max_model_len} {' '.join(preview_extra)}")
        return res

    # 1. Optional zero-flag `kaillm deploy --check --json`
    if not skip_deploy_check and case.catalog_id:
        try:
            chk = subprocess.run(
                [kaillm_bin, "deploy", "--check", "--json", "--model", deploy_id],
                capture_output=True,
                text=True,
                timeout=120,
            )
            res.deploy_check_ok = (chk.returncode == 0)
            if chk.returncode != 0:
                res.notes.append(f"deploy --check rc={chk.returncode}: {(chk.stderr or chk.stdout)[-200:]}")
        except (OSError, subprocess.SubprocessError) as exc:
            res.deploy_check_ok = False
            res.notes.append(f"deploy --check error: {exc}")

    # 2. Ensure weights are present locally
    try:
        model_arg, extra_flags = ensure_local_model(case, download_dir)
        res.model_target = model_arg
    except Exception as exc:
        res.status = "FAIL"
        res.error = f"Download/resolve failed: {exc}"
        return res

    # 3. Launch `kaillm serve` cleanly with zero manual tuning hacks
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"gate_{case.profile}_{case.name}.log"
    cmd = [
        kaillm_bin,
        "serve",
        model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        str(case.max_model_len),
        *extra_flags,
    ]
    env = dict(os.environ)
    for k, v in case.extra_env:
        env[k] = v

    base_url = f"http://127.0.0.1:{port}"
    proc: subprocess.Popen[str] | None = None
    try:
        with log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                start_new_session=True,
            )
        boot_s, peak_vram = _wait_ready(proc, base_url, case.boot_timeout_s, log_path)
        res.boot_seconds = boot_s
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        res.kv_tokens = parse_kv_tokens_from_log(log_txt)
        model_id = _served_model_id(base_url)

        # 4a. Exact math check (allow enough tokens for thinking models to emit final answer)
        math_resp = _http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Compute 17 * 23. Give the exact integer answer."}],
                "max_tokens": 256,
                "temperature": 0.0,
            },
            timeout=240,
        )
        msg = math_resp["choices"][0]["message"]
        math_text = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
        res.math_reply = math_text.strip()[:200]
        res.math_ok = ("391" in math_text)

        # 4b. B=1 decode speed & non-degeneracy check (128 tokens)
        prompt_b1 = (
            "Write a clean Python module implementing a thread-safe LRU cache with TTL expiration "
            "and O(1) get/put operations. Include docstrings and edge-case handling.\n\n```python\n"
        )
        t0 = time.monotonic()
        r1 = _http_json(
            f"{base_url}/v1/completions",
            {
                "model": model_id,
                "prompt": prompt_b1,
                "max_tokens": 128,
                "temperature": 0.2,
                "seed": 42,
                "ignore_eos": True,
            },
            timeout=300,
        )
        dt1 = max(1e-3, time.monotonic() - t0)
        ctok1 = int(r1["usage"]["completion_tokens"])
        txt1 = r1["choices"][0].get("text", "")
        res.b1_tps = round(ctok1 / dt1, 2)
        u4, r16 = uniq4_and_rep16(txt1)
        res.uniq4_ratio = u4
        res.max_rep16 = r16
        res.non_degenerate_ok = (u4 >= 0.45 and r16 <= 5 and len(txt1.strip()) >= 32)

        v_after = query_gpu_vram_mib()
        if v_after is not None and (peak_vram is None or v_after > peak_vram):
            peak_vram = v_after

        # 4c. Optional B=4 concurrent decode throughput
        if case.check_b4:
            prompts_b4 = [
                f"Write a standalone Python function #{i} implementing Dijkstra shortest path with heapq:\n```python\n"
                for i in range(4)
            ]

            def _one(p: str) -> int:
                rr = _http_json(
                    f"{base_url}/v1/completions",
                    {
                        "model": model_id,
                        "prompt": p,
                        "max_tokens": 128,
                        "temperature": 0.2,
                        "seed": 42,
                        "ignore_eos": True,
                    },
                    timeout=360,
                )
                return int(rr["usage"]["completion_tokens"])

            t4 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                toks4 = sum(pool.map(_one, prompts_b4))
            dt4 = max(1e-3, time.monotonic() - t4)
            res.b4_agg_tps = round(toks4 / dt4, 2)
            v4 = query_gpu_vram_mib()
            if v4 is not None and (peak_vram is None or v4 > peak_vram):
                peak_vram = v4

        res.peak_vram_mib = peak_vram

        # Verdict
        failures: list[str] = []
        if not res.math_ok:
            failures.append(f"math check failed (expected 391, got {res.math_reply!r})")
        if not res.non_degenerate_ok:
            failures.append(f"degenerate output (uniq4={res.uniq4_ratio}, max_rep16={res.max_rep16})")
        if res.b1_tps is None or res.b1_tps < case.min_b1_tps:
            failures.append(f"B1 speed {res.b1_tps} < floor {case.min_b1_tps} tok/s")
        if failures:
            res.status = "FAIL"
            res.error = "; ".join(failures)
        else:
            res.status = "PASS"
    except Exception as exc:
        res.status = "FAIL"
        res.error = str(exc)
    finally:
        if proc is not None:
            _stop_server(proc)
    return res


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# kaiLLM Cross-Model Robustness Gate ({report['profile']})",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **GPU:** {report['gpu']}",
        f"- **Summary:** {report['passed']}/{report['total']} passed ({report['failed']} failed)",
        "",
        "| Case | Serving Path | Status | Boot (s) | KV Tokens | Math | Uniq4 | B=1 (tok/s) | B=4 agg (tok/s) | Peak VRAM | Notes / Error |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in report["results"]:
        kv = f"{r['kv_tokens']:,}" if r.get("kv_tokens") else "—"
        boot = f"{r['boot_seconds']:.1f}" if r.get("boot_seconds") is not None else "—"
        math_s = "OK" if r.get("math_ok") is True else ("FAIL" if r.get("math_ok") is False else "—")
        u4 = f"{r['uniq4_ratio']:.2f}" if r.get("uniq4_ratio") is not None else "—"
        b1 = f"{r['b1_tps']:.1f}" if r.get("b1_tps") is not None else "—"
        b4 = f"{r['b4_agg_tps']:.1f}" if r.get("b4_agg_tps") is not None else "—"
        vram = f"{r['peak_vram_mib']:,} MiB" if r.get("peak_vram_mib") is not None else "—"
        msg = r.get("error") or ("; ".join(r.get("notes") or [])) or "—"
        lines.append(
            f"| `{r['name']}` | {r['path_kind']} | **{r['status']}** | {boot} | {kv} | {math_s} | {u4} | {b1} | {b4} | {vram} | {msg[:120]} |"
        )
    lines.append("")
    return "\n".join(lines)


def select_cases(profile: str, case_filter: str | None = None) -> list[GateCase]:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile!r} (expected {', '.join(PROFILES)})")
    cases = list(PROFILES[profile])
    if case_filter:
        wanted = {c.strip() for c in case_filter.split(",") if c.strip()}
        cases = [c for c in cases if c.name in wanted]
        missing = wanted - {c.name for c in cases}
        if missing:
            raise ValueError(f"Unknown case(s) for profile {profile}: {', '.join(sorted(missing))}")
    return cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=tuple(PROFILES.keys()), default="small-gpu")
    ap.add_argument("--cases", help="Comma-separated subset of cases (e.g. inkling,qwen4,public_hf)")
    ap.add_argument("--kaillm-bin", default=shutil.which("kaillm") or "kaillm")
    ap.add_argument("--download-dir", type=Path, default=Path.home() / ".cache/kaillm/gate-models")
    ap.add_argument("--log-dir", type=Path, default=Path("/tmp/kaillm-gate-logs"))
    ap.add_argument("--port", type=int, default=8190)
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands without launching servers")
    ap.add_argument("--skip-deploy-check", action="store_true")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--md-out", type=Path)
    args = ap.parse_args(argv)

    cases = select_cases(args.profile, args.cases)
    results: list[CaseResult] = []
    for case in cases:
        print(f"=== robustness_gate [{args.profile}] :: {case.name} ({case.path_kind}) ===", flush=True)
        r = run_case(
            case,
            kaillm_bin=args.kaillm_bin,
            download_dir=args.download_dir,
            log_dir=args.log_dir,
            port=args.port,
            dry_run=args.dry_run,
            skip_deploy_check=args.skip_deploy_check,
        )
        results.append(r)
        print(
            f"  -> {r.status} | boot={r.boot_seconds}s b1={r.b1_tps} b4={r.b4_agg_tps} "
            f"math={r.math_ok} uniq4={r.uniq4_ratio} err={r.error or 'none'}",
            flush=True,
        )

    passed = sum(1 for r in results if r.status in ("PASS", "DRY_RUN"))
    failed = sum(1 for r in results if r.status == "FAIL")
    report = {
        "schema": "kaillm-robustness-gate-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "profile": args.profile,
        "gpu": query_gpu_name(),
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "results": [asdict(r) for r in results],
    }
    md = render_markdown_report(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8")
    print("\n" + md, flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
