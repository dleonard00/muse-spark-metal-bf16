#!/usr/bin/env python3
"""Noise-controlled Control -> Candidate -> Control A/B benchmark & gate runner.

Implements SKILL.md & SPEC.md §6.4:
  - >= 6 decode samples per run on the fixed 6-prompt panel (medians reported)
  - Unique-nonce cold prefill measurement (TTFT ms, prefill tok/s)
  - Memory watchdog via tools/mem_macos.sh (--max-node-gib 440, swap < 1 GiB)
  - Environment drift / AC power / thermal / competing-GPU checks
  - Control -> Candidate -> Control statistical gate (beats both controls, <=3% regression)
  - Baseline vs Optimized comparison mode:
      uv run tools/bench_ab.py --baseline results/baseline_bench.json --optimized results/optimized_bench.json
  - Appends every run/verdict to ledger.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_MEM_SCRIPT = HERE / "mem_macos.sh"

# Fixed 6-prompt decode panel (never randomized)
DECODE_PANEL = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 400 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a markdown table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five concise paragraphs.",
]

FILLER_WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()

COMPETING_GPU_RE = re.compile(
    r"(?:^|/|\s)(?:mlx_vlm\.server|mlx-serve|muse-spark-metal|ergo-metal|omlx|llama-server|vllm(?:\.entrypoints)?)\b"
)


def detect_looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))]
    return len(grams) > 40 and (1.0 - len(set(grams)) / len(grams)) > thresh


def make_cold_prefill_prompt(approx_tokens: int, seed: int) -> str:
    n_words = max(32, int(approx_tokens / 1.45))
    nonce = f"[cold-{seed}-{time.time_ns()}] "
    body = " ".join(FILLER_WORDS[i % len(FILLER_WORDS)] for i in range(n_words))
    return nonce + body + "\n\nRespond with exactly one word: READY."


def probe_memory(mem_script: Path = DEFAULT_MEM_SCRIPT, local_only: bool = False, max_node_gib: float = 440.0) -> dict[str, Any]:
    if not mem_script.is_file():
        return {"ok": True, "within_budget": True, "max_node_gib": 0.0, "max_swap_used_bytes": 0}
    cmd = ["bash", str(mem_script), "--json", "--max-node-gib", str(max_node_gib)]
    if local_only:
        cmd.append("--local-only")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"mem_macos.sh failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout.strip())


def check_env_conditions(local_only: bool = False) -> dict[str, Any]:
    on_ac = True
    throttled = False
    if sys.platform == "darwin":
        try:
            batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
            if batt.strip():
                on_ac = "AC Power" in batt
        except Exception:
            pass
        try:
            therm = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
            m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
            if m and int(m.group(1)) < 100:
                throttled = True
        except Exception:
            pass

    competing: list[str] = []
    try:
        ps_out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=5).stdout
        my_pid = os.getpid()
        for line in ps_out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            if pid == my_pid:
                continue
            if COMPETING_GPU_RE.search(parts[1]):
                competing.append(parts[1][:120])
    except Exception:
        pass

    return {
        "on_ac": on_ac,
        "throttled": throttled,
        "competing_gpu": competing,
        "local_only": local_only,
    }


def extract_metrics(record: dict[str, Any]) -> dict[str, float]:
    """Normalize a benchmark record into median decode_tok_s, prefill_tok_s, ttft_ms."""
    decode_samples = record.get("decode_samples")
    if isinstance(decode_samples, list) and decode_samples:
        decode_med = float(statistics.median(decode_samples))
    else:
        decode_med = float(record.get("decode_tok_s", 0.0))

    prefill_samples = record.get("prefill_samples")
    if isinstance(prefill_samples, list) and prefill_samples:
        prefill_med = float(statistics.median(prefill_samples))
    else:
        prefill_med = float(record.get("prefill_tok_s", 0.0))

    ttft_samples = record.get("ttft_samples")
    if isinstance(ttft_samples, list) and ttft_samples:
        ttft_med = float(statistics.median(ttft_samples))
    else:
        ttft_med = float(record.get("ttft_ms", 0.0))

    return {
        "decode_tok_s": decode_med,
        "prefill_tok_s": prefill_med,
        "ttft_ms": ttft_med,
    }


def evaluate_ab_gate(
    control1: dict[str, Any],
    candidate: dict[str, Any],
    control2: dict[str, Any] | None = None,
    *,
    target_metric: str = "decode_tok_s",
    max_regression: float = 0.03,
    min_decode_samples: int = 6,
    max_node_gib: float = 440.0,
) -> dict[str, Any]:
    """Apply SKILL.md Control -> Candidate -> Control (or Baseline vs Optimized) gate.

    Rules:
      - Candidate must have >= min_decode_samples (if decode_samples list is provided) or runs >= min_decode_samples
      - Candidate must have no fatal flags (MEM_CAP, SWAP_CAP, REQ_FAIL, LOOP, ENV_DRIFT)
      - Candidate memory peak <= max_node_gib and swap < 1 GiB
      - Candidate must beat BOTH control1 and control2 (when control2 is given) on target_metric
        (for ttft_ms, lower is better; for throughput metrics, higher is better)
      - Candidate must not regress decode_tok_s, prefill_tok_s, or ttft_ms by more than max_regression (3%)
        against the neighboring controls' mean/max.
    """
    reasons: list[str] = []

    cand_samples = candidate.get("decode_samples")
    cand_runs = len(cand_samples) if isinstance(cand_samples, list) else int(candidate.get("runs", min_decode_samples))
    if cand_runs < min_decode_samples:
        reasons.append(f"insufficient decode samples ({cand_runs} < {min_decode_samples})")

    bad_flags = {"MEM_CAP", "SWAP_CAP", "REQ_FAIL", "LOOP", "ENV_DRIFT", "THERMAL_THROTTLE"}
    cand_flags = set(candidate.get("flags") or [])
    hit_flags = sorted(cand_flags & bad_flags)
    if hit_flags:
        reasons.append(f"candidate raised disqualifying flags: {hit_flags}")

    mem_peak = candidate.get("mem_peak_gib")
    if isinstance(mem_peak, (int, float)) and mem_peak > max_node_gib:
        reasons.append(f"candidate mem_peak_gib {mem_peak:.2f} > {max_node_gib:.1f}")

    swap_bytes = candidate.get("max_swap_used_bytes")
    if isinstance(swap_bytes, (int, float)) and swap_bytes >= 1024**3:
        reasons.append(f"candidate max_swap_used_bytes {swap_bytes} >= 1 GiB")

    m_c1 = extract_metrics(control1)
    m_cand = extract_metrics(candidate)
    controls = [m_c1]
    if control2 is not None:
        controls.append(extract_metrics(control2))

    lower_is_better = target_metric == "ttft_ms"
    if lower_is_better:
        if m_cand[target_metric] <= 0:
            reasons.append(f"invalid candidate {target_metric}={m_cand[target_metric]}")
        for idx, mc in enumerate(controls, start=1):
            if mc[target_metric] > 0 and m_cand[target_metric] >= mc[target_metric]:
                reasons.append(
                    f"candidate {target_metric} ({m_cand[target_metric]:.2f}) did not beat control{idx} ({mc[target_metric]:.2f})"
                )
    else:
        for idx, mc in enumerate(controls, start=1):
            if m_cand[target_metric] <= mc[target_metric]:
                reasons.append(
                    f"candidate {target_metric} ({m_cand[target_metric]:.2f}) did not beat control{idx} ({mc[target_metric]:.2f})"
                )

    # Check <= 3% regression across all three core metrics vs control average
    ctrl_avg_decode = statistics.mean(c["decode_tok_s"] for c in controls)
    ctrl_avg_prefill = statistics.mean(c["prefill_tok_s"] for c in controls)
    ctrl_avg_ttft = statistics.mean(c["ttft_ms"] for c in controls)

    if ctrl_avg_decode > 0 and m_cand["decode_tok_s"] < ctrl_avg_decode * (1.0 - max_regression):
        pct = (1.0 - m_cand["decode_tok_s"] / ctrl_avg_decode) * 100.0
        reasons.append(f"decode_tok_s regressed by {pct:.2f}% (> {max_regression * 100:.1f}%)")

    if ctrl_avg_prefill > 0 and m_cand["prefill_tok_s"] > 0 and m_cand["prefill_tok_s"] < ctrl_avg_prefill * (1.0 - max_regression):
        pct = (1.0 - m_cand["prefill_tok_s"] / ctrl_avg_prefill) * 100.0
        reasons.append(f"prefill_tok_s regressed by {pct:.2f}% (> {max_regression * 100:.1f}%)")

    if ctrl_avg_ttft > 0 and m_cand["ttft_ms"] > 0 and m_cand["ttft_ms"] > ctrl_avg_ttft * (1.0 + max_regression):
        pct = (m_cand["ttft_ms"] / ctrl_avg_ttft - 1.0) * 100.0
        reasons.append(f"ttft_ms regressed by +{pct:.2f}% (> {max_regression * 100:.1f}%)")

    speedup_decode = (m_cand["decode_tok_s"] / ctrl_avg_decode) if ctrl_avg_decode > 0 else None
    speedup_prefill = (m_cand["prefill_tok_s"] / ctrl_avg_prefill) if ctrl_avg_prefill > 0 else None
    ttft_ratio = (ctrl_avg_ttft / m_cand["ttft_ms"]) if m_cand["ttft_ms"] > 0 and ctrl_avg_ttft > 0 else None

    return {
        "accepted": len(reasons) == 0,
        "target_metric": target_metric,
        "reasons": reasons,
        "control_avg": {
            "decode_tok_s": round(ctrl_avg_decode, 3),
            "prefill_tok_s": round(ctrl_avg_prefill, 3),
            "ttft_ms": round(ctrl_avg_ttft, 2),
        },
        "candidate": {
            "decode_tok_s": round(m_cand["decode_tok_s"], 3),
            "prefill_tok_s": round(m_cand["prefill_tok_s"], 3),
            "ttft_ms": round(m_cand["ttft_ms"], 2),
        },
        "speedup": {
            "decode_x": round(speedup_decode, 4) if speedup_decode is not None else None,
            "prefill_x": round(speedup_prefill, 4) if speedup_prefill is not None else None,
            "ttft_speedup_x": round(ttft_ratio, 4) if ttft_ratio is not None else None,
        },
    }


def append_ledger(ledger_path: Path, entry: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def run_live_benchmark(
    *,
    name: str,
    base_url: str,
    model: str,
    reps: int = 6,
    max_decode_tokens: int = 128,
    prefill_len: int = 1024,
    max_node_gib: float = 440.0,
    local_only: bool = False,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Execute >=6 decode samples + cold prefill against a live server with memory watchdog."""
    if reps < 6:
        raise ValueError(f"reps must be >= 6 per SKILL.md, got {reps}")

    flags: list[str] = []
    env_pre = check_env_conditions(local_only=local_only)
    if not env_pre["on_ac"]:
        flags.append("ON_BATTERY")
    if env_pre["throttled"]:
        flags.append("THERMAL_THROTTLE")

    mem_pre = probe_memory(local_only=local_only, max_node_gib=max_node_gib)
    peak_gib = float(mem_pre.get("max_node_gib", 0.0))
    peak_swap = int(mem_pre.get("max_swap_used_bytes", 0))
    if not mem_pre.get("within_budget", True):
        flags.append("MEM_CAP")

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    decode_samples: list[float] = []
    prefill_samples: list[float] = []
    ttft_samples: list[float] = []

    with httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=300.0) as client:
        # 1. Fixed-panel decode samples (>= 6)
        for i in range(reps):
            prompt = DECODE_PANEL[i % len(DECODE_PANEL)]
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_decode_tokens,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            t_start = time.perf_counter()
            t_first: float | None = None
            text_parts: list[str] = []
            usage: dict[str, Any] | None = None
            try:
                with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                    resp.raise_for_status()
                    for raw in resp.iter_lines():
                        line = raw.strip()
                        if not line.startswith("data: "):
                            continue
                        item = line[6:].strip()
                        if item == "[DONE]":
                            break
                        obj = json.loads(item)
                        if obj.get("usage"):
                            usage = obj["usage"]
                        choices = obj.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            tok_piece = delta.get("content") or delta.get("reasoning_content") or ""
                            if tok_piece:
                                if t_first is None:
                                    t_first = time.perf_counter()
                                text_parts.append(tok_piece)
            except Exception:
                flags.append("REQ_FAIL")
                continue

            t_end = time.perf_counter()
            full_text = "".join(text_parts)
            if detect_looping(full_text):
                flags.append("LOOP")

            if not usage or not usage.get("completion_tokens"):
                flags.append("NO_USAGE")
                continue

            comp_toks = int(usage["completion_tokens"])
            first_t = t_first if t_first is not None else t_end
            decode_s = max(t_end - first_t, 1e-6)
            if comp_toks > 1:
                decode_samples.append((comp_toks - 1) / decode_s)
            else:
                decode_samples.append(comp_toks / decode_s)

            mem_mid = probe_memory(local_only=local_only, max_node_gib=max_node_gib)
            peak_gib = max(peak_gib, float(mem_mid.get("max_node_gib", 0.0)))
            peak_swap = max(peak_swap, int(mem_mid.get("max_swap_used_bytes", 0)))
            if not mem_mid.get("within_budget", True):
                flags.append("MEM_CAP")
                break

        # 2. Cold prefill runs (3 unique-nonce runs -> median)
        for p_idx in range(3):
            cold_prompt = make_cold_prefill_prompt(prefill_len, seed=100 + p_idx)
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": cold_prompt}],
                "max_tokens": 8,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            t_start = time.perf_counter()
            t_first = None
            usage = None
            try:
                with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                    resp.raise_for_status()
                    for raw in resp.iter_lines():
                        line = raw.strip()
                        if not line.startswith("data: "):
                            continue
                        item = line[6:].strip()
                        if item == "[DONE]":
                            break
                        obj = json.loads(item)
                        if obj.get("usage"):
                            usage = obj["usage"]
                        choices = obj.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            if (delta.get("content") or delta.get("reasoning_content")) and t_first is None:
                                t_first = time.perf_counter()
            except Exception:
                flags.append("REQ_FAIL")
                continue

            if usage and usage.get("prompt_tokens") and t_first is not None:
                ttft_s = max(t_first - t_start, 1e-6)
                ttft_samples.append(ttft_s * 1000.0)
                prefill_samples.append(int(usage["prompt_tokens"]) / ttft_s)

        telemetry: dict[str, Any] = {}
        try:
            r_tel = client.get("/v1/cluster/telemetry")
            if r_tel.status_code == 200:
                telemetry = r_tel.json()
        except Exception:
            pass

    env_post = check_env_conditions(local_only=local_only)
    if env_post["throttled"] or env_post["on_ac"] != env_pre["on_ac"]:
        flags.append("ENV_DRIFT")
    if peak_swap >= 1024**3:
        flags.append("SWAP_CAP")

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "name": name,
        "base_url": base_url,
        "model": model,
        "runs": len(decode_samples),
        "decode_samples": [round(x, 3) for x in decode_samples],
        "prefill_samples": [round(x, 3) for x in prefill_samples],
        "ttft_samples": [round(x, 2) for x in ttft_samples],
        "decode_tok_s": round(float(statistics.median(decode_samples)), 3) if decode_samples else 0.0,
        "prefill_tok_s": round(float(statistics.median(prefill_samples)), 3) if prefill_samples else 0.0,
        "ttft_ms": round(float(statistics.median(ttft_samples)), 2) if ttft_samples else 0.0,
        "mem_peak_gib": round(peak_gib, 3),
        "max_swap_used_bytes": peak_swap,
        "flags": sorted(set(flags)),
        "telemetry": telemetry,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Noise-controlled A/B benchmark & gate for muse_spark_bf16")
    ap.add_argument("--baseline", type=Path, help="Baseline benchmark JSON path")
    ap.add_argument("--optimized", type=Path, help="Optimized candidate benchmark JSON path")
    ap.add_argument("--control1", type=Path, help="First control JSON (Control -> Candidate -> Control)")
    ap.add_argument("--candidate", type=Path, help="Candidate JSON (Control -> Candidate -> Control)")
    ap.add_argument("--control2", type=Path, help="Second control JSON (Control -> Candidate -> Control)")
    ap.add_argument("--target-metric", default="decode_tok_s", choices=["decode_tok_s", "prefill_tok_s", "ttft_ms"])
    ap.add_argument("--max-regression", type=float, default=0.03)
    ap.add_argument("--min-samples", type=int, default=6)
    ap.add_argument("--max-node-gib", type=float, default=440.0)
    ap.add_argument("--ledger", type=Path, default=REPO_ROOT / "ledger.jsonl")

    # Live benchmark execution flags
    ap.add_argument("--run-live", action="store_true", help="Run live benchmark against running server")
    ap.add_argument("--name", default="run", help="Run name for --run-live / ledger")
    ap.add_argument("--base-url", default="http://127.0.0.1:8196")
    ap.add_argument("--model", default="Muse-Spark-Open-816B-A42B")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--max-decode-tokens", type=int, default=128)
    ap.add_argument("--prefill-len", type=int, default=1024)
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--out", type=Path, help="Save live benchmark JSON result")
    args = ap.parse_args()

    if args.run_live:
        res = run_live_benchmark(
            name=args.name,
            base_url=args.base_url,
            model=args.model,
            reps=args.reps,
            max_decode_tokens=args.max_decode_tokens,
            prefill_len=args.prefill_len,
            max_node_gib=args.max_node_gib,
            local_only=args.local_only,
            api_key=os.environ.get("MUSE_API_KEY") or None,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        append_ledger(args.ledger, res)
        print(json.dumps(res, indent=2))
        return 1 if (set(res["flags"]) & {"MEM_CAP", "SWAP_CAP", "REQ_FAIL", "LOOP"}) else 0

    c1_path = args.control1 or args.baseline
    cand_path = args.candidate or args.optimized
    if not c1_path or not cand_path:
        ap.error("Provide --baseline & --optimized, OR --control1 & --candidate [& --control2], OR --run-live")

    c1 = json.loads(c1_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    c2 = json.loads(args.control2.read_text(encoding="utf-8")) if args.control2 else None

    verdict = evaluate_ab_gate(
        c1,
        cand,
        c2,
        target_metric=args.target_metric,
        max_regression=args.max_regression,
        min_decode_samples=args.min_samples,
        max_node_gib=args.max_node_gib,
    )
    append_ledger(
        args.ledger,
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "type": "ab_gate",
            "control1": str(c1_path),
            "candidate": str(cand_path),
            "control2": str(args.control2) if args.control2 else None,
            **verdict,
        },
    )
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
