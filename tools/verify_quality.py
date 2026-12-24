#!/usr/bin/env python3
"""Quality preservation verifier for muse_spark_bf16 (SPEC.md §6.5).

Verifies:
  1. Greedy (temperature=0.0) output equivalence across multi-domain text + multimodal prompts.
  2. MSLG v1 logit parity (Top-1 >= 98%, Top-5 == 100%, mean_kld < 0.01, target < 1e-3)
     via `muse-spark-bf16 kld` and/or built-in exact FP64 MSLG v1 KLD verifier.

Usage:
  # Compare baseline vs optimized result directories:
  uv run tools/verify_quality.py --baseline-dir results/baseline --optimized-dir results/optimized

  # Capture greedy multi-domain outputs from a running server:
  uv run tools/verify_quality.py --capture-dir results/baseline --base-url http://127.0.0.1:8196

  # Compare two MSLG v1 logits files directly (e.g., against ref_logits_true_bf16_4k.bin):
  uv run tools/verify_quality.py --ref-logits results/ref_logits_true_bf16_4k.bin --test-logits results/test_logits.bin
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np

TEST_FILES = Path("tests/fixtures")
DEFAULT_KLD_REF = Path("results/ref_logits_true_bf16_4k.bin")

GREEDY_TEXT_PROMPTS = [
    ("math", "Compute 17 * 23 + 19. Show one short line of work and the final integer."),
    ("code", "Write a Python function `is_palindrome(s: str) -> bool` ignoring spaces and case."),
    ("chat", "List the four seasons of the year in chronological order starting from spring."),
    ("reasoning", "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost?"),
]


def read_mslg_v1(path: Path) -> dict[str, Any]:
    """Read an MSLG v1 binary logits file."""
    with path.open("rb") as f:
        hdr = f.read(20)
        if len(hdr) != 20:
            raise ValueError(f"{path}: truncated MSLG header ({len(hdr)} bytes)")
        magic, version, n_tok, n_eval, vocab_size = struct.unpack("<4sIIII", hdr)
        if magic != b"MSLG":
            raise ValueError(f"{path}: invalid magic {magic!r}, expected b'MSLG'")
        if version != 1:
            raise ValueError(f"{path}: unsupported MSLG version {version}, expected 1")
        tokens = np.frombuffer(f.read(n_tok * 4), dtype=np.uint32).copy()
        eval_pos = np.frombuffer(f.read(n_eval * 4), dtype=np.uint32).copy()
        logits_bytes = f.read(n_eval * vocab_size * 4)
        expected_bytes = n_eval * vocab_size * 4
        if len(tokens) != n_tok or len(eval_pos) != n_eval or len(logits_bytes) != expected_bytes:
            raise ValueError(f"{path}: file truncated relative to header ({n_tok=}, {n_eval=}, {vocab_size=})")
        logits = np.frombuffer(logits_bytes, dtype=np.float32).reshape(n_eval, vocab_size).copy()

    return {
        "version": version,
        "n_tok": n_tok,
        "n_eval": n_eval,
        "vocab_size": vocab_size,
        "tokens": tokens,
        "eval_pos": eval_pos,
        "logits": logits,
    }


def write_mslg_v1(
    path: Path,
    tokens: np.ndarray,
    eval_pos: np.ndarray,
    logits: np.ndarray,
) -> None:
    """Write an MSLG v1 binary logits file (helper for tests & fixtures)."""
    tokens_u32 = np.asarray(tokens, dtype=np.uint32)
    eval_u32 = np.asarray(eval_pos, dtype=np.uint32)
    logits_f32 = np.asarray(logits, dtype=np.float32)
    if logits_f32.ndim != 2:
        raise ValueError(f"logits must be 2D, got {logits_f32.shape}")
    n_tok = int(tokens_u32.shape[0])
    n_eval, vocab_size = logits_f32.shape
    if eval_u32.shape[0] != n_eval:
        raise ValueError("eval_pos length must match logits.shape[0]")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<4sIIII", b"MSLG", 1, n_tok, n_eval, vocab_size))
        f.write(tokens_u32.tobytes())
        f.write(eval_u32.tobytes())
        f.write(logits_f32.tobytes())


def compute_mslg_kld(
    ref_path: Path,
    test_path: Path,
    *,
    min_top1: float = 0.98,
    min_top5: float = 1.00,
    max_mean_kld: float = 0.01,
) -> dict[str, Any]:
    """Compute FP64 mean/p95/max KLD, Top-1, and Top-5 match between two MSLG v1 files."""
    ref = read_mslg_v1(ref_path)
    tst = read_mslg_v1(test_path)

    if ref["n_eval"] != tst["n_eval"] or ref["vocab_size"] != tst["vocab_size"]:
        raise ValueError(
            f"Shape mismatch: ref=({ref['n_eval']}, {ref['vocab_size']}) vs test=({tst['n_eval']}, {tst['vocab_size']})"
        )
    if not np.array_equal(ref["eval_pos"], tst["eval_pos"]):
        raise ValueError("eval_pos mismatch between reference and test MSLG files")

    ref_l = ref["logits"].astype(np.float64)
    tst_l = tst["logits"].astype(np.float64)

    # Numerically stable log-softmax in FP64
    ref_max = np.max(ref_l, axis=1, keepdims=True)
    tst_max = np.max(tst_l, axis=1, keepdims=True)
    ref_lse = ref_max + np.log(np.sum(np.exp(ref_l - ref_max), axis=1, keepdims=True))
    tst_lse = tst_max + np.log(np.sum(np.exp(tst_l - tst_max), axis=1, keepdims=True))

    log_p = ref_l - ref_lse
    log_q = tst_l - tst_lse
    p = np.exp(log_p)
    klds = np.sum(p * (log_p - log_q), axis=1)
    klds = np.maximum(klds, 0.0)

    ref_top1 = np.argmax(ref_l, axis=1)
    tst_top1 = np.argmax(tst_l, axis=1)
    top1_rate = float(np.mean(ref_top1 == tst_top1))

    # Top-5: reference argmax appears within test's top-5 logits
    top5_idx = np.argpartition(tst_l, -min(5, tst_l.shape[1]), axis=1)[:, -min(5, tst_l.shape[1]) :]
    top5_hits = np.array([ref_top1[i] in top5_idx[i] for i in range(len(ref_top1))], dtype=bool)
    top5_rate = float(np.mean(top5_hits))

    mean_kld = float(np.mean(klds))
    p95_kld = float(np.percentile(klds, 95))
    max_kld = float(np.max(klds))

    passed = (top1_rate >= min_top1) and (top5_rate >= min_top5) and (mean_kld < max_mean_kld)
    return {
        "ok": passed,
        "n_eval": int(ref["n_eval"]),
        "vocab_size": int(ref["vocab_size"]),
        "top1_match": round(top1_rate, 6),
        "top5_match": round(top5_rate, 6),
        "mean_kld": mean_kld,
        "p95_kld": p95_kld,
        "max_kld": max_kld,
        "target_1e3_met": mean_kld < 1e-3,
        "thresholds": {
            "min_top1": min_top1,
            "min_top5": min_top5,
            "max_mean_kld": max_mean_kld,
        },
    }


def run_cli_kld(binary: str, ref_path: Path, test_path: Path) -> dict[str, Any]:
    """Invoke `muse-spark-bf16 kld --ref ... --test ...` and parse output."""
    cmd = [binary, "kld", "--ref", str(ref_path), "--test", str(test_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"`{' '.join(cmd)}` failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    out = proc.stdout.strip()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        pass
    m_kld = re.search(r"mean_kld\s*[:=]\s*([0-9eE.+\-]+)", out)
    m_t1 = re.search(r"top1[^\d]*([0-9.]+)", out, re.IGNORECASE)
    m_t5 = re.search(r"top5[^\d]*([0-9.]+)", out, re.IGNORECASE)
    return {
        "raw": out,
        "mean_kld": float(m_kld.group(1)) if m_kld else None,
        "top1_match": float(m_t1.group(1)) if m_t1 else None,
        "top5_match": float(m_t5.group(1)) if m_t5 else None,
    }


def compare_greedy_outputs(
    baseline_outputs: dict[str, str],
    optimized_outputs: dict[str, str],
    *,
    min_exact_match: float = 1.0,
) -> dict[str, Any]:
    """Compare greedy temperature=0.0 outputs across prompt keys."""
    if not baseline_outputs:
        raise ValueError("baseline_outputs is empty")
    keys = sorted(baseline_outputs.keys())
    comparisons: list[dict[str, Any]] = []
    exact_hits = 0

    for k in keys:
        if k not in optimized_outputs:
            comparisons.append({"id": k, "match": False, "reason": "missing in optimized outputs"})
            continue
        b_txt = baseline_outputs[k].strip()
        o_txt = optimized_outputs[k].strip()
        if not b_txt or not o_txt:
            comparisons.append(
                {
                    "id": k,
                    "match": False,
                    "reason": "empty output",
                    "baseline_len": len(b_txt),
                    "optimized_len": len(o_txt),
                    "baseline_preview": b_txt[:80],
                    "optimized_preview": o_txt[:80],
                }
            )
            continue
        is_match = b_txt == o_txt
        if is_match:
            exact_hits += 1
        comparisons.append(
            {
                "id": k,
                "match": is_match,
                "baseline_len": len(b_txt),
                "optimized_len": len(o_txt),
                "baseline_preview": b_txt[:80],
                "optimized_preview": o_txt[:80],
            }
        )

    rate = exact_hits / len(keys)
    return {
        "ok": rate >= min_exact_match,
        "exact_match_rate": round(rate, 4),
        "exact_matches": exact_hits,
        "total_prompts": len(keys),
        "min_exact_match": min_exact_match,
        "comparisons": comparisons,
    }


def load_outputs_from_dir(d: Path) -> dict[str, str]:
    """Load greedy prompt outputs from outputs.json / baseline_outputs.json / multimodal json."""
    merged: dict[str, str] = {}
    candidates = [
        d / "outputs.json",
        d / "baseline_outputs.json",
        d / "optimized_outputs.json",
        d / "baseline_multimodal.json",
        d / "optimized_multimodal.json",
    ]
    for p in candidates:
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                if "outputs" in obj and isinstance(obj["outputs"], dict):
                    for k, v in obj["outputs"].items():
                        merged[str(k)] = str(v)
                else:
                    for k, v in obj.items():
                        if isinstance(v, str):
                            merged[str(k)] = v
    return merged


def capture_greedy_suite(
    base_url: str,
    model: str,
    out_dir: Path,
    *,
    include_multimodal: bool = True,
    max_tokens: int = 512,
    reasoning_effort: str = "low",
    api_key: str | None = None,
) -> dict[str, str]:
    """Capture deterministic greedy (temperature=0.0) outputs across text + multimodal prompts."""
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    outputs: dict[str, str] = {}

    with httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=600.0) as client:
        supported_mods = {"text", "image", "audio", "video"}
        try:
            mr = client.get("/v1/models")
            if mr.status_code == 200:
                mdata = (mr.json().get("data") or [])
                if mdata:
                    if not model:
                        model = mdata[0].get("id") or "Muse-Spark-Open-816B-A42B"
                    if "input_modalities" in mdata[0]:
                        supported_mods = set(mdata[0]["input_modalities"])
        except Exception:
            pass
        if not model:
            model = "Muse-Spark-Open-816B-A42B"

        for key, prompt in GREEDY_TEXT_PROMPTS:
            r = client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "reasoning_effort": reasoning_effort,
                },
            )
            r.raise_for_status()
            txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if not txt:
                raise RuntimeError(f"Captured empty content for text:{key}; increase --max-tokens ({max_tokens})")
            outputs[f"text:{key}"] = txt

        if include_multimodal:
            face = TEST_FILES / "face.jpeg"
            if "image" in supported_mods and face.is_file():
                b64 = base64.b64encode(face.read_bytes()).decode("ascii")
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                    {"type": "text", "text": "Describe the image in one sentence."},
                                ],
                            }
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "reasoning_effort": reasoning_effort,
                    },
                )
                r.raise_for_status()
                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if not txt:
                    raise RuntimeError(f"Captured empty content for image:face; increase --max-tokens ({max_tokens})")
                outputs["image:face"] = txt

            audio = TEST_FILES / "2420 N 930 E.m4a"
            if "audio" in supported_mods and audio.is_file():
                b64 = base64.b64encode(audio.read_bytes()).decode("ascii")
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "input_audio", "input_audio": {"data": b64, "format": "m4a"}},
                                    {"type": "text", "text": "Transcribe what is spoken in this audio clip."},
                                ],
                            }
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "reasoning_effort": reasoning_effort,
                    },
                )
                r.raise_for_status()
                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if not txt:
                    raise RuntimeError(f"Captured empty content for audio:m4a; increase --max-tokens ({max_tokens})")
                outputs["audio:m4a"] = txt

            video = TEST_FILES / "v15044gf0000dboi6k7og65usu5j7960.MP4"
            if "video" in supported_mods and video.is_file():
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "video_url", "video_url": {"url": str(video)}},
                                    {"type": "text", "text": "Describe what happens in this video clip in one sentence."},
                                ],
                            }
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "reasoning_effort": reasoning_effort,
                    },
                )
                r.raise_for_status()
                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if not txt:
                    raise RuntimeError(f"Captured empty content for video:mp4; increase --max-tokens ({max_tokens})")
                outputs["video:mp4"] = txt

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "outputs.json").write_text(json.dumps({"outputs": outputs}, indent=2), encoding="utf-8")
    return outputs


def find_logits_in_dir(d: Path) -> Path | None:
    for name in ("logits.bin", "baseline_logits.bin", "optimized_logits.bin"):
        p = d / name
        if p.is_file():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify greedy output + MSLG v1 logit parity for muse_spark_bf16")
    ap.add_argument("--baseline-dir", type=Path, help="Baseline results directory")
    ap.add_argument("--optimized-dir", type=Path, help="Optimized results directory")
    ap.add_argument("--ref-logits", type=Path, help="Reference MSLG v1 logits file")
    ap.add_argument("--test-logits", type=Path, help="Test MSLG v1 logits file")
    ap.add_argument("--binary", help="Optional muse-spark-bf16 binary to also run `muse-spark-bf16 kld`")
    ap.add_argument("--min-exact-match", type=float, default=1.0)
    ap.add_argument("--min-top1", type=float, default=0.98)
    ap.add_argument("--min-top5", type=float, default=1.00)
    ap.add_argument("--max-mean-kld", type=float, default=0.01)

    # Capture mode
    ap.add_argument("--capture-dir", type=Path, help="Capture greedy outputs from a live server into this dir")
    ap.add_argument("--base-url", default="http://127.0.0.1:8196")
    ap.add_argument("--model", default="")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--no-multimodal", action="store_true")
    args = ap.parse_args()

    if args.capture_dir:
        captured = capture_greedy_suite(
            args.base_url,
            args.model,
            args.capture_dir,
            include_multimodal=not args.no_multimodal,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            api_key=os.environ.get("MUSE_API_KEY") or None,
        )
        print(json.dumps({"ok": True, "captured": len(captured), "dir": str(args.capture_dir)}, indent=2))
        return 0

    report: dict[str, Any] = {"ok": True}

    if args.baseline_dir and args.optimized_dir:
        b_out = load_outputs_from_dir(args.baseline_dir)
        o_out = load_outputs_from_dir(args.optimized_dir)
        if b_out or o_out:
            greedy_res = compare_greedy_outputs(b_out, o_out, min_exact_match=args.min_exact_match)
            report["greedy"] = greedy_res
            if not greedy_res["ok"]:
                report["ok"] = False

        ref_bin = args.ref_logits or find_logits_in_dir(args.baseline_dir)
        tst_bin = args.test_logits or find_logits_in_dir(args.optimized_dir)
        if ref_bin and tst_bin:
            kld_res = compute_mslg_kld(
                ref_bin,
                tst_bin,
                min_top1=args.min_top1,
                min_top5=args.min_top5,
                max_mean_kld=args.max_mean_kld,
            )
            if args.binary:
                kld_res["cli_kld"] = run_cli_kld(args.binary, ref_bin, tst_bin)
            report["kld"] = kld_res
            if not kld_res["ok"]:
                report["ok"] = False
        elif not b_out:
            raise SystemExit("No outputs.json or logits.bin found in baseline/optimized directories")
    elif args.ref_logits and args.test_logits:
        kld_res = compute_mslg_kld(
            args.ref_logits,
            args.test_logits,
            min_top1=args.min_top1,
            min_top5=args.min_top5,
            max_mean_kld=args.max_mean_kld,
        )
        if args.binary:
            kld_res["cli_kld"] = run_cli_kld(args.binary, args.ref_logits, args.test_logits)
        report["kld"] = kld_res
        report["ok"] = kld_res["ok"]
    else:
        ap.error("Provide --baseline-dir & --optimized-dir, --ref-logits & --test-logits, or --capture-dir")

    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
