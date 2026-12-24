#!/usr/bin/env python3
"""Verify multi-rail (2+ rails) TB5 RDMA execution for muse_spark_bf16.

Supports validating:
  1. Live server `/v1/cluster/telemetry` JSON (optionally triggering a short inference first)
  2. `muse-spark-bf16 verify-rdma` CLI output (JSON or structured text)
  3. Saved JSON files (`--json-file`)

Acceptance assertions (SPEC.md §6.1 & §4.5):
  - world_size == 2
  - len(rdma_rails) >= 2, unique, each matching ^rdma_en\\d+$ (e.g. ["rdma_en2", "rdma_en13"]
    or 4-rail ["rdma_en2", "rdma_en13", "rdma_en3", "rdma_en4"])
  - per_rail_bytes_sent[i] > 0 (and per_rail_bytes_recv[i] > 0 when present) for every active rail
  - rdma_allreduce_ops >= 124 per generated token (live inference telemetry)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

RAIL_NAME_RE = re.compile(r"^rdma_en\d+$")
MIN_RAILS = 2
MIN_ALLREDUCE_OPS_PER_TOKEN = 124


def extract_json_payload(raw: str) -> dict[str, Any]:
    """Parse JSON from clean JSON output or stdout containing a JSON line/block."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty output; expected JSON telemetry")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not extract JSON object from output: {text[:200]!r}")


def parse_verify_rdma_output(raw: str) -> dict[str, Any]:
    """Parse `muse-spark-bf16 verify-rdma` output (JSON preferred, key=value text fallback)."""
    try:
        return extract_json_payload(raw)
    except ValueError:
        pass

    # Fallback text parser for human-readable verify-rdma output
    data: dict[str, Any] = {}
    m_ws = re.search(r"world_size\s*[:=]\s*(\d+)", raw)
    if m_ws:
        data["world_size"] = int(m_ws.group(1))
    rails = re.findall(r"\brdma_en\d+\b", raw)
    if rails:
        seen: list[str] = []
        for r in rails:
            if r not in seen:
                seen.append(r)
        data["rdma_rails"] = seen

    sent: list[int] = []
    recv: list[int] = []
    for r in data.get("rdma_rails") or []:
        m_s = re.search(rf"{re.escape(r)}[^\n]*?sent\s*[:=]\s*(\d+)", raw)
        if m_s:
            sent.append(int(m_s.group(1)))
        m_r = re.search(rf"{re.escape(r)}[^\n]*?recv\s*[:=]\s*(\d+)", raw)
        if m_r:
            recv.append(int(m_r.group(1)))
    if data.get("rdma_rails") and len(sent) == len(data["rdma_rails"]):
        data["per_rail_bytes_sent"] = sent
    if data.get("rdma_rails") and len(recv) == len(data["rdma_rails"]):
        data["per_rail_bytes_recv"] = recv

    m_ops = re.search(r"(?:rdma_)?allreduce_ops\s*[:=]\s*(\d+)", raw)
    if m_ops:
        data["rdma_allreduce_ops"] = int(m_ops.group(1))

    if not data:
        raise ValueError(f"Unrecognized verify-rdma output format: {raw[:200]!r}")
    return data


def validate_rdma_telemetry(
    data: dict[str, Any],
    *,
    require_live_ops: bool = True,
    expected_rails: list[str] | None = None,
    min_ops_per_token: int = MIN_ALLREDUCE_OPS_PER_TOKEN,
) -> dict[str, Any]:
    """Validate RDMA telemetry dict; returns summary or raises ValueError with clear diagnostics."""
    errors: list[str] = []

    world_size = data.get("world_size")
    if world_size != 2:
        errors.append(f"world_size must be 2, got {world_size!r}")

    rdma_rails = data.get("rdma_rails")
    valid_rails: list[str] = []
    if not isinstance(rdma_rails, list) or len(rdma_rails) < MIN_RAILS:
        errors.append(f"rdma_rails must be a list of >= {MIN_RAILS} rails, got {rdma_rails!r}")
    else:
        bad_names = [r for r in rdma_rails if not isinstance(r, str) or not RAIL_NAME_RE.match(r)]
        if bad_names:
            errors.append(f"rdma_rails entries must match ^rdma_en\\d+$, invalid: {bad_names!r}")
        elif len(set(rdma_rails)) != len(rdma_rails):
            errors.append(f"rdma_rails must be unique, got {rdma_rails!r}")
        else:
            valid_rails = list(rdma_rails)

        if expected_rails is not None and rdma_rails != expected_rails:
            errors.append(f"rdma_rails must be {expected_rails!r}, got {rdma_rails!r}")

    n_rails = len(valid_rails) if valid_rails else MIN_RAILS

    per_rail_sent = data.get("per_rail_bytes_sent")
    if not isinstance(per_rail_sent, list) or len(per_rail_sent) < n_rails:
        errors.append(
            f"per_rail_bytes_sent must have >= {n_rails} entries, got {per_rail_sent!r}"
        )
    else:
        for i in range(n_rails):
            rail_label = valid_rails[i] if i < len(valid_rails) else f"rail[{i}]"
            val = per_rail_sent[i]
            if not isinstance(val, (int, float)) or val <= 0:
                errors.append(
                    f"per_rail_bytes_sent[{i}] ({rail_label}) must be > 0, got {val!r}"
                )

    per_rail_recv = data.get("per_rail_bytes_recv")
    if per_rail_recv is not None:
        if not isinstance(per_rail_recv, list) or len(per_rail_recv) < n_rails:
            errors.append(
                f"per_rail_bytes_recv must have >= {n_rails} entries, got {per_rail_recv!r}"
            )
        else:
            for i in range(n_rails):
                rail_label = valid_rails[i] if i < len(valid_rails) else f"rail[{i}]"
                val = per_rail_recv[i]
                if not isinstance(val, (int, float)) or val <= 0:
                    errors.append(
                        f"per_rail_bytes_recv[{i}] ({rail_label}) must be > 0, got {val!r}"
                    )

    ops = data.get("rdma_allreduce_ops")
    decode_tokens = data.get("decode_tokens")
    ops_per_token: float | None = None

    if require_live_ops:
        if not isinstance(ops, (int, float)):
            errors.append(f"rdma_allreduce_ops missing or non-numeric: {ops!r}")
        else:
            if isinstance(decode_tokens, (int, float)) and decode_tokens > 0:
                ops_per_token = float(ops) / float(decode_tokens)
                if ops_per_token < min_ops_per_token:
                    errors.append(
                        f"rdma_allreduce_ops/decode_tokens = {ops_per_token:.2f} "
                        f"({ops}/{decode_tokens}) < {min_ops_per_token}"
                    )
            elif "rdma_allreduce_ops_per_token" in data:
                ops_per_token = float(data["rdma_allreduce_ops_per_token"])
                if ops_per_token < min_ops_per_token:
                    errors.append(
                        f"rdma_allreduce_ops_per_token = {ops_per_token:.2f} < {min_ops_per_token}"
                    )
            else:
                if ops < min_ops_per_token:
                    errors.append(
                        f"rdma_allreduce_ops = {ops} < {min_ops_per_token} (minimum 124/token)"
                    )
                ops_per_token = float(ops)

    if errors:
        raise ValueError("; ".join(errors))

    return {
        "ok": True,
        "world_size": world_size,
        "rdma_rails": rdma_rails,
        "per_rail_bytes_sent": per_rail_sent,
        "per_rail_bytes_recv": per_rail_recv,
        "rdma_allreduce_ops": ops,
        "decode_tokens": decode_tokens,
        "ops_per_token": round(ops_per_token, 2) if ops_per_token is not None else None,
    }


def fetch_telemetry(base_url: str, timeout: float = 15.0) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/cluster/telemetry"
    resp = httpx.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def trigger_probe_completion(base_url: str, model: str, timeout: float = 120.0) -> None:
    base = base_url.rstrip("/")
    if not model:
        try:
            mr = httpx.get(f"{base}/v1/models", timeout=10.0)
            if mr.status_code == 200:
                mdata = mr.json().get("data") or []
                if mdata and mdata[0].get("id"):
                    model = str(mdata[0]["id"])
        except Exception:
            pass
    if not model:
        model = "Muse-Spark-Open-816B-A42B"
    url = f"{base}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in three words."}],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    resp = httpx.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()


def run_verify_rdma_cli(binary: str, nbytes: int | None = None, timeout: float = 60.0) -> dict[str, Any]:
    cmd = [binary, "verify-rdma"]
    if nbytes is not None:
        cmd.extend(["--bytes", str(nbytes)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"`{' '.join(cmd)}` exited with {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return parse_verify_rdma_output(proc.stdout)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify dual-rail TB5 RDMA telemetry for muse_spark_bf16")
    ap.add_argument("--base-url", default="http://127.0.0.1:8196", help="Server base URL")
    ap.add_argument("--json-file", type=Path, help="Read telemetry JSON from file instead of HTTP/CLI")
    ap.add_argument("--binary", help="Path to muse-spark-bf16 binary to run `verify-rdma`")
    ap.add_argument("--bytes", type=int, default=None, help="Optional --bytes flag for `verify-rdma`")
    ap.add_argument(
        "--skip-ops-check",
        action="store_true",
        help="Skip >=124 ops/token check (useful for standalone ping-pong verify-rdma without inference)",
    )
    ap.add_argument(
        "--trigger-inference",
        action="store_true",
        help="Send a tiny /v1/chat/completions request if telemetry has 0 decode_tokens",
    )
    ap.add_argument("--model", default="", help="Model ID for --trigger-inference (auto-discovered from /v1/models if empty)")
    ap.add_argument(
        "--expected-rails",
        default="",
        help="Optional comma-separated exact rail list override (e.g. rdma_en2,rdma_en13,rdma_en3,rdma_en4)",
    )
    args = ap.parse_args()

    expected_rails = [r.strip() for r in args.expected_rails.split(",") if r.strip()] if args.expected_rails else None

    try:
        if args.json_file:
            data = extract_json_payload(args.json_file.read_text(encoding="utf-8"))
        elif args.binary:
            data = run_verify_rdma_cli(args.binary, nbytes=args.bytes)
        else:
            data = fetch_telemetry(args.base_url)
            if args.trigger_inference and (data.get("decode_tokens") or 0) == 0 and (data.get("rdma_allreduce_ops") or 0) < 124:
                trigger_probe_completion(args.base_url, args.model)
                data = fetch_telemetry(args.base_url)

        summary = validate_rdma_telemetry(
            data,
            require_live_ops=not args.skip_ops_check,
            expected_rails=expected_rails,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
