#!/usr/bin/env python3
"""Verify native >1 TB footprint & tiered RAM+NVMe residency for muse_spark_bf16.

Validates JSON from:
  - `/v1/cluster/telemetry` (default `--base-url http://127.0.0.1:8196`)
  - `muse-spark-bf16 inspect-model --json` (`--binary` + `--model-dir` or `--inspect-only`)
  - `muse-spark-bf16 bench` / saved JSON (`--json-file`)

Acceptance assertions (SPEC.md §3.1, §4.5, §6.2 & KIMI_AND_GATEWAY_PLAN.md §3.1):
  - Muse-Spark-Open-816B-A42B: precision == "bfloat16", model_tensor_bytes == 1_644_333_137_920
  - Kimi-K3.1-Pro: precision == "mxfp4_bf16", model_tensor_bytes == 1_561_217_377_280
  - model_tensor_bytes > 1_099_511_627_776 (1 TiB pooled RAM)
  - non_expert_tensor_bytes + rank0_expert_partition_bytes + rank1_expert_partition_bytes == model_tensor_bytes
  - Active RAM + NVMe residency on both ranks (when runtime residency fields are checked)
    and rank{0,1}_expert_ram_bytes + rank{0,1}_expert_ssd_bytes == rank{0,1}_expert_partition_bytes
  - max(rank0_peak_wired_bytes, rank1_peak_wired_bytes) <= 440 GiB (472_446_402_560 bytes)
  - max_swap_used_bytes < 1 GiB (1_073_741_824 bytes)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

GIB = 1024**3
TIB = 1024**4

EXPECTED_MODEL_TENSOR_BYTES = 1_644_333_137_920
EXPECTED_NON_EXPERT_BYTES = 46_605_303_808
EXPECTED_RANK_EXPERT_BYTES = 798_863_917_056

KIMI_EXPECTED_MODEL_TENSOR_BYTES = 1_561_217_377_280
KIMI_EXPECTED_NON_EXPERT_BYTES = 114_761_311_232
KIMI_EXPECTED_RANK_EXPERT_BYTES = 723_228_033_024

KNOWN_MODEL_PROFILES: dict[int, dict[str, Any]] = {
    EXPECTED_MODEL_TENSOR_BYTES: {
        "model": "Muse-Spark-Open-816B-A42B",
        "precision": "bfloat16",
        "non_expert_bytes": EXPECTED_NON_EXPERT_BYTES,
        "rank_expert_bytes": EXPECTED_RANK_EXPERT_BYTES,
    },
    KIMI_EXPECTED_MODEL_TENSOR_BYTES: {
        "model": "Kimi-K3.1-Pro",
        "precision": "mxfp4_bf16",
        "non_expert_bytes": KIMI_EXPECTED_NON_EXPERT_BYTES,
        "rank_expert_bytes": KIMI_EXPECTED_RANK_EXPERT_BYTES,
    },
}

POOLED_RAM_BYTES = TIB  # 1,099,511_627_776 (1 TiB)
DEFAULT_MAX_NODE_WIRED_GIB = 440.0
DEFAULT_MAX_SWAP_BYTES = GIB


def extract_json_payload(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("Empty input; expected JSON")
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
    raise ValueError(f"Could not extract JSON from output: {text[:200]!r}")


def validate_footprint_telemetry(
    data: dict[str, Any],
    *,
    inspect_only: bool = False,
    max_node_wired_gib: float = DEFAULT_MAX_NODE_WIRED_GIB,
    max_swap_bytes: int = DEFAULT_MAX_SWAP_BYTES,
) -> dict[str, Any]:
    """Validate footprint, logical partition reconciliation, residency, wired & swap caps."""
    errors: list[str] = []

    total_bytes = data.get("model_tensor_bytes")
    profile = KNOWN_MODEL_PROFILES.get(total_bytes) if isinstance(total_bytes, int) else None
    expected_precision = profile["precision"] if profile is not None else None

    precision = data.get("precision")
    if expected_precision is not None:
        if precision != expected_precision:
            errors.append(f"precision must be {expected_precision!r}, got {precision!r}")
    elif precision not in ("bfloat16", "mxfp4_bf16"):
        errors.append(f"precision must be 'bfloat16' or 'mxfp4_bf16', got {precision!r}")

    if profile is None:
        errors.append(
            f"model_tensor_bytes must be one of {sorted(KNOWN_MODEL_PROFILES.keys())}, got {total_bytes!r}"
        )
    elif total_bytes <= POOLED_RAM_BYTES:
        errors.append(
            f"model_tensor_bytes ({total_bytes}) must exceed 1 TiB pooled RAM ({POOLED_RAM_BYTES})"
        )

    pooled = data.get("pooled_ram_bytes")
    if pooled is not None and pooled != POOLED_RAM_BYTES:
        errors.append(f"pooled_ram_bytes expected {POOLED_RAM_BYTES}, got {pooled!r}")

    non_expert = data.get("non_expert_tensor_bytes")
    r0_part = data.get("rank0_expert_partition_bytes", data.get("rank0_expert_bytes"))
    r1_part = data.get("rank1_expert_partition_bytes", data.get("rank1_expert_bytes"))

    if not all(isinstance(x, int) for x in (non_expert, r0_part, r1_part)):
        errors.append(
            "Missing integer partition fields: "
            f"non_expert_tensor_bytes={non_expert!r}, "
            f"rank0_expert_partition_bytes={r0_part!r}, "
            f"rank1_expert_partition_bytes={r1_part!r}"
        )
    else:
        exp_non_expert = profile["non_expert_bytes"] if profile is not None else EXPECTED_NON_EXPERT_BYTES
        exp_rank_expert = profile["rank_expert_bytes"] if profile is not None else EXPECTED_RANK_EXPERT_BYTES
        if non_expert != exp_non_expert:
            errors.append(
                f"non_expert_tensor_bytes expected {exp_non_expert}, got {non_expert}"
            )
        if r0_part != exp_rank_expert:
            errors.append(
                f"rank0_expert_partition_bytes expected {exp_rank_expert}, got {r0_part}"
            )
        if r1_part != exp_rank_expert:
            errors.append(
                f"rank1_expert_partition_bytes expected {exp_rank_expert}, got {r1_part}"
            )
        reconciled = non_expert + r0_part + r1_part
        if isinstance(total_bytes, int) and reconciled != total_bytes:
            errors.append(
                f"Logical partition reconciliation failed: {non_expert} + {r0_part} + {r1_part} = "
                f"{reconciled} != {total_bytes}"
            )

    max_wired_bytes: int | None = None
    swap_used: int | None = None

    if not inspect_only:
        residency_keys = (
            "rank0_dense_ram_bytes",
            "rank0_expert_ram_bytes",
            "rank0_expert_ssd_bytes",
            "rank1_dense_ram_bytes",
            "rank1_expert_ram_bytes",
            "rank1_expert_ssd_bytes",
        )
        for k in residency_keys:
            v = data.get(k)
            if not isinstance(v, int) or v <= 0:
                errors.append(f"{k} must be > 0 (active RAM+NVMe residency), got {v!r}")

        r0_ram = data.get("rank0_expert_ram_bytes")
        r0_ssd = data.get("rank0_expert_ssd_bytes")
        if isinstance(r0_ram, int) and isinstance(r0_ssd, int) and isinstance(r0_part, int):
            if r0_ram + r0_ssd != r0_part:
                errors.append(
                    f"Rank 0 expert residency mismatch (possible double-counting): "
                    f"{r0_ram} + {r0_ssd} = {r0_ram + r0_ssd} != {r0_part}"
                )

        r1_ram = data.get("rank1_expert_ram_bytes")
        r1_ssd = data.get("rank1_expert_ssd_bytes")
        if isinstance(r1_ram, int) and isinstance(r1_ssd, int) and isinstance(r1_part, int):
            if r1_ram + r1_ssd != r1_part:
                errors.append(
                    f"Rank 1 expert residency mismatch (possible double-counting): "
                    f"{r1_ram} + {r1_ssd} = {r1_ram + r1_ssd} != {r1_part}"
                )

        r0_wired = data.get("rank0_peak_wired_bytes")
        r1_wired = data.get("rank1_peak_wired_bytes")
        wired_cap = int(max_node_wired_gib * GIB)
        if not isinstance(r0_wired, int) or not isinstance(r1_wired, int):
            errors.append(
                f"rank0_peak_wired_bytes ({r0_wired!r}) and rank1_peak_wired_bytes ({r1_wired!r}) must be integers"
            )
        else:
            if r0_wired <= 0 or r1_wired <= 0:
                errors.append(f"Peak wired bytes must be > 0 on both ranks, got ({r0_wired}, {r1_wired})")
            max_wired_bytes = max(r0_wired, r1_wired)
            if max_wired_bytes > wired_cap:
                errors.append(
                    f"max_node_wired ({max_wired_bytes / GIB:.2f} GiB) exceeds {max_node_wired_gib:.1f} GiB cap"
                )

        swap_used = data.get("max_swap_used_bytes")
        if not isinstance(swap_used, int) or swap_used < 0:
            errors.append(f"max_swap_used_bytes must be a non-negative integer, got {swap_used!r}")
        elif swap_used >= max_swap_bytes:
            errors.append(
                f"max_swap_used_bytes ({swap_used / GIB:.3f} GiB) >= {max_swap_bytes / GIB:.2f} GiB cap"
            )

    if errors:
        raise ValueError("; ".join(errors))

    return {
        "ok": True,
        "model": profile["model"] if profile is not None else None,
        "precision": precision,
        "model_tensor_bytes": total_bytes,
        "model_tensor_tb": round(total_bytes / 1e12, 4) if isinstance(total_bytes, int) else None,
        "pooled_ram_bytes": POOLED_RAM_BYTES,
        "exceeds_1tb_pooled_ram": bool(isinstance(total_bytes, int) and total_bytes > POOLED_RAM_BYTES),
        "partition_reconciled": True,
        "inspect_only": inspect_only,
        "max_node_wired_gib": round(max_wired_bytes / GIB, 3) if max_wired_bytes is not None else None,
        "max_swap_used_bytes": swap_used,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify >1 TB footprint & memory caps for muse_spark_bf16")
    ap.add_argument("--base-url", default="http://127.0.0.1:8196", help="Server base URL")
    ap.add_argument("--json-file", type=Path, help="Read telemetry or inspect-model JSON from file")
    ap.add_argument("--binary", help="Path to muse-spark-bf16 binary to run `inspect-model --json`")
    ap.add_argument(
        "--model-dir",
        default="$HOME/models/Muse-Spark-Open-816B-A42B",
        help="Model path passed to `inspect-model`",
    )
    ap.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only validate static model precision/tensor/partition reconciliation (skip live RAM/SSD/wired checks)",
    )
    ap.add_argument("--max-node-gib", type=float, default=DEFAULT_MAX_NODE_WIRED_GIB)
    args = ap.parse_args()

    try:
        inspect_only = args.inspect_only
        if args.json_file:
            data = extract_json_payload(args.json_file.read_text(encoding="utf-8"))
        elif args.binary:
            cmd = [args.binary, "inspect-model", "--model", args.model_dir, "--json"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"`{' '.join(cmd)}` exited with {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
                )
            data = extract_json_payload(proc.stdout)
            inspect_only = True
        else:
            resp = httpx.get(f"{args.base_url.rstrip('/')}/v1/cluster/telemetry", timeout=15.0)
            resp.raise_for_status()
            data = resp.json()

        summary = validate_footprint_telemetry(
            data,
            inspect_only=inspect_only,
            max_node_wired_gib=args.max_node_gib,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
