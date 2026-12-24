#!/usr/bin/env python3
"""Black-box OpenAI HTTP/SSE E2E test suite for muse_spark_bf16 (port 8196).

Covers SPEC.md §4.3 & §6.3:
  1. GET /health, GET /v1/models, GET /v1/cluster/telemetry
  2. Text completion (non-streaming greedy, reasoning_effort=high, SSE streaming,
     and <atem:function_calls> tool calling)
  3. Image (tests/fixtures/face.jpeg)
  4. Audio (tests/fixtures/2420 N 930 E.m4a)
  5. Video (tests/fixtures/v15044gf0000dboi6k7og65usu5j7960.MP4)
  6. Coherence / non-degeneracy detection (entropy, n-gram repetition, length, keywords)
  7. POST /v1/responses (with graceful skip on 404/501 before Milestone 2C follow-up)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

TEST_FILES = Path("tests/fixtures")
DEFAULT_FACE = TEST_FILES / "face.jpeg"
DEFAULT_AUDIO = TEST_FILES / "2420 N 930 E.m4a"
DEFAULT_VIDEO = TEST_FILES / "v15044gf0000dboi6k7og65usu5j7960.MP4"


def shannon_entropy(text: str) -> float:
    """Compute character-level Shannon entropy (bits/char)."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def detect_degeneration(
    text: str,
    *,
    min_chars: int = 1,
    min_entropy: float = 2.0,
    ngram_n: int = 6,
    max_repeat_ratio: float = 0.5,
) -> tuple[bool, str]:
    """Return (is_degenerate, reason). Catches empty, low-entropy, or looping outputs."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return True, f"output too short ({len(stripped)} < {min_chars} chars)"

    # Control / replacement character flood check
    bad_chars = sum(1 for ch in stripped if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t"))
    if bad_chars / len(stripped) > 0.1:
        return True, f"excessive control/replacement characters ({bad_chars}/{len(stripped)})"

    # Entropy check on sufficiently long outputs
    if len(stripped) >= 24:
        ent = shannon_entropy(stripped)
        if ent < min_entropy:
            return True, f"low Shannon entropy ({ent:.2f} < {min_entropy:.2f})"

    # Consecutive identical-character run check (e.g., "!!!!!!!!!!!!")
    if re.search(r"(.)\1{24,}", stripped):
        return True, "long repeated character run (>=25 identical chars)"

    # Word n-gram loop detector
    words = stripped.split()
    if len(words) >= ngram_n + 20:
        grams = [tuple(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)]
        repeat_ratio = 1.0 - (len(set(grams)) / len(grams))
        if repeat_ratio > max_repeat_ratio:
            return True, f"n-gram repetition ratio {repeat_ratio:.2f} > {max_repeat_ratio:.2f}"

    return False, "ok"


def check_coherence(
    text: str,
    *,
    min_chars: int = 10,
    min_entropy: float = 2.0,
    keywords_any: list[str] | None = None,
    keywords_all: list[str] | None = None,
) -> tuple[bool, str]:
    """Verify output is coherent, non-degenerate, and matches optional keywords."""
    degen, reason = detect_degeneration(text, min_chars=min_chars, min_entropy=min_entropy)
    if degen:
        return False, reason

    lower = text.lower()
    if keywords_all:
        missing = [k for k in keywords_all if k.lower() not in lower]
        if missing:
            return False, f"missing required keyword(s): {missing}"

    if keywords_any:
        if not any(k.lower() in lower for k in keywords_any):
            return False, f"none of expected keywords {keywords_any} found in output"

    return True, "coherent"


def parse_chat_sse_lines(lines: list[str] | Any) -> dict[str, Any]:
    """Parse SSE lines from POST /v1/chat/completions (`stream=True`)."""
    chunks = 0
    done = False
    content: list[str] = []
    reasoning: list[str] = []
    finish_reasons: list[str] = []
    usage: dict[str, Any] | None = None

    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        line = line.strip()
        if not line.startswith("data: "):
            continue
        item = line[6:].strip()
        if item == "[DONE]":
            done = True
            break
        obj = json.loads(item)
        chunks += 1
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reasons.append(c0["finish_reason"])
            delta = c0.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])

    return {
        "chunks": chunks,
        "done": done,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "finish_reasons": finish_reasons,
        "usage": usage,
    }


class ModalityClient:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout)

    def close(self) -> None:
        self.client.close()

    def get_json(self, path: str) -> tuple[int, dict[str, Any], float]:
        t0 = time.perf_counter()
        resp = self.client.get(path)
        ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json() if resp.content else {}
        return resp.status_code, data, ms

    def post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any], float]:
        t0 = time.perf_counter()
        resp = self.client.post(path, json=payload)
        ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json() if resp.content else {}
        return resp.status_code, data, ms

    def post_chat_sse(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self.client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            parsed = parse_chat_sse_lines(resp.iter_lines())
        parsed["ms"] = (time.perf_counter() - t0) * 1000.0
        return parsed

    def post_responses_sse(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        events: list[str] = []
        output_text: list[str] = []
        reasoning_text: list[str] = []
        completed = None
        cur_event = None
        with self.client.stream("POST", "/v1/responses", json=payload) as resp:
            if resp.status_code in (404, 405, 501):
                return {"status_code": resp.status_code, "events": [], "output_text": "", "reasoning": "", "completed": None}
            resp.raise_for_status()
            for raw in resp.iter_lines():
                line = raw.strip()
                if not line:
                    cur_event = None
                    continue
                if line.startswith("event: "):
                    cur_event = line[7:].strip()
                    continue
                if not line.startswith("data: "):
                    continue
                obj = json.loads(line[6:])
                ev_type = obj.get("type") or cur_event
                if ev_type:
                    events.append(ev_type)
                if ev_type == "response.output_text.delta":
                    output_text.append(obj.get("delta", ""))
                elif ev_type == "response.reasoning_summary_text.delta":
                    reasoning_text.append(obj.get("delta", ""))
                elif ev_type in ("response.completed", "response.incomplete"):
                    completed = obj.get("response")
        return {
            "status_code": 200,
            "events": events,
            "output_text": "".join(output_text),
            "reasoning": "".join(reasoning_text),
            "completed": completed,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    client = ModalityClient(args.base_url, api_key=args.api_key or None, timeout=args.timeout)
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    skipped: list[str] = []

    def record(name: str, passed: bool, detail: str, *, skip: bool = False) -> None:
        status = "SKIP" if skip else ("PASS" if passed else "FAIL")
        print(f"[{status}] {name}: {detail}", flush=True)
        results.append({"name": name, "status": status, "detail": detail})
        if skip:
            skipped.append(name)
        elif not passed:
            failures.append(f"{name}: {detail}")

    try:
        # 1. Health, Models & Cluster Telemetry
        code, h, ms = client.get_json("/health")
        health_ok = (
            code == 200
            and h.get("status") == "ok"
            and h.get("ready") is True
            and h.get("world_size") in (None, 2)
            and h.get("precision") in (None, "bfloat16", "mxfp4_bf16")
        )
        record("GET /health", health_ok, f"http={code} {h} ({ms:.1f} ms)")

        code, m, ms = client.get_json("/v1/models")
        models = m.get("data") or []
        model_id = args.model or (models[0]["id"] if models else "Muse-Spark-Open-816B-A42B")
        is_kimi = "kimi" in model_id.lower()
        supported_mods = (
            list(models[0]["input_modalities"])
            if (models and "input_modalities" in models[0])
            else (["text", "image"] if is_kimi else ["text", "image", "audio", "video"])
        )
        if is_kimi:
            mods_ok = set(supported_mods) == {"text", "image"}
            expected_precisions = ("mxfp4_bf16",)
        else:
            mods_ok = all(x in supported_mods for x in ("text", "image", "audio", "video"))
            expected_precisions = ("bfloat16",)
        record(
            "GET /v1/models",
            code == 200 and len(models) >= 1 and mods_ok,
            f"ids={[d.get('id') for d in models]} modalities={supported_mods} ({ms:.1f} ms)",
        )

        code, tel, ms = client.get_json("/v1/cluster/telemetry")
        tel_ok = code == 200 and tel.get("world_size") == 2 and tel.get("precision") in expected_precisions
        record("GET /v1/cluster/telemetry", tel_ok, f"http={code} world_size={tel.get('world_size')} precision={tel.get('precision')} rails={tel.get('rdma_rails')} ({ms:.1f} ms)")

        # 2a. Text greedy completion
        code, r, ms = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                "max_tokens": 128,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        txt = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        ok_arith = code == 200 and "391" in txt.strip()
        record("Text greedy arithmetic", ok_arith, f"content={txt.strip()!r} usage={r.get('usage')} ({ms:.0f} ms)")

        # 2b. Text reasoning_content check (reasoning_effort=high)
        code, r_high, ms = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Explain briefly why RDMA reduces distributed AllReduce latency."}],
                "max_tokens": 1024,
                "temperature": 0.0,
                "reasoning_effort": "high",
            },
        )
        msg_high = (r_high.get("choices") or [{}])[0].get("message") or {}
        c_high = (msg_high.get("content") or "").strip()
        rc_high = (msg_high.get("reasoning_content") or "").strip()
        coh_ok, coh_msg = check_coherence(c_high, min_chars=20, keywords_any=["rdma", "latency", "memory", "kernel", "network"])
        record(
            "Text reasoning_effort=high",
            code == 200 and coh_ok and len(rc_high) > 0,
            f"coh={coh_msg} content_len={len(c_high)} reasoning_len={len(rc_high)} ({ms:.0f} ms)",
        )

        # 2c. Text SSE streaming
        sse = client.post_chat_sse(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "List the 3 primary colors in one short sentence."}],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "stream": True,
            }
        )
        sse_coh, sse_msg = check_coherence(sse["content"], min_chars=8, min_entropy=1.8, keywords_any=["red", "blue", "yellow", "green"])
        record(
            "Text SSE streaming",
            sse["done"] and sse["chunks"] >= 3 and sse_coh,
            f"chunks={sse['chunks']} done={sse['done']} coh={sse_msg} content={sse['content'].strip()[:100]!r} ({sse['ms']:.0f} ms)",
        )

        # 2d. Tool calling (<atem:function_calls> -> OpenAI tool_calls)
        code, r_tc, ms = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "What is the current weather in Tokyo? Use the get_weather tool."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get the current weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "max_tokens": 256,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        c0 = (r_tc.get("choices") or [{}])[0]
        tcs = (c0.get("message") or {}).get("tool_calls") or []
        tc_ok = (
            code == 200
            and len(tcs) >= 1
            and tcs[0].get("function", {}).get("name") == "get_weather"
            and "Tokyo" in (tcs[0].get("function", {}).get("arguments") or "")
        )
        record("Tool calling (<atem:function_calls>)", tc_ok, f"finish={c0.get('finish_reason')} tool_calls={tcs} ({ms:.0f} ms)")

        # 3. Image (face.jpeg)
        img_b64 = base64.b64encode(DEFAULT_FACE.read_bytes()).decode("ascii")
        code, r_img, ms = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                            {"type": "text", "text": "Describe the person and expression shown in this image in one concise sentence."},
                        ],
                    }
                ],
                "max_tokens": 256,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        img_txt = (((r_img.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        img_ptok = (r_img.get("usage") or {}).get("prompt_tokens", 0)
        img_coh, img_msg = check_coherence(img_txt, min_chars=12)
        record(
            "Image (face.jpeg)",
            code == 200 and img_coh and img_ptok > 100,
            f"prompt_tok={img_ptok} coh={img_msg} content={img_txt[:140]!r} ({ms:.0f} ms)",
        )

        # 4. Audio (2420 N 930 E.m4a)
        m4a_b64 = base64.b64encode(DEFAULT_AUDIO.read_bytes()).decode("ascii")
        code, r_aud, ms = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": m4a_b64, "format": "m4a"}},
                            {"type": "text", "text": "Transcribe what is spoken in this audio clip."},
                        ],
                    }
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        if "audio" in supported_mods:
            aud_txt = (((r_aud.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            aud_ptok = (r_aud.get("usage") or {}).get("prompt_tokens", 0)
            aud_coh, aud_msg = check_coherence(aud_txt, min_chars=8)
            record(
                "Audio (2420 N 930 E.m4a)",
                code == 200 and aud_coh and aud_ptok > 50,
                f"prompt_tok={aud_ptok} coh={aud_msg} content={aud_txt[:140]!r} ({ms:.0f} ms)",
            )
        else:
            record(
                "Audio unsupported modality guard (HTTP 400)",
                code == 400,
                f"http={code} error={r_aud.get('error')} ({ms:.1f} ms)",
            )

        # 5. Video (v15044gf0000dboi6k7og65usu5j7960.MP4)
        code, r_vid, ms = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": str(DEFAULT_VIDEO)}},
                            {"type": "text", "text": "Describe what happens in this video clip in one concise sentence."},
                        ],
                    }
                ],
                "max_tokens": 256,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        if "video" in supported_mods:
            vid_txt = (((r_vid.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            vid_ptok = (r_vid.get("usage") or {}).get("prompt_tokens", 0)
            vid_coh, vid_msg = check_coherence(vid_txt, min_chars=12)
            record(
                "Video (v15044gf0000dboi6k7og65usu5j7960.MP4)",
                code == 200 and vid_coh and vid_ptok > 100,
                f"prompt_tok={vid_ptok} coh={vid_msg} content={vid_txt[:140]!r} ({ms:.0f} ms)",
            )
        else:
            record(
                "Video unsupported modality guard (HTTP 400)",
                code == 400,
                f"http={code} error={r_vid.get('error')} ({ms:.1f} ms)",
            )

        # 6. /v1/responses check (graceful skip if 404/501 before 2C follow-up unless --strict-responses)
        if args.skip_responses:
            record("POST /v1/responses", True, "skipped via --skip-responses", skip=True)
        else:
            code, r_resp, ms = client.post_json(
                "/v1/responses",
                {
                    "model": model_id,
                    "instructions": "Answer concisely.",
                    "input": "What is 17 * 23? Answer with just the number.",
                    "max_output_tokens": 128,
                    "temperature": 0.0,
                    "reasoning": {"effort": "low"},
                },
            )
            if code in (404, 405, 501) and not args.strict_responses:
                record(
                    "POST /v1/responses",
                    True,
                    f"endpoint returned HTTP {code} (Milestone 2C follow-up pending); gracefully skipped",
                    skip=True,
                )
            else:
                out_txt = (r_resp.get("output_text") or "").strip()
                resp_ok = (
                    code == 200
                    and r_resp.get("object") == "response"
                    and r_resp.get("status") == "completed"
                    and "391" in out_txt
                )
                record(
                    "POST /v1/responses (text)",
                    resp_ok,
                    f"http={code} status={r_resp.get('status')} output_text={out_txt!r} ({ms:.0f} ms)",
                )

                rsse = client.post_responses_sse(
                    {
                        "model": model_id,
                        "input": "List the 3 primary colors in one short sentence.",
                        "max_output_tokens": 512,
                        "temperature": 0.0,
                        "reasoning": {"effort": "low"},
                        "stream": True,
                    }
                )
                rsse_ok = (
                    rsse.get("status_code") == 200
                    and "response.completed" in rsse["events"]
                    and len(rsse["output_text"].strip()) > 0
                )
                record(
                    "POST /v1/responses (SSE)",
                    rsse_ok,
                    f"events={len(rsse['events'])} output_text={rsse['output_text'].strip()[:100]!r}",
                )
    finally:
        client.close()

    return {
        "total": len(results),
        "passed": sum(1 for r in results if r["status"] == "PASS"),
        "failed": len(failures),
        "skipped": len(skipped),
        "failures": failures,
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Black-box OpenAI HTTP/SSE E2E modality suite for muse_spark_bf16")
    ap.add_argument("--base-url", default="http://127.0.0.1:8196", help="Server base URL")
    ap.add_argument("--model", default="", help="Override model ID (defaults to first /v1/models entry)")
    ap.add_argument("--api-key", default=os.environ.get("MUSE_API_KEY", ""))
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--skip-responses", action="store_true", help="Skip /v1/responses checks")
    ap.add_argument("--strict-responses", action="store_true", help="Fail instead of skipping if /v1/responses returns 404/501")
    ap.add_argument("--json-out", type=Path, help="Optional path to write structured JSON report")
    args = ap.parse_args()

    summary = run_suite(args)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\nSummary: {summary['passed']} passed, {summary['skipped']} skipped, {summary['failed']} failed (of {summary['total']}).",
        flush=True,
    )
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
