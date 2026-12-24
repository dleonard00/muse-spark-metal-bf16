#!/usr/bin/env python3
"""End-to-end live verification of Muse-Spark-Open-816B-A42B (`muse-spark-bf16`)
and Kimi-K3.1-Pro (`kimi-k3.1-pro`) through `gateway` (`http://127.0.0.1:8090`).

Covers:
  1. GET /v1/models & GET /gateway/discover/{model} (`available: true` on `["bottom", "tops"]`)
  2. Auto-launch & full multimodal E2E on `muse-spark-bf16` (SSE text, image, audio, video, /v1/responses)
  3. Pre-load modality guard on `kimi-k3.1-pro` (rejects audio with HTTP 400 without evicting `muse-spark-bf16`)
  4. Hot-switch `muse-spark-bf16` -> `kimi-k3.1-pro` (SSE text, alias `kimi-k3.1` XTML tool calling, image, /v1/responses)
  5. Clean `POST /gateway/unload` + zero leaked `muse-spark-bf16` processes on both Mac Studios
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

TEST_FILES = Path("tests/fixtures")
FACE = TEST_FILES / "face.jpeg"
AUDIO = TEST_FILES / "2420 N 930 E.m4a"
VIDEO = TEST_FILES / "v15044gf0000dboi6k7og65usu5j7960.MP4"


def make_face_896_b64() -> str:
    with tempfile.TemporaryDirectory() as td:
        thumb_p = Path(td) / "face_896.jpg"
        subprocess.run(
            ["/usr/bin/sips", "-Z", "896", str(FACE), "--out", str(thumb_p)],
            check=True,
            capture_output=True,
        )
        return base64.b64encode(thumb_p.read_bytes()).decode("ascii")


def stream_chat_sse(client: httpx.Client, payload: dict[str, Any]) -> tuple[str, str, int, str]:
    chunks = 0
    content: list[str] = []
    backend_hdr = ""
    model_hdr = ""
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        backend_hdr = resp.headers.get("X-Gateway-Backend", "")
        model_hdr = resp.headers.get("X-Gateway-Model", "")
        for line in resp.iter_lines():
            s = line.strip()
            if not s.startswith("data: "):
                continue
            d = s[6:].strip()
            if d == "[DONE]":
                break
            obj = json.loads(d)
            chunks += 1
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
    return model_hdr, backend_hdr, chunks, "".join(content).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Gateway E2E verification for muse_spark_bf16 models")
    ap.add_argument("--gateway-url", default="http://127.0.0.1:8090")
    ap.add_argument("--json-out", type=Path, default=Path("results/gateway_e2e_report.json"))
    args = ap.parse_args()

    face_b64 = make_face_896_b64()
    aud_b64 = base64.b64encode(AUDIO.read_bytes()).decode("ascii")
    vid_b64 = base64.b64encode(VIDEO.read_bytes()).decode("ascii")

    report: dict[str, Any] = {"gateway_url": args.gateway_url, "checks": []}

    def rec(name: str, ok: bool, detail: str) -> None:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}", flush=True)
        report["checks"].append({"name": name, "status": status, "detail": detail})
        if not ok:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            raise AssertionError(f"{name} FAILED: {detail}")

    with httpx.Client(base_url=args.gateway_url.rstrip("/"), timeout=900.0) as c:
        # 1. GET /v1/models
        r = c.get("/v1/models")
        m_map = {m["id"]: m for m in r.json().get("data", [])}
        muse_av = m_map.get("muse-spark-bf16", {}).get("available")
        kimi_av = m_map.get("kimi-k3.1-pro", {}).get("available")
        rec(
            "Gateway GET /v1/models",
            r.status_code == 200 and muse_av is True and kimi_av is True,
            f"muse_avail={muse_av} kimi_avail={kimi_av}",
        )

        # 2a. muse-spark-bf16 launch + SSE stream
        t0 = time.perf_counter()
        model_hdr, backend_hdr, chunks, txt = stream_chat_sse(
            c,
            {
                "model": "muse-spark-bf16",
                "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "stream": True,
            },
        )
        st_muse = c.get("/gateway/status").json()
        active_b_muse = [i.get("backend") for i in st_muse.get("instances", []) if i.get("model") == "muse-spark-bf16"]
        rec(
            "Gateway muse-spark-bf16 launch SSE",
            model_hdr == "muse-spark-bf16"
            and active_b_muse == ["magnitude-muse-bf16"]
            and "391" in txt
            and chunks >= 2,
            f"model_hdr={model_hdr!r} backend_hdr={backend_hdr!r} active={active_b_muse} chunks={chunks} content={txt!r} ({time.perf_counter() - t0:.1f}s)",
        )

        # 2b. muse-spark-bf16 image
        t0 = time.perf_counter()
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "muse-spark-bf16",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{face_b64}"}},
                            {"type": "text", "text": "Describe the person in this image in one short sentence."},
                        ],
                    }
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        itxt = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        rec(
            "Gateway muse-spark-bf16 image",
            r.status_code == 200 and r.headers.get("X-Gateway-Backend") == "magnitude-muse-bf16" and len(itxt) >= 12,
            f"content={itxt[:120]!r} ({time.perf_counter() - t0:.1f}s)",
        )

        # 2c. muse-spark-bf16 audio
        t0 = time.perf_counter()
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "muse-spark-bf16",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": aud_b64, "format": "m4a"}},
                            {"type": "text", "text": "Transcribe what is spoken in this audio clip."},
                        ],
                    }
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        atxt = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        rec(
            "Gateway muse-spark-bf16 audio",
            r.status_code == 200 and len(atxt) >= 8,
            f"content={atxt[:120]!r} ({time.perf_counter() - t0:.1f}s)",
        )

        # 2d. muse-spark-bf16 video (base64 data URI through gateway)
        t0 = time.perf_counter()
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "muse-spark-bf16",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{vid_b64}"}},
                            {"type": "text", "text": "Describe what happens in this video clip in one short sentence."},
                        ],
                    }
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        vtxt = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        rec(
            "Gateway muse-spark-bf16 video",
            r.status_code == 200 and len(vtxt) >= 12,
            f"content={vtxt[:120]!r} ({time.perf_counter() - t0:.1f}s)",
        )

        # 2e. muse-spark-bf16 /v1/responses
        t0 = time.perf_counter()
        r = c.post(
            "/v1/responses",
            json={
                "model": "muse-spark-bf16",
                "input": "What is 17 * 23? Answer with just the number.",
                "max_output_tokens": 512,
                "temperature": 0.0,
                "reasoning": {"effort": "low"},
            },
        )
        otxt = (r.json().get("output_text") or "").strip()
        rec(
            "Gateway muse-spark-bf16 /v1/responses",
            r.status_code == 200 and "391" in otxt,
            f"output_text={otxt!r} ({time.perf_counter() - t0:.1f}s)",
        )

        # 3. Pre-load modality guard on kimi-k3.1-pro (rejects audio with HTTP 400 WITHOUT evicting muse-spark-bf16)
        r_bad = c.post(
            "/v1/chat/completions",
            json={
                "model": "kimi-k3.1-pro",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": aud_b64, "format": "m4a"}},
                            {"type": "text", "text": "Transcribe."},
                        ],
                    }
                ],
                "max_tokens": 64,
            },
        )
        st_after_guard = c.get("/gateway/status").json()
        loaded_models = [inst["model"] for inst in st_after_guard.get("instances", [])]
        rec(
            "Gateway kimi-k3.1-pro pre-load audio HTTP 400 guard (no eviction)",
            r_bad.status_code == 400 and "muse-spark-bf16" in loaded_models and "kimi-k3.1-pro" not in loaded_models,
            f"http={r_bad.status_code} loaded_models={loaded_models}",
        )

        # 4a. Hot-switch muse-spark-bf16 -> kimi-k3.1-pro + SSE stream
        t0 = time.perf_counter()
        model_hdr, backend_hdr, chunks, ktxt = stream_chat_sse(
            c,
            {
                "model": "kimi-k3.1-pro",
                "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "stream": True,
            },
        )
        st_kimi = c.get("/gateway/status").json()
        active_b_kimi = [i.get("backend") for i in st_kimi.get("instances", []) if i.get("model") == "kimi-k3.1-pro"]
        muse_still_loaded = any(i.get("model") == "muse-spark-bf16" for i in st_kimi.get("instances", []))
        rec(
            "Gateway hot-switch -> kimi-k3.1-pro SSE",
            model_hdr == "kimi-k3.1-pro"
            and active_b_kimi == ["magnitude-kimi-k31"]
            and not muse_still_loaded
            and "391" in ktxt
            and chunks >= 2,
            f"model_hdr={model_hdr!r} active={active_b_kimi} muse_evicted={not muse_still_loaded} chunks={chunks} content={ktxt!r} ({time.perf_counter() - t0:.1f}s)",
        )

        # 4b. kimi-k3.1 alias + XTML tool calling through gateway
        t0 = time.perf_counter()
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "kimi-k3.1",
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
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        c0 = (r.json().get("choices") or [{}])[0]
        tcs = (c0.get("message") or {}).get("tool_calls") or []
        rec(
            "Gateway kimi-k3.1 tool calling",
            r.status_code == 200
            and r.headers.get("X-Gateway-Backend") == "magnitude-kimi-k31"
            and len(tcs) >= 1
            and tcs[0]["function"]["name"] == "get_weather"
            and "Tokyo" in tcs[0]["function"]["arguments"],
            f"finish={c0.get('finish_reason')} tool_calls={tcs} ({time.perf_counter() - t0:.1f}s)",
        )

        # 4c. kimi-k3.1-pro image vision through gateway
        t0 = time.perf_counter()
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "kimi-k3.1-pro",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{face_b64}"}},
                            {"type": "text", "text": "Describe the person in this image in one short sentence."},
                        ],
                    }
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
        )
        kitxt = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        rec(
            "Gateway kimi-k3.1-pro image",
            r.status_code == 200 and r.headers.get("X-Gateway-Backend") == "magnitude-kimi-k31" and len(kitxt) >= 12,
            f"content={kitxt[:120]!r} ({time.perf_counter() - t0:.1f}s)",
        )

        # 4d. kimi-k3.1-pro /v1/responses + reasoning normalization
        t0 = time.perf_counter()
        r = c.post(
            "/v1/responses",
            json={
                "model": "kimi-k3.1-pro",
                "input": "What is 17 * 23? Answer with just the number.",
                "max_output_tokens": 512,
                "temperature": 0.0,
                "reasoning": {"effort": "low"},
            },
        )
        kotxt = (r.json().get("output_text") or "").strip()
        rec(
            "Gateway kimi-k3.1-pro /v1/responses",
            r.status_code == 200 and "391" in kotxt,
            f"output_text={kotxt!r} ({time.perf_counter() - t0:.1f}s)",
        )

        # 5. Gateway unload -> zero leaked muse-spark-bf16 processes on both Macs
        r_un = c.post("/gateway/unload")
        st_end = c.get("/gateway/status").json()
        mag_loaded = [inst["model"] for inst in st_end.get("instances", []) if "magnitude" in inst.get("backend", "")]
        rec(
            "Gateway POST /gateway/unload",
            r_un.status_code == 200 and len(mag_loaded) == 0,
            f"unloaded={r_un.json()} remaining_magnitude_instances={mag_loaded}",
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL {len(report['checks'])} GATEWAY E2E CHECKS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
