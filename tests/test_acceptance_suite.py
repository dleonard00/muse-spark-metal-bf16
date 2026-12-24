"""Offline unit tests for the muse_spark_bf16 black-box acceptance suite
+ guarded live integration tests (enable with MAGNITUDE_RDMA_LIVE=1).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "tokenizer_ground_truth.json"
MODEL_DIR = Path("$HOME/models/Muse-Spark-Open-816B-A42B")
REF_LOGITS_PATH = Path("results/ref_logits_true_bf16_4k.bin")

sys.path.insert(0, str(TOOLS_DIR))

import bench_ab  # noqa: E402
import gen_tokenizer_fixture  # noqa: E402
import test_modalities  # noqa: E402
import verify_footprint  # noqa: E402
import verify_quality  # noqa: E402
import verify_rdma  # noqa: E402

GIB = 1024**3


def _valid_telemetry() -> dict:
    return {
        "world_size": 2,
        "nodes": ["bottom", "mac-rank1"],
        "rdma_rails": ["rdma_en13", "rdma_en4"],
        "per_rail_bytes_sent": [1_048_576, 1_048_576],
        "per_rail_bytes_recv": [1_048_576, 1_048_576],
        "rdma_allreduce_ops": 12400,
        "decode_tokens": 100,
        "precision": "bfloat16",
        "model_tensor_bytes": 1_644_333_137_920,
        "model_disk_bytes": 1_644_333_393_864,
        "pooled_ram_bytes": 1_099_511_627_776,
        "non_expert_tensor_bytes": 46_605_303_808,
        "rank0_expert_partition_bytes": 798_863_917_056,
        "rank1_expert_partition_bytes": 798_863_917_056,
        "rank0_dense_ram_bytes": 31_460_687_872,
        "rank0_expert_ram_bytes": 380_000_000_000,
        "rank0_expert_ssd_bytes": 798_863_917_056 - 380_000_000_000,
        "rank1_dense_ram_bytes": 27_380_416_512,
        "rank1_expert_ram_bytes": 380_000_000_000,
        "rank1_expert_ssd_bytes": 798_863_917_056 - 380_000_000_000,
        "rank0_peak_wired_bytes": 410 * GIB,
        "rank1_peak_wired_bytes": 415 * GIB,
        "max_swap_used_bytes": 128 * 1024**2,
    }


# ---------------------------------------------------------------------------
# 1. mem_macos.sh tests
# ---------------------------------------------------------------------------


def test_mem_macos_local_json_and_watchdog():
    script = TOOLS_DIR / "mem_macos.sh"
    res = subprocess.run(
        ["bash", str(script), "--local-only", "--max-node-gib", "440"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["within_budget"] is True
    assert data["max_node_gib_cap"] == 440
    assert len(data["nodes"]) == 1
    node = data["nodes"][0]
    assert node["ok"] is True
    assert node["hw_memsize_bytes"] > 0
    assert node["footprint_bytes"] >= node["vm_wired_bytes"]

    ok_wd = subprocess.run(
        ["bash", str(script), "--local-only", "--watchdog", "--oneshot", "--max-node-gib", "440"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert ok_wd.returncode == 0

    fail_wd = subprocess.run(
        ["bash", str(script), "--local-only", "--watchdog", "--oneshot", "--max-node-gib", "0.0001"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert fail_wd.returncode == 1
    assert "WATCHDOG VIOLATION" in fail_wd.stderr


# ---------------------------------------------------------------------------
# 2. verify_rdma.py tests
# ---------------------------------------------------------------------------


def test_verify_rdma_valid_and_failures(tmp_path: Path):
    tel = _valid_telemetry()
    summary = verify_rdma.validate_rdma_telemetry(tel)
    assert summary["ok"] is True
    assert summary["ops_per_token"] == 124.0

    # 2-rail alternative discovery (e.g., ["rdma_en2", "rdma_en13"])
    tel_alt2 = dict(tel, rdma_rails=["rdma_en2", "rdma_en13"])
    assert verify_rdma.validate_rdma_telemetry(tel_alt2)["ok"] is True

    # 4-rail TB5 RDMA discovery (["rdma_en2", "rdma_en13", "rdma_en3", "rdma_en4"])
    tel_4rail = dict(
        tel,
        rdma_rails=["rdma_en2", "rdma_en13", "rdma_en3", "rdma_en4"],
        per_rail_bytes_sent=[524_288, 524_288, 524_288, 524_288],
        per_rail_bytes_recv=[524_288, 524_288, 524_288, 524_288],
    )
    assert verify_rdma.validate_rdma_telemetry(tel_4rail)["ok"] is True

    # CLI --json-file + --expected-rails smoke test
    p = tmp_path / "tel.json"
    p.write_text(json.dumps(tel_4rail), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "verify_rdma.py"),
            "--json-file",
            str(p),
            "--expected-rails",
            "rdma_en2,rdma_en13,rdma_en3,rdma_en4",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    # Single-node failure
    bad_ws = dict(tel, world_size=1)
    with pytest.raises(ValueError, match="world_size"):
        verify_rdma.validate_rdma_telemetry(bad_ws)

    # Zero traffic on rail 1 or rail 3 failure
    bad_rail = dict(tel, per_rail_bytes_sent=[1024, 0])
    with pytest.raises(ValueError, match="per_rail_bytes_sent\\[1\\]"):
        verify_rdma.validate_rdma_telemetry(bad_rail)

    bad_4rail = dict(tel_4rail, per_rail_bytes_sent=[1024, 1024, 1024, 0])
    with pytest.raises(ValueError, match="per_rail_bytes_sent\\[3\\]"):
        verify_rdma.validate_rdma_telemetry(bad_4rail)

    bad_4rail_recv = dict(tel_4rail, per_rail_bytes_recv=[1024, 1024, 0, 1024])
    with pytest.raises(ValueError, match="per_rail_bytes_recv\\[2\\]"):
        verify_rdma.validate_rdma_telemetry(bad_4rail_recv)

    # Fewer than 2 rails, invalid rail names, or duplicate rails
    with pytest.raises(ValueError, match="rdma_rails"):
        verify_rdma.validate_rdma_telemetry(dict(tel, rdma_rails=["rdma_en13"]))

    with pytest.raises(ValueError, match="rdma_en"):
        verify_rdma.validate_rdma_telemetry(dict(tel, rdma_rails=["rdma_en2", "en4"]))

    with pytest.raises(ValueError, match="unique"):
        verify_rdma.validate_rdma_telemetry(dict(tel, rdma_rails=["rdma_en2", "rdma_en2"]))

    # Explicit expected_rails override mismatch
    with pytest.raises(ValueError, match="rdma_rails must be"):
        verify_rdma.validate_rdma_telemetry(tel_alt2, expected_rails=["rdma_en13", "rdma_en4"])

    # Insufficient AllReduce ops per token (<124)
    bad_ops = dict(tel, rdma_allreduce_ops=500, decode_tokens=10)
    with pytest.raises(ValueError, match="124"):
        verify_rdma.validate_rdma_telemetry(bad_ops)

    # Text fallback parser (4 rails)
    raw_txt = (
        "world_size=2 rails=[rdma_en2, rdma_en13, rdma_en3, rdma_en4]\n"
        "rdma_en2 sent=8192 recv=8192\n"
        "rdma_en13 sent=8192 recv=8192\n"
        "rdma_en3 sent=8192 recv=8192\n"
        "rdma_en4 sent=8192 recv=8192\n"
        "rdma_allreduce_ops=248\n"
    )
    parsed = verify_rdma.parse_verify_rdma_output(raw_txt)
    assert verify_rdma.validate_rdma_telemetry(parsed)["ok"] is True


# ---------------------------------------------------------------------------
# 3. verify_footprint.py tests
# ---------------------------------------------------------------------------


def test_verify_footprint_reconciliation_and_caps(tmp_path: Path):
    tel = _valid_telemetry()
    res = verify_footprint.validate_footprint_telemetry(tel)
    assert res["ok"] is True
    assert res["exceeds_1tb_pooled_ram"] is True
    assert res["partition_reconciled"] is True

    # CLI --json-file test
    p = tmp_path / "fp.json"
    p.write_text(json.dumps(tel), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "verify_footprint.py"), "--json-file", str(p)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    # Reject non-bfloat16
    with pytest.raises(ValueError, match="bfloat16"):
        verify_footprint.validate_footprint_telemetry(dict(tel, precision="fp8"))

    # Reject double-counting between RAM and SSD
    with pytest.raises(ValueError, match="double-counting"):
        verify_footprint.validate_footprint_telemetry(
            dict(tel, rank0_expert_ram_bytes=400_000_000_000)
        )

    # Reject > 440 GiB wired cap
    with pytest.raises(ValueError, match="440.0 GiB cap"):
        verify_footprint.validate_footprint_telemetry(dict(tel, rank1_peak_wired_bytes=450 * GIB))

    # Reject >= 1 GiB swap
    with pytest.raises(ValueError, match="max_swap_used_bytes"):
        verify_footprint.validate_footprint_telemetry(dict(tel, max_swap_used_bytes=GIB))

    # Static inspect-only mode
    static_only = {
        "precision": "bfloat16",
        "model_tensor_bytes": 1_644_333_137_920,
        "non_expert_tensor_bytes": 46_605_303_808,
        "rank0_expert_partition_bytes": 798_863_917_056,
        "rank1_expert_partition_bytes": 798_863_917_056,
    }
    assert verify_footprint.validate_footprint_telemetry(static_only, inspect_only=True)["ok"] is True


# ---------------------------------------------------------------------------
# 4. test_modalities.py coherence, SSE parser & mock HTTP E2E tests
# ---------------------------------------------------------------------------


def test_coherence_and_degeneration_detector():
    assert test_modalities.check_coherence("RDMA reduces AllReduce latency across dual Thunderbolt 5 rails.", min_chars=15)[0]
    assert test_modalities.detect_degeneration("")[0] is True
    assert test_modalities.detect_degeneration("aaaaaaaaaaaaaaaaaaaaaaaaaaaa", min_chars=5)[0] is True
    loop_txt = " ".join(["the quick brown fox jumps over"] * 20)
    assert test_modalities.detect_degeneration(loop_txt)[0] is True
    ok, reason = test_modalities.check_coherence("The primary colors are red, blue, and yellow.", keywords_any=["red"])
    assert ok, reason
    ok2, _ = test_modalities.check_coherence("Unrelated words here.", keywords_all=["tokyo"])
    assert ok2 is False


def test_sse_parser():
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Thinking..."}}]}',
        'data: {"choices":[{"delta":{"content":"Red, "}}]}',
        'data: {"choices":[{"delta":{"content":"blue, and yellow."},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":6}}',
        "data: [DONE]",
    ]
    parsed = test_modalities.parse_chat_sse_lines(lines)
    assert parsed["done"] is True
    assert parsed["chunks"] == 3
    assert parsed["content"] == "Red, blue, and yellow."
    assert parsed["reasoning"] == "Thinking..."
    assert parsed["usage"]["completion_tokens"] == 6


def test_modalities_suite_against_mock_server():
    tel = _valid_telemetry()

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "ready": True, "world_size": 2, "precision": "bfloat16"})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {"data": [{"id": "Muse-Spark-Open-816B-A42B", "input_modalities": ["text", "image", "audio", "video"]}]},
                )
            elif self.path == "/v1/cluster/telemetry":
                self._send_json(200, tel)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/responses":
                # Simulate pre-2C follow-up where /v1/responses is not yet wired
                self._send_json(501, {"error": "not implemented"})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    'data: {"choices":[{"delta":{"content":"Red, "}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"blue, "}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"and yellow."},"finish_reason":"stop"}]}\n\n',
                    "data: [DONE]\n\n",
                ]
                for ev in events:
                    self.wfile.write(ev.encode("utf-8"))
                return

            if req.get("tools"):
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 12},
                    },
                )
                return

            content = req["messages"][-1]["content"]
            if isinstance(content, list):
                types = {item.get("type") for item in content}
                if "image_url" in types:
                    reply = "A portrait photograph of a smiling person facing the camera."
                    pt = 512
                elif "input_audio" in types:
                    reply = "Twenty four twenty North nine thirty East."
                    pt = 160
                else:
                    reply = "A short video clip showing outdoor motion in natural light."
                    pt = 640
                self._send_json(
                    200,
                    {
                        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": reply}}],
                        "usage": {"prompt_tokens": pt, "completion_tokens": 14},
                    },
                )
                return

            if "17 * 23" in content:
                reply = "391"
                rc = ""
            else:
                reply = "RDMA allows direct memory transfers between nodes, lowering AllReduce network latency."
                rc = "Considering RDMA kernel bypass over Thunderbolt 5."
            self._send_json(
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": reply, "reasoning_content": rc},
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 18},
                },
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        ns = SimpleNamespace(
            base_url=f"http://127.0.0.1:{port}",
            model="",
            api_key="",
            timeout=10.0,
            skip_responses=False,
            strict_responses=False,
        )
        summary = test_modalities.run_suite(ns)
        assert summary["failed"] == 0, summary["failures"]
        assert summary["passed"] >= 9
        assert summary["skipped"] == 1  # /v1/responses gracefully skipped on 501
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 5. bench_ab.py statistical gate & ledger tests
# ---------------------------------------------------------------------------


def test_bench_ab_statistical_gate_and_ledger(tmp_path: Path):
    c1 = {
        "decode_samples": [10.0, 10.1, 9.9, 10.2, 10.0, 10.1],
        "prefill_tok_s": 500.0,
        "ttft_ms": 2000.0,
        "mem_peak_gib": 410.0,
        "max_swap_used_bytes": 100_000,
        "flags": [],
    }
    c2 = {
        "decode_samples": [10.2, 10.0, 10.1, 10.2, 10.1, 10.0],
        "prefill_tok_s": 505.0,
        "ttft_ms": 1980.0,
        "mem_peak_gib": 412.0,
        "max_swap_used_bytes": 100_000,
        "flags": [],
    }
    good_cand = {
        "decode_samples": [12.5, 12.6, 12.4, 12.7, 12.5, 12.6],
        "prefill_tok_s": 520.0,
        "ttft_ms": 1920.0,
        "mem_peak_gib": 420.0,
        "max_swap_used_bytes": 100_000,
        "flags": [],
    }
    ok = bench_ab.evaluate_ab_gate(c1, good_cand, c2)
    assert ok["accepted"] is True
    assert ok["speedup"]["decode_x"] > 1.2

    # Fails if candidate regresses prefill > 3%
    regressed = dict(good_cand, prefill_tok_s=450.0)
    rej_reg = bench_ab.evaluate_ab_gate(c1, regressed, c2)
    assert rej_reg["accepted"] is False
    assert any("prefill_tok_s regressed" in r for r in rej_reg["reasons"])

    # Fails if < 6 samples
    few_samples = dict(good_cand, decode_samples=[12.5, 12.6, 12.4])
    rej_n = bench_ab.evaluate_ab_gate(c1, few_samples, c2)
    assert rej_n["accepted"] is False
    assert any("insufficient decode samples" in r for r in rej_n["reasons"])

    # Fails on MEM_CAP
    over_mem = dict(good_cand, mem_peak_gib=445.0)
    rej_mem = bench_ab.evaluate_ab_gate(c1, over_mem, c2)
    assert rej_mem["accepted"] is False

    # Ledger write test via CLI --baseline / --optimized
    b_path = tmp_path / "base.json"
    o_path = tmp_path / "opt.json"
    ledger = tmp_path / "ledger.jsonl"
    b_path.write_text(json.dumps(c1), encoding="utf-8")
    o_path.write_text(json.dumps(good_cand), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "bench_ab.py"),
            "--baseline",
            str(b_path),
            "--optimized",
            str(o_path),
            "--ledger",
            str(ledger),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert ledger.is_file() and len(ledger.read_text().splitlines()) == 1


# ---------------------------------------------------------------------------
# 6. verify_quality.py greedy parity & MSLG v1 KLD tests
# ---------------------------------------------------------------------------


def test_verify_quality_greedy_and_mslg_kld(tmp_path: Path):
    base_dir = tmp_path / "baseline"
    opt_dir = tmp_path / "optimized"
    base_dir.mkdir()
    opt_dir.mkdir()

    outputs = {"text:math": "391", "text:code": "def is_palindrome(s): ...", "image:face": "A smiling face."}
    (base_dir / "outputs.json").write_text(json.dumps({"outputs": outputs}), encoding="utf-8")
    (opt_dir / "outputs.json").write_text(json.dumps({"outputs": outputs}), encoding="utf-8")

    rng = np.random.default_rng(42)
    tokens = np.arange(128, dtype=np.uint32)
    eval_pos = np.array([0, 31, 63, 95, 127], dtype=np.uint32)
    ref_logits = rng.normal(0.0, 2.0, size=(5, 1024)).astype(np.float32)
    near_logits = (ref_logits + rng.normal(0.0, 0.005, size=ref_logits.shape)).astype(np.float32)
    bad_logits = rng.normal(0.0, 2.0, size=(5, 1024)).astype(np.float32)

    ref_bin = base_dir / "logits.bin"
    near_bin = opt_dir / "logits.bin"
    bad_bin = tmp_path / "bad_logits.bin"
    verify_quality.write_mslg_v1(ref_bin, tokens, eval_pos, ref_logits)
    verify_quality.write_mslg_v1(near_bin, tokens, eval_pos, near_logits)
    verify_quality.write_mslg_v1(bad_bin, tokens, eval_pos, bad_logits)

    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "verify_quality.py"),
            "--baseline-dir",
            str(base_dir),
            "--optimized-dir",
            str(opt_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["greedy"]["exact_match_rate"] == 1.0
    assert report["kld"]["top1_match"] >= 0.98
    assert report["kld"]["top5_match"] == 1.0
    assert report["kld"]["mean_kld"] < 1e-3

    bad_res = verify_quality.compute_mslg_kld(ref_bin, bad_bin)
    assert bad_res["ok"] is False

    # Empty outputs must never pass greedy quality parity even if both sides are ""
    empty_cmp = verify_quality.compare_greedy_outputs(
        {"text:math": "", "image:face": "A smiling face."},
        {"text:math": "", "image:face": "A smiling face."},
    )
    assert empty_cmp["ok"] is False
    assert empty_cmp["exact_matches"] == 1


@pytest.mark.skipif(not REF_LOGITS_PATH.is_file(), reason="Reference BF16 MSLG logits not present")
def test_reference_mslg_header_matches_spec():
    # Read only header + metadata without loading full 51 MB tensor array unnecessarily
    with REF_LOGITS_PATH.open("rb") as f:
        import struct

        magic, version, n_tok, n_eval, vocab_size = struct.unpack("<4sIIII", f.read(20))
    assert magic == b"MSLG"
    assert version == 1
    assert n_tok == 9671
    assert n_eval == 64
    assert vocab_size == 202048


# ---------------------------------------------------------------------------
# 7. Tokenizer ground-truth fixture verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (MODEL_DIR / "tokenizer.json").is_file(), reason="Model tokenizer.json not present")
def test_tokenizer_ground_truth_fixture_matches_model():
    assert FIXTURE_PATH.is_file(), f"Missing fixture {FIXTURE_PATH}"
    saved = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    fresh = gen_tokenizer_fixture.build_fixture(MODEL_DIR)
    assert saved == fresh


# ---------------------------------------------------------------------------
# 8. Live Cluster Acceptance Integration Tests (MAGNITUDE_RDMA_LIVE=1)
# ---------------------------------------------------------------------------

LIVE = os.environ.get("MAGNITUDE_RDMA_LIVE") == "1"
LIVE_URL = os.environ.get("MAGNITUDE_RDMA_URL", "http://127.0.0.1:8196")


@pytest.mark.skipif(not LIVE, reason="Set MAGNITUDE_RDMA_LIVE=1 to run against live dual-Mac cluster")
def test_live_rdma_telemetry():
    data = verify_rdma.fetch_telemetry(LIVE_URL)
    summary = verify_rdma.validate_rdma_telemetry(data, require_live_ops=True)
    assert summary["ok"] is True


@pytest.mark.skipif(not LIVE, reason="Set MAGNITUDE_RDMA_LIVE=1 to run against live dual-Mac cluster")
def test_live_footprint_telemetry():
    import httpx

    data = httpx.get(f"{LIVE_URL.rstrip('/')}/v1/cluster/telemetry", timeout=15.0).json()
    summary = verify_footprint.validate_footprint_telemetry(data, inspect_only=False)
    assert summary["ok"] is True


@pytest.mark.skipif(not LIVE, reason="Set MAGNITUDE_RDMA_LIVE=1 to run against live dual-Mac cluster")
def test_live_all_modalities_http_e2e():
    ns = SimpleNamespace(
        base_url=LIVE_URL,
        model="",
        api_key=os.environ.get("MUSE_API_KEY", ""),
        timeout=1200.0,
        skip_responses=False,
        strict_responses=False,
    )
    summary = test_modalities.run_suite(ns)
    assert summary["failed"] == 0, summary["failures"]
