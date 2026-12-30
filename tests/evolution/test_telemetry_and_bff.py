"""Offline unit tests for opt-in telemetry, instrumented proxy/eval, and BinaryFuseEvaluator."""

from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from wsp_workbench.evolution.auth_proxy import HostLLMProxy
from wsp_workbench.evolution.evaluators.binary_fuse import (
    BinaryFuseEvaluator,
    validate_bff_files,
)
from wsp_workbench.evolution.evaluators.sandboxed import SandboxedEvaluator, run_evaluator_local
from wsp_workbench.telemetry import (
    TelemetryExporter,
    child_trace_context,
    classify_eval_error,
    format_traceparent,
    new_span_id,
    new_trace_id,
    parse_traceparent,
    resolve_otlp_traces_url,
)


def _start_server(
    handler: type[BaseHTTPRequestHandler],
) -> tuple[ThreadingHTTPServer, threading.Thread, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port


def _stop_server(server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_w3c_traceparent_parse_generate_and_endpoint_normalization() -> None:
    tid = new_trace_id()
    sid = new_span_id()
    assert len(tid) == 32 and tid != "0" * 32
    assert len(sid) == 16 and sid != "0" * 16

    tp = format_traceparent(tid, sid)
    assert tp == f"00-{tid}-{sid}-01"
    parsed = parse_traceparent(tp)
    assert parsed is not None
    assert (parsed.trace_id, parsed.span_id, parsed.flags) == (tid, sid, "01")

    # Child context preserves caller trace_id and sets parent_span_id.
    c_tid, c_sid, c_parent, c_tp = child_trace_context(tp)
    assert c_tid == tid
    assert c_parent == sid
    assert c_sid != sid
    c_parsed = parse_traceparent(c_tp)
    assert c_parsed is not None
    assert (c_parsed.trace_id, c_parsed.span_id, c_parsed.flags) == (tid, c_sid, "01")

    # Invalid traceparent values are rejected cleanly.
    assert parse_traceparent(None) is None
    assert parse_traceparent("") is None
    assert parse_traceparent("not-a-traceparent") is None
    assert parse_traceparent(f"ff-{tid}-{sid}-01") is None
    assert parse_traceparent(f"00-{'0' * 32}-{sid}-01") is None
    assert parse_traceparent(f"00-{tid}-{'0' * 16}-01") is None
    assert parse_traceparent(f"00-{tid}-{sid}-01-extra") is None

    # Endpoint normalization.
    assert resolve_otlp_traces_url(None) == ""
    assert resolve_otlp_traces_url("   ") == ""
    assert resolve_otlp_traces_url("http://localhost:4318") == "http://localhost:4318/v1/traces"
    assert resolve_otlp_traces_url("http://localhost:4318/") == "http://localhost:4318/v1/traces"
    assert (
        resolve_otlp_traces_url("http://localhost:4318/v1/traces")
        == "http://localhost:4318/v1/traces"
    )


def test_telemetry_disabled_by_default_and_otlp_exports_plus_events_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("WSP_EVENTS_JSONL", raising=False)
    assert TelemetryExporter.from_env().enabled is False

    received_paths: list[str] = []
    received_bodies: list[dict[str, Any]] = []

    class _Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received_paths.append(self.path)
            received_bodies.append(json.loads(raw.decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            return None

    server, thread, port = _start_server(_Collector)
    events_path = tmp_path / "logs" / "events.jsonl"
    try:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("OTEL_SERVICE_NAME", "evoswarm-test")
        emitter = TelemetryExporter.from_env(events_jsonl=events_path, run_id="run-123")
        assert emitter is not None
        with emitter:
            with emitter.span("test.op", attributes={"score": 1.25, "ok": True, "count": 3}) as sp:
                sp.set_attribute("extra", "val")
            assert emitter.flush(timeout_s=5.0)
        stats = emitter.stats()
        assert stats["exported_count"] == 1
        assert stats["jsonl_written_count"] == 1
        assert stats["dropped_count"] == 0
    finally:
        _stop_server(server, thread)

    assert received_paths == ["/v1/traces"]
    rs = received_bodies[0]["resourceSpans"][0]
    assert rs["resource"]["attributes"][0] == {
        "key": "service.name",
        "value": {"stringValue": "evoswarm-test"},
    }
    span = rs["scopeSpans"][0]["spans"][0]
    assert span["name"] == "test.op"
    attr_map = {a["key"]: a["value"] for a in span["attributes"]}
    assert attr_map["wsp.run_id"] == {"stringValue": "run-123"}
    assert attr_map["score"] == {"doubleValue": 1.25}
    assert attr_map["ok"] == {"boolValue": True}
    assert attr_map["count"] == {"intValue": "3"}
    assert attr_map["extra"] == {"stringValue": "val"}

    lines = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    ev = lines[0]
    assert ev["name"] == "test.op"
    assert ev["service_name"] == "evoswarm-test"
    assert ev["wsp.run_id"] == "run-123"
    assert ev["score"] == 1.25
    assert ev["status"] == "OK"
    assert ev["trace_id"] == span["traceId"]
    assert ev["span_id"] == span["spanId"]


def test_telemetry_otlp_array_value_and_jsonl_list_preservation(tmp_path: Path) -> None:
    from wsp_workbench.telemetry import SpanRecord

    record = SpanRecord(
        name="gen_ai.chat",
        trace_id="0123456789abcdef0123456789abcdef",
        span_id="0123456789abcdef",
        parent_span_id="fedcba9876543210",
        start_time_ns=1_000_000,
        end_time_ns=2_000_000,
        attributes={
            "gen_ai.response.finish_reasons": ["stop"],
            "mixed_tuple": (1, True, "ok", None),
            "nested": [["a", None], [2, 3.5]],
            "omit_me": None,
        },
    )
    otlp = record.to_otlp_dict()
    attrs = {a["key"]: a["value"] for a in otlp["attributes"]}
    assert "omit_me" not in attrs
    assert attrs["gen_ai.response.finish_reasons"] == {
        "arrayValue": {"values": [{"stringValue": "stop"}]}
    }
    assert attrs["mixed_tuple"] == {
        "arrayValue": {
            "values": [
                {"intValue": "1"},
                {"boolValue": True},
                {"stringValue": "ok"},
            ]
        }
    }
    assert attrs["nested"] == {
        "arrayValue": {
            "values": [
                {"arrayValue": {"values": [{"stringValue": "a"}]}},
                {"arrayValue": {"values": [{"intValue": "2"}, {"doubleValue": 3.5}]}},
            ]
        }
    }

    ev = record.to_event_dict(service_name="evoswarm-test")
    assert "omit_me" not in ev
    assert ev["gen_ai.response.finish_reasons"] == ["stop"]
    assert ev["mixed_tuple"] == [1, True, "ok", None]
    assert ev["nested"] == [["a", None], [2, 3.5]]
    assert ev["trace_id"] == record.trace_id
    assert ev["span_id"] == record.span_id
    assert ev["parent_span_id"] == record.parent_span_id


def test_telemetry_non_blocking_drop_on_full_when_collector_unreachable(tmp_path: Path) -> None:
    # Closed loopback port forces immediate connection failure.
    events_path = tmp_path / "events.jsonl"
    emitter = TelemetryExporter(
        otlp_endpoint="http://127.0.0.1:1",
        service_name="evoswarm-drop-test",
        events_jsonl=events_path,
        max_queue_size=4,
        batch_size=2,
        export_timeout_s=0.1,
        flush_interval_s=0.05,
    )
    t0 = time.monotonic()
    for i in range(40):
        emitter.record_span("burst.op", attributes={"i": i})
    elapsed = time.monotonic() - t0
    emitter.close(timeout_s=1.0)

    assert elapsed < 1.0
    stats = emitter.stats()
    assert stats["jsonl_written_count"] == 40
    assert stats["dropped_count"] >= 1 or stats["export_error_count"] >= 1


def test_proxy_injects_traceparent_and_emits_non_streaming_and_sse_spans(tmp_path: Path) -> None:
    seen_traceparents: list[str | None] = []

    class _Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_traceparents.append(self.headers.get("traceparent"))
            if payload.get("stream"):
                chunks = [
                    'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}]}\n\n',
                    'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}\n\n',
                    "data: [DONE]\n\n",
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ch in chunks:
                    self.wfile.write(ch.encode("utf-8"))
                    self.wfile.flush()
            else:
                body = json.dumps(
                    {
                        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server, thread, port = _start_server(_Upstream)
    events_path = tmp_path / "proxy_events.jsonl"
    caller_tid = new_trace_id()
    caller_sid = new_span_id()
    caller_tp = format_traceparent(caller_tid, caller_sid)
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{port}/v1",
            api_key="sk-test",
            max_tokens_budget=35,
            run_id="run-proxy-1",
            events_jsonl=events_path,
        ) as proxy:
            # 1) Non-streaming with caller traceparent: trace_id preserved.
            r1 = httpx.post(
                f"{proxy.url}/chat/completions",
                headers={"traceparent": caller_tp, "X-EvoSwarm-Role": "planner"},
                json={"model": "m1", "messages": [{"role": "user", "content": "hi"}]},
                timeout=10,
            )
            assert r1.status_code == 200

            # 2) Streaming SSE without caller traceparent: fresh trace_id generated.
            with httpx.stream(
                "POST",
                f"{proxy.url}/chat/completions",
                headers={"X-EvoSwarm-Role": "coder"},
                json={"model": "m2", "stream": True, "messages": [{"role": "user", "content": "go"}]},
                timeout=10,
            ) as r2:
                assert r2.status_code == 200
                text = r2.read().decode("utf-8")
            assert "hello " in text and "world" in text

            # 3) Budget exceeded emits 429 error span.
            r3 = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "m3", "messages": [{"role": "user", "content": "blocked"}]},
                timeout=10,
            )
            assert r3.status_code == 429
    finally:
        _stop_server(server, thread)

    assert len(seen_traceparents) == 2
    p1 = parse_traceparent(seen_traceparents[0])
    p2 = parse_traceparent(seen_traceparents[1])
    assert p1 is not None and p1.trace_id == caller_tid and p1.span_id != caller_sid
    assert p2 is not None and p2.trace_id != caller_tid

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 3

    e1, e2, e3 = events
    assert e1["evoswarm.run_id"] == "run-proxy-1"
    assert e1["trace_id"] == caller_tid
    assert e1["parent_span_id"] == caller_sid
    assert e1["model"] == "m1"
    assert e1["role"] == "planner"
    assert e1["prompt_tokens"] == 10
    assert e1["completion_tokens"] == 5
    assert e1["total_tokens"] == 15
    assert e1["finish_reason"] == "stop"
    assert e1["status_code"] == 200
    assert e1["error_class"] == ""

    assert e2["stream"] is True
    assert e2["model"] == "m2"
    assert e2["role"] == "coder"
    assert e2["total_tokens"] == 20
    assert e2["finish_reason"] == "stop"
    assert e2["status_code"] == 200
    assert e2["trace_id"] == p2.trace_id
    assert e2["span_id"] == p2.span_id

    assert e3["status_code"] == 429
    assert e3["error_class"] == "budget_exceeded"
    assert e3["status"] == "ERROR"


def test_evaluator_emits_spans_and_sandboxed_evaluator_stays_picklable(tmp_path: Path) -> None:
    eval_file = tmp_path / "evaluator.py"
    eval_file.write_text(
        "def evaluate(program_path):\n"
        "    src = open(program_path, encoding='utf-8').read()\n"
        "    if 'BOOM' in src:\n"
        "        raise AssertionError('correctness mismatch')\n"
        "    if 'FAST' in src:\n"
        "        return {'combined_score': 2.5, 'diff_novelty': 0.75}\n"
        "    return {'combined_score': 1.0, 'diff_novelty': 0.25}\n",
        encoding="utf-8",
    )
    prog_base = tmp_path / "base.py"
    prog_base.write_text("x = 1\n", encoding="utf-8")
    prog_fast = tmp_path / "fast.py"
    prog_fast.write_text("x = 2  # FAST\n", encoding="utf-8")
    prog_fail = tmp_path / "fail.py"
    prog_fail.write_text("x = 3  # BOOM\n", encoding="utf-8")

    events_path = tmp_path / "eval_events.jsonl"
    emitter = TelemetryExporter(events_jsonl=events_path, run_id="run-eval-7")
    with emitter:
        r1 = run_evaluator_local(
            eval_file, prog_base, telemetry=emitter, run_id="run-eval-7", baseline_score=1.0
        )
        r2 = run_evaluator_local(
            eval_file, prog_fast, telemetry=emitter, run_id="run-eval-7", baseline_score=1.0
        )
        r3 = run_evaluator_local(
            eval_file, prog_fail, telemetry=emitter, run_id="run-eval-7", baseline_score=1.0
        )
    assert r1.metrics["combined_score"] == 1.0
    assert r2.metrics["combined_score"] == 2.5
    assert r3.artifacts["eval_failed"] == "true"

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 3
    e1, e2, e3 = events
    assert e1["evoswarm.run_id"] == "run-eval-7"
    assert e1["score"] == 1.0
    assert e1["score_delta"] == 0.0
    assert e1["eval_failed"] is False
    assert e1["diff_novelty"] == 0.25
    assert e1["candidate_sha256"] == hashlib.sha256(b"x = 1\n").hexdigest()

    assert e2["score"] == 2.5
    assert e2["score_delta"] == 1.5
    assert e2["diff_novelty"] == 0.75
    assert e2["evoswarm.iter"] == e1["evoswarm.iter"] + 1

    assert e3["eval_failed"] is True
    assert e3["error_class"] == "correctness_failed"
    assert e3["status"] == "ERROR"

    # SandboxedEvaluator remains picklable with telemetry fields configured.
    sb_ev = SandboxedEvaluator(
        evaluator_path=str(eval_file),
        backend="substrate",
        run_id="run-eval-7",
        events_jsonl=str(events_path),
    )
    unpickled = pickle.loads(pickle.dumps(sb_ev))
    assert unpickled.run_id == "run-eval-7"
    assert unpickled.events_jsonl == str(events_path)

    # Error classification helper sanity checks.
    assert classify_eval_error("fatal error: foo.h: No such file or directory") == "compile_error"
    assert classify_eval_error("command timed out after 30s") == "timeout"
    assert classify_eval_error("substrate-fanout failed: rc=1") == "infra_error"
    assert classify_eval_error("anything", eval_failed=False) == ""


class _FakeProxyProc:
    def __init__(self, port: int) -> None:
        import os

        r_fd, w_fd = os.pipe()
        os.write(w_fd, f"Proxying 127.0.0.1:{port} -> actor:80\n".encode())
        os.close(w_fd)
        self.stderr = os.fdopen(r_fd, "rb", buffering=0)
        self.terminated = False

    def terminate(self) -> None:
        import contextlib

        self.terminated = True
        with contextlib.suppress(OSError):
            self.stderr.close()

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        return 0


def test_binary_fuse_evaluator_success_errors_timeout_and_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mode: dict[str, str] = {"value": "ok"}
    received_reqs: list[dict[str, Any]] = []

    class _FakeBFFServer(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/healthz":
                body = json.dumps(
                    {
                        "ok": True,
                        "calibration_verified": True,
                        "measurement_sha256": "sha256:abc123",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            received_reqs.append(req)
            cur = mode["value"]
            if cur == "ok":
                resp = {
                    "id": req.get("id"),
                    "raw_score": 73.5,
                    "beats_reference": True,
                    "status": "ok",
                    "metrics": {
                        "correctness_passed": True,
                        "beats_reference": True,
                        "mean_lookup_ns": 12.4,
                        "c_vs_r_ratio": 0.82,
                        "workloads_total": 12,
                        "workloads_passed": 12,
                    },
                    "wall_s": 1.23,
                    "error": None,
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:abc123",
                    "split": req.get("split", "train"),
                }
            elif cur == "compile_error":
                resp = {
                    "id": req.get("id"),
                    "raw_score": 0.0,
                    "beats_reference": False,
                    "status": "compile failed",
                    "metrics": {"correctness_passed": False},
                    "wall_s": 0.4,
                    "error": "binaryfusefilter.h:12:5: error: expected ';' before '}'",
                    "calibration_verified": True,
                    "split": "train",
                }
            elif cur == "correctness_failed":
                resp = {
                    "id": req.get("id"),
                    "raw_score": 0.0,
                    "beats_reference": False,
                    "status": "invalid candidate",
                    "metrics": {"correctness_passed": False},
                    "wall_s": 0.8,
                    "error": "Invalid candidate: FPR mismatch on workload 3",
                    "calibration_verified": True,
                    "split": "train",
                }
            elif cur == "timeout":
                time.sleep(2.0)
                return
            else:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"boom"}')
                return
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server, thread, port = _start_server(_FakeBFFServer)
    ate_calls: list[list[str]] = []
    proxies: list[_FakeProxyProc] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        ate_calls.append(cmd)
        if mode["value"] == "create_timeout" and "create" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _fake_popen(_cmd: list[str], **_kwargs: object) -> _FakeProxyProc:
        proc = _FakeProxyProc(port)
        proxies.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    events_path = tmp_path / "bff_events.jsonl"
    emitter = TelemetryExporter(events_jsonl=events_path, run_id="run-bff-1")
    ev = BinaryFuseEvaluator(
        atespace="demo-space",
        template="binary-fuse-eval-v1",
        kubectl_ate_bin="mock-kubectl-ate",
        max_workers=2,
        timeout_s=1.0,
        startup_timeout_s=5.0,
        split="train",
        run_id="run-bff-1",
        baseline_score=50.0,
        telemetry=emitter,
    )
    try:
        # 1) Validation rejects disallowed filenames before spawning any actor.
        with pytest.raises(ValueError, match="disallowed file"):
            validate_bff_files({"../evil.h": "bad"})
        bad_res = ev.evaluate_files({"../evil.h": "bad"}, candidate_id="bad")
        assert bad_res.eval_failed is True
        assert bad_res.error_class == "invalid_request"
        assert ate_calls == []

        # 2) Success path parses score, delta, ratio, correctness_passed, and tears down actor.
        mode["value"] = "ok"
        ok_res = ev.evaluate_header("// valid header", candidate_id="cand-ok", iteration=1)
        assert ok_res.eval_failed is False
        assert ok_res.raw_score == 73.5
        assert ok_res.score_delta == 23.5
        assert ok_res.c_vs_r_ratio == 0.82
        assert ok_res.correctness_passed is True
        assert ok_res.beats_reference is True
        assert ok_res.measurement_sha256 == "sha256:abc123"
        assert ok_res.actor_name.startswith("evoswarm-eval-")
        assert received_reqs[0]["files"] == {"binaryfusefilter.h": "// valid header"}
        assert received_reqs[0]["split"] == "train"
        assert received_reqs[0]["include_raw"] is False

        # 3) Compile error classification.
        mode["value"] = "compile_error"
        comp_res = ev.evaluate_header("// broken", candidate_id="cand-comp", iteration=2)
        assert comp_res.eval_failed is True
        assert comp_res.error_class == "compile_error"
        assert comp_res.correctness_passed is False

        # 4) Correctness failure classification.
        mode["value"] = "correctness_failed"
        corr_res = ev.evaluate_header("// wrong", candidate_id="cand-corr", iteration=3)
        assert corr_res.eval_failed is True
        assert corr_res.error_class == "correctness_failed"

        # 5) HTTP timeout still guarantees finally: teardown + proxy termination.
        mode["value"] = "timeout"
        to_res = ev.evaluate_header("// slow", candidate_id="cand-timeout", iteration=4)
        assert to_res.eval_failed is True
        assert to_res.error_class == "timeout"

        # 6) Timeout during create actor still attempts suspend + delete cleanup.
        mode["value"] = "create_timeout"
        cto_res = ev.evaluate_header("// cto", candidate_id="cand-cto", iteration=5)
        assert cto_res.eval_failed is True
        assert cto_res.error_class == "timeout"

        # 7) Batch preserves order.
        mode["value"] = "ok"
        batch = ev.evaluate_batch(
            [("b0", {"binaryfusefilter.h": "// 0"}), ("b1", {"binaryfusefilter.h": "// 1"})]
        )
        assert [r.candidate_id for r in batch] == ["b0", "b1"]
        assert all(not r.eval_failed for r in batch)
    finally:
        emitter.close()
        _stop_server(server, thread)

    # Every single spawned actor (including timed-out ones and create-timeout) was torn down.
    created_actors = [c[3] for c in ate_calls if "create" in c]
    suspended_actors = [c[3] for c in ate_calls if "suspend" in c]
    deleted_actors = [c[3] for c in ate_calls if "delete" in c]
    assert len(created_actors) == 7
    assert set(created_actors) == set(suspended_actors)
    assert set(created_actors) == set(deleted_actors)
    assert all(p.terminated for p in proxies)

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 8  # 1 invalid + 5 single + 2 batch
    by_id = {e["evoswarm.candidate_id"]: e for e in events}
    assert by_id["cand-ok"]["score"] == 73.5
    assert by_id["cand-ok"]["score_delta"] == 23.5
    assert by_id["cand-comp"]["error_class"] == "compile_error"
    assert by_id["cand-corr"]["error_class"] == "correctness_failed"
    assert by_id["cand-timeout"]["error_class"] == "timeout"
    assert by_id["cand-cto"]["error_class"] == "timeout"


def test_binary_fuse_strict_contract_validation_503_and_teardown_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case: dict[str, Any] = {"mode": "empty", "health_status": 200, "delete_rc": 0, "proxy_wait_fail": False}

    class _EdgeBFFServer(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/healthz":
                status = int(case["health_status"])
                if case.get("health_no_sha"):
                    payload: dict[str, Any] = {"ok": True, "calibration_verified": True}
                else:
                    payload = (
                        {"ok": True, "calibration_verified": True, "measurement_sha256": "sha256:expected"}
                        if status == 200
                        else {"ok": False, "calibration_verified": False, "calibration_error": "hash mismatch"}
                    )
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            mode = case["mode"]
            if mode == "empty":
                resp: dict[str, Any] = {}
            elif mode == "uncalibrated":
                resp = {
                    "id": req["id"],
                    "raw_score": 80.0,
                    "calibration_verified": False,
                    "measurement_sha256": "sha256:expected",
                    "metrics": {"correctness_passed": True},
                    "split": "train",
                }
            elif mode == "nan_score":
                resp = {
                    "id": req["id"],
                    "raw_score": "NaN",
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:expected",
                    "metrics": {"correctness_passed": True},
                    "split": "train",
                }
            elif mode == "bad_id":
                resp = {
                    "id": "other-cand",
                    "raw_score": 80.0,
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:expected",
                    "metrics": {"correctness_passed": True},
                    "split": "train",
                }
            elif mode == "bad_split":
                resp = {
                    "id": req["id"],
                    "raw_score": 80.0,
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:expected",
                    "metrics": {"correctness_passed": True},
                    "split": "final",
                }
            elif mode == "bad_sha":
                resp = {
                    "id": req["id"],
                    "raw_score": 80.0,
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:wrong",
                    "metrics": {"correctness_passed": True},
                    "split": "train",
                }
            elif mode == "missing_id":
                resp = {
                    "raw_score": 80.0,
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:expected",
                    "metrics": {"correctness_passed": True},
                    "split": "train",
                }
            elif mode == "missing_split":
                resp = {
                    "id": req["id"],
                    "raw_score": 80.0,
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:expected",
                    "metrics": {"correctness_passed": True},
                }
            elif mode == "missing_sha":
                resp = {
                    "id": req["id"],
                    "raw_score": 80.0,
                    "calibration_verified": True,
                    "metrics": {"correctness_passed": True},
                    "split": "train",
                }
            elif mode == "inf_ratio":
                resp = {
                    "id": req["id"],
                    "raw_score": 66.0,
                    "beats_reference": True,
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:expected",
                    "metrics": {"correctness_passed": True, "ratio": 1e308 * 10},
                    "split": "train",
                }
            else:
                resp = {
                    "id": req["id"],
                    "raw_score": 66.0,
                    "beats_reference": True,
                    "calibration_verified": True,
                    "measurement_sha256": "sha256:expected",
                    "metrics": {"correctness_passed": True},
                    "split": "train",
                }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return None

    class _StubbornProxyProc(_FakeProxyProc):
        def wait(self, timeout: float | None = None) -> int:
            del timeout
            if case["proxy_wait_fail"]:
                raise subprocess.TimeoutExpired(cmd=["mock-proxy"], timeout=5)
            return 0

    server, thread, port = _start_server(_EdgeBFFServer)
    ate_calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        ate_calls.append(cmd)
        if "delete" in cmd and int(case["delete_rc"]) != 0:
            return subprocess.CompletedProcess(cmd, int(case["delete_rc"]), stdout="", stderr="delete denied")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(subprocess, "Popen", lambda _cmd, **_kw: _StubbornProxyProc(port))

    events_path = tmp_path / "edge_events.jsonl"
    emitter = TelemetryExporter(events_jsonl=events_path, run_id="run-edge")
    ev = BinaryFuseEvaluator(
        atespace="demo-space",
        kubectl_ate_bin="mock-kubectl-ate",
        startup_timeout_s=5.0,
        timeout_s=10.0,
        split="train",
        run_id="run-edge",
        telemetry=emitter,
    )
    try:
        for bad_mode in (
            "empty",
            "uncalibrated",
            "nan_score",
            "bad_id",
            "bad_split",
            "bad_sha",
            "missing_id",
            "missing_split",
            "missing_sha",
        ):
            case["mode"] = bad_mode
            res = ev.evaluate_header("// test", candidate_id=f"c-{bad_mode}")
            assert res.eval_failed is True, bad_mode
            assert res.error_class == "infra_error", bad_mode
            assert res.to_evaluation_result().metrics["combined_score"] == ev.failure_score

        # Missing health measurement_sha256 also fails closed.
        case["health_no_sha"] = True
        case["mode"] = "valid"
        res_hsha = ev.evaluate_header("// test", candidate_id="c-health-no-sha")
        assert res_hsha.eval_failed is True
        assert res_hsha.error_class == "infra_error"
        case["health_no_sha"] = False

        # Non-finite ratio is rejected and not exported.
        case["mode"] = "inf_ratio"
        res_inf = ev.evaluate_header("// test", candidate_id="c-inf-ratio")
        assert res_inf.eval_failed is False
        assert res_inf.c_vs_r_ratio is None
        assert "c_vs_r_ratio" not in res_inf.to_evaluation_result().metrics
        assert "ratio" not in res_inf.to_evaluation_result().metrics

        # Directly constructed non-finite BinaryFuseResult still uses failure_score.
        from wsp_workbench.evolution.evaluators.binary_fuse import BinaryFuseResult

        direct_nan = BinaryFuseResult(
            candidate_id="direct-nan",
            raw_score=float("nan"),
            beats_reference=True,
            correctness_passed=True,
            eval_failed=False,
            error_class="",
            error="",
            status="ok",
            wall_s=0.1,
            candidate_sha256="abc",
            split="train",
            c_vs_r_ratio=float("inf"),
        ).to_evaluation_result(failure_score=-1234.0)
        assert direct_nan.metrics["combined_score"] == -1234.0
        assert direct_nan.artifacts["eval_failed"] == "true"
        assert "c_vs_r_ratio" not in direct_nan.metrics

        # Oversized integer metrics (e.g. 10**400) never raise OverflowError.
        huge_aux = BinaryFuseResult(
            candidate_id="huge-aux",
            raw_score=42.0,
            beats_reference=False,
            correctness_passed=True,
            eval_failed=False,
            error_class="",
            error="",
            status="ok",
            wall_s=0.1,
            candidate_sha256="abc",
            split="train",
            metrics={"aux": 10**400, "ok_metric": 3},
        ).to_evaluation_result()
        assert huge_aux.metrics["combined_score"] == 42.0
        assert huge_aux.metrics["ok_metric"] == 3.0
        assert "aux" not in huge_aux.metrics

        huge_raw = BinaryFuseResult(
            candidate_id="huge-raw",
            raw_score=10**400,  # type: ignore[arg-type]
            beats_reference=True,
            correctness_passed=True,
            eval_failed=False,
            error_class="",
            error="",
            status="ok",
            wall_s=0.1,
            candidate_sha256="abc",
            split="train",
        ).to_evaluation_result(failure_score=-999.0)
        assert huge_raw.metrics["combined_score"] == -999.0
        assert huge_raw.artifacts["eval_failed"] == "true"

        # 503 calibration failure exits immediately instead of timing out at 5s.
        case["health_status"] = 503
        t0 = time.monotonic()
        res_503 = ev.evaluate_header("// test", candidate_id="c-503")
        elapsed = time.monotonic() - t0
        assert res_503.eval_failed is True
        assert res_503.error_class == "infra_error"
        assert "calibration_not_verified" in res_503.error
        assert elapsed < 2.0

        # Nonzero delete exit code and stubborn proxy wait() timeout still surface teardown_error.
        case["health_status"] = 200
        case["mode"] = "valid"
        case["delete_rc"] = 1
        case["proxy_wait_fail"] = True
        res_td = ev.evaluate_header("// test", candidate_id="c-td-fail")
        assert res_td.eval_failed is False
        assert "delete denied" in res_td.teardown_error
        assert any("delete" in c and res_td.actor_name in c for c in ate_calls)
    finally:
        emitter.close()
        _stop_server(server, thread)

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    td_event = next(e for e in events if e["evoswarm.candidate_id"] == "c-td-fail")
    assert td_event["teardown_failed"] is True
    assert "delete denied" in td_event["teardown_error"]


def test_telemetry_flush_waits_for_in_flight_export() -> None:
    entered = threading.Event()
    release = threading.Event()
    exported_count = 0

    class _SlowCollector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal exported_count
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            entered.set()
            release.wait(timeout=5.0)
            exported_count += 1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            return None

    server, thread, port = _start_server(_SlowCollector)
    try:
        emitter = TelemetryExporter(
            otlp_endpoint=f"http://127.0.0.1:{port}",
            service_name="evoswarm-flush-test",
            batch_size=1,
            export_timeout_s=5.0,
            flush_interval_s=0.02,
        )
        emitter.record_span("slow.op")
        assert entered.wait(timeout=2.0)
        # While HTTP POST is still blocked, flush(timeout_s=0.1) MUST return False.
        assert emitter.flush(timeout_s=0.1) is False
        assert exported_count == 0
        release.set()
        assert emitter.flush(timeout_s=5.0) is True
        assert exported_count == 1
        assert emitter.stats()["exported_count"] == 1
        emitter.close()
    finally:
        release.set()
        _stop_server(server, thread)


def test_telemetry_flush_waits_in_dequeue_to_in_flight_window() -> None:
    dequeued = threading.Event()
    release_window = threading.Event()
    exported_count = 0

    class _FastCollector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal exported_count
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            exported_count += 1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            return None

    server, thread, port = _start_server(_FastCollector)
    try:
        emitter = TelemetryExporter(
            otlp_endpoint=f"http://127.0.0.1:{port}",
            service_name="evoswarm-window-test",
            batch_size=1,
            export_timeout_s=5.0,
            flush_interval_s=0.02,
        )
        orig_get_nowait = emitter._queue.get_nowait

        def _paused_get_nowait() -> Any:
            item = orig_get_nowait()
            dequeued.set()
            release_window.wait(timeout=5.0)
            return item

        emitter._queue.get_nowait = _paused_get_nowait  # type: ignore[method-assign]
        emitter.record_span("window.op")
        assert dequeued.wait(timeout=2.0)
        # Span is dequeued, queue is empty, and HTTP POST has not started: flush MUST still wait.
        assert emitter._queue.empty()
        assert emitter._pending_count == 1
        assert emitter.flush(timeout_s=0.1) is False
        release_window.set()
        assert emitter.flush(timeout_s=5.0) is True
        assert exported_count == 1
        emitter.close()
    finally:
        release_window.set()
        _stop_server(server, thread)

