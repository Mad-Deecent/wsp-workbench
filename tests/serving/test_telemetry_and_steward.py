"""Offline unit tests for OpenTelemetry export, proxy instrumentation, and live steward."""
from __future__ import annotations

import http.server
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from wsp_workbench.serving.cartridge_id import derive_cartridge_identity
from wsp_workbench.serving.proxy import (
    BackendConfig,
    CartridgeProxyServer,
    CartridgeResolver,
    ProxyConfig,
    RouteSpec,
)
from wsp_workbench.serving.steward import (
    BoardAlertClient,
    CanaryResult,
    DriftDetector,
    GMMOutlierDetector,
    LiveRecipeSteward,
    MutationBounds,
    TelemetryWatcher,
    TurnObservation,
    clamp_recipe_mutation,
)
from wsp_workbench.telemetry import (
    OTLP_STATUS_ERROR,
    OTLP_STATUS_OK,
    SpanRecord,
    TelemetryExporter,
    format_traceparent,
    new_span_id,
    new_trace_id,
    parse_traceparent,
    resolve_otlp_traces_url,
)
from wsp_workbench.weights.schema import BaseModelSpec, DonorSpec, LayerProfileSpec, RecipeSpec


def _make_dummy_cartridge(directory: Path, marker: str = "v1") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    save_file(
        {"base_model.model.layer.0.lora_A.weight": torch.zeros((4, 8), dtype=torch.float16)},
        str(directory / "adapter_model.safetensors"),
    )
    (directory / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 4, "marker": marker}),
        encoding="utf-8",
    )
    return directory


def _expected_lora(route: str, path: Path) -> str:
    return derive_cartridge_identity(route, path).lora_name


def _make_sample_recipe(slug: str = "test/demo-r4") -> RecipeSpec:
    return RecipeSpec(
        slug=slug,
        title="Demo recipe",
        description="Unit test recipe",
        base_model=BaseModelSpec(model_id="mock/base", num_layers=4),
        max_rank=4,
        global_alpha=1.0,
        donors=[
            DonorSpec(
                name="donor-a",
                model_id="mock/donor-a",
                weight=0.8,
                band_weights={"0:4": 1.0},
                layer_profile=LayerProfileSpec(kind="ramp", start=0.5, end=1.0),
            )
        ],
    )


class _MockCollector:
    """Minimal HTTP server capturing POSTed JSON payloads (OTLP, board alerts, or chat)."""

    def __init__(self, *, status: int = 200, response_body: dict[str, Any] | None = None, delay_s: float = 0.0) -> None:
        self.status = status
        self.response_body = response_body if response_body is not None else {"ok": True}
        self.delay_s = delay_s
        self.lock = threading.Lock()
        self.requests: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> _MockCollector:
        collector = self

        class _H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                if collector.delay_s > 0:
                    time.sleep(collector.delay_s)
                payload = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with collector.lock:
                    collector.requests.append((self.path, payload, hdrs))
                out = json.dumps(collector.response_body).encode("utf-8")
                self.send_response(collector.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, format: str, *args: object) -> None:
                return None

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class _TelemetryMockVLLM:
    """Mock OpenAI-compatible multi-LoRA backend recording inbound traceparent headers."""

    def __init__(self, base_model: str = "mock-base") -> None:
        self.base_model = base_model
        self.lock = threading.Lock()
        self.loaded: dict[str, str] = {}
        self.seen_traceparents: list[str | None] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> _TelemetryMockVLLM:
        mock = self

        class _H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _reply(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/v1/models":
                    with mock.lock:
                        data = [{"id": mock.base_model}] + [{"id": k} for k in sorted(mock.loaded)]
                    self._reply(200, {"object": "list", "data": data})
                    return
                self._reply(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                path = self.path.rstrip("/")
                if path == "/v1/load_lora_adapter":
                    with mock.lock:
                        mock.loaded[body["lora_name"]] = body["lora_path"]
                    self._reply(200, {"status": "loaded"})
                    return
                if path == "/v1/unload_lora_adapter":
                    with mock.lock:
                        mock.loaded.pop(body["lora_name"], None)
                    self._reply(200, {"status": "unloaded"})
                    return
                if path in ("/v1/chat/completions", "/v1/completions"):
                    with mock.lock:
                        mock.seen_traceparents.append(self.headers.get("traceparent"))
                    model = body.get("model", "")
                    if body.get("force_error"):
                        self._reply(500, {"error": "synthetic failure"})
                        return
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        chunk1 = {
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": "hel"}, "finish_reason": None}],
                        }
                        chunk2 = {
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "length"}],
                            "usage": {"prompt_tokens": 11, "completion_tokens": 23, "total_tokens": 34},
                        }
                        self.wfile.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))
                        self.wfile.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    if path == "/v1/completions":
                        self._reply(
                            200,
                            {
                                "model": model,
                                "choices": [{"text": "done", "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
                            },
                        )
                        return
                    self._reply(
                        200,
                        {
                            "model": model,
                            "choices": [{"message": {"content": f"ok:{model}"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
                        },
                    )
                    return
                self._reply(404, {"error": "not found"})

            def log_message(self, format: str, *args: object) -> None:
                return None

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8")), {k.lower(): v for k, v in exc.headers.items()}


def _http_post_raw(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.read(), {k.lower(): v for k, v in resp.headers.items()}


# ---------------------------------------------------------------------------
# telemetry.py tests
# ---------------------------------------------------------------------------


def test_traceparent_parse_and_format() -> None:
    tid = new_trace_id()
    sid = new_span_id()
    hdr = format_traceparent(tid, sid)
    assert hdr == f"00-{tid}-{sid}-01"

    parsed = parse_traceparent(hdr.upper())
    assert parsed is not None
    assert parsed.trace_id == tid
    assert parsed.span_id == sid
    assert parsed.flags == "01"

    assert parse_traceparent(None) is None
    assert parse_traceparent("") is None
    assert parse_traceparent("invalid") is None
    assert parse_traceparent(f"ff-{tid}-{sid}-01") is None
    assert parse_traceparent(f"00-{'0' * 32}-{sid}-01") is None
    assert parse_traceparent(f"00-{tid}-{'0' * 16}-01") is None

    with pytest.raises(ValueError):
        format_traceparent("0" * 32, sid)
    with pytest.raises(ValueError):
        format_traceparent(tid, "0" * 16)
    with pytest.raises(ValueError):
        format_traceparent(tid, sid, flags="zzz")


def test_resolve_otlp_traces_url() -> None:
    assert resolve_otlp_traces_url("") == ""
    assert resolve_otlp_traces_url(None) == ""
    assert resolve_otlp_traces_url("http://127.0.0.1:4318") == "http://127.0.0.1:4318/v1/traces"
    assert resolve_otlp_traces_url("http://127.0.0.1:4318/") == "http://127.0.0.1:4318/v1/traces"
    assert resolve_otlp_traces_url("http://127.0.0.1:4318/v1/traces") == "http://127.0.0.1:4318/v1/traces"
    assert resolve_otlp_traces_url("http://127.0.0.1:4318/otel/v1/traces/") == "http://127.0.0.1:4318/otel/v1/traces"
    with pytest.raises(ValueError):
        resolve_otlp_traces_url("ftp://example.com:4318")


def test_otlp_export_and_jsonl_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jsonl_path = tmp_path / "events.jsonl"
    with _MockCollector() as collector:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", collector.base_url)
        monkeypatch.setenv("OTEL_SERVICE_NAME", "test-wsp-svc")
        with TelemetryExporter.from_env(events_jsonl=jsonl_path, flush_interval_s=0.05) as exp:
            assert exp.otlp_enabled
            tid = new_trace_id()
            psid = new_span_id()
            sid = new_span_id()
            now_ns = time.time_ns()
            ok = exp.emit_span(
                name="wsp.chat.completions",
                trace_id=tid,
                span_id=sid,
                parent_span_id=psid,
                start_time_ns=now_ns - 5_000_000,
                end_time_ns=now_ns,
                attributes={
                    "gen_ai.request.model": "demo-route",
                    "gen_ai.usage.input_tokens": 12,
                    "gen_ai.usage.output_tokens": 34,
                    "gen_ai.response.finish_reasons": ["stop"],
                    "wsp.latency_s": 0.005,
                    "wsp.swapped": True,
                },
                status_code=OTLP_STATUS_OK,
            )
            assert ok
            assert exp.flush(timeout_s=5.0)
            stats = exp.stats()
            assert stats["exported_count"] == 1
            assert stats["dropped_count"] == 0
            assert stats["jsonl_written_count"] == 1

    assert len(collector.requests) == 1
    path, payload, _ = collector.requests[0]
    assert path == "/v1/traces"
    rs = payload["resourceSpans"][0]
    assert rs["resource"]["attributes"] == [
        {"key": "service.name", "value": {"stringValue": "test-wsp-svc"}}
    ]
    span = rs["scopeSpans"][0]["spans"][0]
    assert span["traceId"] == tid
    assert span["spanId"] == sid
    assert span["parentSpanId"] == psid
    attr_map = {a["key"]: a["value"] for a in span["attributes"]}
    assert attr_map["gen_ai.request.model"] == {"stringValue": "demo-route"}
    assert attr_map["gen_ai.usage.input_tokens"] == {"intValue": "12"}
    assert attr_map["wsp.latency_s"] == {"doubleValue": 0.005}
    assert attr_map["wsp.swapped"] == {"boolValue": True}
    assert attr_map["gen_ai.response.finish_reasons"] == {"arrayValue": {"values": [{"stringValue": "stop"}]}}

    lines = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["trace_id"] == tid
    assert lines[0]["span_id"] == sid
    assert lines[0]["gen_ai.usage.output_tokens"] == 34


def test_otlp_collector_down_drops_without_blocking(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "events.jsonl"
    # Slow/failing collector causes bounded queue to fill and drop non-blockingly.
    with _MockCollector(status=503, delay_s=0.15) as collector:
        exp = TelemetryExporter(
            otlp_endpoint=f"{collector.base_url}/v1/traces",
            events_jsonl=jsonl_path,
            max_queue_size=2,
            batch_size=2,
            flush_interval_s=0.05,
            export_timeout_s=0.5,
        )
        t0 = time.monotonic()
        results = [
            exp.emit(
                SpanRecord(
                    name="wsp.chat.completions",
                    trace_id=new_trace_id(),
                    span_id=new_span_id(),
                    start_time_ns=time.time_ns(),
                    end_time_ns=time.time_ns(),
                    attributes={"idx": i},
                )
            )
            for i in range(25)
        ]
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert not all(results)
        exp.flush(timeout_s=3.0)
        stats = exp.stats()
        exp.close(timeout_s=1.0)
        assert stats["dropped_count"] > 0
        assert stats["export_error_count"] > 0
        assert stats["jsonl_written_count"] == 25


def test_jsonl_thread_safety(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "concurrent.jsonl"
    exp = TelemetryExporter(events_jsonl=jsonl_path)

    def _emit(i: int) -> None:
        exp.emit_span(
            name="wsp.test",
            trace_id=new_trace_id(),
            span_id=new_span_id(),
            start_time_ns=time.time_ns(),
            attributes={"i": i},
            status_code=OTLP_STATUS_ERROR if i % 2 else OTLP_STATUS_OK,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_emit, range(80)))
    exp.close()

    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 80
    assert {r["i"] for r in rows} == set(range(80))


# ---------------------------------------------------------------------------
# Proxy instrumentation tests
# ---------------------------------------------------------------------------


def test_proxy_telemetry_chat_completions_sse_and_swap(tmp_path: Path) -> None:
    cart_v1 = _make_dummy_cartridge(tmp_path / "cart_v1", marker="v1")
    cart_v2 = _make_dummy_cartridge(tmp_path / "cart_v2", marker="v2")
    jsonl_path = tmp_path / "proxy_events.jsonl"
    resolver = CartridgeResolver(tmp_path / "cache")

    with _MockCollector() as collector, _TelemetryMockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base",
            backends=(BackendConfig(url=backend.url, max_loras=4),),
            routes={"coder": RouteSpec(name="coder", path=str(cart_v1))},
        )
        with CartridgeProxyServer(
            cfg,
            resolver,
            port=0,
            admin_port=0,
            events_jsonl=jsonl_path,
            otel_endpoint=collector.base_url,
            service_name="wsp-proxy-test",
        ) as srv:
            inbound_tid = new_trace_id()
            inbound_sid = new_span_id()
            inbound_tp = format_traceparent(inbound_tid, inbound_sid)

            # 1) Non-streaming chat completion with inbound traceparent + role header
            code, body, hdrs = _http_post_json(
                f"{srv.url}/chat/completions",
                {"model": "coder", "messages": [{"role": "user", "content": "hi"}]},
                headers={"traceparent": inbound_tp, "X-WSP-Role": "solver"},
            )
            assert code == 200
            assert hdrs["x-wsp-trace-id"] == inbound_tid
            assert backend.seen_traceparents[-1] is not None
            fwd_ctx = parse_traceparent(backend.seen_traceparents[-1])
            assert fwd_ctx is not None
            assert fwd_ctx.trace_id == inbound_tid
            assert fwd_ctx.span_id != inbound_sid
            assert body["choices"][0]["message"]["content"].startswith("ok:coder-")

            # 2) Non-streaming /v1/completions
            code, _, hdrs = _http_post_json(
                f"{srv.url}/completions",
                {"model": "mock-base", "prompt": "hi"},
            )
            assert code == 200
            assert len(hdrs["x-wsp-trace-id"]) == 32

            # 3) SSE streaming chat completion (usage + finish_reason without corrupting framing)
            code, raw_sse, hdrs = _http_post_raw(
                f"{srv.url}/chat/completions",
                {"model": "coder", "stream": True, "messages": [{"role": "user", "content": "stream"}]},
            )
            assert code == 200
            assert "text/event-stream" in hdrs["content-type"]
            assert len(hdrs["x-wsp-trace-id"]) == 32
            sse_text = raw_sse.decode("utf-8")
            assert sse_text.endswith("data: [DONE]\n\n")
            data_lines = [ln for ln in sse_text.splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
            assert len(data_lines) == 2
            assert json.loads(data_lines[0][6:])["choices"][0]["delta"]["content"] == "hel"
            assert json.loads(data_lines[1][6:])["choices"][0]["delta"]["content"] == "lo"

            # 4) Error paths: unknown route (404) and upstream 500
            code, _, hdrs = _http_post_json(
                f"{srv.url}/chat/completions",
                {"model": "does-not-exist", "messages": []},
            )
            assert code == 404
            assert len(hdrs["x-wsp-trace-id"]) == 32

            code, _, _ = _http_post_json(
                f"{srv.url}/chat/completions",
                {"model": "mock-base", "force_error": True, "messages": []},
            )
            assert code == 500

            # 5) Admin swap emits span and increments swap version
            code, swap_res, hdrs = _http_post_json(
                f"{srv.admin_url}/admin/swap",
                {"route": "coder", "path": str(cart_v2)},
            )
            assert code == 200
            assert swap_res["swapped"] is True
            assert len(hdrs["x-wsp-trace-id"]) == 32

            assert srv.telemetry.flush(timeout_s=5.0)

    events = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 6

    chat_ev, comp_ev, sse_ev, miss_ev, err_ev, swap_ev = events
    assert chat_ev["name"] == "wsp.chat.completions"
    assert chat_ev["trace_id"] == inbound_tid
    assert chat_ev["gen_ai.request.model"] == "coder"
    assert chat_ev["gen_ai.usage.input_tokens"] == 10
    assert chat_ev["gen_ai.usage.output_tokens"] == 6
    assert chat_ev["gen_ai.response.finish_reasons"] == ["stop"]
    assert chat_ev["wsp.cartridge"].startswith("coder-")
    assert chat_ev["wsp.role"] == "solver"
    assert chat_ev["wsp.swap_version"] == 0
    assert chat_ev["wsp.status_code"] == 200
    assert chat_ev["wsp.latency_s"] >= 0.0

    assert comp_ev["name"] == "wsp.completions"
    assert comp_ev["wsp.cartridge"] == "base"
    assert comp_ev["gen_ai.usage.input_tokens"] == 7
    assert comp_ev["gen_ai.usage.output_tokens"] == 5

    assert sse_ev["name"] == "wsp.chat.completions"
    assert sse_ev["gen_ai.usage.input_tokens"] == 11
    assert sse_ev["gen_ai.usage.output_tokens"] == 23
    assert sse_ev["gen_ai.response.finish_reasons"] == ["length"]

    assert miss_ev["wsp.status_code"] == 404
    assert miss_ev["wsp.error_class"] == "unknown_route"
    assert err_ev["wsp.status_code"] == 500
    assert err_ev["wsp.error_class"] == "upstream_http_500"

    assert swap_ev["name"] == "wsp.admin.swap"
    assert swap_ev["wsp.swapped"] is True
    assert swap_ev["wsp.swap_version"] == 1
    assert swap_ev["wsp.status_code"] == 200
    assert swap_ev["wsp.role"] == "admin"

    # Verify collector received spans via OTLP/HTTP JSON
    exported_total = sum(len(req[1]["resourceSpans"][0]["scopeSpans"][0]["spans"]) for req in collector.requests)
    assert exported_total == 6


# ---------------------------------------------------------------------------
# live_steward.py tests
# ---------------------------------------------------------------------------


def test_drift_detector_healthy_silence_and_trips() -> None:
    det = DriftDetector(
        warmup=8,
        truncation_threshold=1.5,
        score_delta_threshold=1.0,
        tokens_threshold=300.0,
        error_conc_threshold=1.5,
    )
    # Healthy stream stays completely silent.
    for i in range(60):
        ev = det.update(
            TurnObservation(
                trace_id=f"ok-{i}",
                completion_tokens=150.0,
                latency_s=0.4,
                score_delta=0.02,
                truncated=False,
                tokens_per_eval=150.0,
                error_class="",
            )
        )
        assert not ev.triggered

    # Surge in truncation trips truncation_rate.
    tripped = []
    for i in range(15):
        ev = det.update(
            TurnObservation(
                trace_id=f"trunc-{i}",
                completion_tokens=150.0,
                score_delta=0.02,
                truncated=True,
                tokens_per_eval=150.0,
            )
        )
        if ev.triggered:
            tripped.extend(ev.metrics)
            assert ev.trace_ids
    assert "truncation_rate" in tripped

    # Score drop trips score_delta.
    det.reset()
    for i in range(12):
        det.update(TurnObservation(trace_id=f"b-{i}", score_delta=0.1, tokens_per_eval=100.0))
    score_trips = [
        det.update(TurnObservation(trace_id=f"s-{i}", score_delta=-0.5, tokens_per_eval=100.0))
        for i in range(12)
    ]
    assert any("score_delta" in ev.metrics for ev in score_trips)

    # Token surge trips tokens_per_eval.
    det.reset()
    for i in range(12):
        det.update(TurnObservation(trace_id=f"tb-{i}", score_delta=0.0, tokens_per_eval=100.0))
    tok_trips = [
        det.update(TurnObservation(trace_id=f"tk-{i}", score_delta=0.0, tokens_per_eval=500.0))
        for i in range(12)
    ]
    assert any("tokens_per_eval" in ev.metrics for ev in tok_trips)

    # Error class concentration trips error_class_concentration.
    det.reset()
    for i in range(12):
        det.update(TurnObservation(trace_id=f"eb-{i}", error_class=""))
    err_trips = [
        det.update(TurnObservation(trace_id=f"er-{i}", error_class="slots_busy"))
        for i in range(20)
    ]
    assert any("error_class_concentration" in ev.metrics for ev in err_trips)
    hit = next(ev for ev in err_trips if "error_class_concentration" in ev.metrics)
    assert hit.details["error_class_concentration"]["dominant_error_class"] == "slots_busy"


def test_gmm_outlier_detector_graduation_and_zero_variance() -> None:
    rng = np.random.default_rng(7)
    gmm = GMMOutlierDetector(n_components=3, min_samples=50, z_threshold=3.5)

    for i in range(49):
        cluster = 0 if i % 2 == 0 else 1
        base = np.array([120.0, 0.35, 0.05, 0.2]) if cluster == 0 else np.array([260.0, 0.75, 0.12, 0.45])
        pt = base + rng.normal(0.0, [8.0, 0.03, 0.02, 0.03])
        res = gmm.observe(TurnObservation(str(i), float(pt[0]), float(pt[1]), float(pt[2]), float(pt[3])))
        assert not res.ready
        assert not res.is_outlier

    # 50th turn graduates the detector automatically.
    res50 = gmm.observe(TurnObservation("49", 122.0, 0.36, 0.05, 0.21))
    assert res50.ready
    assert not res50.is_outlier

    # Extreme 4D outlier is flagged.
    outlier = gmm.observe(TurnObservation("anom", 2500.0, 12.0, -1.5, 2.8))
    assert outlier.ready
    assert outlier.is_outlier
    assert outlier.log_likelihood is not None and outlier.threshold is not None
    assert outlier.log_likelihood < outlier.threshold

    # Degenerate zero-variance features never yield NaN/Inf/exceptions.
    deg = GMMOutlierDetector(n_components=2, min_samples=50)
    for i in range(50):
        r = deg.observe(TurnObservation(f"z-{i}", 100.0, 0.5, 0.0, 0.0))
    assert r.ready
    assert r.log_likelihood is not None and np.isfinite(r.log_likelihood)
    assert not r.is_outlier


def test_board_alert_client_silence_and_cooldown() -> None:
    now = [100.0]
    with _MockCollector() as board:
        client = BoardAlertClient(
            f"{board.base_url}/channels/telemetry/messages",
            cooldown_s=60.0,
            clock=lambda: now[0],
        )
        # Healthy runs produce zero HTTP requests.
        assert client.maybe_alert(triggered=False, summary="ok") is False
        assert len(board.requests) == 0

        # First trip posts with trace IDs.
        assert client.maybe_alert(triggered=True, summary="drift!", trace_ids=["t1", "t2", "t1"]) is True
        assert len(board.requests) == 1
        assert "t1,t2" in board.requests[0][1]["body"]

        # Suppressed during cooldown.
        now[0] += 30.0
        assert client.maybe_alert(triggered=True, summary="still drifting") is False
        assert len(board.requests) == 1
        assert client.suppressed_count == 1

        # Fires again after cooldown expires.
        now[0] += 35.0
        assert client.maybe_alert(triggered=True, summary="drift persisted", trace_ids=["t3"]) is True
        assert len(board.requests) == 2


def test_clamp_recipe_mutation_bounds() -> None:
    base = _make_sample_recipe()
    wild = base.model_copy(
        update={
            "global_alpha": 2.9,
            "donors": [
                base.donors[0].model_copy(
                    update={
                        "weight": 2.9,
                        "layer_profile": LayerProfileSpec(kind="ramp", start=0.0, end=2.5),
                    }
                )
            ],
        }
    )
    clamped = clamp_recipe_mutation(base, wild, MutationBounds(max_weight_step=0.2, max_alpha_step=0.15, max_ramp_step=0.1))
    assert clamped.global_alpha == pytest.approx(1.15)
    assert clamped.donors[0].weight == pytest.approx(1.0)
    prof = clamped.donors[0].layer_profile
    assert isinstance(prof, LayerProfileSpec)
    assert prof.start == pytest.approx(0.4)
    assert prof.end == pytest.approx(1.1)


def test_live_steward_accept_reject_and_rollback(tmp_path: Path) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")
    swaps: list[tuple[str, Path]] = []

    def _compile_stub(recipe: RecipeSpec, out_dir: Path) -> Path:
        return _make_dummy_cartridge(out_dir, marker=f"w={recipe.donors[0].weight}")

    def _swap_stub(route: str, path: Path) -> dict[str, Any]:
        swaps.append((route, path))
        return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}

    # 1) Reject: canary does not beat baseline -> NO swap, JSON report persisted.
    steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        swap_fn=_swap_stub,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.70, candidate_score=0.68, guardrails_passed=True),
    )
    d_rej = steward.step({"metrics": ["score_delta"], "trace_ids": ["t-rej"]})
    assert d_rej.decision == "rejected"
    assert swaps == []
    assert json.loads(d_rej.report_path.read_text(encoding="utf-8"))["decision"] == "rejected"
    assert steward.version == 1

    # 2) Accept: canary beats baseline with explicit guardrails_passed=True -> swaps to v2.
    steward.canary_fn = lambda _b, _c, _p: CanaryResult(baseline_score=0.70, candidate_score=0.78, guardrails_passed=True)
    d_acc = steward.step({"metrics": ["score_delta"], "trace_ids": ["t-acc"]})
    assert d_acc.decision == "accepted"
    assert len(swaps) == 1
    assert steward.version == 2
    assert json.loads(d_acc.report_path.read_text(encoding="utf-8"))["decision"] == "accepted"
    v2_path = swaps[0][1]

    # 3) Failed post-swap smoke -> automatic rollback to v2 (previous accepted).
    steward.smoke_fn = lambda _route: False
    d_rb = steward.step({"metrics": ["truncation_rate"], "trace_ids": ["t-rb"]})
    assert d_rb.decision == "rolled_back"
    assert d_rb.reason == "post_swap_smoke_failed"
    assert d_rb.rollback_ok is True
    assert len(swaps) == 3
    assert swaps[-1][1] == v2_path
    assert steward.version == 2

    # 4) Swap exception -> attempts rollback to previous accepted path.
    calls = {"n": 0}

    def _flaky_swap(route: str, path: Path) -> dict[str, Any]:
        calls["n"] += 1
        swaps.append((route, path))
        if calls["n"] == 1:
            raise RuntimeError("proxy unavailable")
        return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}

    steward.swap_fn = _flaky_swap
    steward.smoke_fn = None
    d_err = steward.step({"metrics": ["score_delta"]})
    assert d_err.decision == "rolled_back"
    assert d_err.reason == "swap_failed"
    assert d_err.rollback_ok is True
    assert swaps[-1][1] == v2_path


def test_canary_fail_closed_and_missing_baseline(tmp_path: Path) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")
    swaps: list[tuple[str, Path]] = []

    def _compile_stub(recipe: RecipeSpec, out_dir: Path) -> Path:
        return _make_dummy_cartridge(out_dir, marker=f"w={recipe.donors[0].weight}")

    def _swap_stub(route: str, path: Path) -> dict[str, Any]:
        swaps.append((route, path))
        return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}

    # Absent baseline blocks promotion without calling swap.
    no_base = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_nb",
        current_cartridge_path=None,
        compile_fn=_compile_stub,
        swap_fn=_swap_stub,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.9, guardrails_passed=True),
    )
    d_nb = no_base.step({"metrics": ["score_delta"]})
    assert d_nb.decision == "rejected"
    assert d_nb.reason == "missing_baseline_cartridge"
    assert swaps == []

    # CanaryResult defaults guardrails_passed to False (fail-closed).
    assert CanaryResult(baseline_score=0.5, candidate_score=0.9).accepted is False
    assert CanaryResult(baseline_score=0.5, candidate_score=float("nan"), guardrails_passed=True).accepted is False
    assert CanaryResult(baseline_score=float("inf"), candidate_score=0.9, guardrails_passed=True).accepted is False

    # Malformed dict canary results all fail closed with zero swap.
    bad_payloads: list[Any] = [
        {"baseline_score": 0.5, "candidate_score": 0.9},  # missing guardrails_passed
        {"baseline_score": 0.5, "candidate_score": 0.9, "guardrails_passed": "false"},
        {"baseline_score": 0.5, "candidate_score": 0.9, "guardrails_passed": True, "passed": "true"},
        {"baseline_score": 0.5, "candidate_score": float("nan"), "guardrails_passed": True},
        {"baseline_score": False, "candidate_score": 0.9, "guardrails_passed": True},
        "not-a-dict",
    ]
    steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_bad",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        swap_fn=_swap_stub,
        canary_fn=lambda _b, _c, _p: bad_payloads[0],
    )
    for bad in bad_payloads:
        steward.canary_fn = lambda _b, _c, _p, _v=bad: _v
        dec = steward.step({"metrics": ["score_delta"]})
        assert dec.decision == "rejected"
        assert dec.reason == "canary_exception"
    assert swaps == []


def test_rollback_failure_suspends_and_negative_swap_ack(tmp_path: Path) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")
    swaps: list[Path] = []

    def _compile_stub(recipe: RecipeSpec, out_dir: Path) -> Path:
        return _make_dummy_cartridge(out_dir, marker=f"w={recipe.donors[0].weight}")

    # Negative swap acknowledgment triggers rollback path.
    neg_calls = {"n": 0}

    def _neg_swap(route: str, path: Path) -> dict[str, Any]:
        neg_calls["n"] += 1
        swaps.append(path)
        if neg_calls["n"] == 1:
            return {"swapped": False, "route": route, "error": "backend rejected"}
        return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}

    steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_neg",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        swap_fn=_neg_swap,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    d_neg = steward.step({"metrics": ["score_delta"]})
    assert d_neg.decision == "rolled_back"
    assert d_neg.reason == "swap_failed"
    assert d_neg.rollback_ok is True
    assert swaps[-1] == v1_dir

    # Malformed / fail-open swap acknowledgments all fail closed (never promote).
    bad_acks: list[Any] = [
        {},
        {"swapped": "false", "route": "coder"},
        {"swapped": True, "route": "coder", "ok": 0},
        {"swapped": True, "route": "other-route", "new_lora": "coder-x"},
        {"swapped": True, "route": "coder"},  # missing new_lora
        {"swapped": True, "route": "coder", "new_lora": "coder-wrong"},  # mismatched new_lora
    ]
    for bad_ack in bad_acks:
        seq = {"n": 0}

        def _bad_then_ok(route: str, path: Path, _ack: Any = bad_ack, _s: dict[str, int] = seq) -> dict[str, Any]:
            _s["n"] += 1
            if _s["n"] == 1:
                return _ack
            return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}

        steward.swap_fn = _bad_then_ok
        dec = steward.step({"metrics": ["score_delta"]})
        assert dec.decision == "rolled_back"
        assert dec.rollback_ok is True
        assert steward.suspended is False

    # Cold-start promotion with unknown baseline identity rejects BEFORE swapping.
    unknown_dir = tmp_path / "unknown_empty_dir"
    unknown_dir.mkdir()
    cold_swaps: list[Path] = []
    cold_steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_cold",
        current_cartridge_path=unknown_dir,
        compile_fn=_compile_stub,
        swap_fn=lambda rt, p: (cold_swaps.append(p), {"swapped": True, "route": rt, "new_lora": _expected_lora(rt, p)})[1],
        smoke_fn=lambda _rt: False,
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    d_cold = cold_steward.step({"metrics": ["truncation_rate"]})
    assert d_cold.decision == "rejected"
    assert d_cold.reason == "missing_baseline_identity"
    assert cold_swaps == []

    # Candidate with unverifiable identity rejects BEFORE swapping; validator rejects None expected_lora_name.
    def _compile_empty(_recipe: RecipeSpec, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    unverif_swaps: list[Path] = []
    unverif_steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_unverif",
        current_cartridge_path=v1_dir,
        compile_fn=_compile_empty,
        swap_fn=lambda rt, p: (unverif_swaps.append(p), {"swapped": True, "route": rt, "new_lora": "unrelated"})[1],
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    d_unverif = unverif_steward.step({"metrics": ["score_delta"]})
    assert d_unverif.decision == "rejected"
    assert d_unverif.reason == "unverifiable_candidate_identity"
    assert unverif_swaps == []
    with pytest.raises(RuntimeError, match="expected lora_name"):
        LiveRecipeSteward._validate_swap_response(
            {"swapped": True, "route": "coder", "new_lora": "unrelated"},
            expected_route="coder",
            expected_lora_name=None,
            require_lora_name=True,
        )

    # Deleted baseline weights or modified baseline contents after init reject with zero swaps.
    tamper_dir = _make_dummy_cartridge(tmp_path / "tamper_base", marker="v1")
    tamper_swaps: list[Path] = []
    tamper_steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=tmp_path / "reports_tamper",
        current_cartridge_path=tamper_dir,
        compile_fn=_compile_stub,
        swap_fn=lambda rt, p: (tamper_swaps.append(p), {"swapped": True, "route": rt, "new_lora": _expected_lora(rt, p)})[1],
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    # 1) Modified baseline config/weights -> hash mismatch.
    (tamper_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4, "marker": "tampered"}), encoding="utf-8")
    d_mod = tamper_steward.step({"metrics": ["score_delta"]})
    assert d_mod.decision == "rejected"
    assert d_mod.reason == "baseline_identity_mismatch"
    assert tamper_swaps == []
    # 2) Deleted baseline safetensors -> missing file rejected before swap.
    (tamper_dir / "adapter_model.safetensors").unlink()
    d_del = tamper_steward.step({"metrics": ["score_delta"]})
    assert d_del.decision == "rejected"
    assert d_del.reason == "baseline_identity_mismatch"
    assert tamper_swaps == []

    # Reconciling to a different path without explicit lora_name updates identity (never stays stale).
    v1_alt = _make_dummy_cartridge(tmp_path / "v1_alt", marker="alt")
    v1_alt_lora = _expected_lora("coder", v1_alt)
    steward.reconcile(cartridge_path=v1_alt)
    assert steward._current_lora_name == v1_alt_lora

    # Idempotent rollback matching real wsp proxy response schema does NOT suspend steward.
    idem_calls = {"n": 0}

    def _idem_rb(route: str, path: Path) -> dict[str, Any]:
        idem_calls["n"] += 1
        if idem_calls["n"] == 1:
            return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}
        assert path == v1_alt
        return {"swapped": False, "reason": "unchanged", "route": route, "lora_name": v1_alt_lora}

    steward.swap_fn = _idem_rb
    steward.smoke_fn = lambda _rt: False
    d_idem = steward.step({"metrics": ["truncation_rate"]})
    assert d_idem.decision == "rolled_back"
    assert d_idem.rollback_ok is True
    assert steward.suspended is False

    # Unchanged rollback reporting the WRONG baseline lora_name fails rollback and suspends.
    wrong_calls = {"n": 0}

    def _wrong_rb(rt: str, p: Path) -> dict[str, Any]:
        wrong_calls["n"] += 1
        if wrong_calls["n"] == 1:
            return {"swapped": True, "route": rt, "new_lora": _expected_lora(rt, p)}
        return {"swapped": False, "reason": "unchanged", "route": rt, "lora_name": "coder-wrong"}

    steward.swap_fn = _wrong_rb
    d_wrong_rb = steward.step({"metrics": ["truncation_rate"]})
    assert d_wrong_rb.decision == "rollback_failed"
    assert d_wrong_rb.rollback_ok is False
    assert steward.suspended is True

    # Reset for next assertion: failed smoke + failed rollback exception -> rollback_failed & suspended.
    steward.reconcile(cartridge_path=v1_dir)

    def _smoke_then_fail_rb(route: str, path: Path) -> dict[str, Any]:
        if path == v1_dir:
            raise RuntimeError("rollback unreachable")
        return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}

    steward.swap_fn = _smoke_then_fail_rb
    steward.smoke_fn = lambda _rt: False
    d_rf = steward.step({"metrics": ["truncation_rate"]})
    assert d_rf.decision == "rollback_failed"
    assert d_rf.rollback_ok is False
    assert steward.suspended is True

    # Subsequent step refuses to promote while suspended.
    d_susp = steward.step({"metrics": ["score_delta"]})
    assert d_susp.decision == "suspended"

    # Reconcile clears suspension and allows promotion again.
    steward.reconcile(cartridge_path=v1_dir)
    assert steward.suspended is False
    steward.swap_fn = lambda rt, p: {"swapped": True, "route": rt, "new_lora": _expected_lora(rt, p)}
    steward.smoke_fn = lambda _rt: True
    d_ok = steward.step({"metrics": ["score_delta"]})
    assert d_ok.decision == "accepted"


def test_live_steward_http_proposer_and_watcher_tail(tmp_path: Path) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")
    proposed_yaml = (
        "schema_version: wsp-recipe/v1\n"
        "slug: test/demo-r4\n"
        "title: Demo recipe\n"
        "description: Unit test recipe\n"
        "base_model:\n  model_id: mock/base\n  num_layers: 4\n"
        "max_rank: 4\n"
        "global_alpha: 1.0\n"
        "donors:\n"
        "  - name: donor-a\n    model_id: mock/donor-a\n    weight: 1.9\n"
        "    band_weights:\n      '0:4': 1.0\n"
    )
    mock_resp = {"choices": [{"message": {"content": proposed_yaml}}]}
    jsonl_path = tmp_path / "events.jsonl"
    swaps: list[Path] = []
    with _MockCollector(response_body=mock_resp) as llm:
        steward = LiveRecipeSteward(
            base_recipe=base,
            proxy_admin_url="http://127.0.0.1:8082",
            route_name="coder",
            report_dir=tmp_path / "reports",
            current_cartridge_path=v1_dir,
            proposer_url=f"{llm.base_url}/v1",
            proposer_model="local-proposer",
            compile_fn=lambda r, d: _make_dummy_cartridge(d, marker=str(r.donors[0].weight)),
            swap_fn=lambda rt, p: (swaps.append(p), {"swapped": True, "route": rt, "new_lora": _expected_lora(rt, p)})[1],
            canary_fn=lambda _b, cand, _p: CanaryResult(
                baseline_score=0.5,
                candidate_score=0.6,
                guardrails_passed=True,
                details={"proposed_weight": cand.donors[0].weight},
            ),
        )
        watcher = TelemetryWatcher(
            drift_detector=DriftDetector(warmup=4, truncation_threshold=1.0),
            steward=steward,
        )
        lines = []
        for i in range(4):
            lines.append(
                json.dumps(
                    {
                        "name": "wsp.chat.completions",
                        "gen_ai.request.model": "coder",
                        "trace_id": f"ok-{i}",
                        "gen_ai.response.finish_reasons": ["stop"],
                    }
                )
            )
        for i in range(6):
            lines.append(
                json.dumps(
                    {
                        "name": "wsp.chat.completions",
                        "gen_ai.request.model": "coder",
                        "trace_id": f"tr-{i}",
                        "gen_ai.response.finish_reasons": ["length"],
                    }
                )
            )
        lines.append(json.dumps({"name": "wsp.admin.swap", "trace_id": "sw-1"}))
        jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        results = watcher.poll_jsonl(jsonl_path)
        assert len(results) == 10  # swap event ignored
        decisions = [d for _, _, d in results if d is not None]
        assert len(decisions) >= 1
        assert decisions[0].decision == "accepted"
        # Proposer asked for weight=1.9, clamped to 0.8 + 0.25 = 1.05.
        assert decisions[0].canary["details"]["proposed_weight"] == pytest.approx(1.05)
        assert len(swaps) >= 1
        assert len(llm.requests) >= 1


def test_watcher_route_isolation_and_stationary_false_positives(tmp_path: Path) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")
    swaps_b: list[Path] = []
    steward_b = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="route-b",
        report_dir=tmp_path / "reports_b",
        current_cartridge_path=v1_dir,
        compile_fn=lambda r, d: _make_dummy_cartridge(d, marker=str(r.donors[0].weight)),
        swap_fn=lambda rt, p: (swaps_b.append(p), {"swapped": True, "route": rt, "new_lora": _expected_lora(rt, p)})[1],
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.5, candidate_score=0.8, guardrails_passed=True),
    )
    watcher_b = TelemetryWatcher(
        drift_detector=DriftDetector(warmup=5, truncation_threshold=1.0, error_conc_threshold=1.0),
        steward=steward_b,
    )

    rng = np.random.default_rng(123)
    jsonl_path = tmp_path / "interleaved.jsonl"
    lines: list[str] = []
    # Interleave failing route-a turns with healthy stationary route-b turns.
    for i in range(60):
        lines.append(
            json.dumps(
                {
                    "name": "wsp.chat.completions",
                    "gen_ai.request.model": "route-a",
                    "trace_id": f"a-{i}",
                    "gen_ai.response.finish_reasons": ["length"],
                    "wsp.error_class": "upstream_http_500",
                    "gen_ai.usage.output_tokens": 2000,
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "name": "wsp.chat.completions",
                    "gen_ai.request.model": "route-b",
                    "trace_id": f"b-{i}",
                    "gen_ai.response.finish_reasons": ["stop"],
                    "gen_ai.usage.output_tokens": int(150 + rng.normal(0.0, 10.0)),
                    "wsp.latency_s": float(max(0.1, 0.4 + rng.normal(0.0, 0.03))),
                }
            )
        )
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    results = watcher_b.poll_jsonl(jsonl_path)
    assert len(results) == 60  # only route-b events processed
    assert all(dec is None for _, _, dec in results)
    assert all(not d.triggered for d, _, _ in results)
    assert swaps_b == []

    # Explicit mismatched watcher/steward route_name must fail at construction.
    with pytest.raises(ValueError, match="does not match steward.route_name"):
        TelemetryWatcher(route_name="route-a", steward=steward_b)


def test_gmm_stationary_fpr_and_sensitivity() -> None:
    """Four-seed, 4,000-draw held-out stationary FPR check with active & constant-dim anomalies."""
    total_fp = 0
    total_draws = 0
    for seed in (123, 7, 42, 99):
        rng = np.random.default_rng(seed)
        gmm = GMMOutlierDetector()
        for i in range(50):
            toks = int(150 + rng.normal(0.0, 10.0))
            lat = float(max(0.1, 0.4 + rng.normal(0.0, 0.03)))
            gmm.observe(TurnObservation(f"fit-{i}", toks, lat, 0.0, 0.0))
        assert gmm.ready
        for i in range(1000):
            toks = int(150 + rng.normal(0.0, 10.0))
            lat = float(max(0.1, 0.4 + rng.normal(0.0, 0.03)))
            res = gmm.score(TurnObservation(f"eval-{i}", toks, lat, 0.0, 0.0))
            total_draws += 1
            if res.is_outlier:
                total_fp += 1
        active_anom = gmm.score(TurnObservation("anom-active", 250.0, 0.8, 0.0, 0.0))
        const_anom = gmm.score(TurnObservation("anom-const", 150.0, 0.4, -0.5, 0.0))
        assert active_anom.is_outlier
        assert const_anom.is_outlier

    assert total_draws == 4000
    assert (total_fp / total_draws) <= 0.01


def test_live_steward_resumes_step_seq_from_existing_reports(tmp_path: Path) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")
    report_dir = tmp_path / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    r1 = report_dir / "canary-0001-rejected.json"
    r3 = report_dir / "canary-0003-accepted.json"
    r1.write_text('{"decision": "rejected", "sentinel": 1}\n', encoding="utf-8")
    r3.write_text('{"decision": "accepted", "sentinel": 3}\n', encoding="utf-8")
    # Non-matching, temp, and directory entries must be ignored safely.
    (report_dir / ".canary-0099-accepted.json.tmp").write_text("{}", encoding="utf-8")
    (report_dir / "notes.json").write_text("{}", encoding="utf-8")
    (report_dir / "canary-0050-dir.json").mkdir()

    def _compile_stub(recipe: RecipeSpec, out_dir: Path) -> Path:
        return _make_dummy_cartridge(out_dir, marker=f"w={recipe.donors[0].weight}")

    steward = LiveRecipeSteward(
        base_recipe=base,
        proxy_admin_url="http://127.0.0.1:8082",
        route_name="coder",
        report_dir=report_dir,
        current_cartridge_path=v1_dir,
        compile_fn=_compile_stub,
        swap_fn=lambda rt, p: {"swapped": True, "route": rt, "new_lora": _expected_lora(rt, p)},
        canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.7, candidate_score=0.6, guardrails_passed=True),
    )
    dec = steward.step({"metrics": ["score_delta"]})
    assert dec.report_path.name == "canary-0004-rejected.json"
    assert json.loads(r1.read_text(encoding="utf-8"))["sentinel"] == 1
    assert json.loads(r3.read_text(encoding="utf-8"))["sentinel"] == 3


def test_live_steward_initial_step_seq_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _make_sample_recipe()
    v1_dir = _make_dummy_cartridge(tmp_path / "v1", marker="v1")

    def _compile_stub(recipe: RecipeSpec, out_dir: Path) -> Path:
        return _make_dummy_cartridge(out_dir, marker=f"w={recipe.donors[0].weight}")

    def _make_steward(report_dir: Path, initial_step_seq: Any = None) -> LiveRecipeSteward:
        return LiveRecipeSteward(
            base_recipe=base,
            proxy_admin_url="http://127.0.0.1:8082",
            route_name="coder",
            report_dir=report_dir,
            current_cartridge_path=v1_dir,
            compile_fn=_compile_stub,
            swap_fn=lambda rt, p: {"swapped": True, "route": rt, "new_lora": _expected_lora(rt, p)},
            canary_fn=lambda _b, _c, _p: CanaryResult(baseline_score=0.7, candidate_score=0.6, guardrails_passed=True),
            initial_step_seq=initial_step_seq,
        )

    # Empty directory with explicit initial_step_seq=10 -> next report is canary-0011-*.json.
    empty_dir = tmp_path / "reports_empty"
    steward_empty = _make_steward(empty_dir, initial_step_seq=10)
    assert steward_empty.step({"metrics": ["score_delta"]}).report_path.name == "canary-0011-rejected.json"

    # Existing files higher than initial_step_seq -> max(scanned, initial_step_seq) wins.
    higher_dir = tmp_path / "reports_higher"
    higher_dir.mkdir(parents=True, exist_ok=True)
    (higher_dir / "canary-0025-accepted.json").write_text("{}", encoding="utf-8")
    steward_higher = _make_steward(higher_dir, initial_step_seq=10)
    assert steward_higher.step({"metrics": ["score_delta"]}).report_path.name == "canary-0026-rejected.json"

    # Explicit initial_step_seq higher than existing files -> max(scanned, initial_step_seq) wins.
    lower_dir = tmp_path / "reports_lower"
    lower_dir.mkdir(parents=True, exist_ok=True)
    (lower_dir / "canary-0010-accepted.json").write_text("{}", encoding="utf-8")
    steward_lower = _make_steward(lower_dir, initial_step_seq=25)
    assert steward_lower.step({"metrics": ["score_delta"]}).report_path.name == "canary-0026-rejected.json"

    # Scan failures fail closed during __init__ and never overwrite historical reports.
    scan_fail_dir = tmp_path / "reports_scan_fail"
    scan_fail_dir.mkdir(parents=True, exist_ok=True)
    hist_report = scan_fail_dir / "canary-0001-rejected.json"
    hist_report.write_text('{"decision": "rejected", "sentinel": 1}\n', encoding="utf-8")

    real_iterdir = Path.iterdir
    real_stat = Path.stat

    def _fail_iterdir(self: Path):
        if self == scan_fail_dir:
            raise PermissionError("simulated iterdir failure")
        return real_iterdir(self)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "iterdir", _fail_iterdir)
        with pytest.raises(PermissionError, match="iterdir"):
            _make_steward(scan_fail_dir)
    assert json.loads(hist_report.read_text(encoding="utf-8"))["sentinel"] == 1

    for exc_cls, msg in (
        (PermissionError, "simulated stat permission failure"),
        (FileNotFoundError, "simulated stat enoent failure"),
    ):
        def _fail_stat(self: Path, *args: Any, _exc: type[OSError] = exc_cls, _msg: str = msg, **kwargs: Any):
            if self == hist_report:
                raise _exc(_msg)
            return real_stat(self, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "stat", _fail_stat)
            with pytest.raises(exc_cls, match=msg):
                _make_steward(scan_fail_dir)
        assert json.loads(hist_report.read_text(encoding="utf-8"))["sentinel"] == 1

    # Invalid initial_step_seq values raise ValueError.
    for bad in (-1, True, False, 1.5, "10"):
        with pytest.raises(ValueError, match="initial_step_seq"):
            _make_steward(tmp_path / "reports_invalid", initial_step_seq=bad)


def test_telemetry_watcher_defaults_without_gmm_and_supports_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    # Default watcher must not construct GMM or import numpy.
    monkeypatch.setitem(sys.modules, "numpy", None)
    watcher = TelemetryWatcher(route_name="role/coding")
    assert watcher.gmm is None
    drift_ev, gmm_res, decision = watcher.ingest_event(
        {"gen_ai.request.model": "role/coding", "gen_ai.usage.output_tokens": 120}
    )
    assert drift_ev.triggered is False
    assert gmm_res.ready is False
    assert gmm_res.is_outlier is False
    assert decision is None

    # Opt-in enable_gmm=True constructs GMMOutlierDetector (requires numpy).
    with pytest.raises(ImportError, match="drift"):
        TelemetryWatcher(route_name="role/coding", enable_gmm=True)

    monkeypatch.undo()
    watcher_gmm = TelemetryWatcher(route_name="role/coding", enable_gmm=True)
    assert isinstance(watcher_gmm.gmm, GMMOutlierDetector)


def test_live_steward_from_ensemble_policies_and_canary_gate_fields(tmp_path: Path) -> None:
    from wsp_workbench.serving.ensemble import (
        CanaryGateSpec,
        EnsembleRoleSpec,
        EnsembleSpec,
        LevelABoundsSpec,
        LevelBConfigSpec,
        RoleAdaptationSpec,
    )
    from wsp_workbench.serving.proxy import RouteFrozenError

    base_recipe = _make_sample_recipe("test/base-r4")
    base_dir = _make_dummy_cartridge(tmp_path / "base_cart", marker="v1")
    ens = EnsembleSpec(
        name="steward-squad",
        base_model=BaseModelSpec(model_id="mock/base", arch="qwen3", num_layers=4),
        roles={
            "frozen_role": EnsembleRoleSpec(
                adapter_id="hf://org/frozen",
                summary="f",
                use_for=["plan"],
                avoid_for=["code"],
                budget_share=0.3,
                adaptation=RoleAdaptationSpec(mode="frozen"),
            ),
            "level_b_only": EnsembleRoleSpec(
                adapter_id="hf://org/lb",
                summary="lb",
                use_for=["tune"],
                avoid_for=["plan"],
                budget_share=0.3,
                adaptation=RoleAdaptationSpec(
                    mode="mutable",
                    level_b=LevelBConfigSpec(enabled=True),
                    canary=CanaryGateSpec(suite_ref="suite-v1"),
                ),
            ),
            "coding": EnsembleRoleSpec(
                adapter_id="hf://org/coding",
                summary="c",
                use_for=["code"],
                avoid_for=["plan"],
                budget_share=0.4,
                adaptation=RoleAdaptationSpec(
                    mode="mutable",
                    level_a=LevelABoundsSpec(
                        enabled=True,
                        weight_min=0.2,
                        weight_max=1.5,
                        max_weight_step=0.1,
                        alpha_min=0.5,
                        alpha_max=1.5,
                        max_alpha_step=0.1,
                    ),
                    canary=CanaryGateSpec(
                        suite_ref="suite-coding-v1",
                        max_truncations=1,
                        min_pass_rate=0.75,
                        min_abstention_rate=0.5,
                        require_strict_win=True,
                    ),
                ),
            ),
        },
    )

    dummy_canary = lambda b, c, d: CanaryResult(0.5, 0.7, True)  # noqa: E731

    # Unknown role, frozen role, and Level-B-only role must all fail closed.
    with pytest.raises(ValueError, match="not declared"):
        LiveRecipeSteward.from_ensemble(
            ens, "missing", proxy_admin_url="http://127.0.0.1:9", report_dir=tmp_path / "r1",
            canary_fn=dummy_canary, base_recipe=base_recipe,
        )
    with pytest.raises(RouteFrozenError, match="frozen"):
        LiveRecipeSteward.from_ensemble(
            ens, "frozen_role", proxy_admin_url="http://127.0.0.1:9", report_dir=tmp_path / "r2",
            canary_fn=dummy_canary, base_recipe=base_recipe,
        )
    with pytest.raises(ValueError, match="Level-B-only"):
        LiveRecipeSteward.from_ensemble(
            ens, "level_b_only", proxy_admin_url="http://127.0.0.1:9", report_dir=tmp_path / "r3",
            canary_fn=dummy_canary, base_recipe=base_recipe,
        )

    # URI role without explicit base_recipe fails closed.
    with pytest.raises(ValueError, match="explicit base_recipe"):
        LiveRecipeSteward.from_ensemble(
            ens, "coding", proxy_admin_url="http://127.0.0.1:9", report_dir=tmp_path / "r4",
            canary_fn=dummy_canary,
        )

    # Incompatible incumbent weight or global_alpha outside declared bounds MUST fail closed.
    bad_weight_ens = ens.model_copy(
        update={
            "roles": {
                **ens.roles,
                "coding": ens.roles["coding"].model_copy(
                    update={
                        "adaptation": RoleAdaptationSpec(
                            mode="mutable",
                            level_a=LevelABoundsSpec(
                                enabled=True, weight_min=0.0, weight_max=0.5, max_weight_step=0.1
                            ),
                            canary=CanaryGateSpec(suite_ref="s-bad-w"),
                        )
                    }
                ),
            }
        }
    )
    with pytest.raises(ValueError, match="outside mutation bounds"):
        LiveRecipeSteward.from_ensemble(
            bad_weight_ens, "coding", proxy_admin_url="http://127.0.0.1:9",
            report_dir=tmp_path / "r_bad_w", canary_fn=dummy_canary, base_recipe=base_recipe,
        )
    bad_alpha_ens = ens.model_copy(
        update={
            "roles": {
                **ens.roles,
                "coding": ens.roles["coding"].model_copy(
                    update={
                        "adaptation": RoleAdaptationSpec(
                            mode="mutable",
                            level_a=LevelABoundsSpec(
                                enabled=True, alpha_min=0.1, alpha_max=0.5, max_alpha_step=0.1
                            ),
                            canary=CanaryGateSpec(suite_ref="s-bad-a"),
                        )
                    }
                ),
            }
        }
    )
    with pytest.raises(ValueError, match="global_alpha"):
        LiveRecipeSteward.from_ensemble(
            bad_alpha_ens, "coding", proxy_admin_url="http://127.0.0.1:9",
            report_dir=tmp_path / "r_bad_a", canary_fn=dummy_canary, base_recipe=base_recipe,
        )

    # Verify every CanaryGateSpec field actually gates promotion (incl. missing/malformed truncation) + suite_ref recorded.
    cand_dir = _make_dummy_cartridge(tmp_path / "cand_cart", marker="v2")
    outcomes: list[CanaryResult] = [
        CanaryResult(0.5, 0.8, True, details={"pass_rate": 0.9, "abstention_rate": 0.8}),  # missing truncations
        CanaryResult(0.5, 0.8, True, details={"truncations": 0.9, "pass_rate": 0.9, "abstention_rate": 0.8}),  # float
        CanaryResult(0.5, 0.8, True, details={"truncations": float("nan"), "pass_rate": 0.9, "abstention_rate": 0.8}),  # NaN
        CanaryResult(0.5, 0.8, True, details={"truncations": 2, "pass_rate": 0.9, "abstention_rate": 0.8}),
        CanaryResult(0.5, 0.8, True, details={"truncations": 0, "pass_rate": 0.6, "abstention_rate": 0.8}),
        CanaryResult(0.5, 0.8, True, details={"truncations": 0, "pass_rate": 0.9, "abstention_rate": 0.2}),
        CanaryResult(0.5, 0.5, True, details={"truncations": 0, "pass_rate": 0.9, "abstention_rate": 0.8}),
        CanaryResult(0.5, 0.8, True, details={"truncations": 0, "pass_rate": 0.9, "abstention_rate": 0.8}),
    ]
    idx = {"i": 0}
    swaps: list[tuple[str, Path]] = []

    def _seq_canary(b: RecipeSpec, c: RecipeSpec, d: Path) -> CanaryResult:
        del b, c, d
        res = outcomes[idx["i"]]
        idx["i"] += 1
        return res

    def _fake_swap(route: str, path: Path) -> dict[str, Any]:
        swaps.append((route, path))
        return {"swapped": True, "route": route, "new_lora": _expected_lora(route, path)}

    steward = LiveRecipeSteward.from_ensemble(
        ens,
        "coding",
        proxy_admin_url="http://127.0.0.1:9",
        report_dir=tmp_path / "r_ok",
        canary_fn=_seq_canary,
        base_recipe=base_recipe,
        current_cartridge_path=base_dir,
        compile_fn=lambda r, out: cand_dir,
        swap_fn=_fake_swap,
        propose_fn=lambda r, t: r.model_copy(
            update={"donors": [r.donors[0].model_copy(update={"weight": 1.9})]}
        ),
    )
    assert steward.bounds.max_weight_step == 0.1
    assert steward.bounds.weight_max == 1.5

    ds = [steward.step({"metrics": ["score_delta"]}) for _ in range(8)]
    assert [(d.decision, d.reason) for d in ds] == [
        ("rejected", "canary_truncation_evidence_missing"),
        ("rejected", "canary_truncation_evidence_invalid"),
        ("rejected", "canary_truncation_evidence_invalid"),
        ("rejected", "canary_truncation_limit_exceeded"),
        ("rejected", "canary_pass_rate_below_minimum"),
        ("rejected", "canary_abstention_rate_below_minimum"),
        ("rejected", "canary_did_not_beat_baseline"),
        ("accepted", "canary_passed"),
    ]
    assert ds[-1].canary["suite_ref"] == "suite-coding-v1"
    assert len(swaps) == 1
    assert swaps[0][0] == "role/coding"
    assert steward.current_recipe.donors[0].weight == pytest.approx(0.9)  # clamped from 1.9 -> 0.8 + 0.1
