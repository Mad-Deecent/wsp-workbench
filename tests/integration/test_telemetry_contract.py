"""Cross-package wire contract tests for W3C traceparent, OTLP, and JSONL between wsp_evolve and evoswarm."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from evoswarm.proxy import HostLLMProxy
from evoswarm.telemetry import SpanRecord as EsSpanRecord
from evoswarm.telemetry import TelemetryEmitter
from evoswarm.telemetry import format_traceparent as es_format
from evoswarm.telemetry import parse_traceparent as es_parse
from wsp_evolve.telemetry import SpanRecord as WspSpanRecord
from wsp_evolve.telemetry import TelemetryExporter
from wsp_evolve.telemetry import format_traceparent as wsp_format
from wsp_evolve.telemetry import parse_traceparent as wsp_parse

TRACE_ID = "0123456789abcdef0123456789abcdef"
PARENT_SPAN_ID = "fedcba9876543210"
CHILD_SPAN_ID = "0123456789abcdef"

VALID_TRACEPARENT_FIXTURES: list[tuple[str, tuple[str, str, str]]] = [
    (f"00-{TRACE_ID}-{CHILD_SPAN_ID}-01", (TRACE_ID, CHILD_SPAN_ID, "01")),
    (f"00-{TRACE_ID}-{CHILD_SPAN_ID}-00", (TRACE_ID, CHILD_SPAN_ID, "00")),
    (f"01-{TRACE_ID}-{CHILD_SPAN_ID}-01-extra", (TRACE_ID, CHILD_SPAN_ID, "01")),
    (f"01-{TRACE_ID}-{CHILD_SPAN_ID}-00-extra", (TRACE_ID, CHILD_SPAN_ID, "00")),
    (f"02-{TRACE_ID}-{CHILD_SPAN_ID}-01-a-b", (TRACE_ID, CHILD_SPAN_ID, "01")),
    (f"00-{TRACE_ID.upper()}-{CHILD_SPAN_ID.upper()}-01", (TRACE_ID, CHILD_SPAN_ID, "01")),
]

INVALID_TRACEPARENT_FIXTURES: list[str | None] = [
    "",
    None,
    "not-a-header",
    f"00-{TRACE_ID}-{CHILD_SPAN_ID}-01-extra",
    f"00-{TRACE_ID}-{CHILD_SPAN_ID}-01-",
    f"01-{TRACE_ID}-{CHILD_SPAN_ID}-01-",
    f"01-{TRACE_ID}-{CHILD_SPAN_ID}-01-extra\nfoo",
    f"00-{TRACE_ID}-{CHILD_SPAN_ID}-01\r\n",
    f"00-{TRACE_ID}-{CHILD_SPAN_ID}-01\n",
    f"01-{TRACE_ID}-{CHILD_SPAN_ID}-01-ext\rra",
    f"01-{TRACE_ID}-{CHILD_SPAN_ID}-01-ext\nna",
    f"01-{TRACE_ID}-{CHILD_SPAN_ID}-01-ext\x00nul",
    "00-" + "0" * 32 + "-" + "1" * 16 + "-01",
    "00-" + "1" * 32 + "-" + "0" * 16 + "-01",
    "01-" + "0" * 32 + "-" + "1" * 16 + "-01-extra",
    "01-" + "1" * 32 + "-" + "0" * 16 + "-01-extra",
    "ff-" + "1" * 32 + "-" + "2" * 16 + "-01",
    "00-" + "g" * 32 + "-" + "1" * 16 + "-01",
    "00-" + "1" * 31 + "-" + "1" * 16 + "-01",
    "00-" + "1" * 32 + "-" + "1" * 15 + "-01",
    "00-" + "1" * 32 + "-" + "1" * 16 + "-1",
]


def test_traceparent_round_trip_interop() -> None:
    es_header = es_format(TRACE_ID, CHILD_SPAN_ID, "01")
    wsp_ctx = wsp_parse(es_header)
    assert wsp_ctx is not None
    assert wsp_ctx.trace_id == TRACE_ID
    assert wsp_ctx.span_id == CHILD_SPAN_ID
    assert wsp_ctx.flags == "01"

    wsp_header = wsp_format(wsp_ctx.trace_id, wsp_ctx.span_id, wsp_ctx.flags)
    es_tuple = es_parse(wsp_header)
    assert es_tuple == (TRACE_ID, CHILD_SPAN_ID, "01")


@pytest.mark.parametrize(("header", "expected"), VALID_TRACEPARENT_FIXTURES)
def test_valid_traceparent_fixtures_parity(
    header: str, expected: tuple[str, str, str]
) -> None:
    wsp_ctx = wsp_parse(header)
    es_tuple = es_parse(header)
    assert wsp_ctx is not None
    assert (wsp_ctx.trace_id, wsp_ctx.span_id, wsp_ctx.flags) == expected
    assert es_tuple == expected


@pytest.mark.parametrize("bad", INVALID_TRACEPARENT_FIXTURES)
def test_invalid_traceparent_rejected_by_both(bad: str | None) -> None:
    assert wsp_parse(bad) is None
    assert es_parse(bad) is None


ATTRIBUTE_FIXTURES: list[tuple[str, Any, dict[str, Any] | None]] = [
    ("str_val", "hello", {"stringValue": "hello"}),
    ("bool_true", True, {"boolValue": True}),
    ("bool_false", False, {"boolValue": False}),
    ("int_val", 42, {"intValue": "42"}),
    ("float_val", 3.5, {"doubleValue": 3.5}),
    ("none_omitted", None, None),
    ("finish_reasons", ["stop"], {"arrayValue": {"values": [{"stringValue": "stop"}]}}),
    (
        "tuple_ints",
        (1, 2, 3),
        {"arrayValue": {"values": [{"intValue": "1"}, {"intValue": "2"}, {"intValue": "3"}]}},
    ),
    (
        "list_with_none",
        ["a", None, True, 7],
        {
            "arrayValue": {
                "values": [{"stringValue": "a"}, {"boolValue": True}, {"intValue": "7"}]
            }
        },
    ),
    (
        "nested_lists",
        [["x", None], (2, 1.25)],
        {
            "arrayValue": {
                "values": [
                    {"arrayValue": {"values": [{"stringValue": "x"}]}},
                    {"arrayValue": {"values": [{"intValue": "2"}, {"doubleValue": 1.25}]}},
                ]
            }
        },
    ),
]


@pytest.mark.parametrize(("key", "raw_value", "expected"), ATTRIBUTE_FIXTURES)
def test_otlp_attribute_encoding_parity(
    key: str, raw_value: Any, expected: dict[str, Any] | None
) -> None:
    wsp_span = WspSpanRecord(
        name="contract.op",
        trace_id=TRACE_ID,
        span_id=CHILD_SPAN_ID,
        parent_span_id=PARENT_SPAN_ID,
        start_time_ns=1_000_000,
        end_time_ns=2_000_000,
        attributes={key: raw_value},
    )
    es_span = EsSpanRecord(
        name="contract.op",
        trace_id=TRACE_ID,
        span_id=CHILD_SPAN_ID,
        parent_span_id=PARENT_SPAN_ID,
        start_ns=1_000_000,
        end_ns=2_000_000,
        attributes={key: raw_value},
    )

    wsp_attrs = wsp_span.to_otlp_dict()["attributes"]
    es_attrs = es_span.to_otlp_dict()["attributes"]
    assert wsp_attrs == es_attrs
    if expected is None:
        assert wsp_attrs == []
    else:
        assert wsp_attrs == [{"key": key, "value": expected}]


def test_jsonl_flat_event_parity(tmp_path: Path) -> None:
    shared_attrs: dict[str, Any] = {
        "gen_ai.response.finish_reasons": ["stop"],
        "gen_ai.usage.output_tokens": 128,
        "wsp.latency_s": 1.5,
        "wsp.ok": True,
        "wsp.cartridge": "coding",
        "list_with_none": ["a", None, True, 7],
        "nested_with_none": [["x", None], (2, 1.25)],
    }
    wsp_jsonl = tmp_path / "wsp_events.jsonl"
    es_jsonl = tmp_path / "es_events.jsonl"

    wsp_exp = TelemetryExporter(events_jsonl=wsp_jsonl)
    wsp_exp.emit_span(
        name="gen_ai.chat",
        trace_id=TRACE_ID,
        span_id=CHILD_SPAN_ID,
        parent_span_id=PARENT_SPAN_ID,
        start_time_ns=1_000_000,
        end_time_ns=2_000_000,
        attributes=shared_attrs,
    )
    wsp_exp.close()

    es_em = TelemetryEmitter(events_jsonl=es_jsonl, service_name="evoswarm-test")
    es_em.emit_span(
        EsSpanRecord(
            name="gen_ai.chat",
            trace_id=TRACE_ID,
            span_id=CHILD_SPAN_ID,
            parent_span_id=PARENT_SPAN_ID,
            start_ns=1_000_000,
            end_ns=2_000_000,
            attributes=shared_attrs,
        )
    )
    es_em.close()

    wsp_ev = json.loads(wsp_jsonl.read_text(encoding="utf-8").strip())
    es_ev = json.loads(es_jsonl.read_text(encoding="utf-8").strip())
    for key in ("trace_id", "span_id", "parent_span_id", *shared_attrs.keys()):
        assert wsp_ev[key] == es_ev[key], f"JSONL mismatch on {key}: {wsp_ev[key]!r} != {es_ev[key]!r}"
    assert es_ev["gen_ai.response.finish_reasons"] == ["stop"]
    assert es_ev["list_with_none"] == ["a", None, True, 7]
    assert es_ev["nested_with_none"] == [["x", None], [2, 1.25]]


def test_in_process_otlp_collector_round_trip(tmp_path: Path) -> None:
    received: list[dict[str, Any]] = []

    class _Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Collector)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{port}/v1/traces"
    try:
        attrs = {"gen_ai.response.finish_reasons": ["stop"], "score_delta": 0.25}
        es_em = TelemetryEmitter(
            otlp_endpoint=endpoint,
            service_name="evoswarm-contract",
            events_jsonl=tmp_path / "es.jsonl",
        )
        es_em.emit_span(
            EsSpanRecord(
                name="proxy.request",
                trace_id=TRACE_ID,
                span_id=PARENT_SPAN_ID,
                parent_span_id=None,
                start_ns=1_000_000,
                end_ns=3_000_000,
                attributes=attrs,
            )
        )
        assert es_em.flush(timeout_s=5.0)
        es_em.close()

        wsp_exp = TelemetryExporter(
            otlp_endpoint=endpoint,
            service_name="wsp-proxy-contract",
            events_jsonl=tmp_path / "wsp.jsonl",
        )
        wsp_exp.emit_span(
            name="cartridge.infer",
            trace_id=TRACE_ID,
            span_id=CHILD_SPAN_ID,
            parent_span_id=PARENT_SPAN_ID,
            start_time_ns=1_500_000,
            end_time_ns=2_500_000,
            attributes=attrs,
        )
        assert wsp_exp.flush(timeout_s=5.0)
        wsp_exp.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert len(received) == 2
    by_svc = {}
    for payload in received:
        rs = payload["resourceSpans"][0]
        svc = rs["resource"]["attributes"][0]["value"]["stringValue"]
        by_svc[svc] = rs["scopeSpans"][0]["spans"][0]

    es_span = by_svc["evoswarm-contract"]
    wsp_span = by_svc["wsp-proxy-contract"]
    assert es_span["traceId"] == wsp_span["traceId"] == TRACE_ID
    assert wsp_span["parentSpanId"] == es_span["spanId"] == PARENT_SPAN_ID
    for span in (es_span, wsp_span):
        attr_map = {a["key"]: a["value"] for a in span["attributes"]}
        assert attr_map["gen_ai.response.finish_reasons"] == {
            "arrayValue": {"values": [{"stringValue": "stop"}]}
        }
        assert attr_map["score_delta"] == {"doubleValue": 0.25}


def _find_closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_two_process_localhost_propagation_and_boundaries(tmp_path: Path) -> None:
    upstream_secret = "sk-upstream-super-secret-999"
    admin_secret = "admin-secret-token-777"
    auth_service = "evoswarm-auth-proxy-proc"
    cartridge_service = "wsp-cartridge-proxy-proc"

    seen_backend_auth: list[str | None] = []
    seen_backend_tp: list[str | None] = []
    received_otlp: list[dict[str, Any]] = []
    otlp_lock = threading.Lock()

    class _MockBackend(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_backend_auth.append(self.headers.get("Authorization"))
            seen_backend_tp.append(self.headers.get("traceparent"))
            if payload.get("force_error"):
                body = json.dumps({"error": {"message": "forced upstream failure"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(
                {
                    "id": "chatcmpl-contract",
                    "object": "chat.completion",
                    "model": payload.get("model", "mock-base"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    class _Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            with otlp_lock:
                received_otlp.append(payload)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            return None

    backend_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackend)
    collector_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Collector)
    backend_thread = threading.Thread(target=backend_srv.serve_forever, daemon=True)
    collector_thread = threading.Thread(target=collector_srv.serve_forever, daemon=True)
    backend_thread.start()
    collector_thread.start()

    backend_url = f"http://127.0.0.1:{backend_srv.server_address[1]}/v1"
    collector_url = f"http://127.0.0.1:{collector_srv.server_address[1]}/v1/traces"
    wsp_jsonl = tmp_path / "wsp_proc.jsonl"
    es_jsonl = tmp_path / "es_proc.jsonl"
    ready_file = tmp_path / "child_ready.json"
    cfg_file = tmp_path / "child_cfg.json"
    child_script = tmp_path / "run_child_cartridge_proxy.py"

    cfg_file.write_text(
        json.dumps(
            {
                "backend_url": backend_url,
                "backend_api_key": upstream_secret,
                "admin_token": admin_secret,
                "otel_endpoint": collector_url,
                "service_name": cartridge_service,
                "events_jsonl": str(wsp_jsonl),
                "cache_dir": str(tmp_path / "cache"),
                "ready_file": str(ready_file),
            }
        ),
        encoding="utf-8",
    )
    child_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "from wsp_evolve.proxy import BackendConfig, CartridgeProxyServer, CartridgeResolver, ProxyConfig",
                "cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))",
                "pcfg = ProxyConfig(",
                "    base_model='mock-base',",
                "    backends=(BackendConfig(url=cfg['backend_url'], api_key=cfg['backend_api_key']),),",
                "    routes={},",
                ")",
                "resolver = CartridgeResolver(cfg['cache_dir'])",
                "with CartridgeProxyServer(",
                "    pcfg, resolver,",
                "    host='127.0.0.1', port=0,",
                "    admin_host='127.0.0.1', admin_port=0,",
                "    admin_token=cfg['admin_token'],",
                "    reconcile_on_start=False,",
                "    events_jsonl=cfg['events_jsonl'],",
                "    otel_endpoint=cfg['otel_endpoint'],",
                "    service_name=cfg['service_name'],",
                ") as srv:",
                "    ready = Path(cfg['ready_file'])",
                "    tmp = ready.with_suffix('.tmp')",
                "    tmp.write_text(json.dumps({'proxy_url': srv.url, 'admin_url': srv.admin_url}), encoding='utf-8')",
                "    tmp.replace(ready)",
                "    sys.stdin.read()",
            ]
        ),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(child_script), str(cfg_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    dead_port = _find_closed_port()
    response_bodies: list[str] = []

    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(
                    f"Child CartridgeProxyServer exited early (rc={proc.returncode}): "
                    f"stdout={out!r} stderr={err!r}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for child CartridgeProxyServer ready file")
            time.sleep(0.05)

        child_info = json.loads(ready_file.read_text(encoding="utf-8"))
        child_proxy_url = child_info["proxy_url"]
        child_admin_url = child_info["admin_url"]

        emitter = TelemetryEmitter(
            otlp_endpoint=collector_url,
            service_name=auth_service,
            events_jsonl=es_jsonl,
        )
        with HostLLMProxy(
            upstream_base_url=child_proxy_url,
            api_key=upstream_secret,
            route_upstreams={
                "dead": (
                    f"http://svc:{upstream_secret}@127.0.0.1:{dead_port}/v1?api_key={upstream_secret}",
                    upstream_secret,
                )
            },
            telemetry=emitter,
            timeout_s=5.0,
        ) as auth_proxy:
            caller_tp = es_format(TRACE_ID, PARENT_SPAN_ID, "01")

            # 1) Normal request across both processes.
            r_ok = httpx.post(
                f"{auth_proxy.url}/chat/completions",
                headers={"traceparent": caller_tp, "X-EvoSwarm-Role": "solver"},
                json={"model": "mock-base", "messages": [{"role": "user", "content": "hi"}]},
                timeout=10.0,
            )
            assert r_ok.status_code == 200
            response_bodies.append(r_ok.text)

            # 2) Forced upstream 500 across both processes.
            r_err = httpx.post(
                f"{auth_proxy.url}/chat/completions",
                headers={"traceparent": caller_tp},
                json={
                    "model": "mock-base",
                    "force_error": True,
                    "messages": [{"role": "user", "content": "boom"}],
                },
                timeout=10.0,
            )
            assert r_err.status_code == 500
            response_bodies.append(r_err.text)

            # 3) Forced 502 via closed port with credentials in URL userinfo/query/header.
            r_502 = httpx.post(
                f"{auth_proxy.url_for('dead')}/chat/completions",
                headers={"traceparent": caller_tp},
                json={"model": "mock-base", "messages": [{"role": "user", "content": "down"}]},
                timeout=10.0,
            )
            assert r_502.status_code == 502
            response_bodies.append(r_502.text)

            # 4) Valid traceparent never bypasses /admin/swap auth.
            r_admin_missing = httpx.post(
                f"{child_admin_url}/admin/swap",
                headers={"traceparent": caller_tp, "Content-Type": "application/json"},
                json={"route": "coder", "path": "/tmp/nonexistent"},
                timeout=10.0,
            )
            assert r_admin_missing.status_code in (401, 403)
            response_bodies.append(r_admin_missing.text)

            r_admin_wrong = httpx.post(
                f"{child_admin_url}/admin/swap",
                headers={
                    "traceparent": caller_tp,
                    "Authorization": "Bearer wrong-token",
                    "Content-Type": "application/json",
                },
                json={"route": "coder", "path": "/tmp/nonexistent"},
                timeout=10.0,
            )
            assert r_admin_wrong.status_code in (401, 403)
            response_bodies.append(r_admin_wrong.text)

        assert emitter.flush(timeout_s=5.0)
        emitter.close()

        # Gracefully stop child process so its TelemetryExporter flushes & closes.
        out, err = proc.communicate(input="", timeout=10.0)
        assert proc.returncode == 0, f"Child failed (rc={proc.returncode}): stdout={out!r} stderr={err!r}"
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        backend_srv.shutdown()
        backend_srv.server_close()
        backend_thread.join(timeout=5.0)
        collector_srv.shutdown()
        collector_srv.server_close()
        collector_thread.join(timeout=5.0)

    # Backend really received the configured secret and propagated trace context.
    assert seen_backend_auth[0] == f"Bearer {upstream_secret}"
    assert seen_backend_tp[0] is not None
    backend_ctx = wsp_parse(seen_backend_tp[0])
    assert backend_ctx is not None
    assert backend_ctx.trace_id == TRACE_ID

    # Group exported OTLP spans by service.name.
    spans_by_service: dict[str, list[dict[str, Any]]] = {}
    with otlp_lock:
        raw_otlp_text = json.dumps(received_otlp)
        for payload in received_otlp:
            for rs in payload["resourceSpans"]:
                svc_attrs = {a["key"]: a["value"]["stringValue"] for a in rs["resource"]["attributes"]}
                svc = svc_attrs["service.name"]
                for ss in rs["scopeSpans"]:
                    spans_by_service.setdefault(svc, []).extend(ss["spans"])

    assert auth_service in spans_by_service
    assert cartridge_service in spans_by_service
    assert len(spans_by_service[auth_service]) == 3
    assert len(spans_by_service[cartridge_service]) == 2

    # End-to-end traceId continuity and exact parentSpanId linkage.
    def _span_status_code(span: dict[str, Any]) -> int:
        attr_map = {a["key"]: a["value"] for a in span["attributes"]}
        if "status_code" in attr_map:
            return int(attr_map["status_code"]["intValue"])
        return int(attr_map["wsp.status_code"]["intValue"])

    auth_ok = next(s for s in spans_by_service[auth_service] if _span_status_code(s) == 200)
    cartridge_ok = next(
        s for s in spans_by_service[cartridge_service] if _span_status_code(s) == 200
    )
    assert auth_ok["traceId"] == TRACE_ID
    assert auth_ok["parentSpanId"] == PARENT_SPAN_ID
    assert cartridge_ok["traceId"] == TRACE_ID
    assert cartridge_ok["parentSpanId"] == auth_ok["spanId"]
    assert backend_ctx.span_id == cartridge_ok["spanId"]

    # Preserved JSONL types across both processes.
    wsp_raw_jsonl = wsp_jsonl.read_text(encoding="utf-8")
    es_raw_jsonl = es_jsonl.read_text(encoding="utf-8")
    wsp_events = [json.loads(line) for line in wsp_raw_jsonl.splitlines() if line.strip()]
    es_events = [json.loads(line) for line in es_raw_jsonl.splitlines() if line.strip()]

    wsp_ok = next(ev for ev in wsp_events if ev["wsp.status_code"] == 200)
    assert isinstance(wsp_ok["gen_ai.response.finish_reasons"], list)
    assert wsp_ok["gen_ai.response.finish_reasons"] == ["stop"]
    assert type(wsp_ok["gen_ai.usage.output_tokens"]) is int
    assert isinstance(wsp_ok["wsp.latency_s"], float)

    es_ok = next(ev for ev in es_events if ev["status_code"] == 200)
    assert isinstance(es_ok["stream"], bool)
    assert type(es_ok["prompt_tokens"]) is int
    assert isinstance(es_ok["latency_ms"], float)

    # Zero credentials in any OTLP payload, JSONL event, or response body (including 502).
    for surface_name, text in (
        ("otlp", raw_otlp_text),
        ("wsp_jsonl", wsp_raw_jsonl),
        ("es_jsonl", es_raw_jsonl),
        *[(f"response_{idx}", body) for idx, body in enumerate(response_bodies)],
    ):
        for secret in (upstream_secret, admin_secret):
            assert secret not in text, f"credential leaked in {surface_name}: {secret}"


@pytest.mark.parametrize("mode", ["http_500", "unreachable"])
def test_bounded_collector_failure_does_not_block_proxy(tmp_path: Path, mode: str) -> None:
    class _FailingBackend(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    class _Collector500(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"collector down")

        def log_message(self, format: str, *args: object) -> None:
            return None

    backend_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FailingBackend)
    backend_thread = threading.Thread(target=backend_srv.serve_forever, daemon=True)
    backend_thread.start()

    collector_srv: ThreadingHTTPServer | None = None
    collector_thread: threading.Thread | None = None
    if mode == "http_500":
        collector_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Collector500)
        collector_thread = threading.Thread(target=collector_srv.serve_forever, daemon=True)
        collector_thread.start()
        collector_url = f"http://127.0.0.1:{collector_srv.server_address[1]}/v1/traces"
    else:
        collector_url = f"http://127.0.0.1:{_find_closed_port()}/v1/traces"

    try:
        emitter = TelemetryEmitter(
            otlp_endpoint=collector_url,
            service_name=f"es-fail-{mode}",
            events_jsonl=tmp_path / f"es-{mode}.jsonl",
            export_timeout_s=0.5,
        )
        exporter = TelemetryExporter(
            otlp_endpoint=collector_url,
            service_name=f"wsp-fail-{mode}",
            events_jsonl=tmp_path / f"wsp-{mode}.jsonl",
            export_timeout_s=0.5,
            flush_interval_s=0.05,
        )
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{backend_srv.server_address[1]}/v1",
            telemetry=emitter,
        ) as proxy:
            resp = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "m1", "messages": [{"role": "user", "content": "hi"}]},
                timeout=5.0,
            )
            assert resp.status_code == 200
            exporter.emit_span(
                name="wsp.test.fail",
                trace_id=TRACE_ID,
                span_id=CHILD_SPAN_ID,
                parent_span_id=PARENT_SPAN_ID,
                start_time_ns=1_000_000,
                end_time_ns=2_000_000,
            )

        assert emitter.flush(timeout_s=5.0)
        assert exporter.flush(timeout_s=5.0)
        assert emitter.stats()["export_errors"] >= 1
        assert exporter.stats()["export_error_count"] >= 1
        emitter.close()
        exporter.close()
    finally:
        backend_srv.shutdown()
        backend_srv.server_close()
        backend_thread.join(timeout=5.0)
        if collector_srv is not None:
            collector_srv.shutdown()
            collector_srv.server_close()
        if collector_thread is not None:
            collector_thread.join(timeout=5.0)


def test_stalled_collector_does_not_block_proxy_requests(tmp_path: Path) -> None:
    collector_release = threading.Event()
    collector_hit = threading.Event()

    class _MockBackend(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "fast"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    class _StalledCollector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            collector_hit.set()
            collector_release.wait(timeout=1.5)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            return None

    backend_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackend)
    collector_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StalledCollector)
    backend_thread = threading.Thread(target=backend_srv.serve_forever, daemon=True)
    collector_thread = threading.Thread(target=collector_srv.serve_forever, daemon=True)
    backend_thread.start()
    collector_thread.start()

    backend_url = f"http://127.0.0.1:{backend_srv.server_address[1]}/v1"
    collector_url = f"http://127.0.0.1:{collector_srv.server_address[1]}/v1/traces"
    ready_file = tmp_path / "stalled_ready.json"
    cfg_file = tmp_path / "stalled_cfg.json"
    child_script = tmp_path / "run_stalled_child.py"

    cfg_file.write_text(
        json.dumps(
            {
                "backend_url": backend_url,
                "otel_endpoint": collector_url,
                "events_jsonl": str(tmp_path / "wsp_stalled.jsonl"),
                "cache_dir": str(tmp_path / "cache"),
                "ready_file": str(ready_file),
            }
        ),
        encoding="utf-8",
    )
    child_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "from wsp_evolve.proxy import BackendConfig, CartridgeProxyServer, CartridgeResolver, ProxyConfig",
                "cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))",
                "pcfg = ProxyConfig(",
                "    base_model='mock-base',",
                "    backends=(BackendConfig(url=cfg['backend_url']),),",
                "    routes={},",
                ")",
                "resolver = CartridgeResolver(cfg['cache_dir'])",
                "with CartridgeProxyServer(",
                "    pcfg, resolver,",
                "    host='127.0.0.1', port=0,",
                "    admin_host='127.0.0.1', admin_port=0,",
                "    reconcile_on_start=False,",
                "    events_jsonl=cfg['events_jsonl'],",
                "    otel_endpoint=cfg['otel_endpoint'],",
                "    service_name='wsp-stalled-test',",
                ") as srv:",
                "    ready = Path(cfg['ready_file'])",
                "    tmp = ready.with_suffix('.tmp')",
                "    tmp.write_text(json.dumps({'proxy_url': srv.url}), encoding='utf-8')",
                "    tmp.replace(ready)",
                "    sys.stdin.read()",
            ]
        ),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(child_script), str(cfg_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(
                    f"Child exited early (rc={proc.returncode}): stdout={out!r} stderr={err!r}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for stalled-collector child ready file")
            time.sleep(0.05)

        child_proxy_url = json.loads(ready_file.read_text(encoding="utf-8"))["proxy_url"]
        emitter = TelemetryEmitter(
            otlp_endpoint=collector_url,
            service_name="es-stalled-test",
            events_jsonl=tmp_path / "es_stalled.jsonl",
            export_timeout_s=5.0,
        )
        with HostLLMProxy(
            upstream_base_url=child_proxy_url,
            telemetry=emitter,
            timeout_s=5.0,
        ) as auth_proxy:
            # Prime collector worker with a span so the collector is actively stalled.
            emitter.emit_span(
                EsSpanRecord(
                    name="prime.stalled",
                    trace_id=TRACE_ID,
                    span_id=PARENT_SPAN_ID,
                    parent_span_id=None,
                    start_ns=1_000_000,
                    end_ns=2_000_000,
                )
            )
            assert collector_hit.wait(timeout=2.0)

            t0 = time.monotonic()
            resp = httpx.post(
                f"{auth_proxy.url}/chat/completions",
                json={"model": "mock-base", "messages": [{"role": "user", "content": "hi"}]},
                timeout=5.0,
            )
            elapsed = time.monotonic() - t0
            assert resp.status_code == 200
            assert elapsed < 0.5, f"proxy request blocked on stalled collector ({elapsed:.3f}s)"

        collector_release.set()
        assert emitter.flush(timeout_s=5.0)
        emitter.close()
        out, err = proc.communicate(input="", timeout=10.0)
        assert proc.returncode == 0, f"Child failed (rc={proc.returncode}): stdout={out!r} stderr={err!r}"
    finally:
        collector_release.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        backend_srv.shutdown()
        backend_srv.server_close()
        backend_thread.join(timeout=5.0)
        collector_srv.shutdown()
        collector_srv.server_close()
        collector_thread.join(timeout=5.0)
