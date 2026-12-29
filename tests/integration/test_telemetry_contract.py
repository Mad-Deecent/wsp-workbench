"""Cross-package wire contract tests for W3C traceparent, OTLP, and JSONL between wsp_evolve and evoswarm."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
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


def test_invalid_traceparent_rejected_by_both() -> None:
    for bad in (
        "",
        None,
        "not-a-header",
        "00-" + "0" * 32 + "-" + "1" * 16 + "-01",
        "ff-" + "1" * 32 + "-" + "2" * 16 + "-01",
    ):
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
