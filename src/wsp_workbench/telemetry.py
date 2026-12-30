"""Opt-in, zero-dependency OpenTelemetry OTLP/HTTP JSON exporter and JSONL event mirror.

Shared across the Cartridge Proxy, Sandbox Auth Proxy, Live Steward, and evolutionary
evaluators using only the Python standard library. Each process instantiates its own
``TelemetryExporter`` with its own ``service_name``, queue, and lifecycle (ADR-0002).
"""

from __future__ import annotations

import atexit
import http.client
import json
import logging
import os
import queue
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

logger = logging.getLogger(__name__)

_TRACEPARENT_RE = re.compile(
    r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(?:-[\x21-\x7e]+)?$"
)
_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16

SPAN_KIND_INTERNAL = 1
SPAN_KIND_SERVER = 2
SPAN_KIND_CLIENT = 3

OTLP_STATUS_UNSET = 0
OTLP_STATUS_OK = 1
OTLP_STATUS_ERROR = 2

_STATUS_NAMES = {
    OTLP_STATUS_UNSET: "UNSET",
    OTLP_STATUS_OK: "OK",
    OTLP_STATUS_ERROR: "ERROR",
}

_CORE_EVENT_KEYS = frozenset(
    {
        "ts",
        "service_name",
        "event",
        "name",
        "trace_id",
        "span_id",
        "parent_span_id",
        "start_time_ns",
        "end_time_ns",
        "duration_ms",
        "status",
        "error_message",
    }
)


@dataclass(frozen=True)
class TraceContext:
    """Parsed W3C Trace Context (`traceparent`)."""

    trace_id: str
    span_id: str
    flags: str = "01"

    def to_header(self) -> str:
        return format_traceparent(self.trace_id, self.span_id, self.flags)


def new_trace_id() -> str:
    """Return a non-zero 32-char lowercase hex W3C trace ID."""
    while True:
        val = secrets.token_hex(16)
        if val != _ZERO_TRACE_ID:
            return val


def new_span_id() -> str:
    """Return a non-zero 16-char lowercase hex W3C span ID."""
    while True:
        val = secrets.token_hex(8)
        if val != _ZERO_SPAN_ID:
            return val


def parse_traceparent(header: str | None) -> TraceContext | None:
    """Parse a W3C `traceparent` header, returning ``None`` if absent or invalid.

    Rejects CR/LF before stripping, rejects version ``ff``, rejects trailing
    extensions on version ``00``, rejects all-zero trace/span IDs, allows valid
    printable ASCII future-version extensions, and preserves ``flags`` verbatim
    (including unsampled ``"00"``).
    """
    if not header or not isinstance(header, str):
        return None
    if "\r" in header or "\n" in header:
        return None
    raw = header.strip().lower()
    m = _TRACEPARENT_RE.fullmatch(raw)
    if m is None:
        return None
    version, trace_id, span_id, flags = m.groups()
    if version == "ff":
        return None
    if version == "00" and len(raw.split("-")) != 4:
        return None
    if trace_id == _ZERO_TRACE_ID or span_id == _ZERO_SPAN_ID:
        return None
    return TraceContext(trace_id=trace_id, span_id=span_id, flags=flags)


def format_traceparent(trace_id: str, span_id: str, flags: str = "01") -> str:
    """Format a W3C `traceparent` header string (`00-<32hex>-<16hex>-<2hex>`)."""
    tid = trace_id.strip().lower()
    sid = span_id.strip().lower()
    fl = flags.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}", tid) or tid == _ZERO_TRACE_ID:
        raise ValueError(f"Invalid W3C trace_id: {trace_id!r}")
    if not re.fullmatch(r"[0-9a-f]{16}", sid) or sid == _ZERO_SPAN_ID:
        raise ValueError(f"Invalid W3C span_id: {span_id!r}")
    if not re.fullmatch(r"[0-9a-f]{2}", fl):
        raise ValueError(f"Invalid W3C trace flags: {flags!r}")
    return f"00-{tid}-{sid}-{fl}"


def child_trace_context(
    incoming_traceparent: str | None = None,
) -> tuple[str, str, str | None, str]:
    """Derive ``(trace_id, span_id, parent_span_id, outbound_traceparent)``."""
    parsed = parse_traceparent(incoming_traceparent)
    if parsed is not None:
        trace_id = parsed.trace_id
        parent_span_id: str | None = parsed.span_id
        flags = parsed.flags
    else:
        trace_id = new_trace_id()
        parent_span_id = None
        flags = "01"
    span_id = new_span_id()
    return trace_id, span_id, parent_span_id, format_traceparent(trace_id, span_id, flags)


def resolve_otlp_traces_url(endpoint: str | None) -> str:
    """Normalize an OTLP/HTTP endpoint (base URL or full `/v1/traces` URL). Empty disables export."""
    raw = (endpoint or "").strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"Invalid OTEL_EXPORTER_OTLP_ENDPOINT {raw!r}; expected http(s)://host[:port][/v1/traces]."
        )
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1/traces"):
        path = f"{path}/v1/traces" if path else "/v1/traces"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def classify_eval_error(error: str | None, *, eval_failed: bool = True) -> str:
    """Classify an evaluator error message into a stable short ``error_class`` tag."""
    if not eval_failed:
        return ""
    text = (error or "").strip().lower()
    if not text:
        return "eval_error"
    if any(
        tok in text
        for tok in ("timed out", "timeout", "deadline", "sigxcpu", "time limit")
    ):
        return "timeout"
    if any(
        tok in text
        for tok in (
            "syntaxerror",
            "indentationerror",
            "compile_error",
            "compile error",
            "compilation failed",
            "compiler",
            "undeclared",
            "undefined reference",
            "linker",
            "fatal error:",
            "no such file or directory",
            "error: expected",
            "make:",
        )
    ):
        return "compile_error"
    if any(
        tok in text
        for tok in (
            "correctness",
            "assertionerror",
            "mismatch",
            "false positive",
            "wrong answer",
            "invalid candidate",
            "verification failed",
            "fpr",
        )
    ):
        return "correctness_failed"
    if any(
        tok in text
        for tok in (
            "substrate-fanout failed",
            "kubectl-ate",
            "calibration",
            "connection refused",
            "connection reset",
            "proxy failed",
            "evaluator_busy",
            "infra_error",
            "http 5",
        )
    ):
        return "infra_error"
    return "eval_error"


def _encode_otlp_value(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, (list, tuple)):
        encoded = [_encode_otlp_value(item) for item in value]
        return {"arrayValue": {"values": [e for e in encoded if e is not None]}}
    return {"stringValue": str(value)}


def _sanitize_event_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_sanitize_event_value(item) for item in value]
    return str(value)


def _encode_otlp_attributes(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for k, v in attrs.items():
        enc = _encode_otlp_value(v)
        if enc is not None:
            out.append({"key": str(k), "value": enc})
    return out


def _iso_utc_from_ns(ns: int) -> str:
    dt = datetime.fromtimestamp(ns / 1_000_000_000, tz=UTC)
    return dt.isoformat().replace("+00:00", "Z")


@dataclass
class SpanRecord:
    """Span record exported to OTLP/HTTP JSON and mirrored to ``events.jsonl``."""

    name: str
    trace_id: str
    span_id: str
    start_time_ns: int
    end_time_ns: int
    attributes: dict[str, Any] = field(default_factory=dict)
    parent_span_id: str | None = None
    kind: int = SPAN_KIND_SERVER
    status_code: int = OTLP_STATUS_OK
    error_message: str = ""
    event_type: str = "span"

    def to_otlp_dict(self) -> dict[str, Any]:
        end_ns = max(int(self.end_time_ns), int(self.start_time_ns))
        status: dict[str, Any] = {"code": int(self.status_code)}
        if self.error_message:
            status["message"] = self.error_message
        span: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "kind": int(self.kind),
            "startTimeUnixNano": str(int(self.start_time_ns)),
            "endTimeUnixNano": str(end_ns),
            "attributes": _encode_otlp_attributes(self.attributes),
            "status": status,
        }
        if self.parent_span_id:
            span["parentSpanId"] = self.parent_span_id
        return span

    def to_event_dict(self, *, service_name: str = "") -> dict[str, Any]:
        end_ns = max(int(self.end_time_ns), int(self.start_time_ns))
        duration_ms = round(max(0, end_ns - int(self.start_time_ns)) / 1_000_000.0, 3)
        event: dict[str, Any] = {
            "ts": _iso_utc_from_ns(end_ns),
            "service_name": service_name,
            "event": self.event_type,
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id or None,
            "start_time_ns": int(self.start_time_ns),
            "end_time_ns": end_ns,
            "duration_ms": duration_ms,
            "status": _STATUS_NAMES.get(self.status_code, "UNSET"),
        }
        if self.error_message:
            event["error_message"] = self.error_message
        for key, value in self.attributes.items():
            if value is None or key in _CORE_EVENT_KEYS:
                continue
            event[key] = _sanitize_event_value(value)
        return event


class ActiveSpan:
    """Mutable handle for an in-flight span created by :meth:`TelemetryExporter.start_span`."""

    def __init__(
        self,
        exporter: TelemetryExporter,
        *,
        name: str,
        trace_id: str,
        span_id: str,
        parent_span_id: str | None,
        traceparent: str,
        kind: int,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        self._exporter = exporter
        self.name = name
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.traceparent = traceparent
        self.kind = kind
        self.start_time_ns = time.time_ns()
        self.status_code = OTLP_STATUS_OK
        self.error_message = ""
        self.attributes: dict[str, Any] = dict(attributes or {})
        self._ended = False

    def set_attribute(self, key: str, value: Any) -> None:
        if value is not None:
            self.attributes[key] = value

    def set_attributes(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if value is not None:
                self.attributes[key] = value

    def set_error(self, message: str, *, error_class: str | None = None) -> None:
        self.status_code = OTLP_STATUS_ERROR
        self.error_message = message[:1000]
        if error_class:
            self.attributes["error_class"] = error_class

    def end(self, *, end_time_ns: int | None = None) -> bool:
        if self._ended:
            return False
        self._ended = True
        rec = SpanRecord(
            name=self.name,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            start_time_ns=self.start_time_ns,
            end_time_ns=time.time_ns() if end_time_ns is None else int(end_time_ns),
            kind=self.kind,
            status_code=self.status_code,
            error_message=self.error_message,
            attributes=dict(self.attributes),
        )
        return self._exporter.emit(rec)


class TelemetryExporter:
    """Non-blocking bounded-queue OTLP/HTTP JSON exporter with thread-safe JSONL mirroring."""

    def __init__(
        self,
        *,
        otlp_endpoint: str | None = None,
        service_name: str = "wsp-workbench",
        events_jsonl: Path | str | None = None,
        run_id: str = "",
        max_queue_size: int = 2048,
        batch_size: int = 64,
        flush_interval_s: float = 0.25,
        export_timeout_s: float = 2.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        self.otlp_traces_url = resolve_otlp_traces_url(otlp_endpoint)
        self.service_name = (service_name or "").strip() or "wsp-workbench"
        raw_jsonl = str(events_jsonl).strip() if events_jsonl is not None else ""
        self.events_jsonl = Path(raw_jsonl) if raw_jsonl else None
        self.run_id = run_id
        self.batch_size = int(batch_size)
        self.flush_interval_s = max(0.01, float(flush_interval_s))
        self.export_timeout_s = max(0.1, float(export_timeout_s))
        self._headers = dict(headers or {})

        self._queue: queue.Queue[SpanRecord] = queue.Queue(maxsize=int(max_queue_size))
        self._stats_lock = threading.Lock()
        self._jsonl_lock = threading.Lock()
        self._dropped_count = 0
        self._exported_count = 0
        self._export_error_count = 0
        self._jsonl_written_count = 0
        self._jsonl_error_count = 0

        self._cond = threading.Condition()
        self._pending_count = 0  # queued + currently exporting
        self._stop = False
        self._closed = False
        self._worker: threading.Thread | None = None

        if self.events_jsonl is not None:
            self.events_jsonl.parent.mkdir(parents=True, exist_ok=True)

        if self.otlp_traces_url:
            self._worker = threading.Thread(
                target=self._run_worker,
                name=f"wsp-otlp-{self.service_name}",
                daemon=True,
            )
            self._worker.start()

    @classmethod
    def from_env(
        cls,
        *,
        otel_endpoint: str | None = None,
        service_name: str | None = None,
        events_jsonl: Path | str | None = None,
        run_id: str = "",
        **kwargs: Any,
    ) -> TelemetryExporter:
        """Create an exporter honoring ``OTEL_EXPORTER_OTLP_ENDPOINT``, ``OTEL_SERVICE_NAME``, and ``WSP_EVENTS_JSONL``."""
        endpoint = (
            os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
            if otel_endpoint is None
            else otel_endpoint
        )
        svc = (
            os.environ.get("OTEL_SERVICE_NAME", "")
            if service_name is None
            else service_name
        )
        resolved_jsonl = (
            events_jsonl
            if events_jsonl is not None
            else (os.environ.get("WSP_EVENTS_JSONL", "").strip() or None)
        )
        return cls(
            otlp_endpoint=endpoint,
            service_name=svc or "wsp-workbench",
            events_jsonl=resolved_jsonl,
            run_id=run_id,
            **kwargs,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.otlp_traces_url) or self.events_jsonl is not None

    @property
    def otlp_enabled(self) -> bool:
        return bool(self.otlp_traces_url)

    @property
    def jsonl_enabled(self) -> bool:
        return self.events_jsonl is not None

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return {
                "dropped_count": self._dropped_count,
                "exported_count": self._exported_count,
                "export_error_count": self._export_error_count,
                "jsonl_written_count": self._jsonl_written_count,
                "jsonl_error_count": self._jsonl_error_count,
                "queued_count": self._queue.qsize(),
            }

    def start_span(
        self,
        name: str,
        *,
        parent_traceparent: str | None = None,
        kind: int = SPAN_KIND_INTERNAL,
        attributes: dict[str, Any] | None = None,
    ) -> ActiveSpan:
        """Start a span deriving trace context from ``parent_traceparent`` if valid."""
        trace_id, span_id, parent_span_id, traceparent = child_trace_context(parent_traceparent)
        attrs: dict[str, Any] = {}
        if self.run_id:
            attrs["wsp.run_id"] = self.run_id
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    attrs[k] = v
        return ActiveSpan(
            self,
            name=name,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            traceparent=traceparent,
            kind=kind,
            attributes=attrs,
        )

    @contextmanager
    def span(
        self,
        name: str,
        *,
        parent_traceparent: str | None = None,
        kind: int = SPAN_KIND_INTERNAL,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[ActiveSpan]:
        """Context manager starting, recording errors on, and ending a span."""
        active = self.start_span(
            name,
            parent_traceparent=parent_traceparent,
            kind=kind,
            attributes=attributes,
        )
        try:
            yield active
        except BaseException as exc:
            active.set_error(f"{type(exc).__name__}: {exc}", error_class=type(exc).__name__)
            raise
        finally:
            active.end()

    def record_span(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
        parent_traceparent: str | None = None,
        kind: int = SPAN_KIND_INTERNAL,
        status_code: int = OTLP_STATUS_OK,
        error_message: str = "",
        start_time_ns: int | None = None,
        end_time_ns: int | None = None,
        event_type: str = "span",
    ) -> SpanRecord:
        """Emit a completed span immediately and return its ``SpanRecord``."""
        trace_id, span_id, parent_span_id, _tp = child_trace_context(parent_traceparent)
        now = time.time_ns()
        attrs: dict[str, Any] = {}
        if self.run_id:
            attrs["wsp.run_id"] = self.run_id
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    attrs[k] = v
        rec = SpanRecord(
            name=name,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            start_time_ns=now if start_time_ns is None else int(start_time_ns),
            end_time_ns=now if end_time_ns is None else int(end_time_ns),
            kind=kind,
            status_code=status_code,
            error_message=error_message[:1000] if error_message else "",
            attributes=attrs,
            event_type=event_type,
        )
        self.emit(rec)
        return rec

    def emit(self, span: SpanRecord) -> bool:
        """Mirror span to JSONL (if enabled) and enqueue non-blockingly for OTLP export."""
        self._write_jsonl(span)
        if not self.otlp_traces_url:
            return True
        with self._cond:
            if self._stop or self._closed:
                with self._stats_lock:
                    self._dropped_count += 1
                return False
            try:
                self._queue.put_nowait(span)
            except queue.Full:
                with self._stats_lock:
                    self._dropped_count += 1
                return False
            self._pending_count += 1
            self._cond.notify_all()
            return True

    def emit_span(
        self,
        *,
        name: str,
        trace_id: str,
        span_id: str,
        start_time_ns: int,
        end_time_ns: int | None = None,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
        kind: int = SPAN_KIND_SERVER,
        status_code: int = OTLP_STATUS_OK,
        error_message: str = "",
        event_type: str = "span",
    ) -> bool:
        """Convenience helper constructing a ``SpanRecord`` and calling :meth:`emit`."""
        attrs = dict(attributes or {})
        if self.run_id:
            attrs.setdefault("wsp.run_id", self.run_id)
        end_ns = time.time_ns() if end_time_ns is None else int(end_time_ns)
        if end_ns < start_time_ns:
            end_ns = start_time_ns
        return self.emit(
            SpanRecord(
                name=name,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id or None,
                start_time_ns=int(start_time_ns),
                end_time_ns=end_ns,
                attributes=attrs,
                kind=kind,
                status_code=status_code,
                error_message=error_message[:1000] if error_message else "",
                event_type=event_type,
            )
        )

    def _write_jsonl(self, span: SpanRecord) -> None:
        if self.events_jsonl is None:
            return
        line = (
            json.dumps(
                span.to_event_dict(service_name=self.service_name),
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        )
        encoded = line.encode("utf-8")
        try:
            with self._jsonl_lock:
                self.events_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with self.events_jsonl.open("ab") as fh:
                    fh.write(encoded)
                    fh.flush()
            with self._stats_lock:
                self._jsonl_written_count += 1
        except OSError as exc:
            logger.debug("Failed to append telemetry event to %s: %s", self.events_jsonl, exc)
            with self._stats_lock:
                self._jsonl_error_count += 1

    def _build_otlp_payload(self, batch: list[SpanRecord]) -> bytes:
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": self.service_name}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "wsp_workbench.telemetry", "version": "0.4.0"},
                            "spans": [s.to_otlp_dict() for s in batch],
                        }
                    ],
                }
            ]
        }
        return json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")

    def _send_batch(self, batch: list[SpanRecord]) -> None:
        if not batch or not self.otlp_traces_url:
            return
        body = self._build_otlp_payload(batch)
        hdrs = {
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
            **self._headers,
        }
        req = urllib.request.Request(
            self.otlp_traces_url,
            data=body,
            headers=hdrs,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.export_timeout_s) as resp:
                resp.read()
                code = int(getattr(resp, "status", 200))
                if 200 <= code < 300:
                    with self._stats_lock:
                        self._exported_count += len(batch)
                else:
                    with self._stats_lock:
                        self._export_error_count += len(batch)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            logger.debug("OTLP export to %s failed: %s", self.otlp_traces_url, exc)
            with self._stats_lock:
                self._export_error_count += len(batch)

    def _run_worker(self) -> None:
        while True:
            batch: list[SpanRecord] = []
            deadline = time.monotonic() + self.flush_interval_s
            with self._cond:
                while not self._stop and self._queue.empty():
                    self._cond.wait(timeout=self.flush_interval_s)
                if self._stop and self._queue.empty():
                    return
            while len(batch) < self.batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0 and batch:
                    break
                try:
                    item = self._queue.get_nowait()
                    batch.append(item)
                except queue.Empty:
                    if not batch:
                        break
                    with self._cond:
                        if self._stop:
                            break
                        wait_t = max(0.0, deadline - time.monotonic())
                        if wait_t > 0:
                            self._cond.wait(timeout=wait_t)
                    if time.monotonic() >= deadline:
                        break
            if not batch:
                continue
            try:
                self._send_batch(batch)
            finally:
                with self._cond:
                    self._pending_count = max(0, self._pending_count - len(batch))
                    self._cond.notify_all()

    def flush(self, timeout_s: float = 5.0) -> bool:
        """Wait up to ``timeout_s`` for currently queued/in-flight spans to be exported."""
        if not self.otlp_traces_url or self._worker is None:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            self._cond.notify_all()
            while self._pending_count > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        """Signal shutdown, wait up to ``timeout_s`` for drain, and stop the worker thread."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._stop = True
            self._cond.notify_all()
        worker = self._worker
        if worker is None:
            return
        worker.join(timeout=max(0.0, float(timeout_s)))
        self._worker = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.close()


_CACHE_LOCK = threading.Lock()
_EXPORTER_CACHE: dict[tuple[int, str, str, str], TelemetryExporter] = {}
_ATEXIT_REGISTERED = False


def _close_cached_exporters() -> None:
    with _CACHE_LOCK:
        exporters = list(_EXPORTER_CACHE.values())
        _EXPORTER_CACHE.clear()
    for exporter in exporters:
        try:
            exporter.close(timeout_s=2.0)
        except Exception as exc:  # noqa: BLE001 - best effort on interpreter exit
            _ = exc


def get_cached_exporter(
    *,
    otlp_endpoint: str | None = None,
    service_name: str | None = None,
    events_jsonl: str | Path | None = None,
) -> TelemetryExporter | None:
    """Return a PID-scoped cached ``TelemetryExporter`` if telemetry is configured.

    Useful inside picklable evaluator callables where holding a live daemon thread
    directly on ``self`` would break pickling.
    """
    global _ATEXIT_REGISTERED
    resolved_endpoint = (
        otlp_endpoint
        if otlp_endpoint is not None and otlp_endpoint != ""
        else os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    )
    normalized_url = resolve_otlp_traces_url(resolved_endpoint)
    resolved_events = (
        str(events_jsonl)
        if events_jsonl is not None and str(events_jsonl) != ""
        else os.environ.get("WSP_EVENTS_JSONL", "").strip()
    )
    if not normalized_url and not resolved_events:
        return None
    resolved_service = (
        service_name.strip()
        if service_name is not None and service_name.strip()
        else (os.environ.get("OTEL_SERVICE_NAME", "wsp-workbench").strip() or "wsp-workbench")
    )
    key = (os.getpid(), normalized_url, resolved_service, resolved_events)
    with _CACHE_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(_close_cached_exporters)
            _ATEXIT_REGISTERED = True
        exporter = _EXPORTER_CACHE.get(key)
        if exporter is None:
            exporter = TelemetryExporter(
                otlp_endpoint=normalized_url,
                service_name=resolved_service,
                events_jsonl=resolved_events or None,
            )
            _EXPORTER_CACHE[key] = exporter
        return exporter


__all__ = [
    "OTLP_STATUS_ERROR",
    "OTLP_STATUS_OK",
    "OTLP_STATUS_UNSET",
    "SPAN_KIND_CLIENT",
    "SPAN_KIND_INTERNAL",
    "SPAN_KIND_SERVER",
    "ActiveSpan",
    "SpanRecord",
    "TelemetryExporter",
    "TraceContext",
    "child_trace_context",
    "classify_eval_error",
    "format_traceparent",
    "get_cached_exporter",
    "new_span_id",
    "new_trace_id",
    "parse_traceparent",
    "resolve_otlp_traces_url",
]
