"""Opt-in, zero-dependency OpenTelemetry (OTLP/HTTP JSON) and local JSONL telemetry.

Uses only the Python standard library so `evoswarm` stays lightweight and free of
mandatory telemetry SDK dependencies:

- Honors ``OTEL_EXPORTER_OTLP_ENDPOINT`` (base URL or full ``/v1/traces`` URL;
  disabled when unset or empty), ``OTEL_SERVICE_NAME`` (default ``evoswarm``),
  and optional ``events_jsonl`` path (or ``EVOSWARM_EVENTS_JSONL``).
- Exports spans asynchronously on a daemon worker thread backed by a bounded,
  drop-on-full queue so collector outages never block or crash runs.
- Mirrors flat JSON event lines to ``events.jsonl`` under a thread lock.
- Implements strict W3C ``traceparent`` parsing and generation
  (``00-<32hex>-<16hex>-01``).
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

SPAN_KIND_INTERNAL = 1
SPAN_KIND_SERVER = 2
SPAN_KIND_CLIENT = 3

STATUS_UNSET = 0
STATUS_OK = 1
STATUS_ERROR = 2

_STATUS_NAMES = {
    STATUS_UNSET: "UNSET",
    STATUS_OK: "OK",
    STATUS_ERROR: "ERROR",
}

_TRACEPARENT_RE = re.compile(
    r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(?:-.*)?$"
)
_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16

_CORE_EVENT_KEYS = frozenset(
    {
        "ts",
        "service_name",
        "name",
        "trace_id",
        "span_id",
        "parent_span_id",
        "start_ns",
        "end_ns",
        "duration_ms",
        "status",
        "error_message",
    }
)


def generate_trace_id() -> str:
    """Return a random non-zero 32-character lowercase hex W3C trace ID."""
    while True:
        val = secrets.token_hex(16)
        if val != _ZERO_TRACE_ID:
            return val


def generate_span_id() -> str:
    """Return a random non-zero 16-character lowercase hex W3C span ID."""
    while True:
        val = secrets.token_hex(8)
        if val != _ZERO_SPAN_ID:
            return val


def format_traceparent(trace_id: str, span_id: str, trace_flags: str = "01") -> str:
    """Format a W3C ``traceparent`` header value (``00-<32hex>-<16hex>-<flags>``)."""
    tid = trace_id.lower()
    sid = span_id.lower()
    flags = trace_flags.lower()
    if len(tid) != 32 or tid == _ZERO_TRACE_ID or not all(c in "0123456789abcdef" for c in tid):
        raise ValueError(f"Invalid trace_id: {trace_id!r}")
    if len(sid) != 16 or sid == _ZERO_SPAN_ID or not all(c in "0123456789abcdef" for c in sid):
        raise ValueError(f"Invalid span_id: {span_id!r}")
    if len(flags) != 2 or not all(c in "0123456789abcdef" for c in flags):
        raise ValueError(f"Invalid trace_flags: {trace_flags!r}")
    return f"00-{tid}-{sid}-{flags}"


def parse_traceparent(header: str | None) -> tuple[str, str, str] | None:
    """Parse a W3C ``traceparent`` header into ``(trace_id, parent_span_id, trace_flags)``.

    Returns ``None`` if the header is absent or invalid.
    """
    if not header or not isinstance(header, str):
        return None
    raw = header.strip().lower()
    match = _TRACEPARENT_RE.match(raw)
    if match is None:
        return None
    version, trace_id, span_id, flags = match.groups()
    if version == "ff":
        return None
    if version == "00" and len(raw.split("-")) != 4:
        return None
    if trace_id == _ZERO_TRACE_ID or span_id == _ZERO_SPAN_ID:
        return None
    return trace_id, span_id, flags


def child_trace_context(
    incoming_traceparent: str | None = None,
) -> tuple[str, str, str | None, str]:
    """Derive ``(trace_id, span_id, parent_span_id, outbound_traceparent)``."""
    parsed = parse_traceparent(incoming_traceparent)
    if parsed is not None:
        trace_id, parent_span_id, flags = parsed
    else:
        trace_id = generate_trace_id()
        parent_span_id = None
        flags = "01"
    span_id = generate_span_id()
    return trace_id, span_id, parent_span_id, format_traceparent(trace_id, span_id, flags)


def normalize_otlp_traces_endpoint(endpoint: str | None) -> str | None:
    """Normalize ``OTEL_EXPORTER_OTLP_ENDPOINT`` to a ``/v1/traces`` URL, or ``None``."""
    if not endpoint:
        return None
    clean = endpoint.strip().rstrip("/")
    if not clean:
        return None
    if clean.endswith("/v1/traces"):
        return clean
    return f"{clean}/v1/traces"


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
        out = []
        for item in value:
            san = _sanitize_event_value(item)
            if san is not None:
                out.append(san)
        return out
    return str(value)


def _encode_otlp_attributes(attributes: dict[str, Any]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for key, value in attributes.items():
        val = _encode_otlp_value(value)
        if val is not None:
            encoded.append({"key": str(key), "value": val})
    return encoded


def _iso_utc_from_ns(ns: int) -> str:
    dt = datetime.fromtimestamp(ns / 1_000_000_000, tz=UTC)
    return dt.isoformat().replace("+00:00", "Z")


@dataclass
class SpanRecord:
    """Completed span payload ready for OTLP/HTTP JSON export and JSONL mirroring."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_ns: int
    end_ns: int
    kind: int = SPAN_KIND_INTERNAL
    status_code: int = STATUS_OK
    error_message: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_otlp_dict(self) -> dict[str, Any]:
        span: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "kind": self.kind,
            "startTimeUnixNano": str(self.start_ns),
            "endTimeUnixNano": str(max(self.end_ns, self.start_ns)),
            "attributes": _encode_otlp_attributes(self.attributes),
            "status": {"code": self.status_code},
        }
        if self.parent_span_id:
            span["parentSpanId"] = self.parent_span_id
        if self.error_message:
            span["status"]["message"] = self.error_message
        return span

    def to_event_dict(self, *, service_name: str) -> dict[str, Any]:
        duration_ms = round(max(0, self.end_ns - self.start_ns) / 1_000_000.0, 3)
        event: dict[str, Any] = {
            "ts": _iso_utc_from_ns(self.end_ns),
            "service_name": service_name,
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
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
    """Mutable handle for an in-flight span created by :meth:`TelemetryEmitter.start_span`."""

    def __init__(
        self,
        emitter: TelemetryEmitter,
        *,
        name: str,
        trace_id: str,
        span_id: str,
        parent_span_id: str | None,
        traceparent: str,
        kind: int,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        self._emitter = emitter
        self.name = name
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.traceparent = traceparent
        self.kind = kind
        self.start_ns = time.time_ns()
        self.status_code = STATUS_OK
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
        self.status_code = STATUS_ERROR
        self.error_message = message[:1000]
        if error_class:
            self.attributes["error_class"] = error_class

    def end(self, *, end_ns: int | None = None) -> bool:
        if self._ended:
            return False
        self._ended = True
        rec = SpanRecord(
            name=self.name,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            start_ns=self.start_ns,
            end_ns=time.time_ns() if end_ns is None else end_ns,
            kind=self.kind,
            status_code=self.status_code,
            error_message=self.error_message,
            attributes=dict(self.attributes),
        )
        return self._emitter.emit_span(rec)


class TelemetryEmitter:
    """Non-blocking OTLP/HTTP JSON exporter + thread-safe ``events.jsonl`` writer."""

    def __init__(
        self,
        *,
        otlp_endpoint: str | None = None,
        service_name: str | None = None,
        events_jsonl: str | Path | None = None,
        run_id: str = "",
        max_queue_size: int = 1024,
        batch_size: int = 64,
        export_timeout_s: float = 2.0,
        flush_interval_s: float = 0.2,
    ) -> None:
        self.otlp_endpoint = normalize_otlp_traces_endpoint(otlp_endpoint)
        self.service_name = (service_name or "").strip() or "evoswarm"
        self.events_jsonl_path = Path(events_jsonl) if events_jsonl else None
        self.run_id = run_id
        self.batch_size = max(1, int(batch_size))
        self.export_timeout_s = max(0.1, float(export_timeout_s))
        self.flush_interval_s = max(0.01, float(flush_interval_s))

        self._queue: queue.Queue[SpanRecord] = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._stop = threading.Event()
        self._file_lock = threading.Lock()
        self._state_cond = threading.Condition(threading.Lock())
        self._in_flight = 0
        self._closed = False

        self._enqueued = 0
        self._completed = 0
        self._exported = 0
        self._dropped = 0
        self._export_errors = 0
        self._events_written = 0

        self._worker: threading.Thread | None = None
        if self.otlp_endpoint is not None:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="evoswarm-otlp-exporter",
                daemon=True,
            )
            self._worker.start()

    @classmethod
    def from_env(
        cls,
        *,
        otlp_endpoint: str | None = None,
        service_name: str | None = None,
        events_jsonl: str | Path | None = None,
        run_id: str = "",
        max_queue_size: int = 1024,
        batch_size: int = 64,
        export_timeout_s: float = 2.0,
    ) -> Self | None:
        """Create a ``TelemetryEmitter`` from explicit args or env vars, or ``None`` if disabled."""
        resolved_endpoint = (
            otlp_endpoint
            if otlp_endpoint is not None
            else os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        )
        normalized_endpoint = normalize_otlp_traces_endpoint(resolved_endpoint)
        resolved_events = (
            events_jsonl
            if events_jsonl is not None
            else (os.environ.get("EVOSWARM_EVENTS_JSONL", "").strip() or None)
        )
        if normalized_endpoint is None and not resolved_events:
            return None
        resolved_service = (
            service_name
            if service_name is not None and service_name.strip()
            else os.environ.get("OTEL_SERVICE_NAME", "evoswarm")
        )
        return cls(
            otlp_endpoint=normalized_endpoint,
            service_name=resolved_service,
            events_jsonl=resolved_events,
            run_id=run_id,
            max_queue_size=max_queue_size,
            batch_size=batch_size,
            export_timeout_s=export_timeout_s,
        )

    @property
    def enabled(self) -> bool:
        return self.otlp_endpoint is not None or self.events_jsonl_path is not None

    def stats(self) -> dict[str, int]:
        with self._state_cond:
            return {
                "enqueued": self._enqueued,
                "exported": self._exported,
                "dropped": self._dropped,
                "export_errors": self._export_errors,
                "events_written": self._events_written,
                "queue_size": self._queue.qsize(),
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
            attrs["evoswarm.run_id"] = self.run_id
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
        status_code: int = STATUS_OK,
        error_message: str = "",
        start_ns: int | None = None,
        end_ns: int | None = None,
    ) -> SpanRecord:
        """Emit a completed span immediately and return its ``SpanRecord``."""
        trace_id, span_id, parent_span_id, _tp = child_trace_context(parent_traceparent)
        now = time.time_ns()
        attrs: dict[str, Any] = {}
        if self.run_id:
            attrs["evoswarm.run_id"] = self.run_id
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    attrs[k] = v
        rec = SpanRecord(
            name=name,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            start_ns=now if start_ns is None else start_ns,
            end_ns=now if end_ns is None else end_ns,
            kind=kind,
            status_code=status_code,
            error_message=error_message[:1000] if error_message else "",
            attributes=attrs,
        )
        self.emit_span(rec)
        return rec

    def emit_span(self, record: SpanRecord) -> bool:
        """Write ``record`` to ``events.jsonl`` (if configured) and enqueue for OTLP export.

        Never blocks when the OTLP queue is full; drops excess spans and increments ``dropped``.
        """
        if self.events_jsonl_path is not None:
            self._write_event_jsonl(record)

        if self.otlp_endpoint is None:
            return True

        with self._state_cond:
            if self._closed:
                self._dropped += 1
                return False
            try:
                self._queue.put_nowait(record)
            except queue.Full:
                self._dropped += 1
                return False
            self._enqueued += 1
            return True

    def _write_event_jsonl(self, record: SpanRecord) -> None:
        assert self.events_jsonl_path is not None
        line = json.dumps(
            record.to_event_dict(service_name=self.service_name),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        try:
            with self._file_lock:
                self.events_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self.events_jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            with self._state_cond:
                self._events_written += 1
        except OSError:
            with self._state_cond:
                self._export_errors += 1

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
                            "scope": {"name": "evoswarm.telemetry", "version": "0.1.0"},
                            "spans": [rec.to_otlp_dict() for rec in batch],
                        }
                    ],
                }
            ]
        }
        return json.dumps(payload, ensure_ascii=True).encode("utf-8")

    def _send_batch(self, batch: list[SpanRecord]) -> None:
        if not batch or self.otlp_endpoint is None:
            return
        body = self._build_otlp_payload(batch)
        req = urllib.request.Request(
            self.otlp_endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.export_timeout_s) as resp:
                resp.read()
                status = getattr(resp, "status", 200)
                if 200 <= int(status) < 300:
                    with self._state_cond:
                        self._exported += len(batch)
                else:
                    with self._state_cond:
                        self._export_errors += len(batch)
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            with self._state_cond:
                self._export_errors += len(batch)

    def _worker_loop(self) -> None:
        while True:
            batch: list[SpanRecord] = []
            try:
                first = self._queue.get(timeout=self.flush_interval_s)
                batch.append(first)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue

            while len(batch) < self.batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break

            with self._state_cond:
                self._in_flight += len(batch)
            try:
                self._send_batch(batch)
            finally:
                with self._state_cond:
                    self._in_flight = max(0, self._in_flight - len(batch))
                    self._completed += len(batch)
                    if self._completed >= self._enqueued:
                        self._state_cond.notify_all()

    def flush(self, timeout_s: float = 5.0) -> bool:
        """Wait up to ``timeout_s`` for accepted OTLP spans to finish exporting."""
        if self.otlp_endpoint is None or self._worker is None:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._state_cond:
            target = self._enqueued
            while self._completed < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._state_cond.wait(timeout=min(remaining, 0.05))
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        """Drain pending spans (bounded by ``timeout_s``) and stop the worker thread."""
        with self._state_cond:
            if self._closed:
                return
            self._closed = True
        self.flush(timeout_s=timeout_s)
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=max(0.1, float(timeout_s)))
            self._worker = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.close()


_CACHE_LOCK = threading.Lock()
_EMITTER_CACHE: dict[tuple[int, str, str, str], TelemetryEmitter] = {}
_ATEXIT_REGISTERED = False


def _close_cached_emitters() -> None:
    with _CACHE_LOCK:
        emitters = list(_EMITTER_CACHE.values())
        _EMITTER_CACHE.clear()
    for emitter in emitters:
        try:
            emitter.close(timeout_s=2.0)
        except Exception as exc:  # noqa: BLE001 - best effort on interpreter exit
            _ = exc


def get_cached_emitter(
    *,
    otlp_endpoint: str | None = None,
    service_name: str | None = None,
    events_jsonl: str | Path | None = None,
    run_id: str = "",
) -> TelemetryEmitter | None:
    """Return a PID-scoped cached ``TelemetryEmitter`` if telemetry is configured.

    Useful inside picklable evaluator callables where holding a live daemon thread
    directly on ``self`` would break pickling.
    """
    global _ATEXIT_REGISTERED
    resolved_endpoint = (
        otlp_endpoint
        if otlp_endpoint is not None and otlp_endpoint != ""
        else os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    )
    normalized_endpoint = normalize_otlp_traces_endpoint(resolved_endpoint)
    resolved_events = (
        str(events_jsonl)
        if events_jsonl is not None and str(events_jsonl) != ""
        else os.environ.get("EVOSWARM_EVENTS_JSONL", "").strip()
    )
    if normalized_endpoint is None and not resolved_events:
        return None
    resolved_service = (
        service_name.strip()
        if service_name is not None and service_name.strip()
        else (os.environ.get("OTEL_SERVICE_NAME", "evoswarm").strip() or "evoswarm")
    )
    key = (os.getpid(), normalized_endpoint or "", resolved_service, resolved_events)
    with _CACHE_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(_close_cached_emitters)
            _ATEXIT_REGISTERED = True
        emitter = _EMITTER_CACHE.get(key)
        if emitter is None:
            emitter = TelemetryEmitter(
                otlp_endpoint=normalized_endpoint,
                service_name=resolved_service,
                events_jsonl=resolved_events or None,
                run_id="",
            )
            _EMITTER_CACHE[key] = emitter
        return emitter


__all__ = [
    "SPAN_KIND_CLIENT",
    "SPAN_KIND_INTERNAL",
    "SPAN_KIND_SERVER",
    "STATUS_ERROR",
    "STATUS_OK",
    "STATUS_UNSET",
    "ActiveSpan",
    "SpanRecord",
    "TelemetryEmitter",
    "child_trace_context",
    "classify_eval_error",
    "format_traceparent",
    "generate_span_id",
    "generate_trace_id",
    "get_cached_emitter",
    "normalize_otlp_traces_endpoint",
    "parse_traceparent",
]
