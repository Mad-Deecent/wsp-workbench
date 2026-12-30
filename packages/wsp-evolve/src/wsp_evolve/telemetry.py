"""Opt-in, zero-dependency OpenTelemetry OTLP/HTTP JSON exporter and JSONL event mirror."""
from __future__ import annotations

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TRACEPARENT_RE = re.compile(
    r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(?:-[\x21-\x7e]+)?$"
)
_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16

SPAN_KIND_INTERNAL = 1
SPAN_KIND_SERVER = 2

OTLP_STATUS_UNSET = 0
OTLP_STATUS_OK = 1
OTLP_STATUS_ERROR = 2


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
    """Parse a W3C `traceparent` header, returning None if invalid."""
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


def _encode_otlp_attributes(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for k, v in attrs.items():
        enc = _encode_otlp_value(v)
        if enc is not None:
            out.append({"key": str(k), "value": enc})
    return out


@dataclass
class SpanRecord:
    """Immutable-ish span record exported to OTLP/HTTP JSON and mirrored to `events.jsonl`."""

    name: str
    trace_id: str
    span_id: str
    start_time_ns: int
    end_time_ns: int
    attributes: dict[str, Any] = field(default_factory=dict)
    parent_span_id: str = ""
    kind: int = SPAN_KIND_SERVER
    status_code: int = OTLP_STATUS_OK
    status_message: str = ""
    event_type: str = "span"

    def to_otlp_dict(self) -> dict[str, Any]:
        span: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "kind": int(self.kind),
            "startTimeUnixNano": str(int(self.start_time_ns)),
            "endTimeUnixNano": str(int(self.end_time_ns)),
            "attributes": _encode_otlp_attributes(self.attributes),
            "status": (
                {"code": int(self.status_code), "message": self.status_message}
                if self.status_message
                else {"code": int(self.status_code)}
            ),
        }
        if self.parent_span_id:
            span["parentSpanId"] = self.parent_span_id
        return span

    def to_jsonl_dict(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "event": self.event_type,
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "start_time_ns": int(self.start_time_ns),
            "end_time_ns": int(self.end_time_ns),
            "status": "error" if self.status_code == OTLP_STATUS_ERROR else "ok",
        }
        if self.parent_span_id:
            rec["parent_span_id"] = self.parent_span_id
        if self.status_message:
            rec["status_message"] = self.status_message
        rec.update(self.attributes)
        return rec


class TelemetryExporter:
    """Non-blocking bounded-queue OTLP/HTTP JSON exporter with thread-safe JSONL mirroring."""

    def __init__(
        self,
        *,
        otlp_endpoint: str = "",
        service_name: str = "wsp-proxy",
        events_jsonl: Path | str | None = None,
        max_queue_size: int = 2048,
        batch_size: int = 64,
        flush_interval_s: float = 0.5,
        export_timeout_s: float = 2.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        self.otlp_traces_url = resolve_otlp_traces_url(otlp_endpoint)
        self.service_name = (service_name or "").strip() or "wsp-proxy"
        raw_jsonl = str(events_jsonl).strip() if events_jsonl is not None else ""
        self.events_jsonl = Path(raw_jsonl) if raw_jsonl else None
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
        self._worker: threading.Thread | None = None

        if self.events_jsonl is not None:
            self.events_jsonl.parent.mkdir(parents=True, exist_ok=True)

        if self.otlp_traces_url:
            self._worker = threading.Thread(
                target=self._run_worker,
                name="wsp-otlp-exporter",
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
        **kwargs: Any,
    ) -> TelemetryExporter:
        """Create an exporter honoring `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_SERVICE_NAME`."""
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
        return cls(
            otlp_endpoint=endpoint,
            service_name=svc or "wsp-proxy",
            events_jsonl=events_jsonl,
            **kwargs,
        )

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

    def emit(self, span: SpanRecord) -> bool:
        """Mirror span to JSONL (if enabled) and enqueue non-blockingly for OTLP export."""
        self._write_jsonl(span)
        if not self.otlp_traces_url:
            return True
        with self._cond:
            if self._stop:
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
        parent_span_id: str = "",
        attributes: dict[str, Any] | None = None,
        kind: int = SPAN_KIND_SERVER,
        status_code: int = OTLP_STATUS_OK,
        status_message: str = "",
        event_type: str = "span",
    ) -> bool:
        """Convenience helper constructing a `SpanRecord` and calling `emit`."""
        attrs = dict(attributes or {})
        attrs.setdefault("trace_id", trace_id)
        attrs.setdefault("span_id", span_id)
        end_ns = time.time_ns() if end_time_ns is None else int(end_time_ns)
        if end_ns < start_time_ns:
            end_ns = start_time_ns
        return self.emit(
            SpanRecord(
                name=name,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                start_time_ns=int(start_time_ns),
                end_time_ns=end_ns,
                attributes=attrs,
                kind=kind,
                status_code=status_code,
                status_message=status_message,
                event_type=event_type,
            )
        )

    def _write_jsonl(self, span: SpanRecord) -> None:
        if self.events_jsonl is None:
            return
        line = json.dumps(span.to_jsonl_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        encoded = line.encode("utf-8")
        try:
            with self._jsonl_lock:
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
                            "scope": {"name": "wsp_evolve.telemetry"},
                            "spans": [s.to_otlp_dict() for s in batch],
                        }
                    ],
                }
            ]
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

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
        """Wait up to `timeout_s` for currently queued/in-flight spans to be exported."""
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
        """Signal shutdown, wait up to `timeout_s` for drain, and stop the worker thread."""
        if self._worker is None:
            return
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        remaining = max(0.0, deadline - time.monotonic())
        self._worker.join(timeout=remaining)
        self._worker = None

    def __enter__(self) -> TelemetryExporter:
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.close()
