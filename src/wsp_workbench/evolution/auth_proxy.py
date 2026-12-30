"""Host-side zero-secret LLM auth & token-budget proxy for local and Docker sandboxes.

Keeps API keys strictly on the host: sandboxed agents talk to the proxy with
`apiKey: EMPTY`, while the proxy injects `Authorization: Bearer <key>` on the
host, tracks cumulative token usage, and enforces an optional hard budget cap.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

import httpx

from wsp_workbench.telemetry import (
    OTLP_STATUS_ERROR,
    OTLP_STATUS_OK,
    SPAN_KIND_CLIENT,
    TelemetryExporter,
    child_trace_context,
)
from wsp_workbench.wire_usage import (
    ResponseUsageTracker,
    estimate_completion_tokens_json,
    estimate_completion_tokens_sse,
    estimate_prompt_tokens,
    join_v1_path,
)


class HostLLMProxy:
    """Thread-safe OpenAI-compatible loopback proxy injecting auth and enforcing budgets."""

    def __init__(
        self,
        *,
        upstream_base_url: str,
        api_key: str = "",
        host: str = "127.0.0.1",
        port: int = 0,
        max_tokens_budget: int | None = None,
        default_reservation: int = 4096,
        timeout_s: float = 180.0,
        drain_timeout_s: float = 10.0,
        route_upstreams: dict[str, tuple[str, str]] | None = None,
        telemetry: TelemetryExporter | None = None,
        run_id: str = "",
        events_jsonl: str | Path | None = None,
        otlp_endpoint: str | None = None,
        service_name: str | None = None,
    ) -> None:
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self._api_key = api_key
        self._route_upstreams: dict[str, tuple[str, str]] = {
            name: (url.rstrip("/"), key)
            for name, (url, key) in (route_upstreams or {}).items()
        }
        self.host = host
        self.port = int(port)
        self.max_tokens_budget = max_tokens_budget
        self.default_reservation = max(1, int(default_reservation))
        self.timeout_s = float(timeout_s)
        self.drain_timeout_s = max(0.0, float(drain_timeout_s))
        self.run_id = run_id

        self._owns_telemetry = False
        if telemetry is not None:
            self._telemetry: TelemetryExporter | None = telemetry
        else:
            env_exporter = TelemetryExporter.from_env(
                otel_endpoint=otlp_endpoint,
                service_name=service_name or "wsp-auth-proxy",
                events_jsonl=events_jsonl,
                run_id=run_id,
            )
            self._telemetry: TelemetryExporter | None = (
                env_exporter if env_exporter.enabled else None
            )
            self._owns_telemetry = self._telemetry is not None

        self._lock = threading.Lock()
        self._in_flight_cond = threading.Condition(self._lock)
        self._in_flight = 0
        self._shutting_down = False
        self._requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._reserved_tokens = 0
        self._blocked = 0
        self._estimated_usage_requests = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("HostLLMProxy is not started")
        bound_port = int(self._server.server_address[1])
        display_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{display_host}:{bound_port}/v1"

    def url_for(self, route: str) -> str:
        if self._server is None:
            raise RuntimeError("HostLLMProxy is not started")
        bound_port = int(self._server.server_address[1])
        display_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{display_host}:{bound_port}/route/{route}/v1"

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "requests": self._requests,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "total_tokens": self._total_tokens,
                "blocked": self._blocked,
                "estimated_usage_requests": self._estimated_usage_requests,
            }

    def _resolve_upstream(self, request_path: str) -> tuple[str, str, str]:
        base = self.upstream_base_url
        key = self._api_key
        route_name = "default"
        effective_path = request_path
        if request_path.startswith("/route/"):
            parts = request_path.split("/", 3)
            if len(parts) >= 3 and parts[2] in self._route_upstreams:
                route_name = parts[2]
                base, key = self._route_upstreams[route_name]
                rest = parts[3] if len(parts) == 4 else ""
                effective_path = f"/{rest}" if rest else "/"
        return join_v1_path(base, effective_path), key, route_name

    def _target_url(self, request_path: str) -> str:
        url, _key, _route = self._resolve_upstream(request_path)
        return url

    def _reserve_tokens(
        self, *, est_prompt: int, requested_max: int | None
    ) -> tuple[int, int | None] | None:
        if self.max_tokens_budget is None:
            return 0, None
        with self._lock:
            remaining = self.max_tokens_budget - (self._total_tokens + self._reserved_tokens)
            if remaining <= est_prompt:
                self._blocked += 1
                return None
            avail_completion = remaining - est_prompt
            req = (
                int(requested_max)
                if requested_max is not None and requested_max > 0
                else self.default_reservation
            )
            clamped_max = min(req, avail_completion)
            reserved = est_prompt + clamped_max
            self._reserved_tokens += reserved
            return reserved, clamped_max

    def _release_and_record(
        self,
        reserved: int,
        usage: dict[str, Any] | None,
        *,
        usage_estimated: bool = False,
    ) -> None:
        with self._lock:
            if reserved > 0:
                self._reserved_tokens = max(0, self._reserved_tokens - reserved)
            if usage_estimated:
                self._estimated_usage_requests += 1
            if isinstance(usage, dict):
                p = int(usage.get("prompt_tokens", 0) or 0)
                c = int(usage.get("completion_tokens", 0) or 0)
                t = int(usage.get("total_tokens", p + c) or (p + c))
                self._prompt_tokens += p
                self._completion_tokens += c
                self._total_tokens += t

    @staticmethod
    def _classify_http_error(status_code: int) -> str:
        if status_code == 429:
            return "rate_limited"
        if status_code >= 500:
            return "upstream_error"
        if status_code >= 400:
            return "client_error"
        return ""

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            def _write_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _forward(self, method: str) -> None:
                self._forward_inner(method)

            def _forward_inner(self, method: str) -> None:
                start_ns = time.time_ns()
                t0 = time.monotonic()
                incoming_tp = self.headers.get("traceparent")
                trace_id, span_id, parent_span_id, out_tp = child_trace_context(incoming_tp)
                req_run_id = proxy.run_id or self.headers.get("X-EvoSwarm-Run-Id", "")
                req_role = self.headers.get("X-EvoSwarm-Role", "")

                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length) if length > 0 else None
                parsed: dict[str, Any] | None = None
                requested_max: int | None = None
                body_modified = False
                is_stream = False
                req_model = ""
                if method == "POST" and body:
                    try:
                        raw_parsed = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        raw_parsed = None
                    if isinstance(raw_parsed, dict):
                        parsed = raw_parsed
                        if isinstance(parsed.get("model"), str):
                            req_model = parsed["model"]
                        if not req_role:
                            meta = parsed.get("metadata")
                            if isinstance(meta, dict) and isinstance(meta.get("role"), str):
                                req_role = meta["role"]
                        raw_max = parsed.get("max_completion_tokens")
                        if raw_max is None:
                            raw_max = parsed.get("max_tokens")
                        if isinstance(raw_max, (int, float)) and not isinstance(raw_max, bool):
                            requested_max = int(raw_max)
                        is_stream = parsed.get("stream") is True
                        if is_stream and "stream_options" not in parsed:
                            parsed["stream_options"] = {"include_usage": True}
                            body_modified = True

                target, upstream_key, route_name = proxy._resolve_upstream(self.path)
                if not req_role and route_name != "default":
                    req_role = route_name

                reserved = 0
                est_prompt = 0
                if method == "POST":
                    est_prompt = estimate_prompt_tokens(parsed, body)
                    maybe_res = proxy._reserve_tokens(
                        est_prompt=est_prompt, requested_max=requested_max
                    )
                    if maybe_res is None:
                        self._write_json(
                            429,
                            {
                                "error": {
                                    "message": "evoswarm token budget exceeded",
                                    "type": "budget_exceeded",
                                }
                            },
                        )
                        proxy._emit_span(
                            trace_id=trace_id,
                            span_id=span_id,
                            parent_span_id=parent_span_id,
                            start_ns=start_ns,
                            end_ns=time.time_ns(),
                            latency_ms=(time.monotonic() - t0) * 1000.0,
                            method=method,
                            route=route_name,
                            run_id=req_run_id,
                            model=req_model,
                            role=req_role,
                            stream=is_stream,
                            status_code=429,
                            error_class="budget_exceeded",
                            error_message="evoswarm token budget exceeded",
                            usage=None,
                            finish_reason="",
                        )
                        return
                    reserved, clamped_max = maybe_res
                    if clamped_max is not None and isinstance(parsed, dict):
                        if "max_completion_tokens" in parsed:
                            parsed["max_completion_tokens"] = clamped_max
                        else:
                            parsed["max_tokens"] = clamped_max
                        body_modified = True

                if body_modified and isinstance(parsed, dict):
                    body = json.dumps(parsed).encode("utf-8")

                headers = {
                    "Content-Type": self.headers.get("Content-Type", "application/json"),
                    "traceparent": out_tp,
                }
                if upstream_key and upstream_key != "EMPTY":
                    headers["Authorization"] = f"Bearer {upstream_key}"

                with proxy._lock:
                    proxy._requests += 1

                tracker = ResponseUsageTracker(track_estimates=True)
                usage: dict[str, int] | None = None
                resp_status = 0
                json_content = b""
                headers_sent = False
                usage_recorded = False
                finish_reason = ""
                error_class = ""
                error_message = ""

                def _finalize_usage() -> None:
                    nonlocal usage, usage_recorded, finish_reason
                    if usage_recorded or method != "POST":
                        return
                    usage_recorded = True
                    usage = tracker.usage
                    finish_reason = tracker.last_finish_reason
                    usage_estimated = False
                    if usage is None and 200 <= resp_status < 300:
                        usage_estimated = True
                        if tracker.raw_sse_bytes > 0:
                            est_comp = estimate_completion_tokens_sse(
                                tracker.completion_chars, tracker.raw_sse_bytes
                            )
                        else:
                            est_comp = estimate_completion_tokens_json(json_content)
                        usage = {
                            "prompt_tokens": est_prompt,
                            "completion_tokens": est_comp,
                            "total_tokens": est_prompt + est_comp,
                        }
                    proxy._release_and_record(
                        reserved, usage, usage_estimated=usage_estimated
                    )

                try:
                    with (
                        httpx.Client(timeout=proxy.timeout_s) as client,
                        client.stream(method, target, headers=headers, content=body) as resp,
                    ):
                        resp_status = resp.status_code
                        content_type = resp.headers.get("content-type", "application/json")
                        if "text/event-stream" in content_type.lower():
                            self.send_response(resp.status_code)
                            self.send_header("Content-Type", content_type)
                            self.end_headers()
                            headers_sent = True
                            for line in resp.iter_lines():
                                if tracker.ingest_sse_line(line):
                                    _finalize_usage()
                                self.wfile.write((line + "\n").encode("utf-8"))
                                self.wfile.flush()
                        else:
                            content = resp.read()
                            json_content = content
                            if 200 <= resp.status_code < 300 and "json" in content_type.lower():
                                tracker.ingest_json(content)
                            _finalize_usage()
                            self.send_response(resp.status_code)
                            self.send_header("Content-Type", content_type)
                            self.send_header("Content-Length", str(len(content)))
                            self.end_headers()
                            headers_sent = True
                            self.wfile.write(content)
                        if resp_status >= 400:
                            error_class = proxy._classify_http_error(resp_status)
                            error_message = f"upstream HTTP {resp_status}"
                except httpx.TimeoutException:
                    error_class = "timeout"
                    error_message = "upstream timeout"
                    if not headers_sent:
                        resp_status = 502
                        _finalize_usage()
                        self._write_json(
                            502,
                            {"error": {"message": error_message, "type": "proxy_error"}},
                        )
                except httpx.HTTPError as exc:
                    error_class = "proxy_error"
                    error_message = f"upstream proxy error ({type(exc).__name__})"
                    if not headers_sent:
                        resp_status = 502
                        _finalize_usage()
                        self._write_json(
                            502,
                            {"error": {"message": error_message, "type": "proxy_error"}},
                        )
                finally:
                    _finalize_usage()
                    proxy._emit_span(
                        trace_id=trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        start_ns=start_ns,
                        end_ns=time.time_ns(),
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        method=method,
                        route=route_name,
                        run_id=req_run_id,
                        model=req_model,
                        role=req_role,
                        stream=is_stream,
                        status_code=resp_status,
                        error_class=error_class,
                        error_message=error_message,
                        usage=usage,
                        finish_reason=finish_reason,
                    )

            def do_GET(self) -> None:
                self._forward("GET")

            def do_POST(self) -> None:
                self._forward("POST")

            def log_message(self, format: str, *args: object) -> None:
                return None

        return _Handler

    def _emit_span(
        self,
        *,
        trace_id: str,
        span_id: str,
        parent_span_id: str | None,
        start_ns: int,
        end_ns: int,
        latency_ms: float,
        method: str,
        route: str,
        run_id: str,
        model: str,
        role: str,
        stream: bool,
        status_code: int,
        error_class: str,
        error_message: str,
        usage: dict[str, Any] | None,
        finish_reason: str,
    ) -> None:
        if self._telemetry is None:
            return

        p = int(usage.get("prompt_tokens", 0) or 0) if isinstance(usage, dict) else 0
        c = int(usage.get("completion_tokens", 0) or 0) if isinstance(usage, dict) else 0
        t = int(usage.get("total_tokens", p + c) or (p + c)) if isinstance(usage, dict) else 0
        is_err = bool(error_class) or status_code >= 400 or status_code == 0
        attrs: dict[str, Any] = {
            "evoswarm.component": "proxy",
            "http.method": method,
            "http.route": route,
            "status_code": status_code,
            "latency_ms": round(latency_ms, 3),
            "stream": stream,
            "prompt_tokens": p,
            "completion_tokens": c,
            "total_tokens": t,
            "error_class": error_class,
        }
        if run_id:
            attrs["evoswarm.run_id"] = run_id
        if model:
            attrs["model"] = model
        if role:
            attrs["role"] = role
        if finish_reason:
            attrs["finish_reason"] = finish_reason
        self._telemetry.emit_span(
            name="wsp.auth_proxy.request",
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            start_time_ns=start_ns,
            end_time_ns=end_ns,
            kind=SPAN_KIND_CLIENT,
            status_code=OTLP_STATUS_ERROR if is_err else OTLP_STATUS_OK,
            error_message=error_message[:1000] if error_message else "",
            attributes=attrs,
        )

    def _make_server(self) -> ThreadingHTTPServer:
        proxy = self

        class _DrainingHTTPServer(ThreadingHTTPServer):
            def process_request(self, request: Any, client_address: Any) -> None:
                with proxy._in_flight_cond:
                    if proxy._shutting_down:
                        should_drop = True
                    else:
                        proxy._in_flight += 1
                        should_drop = False
                if should_drop:
                    self.shutdown_request(request)
                    return
                try:
                    super().process_request(request, client_address)
                except BaseException:
                    with proxy._in_flight_cond:
                        proxy._in_flight -= 1
                        if proxy._in_flight == 0:
                            proxy._in_flight_cond.notify_all()
                    raise

            def process_request_thread(self, request: Any, client_address: Any) -> None:
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    with proxy._in_flight_cond:
                        proxy._in_flight -= 1
                        if proxy._in_flight == 0:
                            proxy._in_flight_cond.notify_all()

        return _DrainingHTTPServer((self.host, self.port), self._make_handler())

    def __enter__(self) -> Self:
        with self._in_flight_cond:
            self._shutting_down = False
        self._server = self._make_server()
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="evoswarm-llm-proxy", daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        with self._in_flight_cond:
            self._shutting_down = True
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        deadline = time.monotonic() + self.drain_timeout_s
        with self._in_flight_cond:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"HostLLMProxy shutdown timed out with {self._in_flight} "
                        "in-flight request handler(s)."
                    )
                self._in_flight_cond.wait(timeout=remaining)
        if self._owns_telemetry and self._telemetry is not None:
            self._telemetry.close()
