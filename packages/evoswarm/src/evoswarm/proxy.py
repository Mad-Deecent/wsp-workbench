"""Host-side zero-secret LLM auth & token-budget proxy for local and Docker sandboxes.

Keeps API keys strictly on the host: sandboxed agents talk to the proxy with
`apiKey: EMPTY`, while the proxy injects `Authorization: Bearer <key>` on the
host, tracks cumulative token usage, and enforces an optional hard budget cap.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
from collections.abc import Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

import httpx

from evoswarm.telemetry import (
    SPAN_KIND_CLIENT,
    STATUS_ERROR,
    STATUS_OK,
    TelemetryEmitter,
    child_trace_context,
)

_AUTH_HEADER_RE = re.compile(
    r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?)((?:(?:bearer|basic)\s+)?[^\s,;\"'<>]+)"
)
_AUTH_SCHEME_RE = re.compile(
    r"(?i)\b(bearer|basic)\s+[^\s,;\"'<>]+"
)
_URL_USERINFO_RE = re.compile(
    r"(https?://)([^/\s:@?#]+(?::[^/\s@?#]*)?)@"
)
_SENSITIVE_QUERY_RE = re.compile(
    r"(?i)([?&](?:api_key|access_token|token|secret|key)=)([^&\s#'\"<>]+)"
)


def _sanitize_error_message(text: str, *, secrets: Iterable[str] = ()) -> str:
    """Redact configured secrets, auth headers/tokens, URL userinfo, and secret query params."""
    if not text:
        return ""
    sanitized = str(text)
    unique_secrets = sorted(
        {s for s in secrets if s and s != "EMPTY"},
        key=len,
        reverse=True,
    )
    for secret in unique_secrets:
        if secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED]")
        encoded = urllib.parse.quote(secret, safe="")
        if encoded and encoded != secret and encoded in sanitized:
            sanitized = sanitized.replace(encoded, "[REDACTED]")
    sanitized = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _AUTH_SCHEME_RE.sub(r"\1 [REDACTED]", sanitized)
    sanitized = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", sanitized)
    sanitized = _SENSITIVE_QUERY_RE.sub(r"\1[REDACTED]", sanitized)
    return sanitized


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
        route_upstreams: dict[str, tuple[str, str]] | None = None,
        telemetry: TelemetryEmitter | None = None,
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
        self.run_id = run_id

        self._owns_telemetry = False
        if telemetry is not None:
            self._telemetry: TelemetryEmitter | None = telemetry
        else:
            self._telemetry = TelemetryEmitter.from_env(
                otlp_endpoint=otlp_endpoint,
                service_name=service_name,
                events_jsonl=events_jsonl,
                run_id=run_id,
            )
            self._owns_telemetry = self._telemetry is not None

        self._lock = threading.Lock()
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

    def _configured_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self._api_key and self._api_key != "EMPTY":
            secrets.append(self._api_key)
        for _url, key in self._route_upstreams.values():
            if key and key != "EMPTY":
                secrets.append(key)
        return tuple(secrets)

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
        if base.endswith("/v1") and effective_path.startswith("/v1/"):
            return f"{base}{effective_path[3:]}", key, route_name
        return f"{base}{effective_path}", key, route_name

    def _target_url(self, request_path: str) -> str:
        url, _key, _route = self._resolve_upstream(request_path)
        return url

    @staticmethod
    def _estimate_prompt_tokens(parsed: dict[str, Any] | None, raw_body: bytes | None) -> int:
        """Conservative prompt token estimate (~3 chars/token) before admitting a request."""
        if isinstance(parsed, dict):
            if "messages" in parsed:
                text = json.dumps(parsed["messages"], ensure_ascii=False)
                return max(1, len(text) // 3)
            if "prompt" in parsed:
                text = json.dumps(parsed["prompt"], ensure_ascii=False)
                return max(1, len(text) // 3)
        if raw_body:
            return max(1, len(raw_body) // 3)
        return 1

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
    def _extract_finish_reason_json(data: bytes) -> str:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return ""
        if not isinstance(parsed, dict):
            return ""
        for choice in parsed.get("choices") or []:
            if isinstance(choice, dict):
                fr = choice.get("finish_reason")
                if isinstance(fr, str) and fr:
                    return fr
        return ""

    @staticmethod
    def _parse_sse_finish_reason(line: str) -> str:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return ""
        payload = stripped[5:].strip()
        if not payload or payload == "[DONE]":
            return ""
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return ""
        if not isinstance(parsed, dict):
            return ""
        for choice in parsed.get("choices") or []:
            if isinstance(choice, dict):
                fr = choice.get("finish_reason")
                if isinstance(fr, str) and fr:
                    return fr
        return ""

    @staticmethod
    def _classify_http_error(status_code: int) -> str:
        if status_code == 429:
            return "rate_limited"
        if status_code >= 500:
            return "upstream_error"
        if status_code >= 400:
            return "client_error"
        return ""

    @staticmethod
    def _is_non_neg_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    @classmethod
    def _extract_complete_usage(cls, usage_obj: Any) -> dict[str, int] | None:
        """Return normalized token usage only when prompt, completion, and total are complete and valid."""
        if not isinstance(usage_obj, dict):
            return None
        prompt = usage_obj.get("prompt_tokens")
        completion = usage_obj.get("completion_tokens")
        if not (cls._is_non_neg_int(prompt) and cls._is_non_neg_int(completion)):
            return None
        expected_total = prompt + completion
        total = usage_obj.get("total_tokens")
        if total is not None and (not cls._is_non_neg_int(total) or total != expected_total):
            return None
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": expected_total,
        }

    @classmethod
    def _extract_usage_json(cls, data: bytes) -> dict[str, int] | None:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        usage = parsed.get("usage") if isinstance(parsed, dict) else None
        return cls._extract_complete_usage(usage)

    @classmethod
    def _parse_sse_usage(cls, line: str) -> dict[str, int] | None:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return None
        payload = stripped[5:].strip()
        if not payload or payload == "[DONE]":
            return None
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return None
        usage = parsed.get("usage") if isinstance(parsed, dict) else None
        return cls._extract_complete_usage(usage)

    @staticmethod
    def _extract_sse_delta_chars(line: str) -> int:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return 0
        payload = stripped[5:].strip()
        if not payload or payload == "[DONE]":
            return 0
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return 0
        if not isinstance(parsed, dict):
            return 0
        total = 0
        for choice in parsed.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                for key in ("content", "reasoning_content"):
                    val = delta.get(key)
                    if isinstance(val, str):
                        total += len(val)
                tool_calls = delta.get("tool_calls")
                if tool_calls:
                    total += len(json.dumps(tool_calls, ensure_ascii=False))
            elif isinstance(choice.get("text"), str):
                total += len(choice["text"])
        return total

    @staticmethod
    def _estimate_completion_tokens_json(data: bytes) -> int:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return max(1, len(data) // 4)
        if not isinstance(parsed, dict):
            return max(1, len(data) // 4)
        total_chars = 0
        for choice in parsed.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            msg = choice.get("message")
            if isinstance(msg, dict):
                for key in ("content", "reasoning_content"):
                    val = msg.get(key)
                    if isinstance(val, str):
                        total_chars += len(val)
                tool_calls = msg.get("tool_calls")
                if tool_calls:
                    total_chars += len(json.dumps(tool_calls, ensure_ascii=False))
            elif isinstance(choice.get("text"), str):
                total_chars += len(choice["text"])
        if total_chars > 0:
            return max(1, total_chars // 3)
        return max(1, len(data) // 4)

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
                    est_prompt = proxy._estimate_prompt_tokens(parsed, body)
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

                usage: dict[str, Any] | None = None
                resp_status = 0
                sse_completion_chars = 0
                sse_raw_bytes = 0
                json_content = b""
                headers_sent = False
                finish_reason = ""
                error_class = ""
                error_message = ""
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
                                sse_raw_bytes += len(line.encode("utf-8"))
                                sse_completion_chars += proxy._extract_sse_delta_chars(line)
                                chunk_usage = proxy._parse_sse_usage(line)
                                if chunk_usage is not None:
                                    usage = chunk_usage
                                chunk_fr = proxy._parse_sse_finish_reason(line)
                                if chunk_fr:
                                    finish_reason = chunk_fr
                                self.wfile.write((line + "\n").encode("utf-8"))
                                self.wfile.flush()
                        else:
                            content = resp.read()
                            json_content = content
                            if 200 <= resp.status_code < 300 and "json" in content_type.lower():
                                usage = proxy._extract_usage_json(content)
                                finish_reason = proxy._extract_finish_reason_json(content)
                            self.send_response(resp.status_code)
                            self.send_header("Content-Type", content_type)
                            self.send_header("Content-Length", str(len(content)))
                            self.end_headers()
                            headers_sent = True
                            self.wfile.write(content)
                        if resp_status >= 400:
                            error_class = proxy._classify_http_error(resp_status)
                            error_message = f"upstream HTTP {resp_status}"
                except httpx.TimeoutException as exc:
                    error_class = "timeout"
                    error_message = _sanitize_error_message(
                        str(exc), secrets=proxy._configured_secrets()
                    )
                    if not headers_sent:
                        resp_status = 502
                        self._write_json(
                            502,
                            {"error": {"message": error_message, "type": "proxy_error"}},
                        )
                except httpx.HTTPError as exc:
                    error_class = "proxy_error"
                    error_message = _sanitize_error_message(
                        str(exc), secrets=proxy._configured_secrets()
                    )
                    if not headers_sent:
                        resp_status = 502
                        self._write_json(
                            502,
                            {"error": {"message": error_message, "type": "proxy_error"}},
                        )
                finally:
                    if method == "POST":
                        usage_estimated = False
                        if usage is None and 200 <= resp_status < 300:
                            usage_estimated = True
                            if sse_raw_bytes > 0:
                                est_comp = (
                                    max(1, sse_completion_chars // 3)
                                    if sse_completion_chars > 0
                                    else max(1, sse_raw_bytes // 6)
                                )
                            else:
                                est_comp = proxy._estimate_completion_tokens_json(json_content)
                            usage = {
                                "prompt_tokens": est_prompt,
                                "completion_tokens": est_comp,
                                "total_tokens": est_prompt + est_comp,
                            }
                        proxy._release_and_record(
                            reserved, usage, usage_estimated=usage_estimated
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
        from evoswarm.telemetry import SpanRecord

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
        safe_error = (
            _sanitize_error_message(error_message, secrets=self._configured_secrets())[:1000]
            if error_message
            else ""
        )
        self._telemetry.emit_span(
            SpanRecord(
                name="evoswarm.proxy.request",
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                start_ns=start_ns,
                end_ns=end_ns,
                kind=SPAN_KIND_CLIENT,
                status_code=STATUS_ERROR if is_err else STATUS_OK,
                error_message=safe_error,
                attributes=attrs,
            )
        )

    def __enter__(self) -> Self:
        self._server = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="evoswarm-llm-proxy", daemon=True
        )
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
        if self._owns_telemetry and self._telemetry is not None:
            self._telemetry.close()
