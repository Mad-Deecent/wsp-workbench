"""Unit tests for HostLLMProxy (auth injection + budget enforcement) and compose.yaml."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import yaml

from wsp_workbench.evolution.auth_proxy import HostLLMProxy


def test_host_llm_proxy_injects_key_and_enforces_budget() -> None:
    seen_auth: list[str | None] = []

    class _Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            seen_auth.append(self.headers.get("Authorization"))
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    u_port = upstream.server_address[1]
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{u_port}/v1",
            api_key="sk-real-secret",
            max_tokens_budget=50,
        ) as proxy:
            # First request succeeds: proxy replaces EMPTY with real host secret.
            r1 = httpx.post(
                f"{proxy.url}/chat/completions",
                headers={"Authorization": "Bearer EMPTY"},
                json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r1.status_code == 200
            assert seen_auth == ["Bearer sk-real-secret"]

            # Second request is blocked locally once cumulative tokens hit 50.
            r2 = httpx.post(
                f"{proxy.url}/chat/completions",
                headers={"Authorization": "Bearer EMPTY"},
                json={"model": "test", "messages": [{"role": "user", "content": "again"}]},
            )
            assert r2.status_code == 429
            assert r2.json()["error"]["type"] == "budget_exceeded"
            assert proxy.stats() == {
                "requests": 1,
                "prompt_tokens": 30,
                "completion_tokens": 20,
                "total_tokens": 50,
                "blocked": 1,
                "estimated_usage_requests": 0,
            }
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


def test_compose_yaml_and_dockerfile_are_valid() -> None:
    root = Path(__file__).resolve().parents[2]
    compose = yaml.safe_load((root / "compose.yaml").read_text(encoding="utf-8"))
    assert "sandbox" in compose["services"]
    assert compose["services"]["sandbox"]["build"]["dockerfile"] == "Dockerfile.sandbox"
    assert "msgboard" in compose["services"]
    dockerfile = (root / "Dockerfile.sandbox").read_text(encoding="utf-8")
    assert "FROM node:24-slim" in dockerfile
    assert 'org.opencontainers.image.source="https://github.com/Mad-Deecent/wsp-workbench"' in dockerfile
    assert "python3-numpy" in dockerfile
    assert "@earendil-works/pi-coding-agent" in dockerfile


def test_docs_svg_assets_are_valid_and_script_free() -> None:
    import xml.etree.ElementTree as ET

    assets_dir = Path(__file__).resolve().parents[2] / "docs" / "assets"
    for name in (
        "architecture.svg",
        "swarm-selection.svg",
        "ablation-results.svg",
        "causal-matrix.svg",
        "arm-i-j-factorial.svg",
    ):
        path = assets_dir / name
        assert path.exists(), f"missing {path}"
        raw = path.read_text(encoding="utf-8")
        assert "<script" not in raw.lower(), f"unexpected <script> in {name}"
        ET.fromstring(raw)


def test_host_llm_proxy_atomic_budget_blocks_concurrent_overrun() -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    release = threading.Event()

    class _SlowUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            entered.set()
            release.wait(timeout=5)
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _SlowUpstream)
    u_port = upstream.server_address[1]
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{u_port}/v1",
            max_tokens_budget=100,
        ) as proxy:

            def _call(idx: int) -> int:
                if idx == 1:
                    entered.wait(timeout=5)
                    time.sleep(0.05)
                r = httpx.post(
                    f"{proxy.url}/chat/completions",
                    json={"model": "test", "max_tokens": 100, "messages": []},
                    timeout=10,
                )
                return r.status_code

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_call, 0)
                f2 = pool.submit(_call, 1)
                status2 = f2.result()
                release.set()
                status1 = f1.result()

            assert sorted([status1, status2]) == [200, 429]
            assert proxy.stats()["blocked"] == 1
            assert proxy.stats()["total_tokens"] == 20
    finally:
        release.set()
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


def test_host_llm_proxy_streams_sse_and_counts_usage() -> None:
    seen_payloads: list[dict[str, object]] = []

    class _SSEUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            seen_payloads.append(json.loads(raw.decode("utf-8")))
            chunks = [
                'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
                'data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":20,"total_tokens":50}}\n\n',
                "data: [DONE]\n\n",
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(ch.encode("utf-8"))
                self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _SSEUpstream)
    u_port = upstream.server_address[1]
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{u_port}/v1",
            max_tokens_budget=50,
        ) as proxy:
            with httpx.stream(
                "POST",
                f"{proxy.url}/chat/completions",
                json={"model": "test", "stream": True, "messages": []},
                timeout=10,
            ) as resp:
                assert resp.status_code == 200
                text = resp.read().decode("utf-8")
            assert '"content":"hi"' in text
            assert seen_payloads[0]["stream_options"] == {"include_usage": True}
            assert proxy.stats()["total_tokens"] == 50

            blocked = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "test", "stream": True, "messages": []},
                timeout=10,
            )
            assert blocked.status_code == 429
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


def test_host_llm_proxy_estimates_prompt_and_clamps_max_tokens() -> None:
    seen_payloads: list[dict[str, object]] = []

    class _EchoUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            seen_payloads.append(json.loads(raw.decode("utf-8")))
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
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

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _EchoUpstream)
    u_port = upstream.server_address[1]
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{u_port}/v1",
            max_tokens_budget=100,
        ) as proxy:
            # Prompt ~60 chars (~20 tokens) leaves ~80 tokens, so max_tokens=500 must clamp.
            r1 = httpx.post(
                f"{proxy.url}/chat/completions",
                json={
                    "model": "test",
                    "max_tokens": 500,
                    "messages": [{"role": "user", "content": "a" * 30}],
                },
                timeout=10,
            )
            assert r1.status_code == 200
            sent_max = seen_payloads[0]["max_tokens"]
            assert isinstance(sent_max, int) and 0 < sent_max < 100

            # Huge prompt (~400 chars -> ~133 est tokens) exceeds remaining budget -> 429 pre-flight.
            r2 = httpx.post(
                f"{proxy.url}/chat/completions",
                json={
                    "model": "test",
                    "max_tokens": 10,
                    "messages": [{"role": "user", "content": "b" * 400}],
                },
                timeout=10,
            )
            assert r2.status_code == 429
            assert len(seen_payloads) == 1
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


def test_host_llm_proxy_multi_upstream_isolates_auth_and_shares_budget() -> None:
    seen_a: list[str | None] = []
    seen_b: list[str | None] = []

    def _make_handler(seen: list[str | None], tokens: int) -> type[BaseHTTPRequestHandler]:
        class _H(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                seen.append(self.headers.get("Authorization"))
                body = json.dumps(
                    {
                        "choices": [{"message": {"content": "ok"}}],
                        "usage": {
                            "prompt_tokens": tokens // 2,
                            "completion_tokens": tokens - (tokens // 2),
                            "total_tokens": tokens,
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        return _H

    up_a = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(seen_a, 40))
    up_b = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(seen_b, 40))
    t_a = threading.Thread(target=up_a.serve_forever, daemon=True)
    t_b = threading.Thread(target=up_b.serve_forever, daemon=True)
    t_a.start()
    t_b.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{up_a.server_address[1]}/v1",
            api_key="spec-secret",
            max_tokens_budget=90,
            route_upstreams={
                "synthesizer": (
                    f"http://127.0.0.1:{up_b.server_address[1]}/v1",
                    "synth-secret",
                )
            },
        ) as proxy:
            # Default route hits upstream A with spec-secret (uses 40 -> 50 left).
            r1 = httpx.post(
                f"{proxy.url}/chat/completions",
                headers={"Authorization": "Bearer EMPTY"},
                json={"model": "m-a", "max_tokens": 20, "messages": []},
                timeout=10,
            )
            assert r1.status_code == 200
            assert seen_a == ["Bearer spec-secret"]
            assert seen_b == []

            # Synthesizer route hits upstream B with synth-secret (uses 40 -> 10 left).
            r2 = httpx.post(
                f"{proxy.url_for('synthesizer')}/chat/completions",
                headers={"Authorization": "Bearer EMPTY"},
                json={"model": "m-b", "max_tokens": 20, "messages": []},
                timeout=10,
            )
            assert r2.status_code == 200
            assert seen_b == ["Bearer synth-secret"]

            # Shared budget blocks further calls across BOTH routes (total=80, est_prompt>10).
            r3 = httpx.post(
                f"{proxy.url_for('synthesizer')}/chat/completions",
                json={"model": "m-b", "max_tokens": 10, "messages": [{"role": "user", "content": "z" * 60}]},
                timeout=10,
            )
            assert r3.status_code == 429
            assert proxy.stats()["total_tokens"] == 80
            assert proxy.stats()["blocked"] == 1
    finally:
        up_a.shutdown()
        up_a.server_close()
        up_b.shutdown()
        up_b.server_close()
        t_a.join(timeout=5)
        t_b.join(timeout=5)


def test_host_llm_proxy_fail_closed_fallback_when_json_omits_usage() -> None:
    class _NoUsageJSON(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {"choices": [{"message": {"content": "x" * 90}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _NoUsageJSON)
    t = threading.Thread(target=upstream.serve_forever, daemon=True)
    t.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            max_tokens_budget=55,
        ) as proxy:
            r1 = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
                timeout=10,
            )
            assert r1.status_code == 200
            stats = proxy.stats()
            assert stats["completion_tokens"] == 30
            assert stats["prompt_tokens"] >= 1
            assert stats["total_tokens"] == stats["prompt_tokens"] + stats["completion_tokens"]
            assert stats["estimated_usage_requests"] == 1

            # Next request should be blocked because fallback charged ~42+ tokens against 55 budget.
            r2 = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "test", "messages": [{"role": "user", "content": "y" * 60}]},
                timeout=10,
            )
            assert r2.status_code == 429
            assert proxy.stats()["blocked"] == 1
    finally:
        upstream.shutdown()
        upstream.server_close()
        t.join(timeout=5)


def test_host_llm_proxy_fail_closed_fallback_when_sse_omits_usage() -> None:
    class _NoUsageSSE(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            chunks = [
                'data: {"choices":[{"delta":{"content":"' + ("a" * 45) + '"}}]}\n\n',
                'data: {"choices":[{"delta":{"reasoning_content":"' + ("b" * 45) + '"}}]}\n\n',
                "data: [DONE]\n\n",
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(ch.encode("utf-8"))
                self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _NoUsageSSE)
    t = threading.Thread(target=upstream.serve_forever, daemon=True)
    t.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            max_tokens_budget=55,
        ) as proxy:
            with httpx.stream(
                "POST",
                f"{proxy.url}/chat/completions",
                json={"model": "test", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                timeout=10,
            ) as resp:
                assert resp.status_code == 200
                _ = resp.read()
            stats = proxy.stats()
            assert stats["completion_tokens"] == 30
            assert stats["prompt_tokens"] >= 1
            assert stats["total_tokens"] == stats["prompt_tokens"] + stats["completion_tokens"]
            assert stats["estimated_usage_requests"] == 1

            r2 = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "test", "messages": [{"role": "user", "content": "z" * 60}]},
                timeout=10,
            )
            assert r2.status_code == 429
            assert proxy.stats()["blocked"] == 1
    finally:
        upstream.shutdown()
        upstream.server_close()
        t.join(timeout=5)


@pytest.mark.parametrize(
    "bad_usage",
    [
        {"prompt_tokens": 100},
        {"completion_tokens": 50},
        {"prompt_tokens": True, "completion_tokens": 5},
        {"prompt_tokens": -1, "completion_tokens": 5},
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 99},
        {},
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_host_llm_proxy_marks_partial_or_invalid_usage_estimated(
    bad_usage: dict[str, object], stream: bool
) -> None:
    class _BadUsageHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if stream:
                chunks = [
                    'data: {"choices":[{"delta":{"content":"hello world"}}]}\n\n',
                    f'data: {json.dumps({"choices": [], "usage": bad_usage})}\n\n',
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
                        "choices": [{"message": {"content": "hello world"}}],
                        "usage": bad_usage,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _BadUsageHandler)
    t = threading.Thread(target=upstream.serve_forever, daemon=True)
    t.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
        ) as proxy:
            if stream:
                with httpx.stream(
                    "POST",
                    f"{proxy.url}/chat/completions",
                    json={
                        "model": "test",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                    timeout=10,
                ) as resp:
                    assert resp.status_code == 200
                    _ = resp.read()
            else:
                resp = httpx.post(
                    f"{proxy.url}/chat/completions",
                    json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=10,
                )
                assert resp.status_code == 200
            stats = proxy.stats()
            assert stats["estimated_usage_requests"] == 1
            assert stats["total_tokens"] > 0
    finally:
        upstream.shutdown()
        upstream.server_close()
        t.join(timeout=5)


@pytest.mark.parametrize(
    ("exc_factory", "expected_error_class", "expected_message"),
    [
        (
            lambda msg: httpx.ReadTimeout(msg),
            "timeout",
            "upstream timeout",
        ),
        (
            lambda msg: httpx.ConnectError(msg),
            "proxy_error",
            "upstream proxy error (ConnectError)",
        ),
    ],
)
def test_host_llm_proxy_redacts_secrets_in_errors_otlp_jsonl_and_502(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: object,
    expected_error_class: str,
    expected_message: str,
) -> None:
    from wsp_workbench.telemetry import TelemetryExporter

    default_secret = "sk-default-ultra-secret-111"
    route_secret = "a b/c"
    route_secret_plus = "a+b%2Fc"
    route_secret_pct20 = "a%20b%2fc"
    bearer_tok = "eyJhbGciOi.secret.bearer.tok"
    basic_tok = "dXNlcjpwYXNzd29yZA=="
    token_hdr_secret = "dummy"
    userinfo_secret = "uinfo-pass-secret-333"
    query_secret = "qparam-secret-444"
    token_secret = "qtoken-secret-555"

    leaked_msg = (
        f"upstream failed at https://:{token_hdr_secret}@example.invalid "
        f"and https://svc:{userinfo_secret}@example.invalid:8443/v1/chat"
        f"?api_key={query_secret}&access_token={token_secret}&model=m1 "
        f"with Authorization: Token {token_hdr_secret}, Bearer {bearer_tok}, Basic {basic_tok}, "
        f"keys {default_secret}, {route_secret}, {route_secret_plus}, {route_secret_pct20}"
    )

    forbidden_values = (
        default_secret,
        route_secret,
        route_secret_plus,
        route_secret_pct20,
        bearer_tok,
        basic_tok,
        token_hdr_secret,
        userinfo_secret,
        query_secret,
        token_secret,
        "example.invalid",
    )

    # Ensure raw exception containing all secrets never leaks via 502, JSONL, or OTLP.
    received_otlp: list[bytes] = []

    class _Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            received_otlp.append(self.rfile.read(length))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            return None

    collector = ThreadingHTTPServer(("127.0.0.1", 0), _Collector)
    c_thread = threading.Thread(target=collector.serve_forever, daemon=True)
    c_thread.start()

    events_path = tmp_path / f"events-{expected_error_class}.jsonl"
    real_stream = httpx.Client.stream

    def _failing_stream(self: httpx.Client, method: str, url: str, **kwargs: object) -> object:
        if "example.invalid" in str(url):
            raise exc_factory(leaked_msg)  # type: ignore[operator]
        return real_stream(self, method, url, **kwargs)

    monkeypatch.setattr(httpx.Client, "stream", _failing_stream)

    try:
        emitter = TelemetryExporter(
            otlp_endpoint=f"http://127.0.0.1:{collector.server_address[1]}/v1/traces",
            service_name="evoswarm-redact-test",
            events_jsonl=events_path,
        )
        with HostLLMProxy(
            upstream_base_url="https://example.invalid:8443/v1",
            api_key=default_secret,
            route_upstreams={"alt": ("https://alt.invalid:8443/v1", route_secret)},
            telemetry=emitter,
        ) as proxy:
            resp = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "m1", "messages": [{"role": "user", "content": "hi"}]},
                timeout=10,
            )
        assert emitter.flush(timeout_s=5.0)
        emitter.close()

        assert resp.status_code == 502
        body_text = resp.text
        jsonl_text = events_path.read_text(encoding="utf-8")
        otlp_text = b"\n".join(received_otlp).decode("utf-8")

        assert resp.json()["error"]["message"] == expected_message
        jsonl_ev = json.loads(jsonl_text.strip())
        assert jsonl_ev["error_class"] == expected_error_class
        assert jsonl_ev["error_message"] == expected_message
        assert len(received_otlp) == 1
        otlp_span = json.loads(otlp_text)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        assert otlp_span["status"]["message"] == expected_message

        for surface_name, surface in (
            ("502_body", body_text),
            ("jsonl", jsonl_text),
            ("otlp", otlp_text),
        ):
            for forbidden in forbidden_values:
                assert forbidden not in surface, f"secret leaked in {surface_name}: {forbidden}"
    finally:
        collector.shutdown()
        collector.server_close()
        c_thread.join(timeout=5)


@pytest.mark.parametrize("done_line", ["data: [DONE]", "data:[DONE]"])
def test_host_llm_proxy_records_sse_usage_before_done_exactly_once(
    monkeypatch: pytest.MonkeyPatch, done_line: str
) -> None:
    record_calls: list[dict[str, int] | None] = []
    stats_seen_at_done: list[dict[str, int]] = []

    class _SSEHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            chunks = [
                'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
                'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}\n\n',
                f"{done_line}\n\n",
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(ch.encode("utf-8"))
                self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
    t = threading.Thread(target=upstream.serve_forever, daemon=True)
    t.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            max_tokens_budget=100,
        ) as proxy:
            orig_release = proxy._release_and_record

            def _spy_release(reserved: int, usage: dict[str, int] | None, *, usage_estimated: bool = False) -> None:
                record_calls.append(usage)
                orig_release(reserved, usage, usage_estimated=usage_estimated)

            monkeypatch.setattr(proxy, "_release_and_record", _spy_release)
            with httpx.stream(
                "POST",
                f"{proxy.url}/chat/completions",
                json={"model": "test", "stream": True, "messages": []},
                timeout=10,
            ) as resp:
                assert resp.status_code == 200
                for line in resp.iter_lines():
                    if line.strip() == done_line:
                        stats_seen_at_done.append(proxy.stats())
            assert len(stats_seen_at_done) == 1
            assert stats_seen_at_done[0]["total_tokens"] == 20
            assert len(record_calls) == 1
    finally:
        upstream.shutdown()
        upstream.server_close()
        t.join(timeout=5)


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: httpx.ReadTimeout("timed out"),
        lambda: httpx.ConnectError("refused"),
    ],
)
def test_host_llm_proxy_releases_reservation_before_502_write_exactly_once(
    monkeypatch: pytest.MonkeyPatch, exc_factory: object
) -> None:
    record_calls: list[int] = []
    attempt = 0

    class _OkHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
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

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    t = threading.Thread(target=upstream.serve_forever, daemon=True)
    t.start()
    real_stream = httpx.Client.stream

    def _fail_once(self: httpx.Client, method: str, url: str, **kwargs: object) -> object:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            raise exc_factory()  # type: ignore[operator]
        return real_stream(self, method, url, **kwargs)

    monkeypatch.setattr(httpx.Client, "stream", _fail_once)
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            max_tokens_budget=100,
        ) as proxy:
            orig_release = proxy._release_and_record

            def _spy_release(reserved: int, usage: dict[str, int] | None, *, usage_estimated: bool = False) -> None:
                record_calls.append(reserved)
                orig_release(reserved, usage, usage_estimated=usage_estimated)

            monkeypatch.setattr(proxy, "_release_and_record", _spy_release)
            # First request takes almost the entire budget as reservation, then fails -> 502.
            r1 = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "test", "max_tokens": 90, "messages": []},
                timeout=10,
            )
            assert r1.status_code == 502
            assert proxy._reserved_tokens == 0
            assert len(record_calls) == 1
            # Immediate retry with max_tokens=90 MUST succeed (no spurious 429 from stale reservation).
            r2 = httpx.post(
                f"{proxy.url}/chat/completions",
                json={"model": "test", "max_tokens": 90, "messages": []},
                timeout=10,
            )
            assert r2.status_code == 200
            assert len(record_calls) == 2
            assert proxy.stats()["total_tokens"] == 10
    finally:
        upstream.shutdown()
        upstream.server_close()
        t.join(timeout=5)


@pytest.mark.parametrize(
    ("reasons", "expected"),
    [
        (["stop", "length"], "length"),
        (["length", "stop"], "stop"),
    ],
)
def test_host_llm_proxy_records_last_non_empty_sse_finish_reason(
    tmp_path: Path, reasons: list[str], expected: str
) -> None:
    events_path = tmp_path / f"events-{'-'.join(reasons)}.jsonl"

    class _MultiFinishSSE(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            chunks = [
                'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n\n',
                f'data: {json.dumps({"choices": [{"delta": {}, "finish_reason": reasons[0]}]})}\n\n',
                f'data: {json.dumps({"choices": [{"delta": {}, "finish_reason": reasons[1]}]})}\n\n',
                'data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":4,"total_tokens":12}}\n\n',
                "data: [DONE]\n\n",
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(ch.encode("utf-8"))
                self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MultiFinishSSE)
    t = threading.Thread(target=upstream.serve_forever, daemon=True)
    t.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            events_jsonl=events_path,
        ) as proxy:
            with httpx.stream(
                "POST",
                f"{proxy.url}/chat/completions",
                json={"model": "test", "stream": True, "messages": []},
                timeout=10,
            ) as resp:
                assert resp.status_code == 200
                _ = resp.read()
        ev = json.loads(events_path.read_text(encoding="utf-8").strip())
        assert ev["finish_reason"] == expected
        assert ev["total_tokens"] == 12
    finally:
        upstream.shutdown()
        upstream.server_close()
        t.join(timeout=5)


def test_host_llm_proxy_stop_drains_in_flight_emit_span_before_closing_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`HostLLMProxy.__exit__` must wait for handlers still in `_emit_span` before closing telemetry."""
    events_path = tmp_path / "events.jsonl"
    entered_emit = threading.Event()
    release_emit = threading.Event()

    class _FastStub(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FastStub)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    try:
        proxy = HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            events_jsonl=events_path,
            run_id="drain-test",
        )
        orig_emit = proxy._emit_span

        def _gated_emit(*args: object, **kwargs: object) -> None:
            entered_emit.set()
            assert release_emit.wait(timeout=5.0), "test gate was never released"
            orig_emit(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(proxy, "_emit_span", _gated_emit)
        proxy.__enter__()
        serve_thread = proxy._thread
        assert serve_thread is not None
        resp = httpx.post(
            f"{proxy.url}/chat/completions",
            json={"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
            timeout=10,
        )
        assert resp.status_code == 200
        assert entered_emit.wait(timeout=5.0), "handler never reached _emit_span"

        exit_done = threading.Event()

        def _exit_proxy() -> None:
            try:
                proxy.__exit__(None, None, None)
            finally:
                exit_done.set()

        closer = threading.Thread(target=_exit_proxy, daemon=True)
        closer.start()
        # Wait until the HTTP serving thread has ACTUALLY exited so removing the
        # in-flight drain deterministically causes `__exit__` to return early here.
        serve_thread.join(timeout=5.0)
        assert not serve_thread.is_alive(), "serve_forever thread did not stop"
        assert not exit_done.wait(timeout=0.15)
        release_emit.set()
        assert exit_done.wait(timeout=5.0)
        closer.join(timeout=5.0)

        lines = [ln for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        reqs = [json.loads(ln) for ln in lines if json.loads(ln).get("name") == "wsp.auth_proxy.request"]
        assert len(reqs) == 1
        assert reqs[0]["finish_reason"] == "length"
    finally:
        release_emit.set()
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=5)


def test_host_llm_proxy_stop_raises_timeout_when_in_flight_handler_hangs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`HostLLMProxy.__exit__` must fail closed with `TimeoutError` if drain expires."""
    events_path = tmp_path / "events-timeout.jsonl"
    entered_emit = threading.Event()
    release_emit = threading.Event()

    class _FastStub(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FastStub)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    proxy: HostLLMProxy | None = None
    try:
        proxy = HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            events_jsonl=events_path,
            drain_timeout_s=0.15,
            run_id="drain-timeout-test",
        )
        orig_emit = proxy._emit_span

        def _gated_emit(*args: object, **kwargs: object) -> None:
            entered_emit.set()
            assert release_emit.wait(timeout=5.0), "test gate was never released"
            orig_emit(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(proxy, "_emit_span", _gated_emit)
        proxy.__enter__()
        resp = httpx.post(
            f"{proxy.url}/chat/completions",
            json={"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
            timeout=10,
        )
        assert resp.status_code == 200
        assert entered_emit.wait(timeout=5.0)
        with pytest.raises(TimeoutError, match=r"timed out with 1 in-flight"):
            proxy.__exit__(None, None, None)
    finally:
        release_emit.set()
        if proxy is not None:
            with proxy._in_flight_cond:
                proxy._in_flight_cond.wait_for(lambda: proxy._in_flight == 0, timeout=5.0)
            if proxy._owns_telemetry and proxy._telemetry is not None:
                proxy._telemetry.close()
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=5)


def test_host_llm_proxy_stop_drains_accepted_handler_before_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Handlers accepted before shutdown must be counted and drained even before `_forward`."""
    events_path = tmp_path / "events-pre-forward.jsonl"
    entered_do_post = threading.Event()
    release_do_post = threading.Event()
    client_statuses: list[int] = []
    client_errors: list[BaseException] = []

    class _FastStub(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FastStub)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    client_thread: threading.Thread | None = None
    try:
        proxy = HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            events_jsonl=events_path,
            run_id="pre-forward-drain-test",
        )
        orig_make_handler = proxy._make_handler

        def _gated_make_handler() -> type[BaseHTTPRequestHandler]:
            base_cls = orig_make_handler()

            class _GatedHandler(base_cls):  # type: ignore[valid-type, misc]
                def do_POST(self) -> None:
                    entered_do_post.set()
                    assert release_do_post.wait(timeout=5.0), "test gate was never released"
                    super().do_POST()

            return _GatedHandler

        monkeypatch.setattr(proxy, "_make_handler", _gated_make_handler)
        proxy.__enter__()
        serve_thread = proxy._thread
        assert serve_thread is not None

        def _send() -> None:
            try:
                resp = httpx.post(
                    f"{proxy.url}/chat/completions",
                    json={"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=10.0,
                )
                client_statuses.append(resp.status_code)
            except BaseException as exc:  # pragma: no cover - asserted empty below
                client_errors.append(exc)

        client_thread = threading.Thread(target=_send, daemon=True)
        client_thread.start()
        assert entered_do_post.wait(timeout=5.0), "handler never reached do_POST"

        exit_done = threading.Event()

        def _exit_proxy() -> None:
            try:
                proxy.__exit__(None, None, None)
            finally:
                exit_done.set()

        closer = threading.Thread(target=_exit_proxy, daemon=True)
        closer.start()
        serve_thread.join(timeout=5.0)
        assert not serve_thread.is_alive(), "serve_forever thread did not stop"
        assert not exit_done.wait(timeout=0.15), "shutdown exited before pre-_forward handler finished"
        release_do_post.set()
        assert exit_done.wait(timeout=5.0)
        closer.join(timeout=5.0)
        client_thread.join(timeout=5.0)

        assert not client_errors
        assert client_statuses == [200]
        assert proxy.stats() == {
            "requests": 1,
            "prompt_tokens": 40,
            "completion_tokens": 25,
            "total_tokens": 65,
            "blocked": 0,
            "estimated_usage_requests": 0,
        }
    finally:
        release_do_post.set()
        if client_thread is not None:
            client_thread.join(timeout=5.0)
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=5)


def test_host_llm_proxy_seals_admission_after_shutdown_begins(tmp_path: Path) -> None:
    """Connections dispatched after `_shutting_down` is sealed must be dropped without forwarding."""
    import socket

    upstream_hits = 0

    class _CountingStub(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal upstream_hits
            upstream_hits += 1
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _CountingStub)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()
    proxy = HostLLMProxy(
        upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
        events_jsonl=tmp_path / "events-sealed.jsonl",
        run_id="sealed-admission-test",
    )
    proxy.__enter__()
    server = proxy._server
    assert server is not None
    try:
        with proxy._in_flight_cond:
            proxy._shutting_down = True
        s1, s2 = socket.socketpair()
        try:
            s2.sendall(
                b"POST /v1/chat/completions HTTP/1.0\r\n"
                b"Content-Length: 2\r\n\r\n{}"
            )
            server.process_request(s1, ("127.0.0.1", 0))
            try:
                assert s2.recv(1024) == b""
            except ConnectionResetError:
                pass
        finally:
            s2.close()
        with proxy._in_flight_cond:
            assert proxy._in_flight == 0
        assert upstream_hits == 0
        assert proxy.stats()["requests"] == 0
        assert proxy.stats()["total_tokens"] == 0
    finally:
        proxy.__exit__(None, None, None)
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=5)
