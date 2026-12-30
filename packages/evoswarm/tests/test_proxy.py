"""Unit tests for HostLLMProxy (auth injection + budget enforcement) and compose.yaml."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import yaml

from evoswarm.proxy import HostLLMProxy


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
    root = Path(__file__).resolve().parents[1]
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

    assets_dir = Path(__file__).resolve().parents[1] / "docs" / "assets"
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
