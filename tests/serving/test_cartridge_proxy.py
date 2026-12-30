"""Offline unit & concurrency tests for the decoupled cartridge routing proxy (`wsp proxy`)."""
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

import pytest
import torch
import yaml
from safetensors.torch import save_file

from wsp_workbench.serving.proxy import (
    BackendConfig,
    CartridgeProxyServer,
    CartridgeResolver,
    CartridgeSecurityError,
    ProxyConfig,
    RouteSpec,
    load_proxy_config,
    validate_cartridge_dir,
)


def _make_dummy_cartridge(directory: Path, marker: str = "v1") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    save_file({"base_model.model.layer.0.lora_A.weight": torch.zeros((4, 8), dtype=torch.float16)}, str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 4, "marker": marker}), encoding="utf-8"
    )
    return directory


class _MockVLLM:
    """Thread-safe mock multi-LoRA vLLM server supporting load/unload/models/chat/SSE."""

    def __init__(
        self,
        *,
        base_model: str = "mock-base-1.5b",
        load_delay_s: float = 0.0,
        stream_gate: threading.Event | None = None,
        stream_started: threading.Event | None = None,
    ) -> None:
        self.base_model = base_model
        self.load_delay_s = load_delay_s
        self.stream_gate = stream_gate
        self.stream_started = stream_started
        self.lock = threading.Lock()
        self.loaded: dict[str, str] = {}
        self.load_calls: list[str] = []
        self.unload_calls: list[str] = []
        self.events: list[tuple[str, str]] = []
        self.chat_models: list[str] = []
        self.seen_auth: list[str | None] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> _MockVLLM:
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
                    name = body["lora_name"]
                    if mock.load_delay_s > 0:
                        time.sleep(mock.load_delay_s)
                    with mock.lock:
                        mock.loaded[name] = body["lora_path"]
                        mock.load_calls.append(name)
                        mock.events.append(("load", name))
                    self._reply(200, {"status": "loaded", "lora_name": name})
                    return
                if path == "/v1/unload_lora_adapter":
                    name = body["lora_name"]
                    with mock.lock:
                        mock.loaded.pop(name, None)
                        mock.unload_calls.append(name)
                        mock.events.append(("unload", name))
                    self._reply(200, {"status": "unloaded", "lora_name": name})
                    return
                if path == "/v1/chat/completions":
                    model = body.get("model", "")
                    with mock.lock:
                        mock.chat_models.append(model)
                        mock.seen_auth.append(self.headers.get("Authorization"))
                        if model != mock.base_model and model not in mock.loaded:
                            self._reply(404, {"error": f"model {model} not loaded"})
                            return
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(
                            f'data: {json.dumps({"model": model, "choices": [{"delta": {"content": "part1"}}]})}\n\n'.encode()
                        )
                        self.wfile.flush()
                        if mock.stream_started is not None:
                            mock.stream_started.set()
                        if mock.stream_gate is not None:
                            mock.stream_gate.wait(timeout=5)
                        self.wfile.write(
                            f'data: {json.dumps({"model": model, "choices": [{"delta": {"content": "part2"}}]})}\n\n'.encode()
                        )
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        with mock.lock:
                            mock.events.append(("stream_done", model))
                        return
                    self._reply(
                        200,
                        {
                            "model": model,
                            "choices": [{"message": {"content": f"ok:{model}"}}],
                            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                        },
                    )
                    return
                self._reply(404, {"error": f"unknown path {path}"})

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


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any], dict[str, str]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw), dict(exc.headers.items())


def _http_get_json(url: str) -> tuple[int, dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_cold_miss_single_load_under_concurrency(tmp_path: Path) -> None:
    cart_dir = _make_dummy_cartridge(tmp_path / "cart_a", marker="a")
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM(load_delay_s=0.1) as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, api_key="bk-secret", max_loras=4),),
            routes={"role/explorer": RouteSpec(name="role/explorer", path=str(cart_dir))},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            def _call(_: int) -> tuple[int, dict[str, Any]]:
                code, body, _ = _http_post_json(
                    f"{proxy.url}/chat/completions",
                    {"model": "role/explorer", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"Authorization": "Bearer client-token-should-be-stripped"},
                )
                return code, body

            with ThreadPoolExecutor(max_workers=8) as ex:
                results = list(ex.map(_call, range(8)))

            assert all(code == 200 for code, _ in results)
            assert len(backend.load_calls) == 1
            assert backend.seen_auth == ["Bearer bk-secret"] * 8
            _, slots = _http_get_json(f"{proxy.admin_url}/admin/slots")
            assert slots["pool"]["misses"] == 1
            assert slots["pool"]["hits"] == 7


def test_lru_eviction_respects_inflight_requests(tmp_path: Path) -> None:
    c1 = _make_dummy_cartridge(tmp_path / "c1", marker="1")
    c2 = _make_dummy_cartridge(tmp_path / "c2", marker="2")
    c3 = _make_dummy_cartridge(tmp_path / "c3", marker="3")
    started = threading.Event()
    release = threading.Event()
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM(stream_started=started, stream_gate=release) as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
            routes={
                "r1": RouteSpec(name="r1", path=str(c1)),
                "r2": RouteSpec(name="r2", path=str(c2)),
                "r3": RouteSpec(name="r3", path=str(c3)),
            },
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            # Start slow stream on r1 (occupies slot 0 with inflight=1).
            def _stream_r1() -> str:
                req = urllib.request.Request(
                    f"{proxy.url}/chat/completions",
                    data=json.dumps({"model": "r1", "stream": True, "messages": []}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.read().decode("utf-8")

            with ThreadPoolExecutor(max_workers=2) as ex:
                fut_r1 = ex.submit(_stream_r1)
                assert started.wait(timeout=5)

                # Fill slot 1 with idle r2.
                code2, _, _ = _http_post_json(
                    f"{proxy.url}/chat/completions", {"model": "r2", "messages": []}
                )
                assert code2 == 200

                # Request r3: must evict idle r2 (NOT active r1 even though r1 is older!).
                code3, _, _ = _http_post_json(
                    f"{proxy.url}/chat/completions", {"model": "r3", "messages": []}
                )
                assert code3 == 200
                r2_lora = resolver.resolve(cfg.routes["r2"]).lora_name
                r1_lora = resolver.resolve(cfg.routes["r1"]).lora_name
                assert backend.unload_calls == [r2_lora]
                assert r1_lora in backend.loaded

                # Start stream on r3 so BOTH slots are active, then try r2 -> 429 Retry-After: 1.
                started3 = threading.Event()
                backend.stream_started = started3

                def _stream_r3() -> str:
                    req = urllib.request.Request(
                        f"{proxy.url}/chat/completions",
                        data=json.dumps({"model": "r3", "stream": True, "messages": []}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        return resp.read().decode("utf-8")

                fut_r3 = ex.submit(_stream_r3)
                assert started3.wait(timeout=5)

                code_busy, busy_body, busy_hdrs = _http_post_json(
                    f"{proxy.url}/chat/completions", {"model": "r2", "messages": []}
                )
                assert code_busy == 429
                assert busy_body["error"]["type"] == "slots_busy"
                assert busy_hdrs.get("Retry-After") == "1"

                release.set()
                assert "part2" in fut_r1.result()
                assert "part2" in fut_r3.result()


def test_security_gate_rejects_pickle_symlinks_and_oversized(tmp_path: Path) -> None:
    # Pickle artifact rejected
    d_pkl = _make_dummy_cartridge(tmp_path / "d_pkl")
    (d_pkl / "pytorch_model.bin").write_bytes(b"pickle")
    with pytest.raises(CartridgeSecurityError, match="Forbidden pickle"):
        validate_cartridge_dir(d_pkl)

    # Symlink rejected
    d_sym = _make_dummy_cartridge(tmp_path / "d_sym")
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (d_sym / "wsp_metadata.json").symlink_to(outside)
    with pytest.raises(CartridgeSecurityError, match="Symlink forbidden"):
        validate_cartridge_dir(d_sym)

    # Oversized file rejected
    d_big = _make_dummy_cartridge(tmp_path / "d_big")
    with pytest.raises(CartridgeSecurityError, match="exceeds size cap"):
        validate_cartridge_dir(d_big, max_cartridge_bytes=16)

    # Missing required adapter_config.json rejected
    d_miss = tmp_path / "d_miss"
    d_miss.mkdir()
    save_file({"a": torch.zeros((2, 2))}, str(d_miss / "adapter_model.safetensors"))
    with pytest.raises(CartridgeSecurityError, match="missing required files"):
        validate_cartridge_dir(d_miss)

    # Subdirectory rejected
    d_sub = _make_dummy_cartridge(tmp_path / "d_sub")
    (d_sub / "nested").mkdir()
    with pytest.raises(CartridgeSecurityError, match="Subdirectory forbidden"):
        validate_cartridge_dir(d_sub)


def test_admin_swap_zero_drop_mid_sse_stream(tmp_path: Path) -> None:
    c_v1 = _make_dummy_cartridge(tmp_path / "v1", marker="v1")
    c_v2 = _make_dummy_cartridge(tmp_path / "v2", marker="v2")
    started = threading.Event()
    release = threading.Event()
    resolver = CartridgeResolver(tmp_path / "cache")
    v1_lora = resolver.resolve(RouteSpec(name="role/explorer", path=str(c_v1))).lora_name
    v2_lora = resolver.resolve(RouteSpec(name="role/explorer", path=str(c_v2))).lora_name

    with _MockVLLM(stream_started=started, stream_gate=release) as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
            routes={"role/explorer": RouteSpec(name="role/explorer", path=str(c_v1))},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            def _stream_v1() -> str:
                req = urllib.request.Request(
                    f"{proxy.url}/chat/completions",
                    data=json.dumps({"model": "role/explorer", "stream": True, "messages": []}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.read().decode("utf-8")

            with ThreadPoolExecutor(max_workers=2) as ex:
                fut = ex.submit(_stream_v1)
                assert started.wait(timeout=5)

                # Swap route mid-stream from v1 -> v2.
                sw_code, sw_body, _ = _http_post_json(
                    f"{proxy.admin_url}/admin/swap",
                    {"route": "role/explorer", "path": str(c_v2)},
                )
                assert sw_code == 200
                assert sw_body["swapped"] is True
                assert sw_body["old_lora"] == v1_lora
                assert sw_body["new_lora"] == v2_lora
                # v1 must NOT be unloaded while SSE stream is active!
                assert sw_body["unloaded_immediately_on"] == []
                assert v1_lora not in backend.unload_calls

                # New request immediately routes to v2 while v1 stream is still open.
                c_new, b_new, _ = _http_post_json(
                    f"{proxy.url}/chat/completions",
                    {"model": "role/explorer", "messages": []},
                )
                assert c_new == 200
                assert b_new["model"] == v2_lora

                # Now let v1 finish cleanly.
                release.set()
                stream_text = fut.result()
                assert "part1" in stream_text and "part2" in stream_text
                # Wait briefly for release() hook to issue unload.
                deadline = time.monotonic() + 2.0
                while v1_lora not in backend.unload_calls and time.monotonic() < deadline:
                    time.sleep(0.02)

            assert v1_lora in backend.unload_calls
            idx_done = backend.events.index(("stream_done", v1_lora))
            idx_unload = backend.events.index(("unload", v1_lora))
            assert idx_done < idx_unload


def test_sticky_replica_affinity(tmp_path: Path) -> None:
    ca = _make_dummy_cartridge(tmp_path / "ca", marker="a")
    cb = _make_dummy_cartridge(tmp_path / "cb", marker="b")
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as b0, _MockVLLM() as b1:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(
                BackendConfig(url=b0.url, max_loras=2),
                BackendConfig(url=b1.url, max_loras=2),
            ),
            routes={
                "role/a": RouteSpec(name="role/a", path=str(ca)),
                "role/b": RouteSpec(name="role/b", path=str(cb)),
            },
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            for _ in range(3):
                code, _, _ = _http_post_json(f"{proxy.url}/chat/completions", {"model": "role/a", "messages": []})
                assert code == 200
            # role/a stays pinned to b0 (1 load total).
            assert len(b0.load_calls) == 1
            assert len(b1.load_calls) == 0
            assert len(b0.chat_models) == 3

            # Cold role/b spreads to b1 (fewer loaded slots).
            code, _, _ = _http_post_json(f"{proxy.url}/chat/completions", {"model": "role/b", "messages": []})
            assert code == 200
            assert len(b1.load_calls) == 1


def test_recipe_lazy_compile_and_mount(tmp_path: Path) -> None:
    # Build tiny synthetic SVD basis matching cache_donor_basis() output schema.
    basis_dir = tmp_path / "bases" / "toy_donor"
    basis_dir.mkdir(parents=True)
    key = "model.layers.0.self_attn.q_proj.weight"
    U = torch.eye(8, 4, dtype=torch.float32)
    S = torch.tensor([1.0, 0.5, 0.25, 0.1], dtype=torch.float32)
    Vh = torch.eye(4, 8, dtype=torch.float32)
    save_file(
        {f"{key}::U": U, f"{key}::S": S, f"{key}::Vh": Vh},
        str(basis_dir / "svd_basis.safetensors"),
    )
    (basis_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "arch_family": "qwen2",
                "base_id": "mock-base-1.5b",
                "ref_id": "toy/donor",
                "max_rank": 4,
                "basis_dtype": "fp32",
                "config_check": {},
                "keys": [key],
                "per_key": {key: {"shape": [8, 8], "rank": 4, "energy_captured": 1.0, "delta_fro": 1.15}},
            }
        ),
        encoding="utf-8",
    )

    recipe_path = tmp_path / "toy_recipe.yaml"
    recipe_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "wsp-recipe/v1",
                "slug": "toy/lazy-r4",
                "title": "Toy Lazy Test",
                "description": "Synthetic lazy recipe build test.",
                "base_model": {"model_id": "mock-base-1.5b", "arch": "qwen2", "num_layers": 1},
                "max_rank": 4,
                "global_alpha": 1.0,
                "lora_dtype": "fp16",
                "donors": [
                    {
                        "name": "toy_donor",
                        "model_id": "toy/donor",
                        "weight": 1.0,
                        "band_weights": {"0:2": 1.0},
                        "layer_profile": "uniform",
                        "module_weights": {"attn": 1.0, "mlp": 1.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    resolver = CartridgeResolver(tmp_path / "cache", bases_dir=tmp_path / "bases", device="cpu")
    with _MockVLLM() as backend:
        cfg_file = tmp_path / "routes.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "base_model": "mock-base-1.5b",
                    "backends": [{"url": backend.url, "max_loras": 2}],
                    "routes": {"role/toy": {"recipe": "./toy_recipe.yaml"}},
                }
            ),
            encoding="utf-8",
        )
        cfg = load_proxy_config(cfg_file)
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code, body, _ = _http_post_json(
                f"{proxy.url}/chat/completions", {"model": "role/toy", "messages": []}
            )
            assert code == 200
            assert body["model"].startswith("role-toy-")
            assert len(backend.load_calls) == 1


def test_admin_listener_rejects_non_loopback_by_default(tmp_path: Path) -> None:
    resolver = CartridgeResolver(tmp_path / "cache")
    cfg = ProxyConfig(
        base_model="mock-base-1.5b",
        backends=(BackendConfig(url="http://127.0.0.1:9999/v1"),),
    )
    with pytest.raises(ValueError, match="non-loopback"):
        CartridgeProxyServer(cfg, resolver, admin_host="0.0.0.0")
    with pytest.raises(ValueError, match="admin_token"):
        CartridgeProxyServer(cfg, resolver, admin_host="0.0.0.0", allow_remote_admin=True)


def test_admin_csrf_host_content_type_and_token_guards(tmp_path: Path) -> None:
    c1 = _make_dummy_cartridge(tmp_path / "c1", marker="1")
    c2 = _make_dummy_cartridge(tmp_path / "c2", marker="2")
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
            routes={"role/a": RouteSpec(name="role/a", path=str(c1))},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0, admin_token="adm-secret") as proxy:
            # Missing bearer token -> 401
            code, _, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/a", "path": str(c2)},
            )
            assert code == 401

            # Cross-origin CSRF header -> 403
            code, _, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/a", "path": str(c2)},
                headers={"Authorization": "Bearer adm-secret", "Origin": "https://evil.example"},
            )
            assert code == 403

            # Disallowed Host header (DNS rebinding) -> 403
            code, _, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/a", "path": str(c2)},
                headers={"Authorization": "Bearer adm-secret", "Host": "rebind.evil.example"},
            )
            assert code == 403

            # Non-JSON Content-Type -> 415
            req = urllib.request.Request(
                f"{proxy.admin_url}/admin/swap",
                data=json.dumps({"route": "role/a", "path": str(c2)}).encode(),
                headers={"Authorization": "Bearer adm-secret", "Content-Type": "text/plain"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=5)
            assert exc.value.code == 415

            # Valid request succeeds
            code, body, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/a", "path": str(c2)},
                headers={"Authorization": "Bearer adm-secret"},
            )
            assert code == 200 and body["swapped"] is True


def test_security_gate_rejects_fifo_and_outside_allowed_roots(tmp_path: Path) -> None:
    import os

    d_fifo = tmp_path / "d_fifo"
    d_fifo.mkdir()
    os.mkfifo(d_fifo / "adapter_model.safetensors")
    (d_fifo / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CartridgeSecurityError, match="Non-regular file"):
        validate_cartridge_dir(d_fifo)

    allowed = tmp_path / "allowed"
    outside = _make_dummy_cartridge(tmp_path / "outside")
    allowed.mkdir()
    with pytest.raises(CartridgeSecurityError, match="outside allowed_local_roots"):
        validate_cartridge_dir(outside, allowed_roots=(allowed,))


def test_github_uri_traversal_and_remote_recipe_blocked(tmp_path: Path) -> None:
    resolver = CartridgeResolver(tmp_path / "cache")
    with pytest.raises(CartridgeSecurityError, match="Invalid GitHub tag segment"):
        resolver.resolve(RouteSpec(name="r", uri="github://owner/repo@v1/../../../secret"))
    with pytest.raises(CartridgeSecurityError, match="Remote recipe URL"):
        resolver.resolve(RouteSpec(name="r", recipe="https://evil.example/recipe.yaml"))


def test_malformed_and_chunked_request_bodies_rejected(tmp_path: Path) -> None:
    import http.client
    import urllib.parse

    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url),),
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            p = urllib.parse.urlsplit(proxy.url)
            # Non-numeric Content-Length -> 400
            conn = http.client.HTTPConnection(p.hostname, p.port, timeout=5)
            conn.request("POST", "/v1/chat/completions", headers={"Content-Length": "abc"})
            assert conn.getresponse().status == 400
            conn.close()

            # Oversized Content-Length -> 413
            conn = http.client.HTTPConnection(p.hostname, p.port, timeout=5)
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Content-Length", str(50 * 1024 * 1024))
            conn.endheaders()
            assert conn.getresponse().status == 413
            conn.close()

            # Chunked Transfer-Encoding -> 501
            conn = http.client.HTTPConnection(p.hostname, p.port, timeout=5)
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            conn.send(b"0\r\n\r\n")
            assert conn.getresponse().status == 501
            conn.close()


def test_unload_failure_quarantines_slot_instead_of_double_allocating(tmp_path: Path) -> None:
    from wsp_workbench.serving.proxy import LoraSlotPool, PoolBusyError

    class _FailUnloadBackend:
        base_url = "http://mock"

        def load_cartridge(self, name: str, path: Path | str) -> None:
            return None

        def unload_cartridge(self, name: str) -> None:
            raise RuntimeError("backend unload error")

    c1 = _make_dummy_cartridge(tmp_path / "u1", marker="1")
    c2 = _make_dummy_cartridge(tmp_path / "u2", marker="2")
    pool = LoraSlotPool([_FailUnloadBackend()], [1], "base")  # type: ignore[list-item]
    pool.acquire(0, "a1", c1)
    pool.release(0, "a1")
    with pytest.raises(PoolBusyError, match="LoRA slots on backend 0 are busy"):
        pool.acquire(0, "a2", c2)
    snap = pool.snapshot()
    assert snap["evictions"] == 0
    assert len(snap["backends"][0]["slots"]) == 1
    assert snap["backends"][0]["slots"][0]["pending_unload"] is True


def test_quarantined_slot_rollback_does_not_spin_and_skips_to_healthy_victim(tmp_path: Path) -> None:
    from wsp_workbench.serving.proxy import LoraSlotPool, PoolBusyError

    class _SelectiveUnloadBackend:
        base_url = "http://mock"

        def __init__(self) -> None:
            self.unloaded: list[str] = []

        def load_cartridge(self, name: str, path: Path | str) -> None:
            return None

        def unload_cartridge(self, name: str) -> None:
            if name == "bad":
                raise RuntimeError("stuck unload")
            self.unloaded.append(name)

    c1 = _make_dummy_cartridge(tmp_path / "q1", marker="1")
    c2 = _make_dummy_cartridge(tmp_path / "q2", marker="2")
    c3 = _make_dummy_cartridge(tmp_path / "q3", marker="3")
    bk = _SelectiveUnloadBackend()
    pool = LoraSlotPool([bk], [2], "base")  # type: ignore[list-item]
    pool.acquire(0, "bad", c1)
    pool.release(0, "bad")
    pool.acquire(0, "good", c2)
    pool.release(0, "good")
    # Quarantine "bad" (fails unload).
    pool.mark_drain("bad")
    # Reloading idle quarantined "bad" must fail fast (NOT spin forever).
    with pytest.raises(PoolBusyError, match="failed to unload"):
        pool.acquire(0, "bad", c1)
    # Loading "new" must skip quarantined "bad" and evict healthy idle "good"!
    pool.acquire(0, "new", c3)
    assert bk.unloaded == ["good"]


def test_allowed_local_roots_blocks_relative_recipe_escape(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    esc = outside / "escape.yaml"
    esc.write_text("schema_version: wsp-recipe/v1\n", encoding="utf-8")
    resolver = CartridgeResolver(tmp_path / "cache", allowed_local_roots=(allowed,))
    with pytest.raises(CartridgeSecurityError, match="outside allowed_local_roots"):
        resolver.resolve(RouteSpec(name="r", recipe=str(esc)))


def test_ipv6_host_spoofing_and_duplicate_content_length_rejected(tmp_path: Path) -> None:
    import http.client
    import urllib.parse

    from wsp_workbench.serving.proxy import _parse_host_header

    assert _parse_host_header("[::1]:8082") == "::1"
    assert _parse_host_header("[::1].evil.com") is None
    assert _parse_host_header("[[::1]]:8082") is None

    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url),),
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            p = urllib.parse.urlsplit(proxy.url)
            conn = http.client.HTTPConnection(p.hostname, p.port, timeout=5)
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Content-Length", "2")
            conn.putheader("Content-Length", "2")
            conn.endheaders()
            conn.send(b"{}")
            assert conn.getresponse().status == 400
            conn.close()


def test_relative_https_redirect_allowed_and_cross_host_strips_auth() -> None:
    import urllib.request

    from wsp_workbench.serving.proxy import _StrictGitHubRedirectHandler

    handler = _StrictGitHubRedirectHandler()
    req = urllib.request.Request(
        "https://api.github.com/repos/a/b/releases/latest",
        headers={"Authorization": "Bearer secret-tok"},
    )
    rel = handler.redirect_request(req, None, 302, "Found", {}, "/repos/a/b/releases/1")
    assert rel is not None
    assert rel.full_url == "https://api.github.com/repos/a/b/releases/1"
    assert rel.get_header("Authorization") == "Bearer secret-tok"

    cross = handler.redirect_request(
        req, None, 302, "Found", {}, "https://objects.githubusercontent.com/asset/file"
    )
    assert cross is not None
    assert cross.get_header("Authorization") is None


def test_uri_cache_pointer_survives_restart_with_smaller_digest(tmp_path: Path) -> None:
    import shutil

    from wsp_workbench.serving.proxy import _hash_cartridge_dir

    # Construct two valid cartridges whose SHA256 digests are ordered low < high.
    candidates: list[tuple[str, Path]] = []
    for i in range(16):
        d = _make_dummy_cartridge(tmp_path / f"cand_{i}", marker=f"m{i}")
        candidates.append((_hash_cartridge_dir(d), d))
    candidates.sort(key=lambda item: item[0])
    low_digest, low_dir = candidates[0]
    high_digest, high_dir = candidates[-1]
    assert low_digest < high_digest

    cache_dir = tmp_path / "cache"
    spec = RouteSpec(name="role/refresh", uri="hf://example-org/example-cartridge")
    resolver = CartridgeResolver(cache_dir)

    queue = [high_dir, low_dir]

    def _fake_fetch(_repo_spec: str, dest: Path) -> None:
        src = queue.pop(0)
        for item in src.iterdir():
            shutil.copy2(item, dest / item.name)

    resolver._fetch_hf = _fake_fetch  # type: ignore[method-assign]
    r1 = resolver.resolve(spec)
    assert r1.content_hash == high_digest

    # Refresh to a lexicographically smaller digest (high -> low).
    r2 = resolver.resolve(spec, force_refresh=True)
    assert r2.content_hash == low_digest

    # Fresh resolver (simulating restart) must restore low_digest, NOT high_digest.
    fresh = CartridgeResolver(cache_dir)

    def _must_not_fetch(_repo_spec: str, _dest: Path) -> None:
        raise AssertionError("Should hit pointer cache without re-fetching")

    fresh._fetch_hf = _must_not_fetch  # type: ignore[method-assign]
    r3 = fresh.resolve(spec)
    assert r3.content_hash == low_digest
    assert r3.local_path == r2.local_path

    # Mutating an existing cached file must trigger re-fetch AND overwrite the corrupt entry.
    corrupt_cfg = r2.local_path / "adapter_config.json"
    corrupt_cfg.write_text(json.dumps({"r": 4, "lora_alpha": 4, "marker": "CORRUPTED"}), encoding="utf-8")
    fetched: list[str] = []

    def _refetch(_repo_spec: str, dest: Path) -> None:
        fetched.append("yes")
        for item in low_dir.iterdir():
            shutil.copy2(item, dest / item.name)

    fresh._fetch_hf = _refetch  # type: ignore[method-assign]
    r4 = fresh.resolve(spec)
    assert fetched == ["yes"]
    assert r4.content_hash == low_digest
    assert _hash_cartridge_dir(r4.local_path) == low_digest
    assert "CORRUPTED" not in (r4.local_path / "adapter_config.json").read_text(encoding="utf-8")

    # If the pointer target disappears, resolver must re-fetch rather than resurrect stale high_digest.
    shutil.rmtree(r4.local_path)
    fetched.clear()
    r5 = fresh.resolve(spec)
    assert fetched == ["yes"]
    assert r5.content_hash == low_digest
    assert _hash_cartridge_dir(r5.local_path) == low_digest


def test_long_uri_and_name_round_trip_without_hash_truncation(tmp_path: Path) -> None:
    import hashlib
    import shutil

    src_a = _make_dummy_cartridge(tmp_path / "src_a", marker="alpha")
    src_b = _make_dummy_cartridge(tmp_path / "src_b", marker="beta")
    cache_dir = tmp_path / "cache"
    long_name = "role/" + "x" * 72
    shared_prefix = "hf://example-org/" + "very-long-cartridge-repo-name-" * 3
    uri_a = f"{shared_prefix}variant-a"
    uri_b = f"{shared_prefix}variant-b"
    assert len(uri_a) > 80 and len(uri_b) > 80
    hash_a = hashlib.sha256(uri_a.encode("utf-8")).hexdigest()[:16]
    hash_b = hashlib.sha256(uri_b.encode("utf-8")).hexdigest()[:16]

    resolver = CartridgeResolver(cache_dir)
    resolver._fetch_hf = lambda spec, dest: [  # type: ignore[method-assign]
        shutil.copy2(f, dest / f.name)
        for f in (src_a if spec.endswith("variant-a") else src_b).iterdir()
    ]

    ra = resolver.resolve(RouteSpec(name=long_name, uri=uri_a))
    rb = resolver.resolve(RouteSpec(name=long_name, uri=uri_b))
    assert hash_a in ra.local_path.name
    assert hash_b in rb.local_path.name
    assert ra.local_path != rb.local_path

    # Fresh resolver finds both cached entries without re-fetching.
    fresh = CartridgeResolver(cache_dir)
    fresh._fetch_hf = lambda _s, _d: (_ for _ in ()).throw(AssertionError("unexpected fetch"))  # type: ignore[method-assign]
    assert fresh.resolve(RouteSpec(name=long_name, uri=uri_a)).local_path == ra.local_path
    assert fresh.resolve(RouteSpec(name=long_name, uri=uri_b)).local_path == rb.local_path


def test_pool_local_path_mismatch_restart_and_ambiguous_load_reconcile(tmp_path: Path) -> None:
    from wsp_workbench.serving.proxy import LoraSlotPool

    c1 = _make_dummy_cartridge(tmp_path / "p1", marker="1")
    c2 = _make_dummy_cartridge(tmp_path / "p2", marker="2")

    class _FakeBackend:
        base_url = "http://mock"

        def __init__(self) -> None:
            self.loaded: dict[str, str] = {}
            self.loads: list[tuple[str, str]] = []
            self.unloads: list[str] = []
            self.timeout_after_commit_load: set[str] = set()
            self.timeout_after_commit_unload: set[str] = set()

        def list_models(self) -> list[str]:
            return ["base"] + sorted(self.loaded)

        def load_cartridge(self, name: str, path: Path | str) -> None:
            p = str(Path(path).resolve())
            self.loads.append((name, p))
            self.loaded[name] = p
            if name in self.timeout_after_commit_load:
                self.timeout_after_commit_load.remove(name)
                raise TimeoutError("simulated read timeout after commit")

        def unload_cartridge(self, name: str) -> None:
            self.unloads.append(name)
            self.loaded.pop(name, None)
            if name in self.timeout_after_commit_unload:
                self.timeout_after_commit_unload.remove(name)
                raise TimeoutError("simulated unload timeout after commit")

    bk = _FakeBackend()
    pool = LoraSlotPool([bk], [2], "base")  # type: ignore[list-item]

    # (a) Warm-hit local_path mismatch triggers unload + reload.
    pool.acquire(0, "same-name", c1)
    pool.release(0, "same-name")
    pool.acquire(0, "same-name", c2)
    pool.release(0, "same-name")
    assert bk.unloads == ["same-name"]
    assert bk.loads == [("same-name", str(c1.resolve())), ("same-name", str(c2.resolve()))]
    assert pool.snapshot()["misses"] == 2
    assert pool.snapshot()["hits"] == 0

    # (b) Pre-existing unknown adapter is never served blindly; restart clears stale local slot state.
    bk.loaded["preexisting"] = "/unknown/adapter"
    pool.reconcile_backend(0)
    pool.acquire(0, "preexisting", c1)
    pool.release(0, "preexisting")
    assert "preexisting" in bk.unloads
    assert bk.loaded["preexisting"] == str(c1.resolve())

    # Simulate backend restart (all loaded adapters disappear).
    bk.loaded.clear()
    bk.unloads.clear()
    pool.reconcile_backend(0)
    assert pool.snapshot()["backends"][0]["slots"] == []
    pool.acquire(0, "preexisting", c1)
    pool.release(0, "preexisting")
    assert bk.unloads == []  # did not try to unload absent adapter after restart

    # (c) Timed-out load AFTER commit quarantines (never orphans or blindly trusts unverified ID) and reloads cleanly.
    bk.timeout_after_commit_load.add("late-commit")
    loads_before = len(bk.loads)
    with pytest.raises(TimeoutError):
        pool.acquire(0, "late-commit", c1)
    assert "late-commit" in bk.loaded
    q_slots = [s for s in pool.snapshot()["backends"][0]["slots"] if s["adapter_name"] == "late-commit"]
    assert len(q_slots) == 1
    assert q_slots[0]["pending_unload"] is True
    assert q_slots[0]["inflight"] == 0
    # Next acquire unloads the unverified adapter and reloads c1 cleanly.
    bk.unloads.clear()
    pool.acquire(0, "late-commit", c1)
    pool.release(0, "late-commit")
    assert bk.unloads == ["late-commit"]
    assert len(bk.loads) == loads_before + 2
    hits_before = pool.snapshot()["hits"]
    pool.acquire(0, "late-commit", c1)
    pool.release(0, "late-commit")
    assert pool.snapshot()["hits"] == hits_before + 1

    # (d) Timed-out load BEFORE commit with a pre-existing same-name adapter MUST NOT return success!
    bk.loaded["collision"] = "/foreign/unverified"
    bk.unloads.clear()

    def _timeout_before_commit(name: str, path: Path | str) -> None:
        raise TimeoutError("timed out before commit")

    orig_load = bk.load_cartridge
    bk.load_cartridge = _timeout_before_commit  # type: ignore[method-assign]
    with pytest.raises(TimeoutError):
        pool.acquire(0, "collision", c1)
    # Foreign adapter must stay quarantined (never treated as verified warm hit).
    col_slots = [s for s in pool.snapshot()["backends"][0]["slots"] if s["adapter_name"] == "collision"]
    assert len(col_slots) == 1 and col_slots[0]["pending_unload"] is True
    # Once load recovers, next acquire unloads foreign adapter and loads c1 cleanly.
    bk.load_cartridge = orig_load  # type: ignore[method-assign]
    pool.acquire(0, "collision", c1)
    pool.release(0, "collision")
    assert "collision" in bk.unloads
    assert bk.loaded["collision"] == str(c1.resolve())

    # (e) Timed-out unload where backend actually removed adapter clears local slot cleanly.
    bk.timeout_after_commit_unload.add("late-commit")
    unloaded = pool.mark_drain("late-commit")
    assert unloaded == [0]
    assert all(s["adapter_name"] != "late-commit" for s in pool.snapshot()["backends"][0]["slots"])


def test_http_path_auto_recovers_after_backend_only_restart(tmp_path: Path) -> None:
    cart = _make_dummy_cartridge(tmp_path / "restart_cart", marker="v1")
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
            routes={"role/a": RouteSpec(name="role/a", path=str(cart))},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code1, body1, _ = _http_post_json(
                f"{proxy.url}/chat/completions", {"model": "role/a", "messages": []}
            )
            assert code1 == 200
            lora_name = body1["model"]
            assert len(backend.load_calls) == 1

            # Simulate backend-only restart WITHOUT calling reconcile_backend manually.
            with backend.lock:
                backend.loaded.clear()

            # Next HTTP request hits 404 upstream, auto-reconciles, reloads, and succeeds with 200.
            code2, body2, _ = _http_post_json(
                f"{proxy.url}/chat/completions", {"model": "role/a", "messages": []}
            )
            assert code2 == 200
            assert body2["model"] == lora_name
            assert len(backend.load_calls) == 2


def test_failed_swap_does_not_advance_uri_restart_pointer(tmp_path: Path) -> None:
    import shutil

    v1_dir = _make_dummy_cartridge(tmp_path / "swap_v1", marker="v1")
    v2_dir = _make_dummy_cartridge(tmp_path / "swap_v2", marker="v2")
    cache_dir = tmp_path / "cache"
    spec = RouteSpec(name="role/uri", uri="hf://example-org/swap-pointer-test")

    resolver = CartridgeResolver(cache_dir)
    current_src = [v1_dir]

    def _fake_fetch(_repo_spec: str, dest: Path) -> None:
        for item in current_src[0].iterdir():
            shutil.copy2(item, dest / item.name)

    resolver._fetch_hf = _fake_fetch  # type: ignore[method-assign]

    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
            routes={"role/uri": spec},
        )
        proxy = CartridgeProxyServer(cfg, resolver, port=0, admin_port=0)
        # Initial resolution + warm load commits v1 pointer.
        bidx, r1 = proxy._acquire_current_route("role/uri")
        assert r1 is not None
        v1_digest = r1.content_hash
        proxy.pool.release(bidx, r1.lora_name)

        # Fail preload on swap to v2; pointer must remain on v1!
        current_src[0] = v2_dir
        orig_acquire = proxy.pool.acquire

        def _fail_preload(idx: int, name: str, path: Path | str) -> None:
            raise RuntimeError("simulated preload failure")

        proxy.pool.acquire = _fail_preload  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="simulated preload failure"):
            proxy.swap_route("role/uri", spec)

        fresh = CartridgeResolver(cache_dir)
        fresh._fetch_hf = lambda _s, _d: (_ for _ in ()).throw(AssertionError("should read v1 pointer"))  # type: ignore[method-assign]
        assert fresh.resolve(spec).content_hash == v1_digest

        # Once preload succeeds, pointer advances to v2 and survives restart.
        proxy.pool.acquire = orig_acquire  # type: ignore[method-assign]
        sw = proxy.swap_route("role/uri", spec)
        assert sw["swapped"] is True
        v2_digest = proxy._resolved["role/uri"].content_hash
        assert v2_digest != v1_digest

        fresh2 = CartridgeResolver(cache_dir)
        fresh2._fetch_hf = lambda _s, _d: (_ for _ in ()).throw(AssertionError("should read v2 pointer"))  # type: ignore[method-assign]
        assert fresh2.resolve(spec).content_hash == v2_digest


def test_failed_first_swap_with_empty_cache_never_publishes_candidate(tmp_path: Path) -> None:
    import shutil

    v1_dir = _make_dummy_cartridge(tmp_path / "first_v1", marker="v1")
    cache_dir = tmp_path / "empty_cache"
    spec = RouteSpec(name="role/first", uri="hf://example-org/first-swap-test")
    resolver = CartridgeResolver(cache_dir)
    fetch_count = 0

    def _fake_fetch(_repo_spec: str, dest: Path) -> None:
        nonlocal fetch_count
        fetch_count += 1
        for item in v1_dir.iterdir():
            shutil.copy2(item, dest / item.name)

    resolver._fetch_hf = _fake_fetch  # type: ignore[method-assign]

    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
        )
        proxy = CartridgeProxyServer(cfg, resolver, port=0, admin_port=0)

        def _fail_preload(idx: int, name: str, path: Path | str) -> None:
            raise RuntimeError("preload rejected")

        proxy.pool.acquire = _fail_preload  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="preload rejected"):
            proxy.swap_route("role/first", spec)

    # Fresh resolver on initially empty cache must NOT reuse uncommitted candidate without fetching.
    fresh = CartridgeResolver(cache_dir)
    fresh_fetched = False

    def _fresh_fetch(_repo_spec: str, dest: Path) -> None:
        nonlocal fresh_fetched
        fresh_fetched = True
        for item in v1_dir.iterdir():
            shutil.copy2(item, dest / item.name)

    fresh._fetch_hf = _fresh_fetch  # type: ignore[method-assign]
    fresh.resolve(spec)
    assert fetch_count == 1
    assert fresh_fetched is True


def test_404_reconciliation_does_not_orphan_concurrent_adapter(tmp_path: Path) -> None:
    from wsp_workbench.serving.proxy import LoraSlotPool

    ca = _make_dummy_cartridge(tmp_path / "ca404", marker="a")
    cb = _make_dummy_cartridge(tmp_path / "cb404", marker="b")
    snap_taken = threading.Barrier(2, timeout=5)
    b_loaded = threading.Barrier(2, timeout=5)

    class _InterleavedBackend:
        base_url = "http://mock"

        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.loaded: dict[str, str] = {}

        def list_models(self) -> list[str]:
            with self.lock:
                res = ["base"] + sorted(self.loaded)
            if threading.current_thread().name == "t-reconcile":
                snap_taken.wait()
                b_loaded.wait()
            return res

        def load_cartridge(self, name: str, path: Path | str) -> None:
            with self.lock:
                self.loaded[name] = str(Path(path).resolve())

        def unload_cartridge(self, name: str) -> None:
            with self.lock:
                self.loaded.pop(name, None)

    bk = _InterleavedBackend()
    pool = LoraSlotPool([bk], [4], "base")  # type: ignore[list-item]
    pool.acquire(0, "adapter-a", ca)
    # Simulate adapter-a vanishing on backend while still tracked in pool.
    with bk.lock:
        bk.loaded.pop("adapter-a", None)

    reconcile_result: list[bool] = []
    errors: list[BaseException] = []

    def _reconcile_worker() -> None:
        try:
            reconcile_result.append(pool.release_and_reconcile_if_absent(0, "adapter-a"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _load_b_worker() -> None:
        try:
            snap_taken.wait()
            pool.acquire(0, "adapter-b", cb)
            pool.release(0, "adapter-b")
            b_loaded.wait()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_reconcile_worker, name="t-reconcile")
    t2 = threading.Thread(target=_load_b_worker, name="t-load-b")
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors
    assert reconcile_result == [True]
    slot_names = [s["adapter_name"] for s in pool.snapshot()["backends"][0]["slots"]]
    assert "adapter-a" not in slot_names
    assert "adapter-b" in slot_names
    assert "adapter-b" in bk.loaded


def test_malformed_uri_pointers_trigger_refetch(tmp_path: Path) -> None:
    import shutil

    from wsp_workbench.serving.proxy import _hash_cartridge_dir, _uri_cache_key

    src = _make_dummy_cartridge(tmp_path / "ptr_src", marker="clean")
    expected_digest = _hash_cartridge_dir(src)
    cache_dir = tmp_path / "cache"
    spec = RouteSpec(name="role/ptr", uri="hf://example-org/malformed-pointer-test")
    cache_key = _uri_cache_key(spec.name, spec.uri)

    resolver = CartridgeResolver(cache_dir)
    fetches: list[int] = []

    def _fetch(_s: str, dest: Path) -> None:
        fetches.append(1)
        for item in src.iterdir():
            shutil.copy2(item, dest / item.name)

    resolver._fetch_hf = _fetch  # type: ignore[method-assign]
    r0 = resolver.resolve(spec)
    assert len(fetches) == 1
    ptr_path = resolver._uri_pointer_path(cache_key)

    # Case 1: valid JSON array [] (must not raise AttributeError).
    ptr_path.write_text("[]", encoding="utf-8")
    assert resolver.resolve(spec).content_hash == expected_digest
    assert len(fetches) == 2

    # Case 2: missing digest with mutated cached content.
    (r0.local_path / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 4, "marker": "TAMPERED"}), encoding="utf-8"
    )
    ptr_path.write_text(json.dumps({"dir": r0.local_path.name}), encoding="utf-8")
    r_fixed = resolver.resolve(spec)
    assert len(fetches) == 3
    assert _hash_cartridge_dir(r_fixed.local_path) == expected_digest
    assert "TAMPERED" not in (r_fixed.local_path / "adapter_config.json").read_text(encoding="utf-8")

    # Case 3: existing valid matching-digest dir under a different cache_key prefix.
    wrong_dir = cache_dir / f"other-key-{expected_digest[:12]}"
    shutil.copytree(src, wrong_dir)
    ptr_path.write_text(
        json.dumps({"digest": expected_digest, "dir": wrong_dir.name}),
        encoding="utf-8",
    )
    assert resolver.resolve(spec).content_hash == expected_digest
    assert len(fetches) == 4


def test_concurrent_cold_resolve_never_overwrites_swap_pointer(tmp_path: Path) -> None:
    import shutil

    from wsp_workbench.serving.proxy import _hash_cartridge_dir

    dir_a = _make_dummy_cartridge(tmp_path / "race_a", marker="A")
    dir_b = _make_dummy_cartridge(tmp_path / "race_b", marker="B")
    digest_a = _hash_cartridge_dir(dir_a)
    digest_b = _hash_cartridge_dir(dir_b)
    assert digest_a != digest_b

    cache_dir = tmp_path / "empty_race_cache"
    spec = RouteSpec(name="role/race", uri="hf://example-org/cold-vs-swap-pointer")
    resolver = CartridgeResolver(cache_dir)

    swap_preload_entered = threading.Barrier(2, timeout=5)
    cold_fetch_entered = threading.Barrier(2, timeout=5)
    swap_committed = threading.Barrier(2, timeout=5)

    def _fake_fetch(_repo_spec: str, dest: Path) -> None:
        tname = threading.current_thread().name
        if tname == "t-swap":
            src = dir_a
        else:
            # Cold fetch starts while swap is paused during preload, and finishes only
            # AFTER swap has committed A and published A's pointer.
            cold_fetch_entered.wait()
            swap_committed.wait()
            src = dir_b
        for item in src.iterdir():
            shutil.copy2(item, dest / item.name)

    resolver._fetch_hf = _fake_fetch  # type: ignore[method-assign]

    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
            routes={"role/race": spec},
        )
        proxy = CartridgeProxyServer(cfg, resolver, port=0, admin_port=0)
        orig_acquire = proxy.pool.acquire

        def _hooked_acquire(idx: int, name: str, path: Path | str) -> None:
            if threading.current_thread().name == "t-swap":
                swap_preload_entered.wait()
                cold_fetch_entered.wait()
            orig_acquire(idx, name, path)

        proxy.pool.acquire = _hooked_acquire  # type: ignore[method-assign]
        cold_result: list[str] = []
        errors: list[BaseException] = []

        def _swap_worker() -> None:
            try:
                proxy.swap_route("role/race", spec)
                swap_committed.wait()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def _cold_worker() -> None:
            try:
                swap_preload_entered.wait()
                res = proxy._get_or_resolve_route("role/race")
                assert res is not None
                cold_result.append(res.content_hash)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t_swap = threading.Thread(target=_swap_worker, name="t-swap")
        t_cold = threading.Thread(target=_cold_worker, name="t-cold")
        t_swap.start()
        t_cold.start()
        t_swap.join(timeout=10)
        t_cold.join(timeout=10)

        assert not errors
        live_digest = proxy._resolved["role/race"].content_hash
        assert live_digest == digest_a
        assert cold_result == [digest_a]

        # Fresh resolver (restart) MUST match the live digest A (never overwritten by B).
        fresh = CartridgeResolver(cache_dir)
        fresh._fetch_hf = lambda _s, _d: (_ for _ in ()).throw(AssertionError("should hit pointer"))  # type: ignore[method-assign]
        assert fresh.resolve(spec).content_hash == live_digest


def test_a_to_b_to_a_swap_race_never_quarantines_active_adapter(tmp_path: Path) -> None:
    ca = _make_dummy_cartridge(tmp_path / "ca", marker="A")
    cb = _make_dummy_cartridge(tmp_path / "cb", marker="B")
    spec_a = RouteSpec(name="r", path=str(ca))
    spec_b = RouteSpec(name="r", path=str(cb))
    resolver = CartridgeResolver(tmp_path / "cache")
    lora_a = resolver.resolve(spec_a).lora_name

    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=4),),
            routes={"r": spec_a},
        )
        proxy = CartridgeProxyServer(cfg, resolver, port=0, admin_port=0)
        # Prime route r -> A and warm slot.
        idx0, res0 = proxy._acquire_current_route("r")
        assert res0 is not None and res0.lora_name == lora_a
        proxy.pool.release(idx0, lora_a)

        # Deterministic barrier choreography:
        # 1. Thread 1 acquires A inside _acquire_current_route.
        # 2. Barrier releases Thread 2 to swap A -> B while Thread 1 holds A.
        # 3. Barrier lets Thread 2 swap B -> A concurrently with Thread 1's orphan check.
        acquired_a = threading.Barrier(2, timeout=5)
        swapped_to_b = threading.Barrier(2, timeout=5)
        race_gate = threading.Barrier(2, timeout=5)
        orig_acquire = proxy.pool.acquire
        injected = False
        inj_lock = threading.Lock()

        def _wrapped_acquire(backend_idx: int, adapter_name: str, local_path: Path | str) -> None:
            nonlocal injected
            orig_acquire(backend_idx, adapter_name, local_path)
            with inj_lock:
                should_hook = (not injected) and adapter_name == lora_a and threading.current_thread().name == "req-thread"
                if should_hook:
                    injected = True
            if should_hook:
                acquired_a.wait()
                swapped_to_b.wait()
                race_gate.wait()

        proxy.pool.acquire = _wrapped_acquire  # type: ignore[method-assign]
        errors: list[BaseException] = []
        result_holder: list[tuple[int, str | None]] = []

        def _req_worker() -> None:
            try:
                bidx, res = proxy._acquire_current_route("r")
                result_holder.append((bidx, res.lora_name if res else None))
                if res is not None:
                    proxy.pool.release(bidx, res.lora_name)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def _swap_worker() -> None:
            try:
                acquired_a.wait()
                proxy.swap_route("r", spec_b)
                swapped_to_b.wait()
                race_gate.wait()
                proxy.swap_route("r", spec_a)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=_req_worker, name="req-thread")
        t2 = threading.Thread(target=_swap_worker, name="swap-thread")
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        assert not t1.is_alive() and not t2.is_alive()
        # Any transient PoolBusyError during simultaneous drain/reload is safe,
        # but newly active A must NEVER be left quarantined!
        assert all(isinstance(e, Exception) and e.__class__.__name__ == "PoolBusyError" for e in errors)
        # Ensure route r points to A and A is healthy (not pending_unload/unloading).
        if proxy._resolved["r"].lora_name != lora_a:
            proxy.swap_route("r", spec_a)
        assert proxy._resolved["r"].lora_name == lora_a
        slots = [
            s
            for b in proxy.pool.snapshot()["backends"]
            for s in b["slots"]
            if s["adapter_name"] == lora_a
        ]
        assert len(slots) == 1
        assert slots[0]["pending_unload"] is False
        assert slots[0]["unloading"] is False
        assert lora_a in backend.loaded


def test_admin_missing_host_duplicate_headers_sanitized_5xx_and_remote_auth(tmp_path: Path) -> None:
    import socket
    import urllib.parse

    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0, admin_token="adm-secret") as proxy:
            ap = urllib.parse.urlsplit(proxy.admin_url)

            def _raw_send(raw_req: bytes) -> tuple[int, str]:
                with socket.create_connection((ap.hostname or "127.0.0.1", ap.port or 80), timeout=5) as sock:
                    sock.sendall(raw_req)
                    data = b""
                    while True:
                        chunk = sock.recv(4096)
                        if not chunk:
                            break
                        data += chunk
                head, _, body = data.partition(b"\r\n\r\n")
                status_line = head.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
                code = int(status_line.split()[1])
                return code, body.decode("utf-8", errors="replace")

            # Missing Host -> 400
            code, _ = _raw_send(
                b"GET /admin/slots HTTP/1.1\r\nAuthorization: Bearer adm-secret\r\nConnection: close\r\n\r\n"
            )
            assert code == 400

            # Duplicate security-sensitive headers -> 400
            dup_cases = [
                f"Host: 127.0.0.1:{ap.port}\r\nHost: 127.0.0.1:{ap.port}\r\nAuthorization: Bearer adm-secret\r\n",
                f"Host: 127.0.0.1:{ap.port}\r\nAuthorization: Bearer adm-secret\r\nAuthorization: Bearer other\r\n",
                f"Host: 127.0.0.1:{ap.port}\r\nAuthorization: Bearer adm-secret\r\nOrigin: https://a.example\r\nOrigin: https://b.example\r\n",
                f"Host: 127.0.0.1:{ap.port}\r\nAuthorization: Bearer adm-secret\r\nContent-Type: application/json\r\nContent-Type: text/plain\r\n",
                f"Host: 127.0.0.1:{ap.port}\r\nAuthorization: Bearer adm-secret\r\nContent-Length: 0\r\nContent-Length: 0\r\n",
                f"Host: 127.0.0.1:{ap.port}\r\nAuthorization: Bearer adm-secret\r\nX-Admin-Token: a\r\nX-Admin-Token: b\r\n",
            ]
            for hdrs in dup_cases:
                code, body = _raw_send(
                    f"GET /admin/slots HTTP/1.1\r\n{hdrs}Connection: close\r\n\r\n".encode("ascii")
                )
                assert code == 400, f"Expected 400 for {hdrs!r}, got {code}: {body}"

            # Sanitized 5xx error response (no raw exception string leaked)
            def _boom(_route: str, _spec: RouteSpec) -> dict[str, Any]:
                raise RuntimeError("INTERNAL_SECRET_SENTINEL=/srv/keys/id_rsa")

            proxy.swap_route = _boom  # type: ignore[method-assign]
            c_dir = _make_dummy_cartridge(tmp_path / "boom")
            code, err_body, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/a", "path": str(c_dir)},
                headers={"Authorization": "Bearer adm-secret"},
            )
            assert code == 502
            assert "INTERNAL_SECRET_SENTINEL" not in err_body["error"]["message"]
            assert "/srv/keys/id_rsa" not in err_body["error"]["message"]
            assert "RuntimeError" in err_body["error"]["message"]

        # Authenticated remote admin access remains preserved with a valid Host header.
        with CartridgeProxyServer(
            cfg,
            resolver,
            port=0,
            admin_host="0.0.0.0",
            admin_port=0,
            allow_remote_admin=True,
            admin_token="remote-secret",
        ) as remote_proxy:
            rp = urllib.parse.urlsplit(remote_proxy.admin_url)
            with socket.create_connection(("127.0.0.1", rp.port or 80), timeout=5) as sock:
                sock.sendall(
                    b"GET /admin/slots HTTP/1.1\r\n"
                    b"Host: proxy.internal:8082\r\n"
                    b"Authorization: Bearer remote-secret\r\n"
                    b"Connection: close\r\n\r\n"
                )
                resp_raw = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    resp_raw += chunk
            status_line = resp_raw.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            assert int(status_line.split()[1]) == 200


def test_remote_hf_passthrough_config_validation(tmp_path: Path) -> None:
    # Default is False
    cfg_path = tmp_path / "default.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "base_model": "mock-base-1.5b",
                "backends": [{"url": "http://127.0.0.1:8000/v1"}],
            }
        ),
        encoding="utf-8",
    )
    cfg = load_proxy_config(cfg_path)
    assert cfg.backends[0].remote_hf_passthrough is False

    # Explicit True works
    true_path = tmp_path / "true.yaml"
    true_path.write_text(
        yaml.safe_dump(
            {
                "base_model": "mock-base-1.5b",
                "backends": [{"url": "http://127.0.0.1:8000/v1", "remote_hf_passthrough": True}],
            }
        ),
        encoding="utf-8",
    )
    assert load_proxy_config(true_path).backends[0].remote_hf_passthrough is True

    # Non-bool values are rejected in both load_proxy_config and BackendConfig
    for bad in ("true", "false", 1, 0, None, ["true"]):
        bad_path = tmp_path / "bad.yaml"
        bad_path.write_text(
            yaml.safe_dump(
                {
                    "base_model": "mock-base-1.5b",
                    "backends": [{"url": "http://127.0.0.1:8000/v1", "remote_hf_passthrough": bad}],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="remote_hf_passthrough must be a bool"):
            load_proxy_config(bad_path)
        with pytest.raises(ValueError, match="remote_hf_passthrough must be a bool"):
            BackendConfig(url="http://127.0.0.1:8000/v1", remote_hf_passthrough=bad)  # type: ignore[arg-type]


def test_remote_hf_passthrough_lazy_load_swap_and_rollback(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    resolver = CartridgeResolver(cache_dir)
    # Fail loudly if the proxy ever tries to download locally or write URI pointers.
    resolver._fetch_hf = lambda _s, _d: (_ for _ in ()).throw(AssertionError("must not download"))  # type: ignore[method-assign]
    resolver.resolve = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not resolve locally"))  # type: ignore[method-assign]

    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=4, remote_hf_passthrough=True),),
            routes={"role/math": RouteSpec(name="role/math", uri="hf://acme-org/math-lora-v1")},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code, body, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/math", "messages": [{"role": "user", "content": "2+2"}]},
            )
            assert code == 200
            assert len(backend.load_calls) == 1
            lora_v1 = backend.load_calls[0]
            assert backend.loaded[lora_v1] == "acme-org/math-lora-v1"
            assert body["model"] == lora_v1
            # Deterministic lora_name on repeated requests and zero cache files written
            assert list(cache_dir.iterdir()) == []

            # Swap v1 -> v2 via /admin/swap
            code, swap_res, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/math", "uri": "hf://acme-org/math-lora-v2"},
            )
            assert code == 200
            assert swap_res["swapped"] is True
            lora_v2 = swap_res["new_lora"]
            assert lora_v2 != lora_v1
            assert backend.loaded[lora_v2] == "acme-org/math-lora-v2"
            assert lora_v1 not in backend.loaded
            assert list(cache_dir.iterdir()) == []

            # Swap with same URI is a no-op
            code, noop_res, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/math", "uri": "hf://acme-org/math-lora-v2"},
            )
            assert code == 200
            assert noop_res["swapped"] is False
            assert noop_res["reason"] == "unchanged"

            # Swap rollback when remote vLLM rejects the new adapter load
            orig_load = proxy._backends[0].load_cartridge

            def _fail_v3(name: str, path: Path | str, *, is_remote_hf: bool = False) -> None:
                del is_remote_hf
                if path == "acme-org/math-lora-v3":
                    raise RuntimeError("remote 404 repo not found")
                orig_load(name, path, is_remote_hf=True)

            proxy._backends[0].load_cartridge = _fail_v3  # type: ignore[method-assign]
            code, err_res, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/math", "uri": "hf://acme-org/math-lora-v3"},
            )
            assert code == 502
            assert err_res["error"]["type"] == "swap_error"

            # Route remains on v2 and v2 stays loaded and servable
            code, after_body, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/math", "messages": [{"role": "user", "content": "still v2?"}]},
            )
            assert code == 200
            assert after_body["model"] == lora_v2
            assert lora_v2 in backend.loaded
            assert list(cache_dir.iterdir()) == []


@pytest.mark.parametrize(
    "bad_uri",
    [
        "hf://../evil",
        "hf://owner/..",
        "hf://owner/repo..name",
        "hf://owner/repo/subdir",
        "hf:///owner/repo",
        "hf://onlyowner",
        "hf://owner/repo@main",
        "hf://owner/repo?download=1",
        "hf://owner/repo#frag",
        "hf://owner/repo\\evil",
        "hf://owner/bad repo",
        "hf://owner/repo\n",
        "s3://bucket/prefix",
        "github://owner/repo@v1",
    ],
)
def test_remote_hf_passthrough_rejects_invalid_and_non_hf_uris(tmp_path: Path, bad_uri: str) -> None:
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2, remote_hf_passthrough=True),),
            routes={"bad": RouteSpec(name="bad", uri=bad_uri)},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code, body, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "bad", "messages": []},
            )
            assert code == 400
            assert body["error"]["type"] == "cartridge_rejected"
            assert backend.load_calls == []


def test_remote_hf_passthrough_rejects_local_path_on_remote_only_backend(tmp_path: Path) -> None:
    cart = _make_dummy_cartridge(tmp_path / "local_cart")
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2, remote_hf_passthrough=True),),
            routes={"local": RouteSpec(name="local", path=str(cart))},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code, body, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "local", "messages": []},
            )
            assert code == 400
            assert body["error"]["type"] == "cartridge_rejected"
            assert backend.load_calls == []


def test_remote_hf_passthrough_mixed_backends_isolate_routes(tmp_path: Path) -> None:
    cart = _make_dummy_cartridge(tmp_path / "local_cart")
    cache_dir = tmp_path / "cache"
    resolver = CartridgeResolver(cache_dir)
    resolver._fetch_hf = lambda _s, _d: (_ for _ in ()).throw(AssertionError("must not download HF"))  # type: ignore[method-assign]

    with _MockVLLM() as local_bk, _MockVLLM() as remote_bk:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(
                BackendConfig(url=local_bk.url, max_loras=2, remote_hf_passthrough=False),
                BackendConfig(url=remote_bk.url, max_loras=2, remote_hf_passthrough=True),
            ),
            routes={
                "local": RouteSpec(name="local", path=str(cart)),
                "remote": RouteSpec(name="remote", uri="hf://acme-org/remote-lora"),
            },
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code_l, body_l, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "local", "messages": []},
            )
            assert code_l == 200
            assert len(local_bk.load_calls) == 1
            assert remote_bk.load_calls == []
            assert local_bk.loaded[body_l["model"]] == str(cart.resolve())

            code_r, body_r, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "remote", "messages": []},
            )
            assert code_r == 200
            assert len(remote_bk.load_calls) == 1
            assert len(local_bk.load_calls) == 1
            assert remote_bk.loaded[body_r["model"]] == "acme-org/remote-lora"

            # Direct pool guard also prevents cross-mode load
            with pytest.raises(CartridgeSecurityError):
                proxy.pool.acquire(1, "bad-local", str(cart), is_remote_hf=False)
            with pytest.raises(CartridgeSecurityError):
                proxy.pool.acquire(0, "bad-remote", "acme-org/remote-lora", is_remote_hf=True)


def test_default_remote_hf_passthrough_false_still_fetches_locally(tmp_path: Path) -> None:
    src = _make_dummy_cartridge(tmp_path / "hf_src", marker="downloaded")
    cache_dir = tmp_path / "cache"
    resolver = CartridgeResolver(cache_dir)

    def _fake_fetch(_repo_spec: str, dest: Path) -> None:
        for fn in ("adapter_model.safetensors", "adapter_config.json"):
            (dest / fn).write_bytes((src / fn).read_bytes())

    resolver._fetch_hf = _fake_fetch  # type: ignore[method-assign]
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=2),),
            routes={"role/hf": RouteSpec(name="role/hf", uri="hf://acme-org/local-dl-lora")},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code, body, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/hf", "messages": []},
            )
            assert code == 200
            loaded_path = backend.loaded[body["model"]]
            assert loaded_path != "acme-org/local-dl-lora"
            assert Path(loaded_path).is_dir()
            assert Path(loaded_path).is_relative_to(cache_dir.resolve())


def test_remote_hf_passthrough_one_slot_swap_preserves_incumbent(tmp_path: Path) -> None:
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as backend:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=backend.url, max_loras=1, remote_hf_passthrough=True),),
            routes={"role/one": RouteSpec(name="role/one", uri="hf://acme-org/lora-v1")},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code, body, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/one", "messages": []},
            )
            assert code == 200
            lora_v1 = body["model"]
            assert backend.loaded == {lora_v1: "acme-org/lora-v1"}

            # With only 1 slot, swap must reject with 429 WITHOUT evicting incumbent v1.
            code, swap_err, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/one", "uri": "hf://acme-org/lora-v2"},
            )
            assert code == 429
            assert swap_err["error"]["type"] == "slots_busy"
            assert backend.loaded == {lora_v1: "acme-org/lora-v1"}
            assert backend.unload_calls == []
            assert len(backend.load_calls) == 1

            # Incumbent remains servable without reloading.
            code, body2, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/one", "messages": []},
            )
            assert code == 200
            assert body2["model"] == lora_v1
            assert len(backend.load_calls) == 1


def test_remote_hf_passthrough_raw_uri_rejected_in_yaml_and_admin_swap(tmp_path: Path) -> None:
    with _MockVLLM() as backend:
        cfg_path = tmp_path / "routes.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "base_model": "mock-base-1.5b",
                    "backends": [{"url": backend.url, "max_loras": 2, "remote_hf_passthrough": True}],
                    "routes": {
                        "dirty_yaml": {"uri": "hf://acme-org/repo\n"},
                        "clean": {"uri": "hf://acme-org/clean-repo"},
                    },
                }
            ),
            encoding="utf-8",
        )
        cfg = load_proxy_config(cfg_path)
        resolver = CartridgeResolver(tmp_path / "cache")
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            code, body, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "dirty_yaml", "messages": []},
            )
            assert code == 400
            assert body["error"]["type"] == "cartridge_rejected"
            assert backend.load_calls == []

            for bad in ("hf://acme-org/repo\n", "  hf://acme-org/repo", "hf://acme-org/repo "):
                code, swap_err, _ = _http_post_json(
                    f"{proxy.admin_url}/admin/swap",
                    {"route": "clean", "uri": bad},
                )
                assert code == 400, f"Expected 400 for {bad!r}, got {code}: {swap_err}"
                assert swap_err["error"]["type"] == "cartridge_rejected"
            assert backend.load_calls == []


def test_proxy_config_rejects_duplicate_backend_url_with_conflicting_modes(tmp_path: Path) -> None:
    for url_a, url_b in (
        ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1/"),
        ("http://127.0.0.1:8000/v1", "HTTP://127.0.0.1:8000/v1"),
        ("http://127.0.0.1/v1", "http://127.0.0.1:80/v1"),
    ):
        with pytest.raises(ValueError, match="conflicting remote_hf_passthrough modes"):
            ProxyConfig(
                base_model="mock-base-1.5b",
                backends=(
                    BackendConfig(url=url_a, remote_hf_passthrough=False),
                    BackendConfig(url=url_b, remote_hf_passthrough=True),
                ),
            )
        bad_yaml = tmp_path / "conflict.yaml"
        bad_yaml.write_text(
            yaml.safe_dump(
                {
                    "base_model": "mock-base-1.5b",
                    "backends": [
                        {"url": url_a, "remote_hf_passthrough": False},
                        {"url": url_b, "remote_hf_passthrough": True},
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="conflicting remote_hf_passthrough modes"):
            load_proxy_config(bad_yaml)


def test_remote_hf_passthrough_asymmetric_capacity_swap_retries_other_replica(tmp_path: Path) -> None:
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as bk0, _MockVLLM() as bk1:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(
                BackendConfig(url=bk0.url, max_loras=1, remote_hf_passthrough=True),
                BackendConfig(url=bk1.url, max_loras=2, remote_hf_passthrough=True),
            ),
            routes={
                "role/v1": RouteSpec(name="role/v1", uri="hf://acme-org/lora-v1"),
                "role/other": RouteSpec(name="role/other", uri="hf://acme-org/other"),
            },
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            # Load v1 on bk0 (capacity 1, now full) and other on bk1 (capacity 2, 1 free slot).
            code1, b1, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/v1", "messages": []},
            )
            code2, _, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/other", "messages": []},
            )
            assert code1 == 200 and code2 == 200
            lora_v1 = b1["model"]
            assert lora_v1 in bk0.loaded

            # Both replicas are idle with 1 loaded slot each; tie picks bk0 first (full with incumbent v1).
            # swap_route must NOT fail with 429 — it must unpin bk0 and preload v2 onto bk1.
            code, swap_res, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/v1", "uri": "hf://acme-org/lora-v2"},
            )
            assert code == 200
            assert swap_res["swapped"] is True
            assert swap_res["preloaded_backend"] == 1
            lora_v2 = swap_res["new_lora"]
            assert bk1.loaded[lora_v2] == "acme-org/lora-v2"
            assert lora_v1 not in bk0.loaded


def test_remote_hf_passthrough_mixed_mode_leading_whitespace_returns_400(tmp_path: Path) -> None:
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as local_bk, _MockVLLM() as remote_bk:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(
                BackendConfig(url=local_bk.url, max_loras=2, remote_hf_passthrough=False),
                BackendConfig(url=remote_bk.url, max_loras=2, remote_hf_passthrough=True),
            ),
            routes={"clean": RouteSpec(name="clean", uri="hf://acme-org/clean-repo")},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            for bad in ("  hf://acme-org/repo", "hf://acme-org/repo\n", " huggingface://acme-org/repo"):
                code, body, _ = _http_post_json(
                    f"{proxy.admin_url}/admin/swap",
                    {"route": "clean", "uri": bad},
                )
                assert code == 400, f"Expected 400 for {bad!r}, got {code}: {body}"
                assert body["error"]["type"] == "cartridge_rejected"
            assert local_bk.load_calls == []
            assert remote_bk.load_calls == []


def test_proxy_telemetry_role_fallback_and_header_precedence(tmp_path: Path) -> None:
    events_path = tmp_path / "proxy_events.jsonl"
    resolver = CartridgeResolver(tmp_path / "cache")
    with _MockVLLM() as bk:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=bk.url, max_loras=2, remote_hf_passthrough=True),),
            routes={"role/coding": RouteSpec(name="role/coding", uri="hf://acme-org/coding-v1")},
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0, events_jsonl=events_path) as proxy:
            # 1. No X-WSP-Role header on role/<name> -> derive role="coding"
            c1, _, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/coding", "messages": []},
            )
            # 2. Explicit X-WSP-Role header takes precedence
            c2, _, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "role/coding", "messages": []},
                headers={"X-WSP-Role": "custom-header-role"},
            )
            # 3. Base model without header stays empty ""
            c3, _, _ = _http_post_json(
                f"{proxy.url}/chat/completions",
                {"model": "mock-base-1.5b", "messages": []},
            )
            assert c1 == c2 == c3 == 200
    recs = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    roles = [r.get("wsp.role") for r in recs]
    assert roles == ["coding", "custom-header-role", ""]


def test_immutable_startup_route_policy_blocks_frozen_and_undeclared_swaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wsp_workbench.serving.proxy import RouteFrozenError, RouteNotManagedError

    resolver = CartridgeResolver(tmp_path / "cache")
    resolve_calls: list[str] = []
    real_resolve = CartridgeProxyServer._resolve_for_backends

    def _tracking_resolve(self: CartridgeProxyServer, spec: RouteSpec, **kw: Any) -> Any:
        resolve_calls.append(f"{spec.name}:{spec.uri or spec.path or spec.recipe}")
        return real_resolve(self, spec, **kw)

    monkeypatch.setattr(CartridgeProxyServer, "_resolve_for_backends", _tracking_resolve)

    with _MockVLLM() as bk:
        cfg = ProxyConfig(
            base_model="mock-base-1.5b",
            backends=(BackendConfig(url=bk.url, max_loras=3, remote_hf_passthrough=True),),
            routes={
                "role/frozen": RouteSpec(name="role/frozen", uri="hf://acme-org/frozen-v1", mutable=False),
                "role/mutable": RouteSpec(name="role/mutable", uri="hf://acme-org/mut-v1", mutable=True),
            },
            enforce_declared_routes=True,
        )
        with CartridgeProxyServer(cfg, resolver, port=0, admin_port=0) as proxy:
            init_ver = proxy._swap_version()

            # 1. Direct swap_route() on frozen role raises BEFORE resolution, even if challenger sets mutable=True!
            with pytest.raises(RouteFrozenError):
                proxy.swap_route(
                    "role/frozen",
                    RouteSpec(name="role/frozen", uri="hf://acme-org/evil-v2", mutable=True),
                )
            assert resolve_calls == []
            assert bk.load_calls == []
            assert proxy._swap_version() == init_ver

            # 2. HTTP /admin/swap on frozen role returns 403 route_frozen
            code_f, body_f, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/frozen", "uri": "hf://acme-org/evil-v2"},
            )
            assert code_f == 403
            assert body_f["error"]["type"] == "route_frozen"
            assert resolve_calls == []
            assert bk.load_calls == []
            assert proxy._swap_version() == init_ver

            # 3. Undeclared route under enforce_declared_routes=True raises / returns 404
            with pytest.raises(RouteNotManagedError):
                proxy.swap_route(
                    "role/undeclared",
                    RouteSpec(name="role/undeclared", uri="hf://acme-org/new-v1", mutable=True),
                )
            code_u, body_u, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/undeclared", "uri": "hf://acme-org/new-v1"},
            )
            assert code_u == 404
            assert body_u["error"]["type"] == "unknown_route"
            assert resolve_calls == []
            assert bk.load_calls == []
            assert proxy._swap_version() == init_ver

            # 4. Mutable role swaps cleanly (200)
            code_m, body_m, _ = _http_post_json(
                f"{proxy.admin_url}/admin/swap",
                {"route": "role/mutable", "uri": "hf://acme-org/mut-v2"},
            )
            assert code_m == 200
            assert body_m["swapped"] is True
            assert proxy._swap_version() == init_ver + 1
