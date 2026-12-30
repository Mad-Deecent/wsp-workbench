"""Two-process lifecycle, security, and ADR-0002 tests for ManagedCartridgeProxy."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from wsp_workbench.evolution.auth_proxy import HostLLMProxy
from wsp_workbench.serving.managed_proxy import ManagedCartridgeProxy
from wsp_workbench.serving.proxy import (
    BackendConfig,
    CartridgeProxyServer,
    CartridgeResolver,
    ProxyConfig,
    RouteSpec,
)


class _MockBackendState:
    def __init__(self) -> None:
        self.seen_requests: list[dict[str, Any]] = []
        self.loaded_loras: list[dict[str, Any]] = []
        self.lock = threading.Lock()


def _start_mock_vllm() -> tuple[ThreadingHTTPServer, _MockBackendState, threading.Thread]:
    state = _MockBackendState()

    class _Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/v1/models"):
                self._json(200, {"object": "list", "data": [{"id": "base-m", "object": "model"}]})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if self.path.startswith("/v1/load_lora_adapter"):
                with state.lock:
                    state.loaded_loras.append(dict(body))
                self._json(200, {"status": "loaded", "lora_name": body.get("lora_name")})
                return
            if self.path.startswith("/v1/unload_lora_adapter"):
                self._json(200, {"status": "unloaded"})
                return
            if self.path.startswith("/v1/chat/completions"):
                with state.lock:
                    state.seen_requests.append(
                        {
                            "model": body.get("model"),
                            "traceparent": self.headers.get("traceparent"),
                            "role": self.headers.get("X-WSP-Role"),
                        }
                    )
                self._json(
                    200,
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "model": body.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    },
                )
                return
            self._json(404, {"error": "unknown"})

        def log_message(self, format: str, *args: object) -> None:
            return None

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, state, t


def _http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8")


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8")


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_require_admin_token_enforced_even_on_loopback(tmp_path: Path) -> None:
    cfg = ProxyConfig(
        base_model="base-m",
        backends=(BackendConfig(url="http://127.0.0.1:9999/v1", remote_hf_passthrough=True),),
        routes={"role/orch": RouteSpec(name="role/orch", uri="hf://org/orch")},
    )
    resolver = CartridgeResolver(tmp_path / "cache")
    with pytest.raises(ValueError, match="require_admin_token=True"):
        CartridgeProxyServer(
            cfg,
            resolver,
            host="127.0.0.1",
            port=0,
            admin_host="127.0.0.1",
            admin_port=0,
            admin_token="",
            require_admin_token=True,
            reconcile_on_start=False,
        )


def test_managed_proxy_lifecycle_auth_routing_and_admin_isolation(tmp_path: Path) -> None:
    backend, state, t_back = _start_mock_vllm()
    b_url = f"http://127.0.0.1:{backend.server_address[1]}/v1"
    try:
        cfg = ProxyConfig(
            base_model="base-m",
            backends=(BackendConfig(url=b_url, remote_hf_passthrough=True),),
            routes={
                "role/orch": RouteSpec(name="role/orch", uri="hf://org/orch-r16"),
                "role/coding": RouteSpec(name="role/coding", uri="hf://org/coding-r16"),
            },
        )
        with ManagedCartridgeProxy(cfg, cache_dir=tmp_path / "cache", startup_timeout_s=10.0) as mp:
            assert mp.pid is not None and _pid_exists(mp.pid)
            assert mp.proxy_url.startswith("http://127.0.0.1:")
            assert mp.admin_url.startswith("http://127.0.0.1:")
            child_pid = mp.pid

            # Unauthenticated admin fails with 401; authenticated admin succeeds with 200.
            st_unauth, _ = _http_get(f"{mp.admin_url}/admin/slots")
            assert st_unauth == 401
            st_auth, body_auth = _http_get(
                f"{mp.admin_url}/admin/slots",
                headers={"Authorization": f"Bearer {mp.admin_token}"},
            )
            assert st_auth == 200
            assert set(json.loads(body_auth)["routes"].keys()) == {"role/orch", "role/coding"}

            # Chain HostLLMProxy -> ManagedCartridgeProxy -> mock backend.
            incoming_tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
            with HostLLMProxy(
                upstream_base_url=mp.proxy_url,
                api_key="EMPTY",
                host="127.0.0.1",
                port=0,
                max_tokens_budget=50,
            ) as hp:
                # Admin routes MUST NOT be reachable through HostLLMProxy.
                st_admin_via_hp, _ = _http_get(f"{hp.url.removesuffix('/v1')}/admin/slots")
                assert st_admin_via_hp == 404

                st_chat, _ = _http_post_json(
                    f"{hp.url}/chat/completions",
                    {"model": "role/coding", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"traceparent": incoming_tp},
                )
                assert st_chat == 200
                stats = hp.stats()
                assert stats["total_tokens"] == 15

            with state.lock:
                assert len(state.seen_requests) == 1
                assert len(state.loaded_loras) == 1
                loaded_name = state.loaded_loras[0]["lora_name"]
                seen = state.seen_requests[0]
                assert seen["model"] == loaded_name
                assert seen["traceparent"] is not None
                assert "4bf92f3577b34da6a3ce929d0e0e4736" in seen["traceparent"]

        # After context exit, managed proxy process must be gone cleanly.
        assert not _pid_exists(child_pid)
    finally:
        backend.shutdown()
        backend.server_close()
        t_back.join(timeout=5)


def test_managed_proxy_startup_failures_and_exception_teardown(tmp_path: Path) -> None:
    cfg = ProxyConfig(
        base_model="base-m",
        backends=(BackendConfig(url="http://127.0.0.1:9/v1", remote_hf_passthrough=True),),
        routes={"role/orch": RouteSpec(name="role/orch", uri="hf://org/orch")},
    )
    # 1. Premature child exit fails fast.
    with pytest.raises(RuntimeError, match="exited prematurely"):
        with ManagedCartridgeProxy(
            cfg,
            cache_dir=tmp_path / "c1",
            command_override=[sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"],
            startup_timeout_s=5.0,
        ):
            pass

    # 2. Readiness timeout fails fast and terminates hanging child.
    hanging = ManagedCartridgeProxy(
        cfg,
        cache_dir=tmp_path / "c2",
        command_override=[sys.executable, "-c", "import time; time.sleep(60)"],
        startup_timeout_s=0.4,
        shutdown_timeout_s=2.0,
    )
    with pytest.raises(TimeoutError, match="did not become ready"):
        hanging.start()
    assert hanging.pid is not None and not _pid_exists(hanging.pid)


def test_loopback_probe_ignores_ambient_proxy_and_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    from wsp_workbench.serving.managed_proxy import _http_get_status

    hits: list[str] = []

    class _TargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            if self.path == "/redir":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/leak")
                self.end_headers()
                return
            raw = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return None

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]
    try:
        # Bogus ambient proxy MUST be ignored for loopback probes.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        st_ok, _ = _http_get_status(f"http://127.0.0.1:{port}/ok", timeout_s=2.0)
        assert st_ok == 200
        # 302 redirect MUST NOT be followed.
        st_redir, _ = _http_get_status(f"http://127.0.0.1:{port}/redir", timeout_s=2.0)
        assert st_redir == 302
        assert hits == ["/ok", "/redir"]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_managed_proxy_exits_after_abrupt_parent_sigkill(tmp_path: Path) -> None:
    backend, _state, t_back = _start_mock_vllm()
    b_url = f"http://127.0.0.1:{backend.server_address[1]}/v1"
    pid_file = tmp_path / "child_pid.txt"
    helper_code = f"""
import time
from pathlib import Path
from wsp_workbench.serving.managed_proxy import ManagedCartridgeProxy
from wsp_workbench.serving.proxy import BackendConfig, ProxyConfig, RouteSpec

cfg = ProxyConfig(
    base_model="base-m",
    backends=(BackendConfig(url={b_url!r}, remote_hf_passthrough=True),),
    routes={{"role/orch": RouteSpec(name="role/orch", uri="hf://org/orch")}},
)
with ManagedCartridgeProxy(cfg, cache_dir={str(tmp_path / 'cache')!r}, startup_timeout_s=10.0) as mp:
    Path({str(pid_file)!r}).write_text(str(mp.pid), encoding="utf-8")
    time.sleep(60)
"""
    try:
        parent = subprocess.Popen([sys.executable, "-c", helper_code])
        deadline = time.monotonic() + 12.0
        while not pid_file.exists() and time.monotonic() < deadline:
            if parent.poll() is not None:
                raise AssertionError(f"Helper parent exited early rc={parent.returncode}")
            time.sleep(0.1)
        assert pid_file.exists(), "Grandchild proxy did not write PID file in time"
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _pid_exists(grandchild_pid)

        # Abrupt SIGKILL on parent — ExitStack cannot run! Watchdog MUST clean up grandchild.
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5.0)

        kill_deadline = time.monotonic() + 8.0
        while _pid_exists(grandchild_pid) and time.monotonic() < kill_deadline:
            time.sleep(0.1)
        assert not _pid_exists(grandchild_pid), f"Orphan proxy PID {grandchild_pid} survived parent SIGKILL"
    finally:
        backend.shutdown()
        backend.server_close()
        t_back.join(timeout=5)


def test_managed_proxy_preserves_ensemble_immutable_route_policy_across_subprocess(
    tmp_path: Path,
) -> None:
    from wsp_workbench.serving.ensemble import (
        CanaryGateSpec,
        EnsembleRoleSpec,
        EnsembleSpec,
        LevelABoundsSpec,
        RoleAdaptationSpec,
    )
    from wsp_workbench.weights.schema import BaseModelSpec

    ens = EnsembleSpec(
        name="policy-squad",
        base_model=BaseModelSpec(model_id="base-m", arch="qwen3", num_layers=2),
        roles={
            "orch": EnsembleRoleSpec(
                adapter_id="hf://org/orch-v1",
                summary="frozen anchor",
                use_for=["plan"],
                avoid_for=["code"],
                budget_share=0.5,
                adaptation=RoleAdaptationSpec(mode="frozen"),
            ),
            "coding": EnsembleRoleSpec(
                adapter_id="hf://org/coding-v1",
                summary="mutable coder",
                use_for=["code"],
                avoid_for=["plan"],
                budget_share=0.5,
                adaptation=RoleAdaptationSpec(
                    mode="mutable",
                    level_a=LevelABoundsSpec(enabled=True),
                    canary=CanaryGateSpec(suite_ref="canary-v1"),
                ),
            ),
        },
    )
    backend, state, t_back = _start_mock_vllm()
    b_url = f"http://127.0.0.1:{backend.server_address[1]}/v1"
    try:
        cfg = ens.compile_proxy_config(
            backends=[BackendConfig(url=b_url, remote_hf_passthrough=True)],
            served_base_model="base-m",
        )
        with ManagedCartridgeProxy(cfg, cache_dir=tmp_path / "cache", startup_timeout_s=10.0) as mp:
            auth = {"Authorization": f"Bearer {mp.admin_token}"}
            st_f, body_f = _http_post_json(
                f"{mp.admin_url}/admin/swap",
                {"route": "role/orch", "uri": "hf://org/orch-evil"},
                headers=auth,
            )
            assert st_f == 403
            assert json.loads(body_f)["error"]["type"] == "route_frozen"

            st_u, body_u = _http_post_json(
                f"{mp.admin_url}/admin/swap",
                {"route": "role/unknown", "uri": "hf://org/x"},
                headers=auth,
            )
            assert st_u == 404
            assert json.loads(body_u)["error"]["type"] == "unknown_route"

            with state.lock:
                assert state.loaded_loras == []

            st_m, body_m = _http_post_json(
                f"{mp.admin_url}/admin/swap",
                {"route": "role/coding", "uri": "hf://org/coding-v2"},
                headers=auth,
            )
            assert st_m == 200
            assert json.loads(body_m)["swapped"] is True
            with state.lock:
                assert len(state.loaded_loras) == 1
    finally:
        backend.shutdown()
        backend.server_close()
        t_back.join(timeout=5)
