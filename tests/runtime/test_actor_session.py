"""Interface-level tests for SubstrateActorSession and its three callers."""

from __future__ import annotations

import contextlib
import io
import json
import os
import selectors
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from wsp_workbench.runtime.sandboxes import (
    PopenHandle,
    ProcessRunner,
    SubprocessProcessRunner,
    SubstrateActorConfig,
    SubstrateActorSession,
    SubstrateSandbox,
    ate_prefix,
    build_ate_cmd,
    default_ate_bin,
    is_not_found_error,
)


class FakePopenHandle:
    """In-memory proxy process handle with no OS file descriptor."""

    def __init__(
        self,
        stderr_data: bytes = b"Proxying 127.0.0.1:41234 -> actor:80\n",
        *,
        wait_raises: Exception | None = None,
        kill_wait_raises: Exception | None = None,
    ) -> None:
        self.stderr = io.BytesIO(stderr_data)
        self._wait_raises = wait_raises
        self._kill_wait_raises = kill_wait_raises
        self.events: list[str] = []
        self._killed = False
        self._terminated = False

    def terminate(self) -> None:
        self.events.append("terminate")
        self._terminated = True

    def kill(self) -> None:
        self.events.append("kill")
        self._killed = True

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        if self._killed:
            self.events.append("wait_after_kill")
            if self._kill_wait_raises is not None:
                raise self._kill_wait_raises
            return -9
        self.events.append("wait_after_terminate")
        if self._wait_raises is not None:
            raise self._wait_raises
        return 0

    def poll(self) -> int | None:
        return 0 if (self._terminated or self._killed) else None


class FakeProcessRunner:
    """In-memory ProcessRunner recording all commands and proxy launches."""

    def __init__(
        self,
        *,
        run_handler: Callable[[list[str], float], subprocess.CompletedProcess[str]] | None = None,
        popen_factory: Callable[[list[str]], FakePopenHandle] | None = None,
    ) -> None:
        self.run_calls: list[list[str]] = []
        self.run_timeouts: list[float] = []
        self.popen_calls: list[list[str]] = []
        self.handles: list[FakePopenHandle] = []
        self.captured_policy_paths: list[str] = []
        self.captured_policy_payloads: list[dict[str, Any]] = []
        self._run_handler = run_handler
        self._popen_factory = popen_factory

    def run(self, cmd: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        argv = list(cmd)
        self.run_calls.append(argv)
        self.run_timeouts.append(timeout)
        if "create" in argv and "egress-policy" in argv and "-f" in argv:
            idx = argv.index("-f") + 1
            policy_path = argv[idx]
            self.captured_policy_paths.append(policy_path)
            self.captured_policy_payloads.append(
                json.loads(Path(policy_path).read_text(encoding="utf-8"))
            )
        if self._run_handler is not None:
            return self._run_handler(argv, timeout)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    def popen_stderr(self, cmd: Sequence[str]) -> PopenHandle:
        argv = list(cmd)
        self.popen_calls.append(argv)
        handle = (
            self._popen_factory(argv)
            if self._popen_factory is not None
            else FakePopenHandle()
        )
        self.handles.append(handle)
        return handle


def _start_server(
    handler: type[BaseHTTPRequestHandler],
) -> tuple[ThreadingHTTPServer, threading.Thread, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port


def _stop_server(server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_config_and_command_helpers() -> None:
    assert ate_prefix("ate-bin", "") == ["ate-bin"]
    assert ate_prefix("ate-bin", "ctx-1") == ["ate-bin", "--context=ctx-1"]
    assert isinstance(default_ate_bin(), str) and default_ate_bin()

    cfg = SubstrateActorConfig(
        atespace="space-a",
        template="tpl-1",
        remote_port=8080,
        ate_bin="mock-ate",
        context="ctx-a",
        kubeconfig="/tmp/kc",
        endpoint="https://ate.example",
        token_file="/tmp/tok",
    )
    assert build_ate_cmd(cfg, "get", "actors") == [
        "mock-ate",
        "--context=ctx-a",
        "--kubeconfig=/tmp/kc",
        "--endpoint=https://ate.example",
        "--token-file=/tmp/tok",
        "get",
        "actors",
    ]
    assert is_not_found_error("actor Not Found") is True
    assert is_not_found_error("NotFound: missing") is True
    assert is_not_found_error("resource does not exist") is True
    assert is_not_found_error("permission denied") is False
    assert isinstance(SubprocessProcessRunner(), object)
    # Protocol sanity check.
    runner: ProcessRunner = FakeProcessRunner()
    assert runner.popen_stderr(["mock"]).poll() is None


@pytest.mark.parametrize("remote_port", [80, 8080])
def test_actor_session_happy_path_ports_and_policy_cleanup(remote_port: int) -> None:
    policy = {"rules": [{"http": {"hostnames": ["router.example.internal"], "ports": {"numbers": [80]}}}]}
    runner = FakeProcessRunner(
        popen_factory=lambda _cmd: FakePopenHandle(
            f"Proxying 127.0.0.1:45123 -> actor:{remote_port}\n".encode()
        )
    )
    cfg = SubstrateActorConfig(
        atespace="demo-space",
        template="demo-tpl",
        remote_port=remote_port,
        ate_bin="mock-ate",
        context="demo-ctx",
    )
    session = SubstrateActorSession("act-1", cfg, runner=runner)
    port = session.start(egress_policy=policy, tag="v2" if remote_port == 8080 else "")

    assert port == 45123
    assert session.port == 45123
    assert session.actor_attempted is True
    assert session.policy_attempted is True
    assert session.boot_ms is not None and session.boot_ms >= 0.0

    # Temp policy JSON file was written with expected payload and deleted afterwards.
    assert runner.captured_policy_payloads == [policy]
    assert len(runner.captured_policy_paths) == 1
    assert not Path(runner.captured_policy_paths[0]).exists()

    # Command vector matches expected flags and port mapping.
    create_cmd = runner.run_calls[0]
    assert create_cmd[:6] == ["mock-ate", "--context=demo-ctx", "create", "actor", "act-1", "-a"]
    if remote_port == 8080:
        assert "--tag=v2" in create_cmd
    else:
        assert "--template=demo-tpl" in create_cmd
    assert runner.popen_calls[0] == [
        "mock-ate",
        "--context=demo-ctx",
        "proxy",
        "actor",
        "act-1",
        f"0:{remote_port}",
        "-a",
        "demo-space",
        "--address=127.0.0.1",
    ]

    td_err = session.stop()
    assert td_err == ""
    assert session.actor_attempted is False
    assert session.policy_attempted is False
    assert session.port is None
    assert runner.handles[0].events == ["terminate", "wait_after_terminate"]
    teardown_ops = [tuple(c[2:4]) for c in runner.run_calls[3:]]
    assert teardown_ops == [
        ("suspend", "actor"),
        ("delete", "egress-policy"),
        ("delete", "actor"),
    ]


def test_actor_session_idempotent_recreate_on_already_exists() -> None:
    attempts = {"create": 0}

    def _handler(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["create", "actor"]:
            attempts["create"] += 1
            if attempts["create"] == 1:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="actor already exists")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    runner = FakeProcessRunner(run_handler=_handler)
    cfg = SubstrateActorConfig(atespace="demo", template="tpl", ate_bin="mock-ate")
    session = SubstrateActorSession("stale-act", cfg, runner=runner)

    port = session.start(idempotent_recreate=True)
    assert port == 41234
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("suspend", "actor"),
        ("delete", "egress-policy"),
        ("delete", "actor"),
        ("create", "actor"),
        ("resume", "actor"),
    ]
    assert session.stop() == ""


def test_actor_session_proxy_timeout_kills_zombie_and_tears_down() -> None:
    zombie = FakePopenHandle(
        stderr_data=b"still connecting...\n",
        wait_raises=subprocess.TimeoutExpired(cmd=["mock-ate"], timeout=5),
    )
    runner = FakeProcessRunner(popen_factory=lambda _cmd: zombie)
    cfg = SubstrateActorConfig(
        atespace="demo",
        template="tpl",
        ate_bin="mock-ate",
        proxy_ready_timeout_s=0.1,
    )
    session = SubstrateActorSession("z-act", cfg, runner=runner)

    with pytest.raises(TimeoutError, match="Timed out starting kubectl-ate proxy"):
        session.start()

    assert zombie.events == ["terminate", "wait_after_terminate", "kill", "wait_after_kill"]
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("resume", "actor"),
        ("suspend", "actor"),
        ("delete", "actor"),
    ]
    assert session.actor_attempted is False
    assert session.port is None


def test_actor_session_create_timeout_triggers_cleanup() -> None:
    def _handler(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["create", "actor"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    runner = FakeProcessRunner(run_handler=_handler)
    cfg = SubstrateActorConfig(atespace="demo", template="tpl", ate_bin="mock-ate")
    session = SubstrateActorSession("cto-act", cfg, runner=runner)

    with pytest.raises(subprocess.TimeoutExpired):
        session.start()

    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("suspend", "actor"),
        ("delete", "actor"),
    ]
    assert session.actor_attempted is False
    # Subsequent stop() is a clean no-op.
    assert session.stop() == ""
    assert len(runner.run_calls) == 3


def test_actor_session_fault_isolated_suspend_and_delete_errors() -> None:
    mode = {"delete_err": "delete denied"}

    def _handler(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["suspend", "actor"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
        if cmd[1:3] == ["delete", "actor"] and mode["delete_err"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=mode["delete_err"])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    runner = FakeProcessRunner(run_handler=_handler)
    cfg = SubstrateActorConfig(atespace="demo", template="tpl", ate_bin="mock-ate")
    session = SubstrateActorSession("fi-act", cfg, runner=runner)
    policy = {"rules": [{"http": {"hostnames": ["r.internal"], "ports": {"numbers": [80]}}}]}
    session.start(egress_policy=policy)

    # Suspend timeout does not skip delete egress-policy or delete actor.
    # Only delete errors populate teardown_error.
    td_err = session.stop(allow_not_found=False)
    assert "delete actor fi-act failed (rc=1): delete denied" in td_err
    assert "suspend" not in td_err
    assert session.last_teardown_error == td_err
    assert [tuple(c[1:3]) for c in runner.run_calls[3:]] == [
        ("suspend", "actor"),
        ("delete", "egress-policy"),
        ("delete", "actor"),
    ]

    # When allow_not_found=True, "not found" delete errors are non-fatal.
    mode["delete_err"] = "actor not found"
    session2 = SubstrateActorSession("nf-act", cfg, runner=runner)
    session2.start()
    assert session2.stop(allow_not_found=True) == ""


@pytest.mark.asyncio
async def test_substrate_sandbox_delegates_to_actor_session() -> None:
    exec_calls: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            exec_calls.append(payload)
            body = json.dumps({"stdout": "ok\n", "stderr": "", "return_code": 0}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server, thread, port = _start_server(_Handler)
    runner = FakeProcessRunner(
        popen_factory=lambda _cmd: FakePopenHandle(
            f"Proxying 127.0.0.1:{port} -> actor:80\n".encode()
        )
    )
    sb = SubstrateSandbox(
        session_id="sb-unit",
        atespace="demo",
        template="tpl",
        workdir="/work",
        ate_bin="mock-ate",
        context="",
        process_runner=runner,
    )
    try:
        await sb.start()
        res = await sb.exec("echo ok")
        assert res.return_code == 0
        assert res.stdout == "ok\n"
    finally:
        await sb.stop()
        _stop_server(server, thread)

    assert len(exec_calls) == 2
    assert "mkdir -p /work" in exec_calls[0]["command"]
    assert exec_calls[1]["command"] == "echo ok"
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("create", "egress-policy"),
        ("resume", "actor"),
        ("suspend", "actor"),
        ("delete", "egress-policy"),
        ("delete", "actor"),
    ]
    assert runner.popen_calls[0][4] == "0:80"
    assert runner.handles[0].events == ["terminate", "wait_after_terminate"]


def test_csandbox_session_delegates_to_actor_session() -> None:
    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    from sandbox_client import CSandboxSession

    class _ReadyHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/readyz":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server, thread, port = _start_server(_ReadyHandler)
    runner = FakeProcessRunner(
        popen_factory=lambda _cmd: FakePopenHandle(
            f"Proxying 127.0.0.1:{port} -> actor:8080\n".encode()
        )
    )
    try:
        with CSandboxSession(
            name_prefix="unit",
            atespace="demo",
            template="c-sandbox-v1",
            process_runner=runner,
        ) as sb:
            assert sb._port == port
    finally:
        _stop_server(server, thread)

    assert "0:8080" in runner.popen_calls[0]
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("resume", "actor"),
        ("suspend", "actor"),
        ("delete", "actor"),
    ]
    assert runner.handles[0].events == ["terminate", "wait_after_terminate"]


def test_actor_session_already_exists_does_not_delete_unowned_actor() -> None:
    def _handler(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["create", "actor"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="actor already exists")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    runner = FakeProcessRunner(run_handler=_handler)
    cfg = SubstrateActorConfig(atespace="demo", template="tpl", ate_bin="mock-ate")
    session = SubstrateActorSession("existing-act", cfg, runner=runner)

    with pytest.raises(RuntimeError, match="already exists"):
        session.start(idempotent_recreate=False)

    assert session.actor_attempted is False
    assert [tuple(c[1:3]) for c in runner.run_calls] == [("create", "actor")]
    assert session.stop() == ""


def test_actor_session_idempotent_recreate_retry_already_exists_clears_ownership() -> None:
    def _handler(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["create", "actor"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="actor already exists")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    runner = FakeProcessRunner(run_handler=_handler)
    cfg = SubstrateActorConfig(atespace="demo", template="tpl", ate_bin="mock-ate")
    session = SubstrateActorSession("race-act", cfg, runner=runner)

    with pytest.raises(RuntimeError, match="already exists"):
        session.start(idempotent_recreate=True)

    assert session.actor_attempted is False
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("suspend", "actor"),
        ("delete", "egress-policy"),
        ("delete", "actor"),
        ("create", "actor"),
    ]


def test_actor_session_policy_already_exists_deletes_actor_only() -> None:
    def _handler(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["create", "egress-policy"]:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="egress-policy already exists"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    runner = FakeProcessRunner(run_handler=_handler)
    cfg = SubstrateActorConfig(atespace="demo", template="tpl", ate_bin="mock-ate")
    session = SubstrateActorSession("pol-act", cfg, runner=runner)
    policy = {"rules": [{"http": {"hostnames": ["r.internal"], "ports": {"numbers": [80]}}}]}

    with pytest.raises(RuntimeError, match="already exists"):
        session.start(egress_policy=policy)

    assert session.actor_attempted is False
    assert session.policy_attempted is False
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("create", "egress-policy"),
        ("suspend", "actor"),
        ("delete", "actor"),
    ]


def test_actor_session_expired_and_tight_deadline_enforcement() -> None:
    # 1) Pre-expired deadline fails before any command or proxy dispatch.
    runner = FakeProcessRunner()
    cfg = SubstrateActorConfig(
        atespace="demo",
        template="tpl",
        ate_bin="mock-ate",
        proxy_ready_timeout_s=5.0,
    )
    session = SubstrateActorSession("exp-act", cfg, runner=runner)
    with pytest.raises(TimeoutError, match="deadline expired"):
        session.start(deadline=time.monotonic() - 0.5)

    assert runner.run_calls == []
    assert runner.popen_calls == []
    assert session.actor_attempted is False

    # 2) Tight deadline clamps proxy readiness timeout cleanly below proxy_ready_timeout_s.
    zombie = FakePopenHandle(stderr_data=b"still waiting...\n")
    runner2 = FakeProcessRunner(popen_factory=lambda _cmd: zombie)
    session2 = SubstrateActorSession("tight-act", cfg, runner=runner2)
    import re

    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="Timed out starting kubectl-ate proxy") as exc_info:
        session2.start(deadline=t0 + 0.15)
    elapsed = time.monotonic() - t0
    m = re.search(r"after ([0-9.]+)s", str(exc_info.value))
    assert m is not None and float(m.group(1)) <= 0.15
    assert elapsed < 1.5
    assert zombie.events == ["terminate", "wait_after_terminate"]
    # Teardown still runs cleanly with its own timeout despite expired startup deadline.
    assert [tuple(c[1:3]) for c in runner2.run_calls] == [
        ("create", "actor"),
        ("resume", "actor"),
        ("suspend", "actor"),
        ("delete", "actor"),
    ]


def test_actor_session_partial_pipe_stderr_does_not_block_past_timeout() -> None:
    class _PipePopenHandle:
        def __init__(self, r_fd: int) -> None:
            self.stderr = os.fdopen(r_fd, "rb", buffering=0)
            self.events: list[str] = []

        def terminate(self) -> None:
            self.events.append("terminate")

        def kill(self) -> None:
            self.events.append("kill")

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.events.append("wait")
            with contextlib.suppress(OSError):
                self.stderr.close()
            return 0

        def poll(self) -> int | None:
            return 0 if "terminate" in self.events else None

    r_fd, w_fd = os.pipe()
    stop_writer = threading.Event()

    def _writer() -> None:
        try:
            # Write partial line with NO trailing newline and hold writer open past timeout.
            os.write(w_fd, b"starting proxy (no newline yet)")
            stop_writer.wait(timeout=1.5)
        finally:
            with contextlib.suppress(OSError):
                os.close(w_fd)

    wt = threading.Thread(target=_writer, daemon=True)
    wt.start()
    handle = _PipePopenHandle(r_fd)
    runner = FakeProcessRunner(popen_factory=lambda _cmd: handle)
    cfg = SubstrateActorConfig(
        atespace="demo",
        template="tpl",
        ate_bin="mock-ate",
        proxy_ready_timeout_s=0.1,
    )
    session = SubstrateActorSession("pipe-act", cfg, runner=runner)
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="Timed out starting kubectl-ate proxy"):
            session.start()
        elapsed = time.monotonic() - t0
    finally:
        stop_writer.set()
        wt.join(timeout=2.0)

    assert elapsed < 0.8
    assert handle.events == ["terminate", "wait"]
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("resume", "actor"),
        ("suspend", "actor"),
        ("delete", "actor"),
    ]


def test_actor_session_pipe_stderr_matches_chunked_ready_without_newline() -> None:
    class _PipePopenHandle:
        def __init__(self, r_fd: int) -> None:
            self.stderr = os.fdopen(r_fd, "rb", buffering=0)

        def terminate(self) -> None:
            with contextlib.suppress(OSError):
                self.stderr.close()

        def kill(self) -> None:
            self.terminate()

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

        def poll(self) -> int | None:
            return 0

    r_fd, w_fd = os.pipe()

    def _writer() -> None:
        try:
            os.write(w_fd, b"Proxying 127.0.0.1:43")
            time.sleep(0.03)
            os.write(w_fd, b"210 ->")
            time.sleep(0.2)
        finally:
            with contextlib.suppress(OSError):
                os.close(w_fd)

    wt = threading.Thread(target=_writer, daemon=True)
    wt.start()
    runner = FakeProcessRunner(popen_factory=lambda _cmd: _PipePopenHandle(r_fd))
    cfg = SubstrateActorConfig(
        atespace="demo",
        template="tpl",
        ate_bin="mock-ate",
        proxy_ready_timeout_s=1.0,
    )
    session = SubstrateActorSession("chunk-act", cfg, runner=runner)
    try:
        port = session.start()
        assert port == 43210
    finally:
        session.stop()
        wt.join(timeout=2.0)


def test_actor_session_idempotent_recreate_deadline_expiry_avoids_double_delete() -> None:
    deadline = time.monotonic() + 0.12

    def _handler(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["create", "actor"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="actor already exists")
        if cmd[1:3] == ["delete", "actor"]:
            # Simulate stale delete finishing just past the startup deadline.
            time.sleep(0.2)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    runner = FakeProcessRunner(run_handler=_handler)
    cfg = SubstrateActorConfig(atespace="demo", template="tpl", ate_bin="mock-ate")
    session = SubstrateActorSession("recreate-exp", cfg, runner=runner)

    with pytest.raises(TimeoutError, match="deadline expired"):
        session.start(idempotent_recreate=True, deadline=deadline)

    assert session.actor_attempted is False
    # Retry create actor is NOT dispatched, and teardown does NOT emit a second suspend/delete.
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("suspend", "actor"),
        ("delete", "egress-policy"),
        ("delete", "actor"),
    ]


def test_actor_session_delayed_popen_after_absolute_deadline_stops_proxy() -> None:
    handle = FakePopenHandle(stderr_data=b"Proxying 127.0.0.1:44444 -> actor:80\n")

    def _slow_popen(_cmd: list[str]) -> FakePopenHandle:
        time.sleep(0.2)
        return handle

    runner = FakeProcessRunner(popen_factory=_slow_popen)
    cfg = SubstrateActorConfig(
        atespace="demo",
        template="tpl",
        ate_bin="mock-ate",
        proxy_ready_timeout_s=5.0,
    )
    session = SubstrateActorSession("slow-popen", cfg, runner=runner)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="Timed out starting kubectl-ate proxy"):
        session.start(deadline=t0 + 0.1)
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    assert handle.events == ["terminate", "wait_after_terminate"]
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("resume", "actor"),
        ("suspend", "actor"),
        ("delete", "actor"),
    ]


def test_actor_session_continuous_stderr_noise_times_out_in_drain_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _NoisyPipeHandle:
        def __init__(self) -> None:
            r_fd, w_fd = os.pipe()
            self._r_fd = r_fd
            self._w_fd = w_fd
            self.stderr = os.fdopen(r_fd, "rb", buffering=0)
            self.events: list[str] = []

        def terminate(self) -> None:
            self.events.append("terminate")

        def kill(self) -> None:
            self.events.append("kill")

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.events.append("wait")
            with contextlib.suppress(OSError):
                self.stderr.close()
            with contextlib.suppress(OSError):
                os.close(self._w_fd)
            return 0

        def poll(self) -> int | None:
            return 0 if "terminate" in self.events else None

    handle = _NoisyPipeHandle()
    orig_read = os.read
    read_count = {"n": 0}

    class _AlwaysReadySelector:
        def __init__(self) -> None:
            self._fd: int | None = None

        def register(self, fileobj: int, events: int) -> Any:
            del events
            self._fd = fileobj
            return object()

        def select(self, timeout: float | None = None) -> list[tuple[Any, int]]:
            del timeout
            return [(object(), 1)]

        def close(self) -> None:
            return None

    def _endless_filler(fd: int, n: int) -> bytes:
        if not handle.stderr.closed and fd == handle.stderr.fileno():
            read_count["n"] += 1
            return b"still starting...\n"
        return orig_read(fd, n)

    monkeypatch.setattr(selectors, "DefaultSelector", _AlwaysReadySelector)
    monkeypatch.setattr(os, "read", _endless_filler)

    runner = FakeProcessRunner(popen_factory=lambda _cmd: handle)
    cfg = SubstrateActorConfig(
        atespace="demo",
        template="tpl",
        ate_bin="mock-ate",
        proxy_ready_timeout_s=0.1,
    )
    session = SubstrateActorSession("noisy-act", cfg, runner=runner)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="Timed out starting kubectl-ate proxy"):
        session.start()
    elapsed = time.monotonic() - t0

    assert read_count["n"] >= 1
    assert elapsed < 0.8
    assert handle.events == ["terminate", "wait"]
    assert [tuple(c[1:3]) for c in runner.run_calls] == [
        ("create", "actor"),
        ("resume", "actor"),
        ("suspend", "actor"),
        ("delete", "actor"),
    ]


def test_actor_session_supports_high_fd_above_fd_setsize() -> None:
    import fcntl
    import resource

    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target_fd = 1050
    if _soft <= target_fd and (hard == resource.RLIM_INFINITY or hard > target_fd):
        resource.setrlimit(resource.RLIMIT_NOFILE, (target_fd + 16, hard))
        _soft = target_fd + 16
    if _soft <= target_fd:
        pytest.skip("RLIMIT_NOFILE too low for FD >= 1024 regression test")

    r_fd, w_fd = os.pipe()
    try:
        high_fd = fcntl.fcntl(r_fd, fcntl.F_DUPFD_CLOEXEC, target_fd)
    finally:
        os.close(r_fd)
    assert high_fd >= 1024

    def _delayed_writer() -> None:
        time.sleep(0.1)
        with contextlib.suppress(OSError):
            os.write(w_fd, b"Proxying 127.0.0.1:41234 -> actor\n")
        with contextlib.suppress(OSError):
            os.close(w_fd)

    writer = threading.Thread(target=_delayed_writer, daemon=True)
    writer.start()

    class _HighFdHandle:
        def __init__(self, fd: int) -> None:
            self.stderr = os.fdopen(fd, "rb", buffering=0)
            self.events: list[str] = []

        def terminate(self) -> None:
            self.events.append("terminate")

        def kill(self) -> None:
            self.events.append("kill")

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.events.append("wait")
            with contextlib.suppress(OSError):
                self.stderr.close()
            return 0

        def poll(self) -> int | None:
            return 0 if "terminate" in self.events else None

    handle = _HighFdHandle(high_fd)
    runner = FakeProcessRunner(popen_factory=lambda _cmd: handle)
    cfg = SubstrateActorConfig(
        atespace="demo",
        template="tpl",
        ate_bin="mock-ate",
        proxy_ready_timeout_s=2.0,
    )
    session = SubstrateActorSession("high-fd-act", cfg, runner=runner)
    try:
        port = session.start()
        assert port == 41234
        assert session.port == 41234
    finally:
        session.stop(allow_not_found=True)
        writer.join(timeout=2.0)
