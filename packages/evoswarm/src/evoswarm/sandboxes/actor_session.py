"""Shared ephemeral Agent Substrate (ATE) actor session lifecycle.

Provides a single fault-isolated implementation of ``kubectl-ate`` actor
creation, optional egress-policy creation, resume, loopback proxy tunneling,
and guaranteed teardown across sandbox backends and evaluators.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import select
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

_PROXY_READY_RE = re.compile(rb"Proxying 127\.0\.0\.1:(\d+) ->")
logger = logging.getLogger(__name__)


class PopenHandle(Protocol):
    """Minimal process-handle protocol for ``kubectl-ate proxy`` tunneling."""

    stderr: Any

    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def poll(self) -> int | None: ...


class ProcessRunner(Protocol):
    """Injectable runner for ``kubectl-ate`` commands and proxy tunnels."""

    def run(self, cmd: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]: ...
    def popen_stderr(self, cmd: Sequence[str]) -> PopenHandle: ...


class SubprocessProcessRunner:
    """Default :class:`ProcessRunner` backed by ``subprocess.run`` and ``subprocess.Popen``."""

    def run(self, cmd: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def popen_stderr(self, cmd: Sequence[str]) -> PopenHandle:
        return subprocess.Popen(
            list(cmd),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
        )


@dataclass(frozen=True)
class SubstrateActorConfig:
    """Immutable CLI and timeout configuration for one ephemeral Substrate actor."""

    atespace: str
    template: str
    remote_port: int = 80
    ate_bin: str = ""
    context: str = ""
    kubeconfig: str = ""
    endpoint: str = ""
    token_file: str = ""
    proxy_ready_timeout_s: float = 30.0
    command_timeout_s: float = 120.0
    teardown_timeout_s: float = 60.0


def default_ate_bin() -> str:
    """Resolve the ``kubectl-ate`` binary path from env or ``PATH``."""
    return os.environ.get("KUBECTL_ATE_BIN") or shutil.which("kubectl-ate") or "kubectl-ate"


def ate_prefix(ate_bin: str, context: str) -> list[str]:
    """Build the ``kubectl-ate`` command prefix with optional ``--context``."""
    return [ate_bin, f"--context={context}"] if context else [ate_bin]


def build_ate_cmd(config: SubstrateActorConfig, *args: str) -> list[str]:
    """Build a complete ``kubectl-ate`` command vector from ``config`` and ``args``."""
    cmd = ate_prefix(config.ate_bin or default_ate_bin(), config.context)
    if config.kubeconfig:
        cmd.append(f"--kubeconfig={config.kubeconfig}")
    if config.endpoint:
        cmd.append(f"--endpoint={config.endpoint}")
    if config.token_file:
        cmd.append(f"--token-file={config.token_file}")
    cmd.extend(args)
    return cmd


def is_not_found_error(detail: str) -> bool:
    """Return ``True`` when CLI error output indicates a missing actor or policy."""
    low = (detail or "").lower()
    return "not found" in low or "notfound" in low or "does not exist" in low


def _has_selectable_fileno(stream: Any) -> bool:
    try:
        fd = stream.fileno()
    except (AttributeError, io.UnsupportedOperation, OSError, TypeError, ValueError):
        return False
    return isinstance(fd, int) and fd >= 0


class SubstrateActorSession:
    """Manages one ephemeral Substrate actor and its loopback proxy tunnel.

    Guarantees fault-isolated teardown: ``suspend`` failures are logged as
    warnings and never prevent ``delete egress-policy`` or ``delete actor`` from
    running. Only ``delete`` failures populate the returned ``teardown_error``
    string (and ``last_teardown_error``).
    """

    def __init__(
        self,
        actor_name: str,
        config: SubstrateActorConfig,
        *,
        runner: ProcessRunner | None = None,
    ) -> None:
        self.actor_name = actor_name
        self.config = config
        self._runner: ProcessRunner = runner if runner is not None else SubprocessProcessRunner()
        self._proxy_proc: PopenHandle | None = None
        self.actor_attempted: bool = False
        self.policy_attempted: bool = False
        self.port: int | None = None
        self.boot_ms: float | None = None
        self.last_teardown_error: str = ""

    def _step_timeout(self, deadline: float | None) -> float:
        if deadline is None:
            return self.config.command_timeout_s
        return max(1.0, min(self.config.command_timeout_s, deadline - time.monotonic()))

    def _run_ate(
        self, *args: str, check: bool = True, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        cmd = build_ate_cmd(self.config, *args)
        eff_timeout = self.config.command_timeout_s if timeout is None else timeout
        res = self._runner.run(cmd, timeout=eff_timeout)
        if check and res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(
                f"kubectl-ate {' '.join(args)} failed (rc={res.returncode}): {detail}"
            )
        return res

    def _start_proxy(self) -> int:
        cmd = build_ate_cmd(
            self.config,
            "proxy",
            "actor",
            self.actor_name,
            f"0:{self.config.remote_port}",
            "-a",
            self.config.atespace,
            "--address=127.0.0.1",
        )
        proc = self._runner.popen_stderr(cmd)
        self._proxy_proc = proc
        stderr = proc.stderr
        if stderr is None:
            raise RuntimeError(f"kubectl-ate proxy for actor {self.actor_name} opened no stderr pipe")
        deadline = time.monotonic() + self.config.proxy_ready_timeout_s
        use_select = _has_selectable_fileno(stderr)
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            if use_select:
                try:
                    ready, _, _ = select.select([stderr], [], [], remaining)
                except (io.UnsupportedOperation, OSError, TypeError, ValueError):
                    use_select = False
                else:
                    if not ready:
                        break
            line = stderr.readline()
            if not line:
                break
            match = _PROXY_READY_RE.search(line)
            if match:
                return int(match.group(1))
        raise TimeoutError(
            f"Timed out starting kubectl-ate proxy for actor {self.actor_name} "
            f"after {self.config.proxy_ready_timeout_s}s"
        )

    def _stop_proxy(self) -> None:
        proc = self._proxy_proc
        if proc is None:
            return
        self._proxy_proc = None
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except (subprocess.TimeoutExpired, OSError) as exc:
                    logger.warning("kubectl-ate proxy did not exit after kill: %s", exc)
        except OSError as exc:
            logger.warning("failed stopping kubectl-ate proxy: %s", exc)

    def start(
        self,
        *,
        egress_policy: dict[str, Any] | None = None,
        idempotent_recreate: bool = False,
        tag: str = "",
        deadline: float | None = None,
    ) -> int:
        """Create, optionally attach egress policy, resume, and proxy the actor.

        Returns the bound local loopback port. On any failure (including create
        timeout or proxy startup timeout), cleans up proxy and actor resources
        with ``allow_not_found=True`` before re-raising.
        """
        if self._proxy_proc is not None or self.actor_attempted:
            raise RuntimeError(f"SubstrateActorSession {self.actor_name} is already started")
        self.last_teardown_error = ""
        t0 = time.monotonic()
        create_args = ["create", "actor", self.actor_name, "-a", self.config.atespace]
        if tag:
            create_args.append(f"--tag={tag}")
        else:
            create_args.append(f"--template={self.config.template}")

        try:
            self.actor_attempted = True
            res = self._run_ate(*create_args, check=False, timeout=self._step_timeout(deadline))
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()
                if idempotent_recreate and "already exists" in detail.lower():
                    # Clean up stale actor/policy from a crashed run and retry once.
                    for cleanup_args in (
                        ("suspend", "actor", self.actor_name, "-a", self.config.atespace, "--mode=sync"),
                        ("delete", "egress-policy", self.actor_name, "-a", self.config.atespace),
                        ("delete", "actor", self.actor_name, "-a", self.config.atespace),
                    ):
                        self._run_ate(
                            *cleanup_args,
                            check=False,
                            timeout=self._step_timeout(deadline),
                        )
                    self._run_ate(*create_args, check=True, timeout=self._step_timeout(deadline))
                else:
                    raise RuntimeError(
                        f"kubectl-ate {' '.join(create_args)} failed (rc={res.returncode}): {detail}"
                    )

            if egress_policy is not None:
                with tempfile.NamedTemporaryFile(
                    "w", suffix=".json", delete=False, encoding="utf-8"
                ) as tf:
                    json.dump(egress_policy, tf)
                    tf_path = tf.name
                try:
                    self.policy_attempted = True
                    self._run_ate(
                        "create",
                        "egress-policy",
                        self.actor_name,
                        "-a",
                        self.config.atespace,
                        "-f",
                        tf_path,
                        check=True,
                        timeout=self._step_timeout(deadline),
                    )
                finally:
                    Path(tf_path).unlink(missing_ok=True)

            self._run_ate(
                "resume",
                "actor",
                self.actor_name,
                "-a",
                self.config.atespace,
                check=True,
                timeout=self._step_timeout(deadline),
            )
            port = self._start_proxy()
            self.port = port
            self.boot_ms = (time.monotonic() - t0) * 1000.0
            return port
        except Exception:
            self.stop(allow_not_found=True)
            raise

    def stop(self, *, allow_not_found: bool = False) -> str:
        """Stop the proxy tunnel and tear down any attempted actor/policy.

        Each teardown step is fault-isolated so a failed or timed-out
        ``suspend`` never skips ``delete egress-policy`` or ``delete actor``.
        Returns ``"; ".join(errors)`` containing only ``delete`` errors.
        """
        self._stop_proxy()
        self.port = None
        if not self.actor_attempted:
            return ""

        steps: list[tuple[str, tuple[str, ...], bool]] = [
            (
                "suspend actor",
                ("suspend", "actor", self.actor_name, "-a", self.config.atespace, "--mode=sync"),
                False,
            ),
        ]
        if self.policy_attempted:
            steps.append(
                (
                    "delete egress-policy",
                    ("delete", "egress-policy", self.actor_name, "-a", self.config.atespace),
                    True,
                )
            )
        steps.append(
            (
                "delete actor",
                ("delete", "actor", self.actor_name, "-a", self.config.atespace),
                True,
            )
        )

        errors: list[str] = []
        for label, args, record_error in steps:
            try:
                proc = self._run_ate(*args, check=False, timeout=self.config.teardown_timeout_s)
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()
                    if allow_not_found and is_not_found_error(detail):
                        continue
                    msg = f"{label} {self.actor_name} failed (rc={proc.returncode}): {detail}"
                    if record_error:
                        errors.append(msg)
                    logger.warning(msg)
            except (subprocess.SubprocessError, OSError) as exc:
                msg = f"{label} {self.actor_name} raised {type(exc).__name__}: {exc}"
                if record_error:
                    errors.append(msg)
                logger.warning(msg)

        self.actor_attempted = False
        self.policy_attempted = False
        self.last_teardown_error = "; ".join(errors)
        return self.last_teardown_error


__all__ = [
    "PopenHandle",
    "ProcessRunner",
    "SubprocessProcessRunner",
    "SubstrateActorConfig",
    "SubstrateActorSession",
    "ate_prefix",
    "build_ate_cmd",
    "default_ate_bin",
    "is_not_found_error",
]
