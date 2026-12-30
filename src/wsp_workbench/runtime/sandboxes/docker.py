"""Ephemeral Docker / Podman container sandbox backend."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import subprocess
import uuid
from urllib.parse import urlsplit, urlunsplit

from wsp_workbench.runtime.sandboxes.base import SandboxExecResult

# Multi-arch image published from this repo (`linux/amd64,linux/arm64`).
# Rollback digest (previous legacy repo image):
#   ghcr.io/mad-deecent/evoswarm-sandbox@sha256:cc19890bcb91a90f74543c2d8044f97fd0bdc03a465a389fb6ec8ba5e4ef2f1a
DEFAULT_DOCKER_IMAGE = (
    "ghcr.io/mad-deecent/wsp-workbench-sandbox"
    "@sha256:307d4681a1d899a3036dcca69e68a1fe81f05ee50b244fde9188b8a3c62da7a3"
)


def detect_container_engine(preferred: str = "") -> str:
    """Return `docker` or `podman` binary path."""
    if preferred:
        return preferred
    for name in ("docker", "podman"):
        found = shutil.which(name)
        if found:
            return found
    return "docker"


def container_name_for_session(session_id: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", session_id.lower()).strip("-")[:24] or "sandbox"
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:6]
    nonce = uuid.uuid4().hex[:6]
    return f"evoswarm-{slug}-{digest}-{nonce}"


def rewrite_loopback_for_container(url: str) -> str:
    """Rewrite `127.0.0.1` / `localhost` URLs to `host.docker.internal`."""
    parts = urlsplit(url)
    if parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        return url
    netloc = "host.docker.internal"
    if parts.port is not None:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


class DockerSandbox:
    """Async ephemeral container sandbox backed by Docker or Podman."""

    supports_host_loopback = True

    def __init__(
        self,
        *,
        session_id: str,
        image: str = DEFAULT_DOCKER_IMAGE,
        workdir: str = "/workspace",
        memory: str = "2g",
        cpus: str = "2",
        network: str = "bridge",
        readonly_workspace: bool = False,
        engine: str = "",
    ) -> None:
        self.session_id = session_id
        self.image = image or DEFAULT_DOCKER_IMAGE
        self.workdir = workdir
        self.memory = memory
        self.cpus = cpus
        self.network = network
        self.readonly_workspace = readonly_workspace
        self._engine = detect_container_engine(engine)
        self._container_name: str | None = None

    def host_url(self, url: str) -> str:
        return rewrite_loopback_for_container(url)

    def build_run_command(self, container_name: str) -> list[str]:
        cmd = [
            self._engine,
            "run",
            "-d",
            "--rm",
            "--name",
            container_name,
            "-w",
            self.workdir,
            "--memory",
            self.memory,
            "--cpus",
            self.cpus,
            "--network",
            self.network,
        ]
        if self.network != "none":
            cmd.extend(["--add-host", "host.docker.internal:host-gateway"])
        if self.readonly_workspace:
            cmd.extend(["--read-only", "--tmpfs", "/tmp:rw,size=512m"])
        cmd.extend([self.image, "sleep", "infinity"])
        return cmd

    def _run_sync(self, args: list[str], *, timeout: float = 120.0) -> SandboxExecResult:
        try:
            proc = subprocess.run(
                args, capture_output=True, text=True, timeout=timeout, check=False
            )
            return SandboxExecResult(
                return_code=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
            )
        except subprocess.TimeoutExpired:
            return SandboxExecResult(return_code=124, stdout="", stderr="command timed out")

    async def start(self) -> None:
        name = container_name_for_session(self.session_id)
        self._container_name = name
        res = await asyncio.to_thread(self._run_sync, self.build_run_command(name))
        if res.return_code != 0:
            self._container_name = None
            raise RuntimeError(
                f"{self._engine} run failed (rc={res.return_code}): {res.stderr.strip()}"
            )
        if not self.readonly_workspace:
            await self.exec(f"mkdir -p {self.workdir}")

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> SandboxExecResult:
        if not self._container_name:
            raise RuntimeError("DockerSandbox is not started")
        args = [self._engine, "exec", "-w", cwd or self.workdir]
        for k, v in (env or {}).items():
            args.extend(["-e", f"{k}={v}"])
        args.extend([self._container_name, "sh", "-lc", command])
        timeout = (float(timeout_sec) + 15.0) if timeout_sec is not None else 120.0
        return await asyncio.to_thread(self._run_sync, args, timeout=timeout)

    async def stop(self) -> None:
        if self._container_name:
            name = self._container_name
            self._container_name = None
            await asyncio.to_thread(self._run_sync, [self._engine, "rm", "-f", name], timeout=30.0)
