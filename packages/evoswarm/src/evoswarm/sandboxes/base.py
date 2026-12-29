"""Shared sandbox protocol and helpers (zero OpenEvolve or Legion imports)."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class SandboxExecResult:
    """Result of executing a shell command inside a sandbox."""

    return_code: int
    stdout: str = ""
    stderr: str = ""


def write_file_command(path: str, content: str) -> str:
    """Return a shell command that safely writes `content` to `path` via heredoc."""
    parent = str(Path(path).parent)
    marker = "__EVOSWARM_EOF__"
    while marker in content:
        marker += "_X"
    return (
        f"mkdir -p {shlex.quote(parent)} && "
        f"cat > {shlex.quote(path)} <<'{marker}'\n"
        f"{content}\n"
        f"{marker}\n"
    )


@runtime_checkable
class SandboxBackend(Protocol):
    """Minimal async contract implemented by local, Docker/Podman, and Substrate sandboxes."""

    workdir: str
    supports_host_loopback: bool

    async def start(self) -> None: ...

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> SandboxExecResult: ...

    async def stop(self) -> None: ...

    def host_url(self, url: str) -> str:
        """Translate a host loopback URL (e.g. `127.0.0.1`) so the sandbox can reach it."""
        ...
