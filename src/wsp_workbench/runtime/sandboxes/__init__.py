"""Pluggable sandbox backends: local, Docker/Podman, and optional Agent Substrate."""

from __future__ import annotations

from typing import Any, Literal

from wsp_workbench.runtime.sandboxes.actor_session import (
    PopenHandle,
    ProcessRunner,
    SubprocessProcessRunner,
    SubstrateActorConfig,
    SubstrateActorSession,
    ate_prefix,
    build_ate_cmd,
    default_ate_bin,
    is_not_found_error,
)
from wsp_workbench.runtime.sandboxes.base import (
    SandboxBackend,
    SandboxExecResult,
    write_file_command,
)
from wsp_workbench.runtime.sandboxes.docker import DEFAULT_DOCKER_IMAGE, DockerSandbox
from wsp_workbench.runtime.sandboxes.local import LocalSandbox
from wsp_workbench.runtime.sandboxes.substrate import (
    DEFAULT_ACTOR_ROUTER_HOST,
    DEFAULT_ATESPACE,
    DEFAULT_TEMPLATE,
    SubstrateSandbox,
    actor_name_for_session,
    build_router_egress_policy,
    run_prefix,
    sweep_substrate_actors,
)

SandboxKind = Literal["local", "docker", "substrate"]


def make_sandbox(
    backend: SandboxKind,
    session_id: str,
    **kwargs: Any,
) -> SandboxBackend:
    """Instantiate a sandbox backend from a simple name and keyword settings."""
    if backend == "local":
        return LocalSandbox(session_id=session_id, workdir=str(kwargs.get("workdir") or ""))
    if backend == "docker":
        return DockerSandbox(
            session_id=session_id,
            image=str(kwargs.get("image") or DEFAULT_DOCKER_IMAGE),
            workdir=str(kwargs.get("workdir") or "/workspace"),
            memory=str(kwargs.get("memory") or "2g"),
            cpus=str(kwargs.get("cpus") or "2"),
            network=str(kwargs.get("network") or "bridge"),
            readonly_workspace=bool(kwargs.get("readonly_workspace", False)),
            engine=str(kwargs.get("engine") or ""),
        )
    if backend == "substrate":
        return SubstrateSandbox(
            session_id=session_id,
            atespace=str(kwargs.get("atespace") or DEFAULT_ATESPACE),
            template=str(kwargs.get("template") or DEFAULT_TEMPLATE),
            actor_router_host=str(kwargs.get("actor_router_host") or DEFAULT_ACTOR_ROUTER_HOST),
            workdir=str(kwargs.get("workdir") or "/workspace"),
            run_id=str(kwargs.get("run_id") or ""),
            deterministic=bool(kwargs.get("deterministic", False)),
            board_advertise_host=str(kwargs.get("board_advertise_host") or ""),
            board_port=int(kwargs.get("board_port") or 0),
            proxy_advertise_host=str(kwargs.get("proxy_advertise_host") or ""),
            proxy_port=int(kwargs.get("proxy_port") or 0),
        )
    raise ValueError(f"Unsupported sandbox backend: {backend!r}")


__all__ = [
    "DEFAULT_ACTOR_ROUTER_HOST",
    "DEFAULT_ATESPACE",
    "DEFAULT_DOCKER_IMAGE",
    "DEFAULT_TEMPLATE",
    "DockerSandbox",
    "LocalSandbox",
    "PopenHandle",
    "ProcessRunner",
    "SandboxBackend",
    "SandboxExecResult",
    "SandboxKind",
    "SubprocessProcessRunner",
    "SubstrateActorConfig",
    "SubstrateActorSession",
    "SubstrateSandbox",
    "actor_name_for_session",
    "ate_prefix",
    "build_ate_cmd",
    "build_router_egress_policy",
    "default_ate_bin",
    "is_not_found_error",
    "make_sandbox",
    "run_prefix",
    "sweep_substrate_actors",
    "write_file_command",
]
