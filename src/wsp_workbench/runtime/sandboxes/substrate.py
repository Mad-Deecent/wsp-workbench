"""Optional Agent Substrate (ATE) gVisor sandbox backend.

Zero OpenEvolve or Legion imports: manages ephemeral gVisor actors over a
loopback `kubectl-ate proxy` tunnel with a strict DNS-allowlisted `EgressPolicy`
that injects short-lived ATE Actor JWTs toward the inference router.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shlex
import subprocess
import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from wsp_workbench.runtime.sandboxes.actor_session import (
    ProcessRunner,
    SubstrateActorConfig,
    SubstrateActorSession,
    ate_prefix,
    default_ate_bin,
)
from wsp_workbench.runtime.sandboxes.base import SandboxExecResult

DEFAULT_ATESPACE = os.environ.get("EVOSWARM_ATESPACE", "default")
DEFAULT_TEMPLATE = os.environ.get("EVOSWARM_SANDBOX_TEMPLATE", "legion-sandbox-v1")
DEFAULT_ACTOR_ROUTER_HOST = os.environ.get(
    "EVOSWARM_ACTOR_ROUTER_HOST", "llm-router.example.internal"
)
DEFAULT_JWT_EXPIRATION_SECONDS = 900


def _default_ate_bin() -> str:
    return default_ate_bin()


def _ate_prefix(ate_bin: str, context: str) -> list[str]:
    return ate_prefix(ate_bin, context)


def run_prefix(run_id: str) -> str:
    """Return the RFC-1123 actor-name prefix scoped to `run_id`."""
    slug = re.sub(r"[^a-z0-9-]+", "-", (run_id or "").lower()).strip("-")[:12]
    return f"evoswarm-{slug}-" if slug else "evoswarm-"


def actor_name_for_session(
    session_id: str,
    *,
    run_id: str = "",
    deterministic: bool = False,
) -> str:
    """RFC-1123 lowercase actor name (<= 48 chars) derived from run + session ID."""
    prefix = run_prefix(run_id)
    digest = hashlib.sha256(f"{run_id}:{session_id}".encode()).hexdigest()[:8]
    nonce = "" if deterministic else f"-{uuid.uuid4().hex[:6]}"
    max_slug = max(4, 48 - len(prefix) - 1 - len(digest) - len(nonce))
    slug = re.sub(r"[^a-z0-9-]+", "-", session_id.lower()).strip("-")[:max_slug] or "sb"
    return f"{prefix}{slug}-{digest}{nonce}"[:48].rstrip("-")


def parse_rfc3339(ts: str) -> datetime:
    """Parse an RFC-3339 timestamp (truncating nanoseconds to microseconds)."""
    raw = (ts or "").strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    raw = re.sub(r"(\.\d{6})\d+", r"\1", raw)
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def sweep_substrate_actors(
    *,
    atespace: str = DEFAULT_ATESPACE,
    prefix: str = "evoswarm-",
    max_age_seconds: float | None = None,
    dry_run: bool = False,
    ate_bin: str | None = None,
    context: str | None = None,
) -> dict[str, Any]:
    """List and tear down Substrate actors matching `prefix` (optionally older than `max_age_seconds`)."""
    clean_prefix = (prefix or "").strip()
    if not clean_prefix:
        raise ValueError("prefix must be non-empty")
    resolved_bin = ate_bin or _default_ate_bin()
    resolved_ctx = os.environ.get("SUBSTRATE_KUBE_CONTEXT", "") if context is None else context
    base = _ate_prefix(resolved_bin, resolved_ctx)

    listed = subprocess.run(
        [*base, "get", "actors", "-a", atespace, "-o", "json"],
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    if listed.returncode != 0:
        detail = (listed.stderr or listed.stdout).strip()
        raise RuntimeError(f"kubectl-ate get actors failed (rc={listed.returncode}): {detail}")

    data = json.loads(listed.stdout or "{}")
    actors = data.get("actors") or []
    now = datetime.now(UTC)
    matched: list[str] = []
    for entry in actors:
        meta = entry.get("metadata") or {}
        name = str(meta.get("name") or "")
        if not name.startswith(clean_prefix):
            continue
        if max_age_seconds is not None:
            ts = str(meta.get("createTime") or meta.get("updateTime") or "")
            if not ts:
                continue
            try:
                age_s = (now - parse_rfc3339(ts)).total_seconds()
            except ValueError:
                continue
            if age_s < max_age_seconds:
                continue
        matched.append(name)

    deleted: list[str] = []
    if not dry_run:
        for name in matched:
            for args in (
                ("suspend", "actor", name, "-a", atespace, "--mode=sync"),
                ("delete", "egress-policy", name, "-a", atespace),
                ("delete", "actor", name, "-a", atespace),
            ):
                subprocess.run([*base, *args], capture_output=True, text=True, timeout=60.0, check=False)
            deleted.append(name)

    return {
        "atespace": atespace,
        "prefix": clean_prefix,
        "dry_run": dry_run,
        "matched": matched,
        "deleted": deleted,
    }


def build_router_egress_policy(
    actor_router_host: str,
    *,
    jwt_expiration_seconds: int = DEFAULT_JWT_EXPIRATION_SECONDS,
    extra_http_endpoints: tuple[tuple[str, int], ...] = (),
) -> dict[str, Any]:
    """Build a strict ATE `EgressPolicy` allowing HTTP :80 to `actor_router_host` plus optional endpoints."""
    host = actor_router_host.strip().lower().rstrip(".")
    if not host:
        raise ValueError("actor_router_host must be non-empty")
    rules: list[dict[str, Any]] = [
        {
            "http": {
                "hostnames": [host],
                "ports": {"numbers": [80]},
                "effects": {
                    "replaceHeaders": [
                        {
                            "header": "Authorization",
                            "prefix": "Bearer ",
                            "actorJwt": {
                                "audiences": [f"http://{host}"],
                                "expirationSeconds": int(jwt_expiration_seconds),
                            },
                        }
                    ]
                },
            }
        }
    ]
    for extra_host, extra_port in extra_http_endpoints:
        eh = extra_host.strip().lower().rstrip(".")
        ep = int(extra_port)
        if eh and ep > 0:
            rules.append(
                {
                    "http": {
                        "hostnames": [eh],
                        "ports": {"numbers": [ep]},
                    }
                }
            )
    return {"rules": rules}


class SubstrateSandbox:
    """Async ephemeral gVisor actor sandbox over `kubectl-ate proxy`."""

    supports_host_loopback = False

    def __init__(
        self,
        *,
        session_id: str,
        atespace: str = DEFAULT_ATESPACE,
        template: str = DEFAULT_TEMPLATE,
        actor_router_host: str = DEFAULT_ACTOR_ROUTER_HOST,
        workdir: str = "/workspace",
        run_id: str = "",
        deterministic: bool = False,
        board_advertise_host: str = "",
        board_port: int = 0,
        proxy_advertise_host: str = "",
        proxy_port: int = 0,
        extra_http_endpoints: tuple[tuple[str, int], ...] = (),
        ate_bin: str | None = None,
        context: str | None = None,
        process_runner: ProcessRunner | None = None,
    ) -> None:
        self.session_id = session_id
        self.atespace = atespace or os.environ.get("EVOSWARM_ATESPACE", DEFAULT_ATESPACE)
        self.template = template or DEFAULT_TEMPLATE
        self.actor_router_host = actor_router_host
        self.workdir = workdir
        self.run_id = run_id
        self.deterministic = bool(deterministic)
        self.board_advertise_host = board_advertise_host.strip().lower().rstrip(".")
        self.board_port = int(board_port or 0)
        self.proxy_advertise_host = proxy_advertise_host.strip().lower().rstrip(".")
        self.proxy_port = int(proxy_port or 0)
        normalized_extra: list[tuple[str, int]] = []
        for raw_host, raw_port in extra_http_endpoints:
            host = raw_host.strip().lower().rstrip(".") if isinstance(raw_host, str) else ""
            if not host:
                raise ValueError(f"Invalid extra_http_endpoints host: {raw_host!r}")
            if isinstance(raw_port, bool) or not isinstance(raw_port, int) or not (1 <= raw_port <= 65535):
                raise ValueError(f"Invalid extra_http_endpoints port: {raw_port!r} (expected 1..65535)")
            normalized_extra.append((host, raw_port))
        self.extra_http_endpoints: tuple[tuple[str, int], ...] = tuple(normalized_extra)
        self.supports_host_loopback = bool(self.board_advertise_host)
        self._ate_bin = ate_bin or _default_ate_bin()
        self._context = (
            os.environ.get("SUBSTRATE_KUBE_CONTEXT", "") if context is None else context
        )
        self._process_runner = process_runner
        self._actor_name: str | None = None
        self._session: SubstrateActorSession | None = None
        self._port: int | None = None
        self._client: httpx.AsyncClient | None = None
        self._boot_ms: float | None = None

    def host_url(self, url: str) -> str:
        parts = urlsplit(url)
        if parts.hostname not in ("127.0.0.1", "localhost", "0.0.0.0"):
            return url
        adv_host = ""
        if self.proxy_advertise_host and self.proxy_port > 0 and parts.port == self.proxy_port:
            adv_host = self.proxy_advertise_host
        elif self.board_advertise_host and (not self.board_port or parts.port == self.board_port):
            adv_host = self.board_advertise_host
        elif self.proxy_advertise_host and not self.proxy_port:
            adv_host = self.proxy_advertise_host
        if not adv_host:
            return url
        netloc = f"{adv_host}:{parts.port}" if parts.port else adv_host
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))

    async def start(self) -> None:
        actor_name = actor_name_for_session(
            self.session_id, run_id=self.run_id, deterministic=self.deterministic
        )
        self._actor_name = actor_name
        extra: list[tuple[str, int]] = []
        if self.board_advertise_host and self.board_port > 0:
            extra.append((self.board_advertise_host, self.board_port))
        if self.proxy_advertise_host and self.proxy_port > 0:
            pair = (self.proxy_advertise_host, self.proxy_port)
            if pair not in extra:
                extra.append(pair)
        for pair in self.extra_http_endpoints:
            if pair not in extra:
                extra.append(pair)
        policy = build_router_egress_policy(
            self.actor_router_host,
            extra_http_endpoints=tuple(extra),
        )
        config = SubstrateActorConfig(
            atespace=self.atespace,
            template=self.template,
            remote_port=80,
            ate_bin=self._ate_bin,
            context=self._context,
            proxy_ready_timeout_s=30.0,
            command_timeout_s=180.0,
            teardown_timeout_s=60.0,
        )
        session = SubstrateActorSession(actor_name, config, runner=self._process_runner)
        self._session = session
        try:
            port = await asyncio.to_thread(
                session.start, egress_policy=policy, idempotent_recreate=True
            )
            self._port = port
            self._boot_ms = session.boot_ms
            self._client = httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                timeout=httpx.Timeout(connect=15.0, read=None, write=120.0, pool=15.0),
            )
            resp = await self._client.get("/health", timeout=15.0)
            resp.raise_for_status()
            if self.workdir:
                await self.exec(f"mkdir -p {shlex.quote(self.workdir)}")
        except Exception:
            await self.stop()
            raise

    async def stop(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._port = None
        if self._session is not None:
            await asyncio.to_thread(self._session.stop)
            self._session = None

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> SandboxExecResult:
        if self._client is None or self._port is None:
            raise RuntimeError("SubstrateSandbox is not started")
        payload: dict[str, Any] = {
            "command": command,
            "cwd": cwd or self.workdir,
            "env": dict(env or {}),
        }
        if timeout_sec is not None:
            payload["timeout_sec"] = int(timeout_sec)
        http_timeout = (float(timeout_sec) + 30.0) if timeout_sec is not None else None
        resp = await self._client.post("/exec", json=payload, timeout=http_timeout)
        resp.raise_for_status()
        data = resp.json()
        return SandboxExecResult(
            stdout=data.get("stdout") or "",
            stderr=data.get("stderr") or "",
            return_code=int(data.get("return_code", 1)),
        )
