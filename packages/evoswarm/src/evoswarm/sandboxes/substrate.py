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
import select
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from evoswarm.sandboxes.base import SandboxExecResult

DEFAULT_ATESPACE = os.environ.get("EVOSWARM_ATESPACE", "default")
DEFAULT_TEMPLATE = os.environ.get("EVOSWARM_SANDBOX_TEMPLATE", "legion-sandbox-v1")
DEFAULT_ACTOR_ROUTER_HOST = os.environ.get(
    "EVOSWARM_ACTOR_ROUTER_HOST", "llm-router.example.internal"
)
DEFAULT_JWT_EXPIRATION_SECONDS = 900
_PROXY_READY_RE = re.compile(rb"Proxying 127\.0\.0\.1:(\d+) ->")


def _default_ate_bin() -> str:
    return os.environ.get("KUBECTL_ATE_BIN") or shutil.which("kubectl-ate") or "kubectl-ate"


def _ate_prefix(ate_bin: str, context: str) -> list[str]:
    return [ate_bin, f"--context={context}"] if context else [ate_bin]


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
        ate_bin: str | None = None,
        context: str | None = None,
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
        self.supports_host_loopback = bool(self.board_advertise_host)
        self._ate_bin = ate_bin or _default_ate_bin()
        self._context = (
            os.environ.get("SUBSTRATE_KUBE_CONTEXT", "") if context is None else context
        )
        self._actor_name: str | None = None
        self._actor_created = False
        self._policy_created = False
        self._proxy_proc: subprocess.Popen[bytes] | None = None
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

    def _run_ate(
        self, *args: str, check: bool = True, timeout: float = 180.0
    ) -> subprocess.CompletedProcess[str]:
        cmd = [*_ate_prefix(self._ate_bin, self._context), *args]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if check and res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()
            raise RuntimeError(
                f"kubectl-ate {' '.join(args)} failed (rc={res.returncode}): {detail}"
            )
        return res

    def _start_proxy_sync(self, actor_name: str) -> tuple[subprocess.Popen[bytes], int]:
        proc = subprocess.Popen(
            [
                *_ate_prefix(self._ate_bin, self._context),
                "proxy",
                "actor",
                actor_name,
                "0:80",
                "-a",
                self.atespace,
                "--address=127.0.0.1",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        deadline = time.monotonic() + 30.0
        assert proc.stderr is not None
        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            ready, _, _ = select.select([proc.stderr], [], [], remaining)
            if not ready:
                break
            line = proc.stderr.readline()
            if not line:
                break
            match = _PROXY_READY_RE.search(line)
            if match:
                return proc, int(match.group(1))
        proc.terminate()
        raise RuntimeError(f"Timed out starting kubectl-ate proxy for actor {actor_name}")

    def _start_actor_sync(
        self, actor_name: str, policy: dict[str, Any]
    ) -> tuple[subprocess.Popen[bytes], int, float]:
        t0 = time.monotonic()
        create_args = ("create", "actor", actor_name, "-a", self.atespace, f"--template={self.template}")
        res = self._run_ate(*create_args, check=False)
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()
            if "already exists" in detail.lower():
                # Idempotent recreate: clean up stale actor/policy from a crashed run and retry once.
                self._run_ate("suspend", "actor", actor_name, "-a", self.atespace, "--mode=sync", check=False)
                self._run_ate("delete", "egress-policy", actor_name, "-a", self.atespace, check=False)
                self._run_ate("delete", "actor", actor_name, "-a", self.atespace, check=False)
                self._run_ate(*create_args)
            else:
                raise RuntimeError(
                    f"kubectl-ate {' '.join(create_args)} failed (rc={res.returncode}): {detail}"
                )
        self._actor_created = True
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(policy, tf)
            tf_path = tf.name
        try:
            self._run_ate("create", "egress-policy", actor_name, "-a", self.atespace, "-f", tf_path)
            self._policy_created = True
        finally:
            Path(tf_path).unlink(missing_ok=True)
        self._run_ate("resume", "actor", actor_name, "-a", self.atespace)
        proc, port = self._start_proxy_sync(actor_name)
        return proc, port, (time.monotonic() - t0) * 1000.0

    def _teardown_actor_sync(self) -> None:
        if self._proxy_proc is not None:
            self._proxy_proc.terminate()
            try:
                self._proxy_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proxy_proc.kill()
            self._proxy_proc = None
        self._port = None
        if self._actor_name and self._actor_created:
            self._run_ate(
                "suspend",
                "actor",
                self._actor_name,
                "-a",
                self.atespace,
                "--mode=sync",
                check=False,
            )
            if self._policy_created:
                self._run_ate(
                    "delete", "egress-policy", self._actor_name, "-a", self.atespace, check=False
                )
                self._policy_created = False
            self._run_ate("delete", "actor", self._actor_name, "-a", self.atespace, check=False)
            self._actor_created = False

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
        policy = build_router_egress_policy(
            self.actor_router_host,
            extra_http_endpoints=tuple(extra),
        )
        try:
            proc, port, boot_ms = await asyncio.to_thread(
                self._start_actor_sync, actor_name, policy
            )
            self._proxy_proc = proc
            self._port = port
            self._boot_ms = boot_ms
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
        await asyncio.to_thread(self._teardown_actor_sync)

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
