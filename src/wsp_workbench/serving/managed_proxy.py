"""Managed child-subprocess lifecycle for `wsp serve proxy` (ADR-0002 & ADR-0005).

Preserves strict process separation between `CartridgeProxyServer` and
`HostLLMProxy`:
- Both data and admin listeners bind strictly to loopback on ephemeral ports.
- A fresh per-run bearer admin token is generated and passed ONLY via the
  child process environment (never in argv, temp files, or sandbox configs).
- Cleanup is registered immediately upon spawn, before waiting for readiness.
- A bounded startup handshake verifies both listeners (unauthenticated
  `/admin/slots` -> 401, authenticated `/admin/slots` -> 200, `/v1/models`
  lists every expected route).
- Parent-death detection (both `--parent-pid` and stdin EOF watchdog inside
  `wsp serve proxy`) prevents orphan processes after abrupt parent SIGKILL.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Self

import yaml

from wsp_workbench.serving.proxy import ProxyConfig


def _serialize_proxy_config(cfg: ProxyConfig) -> dict[str, Any]:
    backends = [
        {
            "url": b.url,
            **({"api_key": b.api_key} if b.api_key else {}),
            "max_loras": b.max_loras,
            "timeout_s": b.timeout_s,
            "remote_hf_passthrough": b.remote_hf_passthrough,
        }
        for b in cfg.backends
    ]
    routes: dict[str, dict[str, Any]] = {}
    for name, spec in cfg.routes.items():
        entry: dict[str, Any]
        if spec.uri:
            entry = {"uri": spec.uri}
        elif spec.path:
            entry = {"path": spec.path}
        else:
            entry = {"recipe": spec.recipe}
        if spec.mutable is not None:
            entry["mutable"] = bool(spec.mutable)
        routes[name] = entry
    return {
        "base_model": cfg.base_model,
        "max_loras_per_backend": cfg.max_loras_per_backend,
        "enforce_declared_routes": bool(cfg.enforce_declared_routes),
        "backends": backends,
        "routes": routes,
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects on loopback admin probes to prevent token leakage."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


_LOOPBACK_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


def _http_get_status(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 2.0,
) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body


class ManagedCartridgeProxy:
    """Supervises a separate `wsp serve proxy` child subprocess cleanly."""

    def __init__(
        self,
        config: ProxyConfig,
        *,
        cache_dir: Path | str | None = None,
        bases_dir: Path | str | None = None,
        catalog: str = "",
        events_jsonl: Path | str | None = None,
        otel_endpoint: str | None = None,
        startup_timeout_s: float = 15.0,
        shutdown_timeout_s: float = 5.0,
        ready_poll_interval_s: float = 0.05,
        extra_env: dict[str, str] | None = None,
        command_override: list[str] | None = None,
    ) -> None:
        self.config = config
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.bases_dir = Path(bases_dir) if bases_dir is not None else None
        self.catalog = catalog
        self.events_jsonl = Path(events_jsonl) if events_jsonl is not None else None
        self.otel_endpoint = (otel_endpoint or "").strip()
        self.startup_timeout_s = float(startup_timeout_s)
        self.shutdown_timeout_s = float(shutdown_timeout_s)
        self.ready_poll_interval_s = float(ready_poll_interval_s)
        self._extra_env = dict(extra_env or {})
        self._command_override = list(command_override) if command_override is not None else None

        self._admin_token = secrets.token_urlsafe(32)
        self._tmpdir: Path | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_fh: Any = None
        self._stderr_path: Path | None = None
        self._proxy_url = ""
        self._admin_url = ""
        self._child_pid: int | None = None

    @property
    def proxy_url(self) -> str:
        if not self._proxy_url:
            raise RuntimeError("ManagedCartridgeProxy is not started.")
        return self._proxy_url

    @property
    def admin_url(self) -> str:
        if not self._admin_url:
            raise RuntimeError("ManagedCartridgeProxy is not started.")
        return self._admin_url

    @property
    def admin_token(self) -> str:
        return self._admin_token

    @property
    def pid(self) -> int | None:
        return self._child_pid

    def _read_stderr_tail(self, max_chars: int = 1200) -> str:
        if self._stderr_path is None or not self._stderr_path.exists():
            return ""
        try:
            text = self._stderr_path.read_text(encoding="utf-8", errors="replace").strip()
            return text[-max_chars:]
        except OSError:
            return ""

    def _verify_listeners(self) -> None:
        deadline = time.monotonic() + max(0.5, self.startup_timeout_s)
        expected_routes = set(self.config.routes.keys())
        last_err = ""
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"Managed proxy exited prematurely (rc={self._proc.returncode}): "
                    f"{self._read_stderr_tail()}"
                )
            try:
                # 1. Admin listener MUST reject unauthenticated requests (401)
                unauth_status, _ = _http_get_status(
                    f"{self._admin_url}/admin/slots", timeout_s=1.0
                )
                if unauth_status != 401:
                    raise RuntimeError(
                        f"Managed proxy admin endpoint failed auth check: expected 401, got {unauth_status}."
                    )
                # 2. Admin listener MUST accept our fresh per-run Bearer token (200)
                auth_status, auth_body = _http_get_status(
                    f"{self._admin_url}/admin/slots",
                    headers={"Authorization": f"Bearer {self._admin_token}"},
                    timeout_s=1.0,
                )
                if auth_status != 200:
                    raise RuntimeError(
                        f"Managed proxy authenticated /admin/slots returned HTTP {auth_status}: {auth_body[:200]}"
                    )
                slots_doc = json.loads(auth_body)
                listed_routes = set((slots_doc.get("routes") or {}).keys())
                missing_admin = sorted(expected_routes - listed_routes)
                if missing_admin:
                    raise RuntimeError(
                        f"Managed proxy /admin/slots missing expected routes: {missing_admin}"
                    )
                # 3. Data listener MUST return /v1/models containing every expected route
                models_status, models_body = _http_get_status(
                    f"{self._proxy_url}/models", timeout_s=1.0
                )
                if models_status != 200:
                    raise RuntimeError(
                        f"Managed proxy /v1/models returned HTTP {models_status}: {models_body[:200]}"
                    )
                models_doc = json.loads(models_body)
                model_ids = {
                    str(item.get("id", ""))
                    for item in (models_doc.get("data") or [])
                    if isinstance(item, dict)
                }
                missing_models = sorted(expected_routes - model_ids)
                if missing_models:
                    raise RuntimeError(
                        f"Managed proxy /v1/models missing expected routes: {missing_models}"
                    )
                return
            except RuntimeError:
                raise
            except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
                last_err = str(exc)
                time.sleep(self.ready_poll_interval_s)
        raise TimeoutError(
            f"Managed proxy listener handshake timed out after {self.startup_timeout_s:.1f}s "
            f"(last error: {last_err}; stderr: {self._read_stderr_tail()})"
        )

    def start(self) -> Self:
        if self._proc is not None:
            raise RuntimeError("ManagedCartridgeProxy already started.")
        tmpdir = Path(tempfile.mkdtemp(prefix="wsp-managed-proxy-"))
        self._tmpdir = tmpdir
        try:
            cfg_path = tmpdir / "routes.yaml"
            ready_path = tmpdir / "ready.json"
            self._stderr_path = tmpdir / "stderr.log"
            cache_dir = self.cache_dir if self.cache_dir is not None else (tmpdir / "lora-cache")
            cache_dir.mkdir(parents=True, exist_ok=True)

            # Write config with restrictive 0600 permissions (no admin token inside config).
            cfg_fd = os.open(str(cfg_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(cfg_fd, "w", encoding="utf-8") as fh:
                yaml.safe_dump(_serialize_proxy_config(self.config), fh, sort_keys=False)

            if self._command_override is not None:
                cmd = list(self._command_override)
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "wsp_workbench.cli",
                    "serve",
                    "proxy",
                    "--config",
                    str(cfg_path),
                    "--cache-dir",
                    str(cache_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--admin-host",
                    "127.0.0.1",
                    "--admin-port",
                    "0",
                    "--ready-file",
                    str(ready_path),
                    "--parent-pid",
                    str(os.getpid()),
                    "--require-admin-token",
                ]
                if self.bases_dir is not None:
                    cmd.extend(["--bases-dir", str(self.bases_dir)])
                if self.catalog:
                    cmd.extend(["--catalog", self.catalog])
                if self.events_jsonl is not None:
                    cmd.extend(["--events-jsonl", str(self.events_jsonl)])
                if self.otel_endpoint:
                    cmd.extend(["--otel-endpoint", self.otel_endpoint])

            env = dict(os.environ)
            # Admin token passed ONLY via child-only env, never argv or sandbox config.
            env["WSP_PROXY_ADMIN_TOKEN"] = self._admin_token
            env.update(self._extra_env)

            self._stderr_fh = open(self._stderr_path, "wb")
            # Register proc handle immediately upon spawn before any readiness wait.
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_fh,
                env=env,
            )
            self._child_pid = self._proc.pid

            deadline = time.monotonic() + max(0.1, self.startup_timeout_s)
            ready_info: dict[str, Any] | None = None
            while time.monotonic() < deadline:
                rc = self._proc.poll()
                if rc is not None:
                    raise RuntimeError(
                        f"Managed proxy exited prematurely during startup (rc={rc}): "
                        f"{self._read_stderr_tail()}"
                    )
                if ready_path.exists():
                    try:
                        data = json.loads(ready_path.read_text(encoding="utf-8"))
                        if data.get("proxy_url") and data.get("admin_url"):
                            ready_info = data
                            break
                    except (OSError, json.JSONDecodeError):
                        pass
                time.sleep(self.ready_poll_interval_s)

            if ready_info is None:
                raise TimeoutError(
                    f"Managed proxy did not become ready within {self.startup_timeout_s:.1f}s "
                    f"(stderr: {self._read_stderr_tail()})"
                )
            self._proxy_url = str(ready_info["proxy_url"]).rstrip("/")
            self._admin_url = str(ready_info["admin_url"]).rstrip("/")
            self._verify_listeners()
            return self
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=self.shutdown_timeout_s)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except OSError:
                pass
            self._stderr_fh = None
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None
        self._proxy_url = ""
        self._admin_url = ""

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        del exc
        self.stop()


__all__ = ["ManagedCartridgeProxy"]
