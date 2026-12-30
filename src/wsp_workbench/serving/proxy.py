"""Decoupled lazy-loading LoRA cartridge routing proxy for multi-LoRA vLLM backends (Seam 3)."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.client
import http.server
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import socket
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import yaml

from wsp_workbench.serving.backends import VLLMHotSwapBackend
from wsp_workbench.serving.cartridge_id import (
    ALLOWED_CARTRIDGE_FILES as _ALLOWED_CARTRIDGE_FILES,
)
from wsp_workbench.serving.cartridge_id import (
    derive_cartridge_identity,
    format_lora_name,
)
from wsp_workbench.serving.cartridge_id import (
    hash_cartridge_dir as _hash_cartridge_dir,
)
from wsp_workbench.serving.cartridge_id import (
    safe_slug as _safe_slug,
)
from wsp_workbench.telemetry import (
    OTLP_STATUS_ERROR,
    OTLP_STATUS_OK,
    SPAN_KIND_SERVER,
    TelemetryExporter,
    format_traceparent,
    new_span_id,
    new_trace_id,
    parse_traceparent,
)
from wsp_workbench.weights.catalog import resolve_recipe_ref


def _require_compile() -> tuple[Any, Any, Any]:
    """Lazily import recipe compiler dependencies gated behind `[compile]`."""
    try:
        from wsp_workbench.weights.core import compile_delta, resolve_donor_bases
        from wsp_workbench.weights.exporters import get_exporter
    except ImportError as exc:
        raise ImportError(
            "Recipe compilation requires optional extra 'compile': install 'wsp-workbench[compile]'"
        ) from exc
    return compile_delta, resolve_donor_bases, get_exporter

logger = logging.getLogger(__name__)

DEFAULT_MAX_CARTRIDGE_BYTES = 512 * 1024 * 1024  # 512 MiB per file cap
DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024  # 16 MiB JSON request cap
DEFAULT_MAX_METADATA_BYTES = 2 * 1024 * 1024  # 2 MiB remote API metadata cap
DEFAULT_MAX_SSE_LINE_BYTES = 1 * 1024 * 1024  # 1 MiB SSE line cap

_REQUIRED_CARTRIDGE_FILES: frozenset[str] = frozenset(
    {"adapter_model.safetensors", "adapter_config.json"}
)
_FORBIDDEN_SUFFIXES: frozenset[str] = frozenset(
    {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib"}
)
_GH_API_BASE = "https://api.github.com"
_GH_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {"api.github.com", "github.com", "objects.githubusercontent.com"}
)
_GH_SEG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class PoolBusyError(RuntimeError):
    """Raised when every LoRA slot on a backend is actively serving or draining."""


class CartridgeSecurityError(ValueError):
    """Raised when a cartridge directory or downloaded artifact fails validation."""


class RouteFrozenError(RuntimeError):
    """Raised when attempting to swap a route declared immutable/frozen at startup."""


class RouteNotManagedError(KeyError):
    """Raised when attempting to swap an undeclared route while enforce_declared_routes is enabled."""


@dataclass(frozen=True)
class BackendConfig:
    """Connection config for one OpenAI-compatible multi-LoRA vLLM backend replica."""

    url: str
    api_key: str = ""
    max_loras: int = 8
    timeout_s: float = 180.0
    remote_hf_passthrough: bool = False

    def __post_init__(self) -> None:
        _validate_http_url(self.url)
        if self.max_loras < 1:
            raise ValueError(f"max_loras must be >= 1, got {self.max_loras}.")
        if not (self.timeout_s > 0 and math.isfinite(self.timeout_s)):
            raise ValueError(f"timeout_s must be finite and > 0, got {self.timeout_s}.")
        if not isinstance(self.remote_hf_passthrough, bool):
            raise ValueError(
                f"remote_hf_passthrough must be a bool, got {type(self.remote_hf_passthrough).__name__}."
            )


@dataclass(frozen=True)
class RouteSpec:
    """Declarative source specification for a routed cartridge alias."""

    name: str
    path: str = ""
    recipe: str = ""
    uri: str = ""
    mutable: bool | None = None

    def __post_init__(self) -> None:
        sources = [bool(self.path), bool(self.recipe), bool(self.uri)]
        if sum(sources) != 1:
            raise ValueError(
                f"Route {self.name!r} must specify exactly one of 'path', 'recipe', or 'uri'."
            )
        if not self.name or ".." in self.name or self.name.startswith("/") or "\x00" in self.name:
            raise ValueError(f"Invalid route name {self.name!r}.")
        if self.mutable is not None and not isinstance(self.mutable, bool):
            raise ValueError(
                f"Route {self.name!r} mutable must be a bool or None, got {type(self.mutable).__name__}."
            )


@dataclass(frozen=True)
class ProxyConfig:
    """Top-level configuration loaded from `routes.yaml`."""

    base_model: str
    backends: tuple[BackendConfig, ...]
    routes: dict[str, RouteSpec] = field(default_factory=dict)
    max_loras_per_backend: int = 8
    enforce_declared_routes: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enforce_declared_routes, bool):
            raise ValueError(
                f"enforce_declared_routes must be a bool, got {type(self.enforce_declared_routes).__name__}."
            )
        seen_modes: dict[tuple[str, str, int, str], bool] = {}
        for bk in self.backends:
            key = _normalize_backend_key(bk.url)
            prev = seen_modes.get(key)
            if prev is not None and prev != bk.remote_hf_passthrough:
                raise ValueError(
                    f"Backend URL {bk.url!r} cannot be configured with conflicting "
                    "remote_hf_passthrough modes."
                )
            seen_modes[key] = bk.remote_hf_passthrough


@dataclass(frozen=True)
class ResolvedCartridge:
    """Verified local PEFT adapter directory or remote HF repo ID ready for `/v1/load_lora_adapter`."""

    route_name: str
    lora_name: str
    local_path: Path
    content_hash: str
    remote_ref: str = ""

    @property
    def is_remote_hf(self) -> bool:
        return bool(self.remote_ref)

    @property
    def adapter_ref(self) -> str:
        return self.remote_ref if self.remote_ref else str(self.local_path)


def _uri_cache_key(name: str, uri: str) -> str:
    """Build a collision-resistant cache prefix keeping the full 16-char URI hash intact."""
    uri_hash = hashlib.sha256(uri.encode("utf-8")).hexdigest()[:16]
    slug_prefix = _safe_slug(name, max_len=31)
    return f"{slug_prefix}-{uri_hash}"


def _is_ambiguous_backend_error(exc: BaseException) -> bool:
    """Return True when a backend RPC error leaves commit status ambiguous."""
    if isinstance(exc, (TimeoutError, socket.timeout, ConnectionError, http.client.HTTPException)):
        return True
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 408 or exc.code >= 500
    if isinstance(exc, urllib.error.URLError):
        return True
    return isinstance(exc, OSError)


def _is_loopback_host(host: str) -> bool:
    h = host.strip().lower().strip("[]")
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _format_host_for_url(host: str) -> str:
    clean = host.strip().strip("[]")
    if ":" in clean:
        return f"[{clean}]"
    return clean


class _ResponseUsageTracker:
    """Best-effort usage and finish_reason extractor that never alters response bytes."""

    def __init__(self) -> None:
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.finish_reasons: list[str] = []

    def _record_payload(self, obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        usage = obj.get("usage")
        if isinstance(usage, dict):
            inp = usage.get("prompt_tokens", usage.get("input_tokens"))
            out = usage.get("completion_tokens", usage.get("output_tokens"))
            if isinstance(inp, (int, float)) and not isinstance(inp, bool):
                self.input_tokens = int(inp)
            if isinstance(out, (int, float)) and not isinstance(out, bool):
                self.output_tokens = int(out)
        choices = obj.get("choices")
        if isinstance(choices, list):
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                fr = ch.get("finish_reason")
                if fr is not None and str(fr):
                    fr_s = str(fr)
                    if fr_s not in self.finish_reasons:
                        self.finish_reasons.append(fr_s)

    def ingest_json(self, raw: bytes) -> None:
        if not raw:
            return
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        self._record_payload(obj)

    def ingest_sse_line(self, raw_line: bytes) -> None:
        line = raw_line.strip()
        if not line or not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            return
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        self._record_payload(obj)

    def to_attrs(self) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        if self.input_tokens is not None:
            attrs["gen_ai.usage.input_tokens"] = self.input_tokens
        if self.output_tokens is not None:
            attrs["gen_ai.usage.output_tokens"] = self.output_tokens
        if self.finish_reasons:
            attrs["gen_ai.response.finish_reasons"] = list(self.finish_reasons)
        return attrs


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid backend URL {url!r}; expected http(s)://host[:port]/v1.")
    return url.strip().rstrip("/")


def _normalize_backend_key(url: str) -> tuple[str, str, int, str]:
    parsed = urllib.parse.urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path.rstrip("/")
    return (scheme, host, port, path)


def _validate_gh_segment(label: str, value: str) -> str:
    if not value or value in (".", "..") or not _GH_SEG_RE.fullmatch(value):
        raise CartridgeSecurityError(f"Invalid GitHub {label} segment {value!r}.")
    return value


def _is_hf_uri(uri: str) -> bool:
    if "://" not in uri:
        return False
    return uri.split("://", 1)[0].lower() in ("hf", "huggingface")


def _parse_hf_passthrough_repo_id(uri: str) -> str:
    """Validate and extract a bare `owner/repo` ID from `hf://<owner>/<repo>` for remote passthrough."""
    if not uri or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in uri):
        raise CartridgeSecurityError(f"Invalid hf:// URI {uri!r}: contains whitespace or control chars.")
    if "://" not in uri:
        raise CartridgeSecurityError(f"Unsupported cartridge URI {uri!r}; expected hf://<owner>/<repo>.")
    scheme, rest = uri.split("://", 1)
    if scheme.lower() not in ("hf", "huggingface"):
        raise CartridgeSecurityError(
            f"Unsupported URI scheme {scheme!r} for remote_hf_passthrough; expected hf://<owner>/<repo>."
        )
    if "?" in rest or "#" in rest or "\\" in rest:
        raise CartridgeSecurityError(f"Invalid characters in hf:// URI {uri!r}.")
    if "@" in rest:
        raise CartridgeSecurityError(
            f"remote_hf_passthrough does not support @revision in hf:// URI {uri!r}; "
            "use bare hf://<owner>/<repo>."
        )
    parts = rest.split("/")
    if len(parts) != 2:
        raise CartridgeSecurityError(
            f"Invalid hf:// repo ID {uri!r}; expected exact hf://<owner>/<repo>."
        )
    owner = _validate_gh_segment("HF owner", parts[0])
    name = _validate_gh_segment("HF repo", parts[1])
    if ".." in owner or ".." in name:
        raise CartridgeSecurityError(f"Path traversal forbidden in hf:// repo ID {uri!r}.")
    return f"{owner}/{name}"


def _resolve_remote_hf_route(spec: RouteSpec) -> ResolvedCartridge:
    """Build a deterministic `ResolvedCartridge` that passes a bare HF repo ID to a remote vLLM.

    Note: `content_hash` hashes the normalized repo reference (`hf-passthrough:<owner>/<repo>`),
    NOT immutable adapter weights. Same-URI swaps therefore report `unchanged` and do not refresh
    modified upstream weights.
    """
    repo_id = _parse_hf_passthrough_repo_id(spec.uri)
    digest = hashlib.sha256(f"hf-passthrough:{repo_id}".encode("utf-8")).hexdigest()
    lora_name = format_lora_name(spec.name, digest)
    return ResolvedCartridge(
        route_name=spec.name,
        lora_name=lora_name,
        local_path=Path(""),
        content_hash=digest,
        remote_ref=repo_id,
    )


def _normalize_slot_path(path: Path | str, *, is_remote_hf: bool) -> str:
    return str(path) if is_remote_hf else str(Path(path).resolve())


class _RefCountedLockMap:
    """Keyed mutex map that evicts entries automatically when waiters hit zero."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._entries: dict[Any, list[Any]] = {}  # key -> [Lock, refcount]

    @contextlib.contextmanager
    def acquire(self, key: Any):
        with self._guard:
            slot = self._entries.get(key)
            if slot is None:
                slot = [threading.Lock(), 0]
                self._entries[key] = slot
            slot[1] += 1
            lock: threading.Lock = slot[0]
        acquired = False
        try:
            lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                lock.release()
            with self._guard:
                slot = self._entries.get(key)
                if slot is not None:
                    slot[1] -= 1
                    if slot[1] <= 0:
                        del self._entries[key]


class _StrictGitHubRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow only HTTPS redirects to allowlisted GitHub hosts, stripping auth cross-host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        old_parsed = urllib.parse.urlsplit(req.full_url)
        new_parsed = urllib.parse.urlsplit(resolved_url)
        if new_parsed.scheme != "https":
            raise CartridgeSecurityError(f"Refusing non-HTTPS redirect to {resolved_url!r}.")
        new_host = (new_parsed.hostname or "").lower()
        if new_host not in _GH_ALLOWED_HOSTS:
            raise CartridgeSecurityError(f"Refusing redirect to non-allowlisted host {new_host!r}.")
        if new_parsed.port not in (None, 443):
            raise CartridgeSecurityError(f"Refusing redirect to non-443 port {new_parsed.port!r}.")
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved_url)
        old_origin = ((old_parsed.hostname or "").lower(), old_parsed.port or 443)
        new_origin = (new_host, new_parsed.port or 443)
        if new_req is not None and old_origin != new_origin:
            new_req.remove_header("Authorization")
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


_GH_OPENER = urllib.request.build_opener(_StrictGitHubRedirectHandler())


def load_proxy_config(config_path: Path | str) -> ProxyConfig:
    """Parse a declarative `routes.yaml` file into a validated `ProxyConfig`."""
    p = Path(config_path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Proxy config must be a YAML mapping: {p}")

    base_model = str(raw.get("base_model") or "").strip()
    if not base_model:
        raise ValueError("Proxy config requires non-empty 'base_model'.")

    raw_default_max = raw.get("max_loras_per_backend", 8)
    if isinstance(raw_default_max, bool):
        raise ValueError("max_loras_per_backend must be an integer >= 1, not bool.")
    default_max = int(raw_default_max)
    if default_max < 1:
        raise ValueError(f"max_loras_per_backend must be >= 1, got {default_max}.")
    raw_backends = raw.get("backends") or []
    if not isinstance(raw_backends, list) or not raw_backends:
        raise ValueError("Proxy config requires a non-empty 'backends' list.")

    backends: list[BackendConfig] = []
    for entry in raw_backends:
        if isinstance(entry, str):
            backends.append(BackendConfig(url=_validate_http_url(entry), max_loras=default_max))
        elif isinstance(entry, dict):
            url = _validate_http_url(str(entry.get("url") or ""))
            api_key = str(entry.get("api_key") or "")
            api_key_env = str(entry.get("api_key_env") or "").strip()
            if not api_key and api_key_env:
                api_key = os.environ.get(api_key_env, "")
                if not api_key:
                    logger.warning("Backend %s specifies api_key_env=%r but env var is empty/unset.", url, api_key_env)
            raw_max = entry.get("max_loras", default_max)
            if isinstance(raw_max, bool):
                raise ValueError(f"Backend {url} max_loras must be an integer >= 1, not bool.")
            max_loras = int(raw_max)
            timeout_s = float(entry.get("timeout_s", 180.0))
            raw_passthrough = entry.get("remote_hf_passthrough", False)
            if not isinstance(raw_passthrough, bool):
                raise ValueError(
                    f"Backend {url} remote_hf_passthrough must be a bool, got {type(raw_passthrough).__name__}."
                )
            backends.append(
                BackendConfig(
                    url=url,
                    api_key=api_key,
                    max_loras=max_loras,
                    timeout_s=timeout_s,
                    remote_hf_passthrough=raw_passthrough,
                )
            )
        else:
            raise ValueError(f"Invalid backend entry in {p}: {entry!r}")

    routes: dict[str, RouteSpec] = {}
    base_dir = p.parent
    raw_routes = raw.get("routes")
    if raw_routes is not None and not isinstance(raw_routes, dict):
        raise ValueError(f"Proxy config 'routes' must be a mapping in {p}.")
    for name, spec in (raw_routes or {}).items():
        rname = str(name).strip()
        if rname in routes:
            raise ValueError(f"Duplicate route name {rname!r} in {p}.")
        if not isinstance(spec, dict):
            raise ValueError(f"Route {rname!r} must be a mapping in {p}.")
        local_path = str(spec.get("path") or "").strip()
        recipe = str(spec.get("recipe") or "").strip()
        raw_uri = spec.get("uri")
        uri = "" if raw_uri is None else str(raw_uri)
        if not uri.strip():
            uri = ""
        elif not _is_hf_uri(uri.lstrip()):
            uri = uri.strip()
        if local_path:
            lp = Path(local_path)
            if not lp.is_absolute():
                lp = (base_dir / lp).resolve()
            local_path = str(lp)
        if recipe and "://" not in recipe:
            cand = Path(recipe)
            if not cand.is_absolute() and (base_dir / cand).exists():
                recipe = str((base_dir / cand).resolve())
        raw_mutable = spec.get("mutable")
        if raw_mutable is not None and not isinstance(raw_mutable, bool):
            raise ValueError(
                f"Route {rname!r} mutable must be a bool in {p}, got {type(raw_mutable).__name__}."
            )
        routes[rname] = RouteSpec(
            name=rname, path=local_path, recipe=recipe, uri=uri, mutable=raw_mutable
        )

    raw_enforce = raw.get("enforce_declared_routes", False)
    if not isinstance(raw_enforce, bool):
        raise ValueError(
            f"enforce_declared_routes must be a bool in {p}, got {type(raw_enforce).__name__}."
        )
    return ProxyConfig(
        base_model=base_model,
        backends=tuple(backends),
        routes=routes,
        max_loras_per_backend=default_max,
        enforce_declared_routes=raw_enforce,
    )


def validate_cartridge_dir(
    directory: Path | str,
    *,
    max_cartridge_bytes: int = DEFAULT_MAX_CARTRIDGE_BYTES,
    allowed_roots: tuple[Path, ...] = (),
) -> Path:
    """Enforce safetensors-only allowlist, regular files only, no symlinks, and size cap."""
    raw_root = Path(directory)
    try:
        root_st = raw_root.lstat()
    except OSError as exc:
        raise CartridgeSecurityError(f"Cartridge directory does not exist: {raw_root}") from exc
    if stat.S_ISLNK(root_st.st_mode):
        raise CartridgeSecurityError(f"Cartridge root must not be a symlink: {raw_root}")
    if not stat.S_ISDIR(root_st.st_mode):
        raise CartridgeSecurityError(f"Cartridge path is not a directory: {raw_root}")

    resolved_root = raw_root.resolve()
    if allowed_roots:
        ok = any(
            resolved_root == allowed.resolve() or resolved_root.is_relative_to(allowed.resolve())
            for allowed in allowed_roots
        )
        if not ok:
            raise CartridgeSecurityError(
                f"Cartridge path {resolved_root} is outside allowed_local_roots."
            )

    present: set[str] = set()
    for entry in sorted(raw_root.iterdir()):
        st = entry.lstat()
        if stat.S_ISLNK(st.st_mode):
            raise CartridgeSecurityError(f"Symlink forbidden in cartridge directory: {entry}")
        if stat.S_ISDIR(st.st_mode):
            raise CartridgeSecurityError(f"Subdirectory forbidden in cartridge directory: {entry}")
        if not stat.S_ISREG(st.st_mode):
            raise CartridgeSecurityError(f"Non-regular file forbidden in cartridge directory: {entry.name}")
        if entry.suffix.lower() in _FORBIDDEN_SUFFIXES:
            raise CartridgeSecurityError(f"Forbidden pickle/binary artifact: {entry.name}")
        if entry.name not in _ALLOWED_CARTRIDGE_FILES:
            raise CartridgeSecurityError(f"Disallowed file in cartridge directory: {entry.name}")
        if st.st_size > max_cartridge_bytes:
            raise CartridgeSecurityError(
                f"Cartridge file {entry.name} exceeds size cap ({st.st_size} > {max_cartridge_bytes} B)."
            )
        present.add(entry.name)

    missing = _REQUIRED_CARTRIDGE_FILES - present
    if missing:
        raise CartridgeSecurityError(
            f"Cartridge directory {raw_root} missing required files: {sorted(missing)}"
        )
    return resolved_root


class CartridgeResolver:
    """Thread-safe resolver turning local dirs, recipes, or remote URIs into safe PEFT caches."""

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        bases_dir: Path | str | None = None,
        catalog: str | None = None,
        max_cartridge_bytes: int = DEFAULT_MAX_CARTRIDGE_BYTES,
        device: str = "cpu",
        allowed_local_roots: tuple[Path | str, ...] = (),
        allow_remote_recipe_urls: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bases_dir = Path(bases_dir).resolve() if bases_dir else None
        self.catalog = catalog
        self.max_cartridge_bytes = int(max_cartridge_bytes)
        self.device = device
        self.allowed_local_roots = tuple(Path(p).resolve() for p in allowed_local_roots)
        self.allow_remote_recipe_urls = bool(allow_remote_recipe_urls)
        self._locks = _RefCountedLockMap()

    def resolve(
        self,
        spec: RouteSpec,
        *,
        force_refresh: bool = False,
        commit_pointer: bool = True,
    ) -> ResolvedCartridge:
        source_key = f"{spec.path}|{spec.recipe}|{spec.uri}"
        with self._locks.acquire(source_key):
            if spec.path:
                root = validate_cartridge_dir(
                    spec.path,
                    max_cartridge_bytes=self.max_cartridge_bytes,
                    allowed_roots=self.allowed_local_roots,
                )
                ident = derive_cartridge_identity(spec.name, root)
                return ResolvedCartridge(spec.name, ident.lora_name, root, ident.digest)

            if spec.recipe:
                return self._resolve_recipe(spec)

            return self._resolve_uri(spec, force_refresh=force_refresh, commit_pointer=commit_pointer)

    def commit_uri_pointer(self, spec: RouteSpec, resolved: ResolvedCartridge) -> None:
        """Persist the atomic current-digest pointer for a URI route after preload succeeds."""
        if not spec.uri:
            return
        cache_key = _uri_cache_key(spec.name, spec.uri)
        with self._locks.acquire(f"ptr:{cache_key}"):
            self._write_uri_pointer(cache_key, resolved.content_hash, resolved.local_path.name)

    def _match_donor_bases(self, recipe: Any) -> dict[str, Path]:
        if self.bases_dir is None or not self.bases_dir.exists():
            raise ValueError(
                f"Cannot compile recipe {recipe.slug!r} without a valid --bases-dir."
            )
        _compile_delta, resolve_donor_bases, _get_exporter = _require_compile()
        return resolve_donor_bases(recipe, self.bases_dir)

    def _uri_pointer_path(self, cache_key: str) -> Path:
        return self.cache_dir / ".uri_pointers" / f"{cache_key}.json"

    def _write_uri_pointer(self, cache_key: str, digest: str, dir_name: str) -> None:
        ptr_path = self._uri_pointer_path(cache_key)
        ptr_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"digest": digest, "dir": dir_name}, sort_keys=True).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".ptr-", dir=ptr_path.parent)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, ptr_path)
            try:
                dir_fd = os.open(ptr_path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    def _is_valid_cached_dir(self, path: Path, expected_digest: str) -> bool:
        try:
            validate_cartridge_dir(path, max_cartridge_bytes=self.max_cartridge_bytes)
            return _hash_cartridge_dir(path) == expected_digest
        except (OSError, ValueError, CartridgeSecurityError):
            return False

    def _stage_into_cache(
        self,
        slug: str,
        staged_dir: Path,
        digest: str,
        *,
        cache_key: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        validate_cartridge_dir(staged_dir, max_cartridge_bytes=self.max_cartridge_bytes)
        prefix = cache_key if cache_key is not None else _safe_slug(slug)
        dest = self.cache_dir / f"{prefix}-{digest[:12]}"
        with self._locks.acquire(f"dest:{dest}"):
            if dest.exists():
                if not overwrite and self._is_valid_cached_dir(dest, digest):
                    shutil.rmtree(staged_dir, ignore_errors=True)
                    return dest
                if not overwrite:
                    logger.warning(
                        "Existing cache directory %s failed integrity check; replacing with verified download.",
                        dest,
                    )
                old_backup = Path(tempfile.mkdtemp(prefix="wsp-old-", dir=self.cache_dir))
                shutil.rmtree(old_backup, ignore_errors=True)
                os.replace(dest, old_backup)
                try:
                    os.replace(staged_dir, dest)
                except Exception:
                    if not dest.exists():
                        os.replace(old_backup, dest)
                    raise
                shutil.rmtree(old_backup, ignore_errors=True)
                return dest
            try:
                os.replace(staged_dir, dest)
            except OSError:
                if dest.is_dir() and self._is_valid_cached_dir(dest, digest):
                    shutil.rmtree(staged_dir, ignore_errors=True)
                    return dest
                raise
            return dest

    def _resolve_recipe(self, spec: RouteSpec) -> ResolvedCartridge:
        if "://" in spec.recipe and not self.allow_remote_recipe_urls:
            raise CartridgeSecurityError(
                f"Remote recipe URL {spec.recipe!r} blocked by default (allow_remote_recipe_urls=False)."
            )
        if "://" not in spec.recipe:
            if ".." in Path(spec.recipe).parts and self.catalog and "://" in self.catalog:
                raise CartridgeSecurityError(
                    f"Path traversal not allowed in remote catalog recipe ref {spec.recipe!r}."
                )
            if self.allowed_local_roots:
                rp = Path(spec.recipe)
                if rp.is_absolute() or rp.exists() or ".." in rp.parts:
                    resolved_rp = rp.resolve()
                    if not any(
                        resolved_rp == allowed or resolved_rp.is_relative_to(allowed)
                        for allowed in self.allowed_local_roots
                    ):
                        raise CartridgeSecurityError(
                            f"Recipe path {resolved_rp} is outside allowed_local_roots."
                        )

        entry = resolve_recipe_ref(spec.recipe, catalog=self.catalog)
        recipe = entry.recipe
        digest = recipe.canonical_sha256()
        cached = self.cache_dir / f"{_safe_slug(spec.name)}-{digest[:12]}"
        lora_name = format_lora_name(spec.name, digest)
        if cached.is_dir():
            validate_cartridge_dir(cached, max_cartridge_bytes=self.max_cartridge_bytes)
            return ResolvedCartridge(spec.name, lora_name, cached, digest)

        compile_delta, _resolve_donor_bases, get_exporter = _require_compile()
        donor_bases = self._match_donor_bases(recipe)
        delta = compile_delta(recipe, donor_bases, device=self.device)
        tmp = Path(tempfile.mkdtemp(prefix="wsp-build-", dir=self.cache_dir))
        try:
            get_exporter("peft").export(delta, tmp)
            final_dir = self._stage_into_cache(spec.name, tmp, digest)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return ResolvedCartridge(spec.name, lora_name, final_dir, digest)

    def _resolve_uri(
        self,
        spec: RouteSpec,
        *,
        force_refresh: bool = False,
        commit_pointer: bool = True,
    ) -> ResolvedCartridge:
        if "://" not in spec.uri:
            raise ValueError(f"Unsupported cartridge URI {spec.uri!r}.")
        scheme, rest = spec.uri.split("://", 1)
        scheme = scheme.lower()
        rest = rest.strip("/")
        cache_key = _uri_cache_key(spec.name, spec.uri)
        ptr_path = self._uri_pointer_path(cache_key)
        if not force_refresh:
            if ptr_path.is_file():
                try:
                    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
                    if not isinstance(ptr, dict):
                        raise ValueError("Pointer JSON must be an object.")
                    dir_name = ptr.get("dir")
                    expected_digest = ptr.get("digest")
                    if not isinstance(expected_digest, str) or not _SHA256_HEX_RE.fullmatch(expected_digest):
                        raise ValueError("Pointer missing valid full SHA256 digest.")
                    if (
                        not isinstance(dir_name, str)
                        or not dir_name
                        or "/" in dir_name
                        or "\\" in dir_name
                        or ".." in dir_name
                        or "\x00" in dir_name
                        or not dir_name.startswith(f"{cache_key}-")
                    ):
                        raise ValueError(f"Pointer dir {dir_name!r} is invalid for cache key {cache_key!r}.")
                    cached = self.cache_dir / dir_name
                    if not cached.is_dir():
                        raise FileNotFoundError(f"Pointer target {dir_name!r} missing.")
                    validate_cartridge_dir(cached, max_cartridge_bytes=self.max_cartridge_bytes)
                    ident = derive_cartridge_identity(spec.name, cached)
                    if ident.digest != expected_digest:
                        raise ValueError("Pointer target digest mismatch.")
                    return ResolvedCartridge(spec.name, ident.lora_name, cached, ident.digest)
                except (OSError, ValueError, TypeError, json.JSONDecodeError, CartridgeSecurityError) as exc:
                    logger.warning(
                        "Invalid or stale URI cache pointer for %r (%s); re-fetching.",
                        spec.name,
                        exc,
                    )

        tmp = Path(tempfile.mkdtemp(prefix="wsp-fetch-", dir=self.cache_dir))
        try:
            if scheme in ("hf", "huggingface"):
                self._fetch_hf(rest, tmp)
            elif scheme == "s3":
                self._fetch_s3(rest, tmp)
            elif scheme in ("github", "gh"):
                self._fetch_github(rest, tmp)
            else:
                raise ValueError(f"Unsupported cartridge URI scheme {scheme!r} in {spec.uri!r}.")
            validate_cartridge_dir(tmp, max_cartridge_bytes=self.max_cartridge_bytes)
            ident = derive_cartridge_identity(spec.name, tmp)
            # Content-address directory by (bounded_slug, full_uri_hash, content_digest) so refreshes never overwrite in place.
            final_dir = self._stage_into_cache(spec.name, tmp, ident.digest, cache_key=cache_key, overwrite=False)
            if commit_pointer:
                self._write_uri_pointer(cache_key, ident.digest, final_dir.name)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return ResolvedCartridge(spec.name, ident.lora_name, final_dir, ident.digest)

    def _fetch_hf(self, repo_spec: str, dest: Path) -> None:
        try:
            from huggingface_hub import HfApi, snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Fetching hf:// cartridges requires: pip install 'wsp-workbench[hub]'"
            ) from exc
        if "@" in repo_spec:
            repo_id, revision = repo_spec.split("@", 1)
            revision = revision.strip() or None
        else:
            repo_id, revision = repo_spec, None
        repo_id = repo_id.strip("/")
        parts = [p for p in repo_id.split("/") if p]
        if len(parts) != 2:
            raise CartridgeSecurityError(f"Invalid hf:// repo ID {repo_id!r}; expected owner/repo.")
        owner = _validate_gh_segment("HF owner", parts[0])
        name = _validate_gh_segment("HF repo", parts[1])
        repo_id = f"{owner}/{name}"
        token = os.environ.get("HF_TOKEN") or None

        # Pre-flight size check before pulling files into HF's global cache.
        api = HfApi(token=token)
        info = api.model_info(repo_id=repo_id, revision=revision, files_metadata=True)
        for sib in getattr(info, "siblings", None) or []:
            rname = str(getattr(sib, "rfilename", "") or "")
            if rname not in _ALLOWED_CARTRIDGE_FILES:
                continue
            rsize = getattr(sib, "size", None)
            if rsize is not None and int(rsize) > self.max_cartridge_bytes:
                raise CartridgeSecurityError(
                    f"HF file {rname} exceeds size cap ({rsize} > {self.max_cartridge_bytes} B)."
                )

        snap = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=sorted(_ALLOWED_CARTRIDGE_FILES),
                token=token,
            )
        )
        for name in sorted(_ALLOWED_CARTRIDGE_FILES):
            src = snap / name
            if src.is_file():
                if src.stat().st_size > self.max_cartridge_bytes:
                    raise CartridgeSecurityError(f"HF file {name} exceeds size cap.")
                shutil.copy2(src, dest / name)

    def _fetch_s3(self, s3_spec: str, dest: Path) -> None:
        try:
            import boto3
        except ImportError as exc:
            raise ImportError(
                "Fetching s3:// cartridges requires: pip install 'wsp-workbench[s3]'"
            ) from exc
        parts = s3_spec.split("/", 1)
        bucket = parts[0].strip()
        prefix = parts[1].strip("/") if len(parts) > 1 else ""
        if not bucket:
            raise ValueError(f"Invalid s3:// URI target: {s3_spec!r}")
        endpoint_url = os.environ.get("S3_ENDPOINT_URL") or os.environ.get("AWS_ENDPOINT_URL") or None
        client = boto3.client("s3", endpoint_url=endpoint_url)
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}/" if prefix else ""):
            for obj in page.get("Contents") or []:
                key = str(obj["Key"])
                rel = key[len(prefix) + 1 :] if prefix and key.startswith(f"{prefix}/") else key
                if not rel or "/" in rel or rel not in _ALLOWED_CARTRIDGE_FILES:
                    continue
                size = int(obj.get("Size", 0))
                if size > self.max_cartridge_bytes:
                    raise CartridgeSecurityError(f"S3 object {rel} exceeds size cap.")
                body = client.get_object(Bucket=bucket, Key=key)["Body"]
                out_path = dest / rel
                written = 0
                with contextlib.closing(body), out_path.open("wb") as fh:
                    for chunk in iter(lambda: body.read(1024 * 1024), b""):
                        written += len(chunk)
                        if written > self.max_cartridge_bytes:
                            raise CartridgeSecurityError(
                                f"S3 object {rel} exceeded size cap while streaming."
                            )
                        fh.write(chunk)

    def _fetch_github(self, gh_spec: str, dest: Path) -> None:
        if "@" in gh_spec:
            repo, tag = gh_spec.split("@", 1)
        else:
            repo, tag = gh_spec, "latest"
        parts = [p for p in repo.strip("/").split("/") if p]
        if len(parts) != 2:
            raise CartridgeSecurityError(f"Invalid github:// target {gh_spec!r}; expected owner/repo[@tag].")
        owner = _validate_gh_segment("owner", parts[0])
        name = _validate_gh_segment("repo", parts[1])
        rel_url = (
            f"{_GH_API_BASE}/repos/{owner}/{name}/releases/latest"
            if tag == "latest"
            else f"{_GH_API_BASE}/repos/{owner}/{name}/releases/tags/{urllib.parse.quote(_validate_gh_segment('tag', tag), safe='')}"
        )
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "wsp-workbench-proxy"}
        tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(rel_url, headers=headers)
        with _GH_OPENER.open(req, timeout=30) as resp:
            raw_meta = resp.read(DEFAULT_MAX_METADATA_BYTES + 1)
            if len(raw_meta) > DEFAULT_MAX_METADATA_BYTES:
                raise CartridgeSecurityError("GitHub release metadata exceeded size cap.")
            meta = json.loads(raw_meta.decode("utf-8"))
        for asset in meta.get("assets") or []:
            aname = str(asset.get("name") or "")
            if aname not in _ALLOWED_CARTRIDGE_FILES:
                continue
            asize = int(asset.get("size") or 0)
            if asize > self.max_cartridge_bytes:
                raise CartridgeSecurityError(f"GitHub asset {aname} exceeds size cap.")
            dl_url = str(asset.get("browser_download_url") or "")
            dl_parsed = urllib.parse.urlsplit(dl_url)
            if dl_parsed.scheme != "https" or (dl_parsed.hostname or "").lower() not in _GH_ALLOWED_HOSTS:
                raise CartridgeSecurityError(f"Refusing GitHub asset URL {dl_url!r} for {aname}.")
            dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "wsp-workbench-proxy"})
            out_path = dest / aname
            written = 0
            with _GH_OPENER.open(dl_req, timeout=120) as resp, out_path.open("wb") as fh:
                for chunk in iter(lambda: resp.read(1024 * 1024), b""):
                    written += len(chunk)
                    if written > self.max_cartridge_bytes:
                        raise CartridgeSecurityError(f"GitHub asset {aname} exceeded size cap.")
                    fh.write(chunk)


@dataclass
class _SlotEntry:
    adapter_name: str
    local_path: str
    inflight: int = 0
    loading: bool = False
    pending_unload: bool = False
    unloading: bool = False
    last_used: float = field(default_factory=time.monotonic)


class LoraSlotPool:
    """Thread-safe per-backend LRU LoRA slot manager with serialized load/unload & ref-counting."""

    def __init__(
        self,
        backends: list[VLLMHotSwapBackend],
        max_loras: list[int],
        base_model: str,
        *,
        remote_hf_passthrough: list[bool] | None = None,
    ) -> None:
        if len(backends) != len(max_loras):
            raise ValueError("backends and max_loras must have the same length.")
        if remote_hf_passthrough is not None and len(remote_hf_passthrough) != len(backends):
            raise ValueError("backends and remote_hf_passthrough must have the same length.")
        self.backends = backends
        self.max_loras = [max(1, int(m)) for m in max_loras]
        self.base_model = base_model
        self._remote_hf_passthrough = (
            [bool(v) for v in remote_hf_passthrough]
            if remote_hf_passthrough is not None
            else [False] * len(backends)
        )
        self._lock = threading.Lock()
        self._key_locks = _RefCountedLockMap()
        self._slots: list[OrderedDict[str, _SlotEntry]] = [OrderedDict() for _ in backends]
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _safe_list_models(self, backend_idx: int) -> list[str] | None:
        list_fn = getattr(self.backends[backend_idx], "list_models", None)
        if not callable(list_fn):
            return None
        try:
            models = list_fn()
        except Exception as exc:  # noqa: BLE001 - reconciliation is best-effort
            logger.warning("Failed to list models on backend %d: %s", backend_idx, exc)
            return None
        return [str(m) for m in models]

    def release_and_reconcile_if_absent(self, backend_idx: int, adapter_name: str) -> bool:
        """Confirm via `list_models()` whether `adapter_name` is absent and invalidate only that slot.

        Returns True when the backend confirmed `adapter_name` is absent (e.g. after backend restart),
        indicating the caller's ref on that generation has been dropped and it may reload and retry.
        """
        with self._lock:
            orig_entry = self._slots[backend_idx].get(adapter_name)
        if orig_entry is None:
            return False
        models = self._safe_list_models(backend_idx)
        if models is None or adapter_name in models:
            return False
        with self._lock:
            pool = self._slots[backend_idx]
            cur = pool.get(adapter_name)
            if cur is not orig_entry:
                # Another thread already invalidated (and possibly reloaded) this adapter;
                # never touch the newer slot entry or any unrelated adapter.
                return True
            cur.inflight = max(0, cur.inflight - 1)
            cur.last_used = time.monotonic()
            if cur.inflight == 0 and not cur.loading and not cur.unloading:
                del pool[adapter_name]
            else:
                cur.pending_unload = True
        return True

    def reconcile_backend(self, backend_idx: int) -> None:
        """Sync local slot state with a vLLM backend on startup or after a backend restart."""
        models = self._safe_list_models(backend_idx)
        if models is None:
            return
        reported = {mid for mid in models if mid != self.base_model}
        with self._lock:
            pool = self._slots[backend_idx]
            # Drop stale local slots absent from the backend (e.g. after backend restart).
            for name in list(pool.keys()):
                if name in reported:
                    continue
                entry = pool[name]
                if entry.loading or entry.unloading:
                    continue
                if entry.inflight == 0:
                    del pool[name]
                else:
                    entry.pending_unload = True
            # Track pre-existing unknown backend adapters as unverified/pending_unload so
            # they count against max_loras without ever being served blindly by name alone.
            for mid in sorted(reported):
                if mid in pool:
                    continue
                if len(pool) >= self.max_loras[backend_idx]:
                    logger.warning(
                        "Backend %d reports more loaded adapters than max_loras=%d; ignoring %r.",
                        backend_idx,
                        self.max_loras[backend_idx],
                        mid,
                    )
                    break
                pool[mid] = _SlotEntry(adapter_name=mid, local_path="", pending_unload=True)

    def pick_backend(
        self,
        adapter_name: str | None,
        local_path: Path | str | None = None,
        *,
        is_remote_hf: bool = False,
        allowed_indices: list[int] | None = None,
    ) -> int:
        """Prefer a replica where `adapter_name` (with matching `local_path`) is warm; else least-loaded."""
        path_str = (
            _normalize_slot_path(local_path, is_remote_hf=is_remote_hf)
            if local_path is not None
            else None
        )
        candidates = list(range(len(self._slots))) if allowed_indices is None else list(allowed_indices)
        if not candidates:
            raise CartridgeSecurityError("No eligible backend replica available for route.")
        with self._lock:
            if adapter_name:
                warm = [
                    idx
                    for idx in candidates
                    if adapter_name in self._slots[idx]
                    and not self._slots[idx][adapter_name].pending_unload
                    and not self._slots[idx][adapter_name].unloading
                    and (path_str is None or self._slots[idx][adapter_name].local_path == path_str)
                ]
                if warm:
                    return min(
                        warm,
                        key=lambda i: (sum(s.inflight for s in self._slots[i].values()), len(self._slots[i]), i),
                    )
            return min(
                candidates,
                key=lambda i: (sum(s.inflight for s in self._slots[i].values()), len(self._slots[i]), i),
            )

    def _unload_slot_serialized(self, backend_idx: int, adapter_name: str, *, is_eviction: bool) -> bool:
        """Serialize `unload_cartridge` under `(backend_idx, adapter_name)` lock; reconcile on error."""
        with self._key_locks.acquire((backend_idx, adapter_name)):
            with self._lock:
                pool = self._slots[backend_idx]
                entry = pool.get(adapter_name)
                if entry is None or entry.inflight > 0 or entry.loading or not entry.pending_unload:
                    return False
            try:
                self.backends[backend_idx].unload_cartridge(adapter_name)
            except Exception as exc:  # noqa: BLE001 - reconcile against backend before keeping quarantined
                models = self._safe_list_models(backend_idx)
                if models is not None and adapter_name not in models:
                    logger.warning(
                        "Unload of adapter %r on backend %d raised %s, but backend reports it absent; clearing slot.",
                        adapter_name,
                        backend_idx,
                        type(exc).__name__,
                    )
                else:
                    logger.warning(
                        "Failed to unload adapter %r on backend %d (slot kept quarantined): %s",
                        adapter_name,
                        backend_idx,
                        exc,
                    )
                    with self._lock:
                        cur = self._slots[backend_idx].get(adapter_name)
                        if cur is not None:
                            cur.unloading = False
                    return False
            with self._lock:
                cur = self._slots[backend_idx].get(adapter_name)
                if cur is not None and cur.inflight == 0 and cur.pending_unload:
                    del self._slots[backend_idx][adapter_name]
                    if is_eviction:
                        self._evictions += 1
                    return True
                return False

    def acquire(
        self,
        backend_idx: int,
        adapter_name: str,
        local_path: Path | str,
        *,
        is_remote_hf: bool = False,
    ) -> None:
        """Ensure `adapter_name` is mounted on `backend_idx` and increment its inflight refcount."""
        if self._remote_hf_passthrough[backend_idx] != is_remote_hf:
            mode = "remote_hf_passthrough" if self._remote_hf_passthrough[backend_idx] else "local-path"
            raise CartridgeSecurityError(
                f"Backend {backend_idx} ({mode}) cannot load adapter {adapter_name!r} "
                f"with is_remote_hf={is_remote_hf}."
            )
        path_str = _normalize_slot_path(local_path, is_remote_hf=is_remote_hf)
        failed_victims: set[str] = set()
        while True:
            # Fast path when warm, ready, and matching exact local_path.
            with self._lock:
                pool = self._slots[backend_idx]
                existing = pool.get(adapter_name)
                if (
                    existing is not None
                    and not existing.loading
                    and not existing.pending_unload
                    and not existing.unloading
                    and existing.local_path == path_str
                ):
                    pool.move_to_end(adapter_name)
                    existing.inflight += 1
                    existing.last_used = time.monotonic()
                    self._hits += 1
                    return

            # If target has a mismatched local_path or is idle-quarantined, unload before reloading.
            drain_self = False
            victim_name: str | None = None
            with self._lock:
                pool = self._slots[backend_idx]
                existing = pool.get(adapter_name)
                if (
                    existing is not None
                    and not existing.loading
                    and not existing.unloading
                    and not existing.pending_unload
                    and existing.local_path != path_str
                ):
                    existing.pending_unload = True
                if existing is not None and existing.pending_unload:
                    if existing.inflight > 0 or existing.unloading:
                        raise PoolBusyError(
                            f"Adapter {adapter_name!r} is draining on backend {backend_idx}."
                        )
                    existing.unloading = True
                    drain_self = True
                elif existing is None and len(pool) >= self.max_loras[backend_idx]:
                    # Prefer healthy idle slots first; fall back to quarantined idle slots not yet failed.
                    healthy_idle = [
                        e for e in pool.values()
                        if e.inflight == 0 and not e.loading and not e.unloading and not e.pending_unload
                        and e.adapter_name not in failed_victims
                    ]
                    quarantined_idle = [
                        e for e in pool.values()
                        if e.inflight == 0 and not e.loading and not e.unloading and e.pending_unload
                        and e.adapter_name not in failed_victims
                    ]
                    victim = healthy_idle[0] if healthy_idle else (quarantined_idle[0] if quarantined_idle else None)
                    if victim is None:
                        raise PoolBusyError(
                            f"All {self.max_loras[backend_idx]} LoRA slots on backend {backend_idx} are busy."
                        )
                    victim.pending_unload = True
                    victim.unloading = True
                    victim_name = victim.adapter_name

            if drain_self:
                if not self._unload_slot_serialized(backend_idx, adapter_name, is_eviction=False):
                    raise PoolBusyError(
                        f"Adapter {adapter_name!r} failed to unload prior to reload on backend {backend_idx}."
                    )
                continue

            if victim_name is not None:
                unloaded = self._unload_slot_serialized(backend_idx, victim_name, is_eviction=True)
                if not unloaded:
                    failed_victims.add(victim_name)
                continue

            # Acquire per-adapter lock (no second key lock ever held inside -> deadlock-free).
            with self._key_locks.acquire((backend_idx, adapter_name)):
                should_load = False
                need_retry = False
                with self._lock:
                    pool = self._slots[backend_idx]
                    existing = pool.get(adapter_name)
                    if existing is not None:
                        if existing.pending_unload or existing.unloading:
                            if existing.inflight > 0 or existing.unloading:
                                raise PoolBusyError(
                                    f"Adapter {adapter_name!r} is draining on backend {backend_idx}."
                                )
                            need_retry = True
                        elif not existing.loading:
                            if existing.local_path == path_str:
                                pool.move_to_end(adapter_name)
                                existing.inflight += 1
                                existing.last_used = time.monotonic()
                                self._hits += 1
                                return
                            existing.pending_unload = True
                            need_retry = True
                    elif len(pool) >= self.max_loras[backend_idx]:
                        need_retry = True
                    else:
                        pool[adapter_name] = _SlotEntry(
                            adapter_name=adapter_name,
                            local_path=path_str,
                            inflight=1,
                            loading=True,
                        )
                        should_load = True

                if need_retry:
                    time.sleep(0.01)
                    continue

                if should_load:
                    try:
                        if is_remote_hf:
                            self.backends[backend_idx].load_cartridge(
                                adapter_name, path_str, is_remote_hf=True
                            )
                        else:
                            self.backends[backend_idx].load_cartridge(adapter_name, path_str)
                    except Exception as exc:
                        ambiguous = _is_ambiguous_backend_error(exc)
                        models = self._safe_list_models(backend_idx)
                        with self._lock:
                            cur = self._slots[backend_idx].get(adapter_name)
                            if cur is not None and cur.loading:
                                if (models is not None and adapter_name in models) or (models is None and ambiguous):
                                    # list_models() only exposes IDs and cannot verify adapter identity;
                                    # quarantine so it cannot be served unverified or orphaned, and reload on next acquire.
                                    logger.warning(
                                        "Load of adapter %r on backend %d raised %s; quarantining slot for clean reload.",
                                        adapter_name,
                                        backend_idx,
                                        type(exc).__name__,
                                    )
                                    cur.loading = False
                                    cur.inflight = max(0, cur.inflight - 1)
                                    cur.local_path = ""
                                    cur.pending_unload = True
                                    cur.unloading = False
                                else:
                                    del self._slots[backend_idx][adapter_name]
                        raise
                    with self._lock:
                        cur = self._slots[backend_idx].get(adapter_name)
                        if cur is not None:
                            cur.loading = False
                            cur.last_used = time.monotonic()
                            self._slots[backend_idx].move_to_end(adapter_name)
                        self._misses += 1
                    return

    def acquire_if_loaded(self, backend_idx: int, adapter_name: str) -> bool:
        """Increment inflight on `adapter_name` if it is currently healthy and loaded on `backend_idx`."""
        with self._lock:
            entry = self._slots[backend_idx].get(adapter_name)
            if (
                entry is None
                or entry.loading
                or entry.pending_unload
                or entry.unloading
            ):
                return False
            entry.inflight += 1
            entry.last_used = time.monotonic()
            return True

    def release(self, backend_idx: int, adapter_name: str) -> None:
        """Decrement inflight refcount and unload if marked pending_unload with 0 remaining."""
        should_unload = False
        with self._lock:
            pool = self._slots[backend_idx]
            entry = pool.get(adapter_name)
            if entry is None:
                return
            entry.inflight = max(0, entry.inflight - 1)
            entry.last_used = time.monotonic()
            if entry.inflight == 0 and entry.pending_unload and not entry.unloading:
                entry.unloading = True
                should_unload = True
        if should_unload:
            self._unload_slot_serialized(backend_idx, adapter_name, is_eviction=False)

    def flag_drain(self, adapter_name: str) -> list[int]:
        """Flag `adapter_name` pending_unload without I/O; return backend indices ready to unload."""
        to_unload: list[int] = []
        with self._lock:
            for idx, pool in enumerate(self._slots):
                entry = pool.get(adapter_name)
                if entry is None:
                    continue
                entry.pending_unload = True
                if entry.inflight == 0 and not entry.loading and not entry.unloading:
                    entry.unloading = True
                    to_unload.append(idx)
        return to_unload

    def release_and_flag_drain(self, backend_idx: int, adapter_name: str) -> list[int]:
        """Atomically decrement inflight on `backend_idx` and flag `adapter_name` for drain."""
        to_unload: list[int] = []
        with self._lock:
            pool = self._slots[backend_idx]
            entry = pool.get(adapter_name)
            if entry is not None:
                entry.inflight = max(0, entry.inflight - 1)
                entry.last_used = time.monotonic()
            for idx, p in enumerate(self._slots):
                e = p.get(adapter_name)
                if e is None:
                    continue
                e.pending_unload = True
                if e.inflight == 0 and not e.loading and not e.unloading:
                    e.unloading = True
                    to_unload.append(idx)
        return to_unload

    def finish_drain(self, adapter_name: str, backend_indices: list[int]) -> list[int]:
        """Execute serialized unloads for backends previously reserved by `flag_drain`."""
        unloaded_now: list[int] = []
        for idx in backend_indices:
            if self._unload_slot_serialized(idx, adapter_name, is_eviction=False):
                unloaded_now.append(idx)
        return unloaded_now

    def mark_drain(self, adapter_name: str) -> list[int]:
        """Flag `adapter_name` for unload across all backends; unload idle entries immediately."""
        to_unload = self.flag_drain(adapter_name)
        return self.finish_drain(adapter_name, to_unload)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "backends": [
                    {
                        "index": idx,
                        "url": self.backends[idx].base_url,
                        "max_loras": self.max_loras[idx],
                        "slots": [
                            {
                                "adapter_name": s.adapter_name,
                                "inflight": s.inflight,
                                "loading": s.loading,
                                "pending_unload": s.pending_unload,
                                "unloading": s.unloading,
                            }
                            for s in pool.values()
                        ],
                    }
                    for idx, pool in enumerate(self._slots)
                ],
            }


def _read_request_body(handler: http.server.BaseHTTPRequestHandler, max_bytes: int = DEFAULT_MAX_REQUEST_BYTES) -> tuple[bytes | None, tuple[int, str] | None]:
    te_vals = handler.headers.get_all("Transfer-Encoding") or []
    for te in te_vals:
        if te.strip().lower() not in ("", "identity"):
            return None, (501, f"Transfer-Encoding {te!r} request bodies are not supported.")
    cl_vals = handler.headers.get_all("Content-Length") or []
    if len(cl_vals) > 1:
        return None, (400, "Duplicate Content-Length headers are not allowed.")
    raw_len = (cl_vals[0] if cl_vals else "").strip()
    if not raw_len:
        return b"", None
    if not raw_len.isascii() or not raw_len.isdigit():
        return None, (400, f"Invalid Content-Length header: {raw_len!r}.")
    length = int(raw_len)
    if length > max_bytes:
        return None, (413, f"Request body exceeds limit ({length} > {max_bytes} B).")
    if length == 0:
        return b"", None
    data = handler.rfile.read(length)
    if len(data) != length:
        return None, (400, f"Truncated request body (expected {length} B, got {len(data)} B).")
    return data, None


def _parse_host_header(host_hdr: str) -> str | None:
    """Strictly parse Host header (including bracketed IPv6 literals) or return None."""
    raw = host_hdr.strip()
    if not raw:
        return ""
    if raw.startswith("["):
        if raw.count("[") != 1 or raw.count("]") != 1:
            return None
        addr_part, rest = raw[1:].split("]", 1)
        if rest and not re.fullmatch(r":\d+", rest):
            return None
        try:
            ipaddress.IPv6Address(addr_part)
        except ValueError:
            return None
        return addr_part.lower()
    if "[" in raw or "]" in raw:
        return None
    if ":" in raw:
        host_part, port_part = raw.rsplit(":", 1)
        if not port_part.isdigit() or not host_part:
            return None
        return host_part.lower()
    return raw.lower()


def _make_http_server(
    host: str, port: int, handler: type[http.server.BaseHTTPRequestHandler]
) -> http.server.ThreadingHTTPServer:
    clean_host = host.strip().strip("[]")
    family = socket.AF_INET6 if ":" in clean_host else socket.AF_INET

    class _Server(http.server.ThreadingHTTPServer):
        address_family = family
        allow_reuse_address = True

    return _Server((clean_host, port), handler)


def _open_backend_conn(
    base_url: str, path: str, timeout_s: float
) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    req_path = urllib.parse.urlsplit(path).path
    if prefix.endswith("/v1") and req_path.startswith("/v1/"):
        target_path = f"{prefix}{req_path[3:]}"
    else:
        target_path = f"{prefix}{req_path}"
    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(host, port, timeout=timeout_s)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=timeout_s)
    )
    return conn, target_path


class CartridgeProxyServer:
    """OpenAI-compatible routing proxy + loopback-only admin server for hot-swapping cartridges."""

    def __init__(
        self,
        config: ProxyConfig,
        resolver: CartridgeResolver,
        *,
        host: str = "127.0.0.1",
        port: int = 8081,
        admin_host: str = "127.0.0.1",
        admin_port: int = 8082,
        admin_token: str = "",
        allow_remote_admin: bool = False,
        require_admin_token: bool = False,
        reconcile_on_start: bool = True,
        telemetry: TelemetryExporter | None = None,
        events_jsonl: Path | str | None = None,
        otel_endpoint: str | None = None,
        service_name: str | None = None,
    ) -> None:
        if not allow_remote_admin and not _is_loopback_host(admin_host):
            raise ValueError(
                f"Refusing to bind admin server to non-loopback host {admin_host!r}; "
                "pass allow_remote_admin=True only inside an isolated network."
            )
        if allow_remote_admin and not _is_loopback_host(admin_host) and not admin_token.strip():
            raise ValueError(
                "Binding admin server to a non-loopback host requires a non-empty admin_token."
            )
        if require_admin_token and not admin_token.strip():
            raise ValueError(
                "require_admin_token=True requires a non-empty admin_token even on loopback."
            )
        self.config = config
        self.resolver = resolver
        self.host = host
        self.port = int(port)
        self.admin_host = admin_host
        self.admin_port = int(admin_port)
        self._admin_token = admin_token.strip()
        self._allow_remote_admin = bool(allow_remote_admin)
        self.reconcile_on_start = reconcile_on_start
        if telemetry is not None:
            self.telemetry = telemetry
            self._owns_telemetry = False
        else:
            self.telemetry = TelemetryExporter.from_env(
                events_jsonl=events_jsonl,
                otel_endpoint=otel_endpoint,
                service_name=service_name or "wsp-cartridge-proxy",
            )
            self._owns_telemetry = True

        self._backends = [
            VLLMHotSwapBackend(
                base_url=b.url,
                base_model=config.base_model,
                timeout=b.timeout_s,
                api_key=b.api_key,
            )
            for b in config.backends
        ]
        self.pool = LoraSlotPool(
            self._backends,
            [b.max_loras for b in config.backends],
            config.base_model,
            remote_hf_passthrough=[b.remote_hf_passthrough for b in config.backends],
        )
        self._remote_backend_indices = [
            idx for idx, b in enumerate(config.backends) if b.remote_hf_passthrough
        ]
        self._local_backend_indices = [
            idx for idx, b in enumerate(config.backends) if not b.remote_hf_passthrough
        ]
        self._routes_lock = threading.Lock()
        self._swap_lock = threading.Lock()
        self._route_specs: dict[str, RouteSpec] = dict(config.routes)
        # Snapshot immutable startup adaptation policy — never overwritten by incoming swaps.
        self._enforce_declared_routes: bool = bool(config.enforce_declared_routes)
        self._startup_route_mutable: dict[str, bool | None] = {
            rname: rspec.mutable for rname, rspec in config.routes.items()
        }
        self._resolved: dict[str, ResolvedCartridge] = {}
        self._swaps = 0

        self._proxy_server: http.server.ThreadingHTTPServer | None = None
        self._admin_server: http.server.ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []

    @property
    def url(self) -> str:
        if self._proxy_server is None:
            raise RuntimeError("CartridgeProxyServer is not started.")
        bound_port = int(self._proxy_server.server_address[1])
        return f"http://{_format_host_for_url(self.host)}:{bound_port}/v1"

    @property
    def admin_url(self) -> str:
        if self._admin_server is None:
            raise RuntimeError("CartridgeProxyServer admin listener is not started.")
        bound_port = int(self._admin_server.server_address[1])
        return f"http://{_format_host_for_url(self.admin_host)}:{bound_port}"

    def _swap_version(self) -> int:
        with self._routes_lock:
            return self._swaps

    def _resolve_for_backends(
        self,
        spec: RouteSpec,
        *,
        force_refresh: bool = False,
        commit_pointer: bool = True,
    ) -> ResolvedCartridge:
        """Resolve `spec`, routing `hf://` to passthrough backends without local download when enabled."""
        if self._remote_backend_indices:
            if spec.uri and _is_hf_uri(spec.uri.lstrip()):
                return _resolve_remote_hf_route(spec)
            if not self._local_backend_indices:
                raise CartridgeSecurityError(
                    f"Route {spec.name!r} uses a non-HF source, but all configured backends have "
                    "remote_hf_passthrough=True; refusing to send local paths to remote backends."
                )
        return self.resolver.resolve(spec, force_refresh=force_refresh, commit_pointer=commit_pointer)

    def _eligible_backends(self, resolved: ResolvedCartridge) -> list[int]:
        if resolved.is_remote_hf:
            return self._remote_backend_indices
        return self._local_backend_indices

    def _get_or_resolve_route(self, route_name: str) -> ResolvedCartridge | None:
        with self._routes_lock:
            resolved = self._resolved.get(route_name)
            if resolved is not None:
                return resolved
            spec = self._route_specs.get(route_name)
        if spec is None:
            return None
        resolved = self._resolve_for_backends(spec, commit_pointer=False)
        with self._routes_lock:
            current = self._resolved.get(route_name)
            if current is not None:
                return current
            if spec.uri and not resolved.is_remote_hf:
                self.resolver.commit_uri_pointer(spec, resolved)
            self._resolved[route_name] = resolved
            return resolved

    def swap_route(self, route_name: str, spec: RouteSpec) -> dict[str, Any]:
        """Serialize swaps: pre-load `v2`, commit restart pointer, switch `route_name`, and drain `v1`."""
        with self._swap_lock:
            # Enforce immutable startup route policy BEFORE resolving/downloading challenger.
            if route_name not in self._startup_route_mutable:
                if self._enforce_declared_routes:
                    raise RouteNotManagedError(
                        f"Route {route_name!r} is not declared in the startup managed route table."
                    )
            elif self._startup_route_mutable[route_name] is False:
                raise RouteFrozenError(
                    f"Route {route_name!r} is declared frozen/immutable at startup and cannot be swapped."
                )
            new_res = self._resolve_for_backends(
                spec, force_refresh=bool(spec.uri), commit_pointer=False
            )
            with self._routes_lock:
                old_res = self._resolved.get(route_name)
                if old_res is not None and old_res.lora_name == new_res.lora_name:
                    if spec.uri and not new_res.is_remote_hf:
                        self.resolver.commit_uri_pointer(spec, new_res)
                    self._route_specs[route_name] = spec
                    return {
                        "swapped": False,
                        "reason": "unchanged",
                        "route": route_name,
                        "lora_name": new_res.lora_name,
                    }

            incumbent_lora = old_res.lora_name if old_res is not None else None
            # Pre-load v2 on an eligible backend while pinning incumbent and v2 so a failed
            # or capacity-constrained swap never evicts the currently serving adapter.
            eligible = list(self._eligible_backends(new_res))
            tried_indices: list[int] = []
            target_idx = -1
            pinned_incumbent = False
            acquired_new = False
            last_busy: PoolBusyError | None = None
            while len(tried_indices) < len(eligible):
                remaining = [i for i in eligible if i not in tried_indices]
                cand_idx = (
                    self.pool.pick_backend(
                        new_res.lora_name,
                        new_res.adapter_ref,
                        is_remote_hf=True,
                        allowed_indices=remaining,
                    )
                    if new_res.is_remote_hf
                    else self.pool.pick_backend(
                        new_res.lora_name,
                        new_res.local_path,
                        allowed_indices=remaining,
                    )
                )
                tried_indices.append(cand_idx)
                cand_pinned = (
                    self.pool.acquire_if_loaded(cand_idx, incumbent_lora)
                    if incumbent_lora is not None
                    else False
                )
                try:
                    if new_res.is_remote_hf:
                        self.pool.acquire(
                            cand_idx, new_res.lora_name, new_res.adapter_ref, is_remote_hf=True
                        )
                    else:
                        self.pool.acquire(cand_idx, new_res.lora_name, new_res.local_path)
                    target_idx = cand_idx
                    pinned_incumbent = cand_pinned
                    acquired_new = True
                    break
                except PoolBusyError as exc:
                    if cand_pinned and incumbent_lora is not None:
                        self.pool.release(cand_idx, incumbent_lora)
                    last_busy = exc
                except Exception:
                    if cand_pinned and incumbent_lora is not None:
                        self.pool.release(cand_idx, incumbent_lora)
                    raise
            if not acquired_new:
                assert last_busy is not None
                raise last_busy

            drain_indices: list[int] = []
            try:
                try:
                    with self._routes_lock:
                        # Serialize URI restart pointer commit with route installation so a
                        # concurrent cold resolve can never overwrite a winning swap's pointer.
                        if spec.uri and not new_res.is_remote_hf:
                            self.resolver.commit_uri_pointer(spec, new_res)
                        old_res = self._resolved.get(route_name)
                        self._route_specs[route_name] = spec
                        self._resolved[route_name] = new_res
                        self._swaps += 1
                        still_referenced = (
                            old_res is not None
                            and any(r.lora_name == old_res.lora_name for r in self._resolved.values())
                        )
                        if old_res is not None and old_res.lora_name != new_res.lora_name and not still_referenced:
                            if pinned_incumbent and old_res.lora_name == incumbent_lora:
                                drain_indices = self.pool.release_and_flag_drain(
                                    target_idx, incumbent_lora
                                )
                                pinned_incumbent = False
                            else:
                                drain_indices = self.pool.flag_drain(old_res.lora_name)
                finally:
                    self.pool.release(target_idx, new_res.lora_name)
            finally:
                if pinned_incumbent and incumbent_lora is not None:
                    self.pool.release(target_idx, incumbent_lora)

            unloaded_now: list[int] = []
            if old_res is not None and drain_indices:
                unloaded_now = self.pool.finish_drain(old_res.lora_name, drain_indices)

            return {
                "swapped": True,
                "route": route_name,
                "old_lora": old_res.lora_name if old_res else None,
                "new_lora": new_res.lora_name,
                "preloaded_backend": target_idx,
                "unloaded_immediately_on": unloaded_now,
            }

    def _acquire_current_route(self, requested_model: str) -> tuple[int, ResolvedCartridge | None]:
        """Resolve + acquire, retrying and atomically draining if a swap commits mid-acquire."""
        for _ in range(3):
            resolved = self._get_or_resolve_route(requested_model)
            if resolved is None:
                return -1, None
            eligible = self._eligible_backends(resolved)
            backend_idx = (
                self.pool.pick_backend(
                    resolved.lora_name,
                    resolved.adapter_ref,
                    is_remote_hf=True,
                    allowed_indices=eligible,
                )
                if resolved.is_remote_hf
                else self.pool.pick_backend(
                    resolved.lora_name,
                    resolved.local_path,
                    allowed_indices=eligible,
                )
            )
            if resolved.is_remote_hf:
                self.pool.acquire(
                    backend_idx, resolved.lora_name, resolved.adapter_ref, is_remote_hf=True
                )
            else:
                self.pool.acquire(backend_idx, resolved.lora_name, resolved.local_path)
            drain_indices: list[int] = []
            with self._routes_lock:
                current = self._resolved.get(requested_model)
                if current is not None and current.lora_name == resolved.lora_name:
                    return backend_idx, resolved
                still_ref = any(r.lora_name == resolved.lora_name for r in self._resolved.values())
                if not still_ref:
                    drain_indices = self.pool.release_and_flag_drain(backend_idx, resolved.lora_name)
            if still_ref:
                self.pool.release(backend_idx, resolved.lora_name)
            else:
                self.pool.finish_drain(resolved.lora_name, drain_indices)
        raise PoolBusyError(f"Route {requested_model!r} is undergoing rapid swaps; retry.")

    def _make_proxy_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        proxy = self

        class _ProxyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _write_json(self, code: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path = urllib.parse.urlsplit(self.path).path.rstrip("/")
                if path in ("/v1/models", "/models"):
                    with proxy._routes_lock:
                        route_names = sorted(proxy._route_specs.keys())
                    data = [{"id": proxy.config.base_model, "object": "model"}]
                    data.extend({"id": name, "object": "model"} for name in route_names)
                    self._write_json(200, {"object": "list", "data": data})
                    return
                self._write_json(404, {"error": {"message": f"Unknown path {path}"}})

            def do_POST(self) -> None:
                path = urllib.parse.urlsplit(self.path).path.rstrip("/")
                if path not in (
                    "/v1/chat/completions",
                    "/v1/completions",
                    "/chat/completions",
                    "/completions",
                ):
                    self._write_json(404, {"error": {"message": f"Unsupported endpoint {path}"}})
                    return

                parent_ctx = parse_traceparent(self.headers.get("traceparent"))
                trace_id = parent_ctx.trace_id if parent_ctx is not None else new_trace_id()
                parent_span_id = parent_ctx.span_id if parent_ctx is not None else ""
                trace_flags = parent_ctx.flags if parent_ctx is not None else "01"
                span_id = new_span_id()
                trace_hdr = {"X-WSP-Trace-Id": trace_id}
                role = (self.headers.get("X-WSP-Role") or "").strip()[:64]
                start_ns = time.time_ns()
                t0 = time.monotonic()
                requested_model = ""
                cartridge_name = ""
                status_code = 500
                error_class = ""
                tracker = _ResponseUsageTracker()

                try:
                    raw_body, err = _read_request_body(self)
                    if err is not None:
                        status_code = err[0]
                        error_class = f"http_{status_code}"
                        self._write_json(status_code, {"error": {"message": err[1]}}, headers=trace_hdr)
                        return
                    assert raw_body is not None
                    try:
                        parsed = json.loads(raw_body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        status_code = 400
                        error_class = type(exc).__name__
                        self._write_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}}, headers=trace_hdr)
                        return
                    if not isinstance(parsed, dict):
                        status_code = 400
                        error_class = "invalid_request"
                        self._write_json(400, {"error": {"message": "Request body must be a JSON object."}}, headers=trace_hdr)
                        return

                    requested_model = str(parsed.get("model") or proxy.config.base_model)
                    if not role and requested_model.startswith("role/"):
                        role = requested_model.removeprefix("role/").strip()[:64]
                    is_lora_route = requested_model != proxy.config.base_model
                    for attempt in range(2):
                        resolved: ResolvedCartridge | None = None
                        acquired = False
                        if is_lora_route:
                            try:
                                backend_idx, resolved = proxy._acquire_current_route(requested_model)
                            except CartridgeSecurityError as exc:
                                status_code = 400
                                error_class = "cartridge_rejected"
                                self._write_json(400, {"error": {"message": str(exc), "type": "cartridge_rejected"}}, headers=trace_hdr)
                                return
                            except PoolBusyError as exc:
                                status_code = 429
                                error_class = "slots_busy"
                                self._write_json(
                                    429,
                                    {"error": {"message": str(exc), "type": "slots_busy"}},
                                    headers={**trace_hdr, "Retry-After": "1"},
                                )
                                return
                            except Exception as exc:  # noqa: BLE001
                                logger.exception("Failed to load LoRA route %r", requested_model)
                                status_code = 502
                                error_class = "lora_load_error"
                                self._write_json(
                                    502,
                                    {"error": {"message": f"LoRA load failed ({type(exc).__name__}).", "type": "lora_load_error"}},
                                    headers=trace_hdr,
                                )
                                return
                            if resolved is None:
                                status_code = 404
                                error_class = "unknown_route"
                                self._write_json(
                                    404,
                                    {"error": {"message": f"Unknown model or route {requested_model!r}."}},
                                    headers=trace_hdr,
                                )
                                return
                            acquired = True
                            cartridge_name = resolved.lora_name
                            parsed["model"] = resolved.lora_name
                        else:
                            backend_idx = proxy.pool.pick_backend(None)
                            cartridge_name = "base"
                            parsed["model"] = proxy.config.base_model

                        forward_body = json.dumps(parsed).encode("utf-8")
                        backend_cfg = proxy.config.backends[backend_idx]
                        self.connection.settimeout(backend_cfg.timeout_s)
                        fwd_headers = {
                            "Content-Type": "application/json",
                            "Content-Length": str(len(forward_body)),
                            "Accept-Encoding": "identity",
                            "Connection": "close",
                            "traceparent": format_traceparent(trace_id, span_id, trace_flags),
                        }
                        if backend_cfg.api_key and backend_cfg.api_key != "EMPTY":
                            fwd_headers["Authorization"] = f"Bearer {backend_cfg.api_key}"

                        conn: http.client.HTTPConnection | None = None
                        resp: http.client.HTTPResponse | None = None
                        headers_sent = False
                        reconciled_retry = False
                        try:
                            conn, target_path = _open_backend_conn(backend_cfg.url, path, backend_cfg.timeout_s)
                            conn.request("POST", target_path, body=forward_body, headers=fwd_headers)
                            resp = conn.getresponse()
                            content_type = resp.getheader("Content-Type", "application/json")
                            if resp.status == 404 and acquired and resolved is not None and attempt == 0:
                                # Backend may have restarted and lost its mounted LoRA adapters.
                                # Confirm via list_models(), invalidate stale slot state, and retry once.
                                if proxy.pool.release_and_reconcile_if_absent(backend_idx, resolved.lora_name):
                                    acquired = False
                                    reconciled_retry = True
                            if not reconciled_retry:
                                status_code = int(resp.status)
                                if status_code >= 400:
                                    error_class = f"upstream_http_{status_code}"
                                if "text/event-stream" in content_type.lower():
                                    self.send_response(resp.status)
                                    self.send_header("Content-Type", content_type)
                                    self.send_header("Cache-Control", "no-cache")
                                    self.send_header("X-WSP-Trace-Id", trace_id)
                                    self.send_header("Connection", "close")
                                    self.end_headers()
                                    headers_sent = True
                                    while True:
                                        chunk = resp.readline(DEFAULT_MAX_SSE_LINE_BYTES)
                                        if not chunk:
                                            break
                                        self.wfile.write(chunk)
                                        self.wfile.flush()
                                        tracker.ingest_sse_line(chunk)
                                else:
                                    data = resp.read(DEFAULT_MAX_REQUEST_BYTES + 1)
                                    if len(data) > DEFAULT_MAX_REQUEST_BYTES:
                                        status_code = 502
                                        error_class = "response_too_large"
                                        self._write_json(
                                            502,
                                            {"error": {"message": "Upstream response exceeded size cap."}},
                                            headers=trace_hdr,
                                        )
                                        return
                                    if "json" in content_type.lower():
                                        tracker.ingest_json(data)
                                    self.send_response(resp.status)
                                    self.send_header("Content-Type", content_type)
                                    self.send_header("Content-Length", str(len(data)))
                                    self.send_header("X-WSP-Trace-Id", trace_id)
                                    self.send_header("Connection", "close")
                                    self.end_headers()
                                    headers_sent = True
                                    self.wfile.write(data)
                        except Exception as exc:  # noqa: BLE001
                            logger.exception("Upstream proxy error for route %r", requested_model)
                            error_class = type(exc).__name__
                            if not headers_sent:
                                status_code = 502
                                self._write_json(
                                    502,
                                    {"error": {"message": f"Upstream proxy error ({type(exc).__name__}).", "type": "proxy_error"}},
                                    headers=trace_hdr,
                                )
                        finally:
                            if resp is not None:
                                resp.close()
                            if conn is not None:
                                conn.close()
                            if acquired and resolved is not None:
                                proxy.pool.release(backend_idx, resolved.lora_name)
                        if not reconciled_retry:
                            break
                finally:
                    attrs: dict[str, Any] = {
                        "gen_ai.request.model": requested_model,
                        "wsp.cartridge": cartridge_name,
                        "wsp.role": role,
                        "wsp.swap_version": proxy._swap_version(),
                        "wsp.latency_s": round(time.monotonic() - t0, 6),
                        "wsp.status_code": status_code,
                        "trace_id": trace_id,
                        "span_id": span_id,
                    }
                    attrs.update(tracker.to_attrs())
                    is_err = bool(error_class) or status_code >= 400
                    if error_class:
                        attrs["wsp.error_class"] = error_class
                    span_name = (
                        "wsp.chat.completions"
                        if path.endswith("/chat/completions")
                        else "wsp.completions"
                    )
                    proxy.telemetry.emit_span(
                        name=span_name,
                        trace_id=trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        start_time_ns=start_ns,
                        attributes=attrs,
                        kind=SPAN_KIND_SERVER,
                        status_code=OTLP_STATUS_ERROR if is_err else OTLP_STATUS_OK,
                        error_message=error_class if is_err else "",
                    )

            def log_message(self, format: str, *args: object) -> None:
                return None

        return _ProxyHandler

    def _make_admin_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        proxy = self
        allowed_hosts = {"localhost", "127.0.0.1", "::1", proxy.admin_host.strip().lower().strip("[]")}

        class _AdminHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _write_json(
                self, code: int, payload: dict[str, Any], headers: dict[str, str] | None = None
            ) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def _check_admin_guard(self, *, require_json: bool = False) -> bool:
                for hdr_name in (
                    "Host",
                    "Origin",
                    "Authorization",
                    "Content-Type",
                    "Content-Length",
                    "X-Admin-Token",
                ):
                    if len(self.headers.get_all(hdr_name) or []) > 1:
                        self._write_json(
                            400,
                            {"error": {"message": f"Duplicate {hdr_name} header is not allowed."}},
                        )
                        return False
                is_wildcard_remote = proxy._allow_remote_admin and proxy.admin_host.strip().strip("[]") in ("0.0.0.0", "::")
                host_hdr = (self.headers.get("Host") or "").strip()
                if not host_hdr:
                    self._write_json(400, {"error": {"message": "Missing or empty Host header."}})
                    return False
                host_only = _parse_host_header(host_hdr)
                if host_only is None:
                    self._write_json(400, {"error": {"message": "Malformed Host header."}})
                    return False
                if not is_wildcard_remote and host_only not in allowed_hosts:
                    self._write_json(403, {"error": {"message": "Disallowed Host header."}})
                    return False
                if self.headers.get("Origin"):
                    self._write_json(403, {"error": {"message": "Cross-origin admin requests are forbidden."}})
                    return False
                if proxy._admin_token:
                    auth = (self.headers.get("Authorization") or "").strip()
                    expected = f"Bearer {proxy._admin_token}"
                    if not hmac.compare_digest(auth, expected):
                        self._write_json(401, {"error": {"message": "Invalid or missing admin token."}})
                        return False
                if require_json:
                    ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    if ct != "application/json":
                        self._write_json(415, {"error": {"message": "Content-Type must be application/json."}})
                        return False
                return True

            def do_GET(self) -> None:
                if not self._check_admin_guard():
                    return
                path = urllib.parse.urlsplit(self.path).path.rstrip("/")
                if path == "/admin/slots":
                    with proxy._routes_lock:
                        routes_info = {
                            k: (
                                {
                                    "lora_name": proxy._resolved[k].lora_name,
                                    "content_hash": proxy._resolved[k].content_hash,
                                }
                                if k in proxy._resolved
                                else {"lora_name": None, "content_hash": None}
                            )
                            for k in sorted(proxy._route_specs.keys())
                        }
                        swaps = proxy._swaps
                    payload = {
                        "base_model": proxy.config.base_model,
                        "swaps": swaps,
                        "routes": routes_info,
                        "pool": proxy.pool.snapshot(),
                    }
                    self._write_json(200, payload)
                    return
                self._write_json(404, {"error": {"message": f"Unknown admin path {path}"}})

            def do_POST(self) -> None:
                if not self._check_admin_guard(require_json=True):
                    return
                path = urllib.parse.urlsplit(self.path).path.rstrip("/")
                if path != "/admin/swap":
                    self._write_json(404, {"error": {"message": f"Unknown admin path {path}"}})
                    return
                parent_ctx = parse_traceparent(self.headers.get("traceparent"))
                trace_id = parent_ctx.trace_id if parent_ctx is not None else new_trace_id()
                parent_span_id = parent_ctx.span_id if parent_ctx is not None else ""
                span_id = new_span_id()
                trace_hdr = {"X-WSP-Trace-Id": trace_id}
                start_ns = time.time_ns()
                t0 = time.monotonic()
                route_name = ""
                cartridge_name = ""
                old_lora = ""
                swapped = False
                status_code = 500
                error_class = ""
                try:
                    raw_body, err = _read_request_body(self, max_bytes=1 * 1024 * 1024)
                    if err is not None:
                        status_code = err[0]
                        error_class = f"http_{status_code}"
                        self._write_json(status_code, {"error": {"message": err[1]}}, headers=trace_hdr)
                        return
                    assert raw_body is not None
                    try:
                        parsed = json.loads(raw_body.decode("utf-8"))
                        if not isinstance(parsed, dict):
                            raise ValueError("Body must be a JSON object.")
                        route_name = str(parsed.get("route") or "").strip()
                        raw_uri = parsed.get("uri")
                        uri_val = "" if raw_uri is None else str(raw_uri)
                        if not uri_val.strip():
                            uri_val = ""
                        elif not _is_hf_uri(uri_val.lstrip()):
                            uri_val = uri_val.strip()
                        spec = RouteSpec(
                            name=route_name,
                            path=str(parsed.get("path") or "").strip(),
                            recipe=str(parsed.get("recipe") or "").strip(),
                            uri=uri_val,
                        )
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                        status_code = 400
                        error_class = type(exc).__name__
                        self._write_json(400, {"error": {"message": str(exc)}}, headers=trace_hdr)
                        return
                    try:
                        res = proxy.swap_route(route_name, spec)
                    except RouteFrozenError as exc:
                        status_code = 403
                        error_class = "route_frozen"
                        self._write_json(403, {"error": {"message": str(exc), "type": "route_frozen"}}, headers=trace_hdr)
                        return
                    except RouteNotManagedError as exc:
                        status_code = 404
                        error_class = "unknown_route"
                        self._write_json(404, {"error": {"message": str(exc), "type": "unknown_route"}}, headers=trace_hdr)
                        return
                    except PoolBusyError as exc:
                        status_code = 429
                        error_class = "slots_busy"
                        self._write_json(429, {"error": {"message": str(exc), "type": "slots_busy"}}, headers=trace_hdr)
                        return
                    except CartridgeSecurityError as exc:
                        status_code = 400
                        error_class = "cartridge_rejected"
                        self._write_json(400, {"error": {"message": str(exc), "type": "cartridge_rejected"}}, headers=trace_hdr)
                        return
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("Admin swap failed for route %r", route_name)
                        status_code = 502
                        error_class = "swap_error"
                        self._write_json(
                            502,
                            {"error": {"message": f"Swap failed ({type(exc).__name__}).", "type": "swap_error"}},
                            headers=trace_hdr,
                        )
                        return
                    status_code = 200
                    swapped = bool(res.get("swapped"))
                    cartridge_name = str(res.get("new_lora") or res.get("lora_name") or "")
                    old_lora = str(res.get("old_lora") or "")
                    self._write_json(200, res, headers=trace_hdr)
                finally:
                    attrs: dict[str, Any] = {
                        "gen_ai.request.model": route_name,
                        "wsp.cartridge": cartridge_name,
                        "wsp.role": "admin",
                        "wsp.route": route_name,
                        "wsp.swapped": swapped,
                        "wsp.old_lora": old_lora,
                        "wsp.swap_version": proxy._swap_version(),
                        "wsp.latency_s": round(time.monotonic() - t0, 6),
                        "wsp.status_code": status_code,
                        "trace_id": trace_id,
                        "span_id": span_id,
                    }
                    is_err = bool(error_class) or status_code >= 400
                    if error_class:
                        attrs["wsp.error_class"] = error_class
                    proxy.telemetry.emit_span(
                        name="wsp.admin.swap",
                        trace_id=trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        start_time_ns=start_ns,
                        attributes=attrs,
                        kind=SPAN_KIND_SERVER,
                        status_code=OTLP_STATUS_ERROR if is_err else OTLP_STATUS_OK,
                        error_message=error_class if is_err else "",
                    )

            def log_message(self, format: str, *args: object) -> None:
                return None

        return _AdminHandler

    def __enter__(self) -> Self:
        if self.reconcile_on_start:
            for idx in range(len(self._backends)):
                self.pool.reconcile_backend(idx)

        proxy_srv = _make_http_server(self.host, self.port, self._make_proxy_handler())
        try:
            admin_srv = _make_http_server(self.admin_host, self.admin_port, self._make_admin_handler())
        except Exception:
            proxy_srv.server_close()
            raise

        self._proxy_server = proxy_srv
        self._admin_server = admin_srv
        t_proxy = threading.Thread(
            target=proxy_srv.serve_forever, name="wsp-cartridge-proxy", daemon=True
        )
        t_admin = threading.Thread(
            target=admin_srv.serve_forever, name="wsp-cartridge-admin", daemon=True
        )
        t_proxy.start()
        t_admin.start()
        self._threads = [t_proxy, t_admin]
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        for srv in (self._proxy_server, self._admin_server):
            if srv is not None:
                srv.shutdown()
                srv.server_close()
        self._proxy_server = None
        self._admin_server = None
        for t in self._threads:
            t.join(timeout=5)
        self._threads = []
        if self._owns_telemetry:
            self.telemetry.close()
        else:
            self.telemetry.flush()
