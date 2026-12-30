"""Declarative Cartridge route, backend, `hf://` URI, and proxy config module.

Owns the single source of truth for:
- `BackendConfig`, `RouteSpec`, and `ProxyConfig` validation invariants
- `hf://` / `huggingface://` URI classification and bare passthrough identity derivation
- `routes.yaml` loading and serialization shared by `EnsembleSpec`, `ManagedCartridgeProxy`,
  `CartridgeProxyServer`, and evaluation harnesses

Core-wheel safe: stdlib + `pyyaml` only (zero `torch`, `numpy`, or `openevolve`).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from wsp_workbench.serving.cartridge_id import format_lora_name

logger = logging.getLogger(__name__)

_GH_SEG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class CartridgeSecurityError(ValueError):
    """Raised when a cartridge directory, URI, or downloaded artifact fails validation."""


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


def is_hf_uri(uri: str) -> bool:
    """Return True if `uri` uses the `hf://` or `huggingface://` scheme (case-insensitive)."""
    if "://" not in uri:
        return False
    return uri.split("://", 1)[0].lower() in ("hf", "huggingface")


def is_local_path(ref: str) -> bool:
    """Return True if `ref` looks like a local filesystem path."""
    return ref.startswith(("/", "./", "../")) or Path(ref).is_absolute()


def normalize_route_uri(raw_uri: object) -> str:
    """Normalize a raw route URI field while preserving whitespace inside `hf://` URIs."""
    uri = "" if raw_uri is None else str(raw_uri)
    if not uri.strip():
        return ""
    if is_hf_uri(uri.lstrip()):
        return uri
    return uri.strip()


def parse_hf_passthrough_repo_id(uri: str) -> str:
    """Validate and extract a bare `owner/repo` ID from `hf://<owner>/<repo>` for remote passthrough."""
    if not uri or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in uri):
        raise CartridgeSecurityError(
            f"Invalid hf:// URI {uri!r}: contains whitespace or control chars."
        )
    if "://" not in uri:
        raise CartridgeSecurityError(
            f"Unsupported cartridge URI {uri!r}; expected hf://<owner>/<repo>."
        )
    scheme, rest = uri.split("://", 1)
    if scheme.lower() not in ("hf", "huggingface"):
        raise CartridgeSecurityError(
            f"Unsupported URI scheme {scheme!r} for remote_hf_passthrough; "
            "expected hf://<owner>/<repo>."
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


def derive_hf_passthrough_identity(route_name: str, uri: str) -> tuple[str, str, str]:
    """Return `(repo_id, content_hash, lora_name)` for a bare `hf://` passthrough route.

    Note: `content_hash` hashes the normalized repo reference (`hf-passthrough:<owner>/<repo>`),
    NOT immutable adapter weights. Same-URI swaps therefore report `unchanged` and do not refresh
    modified upstream weights.
    """
    repo_id = parse_hf_passthrough_repo_id(uri)
    digest = hashlib.sha256(f"hf-passthrough:{repo_id}".encode("utf-8")).hexdigest()
    lora_name = format_lora_name(route_name, digest)
    return repo_id, digest, lora_name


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
                    logger.warning(
                        "Backend %s specifies api_key_env=%r but env var is empty/unset.",
                        url,
                        api_key_env,
                    )
            raw_max = entry.get("max_loras", default_max)
            if isinstance(raw_max, bool):
                raise ValueError(f"Backend {url} max_loras must be an integer >= 1, not bool.")
            max_loras = int(raw_max)
            timeout_s = float(entry.get("timeout_s", 180.0))
            raw_passthrough = entry.get("remote_hf_passthrough", False)
            if not isinstance(raw_passthrough, bool):
                raise ValueError(
                    f"Backend {url} remote_hf_passthrough must be a bool, "
                    f"got {type(raw_passthrough).__name__}."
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
        uri = normalize_route_uri(spec.get("uri"))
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


def serialize_proxy_config(cfg: ProxyConfig) -> dict[str, Any]:
    """Serialize a `ProxyConfig` into a `routes.yaml`-compatible mapping."""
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
