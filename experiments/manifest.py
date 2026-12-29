#!/usr/bin/env python3
"""Reproducible campaign manifest helper recording full run provenance.

Captures `git_sha`, `dirty`, canonical `config_sha256`, `model_revision`,
`image_digest`, and `seed` so every Wave 2+ campaign is tied to exact code
and runtime conditions (not just a bare SHA).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

VOLATILE_CONFIG_KEYS = {"frozen_at", "config_sha256", "git_sha", "dirty"}
REQUIRED_MANIFEST_KEYS = (
    "schema",
    "git_sha",
    "dirty",
    "config_sha256",
    "model_revision",
    "image_digest",
    "seed",
)


def canonical_config_sha256(cfg: dict[str, Any]) -> str:
    """Return canonical sorted-keys SHA-256 over non-volatile config fields."""
    filtered = {k: v for k, v in cfg.items() if k not in VOLATILE_CONFIG_KEYS}
    blob = json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def git_provenance(repo_dir: Path | str) -> tuple[str, bool]:
    """Return (HEAD commit sha, dirty_tree_bool) for `repo_dir`."""
    sha = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        text=True,
    ).strip()
    return sha, bool(status)


def build_manifest(
    *,
    config: dict[str, Any],
    repo_dir: Path | str,
    model_revision: str,
    image_digest: str,
    seed: int,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Build a verified campaign manifest; fails closed on dirty trees or blank provenance."""
    if not str(model_revision or "").strip():
        raise ValueError("model_revision must be a non-empty string")
    if not str(image_digest or "").strip():
        raise ValueError("image_digest must be a non-empty string")
    git_sha, dirty = git_provenance(repo_dir)
    if dirty and not allow_dirty:
        raise RuntimeError(
            f"Refusing to create Wave 2 manifest from dirty git tree ({repo_dir} @ {git_sha}); "
            "commit or pass allow_dirty=True explicitly for dev smoke checks."
        )
    return {
        "schema": "wsp-workbench-manifest/v1",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": git_sha,
        "dirty": dirty,
        "config_sha256": canonical_config_sha256(config),
        "model_revision": str(model_revision).strip(),
        "image_digest": str(image_digest).strip(),
        "seed": int(seed),
        "config": config,
    }


def _verify_existing_manifest(out: Path, manifest: dict[str, Any]) -> None:
    try:
        existing = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Manifest unreadable or corrupt in {out}: {exc}") from exc
    if not isinstance(existing, dict):
        raise RuntimeError(f"Manifest root must be a JSON object in {out}, got {type(existing).__name__}")
    missing = [k for k in (*REQUIRED_MANIFEST_KEYS, "config") if k not in existing]
    if missing:
        raise RuntimeError(f"Manifest missing required key(s) {missing} in {out}")
    if not isinstance(existing["config"], dict):
        raise RuntimeError(f"Manifest 'config' must be a JSON object in {out}")
    for key in REQUIRED_MANIFEST_KEYS:
        if existing.get(key) != manifest.get(key):
            raise RuntimeError(
                f"Manifest mismatch on {key} in {out}: "
                f"existing={existing.get(key)!r} != new={manifest.get(key)!r}"
            )
    recomp = canonical_config_sha256(existing["config"])
    if recomp != existing.get("config_sha256"):
        raise RuntimeError(
            f"Stored config_sha256 invalid in {out}: {existing.get('config_sha256')} != {recomp}"
        )


def write_or_verify_manifest(path: Path | str, manifest: dict[str, Any]) -> None:
    """Atomically publish a new manifest without clobbering, or fail closed if an existing one disagrees."""
    out = Path(path)
    if out.exists():
        _verify_existing_manifest(out, manifest)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            # Atomic no-clobber link prevents concurrent first-open overwrites.
            os.link(tmp_name, out)
        except FileExistsError:
            _verify_existing_manifest(out, manifest)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
