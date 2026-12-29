#!/usr/bin/env python3
"""Reproducible campaign manifest helper recording full run provenance.

Captures `git_sha`, `dirty`, canonical `config_sha256`, `model_revision`,
`image_digest`, and `seed` so every Wave 2+ campaign is tied to exact code
and runtime conditions (not just a bare SHA).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

VOLATILE_CONFIG_KEYS = {"frozen_at", "config_sha256", "git_sha", "dirty"}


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
    """Build a verified campaign manifest; fails closed on dirty trees by default."""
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
        "model_revision": model_revision,
        "image_digest": image_digest,
        "seed": int(seed),
        "config": config,
    }


def write_or_verify_manifest(path: Path | str, manifest: dict[str, Any]) -> None:
    """Atomically write a new manifest, or fail closed if an existing one disagrees."""
    out = Path(path)
    if out.exists():
        existing = json.loads(out.read_text(encoding="utf-8"))
        for key in ("schema", "git_sha", "dirty", "config_sha256", "model_revision", "image_digest", "seed"):
            if existing.get(key) != manifest.get(key):
                raise RuntimeError(
                    f"Manifest mismatch on {key} in {out}: "
                    f"existing={existing.get(key)!r} != new={manifest.get(key)!r}"
                )
        recomp = canonical_config_sha256(existing.get("config", {}))
        if recomp != existing.get("config_sha256"):
            raise RuntimeError(f"Stored config_sha256 invalid in {out}: {existing.get('config_sha256')} != {recomp}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
