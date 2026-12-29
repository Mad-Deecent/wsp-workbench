#!/usr/bin/env python3
"""Offline unit tests for experiments/manifest.py."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from manifest import build_manifest, canonical_config_sha256, write_or_verify_manifest


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "-C", str(repo), "init", "-b", "main"], stdout=subprocess.DEVNULL)
    subprocess.check_call(["git", "-C", str(repo), "config", "user.name", "Test User"])
    subprocess.check_call(["git", "-C", str(repo), "config", "user.email", "test@example.com"])
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "a.txt"])
    subprocess.check_call(["git", "-C", str(repo), "commit", "-m", "init"], stdout=subprocess.DEVNULL)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def test_build_manifest_rejects_dirty_tree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    m = build_manifest(
        config={"task": "circle_packing", "wall_s": 1800},
        repo_dir=repo,
        model_revision="Qwen/Qwen3-8B@abc",
        image_digest="sha256:deadbeef",
        seed=42,
    )
    assert m["git_sha"] == sha
    assert m["dirty"] is False

    (repo / "a.txt").write_text("modified\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dirty git tree"):
        build_manifest(
            config={"task": "circle_packing", "wall_s": 1800},
            repo_dir=repo,
            model_revision="Qwen/Qwen3-8B@abc",
            image_digest="sha256:deadbeef",
            seed=42,
        )


def test_write_or_verify_manifest_detects_tampering(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    cfg = {"task": "circle_packing", "wall_s": 1800}
    m1 = build_manifest(
        config=cfg,
        repo_dir=repo,
        model_revision="rev1",
        image_digest="sha256:111",
        seed=7,
    )
    mp = tmp_path / "manifest.json"
    write_or_verify_manifest(mp, m1)
    # Identical verification succeeds
    write_or_verify_manifest(mp, m1)

    # Changing seed fails closed
    m2 = build_manifest(
        config=cfg,
        repo_dir=repo,
        model_revision="rev1",
        image_digest="sha256:111",
        seed=8,
    )
    with pytest.raises(RuntimeError, match="seed"):
        write_or_verify_manifest(mp, m2)

    # Tampering config on disk with stale hash fails closed
    raw = json.loads(mp.read_text(encoding="utf-8"))
    raw["config"]["wall_s"] = 900
    assert canonical_config_sha256(raw["config"]) != raw["config_sha256"]
    mp.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid"):
        write_or_verify_manifest(mp, m1)


def test_write_or_verify_manifest_rejects_dirty_and_schema_mismatch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    cfg = {"task": "circle_packing", "wall_s": 1800}
    clean = build_manifest(
        config=cfg,
        repo_dir=repo,
        model_revision="rev1",
        image_digest="sha256:111",
        seed=7,
    )
    dirty_path = tmp_path / "dirty_manifest.json"
    dirty = dict(clean, dirty=True)
    write_or_verify_manifest(dirty_path, dirty)
    with pytest.raises(RuntimeError, match="dirty"):
        write_or_verify_manifest(dirty_path, clean)

    bad_schema_path = tmp_path / "schema_manifest.json"
    bad_schema = dict(clean, schema="wsp-workbench-manifest/v0")
    write_or_verify_manifest(bad_schema_path, bad_schema)
    with pytest.raises(RuntimeError, match="schema"):
        write_or_verify_manifest(bad_schema_path, clean)
