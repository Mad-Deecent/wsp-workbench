#!/usr/bin/env python3
"""Offline unit tests for experiments/campaign_core.py and runner manifest gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_placebo_replication as rpr  # noqa: E402
from campaign_core import (  # noqa: E402
    BudgetLedger,
    CampaignSession,
    StaticArmSwapError,
    make_arm_swap_guard,
)


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "-C", str(repo), "init", "-b", "main"], stdout=subprocess.DEVNULL)
    subprocess.check_call(["git", "-C", str(repo), "config", "user.name", "Test User"])
    subprocess.check_call(["git", "-C", str(repo), "config", "user.email", "test@example.com"])
    (repo / "README.md").write_text("clean\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "README.md"])
    subprocess.check_call(["git", "-C", str(repo), "commit", "-m", "init"], stdout=subprocess.DEVNULL)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def test_campaign_session_manifest_lifecycle_and_resume_guards(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    out = tmp_path / "run"
    cfg = {"task": "circle_packing", "block_wall_s": 1800}

    session = CampaignSession.open(
        out_dir=out,
        config=cfg,
        repo_dir=repo,
        model_revision="Qwen/Qwen3-8B@rev1",
        image_digest="sha256:abc123",
        seed=42,
        wall_budget_s=1800.0,
    )
    assert session.manifest["git_sha"] == sha
    assert session.manifest["dirty"] is False
    assert session.manifest_path.is_file()

    # Identical resume succeeds
    resumed = CampaignSession.open(
        out_dir=out,
        config=cfg,
        repo_dir=repo,
        model_revision="Qwen/Qwen3-8B@rev1",
        image_digest="sha256:abc123",
        seed=42,
    )
    assert resumed.manifest["config_sha256"] == session.manifest["config_sha256"]

    # Every provenance mismatch fails closed
    for kwargs, match in (
        ({"model_revision": "Qwen/Qwen3-8B@rev2"}, "model_revision"),
        ({"image_digest": "sha256:def456"}, "image_digest"),
        ({"seed": 99}, "seed"),
        ({"config": {"task": "circle_packing", "block_wall_s": 900}}, "config_sha256"),
    ):
        params = {
            "out_dir": out,
            "config": cfg,
            "repo_dir": repo,
            "model_revision": "Qwen/Qwen3-8B@rev1",
            "image_digest": "sha256:abc123",
            "seed": 42,
            **kwargs,
        }
        with pytest.raises(RuntimeError, match=match):
            CampaignSession.open(**params)

    # Dirty tree rejected unless explicitly allowed
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dirty git tree"):
        CampaignSession.open(
            out_dir=tmp_path / "dirty_blocked",
            config=cfg,
            repo_dir=repo,
            model_revision="rev1",
            image_digest="sha256:abc123",
            seed=42,
        )
    dirty_session = CampaignSession.open(
        out_dir=tmp_path / "dirty_ok",
        config=cfg,
        repo_dir=repo,
        model_revision="rev1",
        image_digest="sha256:abc123",
        seed=42,
        allow_dirty=True,
    )
    assert dirty_session.manifest["dirty"] is True


def test_campaign_session_rejects_corrupt_and_non_dict_manifests(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    cfg = {"task": "circle_packing"}

    bad_json = tmp_path / "bad_json"
    bad_json.mkdir()
    (bad_json / "manifest.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unreadable or corrupt"):
        CampaignSession.open(
            out_dir=bad_json,
            config=cfg,
            repo_dir=repo,
            model_revision="rev1",
            image_digest="sha256:1",
            seed=1,
        )

    bad_root = tmp_path / "bad_root"
    bad_root.mkdir()
    (bad_root / "manifest.json").write_text("[]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="JSON object"):
        CampaignSession.open(
            out_dir=bad_root,
            config=cfg,
            repo_dir=repo,
            model_revision="rev1",
            image_digest="sha256:1",
            seed=1,
        )

    missing_key = tmp_path / "missing_key"
    missing_key.mkdir()
    (missing_key / "manifest.json").write_text(json.dumps({"schema": "wsp-workbench-manifest/v1"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required key"):
        CampaignSession.open(
            out_dir=missing_key,
            config=cfg,
            repo_dir=repo,
            model_revision="rev1",
            image_digest="sha256:1",
            seed=1,
        )


def test_campaign_session_io_traversal_ledger_and_swap_guard(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    session = CampaignSession.open(
        out_dir=tmp_path / "out",
        config={"task": "t"},
        repo_dir=repo,
        model_revision="r",
        image_digest="d",
        seed=0,
        wall_budget_s=60.0,
    )
    jp = session.write_json("blocks/b1.json", {"score": 1.25})
    assert json.loads(jp.read_text(encoding="utf-8")) == {"score": 1.25}
    session.append_event("logs/events.jsonl", {"event": "tick", "n": 1})
    session.append_event("logs/events.jsonl", {"event": "tick", "n": 2})
    rows = [json.loads(line) for line in session.path("logs/events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["n"] for r in rows] == [1, 2]

    with pytest.raises(ValueError, match="escapes out_dir"):
        session.path("../escape.json")
    with pytest.raises(ValueError, match="relative"):
        session.path("/tmp/abs.json")

    ledger = BudgetLedger(wall_budget_s=100.0)
    ledger.steward_compile_s = 1.5
    ledger.steward_canary_s = 2.5
    assert ledger.total_steward_overhead_s == pytest.approx(4.0)
    assert ledger.to_dict()["total_steward_overhead_s"] == 4.0

    called: list[str] = []
    static_swap = make_arm_swap_guard("static", lambda r, p: (called.append(r) or {"ok": True}))
    with pytest.raises(StaticArmSwapError):
        static_swap("role/coding", tmp_path)
    assert called == []
    evo_swap = make_arm_swap_guard("evolving", lambda r, p: (called.append(r) or {"ok": True}))
    assert evo_swap("role/coding", tmp_path) == {"ok": True}
    assert called == ["role/coding"]


def test_placebo_cmd_run_fails_closed_on_dirty_repo_before_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "README.md").write_text("uncommitted change\n", encoding="utf-8")

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    init_code = "def solve(): return 1\n"
    eval_src = "def evaluate(p): return {'combined_score': 1.0}\n"
    (task_dir / "initial_program.py").write_text(init_code, encoding="utf-8")
    (task_dir / "evaluator.py").write_text(eval_src, encoding="utf-8")
    bank_bytes = json.dumps({"sources": {}}).encode("utf-8")
    bank_path = tmp_path / "bank.json"
    bank_path.write_bytes(bank_bytes)

    prereg = {
        "task_name": "circle_packing",
        "placebo_bank_path": str(bank_path),
        "placebo_bank_sha256": hashlib.sha256(bank_bytes).hexdigest(),
        "initial_program_sha256": hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        "evaluator_sha256": hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
        "stock_baseline_score": 0.37,
        "order_seed": 202612292,
        "schedule": [{"block_id": "B1"}],
    }
    prereg_path = tmp_path / "prereg.json"
    prereg_path.write_text(json.dumps(prereg), encoding="utf-8")

    monkeypatch.setenv("WSP_TASK_DIR", str(task_dir))
    block_called = False

    def _boom(**kwargs: object) -> dict[str, object]:
        nonlocal block_called
        block_called = True
        raise AssertionError("Should never start a block on a dirty repo")

    monkeypatch.setattr(rpr, "_run_single_block", _boom)
    ns = argparse.Namespace(
        prereg=str(prereg_path),
        out_dir=str(tmp_path / "out"),
        proxy_url="http://127.0.0.1:1/v1",
        admin_url="http://127.0.0.1:1/admin/swap",
        atespace="default",
        repo_dir=str(repo),
        model_revision="rev1",
        image_digest="sha256:1",
        allow_dirty=False,
    )
    with pytest.raises(RuntimeError, match="dirty git tree"):
        rpr.cmd_run(ns)
    assert block_called is False


def test_concurrent_first_open_no_clobber_rejects_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import threading

    import manifest as manifest_mod

    repo = tmp_path / "repo"
    _init_repo(repo)
    out = tmp_path / "race_out"
    cfg = {"task": "circle_packing"}
    link_barrier = threading.Barrier(2)
    real_link = os.link

    def _sync_link(src: str | bytes | os.PathLike[str], dst: str | bytes | os.PathLike[str]) -> None:
        if Path(dst).name == "manifest.json":
            link_barrier.wait(timeout=5.0)
        real_link(src, dst)

    monkeypatch.setattr(manifest_mod.os, "link", _sync_link)

    results: list[str] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _worker(rev: str) -> None:
        try:
            CampaignSession.open(
                out_dir=out,
                config=cfg,
                repo_dir=repo,
                model_revision=rev,
                image_digest="sha256:1",
                seed=7,
            )
            with lock:
                results.append(rev)
        except BaseException as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)

    t1 = threading.Thread(target=_worker, args=("rev-A",))
    t2 = threading.Thread(target=_worker, args=("rev-B",))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert len(results) == 1, f"Expected exactly 1 winner, got results={results}, errors={errors}"
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert "model_revision" in str(errors[0])
    stored = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert stored["model_revision"] == results[0]


def test_iterdir_interleaving_verifies_concurrently_published_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    out = tmp_path / "interleave_out"
    out.mkdir()
    cfg = {"task": "circle_packing"}

    # Pre-build the identical winning manifest that will appear between exists() and iterdir().
    import manifest as manifest_mod

    winner = manifest_mod.build_manifest(
        config=cfg,
        repo_dir=repo,
        model_revision="rev-same",
        image_digest="sha256:1",
        seed=7,
    )
    real_iterdir = Path.iterdir

    def _inject_winner_on_scan(self: Path):
        if self == out.resolve() and not (self / "manifest.json").exists():
            (self / "manifest.json").write_text(json.dumps(winner, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", _inject_winner_on_scan)

    resumed = CampaignSession.open(
        out_dir=out,
        config=cfg,
        repo_dir=repo,
        model_revision="rev-same",
        image_digest="sha256:1",
        seed=7,
    )
    assert resumed.manifest["model_revision"] == "rev-same"


def test_missing_manifest_rejected_when_campaign_artifacts_exist(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    out = tmp_path / "resume_out"
    cfg = {"task": "circle_packing"}
    session = CampaignSession.open(
        out_dir=out,
        config=cfg,
        repo_dir=repo,
        model_revision="rev-A",
        image_digest="sha256:1",
        seed=7,
    )
    session.write_json("block_B1_summary.json", {"best_score": 0.5})
    session.manifest_path.unlink()

    with pytest.raises(RuntimeError, match="existing campaign artifacts"):
        CampaignSession.open(
            out_dir=out,
            config=cfg,
            repo_dir=repo,
            model_revision="rev-B",
            image_digest="sha256:1",
            seed=7,
        )
    assert not session.manifest_path.exists()


def test_blank_model_revision_or_image_digest_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    cfg = {"task": "circle_packing"}
    with pytest.raises(ValueError, match="model_revision"):
        CampaignSession.open(
            out_dir=tmp_path / "b1",
            config=cfg,
            repo_dir=repo,
            model_revision="   ",
            image_digest="sha256:1",
            seed=1,
        )
    with pytest.raises(ValueError, match="image_digest"):
        CampaignSession.open(
            out_dir=tmp_path / "b2",
            config=cfg,
            repo_dir=repo,
            model_revision="rev-A",
            image_digest="",
            seed=1,
        )
