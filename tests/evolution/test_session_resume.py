"""Unit, fault-injection, and mocked-integration tests for RunSession & resume (ADR-0007)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from wsp_workbench.cli import app
from wsp_workbench.evolution import session as session_mod
from wsp_workbench.evolution.runner import (
    GeneratorSpec,
    RunSpec,
    TelemetrySpec,
    run_evolve,
)
from wsp_workbench.evolution.session import (
    SESSION_LEDGER_FILENAME,
    SESSION_LOCK_FILENAME,
    TOKEN_SOURCE_FALLBACK,
    TOKEN_SOURCE_PROXY,
    GitProvenance,
    RunSession,
    SessionCheckpointError,
    SessionDriftError,
    SessionError,
    SessionLock,
    SessionLockError,
    SessionPathError,
    SessionProvenanceError,
    compute_segment_usage_delta,
    sum_segment_usage_deltas,
    validate_checkpoint_dir,
    validate_relative_session_path,
)

_DUMMY_SHA_A = "a" * 64
_DUMMY_GIT_1 = "1" * 40
_DUMMY_GIT_2 = "2" * 40


def _write_valid_checkpoint(
    session_dir: Path,
    iteration: int,
    *,
    prompt_tokens: int = 60,
    completion_tokens: int = 40,
    program_id: str | None = None,
) -> str:
    rel = f"checkpoints/checkpoint_{iteration}"
    ckpt_dir = session_dir / rel
    programs_dir = ckpt_dir / "programs"
    programs_dir.mkdir(parents=True, exist_ok=True)
    pid = program_id or f"prog_{iteration}"
    total = prompt_tokens + completion_tokens
    metadata = {
        "last_iteration": iteration,
        "best_program_id": pid,
        "islands": [[pid]],
        "archive": [pid],
        "token_usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total,
        },
    }
    (ckpt_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (programs_dir / f"{pid}.json").write_text(
        json.dumps({"id": pid, "code": f"x = {iteration}\n", "metrics": {"combined_score": float(iteration)}}),
        encoding="utf-8",
    )
    (ckpt_dir / "best_program_info.json").write_text(
        json.dumps({"id": pid, "current_iteration": iteration}),
        encoding="utf-8",
    )
    return rel


def _create_seeded_session(
    session_dir: Path,
    *,
    iteration: int = 2,
    prompt_tokens: int = 60,
    completion_tokens: int = 40,
    git_sha: str | None = _DUMMY_GIT_1,
    dirty: bool | None = False,
) -> tuple[RunSession, str]:
    sess = RunSession.create(
        session_dir,
        config_sha256=_DUMMY_SHA_A,
        git_sha=git_sha,
        dirty=dirty,
    )
    ckpt_rel = _write_valid_checkpoint(
        session_dir,
        iteration,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    trace = sess.allocate_segment_trace("seg0")
    trace.events_jsonl.write_text('{"name":"seg0"}\n', encoding="utf-8")
    sess.commit_segment(
        run_id="seg0",
        trace=trace,
        iterations_delta=iteration,
        checkpoint_path=ckpt_rel,
        token_source=TOKEN_SOURCE_PROXY,
        usage_delta={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        git_sha=git_sha,
        dirty=dirty,
        proxy_complete=True,
    )
    return sess, ckpt_rel


def _assert_consistent_session_snapshot(
    session_dir: Path,
    *,
    allowed: list[tuple[int, str, int, int]],
) -> tuple[int, str, int, int]:
    """Assert reloaded ledger matches one exact committed tuple (never a mixed state)."""
    loaded = RunSession.load(session_dir)
    actual = (
        loaded.iterations_completed,
        str(loaded.checkpoint_path),
        loaded.next_segment_index,
        loaded.usage_totals["total_tokens"],
    )
    assert actual in allowed, f"Torn or unexpected session state {actual}; allowed={allowed}"
    # Referenced checkpoint must exist, be complete, and parse cleanly.
    assert loaded.checkpoint_path is not None
    validate_checkpoint_dir(session_dir, loaded.checkpoint_path)
    # Summed deltas must equal persisted usage_totals.
    persisted_raw = json.loads((session_dir / SESSION_LEDGER_FILENAME).read_text(encoding="utf-8"))
    assert persisted_raw["usage_totals"] == sum_segment_usage_deltas(persisted_raw["segments"])
    return actual


# ---------------------------------------------------------------------------
# Checkpoint validation & fsync publication order
# ---------------------------------------------------------------------------


def test_checkpoint_fsync_order_precedes_ledger_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_dir = tmp_path / "sess"
    sess, _ckpt2 = _create_seeded_session(session_dir, iteration=2)
    ckpt4 = _write_valid_checkpoint(session_dir, 4, prompt_tokens=120, completion_tokens=80)
    trace = sess.allocate_segment_trace("seg1")

    events: list[tuple[str, str]] = []
    real_fsync_file = session_mod._fsync_file
    real_fsync_dir = session_mod._fsync_dir
    real_replace = session_mod._atomic_replace

    def _rec_fsync_file(p: Path) -> None:
        events.append(("fsync_file", p.relative_to(session_dir.resolve()).as_posix()))
        real_fsync_file(p)

    def _rec_fsync_dir(p: Path) -> None:
        rel = "." if p.resolve() == session_dir.resolve() else p.relative_to(session_dir.resolve()).as_posix()
        events.append(("fsync_dir", rel))
        real_fsync_dir(p)

    def _rec_replace(src: Path, dst: Path) -> None:
        events.append(("replace", dst.name))
        real_replace(src, dst)

    monkeypatch.setattr(session_mod, "_fsync_file", _rec_fsync_file)
    monkeypatch.setattr(session_mod, "_fsync_dir", _rec_fsync_dir)
    monkeypatch.setattr(session_mod, "_atomic_replace", _rec_replace)

    sess.commit_segment(
        run_id="seg1",
        trace=trace,
        iterations_delta=2,
        checkpoint_path=ckpt4,
        token_source=TOKEN_SOURCE_FALLBACK,
        usage_delta={"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
    )

    replace_idx = events.index(("replace", SESSION_LEDGER_FILENAME))
    # All checkpoint files, programs/, checkpoint_4/, and parent checkpoints/ dir must fsync BEFORE replace.
    assert events.index(("fsync_file", f"{ckpt4}/metadata.json")) < replace_idx
    assert events.index(("fsync_file", f"{ckpt4}/programs/prog_4.json")) < replace_idx
    assert events.index(("fsync_dir", f"{ckpt4}/programs")) < replace_idx
    assert events.index(("fsync_dir", ckpt4)) < replace_idx
    assert events.index(("fsync_dir", "checkpoints")) < replace_idx
    # Parent <session-dir> fsync must happen AFTER replace.
    assert events.index(("fsync_dir", ".")) > replace_idx


@pytest.mark.parametrize("bad_case", [
    "missing_metadata",
    "corrupt_metadata",
    "bad_last_iteration",
    "negative_token_usage",
    "bool_token_usage",
    "missing_programs_dir",
    "empty_programs_dir",
    "corrupt_program_json",
    "corrupt_best_info",
])
def test_validate_checkpoint_rejects_incomplete_or_corrupt(tmp_path: Path, bad_case: str) -> None:
    session_dir = tmp_path / "sess"
    rel = _write_valid_checkpoint(session_dir, 3)
    ckpt = session_dir / rel

    if bad_case == "missing_metadata":
        (ckpt / "metadata.json").unlink()
    elif bad_case == "corrupt_metadata":
        (ckpt / "metadata.json").write_text("{not-json", encoding="utf-8")
    elif bad_case == "bad_last_iteration":
        meta = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
        meta["last_iteration"] = -1
        (ckpt / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    elif bad_case == "negative_token_usage":
        meta = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
        meta["token_usage"]["prompt_tokens"] = -5
        (ckpt / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    elif bad_case == "bool_token_usage":
        meta = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
        meta["token_usage"]["total_tokens"] = True
        (ckpt / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    elif bad_case == "missing_programs_dir":
        for f in (ckpt / "programs").iterdir():
            f.unlink()
        (ckpt / "programs").rmdir()
    elif bad_case == "empty_programs_dir":
        for f in (ckpt / "programs").iterdir():
            f.unlink()
    elif bad_case == "corrupt_program_json":
        (ckpt / "programs" / "prog_3.json").write_text("[1, 2, 3]", encoding="utf-8")
    elif bad_case == "corrupt_best_info":
        (ckpt / "best_program_info.json").write_text("{bad", encoding="utf-8")

    with pytest.raises(SessionCheckpointError):
        validate_checkpoint_dir(session_dir, rel)


# ---------------------------------------------------------------------------
# Fault-injection tests (checkpoint and ledger publication boundaries)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_target", ["ckpt_file", "ckpt_programs_dir", "ckpt_dir", "checkpoints_parent"])
def test_fault_injection_crash_during_checkpoint_durability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_target: str
) -> None:
    session_dir = tmp_path / "sess"
    sess, ckpt2 = _create_seeded_session(session_dir, iteration=2, prompt_tokens=60, completion_tokens=40)
    old_ledger_bytes = (session_dir / SESSION_LEDGER_FILENAME).read_bytes()
    old_state = (2, ckpt2, 1, 100)

    ckpt4 = _write_valid_checkpoint(session_dir, 4, prompt_tokens=120, completion_tokens=80)
    trace = sess.allocate_segment_trace("seg1")

    real_fsync_file = session_mod._fsync_file
    real_fsync_dir = session_mod._fsync_dir

    def _boom_file(p: Path) -> None:
        if fail_target == "ckpt_file" and p.name == "metadata.json":
            raise OSError("simulated crash during checkpoint file fsync")
        real_fsync_file(p)

    def _boom_dir(p: Path) -> None:
        if fail_target == "ckpt_programs_dir" and p.name == "programs":
            raise OSError("simulated crash during checkpoint programs/ fsync")
        if fail_target == "ckpt_dir" and p.name == "checkpoint_4":
            raise OSError("simulated crash during checkpoint_4/ fsync")
        if fail_target == "checkpoints_parent" and p.name == "checkpoints":
            raise OSError("simulated crash during checkpoints/ parent dir fsync")
        real_fsync_dir(p)

    monkeypatch.setattr(session_mod, "_fsync_file", _boom_file)
    monkeypatch.setattr(session_mod, "_fsync_dir", _boom_dir)

    with pytest.raises(OSError, match="simulated crash"):
        sess.commit_segment(
            run_id="seg1",
            trace=trace,
            iterations_delta=2,
            checkpoint_path=ckpt4,
            token_source=TOKEN_SOURCE_FALLBACK,
            usage_delta={"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
        )

    assert (session_dir / SESSION_LEDGER_FILENAME).read_bytes() == old_ledger_bytes
    _assert_consistent_session_snapshot(session_dir, allowed=[old_state])
    assert sess.checkpoint_path == ckpt2
    assert sess.iterations_completed == 2


def test_fault_injection_crash_pre_replace_leaves_old_ledger_and_cleans_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_dir = tmp_path / "sess"
    sess, ckpt2 = _create_seeded_session(session_dir, iteration=2, prompt_tokens=60, completion_tokens=40)
    old_ledger_bytes = (session_dir / SESSION_LEDGER_FILENAME).read_bytes()
    old_state = (2, ckpt2, 1, 100)

    ckpt4 = _write_valid_checkpoint(session_dir, 4, prompt_tokens=120, completion_tokens=80)
    trace = sess.allocate_segment_trace("seg1")

    def _boom_replace(src: Path, dst: Path) -> None:
        raise OSError("simulated crash right before os.replace")

    monkeypatch.setattr(session_mod, "_atomic_replace", _boom_replace)

    with pytest.raises(OSError, match="before os.replace"):
        sess.commit_segment(
            run_id="seg1",
            trace=trace,
            iterations_delta=2,
            checkpoint_path=ckpt4,
            token_source=TOKEN_SOURCE_FALLBACK,
            usage_delta={"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
        )

    # No leftover temp ledger files and exact previous ledger preserved.
    leftover_tmps = list(session_dir.glob(f".{SESSION_LEDGER_FILENAME}.*.tmp"))
    assert leftover_tmps == []
    assert (session_dir / SESSION_LEDGER_FILENAME).read_bytes() == old_ledger_bytes
    _assert_consistent_session_snapshot(session_dir, allowed=[old_state])


def test_fault_injection_crash_post_replace_before_parent_dir_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crash after `os.replace` before `<session-dir>` fsync yields complete old OR complete new state."""
    session_dir = tmp_path / "sess"
    sess, ckpt2 = _create_seeded_session(session_dir, iteration=2, prompt_tokens=60, completion_tokens=40)
    old_bytes = (session_dir / SESSION_LEDGER_FILENAME).read_bytes()
    old_state = (2, ckpt2, 1, 100)

    ckpt4 = _write_valid_checkpoint(session_dir, 4, prompt_tokens=120, completion_tokens=80)
    new_state = (4, ckpt4, 2, 200)
    trace = sess.allocate_segment_trace("seg1")

    real_fsync_dir = session_mod._fsync_dir
    real_replace = session_mod._atomic_replace
    saw_replace = False

    def _rec_replace(src: Path, dst: Path) -> None:
        nonlocal saw_replace
        real_replace(src, dst)
        saw_replace = True

    def _boom_parent_fsync(p: Path) -> None:
        if saw_replace and p.resolve() == session_dir.resolve():
            raise OSError("simulated crash post-os.replace before parent-dir fsync")
        real_fsync_dir(p)

    monkeypatch.setattr(session_mod, "_atomic_replace", _rec_replace)
    monkeypatch.setattr(session_mod, "_fsync_dir", _boom_parent_fsync)

    with pytest.raises(OSError, match="post-os.replace"):
        sess.commit_segment(
            run_id="seg1",
            trace=trace,
            iterations_delta=2,
            checkpoint_path=ckpt4,
            token_source=TOKEN_SOURCE_FALLBACK,
            usage_delta={"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
        )

    assert saw_replace is True
    # Case A: new directory entry survived crash -> complete new committed state (never mixed!).
    observed = _assert_consistent_session_snapshot(session_dir, allowed=[old_state, new_state])
    assert observed == new_state

    # Case B: simulate OS dropping the un-fsynced directory entry -> complete old committed state.
    (session_dir / SESSION_LEDGER_FILENAME).write_bytes(old_bytes)
    observed_rollback = _assert_consistent_session_snapshot(
        session_dir, allowed=[old_state, new_state]
    )
    assert observed_rollback == old_state


def test_post_commit_recovery_round_trip(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    sess, ckpt2 = _create_seeded_session(session_dir, iteration=2, prompt_tokens=60, completion_tokens=40)
    assert sess.checkpoint_path == ckpt2

    reopened = RunSession.open_for_resume(
        session_dir,
        config_sha256=_DUMMY_SHA_A,
        current_git=GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
        strict=True,
    )
    assert reopened.session_id == sess.session_id
    assert reopened.iterations_completed == 2
    assert reopened.checkpoint_path == ckpt2
    assert reopened.usage_totals == {
        "prompt_tokens": 60,
        "completion_tokens": 40,
        "total_tokens": 100,
    }


# ---------------------------------------------------------------------------
# Drift & strict provenance guards
# ---------------------------------------------------------------------------


def test_config_drift_always_fails_closed(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    _create_seeded_session(session_dir, iteration=2)
    other_sha = "b" * 64
    for strict in (False, True):
        with pytest.raises(SessionDriftError, match="Config drift"):
            RunSession.open_for_resume(
                session_dir,
                config_sha256=other_sha,
                current_git=GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
                strict=strict,
            )


@pytest.mark.parametrize(
    ("rec_sha", "rec_dirty", "cur_sha", "cur_dirty"),
    [
        (_DUMMY_GIT_1, False, _DUMMY_GIT_2, False),  # git_sha mismatch
        (_DUMMY_GIT_1, False, _DUMMY_GIT_1, True),   # dirty current tree
        (_DUMMY_GIT_1, True, _DUMMY_GIT_1, True),    # dirty recorded + current tree
        (_DUMMY_GIT_1, True, _DUMMY_GIT_1, False),   # dirty recorded tree
        (None, None, _DUMMY_GIT_1, False),           # missing recorded git metadata
        (_DUMMY_GIT_1, False, None, None),           # missing current git metadata
        (_DUMMY_GIT_1, None, _DUMMY_GIT_1, False),   # missing recorded dirty flag
        (_DUMMY_GIT_1, False, _DUMMY_GIT_1, None),   # missing current dirty flag
    ],
)
def test_strict_provenance_refusal(
    tmp_path: Path,
    rec_sha: str | None,
    rec_dirty: bool | None,
    cur_sha: str | None,
    cur_dirty: bool | None,
) -> None:
    session_dir = tmp_path / "sess"
    _create_seeded_session(session_dir, iteration=2, git_sha=rec_sha, dirty=rec_dirty)
    with pytest.raises(SessionProvenanceError):
        RunSession.open_for_resume(
            session_dir,
            config_sha256=_DUMMY_SHA_A,
            current_git=GitProvenance(git_sha=cur_sha, dirty=cur_dirty),
            strict=True,
        )


def test_non_strict_resume_allows_git_drift_when_config_matches(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    _create_seeded_session(session_dir, iteration=2, git_sha=_DUMMY_GIT_1, dirty=True)
    reopened = RunSession.open_for_resume(
        session_dir,
        config_sha256=_DUMMY_SHA_A,
        current_git=GitProvenance(git_sha=_DUMMY_GIT_2, dirty=True),
        strict=False,
    )
    assert reopened.iterations_completed == 2


# ---------------------------------------------------------------------------
# Relative-only path validation & escaping symlink rejection
# ---------------------------------------------------------------------------


def test_path_validation_rejects_abs_traversal_and_escaping_symlinks(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True)
    outside_ckpt = outside_dir / "checkpoint_9"
    (outside_ckpt / "programs").mkdir(parents=True)
    (outside_ckpt / "metadata.json").write_text("{}", encoding="utf-8")
    (outside_ckpt / "programs" / "p.json").write_text("{}", encoding="utf-8")

    rel = _write_valid_checkpoint(session_dir, 2)
    abs_inside = str((session_dir / rel).resolve())

    # Absolute path even inside session_dir must be rejected.
    with pytest.raises(SessionPathError, match="absolute path"):
        validate_relative_session_path(session_dir, abs_inside)
    with pytest.raises(SessionPathError, match="absolute path"):
        validate_checkpoint_dir(session_dir, abs_inside)

    # Traversal, empty, root, backslash, drive, NUL rejected.
    for bad in ("", " ", ".", "./", "../outside/checkpoint_9", "checkpoints/../checkpoints/checkpoint_2", "checkpoints\\checkpoint_2", "C:checkpoints/checkpoint_2", "checkpoints/bad\x00name"):
        with pytest.raises(SessionPathError):
            validate_relative_session_path(session_dir, bad)

    # Wrong parent dir under session_dir rejected for checkpoint_path.
    (session_dir / "other" / "checkpoint_2").mkdir(parents=True)
    with pytest.raises(SessionPathError):
        validate_checkpoint_dir(session_dir, "other/checkpoint_2")

    # Symlink checkpoint_path pointing outside session_dir rejected.
    sym_ckpt = session_dir / "checkpoints" / "checkpoint_9"
    os.symlink(outside_ckpt, sym_ckpt)
    with pytest.raises(SessionPathError, match="escapes session directory"):
        validate_checkpoint_dir(session_dir, "checkpoints/checkpoint_9")

    # Symlink file inside valid checkpoint pointing outside session_dir rejected.
    outside_prog = outside_dir / "leak.json"
    outside_prog.write_text("{}", encoding="utf-8")
    os.symlink(outside_prog, session_dir / rel / "programs" / "leak.json")
    with pytest.raises(SessionPathError, match="escapes session directory"):
        validate_checkpoint_dir(session_dir, rel)

    # Symlinked ledger segment trace path escaping session_dir rejected on load.
    (session_dir / rel / "programs" / "leak.json").unlink()
    sym_trace_dir = tmp_path / "sess_sym"
    sess, _ = _create_seeded_session(sym_trace_dir, iteration=2)
    os.symlink(outside_dir, sym_trace_dir / "segments" / "escape")
    raw = json.loads((sym_trace_dir / SESSION_LEDGER_FILENAME).read_text(encoding="utf-8"))
    raw["segments"][0]["trace_dir"] = "segments/escape"
    (sym_trace_dir / SESSION_LEDGER_FILENAME).write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionPathError, match="escapes session directory"):
        RunSession.load(sym_trace_dir)


# ---------------------------------------------------------------------------
# Single-writer advisory lock contention
# ---------------------------------------------------------------------------


def test_single_writer_lock_blocks_concurrent_writer_and_keeps_lockfile(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    with SessionLock(session_dir):
        assert (session_dir / SESSION_LOCK_FILENAME).exists()
        # Same-process contention fails closed.
        with pytest.raises(SessionLockError):
            with SessionLock(session_dir):
                pass
        # Cross-process contention fails closed.
        env = os.environ.copy()
        src_root = str(Path(__file__).resolve().parents[2] / "src")
        env["PYTHONPATH"] = f"{src_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from wsp_workbench.evolution.session import SessionLock, SessionLockError\n"
                    f"try:\n    with SessionLock({str(session_dir)!r}):\n        sys.exit(0)\n"
                    "except SessionLockError:\n    sys.exit(42)\n"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 42, f"Expected lock contention exit 42, got {proc.returncode}: {proc.stderr}"

    # Lockfile must not be unlinked on release (avoids flock inode race).
    assert (session_dir / SESSION_LOCK_FILENAME).exists()
    with SessionLock(session_dir):
        pass


# ---------------------------------------------------------------------------
# Per-segment usage delta non-double-counting
# ---------------------------------------------------------------------------


def test_per_segment_usage_delta_prevents_double_counting() -> None:
    # Segment 0: proxy-authoritative (fresh proxy reported 120; OE checkpoint recorded 100).
    d0 = compute_segment_usage_delta(
        reported_totals={"prompt_tokens": 70, "completion_tokens": 50, "total_tokens": 120},
        token_source=TOKEN_SOURCE_PROXY,
        baseline_checkpoint_totals={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )
    assert d0 == {"prompt_tokens": 70, "completion_tokens": 50, "total_tokens": 120}

    # Segment 1: fallback (OE cumulative checkpoint went from 100 -> 160); must subtract OE baseline 100, NOT proxy 120.
    d1 = compute_segment_usage_delta(
        reported_totals={"prompt_tokens": 90, "completion_tokens": 70, "total_tokens": 160},
        token_source=TOKEN_SOURCE_FALLBACK,
        baseline_checkpoint_totals={"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
    )
    assert d1 == {"prompt_tokens": 30, "completion_tokens": 30, "total_tokens": 60}

    # Segment 2: proxy-authoritative again (fresh proxy reported 50; must NOT subtract checkpoint baseline).
    d2 = compute_segment_usage_delta(
        reported_totals={"prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50},
        token_source=TOKEN_SOURCE_PROXY,
        baseline_checkpoint_totals={"prompt_tokens": 90, "completion_tokens": 70, "total_tokens": 160},
    )
    assert d2 == {"prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50}

    assert sum_segment_usage_deltas([{"usage_delta": d0}, {"usage_delta": d1}, {"usage_delta": d2}]) == {
        "prompt_tokens": 120,
        "completion_tokens": 110,
        "total_tokens": 230,
    }

    # Non-monotonic fallback cumulative total fails closed.
    with pytest.raises(ValueError, match="Non-monotonic"):
        compute_segment_usage_delta(
            reported_totals={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            token_source=TOKEN_SOURCE_FALLBACK,
            baseline_checkpoint_totals={"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
        )


# ---------------------------------------------------------------------------
# Multi-segment mocked OpenEvolve resume + CLI wiring
# ---------------------------------------------------------------------------


def _make_task_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    prog = tmp_path / "initial_program.py"
    ev = tmp_path / "evaluator.py"
    cfg = tmp_path / "config.yaml"
    prog.write_text("def solve():\n    return 1\n", encoding="utf-8")
    ev.write_text(
        "def evaluate(path):\n    return {'combined_score': 1.0}\n",
        encoding="utf-8",
    )
    cfg.write_text(
        yaml.safe_dump(
            {
                "max_iterations": 2,
                "random_seed": 7,
                "llm": {"api_base": "http://127.0.0.1:9999/v1", "models": [{"name": "stub-model"}]},
                "evaluator": {"timeout": 30, "parallel_evaluations": 1},
            }
        ),
        encoding="utf-8",
    )
    return prog, ev, cfg


def test_multi_segment_mocked_openevolve_resume_and_isolated_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "session"
    seen_checkpoints: list[str | None] = []
    call_idx = 0

    def _fake_run_evolution(**kwargs: Any) -> SimpleNamespace:
        nonlocal call_idx
        call_idx += 1
        seen_checkpoints.append(kwargs.get("checkpoint_path"))
        out = Path(kwargs["output_dir"])
        if call_idx == 1:
            _write_valid_checkpoint(out, 2, prompt_tokens=60, completion_tokens=40)
            (out / "logs").mkdir(parents=True, exist_ok=True)
            (out / "logs" / "openevolve_001.log").write_text(
                "INFO - Total LLM Token Usage (2 calls): total_tokens=100 (prompt_tokens=60, completion_tokens=40)\n",
                encoding="utf-8",
            )
            score = 2.0
        else:
            # Segment 1 resumes from checkpoint_2; OpenEvolve writes cumulative token_usage=220 without a new log line.
            _write_valid_checkpoint(out, 4, prompt_tokens=130, completion_tokens=90)
            score = 4.0
        best_prog = SimpleNamespace(artifacts_json="{}")
        return SimpleNamespace(best_score=score, metrics={"combined_score": score}, best_program=best_prog)

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolution", _fake_run_evolution)
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )

    secret_key = "sk-super-secret-do-not-persist"
    s0 = run_evolve(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg,
            iterations=2,
            seed=7,
            session_dir=session_dir,
            generator=GeneratorSpec(
                mode="vllm",
                model="stub-model",
                base_url="http://127.0.0.1:9999/v1",
                api_key=secret_key,
                preflight_evaluator=True,
            ),
            telemetry=TelemetrySpec(run_id="seg-alpha"),
        )
    )
    assert seen_checkpoints == [None]
    assert s0["checkpoint_path"] == "segments/seg-0000-seg-alpha/checkpoints/checkpoint_2"
    assert s0["session_iterations_completed"] == 2
    assert s0["total_tokens"] == 100
    assert s0["segment_usage_delta"]["total_tokens"] == 100
    assert s0["resumed"] is False

    # Confirm secret never leaked into session.json.
    ledger_text_0 = (session_dir / SESSION_LEDGER_FILENAME).read_text(encoding="utf-8")
    assert secret_key not in ledger_text_0
    seg0_trace = session_dir / s0["events_jsonl"]
    seg0_trace_before = seg0_trace.read_text(encoding="utf-8")
    assert seg0_trace.is_file()

    # Segment 1 resumes strictly cleanly from session_dir.
    s1 = run_evolve(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg,
            iterations=2,
            seed=7,
            resume_from=session_dir,
            strict_resume=True,
            generator=GeneratorSpec(
                mode="vllm",
                model="stub-model",
                base_url="http://127.0.0.1:9999/v1",
                api_key=secret_key,
                preflight_evaluator=True,
            ),
            telemetry=TelemetrySpec(run_id="seg-beta"),
        )
    )
    assert seen_checkpoints == [
        None,
        str((session_dir / "segments" / "seg-0000-seg-alpha" / "checkpoints" / "checkpoint_2").resolve()),
    ]
    assert s1["resumed"] is True
    assert s1["checkpoint_path"] == "segments/seg-0001-seg-beta/checkpoints/checkpoint_4"
    assert s1["session_iterations_completed"] == 4
    # Delta is 220 - 100 = 120, cumulative is 100 + 120 = 220 (no double-count!).
    assert s1["segment_usage_delta"] == {
        "prompt_tokens": 70,
        "completion_tokens": 50,
        "total_tokens": 120,
    }
    assert s1["total_tokens"] == 220
    assert s1["session_totals"]["total_tokens"] == 220

    # Isolated per-segment traces: seg0 trace is completely untouched and distinct from seg1.
    seg1_trace = session_dir / s1["events_jsonl"]
    assert seg1_trace.is_file()
    assert seg1_trace != seg0_trace
    assert seg0_trace.read_text(encoding="utf-8") == seg0_trace_before

    ledger = RunSession.load(session_dir)
    assert len(ledger.segments) == 2
    assert ledger.segments[0]["trace_dir"] != ledger.segments[1]["trace_dir"]
    assert ledger.segments[0]["checkpoint_path"] == "segments/seg-0000-seg-alpha/checkpoints/checkpoint_2"
    assert ledger.segments[1]["checkpoint_path"] == "segments/seg-0001-seg-beta/checkpoints/checkpoint_4"

    # Refuse starting a fresh non-resume session in the same directory.
    with pytest.raises(SessionError, match="already exists"):
        run_evolve(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                config_path=cfg,
                iterations=2,
                seed=7,
                session_dir=session_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url="http://127.0.0.1:9999/v1",
                    api_key=secret_key,
                ),
            )
        )

    # Modifying initial_program triggers config_sha256 drift refusal on resume.
    prog.write_text("def solve():\n    return 999\n", encoding="utf-8")
    with pytest.raises(SessionDriftError):
        run_evolve(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                config_path=cfg,
                iterations=2,
                seed=7,
                resume_from=session_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url="http://127.0.0.1:9999/v1",
                    api_key=secret_key,
                ),
            )
        )


def test_corrupt_new_checkpoint_preserves_prior_committed_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "session"
    call_idx = 0

    def _fake_run_evolution(**kwargs: Any) -> SimpleNamespace:
        nonlocal call_idx
        call_idx += 1
        out = Path(kwargs["output_dir"])
        if call_idx == 1:
            _write_valid_checkpoint(out, 2, prompt_tokens=60, completion_tokens=40)
        else:
            # Write incomplete checkpoint_4 (missing programs/).
            bad = out / "checkpoints" / "checkpoint_4"
            bad.mkdir(parents=True)
            (bad / "metadata.json").write_text('{"last_iteration": 4}', encoding="utf-8")
        return SimpleNamespace(
            best_score=2.0,
            metrics={"combined_score": 2.0},
            best_program=SimpleNamespace(artifacts_json="{}"),
        )

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolution", _fake_run_evolution)
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )

    spec_base = dict(
        initial_program=prog,
        evaluator=ev,
        config_path=cfg,
        iterations=2,
        seed=7,
        generator=GeneratorSpec(
            mode="vllm",
            model="stub-model",
            base_url="http://127.0.0.1:9999/v1",
            api_key="EMPTY",
        ),
    )
    run_evolve(RunSpec(**spec_base, session_dir=session_dir))
    seg0_ckpt = RunSession.load(session_dir).checkpoint_path
    assert seg0_ckpt is not None and seg0_ckpt.endswith("/checkpoints/checkpoint_2")
    with pytest.raises(SessionCheckpointError):
        run_evolve(RunSpec(**spec_base, resume_from=session_dir))

    # Prior committed checkpoint_2 remains intact and loadable.
    reloaded = RunSession.load(session_dir)
    assert reloaded.checkpoint_path == seg0_ckpt
    assert reloaded.iterations_completed == 2
    assert len(reloaded.segments) == 1


def test_run_evolve_session_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "session"
    other_dir = tmp_path / "other"

    with pytest.raises(ValueError, match="strict_resume=True requires resume_from"):
        run_evolve(RunSpec(initial_program=prog, evaluator=ev, config_path=cfg, strict_resume=True))

    with pytest.raises(ValueError, match="session_dir must match resume_from"):
        run_evolve(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                config_path=cfg,
                session_dir=other_dir,
                resume_from=session_dir,
            )
        )

    # Resuming a session with no committed checkpoint fails closed.
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.run_evolution",
        lambda **kw: SimpleNamespace(
            best_score=1.0,
            metrics={"combined_score": 1.0},
            best_program=SimpleNamespace(artifacts_json="{}"),
        ),
    )
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )
    run_evolve(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg,
            iterations=2,
            seed=7,
            session_dir=session_dir,
            generator=GeneratorSpec(
                mode="vllm",
                model="stub-model",
                base_url="http://127.0.0.1:9999/v1",
                api_key="EMPTY",
            ),
        )
    )
    with pytest.raises(SessionCheckpointError, match="no committed checkpoint_path"):
        run_evolve(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                config_path=cfg,
                iterations=2,
                seed=7,
                resume_from=session_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url="http://127.0.0.1:9999/v1",
                    api_key="EMPTY",
                ),
            )
        )

    # Reject explicit telemetry.events_jsonl overriding session-managed trace path.
    with pytest.raises(SessionPathError, match="Per-segment traces are managed"):
        run_evolve(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                config_path=cfg,
                iterations=2,
                seed=7,
                session_dir=tmp_path / "sess_override",
                telemetry=TelemetrySpec(events_jsonl=tmp_path / "external.jsonl"),
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url="http://127.0.0.1:9999/v1",
                    api_key="EMPTY",
                ),
            )
        )


def test_cli_evolve_resume_and_strict_resume_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prog, ev, cfg = _make_task_files(tmp_path)
    runner = CliRunner()
    captured: list[RunSpec] = []

    def _fake_run_evolve(spec: RunSpec) -> dict[str, Any]:
        captured.append(spec)
        return {"ok": True}

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolve", _fake_run_evolve)

    # --strict-resume without --resume fails closed.
    res_bad = runner.invoke(app, ["evolve", str(prog), str(ev), "--strict-resume"])
    assert res_bad.exit_code != 0
    assert "--strict-resume requires --resume" in res_bad.output

    # --resume with mismatched --out-dir fails closed.
    res_mismatch = runner.invoke(
        app,
        ["evolve", str(prog), str(ev), "--resume", str(tmp_path / "a"), "--out-dir", str(tmp_path / "b")],
    )
    assert res_mismatch.exit_code != 0
    assert "--out-dir must match --resume" in res_mismatch.output

    # Valid --resume --strict-resume forwards cleanly.
    res_ok = runner.invoke(
        app,
        [
            "evolve",
            str(prog),
            str(ev),
            "-c",
            str(cfg),
            "--resume",
            str(tmp_path / "sess"),
            "--strict-resume",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert len(captured) == 1
    assert captured[0].resume_from == tmp_path / "sess"
    assert captured[0].session_dir == tmp_path / "sess"
    assert captured[0].out_dir == tmp_path / "sess"
    assert captured[0].strict_resume is True


# ---------------------------------------------------------------------------
# Review regression tests (isolation, lineage provenance, recovery point, budget)
# ---------------------------------------------------------------------------


def test_orphan_checkpoint_never_promoted_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Orphaned checkpoint_8 in root or failed sibling dir must never be promoted by a retry."""
    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "session"
    call_idx = 0

    def _fake_run_evolution(**kwargs: Any) -> SimpleNamespace:
        nonlocal call_idx
        call_idx += 1
        out = Path(kwargs["output_dir"])
        if call_idx == 1:
            _write_valid_checkpoint(out, 2, prompt_tokens=60, completion_tokens=40)
        else:
            _write_valid_checkpoint(out, 4, prompt_tokens=130, completion_tokens=90)
        return SimpleNamespace(
            best_score=float(call_idx),
            metrics={"combined_score": float(call_idx)},
            best_program=SimpleNamespace(artifacts_json="{}"),
        )

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolution", _fake_run_evolution)
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )

    run_evolve(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg,
            iterations=2,
            seed=7,
            session_dir=session_dir,
            generator=GeneratorSpec(
                mode="vllm",
                model="stub-model",
                base_url="http://127.0.0.1:9999/v1",
                api_key="EMPTY",
            ),
            telemetry=TelemetrySpec(run_id="seg-zero"),
        )
    )

    # Plant higher-numbered orphaned checkpoint_8 (1,000 tokens) in BOTH root checkpoints/
    # and a failed sibling segment directory.
    _write_valid_checkpoint(session_dir, 8, prompt_tokens=600, completion_tokens=400)
    _write_valid_checkpoint(
        session_dir / "segments" / "seg-0001-crashed",
        8,
        prompt_tokens=600,
        completion_tokens=400,
    )

    s1 = run_evolve(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg,
            iterations=2,
            seed=7,
            resume_from=session_dir,
            generator=GeneratorSpec(
                mode="vllm",
                model="stub-model",
                base_url="http://127.0.0.1:9999/v1",
                api_key="EMPTY",
            ),
            telemetry=TelemetrySpec(run_id="seg-retry"),
        )
    )

    assert s1["checkpoint_path"] == "segments/seg-0001-seg-retry/checkpoints/checkpoint_4"
    assert s1["session_iterations_completed"] == 4
    assert s1["segment_usage_delta"] == {
        "prompt_tokens": 70,
        "completion_tokens": 50,
        "total_tokens": 120,
    }
    assert s1["session_totals"]["total_tokens"] == 220


@pytest.mark.parametrize(
    ("seg1_sha", "seg1_dirty"),
    [
        (_DUMMY_GIT_2, True),   # clean A -> non-strict dirty B -> strict clean A
        (_DUMMY_GIT_2, False),  # clean A -> non-strict clean B -> strict clean A
        (_DUMMY_GIT_1, True),   # clean A -> non-strict dirty A -> strict clean A
        (None, None),           # clean A -> non-strict unverifiable -> strict clean A
    ],
)
def test_strict_resume_rejects_dirty_or_mismatched_committed_segment(
    tmp_path: Path,
    seg1_sha: str | None,
    seg1_dirty: bool | None,
) -> None:
    """Strict resume must inspect every committed segment, not only the session header."""
    session_dir = tmp_path / "sess"
    sess, _ckpt2 = _create_seeded_session(
        session_dir, iteration=2, git_sha=_DUMMY_GIT_1, dirty=False
    )
    ckpt4 = _write_valid_checkpoint(session_dir, 4, prompt_tokens=120, completion_tokens=80)
    trace1 = sess.allocate_segment_trace("seg1")
    sess.commit_segment(
        run_id="seg1",
        trace=trace1,
        iterations_delta=2,
        checkpoint_path=ckpt4,
        token_source=TOKEN_SOURCE_FALLBACK,
        usage_delta={"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
        git_sha=seg1_sha,
        dirty=seg1_dirty,
    )

    with pytest.raises(SessionProvenanceError, match=r"segment\[1\]"):
        RunSession.open_for_resume(
            session_dir,
            config_sha256=_DUMMY_SHA_A,
            current_git=GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
            strict=True,
        )


def test_run_shorter_than_checkpoint_interval_does_not_overstate_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs that do not write a new checkpoint must never advance `iterations_completed`."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    prog = tmp_path / "initial_program.py"
    ev = tmp_path / "evaluator.py"
    cfg = tmp_path / "config.yaml"
    prog.write_text(
        "# EVOLVE-BLOCK-START\ndef solve():\n    return 1\n# EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )
    ev.write_text("def evaluate(path):\n    return {'combined_score': 1.0}\n", encoding="utf-8")
    cfg.write_text(
        yaml.safe_dump(
            {
                "max_iterations": 1,
                "checkpoint_interval": 10,
                "diff_based_evolution": False,
                "random_seed": 7,
                "llm": {"models": [{"name": "stub-model"}]},
                "evaluator": {"timeout": 30, "parallel_evaluations": 1},
            }
        ),
        encoding="utf-8",
    )

    class _StubHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "```python\n# EVOLVE-BLOCK-START\ndef solve():\n    return 2\n# EVOLVE-BLOCK-END\n```"
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    session_dir = tmp_path / "real_short"
    try:
        # Real OpenEvolve run shorter than checkpoint_interval=10 writes NO checkpoint.
        s0 = run_evolve(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                config_path=cfg,
                iterations=1,
                seed=7,
                parallel_evaluations=1,
                session_dir=session_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="EMPTY",
                ),
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert s0["checkpoint_path"] is None
    assert s0["session_iterations_completed"] == 0
    reloaded = RunSession.load(session_dir)
    assert reloaded.iterations_completed == 0
    assert reloaded.segments[0]["reported_iterations"] == 1
    assert reloaded.segments[0]["iterations_delta"] == 0

    # Also verify resuming from checkpoint_2 with NO new checkpoint preserves iterations_completed == 2.
    sess_dir2 = tmp_path / "mock_short_resume"
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )
    call_idx = 0

    def _fake_run(**kwargs: Any) -> SimpleNamespace:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            _write_valid_checkpoint(Path(kwargs["output_dir"]), 2, prompt_tokens=30, completion_tokens=20)
        # Call 2 writes no checkpoint (shorter than interval).
        return SimpleNamespace(best_score=1.0, metrics={"combined_score": 1.0}, best_program=SimpleNamespace(artifacts_json="{}"))

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolution", _fake_run)
    base_spec = dict(
        initial_program=prog,
        evaluator=ev,
        config_path=cfg,
        iterations=2,
        seed=7,
        generator=GeneratorSpec(
            mode="vllm",
            model="stub-model",
            base_url="http://127.0.0.1:9999/v1",
            api_key="EMPTY",
        ),
    )
    r0 = run_evolve(RunSpec(**base_spec, session_dir=sess_dir2))
    assert r0["session_iterations_completed"] == 2
    r1 = run_evolve(RunSpec(**base_spec, resume_from=sess_dir2))
    assert r1["checkpoint_path"] == r0["checkpoint_path"]
    assert r1["session_iterations_completed"] == 2
    assert RunSession.load(sess_dir2).segments[1]["iterations_delta"] == 0
    assert RunSession.load(sess_dir2).segments[1]["reported_iterations"] == 2


def test_resume_deducts_spent_tokens_from_max_token_budget_and_blocks_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh HostLLMProxy on resume must receive remaining budget and refuse exhausted sessions."""
    import contextlib

    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "budget_sess"
    seen_budgets: list[int | None] = []
    proxy_stats_seq = [
        {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180, "estimated_usage_requests": 0},
        {"prompt_tokens": 200, "completion_tokens": 120, "total_tokens": 320, "estimated_usage_requests": 0},
    ]
    run_calls = 0

    class _FakeProxy:
        def __init__(self, **kwargs: Any) -> None:
            seen_budgets.append(kwargs.get("max_tokens_budget"))
            self.url = "http://127.0.0.1:18080/v1"
            self._stats = proxy_stats_seq[len(seen_budgets) - 1]

        def __enter__(self) -> "_FakeProxy":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def stats(self) -> dict[str, int]:
            return dict(self._stats)

    def _fake_run(**kwargs: Any) -> SimpleNamespace:
        nonlocal run_calls
        run_calls += 1
        _write_valid_checkpoint(Path(kwargs["output_dir"]), run_calls * 2, prompt_tokens=10, completion_tokens=10)
        return SimpleNamespace(best_score=1.0, metrics={"combined_score": 1.0}, best_program=SimpleNamespace(artifacts_json="{}"))

    monkeypatch.setattr("wsp_workbench.evolution.runner.HostLLMProxy", _FakeProxy)
    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolution", _fake_run)
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )

    spec_kwargs = dict(
        initial_program=prog,
        evaluator=ev,
        config_path=cfg,
        iterations=2,
        seed=7,
        generator=GeneratorSpec(
            mode="vllm",
            model="stub-model",
            base_url="http://127.0.0.1:9999/v1",
            api_key="EMPTY",
            max_token_budget=500,
        ),
    )

    # Segment 0: full budget 500, spends 180.
    s0 = run_evolve(RunSpec(**spec_kwargs, session_dir=session_dir))
    assert seen_budgets == [500]
    assert s0["session_totals"]["total_tokens"] == 180

    # Segment 1: remaining budget 320, spends 320 (cumulative 500).
    s1 = run_evolve(RunSpec(**spec_kwargs, resume_from=session_dir))
    assert seen_budgets == [500, 320]
    assert s1["session_totals"]["total_tokens"] == 500
    assert s1["token_accounting"]["effective_proxy_budget"] == 320

    # Segment 2: exhausted (500 >= 500) -> fails closed BEFORE launching proxy or run_evolution!
    with contextlib.nullcontext():
        with pytest.raises(SessionError, match="exhausted max_token_budget"):
            run_evolve(RunSpec(**spec_kwargs, resume_from=session_dir))
    assert seen_budgets == [500, 320]
    assert run_calls == 2


def test_estimated_proxy_usage_debited_against_resume_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a provider omits usage, proxy estimates must still debit `max_token_budget` on resume."""
    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "est_budget_sess"
    seen_budgets: list[int | None] = []
    proxy_stats_seq = [
        {"prompt_tokens": 300, "completion_tokens": 178, "total_tokens": 478, "estimated_usage_requests": 1},
        {"prompt_tokens": 360, "completion_tokens": 208, "total_tokens": 568, "estimated_usage_requests": 1},
    ]
    run_calls = 0

    class _FakeEstProxy:
        def __init__(self, **kwargs: Any) -> None:
            seen_budgets.append(kwargs.get("max_tokens_budget"))
            self.url = "http://127.0.0.1:18081/v1"
            self._stats = proxy_stats_seq[len(seen_budgets) - 1]

        def __enter__(self) -> "_FakeEstProxy":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def stats(self) -> dict[str, int]:
            return dict(self._stats)

    def _fake_run(**kwargs: Any) -> SimpleNamespace:
        nonlocal run_calls
        run_calls += 1
        # OpenEvolve reports zero usage because upstream omitted `usage`.
        _write_valid_checkpoint(
            Path(kwargs["output_dir"]), run_calls * 2, prompt_tokens=0, completion_tokens=0
        )
        return SimpleNamespace(
            best_score=1.0,
            metrics={"combined_score": 1.0},
            best_program=SimpleNamespace(artifacts_json="{}"),
        )

    monkeypatch.setattr("wsp_workbench.evolution.runner.HostLLMProxy", _FakeEstProxy)
    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolution", _fake_run)
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )

    spec_kwargs = dict(
        initial_program=prog,
        evaluator=ev,
        config_path=cfg,
        iterations=2,
        seed=7,
        generator=GeneratorSpec(
            mode="vllm",
            model="stub-model",
            base_url="http://127.0.0.1:9999/v1",
            api_key="EMPTY",
            max_token_budget=100_000,
        ),
    )

    s0 = run_evolve(RunSpec(**spec_kwargs, session_dir=session_dir))
    assert seen_budgets == [100_000]
    assert s0["token_accounting"]["source"] == TOKEN_SOURCE_FALLBACK
    assert s0["token_accounting"]["proxy_estimated_usage"] is True
    assert s0["budget_spent_tokens"] == 478
    assert s0["budget_estimated"] is True
    assert s0["session_budget_spent_tokens"] == 478

    s1 = run_evolve(RunSpec(**spec_kwargs, resume_from=session_dir))
    assert seen_budgets == [100_000, 100_000 - 478]
    assert s1["budget_spent_tokens"] == 568
    assert s1["budget_estimated"] is True
    assert s1["session_budget_spent_tokens"] == 478 + 568
    assert RunSession.load(session_dir).budget_spent_tokens == 1046


@pytest.mark.parametrize(
    "bad_last_iteration",
    ["MISSING", None, True, 4.5, -1, 1],
)
def test_checkpoint_missing_or_invalid_last_iteration_rejected_before_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_last_iteration: Any,
) -> None:
    """Malformed or regressed `last_iteration` must fail closed and preserve checkpoint_2."""
    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "bad_iter_sess"
    call_idx = 0

    def _fake_run(**kwargs: Any) -> SimpleNamespace:
        nonlocal call_idx
        call_idx += 1
        out = Path(kwargs["output_dir"])
        if call_idx == 1:
            _write_valid_checkpoint(out, 2, prompt_tokens=60, completion_tokens=40)
        else:
            rel = _write_valid_checkpoint(out, 4, prompt_tokens=120, completion_tokens=80)
            meta_path = out / rel / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if bad_last_iteration == "MISSING":
                meta.pop("last_iteration", None)
            else:
                meta["last_iteration"] = bad_last_iteration
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return SimpleNamespace(
            best_score=1.0,
            metrics={"combined_score": 1.0},
            best_program=SimpleNamespace(artifacts_json="{}"),
        )

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolution", _fake_run)
    monkeypatch.setattr(
        "wsp_workbench.evolution.runner.git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )

    spec_kwargs = dict(
        initial_program=prog,
        evaluator=ev,
        config_path=cfg,
        iterations=2,
        seed=7,
        generator=GeneratorSpec(
            mode="vllm",
            model="stub-model",
            base_url="http://127.0.0.1:9999/v1",
            api_key="EMPTY",
        ),
    )
    run_evolve(RunSpec(**spec_kwargs, session_dir=session_dir))
    ckpt2 = RunSession.load(session_dir).checkpoint_path
    assert ckpt2 is not None and ckpt2.endswith("/checkpoints/checkpoint_2")

    with pytest.raises(SessionCheckpointError):
        run_evolve(RunSpec(**spec_kwargs, resume_from=session_dir))

    reloaded = RunSession.load(session_dir)
    assert reloaded.checkpoint_path == ckpt2
    assert reloaded.iterations_completed == 2
    assert len(reloaded.segments) == 1


def test_post_drain_proxy_stats_captures_delayed_in_flight_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Usage finalized during `HostLLMProxy.__exit__` drain must be committed to `RunSession`."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import httpx

    from wsp_workbench.evolution import runner as runner_mod
    from wsp_workbench.evolution.auth_proxy import HostLLMProxy

    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "post_drain_sess"
    upstream_entered = threading.Event()
    release_upstream = threading.Event()
    client_errors: list[BaseException] = []
    client_statuses: list[int] = []
    client_thread_box: list[threading.Thread] = []
    pre_drain_totals: list[int] = []

    class _DelayedUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            upstream_entered.set()
            assert release_upstream.wait(timeout=5.0), "test gate was never released"
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    class _ReleaseOnDrainProxy(HostLLMProxy):
        def __exit__(self, *exc: object) -> None:
            # Capture pre-drain stats before shutting down the server thread.
            pre_drain_totals.append(self.stats()["total_tokens"])
            real_thread = self._thread
            if real_thread is not None:

                class _ThreadJoinHook:
                    def join(self, timeout: float | None = None) -> None:
                        real_thread.join(timeout=timeout)
                        assert not real_thread.is_alive(), "serve_forever thread did not stop"
                        # Release the blocked upstream ONLY after serve_forever has exited
                        # so completion strictly happens during the in-flight drain phase.
                        release_upstream.set()

                self._thread = _ThreadJoinHook()  # type: ignore[assignment]
            super().__exit__(*exc)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _DelayedUpstream)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()

    def _fake_run(**kwargs: Any) -> SimpleNamespace:
        api_base = str(kwargs["config"].llm.models[0].api_base).rstrip("/")

        def _send_request() -> None:
            try:
                resp = httpx.post(
                    f"{api_base}/chat/completions",
                    json={"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=10.0,
                )
                client_statuses.append(resp.status_code)
            except BaseException as exc:  # pragma: no cover - asserted empty below
                client_errors.append(exc)

        t = threading.Thread(target=_send_request, daemon=True)
        client_thread_box.append(t)
        t.start()
        assert upstream_entered.wait(timeout=5.0), "in-flight request never reached upstream"
        # Write a checkpoint with zero reported usage so committed tokens must come from proxy_stats.
        _write_valid_checkpoint(
            Path(kwargs["output_dir"]), 2, prompt_tokens=0, completion_tokens=0
        )
        return SimpleNamespace(
            best_score=1.0,
            metrics={"combined_score": 1.0},
            best_program=SimpleNamespace(artifacts_json="{}"),
        )

    monkeypatch.setattr(runner_mod, "HostLLMProxy", _ReleaseOnDrainProxy)
    monkeypatch.setattr(runner_mod, "run_evolution", _fake_run)
    monkeypatch.setattr(
        runner_mod,
        "git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )

    try:
        summary = run_evolve(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                config_path=cfg,
                iterations=2,
                seed=7,
                session_dir=session_dir,
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub-model",
                    base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
                    api_key="EMPTY",
                    max_token_budget=500,
                ),
            )
        )
        for t in client_thread_box:
            t.join(timeout=5.0)
            assert not t.is_alive()
    finally:
        release_upstream.set()
        for t in client_thread_box:
            t.join(timeout=5.0)
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=5.0)

    assert not client_errors
    assert client_statuses == [200]
    assert pre_drain_totals == [0]
    assert summary["proxy_stats"]["requests"] == 1
    assert summary["proxy_stats"]["prompt_tokens"] == 40
    assert summary["proxy_stats"]["completion_tokens"] == 25
    assert summary["proxy_stats"]["total_tokens"] == 65
    assert summary["total_tokens"] == 65
    assert summary["token_accounting"]["source"] == TOKEN_SOURCE_PROXY
    assert summary["segment_usage_delta"] == {
        "prompt_tokens": 40,
        "completion_tokens": 25,
        "total_tokens": 65,
    }
    assert summary["budget_spent_tokens"] == 65

    reloaded = RunSession.load(session_dir)
    assert reloaded.budget_spent_tokens == 65
    assert reloaded.usage_totals == {
        "prompt_tokens": 40,
        "completion_tokens": 25,
        "total_tokens": 65,
    }
    assert reloaded.segments[0]["usage_delta"] == {
        "prompt_tokens": 40,
        "completion_tokens": 25,
        "total_tokens": 65,
    }
    assert reloaded.segments[0]["budget_spent_tokens"] == 65


def test_drain_timeout_fails_closed_without_committing_session_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handler stalled past `drain_timeout_s` must raise `TimeoutError` and skip commit."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import httpx

    from wsp_workbench.evolution import runner as runner_mod
    from wsp_workbench.evolution.auth_proxy import HostLLMProxy

    prog, ev, cfg = _make_task_files(tmp_path)
    session_dir = tmp_path / "drain_timeout_sess"
    upstream_entered = threading.Event()
    release_upstream = threading.Event()
    client_thread_box: list[threading.Thread] = []
    proxy_box: list[HostLLMProxy] = []

    class _StalledUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            upstream_entered.set()
            assert release_upstream.wait(timeout=5.0), "test gate was never released"
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    class _ShortDrainProxy(HostLLMProxy):
        def __init__(self, **kwargs: Any) -> None:
            kwargs["drain_timeout_s"] = 0.15
            super().__init__(**kwargs)
            proxy_box.append(self)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _StalledUpstream)
    u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    u_thread.start()

    def _fake_run(**kwargs: Any) -> SimpleNamespace:
        api_base = str(kwargs["config"].llm.models[0].api_base).rstrip("/")

        def _send_request() -> None:
            try:
                httpx.post(
                    f"{api_base}/chat/completions",
                    json={"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=10.0,
                )
            except httpx.HTTPError:
                return

        t = threading.Thread(target=_send_request, daemon=True)
        client_thread_box.append(t)
        t.start()
        assert upstream_entered.wait(timeout=5.0), "in-flight request never reached upstream"
        # Write a valid checkpoint on disk; drain timeout must prevent committing it.
        _write_valid_checkpoint(
            Path(kwargs["output_dir"]), 2, prompt_tokens=10, completion_tokens=5
        )
        return SimpleNamespace(
            best_score=1.0,
            metrics={"combined_score": 1.0},
            best_program=SimpleNamespace(artifacts_json="{}"),
        )

    monkeypatch.setattr(runner_mod, "HostLLMProxy", _ShortDrainProxy)
    monkeypatch.setattr(runner_mod, "run_evolution", _fake_run)
    monkeypatch.setattr(
        runner_mod,
        "git_provenance",
        lambda _dir=None: GitProvenance(git_sha=_DUMMY_GIT_1, dirty=False),
    )

    try:
        with pytest.raises(TimeoutError, match=r"timed out with 1 in-flight"):
            run_evolve(
                RunSpec(
                    initial_program=prog,
                    evaluator=ev,
                    config_path=cfg,
                    iterations=2,
                    seed=7,
                    session_dir=session_dir,
                    generator=GeneratorSpec(
                        mode="vllm",
                        model="stub-model",
                        base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
                        api_key="EMPTY",
                        max_token_budget=500,
                    ),
                )
            )
    finally:
        release_upstream.set()
        for t in client_thread_box:
            t.join(timeout=5.0)
        for p in proxy_box:
            with p._in_flight_cond:
                p._in_flight_cond.wait_for(lambda p=p: p._in_flight == 0, timeout=5.0)
        upstream.shutdown()
        upstream.server_close()
        u_thread.join(timeout=5.0)

    # No segment or summary should have been committed, and SessionLock must be released.
    reloaded = RunSession.load(session_dir)
    assert reloaded.segments == []
    assert reloaded.checkpoint_path is None
    assert reloaded.iterations_completed == 0
    assert reloaded.budget_spent_tokens == 0
    assert reloaded.usage_totals == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    assert not (session_dir / "summary.json").exists()
    assert not (session_dir / "run_summary.json").exists()
    with SessionLock(session_dir):
        pass
