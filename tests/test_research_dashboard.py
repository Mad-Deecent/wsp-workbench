"""Unit and integration tests for the Research Observability & Experiment Dashboard."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_compiler():
    spec = importlib.util.spec_from_file_location(
        "tools.research_dashboard.compiler",
        REPO_ROOT / "tools" / "research_dashboard" / "compiler.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_compiler = _load_compiler()
SNAPSHOT_SCHEMA = _compiler.SNAPSHOT_SCHEMA
canonical_payload_sha256 = _compiler.canonical_payload_sha256
compile_snapshot = _compiler.compile_snapshot
evaluate_exceptions = _compiler.evaluate_exceptions
merge_telemetry_and_exceptions = _compiler.merge_telemetry_and_exceptions
sanitize_path = _compiler.sanitize_path
validate_lineage_manifest = _compiler.validate_lineage_manifest

_V3_SCHEMA_SQL = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE proposals (
    proposal_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    benchmark TEXT NOT NULL,
    catalog_sha256 TEXT NOT NULL,
    status TEXT NOT NULL,
    owner TEXT NOT NULL,
    fence_token INTEGER NOT NULL,
    heartbeat_at TEXT NOT NULL,
    endpoint_url TEXT NOT NULL,
    git_sha TEXT NOT NULL,
    run_hash TEXT NOT NULL,
    parent_run_id TEXT,
    design_id TEXT,
    design_type TEXT NOT NULL,
    changed_factors_json TEXT NOT NULL,
    changed_axes_json TEXT NOT NULL,
    changed_dials_json TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    parent_diagnosis TEXT NOT NULL,
    parent_artifact TEXT NOT NULL,
    parent_artifact_sha256 TEXT NOT NULL,
    override_reason TEXT NOT NULL,
    dials_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    closed_at TEXT,
    abort_reason TEXT
);
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    proposal_id TEXT UNIQUE,
    track TEXT NOT NULL,
    benchmark TEXT NOT NULL,
    catalog_sha256 TEXT NOT NULL,
    endpoint_url TEXT NOT NULL,
    git_sha TEXT NOT NULL,
    run_hash TEXT NOT NULL,
    parent_run_id TEXT,
    design_id TEXT,
    design_type TEXT NOT NULL,
    provenance_kind TEXT NOT NULL DEFAULT 'live',
    dials_json TEXT NOT NULL,
    changed_factors_json TEXT NOT NULL,
    changed_axes_json TEXT NOT NULL,
    changed_dials_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    primary_metric_name TEXT NOT NULL,
    primary_score REAL NOT NULL,
    total_tokens REAL,
    wall_s REAL,
    parity_ok INTEGER NOT NULL,
    parity_report_sha256 TEXT NOT NULL,
    verifier_ref TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    summary_file TEXT NOT NULL,
    summary_sha256 TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
"""

_V4_EXTRA_SQL = """
ALTER TABLE proposals ADD COLUMN question_id TEXT;
ALTER TABLE proposals ADD COLUMN variant_class TEXT;
ALTER TABLE proposals ADD COLUMN secondary_parents_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE proposals ADD COLUMN research_meta_json TEXT NOT NULL DEFAULT '{}';
ALTER TABLE runs ADD COLUMN question_id TEXT;
ALTER TABLE runs ADD COLUMN variant_class TEXT;
ALTER TABLE runs ADD COLUMN secondary_parents_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE runs ADD COLUMN research_meta_json TEXT NOT NULL DEFAULT '{}';
"""


def _create_fixture_db(path: Path, *, version: str = "v4") -> Path:
    conn = sqlite3.connect(str(path))
    conn.executescript(_V3_SCHEMA_SQL)
    if version == "v4":
        conn.executescript(_V4_EXTRA_SQL)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES ('schema_version', ?)",
        (f"wsp-doe-ledger/{version}",),
    )
    conn.execute(
        "INSERT INTO meta(key, value) VALUES ('parked_benchmarks', ?)",
        (json.dumps(["circle_packing_n26", "kissing_number"]),),
    )

    base_dials = json.dumps(
        {
            "benchmark": "lwe_structured_recovery",
            "context_window": 65536,
            "max_tokens": 16384,
            "wall_clock_s": 1800,
            "thinking_mode": "on",
            "base_url": "http://model-gateway.example.internal:8080/v1",
        }
    )

    conn.execute(
        """
        INSERT INTO proposals (
            proposal_id, track, benchmark, catalog_sha256, status, owner, fence_token,
            heartbeat_at, endpoint_url, git_sha, run_hash, parent_run_id, design_id,
            design_type, changed_factors_json, changed_axes_json, changed_dials_json,
            hypothesis, parent_diagnosis, parent_artifact, parent_artifact_sha256,
            override_reason, dials_json, started_at, closed_at, abort_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "prop-glimmer-solo",
            "lwe-glimmer-30b",
            "lwe_structured_recovery",
            "cat-sha-1",
            "RECORDED",
            "scheduler",
            1,
            "2026-12-30T18:00:00Z",
            "http://model-gateway.example.internal:8080/v1",
            "d305fd9",
            "hash-solo-1",
            None,
            None,
            "seed",
            "{}",
            "{}",
            "{}",
            "Establish solo baseline for structured LWE recovery.",
            "",
            "",
            "",
            "",
            base_dials,
            "2026-12-30T17:30:00Z",
            "2026-12-30T18:00:00Z",
            None,
        ),
    )

    conn.execute(
        """
        INSERT INTO runs (
            run_id, proposal_id, track, benchmark, catalog_sha256, endpoint_url,
            git_sha, run_hash, parent_run_id, design_id, design_type, provenance_kind,
            dials_json, changed_factors_json, changed_axes_json, changed_dials_json,
            metrics_json, primary_metric_name, primary_score, total_tokens, wall_s,
            parity_ok, parity_report_sha256, verifier_ref, diagnosis, summary_file,
            summary_sha256, recorded_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "run-lwe-glimmer-30b-d18a4bac",
            "prop-glimmer-solo",
            "lwe-glimmer-30b",
            "lwe_structured_recovery",
            "cat-sha-1",
            "http://model-gateway.example.internal:8080/v1",
            "d305fd9",
            "hash-solo-1",
            None,
            None,
            "seed",
            "live",
            base_dials,
            "{}",
            "{}",
            "{}",
            json.dumps({"solved_count": 43}),
            "score",
            21.5,
            1417732.0,
            1823.5,
            1,
            "par-sha-1",
            "judge/evaluator.py",
            "Solo baseline recovered 43/200 witnesses cleanly.",
            "/Users/dev/work/wsp-workbench/scratch/lwe_collab_swarm/glimmer-solo-1/summary.json",
            "sum-sha-1",
            "2026-12-30T18:00:56Z",
        ),
    )

    # Active RUNNING proposal on Nanbeige-3B track.
    conn.execute(
        """
        INSERT INTO proposals (
            proposal_id, track, benchmark, catalog_sha256, status, owner, fence_token,
            heartbeat_at, endpoint_url, git_sha, run_hash, parent_run_id, design_id,
            design_type, changed_factors_json, changed_axes_json, changed_dials_json,
            hypothesis, parent_diagnosis, parent_artifact, parent_artifact_sha256,
            override_reason, dials_json, started_at, closed_at, abort_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "prop-nanbeige-swarm12",
            "lwe-nanbeige-3b",
            "lwe_structured_recovery",
            "cat-sha-1",
            "RUNNING",
            "scheduler",
            2,
            "2026-12-30T19:14:00Z",
            "http://model-gateway.example.internal:8080/v1",
            "d305fd9",
            "hash-nb-swarm12",
            "run-lwe-nanbeige-3b-2378f461",
            None,
            "ablation",
            json.dumps({"swarm_bundle": ["agent_count"]}),
            json.dumps({"swarm": ["agent_count"]}),
            json.dumps(
                {
                    "agent_count": {"from": 1, "to": 12},
                    "base_url": {
                        "from": "http://old-gateway.example.internal:8080/v1",
                        "to": "http://new-gateway.example.internal:8080/v1",
                    },
                }
            ),
            "12-agent 3-squad Swarm completes Test D matrix for Nanbeige-3B.",
            "Solo and ensemble_4 scored 0/200 on structured LWE.",
            "/Users/dev/work/wsp-workbench/docs/benchmarks/arm_i_factorial_summary.json",
            "art-sha-1",
            "",
            base_dials,
            "2026-12-30T19:02:48Z",
            None,
            None,
        ),
    )

    if version == "v4":
        conn.execute(
            """
            UPDATE runs
            SET question_id = ?, variant_class = ?, secondary_parents_json = ?, research_meta_json = ?
            WHERE run_id = ?
            """,
            (
                "Q5",
                "new_hypothesis",
                json.dumps([]),
                json.dumps(
                    {
                        "expected_learning": "Anchor 30B solo witness recovery count.",
                        "evidence_impact": "strengthened",
                    }
                ),
                "run-lwe-glimmer-30b-d18a4bac",
            ),
        )
        conn.execute(
            """
            UPDATE proposals
            SET question_id = ?, variant_class = ?, research_meta_json = ?
            WHERE proposal_id = ?
            """,
            (
                "Q5",
                "ablation",
                json.dumps(
                    {
                        "why_running": "Complete the preregistered 2x3 Test D matrix.",
                        "assigned_resources": "gpu-slice-0 (64K ctx)",
                    }
                ),
                "prop-nanbeige-swarm12",
            ),
        )

    conn.commit()
    conn.close()
    return path


def test_real_lineage_manifest_valid() -> None:
    manifest_path = REPO_ROOT / "docs" / "research" / "lineage.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = validate_lineage_manifest(manifest)
    assert errors == [], f"Lineage manifest errors: {errors}"

    # Verify Q1-Q5 + Charter Hypotheses A & B are present.
    qids = {q["id"] for q in manifest["questions"]}
    assert {"Q1", "Q2", "Q3", "Q4", "Q5", "CHARTER_A", "CHARTER_B"}.issubset(qids)

    # Verify Test E (AHC044 -> AHC071 -> AHC073) is tracked as an open unexplored branch.
    node_ids = {n["id"] for n in manifest["nodes"]}
    assert "open-test-e-ahc-ladder" in node_ids
    test_e = next(n for n in manifest["nodes"] if n["id"] == "open-test-e-ahc-ladder")
    assert test_e["unexplored"] is True
    assert "AHC071" in test_e["plain_english_summary"]

    # Every historical node must explicitly declare reconstructed_context=True.
    hist_nodes = [n for n in manifest["nodes"] if n["id"].startswith("hist-")]
    assert len(hist_nodes) >= 10
    assert all(n["reconstructed_context"] is True for n in hist_nodes)

    # Multi-parent converging evidence exists (e.g., Q3 circle-packing finding & Test D finding).
    targets = {}
    for edge in manifest["edges"]:
        targets.setdefault(edge["target"], []).append(edge)
    assert len(targets["find-q3-cp-parked"]) >= 2
    assert len(targets["find-q5-test-d-lwe-scaling"]) >= 2


def test_compiler_determinism_byte_for_byte(tmp_path: Path) -> None:
    db = _create_fixture_db(tmp_path / "experiments.sqlite", version="v4")
    pinned = "2026-12-30T19:15:00Z"

    snap1 = compile_snapshot(repo_root=REPO_ROOT, doe_ledger_path=db, generated_at=pinned)
    snap2 = compile_snapshot(repo_root=REPO_ROOT, doe_ledger_path=db, generated_at=pinned)

    assert snap1["schema"] == SNAPSHOT_SCHEMA
    assert snap1["snapshot_sha256"] == snap2["snapshot_sha256"]
    assert snap1["snapshot_sha256"] == canonical_payload_sha256(snap1)
    b1 = json.dumps(snap1, indent=2, sort_keys=True)
    b2 = json.dumps(snap2, indent=2, sort_keys=True)
    assert b1 == b2


def _make_queued_placeholder_repo(tmp_path: Path) -> Path:
    """Copy repo docs into a temp tree with exp-lwe-nanbeige-3b-swarm12 reset to queued."""
    import shutil

    repo_copy = tmp_path / "repo_queued"
    shutil.copytree(REPO_ROOT / "docs", repo_copy / "docs")
    shutil.copy2(REPO_ROOT / "CHARTER.md", repo_copy / "CHARTER.md")
    lineage_path = repo_copy / "docs" / "research" / "lineage.json"
    doc = json.loads(lineage_path.read_text(encoding="utf-8"))
    for node in doc["nodes"]:
        if node["id"] == "exp-lwe-nanbeige-3b-swarm12":
            node["status"] = "queued"
            node["doe_run_id"] = None
            node["proposal_match"] = {
                "track": "lwe-nanbeige-3b",
                "benchmark": "lwe_structured_recovery",
                "design_type": "ablation",
                "dials_match": {"agent_count": 12},
            }
    lineage_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return repo_copy


@pytest.mark.parametrize("version", ["v3", "v4"])
def test_readonly_doe_ledger_v3_and_v4_ingestion(tmp_path: Path, version: str) -> None:
    db = _create_fixture_db(tmp_path / f"experiments_{version}.sqlite", version=version)
    repo_copy = _make_queued_placeholder_repo(tmp_path)
    before_sha = hashlib.sha256(db.read_bytes()).hexdigest()

    snap = compile_snapshot(
        repo_root=repo_copy,
        doe_ledger_path=db,
        generated_at="2026-12-30T19:15:00Z",
    )

    # Strict read-only verification: DB bytes unchanged.
    after_sha = hashlib.sha256(db.read_bytes()).hexdigest()
    assert after_sha == before_sha

    assert snap["sources"]["doe_ledger"]["schema_version"] == f"wsp-doe-ledger/{version}"
    assert len(snap["runs"]) == 1
    assert len(snap["active_experiments"]) == 1
    active = snap["active_experiments"][0]
    assert active["proposal_id"] == "prop-nanbeige-swarm12"
    # Merged into queued placeholder node rather than duplicating.
    assert active["node_id"] == "exp-lwe-nanbeige-3b-swarm12"
    merged_node = next(n for n in snap["nodes"] if n["id"] == "exp-lwe-nanbeige-3b-swarm12")
    assert merged_node["status"] == "running"


def test_path_and_endpoint_sanitization(tmp_path: Path) -> None:
    assert (
        sanitize_path("/Users/alice/projects/wsp-workbench/docs/benchmarks/arm_i_factorial_summary.json")
        == "docs/benchmarks/arm_i_factorial_summary.json"
    )
    assert (
        sanitize_path("/Users/alice/projects/wsp-workbench/scratch/lwe/glimmer-solo-1/summary.json")
        == "artifact:glimmer-solo-1/summary.json"
    )
    assert sanitize_path("/var/lib/private/report.txt") == "artifact:report.txt"

    db = _create_fixture_db(tmp_path / "experiments.sqlite", version="v4")
    snap = compile_snapshot(
        repo_root=REPO_ROOT,
        doe_ledger_path=db,
        generated_at="2026-12-30T19:15:00Z",
        sanitize_paths=True,
    )
    blob = json.dumps(snap)
    assert "/Users/dev" not in blob
    assert "example.internal" not in blob
    assert snap["runs"][0]["summary_file"] == "artifact:glimmer-solo-1/summary.json"
    assert snap["active_experiments"][0]["artifact_links"] == [
        "docs/benchmarks/arm_i_factorial_summary.json"
    ]


def test_run_session_ingestion(tmp_path: Path) -> None:
    db = _create_fixture_db(tmp_path / "experiments.sqlite", version="v4")
    sess_dir = tmp_path / "sessions" / "run1"
    sess_dir.mkdir(parents=True)
    session_payload = {
        "schema": "wsp-run-session/v1",
        "session_id": "prop-nanbeige-swarm12",
        "current_run_id": "prop-nanbeige-swarm12",
        "config_sha256": "a" * 64,
        "git_sha": "d305fd9",
        "dirty": False,
        "iterations_completed": 6,
        "target_iterations": 12,
        "token_budget": 100000,
        "checkpoint_path": "/Users/private/sessions/run1/checkpoints/checkpoint_6",
        "segments": [
            {
                "segment_index": 0,
                "run_id": "seg-0",
                "usage_delta": {
                    "prompt_tokens": 12000,
                    "completion_tokens": 8000,
                    "total_tokens": 20000,
                },
                "budget_spent_tokens": 20000,
            }
        ],
        "updated_at": "2026-12-30T19:14:30Z",
    }
    (sess_dir / "session.json").write_text(json.dumps(session_payload), encoding="utf-8")

    snap = compile_snapshot(
        repo_root=REPO_ROOT,
        doe_ledger_path=db,
        sessions_dir=tmp_path / "sessions",
        generated_at="2026-12-30T19:15:00Z",
    )
    assert len(snap["sessions"]) == 1
    assert snap["sessions"][0]["usage_totals"]["total_tokens"] == 20000
    assert snap["active_experiments"][0]["progress_pct"] == 50.0
    assert snap["active_experiments"][0]["session"]["segment_count"] == 1
    assert snap["sessions"][0]["checkpoint_path"] == "artifact:checkpoint_6"
    assert snap["active_experiments"][0]["session"]["checkpoint_path"] == "artifact:checkpoint_6"
    assert "/Users/private" not in json.dumps(snap)


def test_all_seven_exception_detectors_and_reserved_idle_rule() -> None:
    base_snapshot = {
        "schema": SNAPSHOT_SCHEMA,
        "generated_at": "2026-12-30T20:00:00Z",
        "questions": [
            {"id": "Q9", "evidence_state": "Contradicted", "summary": "Hypothesis contradicted."}
        ],
        "human_decisions": [
            {
                "id": "dec-1",
                "title": "Approve next track",
                "question_id": "Q9",
                "status": "open",
                "severity": "warning",
                "summary": "Waiting on human choice.",
                "options": ["Option A: Run Track X", "Option B: Pause Track X"],
                "recommended_action": "Choose option A.",
            }
        ],
        "active_experiments": [
            {
                "id": "prop-stale",
                "title": "Stale Experiment",
                "status": "running",
                "heartbeat_at": "2026-12-30T18:00:00Z",
                "elapsed_s": 2500.0,
                "dials": {"wall_clock_s": 1800},
                "question_id": "Q5",
                "node_id": "node-stale",
            }
        ],
        "nodes": [
            {"id": "node-queued", "status": "queued", "question_id": "Q5", "title": "Queued Run"},
            {"id": "node-falsified", "status": "falsified", "question_id": "Q9", "title": "Falsified"},
        ],
        "aborted_proposals": [
            {
                "proposal_id": "prop-broken",
                "benchmark": "c99_fuse",
                "abort_reason": "Evaluator parity check failed with sanitizer crash",
                "question_id": "Q5",
            }
        ],
        "runs": [
            {
                "run_id": "run-1",
                "benchmark": "bench_a",
                "run_hash": "deadbeef1234",
                "design_type": "ablation",
                "variant_class": "ablation",
                "provenance_kind": "live",
                "parity_ok": True,
                "metrics": {},
                "dials": {},
                "research_meta": {},
            },
            {
                "run_id": "run-2-dup",
                "benchmark": "bench_a",
                "run_hash": "deadbeef1234",
                "design_type": "ablation",
                "variant_class": "ablation",
                "provenance_kind": "live",
                "parity_ok": True,
                "metrics": {},
                "dials": {},
                "research_meta": {},
            },
        ],
    }

    # Case 1: Only idle_reserved slice -> MUST NOT fire idle_capacity_with_queued_work.
    tel_reserved_only = {
        "available": True,
        "collected_at": "2026-12-30T19:59:00Z",
        "slices": [
            {"id": "gpu-0", "name": "Slice 0", "status": "idle_reserved", "utilization_pct": 0},
            {"id": "gpu-1", "name": "Slice 1", "status": "active", "utilization_pct": 88},
        ],
        "nodes": [],
        "workloads": [],
        "queued_jobs": [{"id": "job-q1", "name": "Queued Job"}],
    }
    exc_reserved = evaluate_exceptions(base_snapshot, tel_reserved_only, now_iso="2026-12-30T20:00:00Z")
    types_reserved = {e["type"] for e in exc_reserved}
    assert "idle_capacity_with_queued_work" not in types_reserved
    assert {
        "human_decision_required",
        "blocked_or_stalled",
        "broken_evaluator_or_unusable",
        "budget_overrun",
        "contradicted_finding",
        "undocumented_repeat",
    }.issubset(types_reserved)

    # Case 2: Genuine available slice + queued work -> MUST fire all 7 detectors.
    tel_with_available = {
        "available": True,
        "collected_at": "2026-12-30T19:59:00Z",
        "slices": [
            {"id": "gpu-0", "name": "Slice 0", "status": "idle_reserved", "utilization_pct": 0},
            {"id": "gpu-2", "name": "Slice 2", "status": "available", "utilization_pct": 0},
        ],
        "nodes": [],
        "workloads": [],
        "queued_jobs": [{"id": "job-q1", "name": "Queued Job"}],
    }
    merged = merge_telemetry_and_exceptions(
        base_snapshot, tel_with_available, now_iso="2026-12-30T20:00:00Z"
    )
    types_all = {e["type"] for e in merged["exceptions"]}
    assert types_all == {
        "human_decision_required",
        "blocked_or_stalled",
        "broken_evaluator_or_unusable",
        "budget_overrun",
        "contradicted_finding",
        "idle_capacity_with_queued_work",
        "undocumented_repeat",
    }
    assert merged["snapshot_sha256"] == canonical_payload_sha256(merged)
    human_exc = next(e for e in merged["exceptions"] if e["type"] == "human_decision_required")
    assert human_exc["options"] == ["Option A: Run Track X", "Option B: Pause Track X"]


def test_zero_material_change_accounting(tmp_path: Path) -> None:
    db = _create_fixture_db(tmp_path / "experiments.sqlite", version="v3")
    snap = compile_snapshot(
        repo_root=REPO_ROOT,
        doe_ledger_path=db,
        generated_at="2026-12-30T19:15:00Z",
    )
    run_events = [e for e in snap["change_events"] if e["category"] == "run_completed"]
    assert len(run_events) == 1
    assert run_events[0]["material_change"] is False
    assert snap["compute_summary"]["runs_without_material_change"] == 1


def test_nested_sanitization_changed_dials_and_telemetry(tmp_path: Path) -> None:
    db = _create_fixture_db(tmp_path / "experiments.sqlite", version="v4")
    # Inject nested internal URLs and host paths into run changed_dials_json & research_meta_json.
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        UPDATE runs
        SET changed_dials_json = ?, research_meta_json = ?
        WHERE run_id = ?
        """,
        (
            json.dumps(
                {
                    "base_url": {
                        "from": "http://secret-a.example.internal:9000/v1",
                        "to": "http://secret-b.example.internal:9000/v1",
                    },
                    "out_dir": {
                        "from": "/Users/private/run1/out",
                        "to": "/Users/private/run2/out",
                    },
                }
            ),
            json.dumps(
                {
                    "expected_learning": "Anchor baseline.",
                    "nested_artifact": "/Users/private/scratch/trace.log",
                    "endpoint": "http://secret-c.example.internal:8000/v1",
                }
            ),
            "run-lwe-glimmer-30b-d18a4bac",
        ),
    )
    conn.commit()
    conn.close()

    telemetry_path = tmp_path / "telemetry.json"
    telemetry_path.write_text(
        json.dumps(
            {
                "available": True,
                "collected_at": "2026-12-30T19:14:00Z",
                "slices": [],
                "nodes": [],
                "workloads": [
                    {
                        "id": "wl-1",
                        "name": "worker",
                        "endpoint": "http://secret-wl.example.internal:8080/v1",
                        "log_path": "/Users/private/logs/worker.log",
                    }
                ],
                "queued_jobs": [],
            }
        ),
        encoding="utf-8",
    )

    snap = compile_snapshot(
        repo_root=REPO_ROOT,
        doe_ledger_path=db,
        telemetry_path=telemetry_path,
        generated_at="2026-12-30T19:15:00Z",
        sanitize_paths=True,
    )
    blob = json.dumps(snap)
    assert "example.internal" not in blob
    assert "/Users/private" not in blob
    run_changed = snap["runs"][0]["changed_dials"]
    assert run_changed["base_url"]["from"] == "endpoint:cluster-internal"
    assert run_changed["base_url"]["to"] == "endpoint:cluster-internal"
    assert run_changed["out_dir"]["to"] == "artifact:out"
    assert snap["telemetry"]["workloads"][0]["endpoint"] == "endpoint:cluster-internal"
    assert snap["telemetry"]["workloads"][0]["log_path"] == "artifact:worker.log"


def test_placeholder_reconciles_to_completed_and_prevents_false_idle_alert(tmp_path: Path) -> None:
    db = _create_fixture_db(tmp_path / "experiments.sqlite", version="v4")
    # Transition prop-nanbeige-swarm12 from RUNNING -> RECORDED with a completed run row.
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE proposals SET status = 'RECORDED', closed_at = '2026-12-30T19:33:00Z' WHERE proposal_id = 'prop-nanbeige-swarm12'"
    )
    dials_12 = json.dumps(
        {
            "benchmark": "lwe_structured_recovery",
            "agent_count": 12,
            "context_window": 65536,
            "max_tokens": 16384,
            "wall_clock_s": 1800,
            "thinking_mode": "on",
        }
    )
    conn.execute(
        """
        INSERT INTO runs (
            run_id, proposal_id, track, benchmark, catalog_sha256, endpoint_url,
            git_sha, run_hash, parent_run_id, design_id, design_type, provenance_kind,
            dials_json, changed_factors_json, changed_axes_json, changed_dials_json,
            metrics_json, primary_metric_name, primary_score, total_tokens, wall_s,
            parity_ok, parity_report_sha256, verifier_ref, diagnosis, summary_file,
            summary_sha256, recorded_at, question_id, variant_class,
            secondary_parents_json, research_meta_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "run-lwe-nanbeige-3b-swarm12-done",
            "prop-nanbeige-swarm12",
            "lwe-nanbeige-3b",
            "lwe_structured_recovery",
            "cat-sha-1",
            "http://localhost:8080/v1",
            "d305fd9",
            "hash-nb-swarm12",
            "run-lwe-nanbeige-3b-2378f461",
            None,
            "ablation",
            "live",
            dials_12,
            json.dumps({"swarm_bundle": ["agent_count"]}),
            json.dumps({"swarm": ["agent_count"]}),
            json.dumps({"agent_count": {"from": 1, "to": 12}}),
            json.dumps({"solved_count": 0}),
            "score",
            0.0,
            6100000.0,
            1812.0,
            1,
            "par-sha-2",
            "judge/evaluator.py",
            "Swarm_12 completed at 0/200 confirming competence floor.",
            "/Users/dev/scratch/nanbeige-swarm12/summary.json",
            "sum-sha-2",
            "2026-12-30T19:33:00Z",
            "Q5",
            "ablation",
            "[]",
            "{}",
        ),
    )
    conn.commit()
    conn.close()

    tel_available_no_jobs = tmp_path / "tel.json"
    tel_available_no_jobs.write_text(
        json.dumps(
            {
                "available": True,
                "collected_at": "2026-12-30T19:34:00Z",
                "slices": [{"id": "gpu-0", "name": "Slice 0", "status": "available"}],
                "nodes": [],
                "workloads": [],
                "queued_jobs": [],
            }
        ),
        encoding="utf-8",
    )

    repo_copy = _make_queued_placeholder_repo(tmp_path)
    snap = compile_snapshot(
        repo_root=repo_copy,
        doe_ledger_path=db,
        telemetry_path=tel_available_no_jobs,
        generated_at="2026-12-30T19:35:00Z",
    )
    # Placeholder reconciled cleanly to completed; no duplicate node and no stale queued node!
    node = next(n for n in snap["nodes"] if n["id"] == "exp-lwe-nanbeige-3b-swarm12")
    assert node["status"] == "completed"
    assert node["doe_run_id"] == "run-lwe-nanbeige-3b-swarm12-done"
    assert not any(n["id"] == "run-lwe-nanbeige-3b-swarm12-done" for n in snap["nodes"])
    assert not any(n["status"] == "queued" for n in snap["nodes"])
    exc_types = {e["type"] for e in snap["exceptions"]}
    assert "idle_capacity_with_queued_work" not in exc_types


def test_wal_committed_update_changes_ledger_sha256(tmp_path: Path) -> None:
    db = _create_fixture_db(tmp_path / "wal_experiments.sqlite", version="v4")
    # Enable WAL mode and disable autocheckpoint so updates stay in -wal without altering main file.
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.commit()

    snap_before = compile_snapshot(
        repo_root=REPO_ROOT, doe_ledger_path=db, generated_at="2026-12-30T19:15:00Z"
    )
    main_file_before = hashlib.sha256(db.read_bytes()).hexdigest()

    # Commit a WAL-only update (main file stays untouched while -wal holds the new page).
    conn.execute(
        "UPDATE runs SET primary_score = 22.0 WHERE run_id = 'run-lwe-glimmer-30b-d18a4bac'"
    )
    conn.commit()
    main_file_after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert main_file_after == main_file_before

    snap_after = compile_snapshot(
        repo_root=REPO_ROOT, doe_ledger_path=db, generated_at="2026-12-30T19:15:00Z"
    )
    conn.close()

    assert snap_after["runs"][0]["primary_score"] == 22.0
    assert snap_after["sources"]["doe_ledger"]["sha256"] != snap_before["sources"]["doe_ledger"]["sha256"]
    assert snap_after["snapshot_sha256"] != snap_before["snapshot_sha256"]


def test_synthesized_live_edges_require_affirmative_preregistration(tmp_path: Path) -> None:
    db = _create_fixture_db(tmp_path / "experiments.sqlite", version="v4")
    conn = sqlite3.connect(str(db))
    dials = json.dumps({"benchmark": "lwe_structured_recovery", "context_window": 65536})
    for rid, pid, meta_json in (
        ("run-live-inferred", "prop-inferred", "{}"),
        ("run-live-malformed-str", "prop-mal-str", json.dumps({"preregistration_sha256": "unknown"})),
        ("run-live-malformed-int", "prop-mal-int", json.dumps({"preregistration_sha256": 123})),
        ("run-live-malformed-bool", "prop-mal-bool", json.dumps({"preregistered": "true"})),
        ("run-live-prereg", "prop-prereg", json.dumps({"preregistered": True})),
        ("run-live-prereg-sha", "prop-prereg-sha", json.dumps({"preregistration_sha256": "a" * 64})),
    ):
        conn.execute(
            """
            INSERT INTO proposals (
                proposal_id, track, benchmark, catalog_sha256, status, owner, fence_token,
                heartbeat_at, endpoint_url, git_sha, run_hash, parent_run_id, design_id,
                design_type, changed_factors_json, changed_axes_json, changed_dials_json,
                hypothesis, parent_diagnosis, parent_artifact, parent_artifact_sha256,
                override_reason, dials_json, started_at, closed_at, abort_reason,
                question_id, variant_class, secondary_parents_json, research_meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                "lwe-glimmer-30b",
                "lwe_structured_recovery",
                "cat-sha-1",
                "RECORDED",
                "scheduler",
                10,
                "2026-12-30T19:10:00Z",
                "http://localhost:8080/v1",
                "d305fd9",
                f"hash-{rid}",
                "run-lwe-glimmer-30b-d18a4bac",
                None,
                "ablation",
                json.dumps({"temperature": ["temperature"]}),
                json.dumps({"decoding": ["temperature"]}),
                json.dumps({"temperature": {"from": 0.6, "to": 0.7}}),
                "Test temperature sensitivity.",
                "Parent baseline established.",
                "",
                "",
                "",
                dials,
                "2026-12-30T19:00:00Z",
                "2026-12-30T19:10:00Z",
                None,
                "Q5",
                "parameter_sensitivity",
                "[]",
                meta_json,
            ),
        )
        conn.execute(
            """
            INSERT INTO runs (
                run_id, proposal_id, track, benchmark, catalog_sha256, endpoint_url,
                git_sha, run_hash, parent_run_id, design_id, design_type, provenance_kind,
                dials_json, changed_factors_json, changed_axes_json, changed_dials_json,
                metrics_json, primary_metric_name, primary_score, total_tokens, wall_s,
                parity_ok, parity_report_sha256, verifier_ref, diagnosis, summary_file,
                summary_sha256, recorded_at, question_id, variant_class,
                secondary_parents_json, research_meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rid,
                pid,
                "lwe-glimmer-30b",
                "lwe_structured_recovery",
                "cat-sha-1",
                "http://localhost:8080/v1",
                "d305fd9",
                f"hash-{rid}",
                "run-lwe-glimmer-30b-d18a4bac",
                None,
                "ablation",
                "live",
                dials,
                json.dumps({"temperature": ["temperature"]}),
                json.dumps({"decoding": ["temperature"]}),
                json.dumps({"temperature": {"from": 0.6, "to": 0.7}}),
                "{}",
                "score",
                22.0,
                500000.0,
                900.0,
                1,
                "par-sha-1",
                "judge/evaluator.py",
                "Completed sensitivity run.",
                "",
                "sum-sha-x",
                "2026-12-30T19:10:00Z",
                "Q5",
                "parameter_sensitivity",
                "[]",
                meta_json,
            ),
        )
    conn.commit()
    conn.close()

    snap = compile_snapshot(
        repo_root=REPO_ROOT, doe_ledger_path=db, generated_at="2026-12-30T19:15:00Z"
    )
    edge_inferred = next(e for e in snap["edges"] if e["target"] == "run-live-inferred")
    edge_prereg = next(e for e in snap["edges"] if e["target"] == "run-live-prereg")
    edge_prereg_sha = next(e for e in snap["edges"] if e["target"] == "run-live-prereg-sha")
    node_inferred = next(n for n in snap["nodes"] if n["id"] == "run-live-inferred")
    node_prereg = next(n for n in snap["nodes"] if n["id"] == "run-live-prereg")
    node_prereg_sha = next(n for n in snap["nodes"] if n["id"] == "run-live-prereg-sha")

    assert edge_inferred["provenance_status"] == "inferred"
    assert node_inferred["provenance_status"] == "inferred"
    for bad_rid in ("run-live-malformed-str", "run-live-malformed-int", "run-live-malformed-bool"):
        assert next(e for e in snap["edges"] if e["target"] == bad_rid)["provenance_status"] == "inferred"
        assert next(n for n in snap["nodes"] if n["id"] == bad_rid)["provenance_status"] == "inferred"
    assert edge_prereg["provenance_status"] == "preregistered"
    assert node_prereg["provenance_status"] == "preregistered"
    assert edge_prereg_sha["provenance_status"] == "preregistered"
    assert node_prereg_sha["provenance_status"] == "preregistered"


def test_prior_art_and_branch_recommendation_validation() -> None:
    manifest_path = REPO_ROOT / "docs" / "research" / "lineage.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert validate_lineage_manifest(manifest) == []

    q_by_id = {q["id"]: q for q in manifest["questions"]}
    for qid in ("Q1", "Q2", "Q3", "Q4", "Q5", "CHARTER_A", "CHARTER_B"):
        q = q_by_id[qid]
        assert q.get("research_classification") in {
            "replication",
            "engineering_validation",
            "extension",
            "potentially_novel",
            "redundant",
        }
        assert q.get("branch_recommendation") in {"continue", "consolidate", "defer", "retire"}
        assert isinstance(q.get("prior_art"), list) and len(q["prior_art"]) >= 1
        assert isinstance(q.get("differentiation"), str) and q["differentiation"].strip()
        assert isinstance(q.get("recommendation_rationale"), str) and q["recommendation_rationale"].strip()

    snap = compile_snapshot(repo_root=REPO_ROOT, generated_at="2026-12-30T20:20:00Z")
    snap_q4 = next(q for q in snap["questions"] if q["id"] == "Q4")
    assert snap_q4["branch_recommendation"] == "continue"
    assert any("2610.32046" in p["ref"] for p in snap_q4["prior_art"])

    bad_class = json.loads(json.dumps(manifest))
    bad_class["questions"][0]["research_classification"] = "speculative"
    assert any("research_classification" in e for e in validate_lineage_manifest(bad_class))

    bad_rec = json.loads(json.dumps(manifest))
    bad_rec["questions"][0]["branch_recommendation"] = "maybe"
    assert any("branch_recommendation" in e for e in validate_lineage_manifest(bad_rec))

    bad_pa = json.loads(json.dumps(manifest))
    bad_pa["questions"][0]["prior_art"] = [{"citation": "Only title"}]
    assert any("prior_art[0]" in e for e in validate_lineage_manifest(bad_pa))

    for bad_val in (["replication"], {"k": "v"}, 123):
        bad_rc_type = json.loads(json.dumps(manifest))
        bad_rc_type["questions"][0]["research_classification"] = bad_val
        assert any("research_classification" in e for e in validate_lineage_manifest(bad_rc_type))
        bad_br_type = json.loads(json.dumps(manifest))
        bad_br_type["questions"][0]["branch_recommendation"] = bad_val
        assert any("branch_recommendation" in e for e in validate_lineage_manifest(bad_br_type))
