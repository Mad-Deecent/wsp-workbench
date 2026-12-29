#!/usr/bin/env python3
"""Offline unit tests for M4.2 state-aligned (B) vs. telemetry-placebo (P) replication."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_placebo_replication import (  # noqa: E402
    PLACEBO_SOURCE_BLOCKS,
    build_balanced_schedule,
    canonical_config_sha256,
    compute_attempt_seed,
    delete_tracked_staging_repos,
    exact_paired_sign_flip_p,
    extract_placebo_bank,
    finalize_block_repos,
    propose_telemetry_guided_mutation,
    select_tick_window_stats,
    starting_recipe_dict,
    validate_prereg_file,
    worker_can_dispatch,
)


def _write_synthetic_m3_campaign(m3_dir: Path) -> Path:
    import json

    m3_dir.mkdir(parents=True, exist_ok=True)
    for idx, bid in enumerate(PLACEBO_SOURCE_BLOCKS):
        (m3_dir / f"block_{bid}_summary.json").write_text(
            json.dumps({"parent_score": 0.37}), encoding="utf-8"
        )
        # Mix truncation, error, stagnation, and healthy events across blocks.
        if idx % 3 == 0:
            rows = [{"t_s": 100.0 + i * 20.0, "fin": "length", "best_score": 0.40, "improved": False} for i in range(10)]
        elif idx % 3 == 1:
            rows = [{"t_s": 100.0 + i * 20.0, "fin": "tool_calls", "failed": True, "best_score": 0.40, "improved": False} for i in range(10)]
        else:
            rows = [{"t_s": 100.0 + i * 20.0, "fin": "tool_calls", "failed": False, "best_score": 0.65, "improved": True} for i in range(10)]
        (m3_dir / f"block_{bid}_events.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
    return m3_dir


def test_placebo_bank_schema_and_variety(tmp_path: Path) -> None:
    m3_dir = _write_synthetic_m3_campaign(tmp_path / "campaign")
    bank = extract_placebo_bank(m3_dir)
    assert set(bank["sources"].keys()) == set(PLACEBO_SOURCE_BLOCKS)
    branches = set()
    for bid, ticks in bank["sources"].items():
        assert len(ticks) == 4
        for idx, tk in enumerate(ticks):
            assert tk["tick_idx"] == idx
            ws = tk["window_stats"]
            assert {"window_n", "truncation_rate", "error_rate", "stagnant", "gmm_outlier", "best_score", "score_delta"} <= set(ws.keys())
            assert 0.0 <= ws["truncation_rate"] <= 1.0
            assert 0.0 <= ws["error_rate"] <= 1.0
            if ws["truncation_rate"] >= 0.15:
                branches.add("trunc")
            elif ws["error_rate"] >= 0.35:
                branches.add("err")
            elif ws["stagnant"]:
                branches.add("stag")
            else:
                branches.add("hlth")
    assert len(branches) >= 2, f"Expected diverse placebo branches, got {branches}"


def test_balanced_schedule_no_cyclic_carryover() -> None:
    sched, pmap = build_balanced_schedule(order_seed=202612292, n_pairs=6)
    assert len(sched) == 12
    assert len(set(pmap.values())) == 6
    assert set(pmap.values()) == set(PLACEBO_SOURCE_BLOCKS)
    # Zero B-arm source-policy contamination
    assert all(not src.startswith("B") for src in pmap.values())

    pair_orders = {}
    by_pair: dict[int, list[dict]] = {}
    for row in sched:
        pair_orders[row["pair_idx"]] = row["pair_order"]
        by_pair.setdefault(row["pair_idx"], []).append(row)
    assert set(pair_orders.values()) <= {"BP", "PB"}

    # Each pair's two blocks must be consecutive and contain both arms
    for pid, rows in by_pair.items():
        assert {r["arm"] for r in rows} == {"aligned_telemetry", "placebo_telemetry"}
        assert {r["within_pair_pos"] for r in rows} == {0, 1}
        assert rows[0]["placebo_source"] == rows[1]["placebo_source"] == pmap[str(pid)]

    # Deterministic repeatability
    sched2, pmap2 = build_balanced_schedule(order_seed=202612292, n_pairs=6)
    assert sched == sched2 and pmap == pmap2


def test_aligned_vs_placebo_share_same_proposer(tmp_path: Path) -> None:
    m3_dir = _write_synthetic_m3_campaign(tmp_path / "campaign")
    bank = extract_placebo_bank(m3_dir)
    live = {"window_n": 15, "truncation_rate": 0.0, "error_rate": 0.0, "stagnant": False, "gmm_outlier": False, "best_score": 0.6, "score_delta": 0.23}
    s_b, src_b = select_tick_window_stats("aligned_telemetry", live, bank, "A1", 0)
    s_p, src_p = select_tick_window_stats("placebo_telemetry", live, bank, "A1", 0)
    assert src_b == "live_aligned" and s_b == live
    assert src_p == "placebo:A1" and s_p == bank["sources"]["A1"][0]["window_stats"]
    assert s_p != s_b

    base = starting_recipe_dict()
    _, prov_b = propose_telemetry_guided_mutation(base, s_b, 0)
    _, prov_p = propose_telemetry_guided_mutation(base, s_p, 0)
    assert prov_b["policy_name"] == prov_p["policy_name"] == "bounded_telemetry_v1"

    with pytest.raises(ValueError):
        select_tick_window_stats("unknown", live, bank, "A1", 0)


def test_exact_paired_sign_flip_p() -> None:
    # All 6 positive -> only 2 of 64 flips have |mean| >= obs_abs
    res_all_pos = exact_paired_sign_flip_p([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert res_all_pos["total_flips"] == 64
    assert res_all_pos["extreme_count"] == 2
    assert abs(res_all_pos["exact_p"] - (2.0 / 64.0)) < 1e-6
    assert abs(res_all_pos["conservative_p_plus1"] - (3.0 / 65.0)) < 1e-6
    assert res_all_pos["conservative_p_plus1"] > 0.0

    # Symmetric zero mean -> p = 1.0
    res_sym = exact_paired_sign_flip_p([0.1, -0.1, 0.2, -0.2, 0.05, -0.05])
    assert res_sym["exact_p"] == 1.0


def test_delete_tracked_staging_repos_scoped_and_surfaces_errors() -> None:
    calls: list[str] = []

    def _fake_delete(repo_id: str) -> bool:
        calls.append(repo_id)
        if repo_id.endswith("fail"):
            return False
        if repo_id.endswith("boom"):
            raise RuntimeError("network down")
        return True

    deleted, errors = delete_tracked_staging_repos(
        {"org/run1-ok", "org/run1-fail", "org/run1-boom"},
        delete_fn=_fake_delete,
    )
    assert calls == ["org/run1-boom", "org/run1-fail", "org/run1-ok"]
    assert deleted == ["org/run1-ok"]
    assert errors["org/run1-fail"] == "delete_returned_false"
    assert "RuntimeError: network down" in errors["org/run1-boom"]


def test_canonical_config_sha256_detects_drift() -> None:
    cfg1 = {"block_wall_s": 1800, "pair_base_seeds": [1, 2], "frozen_at": "2026-01-01T00:00:00Z"}
    cfg2 = {"block_wall_s": 1800, "pair_base_seeds": [1, 2], "frozen_at": "2026-12-29T00:00:00Z"}
    cfg3 = {"block_wall_s": 900, "pair_base_seeds": [1, 2], "frozen_at": "2026-12-29T00:00:00Z"}
    assert canonical_config_sha256(cfg1) == canonical_config_sha256(cfg2)
    assert canonical_config_sha256(cfg1) != canonical_config_sha256(cfg3)


def test_attempt_seed_worker_independent() -> None:
    assert compute_attempt_seed(41000, 1) == compute_attempt_seed(41000, 1)
    assert compute_attempt_seed(41000, 1) != compute_attempt_seed(41000, 2)


def test_finalize_block_repos_retains_active_on_failed_rollback() -> None:
    deleted_calls: list[str] = []

    def _fail_reset(_uri: str) -> None:
        raise RuntimeError("proxy unavailable")

    def _fake_delete(repo_id: str) -> bool:
        deleted_calls.append(repo_id)
        return True

    ok, deleted, errors, err_msg = finalize_block_repos(
        current_uri="hf://org/wsp-stage-ext-e4-active",
        starting_uri="hf://org/base",
        staging_prefix="org/wsp-stage-ext-e4-",
        tracked_repos={"org/wsp-stage-ext-e4-active", "org/wsp-stage-ext-e4-old"},
        reset_fn=_fail_reset,
        delete_fn=_fake_delete,
    )
    assert ok is False
    assert "proxy unavailable" in err_msg
    assert "org/wsp-stage-ext-e4-active" not in deleted_calls
    assert deleted == ["org/wsp-stage-ext-e4-old"]
    assert errors["org/wsp-stage-ext-e4-active"] == "retained_active_rollback_unconfirmed"


def test_config_sha256_covers_input_hashes() -> None:
    base = {
        "task_name": "circle_packing",
        "initial_program_sha256": "aaa",
        "evaluator_sha256": "bbb",
        "placebo_bank_sha256": "ccc",
        "stock_baseline_score": 0.371827,
    }
    h0 = canonical_config_sha256(base)
    for k in ("initial_program_sha256", "evaluator_sha256", "placebo_bank_sha256", "stock_baseline_score"):
        mut = dict(base)
        mut[k] = "changed" if k != "stock_baseline_score" else 0.50
        assert canonical_config_sha256(mut) != h0, f"Hash ignored {k}"


def test_validate_prereg_file_rejects_tampered_stored_hash(tmp_path: Path) -> None:
    import json

    orig = {"task_name": "circle_packing", "block_wall_s": 1800, "initial_program_sha256": "aaa"}
    orig_sha = canonical_config_sha256(orig)
    tampered = dict(orig, block_wall_s=900, config_sha256=orig_sha)
    p = tmp_path / "prereg_e4.json"
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid"):
        validate_prereg_file(p, orig)

    # Also test genuine mismatch (valid hash on disk != expected)
    other = dict(orig, block_wall_s=900)
    other["config_sha256"] = canonical_config_sha256(other)
    p.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        validate_prereg_file(p, orig)


def test_abort_event_stops_paused_workers() -> None:
    import threading

    pause_event = threading.Event()
    abort_event = threading.Event()
    dispatched = 0
    started = threading.Event()

    def _worker() -> None:
        nonlocal dispatched
        started.set()
        while not abort_event.is_set():
            if not pause_event.wait(timeout=0.05):
                continue
            if not worker_can_dispatch(False, pause_event, abort_event):
                break
            dispatched += 1

    t = threading.Thread(target=_worker)
    t.start()
    assert started.wait(timeout=1.0)
    # Simulate failed rollback: abort BEFORE resuming workers.
    abort_event.set()
    pause_event.set()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert dispatched == 0
