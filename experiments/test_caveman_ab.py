#!/usr/bin/env python3
"""Offline unit tests for Track 3A Caveman CoT Compression A/B."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_caveman_ab as cab  # noqa: E402


def test_schedule_reproducible_and_balanced_pairs() -> None:
    s1 = cab.build_schedule(order_seed=202612305, n_pairs=3)
    s2 = cab.build_schedule(order_seed=202612305, n_pairs=3)
    assert s1 == s2
    assert len(s1) == 6
    by_pair: dict[int, list[str]] = {}
    for row in s1:
        by_pair.setdefault(row["pair_idx"], []).append(row["arm"])
    for pid, arms in by_pair.items():
        assert sorted(arms) == ["caveman", "standard"], f"pair {pid} malformed: {arms}"
        pair_rows = [r for r in s1 if r["pair_idx"] == pid]
        assert pair_rows[0]["base_seed"] == pair_rows[1]["base_seed"]


def test_single_variable_prompt_diff() -> None:
    s_prompt = cab.build_system_prompt("standard")
    v_prompt = cab.build_system_prompt("caveman")
    assert v_prompt.startswith(s_prompt)
    assert v_prompt[len(s_prompt) :] == cab.CAVEMAN_SUFFIX
    assert "caveman style" in cab.CAVEMAN_SUFFIX


def test_summarize_block_events_metrics() -> None:
    events = [
        {"t_s": 10.0, "ctok": 200, "llm_s": 5.0, "fin": "tool_calls", "is_valid_sub": True, "failed": False, "score": 0.50},
        {"t_s": 30.0, "ctok": 100, "llm_s": 3.0, "fin": "tool_calls", "is_valid_sub": True, "failed": True, "score": 0.0},
        {"t_s": 60.0, "ctok": 300, "llm_s": 7.0, "fin": "tool_calls", "is_valid_sub": True, "failed": False, "score": 0.80},
        {"t_s": 70.0, "ctok": 8192, "llm_s": 90.0, "fin": "length", "is_valid_sub": False, "tool_error": "no tool"},
        {"t_s": 80.0, "ctok": 0, "llm_s": 1.0, "fin": "error", "is_valid_sub": False, "http_error": "500"},
    ]
    out = cab.summarize_block_events(events, parent_score=0.40, wall_budget_s=100.0, threshold_score=0.75)
    assert out["total_calls"] == 5
    assert out["valid_subs"] == 3
    assert out["eval_failures"] == 1
    assert out["truncations"] == 1
    assert out["http_errors"] == 1
    assert out["tool_errors"] == 1
    assert out["best_score"] == 0.80
    assert out["median_ctok"] == 250.0
    assert out["median_llm_s"] == 6.0
    assert out["time_to_0_75"] == 60.0
    assert out["auc_norm"] > 0.0


def test_exact_paired_sign_flip_p() -> None:
    res = cab.exact_paired_sign_flip_p([1.0, 2.0, 3.0])
    assert res["total_flips"] == 8
    assert res["extreme_count"] == 2
    assert res["exact_p"] == 0.25
    assert res["conservative_p_plus1"] == round(3 / 9, 6)


def test_config_sha256_and_worker_independent_seed() -> None:
    c1 = {"block_wall_s": 1800, "max_tokens": 8192, "frozen_at": "a"}
    c2 = {"block_wall_s": 1800, "max_tokens": 8192, "frozen_at": "b"}
    c3 = {"block_wall_s": 900, "max_tokens": 8192, "frozen_at": "b"}
    assert cab.canonical_config_sha256(c1) == cab.canonical_config_sha256(c2)
    assert cab.canonical_config_sha256(c1) != cab.canonical_config_sha256(c3)
    assert cab.compute_attempt_seed(311000, 4) == cab.compute_attempt_seed(311000, 4)
    assert cab.compute_attempt_seed(311000, 4) != cab.compute_attempt_seed(311000, 5)


def test_config_sha256_covers_input_content_hashes() -> None:
    base = {
        "task_name": "circle_packing",
        "initial_program_sha256": "aaa",
        "evaluator_sha256": "bbb",
        "standard_prompt_sha256": "ccc",
        "stock_baseline_score": 0.371827,
    }
    h0 = cab.canonical_config_sha256(base)
    for k in ("initial_program_sha256", "evaluator_sha256", "standard_prompt_sha256", "stock_baseline_score"):
        mut = dict(base)
        mut[k] = "changed" if k != "stock_baseline_score" else 0.50
        assert cab.canonical_config_sha256(mut) != h0, f"Hash ignored {k}"
