#!/usr/bin/env python3
"""Offline unit tests for run_bff_swarm.py two-pass promotion gate."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_bff_swarm import evaluate_two_pass_promotion, summarize_two_pass_outcome  # noqa: E402


def test_failed_confirmation_blocks_promotion() -> None:
    first_ok = SimpleNamespace(eval_failed=False, correctness_passed=True, raw_score=44.5)
    confirm_fail = SimpleNamespace(eval_failed=True, correctness_passed=False, raw_score=0.0)
    promoted, score, reason = evaluate_two_pass_promotion(first_ok, confirm_fail, current_best=40.5)
    assert promoted is False
    assert score is None
    assert reason == "confirm_eval_failed"

    confirm_bad_corr = SimpleNamespace(eval_failed=False, correctness_passed=False, raw_score=45.0)
    promoted2, score2, reason2 = evaluate_two_pass_promotion(first_ok, confirm_bad_corr, current_best=40.5)
    assert promoted2 is False
    assert score2 is None
    assert reason2 == "confirm_eval_failed"


def test_two_pass_promotion_succeeds_only_when_both_pass() -> None:
    first_ok = SimpleNamespace(eval_failed=False, correctness_passed=True, raw_score=44.0)
    confirm_ok = SimpleNamespace(eval_failed=False, correctness_passed=True, raw_score=44.4)
    promoted, score, reason = evaluate_two_pass_promotion(first_ok, confirm_ok, current_best=40.5)
    assert promoted is True
    assert score == 44.2
    assert reason == "promoted"

    # Low gain does not promote
    promoted_low, score_low, reason_low = evaluate_two_pass_promotion(first_ok, confirm_ok, current_best=44.18)
    assert promoted_low is False
    assert score_low == 44.2
    assert reason_low == "insufficient_gain"


def test_summarize_two_pass_outcome_missing_and_ranking() -> None:
    first_ok = SimpleNamespace(eval_failed=False, correctness_passed=True, raw_score=44.6)

    # Missing confirmation never crashes and excludes candidate from archive.
    promoted, rank, reason, eligible, cdict = summarize_two_pass_outcome(first_ok, None, current_best=40.5)
    assert promoted is False
    assert rank is None
    assert reason == "confirm_missing"
    assert eligible is False
    assert cdict is None

    # Failed confirmation excludes candidate from archive.
    confirm_fail = SimpleNamespace(eval_failed=True, correctness_passed=False, raw_score=0.0)
    promoted_f, rank_f, reason_f, eligible_f, cdict_f = summarize_two_pass_outcome(first_ok, confirm_fail, current_best=40.5)
    assert promoted_f is False
    assert rank_f is None
    assert reason_f == "confirm_eval_failed"
    assert eligible_f is False
    assert cdict_f == {"raw_score": 0.0, "correctness_passed": False, "eval_failed": True}

    # Insufficient gain keeps candidate eligible but ranks strictly by two-pass mean (44.1), NOT first score (44.6).
    confirm_ok = SimpleNamespace(eval_failed=False, correctness_passed=True, raw_score=43.6)
    promoted_l, rank_l, reason_l, eligible_l, cdict_l = summarize_two_pass_outcome(first_ok, confirm_ok, current_best=44.08)
    assert promoted_l is False
    assert eligible_l is True
    assert reason_l == "insufficient_gain"
    assert abs((rank_l or 0.0) - 44.1) < 1e-9
    assert cdict_l is not None and cdict_l["raw_score"] == 43.6
