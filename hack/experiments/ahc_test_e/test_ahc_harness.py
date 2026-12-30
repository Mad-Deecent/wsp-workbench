"""Offline unit, parity, and Phase 0 gate tests for the Test E AHC harness."""

from __future__ import annotations

import json
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_phase0 import evaluate_phase0_gate, extract_python_code, run_phase0  # noqa: E402
from scorers import (  # noqa: E402
    STRONG_SOLVER_SOURCES,
    TRIVIAL_SOLVER_SOURCES,
    compute_catalog_sha256,
    evaluate_program_isolated,
    run_parity_check,
    score_ahc044,
    score_ahc071,
    score_ahc073,
)


def _synth_ahc044(seed: int, n: int = 100, total_weeks: int = 50000) -> str:
    """Fast deterministic AHC044 input (scaled L for brisk offline pytest)."""
    rng = random.Random(seed)
    weights = [rng.randint(1, 1000) for _ in range(n)]
    total_w = sum(weights)
    targets = [int(w * total_weeks / total_w) for w in weights]
    targets[-1] += total_weeks - sum(targets)
    return f"{n} {total_weeks}\n" + " ".join(str(x) for x in targets) + "\n"


def _synth_ahc071(seed: int, w: int = 60, h: int = 40, k: int = 120) -> str:
    rng = random.Random(seed)
    costs = [5, rng.randint(5, 10), rng.randint(9, 14), rng.randint(13, 18), rng.randint(17, 22)]
    holes: set[tuple[int, int]] = set()
    while len(holes) < k:
        holes.add((rng.randrange(w), rng.randrange(h)))
    lines = [f"{w} {h} {k}", " ".join(str(c) for c in costs)]
    lines.extend(f"{x} {y}" for x, y in sorted(holes))
    return "\n".join(lines) + "\n"


def _synth_ahc073(seed: int, n: int = 128, m: int = 30, k: int = 3) -> str:
    rng = random.Random(seed)
    pts: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(pts) < m + 1:
        p = (rng.randrange(n), rng.randrange(n))
        if p not in seen:
            seen.add(p)
            pts.append(p)
    t_lim = sum(abs(pts[i + 1][0] - pts[i][0]) + abs(pts[i + 1][1] - pts[i][1]) for i in range(m))
    lines = [f"{n} {m} {k} {t_lim}", f"{pts[0][0]} {pts[0][1]}"]
    lines.extend(f"{r} {c}" for r, c in pts[1:])
    return "\n".join(lines) + "\n"


def _synth_split(task_id: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]], str]:
    gen = {"ahc044": _synth_ahc044, "ahc071": _synth_ahc071, "ahc073": _synth_ahc073}[task_id]
    pub = [(s, gen(s)) for s in (0, 1)]
    ho = [(s, gen(s)) for s in (10, 11)]
    cat_sha = compute_catalog_sha256(
        task_id,
        {s: txt.encode("utf-8") for s, txt in (*pub, *ho)},
        public_seeds=(0, 1),
        held_out_seeds=(10, 11),
    )
    return pub, ho, cat_sha


# ---------------------------------------------------------------------------
# 1. Exact official scoring rules & edge cases
# ---------------------------------------------------------------------------


def test_ahc044_scorer_exact_simulation_and_rejections() -> None:
    inp = "3 6\n2 2 2\n"
    # Cycle 0 -> 1 -> 2 -> 0: visits are [0,1,2,0,1,2] => counts = [2,2,2], err=0, score=2*6=12
    ok = score_ahc044(inp, "1 1\n2 2\n0 0\n")
    assert ok.valid is True
    assert ok.score == 12

    # Odd/even branching: 0 goes to 1 (odd) and 2 (even), 1->0, 2->0:
    # week1:0(c0=1->1), week2:1(c1=1->0), week3:0(c0=2->2), week4:2(c2=1->0),
    # week5:0(c0=3->1), week6:1(c1=2->0) => counts=[3,2,1], err=|3-2|+|2-2|+|1-2|=2, score=10
    branch = score_ahc044(inp, "1 2\n0 0\n0 0\n")
    assert branch.valid is True
    assert branch.score == 10

    assert score_ahc044(inp, "1 1\n2 2\n").valid is False  # too few lines
    assert score_ahc044(inp, "3 0\n0 0\n0 0\n").valid is False  # out of range
    assert score_ahc044(inp, "1 +1\n2 2\n0 0\n").valid is False  # invalid sign


def test_ahc071_scorer_constraints_and_last_solution_wins() -> None:
    inp = "5 3 2\n5 7 11 15 19\n1 0\n1 1\n"
    # Valid: width-3 brick at (0,0) covers (0..2,0), width-1 brick at (1,1) supported by (1,0)
    # Cost = 7 + 5 = 12, score = 5*3*5 - 12 + 1 = 64
    ok = score_ahc071(inp, "2\n0 0 3\n1 1 1\n")
    assert ok.valid is True
    assert ok.score == 64

    # Multiple solutions: first is invalid (uncovered), last is valid -> last wins per official lib.rs
    multi = score_ahc071(inp, "0\n2\n0 0 3\n1 1 1\n")
    assert multi.valid is True
    assert multi.score == 64

    # Missing central support (brick at (1,1) has center (1,0) uncovered even though (0,0) covered)
    nosup = score_ahc071(inp, "2\n0 0 1\n1 1 1\n")
    assert nosup.valid is False
    assert "support" in nosup.error.lower()

    # Overlapping bricks
    ov = score_ahc071(inp, "2\n0 0 3\n2 0 3\n")
    assert ov.valid is False
    assert "overlap" in ov.error.lower()

    # Even width rejected
    even = score_ahc071(inp, "1\n0 0 2\n")
    assert even.valid is False


def test_ahc073_scorer_teleport_and_partial_visit_rules() -> None:
    # 10x10 grid, M=2 goals, K=2 circles, T=10
    # Start (2,2), g0=(6,2), g1=(6,4) -> Manhattan T = 4 + 2 = 6
    inp = "10 2 2 6\n2 2\n6 2\n6 4\n"
    # Place circle at (4,2) and (0,0): J 4 2 from (2,2) -> (6,2) [g0 visited!], circle moves to (2,2).
    # Then R, R -> (6,4) [g1 visited!]. Total actions A=3. Score = 2 + 6 - 3 + 1 = 6.
    ok = score_ahc073(inp, "4 2\n0 0\nJ 4 2\nR\nR\n")
    assert ok.valid is True
    assert ok.score == 6

    # Partial visit (only g0 reached) -> score = V + 1 = 2
    partial = score_ahc073(inp, "4 2\n0 0\nJ 4 2\n")
    assert partial.valid is True
    assert partial.score == 2

    # Reusing already-moved circle at (4,2) fails
    reused = score_ahc073(inp, "4 2\n0 0\nJ 4 2\nJ 4 2\n")
    assert reused.valid is False
    assert "no magic circle" in reused.error.lower()

    # Too many operations (> T=6) fails
    too_many = score_ahc073(inp, "4 2\n0 0\nR\nL\nR\nL\nR\nL\nR\n")
    assert too_many.valid is False


# ---------------------------------------------------------------------------
# 2. Isolated subprocess parity verification (valid/trivial/strong/invalid)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_id", ["ahc044", "ahc071", "ahc073"])
def test_parity_check_all_tasks_offline(task_id: str) -> None:
    pub, ho, cat_sha = _synth_split(task_id)
    report = run_parity_check(
        task_id,
        public_inputs=pub,
        held_out_inputs=ho,
        catalog_sha256=cat_sha,
        timeout_s=3.0,
        invalid_timeout_s=0.25,
        git_sha="deadbeef",
    )
    # Match exact doe-experiment-ledger Gate 5 schema requirements
    assert report["passed"] is True
    assert report["invalid_fixtures_rejected"] is True
    assert report["verifier_ref"] == f"hack/experiments/ahc_test_e/scorers.py@deadbeef:{task_id}"
    assert report["catalog_sha256"] == cat_sha
    assert report["infra_error_count"] == 0
    assert report["strong_ref_public"] > report["trivial_ref_public"]
    assert report["strong_ref_held_out"] > report["trivial_ref_held_out"]
    assert report["invalid_fixture_results"]["syntax_error"]["rejected"] is True
    assert report["invalid_fixture_results"]["timeout"]["rejected"] is True
    assert report["invalid_fixture_results"]["runtime_error"]["rejected"] is True


def test_isolated_grading_does_not_leak_modules_or_cwd(tmp_path: Path) -> None:
    pub, _, _ = _synth_split("ahc071")
    code = (
        "import os, sys\n"
        "assert 'scorers' not in sys.modules\n"
        + TRIVIAL_SOLVER_SOURCES["ahc071"]
    )
    res = evaluate_program_isolated("ahc071", code, [pub[0]], timeout_s=2.0)
    assert res.valid is True
    assert res.infra_error is False
    assert res.mean_score > 0


# ---------------------------------------------------------------------------
# 3. Phase 0 Qualification Gate math & code extraction
# ---------------------------------------------------------------------------


def test_phase0_gate_math_exact_boundaries() -> None:
    # trivial=100, strong=1000 => span=900
    # 4/5 valid, 2/5 beat trivial, 1 invalid scored as 0 => sorted [0, 90, 95, 400, 500] => median=95
    # remaining_gap = (1000 - 95) / 900 = 1.0055 >= 0.20 => PASS
    runs_pass = [
        {"held_out_valid": False, "held_out_score": 999.0, "infra_error_count": 0, "total_evals": 3},
        {"held_out_valid": True, "held_out_score": 90.0, "infra_error_count": 0, "total_evals": 3},
        {"held_out_valid": True, "held_out_score": 95.0, "infra_error_count": 0, "total_evals": 3},
        {"held_out_valid": True, "held_out_score": 400.0, "infra_error_count": 0, "total_evals": 3},
        {"held_out_valid": True, "held_out_score": 500.0, "infra_error_count": 0, "total_evals": 3},
    ]
    g = evaluate_phase0_gate(runs_pass, trivial_ref=100.0, strong_ref=1000.0)
    assert g["qualified"] is True
    assert g["valid_runs"] == 4
    assert g["beat_trivial_runs"] == 2
    assert g["held_out_scores_with_zero_for_invalid"][0] == 0.0
    assert g["median_best"] == 95.0

    # Fail on valid_runs (3/5 < 4/5)
    runs_low_valid = [
        {"held_out_valid": False, "held_out_score": 0.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": False, "held_out_score": 0.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 300.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 400.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 500.0, "infra_error_count": 0, "total_evals": 2},
    ]
    g2 = evaluate_phase0_gate(runs_low_valid, trivial_ref=100.0, strong_ref=1000.0)
    assert g2["valid_runs_pass"] is False
    assert g2["qualified"] is False

    # Fail on beat_trivial (only 1 strictly beats trivial; tie does NOT count!)
    runs_tie = [
        {"held_out_valid": True, "held_out_score": 100.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 100.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 100.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 100.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 500.0, "infra_error_count": 0, "total_evals": 2},
    ]
    g3 = evaluate_phase0_gate(runs_tie, trivial_ref=100.0, strong_ref=1000.0)
    assert g3["beat_trivial_runs"] == 1
    assert g3["beat_trivial_pass"] is False
    assert g3["qualified"] is False

    # Fail on remaining_gap < 0.20 (median=850 => gap = 150/900 = 0.1667 < 0.20)
    runs_saturated = [
        {"held_out_valid": True, "held_out_score": 850.0, "infra_error_count": 0, "total_evals": 2}
        for _ in range(5)
    ]
    g4 = evaluate_phase0_gate(runs_saturated, trivial_ref=100.0, strong_ref=1000.0)
    assert g4["remaining_gap_pass"] is False
    assert g4["qualified"] is False

    # Fail on infra error
    runs_infra = [dict(r) for r in runs_pass]
    runs_infra[1]["infra_error_count"] = 1
    g5 = evaluate_phase0_gate(runs_infra, trivial_ref=100.0, strong_ref=1000.0)
    assert g5["infra_errors_pass"] is False
    assert g5["qualified"] is False

    # Invalid reference ordering raises
    with pytest.raises(ValueError, match="strong_ref"):
        evaluate_phase0_gate(runs_pass, trivial_ref=500.0, strong_ref=500.0)


def test_extract_python_code_ignores_think_blocks() -> None:
    raw = (
        "<think>Draft idea:\n```python\nprint('wrong inside think')\n```\n</think>\n"
        "Here is my solution:\n```python\nprint('right')\n```\n"
    )
    assert extract_python_code(raw) == "print('right')\n"
    assert extract_python_code("<think>truncated forever\n```python\nx=1\n```") is None


# ---------------------------------------------------------------------------
# 4. End-to-end mock OpenAI server test of run_phase0 + atomic resume
# ---------------------------------------------------------------------------


def test_run_phase0_end_to_end_and_resume(tmp_path: Path) -> None:
    pub, ho, cat_sha = _synth_split("ahc073")
    seen_payloads: list[dict[str, Any]] = []
    # Return trivial solver on turn 0, strong solver on turn 1
    solvers = [TRIVIAL_SOLVER_SOURCES["ahc073"], STRONG_SOLVER_SOURCES["ahc073"]]
    call_counter = {"n": 0}

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            idx = call_counter["n"] % 2
            call_counter["n"] += 1
            content = f"<think>Planning...</think>\n```python\n{solvers[idx]}```\n"
            resp = {
                "id": f"chatcmpl-{call_counter['n']}",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 120, "total_tokens": 320},
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out_dir = tmp_path / "phase0_out"
        summary = run_phase0(
            task_id="ahc073",
            base_url=f"http://127.0.0.1:{port}/v1",
            model_id="mock/qwen-test",
            out_dir=out_dir,
            cache_dir=tmp_path / "cache",
            num_runs=2,
            wall_clock_s=15,
            max_turns=2,
            per_case_timeout_s=2.0,
            context_window=32768,
            max_tokens=16384,
            thinking_mode=True,
            public_inputs=pub,
            held_out_inputs=ho,
            catalog_sha256=cat_sha,
        )
        assert summary["parity_passed"] is True
        assert summary["gate"]["valid_runs"] == 2
        assert summary["gate"]["beat_trivial_runs"] == 2
        assert summary["gate"]["infra_error_count"] == 0
        assert (out_dir / "parity.json").is_file()
        assert (out_dir / "doe_config.json").is_file()
        assert (out_dir / "summary.json").is_file()
        # Verify explicit unchoked reasoning flags sent on the wire
        assert len(seen_payloads) == 4
        assert all(p["max_tokens"] == 16384 for p in seen_payloads)
        assert all(p["chat_template_kwargs"] == {"enable_thinking": True} for p in seen_payloads)

        # Resume must skip completed runs cleanly (zero new LLM calls)
        before_calls = call_counter["n"]
        summary_resumed = run_phase0(
            task_id="ahc073",
            base_url=f"http://127.0.0.1:{port}/v1",
            model_id="mock/qwen-test",
            out_dir=out_dir,
            cache_dir=tmp_path / "cache",
            num_runs=2,
            wall_clock_s=15,
            max_turns=2,
            per_case_timeout_s=2.0,
            context_window=32768,
            max_tokens=16384,
            thinking_mode=True,
            resume=True,
            public_inputs=pub,
            held_out_inputs=ho,
            catalog_sha256=cat_sha,
        )
        assert call_counter["n"] == before_calls
        assert summary_resumed["gate"]["median_best"] == summary["gate"]["median_best"]

        # Resume with drifted max_tokens must fail closed
        with pytest.raises(ValueError, match="Fail-closed resume drift"):
            run_phase0(
                task_id="ahc073",
                base_url=f"http://127.0.0.1:{port}/v1",
                model_id="mock/qwen-test",
                out_dir=out_dir,
                cache_dir=tmp_path / "cache",
                num_runs=2,
                wall_clock_s=15,
                max_turns=2,
                per_case_timeout_s=2.0,
                context_window=32768,
                max_tokens=8192,
                thinking_mode=True,
                resume=True,
                public_inputs=pub,
                held_out_inputs=ho,
                catalog_sha256=cat_sha,
            )
    finally:
        server.shutdown()
        server.server_close()
