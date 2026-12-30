"""Offline unit, isolation, strict-parser parity, resume, and Phase 0 gate tests."""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_phase0 import (  # noqa: E402
    check_qualifying_config,
    evaluate_phase0_gate,
    extract_python_code,
    run_phase0,
)
from scorers import (  # noqa: E402
    STRONG_SOLVER_SOURCES,
    TRIVIAL_SOLVER_SOURCES,
    compute_catalog_sha256,
    evaluate_program_isolated,
    run_parity_check,
    score_ahc044,
    score_ahc071,
    score_ahc073,
    verify_golden_rust_verdicts,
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
# 1. Exact Rust-compatible scoring rules & strict numeric token rejections
# ---------------------------------------------------------------------------


def test_ahc044_scorer_exact_simulation_and_strict_rust_parsing() -> None:
    inp = "3 6\n2 2 2\n"
    ok = score_ahc044(inp, "1 1\n2 2\n0 0\n")
    assert ok.valid is True
    assert ok.score == 12

    branch = score_ahc044(inp, "1 2\n0 0\n0 0\n")
    assert branch.valid is True
    assert branch.score == 10

    # Strict Rust parsing rejections (including underscore 0_0, +0, Arabic-Indic digit, overflow)
    assert score_ahc044(inp, "0_0 0\n0 0\n0 0\n").valid is False
    assert score_ahc044(inp, "+0 0\n0 0\n0 0\n").valid is False
    assert score_ahc044(inp, "٠ 0\n0 0\n0 0\n").valid is False
    assert score_ahc044(inp, "-1 0\n0 0\n0 0\n").valid is False
    assert score_ahc044(inp, "999999999999999999999999999 0\n0 0\n0 0\n").valid is False
    assert score_ahc044(inp, "1 1\n2 2\n").valid is False
    assert score_ahc044(inp, "1 1\n2 2\n0 0\n0 0\n").valid is False
    assert score_ahc044(inp, "1 1\n2 2\n0 0\njunk\n").valid is False
    assert score_ahc044(inp, "3 0\n0 0\n0 0\n").valid is False


def test_ahc071_scorer_constraints_strict_parsing_and_last_solution_wins() -> None:
    inp = "5 3 2\n5 7 11 15 19\n1 0\n1 1\n"
    ok = score_ahc071(inp, "2\n0 0 3\n1 1 1\n")
    assert ok.valid is True
    assert ok.score == 64

    multi = score_ahc071(inp, "0\n2\n0 0 3\n1 1 1\n")
    assert multi.valid is True
    assert multi.score == 64

    # Malformed numeric tokens rejected
    assert score_ahc071(inp, "2\n0_0 0 3\n1 1 1\n").valid is False
    assert score_ahc071(inp, "2\n+0 0 3\n1 1 1\n").valid is False
    assert score_ahc071(inp, "٢\n0 0 3\n1 1 1\n").valid is False
    assert score_ahc071(inp, "999999999999999999999999\n").valid is False
    assert score_ahc071(inp, "2\n0 0 3\n1 1 1\nextra\n").valid is False

    # Domain rule rejections
    assert "support" in score_ahc071(inp, "2\n0 0 1\n1 1 1\n").error.lower()
    assert "overlap" in score_ahc071(inp, "2\n0 0 3\n2 0 3\n").error.lower()
    assert score_ahc071(inp, "1\n0 0 2\n").valid is False


def test_ahc073_scorer_teleport_strict_parsing_and_partial_visit_rules() -> None:
    inp = "10 2 2 6\n2 2\n6 2\n6 4\n"
    ok = score_ahc073(inp, "4 2\n0 0\nJ 4 2\nR\nR\n")
    assert ok.valid is True
    assert ok.score == 6

    partial = score_ahc073(inp, "4 2\n0 0\nJ 4 2\n")
    assert partial.valid is True
    assert partial.score == 2

    # Malformed numeric tokens rejected
    assert score_ahc073(inp, "4_0 2\n0 0\n").valid is False
    assert score_ahc073(inp, "+4 2\n0 0\n").valid is False
    assert score_ahc073(inp, "٤ 2\n0 0\n").valid is False
    assert score_ahc073(inp, "2147483648 2\n0 0\n").valid is False  # > i32::MAX
    assert score_ahc073(inp, "4 2\n0 0\nJ 4 2\nR\nR\njunk\n").valid is False

    # Domain rule rejections
    reused = score_ahc073(inp, "4 2\n0 0\nJ 4 2\nJ 4 2\n")
    assert reused.valid is False
    assert "no magic circle" in reused.error.lower()
    assert score_ahc073(inp, "4 2\n0 0\nR\nL\nR\nL\nR\nL\nR\n").valid is False


# ---------------------------------------------------------------------------
# 2. Candidate isolation hardening (cross-seed cwd, pgkill, oversized stdout)
# ---------------------------------------------------------------------------


def test_cross_seed_working_directory_isolation() -> None:
    """Seed 1 must NOT see files written by seed 0 into its working directory."""
    pub, _, _ = _synth_split("ahc071")
    code = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "sentinel = Path('cross_seed_leak.txt')\n"
        "if sentinel.exists():\n"
        "    raise RuntimeError('CROSS_SEED_LEAK_DETECTED')\n"
        "sentinel.write_text('seed_data')\n"
        + TRIVIAL_SOLVER_SOURCES["ahc071"]
    )
    res = evaluate_program_isolated("ahc071", code, pub, timeout_s=2.0)
    assert res.valid is True
    assert res.valid_cases == len(pub)
    assert res.infra_error is False


def test_oversized_stdout_rejected_fail_closed() -> None:
    pub, _, _ = _synth_split("ahc044")
    code = "import sys\nsys.stdout.write('0 ' * 100000)\n"
    res = evaluate_program_isolated(
        "ahc044",
        code,
        [pub[0]],
        timeout_s=2.0,
        max_stdout_bytes=1024,
    )
    assert res.valid is False
    assert res.mean_score == 0.0
    assert res.status == "output_limit_exceeded"
    assert res.infra_error is False


def test_timeout_kills_entire_process_group(tmp_path: Path) -> None:
    """A timed-out candidate spawning a sleeper grandchild must leave ZERO live grandchildren."""
    pub, _, _ = _synth_split("ahc044")
    pid_file = tmp_path / "grandchild.pid"
    code = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n"
    )
    res = evaluate_program_isolated("ahc044", code, [pub[0]], timeout_s=0.5)
    assert res.valid is False
    assert res.status == "timeout"
    assert res.infra_error is False
    assert pid_file.is_file()
    child_pid = int(pid_file.read_text().strip())
    # Give kernel a brief moment to finish reaping SIGKILLed process group
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert alive is False, f"Grandchild PID {child_pid} survived timeout!"


def test_isolated_grading_does_not_leak_modules_or_env() -> None:
    pub, _, _ = _synth_split("ahc071")
    code = (
        "import os, sys\n"
        "assert 'scorers' not in sys.modules\n"
        "assert os.environ.get('PATH') == '/usr/bin:/bin'\n"
        + TRIVIAL_SOLVER_SOURCES["ahc071"]
    )
    res = evaluate_program_isolated("ahc071", code, [pub[0]], timeout_s=2.0)
    assert res.valid is True
    assert res.infra_error is False


# ---------------------------------------------------------------------------
# 3. Parity report & golden Rust verdicts loader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_id", ["ahc044", "ahc071", "ahc073"])
def test_parity_check_all_tasks_offline_honest_rust_flag(task_id: str) -> None:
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
    assert report["passed"] is True
    assert report["invalid_fixtures_rejected"] is True
    assert report["strict_parser_audit_passed"] is True
    # Honest reporting when no external Rust golden file was provided
    assert report["rust_golden_verified"] is False
    assert report["rust_golden_checked_cases"] == 0
    assert report["verifier_ref"] == f"hack/experiments/ahc_test_e/scorers.py@deadbeef:{task_id}"
    assert report["catalog_sha256"] == cat_sha
    assert report["infra_error_count"] == 0
    assert report["strong_ref_public"] > report["trivial_ref_public"]
    assert report["strong_ref_held_out"] > report["trivial_ref_held_out"]
    for key in (
        "syntax_error",
        "runtime_error",
        "timeout",
        "oversized_stdout",
        "underscore_int",
        "plus_sign_int",
        "non_ascii_digit",
        "negative_int",
        "int_overflow",
        "trailing_junk",
    ):
        assert report["invalid_fixture_results"][key]["rejected"] is True, key


def test_golden_rust_verdicts_verification(tmp_path: Path) -> None:
    inp = "3 6\n2 2 2\n"
    golden = tmp_path / "golden_ahc044.json"
    golden.write_text(
        json.dumps(
            {
                "task_id": "ahc044",
                "cases": [
                    {"seed": 0, "output": "1 1\n2 2\n0 0\n", "expected_valid": True, "expected_score": 12},
                    {"seed": 0, "output": "0_0 0\n0 0\n0 0\n", "expected_valid": False, "expected_score": 0},
                ],
            }
        ),
        encoding="utf-8",
    )
    ok, cnt, errs = verify_golden_rust_verdicts("ahc044", golden, {0: inp})
    assert ok is True
    assert cnt == 2
    assert errs == []

    # Mismatching expected score must fail
    bad_golden = tmp_path / "golden_bad.json"
    bad_golden.write_text(
        json.dumps(
            {
                "task_id": "ahc044",
                "cases": [
                    {"seed": 0, "output": "1 1\n2 2\n0 0\n", "expected_valid": True, "expected_score": 999},
                ],
            }
        ),
        encoding="utf-8",
    )
    ok2, _, errs2 = verify_golden_rust_verdicts("ahc044", bad_golden, {0: inp})
    assert ok2 is False
    assert len(errs2) == 1


# ---------------------------------------------------------------------------
# 4. Qualification controls: gate math, smoke runs, late candidates, reserved task
# ---------------------------------------------------------------------------


def test_phase0_gate_math_and_smoke_disqualification() -> None:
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

    # Non-qualifying / smoke config must NEVER emit qualified=True even if raw metrics pass!
    is_q, reasons = check_qualifying_config(
        num_runs=2,
        wall_clock_s=15,
        context_window=32768,
        max_tokens=16384,
        thinking_mode=True,
        smoke_only=True,
    )
    assert is_q is False
    assert len(reasons) >= 3
    g_smoke = evaluate_phase0_gate(
        runs_pass,
        trivial_ref=100.0,
        strong_ref=1000.0,
        is_qualifying_config=is_q,
        disqualifying_reasons=reasons,
    )
    assert g_smoke["raw_thresholds_passed"] is True
    assert g_smoke["is_qualifying_config"] is False
    assert g_smoke["qualified"] is False

    # Fail on valid_runs (3/5), beat_trivial tie (1/5), remaining_gap < 0.20, infra error
    runs_low_valid = [
        {"held_out_valid": False, "held_out_score": 0.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": False, "held_out_score": 0.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 300.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 400.0, "infra_error_count": 0, "total_evals": 2},
        {"held_out_valid": True, "held_out_score": 500.0, "infra_error_count": 0, "total_evals": 2},
    ]
    assert evaluate_phase0_gate(runs_low_valid, trivial_ref=100.0, strong_ref=1000.0)["qualified"] is False

    runs_saturated = [
        {"held_out_valid": True, "held_out_score": 850.0, "infra_error_count": 0, "total_evals": 2}
        for _ in range(5)
    ]
    assert evaluate_phase0_gate(runs_saturated, trivial_ref=100.0, strong_ref=1000.0)["remaining_gap_pass"] is False

    runs_infra = [dict(r) for r in runs_pass]
    runs_infra[1]["infra_error_count"] = 1
    assert evaluate_phase0_gate(runs_infra, trivial_ref=100.0, strong_ref=1000.0)["infra_errors_pass"] is False

    with pytest.raises(ValueError, match="strong_ref"):
        evaluate_phase0_gate(runs_pass, trivial_ref=500.0, strong_ref=500.0)


def test_reserved_confirmation_task_excluded_by_default(tmp_path: Path) -> None:
    pub, ho, cat_sha = _synth_split("ahc073")
    with pytest.raises(ValueError, match="reserved as the untouched Test E confirmation task"):
        run_phase0(
            task_id="ahc073",
            base_url="http://127.0.0.1:9/v1",
            model_id="mock/qwen-test",
            out_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            parity_only=True,
            public_inputs=pub,
            held_out_inputs=ho,
            catalog_sha256=cat_sha,
        )
    # Explicit override permits parity_only/confirmation use
    res = run_phase0(
        task_id="ahc073",
        base_url="http://127.0.0.1:9/v1",
        model_id="mock/qwen-test",
        out_dir=tmp_path / "out_ok",
        cache_dir=tmp_path / "cache",
        parity_only=True,
        allow_confirmation_task=True,
        public_inputs=pub,
        held_out_inputs=ho,
        catalog_sha256=cat_sha,
    )
    assert res["parity"]["passed"] is True


def test_extract_python_code_ignores_think_blocks() -> None:
    raw = (
        "<think>Draft idea:\n```python\nprint('wrong inside think')\n```\n</think>\n"
        "Here is my solution:\n```python\nprint('right')\n```\n"
    )
    assert extract_python_code(raw) == "print('right')\n"
    assert extract_python_code("<think>truncated forever\n```python\nx=1\n```") is None


# ---------------------------------------------------------------------------
# 5. End-to-end mock server: late-candidate rejection & fail-closed resume drift
# ---------------------------------------------------------------------------


def _start_mock_server(
    solvers: list[str],
    *,
    delay_per_call_s: list[float] | None = None,
) -> tuple[ThreadingHTTPServer, int, dict[str, Any]]:
    state: dict[str, Any] = {"calls": 0, "payloads": []}
    delays = delay_per_call_s or []

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            idx = state["calls"]
            state["calls"] += 1
            state["payloads"].append(body)
            if idx < len(delays) and delays[idx] > 0:
                time.sleep(delays[idx])
            src = solvers[idx % len(solvers)]
            content = f"<think>Planning...</think>\n```python\n{src}```\n"
            resp = {
                "id": f"chatcmpl-{idx + 1}",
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
            try:
                self.wfile.write(encoded)
            except BrokenPipeError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, state


def test_late_candidate_after_deadline_is_rejected(tmp_path: Path) -> None:
    """Turn 0 returns trivial within deadline; turn 1 returns strong AFTER deadline and MUST NOT promote."""
    pub, ho, cat_sha = _synth_split("ahc071")
    # wall_clock_s=2; turn 0 is instant (trivial), turn 1 sleeps 2.5s (past deadline!)
    server, port, _ = _start_mock_server(
        [TRIVIAL_SOLVER_SOURCES["ahc071"], STRONG_SOLVER_SOURCES["ahc071"]],
        delay_per_call_s=[0.0, 2.5],
    )
    try:
        out_dir = tmp_path / "late_test"
        summary = run_phase0(
            task_id="ahc071",
            base_url=f"http://127.0.0.1:{port}/v1",
            model_id="mock/qwen-test",
            out_dir=out_dir,
            cache_dir=tmp_path / "cache",
            num_runs=1,
            wall_clock_s=2,
            max_turns=2,
            per_case_timeout_s=2.0,
            context_window=32768,
            max_tokens=16384,
            thinking_mode=True,
            smoke_only=True,
            public_inputs=pub,
            held_out_inputs=ho,
            catalog_sha256=cat_sha,
        )
        run0 = json.loads((out_dir / "runs" / "run_00.json").read_text(encoding="utf-8"))
        # Turn 1 must NOT have promoted strong solver!
        assert run0["best_turn"] == 0
        assert run0["late_turns"] >= 1
        assert summary["runs"][0]["held_out_score"] == summary["gate"]["trivial_ref"]
        assert summary["gate"]["qualified"] is False  # smoke run never qualifies
    finally:
        server.shutdown()
        server.server_close()


def test_run_phase0_fail_closed_resume_rejects_every_config_mutation(tmp_path: Path) -> None:
    pub, ho, cat_sha = _synth_split("ahc071")
    server, port, state = _start_mock_server(
        [TRIVIAL_SOLVER_SOURCES["ahc071"], STRONG_SOLVER_SOURCES["ahc071"]]
    )
    try:
        out_dir = tmp_path / "phase0_out"
        base_kwargs: dict[str, Any] = {
            "task_id": "ahc071",
            "base_url": f"http://127.0.0.1:{port}/v1",
            "model_id": "mock/qwen-test",
            "out_dir": out_dir,
            "cache_dir": tmp_path / "cache",
            "num_runs": 2,
            "wall_clock_s": 15,
            "max_turns": 2,
            "per_case_timeout_s": 2.0,
            "context_window": 32768,
            "max_tokens": 16384,
            "thinking_mode": True,
            "temperature": 0.6,
            "top_p": 0.95,
            "smoke_only": True,
            "public_inputs": pub,
            "held_out_inputs": ho,
            "catalog_sha256": cat_sha,
        }
        summary = run_phase0(**base_kwargs)
        assert summary["parity_passed"] is True
        assert summary["gate"]["is_qualifying_config"] is False
        assert summary["gate"]["qualified"] is False
        assert (out_dir / "manifest.json").is_file()
        assert (out_dir / "parity.json").is_file()
        assert (out_dir / "doe_config.json").is_file()
        assert (out_dir / "summary.json").is_file()
        assert all(p["max_tokens"] == 16384 for p in state["payloads"])
        assert all(p["chat_template_kwargs"] == {"enable_thinking": True} for p in state["payloads"])

        # Identical resume makes ZERO new LLM calls
        before_calls = state["calls"]
        resumed = run_phase0(**base_kwargs, resume=True)
        assert state["calls"] == before_calls
        assert resumed["gate"]["median_best"] == summary["gate"]["median_best"]

        # Resume must reject EVERY effective parameter change
        for mutated_key, mutated_val in [
            ("temperature", 0.7),
            ("top_p", 0.9),
            ("max_turns", 3),
            ("per_case_timeout_s", 3.0),
            ("max_tokens", 8192),
            ("smoke_only", False),
        ]:
            bad_kwargs = dict(base_kwargs)
            bad_kwargs[mutated_key] = mutated_val
            with pytest.raises(ValueError, match="Fail-closed resume drift"):
                run_phase0(**bad_kwargs, resume=True)

        # Tampered scorer_sha256 inside manifest must fail closed
        manifest_path = out_dir / "manifest.json"
        orig_manifest = manifest_path.read_text(encoding="utf-8")
        try:
            tampered = json.loads(orig_manifest)
            tampered["effective_config"]["scorer_sha256"] = "0" * 64
            tampered["effective_config_sha256"] = "f" * 64
            manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
            with pytest.raises(ValueError, match="Fail-closed resume drift"):
                run_phase0(**base_kwargs, resume=True)
        finally:
            manifest_path.write_text(orig_manifest, encoding="utf-8")

        # Tampered per-run checkpoint effective_config_sha256 must fail closed
        run0_path = out_dir / "runs" / "run_00.json"
        orig_run0 = run0_path.read_text(encoding="utf-8")
        try:
            r0 = json.loads(orig_run0)
            r0["effective_config_sha256"] = "deadbeef"
            run0_path.write_text(json.dumps(r0), encoding="utf-8")
            with pytest.raises(ValueError, match="Fail-closed resume: checkpoint"):
                run_phase0(**base_kwargs, resume=True)
        finally:
            run0_path.write_text(orig_run0, encoding="utf-8")

        # Missing manifest.json when run checkpoints exist must fail closed
        manifest_path.unlink()
        with pytest.raises(ValueError, match="without manifest.json"):
            run_phase0(**base_kwargs, resume=True)
    finally:
        server.shutdown()
        server.server_close()
