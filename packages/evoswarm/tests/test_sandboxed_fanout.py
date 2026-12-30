"""Tests for isolated substrate fanout batching and SandboxedEvaluator."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import evoswarm.evaluators as evaluators_pkg
from evoswarm.evaluators import (
    FanoutRecord,
    FanoutRunner,
    FanoutTask,
    SandboxedEvaluator,
    SubprocessFanoutRunner,
    extract_stdout_diagnostic,
    run_evaluator_local,
    run_substrate_fanout_batch,
)
from evoswarm.evaluators.sandboxed import DEFAULT_FAILURE_SCORE


class FakeFanoutRunner:
    """In-memory `FanoutRunner` capturing calls and returning scripted outcomes."""

    def __init__(
        self,
        *,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        exc: BaseException | None = None,
    ) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        cmd: Sequence[str],
        *,
        input_text: str,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(
            {
                "cmd": list(cmd),
                "input_text": input_text,
                "timeout_s": timeout_s,
            }
        )
        if self.exc is not None:
            raise self.exc
        return subprocess.CompletedProcess(
            args=list(cmd),
            returncode=self.returncode,
            stdout=self.stdout,
            stderr=self.stderr,
        )


def _flag_value(cmd: list[str], flag: str) -> str:
    idx = cmd.index(flag)
    return cmd[idx + 1]


def test_evaluators_public_exports() -> None:
    expected = {
        "FanoutRecord",
        "FanoutRunner",
        "FanoutTask",
        "SubprocessFanoutRunner",
        "extract_stdout_diagnostic",
        "run_substrate_fanout_batch",
    }
    assert expected <= set(evaluators_pkg.__all__)
    for name in expected:
        assert hasattr(evaluators_pkg, name)


def test_remote_script_sets_inner_timeout_and_catches_timeout(tmp_path: Path) -> None:
    ev = tmp_path / "ev.py"
    ev.write_text(
        "import time\n"
        "def evaluate(p):\n"
        "    time.sleep(5)\n"
        "    return {'combined_score': 1.0}\n",
        encoding="utf-8",
    )
    runner = FakeFanoutRunner(
        stdout=json.dumps(
            {
                "id": "eval",
                "stdout": 'EVOSWARM_EVAL:{"metrics": {"combined_score": 1.0}, "artifacts": {}}\n',
                "stderr": "",
            }
        )
        + "\n"
    )
    evaluator = SandboxedEvaluator(
        evaluator_path=str(ev),
        backend="substrate",
        timeout_s=0.2,
    )
    res = evaluator.evaluate_source("x = 1\n", runner=runner)
    assert res.metrics["combined_score"] == 1.0
    assert len(runner.calls) == 1

    payload = json.loads(runner.calls[0]["input_text"].strip())
    code = payload["code"]
    assert "timeout=1" in code
    assert payload["timeout"] >= 1 + 10.0
    assert "except subprocess.TimeoutExpired:" in code
    assert "EVOSWARM_EVAL:" in code
    assert "'failed': True" in code

    # Execute the emitted snippet directly under its enclosing deadline to confirm
    # inner timeout emits a structured failure marker before the outer timeout fires.
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=payload["timeout"],
        check=False,
    )
    assert proc.returncode == 0
    marker_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("EVOSWARM_EVAL:")]
    assert len(marker_lines) == 1
    parsed = json.loads(marker_lines[0][len("EVOSWARM_EVAL:") :])
    assert parsed["failed"] is True
    assert parsed["artifacts"]["eval_failed"] == "true"
    assert "timed out after 1s" in parsed["artifacts"]["error"]

    # Fractional > 1.0 rounds up cleanly via math.ceil and retains wrapper overhead.
    ev_ceil = SandboxedEvaluator(
        evaluator_path=str(ev),
        backend="substrate",
        timeout_s=1.2,
    )
    ev_ceil.evaluate_source("x = 1\n", runner=runner)
    payload_ceil = json.loads(runner.calls[1]["input_text"].strip())
    assert "timeout=2" in payload_ceil["code"]
    assert payload_ceil["timeout"] >= 2 + 10.0


@pytest.mark.parametrize(
    ("runner_kwargs", "expected_substr"),
    [
        ({"stdout": ""}, "empty output"),
        ({"stdout": "{not valid json\n"}, "missing_result"),
        ({"returncode": 2, "stderr": "boom from fanout"}, "rc=2"),
        (
            {"exc": subprocess.TimeoutExpired(cmd=["substrate-fanout"], timeout=31.0)},
            "timed out",
        ),
        ({"exc": FileNotFoundError("substrate-fanout not found")}, "failed to execute"),
    ],
)
def test_evaluate_source_handles_fanout_failures_cleanly(
    tmp_path: Path,
    runner_kwargs: dict[str, Any],
    expected_substr: str,
) -> None:
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")
    evaluator = SandboxedEvaluator(
        evaluator_path=str(ev),
        backend="substrate",
        timeout_s=1.0,
    )
    runner = FakeFanoutRunner(**runner_kwargs)
    res = evaluator.evaluate_source("x = 1\n", runner=runner)
    assert res.metrics["combined_score"] == DEFAULT_FAILURE_SCORE
    assert res.artifacts["eval_failed"] == "true"
    assert expected_substr in res.artifacts["error"]


def test_run_substrate_fanout_batch_contract_and_resilience() -> None:
    empty_runner = FakeFanoutRunner()
    assert run_substrate_fanout_batch([], runner=empty_runner) == {}
    assert empty_runner.calls == []

    tasks = [
        FanoutTask(task_id="a", code="print(1)", timeout_s=5.0),
        FanoutTask(task_id="b", code="print(2)", timeout_s=12.0),
        FanoutTask(task_id="c", code="print(3)", timeout_s=3.0),
    ]
    stdout_lines = [
        "",
        "not-json-at-all",
        json.dumps({"id": "unknown-id", "stdout": "ignore me", "stderr": ""}),
        json.dumps({"id": "c", "stdout": "out-c", "stderr": ""}),
        json.dumps({"id": "a", "stdout": "out-a", "stderr": "warn-a"}),
        "",
    ]
    runner = FakeFanoutRunner(stdout="\n".join(stdout_lines) + "\n")
    records = run_substrate_fanout_batch(
        tasks,
        template="tpl-x",
        atespace="ate-x",
        concurrency=10,
        runner=runner,
    )
    assert list(records.keys()) == ["a", "b", "c"]
    assert records["a"] == FanoutRecord(task_id="a", stdout="out-a", stderr="warn-a", error="")
    assert records["b"] == FanoutRecord(task_id="b", stdout="", stderr="", error="missing_result")
    assert records["c"] == FanoutRecord(task_id="c", stdout="out-c", stderr="", error="")

    call = runner.calls[0]
    cmd = call["cmd"]
    assert _flag_value(cmd, "--template") == "tpl-x"
    assert _flag_value(cmd, "--atespace") == "ate-x"
    assert _flag_value(cmd, "--path") == "/exec"
    assert _flag_value(cmd, "--concurrency") == "3"
    assert _flag_value(cmd, "--timeout") == "42.0"
    assert _flag_value(cmd, "--input") == "-"
    assert _flag_value(cmd, "--output") == "-"
    assert call["timeout_s"] == 42.0

    # Lower concurrency clamps to 1 and explicit outer_timeout_s overrides default.
    stderr_runner = FakeFanoutRunner(
        stdout=json.dumps({"id": "a", "stdout": "ok", "stderr": ""}) + "\n",
        stderr="partial failure",
    )
    records2 = run_substrate_fanout_batch(
        tasks[:2],
        concurrency=0,
        outer_timeout_s=7.5,
        runner=stderr_runner,
    )
    cmd2 = stderr_runner.calls[0]["cmd"]
    assert _flag_value(cmd2, "--concurrency") == "1"
    assert _flag_value(cmd2, "--timeout") == "7.5"
    assert stderr_runner.calls[0]["timeout_s"] == 7.5
    assert records2["b"].error.startswith("missing_result:")
    assert "partial failure" in records2["b"].error


def test_evaluate_sources_batch_substrate_and_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")
    evaluator = SandboxedEvaluator(
        evaluator_path=str(ev),
        backend="substrate",
        feature_dimensions=("complexity",),
        timeout_s=10.0,
    )
    assert evaluator.evaluate_sources_batch([]) == {}

    runner = FakeFanoutRunner(
        stdout="\n".join(
            [
                json.dumps(
                    {
                        "id": "p2",
                        "stdout": 'EVOSWARM_EVAL:{"metrics": {"combined_score": 2.5}, "artifacts": {}}\n',
                        "stderr": "",
                    }
                ),
                "malformed",
                json.dumps(
                    {
                        "id": "p1",
                        "stdout": 'EVOSWARM_EVAL:{"metrics": {"combined_score": 1.0, "note": "good"}, "artifacts": {}}\n',
                        "stderr": "",
                    }
                ),
            ]
        )
        + "\n"
    )
    results = evaluator.evaluate_sources_batch(
        [("p1", "x = 1\n"), ("p2", "x = 2\n"), ("p3", "x = 3\n")],
        concurrency=2,
        runner=runner,
    )
    assert len(runner.calls) == 1
    assert _flag_value(runner.calls[0]["cmd"], "--concurrency") == "2"
    assert list(results.keys()) == ["p1", "p2", "p3"]
    assert results["p1"].metrics == {"combined_score": 1.0, "complexity": 0.0}
    assert results["p1"].artifacts["note"] == "good"
    assert results["p2"].metrics == {"combined_score": 2.5, "complexity": 0.0}
    assert results["p3"].metrics["combined_score"] == DEFAULT_FAILURE_SCORE
    assert results["p3"].artifacts["eval_failed"] == "true"
    assert results["p3"].artifacts["error"] == "missing_result"

    # Docker backend iterates evaluate_source cleanly.
    from openevolve.evaluation_result import EvaluationResult

    seen: list[str] = []

    def _fake_docker(
        eval_src: str,
        prog_src: str,
        prog_name: str,
        **kwargs: Any,
    ) -> EvaluationResult:
        del eval_src, prog_name, kwargs
        seen.append(prog_src)
        return EvaluationResult(metrics={"combined_score": float(len(prog_src))})

    monkeypatch.setattr("evoswarm.evaluators.sandboxed._run_in_docker", _fake_docker)
    docker_ev = SandboxedEvaluator(evaluator_path=str(ev), backend="docker")
    d_res = docker_ev.evaluate_sources_batch([("k1", "a"), ("k2", "bbb")])
    assert seen == ["a", "bbb"]
    assert d_res["k1"].metrics["combined_score"] == 1.0
    assert d_res["k2"].metrics["combined_score"] == 3.0


def test_extract_stdout_diagnostic_filters_noise_and_falls_back() -> None:
    noisy = (
        "Running in subprocess\n"
        "Program path: /tmp/solution.py\n"
        "Calling run_packing\n"
        "line 1\n"
        'EVOSWARM_EVAL:{"metrics": {}}\n'
        "line 2\n"
        "Results saved\n"
        "Error saved\n"
        "Subprocess stdout: foo\n"
        "Subprocess stderr: bar\n"
        "run_packing() returned ok\n"
        "line 3\n"
        "line 4\n"
        "line 5"
    )
    assert extract_stdout_diagnostic(noisy, "ignored stderr") == "line 2 | line 3 | line 4 | line 5"

    # Truncates to 400 chars.
    assert len(extract_stdout_diagnostic("z" * 600)) == 400

    # Falls back to stderr when stdout has only noisy/blank lines.
    only_noise = "Running in subprocess\n   \nEVOSWARM_EVAL:{}\n"
    assert extract_stdout_diagnostic(only_noise, "err a\n\nerr b\n") == "err a | err b"
    assert extract_stdout_diagnostic("", "") == ""


def test_sandboxed_evaluator_picklable_and_string_metrics_via_public_api(tmp_path: Path) -> None:
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")
    evaluator = SandboxedEvaluator(
        evaluator_path=str(ev),
        backend="substrate",
        template="py-eval-v1",
        timeout_s=15.0,
        feature_dimensions=("size",),
    )
    roundtripped = pickle.loads(pickle.dumps(evaluator))
    assert roundtripped == evaluator

    runner = FakeFanoutRunner(
        stdout=json.dumps(
            {
                "id": "eval",
                "stdout": "EVOSWARM_EVAL:"
                + json.dumps(
                    {
                        "metrics": {
                            "combined_score": 0.75,
                            "diagnostic": "constraint violated",
                            "eval_failed": "true",
                        },
                        "artifacts": {},
                    }
                )
                + "\n",
                "stderr": "",
            }
        )
        + "\n"
    )
    res = roundtripped.evaluate_source("x = 1\n", runner=runner)
    assert res.metrics == {"combined_score": 0.75, "size": 0.0}
    assert res.artifacts["diagnostic"] == "constraint violated"
    assert "eval_failed" not in res.artifacts

    # Sanity-check Protocol typing and default runner instantiation.
    default_runner: FanoutRunner = SubprocessFanoutRunner()
    assert default_runner is not None


def test_wave_timeout_and_partial_stdout_preserved_on_timeout() -> None:
    tasks = [
        FanoutTask(task_id="t1", code="pass", timeout_s=60.0),
        FanoutTask(task_id="t2", code="pass", timeout_s=60.0),
    ]
    runner_wave = FakeFanoutRunner(
        stdout=(
            json.dumps({"id": "t1", "stdout": "ok1", "stderr": ""})
            + "\n"
            + json.dumps({"id": "t2", "stdout": "ok2", "stderr": ""})
            + "\n"
        )
    )
    run_substrate_fanout_batch(tasks, concurrency=1, runner=runner_wave)
    assert float(_flag_value(runner_wave.calls[0]["cmd"], "--timeout")) >= 150.0
    assert runner_wave.calls[0]["timeout_s"] == 150.0

    # At concurrency 2, two 60s tasks run in one wave: 60 + 30 = 90s.
    run_substrate_fanout_batch(tasks, concurrency=2, runner=runner_wave)
    assert float(_flag_value(runner_wave.calls[1]["cmd"], "--timeout")) == 90.0

    # Heterogeneous [60, 60, 120] at concurrency 2 under FIFO dispatch: 180 + 30 = 210s.
    het_tasks = [
        FanoutTask(task_id="h1", code="pass", timeout_s=60.0),
        FanoutTask(task_id="h2", code="pass", timeout_s=60.0),
        FanoutTask(task_id="h3", code="pass", timeout_s=120.0),
    ]
    run_substrate_fanout_batch(het_tasks, concurrency=2, runner=runner_wave)
    assert float(_flag_value(runner_wave.calls[2]["cmd"], "--timeout")) >= 210.0

    # TimeoutExpired with partial stdout (bytes) preserves completed tasks and times out only missing ones.
    partial_line = json.dumps({"id": "t1", "stdout": "done", "stderr": ""}).encode("utf-8") + b"\n"
    timeout_exc = subprocess.TimeoutExpired(
        cmd=["substrate-fanout"],
        timeout=150.0,
        output=partial_line,
        stderr=b"hung on t2",
    )
    timeout_runner = FakeFanoutRunner(exc=timeout_exc)
    records = run_substrate_fanout_batch(tasks, concurrency=1, runner=timeout_runner)
    assert records["t1"] == FanoutRecord(task_id="t1", stdout="done", stderr="", error="")
    assert "timed out" in records["t2"].error
    assert records["t2"].stderr == "hung on t2"


def test_parse_fanout_jsonl_isolates_oversized_int_and_deep_nesting() -> None:
    tasks = [
        FanoutTask(task_id="ok", code="pass", timeout_s=5.0),
        FanoutTask(task_id="missing", code="pass", timeout_s=5.0),
    ]
    huge_int_line = '{"id": "bad1", "x": ' + ("9" * 4500) + "}"
    deep_nested_line = ("[" * 1200) + ("0") + ("]" * 1200)
    good_line = json.dumps({"id": "ok", "stdout": "clean", "stderr": ""})
    mixed_stdout = f"{huge_int_line}\n{deep_nested_line}\n{good_line}\n"

    # Normal output path isolates bad lines and preserves valid sibling.
    runner = FakeFanoutRunner(stdout=mixed_stdout)
    records = run_substrate_fanout_batch(tasks, runner=runner)
    assert records["ok"] == FanoutRecord(task_id="ok", stdout="clean", stderr="", error="")
    assert records["missing"].error == "missing_result"

    # TimeoutExpired partial output path isolates bad lines and preserves valid sibling.
    timeout_exc = subprocess.TimeoutExpired(
        cmd=["substrate-fanout"],
        timeout=35.0,
        output=mixed_stdout.encode("utf-8"),
        stderr=b"partial",
    )
    timeout_records = run_substrate_fanout_batch(tasks, runner=FakeFanoutRunner(exc=timeout_exc))
    assert timeout_records["ok"] == FanoutRecord(task_id="ok", stdout="clean", stderr="", error="")
    assert "timed out" in timeout_records["missing"].error


def test_duplicate_input_ids_rejected_and_duplicate_response_ids_fail_closed(tmp_path: Path) -> None:
    runner = FakeFanoutRunner()
    dup_tasks = [
        FanoutTask(task_id="dup", code="print(1)", timeout_s=5.0),
        FanoutTask(task_id="dup", code="print(2)", timeout_s=5.0),
    ]
    with pytest.raises(ValueError, match="Duplicate fanout task IDs"):
        run_substrate_fanout_batch(dup_tasks, runner=runner)
    assert runner.calls == []

    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")
    evaluator = SandboxedEvaluator(evaluator_path=str(ev), backend="substrate", timeout_s=5.0)
    with pytest.raises(ValueError, match="Duplicate program keys"):
        evaluator.evaluate_sources_batch([("k", "x = 1"), ("k", "x = 2")], runner=runner)
    assert runner.calls == []

    # Duplicate response IDs in JSONL fail closed without overwriting silently.
    dup_resp_runner = FakeFanoutRunner(
        stdout="\n".join(
            [
                json.dumps(
                    {
                        "id": "a",
                        "stdout": 'EVOSWARM_EVAL:{"metrics": {"combined_score": 1.0}, "artifacts": {}}\n',
                        "stderr": "",
                    }
                ),
                json.dumps(
                    {
                        "id": "a",
                        "stdout": 'EVOSWARM_EVAL:{"metrics": {"combined_score": 9.0}, "artifacts": {}}\n',
                        "stderr": "",
                    }
                ),
                json.dumps(
                    {
                        "id": "b",
                        "stdout": 'EVOSWARM_EVAL:{"metrics": {"combined_score": 2.0}, "artifacts": {}}\n',
                        "stderr": "",
                    }
                ),
            ]
        )
        + "\n"
    )
    results = evaluator.evaluate_sources_batch([("a", "x = 1"), ("b", "x = 2")], runner=dup_resp_runner)
    assert results["a"].metrics["combined_score"] == DEFAULT_FAILURE_SCORE
    assert results["a"].artifacts["eval_failed"] == "true"
    assert results["a"].artifacts["error"] == "duplicate_result_id"
    assert results["b"].metrics["combined_score"] == 2.0


def test_malformed_metrics_and_artifacts_do_not_abort_siblings(tmp_path: Path) -> None:
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")
    evaluator = SandboxedEvaluator(evaluator_path=str(ev), backend="substrate", timeout_s=5.0)

    runner = FakeFanoutRunner(
        stdout="\n".join(
            [
                json.dumps({"id": "bad_metrics", "stdout": 'EVOSWARM_EVAL:{"metrics":[1]}\n', "stderr": ""}),
                json.dumps(
                    {"id": "bad_artifacts", "stdout": 'EVOSWARM_EVAL:{"metrics":{"combined_score":1.0},"artifacts":[1]}\n', "stderr": ""}
                ),
                json.dumps(
                    {"id": "good", "stdout": 'EVOSWARM_EVAL:{"metrics":{"combined_score":3.25},"artifacts":{}}\n', "stderr": ""}
                ),
            ]
        )
        + "\n"
    )
    results = evaluator.evaluate_sources_batch(
        [("bad_metrics", "a"), ("bad_artifacts", "b"), ("good", "c")],
        runner=runner,
    )
    assert results["bad_metrics"].metrics["combined_score"] == DEFAULT_FAILURE_SCORE
    assert results["bad_metrics"].artifacts["eval_failed"] == "true"
    assert results["bad_artifacts"].metrics["combined_score"] == DEFAULT_FAILURE_SCORE
    assert results["bad_artifacts"].artifacts["eval_failed"] == "true"
    assert results["good"].metrics["combined_score"] == 3.25


def test_local_vs_substrate_batch_score_parity(tmp_path: Path) -> None:
    ev = tmp_path / "ev.py"
    prog = tmp_path / "sol.py"
    ev.write_text(
        "import importlib.util\n"
        "def evaluate(p):\n"
        "    spec = importlib.util.spec_from_file_location('sol', p)\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    return {'combined_score': float(mod.VALUE * 2)}\n",
        encoding="utf-8",
    )
    src = "VALUE = 3.5\n"
    prog.write_text(src, encoding="utf-8")

    local_res = run_evaluator_local(ev, prog, timeout_s=10.0)

    class _LocalExecFanoutRunner:
        def run(
            self,
            cmd: Sequence[str],
            *,
            input_text: str,
            timeout_s: float | None = None,
        ) -> subprocess.CompletedProcess[str]:
            del timeout_s
            out_lines: list[str] = []
            for raw in input_text.splitlines():
                item = json.loads(raw)
                proc = subprocess.run(
                    [sys.executable, "-c", item["code"]],
                    capture_output=True,
                    text=True,
                    timeout=item["timeout"],
                    check=False,
                )
                out_lines.append(
                    json.dumps(
                        {"id": item["id"], "stdout": proc.stdout, "stderr": proc.stderr}
                    )
                )
            return subprocess.CompletedProcess(
                args=list(cmd),
                returncode=0,
                stdout="\n".join(out_lines) + "\n",
                stderr="",
            )

    evaluator = SandboxedEvaluator(evaluator_path=str(ev), backend="substrate", timeout_s=10.0)
    batch_res = evaluator.evaluate_sources_batch([("s1", src)], runner=_LocalExecFanoutRunner())
    assert batch_res["s1"].metrics["combined_score"] == pytest.approx(
        local_res.metrics["combined_score"]
    )
    assert batch_res["s1"].artifacts == local_res.artifacts
