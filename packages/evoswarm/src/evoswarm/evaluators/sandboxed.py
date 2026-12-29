"""Generic sandboxed evaluator wrapper for any standard OpenEvolve `evaluator.py`."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from openevolve.evaluation_result import EvaluationResult

from evoswarm.sandboxes import (
    DEFAULT_ATESPACE,
    DockerSandbox,
    write_file_command,
)
from evoswarm.telemetry import (
    STATUS_ERROR,
    STATUS_OK,
    TelemetryEmitter,
    classify_eval_error,
    get_cached_emitter,
)

EvalSandboxKind = Literal["docker", "substrate"]

DEFAULT_FAILURE_SCORE: float = -1e9
_RESULT_PREFIX = "EVOSWARM_EVAL:"
_EVAL_STATE_LOCK = threading.Lock()
_EVAL_RUN_STATE: dict[tuple[int, str], tuple[int, float | None]] = {}


def _next_eval_cursor(run_id: str, score: float, eval_failed: bool, baseline_score: float | None) -> tuple[int, float | None]:
    """Track per-(pid, run_id) iteration index and score delta against baseline or best-so-far."""
    key = (os.getpid(), run_id)
    with _EVAL_STATE_LOCK:
        prev_iter, prev_best = _EVAL_RUN_STATE.get(key, (0, None))
        cur_iter = prev_iter + 1
        ref = baseline_score if baseline_score is not None else prev_best
        score_delta: float | None = None
        if ref is not None and math.isfinite(score) and math.isfinite(ref):
            score_delta = score - ref
        elif not eval_failed and math.isfinite(score):
            score_delta = 0.0
        new_best = prev_best
        if not eval_failed and math.isfinite(score):
            new_best = score if prev_best is None else max(prev_best, score)
        _EVAL_RUN_STATE[key] = (cur_iter, new_best)
        return cur_iter, score_delta


def _emit_eval_span(
    *,
    emitter: TelemetryEmitter | None,
    backend: str,
    run_id: str,
    result: EvaluationResult,
    program_source: str,
    wall_s: float,
    start_ns: int,
    end_ns: int,
    iteration: int | None = None,
    baseline_score: float | None = None,
    diff_novelty: float | None = None,
    parent_traceparent: str | None = None,
) -> None:
    if emitter is None:
        return
    eval_failed = result.artifacts.get("eval_failed") == "true"
    raw_score = result.metrics.get("combined_score", 0.0)
    score = float(raw_score) if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score)) else 0.0
    error_text = result.artifacts.get("error", "") if eval_failed else ""
    error_class = classify_eval_error(error_text, eval_failed=eval_failed)
    candidate_sha = hashlib.sha256(program_source.encode("utf-8")).hexdigest()
    auto_iter, score_delta = _next_eval_cursor(run_id, score, eval_failed, baseline_score)
    eff_iter = auto_iter if iteration is None else iteration
    novelty = diff_novelty
    if novelty is None:
        raw_nov = result.metrics.get("diff_novelty", result.artifacts.get("diff_novelty"))
        if raw_nov is not None:
            try:
                val = float(raw_nov)
                if math.isfinite(val):
                    novelty = val
            except (TypeError, ValueError):
                pass
    attrs: dict[str, Any] = {
        "evoswarm.component": "evaluator",
        "evoswarm.backend": backend,
        "evoswarm.iter": eff_iter,
        "score": score,
        "eval_failed": eval_failed,
        "error_class": error_class,
        "candidate_sha256": candidate_sha,
        "wall_s": round(wall_s, 4),
    }
    if run_id:
        attrs["evoswarm.run_id"] = run_id
    if score_delta is not None:
        attrs["score_delta"] = score_delta
    if novelty is not None:
        attrs["diff_novelty"] = novelty
    emitter.record_span(
        "evoswarm.eval.candidate",
        attributes=attrs,
        parent_traceparent=parent_traceparent,
        status_code=STATUS_ERROR if eval_failed else STATUS_OK,
        error_message=error_text if eval_failed else "",
        start_ns=start_ns,
        end_ns=end_ns,
    )

_RUNNER_SCRIPT = """import importlib.util, json, sys, traceback, types

if "openevolve" not in sys.modules:
    try:
        import openevolve.evaluation_result  # noqa: F401
    except ImportError:
        oe_mod = types.ModuleType("openevolve")
        er_mod = types.ModuleType("openevolve.evaluation_result")

        class _EvaluationResult:
            def __init__(self, metrics, artifacts=None):
                self.metrics = dict(metrics)
                self.artifacts = dict(artifacts or {})

        er_mod.EvaluationResult = _EvaluationResult
        oe_mod.evaluation_result = er_mod
        sys.modules["openevolve"] = oe_mod
        sys.modules["openevolve.evaluation_result"] = er_mod

eval_path, prog_path = sys.argv[1], sys.argv[2]
try:
    spec = importlib.util.spec_from_file_location("evoswarm_eval_mod", eval_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.evaluate(prog_path)
    if hasattr(out, "metrics"):
        payload = {"metrics": dict(out.metrics), "artifacts": dict(getattr(out, "artifacts", {}) or {})}
    else:
        payload = {"metrics": dict(out), "artifacts": {}}
except Exception:
    payload = {
        "metrics": {},
        "artifacts": {"error": traceback.format_exc()[-1500:], "eval_failed": "true"},
        "failed": True,
    }
print("EVOSWARM_EVAL:" + json.dumps(payload, default=str))
"""


def _failure_result(error: str, failure_score: float = DEFAULT_FAILURE_SCORE) -> EvaluationResult:
    return EvaluationResult(
        metrics={"combined_score": failure_score},
        artifacts={"error": error[-1500:], "eval_failed": "true"},
    )


def _parse_payload(
    stdout: str,
    stderr: str = "",
    *,
    failure_score: float = DEFAULT_FAILURE_SCORE,
) -> EvaluationResult:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_RESULT_PREFIX):
            try:
                data = json.loads(line[len(_RESULT_PREFIX) :])
                if not isinstance(data, dict):
                    break
                artifacts = {
                    str(k): str(v)[:1500] for k, v in (data.get("artifacts") or {}).items()
                }
                if data.get("failed"):
                    err = artifacts.get("error") or stderr or stdout or "evaluation failed"
                    return _failure_result(err, failure_score=failure_score)
                raw_metrics = data.get("metrics") or {}
                metrics: dict[str, float] = {}
                for k, v in raw_metrics.items():
                    if (
                        isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and math.isfinite(float(v))
                    ):
                        metrics[str(k)] = float(v)
                    elif isinstance(v, str) and v.strip() and str(k) != "eval_failed":
                        artifacts.setdefault(str(k), v[:1500])
                if not metrics:
                    metrics["combined_score"] = failure_score
                    artifacts.setdefault("eval_failed", "true")
                return EvaluationResult(metrics=metrics, artifacts=artifacts)
            except (ValueError, TypeError):
                break
    return _failure_result(
        stderr or stdout or "evaluator produced no result", failure_score=failure_score
    )


def run_evaluator_local(
    evaluator_path: Path,
    program_path: Path,
    timeout_s: float = 60.0,
    failure_score: float = DEFAULT_FAILURE_SCORE,
    *,
    telemetry: TelemetryEmitter | None = None,
    events_jsonl: str | Path | None = None,
    otlp_endpoint: str | None = None,
    service_name: str | None = None,
    run_id: str = "",
    iteration: int | None = None,
    baseline_score: float | None = None,
    diff_novelty: float | None = None,
    parent_traceparent: str | None = None,
) -> EvaluationResult:
    """Run an OpenEvolve `evaluator.py` locally in an isolated subprocess."""
    start_ns = time.time_ns()
    t0 = time.monotonic()
    cmd = [sys.executable, "-I", "-B", "-c", _RUNNER_SCRIPT, str(evaluator_path), str(program_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        res = _parse_payload(
            proc.stdout or "", proc.stderr or "", failure_score=failure_score
        )
    except subprocess.TimeoutExpired:
        res = _failure_result(
            f"evaluation timed out after {timeout_s}s", failure_score=failure_score
        )
    wall_s = time.monotonic() - t0
    emitter = (
        telemetry
        if telemetry is not None
        else get_cached_emitter(
            otlp_endpoint=otlp_endpoint,
            service_name=service_name,
            events_jsonl=events_jsonl,
            run_id=run_id,
        )
    )
    if emitter is not None:
        try:
            prog_src = Path(program_path).read_text(encoding="utf-8")
        except OSError:
            prog_src = ""
        _emit_eval_span(
            emitter=emitter,
            backend="local",
            run_id=run_id,
            result=res,
            program_source=prog_src,
            wall_s=wall_s,
            start_ns=start_ns,
            end_ns=time.time_ns(),
            iteration=iteration,
            baseline_score=baseline_score,
            diff_novelty=diff_novelty,
            parent_traceparent=parent_traceparent,
        )
    return res


def _run_in_docker(
    evaluator_source: str,
    program_source: str,
    program_filename: str,
    *,
    image: str,
    timeout_s: float,
    failure_score: float = DEFAULT_FAILURE_SCORE,
) -> EvaluationResult:
    async def _go() -> EvaluationResult:
        sb = DockerSandbox(
            session_id=f"eval-{uuid.uuid4().hex[:8]}",
            image=image,
            network="none",
        )
        await sb.start()
        try:
            cmds = [
                write_file_command("/workspace/evaluator.py", evaluator_source),
                write_file_command(f"/workspace/{program_filename}", program_source),
                write_file_command("/workspace/_runner.py", _RUNNER_SCRIPT),
            ]
            await sb.exec("\n".join(cmds), timeout_sec=30)
            res = await sb.exec(
                f"python3 -I -B /workspace/_runner.py /workspace/evaluator.py /workspace/{program_filename}",
                timeout_sec=int(timeout_s),
            )
            return _parse_payload(res.stdout, res.stderr, failure_score=failure_score)
        finally:
            await sb.stop()

    return asyncio.run(_go())


def _run_in_substrate(
    evaluator_source: str,
    program_source: str,
    program_filename: str,
    *,
    template: str,
    atespace: str,
    timeout_s: float,
    fanout_bin: str,
    failure_score: float = DEFAULT_FAILURE_SCORE,
) -> EvaluationResult:
    code = (
        f"import json, subprocess, sys, tempfile\n"
        f"from pathlib import Path\n"
        f"d = Path(tempfile.mkdtemp())\n"
        f"(d / 'evaluator.py').write_text({evaluator_source!r}, encoding='utf-8')\n"
        f"(d / {program_filename!r}).write_text({program_source!r}, encoding='utf-8')\n"
        f"(d / '_runner.py').write_text({_RUNNER_SCRIPT!r}, encoding='utf-8')\n"
        f"p = subprocess.run([sys.executable, '-I', '-B', str(d / '_runner.py'), "
        f"str(d / 'evaluator.py'), str(d / {program_filename!r})], capture_output=True, text=True)\n"
        f"sys.stdout.write(p.stdout)\n"
        f"sys.stderr.write(p.stderr)\n"
    )
    payload = json.dumps({"id": "eval", "code": code, "timeout": timeout_s}, ensure_ascii=True)
    cmd = [
        fanout_bin,
        "--template",
        template,
        "--atespace",
        atespace,
        "--path",
        "/exec",
        "--concurrency",
        "1",
        "--timeout",
        str(float(timeout_s) + 30.0),
        "--input",
        "-",
        "--output",
        "-",
    ]
    proc = subprocess.run(cmd, input=payload + "\n", capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return _failure_result(
            f"substrate-fanout failed: {proc.stderr.strip()[-1000:]}",
            failure_score=failure_score,
        )
    rec = json.loads(proc.stdout.splitlines()[0])
    return _parse_payload(
        str(rec.get("stdout") or ""),
        str(rec.get("stderr") or ""),
        failure_score=failure_score,
    )


@dataclass(frozen=True)
class SandboxedEvaluator:
    """Picklable OpenEvolve evaluator wrapping any user `evaluator.py` in a sandbox."""

    evaluator_path: str
    backend: EvalSandboxKind = "docker"
    program_filename: str = "solution.py"
    image: str = "python:3.12-slim"
    template: str = "py-eval-v1"
    atespace: str = DEFAULT_ATESPACE
    timeout_s: float = 60.0
    fanout_bin: str = "substrate-fanout"
    feature_dimensions: tuple[str, ...] = ()
    failure_score: float = DEFAULT_FAILURE_SCORE
    run_id: str = ""
    events_jsonl: str = ""
    otlp_endpoint: str = ""
    service_name: str = ""
    baseline_score: float | None = None

    def __call__(self, program_path: str) -> EvaluationResult:
        start_ns = time.time_ns()
        t0 = time.monotonic()
        eval_src = Path(self.evaluator_path).read_text(encoding="utf-8")
        prog_src = Path(program_path).read_text(encoding="utf-8")
        if self.backend == "docker":
            res = _run_in_docker(
                eval_src,
                prog_src,
                self.program_filename,
                image=self.image,
                timeout_s=self.timeout_s,
                failure_score=self.failure_score,
            )
        elif self.backend == "substrate":
            res = _run_in_substrate(
                eval_src,
                prog_src,
                self.program_filename,
                template=self.template,
                atespace=self.atespace,
                timeout_s=self.timeout_s,
                fanout_bin=self.fanout_bin,
                failure_score=self.failure_score,
            )
        else:
            raise ValueError(f"Unsupported eval sandbox backend: {self.backend!r}")
        for dim in self.feature_dimensions:
            res.metrics.setdefault(dim, 0.0)
        wall_s = time.monotonic() - t0
        emitter = get_cached_emitter(
            otlp_endpoint=self.otlp_endpoint or None,
            service_name=self.service_name or None,
            events_jsonl=self.events_jsonl or None,
            run_id=self.run_id,
        )
        _emit_eval_span(
            emitter=emitter,
            backend=self.backend,
            run_id=self.run_id,
            result=res,
            program_source=prog_src,
            wall_s=wall_s,
            start_ns=start_ns,
            end_ns=time.time_ns(),
            baseline_score=self.baseline_score,
        )
        return res


def check_evaluator_parity(
    program_path: Path,
    evaluator_path: Path,
    *,
    backend: EvalSandboxKind = "docker",
    image: str = "python:3.12-slim",
    template: str = "py-eval-v1",
    atespace: str = DEFAULT_ATESPACE,
    timeout_s: float = 60.0,
    tol: float = 1e-9,
    failure_score: float = DEFAULT_FAILURE_SCORE,
) -> dict[str, Any]:
    """Compare local vs sandboxed evaluation scores on any OpenEvolve problem."""
    local_res = run_evaluator_local(
        evaluator_path, program_path, timeout_s=timeout_s, failure_score=failure_score
    )
    remote_ev = SandboxedEvaluator(
        evaluator_path=str(evaluator_path),
        backend=backend,
        program_filename=program_path.name,
        image=image,
        template=template,
        atespace=atespace,
        timeout_s=timeout_s,
        failure_score=failure_score,
    )
    remote_res = remote_ev(str(program_path))
    local_failed = local_res.artifacts.get("eval_failed") == "true"
    remote_failed = remote_res.artifacts.get("eval_failed") == "true"
    ls = float(local_res.metrics.get("combined_score", failure_score))
    rs = float(remote_res.metrics.get("combined_score", failure_score))
    delta = abs(ls - rs)
    return {
        "program": str(program_path),
        "evaluator": str(evaluator_path),
        "backend": backend,
        "local_score": ls,
        "remote_score": rs,
        "local_failed": local_failed,
        "remote_failed": remote_failed,
        "delta": delta,
        "passed": (not local_failed) and (not remote_failed) and (delta <= tol),
    }


def load_evaluator_callable(evaluator_path: Path) -> Any:
    """Quick helper verifying an evaluator file defines `evaluate`."""
    spec = importlib.util.spec_from_file_location("evoswarm_check_eval", evaluator_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load evaluator module from {evaluator_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "evaluate"):
        raise ValueError(f"{evaluator_path} must define evaluate(program_path)")
    return mod.evaluate
