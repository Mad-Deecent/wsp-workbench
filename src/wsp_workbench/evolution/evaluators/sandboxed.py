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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

try:
    from openevolve.evaluation_result import EvaluationResult
except ModuleNotFoundError as exc:
    raise ImportError(
        "Evolution runner requires optional extra 'evolve': install 'wsp-workbench[evolve]'"
    ) from exc

from wsp_workbench.runtime.sandboxes import (
    DEFAULT_ATESPACE,
    DockerSandbox,
    write_file_command,
)
from wsp_workbench.telemetry import (
    OTLP_STATUS_ERROR,
    OTLP_STATUS_OK,
    TelemetryExporter,
    classify_eval_error,
    get_cached_exporter,
)

EvalSandboxKind = Literal["docker", "substrate"]

DEFAULT_FAILURE_SCORE: float = -1e9
_RESULT_PREFIX = "EVOSWARM_EVAL:"
_SUBSTRATE_WRAPPER_OVERHEAD_S = 10.0
_NOISY_STDOUT_PREFIXES = (
    "Running in subprocess",
    "Program path:",
    "Calling run_packing",
    "Results saved",
    "Error saved",
    "EVOSWARM_EVAL:",
    "Subprocess stdout:",
    "Subprocess stderr:",
    "run_packing() returned",
)
_EVAL_STATE_LOCK = threading.Lock()
_EVAL_RUN_STATE: dict[tuple[int, str, str], tuple[int, float | None]] = {}


def extract_stdout_diagnostic(stdout: str, stderr: str = "") -> str:
    """Extract informative constraint/runtime diagnostics from evaluator stdout/stderr."""
    lines: list[str] = []
    for raw in (stdout or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        if any(s.startswith(pfx) for pfx in _NOISY_STDOUT_PREFIXES):
            continue
        lines.append(s)
    if not lines and (stderr or "").strip():
        lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return " | ".join(lines[-4:])[:400]


@dataclass(frozen=True)
class FanoutTask:
    """One isolated Python execution task submitted to `substrate-fanout`."""

    task_id: str
    code: str
    timeout_s: float


@dataclass(frozen=True)
class FanoutRecord:
    """Parsed execution result for a single `FanoutTask`."""

    task_id: str
    stdout: str
    stderr: str
    error: str = ""


class FanoutRunner(Protocol):
    """Injectable runner seam for `substrate-fanout` subprocess execution."""

    def run(
        self,
        cmd: Sequence[str],
        *,
        input_text: str,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[str]: ...


class SubprocessFanoutRunner:
    """Default `FanoutRunner` executing `substrate-fanout` via `subprocess.run`."""

    def run(
        self,
        cmd: Sequence[str],
        *,
        input_text: str,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(cmd),
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )


def _decode_timeout_stream(stream: str | bytes | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return stream


def _wave_timeout_s(tasks: Sequence[FanoutTask], eff_concurrency: int) -> float:
    """Compute a FIFO wave-aware outer timeout covering queued tasks plus headroom."""
    loads = [0.0] * eff_concurrency
    for task in tasks:
        idx = loads.index(min(loads))
        loads[idx] += max(0.0, float(task.timeout_s))
    return max(loads) + 30.0


def _parse_fanout_jsonl(
    proc_stdout: str,
    requested_set: set[str],
) -> dict[str, FanoutRecord]:
    """Parse JSONL fanout output, skipping malformed lines and failing closed on duplicate IDs."""
    parsed: dict[str, FanoutRecord] = {}
    seen_ids: set[str] = set()
    duplicate_ids: set[str] = set()
    for raw_line in proc_stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(rec, dict):
            continue
        rec_id = rec.get("id")
        if not isinstance(rec_id, str) or rec_id not in requested_set:
            continue
        if rec_id in seen_ids:
            duplicate_ids.add(rec_id)
            parsed[rec_id] = FanoutRecord(
                task_id=rec_id,
                stdout="",
                stderr="",
                error="duplicate_result_id",
            )
            continue
        seen_ids.add(rec_id)
        if rec_id in duplicate_ids:
            continue
        rec_err = rec.get("error")
        err_str = str(rec_err)[:1000] if rec_err else ""
        parsed[rec_id] = FanoutRecord(
            task_id=rec_id,
            stdout=str(rec.get("stdout") or ""),
            stderr=str(rec.get("stderr") or ""),
            error=err_str,
        )
    return parsed


def run_substrate_fanout_batch(
    tasks: Sequence[FanoutTask],
    *,
    template: str = "py-eval-v1",
    atespace: str = DEFAULT_ATESPACE,
    concurrency: int = 4,
    outer_timeout_s: float | None = None,
    fanout_bin: str = "substrate-fanout",
    runner: FanoutRunner | None = None,
) -> dict[str, FanoutRecord]:
    """Run a batch of isolated Python tasks via `substrate-fanout` with fail-closed parsing."""
    if not tasks:
        return {}

    requested_ids: list[str] = []
    seen_requested: set[str] = set()
    duplicate_requested: list[str] = []
    for task in tasks:
        if task.task_id in seen_requested:
            duplicate_requested.append(task.task_id)
        seen_requested.add(task.task_id)
        requested_ids.append(task.task_id)
    if duplicate_requested:
        raise ValueError(f"Duplicate fanout task IDs: {sorted(set(duplicate_requested))}")

    requested_set = seen_requested
    eff_concurrency = max(1, min(concurrency, len(tasks)))
    fanout_timeout_s = (
        float(outer_timeout_s)
        if outer_timeout_s is not None
        else _wave_timeout_s(tasks, eff_concurrency)
    )
    cmd = [
        fanout_bin,
        "--template",
        template,
        "--atespace",
        atespace,
        "--path",
        "/exec",
        "--concurrency",
        str(eff_concurrency),
        "--timeout",
        str(fanout_timeout_s),
        "--input",
        "-",
        "--output",
        "-",
    ]
    input_text = (
        "\n".join(
            json.dumps(
                {"id": t.task_id, "code": t.code, "timeout": float(t.timeout_s)},
                ensure_ascii=True,
            )
            for t in tasks
        )
        + "\n"
    )
    active_runner = runner if runner is not None else SubprocessFanoutRunner()
    try:
        proc = active_runner.run(cmd, input_text=input_text, timeout_s=fanout_timeout_s)
    except subprocess.TimeoutExpired as exc:
        err = f"substrate-fanout timed out after {fanout_timeout_s}s"
        partial_stdout = _decode_timeout_stream(exc.stdout)
        partial_stderr = _decode_timeout_stream(exc.stderr)
        parsed = _parse_fanout_jsonl(partial_stdout, requested_set) if partial_stdout else {}
        return {
            tid: parsed.get(
                tid,
                FanoutRecord(task_id=tid, stdout="", stderr=partial_stderr, error=err),
            )
            for tid in requested_ids
        }
    except OSError as exc:
        err = f"substrate-fanout failed to execute: {exc}"
        return {
            tid: FanoutRecord(task_id=tid, stdout="", stderr="", error=err)
            for tid in requested_ids
        }

    proc_stdout = proc.stdout or ""
    proc_stderr = proc.stderr or ""
    if proc.returncode != 0:
        detail = (proc_stderr or proc_stdout).strip()[-1000:]
        err = (
            f"substrate-fanout failed (rc={proc.returncode}): {detail}"
            if detail
            else f"substrate-fanout failed (rc={proc.returncode})"
        )
        return {
            tid: FanoutRecord(task_id=tid, stdout="", stderr=proc_stderr, error=err)
            for tid in requested_ids
        }

    if not proc_stdout.strip():
        detail = proc_stderr.strip()[-1000:]
        err = (
            f"substrate-fanout produced empty output: {detail}"
            if detail
            else "substrate-fanout produced empty output"
        )
        return {
            tid: FanoutRecord(task_id=tid, stdout="", stderr=proc_stderr, error=err)
            for tid in requested_ids
        }

    parsed = _parse_fanout_jsonl(proc_stdout, requested_set)
    stderr_tail = proc_stderr.strip()[-400:]
    missing_error = f"missing_result: {stderr_tail}" if stderr_tail else "missing_result"
    return {
        tid: parsed.get(
            tid,
            FanoutRecord(task_id=tid, stdout="", stderr=proc_stderr, error=missing_error),
        )
        for tid in requested_ids
    }


def _next_eval_cursor(
    run_id: str,
    score: float,
    eval_failed: bool,
    baseline_score: float | None,
    eval_phase: str = "",
) -> tuple[int, float | None]:
    """Track per-(pid, run_id, eval_phase) iteration index and score delta."""
    key = (os.getpid(), run_id, eval_phase)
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
    emitter: TelemetryExporter | None,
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
    eval_phase: str = "",
) -> None:
    if emitter is None:
        return
    eval_failed = result.artifacts.get("eval_failed") == "true"
    raw_score = result.metrics.get("combined_score", 0.0)
    score = float(raw_score) if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score)) else 0.0
    error_text = result.artifacts.get("error", "") if eval_failed else ""
    error_class = classify_eval_error(error_text, eval_failed=eval_failed)
    candidate_sha = hashlib.sha256(program_source.encode("utf-8")).hexdigest()
    auto_iter, score_delta = _next_eval_cursor(
        run_id, score, eval_failed, baseline_score, eval_phase=eval_phase
    )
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
    if eval_phase:
        attrs["evoswarm.eval_phase"] = eval_phase
    if score_delta is not None:
        attrs["score_delta"] = score_delta
    if novelty is not None:
        attrs["diff_novelty"] = novelty
    emitter.record_span(
        "evoswarm.eval.candidate",
        attributes=attrs,
        parent_traceparent=parent_traceparent,
        status_code=OTLP_STATUS_ERROR if eval_failed else OTLP_STATUS_OK,
        error_message=error_text if eval_failed else "",
        start_time_ns=start_ns,
        end_time_ns=end_ns,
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
                raw_artifacts = data.get("artifacts")
                if raw_artifacts is None:
                    raw_artifacts = {}
                if not isinstance(raw_artifacts, dict):
                    break
                artifacts = {str(k): str(v)[:1500] for k, v in raw_artifacts.items()}
                if data.get("failed"):
                    err = artifacts.get("error") or stderr or stdout or "evaluation failed"
                    return _failure_result(err, failure_score=failure_score)
                raw_metrics = data.get("metrics")
                if raw_metrics is None:
                    raw_metrics = {}
                if not isinstance(raw_metrics, dict):
                    break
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
    telemetry: TelemetryExporter | None = None,
    events_jsonl: str | Path | None = None,
    otlp_endpoint: str | None = None,
    service_name: str | None = None,
    run_id: str = "",
    eval_phase: str = "",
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
        else get_cached_exporter(
            otlp_endpoint=otlp_endpoint,
            service_name=service_name,
            events_jsonl=events_jsonl,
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
            eval_phase=eval_phase,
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


def _inner_timeout_s(timeout_s: float) -> int:
    return max(1, math.ceil(float(timeout_s)))


def _build_substrate_eval_code(
    evaluator_source: str,
    program_source: str,
    program_filename: str,
    *,
    timeout_s: float,
) -> str:
    inner_timeout_s = _inner_timeout_s(timeout_s)
    return (
        "import json, subprocess, sys, tempfile\n"
        "from pathlib import Path\n"
        "with tempfile.TemporaryDirectory() as tmp:\n"
        "    d = Path(tmp)\n"
        f"    (d / 'evaluator.py').write_text({evaluator_source!r}, encoding='utf-8')\n"
        f"    (d / {program_filename!r}).write_text({program_source!r}, encoding='utf-8')\n"
        f"    (d / '_runner.py').write_text({_RUNNER_SCRIPT!r}, encoding='utf-8')\n"
        "    try:\n"
        "        p = subprocess.run(\n"
        f"            [sys.executable, '-I', '-B', str(d / '_runner.py'), str(d / 'evaluator.py'), str(d / {program_filename!r})],\n"
        "            capture_output=True,\n"
        "            text=True,\n"
        f"            timeout={inner_timeout_s},\n"
        "        )\n"
        "        sys.stdout.write(p.stdout)\n"
        "        sys.stderr.write(p.stderr)\n"
        "    except subprocess.TimeoutExpired:\n"
        "        payload = {\n"
        "            'metrics': {},\n"
        f"            'artifacts': {{'error': 'evaluation timed out after {inner_timeout_s}s', 'eval_failed': 'true'}},\n"
        "            'failed': True,\n"
        "        }\n"
        f"        print({_RESULT_PREFIX!r} + json.dumps(payload))\n"
    )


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
    runner: FanoutRunner | None = None,
) -> EvaluationResult:
    inner_timeout_s = _inner_timeout_s(timeout_s)
    task = FanoutTask(
        task_id="eval",
        code=_build_substrate_eval_code(
            evaluator_source,
            program_source,
            program_filename,
            timeout_s=inner_timeout_s,
        ),
        timeout_s=float(inner_timeout_s) + _SUBSTRATE_WRAPPER_OVERHEAD_S,
    )
    rec = run_substrate_fanout_batch(
        [task],
        template=template,
        atespace=atespace,
        concurrency=1,
        fanout_bin=fanout_bin,
        runner=runner,
    )["eval"]
    if rec.error:
        return _failure_result(rec.error, failure_score=failure_score)
    return _parse_payload(rec.stdout, rec.stderr, failure_score=failure_score)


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
    eval_phase: str = ""

    def evaluate_source(
        self,
        program_source: str,
        *,
        runner: FanoutRunner | None = None,
    ) -> EvaluationResult:
        """Evaluate an in-memory program source string inside the configured sandbox."""
        start_ns = time.time_ns()
        t0 = time.monotonic()
        eval_src = Path(self.evaluator_path).read_text(encoding="utf-8")
        if self.backend == "docker":
            res = _run_in_docker(
                eval_src,
                program_source,
                self.program_filename,
                image=self.image,
                timeout_s=self.timeout_s,
                failure_score=self.failure_score,
            )
        elif self.backend == "substrate":
            res = _run_in_substrate(
                eval_src,
                program_source,
                self.program_filename,
                template=self.template,
                atespace=self.atespace,
                timeout_s=self.timeout_s,
                fanout_bin=self.fanout_bin,
                failure_score=self.failure_score,
                runner=runner,
            )
        else:
            raise ValueError(f"Unsupported eval sandbox backend: {self.backend!r}")
        for dim in self.feature_dimensions:
            res.metrics.setdefault(dim, 0.0)
        wall_s = time.monotonic() - t0
        emitter = get_cached_exporter(
            otlp_endpoint=self.otlp_endpoint or None,
            service_name=self.service_name or None,
            events_jsonl=self.events_jsonl or None,
        )
        _emit_eval_span(
            emitter=emitter,
            backend=self.backend,
            run_id=self.run_id,
            result=res,
            program_source=program_source,
            wall_s=wall_s,
            start_ns=start_ns,
            end_ns=time.time_ns(),
            baseline_score=self.baseline_score,
            eval_phase=self.eval_phase,
        )
        return res

    def evaluate_sources_batch(
        self,
        programs: Sequence[tuple[str, str]],
        *,
        concurrency: int = 4,
        runner: FanoutRunner | None = None,
    ) -> dict[str, EvaluationResult]:
        """Evaluate `(key, program_source)` pairs in a single substrate fanout batch or per-item Docker runs."""
        if not programs:
            return {}
        seen_keys: set[str] = set()
        duplicate_keys: list[str] = []
        for key, _ in programs:
            if key in seen_keys:
                duplicate_keys.append(key)
            seen_keys.add(key)
        if duplicate_keys:
            raise ValueError(f"Duplicate program keys: {sorted(set(duplicate_keys))}")

        if self.backend == "docker":
            return {
                key: self.evaluate_source(program_source, runner=runner)
                for key, program_source in programs
            }
        if self.backend != "substrate":
            raise ValueError(f"Unsupported eval sandbox backend: {self.backend!r}")

        start_ns = time.time_ns()
        t0 = time.monotonic()
        eval_src = Path(self.evaluator_path).read_text(encoding="utf-8")
        inner_timeout_s = _inner_timeout_s(self.timeout_s)
        task_timeout_s = float(inner_timeout_s) + _SUBSTRATE_WRAPPER_OVERHEAD_S
        tasks = [
            FanoutTask(
                task_id=key,
                code=_build_substrate_eval_code(
                    eval_src,
                    program_source,
                    self.program_filename,
                    timeout_s=inner_timeout_s,
                ),
                timeout_s=task_timeout_s,
            )
            for key, program_source in programs
        ]
        records = run_substrate_fanout_batch(
            tasks,
            template=self.template,
            atespace=self.atespace,
            concurrency=concurrency,
            fanout_bin=self.fanout_bin,
            runner=runner,
        )
        wall_s = time.monotonic() - t0
        end_ns = time.time_ns()
        emitter = get_cached_exporter(
            otlp_endpoint=self.otlp_endpoint or None,
            service_name=self.service_name or None,
            events_jsonl=self.events_jsonl or None,
        )
        out: dict[str, EvaluationResult] = {}
        for key, program_source in programs:
            rec = records[key]
            if rec.error:
                res = _failure_result(rec.error, failure_score=self.failure_score)
            else:
                try:
                    res = _parse_payload(rec.stdout, rec.stderr, failure_score=self.failure_score)
                except Exception as exc:  # noqa: BLE001
                    res = _failure_result(
                        f"evaluation payload parse error: {exc}",
                        failure_score=self.failure_score,
                    )
            for dim in self.feature_dimensions:
                res.metrics.setdefault(dim, 0.0)
            _emit_eval_span(
                emitter=emitter,
                backend=self.backend,
                run_id=self.run_id,
                result=res,
                program_source=program_source,
                wall_s=wall_s,
                start_ns=start_ns,
                end_ns=end_ns,
                baseline_score=self.baseline_score,
                eval_phase=self.eval_phase,
            )
            out[key] = res
        return out

    def __call__(self, program_path: str) -> EvaluationResult:
        prog_src = Path(program_path).read_text(encoding="utf-8")
        return self.evaluate_source(prog_src)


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
