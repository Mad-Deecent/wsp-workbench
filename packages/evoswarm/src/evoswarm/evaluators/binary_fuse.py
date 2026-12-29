"""Generic remote substrate evaluator bridge for ``binary-fuse-eval-v1``.

Spawns one isolated ephemeral zero-egress actor per candidate evaluation (with
optional bounded concurrency via :class:`concurrent.futures.ThreadPoolExecutor`),
submits candidate headers matching the template's exact HTTP contract
(``GET /healthz``, ``POST /exec`` with ``{"id", "files", "split", "include_raw"}``),
parses scores and metrics, classifies failures, emits telemetry spans, and
guarantees strict ``finally:`` teardown of every spawned actor even on errors or
timeouts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import select
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openevolve.evaluation_result import EvaluationResult

from evoswarm.sandboxes.substrate import DEFAULT_ATESPACE, _ate_prefix
from evoswarm.telemetry import (
    SPAN_KIND_CLIENT,
    STATUS_ERROR,
    STATUS_OK,
    TelemetryEmitter,
    classify_eval_error,
    get_cached_emitter,
)

DEFAULT_BFF_TEMPLATE = os.environ.get("EVOSWARM_BFF_TEMPLATE", "binary-fuse-eval-v1")
DEFAULT_BFF_SPLIT = os.environ.get("EVOSWARM_BFF_SPLIT", "train")
DEFAULT_BFF_FAILURE_SCORE = -1e9
ALLOWED_BFF_FILES = frozenset({"binaryfusefilter.h", "xorfilter.h"})
MAX_BFF_FILE_BYTES = 512 * 1024
MAX_BFF_TOTAL_BYTES = 1024 * 1024
_PROXY_READY_RE = re.compile(rb"Proxying 127\.0\.0\.1:(\d+) ->")
logger = logging.getLogger(__name__)


def _is_not_found_error(detail: str) -> bool:
    low = (detail or "").lower()
    return "not found" in low or "notfound" in low or "does not exist" in low


def _default_kubectl_ate_bin() -> str:
    return os.environ.get("KUBECTL_ATE_BIN") or shutil.which("kubectl-ate") or "kubectl-ate"


def _make_actor_name(candidate_id: str, *, run_id: str = "") -> str:
    run_slug = re.sub(r"[^a-z0-9-]+", "-", (run_id or "").lower()).strip("-")[:10]
    cand_slug = re.sub(r"[^a-z0-9-]+", "-", (candidate_id or "cand").lower()).strip("-")[:10]
    nonce = uuid.uuid4().hex[:8]
    parts = ["evoswarm", "eval"]
    if run_slug:
        parts.append(run_slug)
    if cand_slug:
        parts.append(cand_slug)
    parts.append(nonce)
    return "-".join(parts)[:48].rstrip("-")


def _candidate_sha256(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(files[name].encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def validate_bff_files(files: dict[str, str]) -> dict[str, str]:
    """Validate candidate header map against the template's exact allowlist and size caps."""
    if not isinstance(files, dict) or not files:
        raise ValueError("files must be a non-empty mapping of header filename to source")
    cleaned: dict[str, str] = {}
    total_bytes = 0
    for name, content in files.items():
        if name not in ALLOWED_BFF_FILES:
            raise ValueError(
                f"disallowed file {name!r}; allowed: {sorted(ALLOWED_BFF_FILES)}"
            )
        if not isinstance(content, str):
            raise TypeError(f"file content for {name!r} must be a string")
        encoded_len = len(content.encode("utf-8"))
        if encoded_len > MAX_BFF_FILE_BYTES:
            raise ValueError(f"file {name!r} exceeds {MAX_BFF_FILE_BYTES} bytes")
        total_bytes += encoded_len
        if total_bytes > MAX_BFF_TOTAL_BYTES:
            raise ValueError(f"total files exceed {MAX_BFF_TOTAL_BYTES} bytes")
        cleaned[name] = content
    return cleaned


def _safe_finite_float(val: Any) -> float | None:
    """Convert non-bool int/float to a finite float, returning ``None`` on overflow or non-finite values."""
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (OverflowError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _extract_ratio_score(metrics: dict[str, Any]) -> float | None:
    """Extract side-by-side C vs R ratio if reported directly in ``metrics``."""
    for key in ("c_vs_r_ratio", "ratio_score", "speedup_ratio", "ratio"):
        fval = _safe_finite_float(metrics.get(key))
        if fval is not None:
            return fval
    cand = _safe_finite_float(metrics.get("candidate_score"))
    ref = _safe_finite_float(metrics.get("reference_score"))
    if cand is not None and ref is not None and ref > 0:
        ratio = cand / ref
        return ratio if math.isfinite(ratio) else None
    return None


def _classify_bff_error(
    *,
    http_status: int | None,
    error: str,
    status_msg: str,
    correctness_passed: bool,
) -> str:
    if http_status == 400:
        return "invalid_request"
    if http_status == 403:
        return "forbidden"
    if http_status == 429:
        return "evaluator_busy"
    if http_status is not None and http_status >= 500:
        return "infra_error"
    combined = f"{error}\n{status_msg}".strip()
    if combined:
        classified = classify_eval_error(combined, eval_failed=True)
        if classified != "eval_error":
            return classified
        low = combined.lower()
        if any(tok in low for tok in ("gcc", "g++", "clang", "c++", "header")):
            return "compile_error"
    if not correctness_passed:
        return "correctness_failed"
    return "eval_error" if error else ""


@dataclass(frozen=True)
class BinaryFuseResult:
    """Parsed evaluation output from a ``binary-fuse-eval-v1`` actor."""

    candidate_id: str
    raw_score: float
    beats_reference: bool
    correctness_passed: bool
    eval_failed: bool
    error_class: str
    error: str
    status: str
    wall_s: float
    candidate_sha256: str
    split: str
    metrics: dict[str, Any] = field(default_factory=dict)
    measurement_sha256: str | None = None
    calibration_verified: bool = False
    actor_name: str = ""
    score_delta: float | None = None
    c_vs_r_ratio: float | None = None
    http_status: int | None = None
    teardown_error: str = ""

    def to_evaluation_result(
        self, *, failure_score: float = DEFAULT_BFF_FAILURE_SCORE
    ) -> EvaluationResult:
        """Convert to an OpenEvolve ``EvaluationResult``."""
        finite_raw_opt = _safe_finite_float(self.raw_score)
        raw_score_is_finite = finite_raw_opt is not None
        failed = self.eval_failed or (not raw_score_is_finite)
        finite_raw = finite_raw_opt if finite_raw_opt is not None else 0.0
        combined = failure_score if failed else finite_raw
        wall_opt = _safe_finite_float(self.wall_s)
        ratio_opt = _safe_finite_float(self.c_vs_r_ratio)
        out_metrics: dict[str, float] = {
            "combined_score": float(combined),
            "raw_score": float(finite_raw),
            "beats_reference": 1.0 if (self.beats_reference and not failed) else 0.0,
            "correctness_passed": 1.0 if (self.correctness_passed and not failed) else 0.0,
            "wall_s": wall_opt if wall_opt is not None else 0.0,
        }
        if ratio_opt is not None:
            out_metrics["c_vs_r_ratio"] = ratio_opt
        for k, v in self.metrics.items():
            fv = _safe_finite_float(v)
            if fv is not None:
                out_metrics.setdefault(str(k), fv)
        artifacts: dict[str, str] = {
            "candidate_id": self.candidate_id,
            "candidate_sha256": self.candidate_sha256,
            "split": self.split,
            "status": self.status[:1500],
        }
        if self.measurement_sha256:
            artifacts["measurement_sha256"] = self.measurement_sha256
        if self.teardown_error:
            artifacts["teardown_error"] = self.teardown_error[:1500]
        if failed:
            artifacts["eval_failed"] = "true"
            artifacts["error_class"] = self.error_class or "infra_error"
            if self.error:
                artifacts["error"] = self.error[:1500]
            elif not raw_score_is_finite:
                artifacts["error"] = f"non-finite raw_score: {self.raw_score!r}"
        return EvaluationResult(metrics=out_metrics, artifacts=artifacts)


class BinaryFuseEvaluator:
    """Remote ephemeral-actor evaluator for ``binary-fuse-eval-v1``.

    Zero cluster-specific hostnames, namespaces, or paths are hardcoded; every
    runtime binding is configurable via constructor arguments or environment
    variables (``EVOSWARM_ATESPACE``, ``EVOSWARM_BFF_TEMPLATE``,
    ``EVOSWARM_BFF_SPLIT``, ``KUBECTL_ATE_BIN``, ``SUBSTRATE_KUBE_CONTEXT``,
    ``OTEL_EXPORTER_OTLP_ENDPOINT``, ``OTEL_SERVICE_NAME``,
    ``EVOSWARM_EVENTS_JSONL``).
    """

    def __init__(
        self,
        *,
        atespace: str | None = None,
        namespace: str | None = None,
        template: str | None = None,
        tag: str = "",
        kubectl_ate_bin: str | None = None,
        context: str | None = None,
        kubeconfig: str | None = None,
        endpoint: str | None = None,
        token_file: str | None = None,
        worker_class: str = "",
        profile: str = "",
        max_workers: int = 1,
        timeout_s: float = 300.0,
        startup_timeout_s: float = 60.0,
        proxy_ready_timeout_s: float = 30.0,
        teardown_timeout_s: float = 60.0,
        split: str | None = None,
        include_raw: bool = False,
        run_id: str = "",
        baseline_score: float | None = None,
        failure_score: float = DEFAULT_BFF_FAILURE_SCORE,
        telemetry: TelemetryEmitter | None = None,
        events_jsonl: str | Path | None = None,
        otlp_endpoint: str | None = None,
        service_name: str | None = None,
    ) -> None:
        resolved_atespace = atespace or namespace or os.environ.get(
            "EVOSWARM_ATESPACE", DEFAULT_ATESPACE
        )
        self.atespace = resolved_atespace
        self.template = (template or os.environ.get("EVOSWARM_BFF_TEMPLATE", DEFAULT_BFF_TEMPLATE)).strip()
        self.tag = tag.strip()
        self.kubectl_ate_bin = kubectl_ate_bin or _default_kubectl_ate_bin()
        self.context = os.environ.get("SUBSTRATE_KUBE_CONTEXT", "") if context is None else context
        self.kubeconfig = kubeconfig or ""
        self.endpoint = endpoint or ""
        self.token_file = token_file or ""
        self.worker_class = worker_class
        self.profile = profile
        self.max_workers = max(1, int(max_workers))
        self.timeout_s = max(1.0, float(timeout_s))
        self.startup_timeout_s = max(1.0, float(startup_timeout_s))
        self.proxy_ready_timeout_s = max(1.0, float(proxy_ready_timeout_s))
        self.teardown_timeout_s = max(1.0, float(teardown_timeout_s))
        self.split = (split or os.environ.get("EVOSWARM_BFF_SPLIT", DEFAULT_BFF_SPLIT)).strip()
        if self.split not in ("train", "final"):
            raise ValueError(f"Unsupported split {self.split!r}; expected 'train' or 'final'")
        self.include_raw = bool(include_raw)
        self.run_id = run_id
        self.baseline_score = baseline_score
        self.failure_score = float(failure_score)
        self._telemetry = telemetry
        self._events_jsonl = str(events_jsonl) if events_jsonl else ""
        self._otlp_endpoint = otlp_endpoint or ""
        self._service_name = service_name or ""

    def _ate_cmd(self, *args: str) -> list[str]:
        cmd = _ate_prefix(self.kubectl_ate_bin, self.context)
        if self.kubeconfig:
            cmd.append(f"--kubeconfig={self.kubeconfig}")
        if self.endpoint:
            cmd.append(f"--endpoint={self.endpoint}")
        if self.token_file:
            cmd.append(f"--token-file={self.token_file}")
        cmd.extend(args)
        return cmd

    def _run_ate(
        self, *args: str, check: bool = True, timeout_s: float = 120.0
    ) -> subprocess.CompletedProcess[str]:
        cmd = self._ate_cmd(*args)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if check and proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"kubectl-ate {' '.join(args)} failed (rc={proc.returncode}): {detail}"
            )
        return proc

    def _start_proxy(self, actor_name: str) -> tuple[subprocess.Popen[bytes], int]:
        cmd = self._ate_cmd(
            "proxy",
            "actor",
            actor_name,
            "0:80",
            "-a",
            self.atespace,
            "--address=127.0.0.1",
        )
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        deadline = time.monotonic() + self.proxy_ready_timeout_s
        try:
            assert proc.stderr is not None
            while time.monotonic() < deadline:
                remaining = max(0.05, deadline - time.monotonic())
                ready, _, _ = select.select([proc.stderr], [], [], remaining)
                if not ready:
                    break
                line = proc.stderr.readline()
                if not line:
                    break
                match = _PROXY_READY_RE.search(line)
                if match:
                    return proc, int(match.group(1))
        except Exception:
            self._stop_proxy(proc)
            raise
        self._stop_proxy(proc)
        raise TimeoutError(
            f"Timed out starting kubectl-ate proxy for actor {actor_name} "
            f"after {self.proxy_ready_timeout_s}s"
        )

    @staticmethod
    def _stop_proxy(proc: subprocess.Popen[bytes]) -> None:
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except (subprocess.TimeoutExpired, OSError) as exc:
                    logger.warning("kubectl-ate proxy did not exit after kill: %s", exc)
        except OSError as exc:
            logger.warning("failed stopping kubectl-ate proxy: %s", exc)

    def _teardown_actor(self, actor_name: str, *, allow_not_found: bool = False) -> str:
        errors: list[str] = []
        for action, args in (
            ("suspend", ("suspend", "actor", actor_name, "-a", self.atespace, "--mode=sync")),
            ("delete", ("delete", "actor", actor_name, "-a", self.atespace)),
        ):
            try:
                proc = self._run_ate(*args, check=False, timeout_s=self.teardown_timeout_s)
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()
                    if allow_not_found and _is_not_found_error(detail):
                        continue
                    msg = f"{action} actor {actor_name} failed (rc={proc.returncode}): {detail}"
                    if action == "delete":
                        errors.append(msg)
                    logger.warning(msg)
            except (subprocess.SubprocessError, OSError) as exc:
                msg = f"{action} actor {actor_name} raised {type(exc).__name__}: {exc}"
                if action == "delete":
                    errors.append(msg)
                logger.warning(msg)
        return "; ".join(errors)

    def _wait_healthz(self, port: int, *, timeout_s: float) -> dict[str, Any]:
        url = f"http://127.0.0.1:{port}/healthz"
        deadline = time.monotonic() + max(0.5, timeout_s)
        last_err = ""
        while time.monotonic() < deadline:
            remaining = max(0.5, min(5.0, deadline - time.monotonic()))
            try:
                with urllib.request.urlopen(url, timeout=remaining) as resp:
                    raw = resp.read()
                    data = json.loads(raw.decode("utf-8"))
                    if resp.status == 200 and data.get("calibration_verified") is True:
                        return data
                    last_err = str(data.get("calibration_error") or f"status={resp.status}")
                    if data.get("calibration_verified") is False and data.get("calibration_error"):
                        raise RuntimeError(f"calibration_not_verified: {last_err}")
            except urllib.error.HTTPError as exc:
                raw = exc.read()
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    data = {}
                err_detail = str(data.get("calibration_error") or data.get("error") or f"status={exc.code}")
                last_err = err_detail
                if exc.code == 503 and (
                    data.get("calibration_verified") is False or data.get("calibration_error")
                ):
                    raise RuntimeError(f"calibration_not_verified: {err_detail}") from exc
            except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = str(exc)
            time.sleep(min(0.25, max(0.01, deadline - time.monotonic())))
        raise TimeoutError(f"Actor /healthz not ready after {timeout_s:.1f}s: {last_err}")

    def _post_exec(
        self, port: int, payload: dict[str, Any], *, timeout_s: float
    ) -> tuple[int, dict[str, Any]]:
        url = f"http://127.0.0.1:{port}/exec"
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
                return int(resp.status), json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                data = {"error": raw.decode("utf-8", errors="replace")[:1000]}
            return int(exc.code), data

    def _resolve_telemetry(self) -> TelemetryEmitter | None:
        if self._telemetry is not None:
            return self._telemetry
        return get_cached_emitter(
            otlp_endpoint=self._otlp_endpoint or None,
            service_name=self._service_name or None,
            events_jsonl=self._events_jsonl or None,
            run_id=self.run_id,
        )

    def _emit_result(
        self,
        result: BinaryFuseResult,
        *,
        start_ns: int,
        end_ns: int,
        iteration: int | None = None,
        diff_novelty: float | None = None,
        parent_traceparent: str | None = None,
    ) -> None:
        emitter = self._resolve_telemetry()
        if emitter is None:
            return
        attrs: dict[str, Any] = {
            "evoswarm.run_id": self.run_id,
            "evoswarm.component": "binary_fuse_evaluator",
            "evoswarm.template": self.template,
            "evoswarm.split": result.split,
            "evoswarm.candidate_id": result.candidate_id,
            "score": result.raw_score,
            "eval_failed": result.eval_failed,
            "error_class": result.error_class,
            "candidate_sha256": result.candidate_sha256,
            "wall_s": result.wall_s,
            "beats_reference": result.beats_reference,
            "correctness_passed": result.correctness_passed,
            "calibration_verified": result.calibration_verified,
            "actor_name": result.actor_name,
        }
        if iteration is not None:
            attrs["evoswarm.iter"] = iteration
        if result.score_delta is not None:
            attrs["score_delta"] = result.score_delta
        if result.c_vs_r_ratio is not None:
            attrs["c_vs_r_ratio"] = result.c_vs_r_ratio
        if diff_novelty is not None:
            attrs["diff_novelty"] = diff_novelty
        if self.worker_class:
            attrs["evoswarm.worker_class"] = self.worker_class
        if self.profile:
            attrs["evoswarm.profile"] = self.profile
        if result.http_status is not None:
            attrs["http.status_code"] = result.http_status
        if result.teardown_error:
            attrs["teardown_error"] = result.teardown_error[:1000]
            attrs["teardown_failed"] = True
        emitter.record_span(
            "evoswarm.eval.binary_fuse",
            attributes=attrs,
            parent_traceparent=parent_traceparent,
            kind=SPAN_KIND_CLIENT,
            status_code=STATUS_ERROR if result.eval_failed else STATUS_OK,
            error_message=result.error if result.eval_failed else "",
            start_ns=start_ns,
            end_ns=end_ns,
        )

    def evaluate_files(
        self,
        files: dict[str, str],
        *,
        candidate_id: str | None = None,
        iteration: int | None = None,
        baseline_score: float | None = None,
        diff_novelty: float | None = None,
        parent_traceparent: str | None = None,
    ) -> BinaryFuseResult:
        """Evaluate a candidate header mapping in a fresh ephemeral actor."""
        cid = candidate_id or f"cand-{uuid.uuid4().hex[:8]}"
        start_ns = time.time_ns()
        t0 = time.monotonic()
        eff_baseline = self.baseline_score if baseline_score is None else baseline_score

        try:
            clean_files = validate_bff_files(files)
        except (ValueError, TypeError) as exc:
            wall_s = round(time.monotonic() - t0, 3)
            sha = hashlib.sha256(
                json.dumps(files, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            res = BinaryFuseResult(
                candidate_id=cid,
                raw_score=0.0,
                beats_reference=False,
                correctness_passed=False,
                eval_failed=True,
                error_class="invalid_request",
                error=str(exc),
                status="invalid_request",
                wall_s=wall_s,
                candidate_sha256=sha,
                split=self.split,
            )
            self._emit_result(
                res,
                start_ns=start_ns,
                end_ns=time.time_ns(),
                iteration=iteration,
                diff_novelty=diff_novelty,
                parent_traceparent=parent_traceparent,
            )
            return res

        cand_sha = _candidate_sha256(clean_files)
        actor_name = _make_actor_name(cid, run_id=self.run_id)
        actor_attempted = False
        actor_created = False
        proxy_proc: subprocess.Popen[bytes] | None = None
        teardown_error = ""
        deadline = t0 + self.timeout_s
        http_status: int | None = None

        try:
            create_args = [
                "create",
                "actor",
                actor_name,
                "-a",
                self.atespace,
            ]
            if self.tag:
                create_args.append(f"--tag={self.tag}")
            else:
                create_args.append(f"--template={self.template}")

            actor_attempted = True
            self._run_ate(
                *create_args,
                check=True,
                timeout_s=max(1.0, deadline - time.monotonic()),
            )
            actor_created = True
            self._run_ate(
                "resume",
                "actor",
                actor_name,
                "-a",
                self.atespace,
                check=True,
                timeout_s=max(1.0, deadline - time.monotonic()),
            )
            proxy_proc, port = self._start_proxy(actor_name)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"evaluation timed out after {self.timeout_s}s")
            health = self._wait_healthz(port, timeout_s=min(self.startup_timeout_s, remaining))

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"evaluation timed out after {self.timeout_s}s")
            payload = {
                "id": cid,
                "files": clean_files,
                "split": self.split,
                "include_raw": self.include_raw,
            }
            http_status, data = self._post_exec(port, payload, timeout_s=remaining)
            wall_s = round(time.monotonic() - t0, 3)

            if not isinstance(data, dict):
                data = {"error": "invalid_response_body"}
            metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
            raw_val = data.get("raw_score")
            finite_raw_val = _safe_finite_float(raw_val)
            has_finite_score = finite_raw_val is not None
            raw_score = finite_raw_val if finite_raw_val is not None else 0.0
            beats_ref = data.get("beats_reference") is True
            err_msg = str(data.get("error") or "")
            status_msg = str(data.get("status") or "")
            calib_ok = data.get("calibration_verified") is True
            health_sha = health.get("measurement_sha256")
            resp_sha = data.get("measurement_sha256")
            meas_sha = resp_sha if resp_sha is not None else health_sha
            correctness_passed = metrics.get("correctness_passed") is True

            # Strict contract validation before accepting HTTP 200 as a valid evaluation.
            integrity_error = ""
            if http_status == 200 and not err_msg:
                if "id" not in data or not isinstance(data["id"], str) or data["id"] != cid:
                    integrity_error = (
                        f"response id missing or mismatch: expected {cid!r}, got {data.get('id')!r}"
                    )
                elif (
                    "split" not in data
                    or not isinstance(data["split"], str)
                    or data["split"] != self.split
                ):
                    integrity_error = (
                        f"response split missing or mismatch: expected {self.split!r}, "
                        f"got {data.get('split')!r}"
                    )
                elif not calib_ok:
                    integrity_error = "calibration_not_verified"
                elif (
                    not isinstance(health_sha, str)
                    or not health_sha.strip()
                    or not isinstance(resp_sha, str)
                    or not resp_sha.strip()
                    or resp_sha != health_sha
                ):
                    integrity_error = (
                        f"measurement_sha256 missing or mismatch: "
                        f"health={health_sha!r}, exec={resp_sha!r}"
                    )
                elif not has_finite_score:
                    integrity_error = f"invalid or non-finite raw_score: {raw_val!r}"
            if integrity_error:
                err_msg = integrity_error

            eval_failed = (
                (http_status != 200)
                or bool(err_msg)
                or (not calib_ok)
                or (not has_finite_score)
                or (not correctness_passed)
            )
            if integrity_error:
                error_class = "infra_error"
            elif eval_failed:
                error_class = _classify_bff_error(
                    http_status=http_status,
                    error=err_msg,
                    status_msg=status_msg,
                    correctness_passed=correctness_passed,
                )
            else:
                error_class = ""
            score_delta = (
                (raw_score - eff_baseline)
                if (eff_baseline is not None and has_finite_score and not eval_failed)
                else None
            )
            reported_wall = _safe_finite_float(data.get("wall_s"))
            eff_wall = reported_wall if reported_wall is not None else wall_s
            res = BinaryFuseResult(
                candidate_id=cid,
                raw_score=raw_score,
                beats_reference=beats_ref,
                correctness_passed=correctness_passed,
                eval_failed=eval_failed,
                error_class=error_class,
                error=err_msg,
                status=status_msg,
                wall_s=eff_wall,
                candidate_sha256=cand_sha,
                split=str(data.get("split") or self.split),
                metrics=dict(metrics),
                measurement_sha256=str(meas_sha) if meas_sha else None,
                calibration_verified=calib_ok,
                actor_name=actor_name,
                score_delta=score_delta,
                c_vs_r_ratio=_extract_ratio_score(metrics),
                http_status=http_status,
            )
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            wall_s = round(time.monotonic() - t0, 3)
            res = BinaryFuseResult(
                candidate_id=cid,
                raw_score=0.0,
                beats_reference=False,
                correctness_passed=False,
                eval_failed=True,
                error_class="timeout",
                error=str(exc) or f"evaluation timed out after {self.timeout_s}s",
                status="timeout",
                wall_s=wall_s,
                candidate_sha256=cand_sha,
                split=self.split,
                actor_name=actor_name,
                http_status=http_status,
            )
        except Exception as exc:  # noqa: BLE001 - capture infra failures cleanly
            wall_s = round(time.monotonic() - t0, 3)
            res = BinaryFuseResult(
                candidate_id=cid,
                raw_score=0.0,
                beats_reference=False,
                correctness_passed=False,
                eval_failed=True,
                error_class="infra_error",
                error=f"{type(exc).__name__}: {exc}",
                status="infra_error",
                wall_s=wall_s,
                candidate_sha256=cand_sha,
                split=self.split,
                actor_name=actor_name,
                http_status=http_status,
            )
        finally:
            try:
                if proxy_proc is not None:
                    self._stop_proxy(proxy_proc)
            finally:
                if actor_attempted:
                    teardown_error = self._teardown_actor(
                        actor_name, allow_not_found=not actor_created
                    )

        if teardown_error:
            from dataclasses import replace

            res = replace(res, teardown_error=teardown_error)

        self._emit_result(
            res,
            start_ns=start_ns,
            end_ns=time.time_ns(),
            iteration=iteration,
            diff_novelty=diff_novelty,
            parent_traceparent=parent_traceparent,
        )
        return res

    def evaluate_header(
        self,
        header_source: str,
        *,
        filename: str = "binaryfusefilter.h",
        candidate_id: str | None = None,
        iteration: int | None = None,
        baseline_score: float | None = None,
        diff_novelty: float | None = None,
    ) -> BinaryFuseResult:
        """Convenience wrapper submitting a single header file."""
        return self.evaluate_files(
            {filename: header_source},
            candidate_id=candidate_id,
            iteration=iteration,
            baseline_score=baseline_score,
            diff_novelty=diff_novelty,
        )

    def evaluate_batch(
        self,
        candidates: Sequence[tuple[str, dict[str, str]]],
        *,
        baseline_score: float | None = None,
    ) -> list[BinaryFuseResult]:
        """Evaluate ``[(candidate_id, files), ...]`` using up to ``max_workers`` concurrent actors.

        Preserves exact input order in the returned list.
        """
        if not candidates:
            return []
        if self.max_workers <= 1 or len(candidates) == 1:
            return [
                self.evaluate_files(
                    files,
                    candidate_id=cid,
                    iteration=idx,
                    baseline_score=baseline_score,
                )
                for idx, (cid, files) in enumerate(candidates)
            ]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [
                pool.submit(
                    self.evaluate_files,
                    files,
                    candidate_id=cid,
                    iteration=idx,
                    baseline_score=baseline_score,
                )
                for idx, (cid, files) in enumerate(candidates)
            ]
            return [fut.result() for fut in futures]

    def __call__(self, program_path: str) -> EvaluationResult:
        """OpenEvolve-compatible entrypoint accepting a header file or directory."""
        path = Path(program_path)
        if path.is_dir():
            files = {
                name: (path / name).read_text(encoding="utf-8")
                for name in sorted(ALLOWED_BFF_FILES)
                if (path / name).is_file()
            }
        else:
            fname = path.name if path.name in ALLOWED_BFF_FILES else "binaryfusefilter.h"
            files = {fname: path.read_text(encoding="utf-8")}
        return self.evaluate_files(files, candidate_id=path.stem).to_evaluation_result(
            failure_score=self.failure_score
        )


__all__ = [
    "ALLOWED_BFF_FILES",
    "DEFAULT_BFF_FAILURE_SCORE",
    "DEFAULT_BFF_SPLIT",
    "DEFAULT_BFF_TEMPLATE",
    "MAX_BFF_FILE_BYTES",
    "MAX_BFF_TOTAL_BYTES",
    "BinaryFuseEvaluator",
    "BinaryFuseResult",
    "validate_bff_files",
]
