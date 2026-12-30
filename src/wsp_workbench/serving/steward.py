"""Background telemetry drift/outlier watcher and canary-gated Level A live steward."""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from wsp_workbench.serving.admin_client import (
    CartridgeAdminClient,
    HttpCartridgeAdminClient,
    validate_swap_response,
)
from wsp_workbench.serving.cartridge_id import derive_cartridge_identity
from wsp_workbench.serving.proxy import RouteFrozenError
from wsp_workbench.weights.schema import LayerProfileSpec, RecipeSpec

if TYPE_CHECKING:
    import numpy as np

    from wsp_workbench.serving.ensemble import CanaryGateSpec, EnsembleSpec


def _require_numpy() -> Any:
    """Lazily import NumPy gated behind `[drift]`."""
    try:
        import numpy
    except ImportError as exc:
        raise ImportError(
            "GMM outlier detection requires optional extra 'drift': install 'wsp-workbench[drift]'"
        ) from exc
    return numpy


def _require_compile() -> tuple[Any, Any, Any]:
    """Lazily import recipe compiler dependencies gated behind `[compile]`."""
    try:
        from wsp_workbench.weights.core import compile_delta, resolve_donor_bases
        from wsp_workbench.weights.exporters import get_exporter
    except ImportError as exc:
        raise ImportError(
            "Recipe compilation requires optional extra 'compile': install 'wsp-workbench[compile]'"
        ) from exc
    return compile_delta, resolve_donor_bases, get_exporter

logger = logging.getLogger(__name__)


_CANARY_REPORT_RE = re.compile(r"^canary-([0-9]+)-.*\.json$")


def _scan_max_step_seq(report_dir: Path) -> int:
    """Return the highest canary report sequence number present in `report_dir`.

    Propagates `OSError` if directory enumeration or matching-entry inspection
    fails so initialization fails closed instead of resetting `_step_seq` and
    risking overwriting earlier canary reports.
    """
    max_seq = 0
    for entry in report_dir.iterdir():
        match = _CANARY_REPORT_RE.match(entry.name)
        if match is None:
            continue
        if not stat.S_ISREG(entry.stat().st_mode):
            continue
        max_seq = max(max_seq, int(match.group(1)))
    return max_seq


def _try_expected_lora_name(route_name: str, cartridge_dir: Path | None) -> str | None:
    if cartridge_dir is None or not cartridge_dir.is_dir():
        return None
    if not ((cartridge_dir / "adapter_model.safetensors").is_file() and (cartridge_dir / "adapter_config.json").is_file()):
        return None
    try:
        return derive_cartridge_identity(route_name, cartridge_dir).lora_name
    except OSError:
        return None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Persist JSON atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return path


@dataclass(frozen=True)
class TurnObservation:
    """One normalized inference/eval turn consumed by drift and outlier detectors."""

    trace_id: str = ""
    completion_tokens: float = 0.0
    latency_s: float = 0.0
    score_delta: float = 0.0
    diff_novelty: float = 0.0
    truncated: bool = False
    tokens_per_eval: float | None = None
    error_class: str = ""
    finish_reason: str = ""

    @classmethod
    def from_event(cls, event: dict[str, Any]) -> TurnObservation:
        """Build a `TurnObservation` from a `wsp proxy` `events.jsonl` record."""
        finish_reasons = event.get("gen_ai.response.finish_reasons") or event.get("finish_reasons") or []
        if isinstance(finish_reasons, str):
            finish_reasons = [finish_reasons]
        first_reason = str(finish_reasons[0]) if finish_reasons else str(event.get("finish_reason") or "")
        out_tokens = float(event.get("gen_ai.usage.output_tokens", event.get("completion_tokens", 0.0)) or 0.0)
        raw_tpe = event.get("tokens_per_eval")
        tpe = float(raw_tpe) if raw_tpe is not None else out_tokens
        truncated = bool(event.get("truncated", first_reason == "length"))
        return cls(
            trace_id=str(event.get("trace_id") or ""),
            completion_tokens=out_tokens,
            latency_s=float(event.get("wsp.latency_s", event.get("latency_s", 0.0)) or 0.0),
            score_delta=float(event.get("score_delta", 0.0) or 0.0),
            diff_novelty=float(event.get("diff_novelty", 0.0) or 0.0),
            truncated=truncated,
            tokens_per_eval=tpe,
            error_class=str(event.get("wsp.error_class") or event.get("error_class") or ""),
            finish_reason=first_reason,
        )


@dataclass
class _PHMetricState:
    direction: float  # +1.0 for upward drift, -1.0 for downward drift
    alpha: float
    ph_delta: float
    ph_threshold: float
    warmup: int
    reset_on_trip: bool = True
    count: int = 0
    ewma: float = 0.0
    baseline_mean: float = 0.0
    cum_sum: float = 0.0
    min_cum_sum: float = 0.0

    def reset_accumulator(self) -> None:
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0

    def reset(self) -> None:
        self.count = 0
        self.ewma = 0.0
        self.baseline_mean = 0.0
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0

    def update(self, raw_value: float) -> tuple[bool, dict[str, float]]:
        val = float(raw_value)
        if not math.isfinite(val):
            return False, {
                "value": val,
                "ewma": self.ewma,
                "baseline": self.baseline_mean,
                "ph_stat": self.cum_sum - self.min_cum_sum,
                "threshold": self.ph_threshold,
            }
        self.count += 1
        if self.count == 1:
            self.ewma = val
            self.baseline_mean = val
        else:
            self.ewma = self.alpha * val + (1.0 - self.alpha) * self.ewma

        if self.count <= self.warmup:
            self.baseline_mean += (val - self.baseline_mean) / self.count
            return False, {
                "value": val,
                "ewma": self.ewma,
                "baseline": self.baseline_mean,
                "ph_stat": 0.0,
                "threshold": self.ph_threshold,
            }

        directed_diff = self.direction * (val - self.baseline_mean) - self.ph_delta
        self.cum_sum += directed_diff
        self.min_cum_sum = min(self.min_cum_sum, self.cum_sum)
        ph_stat = self.cum_sum - self.min_cum_sum
        tripped = ph_stat > self.ph_threshold
        info = {
            "value": val,
            "ewma": round(self.ewma, 6),
            "baseline": round(self.baseline_mean, 6),
            "ph_stat": round(ph_stat, 6),
            "threshold": self.ph_threshold,
        }
        if tripped and self.reset_on_trip:
            self.reset_accumulator()
        return tripped, info


@dataclass(frozen=True)
class DriftEvent:
    """Result returned by `DriftDetector.update()`."""

    triggered: bool
    metrics: list[str]
    details: dict[str, dict[str, Any]]
    trace_ids: list[str]


class DriftDetector:
    """Deterministic rolling EWMA + Page-Hinkley drift detector for live telemetry streams."""

    def __init__(
        self,
        *,
        alpha: float = 0.2,
        warmup: int = 10,
        error_window: int = 20,
        truncation_threshold: float = 2.0,
        truncation_delta: float = 0.05,
        score_delta_threshold: float = 1.5,
        score_delta_delta: float = 0.05,
        tokens_threshold: float = 400.0,
        tokens_delta: float = 25.0,
        error_conc_threshold: float = 2.0,
        error_conc_delta: float = 0.05,
        trace_buffer_size: int = 16,
        reset_on_trip: bool = True,
    ) -> None:
        self._trunc = _PHMetricState(1.0, alpha, truncation_delta, truncation_threshold, warmup, reset_on_trip)
        self._score = _PHMetricState(-1.0, alpha, score_delta_delta, score_delta_threshold, warmup, reset_on_trip)
        self._tokens = _PHMetricState(1.0, alpha, tokens_delta, tokens_threshold, warmup, reset_on_trip)
        self._error_conc = _PHMetricState(1.0, alpha, error_conc_delta, error_conc_threshold, warmup, reset_on_trip)
        self._error_window: deque[str] = deque(maxlen=max(1, int(error_window)))
        self._recent_traces: deque[str] = deque(maxlen=max(1, int(trace_buffer_size)))
        self.count = 0

    def reset(self) -> None:
        self._trunc.reset()
        self._score.reset()
        self._tokens.reset()
        self._error_conc.reset()
        self._error_window.clear()
        self._recent_traces.clear()
        self.count = 0

    def update(self, obs: TurnObservation) -> DriftEvent:
        self.count += 1
        if obs.trace_id:
            self._recent_traces.append(obs.trace_id)

        err_label = obs.error_class.strip()
        self._error_window.append(err_label)
        err_counts = Counter(e for e in self._error_window if e)
        if err_counts:
            top_err, top_count = err_counts.most_common(1)[0]
            err_conc = top_count / len(self._error_window)
        else:
            top_err, err_conc = "", 0.0

        tpe = obs.completion_tokens if obs.tokens_per_eval is None else obs.tokens_per_eval
        tripped_metrics: list[str] = []
        details: dict[str, dict[str, Any]] = {}

        t_hit, t_info = self._trunc.update(1.0 if obs.truncated else 0.0)
        details["truncation_rate"] = t_info
        if t_hit:
            tripped_metrics.append("truncation_rate")

        s_hit, s_info = self._score.update(obs.score_delta)
        details["score_delta"] = s_info
        if s_hit:
            tripped_metrics.append("score_delta")

        k_hit, k_info = self._tokens.update(tpe)
        details["tokens_per_eval"] = k_info
        if k_hit:
            tripped_metrics.append("tokens_per_eval")

        e_hit, e_info = self._error_conc.update(err_conc)
        e_info_full: dict[str, Any] = {**e_info, "dominant_error_class": top_err}
        details["error_class_concentration"] = e_info_full
        if e_hit:
            tripped_metrics.append("error_class_concentration")

        return DriftEvent(
            triggered=bool(tripped_metrics),
            metrics=tripped_metrics,
            details=details,
            trace_ids=list(self._recent_traces) if tripped_metrics else [],
        )


@dataclass(frozen=True)
class GMMResult:
    """Output of `GMMOutlierDetector.observe()` or `score()`."""

    ready: bool
    is_outlier: bool
    log_likelihood: float | None
    threshold: float | None
    n_observations: int
    component_probs: list[float] | None = None


def _logsumexp(arr: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    np = _require_numpy()
    m = np.max(arr, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True) + 1e-300)
    return res if keepdims else np.squeeze(res, axis=axis)


class GMMOutlierDetector:
    """Pure-numpy diagonal-covariance 2-3 component 4D GMM via EM.

    Features: `[completion_tokens, latency_s, score_delta, diff_novelty]`.
    Graduates automatically once observed turn volume reaches `min_samples` (default 50).
    """

    def __init__(
        self,
        *,
        n_components: int = 3,
        min_samples: int = 50,
        refit_every: int = 50,
        max_iter: int = 50,
        tol: float = 1e-4,
        var_floor: float = 1e-6,
        z_threshold: float = 4.5,
        max_history: int = 1000,
    ) -> None:
        if not (1 <= n_components <= 3):
            raise ValueError(f"n_components must be in [1, 3], got {n_components}.")
        if min_samples < 2:
            raise ValueError(f"min_samples must be >= 2, got {min_samples}.")
        _require_numpy()
        self.n_components = int(n_components)
        self.min_samples = int(min_samples)
        self.refit_every = max(1, int(refit_every))
        self.max_iter = max(1, int(max_iter))
        self.tol = float(tol)
        self.var_floor = max(1e-12, float(var_floor))
        self.z_threshold = float(z_threshold)
        self.max_history = max(self.min_samples, int(max_history))

        self._history: deque[np.ndarray] = deque(maxlen=self.max_history)
        self._n_observations = 0
        self._fitted = False
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._means: np.ndarray | None = None
        self._vars: np.ndarray | None = None
        self._ll_threshold: float | None = None

    @property
    def ready(self) -> bool:
        return self._fitted

    @property
    def n_observations(self) -> int:
        return self._n_observations

    @staticmethod
    def featurize(obs: TurnObservation) -> np.ndarray:
        np = _require_numpy()
        vals = [
            float(obs.completion_tokens),
            float(obs.latency_s),
            float(obs.score_delta),
            float(obs.diff_novelty),
        ]
        return np.array([v if math.isfinite(v) else 0.0 for v in vals], dtype=np.float64)

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        assert self._feat_mean is not None and self._feat_std is not None
        return (x - self._feat_mean) / self._feat_std

    def _log_component_probs(self, z: np.ndarray) -> np.ndarray:
        np = _require_numpy()
        assert self._weights is not None and self._means is not None and self._vars is not None
        # z: (N, D), means/vars: (K, D)
        diff = z[:, None, :] - self._means[None, :, :]
        var = np.maximum(self._vars[None, :, :], self.var_floor)
        log_det = np.sum(np.log(2.0 * math.pi * var), axis=-1)  # (1, K)
        quad = np.sum((diff * diff) / var, axis=-1)  # (N, K)
        log_gauss = -0.5 * (log_det + quad)
        log_w = np.log(np.maximum(self._weights, 1e-12))[None, :]
        return log_w + log_gauss

    def fit(self, samples: np.ndarray) -> None:
        """Fit diagonal-covariance GMM via deterministic EM over an (N, 4) array."""
        np = _require_numpy()
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 4:
            raise ValueError(f"Expected (N, 4) feature matrix, got shape {x.shape}.")
        if x.shape[0] < 2:
            raise ValueError(f"Need at least 2 samples to fit GMM, got {x.shape[0]}.")
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        feat_mean = np.mean(x, axis=0)
        feat_var = np.var(x, axis=0)
        feat_std = np.sqrt(np.maximum(feat_var, self.var_floor))
        z = (x - feat_mean) / feat_std

        n_samples = z.shape[0]
        k = min(self.n_components, n_samples)

        # Deterministic initialization along the highest-variance coordinate.
        proj_axis = int(np.argmax(np.var(z, axis=0)))
        order = np.argsort(z[:, proj_axis], kind="mergesort")
        q_idx = np.linspace(0, n_samples - 1, k, dtype=int)
        means = z[order[q_idx]].copy()
        base_var = np.maximum(np.var(z, axis=0), self.var_floor)
        variances = np.repeat(base_var[None, :], k, axis=0)
        weights = np.full(k, 1.0 / k, dtype=np.float64)

        self._feat_mean = feat_mean
        self._feat_std = feat_std
        self._means = means
        self._vars = variances
        self._weights = weights

        # Regularize component variance in standardized space to prevent EM collapse
        # on small N (e.g. N=50), while preserving sensitivity when a constant feature moves.
        comp_var_floor = max(self.var_floor, 0.35)

        prev_ll = -math.inf
        for _ in range(self.max_iter):
            log_prob = self._log_component_probs(z)
            log_norm = _logsumexp(log_prob, axis=1, keepdims=True)
            total_ll = float(np.mean(log_norm))
            resp = np.exp(log_prob - log_norm)  # (N, K)

            nk = np.sum(resp, axis=0) + 1e-12
            self._weights = np.maximum(nk / n_samples, 1e-6)
            self._weights /= np.sum(self._weights)
            self._means = (resp.T @ z) / nk[:, None]
            diff = z[:, None, :] - self._means[None, :, :]
            new_vars = np.sum(resp[:, :, None] * (diff * diff), axis=0) / nk[:, None]
            self._vars = np.maximum(new_vars, comp_var_floor)

            if abs(total_ll - prev_ll) < self.tol:
                break
            prev_ll = total_ll

        train_ll = _logsumexp(self._log_component_probs(z), axis=1)
        mean_ll = float(np.mean(train_ll))
        std_ll = float(np.std(train_ll))
        # Combine empirical spread with the Gaussian Mahalanobis drop at z_threshold.
        margin = max(self.z_threshold * max(std_ll, 1.0), 0.5 * self.z_threshold * self.z_threshold)
        self._ll_threshold = mean_ll - margin
        self._fitted = True

    def score(self, obs: TurnObservation | np.ndarray) -> GMMResult:
        """Score a single turn without modifying detector state."""
        np = _require_numpy()
        if not self._fitted:
            return GMMResult(
                ready=False,
                is_outlier=False,
                log_likelihood=None,
                threshold=None,
                n_observations=self._n_observations,
            )
        vec = self.featurize(obs) if isinstance(obs, TurnObservation) else np.asarray(obs, dtype=np.float64)
        vec = np.nan_to_num(vec.reshape(1, 4), nan=0.0, posinf=0.0, neginf=0.0)
        z = self._standardize(vec)
        log_prob = self._log_component_probs(z)[0]
        ll = float(_logsumexp(log_prob))
        probs = np.exp(log_prob - ll)
        assert self._ll_threshold is not None
        return GMMResult(
            ready=True,
            is_outlier=bool(ll < self._ll_threshold),
            log_likelihood=ll,
            threshold=self._ll_threshold,
            n_observations=self._n_observations,
            component_probs=[round(float(p), 6) for p in probs],
        )

    def observe(self, obs: TurnObservation) -> GMMResult:
        """Record a turn, auto-graduate at `min_samples`, and return outlier result."""
        np = _require_numpy()
        vec = self.featurize(obs)
        self._n_observations += 1

        if not self._fitted:
            self._history.append(vec)
            if self._n_observations >= self.min_samples:
                self.fit(np.vstack(list(self._history)))
                return self.score(vec)
            return GMMResult(
                ready=False,
                is_outlier=False,
                log_likelihood=None,
                threshold=None,
                n_observations=self._n_observations,
            )

        res = self.score(vec)
        if not res.is_outlier:
            self._history.append(vec)
            if self._n_observations % self.refit_every == 0 and len(self._history) >= self.min_samples:
                self.fit(np.vstack(list(self._history)))
        return res


class BoardAlertClient:
    """HTTP alert poster that stays strictly silent during healthy runs and honors cooldown."""

    def __init__(
        self,
        board_url: str = "",
        *,
        sender: str = "wsp-steward",
        cooldown_s: float = 300.0,
        timeout_s: float = 5.0,
        bearer_token: str = "",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.board_url = board_url.strip()
        self.sender = sender
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.timeout_s = max(0.1, float(timeout_s))
        self._bearer_token = bearer_token.strip()
        self._clock = clock
        self._lock = threading.Lock()
        self._last_sent_at: float | None = None
        self.sent_count = 0
        self.suppressed_count = 0
        self.error_count = 0

    def maybe_alert(
        self,
        *,
        triggered: bool,
        summary: str,
        trace_ids: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> bool:
        """Post structured alert only when `triggered` is True and cooldown has elapsed."""
        if not triggered:
            return False
        if not self.board_url:
            return False

        now = self._clock()
        with self._lock:
            if self._last_sent_at is not None and (now - self._last_sent_at) < self.cooldown_s:
                self.suppressed_count += 1
                return False
            self._last_sent_at = now

        trace_list = list(dict.fromkeys(t for t in (trace_ids or []) if t))[:20]
        body_parts = [summary]
        if trace_list:
            body_parts.append("trace_ids=" + ",".join(trace_list))
        if metrics:
            body_parts.append("metrics=" + json.dumps(metrics, sort_keys=True, separators=(",", ":")))

        payload = {
            "sender": self.sender,
            "body": " | ".join(body_parts),
            "reply_to": None,
            "tags": list(tags or ["telemetry-alert"]),
        }
        raw = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(raw)),
        }
        if self._bearer_token:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        req = urllib.request.Request(self.board_url, data=raw, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                resp.read()
                code = int(getattr(resp, "status", 200))
                if 200 <= code < 300:
                    with self._lock:
                        self.sent_count += 1
                    return True
                with self._lock:
                    self.error_count += 1
                return False
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
            logger.warning("Failed to post telemetry alert to %s: %s", self.board_url, exc)
            with self._lock:
                self.error_count += 1
            return False


@dataclass(frozen=True)
class MutationBounds:
    """Clamping bounds ensuring live steward mutations stay conservative and reversible."""

    weight_min: float = 0.0
    weight_max: float = 2.0
    max_weight_step: float = 0.25
    alpha_min: float = 0.1
    alpha_max: float = 2.0
    max_alpha_step: float = 0.25
    ramp_min: float = 0.0
    ramp_max: float = 2.0
    max_ramp_step: float = 0.25


def _clamp_step(base_val: float, proposed_val: float, lo: float, hi: float, max_step: float) -> float:
    bounded = min(hi, max(lo, float(proposed_val)))
    delta = bounded - float(base_val)
    if abs(delta) > max_step:
        bounded = float(base_val) + math.copysign(max_step, delta)
    return round(min(hi, max(lo, bounded)), 4)


def _clamp_layer_profile(base_profile: Any, cand_profile: Any, bounds: MutationBounds) -> Any:
    if isinstance(base_profile, str):
        base_spec = LayerProfileSpec(kind="uniform", value=1.0)
    elif isinstance(base_profile, LayerProfileSpec):
        base_spec = base_profile
    elif isinstance(base_profile, dict) and "kind" in base_profile:
        base_spec = LayerProfileSpec.model_validate(base_profile)
    else:
        return base_profile

    if isinstance(cand_profile, str):
        cand_spec = LayerProfileSpec(kind="uniform", value=1.0)
    elif isinstance(cand_profile, LayerProfileSpec):
        cand_spec = cand_profile
    elif isinstance(cand_profile, dict) and "kind" in cand_profile:
        cand_spec = LayerProfileSpec.model_validate(cand_profile)
    else:
        return base_spec

    if cand_spec.kind == "ramp" and base_spec.kind == "ramp":
        assert base_spec.start is not None and base_spec.end is not None
        assert cand_spec.start is not None and cand_spec.end is not None
        return base_spec.model_copy(
            update={
                "start": _clamp_step(base_spec.start, cand_spec.start, bounds.ramp_min, bounds.ramp_max, bounds.max_ramp_step),
                "end": _clamp_step(base_spec.end, cand_spec.end, bounds.ramp_min, bounds.ramp_max, bounds.max_ramp_step),
            }
        )
    if cand_spec.kind == "three_zone" and base_spec.kind == "three_zone":
        assert base_spec.early is not None and base_spec.middle is not None and base_spec.late is not None
        assert cand_spec.early is not None and cand_spec.middle is not None and cand_spec.late is not None
        return base_spec.model_copy(
            update={
                "early": _clamp_step(base_spec.early, cand_spec.early, bounds.ramp_min, bounds.ramp_max, bounds.max_ramp_step),
                "middle": _clamp_step(base_spec.middle, cand_spec.middle, bounds.ramp_min, bounds.ramp_max, bounds.max_ramp_step),
                "late": _clamp_step(base_spec.late, cand_spec.late, bounds.ramp_min, bounds.ramp_max, bounds.max_ramp_step),
            }
        )
    if cand_spec.kind == "uniform":
        base_v = base_spec.value if base_spec.kind == "uniform" else 1.0
        return LayerProfileSpec(
            kind="uniform",
            value=_clamp_step(base_v, cand_spec.value, bounds.ramp_min, bounds.ramp_max, bounds.max_ramp_step),
        )
    return base_spec


def clamp_recipe_mutation(
    base_recipe: RecipeSpec,
    candidate_recipe: RecipeSpec,
    bounds: MutationBounds | None = None,
) -> RecipeSpec:
    """Clamp a proposed recipe mutation to bounded donor weights and layer ramps."""
    b = bounds or MutationBounds()
    cand_donors = {d.name: d for d in candidate_recipe.donors}
    new_donors = []
    for base_d in base_recipe.donors:
        cand_d = cand_donors.get(base_d.name)
        if cand_d is None:
            new_donors.append(base_d.model_copy(deep=True))
            continue
        new_weight = _clamp_step(base_d.weight, cand_d.weight, b.weight_min, b.weight_max, b.max_weight_step)
        new_profile = _clamp_layer_profile(base_d.layer_profile, cand_d.layer_profile, b)
        new_donors.append(
            base_d.model_copy(
                update={
                    "weight": new_weight,
                    "layer_profile": new_profile,
                }
            )
        )
    new_alpha = _clamp_step(base_recipe.global_alpha, candidate_recipe.global_alpha, b.alpha_min, b.alpha_max, b.max_alpha_step)
    return base_recipe.model_copy(
        update={
            "global_alpha": new_alpha,
            "donors": new_donors,
        }
    )


def deterministic_propose_mutation(
    recipe: RecipeSpec,
    trigger: dict[str, Any],
    bounds: MutationBounds | None = None,
) -> RecipeSpec:
    """Deterministic bounded fallback proposer adjusting donor weights from trigger metrics."""
    b = bounds or MutationBounds()
    metrics = set(trigger.get("metrics") or [])
    step = min(0.1, b.max_weight_step)
    direction = -1.0 if ("truncation_rate" in metrics or "tokens_per_eval" in metrics) else 1.0
    if "score_delta" in metrics and direction > 0:
        direction = 1.0
    updated_donors = []
    for d in recipe.donors:
        target = _clamp_step(d.weight, d.weight + direction * step, b.weight_min, b.weight_max, b.max_weight_step)
        updated_donors.append(d.model_copy(update={"weight": target}))
    return recipe.model_copy(update={"donors": updated_donors})


def _http_propose_recipe(
    recipe: RecipeSpec,
    trigger: dict[str, Any],
    *,
    proposer_url: str,
    proposer_model: str,
    proposer_api_key: str = "",
    timeout_s: float = 30.0,
) -> RecipeSpec:
    """Call an OpenAI-compatible chat endpoint to propose a bounded `recipe.yaml` mutation."""
    base_url = proposer_url.strip().rstrip("/")
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    prompt = (
        "Propose a small bounded mutation (donor weight / layer_profile ramp only) to this wsp-recipe/v1 YAML "
        "in response to the telemetry trigger below. Return ONLY valid YAML.\n\n"
        f"TRIGGER:\n{json.dumps(trigger, sort_keys=True)}\n\n"
        f"RECIPE:\n{yaml.safe_dump(recipe.model_dump(mode='json', exclude_none=True), sort_keys=False)}"
    )
    body = json.dumps(
        {
            "model": proposer_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    if proposer_api_key:
        headers["Authorization"] = f"Bearer {proposer_api_key}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = str(data["choices"][0]["message"]["content"]).strip()
    if content.startswith("```"):
        lines = [ln for ln in content.splitlines() if not ln.strip().startswith("```")]
        content = "\n".join(lines).strip()
    parsed = yaml.safe_load(content)
    return RecipeSpec.model_validate(parsed)


def _is_finite_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass(frozen=True)
class CanaryResult:
    """Outcome of a mandatory isolated canary comparison (`v2` vs `v1`)."""

    baseline_score: float
    candidate_score: float
    guardrails_passed: bool = False
    passed: bool | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        if not isinstance(self.guardrails_passed, bool) or self.guardrails_passed is not True:
            return False
        if self.passed is not None and (not isinstance(self.passed, bool) or self.passed is not True):
            return False
        if not (_is_finite_real(self.baseline_score) and _is_finite_real(self.candidate_score)):
            return False
        return float(self.candidate_score) > float(self.baseline_score)


@dataclass(frozen=True)
class StewardDecision:
    """Result returned and atomically persisted by `LiveRecipeSteward.step()`."""

    decision: str  # "accepted" | "rejected" | "rolled_back" | "rollback_failed" | "suspended"
    reason: str
    version: int
    route_name: str
    report_path: Path
    candidate_sha256: str
    baseline_sha256: str
    canary: dict[str, Any]
    swap_result: dict[str, Any] | None = None
    rollback_ok: bool | None = None
    trigger: dict[str, Any] = field(default_factory=dict)


class LiveRecipeSteward:
    """Canary-gated Level A live steward mutating recipes, compiling on CPU, and hot-swapping."""

    def __init__(
        self,
        *,
        base_recipe: RecipeSpec,
        proxy_admin_url: str,
        route_name: str,
        report_dir: Path | str,
        canary_fn: Callable[[RecipeSpec, RecipeSpec, Path], CanaryResult | dict[str, Any]],
        propose_fn: Callable[[RecipeSpec, dict[str, Any]], RecipeSpec] | None = None,
        proposer_url: str = "",
        proposer_model: str = "",
        proposer_api_key: str = "",
        compile_fn: Callable[[RecipeSpec, Path], Path] | None = None,
        swap_fn: Callable[[str, Path], dict[str, Any]] | None = None,
        admin_client: CartridgeAdminClient | None = None,
        smoke_fn: Callable[[str], bool] | None = None,
        bases_dir: Path | str | None = None,
        work_dir: Path | str | None = None,
        current_cartridge_path: Path | str | None = None,
        current_lora_name: str | None = None,
        admin_token: str = "",
        board_client: BoardAlertClient | None = None,
        mutation_bounds: MutationBounds | None = None,
        canary_gate: CanaryGateSpec | None = None,
        initial_step_seq: int | None = None,
    ) -> None:
        if initial_step_seq is not None and (
            isinstance(initial_step_seq, bool) or not isinstance(initial_step_seq, int) or initial_step_seq < 0
        ):
            raise ValueError(f"initial_step_seq must be a non-negative integer, got {initial_step_seq!r}.")
        self.current_recipe = base_recipe
        self.proxy_admin_url = proxy_admin_url.strip().rstrip("/")
        self.route_name = route_name
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.canary_fn = canary_fn
        self.propose_fn = propose_fn
        self.proposer_url = proposer_url.strip()
        self.proposer_model = proposer_model.strip()
        self.proposer_api_key = proposer_api_key
        self.compile_fn = compile_fn
        self.swap_fn = swap_fn
        self.smoke_fn = smoke_fn
        self.bases_dir = Path(bases_dir) if bases_dir else None
        self.work_dir = Path(work_dir) if work_dir else (self.report_dir / "cartridges")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.current_cartridge_path = Path(current_cartridge_path) if current_cartridge_path else None
        self._admin_token = admin_token.strip()
        if admin_client is not None:
            self.admin_client: CartridgeAdminClient | None = admin_client
        elif swap_fn is None:
            self.admin_client = HttpCartridgeAdminClient(
                self.proxy_admin_url,
                admin_token=self._admin_token,
            )
        else:
            self.admin_client = None
        self.board_client = board_client
        self.bounds = mutation_bounds or MutationBounds()
        self.canary_gate = canary_gate
        # Fail closed if incumbent recipe parameters already sit outside declared bounds,
        # otherwise clamping could jump more than max_*_step in a single update.
        if not (self.bounds.alpha_min <= float(base_recipe.global_alpha) <= self.bounds.alpha_max):
            raise ValueError(
                f"Incumbent global_alpha ({base_recipe.global_alpha}) is outside "
                f"mutation bounds [{self.bounds.alpha_min}, {self.bounds.alpha_max}]."
            )
        for donor in base_recipe.donors:
            if not (self.bounds.weight_min <= float(donor.weight) <= self.bounds.weight_max):
                raise ValueError(
                    f"Incumbent donor {donor.name!r} weight ({donor.weight}) is outside "
                    f"mutation bounds [{self.bounds.weight_min}, {self.bounds.weight_max}]."
                )
        self.version = 1
        self.suspended = False
        self.suspension_reason = ""
        explicit_lora = current_lora_name.strip() if isinstance(current_lora_name, str) else ""
        self._current_lora_name: str | None = (
            explicit_lora or _try_expected_lora_name(self.route_name, self.current_cartridge_path)
        )
        self._step_seq = max(_scan_max_step_seq(self.report_dir), int(initial_step_seq or 0))
        self._lock = threading.Lock()

    @classmethod
    def from_ensemble(
        cls,
        ensemble: EnsembleSpec,
        role_name: str,
        *,
        proxy_admin_url: str,
        report_dir: Path | str,
        canary_fn: Callable[[RecipeSpec, RecipeSpec, Path], CanaryResult | dict[str, Any]],
        base_recipe: RecipeSpec | None = None,
        catalog: str = "",
        **kwargs: Any,
    ) -> LiveRecipeSteward:
        """Compile a mutable Level-A Role from a `wsp-ensemble/v1` manifest into a steward."""
        if role_name not in ensemble.roles:
            raise ValueError(
                f"Role {role_name!r} is not declared in ensemble {ensemble.name!r}; "
                f"declared roles={sorted(ensemble.roles)}."
            )
        role = ensemble.roles[role_name]
        adapt = role.adaptation
        if adapt.mode != "mutable":
            raise RouteFrozenError(
                f"Role {role_name!r} in ensemble {ensemble.name!r} is frozen and cannot bind to LiveRecipeSteward."
            )
        if not (adapt.level_a and adapt.level_a.enabled):
            raise ValueError(
                f"Role {role_name!r} in ensemble {ensemble.name!r} does not enable level_a adaptation "
                "(Level-B-only roles are rejected by Level A LiveRecipeSteward)."
            )
        if adapt.canary is None:
            raise ValueError(
                f"Mutable role {role_name!r} in ensemble {ensemble.name!r} must declare a canary gate."
            )
        la = adapt.level_a
        bounds = MutationBounds(
            weight_min=la.weight_min,
            weight_max=la.weight_max,
            max_weight_step=la.max_weight_step,
            alpha_min=la.alpha_min,
            alpha_max=la.alpha_max,
            max_alpha_step=la.max_alpha_step,
        )
        if base_recipe is None:
            if role.adapter_kind == "uri" or role.adapter_id.startswith(("hf://", "huggingface://")):
                raise ValueError(
                    f"Mutable role {role_name!r} uses URI adapter_id {role.adapter_id!r}; "
                    "pass explicit base_recipe to LiveRecipeSteward.from_ensemble()."
                )
            from wsp_workbench.weights.catalog import resolve_recipe_ref

            base_recipe = resolve_recipe_ref(role.adapter_id, catalog=catalog).recipe
        return cls(
            base_recipe=base_recipe,
            proxy_admin_url=proxy_admin_url,
            route_name=f"role/{role_name}",
            report_dir=report_dir,
            canary_fn=canary_fn,
            mutation_bounds=bounds,
            canary_gate=adapt.canary,
            **kwargs,
        )

    def _evaluate_canary_gate(self, canary: CanaryResult) -> tuple[bool, str]:
        """Enforce both `CanaryResult` checks and any compiled `CanaryGateSpec` fields."""
        if not isinstance(canary.guardrails_passed, bool) or canary.guardrails_passed is not True:
            return False, "guardrails_failed"
        if canary.passed is not None and (not isinstance(canary.passed, bool) or canary.passed is not True):
            return False, "canary_did_not_beat_baseline"
        if not (_is_finite_real(canary.baseline_score) and _is_finite_real(canary.candidate_score)):
            return False, "canary_non_finite_score"
        gate = self.canary_gate
        details = canary.details if isinstance(canary.details, dict) else {}
        if gate is not None:
            has_trunc = "truncations" in details or "candidate_truncations" in details
            if not has_trunc:
                return False, "canary_truncation_evidence_missing"
            trunc = (
                details["truncations"]
                if "truncations" in details
                else details["candidate_truncations"]
            )
            if isinstance(trunc, bool) or not isinstance(trunc, int) or trunc < 0:
                return False, "canary_truncation_evidence_invalid"
            if trunc > gate.max_truncations:
                return False, "canary_truncation_limit_exceeded"
            if gate.min_pass_rate > 0.0:
                pr = details.get("pass_rate", details.get("candidate_pass_rate"))
                if not _is_finite_real(pr) or float(pr) < gate.min_pass_rate:
                    return False, "canary_pass_rate_below_minimum"
            if gate.min_abstention_rate > 0.0:
                ar = details.get("abstention_rate", details.get("candidate_abstention_rate"))
                if not _is_finite_real(ar) or float(ar) < gate.min_abstention_rate:
                    return False, "canary_abstention_rate_below_minimum"
            if gate.require_strict_win:
                if float(canary.candidate_score) <= float(canary.baseline_score):
                    return False, "canary_did_not_beat_baseline"
            elif float(canary.candidate_score) < float(canary.baseline_score):
                return False, "canary_did_not_beat_baseline"
            return True, "canary_passed"
        if float(canary.candidate_score) <= float(canary.baseline_score):
            return False, "canary_did_not_beat_baseline"
        return True, "canary_passed"

    def reconcile(
        self,
        *,
        cartridge_path: Path | str,
        recipe: RecipeSpec | None = None,
        lora_name: str | None = None,
    ) -> None:
        """Clear promotion suspension after operator verifies the live cartridge state."""
        verified = Path(cartridge_path)
        if not verified.is_dir():
            raise ValueError(f"Verified baseline cartridge path does not exist: {verified}")
        explicit_lora = lora_name.strip() if isinstance(lora_name, str) else ""
        with self._lock:
            self.current_cartridge_path = verified
            if recipe is not None:
                self.current_recipe = recipe
            # Always update path and identity together so a previous adapter name never goes stale.
            self._current_lora_name = explicit_lora or _try_expected_lora_name(self.route_name, verified)
            self.suspended = False
            self.suspension_reason = ""

    def _propose(self, trigger: dict[str, Any]) -> RecipeSpec:
        if self.propose_fn is not None:
            raw = self.propose_fn(self.current_recipe, trigger)
            return clamp_recipe_mutation(self.current_recipe, raw, self.bounds)
        if self.proposer_url and self.proposer_model:
            try:
                raw = _http_propose_recipe(
                    self.current_recipe,
                    trigger,
                    proposer_url=self.proposer_url,
                    proposer_model=self.proposer_model,
                    proposer_api_key=self.proposer_api_key,
                )
                return clamp_recipe_mutation(self.current_recipe, raw, self.bounds)
            except Exception as exc:  # noqa: BLE001 - fall back to bounded deterministic mutation
                logger.warning("HTTP proposer failed (%s); using deterministic bounded fallback.", exc)
        return deterministic_propose_mutation(self.current_recipe, trigger, self.bounds)

    def _compile_cpu(self, recipe: RecipeSpec, out_dir: Path) -> Path:
        if self.compile_fn is not None:
            return Path(self.compile_fn(recipe, out_dir))
        if self.bases_dir is None or not self.bases_dir.exists():
            raise ValueError("LiveRecipeSteward requires bases_dir when compile_fn is not supplied.")
        compile_delta, resolve_donor_bases, get_exporter = _require_compile()
        donor_bases = resolve_donor_bases(recipe, self.bases_dir)
        delta = compile_delta(recipe, donor_bases, device="cpu")
        return Path(get_exporter("peft").export(delta, out_dir, lora_dtype=delta.lora_dtype))

    def _do_swap(
        self,
        route_name: str,
        cartridge_path: Path,
        *,
        expected_lora_name: str | None = None,
        allow_unchanged: bool = False,
        require_lora_name: bool = True,
    ) -> dict[str, Any]:
        if self.swap_fn is not None:
            raw = self.swap_fn(route_name, cartridge_path)
        else:
            if self.admin_client is None:
                self.admin_client = HttpCartridgeAdminClient(
                    self.proxy_admin_url,
                    admin_token=self._admin_token,
                )
            raw = self.admin_client.swap(
                route_name,
                path=cartridge_path,
                expected_lora_name=expected_lora_name,
                allow_unchanged=allow_unchanged,
                require_lora_name=require_lora_name,
            )
        return validate_swap_response(
            raw,
            expected_route=route_name,
            allow_unchanged=allow_unchanged,
            expected_lora_name=expected_lora_name,
            require_lora_name=require_lora_name,
        )

    @staticmethod
    def _validate_swap_response(
        res: Any,
        *,
        expected_route: str,
        allow_unchanged: bool = False,
        expected_lora_name: str | None = None,
        require_lora_name: bool = True,
    ) -> dict[str, Any]:
        return validate_swap_response(
            res,
            expected_route=expected_route,
            allow_unchanged=allow_unchanged,
            expected_lora_name=expected_lora_name,
            require_lora_name=require_lora_name,
        )

    @staticmethod
    def _normalize_canary(raw: CanaryResult | dict[str, Any]) -> CanaryResult:
        if isinstance(raw, CanaryResult):
            if not _is_finite_real(raw.baseline_score) or not _is_finite_real(raw.candidate_score):
                raise ValueError("Canary scores must be finite real numbers.")
            if not isinstance(raw.guardrails_passed, bool):
                raise ValueError("Canary guardrails_passed must be a boolean.")
            if raw.passed is not None and not isinstance(raw.passed, bool):
                raise ValueError("Canary passed must be a boolean or None.")
            return raw
        if not isinstance(raw, dict):
            raise TypeError(f"Canary result must be CanaryResult or dict, got {type(raw).__name__}.")
        for req_key in ("baseline_score", "candidate_score", "guardrails_passed"):
            if req_key not in raw:
                raise ValueError(f"Canary result missing required field {req_key!r}.")
        base_s = raw["baseline_score"]
        cand_s = raw["candidate_score"]
        gp = raw["guardrails_passed"]
        passed = raw.get("passed")
        if not _is_finite_real(base_s) or not _is_finite_real(cand_s):
            raise ValueError("Canary scores must be finite real numbers.")
        if not isinstance(gp, bool):
            raise ValueError(f"Canary guardrails_passed must be bool, got {type(gp).__name__}.")
        if passed is not None and not isinstance(passed, bool):
            raise ValueError(f"Canary passed must be bool or None, got {type(passed).__name__}.")
        return CanaryResult(
            baseline_score=float(base_s),
            candidate_score=float(cand_s),
            guardrails_passed=gp,
            passed=passed,
            details=dict(raw.get("details") or {}),
        )

    def _attempt_rollback(self, prev_path: Path) -> bool:
        if not self._current_lora_name:
            logger.error("Rollback failed for route %r: unknown baseline lora_name.", self.route_name)
            return False
        try:
            self._do_swap(
                self.route_name,
                prev_path,
                expected_lora_name=self._current_lora_name,
                allow_unchanged=True,
                require_lora_name=True,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("Rollback to %s failed for route %r: %s", prev_path, self.route_name, exc)
            return False

    def _persist_report(self, decision: str, seq: int, payload: dict[str, Any]) -> Path:
        report_path = self.report_dir / f"canary-{seq:04d}-{decision}.json"
        return _atomic_write_json(report_path, payload)

    def _finalize_decision(
        self,
        *,
        decision: str,
        reason: str,
        seq: int,
        baseline_sha: str,
        candidate_sha: str,
        canary: dict[str, Any],
        trigger: dict[str, Any],
        candidate_path: Path | None = None,
        swap_result: dict[str, Any] | None = None,
        rollback_ok: bool | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> StewardDecision:
        payload: dict[str, Any] = {
            "decision": decision,
            "reason": reason,
            "version": self.version,
            "route": self.route_name,
            "baseline_sha256": baseline_sha,
            "candidate_sha256": candidate_sha,
            "canary": canary,
            "trigger": trigger,
            "timestamp": time.time(),
        }
        if candidate_path is not None:
            payload["candidate_path"] = str(candidate_path)
        if swap_result is not None:
            payload["swap_result"] = swap_result
        if rollback_ok is not None:
            payload["rollback_ok"] = rollback_ok
            payload["suspended"] = self.suspended
        if extra_fields:
            payload.update(extra_fields)
        report_path = self._persist_report(decision, seq, payload)
        return StewardDecision(
            decision=decision,
            reason=reason,
            version=self.version,
            route_name=self.route_name,
            report_path=report_path,
            candidate_sha256=candidate_sha,
            baseline_sha256=baseline_sha,
            canary=canary,
            swap_result=swap_result,
            rollback_ok=rollback_ok,
            trigger=trigger,
        )

    def step(self, trigger: dict[str, Any]) -> StewardDecision:
        """Execute one gated proposal -> compile -> canary -> optional swap/rollback cycle."""
        with self._lock:
            self._step_seq += 1
            seq = self._step_seq
            baseline_recipe = self.current_recipe
            baseline_sha = baseline_recipe.canonical_sha256()
            prev_path = self.current_cartridge_path

            if self.suspended:
                return self._finalize_decision(
                    decision="suspended",
                    reason=self.suspension_reason or "steward_suspended",
                    seq=seq,
                    baseline_sha=baseline_sha,
                    candidate_sha="",
                    canary={},
                    trigger=trigger,
                )

            if self.board_client is not None:
                self.board_client.maybe_alert(
                    triggered=True,
                    summary=f"Steward triggered on route={self.route_name} (metrics={trigger.get('metrics', [])})",
                    trace_ids=list(trigger.get("trace_ids") or []),
                    metrics=trigger.get("details") if isinstance(trigger.get("details"), dict) else None,
                    tags=["telemetry-alert"],
                )

            actual_baseline_lora = _try_expected_lora_name(self.route_name, prev_path)
            if (
                prev_path is None
                or not prev_path.is_dir()
                or not self._current_lora_name
                or actual_baseline_lora != self._current_lora_name
            ):
                if prev_path is None or not prev_path.is_dir():
                    missing_reason = "missing_baseline_cartridge"
                elif not self._current_lora_name:
                    missing_reason = "missing_baseline_identity"
                else:
                    missing_reason = "baseline_identity_mismatch"
                return self._finalize_decision(
                    decision="rejected",
                    reason=missing_reason,
                    seq=seq,
                    baseline_sha=baseline_sha,
                    candidate_sha="",
                    canary={"accepted": False, "error": missing_reason},
                    trigger=trigger,
                )

            candidate_recipe = self._propose(trigger)
            candidate_sha = candidate_recipe.canonical_sha256()
            cand_dir = self.work_dir / f"v{self.version + 1}-{seq:04d}-{candidate_sha[:8]}"
            compiled_dir = self._compile_cpu(candidate_recipe, cand_dir)

            try:
                canary = self._normalize_canary(self.canary_fn(baseline_recipe, candidate_recipe, compiled_dir))
            except Exception as exc:  # noqa: BLE001 - failed canary never promotes
                return self._finalize_decision(
                    decision="rejected",
                    reason="canary_exception",
                    seq=seq,
                    baseline_sha=baseline_sha,
                    candidate_sha=candidate_sha,
                    candidate_path=compiled_dir,
                    canary={"accepted": False, "error": f"{type(exc).__name__}: {exc}"},
                    trigger=trigger,
                )

            gate_ok, gate_reason = self._evaluate_canary_gate(canary)
            canary_dict = {
                "accepted": gate_ok,
                "baseline_score": canary.baseline_score,
                "candidate_score": canary.candidate_score,
                "guardrails_passed": canary.guardrails_passed,
                "details": canary.details,
                **(
                    {"suite_ref": self.canary_gate.suite_ref}
                    if self.canary_gate is not None
                    else {}
                ),
            }

            if not gate_ok:
                return self._finalize_decision(
                    decision="rejected",
                    reason=gate_reason,
                    seq=seq,
                    baseline_sha=baseline_sha,
                    candidate_sha=candidate_sha,
                    candidate_path=compiled_dir,
                    canary=canary_dict,
                    trigger=trigger,
                )

            rechecked_baseline_lora = _try_expected_lora_name(self.route_name, prev_path)
            if rechecked_baseline_lora != self._current_lora_name:
                return self._finalize_decision(
                    decision="rejected",
                    reason="baseline_identity_mismatch",
                    seq=seq,
                    baseline_sha=baseline_sha,
                    candidate_sha=candidate_sha,
                    candidate_path=compiled_dir,
                    canary=canary_dict,
                    trigger=trigger,
                )
            cand_expected_lora = _try_expected_lora_name(self.route_name, compiled_dir)
            if not cand_expected_lora:
                return self._finalize_decision(
                    decision="rejected",
                    reason="unverifiable_candidate_identity",
                    seq=seq,
                    baseline_sha=baseline_sha,
                    candidate_sha=candidate_sha,
                    candidate_path=compiled_dir,
                    canary=canary_dict,
                    trigger=trigger,
                )
            try:
                swap_res = self._do_swap(
                    self.route_name,
                    compiled_dir,
                    expected_lora_name=cand_expected_lora,
                    allow_unchanged=False,
                    require_lora_name=True,
                )
            except Exception as exc:  # noqa: BLE001
                rollback_ok = self._attempt_rollback(prev_path)
                decision = "rolled_back" if rollback_ok else "rollback_failed"
                if not rollback_ok:
                    self.suspended = True
                    self.suspension_reason = "swap_and_rollback_failed"
                return self._finalize_decision(
                    decision=decision,
                    reason="swap_failed",
                    seq=seq,
                    baseline_sha=baseline_sha,
                    candidate_sha=candidate_sha,
                    candidate_path=compiled_dir,
                    canary=canary_dict,
                    rollback_ok=rollback_ok,
                    trigger=trigger,
                    extra_fields={"error": f"{type(exc).__name__}: {exc}"},
                )

            if self.smoke_fn is not None:
                smoke_ok = False
                smoke_err = ""
                try:
                    smoke_ok = self.smoke_fn(self.route_name) is True
                except Exception as exc:  # noqa: BLE001
                    smoke_err = f"{type(exc).__name__}: {exc}"
                if not smoke_ok:
                    rollback_ok = self._attempt_rollback(prev_path)
                    decision = "rolled_back" if rollback_ok else "rollback_failed"
                    if not rollback_ok:
                        self.suspended = True
                        self.suspension_reason = "smoke_and_rollback_failed"
                    extra = {"smoke_error": smoke_err} if smoke_err else None
                    return self._finalize_decision(
                        decision=decision,
                        reason="post_swap_smoke_failed",
                        seq=seq,
                        baseline_sha=baseline_sha,
                        candidate_sha=candidate_sha,
                        candidate_path=compiled_dir,
                        canary=canary_dict,
                        swap_result=swap_res,
                        rollback_ok=rollback_ok,
                        trigger=trigger,
                        extra_fields=extra,
                    )

            self.current_recipe = candidate_recipe
            self.current_cartridge_path = compiled_dir
            self._current_lora_name = str(swap_res["new_lora"]).strip()
            self.version += 1
            return self._finalize_decision(
                decision="accepted",
                reason="canary_passed",
                seq=seq,
                baseline_sha=baseline_sha,
                candidate_sha=candidate_sha,
                candidate_path=compiled_dir,
                canary=canary_dict,
                swap_result=swap_res,
                trigger=trigger,
            )


class TelemetryWatcher:
    """Composable watcher tailing `events.jsonl` into drift/GMM detectors and optional steward."""

    def __init__(
        self,
        *,
        route_name: str | None = None,
        drift_detector: DriftDetector | None = None,
        gmm_detector: GMMOutlierDetector | None = None,
        enable_gmm: bool = False,
        board_client: BoardAlertClient | None = None,
        steward: LiveRecipeSteward | None = None,
    ) -> None:
        self.drift = drift_detector or DriftDetector()
        self.gmm: GMMOutlierDetector | None = (
            gmm_detector
            if gmm_detector is not None
            else (GMMOutlierDetector() if enable_gmm else None)
        )
        self.board_client = board_client
        self.steward = steward
        explicit_route = route_name.strip() if route_name is not None else ""
        if explicit_route and steward is not None and explicit_route != steward.route_name:
            raise ValueError(
                f"TelemetryWatcher route_name {explicit_route!r} does not match "
                f"steward.route_name {steward.route_name!r}."
            )
        self.route_name = explicit_route or (steward.route_name if steward is not None else None)
        self._offset = 0

    def ingest_event(self, event: dict[str, Any]) -> tuple[DriftEvent, GMMResult, StewardDecision | None] | None:
        """Process one JSON event dict matching `route_name` (ignoring admin swaps/other routes)."""
        if event.get("name") == "wsp.admin.swap":
            return None
        if self.route_name is not None:
            ev_route = str(event.get("gen_ai.request.model") or event.get("wsp.route") or "")
            if ev_route != self.route_name:
                return None
        obs = TurnObservation.from_event(event)
        drift_ev = self.drift.update(obs)
        gmm_res = (
            self.gmm.observe(obs)
            if self.gmm is not None
            else GMMResult(
                ready=False,
                is_outlier=False,
                log_likelihood=None,
                threshold=None,
                n_observations=0,
            )
        )
        triggered = drift_ev.triggered or gmm_res.is_outlier
        decision: StewardDecision | None = None
        if triggered:
            trace_ids = list(drift_ev.trace_ids)
            if obs.trace_id and obs.trace_id not in trace_ids:
                trace_ids.append(obs.trace_id)
            trigger_metrics = list(drift_ev.metrics)
            if gmm_res.is_outlier:
                trigger_metrics.append("gmm_outlier")
            trigger = {
                "metrics": trigger_metrics,
                "details": drift_ev.details,
                "gmm_log_likelihood": gmm_res.log_likelihood,
                "gmm_threshold": gmm_res.threshold,
                "trace_ids": trace_ids,
            }
            if self.steward is not None:
                decision = self.steward.step(trigger)
            elif self.board_client is not None:
                self.board_client.maybe_alert(
                    triggered=True,
                    summary=f"Telemetry anomaly detected: {trigger_metrics}",
                    trace_ids=trace_ids,
                    metrics=drift_ev.details,
                )
        return drift_ev, gmm_res, decision

    def poll_jsonl(self, path: Path | str) -> list[tuple[DriftEvent, GMMResult, StewardDecision | None]]:
        """Read any newly appended JSONL lines from `path` and ingest matching route events."""
        p = Path(path)
        if not p.is_file():
            return []
        results: list[tuple[DriftEvent, GMMResult, StewardDecision | None]] = []
        with p.open("r", encoding="utf-8") as fh:
            fh.seek(self._offset)
            while True:
                line_start = fh.tell()
                line = fh.readline()
                if not line:
                    break
                if not line.endswith("\n"):
                    fh.seek(line_start)
                    break
                raw = line.strip()
                if not raw:
                    continue
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    res = self.ingest_event(event)
                    if res is not None:
                        results.append(res)
            self._offset = fh.tell()
        return results
