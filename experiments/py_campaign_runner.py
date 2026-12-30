#!/usr/bin/env python3
"""Contract/config-driven Python optimization campaign runner.

Owns the declarative campaign schema (`PromptTreatment`, `ArmPolicy`, `BlockSpec`,
`CampaignSpec`), explicit ports & adapters (`CampaignPorts` wrapping Wave A
`wsp_workbench.evolution.evaluators.sandboxed` and `wsp_workbench.serving.admin_client`), canonical
worker-independent seeding/archive/statistics helpers, and the deep block &
campaign orchestration built directly on `campaign_core.CampaignSession`.

Zero global monkeypatching: served-model queries, chat generation, evaluation,
adapter swaps, staging repos, and canary gating all flow through explicit ports.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import itertools
import json
import math
import os
import random
import secrets
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from campaign_core import (
    BudgetLedger,
    CampaignSession,
    StaticArmSwapError,
    append_jsonl,
    atomic_write_json,
)

from wsp_workbench.evolution.evaluators.sandboxed import (
    DEFAULT_ATESPACE,
    FanoutRunner,
    FanoutTask,
    _build_substrate_eval_code,
    extract_stdout_diagnostic,
    run_substrate_fanout_batch,
)
from wsp_workbench.serving.admin_client import (
    CartridgeAdminClient,
    HttpCartridgeAdminClient,
    InMemoryCartridgeAdminClient,
    validate_swap_response,
)

ArmMode = Literal["static", "aligned_telemetry", "placebo_telemetry", "random_mutation"]
ALLOWED_ARM_MODES: frozenset[str] = frozenset(
    {"static", "aligned_telemetry", "placebo_telemetry", "random_mutation"}
)
VOLATILE_PREREG_KEYS: frozenset[str] = frozenset({"frozen_at", "config_sha256", "git_sha"})
LEGACY_M42_PAIR_BASE_SEEDS: tuple[int, ...] = (41000, 52000, 63000, 74000, 85000, 96000)
LEGACY_M42_CADENCE_S: tuple[float, ...] = (360.0, 720.0, 1080.0, 1440.0)
LEGACY_M42_DEFAULTS: dict[str, Any] = {
    "schema": "wsp-m42-placebo-replication/v1",
    "campaign_name": "m42",
    "block_wall_s": 1800.0,
    "worker_count": 3,
    "cadence_s": LEGACY_M42_CADENCE_S,
    "canary_max_tokens": 512,
    "treatment_name": "standard",
    "system_prompt": "",
    "system_prompt_suffix": "",
    "max_tokens": 8192,
    "enable_thinking": True,
    "temperature": 0.65,
    "extra_body": {},
    "starting_coding_uri": "",
    "starting_orch_uri": "",
    "pair_base_seeds": LEGACY_M42_PAIR_BASE_SEEDS,
    "stock_baseline_score": 0.37182703,
}


# ---------------------------------------------------------------------------
# Canonical pure helpers (single implementation shared across experiments/)
# ---------------------------------------------------------------------------


def compute_attempt_seed(base_seed: int, attempt_idx: int) -> tuple[int, int]:
    """Worker-independent deterministic RNG seeds from `(base_seed, attempt_idx)`."""
    return (int(base_seed) * 10000 + int(attempt_idx) * 17, int(base_seed) + int(attempt_idx) * 31)


def normalized_py_sha256(code: str) -> str:
    """Canonical AST hash ignoring whitespace, comments, and docstrings."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:] or [ast.Pass()]
        canonical = ast.dump(tree, include_attributes=False)
    except SyntaxError:
        canonical = "\n".join(
            ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")
        )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def diff_novelty(parent_code: str, cand_code: str) -> float:
    """Fast token-set Jaccard distance in [0, 1]."""
    a = set(parent_code.split())
    b = set(cand_code.split())
    if not a and not b:
        return 0.0
    return round(1.0 - (len(a & b) / max(1, len(a | b))), 4)


def update_top_archive(
    archive: list[tuple[float, str, str]],
    score: float,
    code: str,
    nsha: str,
    *,
    max_size: int = 3,
) -> list[tuple[float, str, str]]:
    """Keep top-K distinct verified programs sorted by score descending."""
    if not code.strip() or not math.isfinite(score):
        return archive
    filtered = [entry for entry in archive if entry[2] != nsha]
    filtered.append((float(score), code, nsha))
    filtered.sort(key=lambda x: x[0], reverse=True)
    return filtered[:max_size]


def select_archive_parent(
    archive: list[tuple[float, str, str]],
    rng: random.Random,
    *,
    best_prob: float = 0.70,
) -> tuple[float, str]:
    """Sample #1 best with probability `best_prob`, else a distinct #2/#3 archive parent."""
    if len(archive) <= 1 or rng.random() < best_prob:
        return archive[0][0], archive[0][1]
    pick = archive[rng.randrange(1, len(archive))]
    return pick[0], pick[1]


def exact_paired_sign_flip_p(diffs: Sequence[float]) -> dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test across all 2^N flips (no p=0)."""
    vals = [float(d) for d in diffs]
    n = len(vals)
    if n == 0:
        return {
            "n": 0,
            "observed_mean": 0.0,
            "extreme_count": 0,
            "total_flips": 1,
            "exact_p": 1.0,
            "conservative_p_plus1": 1.0,
        }
    obs_abs = abs(sum(vals) / float(n))
    total = 1 << n
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m = abs(sum(s * d for s, d in zip(signs, vals)) / float(n))
        if m >= obs_abs - 1e-12:
            extreme += 1
    exact_p = extreme / float(total)
    cons_p = (extreme + 1) / float(total + 1)
    return {
        "n": n,
        "observed_mean": round(sum(vals) / float(n), 6),
        "extreme_count": extreme,
        "total_flips": total,
        "exact_p": round(exact_p, 6),
        "conservative_p_plus1": round(cons_p, 6),
    }


def canonical_json_sha256(obj: Any) -> str:
    """Canonical SHA-256 of any JSON-serializable object."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def canonical_config_sha256(prereg: dict[str, Any]) -> str:
    """Canonical SHA-256 of a preregistration dict excluding volatile timestamps."""
    filtered = {k: v for k, v in prereg.items() if k not in VOLATILE_PREREG_KEYS}
    return canonical_json_sha256(filtered)


def validate_prereg_file(prereg_path: Path, expected_prereg: dict[str, Any]) -> str:
    """Recompute and verify stored `config_sha256` on disk; fail closed on tampering or mismatch."""
    expected_sha = canonical_config_sha256(expected_prereg)
    if prereg_path.exists():
        existing = json.loads(prereg_path.read_text(encoding="utf-8"))
        recomp_sha = canonical_config_sha256(existing)
        stored_sha = str(existing.get("config_sha256") or "")
        if stored_sha and stored_sha != recomp_sha:
            raise RuntimeError(
                f"Stored prereg config_sha256 invalid in {prereg_path}: "
                f"stored={stored_sha!r}, recomputed={recomp_sha!r}"
            )
        if recomp_sha != expected_sha:
            raise RuntimeError(
                f"Refusing to overwrite {prereg_path}: config_sha256 {recomp_sha!r} != {expected_sha!r}"
            )
    return expected_sha


def select_telemetry_source(
    mode: str,
    live_window_stats: dict[str, Any],
    placebo_bank: dict[str, Any] | None,
    placebo_source: str | None,
    tick_idx: int,
) -> tuple[dict[str, Any], str]:
    """Select window stats for a steward tick across aligned, placebo, or blind modes."""
    if mode == "aligned_telemetry":
        return dict(live_window_stats), "live_aligned"
    if mode == "placebo_telemetry":
        if placebo_bank is None:
            raise ValueError("placebo_bank required for placebo_telemetry arm")
        if not placebo_source:
            raise ValueError("placebo_source required for placebo_telemetry arm")
        entries = placebo_bank["sources"][placebo_source]
        return dict(entries[tick_idx]["window_stats"]), f"placebo:{placebo_source}"
    if mode == "random_mutation":
        return {}, "telemetry_blind_random"
    raise ValueError(f"Unsupported arm mode: {mode!r}")


def delete_tracked_staging_repos(
    tracked_repos: set[str],
    delete_fn: Callable[[str], bool],
    *,
    protected_repos: set[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Delete ONLY staging repos explicitly created by this run and not protected as active."""
    protected = protected_repos or set()
    deleted: list[str] = []
    errors: dict[str, str] = {}
    for repo_id in sorted(tracked_repos):
        if repo_id in protected:
            errors[repo_id] = "retained_active_rollback_unconfirmed"
            continue
        try:
            ok = delete_fn(repo_id)
            if ok:
                deleted.append(repo_id)
            else:
                errors[repo_id] = "delete_returned_false"
        except Exception as exc:  # noqa: BLE001
            errors[repo_id] = f"{type(exc).__name__}: {exc}"
    return deleted, errors


def finalize_block_repos(
    *,
    current_uri: str,
    starting_uri: str,
    staging_prefix: str,
    tracked_repos: set[str],
    reset_fn: Callable[[str], Any],
    delete_fn: Callable[[str], bool],
) -> tuple[bool, list[str], dict[str, str], str]:
    """Reset active route before deleting staging repos; retain active repo if reset fails."""
    protected: set[str] = set()
    rollback_ok = True
    reset_err = ""
    if staging_prefix and current_uri.startswith(f"hf://{staging_prefix}"):
        active_repo = current_uri[len("hf://") :]
        try:
            reset_fn(starting_uri)
        except Exception as exc:  # noqa: BLE001
            rollback_ok = False
            reset_err = f"{type(exc).__name__}: {exc}"
            protected.add(active_repo)
    deleted, errors = delete_tracked_staging_repos(
        tracked_repos, delete_fn=delete_fn, protected_repos=protected
    )
    return rollback_ok, deleted, errors, reset_err


def worker_can_dispatch(
    expired: bool,
    pause_event: threading.Event,
    abort_event: threading.Event,
) -> bool:
    """Return False when budget expired, rollback aborted the block, or workers are paused."""
    return (not expired) and (not abort_event.is_set()) and pause_event.is_set()


def compute_incumbent_curve_metrics(
    events: Sequence[tuple[float, float]],
    *,
    parent_score: float,
    wall_budget_s: float,
    improvement_delta: float = 0.05,
) -> dict[str, float | None]:
    """Compute step-function best-so-far curve metrics over `[0, wall_budget_s]`."""
    budget = float(wall_budget_s)
    if budget <= 0.0:
        raise ValueError("wall_budget_s must be positive")
    parent = float(parent_score)
    threshold = parent + float(improvement_delta)
    pts = sorted(
        (
            (max(0.0, float(t)), float(s))
            for t, s in events
            if math.isfinite(float(t)) and math.isfinite(float(s)) and float(t) <= budget
        ),
        key=lambda x: x[0],
    )
    cur_t = 0.0
    best = parent
    area = 0.0
    time_to_first: float | None = None
    time_to_best = 0.0
    for t, score in pts:
        if t > cur_t:
            area += (best - parent) * (t - cur_t)
            cur_t = t
        if score > best:
            best = score
            time_to_best = t
        if time_to_first is None and best >= threshold:
            time_to_first = t
    if cur_t < budget:
        area += (best - parent) * (budget - cur_t)
    return {
        "terminal_best_score": round(best, 6),
        "incumbent_score_auc": round(area / budget, 6),
        "time_to_first_improvement_s": round(time_to_first, 3) if time_to_first is not None else None,
        "time_to_best_s": round(time_to_best, 3),
    }


def _normalize_admin_base_url(admin_url: str) -> str:
    clean = admin_url.strip().rstrip("/")
    if clean.endswith("/admin/swap"):
        clean = clean[: -len("/admin/swap")]
    return clean


def _parse_eval_stdout(
    stdout: str,
    stderr: str,
    *,
    error: str,
    wall_s: float,
) -> EvalOutcome:
    if error:
        return EvalOutcome(score=0.0, metrics={}, wall_s=wall_s, failed=True, error=error[:400])
    for ln in reversed((stdout or "").splitlines()):
        if ln.startswith("EVOSWARM_EVAL:"):
            try:
                data = json.loads(ln[len("EVOSWARM_EVAL:") :])
                metrics = data.get("metrics") or {}
                artifacts = data.get("artifacts") or {}
                raw_score = metrics.get("combined_score", 0.0)
                score = (
                    float(raw_score)
                    if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score))
                    else 0.0
                )
                err = str(metrics.get("error") or artifacts.get("error") or "")
                validity = metrics.get("validity")
                failed = bool(data.get("failed")) or artifacts.get("eval_failed") == "true" or bool(err)
                if not err and (score <= 0.0 or validity == 0.0):
                    diag = extract_stdout_diagnostic(stdout, stderr)
                    if diag:
                        err = diag
                        failed = True
                return EvalOutcome(
                    score=score,
                    metrics=dict(metrics),
                    wall_s=wall_s,
                    failed=failed,
                    error=err[:400],
                )
            except (ValueError, TypeError):
                break
    return EvalOutcome(
        score=0.0,
        metrics={},
        wall_s=wall_s,
        failed=True,
        error=f"no_eval_marker:{(stderr or stdout).strip()[:200]}",
    )


def _extract_tool_args(msg: dict[str, Any], expected_name: str) -> tuple[dict[str, Any] | None, str]:
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if fn.get("name") == expected_name:
            raw = fn.get("arguments")
            if isinstance(raw, dict):
                return raw, ""
            if not isinstance(raw, str):
                return None, "tool arguments must be JSON string or object"
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                return None, f"invalid JSON arguments: {exc}"
            if not isinstance(parsed, dict):
                return None, "tool arguments JSON must decode to an object"
            return parsed, ""
    return None, f"missing expected tool call {expected_name!r}"


def _parse_sse_chat_stream(lines: Any) -> tuple[dict[str, Any], dict[str, Any], str]:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_acc: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason = ""
    for raw_line in lines:
        line = (
            raw_line.decode("utf-8", errors="replace").strip()
            if isinstance(raw_line, (bytes, bytearray))
            else str(raw_line).strip()
        )
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            evt = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(evt.get("usage"), dict) and evt["usage"]:
            usage = evt["usage"]
        choices = evt.get("choices") or []
        if not choices:
            continue
        ch = choices[0]
        if ch.get("finish_reason"):
            finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta") or {}
        if delta.get("content"):
            content_parts.append(str(delta["content"]))
        rc = delta.get("reasoning_content") or delta.get("reasoning")
        if rc:
            reasoning_parts.append(str(rc))
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            slot = tc_acc.setdefault(
                idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
            )
            if tc.get("id"):
                slot["id"] = str(tc["id"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["function"]["arguments"] += str(fn["arguments"])
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }
    if tc_acc:
        msg["tool_calls"] = [tc_acc[i] for i in sorted(tc_acc)]
    return msg, usage, finish_reason


def _default_non_noop_random_mutation(
    current_recipe: dict[str, Any], rng: random.Random, bounds: Any | None = None
) -> dict[str, Any]:
    w_min = float(getattr(bounds, "weight_min", 0.0)) if bounds is not None else 0.0
    w_max = float(getattr(bounds, "weight_max", 2.0)) if bounds is not None else 2.0
    w_step = float(getattr(bounds, "max_weight_step", 0.25)) if bounds is not None else 0.25
    a_min = float(getattr(bounds, "alpha_min", 0.5)) if bounds is not None else 0.5
    a_max = float(getattr(bounds, "alpha_max", 1.5)) if bounds is not None else 1.5
    a_step = float(getattr(bounds, "max_alpha_step", 0.20)) if bounds is not None else 0.20

    def _jitter(val: float, lo: float, hi: float, max_step: float) -> float:
        delta = rng.uniform(-max_step, max_step)
        if abs(delta) < 1e-3:
            delta = math.copysign(min(max_step, 0.05), 1.0 if val + 0.05 <= hi else -1.0)
        return round(min(hi, max(lo, float(val) + delta)), 4)

    for _ in range(16):
        out = copy.deepcopy(current_recipe)
        donors = out.get("donors") or []
        if not donors:
            raise ValueError("recipe has no donors to mutate")
        idx = rng.randrange(len(donors))
        donors[idx]["weight"] = _jitter(float(donors[idx].get("weight", 0.0)), w_min, w_max, w_step)
        if rng.random() < 0.5 and "global_alpha" in out:
            out["global_alpha"] = _jitter(float(out["global_alpha"]), a_min, a_max, a_step)
        if out != current_recipe:
            return out
    out = copy.deepcopy(current_recipe)
    d = out["donors"][0]
    cur_w = float(d["weight"])
    d["weight"] = round(min(w_max, cur_w + 0.10) if cur_w + 0.10 <= w_max else max(w_min, cur_w - 0.10), 4)
    return out


# ---------------------------------------------------------------------------
# Declarative config & pluggable treatment contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptTreatment:
    """Declarative prompt & generation treatment attached per arm."""

    name: str
    system_prompt: str = ""
    system_prompt_suffix: str = ""
    max_tokens: int = 8192
    enable_thinking: bool = True
    temperature: float = 0.7
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("PromptTreatment.name must be a non-empty string.")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError(f"PromptTreatment.max_tokens must be an integer >= 1, got {self.max_tokens!r}.")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(float(self.temperature))
            or float(self.temperature) < 0.0
        ):
            raise ValueError(
                f"PromptTreatment.temperature must be a finite number >= 0.0, got {self.temperature!r}."
            )
        if not isinstance(self.extra_body, dict):
            raise ValueError("PromptTreatment.extra_body must be a dict.")
        object.__setattr__(self, "temperature", float(self.temperature))
        object.__setattr__(self, "enable_thinking", bool(self.enable_thinking))
        object.__setattr__(self, "extra_body", copy.deepcopy(self.extra_body))

    def render_system_prompt(self, base_prompt: str) -> str:
        """Render the effective system prompt for this treatment."""
        head = self.system_prompt if self.system_prompt else base_prompt
        return f"{head}{self.system_prompt_suffix}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "system_prompt": self.system_prompt,
            "system_prompt_suffix": self.system_prompt_suffix,
            "max_tokens": self.max_tokens,
            "enable_thinking": self.enable_thinking,
            "temperature": self.temperature,
            "extra_body": copy.deepcopy(self.extra_body),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PromptTreatment:
        if not isinstance(data, dict):
            raise ValueError("PromptTreatment config must be a JSON object.")
        return cls(
            name=data.get("name", ""),
            system_prompt=str(data.get("system_prompt", "")),
            system_prompt_suffix=str(data.get("system_prompt_suffix", "")),
            max_tokens=data.get("max_tokens", 8192),
            enable_thinking=data.get("enable_thinking", True),
            temperature=data.get("temperature", 0.7),
            extra_body=data.get("extra_body", {}),
        )


@dataclass(frozen=True)
class ArmPolicy:
    """Declarative policy defining how one experimental arm behaves."""

    arm_id: str
    mode: ArmMode
    treatment: PromptTreatment = field(default_factory=lambda: PromptTreatment(name="default"))
    starting_coding_uri: str = ""
    starting_orch_uri: str = ""
    cadence_s: tuple[float, ...] = ()
    canary_max_tokens: int = 512

    def __post_init__(self) -> None:
        if not isinstance(self.arm_id, str) or not self.arm_id.strip():
            raise ValueError("ArmPolicy.arm_id must be a non-empty string.")
        if self.mode not in ALLOWED_ARM_MODES:
            raise ValueError(
                f"Invalid ArmPolicy.mode {self.mode!r}; expected one of {sorted(ALLOWED_ARM_MODES)}."
            )
        if (
            isinstance(self.canary_max_tokens, bool)
            or not isinstance(self.canary_max_tokens, int)
            or self.canary_max_tokens < 1
        ):
            raise ValueError(
                f"ArmPolicy.canary_max_tokens must be an integer >= 1, got {self.canary_max_tokens!r}."
            )
        cad = tuple(float(x) for x in self.cadence_s)
        for val in cad:
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"ArmPolicy.cadence_s values must be finite and >= 0.0, got {val!r}.")
        object.__setattr__(self, "cadence_s", cad)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "mode": self.mode,
            "treatment": self.treatment.to_dict(),
            "starting_coding_uri": self.starting_coding_uri,
            "starting_orch_uri": self.starting_orch_uri,
            "cadence_s": list(self.cadence_s),
            "canary_max_tokens": self.canary_max_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArmPolicy:
        if not isinstance(data, dict):
            raise ValueError("ArmPolicy config must be a JSON object.")
        raw_treatment = data.get("treatment")
        treatment = (
            PromptTreatment.from_dict(raw_treatment)
            if isinstance(raw_treatment, dict)
            else PromptTreatment(name="default")
        )
        return cls(
            arm_id=data.get("arm_id", ""),
            mode=data.get("mode", ""),
            treatment=treatment,
            starting_coding_uri=str(data.get("starting_coding_uri", "")),
            starting_orch_uri=str(data.get("starting_orch_uri", "")),
            cadence_s=tuple(data.get("cadence_s", ())),
            canary_max_tokens=data.get("canary_max_tokens", 512),
        )


@dataclass(frozen=True)
class BlockSpec:
    """One scheduled experimental block."""

    block_id: str
    arm_id: str
    pair_idx: int
    within_pair_pos: int
    pair_order: str
    base_seed: int
    placebo_source: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id.strip():
            raise ValueError("BlockSpec.block_id must be a non-empty string.")
        if not isinstance(self.arm_id, str) or not self.arm_id.strip():
            raise ValueError("BlockSpec.arm_id must be a non-empty string.")
        if isinstance(self.pair_idx, bool) or not isinstance(self.pair_idx, int) or self.pair_idx < 0:
            raise ValueError(f"BlockSpec.pair_idx must be an integer >= 0, got {self.pair_idx!r}.")
        if (
            isinstance(self.within_pair_pos, bool)
            or not isinstance(self.within_pair_pos, int)
            or self.within_pair_pos < 0
        ):
            raise ValueError(
                f"BlockSpec.within_pair_pos must be an integer >= 0, got {self.within_pair_pos!r}."
            )
        if isinstance(self.base_seed, bool) or not isinstance(self.base_seed, int):
            raise ValueError(f"BlockSpec.base_seed must be an integer, got {self.base_seed!r}.")
        if self.placebo_source is not None:
            clean = str(self.placebo_source).strip()
            object.__setattr__(self, "placebo_source", clean or None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "arm_id": self.arm_id,
            "pair_idx": self.pair_idx,
            "within_pair_pos": self.within_pair_pos,
            "pair_order": self.pair_order,
            "base_seed": self.base_seed,
            "placebo_source": self.placebo_source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BlockSpec:
        if not isinstance(data, dict):
            raise ValueError("BlockSpec config must be a JSON object.")
        return cls(
            block_id=data.get("block_id", ""),
            arm_id=data.get("arm_id", ""),
            pair_idx=data.get("pair_idx", -1),
            within_pair_pos=data.get("within_pair_pos", -1),
            pair_order=str(data.get("pair_order", "")),
            base_seed=data.get("base_seed", 0),
            placebo_source=data.get("placebo_source"),
        )


@dataclass(frozen=True)
class CampaignSpec:
    """Validated declarative specification for a multi-block Python optimization campaign."""

    schema: str
    campaign_name: str
    task_name: str
    block_wall_s: float
    worker_count: int
    arms: dict[str, ArmPolicy]
    schedule: tuple[BlockSpec, ...]
    stock_baseline_score: float
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.schema, str) or not self.schema.strip():
            raise ValueError("CampaignSpec.schema must be a non-empty string.")
        if not isinstance(self.campaign_name, str) or not self.campaign_name.strip():
            raise ValueError("CampaignSpec.campaign_name must be a non-empty string.")
        if not isinstance(self.task_name, str) or not self.task_name.strip():
            raise ValueError("CampaignSpec.task_name must be a non-empty string.")
        if (
            isinstance(self.block_wall_s, bool)
            or not isinstance(self.block_wall_s, (int, float))
            or not math.isfinite(float(self.block_wall_s))
            or float(self.block_wall_s) <= 0.0
        ):
            raise ValueError(
                f"CampaignSpec.block_wall_s must be a finite number > 0, got {self.block_wall_s!r}."
            )
        if isinstance(self.worker_count, bool) or not isinstance(self.worker_count, int) or self.worker_count < 1:
            raise ValueError(
                f"CampaignSpec.worker_count must be an integer >= 1, got {self.worker_count!r}."
            )
        if (
            isinstance(self.stock_baseline_score, bool)
            or not isinstance(self.stock_baseline_score, (int, float))
            or not math.isfinite(float(self.stock_baseline_score))
        ):
            raise ValueError(
                f"CampaignSpec.stock_baseline_score must be finite, got {self.stock_baseline_score!r}."
            )
        if not isinstance(self.arms, dict) or not self.arms:
            raise ValueError("CampaignSpec.arms must be a non-empty mapping.")
        arms_copy: dict[str, ArmPolicy] = {}
        for key, policy in self.arms.items():
            if not isinstance(policy, ArmPolicy):
                raise ValueError(f"CampaignSpec.arms[{key!r}] must be an ArmPolicy.")
            if key != policy.arm_id:
                raise ValueError(f"CampaignSpec.arms key {key!r} != ArmPolicy.arm_id {policy.arm_id!r}.")
            arms_copy[key] = policy
        sched = tuple(self.schedule)
        if not sched:
            raise ValueError("CampaignSpec.schedule must be non-empty.")
        seen_ids: set[str] = set()
        seen_pair_arms: set[tuple[int, str]] = set()
        by_pair: dict[int, list[BlockSpec]] = {}
        for blk in sched:
            if not isinstance(blk, BlockSpec):
                raise ValueError("CampaignSpec.schedule entries must be BlockSpec instances.")
            if blk.block_id in seen_ids:
                raise ValueError(f"Duplicate block_id in CampaignSpec.schedule: {blk.block_id!r}.")
            seen_ids.add(blk.block_id)
            if blk.arm_id not in arms_copy:
                raise ValueError(
                    f"Block {blk.block_id!r} references unknown arm_id {blk.arm_id!r}."
                )
            pair_arm_key = (blk.pair_idx, blk.arm_id)
            if pair_arm_key in seen_pair_arms:
                raise ValueError(
                    f"Duplicate (pair_idx, arm_id) in CampaignSpec.schedule: "
                    f"({blk.pair_idx}, {blk.arm_id!r})."
                )
            seen_pair_arms.add(pair_arm_key)
            by_pair.setdefault(blk.pair_idx, []).append(blk)
            if arms_copy[blk.arm_id].mode == "placebo_telemetry" and not blk.placebo_source:
                raise ValueError(
                    f"Block {blk.block_id!r} uses placebo_telemetry arm {blk.arm_id!r} "
                    "without a placebo_source."
                )
        if len(arms_copy) >= 2:
            expected_arm_ids = set(arms_copy.keys())
            for pair_idx, pair_blocks in sorted(by_pair.items()):
                present_arm_ids = {b.arm_id for b in pair_blocks}
                if present_arm_ids != expected_arm_ids:
                    missing = sorted(expected_arm_ids - present_arm_ids)
                    raise ValueError(
                        f"Incomplete pair {pair_idx} in CampaignSpec.schedule: "
                        f"missing arm(s) {missing}."
                    )
                seeds = {b.base_seed for b in pair_blocks}
                if len(seeds) > 1:
                    raise ValueError(
                        f"Mismatched base_seed within pair {pair_idx}: {sorted(seeds)}."
                    )
        object.__setattr__(self, "block_wall_s", float(self.block_wall_s))
        object.__setattr__(self, "stock_baseline_score", float(self.stock_baseline_score))
        object.__setattr__(self, "arms", arms_copy)
        object.__setattr__(self, "schedule", sched)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CampaignSpec:
        if not isinstance(data, dict):
            raise ValueError("CampaignSpec config must be a JSON object.")
        raw_arms = data.get("arms")
        if not isinstance(raw_arms, dict):
            raise ValueError("CampaignSpec.arms must be a JSON object.")
        arms: dict[str, ArmPolicy] = {}
        for key, raw_policy in raw_arms.items():
            if not isinstance(raw_policy, dict):
                raise ValueError(f"CampaignSpec.arms[{key!r}] must be a JSON object.")
            merged = dict(raw_policy)
            merged.setdefault("arm_id", key)
            arms[key] = ArmPolicy.from_dict(merged)
        raw_schedule = data.get("schedule")
        if not isinstance(raw_schedule, list):
            raise ValueError("CampaignSpec.schedule must be a JSON array.")
        schedule = tuple(BlockSpec.from_dict(item) for item in raw_schedule)
        return cls(
            schema=str(data.get("schema", "")),
            campaign_name=str(data.get("campaign_name", "")),
            task_name=str(data.get("task_name", "")),
            block_wall_s=data.get("block_wall_s", 0.0),
            worker_count=data.get("worker_count", 0),
            arms=arms,
            schedule=schedule,
            stock_baseline_score=data.get("stock_baseline_score", 0.0),
            note=str(data.get("note", "")),
        )

    @classmethod
    def from_json(cls, path: Path | str) -> CampaignSpec:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_prereg_dict(
        self,
        *,
        initial_program_sha256: str,
        evaluator_sha256: str,
        placebo_bank_sha256: str = "",
    ) -> dict[str, Any]:
        """Build a canonical preregistration payload ready for `CampaignSession`."""
        prereg: dict[str, Any] = {
            "schema": self.schema,
            "campaign_name": self.campaign_name,
            "task_name": self.task_name,
            "block_wall_s": self.block_wall_s,
            "worker_count": self.worker_count,
            "stock_baseline_score": self.stock_baseline_score,
            "note": self.note,
            "initial_program_sha256": initial_program_sha256,
            "evaluator_sha256": evaluator_sha256,
            "placebo_bank_sha256": placebo_bank_sha256,
            "arms": {k: self.arms[k].to_dict() for k in sorted(self.arms)},
            "schedule": [b.to_dict() for b in self.schedule],
        }
        prereg["config_sha256"] = canonical_config_sha256(prereg)
        return prereg

    def canonical_config_sha256(
        self,
        *,
        initial_program_sha256: str,
        evaluator_sha256: str,
        placebo_bank_sha256: str = "",
    ) -> str:
        return canonical_config_sha256(
            self.to_prereg_dict(
                initial_program_sha256=initial_program_sha256,
                evaluator_sha256=evaluator_sha256,
                placebo_bank_sha256=placebo_bank_sha256,
            )
        )


# ---------------------------------------------------------------------------
# Explicit ports & adapters (zero global monkeypatching)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalOutcome:
    """Normalized candidate evaluation result."""

    score: float
    metrics: dict[str, Any]
    wall_s: float
    failed: bool
    error: str


@runtime_checkable
class ChatClient(Protocol):
    """Protocol for OpenAI-compatible streaming chat completions."""

    def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        seed: int | None = None,
        enable_thinking: bool = True,
        extra_body: dict[str, Any] | None = None,
        timeout_s: float = 240.0,
    ) -> tuple[dict[str, Any], dict[str, Any], str, float, str]: ...


class HttpChatClient:
    """Production HTTP SSE client targeting an OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.strip().rstrip("/")

    def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        seed: int | None = None,
        enable_thinking: bool = True,
        extra_body: dict[str, Any] | None = None,
        timeout_s: float = 240.0,
    ) -> tuple[dict[str, Any], dict[str, Any], str, float, str]:
        endpoint = self.base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if extra_body:
            for key, val in extra_body.items():
                if key == "chat_template_kwargs" and isinstance(val, dict):
                    payload["chat_template_kwargs"].update(val)
                else:
                    payload[key] = val
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if seed is not None:
            payload["seed"] = int(seed)
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                msg, usage, fin = _parse_sse_chat_stream(resp)
            return msg, usage, fin, round(time.monotonic() - t0, 3), ""
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            return {}, {}, "http_error", round(time.monotonic() - t0, 3), f"HTTP {exc.code}: {body}"
        except Exception as exc:  # noqa: BLE001
            return {}, {}, "error", round(time.monotonic() - t0, 3), f"{type(exc).__name__}: {exc}"


class InMemoryChatClient:
    """In-memory test double recording rendered prompts/params and returning scripted replies."""

    def __init__(
        self,
        responses: Sequence[tuple[dict[str, Any], dict[str, Any], str, float, str]] | None = None,
        *,
        responder: Callable[..., tuple[dict[str, Any], dict[str, Any], str, float, str]] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._queue: deque[tuple[dict[str, Any], dict[str, Any], str, float, str]] = deque(
            responses or ()
        )
        self._responder = responder

    def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        seed: int | None = None,
        enable_thinking: bool = True,
        extra_body: dict[str, Any] | None = None,
        timeout_s: float = 240.0,
    ) -> tuple[dict[str, Any], dict[str, Any], str, float, str]:
        call = {
            "model": model,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_tokens": max_tokens,
            "tools": tools,
            "temperature": temperature,
            "seed": seed,
            "enable_thinking": enable_thinking,
            "extra_body": copy.deepcopy(extra_body or {}),
            "timeout_s": timeout_s,
        }
        with self._lock:
            self.calls.append(call)
            if self._queue:
                return self._queue.popleft()
            responder = self._responder
        if responder is not None:
            return responder(**call)
        return (
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc-0",
                        "type": "function",
                        "function": {
                            "name": "submit_python_program",
                            "arguments": json.dumps(
                                {"hypothesis": "noop", "code": "def solve():\n    return 0\n"}
                            ),
                        },
                    }
                ],
            },
            {"prompt_tokens": 10, "completion_tokens": 10},
            "tool_calls",
            0.001,
            "",
        )


@runtime_checkable
class CandidateEvaluatorPort(Protocol):
    """Protocol for isolated candidate Python evaluation."""

    def evaluate(
        self, evaluator_src: str, program_src: str, *, timeout_s: float = 45.0
    ) -> EvalOutcome: ...


class SubstratePythonEvaluatorAdapter:
    """Production adapter delegating candidate evaluation to Wave A `run_substrate_fanout_batch`."""

    def __init__(
        self,
        *,
        atespace: str = DEFAULT_ATESPACE,
        template: str = "py-eval-v1",
        fanout_bin: str = "substrate-fanout",
        runner: FanoutRunner | None = None,
    ) -> None:
        self.atespace = atespace
        self.template = template
        self.fanout_bin = fanout_bin
        self.runner = runner

    def evaluate(
        self, evaluator_src: str, program_src: str, *, timeout_s: float = 45.0
    ) -> EvalOutcome:
        t0 = time.monotonic()
        inner_timeout = max(1, math.ceil(float(timeout_s)))
        task = FanoutTask(
            task_id="eval",
            code=_build_substrate_eval_code(
                evaluator_src, program_src, "solution.py", timeout_s=inner_timeout
            ),
            timeout_s=float(inner_timeout) + 10.0,
        )
        rec = run_substrate_fanout_batch(
            [task],
            template=self.template,
            atespace=self.atespace,
            concurrency=1,
            fanout_bin=self.fanout_bin,
            runner=self.runner,
        )["eval"]
        wall_s = round(time.monotonic() - t0, 3)
        return _parse_eval_stdout(rec.stdout, rec.stderr, error=rec.error, wall_s=wall_s)


class InMemoryEvaluatorAdapter:
    """In-memory test double recording evaluations and returning scripted `EvalOutcome`s."""

    def __init__(
        self,
        outcomes: Sequence[EvalOutcome] | None = None,
        *,
        responder: Callable[[str, str], EvalOutcome] | None = None,
        default_score: float = 0.5,
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()
        self._queue: deque[EvalOutcome] = deque(outcomes or ())
        self._responder = responder
        self._default_score = float(default_score)

    def evaluate(
        self, evaluator_src: str, program_src: str, *, timeout_s: float = 45.0
    ) -> EvalOutcome:
        with self._lock:
            self.calls.append((evaluator_src, program_src))
            if self._queue:
                return self._queue.popleft()
            responder = self._responder
        if responder is not None:
            return responder(evaluator_src, program_src)
        return EvalOutcome(
            score=self._default_score,
            metrics={"combined_score": self._default_score},
            wall_s=0.001,
            failed=False,
            error="",
        )


@runtime_checkable
class ServedModelsPort(Protocol):
    """Protocol querying the live inference server's served model IDs."""

    def served_models(self) -> list[str]: ...


class HttpServedModelsClient:
    """Production adapter reading `data[].id` from an OpenAI-compatible `/v1/models` endpoint."""

    def __init__(self, models_url: str, *, timeout_s: float = 20.0) -> None:
        self.models_url = models_url.strip()
        self.timeout_s = float(timeout_s)

    def served_models(self) -> list[str]:
        try:
            with urllib.request.urlopen(self.models_url, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return sorted(str(x.get("id")) for x in (data.get("data") or []))
        except Exception:  # noqa: BLE001
            return []


class InMemoryServedModelsClient:
    """In-memory test double returning a deterministic served model list."""

    def __init__(self, models: Sequence[str] = ("role/coding", "role/orch")) -> None:
        self._models = list(models)
        self.calls = 0

    def served_models(self) -> list[str]:
        self.calls += 1
        return list(self._models)


def make_guarded_admin_swap(
    mode: str,
    admin_client: CartridgeAdminClient,
) -> Callable[..., dict[str, Any]]:
    """Fail-closed wrapper preventing `static` arms from ever mutating adapters."""
    if mode not in ALLOWED_ARM_MODES:
        raise ValueError(f"Unknown arm mode {mode!r}; expected one of {sorted(ALLOWED_ARM_MODES)}.")

    def _swap(
        route: str,
        uri: str,
        *,
        expected_lora_name: str | None = None,
        allow_unchanged: bool = False,
        require_lora_name: bool = False,
    ) -> dict[str, Any]:
        if mode == "static":
            raise StaticArmSwapError(
                f"Static arm attempted forbidden swap on {route!r} -> {uri!r}"
            )
        return admin_client.swap(
            route,
            uri=str(uri),
            expected_lora_name=expected_lora_name,
            allow_unchanged=allow_unchanged,
            require_lora_name=require_lora_name,
        )

    return _swap


@runtime_checkable
class StagingRepoStore(Protocol):
    """Protocol for compiling/uploading and deleting temporary adapter staging repos."""

    def compile_and_upload(
        self,
        recipe_dict: dict[str, Any],
        repo_id: str,
        *,
        on_repo_created: Callable[[str], None] | None = None,
    ) -> tuple[float, float, str]: ...

    def delete(self, repo_id: str) -> bool: ...


class HfStagingRepoStore:
    """Production adapter compiling PEFT deltas and managing private Hugging Face staging repos."""

    def compile_and_upload(
        self,
        recipe_dict: dict[str, Any],
        repo_id: str,
        *,
        on_repo_created: Callable[[str], None] | None = None,
    ) -> tuple[float, float, str]:
        import py_opt_harness as poh

        return poh.compile_and_upload_recipe(
            recipe_dict, repo_id, on_repo_created=on_repo_created
        )

    def delete(self, repo_id: str) -> bool:
        import py_opt_harness as poh

        return poh.safe_delete_hf_repo(repo_id)


class InMemoryStagingRepoStore:
    """In-memory test double tracking created and deleted staging repositories."""

    def __init__(self, *, delete_ok: bool = True) -> None:
        self.created: list[str] = []
        self.deleted: list[str] = []
        self.recipes: list[dict[str, Any]] = []
        self._delete_ok = delete_ok
        self._counter = 0

    def compile_and_upload(
        self,
        recipe_dict: dict[str, Any],
        repo_id: str,
        *,
        on_repo_created: Callable[[str], None] | None = None,
    ) -> tuple[float, float, str]:
        self._counter += 1
        self.created.append(repo_id)
        self.recipes.append(copy.deepcopy(recipe_dict))
        if on_repo_created is not None:
            on_repo_created(repo_id)
        sha = hashlib.sha256(f"{repo_id}:{self._counter}".encode("utf-8")).hexdigest()[:16]
        return 0.001, 0.001, sha

    def delete(self, repo_id: str) -> bool:
        self.deleted.append(repo_id)
        return self._delete_ok


@runtime_checkable
class CanaryPanelPort(Protocol):
    """Protocol for running sealed incumbent/challenger canary panels."""

    def measure_incumbent(
        self,
        *,
        panel_id: int,
        route_model: str,
        adapter_sha: str,
        incumbent_cache: Any,
        max_tokens: int,
        budget: BudgetLedger | None = None,
    ) -> tuple[list[Any], float]: ...

    def evaluate_challenger(
        self,
        *,
        panel_id: int,
        route_model: str,
        adapter_sha: str,
        incumbent_sha: str,
        incumbent_cache: Any,
        max_tokens: int,
        budget: BudgetLedger | None = None,
    ) -> tuple[Any, float]: ...


class LiveCanaryPanelAdapter:
    """Production adapter calling unified canary helpers in `py_opt_harness`."""

    def __init__(self, *, proxy_url: str, atespace: str = DEFAULT_ATESPACE) -> None:
        self.proxy_url = proxy_url
        self.atespace = atespace

    def measure_incumbent(
        self,
        *,
        panel_id: int,
        route_model: str,
        adapter_sha: str,
        incumbent_cache: Any,
        max_tokens: int,
        budget: BudgetLedger | None = None,
    ) -> tuple[list[Any], float]:
        import py_opt_harness as poh

        return poh.measure_incumbent_panel_live(
            panel_id=panel_id,
            proxy_url=self.proxy_url,
            route_model=route_model,
            adapter_sha=adapter_sha,
            incumbent_cache=incumbent_cache,
            max_tokens=max_tokens,
            atespace=self.atespace,
            budget=budget,
        )

    def evaluate_challenger(
        self,
        *,
        panel_id: int,
        route_model: str,
        adapter_sha: str,
        incumbent_sha: str,
        incumbent_cache: Any,
        max_tokens: int,
        budget: BudgetLedger | None = None,
    ) -> tuple[Any, float]:
        import py_opt_harness as poh

        return poh.run_canary_panel_live(
            panel_id=panel_id,
            proxy_url=self.proxy_url,
            route_model=route_model,
            adapter_sha=adapter_sha,
            incumbent_sha=incumbent_sha,
            incumbent_cache=incumbent_cache,
            max_tokens=max_tokens,
            atespace=self.atespace,
            budget=budget,
        )


class InMemoryCanaryPanelAdapter:
    """In-memory test double returning scripted canary outcomes."""

    def __init__(
        self,
        outcomes: Sequence[Any] | None = None,
        *,
        incumbent_scores: list[Any] | None = None,
    ) -> None:
        self._outcomes: deque[Any] = deque(outcomes or ())
        self._incumbent_scores = incumbent_scores
        self.incumbent_calls: list[dict[str, Any]] = []
        self.challenger_calls: list[dict[str, Any]] = []

    def measure_incumbent(
        self,
        *,
        panel_id: int,
        route_model: str,
        adapter_sha: str,
        incumbent_cache: Any,
        max_tokens: int,
        budget: BudgetLedger | None = None,
    ) -> tuple[list[Any], float]:
        from py_canary_bank import CanaryTaskScore

        self.incumbent_calls.append({"panel_id": panel_id, "adapter_sha": adapter_sha})
        cached = incumbent_cache.get(panel_id, adapter_sha)
        if cached is not None:
            return cached, 0.0
        scores = (
            list(self._incumbent_scores)
            if self._incumbent_scores is not None
            else [CanaryTaskScore(f"t{i}", "num_stability", 1, False, False, "ok") for i in range(4)]
        )
        incumbent_cache.put(panel_id, adapter_sha, scores)
        if budget is not None:
            budget.steward_canary_s += 0.001
        return scores, 0.001

    def evaluate_challenger(
        self,
        *,
        panel_id: int,
        route_model: str,
        adapter_sha: str,
        incumbent_sha: str,
        incumbent_cache: Any,
        max_tokens: int,
        budget: BudgetLedger | None = None,
    ) -> tuple[Any, float]:
        from py_canary_bank import CanaryPanelOutcome, CanaryTaskScore

        self.challenger_calls.append(
            {"panel_id": panel_id, "adapter_sha": adapter_sha, "incumbent_sha": incumbent_sha}
        )
        if self._outcomes:
            outcome = self._outcomes.popleft()
        else:
            tasks = [asdict(CanaryTaskScore(f"t{i}", "num_stability", 1, False, False, "ok")) for i in range(4)]
            outcome = CanaryPanelOutcome(
                panel_id=panel_id,
                promoted=False,
                reason="insufficient_gain:4<5",
                incumbent_total=4,
                challenger_total=4,
                incumbent_truncations=0,
                challenger_truncations=0,
                regressions=[],
                incumbent_tasks=tasks,
                challenger_tasks=tasks,
            )
        if budget is not None:
            budget.steward_canary_s += 0.001
        return outcome, 0.001


@dataclass
class CampaignPorts:
    """Explicit dependency bundle injected into `run_block` and `run_campaign`."""

    chat: ChatClient
    evaluator: CandidateEvaluatorPort
    models: ServedModelsPort
    admin: CartridgeAdminClient
    staging: StagingRepoStore
    canary: CanaryPanelPort
    proposer: Callable[[dict[str, Any], dict[str, Any], int, Any], tuple[dict[str, Any], dict[str, Any]]] | None = None
    alert_fn: Callable[[str, list[str]], bool] | None = None


def make_default_ports(
    *,
    proxy_url: str,
    admin_url: str,
    vllm_models_url: str,
    atespace: str = DEFAULT_ATESPACE,
    admin_token: str = "",
) -> CampaignPorts:
    """Build production HTTP/substrate ports with zero global monkeypatching."""
    import py_opt_harness as poh

    return CampaignPorts(
        chat=HttpChatClient(proxy_url),
        evaluator=SubstratePythonEvaluatorAdapter(atespace=atespace),
        models=HttpServedModelsClient(vllm_models_url),
        admin=HttpCartridgeAdminClient(
            _normalize_admin_base_url(admin_url), admin_token=admin_token, timeout_s=180.0
        ),
        staging=HfStagingRepoStore(),
        canary=LiveCanaryPanelAdapter(proxy_url=proxy_url, atespace=atespace),
        proposer=poh.propose_telemetry_guided_mutation,
        alert_fn=(
            lambda body, tags: poh.post_board_alert(poh.BOARD_TELEMETRY_URL, body, tags)
            if poh.BOARD_TELEMETRY_URL
            else False
        ),
    )


# ---------------------------------------------------------------------------
# Deep campaign & block orchestration
# ---------------------------------------------------------------------------


def _default_starting_uris() -> tuple[str, str]:
    import py_opt_harness as poh

    return poh.STARTING_CODING_URI, poh.STARTING_ORCH_URI


def _default_prompt_helpers() -> tuple[str, dict[str, Any], Callable[..., str]]:
    import py_opt_harness as poh

    return poh.SYSTEM_PROMPT, poh.SUBMIT_PY_TOOL, poh.build_opt_prompt


def _default_recipe_and_bounds() -> tuple[dict[str, Any], Any]:
    import py_opt_harness as poh

    return poh.starting_recipe_dict(), poh.SimpleBounds()


def compute_paired_summary(spec: CampaignSpec, blocks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-arm aggregates and order-invariant exact paired sign-flip p-value."""
    arm_ids = sorted(spec.arms.keys())
    by_arm: dict[str, list[dict[str, Any]]] = {aid: [] for aid in arm_ids}
    seen_pair_arms: set[tuple[int, str]] = set()
    by_pair: dict[int, dict[str, float]] = {}
    pair_seeds: dict[int, set[int]] = {}

    for blk in blocks:
        aid = str(blk.get("arm_id") or blk.get("arm") or "")
        pid = int(blk["pair_idx"])
        key = (pid, aid)
        if key in seen_pair_arms:
            raise ValueError(f"Duplicate (pair_idx, arm_id) in blocks: ({pid}, {aid!r}).")
        seen_pair_arms.add(key)
        by_arm.setdefault(aid, []).append(blk)
        by_pair.setdefault(pid, {})[aid] = float(blk["best_score"])
        raw_seed = blk.get("pair_base_seed", blk.get("base_seed"))
        if raw_seed is not None:
            pair_seeds.setdefault(pid, set()).add(int(raw_seed))

    arm_stats: dict[str, Any] = {}
    for aid, rows in by_arm.items():
        sorted_rows = sorted(rows, key=lambda r: (int(r["pair_idx"]), str(r["block_id"])))
        scores = [float(r["best_score"]) for r in sorted_rows]
        arm_stats[aid] = {
            "n_blocks": len(sorted_rows),
            "mean_best_score": round(sum(scores) / len(scores), 6) if scores else 0.0,
            "block_ids": [r["block_id"] for r in sorted_rows],
        }

    paired_test: dict[str, Any] | None = None
    if len(arm_ids) >= 2:
        expected_arm_ids = set(arm_ids)
        for pid, pair_map in sorted(by_pair.items()):
            present = set(pair_map.keys())
            if present != expected_arm_ids:
                missing = sorted(expected_arm_ids - present)
                raise ValueError(f"Incomplete pair {pid} in blocks: missing arm(s) {missing}.")
            seeds = pair_seeds.get(pid, set())
            if len(seeds) > 1:
                raise ValueError(f"Mismatched base_seed within pair {pid}: {sorted(seeds)}.")

    if len(arm_ids) == 2 and by_pair:
        a_id, b_id = arm_ids[0], arm_ids[1]
        diffs = [pair[a_id] - pair[b_id] for _, pair in sorted(by_pair.items())]
        paired_test = {
            "contrast": f"{a_id} - {b_id}",
            **exact_paired_sign_flip_p(diffs),
        }
    return {"arms": arm_stats, "paired_test": paired_test}


def run_block(
    *,
    spec: CampaignSpec,
    block: BlockSpec,
    init_code: str,
    eval_src: str,
    prereg: dict[str, Any],
    ports: CampaignPorts,
    out_dir: Path,
    placebo_bank: dict[str, Any] | None = None,
    staging_prefix: str | None = None,
    base_system_prompt: str | None = None,
    submit_tool: dict[str, Any] | None = None,
    user_prompt_builder: Callable[..., str] | None = None,
    starting_recipe: dict[str, Any] | None = None,
    bounds: Any | None = None,
) -> dict[str, Any]:
    """Execute one scheduled block with pause-barrier stewardship, rollback safety, and atomic resume."""
    from py_canary_bank import CanaryTaskScore, IncumbentCanaryCache

    arm_policy = spec.arms[block.arm_id]
    block_id = block.block_id
    wall_budget_s = spec.block_wall_s
    worker_count = spec.worker_count
    parent_score = spec.stock_baseline_score

    block_events_path = out_dir / f"block_{block_id}_events.jsonl"
    block_swaps_path = out_dir / f"block_{block_id}_swaps.jsonl"
    block_best_path = out_dir / f"block_{block_id}_best.py"
    block_summary_path = out_dir / f"block_{block_id}_summary.json"

    computed_cfg_sha = canonical_config_sha256(prereg)
    stored_cfg_sha = str(prereg.get("config_sha256") or "")
    if stored_cfg_sha and stored_cfg_sha != computed_cfg_sha:
        raise RuntimeError(
            f"Preregistration config_sha256 tampered/stale for {block_id}: "
            f"stored={stored_cfg_sha!r}, recomputed={computed_cfg_sha!r}"
        )
    expected_cfg_sha = computed_cfg_sha
    if block_summary_path.exists():
        existing = json.loads(block_summary_path.read_text(encoding="utf-8"))
        prev_sha = str(existing.get("config_sha256") or "")
        if prev_sha != expected_cfg_sha:
            raise RuntimeError(
                f"Refusing to resume {block_id}: config_sha256 mismatch "
                f"(summary={prev_sha!r}, expected={expected_cfg_sha!r})"
            )
        print(f"[BLOCK {block_id}] Already completed (hash verified) — skipping.", flush=True)
        return existing

    if base_system_prompt is None or submit_tool is None or user_prompt_builder is None:
        def_sys, def_tool, def_builder = _default_prompt_helpers()
        base_system_prompt = def_sys if base_system_prompt is None else base_system_prompt
        submit_tool = def_tool if submit_tool is None else submit_tool
        user_prompt_builder = def_builder if user_prompt_builder is None else user_prompt_builder

    rendered_system_prompt = arm_policy.treatment.render_system_prompt(base_system_prompt)
    default_coding_uri, default_orch_uri = _default_starting_uris()
    starting_coding_uri = arm_policy.starting_coding_uri or default_coding_uri
    starting_orch_uri = arm_policy.starting_orch_uri or default_orch_uri

    if starting_recipe is None or bounds is None:
        def_recipe, def_bounds = _default_recipe_and_bounds()
        starting_recipe = def_recipe if starting_recipe is None else starting_recipe
        bounds = def_bounds if bounds is None else bounds

    run_id = f"r{int(time.time())}-{secrets.token_hex(3)}"
    created_staging_repos: set[str] = set()
    owner = os.environ.get("WSP_HF_OWNER", "btdeviant")
    eff_staging_prefix = (
        staging_prefix
        if staging_prefix is not None
        else f"{owner}/wsp-stage-{spec.campaign_name}-"
    )
    print(
        f"\n=== BLOCK {block_id} | arm_id={block.arm_id} (mode={arm_policy.mode}) "
        f"| treatment={arm_policy.treatment.name} | pair={block.pair_idx} "
        f"(order={block.pair_order} pos={block.within_pair_pos}) "
        f"| placebo_src={block.placebo_source} | seed={block.base_seed} "
        f"| budget={wall_budget_s:.0f}s | run_id={run_id} ===",
        flush=True,
    )
    ports.admin.swap("role/coding", uri=starting_coding_uri, require_lora_name=False)
    ports.admin.swap("role/orch", uri=starting_orch_uri, require_lora_name=False)
    served = ports.models.served_models()
    print(
        f"[BLOCK {block_id}] Reset OK; served={served}; staging_prefix={eff_staging_prefix}{run_id}-",
        flush=True,
    )

    guarded_swap = make_guarded_admin_swap(arm_policy.mode, ports.admin)
    proposer = ports.proposer
    if proposer is None and arm_policy.mode in ("aligned_telemetry", "placebo_telemetry"):
        import py_opt_harness as poh

        proposer = poh.propose_telemetry_guided_mutation

    budget = BudgetLedger(wall_budget_s=wall_budget_s)
    state_lock = threading.Lock()
    pause_event = threading.Event()
    pause_event.set()
    abort_event = threading.Event()
    inflight_cond = threading.Condition()
    inflight_count = 0

    best_code = init_code
    best_score = parent_score
    last_improve_t = 0.0
    init_nsha = normalized_py_sha256(init_code)
    seen_norm = {init_nsha}
    top_archive: list[tuple[float, str, str]] = [(parent_score, init_code, init_nsha)]
    score_events: list[tuple[float, float]] = [(0.0, parent_score)]
    recent_window: deque[dict[str, Any]] = deque(maxlen=20)
    ledger_lines: deque[str] = deque(maxlen=12)
    attempt_counter = 0
    valid_subs = 0
    eval_failures = 0
    late_completions = 0
    late_best_score = parent_score
    truncations = 0
    http_errors = 0
    last_error = ""
    current_recipe = copy.deepcopy(starting_recipe)
    current_uri = starting_coding_uri
    current_sha = "initial"
    rollback_unconfirmed = False
    active_unconfirmed_repos: set[str] = set()
    route_may_be_dirty = False
    incumbent_cache = IncumbentCanaryCache()
    swaps_attempted = 0
    swaps_accepted = 0
    swaps_rejected = 0
    swap_errors = 0
    swap_records: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    block_best_path.write_text(best_code, encoding="utf-8")

    def _live_window_stats() -> dict[str, Any]:
        with state_lock:
            n = len(recent_window)
            tr = sum(1 for r in recent_window if r.get("truncated")) / max(1, n)
            er = sum(1 for r in recent_window if r.get("failed")) / max(1, n)
            stagnant = (budget.elapsed_s - last_improve_t) >= 300.0
            sd = best_score - parent_score
            return {
                "window_n": n,
                "truncation_rate": round(tr, 4),
                "error_rate": round(er, 4),
                "stagnant": stagnant,
                "gmm_outlier": False,
                "best_score": round(best_score, 6),
                "score_delta": round(sd, 6),
            }

    def _wait_workers_idle() -> None:
        pause_event.clear()
        with inflight_cond:
            while inflight_count > 0:
                inflight_cond.wait(timeout=0.5)

    def _resume_workers() -> None:
        pause_event.set()

    def _worker(wid: int) -> None:
        try:
            _worker_loop(wid)
        except BaseException:
            abort_event.set()
            pause_event.set()
            raise

    def _worker_loop(wid: int) -> None:
        nonlocal best_code, best_score, last_improve_t, attempt_counter, top_archive
        nonlocal valid_subs, eval_failures, late_completions, late_best_score
        nonlocal truncations, http_errors, last_error, inflight_count
        while not budget.expired() and not abort_event.is_set():
            if not pause_event.wait(timeout=0.25):
                continue
            if budget.expired() or abort_event.is_set():
                break
            with inflight_cond:
                if not worker_can_dispatch(budget.expired(), pause_event, abort_event):
                    continue
                inflight_count += 1
            try:
                with state_lock:
                    attempt_counter += 1
                    my_idx = attempt_counter
                    pick_seed, llm_seed = compute_attempt_seed(block.base_seed, my_idx)
                    pick_rng = random.Random(pick_seed)
                    cur_score, cur_code = select_archive_parent(top_archive, pick_rng, best_prob=0.70)
                    cur_err = last_error
                    cur_ledger = list(ledger_lines)
                up = user_prompt_builder(
                    task_name=spec.task_name,
                    best_code=cur_code,
                    best_score=cur_score,
                    turn_idx=my_idx,
                    max_turns=None,
                    last_error=cur_err,
                    ledger_lines=cur_ledger,
                )
                msg, usage, fin, llm_s, http_err = ports.chat.complete(
                    model="role/coding",
                    system_prompt=rendered_system_prompt,
                    user_prompt=up,
                    max_tokens=arm_policy.treatment.max_tokens,
                    tools=[submit_tool],
                    temperature=arm_policy.treatment.temperature,
                    seed=llm_seed,
                    enable_thinking=arm_policy.treatment.enable_thinking,
                    extra_body=arm_policy.treatment.extra_body,
                    timeout_s=240.0,
                )
                t_now = round(budget.elapsed_s, 3)
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                is_trunc = fin == "length"
                with state_lock:
                    budget.generation_s += llm_s
                    budget.prompt_tokens += ptok
                    budget.completion_tokens += ctok
                    if is_trunc:
                        truncations += 1
                    if http_err:
                        http_errors += 1

                if http_err:
                    with state_lock:
                        recent_window.append({"truncated": is_trunc, "failed": True})
                        last_error = http_err
                    append_jsonl(
                        block_events_path,
                        {
                            "t_s": t_now,
                            "block": block_id,
                            "arm_id": block.arm_id,
                            "mode": arm_policy.mode,
                            "treatment": arm_policy.treatment.name,
                            "attempt": my_idx,
                            "worker": wid,
                            "adapter_sha": current_sha,
                            "fin": fin,
                            "llm_s": llm_s,
                            "ptok": ptok,
                            "ctok": ctok,
                            "http_error": http_err,
                        },
                    )
                    continue

                pargs, terr = _extract_tool_args(msg, "submit_python_program")
                if terr or not pargs:
                    with state_lock:
                        recent_window.append({"truncated": is_trunc, "failed": True})
                        last_error = terr
                        ledger_lines.append(f"- #{my_idx}: tool error {terr[:50]}")
                    append_jsonl(
                        block_events_path,
                        {
                            "t_s": t_now,
                            "block": block_id,
                            "arm_id": block.arm_id,
                            "mode": arm_policy.mode,
                            "treatment": arm_policy.treatment.name,
                            "attempt": my_idx,
                            "worker": wid,
                            "adapter_sha": current_sha,
                            "fin": fin,
                            "llm_s": llm_s,
                            "ptok": ptok,
                            "ctok": ctok,
                            "tool_error": terr,
                        },
                    )
                    continue

                code = str(pargs.get("code") or "")
                hyp = str(pargs.get("hypothesis") or "")[:200]
                nsha = normalized_py_sha256(code)
                with state_lock:
                    is_dup = (not code.strip()) or (nsha in seen_norm)
                    if not is_dup:
                        seen_norm.add(nsha)
                if is_dup:
                    with state_lock:
                        recent_window.append({"truncated": is_trunc, "failed": True})
                        ledger_lines.append(f"- #{my_idx}: skipped duplicate/empty")
                    append_jsonl(
                        block_events_path,
                        {
                            "t_s": t_now,
                            "block": block_id,
                            "arm_id": block.arm_id,
                            "mode": arm_policy.mode,
                            "treatment": arm_policy.treatment.name,
                            "attempt": my_idx,
                            "worker": wid,
                            "adapter_sha": current_sha,
                            "fin": fin,
                            "llm_s": llm_s,
                            "ptok": ptok,
                            "ctok": ctok,
                            "duplicate": True,
                        },
                    )
                    continue

                ev = ports.evaluator.evaluate(eval_src, code)
                raw_t_eval = budget.elapsed_s
                t_eval = round(raw_t_eval, 3)
                is_late = raw_t_eval > wall_budget_s
                nov = diff_novelty(cur_code, code)
                improved = False
                with state_lock:
                    valid_subs += 1
                    budget.eval_s += ev.wall_s
                    if is_late:
                        late_completions += 1
                        if (not ev.failed) and ev.score > late_best_score:
                            late_best_score = ev.score
                        if ev.failed:
                            eval_failures += 1
                    elif ev.failed:
                        eval_failures += 1
                        last_error = ev.error
                        score_events.append((t_eval, best_score))
                        recent_window.append({"truncated": is_trunc, "failed": True})
                        ledger_lines.append(
                            f"- #{my_idx}: score={ev.score:.5f} fail=True best=False hyp={hyp[:55]}"
                        )
                    else:
                        if ev.score > 0.0:
                            top_archive = update_top_archive(top_archive, ev.score, code, nsha, max_size=3)
                        if ev.score > best_score + 1e-9:
                            best_score = ev.score
                            best_code = code
                            last_improve_t = t_eval
                            last_error = ""
                            improved = True
                            block_best_path.write_text(best_code, encoding="utf-8")
                        score_events.append((t_eval, best_score))
                        recent_window.append({"truncated": is_trunc, "failed": False})
                        ledger_lines.append(
                            f"- #{my_idx}: score={ev.score:.5f} fail=False best={improved} hyp={hyp[:55]}"
                        )
                append_jsonl(
                    block_events_path,
                    {
                        "t_s": t_eval,
                        "block": block_id,
                        "arm_id": block.arm_id,
                        "mode": arm_policy.mode,
                        "treatment": arm_policy.treatment.name,
                        "attempt": my_idx,
                        "worker": wid,
                        "adapter_sha": current_sha,
                        "fin": fin,
                        "llm_s": llm_s,
                        "eval_s": ev.wall_s,
                        "ptok": ptok,
                        "ctok": ctok,
                        "score": ev.score,
                        "best_score": best_score,
                        "improved": improved,
                        "failed": ev.failed,
                        "late_after_budget": is_late,
                        "diff_novelty": nov,
                        "hypothesis": hyp,
                        "error": ev.error[:200],
                        "sha16": nsha[:16],
                    },
                )
            finally:
                with inflight_cond:
                    inflight_count -= 1
                    inflight_cond.notify_all()

    def _run_steward_tick(tick_idx: int, tick_s: float) -> None:
        nonlocal current_recipe, current_uri, current_sha
        nonlocal swaps_attempted, swaps_accepted, swaps_rejected, swap_errors
        nonlocal rollback_unconfirmed, route_may_be_dirty
        live_stats = _live_window_stats()
        panel_id = (block.pair_idx + tick_idx) % 6
        if arm_policy.mode == "static":
            rec = {
                "t_s": round(budget.elapsed_s, 2),
                "scheduled_s": tick_s,
                "tick_idx": tick_idx,
                "block_id": block_id,
                "pair_idx": block.pair_idx,
                "arm_id": block.arm_id,
                "mode": arm_policy.mode,
                "panel_id": panel_id,
                "decision": "shadow_only",
                "live_window_stats_observed": live_stats,
            }
            swap_records.append(rec)
            append_jsonl(block_swaps_path, rec)
            return

        stats_used, tel_source = select_telemetry_source(
            arm_policy.mode, live_stats, placebo_bank, block.placebo_source, tick_idx
        )
        swaps_attempted += 1
        t_tick0 = time.monotonic()
        staging_repo = f"{eff_staging_prefix}{run_id}-{block_id.lower()}-t{tick_idx}"
        staging_created = False
        _wait_workers_idle()
        try:
            t_prop = time.monotonic()
            if arm_policy.mode == "random_mutation":
                tick_rng = random.Random(block.base_seed * 1000 + tick_idx * 97 + 13)
                cand_recipe = _default_non_noop_random_mutation(current_recipe, tick_rng, bounds)
                prov: dict[str, Any] = {
                    "policy_name": "telemetry_blind_random_bounded_v1",
                    "branch_taken": "random_blind",
                    "tick_idx": tick_idx,
                    "telemetry_source": tel_source,
                    "before_weights": {d["name"]: float(d["weight"]) for d in current_recipe.get("donors", [])},
                    "after_weights": {d["name"]: float(d["weight"]) for d in cand_recipe.get("donors", [])},
                    "before_alpha": float(current_recipe.get("global_alpha", 1.0)),
                    "after_alpha": float(cand_recipe.get("global_alpha", 1.0)),
                }
            else:
                assert proposer is not None
                cand_recipe, prov = proposer(current_recipe, stats_used, tick_idx, bounds)
                prov["telemetry_source"] = tel_source
            budget.steward_proposal_s += round(time.monotonic() - t_prop, 3)

            _, inc_wall = ports.canary.measure_incumbent(
                panel_id=panel_id,
                route_model="role/coding",
                adapter_sha=current_sha,
                incumbent_cache=incumbent_cache,
                max_tokens=arm_policy.canary_max_tokens,
                budget=budget,
            )

            def _mark_created(repo_id: str) -> None:
                created_staging_repos.add(repo_id)

            compile_s, upload_s, cand_sha = ports.staging.compile_and_upload(
                cand_recipe, staging_repo, on_repo_created=_mark_created
            )
            staging_created = staging_repo in created_staging_repos
            budget.steward_compile_s += compile_s + upload_s

            # Mark the route dirty and protect the challenger repo BEFORE dispatching swap.
            route_may_be_dirty = True
            active_unconfirmed_repos.add(staging_repo)
            t_sw = time.monotonic()
            swap_res = guarded_swap("role/coding", f"hf://{staging_repo}", require_lora_name=False)
            swap_s = round(time.monotonic() - t_sw, 3)
            budget.steward_swap_s += swap_s
            mid_models = ports.models.served_models()

            outcome, chal_wall = ports.canary.evaluate_challenger(
                panel_id=panel_id,
                route_model="role/coding",
                adapter_sha=cand_sha,
                incumbent_sha=current_sha,
                incumbent_cache=incumbent_cache,
                max_tokens=arm_policy.canary_max_tokens,
                budget=budget,
            )

            prev_uri = current_uri
            prev_sha = current_sha
            rb_s = 0.0
            if outcome.promoted:
                swaps_accepted += 1
                current_recipe = cand_recipe
                current_uri = f"hf://{staging_repo}"
                current_sha = cand_sha
                route_may_be_dirty = current_uri != starting_coding_uri
                incumbent_cache.put(
                    panel_id,
                    current_sha,
                    [CanaryTaskScore(**d) for d in outcome.challenger_tasks],
                )
                decision = "accepted"
                if eff_staging_prefix and prev_uri.startswith(f"hf://{eff_staging_prefix}"):
                    prev_repo = prev_uri[len("hf://") :]
                    active_unconfirmed_repos.discard(prev_repo)
                    if prev_repo in created_staging_repos and ports.staging.delete(prev_repo):
                        created_staging_repos.discard(prev_repo)
            else:
                swaps_rejected += 1
                t_rb = time.monotonic()
                guarded_swap("role/coding", prev_uri, require_lora_name=False)
                rb_s = round(time.monotonic() - t_rb, 3)
                budget.steward_rollback_s += rb_s
                active_unconfirmed_repos.discard(staging_repo)
                route_may_be_dirty = prev_uri != starting_coding_uri
                if staging_created:
                    if ports.staging.delete(staging_repo):
                        created_staging_repos.discard(staging_repo)
                    staging_created = False
                decision = "rejected_rolled_back"

            rec = {
                "t_s": round(budget.elapsed_s, 2),
                "scheduled_s": tick_s,
                "tick_idx": tick_idx,
                "block_id": block_id,
                "pair_idx": block.pair_idx,
                "arm_id": block.arm_id,
                "mode": arm_policy.mode,
                "telemetry_source": tel_source,
                "window_stats_used": stats_used,
                "live_window_stats_observed": live_stats,
                "panel_id": panel_id,
                "decision": decision,
                "reason": outcome.reason,
                "incumbent_sha": prev_sha,
                "challenger_sha": cand_sha,
                "incumbent_total": outcome.incumbent_total,
                "challenger_total": outcome.challenger_total,
                "regressions": outcome.regressions,
                "compile_s": compile_s,
                "upload_s": upload_s,
                "swap_s": swap_s,
                "rollback_s": rb_s,
                "inc_canary_s": inc_wall,
                "chal_canary_s": chal_wall,
                "total_tick_s": round(time.monotonic() - t_tick0, 2),
                "served_mid": mid_models,
                "served_after": ports.models.served_models(),
                "swap_res": swap_res,
                "provenance": prov,
            }
            swap_records.append(rec)
            append_jsonl(block_swaps_path, rec)
            if ports.alert_fn is not None:
                ports.alert_fn(
                    f"[{spec.campaign_name} {block_id} {block.arm_id} t={tick_idx}] "
                    f"{decision} ({outcome.reason}) src={tel_source} panel={panel_id} "
                    f"{outcome.incumbent_total}->{outcome.challenger_total} "
                    f"branch={prov.get('branch_taken')} tick={rec['total_tick_s']}s",
                    ["telemetry", spec.campaign_name, arm_policy.mode],
                )
        except (KeyboardInterrupt, SystemExit):
            abort_event.set()
            pause_event.set()
            raise
        except Exception as exc:  # noqa: BLE001
            swap_errors += 1
            rollback_ok = True
            rollback_err = ""
            try:
                ports.admin.swap("role/coding", uri=current_uri, require_lora_name=False)
                if f"hf://{staging_repo}" != current_uri:
                    active_unconfirmed_repos.discard(staging_repo)
                route_may_be_dirty = current_uri != starting_coding_uri
            except BaseException as rb_exc:  # noqa: BLE001
                rollback_ok = False
                rollback_err = f"{type(rb_exc).__name__}: {rb_exc}"
            if not rollback_ok:
                rollback_unconfirmed = True
                if staging_repo in created_staging_repos:
                    active_unconfirmed_repos.add(staging_repo)
                abort_event.set()
                rec = {
                    "t_s": round(budget.elapsed_s, 2),
                    "tick_idx": tick_idx,
                    "arm_id": block.arm_id,
                    "mode": arm_policy.mode,
                    "telemetry_source": tel_source,
                    "panel_id": panel_id,
                    "decision": "abort_rollback_failed",
                    "rollback_confirmed": False,
                    "rollback_error": rollback_err,
                    "retained_repo": staging_repo if staging_repo in created_staging_repos else None,
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                }
                swap_records.append(rec)
                append_jsonl(block_swaps_path, rec)
                raise RuntimeError(
                    f"Aborting block {block_id}: rollback to {current_uri} failed ({rollback_err}); "
                    f"retained potentially active repo {staging_repo}."
                ) from exc
            if staging_repo in created_staging_repos and f"hf://{staging_repo}" != current_uri:
                if ports.staging.delete(staging_repo):
                    created_staging_repos.discard(staging_repo)
            rec = {
                "t_s": round(budget.elapsed_s, 2),
                "tick_idx": tick_idx,
                "arm_id": block.arm_id,
                "mode": arm_policy.mode,
                "telemetry_source": tel_source,
                "panel_id": panel_id,
                "decision": "error_recovered",
                "rollback_confirmed": True,
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }
            swap_records.append(rec)
            append_jsonl(block_swaps_path, rec)
        finally:
            _resume_workers()

    block_exc: BaseException | None = None
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futs = [pool.submit(_worker, i) for i in range(worker_count)]
        try:
            for tick_idx, tick_s in enumerate(arm_policy.cadence_s):
                while not budget.expired() and not abort_event.is_set() and budget.elapsed_s < tick_s:
                    if any(f.done() and f.exception() is not None for f in futs):
                        abort_event.set()
                        pause_event.set()
                        break
                    abort_event.wait(timeout=min(0.5, max(0.01, tick_s - budget.elapsed_s)))
                if any(f.done() and f.exception() is not None for f in futs):
                    abort_event.set()
                    pause_event.set()
                if budget.expired() or abort_event.is_set():
                    break
                _run_steward_tick(tick_idx, tick_s)
        except BaseException as exc:  # noqa: BLE001
            block_exc = exc
            abort_event.set()
            pause_event.set()
        finally:
            worker_exc: BaseException | None = None
            for fut in futs:
                try:
                    fut.result()
                except BaseException as exc:  # noqa: BLE001
                    abort_event.set()
                    pause_event.set()
                    if worker_exc is None:
                        worker_exc = exc
            if block_exc is None and worker_exc is not None:
                block_exc = worker_exc

    needs_restore = (
        route_may_be_dirty
        or (bool(eff_staging_prefix) and current_uri.startswith(f"hf://{eff_staging_prefix}"))
    )
    if rollback_unconfirmed:
        protected = set(active_unconfirmed_repos)
        if eff_staging_prefix and current_uri.startswith(f"hf://{eff_staging_prefix}"):
            protected.add(current_uri[len("hf://") :])
        delete_tracked_staging_repos(
            created_staging_repos,
            delete_fn=ports.staging.delete,
            protected_repos=protected,
        )
        if block_exc is not None:
            raise block_exc
        raise RuntimeError(f"Block {block_id} aborted due to unconfirmed rollback.")

    protected_on_fail: set[str] = set()
    rollback_ok = True
    reset_err = ""
    if needs_restore:
        try:
            ports.admin.swap("role/coding", uri=starting_coding_uri, require_lora_name=False)
            active_unconfirmed_repos.clear()
            route_may_be_dirty = False
        except BaseException as exc:  # noqa: BLE001
            rollback_ok = False
            reset_err = f"{type(exc).__name__}: {exc}"
            protected_on_fail.update(active_unconfirmed_repos)
            if eff_staging_prefix and current_uri.startswith(f"hf://{eff_staging_prefix}"):
                protected_on_fail.add(current_uri[len("hf://") :])
    cleaned_repos, cleanup_errors = delete_tracked_staging_repos(
        created_staging_repos,
        delete_fn=ports.staging.delete,
        protected_repos=protected_on_fail,
    )
    if block_exc is not None:
        if not rollback_ok:
            raise RuntimeError(
                f"Block {block_id} failed ({type(block_exc).__name__}: {block_exc}) "
                f"and final route reset to {starting_coding_uri} failed ({reset_err}); "
                f"retained active repo(s): {cleanup_errors}"
            ) from block_exc
        raise block_exc
    if not rollback_ok:
        raise RuntimeError(
            f"Block {block_id} final route reset to {starting_coding_uri} failed ({reset_err}); "
            f"retained active repo(s): {cleanup_errors}"
        )

    curve = compute_incumbent_curve_metrics(
        score_events,
        parent_score=parent_score,
        wall_budget_s=wall_budget_s,
        improvement_delta=0.05,
    )
    summary = {
        "block_id": block_id,
        "run_id": run_id,
        "config_sha256": expected_cfg_sha,
        "staging_repos_deleted": cleaned_repos,
        "staging_cleanup_errors": cleanup_errors,
        "arm_id": block.arm_id,
        "arm": arm_policy.mode,
        "mode": arm_policy.mode,
        "treatment": arm_policy.treatment.name,
        "pair_idx": block.pair_idx,
        "within_pair_pos": block.within_pair_pos,
        "pair_order": block.pair_order,
        "placebo_source": block.placebo_source,
        "pair_base_seed": block.base_seed,
        "task_name": spec.task_name,
        "parent_score": parent_score,
        "best_score": best_score,
        "delta_vs_parent": round(best_score - parent_score, 6),
        "curve": curve,
        "attempts": attempt_counter,
        "valid_subs": valid_subs,
        "eval_failures": eval_failures,
        "late_completions": late_completions,
        "late_best_score": late_best_score,
        "truncations": truncations,
        "http_errors": http_errors,
        "swaps_attempted": swaps_attempted,
        "swaps_accepted": swaps_accepted,
        "swaps_rejected": swaps_rejected,
        "swap_errors": swap_errors,
        "budget": budget.to_dict(),
        "score_events": score_events,
        "swaps": swap_records,
    }
    atomic_write_json(block_summary_path, summary)
    print(
        f"=== BLOCK {block_id} DONE | best={best_score:.5f} (Δ={best_score - parent_score:+.5f}) "
        f"AUC={curve['incumbent_score_auc']:.5f} subs={valid_subs} swaps={swaps_accepted}/{swaps_attempted} ===",
        flush=True,
    )
    return summary


def normalize_legacy_prereg(prereg: dict[str, Any]) -> CampaignSpec:
    """Normalize a legacy preregistration dict (without `arms`) using canonical M4.2 defaults."""
    if not isinstance(prereg, dict):
        raise ValueError("Legacy prereg must be a JSON object.")
    legacy_sched = prereg.get("schedule")
    if not isinstance(legacy_sched, list) or not legacy_sched:
        raise ValueError("Legacy prereg without 'arms' must include a non-empty schedule list.")
    cadence = tuple(float(x) for x in prereg.get("cadence_s", LEGACY_M42_DEFAULTS["cadence_s"]))
    canary_max_tokens = int(
        prereg.get("canary_max_tokens", LEGACY_M42_DEFAULTS["canary_max_tokens"])
    )
    treatment = PromptTreatment(
        name=str(prereg.get("treatment_name", LEGACY_M42_DEFAULTS["treatment_name"])),
        system_prompt=str(prereg.get("system_prompt", LEGACY_M42_DEFAULTS["system_prompt"])),
        system_prompt_suffix=str(
            prereg.get("system_prompt_suffix", LEGACY_M42_DEFAULTS["system_prompt_suffix"])
        ),
        max_tokens=int(prereg.get("max_tokens", LEGACY_M42_DEFAULTS["max_tokens"])),
        enable_thinking=bool(
            prereg.get("enable_thinking", LEGACY_M42_DEFAULTS["enable_thinking"])
        ),
        temperature=float(prereg.get("temperature", LEGACY_M42_DEFAULTS["temperature"])),
        extra_body=prereg.get("extra_body", LEGACY_M42_DEFAULTS["extra_body"]),
    )
    starting_coding_uri = str(
        prereg.get("starting_coding_uri", LEGACY_M42_DEFAULTS["starting_coding_uri"])
    )
    starting_orch_uri = str(
        prereg.get("starting_orch_uri", LEGACY_M42_DEFAULTS["starting_orch_uri"])
    )
    raw_pair_seeds = prereg.get("pair_base_seeds", LEGACY_M42_DEFAULTS["pair_base_seeds"])
    if not isinstance(raw_pair_seeds, (list, tuple)):
        raise ValueError("Legacy prereg pair_base_seeds must be a list.")
    pair_seeds = [int(s) for s in raw_pair_seeds]

    arms: dict[str, ArmPolicy] = {}
    schedule: list[BlockSpec] = []
    for idx, entry in enumerate(legacy_sched):
        if not isinstance(entry, dict):
            raise ValueError(f"Legacy prereg schedule[{idx}] must be a JSON object.")
        aid = str(entry.get("arm_id") or entry.get("arm") or "")
        if aid not in ALLOWED_ARM_MODES:
            raise ValueError(f"Legacy prereg contains unsupported arm {aid!r}.")
        if aid not in arms:
            arms[aid] = ArmPolicy(
                arm_id=aid,
                mode=aid,  # type: ignore[arg-type]
                treatment=treatment,
                starting_coding_uri=starting_coding_uri,
                starting_orch_uri=starting_orch_uri,
                cadence_s=cadence,
                canary_max_tokens=canary_max_tokens,
            )
        pair_idx = int(entry.get("pair_idx", -1))
        if "base_seed" in entry:
            base_seed = int(entry["base_seed"])
        elif 0 <= pair_idx < len(pair_seeds):
            base_seed = pair_seeds[pair_idx]
        else:
            raise ValueError(
                f"Legacy prereg schedule[{idx}] missing base_seed and pair_idx {pair_idx} "
                f"is out of range for pair_base_seeds (len={len(pair_seeds)})."
            )
        schedule.append(
            BlockSpec(
                block_id=str(entry.get("block_id", "")),
                arm_id=aid,
                pair_idx=pair_idx,
                within_pair_pos=int(entry.get("within_pair_pos", -1)),
                pair_order=str(entry.get("pair_order", "")),
                base_seed=base_seed,
                placebo_source=entry.get("placebo_source"),
            )
        )

    return CampaignSpec(
        schema=str(prereg.get("schema", LEGACY_M42_DEFAULTS["schema"])),
        campaign_name=str(prereg.get("campaign_name", LEGACY_M42_DEFAULTS["campaign_name"])),
        task_name=str(prereg.get("task_name", "")),
        block_wall_s=float(prereg.get("block_wall_s", LEGACY_M42_DEFAULTS["block_wall_s"])),
        worker_count=int(prereg.get("worker_count", LEGACY_M42_DEFAULTS["worker_count"])),
        arms=arms,
        schedule=tuple(schedule),
        stock_baseline_score=float(
            prereg.get("stock_baseline_score", LEGACY_M42_DEFAULTS["stock_baseline_score"])
        ),
        note=str(prereg.get("note", "")),
    )


def _verify_supplied_prereg(
    *,
    spec: CampaignSpec,
    prereg: dict[str, Any],
    init_sha: str,
    eval_sha: str,
    bank_sha: str,
    has_placebo_bank: bool,
) -> None:
    """Verify input hashes, config hash, and full normalized contract against supplied `prereg`."""
    expected = spec.to_prereg_dict(
        initial_program_sha256=init_sha,
        evaluator_sha256=eval_sha,
        placebo_bank_sha256=bank_sha,
    )
    if prereg.get("initial_program_sha256") != init_sha:
        raise ValueError(
            f"prereg initial_program_sha256 mismatch: "
            f"expected={prereg.get('initial_program_sha256')!r}, actual={init_sha!r}"
        )
    if prereg.get("evaluator_sha256") != eval_sha:
        raise ValueError(
            f"prereg evaluator_sha256 mismatch: "
            f"expected={prereg.get('evaluator_sha256')!r}, actual={eval_sha!r}"
        )
    prereg_bank_sha = str(prereg.get("placebo_bank_sha256") or "")
    if has_placebo_bank or prereg_bank_sha:
        if prereg_bank_sha != bank_sha:
            raise ValueError(
                f"prereg placebo_bank_sha256 mismatch: "
                f"expected={prereg_bank_sha!r}, actual={bank_sha!r}"
            )
    stored_cfg_sha = str(prereg.get("config_sha256") or "")
    recomp_cfg_sha = canonical_config_sha256(prereg)
    if stored_cfg_sha and stored_cfg_sha != recomp_cfg_sha:
        raise RuntimeError(
            f"Supplied prereg config_sha256 invalid: "
            f"stored={stored_cfg_sha!r}, recomputed={recomp_cfg_sha!r}"
        )

    if "arms" not in prereg:
        legacy_expected = normalize_legacy_prereg(prereg).to_prereg_dict(
            initial_program_sha256=init_sha,
            evaluator_sha256=eval_sha,
            placebo_bank_sha256=bank_sha,
        )
        if legacy_expected["task_name"] != expected["task_name"]:
            raise ValueError(
                f"prereg task_name mismatch: prereg={legacy_expected['task_name']!r}, "
                f"spec={expected['task_name']!r}"
            )
        if legacy_expected["block_wall_s"] != expected["block_wall_s"]:
            raise ValueError(
                f"prereg block_wall_s mismatch: prereg={legacy_expected['block_wall_s']!r}, "
                f"spec={expected['block_wall_s']!r}"
            )
        if legacy_expected["worker_count"] != expected["worker_count"]:
            raise ValueError(
                f"prereg worker_count mismatch: prereg={legacy_expected['worker_count']!r}, "
                f"spec={expected['worker_count']!r}"
            )
        if not math.isclose(
            float(legacy_expected["stock_baseline_score"]),
            float(expected["stock_baseline_score"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"prereg stock_baseline_score mismatch: "
                f"prereg={legacy_expected['stock_baseline_score']!r}, "
                f"spec={expected['stock_baseline_score']!r}"
            )
        if set(legacy_expected["arms"].keys()) != set(expected["arms"].keys()):
            raise ValueError(
                f"prereg arms mismatch: prereg={sorted(legacy_expected['arms'].keys())}, "
                f"spec={sorted(expected['arms'].keys())}"
            )
        for aid, exp_arm in expected["arms"].items():
            if legacy_expected["arms"][aid] != exp_arm:
                raise ValueError(
                    f"prereg arms[{aid!r}] mismatch: "
                    f"prereg={legacy_expected['arms'][aid]!r}, spec={exp_arm!r}"
                )
        if legacy_expected["schedule"] != expected["schedule"]:
            for idx, (leg_blk, exp_blk) in enumerate(
                zip(legacy_expected["schedule"], expected["schedule"])
            ):
                if leg_blk != exp_blk:
                    raise ValueError(
                        f"prereg schedule[{idx}] mismatch: prereg={leg_blk!r}, spec={exp_blk!r}"
                    )
            raise ValueError("prereg schedule length does not match CampaignSpec.schedule.")
        return

    if "task_name" in prereg and str(prereg["task_name"]) != spec.task_name:
        raise ValueError(
            f"prereg task_name mismatch: prereg={prereg['task_name']!r}, spec={spec.task_name!r}"
        )
    if "block_wall_s" in prereg and float(prereg["block_wall_s"]) != spec.block_wall_s:
        raise ValueError(
            f"prereg block_wall_s mismatch: prereg={prereg['block_wall_s']!r}, spec={spec.block_wall_s!r}"
        )
    if "worker_count" in prereg and int(prereg["worker_count"]) != spec.worker_count:
        raise ValueError(
            f"prereg worker_count mismatch: prereg={prereg['worker_count']!r}, spec={spec.worker_count!r}"
        )
    if "stock_baseline_score" in prereg:
        raw_base = float(prereg["stock_baseline_score"])
        if not math.isclose(raw_base, spec.stock_baseline_score, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"prereg stock_baseline_score mismatch: "
                f"prereg={raw_base!r}, spec={spec.stock_baseline_score!r}"
            )

    raw_arms = prereg["arms"]
    if not isinstance(raw_arms, dict):
        raise ValueError("prereg arms must be a JSON object.")
    if set(raw_arms.keys()) != set(expected["arms"].keys()):
        raise ValueError(
            f"prereg arms mismatch: prereg={sorted(raw_arms.keys())}, "
            f"spec={sorted(expected['arms'].keys())}"
        )
    norm_arms = {}
    for aid in expected["arms"]:
        raw_arm = raw_arms[aid]
        if not isinstance(raw_arm, dict):
            raise ValueError(f"prereg arms[{aid!r}] must be a JSON object.")
        norm_arms[aid] = ArmPolicy.from_dict({**raw_arm, "arm_id": aid}).to_dict()

    for aid, exp_arm in expected["arms"].items():
        if norm_arms[aid] != exp_arm:
            raise ValueError(
                f"prereg arms[{aid!r}] mismatch: prereg={norm_arms[aid]!r}, spec={exp_arm!r}"
            )

    if "schedule" in prereg:
        raw_sched = prereg["schedule"]
        if not isinstance(raw_sched, list) or len(raw_sched) != len(spec.schedule):
            raise ValueError("prereg schedule length does not match CampaignSpec.schedule.")
        pair_seeds = prereg.get("pair_base_seeds")
        for idx, (raw_blk, blk) in enumerate(zip(raw_sched, spec.schedule)):
            if not isinstance(raw_blk, dict):
                raise ValueError(f"prereg schedule[{idx}] must be an object.")
            if str(raw_blk.get("block_id")) != blk.block_id:
                raise ValueError(
                    f"prereg schedule[{idx}].block_id mismatch: "
                    f"{raw_blk.get('block_id')!r} != {blk.block_id!r}"
                )
            if int(raw_blk.get("pair_idx", -1)) != blk.pair_idx:
                raise ValueError(
                    f"prereg schedule[{idx}].pair_idx mismatch: "
                    f"{raw_blk.get('pair_idx')!r} != {blk.pair_idx!r}"
                )
            if "within_pair_pos" in raw_blk and int(raw_blk["within_pair_pos"]) != blk.within_pair_pos:
                raise ValueError(
                    f"prereg schedule[{idx}].within_pair_pos mismatch: "
                    f"{raw_blk.get('within_pair_pos')!r} != {blk.within_pair_pos!r}"
                )
            if "pair_order" in raw_blk and str(raw_blk["pair_order"]) != blk.pair_order:
                raise ValueError(
                    f"prereg schedule[{idx}].pair_order mismatch: "
                    f"{raw_blk.get('pair_order')!r} != {blk.pair_order!r}"
                )
            raw_arm = str(raw_blk.get("arm_id") or raw_blk.get("arm") or "")
            if raw_arm != blk.arm_id:
                raise ValueError(
                    f"prereg schedule[{idx}].arm_id mismatch: {raw_arm!r} != {blk.arm_id!r}"
                )
            if "base_seed" in raw_blk:
                expected_seed = int(raw_blk["base_seed"])
            elif isinstance(pair_seeds, list) and blk.pair_idx < len(pair_seeds):
                expected_seed = int(pair_seeds[blk.pair_idx])
            else:
                expected_seed = blk.base_seed
            if expected_seed != blk.base_seed:
                raise ValueError(
                    f"prereg schedule[{idx}] base_seed mismatch: {expected_seed} != {blk.base_seed}"
                )
            raw_psrc_val = raw_blk.get("placebo_source")
            raw_psrc = (str(raw_psrc_val).strip() or None) if raw_psrc_val is not None else None
            if raw_psrc != blk.placebo_source:
                raise ValueError(
                    f"prereg schedule[{idx}].placebo_source mismatch: "
                    f"{raw_psrc!r} != {blk.placebo_source!r}"
                )


def run_campaign(
    *,
    spec: CampaignSpec,
    session: CampaignSession,
    init_code: str,
    eval_src: str,
    ports: CampaignPorts,
    prereg: dict[str, Any] | None = None,
    placebo_bank: dict[str, Any] | None = None,
    placebo_bank_sha256: str | None = None,
    staging_prefix: str | None = None,
    base_system_prompt: str | None = None,
    submit_tool: dict[str, Any] | None = None,
    user_prompt_builder: Callable[..., str] | None = None,
    starting_recipe: dict[str, Any] | None = None,
    bounds: Any | None = None,
    summary_filename: str = "campaign_raw_summary.json",
) -> dict[str, Any]:
    """Verify preregistration, run all scheduled blocks, and write paired summary JSON."""
    init_sha = hashlib.sha256(init_code.encode("utf-8")).hexdigest()
    eval_sha = hashlib.sha256(eval_src.encode("utf-8")).hexdigest()
    if placebo_bank_sha256 is not None:
        bank_sha = str(placebo_bank_sha256)
    elif placebo_bank is not None:
        bank_sha = canonical_json_sha256(placebo_bank)
    else:
        bank_sha = ""
    if prereg is not None:
        _verify_supplied_prereg(
            spec=spec,
            prereg=prereg,
            init_sha=init_sha,
            eval_sha=eval_sha,
            bank_sha=bank_sha,
            has_placebo_bank=placebo_bank is not None,
        )
        effective_prereg = dict(prereg)
    else:
        effective_prereg = spec.to_prereg_dict(
            initial_program_sha256=init_sha,
            evaluator_sha256=eval_sha,
            placebo_bank_sha256=bank_sha,
        )
    prereg_path = session.path("prereg.json")
    expected_sha = validate_prereg_file(prereg_path, effective_prereg)
    if not prereg_path.exists():
        effective_prereg["config_sha256"] = expected_sha
        session.write_json("prereg.json", effective_prereg)

    blocks: list[dict[str, Any]] = []
    for blk in spec.schedule:
        rec = run_block(
            spec=spec,
            block=blk,
            init_code=init_code,
            eval_src=eval_src,
            prereg=effective_prereg,
            ports=ports,
            out_dir=session.out_dir,
            placebo_bank=placebo_bank,
            staging_prefix=staging_prefix,
            base_system_prompt=base_system_prompt,
            submit_tool=submit_tool,
            user_prompt_builder=user_prompt_builder,
            starting_recipe=starting_recipe,
            bounds=bounds,
        )
        blocks.append(rec)

    paired = compute_paired_summary(spec, blocks)
    payload = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_path": session.manifest_path.name,
        "config_sha256": expected_sha,
        "campaign_name": spec.campaign_name,
        "prereg": effective_prereg,
        "blocks": blocks,
        "paired_summary": paired,
    }
    session.write_json(summary_filename, payload)
    return payload


__all__ = [
    "ALLOWED_ARM_MODES",
    "ArmMode",
    "ArmPolicy",
    "BlockSpec",
    "CampaignPorts",
    "CampaignSpec",
    "CandidateEvaluatorPort",
    "CanaryPanelPort",
    "CartridgeAdminClient",
    "ChatClient",
    "EvalOutcome",
    "HfStagingRepoStore",
    "HttpCartridgeAdminClient",
    "HttpChatClient",
    "HttpServedModelsClient",
    "InMemoryCanaryPanelAdapter",
    "InMemoryCartridgeAdminClient",
    "InMemoryChatClient",
    "InMemoryEvaluatorAdapter",
    "InMemoryServedModelsClient",
    "InMemoryStagingRepoStore",
    "LEGACY_M42_CADENCE_S",
    "LEGACY_M42_DEFAULTS",
    "LEGACY_M42_PAIR_BASE_SEEDS",
    "LiveCanaryPanelAdapter",
    "PromptTreatment",
    "ServedModelsPort",
    "StagingRepoStore",
    "StaticArmSwapError",
    "SubstratePythonEvaluatorAdapter",
    "canonical_config_sha256",
    "canonical_json_sha256",
    "compute_attempt_seed",
    "compute_incumbent_curve_metrics",
    "compute_paired_summary",
    "delete_tracked_staging_repos",
    "diff_novelty",
    "exact_paired_sign_flip_p",
    "finalize_block_repos",
    "make_default_ports",
    "make_guarded_admin_swap",
    "normalize_legacy_prereg",
    "normalized_py_sha256",
    "run_block",
    "run_campaign",
    "select_archive_parent",
    "select_telemetry_source",
    "update_top_archive",
    "validate_prereg_file",
    "validate_swap_response",
    "worker_can_dispatch",
]
