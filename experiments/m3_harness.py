#!/usr/bin/env python3
"""M3 Harness: Stage-2 Optimization Pilot & Paired Level-A Evolution Campaign.

Implements the preregistered experimental protocol:
  - Zero-regex partial-section native tool calling (`submit_filter_patch`) over
    `best_t0.h` (or derived archive parents), keeping `contain`, `allocate`,
    structs, `serialize`, `deserialize`, `pack`, `unpack` byte-for-byte immutable.
  - Strict separation of ASan/UBSan/LSan correctness builds (`micro_test.c` +
    `./query`) from `-O3 -fno-lto -DNDEBUG` disjoint timing micro-profiles
    (`micro_profile.c`, ranking signal only).
  - `--mode pilot`: 8 independent trajectories (4 seeds x 2 reps), static coding
    cartridge, frozen parent, independent archives, and 3-pair interleaved
    confirmation on official `binary-fuse-eval-v1` `train`.
  - `--mode campaign`: 8 alternating paired blocks `A1 B1 | B2 A2 | B3 A3 | A4 B4`
    (default 90 min/block = 12h), frozen orch/critic, Arm A shadow-only (zero
    swaps enforced fail-closed) vs Arm B canary-gated Level A coding-only swaps
    charging proposal/compile/canary/swap/rollback time strictly to Arm B.

Zero hard-coded internal hostnames, namespaces, or `judge/reference` paths.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from canary_bank import (  # noqa: E402
    CANARY_MAX_TOKENS,
    CANARY_SYSTEM_PROMPT,
    CANARY_TOOL,
    CanaryPanelOutcome,
    CanaryTaskScore,
    IncumbentCanaryCache,
    evaluate_canary_promotion,
    get_panel_tasks,
    grade_canary_task_in_sandbox,
)
from section_patcher import (  # noqa: E402
    SUBMIT_PATCH_TOOL,
    HeaderSections,
    apply_partial_patch,
    guard_not_reference_path,
    load_parent_header,
    normalized_code_sha256,
    sha256_text,
)

BLOCK_SCHEDULE: tuple[tuple[str, str, int], ...] = (
    ("A1", "static", 0),
    ("B1", "evolving", 0),
    ("B2", "evolving", 1),
    ("A2", "static", 1),
    ("B3", "evolving", 2),
    ("A3", "static", 2),
    ("A4", "static", 3),
    ("B4", "evolving", 3),
)

# Balanced 3-arm Latin-square design (each arm appears once in pos 0, 1, 2):
#   Arm A (`static`)          — frozen adapters, shadow steward only (zero swaps)
#   Arm B (`evolving`)        — telemetry-guided Level A proposer + canary gate
#   Arm C (`random_mutation`) — telemetry-blind random bounded proposer + identical canary gate
THREE_ARM_LATIN_SQUARE: tuple[tuple[str, str, int], ...] = (
    ("A1", "static", 0),
    ("B1", "evolving", 0),
    ("C1", "random_mutation", 0),
    ("B2", "evolving", 1),
    ("C2", "random_mutation", 1),
    ("A2", "static", 1),
    ("C3", "random_mutation", 2),
    ("A3", "static", 2),
    ("B3", "evolving", 2),
)

FOUR_TRIPLET_LATIN_SQUARE: tuple[tuple[str, str, int], ...] = (
    *THREE_ARM_LATIN_SQUARE,
    ("A4", "static", 3),
    ("C4", "random_mutation", 3),
    ("B4", "evolving", 3),
)

ALLOWED_ARMS = frozenset({"static", "evolving", "random_mutation"})

DEFAULT_CADENCE_MINUTES: tuple[int, ...] = (15, 30, 45, 60, 75)
PILOT_SEEDS: tuple[int, ...] = (101, 202, 303, 404)
PILOT_REPS = 2
MIN_PILOT_MEDIAN_SCORE = 41.0
MIN_PILOT_DELTA_FLOOR = 0.65

SYSTEM_PROMPT = """You are an expert C99 performance engineer optimizing Graf & Lemire's static 3-wise Binary Fuse Filter (`binary_fuse8_populate` and `binary_fuse16_populate`).

You start from a working, verified, sanitizer-clean header (`best_t0.h` or a better archive parent).
Call `submit_filter_patch` with a surgical partial-section patch (omitted sections remain unchanged).

Strict contract:
1. Edit ONLY `helpers8`, `binary_fuse8_populate`, `helpers16`, `binary_fuse16_populate`. Do NOT write `#define`, `#undef`, `#include`, `#pragma`, or stdio calls.
2. Keep structs, `allocate`, `contain`, `free`, `hash_batch`, `serialize`, `deserialize`, `pack`, `unpack` untouched.
3. The caller ALREADY called `binary_fuse{8,16}_allocate(size, filter)`. Never call `allocate` inside `populate`.
4. Use ONLY `malloc`, `calloc`, `realloc`, `free`. Free ALL temporary construction buffers on every return path (including retries/OOM). Zero leaks, zero mutable globals.
5. Note on scoring: `resident_bytes` is measured AFTER `populate` returns (so shrinking freed scratch arrays speeds up `build_ns` via cache locality and fewer page faults, not `resident_bytes`). Target `build_ns` directly!
6. Must pass `-std=c99 -g -O2 -fsanitize=address,undefined -fno-sanitize-recover=undefined -Wall -Wextra -Wshadow -Wcast-qual -Wconversion -Wsign-conversion` + LeakSanitizer AND `-std=c99 -O3 -fno-lto -DNDEBUG` + upstream `./query`.
7. Do NOT merely reformat, rename, or strip comments; every submission must contain a real semantic code change.
"""


class StaticArmSwapError(RuntimeError):
    """Raised fail-closed if a static arm ever attempts to apply an adapter swap."""


def atomic_write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()


@dataclass(frozen=True)
class LocalProfile:
    fuse8_build_ns: int
    fuse8_lookup_ns: float
    fuse8_resident_bytes: int
    fuse16_build_ns: int
    fuse16_lookup_ns: float
    fuse16_resident_bytes: int

    @property
    def combined_build_ns(self) -> float:
        return 0.5 * (float(self.fuse8_build_ns) + float(self.fuse16_build_ns))

    def speedup_vs(self, baseline: LocalProfile) -> float:
        b8 = float(baseline.fuse8_build_ns) / max(1.0, float(self.fuse8_build_ns))
        b16 = float(baseline.fuse16_build_ns) / max(1.0, float(self.fuse16_build_ns))
        return 0.5 * (b8 + b16)


def parse_local_profile(stdout: str) -> LocalProfile | None:
    """Parse `LOCAL_PROFILE8` / `LOCAL_PROFILE16` lines emitted by `micro_profile.c`."""
    import re

    m8 = re.search(
        r"LOCAL_PROFILE8\s+n=\d+\s+build_ns=(\d+)\s+lookup_ns=([0-9.]+)\s+resident_bytes=(\d+)",
        stdout or "",
    )
    m16 = re.search(
        r"LOCAL_PROFILE16\s+n=\d+\s+build_ns=(\d+)\s+lookup_ns=([0-9.]+)\s+resident_bytes=(\d+)",
        stdout or "",
    )
    if not m8 or not m16:
        return None
    return LocalProfile(
        fuse8_build_ns=int(m8.group(1)),
        fuse8_lookup_ns=float(m8.group(2)),
        fuse8_resident_bytes=int(m8.group(3)),
        fuse16_build_ns=int(m16.group(1)),
        fuse16_lookup_ns=float(m16.group(2)),
        fuse16_resident_bytes=int(m16.group(3)),
    )


@dataclass
class BudgetLedger:
    """Strict wall-clock & token accounting (charging Arm B overhead to Arm B)."""

    wall_budget_s: float
    started_monotonic: float = field(default_factory=time.monotonic)
    generation_s: float = 0.0
    sandbox_s: float = 0.0
    eval_s: float = 0.0
    steward_proposal_s: float = 0.0
    steward_compile_s: float = 0.0
    steward_canary_s: float = 0.0
    steward_swap_s: float = 0.0
    steward_rollback_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.started_monotonic)

    @property
    def remaining_s(self) -> float:
        return max(0.0, self.wall_budget_s - self.elapsed_s)

    @property
    def total_steward_overhead_s(self) -> float:
        return (
            self.steward_proposal_s
            + self.steward_compile_s
            + self.steward_canary_s
            + self.steward_swap_s
            + self.steward_rollback_s
        )

    def expired(self) -> bool:
        return self.elapsed_s >= self.wall_budget_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_budget_s": round(self.wall_budget_s, 3),
            "elapsed_s": round(self.elapsed_s, 3),
            "generation_s": round(self.generation_s, 3),
            "sandbox_s": round(self.sandbox_s, 3),
            "eval_s": round(self.eval_s, 3),
            "steward_proposal_s": round(self.steward_proposal_s, 3),
            "steward_compile_s": round(self.steward_compile_s, 3),
            "steward_canary_s": round(self.steward_canary_s, 3),
            "steward_swap_s": round(self.steward_swap_s, 3),
            "steward_rollback_s": round(self.steward_rollback_s, 3),
            "total_steward_overhead_s": round(self.total_steward_overhead_s, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


@dataclass(frozen=True)
class PilotConfirmation:
    candidate_sha256: str
    seed: int
    traj_id: int
    hypothesis: str
    parent_scores: tuple[float, float, float]
    candidate_scores: tuple[float, float, float]
    correctness_all_ok: bool

    @property
    def paired_deltas(self) -> tuple[float, float, float]:
        return (
            self.candidate_scores[0] - self.parent_scores[0],
            self.candidate_scores[1] - self.parent_scores[1],
            self.candidate_scores[2] - self.parent_scores[2],
        )

    @property
    def median_candidate_score(self) -> float:
        return float(statistics.median(self.candidate_scores))

    @property
    def median_paired_delta(self) -> float:
        return float(statistics.median(self.paired_deltas))

    def passes_gate(self, *, robust_sigma_s: float) -> tuple[bool, str]:
        gate_delta = max(MIN_PILOT_DELTA_FLOOR, 3.0 * float(robust_sigma_s))
        if not self.correctness_all_ok:
            return False, "correctness_failed"
        if any(d <= 0.0 for d in self.paired_deltas):
            return False, f"non_positive_pair:{[round(d, 4) for d in self.paired_deltas]}"
        if self.median_candidate_score < MIN_PILOT_MEDIAN_SCORE:
            return False, f"median_below_41:{self.median_candidate_score:.4f}"
        if self.median_paired_delta < gate_delta:
            return False, f"delta_below_gate:{self.median_paired_delta:.4f}<{gate_delta:.4f}"
        return True, f"pass:med={self.median_candidate_score:.4f},delta=+{self.median_paired_delta:.4f}"


def evaluate_pilot_gate(
    confirmations: list[PilotConfirmation],
    *,
    robust_sigma_s: float,
) -> dict[str, Any]:
    """Pilot gate across distinct seeds."""
    gate_delta = max(MIN_PILOT_DELTA_FLOOR, 3.0 * float(robust_sigma_s))
    seen_sha: set[str] = set()
    passing: list[dict[str, Any]] = []
    passing_seeds: set[int] = set()
    details: list[dict[str, Any]] = []

    for c in confirmations:
        if c.candidate_sha256 in seen_sha:
            continue
        seen_sha.add(c.candidate_sha256)
        ok, reason = c.passes_gate(robust_sigma_s=robust_sigma_s)
        rec = {
            "candidate_sha256": c.candidate_sha256,
            "seed": c.seed,
            "traj_id": c.traj_id,
            "hypothesis": c.hypothesis,
            "parent_scores": list(c.parent_scores),
            "candidate_scores": list(c.candidate_scores),
            "paired_deltas": [round(d, 4) for d in c.paired_deltas],
            "median_score": round(c.median_candidate_score, 4),
            "median_delta": round(c.median_paired_delta, 4),
            "correctness_all_ok": c.correctness_all_ok,
            "passed": ok,
            "reason": reason,
        }
        details.append(rec)
        if ok:
            passing.append(rec)
            passing_seeds.add(c.seed)

    # Require >= 2 materially distinct candidates from DIFFERENT seeds.
    gate_passed = len(passing) >= 2 and len(passing_seeds) >= 2
    return {
        "gate_passed": gate_passed,
        "gate_delta": round(gate_delta, 4),
        "min_median_score": MIN_PILOT_MEDIAN_SCORE,
        "passing_count": len(passing),
        "passing_seeds": sorted(passing_seeds),
        "confirmations": details,
    }


def propose_random_bounded_mutation(
    current_recipe: Any,
    rng: random.Random,
    bounds: Any | None = None,
) -> Any:
    """Telemetry-blind random bounded mutation for Arm C (`random_mutation`).

    Deliberately accepts NO telemetry/trigger argument so it can never condition
    on drift metrics, error classes, or score history. Supports both
    `wsp_evolve.schema.RecipeSpec` objects and plain recipe dicts with keys
    `global_alpha` and `donors` (list of `{name, weight, layer_profile}`).
    """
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

    if isinstance(current_recipe, dict):
        import copy

        out = copy.deepcopy(current_recipe)
        donors = out.get("donors") or []
        if not donors:
            raise ValueError("recipe has no donors to mutate")
        idx = rng.randrange(len(donors))
        donors[idx]["weight"] = _jitter(float(donors[idx].get("weight", 0.0)), w_min, w_max, w_step)
        if rng.random() < 0.5 and "global_alpha" in out:
            out["global_alpha"] = _jitter(float(out["global_alpha"]), a_min, a_max, a_step)
        return out

    # Pydantic `RecipeSpec` path (duck-typed to avoid hard import coupling in tests).
    donors = list(current_recipe.donors)
    if not donors:
        raise ValueError("recipe has no donors to mutate")
    idx = rng.randrange(len(donors))
    new_donors = []
    for i, d in enumerate(donors):
        if i == idx:
            new_donors.append(d.model_copy(update={"weight": _jitter(float(d.weight), w_min, w_max, w_step)}))
        else:
            new_donors.append(d.model_copy(deep=True))
    new_alpha = float(current_recipe.global_alpha)
    if rng.random() < 0.5:
        new_alpha = _jitter(new_alpha, a_min, a_max, a_step)
    return current_recipe.model_copy(update={"global_alpha": new_alpha, "donors": new_donors})


def make_arm_swap_guard(arm: str, swap_fn: Callable[[str, Path], dict[str, Any]]):
    """Fail-closed wrapper ensuring Arm A (`static`) can never mutate adapters."""
    if arm not in ALLOWED_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ALLOWED_ARMS)}")

    def _guarded(route_name: str, cartridge_path: Path) -> dict[str, Any]:
        if arm == "static":
            raise StaticArmSwapError(f"Arm A (static) attempted forbidden swap on {route_name!r} -> {cartridge_path}")
        return swap_fn(route_name, cartridge_path)

    return _guarded


def compute_incumbent_curve_metrics(
    events: list[tuple[float, float]],
    *,
    parent_score: float,
    wall_budget_s: float,
    improvement_delta: float = MIN_PILOT_DELTA_FLOOR,
) -> dict[str, float | None]:
    """Compute step-function best-so-far curve metrics over `[0, wall_budget_s]`.

    Returns:
      - `terminal_best_score`: monotone max over `[0, wall_budget_s]`
      - `incumbent_score_auc`: mean gain over `parent_score` across `[0, wall_budget_s]`
      - `time_to_first_improvement_s`: first `t` where `best(t) >= parent_score + improvement_delta`
      - `time_to_best_s`: first `t` reaching `terminal_best_score` (0.0 if never beats parent)
    """
    budget = float(wall_budget_s)
    if budget <= 0.0:
        raise ValueError("wall_budget_s must be positive")
    parent = float(parent_score)
    threshold = parent + float(improvement_delta)

    pts = sorted(
        ((max(0.0, min(budget, float(t))), float(s)) for t, s in events if math.isfinite(float(t)) and math.isfinite(float(s))),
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


def build_optimization_prompt(
    *,
    sections: HeaderSections,
    parent_sha256: str,
    parent_profile: LocalProfile | None,
    last_profile: LocalProfile | None,
    last_error: str,
    last_milestone: str,
    turn_idx: int,
    max_turns: int,
    ledger_lines: list[str],
    orch_hint: str = "",
) -> str:
    prof_txt = "unavailable"
    if parent_profile is not None:
        prof_txt = (
            f"fuse8 build={parent_profile.fuse8_build_ns/1e6:.2f}ms lookup={parent_profile.fuse8_lookup_ns:.2f}ns res={parent_profile.fuse8_resident_bytes}B | "
            f"fuse16 build={parent_profile.fuse16_build_ns/1e6:.2f}ms lookup={parent_profile.fuse16_lookup_ns:.2f}ns res={parent_profile.fuse16_resident_bytes}B"
        )
    parts = [
        f"Turn {turn_idx}/{max_turns} | Parent sha16={parent_sha256[:16]} | Best local profile: {prof_txt}",
    ]
    if orch_hint:
        parts.append(f"\nORCHESTRATOR STRATEGY HINT:\n{orch_hint.strip()}")
    parts.append("\n### Editable Sections of Current Parent Header")
    if sections.helpers8:
        parts.append(f"#### `helpers8`\n```c\n{sections.helpers8}\n```")
    parts.append(f"#### `binary_fuse8_populate`\n```c\n{sections.pop8}\n```")
    if sections.helpers16:
        parts.append(f"#### `helpers16`\n```c\n{sections.helpers16}\n```")
    parts.append(f"#### `binary_fuse16_populate`\n```c\n{sections.pop16}\n```")
    if last_milestone or last_error:
        parts.append(f"\nLAST ATTEMPT: milestone={last_milestone or 'ERROR'}")
        if last_profile is not None:
            parts.append(
                f"  last_profile: fuse8 build={last_profile.fuse8_build_ns/1e6:.2f}ms | fuse16 build={last_profile.fuse16_build_ns/1e6:.2f}ms"
            )
        if last_error:
            parts.append(f"  diagnostic:\n{last_error[:1400]}")
    if ledger_lines:
        parts.append("\nRECENT ATTEMPTS:")
        parts.extend(ledger_lines[-6:])
    parts.append(
        "\nApply ONE surgical, verifiable optimization (or fix the last failure) via `submit_filter_patch`. "
        "Keep both 8-bit and 16-bit implementations consistent and leak-free."
    )
    return "\n".join(parts)


def parse_sse_chat_stream(lines) -> tuple[dict[str, Any], dict[str, Any], str]:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_acc: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason = ""
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, (bytes, bytearray)) else raw_line.strip()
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
            slot = tc_acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            if tc.get("id"):
                slot["id"] = str(tc["id"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["function"]["arguments"] += str(fn["arguments"])
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts), "reasoning": "".join(reasoning_parts)}
    if tc_acc:
        msg["tool_calls"] = [tc_acc[i] for i in sorted(tc_acc)]
    return msg, usage, finish_reason


def extract_tool_args(msg: dict[str, Any], expected_name: str) -> tuple[dict[str, Any] | None, str]:
    tcs = msg.get("tool_calls") or []
    for tc in tcs:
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


def call_openai_chat(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.55,
    seed: int | None = None,
    enable_thinking: bool = False,
    timeout_s: float = 240.0,
) -> tuple[dict[str, Any], dict[str, Any], str, float, str]:
    endpoint = base_url.rstrip("/")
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
            msg, usage, fin = parse_sse_chat_stream(resp)
        return msg, usage, fin, round(time.monotonic() - t0, 3), ""
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        return {}, {}, "http_error", round(time.monotonic() - t0, 3), f"HTTP {exc.code}: {body}"
    except Exception as exc:  # noqa: BLE001
        return {}, {}, "error", round(time.monotonic() - t0, 3), f"{type(exc).__name__}: {exc}"


def evaluate_canary_panel_live(
    *,
    panel_id: int,
    proxy_url: str,
    route_model: str,
    adapter_hash: str,
    sandbox,
    incumbent_cache: IncumbentCanaryCache,
    incumbent_adapter_hash: str,
    budget: BudgetLedger,
    max_tokens: int = CANARY_MAX_TOKENS,
    temperature: float = 0.0,
) -> tuple[CanaryPanelOutcome, float]:
    """Run one 4-task sealed canary panel under unified `CANARY_MAX_TOKENS`."""
    t_start = time.monotonic()
    tasks = get_panel_tasks(panel_id)

    def _run_panel_for(cur_hash: str) -> list[CanaryTaskScore]:
        out: list[CanaryTaskScore] = []
        for task in tasks:
            user_prompt = (
                f"Task: {task.prompt}\n\n"
                f"Starter code:\n```c\n{task.starter_code}\n```\n\n"
                f"Call `submit_c_function` with the complete `{task.fn_name}` definition."
            )
            msg, usage, _fin, llm_s, http_err = call_openai_chat(
                base_url=proxy_url,
                model=route_model,
                system_prompt=CANARY_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                tools=[CANARY_TOOL],
                temperature=temperature,
                enable_thinking=False,
                timeout_s=120.0,
            )
            budget.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            budget.completion_tokens += int(usage.get("completion_tokens") or 0)
            if http_err:
                out.append(CanaryTaskScore(task.task_id, task.category, 0, False, False, None, f"http:{http_err[:60]}"))
                continue
            args, terr = extract_tool_args(msg, "submit_c_function")
            if terr or not args:
                out.append(CanaryTaskScore(task.task_id, task.category, 0, False, False, None, f"tool:{terr[:60]}"))
                continue
            code = args.get("code", "")
            sc = grade_canary_task_in_sandbox(sandbox, task, code)
            out.append(sc)
        return out

    inc_scores = incumbent_cache.get(panel_id, incumbent_adapter_hash)
    if inc_scores is None:
        t_inc = time.monotonic()
        inc_scores = _run_panel_for(incumbent_adapter_hash)
        incumbent_cache.put(panel_id, incumbent_adapter_hash, inc_scores, gen_wall_s=time.monotonic() - t_inc)

    chal_scores = _run_panel_for(adapter_hash)
    outcome = evaluate_canary_promotion(panel_id, inc_scores, chal_scores)
    wall = round(time.monotonic() - t_start, 3)
    budget.steward_canary_s += wall
    return outcome, wall


def run_pilot(args: argparse.Namespace) -> int:
    """Run 8-trajectory static optimization pilot + 3-pair interleaved confirmation."""
    guard_not_reference_path(args.parent_header)
    parent_text, parent_sections = load_parent_header(args.parent_header)
    parent_sha = sha256_text(parent_text)
    baseline = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
    robust_sigma_s = float(baseline["robust_sigma_s"])
    median_P = float(baseline["median_P"])

    xor_header = Path(args.xor_header).read_text(encoding="utf-8")
    micro_test_c = Path(args.micro_test_c).read_text(encoding="utf-8")
    micro_profile_c = Path(args.micro_profile_c).read_text(encoding="utf-8")
    query_c = Path(args.query_c).read_text(encoding="utf-8")

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from sandbox_client import CSandboxSession

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "wsp-m3-pilot/v1",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parent_header_sha256": parent_sha,
        "baseline_median_P": median_P,
        "baseline_robust_sigma_s": robust_sigma_s,
        "seeds": list(PILOT_SEEDS),
        "reps": PILOT_REPS,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "canary_max_tokens": CANARY_MAX_TOKENS,
        "proxy_url": args.proxy_url,
        "coding_model": args.coding_model,
    }
    atomic_write_json(out_dir / "manifest.json", manifest)

    t0 = time.monotonic()
    traj_results: list[dict[str, Any]] = []
    specs = [(seed, rep, idx) for idx, (seed, rep) in enumerate((s, r) for s in PILOT_SEEDS for r in range(PILOT_REPS))]

    def _run_one(seed: int, rep: int, traj_id: int) -> dict[str, Any]:
        t_traj = time.monotonic()
        best_header = parent_text
        best_sections = parent_sections
        best_sha = parent_sha
        best_profile: LocalProfile | None = None
        base_profile: LocalProfile | None = None
        last_err = ""
        last_ms = ""
        last_prof: LocalProfile | None = None
        ledger_lines: list[str] = []
        valid_edits = 0
        sandbox_passes = 0
        truncations = 0
        prompt_tokens_total = 0
        completion_tokens_total = 0
        best_saved_sha = parent_sha
        best_saved_norm = normalized_code_sha256(parent_text)
        best_saved_speedup = 1.0
        best_saved_hyp = ""
        best_saved_build_ns: float | None = None
        turns: list[dict[str, Any]] = []

        with CSandboxSession(name_prefix=f"m3p-s{seed}-r{rep}", atespace=args.atespace, template="c-sandbox-v1") as sb:
            # Measure parent local profile once inside this sandbox.
            p_resp = sb.exec_raw(
                {"include/binaryfusefilter.h": parent_text, "include/xorfilter.h": xor_header, "micro_profile.c": micro_profile_c},
                [
                    {"name": "build_prof", "argv": ["cc", "-std=c99", "-O3", "-fno-lto", "-DNDEBUG", "-Iinclude", "micro_profile.c", "-lm", "-o", "micro_profile"], "timeout_s": 25, "cpu_s": 20, "memory_bytes": None},
                    {"name": "run_prof", "argv": ["./micro_profile"], "timeout_s": 20, "cpu_s": 15, "memory_bytes": None},
                ],
                stop_on_fail=True,
                timeout=60.0,
            )
            p_steps = {r["name"]: r for r in p_resp.get("results", [])}
            if p_steps.get("run_prof", {}).get("returncode") == 0:
                base_profile = parse_local_profile(p_steps["run_prof"].get("stdout", ""))
                best_profile = base_profile

            for turn in range(1, args.max_turns + 1):
                if (time.monotonic() - t0) >= args.pilot_wall_s:
                    break
                up = build_optimization_prompt(
                    sections=best_sections,
                    parent_sha256=best_sha,
                    parent_profile=best_profile,
                    last_profile=last_prof,
                    last_error=last_err,
                    last_milestone=last_ms,
                    turn_idx=turn,
                    max_turns=args.max_turns,
                    ledger_lines=ledger_lines,
                )
                msg, usage, fin, llm_s, http_err = call_openai_chat(
                    base_url=args.proxy_url,
                    model=args.coding_model,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=up,
                    max_tokens=args.max_tokens,
                    tools=[SUBMIT_PATCH_TOOL],
                    temperature=0.6,
                    seed=seed * 100 + rep * 10 + turn,
                    enable_thinking=args.enable_thinking,
                    timeout_s=240.0,
                )
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                prompt_tokens_total += ptok
                completion_tokens_total += ctok
                if fin == "length":
                    truncations += 1
                turn_rec: dict[str, Any] = {
                    "turn": turn,
                    "fin": fin,
                    "llm_s": llm_s,
                    "http_error": http_err,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                }
                if http_err:
                    last_err = http_err
                    last_ms = "HTTP_ERROR"
                    turns.append(turn_rec)
                    ledger_lines.append(f"- T{turn}: HTTP error {http_err[:80]}")
                    continue
                pargs, terr = extract_tool_args(msg, "submit_filter_patch")
                if terr or pargs is None:
                    last_err = terr
                    last_ms = "TOOL_ERROR"
                    turns.append({**turn_rec, "tool_error": terr})
                    ledger_lines.append(f"- T{turn}: tool error: {terr[:80]}")
                    continue
                pr = apply_partial_patch(best_header, pargs, expected_parent_sha256=best_sha)
                if not pr.ok or pr.header_text is None or pr.sections is None:
                    last_err = pr.error
                    last_ms = "PATCH_REJECTED"
                    turns.append({**turn_rec, "patch_error": pr.error})
                    ledger_lines.append(f"- T{turn}: patch rejected: {pr.error[:80]}")
                    continue

                valid_edits += 1
                sr = sb.run_staircase(
                    binary_fuse_header=pr.header_text,
                    xor_header=xor_header,
                    micro_test_c=micro_test_c,
                    query_c=query_c,
                )
                last_ms = sr.milestone_name
                last_err = sr.first_error
                last_prof = None
                turn_rec.update({
                    "changed_fields": list(pr.changed_fields),
                    "hypothesis": pr.hypothesis,
                    "milestone": sr.milestone_name,
                    "rank": sr.milestone_rank,
                    "sandbox_s": sr.wall_s,
                    "sha16": pr.header_sha256[:16],
                })
                if sr.milestone_rank >= 7:
                    sandbox_passes += 1
                    pr_resp = sb.exec_raw(
                        {"include/binaryfusefilter.h": pr.header_text, "include/xorfilter.h": xor_header, "micro_profile.c": micro_profile_c},
                        [
                            {"name": "build_prof", "argv": ["cc", "-std=c99", "-O3", "-fno-lto", "-DNDEBUG", "-Iinclude", "micro_profile.c", "-lm", "-o", "micro_profile"], "timeout_s": 25, "cpu_s": 20, "memory_bytes": None},
                            {"name": "run_prof", "argv": ["./micro_profile"], "timeout_s": 20, "cpu_s": 15, "memory_bytes": None},
                        ],
                        stop_on_fail=True,
                        timeout=60.0,
                    )
                    rps = {r["name"]: r for r in pr_resp.get("results", [])}
                    if rps.get("run_prof", {}).get("returncode") == 0:
                        last_prof = parse_local_profile(rps["run_prof"].get("stdout", ""))
                    cand_norm = normalized_code_sha256(pr.header_text)
                    cand_speedup = last_prof.speedup_vs(base_profile) if (last_prof is not None and base_profile is not None) else 1.0
                    if (
                        last_prof is not None
                        and base_profile is not None
                        and cand_norm != normalized_code_sha256(parent_text)
                        and cand_speedup >= 1.03
                        and cand_speedup > best_saved_speedup
                    ):
                        best_saved_sha = pr.header_sha256
                        best_saved_norm = cand_norm
                        best_saved_speedup = cand_speedup
                        best_saved_hyp = pr.hypothesis
                        best_saved_build_ns = last_prof.combined_build_ns
                        (out_dir / f"cand_t{traj_id}_s{seed}_r{rep}.h").write_text(pr.header_text, encoding="utf-8")
                        turn_rec["saved_cand"] = True
                    if (
                        last_prof is not None
                        and cand_norm != normalized_code_sha256(best_header)
                        and (best_profile is None or last_prof.combined_build_ns < best_profile.combined_build_ns * 0.95)
                    ):
                        best_header = pr.header_text
                        best_sections = pr.sections
                        best_sha = pr.header_sha256
                        best_profile = last_prof
                        turn_rec["improved_local"] = True
                    turn_rec["local_build_ns"] = last_prof.combined_build_ns if last_prof else None
                    ledger_lines.append(
                        f"- T{turn}: M4_PASS fields={list(pr.changed_fields)} build_ns={last_prof.combined_build_ns if last_prof else 'na'} hyp={pr.hypothesis[:60]}"
                    )
                else:
                    ledger_lines.append(f"- T{turn}: {sr.milestone_name} err={(sr.first_error.splitlines()[0] if sr.first_error else '')[:80]}")
                turns.append(turn_rec)
                print(
                    f"[PILOT T{traj_id} s={seed} r={rep} {turn}/{args.max_turns}] "
                    f"{sr.milestone_name} sha={pr.header_sha256[:8]} improved={turn_rec.get('improved_local', False)}",
                    flush=True,
                )

        improved = best_saved_sha != parent_sha
        speedup = best_saved_speedup
        rec = {
            "traj_id": traj_id,
            "seed": seed,
            "rep": rep,
            "elapsed_s": round(time.monotonic() - t_traj, 2),
            "valid_edits": valid_edits,
            "sandbox_passes": sandbox_passes,
            "truncations": truncations,
            "prompt_tokens": prompt_tokens_total,
            "completion_tokens": completion_tokens_total,
            "improved": improved,
            "best_sha256": best_saved_sha,
            "best_norm_sha256": best_saved_norm,
            "best_hypothesis": best_saved_hyp,
            "base_build_ns": base_profile.combined_build_ns if base_profile else None,
            "best_build_ns": best_saved_build_ns,
            "local_build_speedup": round(speedup, 4),
            "header_path": f"cand_t{traj_id}_s{seed}_r{rep}.h" if improved else None,
            "turns": turns,
        }
        atomic_write_json(out_dir / f"traj_{traj_id}.json", rec)
        return rec

    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [pool.submit(_run_one, s, r, tid) for s, r, tid in specs]
        for fut in as_completed(futs):
            traj_results.append(fut.result())
    traj_results.sort(key=lambda r: r["traj_id"])

    # Pick top distinct improved candidate per seed (deduped by normalized code SHA) for 3-pair interleaved train confirmation.
    best_by_seed: dict[int, dict[str, Any]] = {}
    seen_norm_shas: set[str] = set()
    for rec in sorted(traj_results, key=lambda r: r["local_build_speedup"], reverse=True):
        nsha = rec.get("best_norm_sha256") or rec["best_sha256"]
        if not rec["improved"] or nsha in seen_norm_shas:
            continue
        if rec["seed"] not in best_by_seed:
            best_by_seed[rec["seed"]] = rec
            seen_norm_shas.add(nsha)

    confirmations: list[PilotConfirmation] = []
    if best_by_seed and not args.skip_confirm:
        evoswarm_src = Path(os.environ.get("EVOSWARM_SRC", "")) if os.environ.get("EVOSWARM_SRC") else None
        if evoswarm_src is not None and str(evoswarm_src) not in sys.path:
            sys.path.insert(0, str(evoswarm_src))
        from evoswarm.evaluators.binary_fuse import BinaryFuseEvaluator

        ev = BinaryFuseEvaluator(
            atespace=args.atespace,
            template="binary-fuse-eval-v1",
            split="train",
            include_raw=False,
            max_workers=1,
            timeout_s=300.0,
            run_id="m3-pil-cf",
        )
        for seed, rec in sorted(best_by_seed.items()):
            cand_hdr = (out_dir / rec["header_path"]).read_text(encoding="utf-8")
            p_scores: list[float] = []
            c_scores: list[float] = []
            all_ok = True
            for pair_i in range(3):
                # Alternate order inside pairs to cancel drift.
                order = [("parent", parent_text), ("cand", cand_hdr)] if pair_i % 2 == 0 else [("cand", cand_hdr), ("parent", parent_text)]
                pair_map: dict[str, float] = {}
                for lbl, hdr in order:
                    res = ev.evaluate_files(
                        files={"binaryfusefilter.h": hdr, "xorfilter.h": xor_header},
                        candidate_id=f"cf-t{rec['traj_id']}-{lbl[0]}{pair_i}",
                    )
                    if res.eval_failed or not res.correctness_passed:
                        all_ok = False
                    pair_map[lbl] = float(res.raw_score)
                p_scores.append(pair_map["parent"])
                c_scores.append(pair_map["cand"])
            confirmations.append(
                PilotConfirmation(
                    candidate_sha256=rec["best_sha256"],
                    seed=seed,
                    traj_id=rec["traj_id"],
                    hypothesis=rec["best_hypothesis"],
                    parent_scores=(p_scores[0], p_scores[1], p_scores[2]),
                    candidate_scores=(c_scores[0], c_scores[1], c_scores[2]),
                    correctness_all_ok=all_ok,
                )
            )

    gate = evaluate_pilot_gate(confirmations, robust_sigma_s=robust_sigma_s)
    summary = {
        "manifest": manifest,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "trajectories": traj_results,
        "gate": gate,
    }
    atomic_write_json(out_dir / "pilot_summary.json", summary)
    print(f"[PILOT DONE] gate_passed={gate['gate_passed']} passing={gate['passing_count']} seeds={gate['passing_seeds']}", flush=True)
    return 0


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    pil = sub.add_parser("pilot")
    pil.add_argument("--out-dir", required=True)
    pil.add_argument("--parent-header", required=True)
    pil.add_argument("--baseline-json", required=True)
    pil.add_argument("--xor-header", required=True)
    pil.add_argument("--micro-test-c", required=True)
    pil.add_argument("--micro-profile-c", required=True)
    pil.add_argument("--query-c", required=True)
    pil.add_argument("--proxy-url", required=True)
    pil.add_argument("--coding-model", default="role/coding")
    pil.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    pil.add_argument("--concurrency", type=int, default=4)
    pil.add_argument("--max-turns", type=int, default=6)
    pil.add_argument("--max-tokens", type=int, default=4096)
    pil.add_argument("--pilot-wall-s", type=float, default=2400.0)
    pil.add_argument("--enable-thinking", action="store_true")
    pil.add_argument("--skip-confirm", action="store_true")
    return p


if __name__ == "__main__":
    cli = build_cli()
    ns = cli.parse_args()
    if ns.mode == "pilot":
        raise SystemExit(run_pilot(ns))
    raise SystemExit(2)
