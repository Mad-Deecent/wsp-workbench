"""Test E Phase 0 Qualification Gate driver for AHC044 / AHC071 (AHC073 reserved).

Runs ``N`` independent Base-solo iterative optimization runs (default ``5 x 10 min``)
against any OpenAI-compatible ``--base-url`` and ``--model-id`` with explicit unchoked
reasoning parameters (``--context-window 32768 --max-tokens 16384 --thinking-mode true``),
hardened isolated ``python -I -B`` candidate grading, fail-closed canonical config hashing
across ``manifest.json`` and every per-run checkpoint on ``--resume``, strict deadline
enforcement rejecting late candidates, and ``doe-experiment-ledger``-compatible
``parity.json``, ``doe_config.json``, and ``summary.json`` outputs.

Per ``docs/EXPERIMENT_TRACKER.md`` Test E governance, ``ahc073`` is reserved as the
untouched confirmation task and is rejected by default unless ``--allow-confirmation-task``
is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from wsp_workbench.wire_usage import extract_finish_reason, extract_usage, join_v1_path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from scorers import (  # noqa: E402
    HELD_OUT_SEEDS,
    PUBLIC_SEEDS,
    TASKS,
    ProgramEvalResult,
    ensure_task_cache,
    evaluate_program_isolated,
    get_task_spec,
    load_split_inputs,
    reference_code_sha256,
    run_parity_check,
    scorer_source_sha256,
)

HARNESS_VERSION = "ahc_test_e_phase0_v2"
PROMPT_VERSION = "ahc_solo_iter_v1"

RESERVED_CONFIRMATION_TASKS: frozenset[str] = frozenset({"ahc073"})
PHASE0_ALLOWED_TASKS: tuple[str, ...] = tuple(
    sorted(t for t in TASKS if t not in RESERVED_CONFIRMATION_TASKS)
)

MIN_QUALIFYING_RUNS = 5
MIN_QUALIFYING_WALL_CLOCK_S = 600
MIN_QUALIFYING_CONTEXT_WINDOW = 32768
MIN_QUALIFYING_MAX_TOKENS = 16384

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_GENERIC_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _driver_source_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def _parse_bool(raw: str) -> bool:
    val = raw.strip().lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean ('true' or 'false'), got {raw!r}")


def _detect_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_THIS_DIR),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def extract_python_code(text: str) -> str | None:
    """Extract the final fenced Python code block outside ``<think>...</think>`` tags."""
    if not text:
        return None
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    py_matches = _PYTHON_FENCE_RE.findall(cleaned)
    if py_matches:
        code = py_matches[-1].strip()
        return (code + "\n") if code else None
    gen_matches = _GENERIC_FENCE_RE.findall(cleaned)
    if gen_matches:
        code = gen_matches[-1].strip()
        return (code + "\n") if code else None
    return None


def check_qualifying_config(
    *,
    num_runs: int,
    wall_clock_s: int,
    context_window: int,
    max_tokens: int,
    thinking_mode: bool,
    smoke_only: bool,
) -> tuple[bool, list[str]]:
    """Return ``(is_qualifying_config, disqualifying_reasons)`` per Test E Phase 0 rules."""
    reasons: list[str] = []
    if smoke_only:
        reasons.append("marked as non-qualifying smoke run (--smoke)")
    if num_runs < MIN_QUALIFYING_RUNS:
        reasons.append(f"num_runs={num_runs} < {MIN_QUALIFYING_RUNS} (abbreviated)")
    if wall_clock_s < MIN_QUALIFYING_WALL_CLOCK_S:
        reasons.append(f"wall_clock_s={wall_clock_s} < {MIN_QUALIFYING_WALL_CLOCK_S} (abbreviated)")
    if context_window < MIN_QUALIFYING_CONTEXT_WINDOW:
        reasons.append(f"context_window={context_window} < {MIN_QUALIFYING_CONTEXT_WINDOW}")
    if max_tokens < MIN_QUALIFYING_MAX_TOKENS:
        reasons.append(f"max_tokens={max_tokens} < {MIN_QUALIFYING_MAX_TOKENS}")
    if not thinking_mode:
        reasons.append("thinking_mode=false (Phase 0 requires unchoked thinking)")
    return (len(reasons) == 0), reasons


def evaluate_phase0_gate(
    runs: list[dict[str, Any]],
    *,
    trivial_ref: float,
    strong_ref: float,
    min_valid_fraction: float = 0.8,
    min_beat_trivial_fraction: float = 0.4,
    min_remaining_gap: float = 0.20,
    is_qualifying_config: bool = True,
    disqualifying_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact Test E Phase 0 Qualification Gate pass/fail metrics.

    Rules (matching ``docs/EXPERIMENT_TRACKER.md`` Test E):
    - ``strong_ref > trivial_ref`` (higher-is-better scores).
    - Invalid runs are scored at ``0.0`` inside ``median_best``.
    - ``qualified`` is ``True`` ONLY if ``is_qualifying_config`` is ``True`` AND all four
      thresholds pass:
      1. ``valid_runs >= ceil(0.8 * num_runs)`` (4/5 for 5 runs)
      2. ``beat_trivial_runs >= ceil(0.4 * num_runs)`` (2/5 for 5 runs, strictly ``> trivial_ref``)
      3. ``remaining_gap = (strong_ref - median_best) / (strong_ref - trivial_ref) >= 0.20``
      4. ``infra_error_count == 0``
    """
    if not runs:
        raise ValueError("evaluate_phase0_gate requires at least one run")
    if strong_ref <= trivial_ref:
        raise ValueError(
            f"strong_ref ({strong_ref}) must be strictly greater than trivial_ref ({trivial_ref})"
        )

    num_runs = len(runs)
    scores_for_gate: list[float] = []
    valid_runs = 0
    beat_trivial_runs = 0
    infra_error_count = 0
    total_evals = 0

    for run in runs:
        is_valid = bool(run.get("held_out_valid"))
        raw_score = float(run.get("held_out_score", 0.0))
        effective_score = raw_score if is_valid else 0.0
        scores_for_gate.append(effective_score)
        if is_valid:
            valid_runs += 1
            if raw_score > trivial_ref:
                beat_trivial_runs += 1
        infra_error_count += int(run.get("infra_error_count", 0))
        total_evals += int(run.get("total_evals", 0))

    median_best = float(statistics.median(scores_for_gate))
    remaining_gap = (strong_ref - median_best) / (strong_ref - trivial_ref)

    req_valid = math.ceil(min_valid_fraction * num_runs)
    req_beat = math.ceil(min_beat_trivial_fraction * num_runs)
    valid_runs_pass = valid_runs >= req_valid
    beat_trivial_pass = beat_trivial_runs >= req_beat
    remaining_gap_pass = remaining_gap >= min_remaining_gap
    infra_errors_pass = infra_error_count == 0
    raw_thresholds_passed = (
        valid_runs_pass and beat_trivial_pass and remaining_gap_pass and infra_errors_pass
    )
    reasons = list(disqualifying_reasons or [])
    if not is_qualifying_config and not reasons:
        reasons.append("non-qualifying configuration")
    qualified = is_qualifying_config and raw_thresholds_passed

    return {
        "num_runs": num_runs,
        "trivial_ref": round(trivial_ref, 4),
        "strong_ref": round(strong_ref, 4),
        "held_out_scores_with_zero_for_invalid": [round(s, 4) for s in scores_for_gate],
        "valid_runs": valid_runs,
        "required_valid_runs": req_valid,
        "valid_rate": round(valid_runs / num_runs, 4),
        "valid_runs_pass": valid_runs_pass,
        "beat_trivial_runs": beat_trivial_runs,
        "required_beat_trivial_runs": req_beat,
        "beat_trivial_rate": round(beat_trivial_runs / num_runs, 4),
        "beat_trivial_pass": beat_trivial_pass,
        "median_best": round(median_best, 4),
        "remaining_gap": round(remaining_gap, 6),
        "min_remaining_gap": min_remaining_gap,
        "remaining_gap_pass": remaining_gap_pass,
        "infra_error_count": infra_error_count,
        "infra_error_rate": round(infra_error_count / max(1, total_evals), 6),
        "infra_errors_pass": infra_errors_pass,
        "raw_thresholds_passed": raw_thresholds_passed,
        "is_qualifying_config": is_qualifying_config,
        "disqualifying_reasons": reasons,
        "qualified": qualified,
    }


def _build_system_prompt(task_id: str, timeout_s: float) -> str:
    return (
        "You are an expert competitive programmer solving an AtCoder Heuristic Contest "
        f"optimization problem ({task_id.upper()}).\n"
        "Requirements:\n"
        "- Write a complete, self-contained Python 3 program using ONLY the Python standard "
        "library (no numpy/scipy/external packages).\n"
        "- Read the problem input from `sys.stdin` and write the formatted solution to "
        "`sys.stdout`.\n"
        f"- Each test case has a strict {timeout_s:.1f}-second wall-clock time limit. Always "
        "keep runtime comfortably below the limit (e.g. <= 75% of the limit) and output a "
        "strictly valid solution for EVERY input.\n"
        "- Return the COMPLETE runnable script inside a single ```python ... ``` code block.\n"
        "- In subsequent turns, iterate directly on algorithmic improvements (better "
        "construction, local search, DP, beam search, simulated annealing, or faster data "
        "structures) guided by the evaluation feedback."
    )


def _build_initial_user_prompt(task_id: str, *, num_public: int, wall_clock_s: int) -> str:
    spec = get_task_spec(task_id)
    return (
        f"{spec.problem_statement.strip()}\n\n"
        f"Evaluation loop:\n"
        f"- Your program will be graded automatically on {num_public} public feedback seeds "
        f"each turn over a ~{max(1, wall_clock_s // 60)}-minute budget (then your best valid "
        f"program will be graded on unseen held-out seeds).\n"
        f"- Start with a fast, 100%-valid solver that strictly obeys all constraints and beats "
        f"a naive baseline, then improve the algorithm across turns.\n"
        f"- Output ONLY the complete Python 3 script inside one ```python ... ``` block."
    )


def _prompt_sha256(task_id: str, *, per_case_timeout_s: float, num_public: int, wall_clock_s: int) -> str:
    sys_p = _build_system_prompt(task_id, per_case_timeout_s)
    usr_p = _build_initial_user_prompt(task_id, num_public=num_public, wall_clock_s=wall_clock_s)
    return hashlib.sha256((sys_p + "\n---\n" + usr_p).encode("utf-8")).hexdigest()


def _format_eval_feedback(
    *,
    turn: int,
    eval_res: ProgramEvalResult | None,
    extract_error: str,
    best_public_score: float | None,
    remaining_s: float,
) -> str:
    lines = [f"Turn {turn} evaluation summary (remaining wall clock: {int(remaining_s)}s):"]
    if extract_error:
        lines.append(f"- Result: INVALID ({extract_error})")
        lines.append(
            "- Fix: return one complete self-contained Python 3 program inside ```python ... ```."
        )
    elif eval_res is None:
        lines.append("- Result: INVALID (no evaluation result)")
    elif eval_res.valid:
        case_summary = ", ".join(
            f"s{c.seed}={c.score}({c.elapsed_s:.2f}s)" for c in eval_res.cases[:10]
        )
        max_case_s = max((c.elapsed_s for c in eval_res.cases), default=0.0)
        lines.append(
            f"- Result: VALID on {eval_res.valid_cases}/{eval_res.total_cases} public seeds "
            f"| mean_score={eval_res.mean_score:.2f} | max_case_time={max_case_s:.2f}s"
        )
        lines.append(f"- Per-seed scores: {case_summary}")
    else:
        lines.append(
            f"- Result: INVALID ({eval_res.status}) | passed "
            f"{eval_res.valid_cases}/{eval_res.total_cases} seeds | error: {eval_res.error}"
        )
    if best_public_score is not None:
        lines.append(f"- Best valid public mean_score so far: {best_public_score:.2f}")
    else:
        lines.append(
            "- Best valid public mean_score so far: NONE (priority #1: produce a valid solver)"
        )
    lines.append(
        "Improve the algorithm to maximize mean_score while staying strictly valid and well "
        "within the per-case time limit. Return the FULL updated script in ```python ... ```."
    )
    return "\n".join(lines)


def _call_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model_id: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    thinking_mode: bool,
    seed: int,
    timeout_s: float,
) -> dict[str, Any]:
    url = join_v1_path(base_url, "/v1/chat/completions")
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": thinking_mode},
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    latency_s = time.monotonic() - t0
    parsed = json.loads(raw.decode("utf-8"))
    usage = extract_usage(parsed.get("usage")) or {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    finish_reason = extract_finish_reason(parsed)
    choices = parsed.get("choices") or []
    msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": finish_reason,
        "usage": usage,
        "latency_s": round(latency_s, 4),
    }


def _build_rolling_messages(
    *,
    system_prompt: str,
    initial_prompt: str,
    best_code: str | None,
    best_score: float | None,
    last_code: str | None,
    last_feedback: str | None,
) -> list[dict[str, str]]:
    """Keep prompt compact so unchoked ``max_tokens`` always fits inside ``context_window``."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": initial_prompt},
    ]
    if last_feedback is not None:
        if best_code is not None and best_score is not None:
            if last_code is not None and last_code != best_code:
                assistant_summary = (
                    f"Best valid solution so far (public mean_score={best_score:.2f}):\n"
                    f"```python\n{best_code.strip()}\n```\n\n"
                    f"Most recent attempted solution:\n"
                    f"```python\n{last_code.strip()}\n```"
                )
            else:
                assistant_summary = f"```python\n{best_code.strip()}\n```"
        elif last_code is not None:
            assistant_summary = f"```python\n{last_code.strip()}\n```"
        else:
            assistant_summary = "(previous response did not contain a valid Python code block)"
        messages.append({"role": "assistant", "content": assistant_summary})
        messages.append({"role": "user", "content": last_feedback})
    return messages


def _run_single_solo_qualification(
    *,
    run_idx: int,
    run_seed: int,
    effective_config_sha256: str,
    task_id: str,
    base_url: str,
    api_key: str,
    model_id: str,
    public_inputs: list[tuple[int, str]],
    held_out_inputs: list[tuple[int, str]],
    wall_clock_s: int,
    max_turns: int,
    per_case_timeout_s: float,
    context_window: int,
    max_tokens: int,
    thinking_mode: bool,
    temperature: float,
    top_p: float,
    request_timeout_s: float,
    run_json_path: Path,
    best_code_path: Path,
    sandbox_cmd: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Execute one independent Base-solo qualification run and grade best code on held-out seeds."""
    t_start = time.monotonic()
    deadline = t_start + wall_clock_s
    min_turn_budget_s = 15.0 if wall_clock_s >= 60 else 0.1

    system_prompt = _build_system_prompt(task_id, per_case_timeout_s)
    initial_prompt = _build_initial_user_prompt(
        task_id, num_public=len(public_inputs), wall_clock_s=wall_clock_s
    )

    best_code: str | None = None
    best_public_score: float | None = None
    best_turn: int | None = None
    last_code: str | None = None
    last_feedback: str | None = None

    turns: list[dict[str, Any]] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    total_tokens_total = 0
    truncations = 0
    late_turns = 0
    infra_error_count = 0
    total_evals = 0

    for turn in range(max_turns):
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0 or (turn > 0 and remaining_s < min_turn_budget_s):
            break

        messages = _build_rolling_messages(
            system_prompt=system_prompt,
            initial_prompt=initial_prompt,
            best_code=best_code,
            best_score=best_public_score,
            last_code=last_code,
            last_feedback=last_feedback,
        )
        # Bound socket timeout strictly to remaining deadline budget.
        req_timeout = max(0.5, min(request_timeout_s, remaining_s))
        turn_seed = run_seed + turn

        try:
            resp = _call_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model_id=model_id,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                thinking_mode=thinking_mode,
                seed=turn_seed,
                timeout_s=req_timeout,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            # Distinguish deadline-expiry timeout from real infra error when socket hit deadline.
            now = time.monotonic()
            if now >= deadline and isinstance(exc, (TimeoutError, urllib.error.URLError)):
                late_turns += 1
                turns.append(
                    {
                        "turn": turn,
                        "elapsed_s": round(now - t_start, 3),
                        "status": "late_after_deadline",
                        "late_after_deadline": True,
                        "promoted": False,
                        "error": f"LLM request expired at run deadline ({wall_clock_s}s): {str(exc)[:200]}",
                        "infra_error": False,
                    }
                )
                _atomic_write_json(
                    run_json_path,
                    {
                        "run_idx": run_idx,
                        "seed": run_seed,
                        "effective_config_sha256": effective_config_sha256,
                        "completed": False,
                        "turns": turns,
                        "best_public_score": best_public_score,
                        "best_turn": best_turn,
                        "late_turns": late_turns,
                        "infra_error_count": infra_error_count,
                    },
                )
                break
            infra_error_count += 1
            turns.append(
                {
                    "turn": turn,
                    "elapsed_s": round(now - t_start, 3),
                    "status": "llm_request_error",
                    "error": str(exc)[:400],
                    "infra_error": True,
                }
            )
            _atomic_write_json(
                run_json_path,
                {
                    "run_idx": run_idx,
                    "seed": run_seed,
                    "effective_config_sha256": effective_config_sha256,
                    "completed": False,
                    "turns": turns,
                    "best_public_score": best_public_score,
                    "best_turn": best_turn,
                    "late_turns": late_turns,
                    "infra_error_count": infra_error_count,
                },
            )
            continue

        response_received_at = time.monotonic()
        usage = resp["usage"]
        prompt_tokens_total += usage["prompt_tokens"]
        completion_tokens_total += usage["completion_tokens"]
        total_tokens_total += usage["total_tokens"]
        truncated = resp["finish_reason"] == "length"
        if truncated:
            truncations += 1

        # Strict qualification control: reject any candidate arriving past the run deadline.
        if response_received_at > deadline:
            late_turns += 1
            turns.append(
                {
                    "turn": turn,
                    "elapsed_s": round(response_received_at - t_start, 3),
                    "latency_s": resp["latency_s"],
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "finish_reason": resp["finish_reason"],
                    "truncated": truncated,
                    "late_after_deadline": True,
                    "promoted": False,
                    "valid": False,
                    "public_mean_score": 0.0,
                    "eval_status": "late_after_deadline",
                    "eval_error": f"Candidate returned after wall_clock_s={wall_clock_s} deadline",
                    "infra_error": False,
                }
            )
            _atomic_write_json(
                run_json_path,
                {
                    "run_idx": run_idx,
                    "seed": run_seed,
                    "effective_config_sha256": effective_config_sha256,
                    "completed": False,
                    "turns": turns,
                    "best_public_score": best_public_score,
                    "best_turn": best_turn,
                    "late_turns": late_turns,
                    "infra_error_count": infra_error_count,
                },
            )
            break

        code = extract_python_code(resp["content"])
        eval_res: ProgramEvalResult | None = None
        extract_error = ""
        promoted = False
        if code is None:
            extract_error = (
                "response truncated before code block"
                if truncated
                else "no fenced Python code block found in assistant response"
            )
        else:
            last_code = code
            eval_res = evaluate_program_isolated(
                task_id,
                code,
                public_inputs,
                timeout_s=per_case_timeout_s,
                stop_on_first_invalid=True,
                sandbox_cmd=sandbox_cmd,
            )
            total_evals += 1
            if eval_res.infra_error:
                infra_error_count += 1
            elif eval_res.valid:
                if best_public_score is None or eval_res.mean_score > best_public_score:
                    best_public_score = eval_res.mean_score
                    best_code = code
                    best_turn = turn
                    promoted = True
                    _atomic_write_text(best_code_path, code)

        remaining_after = max(0.0, deadline - time.monotonic())
        last_feedback = _format_eval_feedback(
            turn=turn,
            eval_res=eval_res,
            extract_error=extract_error,
            best_public_score=best_public_score,
            remaining_s=remaining_after,
        )

        turns.append(
            {
                "turn": turn,
                "elapsed_s": round(time.monotonic() - t_start, 3),
                "latency_s": resp["latency_s"],
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "total_tokens": usage["total_tokens"],
                "reasoning_chars": len(resp["reasoning_content"]),
                "content_chars": len(resp["content"]),
                "finish_reason": resp["finish_reason"],
                "truncated": truncated,
                "late_after_deadline": False,
                "promoted": promoted,
                "code_extracted": code is not None,
                "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest()[:16] if code else "",
                "valid": bool(eval_res.valid) if eval_res else False,
                "public_mean_score": round(eval_res.mean_score, 4) if eval_res else 0.0,
                "eval_status": eval_res.status if eval_res else "no_code",
                "eval_error": eval_res.error if eval_res else extract_error,
                "eval_elapsed_s": round(eval_res.elapsed_s, 4) if eval_res else 0.0,
                "infra_error": bool(eval_res.infra_error) if eval_res else False,
            }
        )

        _atomic_write_json(
            run_json_path,
            {
                "run_idx": run_idx,
                "seed": run_seed,
                "effective_config_sha256": effective_config_sha256,
                "completed": False,
                "turns": turns,
                "best_public_score": best_public_score,
                "best_turn": best_turn,
                "late_turns": late_turns,
                "infra_error_count": infra_error_count,
            },
        )

    # Final held-out verification of the single best valid program found within deadline.
    held_out_eval: dict[str, Any] | None = None
    held_out_valid = False
    held_out_score = 0.0
    best_code_sha = ""

    if best_code is not None:
        best_code_sha = hashlib.sha256(best_code.encode("utf-8")).hexdigest()
        ho_res = evaluate_program_isolated(
            task_id,
            best_code,
            held_out_inputs,
            timeout_s=per_case_timeout_s,
            stop_on_first_invalid=False,
            sandbox_cmd=sandbox_cmd,
        )
        total_evals += 1
        if ho_res.infra_error:
            infra_error_count += 1
        held_out_valid = ho_res.valid and (not ho_res.infra_error)
        held_out_score = ho_res.mean_score if held_out_valid else 0.0
        held_out_eval = ho_res.to_dict()

    wall_s = round(time.monotonic() - t_start, 3)
    run_record: dict[str, Any] = {
        "run_idx": run_idx,
        "seed": run_seed,
        "effective_config_sha256": effective_config_sha256,
        "completed": True,
        "wall_s": wall_s,
        "turns_completed": len(turns),
        "best_turn": best_turn,
        "best_public_valid": best_code is not None,
        "best_public_score": round(best_public_score, 4) if best_public_score is not None else 0.0,
        "best_code_sha256": best_code_sha,
        "best_code_path": str(best_code_path) if best_code is not None else "",
        "held_out_valid": held_out_valid,
        "held_out_score": round(held_out_score, 4),
        "held_out_eval": held_out_eval,
        "prompt_tokens": prompt_tokens_total,
        "completion_tokens": completion_tokens_total,
        "total_tokens": total_tokens_total,
        "truncations": truncations,
        "late_turns": late_turns,
        "total_evals": total_evals,
        "infra_error_count": infra_error_count,
        "turns": turns,
    }
    _atomic_write_json(run_json_path, run_record)
    return run_record


def build_doe_config(
    *,
    task_id: str,
    catalog_sha256: str,
    model_id: str,
    base_url: str,
    context_window: int,
    max_tokens: int,
    thinking_mode: bool,
    wall_clock_s: int,
    max_turns: int,
    per_case_timeout_s: float,
    temperature: float,
    top_p: float,
    base_seed: int,
    num_runs: int,
    num_public: int,
    smoke_only: bool = False,
    sandbox_cmd: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build explicit canonical effective config accepted by ``doe_ledger.py propose --config``."""
    return {
        "benchmark": f"ahc_test_e_{task_id}",
        "task": task_id,
        "catalog_sha256": catalog_sha256,
        "model_id": model_id,
        "base_url": base_url,
        "thinking_mode": "true" if thinking_mode else "false",
        "enable_thinking": thinking_mode,
        "context_window": context_window,
        "max_tokens": max_tokens,
        "wall_clock_s": wall_clock_s,
        "max_turns": max_turns,
        "command_timeout_s": per_case_timeout_s,
        "temperature": temperature,
        "top_p": top_p,
        "seed": base_seed,
        "num_runs": num_runs,
        "agent_count": 1,
        "roles": ["solo"],
        "harness_version": HARNESS_VERSION,
        "prompt_version": PROMPT_VERSION,
        "scorer_sha256": scorer_source_sha256(),
        "driver_sha256": _driver_source_sha256(),
        "reference_code_sha256": reference_code_sha256(task_id),
        "prompt_sha256": _prompt_sha256(
            task_id,
            per_case_timeout_s=per_case_timeout_s,
            num_public=num_public,
            wall_clock_s=wall_clock_s,
        ),
        "smoke_only": smoke_only,
        "sandbox_cmd": list(sandbox_cmd),
    }


def _validate_resume_manifest(
    *,
    manifest_path: Path,
    runs_dir: Path,
    effective_config: dict[str, Any],
    effective_config_sha256: str,
) -> None:
    """Fail closed if resume directory has unpinned checkpoints or ANY effective config drift."""
    existing_run_files = sorted(runs_dir.glob("run_*.json")) if runs_dir.is_dir() else []
    if not manifest_path.is_file():
        if existing_run_files:
            raise ValueError(
                "Fail-closed resume: found existing run checkpoints without manifest.json "
                f"({len(existing_run_files)} file(s)); refusing to reuse unpinned checkpoints."
            )
        return

    prev = json.loads(manifest_path.read_text(encoding="utf-8"))
    prev_sha = prev.get("effective_config_sha256")
    prev_cfg = prev.get("effective_config")
    if not isinstance(prev_sha, str) or not prev_sha or not isinstance(prev_cfg, dict):
        raise ValueError(
            "Fail-closed resume: manifest.json is missing effective_config_sha256 or effective_config."
        )
    if prev_sha != effective_config_sha256:
        diffs: list[str] = []
        for k in sorted(set(prev_cfg) | set(effective_config)):
            if prev_cfg.get(k) != effective_config.get(k):
                diffs.append(f"{k}: existing={prev_cfg.get(k)!r} != requested={effective_config.get(k)!r}")
        diff_msg = "; ".join(diffs) if diffs else f"sha {prev_sha[:12]} != {effective_config_sha256[:12]}"
        raise ValueError(f"Fail-closed resume drift ({diff_msg})")


def run_phase0(
    *,
    task_id: str,
    base_url: str,
    model_id: str,
    out_dir: Path,
    cache_dir: Path,
    api_key: str = "EMPTY",
    num_runs: int = 5,
    wall_clock_s: int = 600,
    max_turns: int = 20,
    per_case_timeout_s: float = 2.0,
    context_window: int = 32768,
    max_tokens: int = 16384,
    thinking_mode: bool = True,
    temperature: float = 0.6,
    top_p: float = 0.95,
    base_seed: int = 1001,
    request_timeout_s: float = 300.0,
    resume: bool = False,
    parity_only: bool = False,
    smoke_only: bool = False,
    allow_confirmation_task: bool = False,
    golden_rust_verdicts_path: Path | None = None,
    sandbox_cmd: tuple[str, ...] = (),
    public_inputs: list[tuple[int, str]] | None = None,
    held_out_inputs: list[tuple[int, str]] | None = None,
    catalog_sha256: str | None = None,
) -> dict[str, Any]:
    """Run full Phase 0 Qualification Gate (parity check + N solo runs + summary)."""
    spec = get_task_spec(task_id)
    if task_id in RESERVED_CONFIRMATION_TASKS and not allow_confirmation_task:
        raise ValueError(
            f"Task {task_id!r} is reserved as the untouched Test E confirmation task per "
            "docs/EXPERIMENT_TRACKER.md and is excluded from Phase 0 by default. Pass "
            "--allow-confirmation-task only for intentional final confirmation."
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    best_code_dir = out_dir / "best_code"
    runs_dir.mkdir(parents=True, exist_ok=True)
    best_code_dir.mkdir(parents=True, exist_ok=True)

    if public_inputs is None or held_out_inputs is None or catalog_sha256 is None:
        in_dir, cat_sha = ensure_task_cache(task_id, cache_dir)
        public_inputs = load_split_inputs(in_dir, PUBLIC_SEEDS)
        held_out_inputs = load_split_inputs(in_dir, HELD_OUT_SEEDS)
        catalog_sha256 = cat_sha

    git_sha = _detect_git_sha()
    doe_config = build_doe_config(
        task_id=task_id,
        catalog_sha256=catalog_sha256,
        model_id=model_id,
        base_url=base_url,
        context_window=context_window,
        max_tokens=max_tokens,
        thinking_mode=thinking_mode,
        wall_clock_s=wall_clock_s,
        max_turns=max_turns,
        per_case_timeout_s=per_case_timeout_s,
        temperature=temperature,
        top_p=top_p,
        base_seed=base_seed,
        num_runs=num_runs,
        num_public=len(public_inputs),
        smoke_only=smoke_only,
        sandbox_cmd=sandbox_cmd,
    )
    effective_config_sha256 = _canonical_sha256(doe_config)
    manifest_path = out_dir / "manifest.json"
    doe_config_path = out_dir / "doe_config.json"

    if resume:
        _validate_resume_manifest(
            manifest_path=manifest_path,
            runs_dir=runs_dir,
            effective_config=doe_config,
            effective_config_sha256=effective_config_sha256,
        )

    _atomic_write_json(
        manifest_path,
        {
            "schema_version": "ahc-test-e-manifest/v1",
            "effective_config_sha256": effective_config_sha256,
            "git_sha": git_sha,
            "effective_config": doe_config,
        },
    )
    _atomic_write_json(doe_config_path, doe_config)

    # Mandatory pre-flight parity verification (fail closed if anything fails).
    parity_report = run_parity_check(
        task_id,
        public_inputs=public_inputs,
        held_out_inputs=held_out_inputs,
        catalog_sha256=catalog_sha256,
        timeout_s=per_case_timeout_s,
        git_sha=git_sha[:12],
        golden_rust_verdicts_path=golden_rust_verdicts_path,
        sandbox_cmd=sandbox_cmd,
    )
    parity_path = out_dir / "parity.json"
    _atomic_write_json(parity_path, parity_report)
    if not parity_report["passed"]:
        raise RuntimeError(f"Parity check FAILED for {task_id}: {json.dumps(parity_report)}")

    if parity_only:
        return {
            "parity": parity_report,
            "doe_config": doe_config,
            "effective_config_sha256": effective_config_sha256,
        }

    is_qualifying_cfg, disqualifying_reasons = check_qualifying_config(
        num_runs=num_runs,
        wall_clock_s=wall_clock_s,
        context_window=context_window,
        max_tokens=max_tokens,
        thinking_mode=thinking_mode,
        smoke_only=smoke_only,
    )

    t_all = time.monotonic()
    run_records: list[dict[str, Any]] = []
    for run_idx in range(num_runs):
        run_seed = base_seed + run_idx * 101
        run_json_path = runs_dir / f"run_{run_idx:02d}.json"
        best_code_path = best_code_dir / f"run_{run_idx:02d}.py"
        if resume and run_json_path.is_file():
            existing = json.loads(run_json_path.read_text(encoding="utf-8"))
            ckpt_sha = existing.get("effective_config_sha256")
            if ckpt_sha != effective_config_sha256:
                raise ValueError(
                    f"Fail-closed resume: checkpoint {run_json_path.name} effective_config_sha256 "
                    f"({ckpt_sha!r}) != current ({effective_config_sha256!r})."
                )
            if existing.get("run_idx") != run_idx or existing.get("seed") != run_seed:
                raise ValueError(
                    f"Fail-closed resume: checkpoint {run_json_path.name} identity mismatch "
                    f"(run_idx={existing.get('run_idx')!r}, seed={existing.get('seed')!r})."
                )
            if existing.get("completed") is True:
                run_records.append(existing)
                continue

        rec = _run_single_solo_qualification(
            run_idx=run_idx,
            run_seed=run_seed,
            effective_config_sha256=effective_config_sha256,
            task_id=task_id,
            base_url=base_url,
            api_key=api_key,
            model_id=model_id,
            public_inputs=public_inputs,
            held_out_inputs=held_out_inputs,
            wall_clock_s=wall_clock_s,
            max_turns=max_turns,
            per_case_timeout_s=per_case_timeout_s,
            context_window=context_window,
            max_tokens=max_tokens,
            thinking_mode=thinking_mode,
            temperature=temperature,
            top_p=top_p,
            request_timeout_s=request_timeout_s,
            run_json_path=run_json_path,
            best_code_path=best_code_path,
            sandbox_cmd=sandbox_cmd,
        )
        run_records.append(rec)

    gate = evaluate_phase0_gate(
        run_records,
        trivial_ref=float(parity_report["trivial_ref_held_out"]),
        strong_ref=float(parity_report["strong_ref_held_out"]),
        is_qualifying_config=is_qualifying_cfg,
        disqualifying_reasons=disqualifying_reasons,
    )

    total_tokens = sum(int(r.get("total_tokens", 0)) for r in run_records)
    total_wall_s = round(time.monotonic() - t_all, 3)
    summary: dict[str, Any] = {
        "schema_version": "ahc-test-e-phase0-summary/v2",
        "task_id": task_id,
        "title": spec.title,
        "contest_date": spec.contest_date,
        "contamination_class": spec.contamination_class,
        "catalog_sha256": catalog_sha256,
        "effective_config_sha256": effective_config_sha256,
        "git_sha": git_sha,
        "model_id": model_id,
        "smoke_only": smoke_only,
        "config": doe_config,
        "parity_file": str(parity_path),
        "parity_passed": True,
        "rust_golden_verified": bool(parity_report["rust_golden_verified"]),
        "gate": gate,
        "total_tokens": total_tokens,
        "total_wall_s": total_wall_s,
        "doe_metrics": {
            "median_best": gate["median_best"],
            "remaining_gap": gate["remaining_gap"],
            "valid_runs": gate["valid_runs"],
            "beat_trivial_runs": gate["beat_trivial_runs"],
            "qualified": 1 if gate["qualified"] else 0,
            "is_qualifying_config": 1 if gate["is_qualifying_config"] else 0,
            "infra_error_count": gate["infra_error_count"],
            "total_tokens": total_tokens,
            "wall_s": total_wall_s,
        },
        "runs": [
            {
                "run_idx": r["run_idx"],
                "seed": r["seed"],
                "effective_config_sha256": r["effective_config_sha256"],
                "wall_s": r["wall_s"],
                "turns_completed": r["turns_completed"],
                "best_turn": r["best_turn"],
                "best_public_valid": r["best_public_valid"],
                "best_public_score": r["best_public_score"],
                "held_out_valid": r["held_out_valid"],
                "held_out_score": r["held_out_score"],
                "best_code_sha256": r["best_code_sha256"],
                "total_tokens": r["total_tokens"],
                "truncations": r["truncations"],
                "late_turns": r.get("late_turns", 0),
                "infra_error_count": r["infra_error_count"],
            }
            for r in run_records
        ],
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Test E Phase 0 Qualification Gate (5 x 10 min base solo) on an AHC task. "
            f"Phase 0 tasks: {', '.join(PHASE0_ALLOWED_TASKS)} (ahc073 is reserved for final confirmation)."
        )
    )
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible /v1 endpoint URL")
    parser.add_argument("--model-id", required=True, help="Served model ID")
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoints & reports")
    parser.add_argument("--cache-dir", default="scratch/ahc_test_e/cache")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--num-runs", type=int, default=5)
    parser.add_argument("--wall-clock-s", type=int, default=600)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--per-case-timeout-s", type=float, default=2.0)
    parser.add_argument("--context-window", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--thinking-mode", type=_parse_bool, default=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--base-seed", type=int, default=1001)
    parser.add_argument("--request-timeout-s", type=float, default=300.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Mark run as non-qualifying smoke check (never sets gate.qualified=true).",
    )
    parser.add_argument(
        "--allow-confirmation-task",
        action="store_true",
        help="Explicitly permit running on a reserved confirmation task (e.g. ahc073).",
    )
    parser.add_argument(
        "--golden-rust-verdicts",
        default="",
        help="Optional path to official Rust-generated golden verdicts JSON for parity check.",
    )
    parser.add_argument(
        "--sandbox-cmd",
        default="",
        help="Optional shell-quoted sandbox wrapper prefix for untrusted candidate execution.",
    )
    args = parser.parse_args(argv)

    sandbox_tuple = tuple(shlex.split(args.sandbox_cmd)) if args.sandbox_cmd.strip() else ()
    golden = Path(args.golden_rust_verdicts) if args.golden_rust_verdicts else None

    result = run_phase0(
        task_id=args.task,
        base_url=args.base_url,
        model_id=args.model_id,
        out_dir=Path(args.out_dir),
        cache_dir=Path(args.cache_dir),
        api_key=args.api_key,
        num_runs=args.num_runs,
        wall_clock_s=args.wall_clock_s,
        max_turns=args.max_turns,
        per_case_timeout_s=args.per_case_timeout_s,
        context_window=args.context_window,
        max_tokens=args.max_tokens,
        thinking_mode=args.thinking_mode,
        temperature=args.temperature,
        top_p=args.top_p,
        base_seed=args.base_seed,
        request_timeout_s=args.request_timeout_s,
        resume=args.resume,
        parity_only=args.parity_only,
        smoke_only=args.smoke,
        allow_confirmation_task=args.allow_confirmation_task,
        golden_rust_verdicts_path=golden,
        sandbox_cmd=sandbox_tuple,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
