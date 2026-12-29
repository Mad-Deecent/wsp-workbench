#!/usr/bin/env python3
"""M4.2 Confirmatory Paired Replication: State-Aligned Telemetry (B) vs. Placebo (P).

Directly isolates the causal question on unmodified `circle_packing` (n=26):
  Does feeding *state-aligned* live telemetry into our bounded Level A proposer (`B`)
  outperform feeding *state-decoupled* placebo telemetry from a disjoint historical
  trajectory (`P`) through the EXACT SAME proposer, mutation bounds, canary gate,
  rollback logic, worker count, seed schedule, and wall-clock budget?

All M3 files under `scratch/m3_opt2/` are strictly read-only imports.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import secrets
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from campaign_core import CampaignSession  # noqa: E402
from m3_harness import (  # noqa: E402
    BudgetLedger,
    append_jsonl,
    atomic_write_json,
    call_openai_chat,
    compute_incumbent_curve_metrics,
    extract_tool_args,
    make_arm_swap_guard,
)
from py_canary_bank import (  # noqa: E402
    CanaryTaskScore,
    IncumbentCanaryCache,
)
from py_opt_harness import (  # noqa: E402
    BOARD_TELEMETRY_URL,
    STARTING_CODING_URI,
    STARTING_ORCH_URI,
    SUBMIT_PY_TOOL,
    SYSTEM_PROMPT,
    TASK_SPECS,
    SimpleBounds,
    _admin_post,
    _served_model_ids,
    build_opt_prompt,
    compile_and_upload_recipe,
    diff_novelty,
    eval_python_in_substrate,
    measure_incumbent_panel_live,
    normalized_py_sha256,
    post_board_alert,
    propose_telemetry_guided_mutation,
    run_canary_panel_live,
    safe_delete_hf_repo,
    select_archive_parent,
    starting_recipe_dict,
    update_top_archive,
)

PLACEBO_SOURCE_BLOCKS: tuple[str, ...] = ("A1", "A2", "A3", "C1", "C2", "C3")
PAIR_BASE_SEEDS: tuple[int, ...] = (41000, 52000, 63000, 74000, 85000, 96000)
CADENCE_S: tuple[float, ...] = (360.0, 720.0, 1080.0, 1440.0)
ORDER_SEED = 202612292
STOCK_BASELINE = 0.37182703


def extract_placebo_bank(
    m3_campaign_dir: Path,
    source_blocks: tuple[str, ...] = PLACEBO_SOURCE_BLOCKS,
    cadence_s: tuple[float, ...] = CADENCE_S,
) -> dict[str, Any]:
    """Extract fixed-tick `window_stats` from disjoint historical M3 trajectories."""
    sources: dict[str, list[dict[str, Any]]] = {}
    for bid in source_blocks:
        ev_path = m3_campaign_dir / f"block_{bid}_events.jsonl"
        sum_path = m3_campaign_dir / f"block_{bid}_summary.json"
        if not ev_path.is_file() or not sum_path.is_file():
            raise FileNotFoundError(f"Missing historical M3 files for {bid} under {m3_campaign_dir}")
        raw_sum = json.loads(sum_path.read_text(encoding="utf-8"))
        parent_score = float(raw_sum["parent_score"])
        events = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        events.sort(key=lambda e: float(e.get("t_s", 0.0)))

        ticks: list[dict[str, Any]] = []
        for tick_idx, tick_s in enumerate(cadence_s):
            prior = [e for e in events if float(e.get("t_s", 0.0)) <= float(tick_s)]
            win = prior[-20:]
            n = len(win)
            tr = sum(1 for e in win if e.get("fin") == "length") / max(1, n)
            er = sum(
                1 for e in win
                if e.get("failed") or e.get("http_error") or e.get("tool_error") or e.get("duplicate")
            ) / max(1, n)
            best_vals = [float(e.get("best_score", parent_score)) for e in prior if e.get("best_score") is not None]
            best_sc = max([parent_score, *best_vals]) if best_vals else parent_score
            imp_ts = [float(e["t_s"]) for e in prior if e.get("improved")]
            last_imp = imp_ts[-1] if imp_ts else 0.0
            stagnant = (float(tick_s) - last_imp) >= 300.0
            ticks.append({
                "tick_idx": tick_idx,
                "tick_s": float(tick_s),
                "window_stats": {
                    "window_n": n,
                    "truncation_rate": round(tr, 4),
                    "error_rate": round(er, 4),
                    "stagnant": stagnant,
                    "gmm_outlier": False,
                    "best_score": round(best_sc, 6),
                    "score_delta": round(best_sc - parent_score, 6),
                },
            })
        sources[bid] = ticks

    return {
        "schema": "wsp-m42-placebo-bank/v1",
        "source_dir_name": m3_campaign_dir.name,
        "cadence_s": list(cadence_s),
        "sources": sources,
    }


def build_balanced_schedule(
    order_seed: int = ORDER_SEED,
    n_pairs: int = 6,
    placebo_sources: tuple[str, ...] = PLACEBO_SOURCE_BLOCKS,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build an independent fair-coin 12-block schedule (matches 2^N sign-flip test) + 1-to-1 placebo map.

    Exact 3-BP/3-PB stratification has only C(6,3)=20 assignments
    (min p=2/20=0.10). Independent fair-coin order randomization per pair gives 2^6=64
    equiprobable assignments matching the exact two-sided 64-flip paired test.
    """
    if len(placebo_sources) != n_pairs:
        raise ValueError("placebo_sources length must equal n_pairs")

    rng = random.Random(order_seed)
    orders = [rng.choice(("BP", "PB")) for _ in range(n_pairs)]

    pair_order = list(range(n_pairs))
    rng.shuffle(pair_order)

    mapped_sources = list(placebo_sources)
    rng.shuffle(mapped_sources)
    placebo_map = {str(p): mapped_sources[p] for p in range(n_pairs)}

    schedule: list[dict[str, Any]] = []
    for pair_idx in pair_order:
        pat = orders[pair_idx]
        arm_seq = [("B", "aligned_telemetry"), ("P", "placebo_telemetry")] if pat == "BP" else [
            ("P", "placebo_telemetry"), ("B", "aligned_telemetry")
        ]
        for pos, (prefix, arm) in enumerate(arm_seq):
            schedule.append({
                "block_id": f"{prefix}{pair_idx + 1}",
                "arm": arm,
                "pair_idx": pair_idx,
                "within_pair_pos": pos,
                "pair_order": pat,
                "placebo_source": placebo_map[str(pair_idx)],
            })
    return schedule, placebo_map


def exact_paired_sign_flip_p(diffs: list[float]) -> dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test across all 2^N flips (no p=0)."""
    n = len(diffs)
    if n == 0:
        return {"n": 0, "observed_mean": 0.0, "exact_p": 1.0, "conservative_p_plus1": 1.0, "extreme_count": 0, "total_flips": 1}
    obs_abs = abs(sum(diffs) / float(n))
    total = 1 << n
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m = abs(sum(s * d for s, d in zip(signs, diffs)) / float(n))
        if m >= obs_abs - 1e-12:
            extreme += 1
    exact_p = extreme / float(total)
    cons_p = (extreme + 1) / float(total + 1)
    return {
        "n": n,
        "observed_mean": round(sum(diffs) / float(n), 6),
        "extreme_count": extreme,
        "total_flips": total,
        "exact_p": round(exact_p, 6),
        "conservative_p_plus1": round(cons_p, 6),
    }


def select_tick_window_stats(
    arm: str,
    live_window_stats: dict[str, Any],
    placebo_bank: dict[str, Any] | None,
    placebo_source: str,
    tick_idx: int,
) -> tuple[dict[str, Any], str]:
    """Select window stats for a tick; Arm B and Arm P share the exact same proposer."""
    if arm == "aligned_telemetry":
        return dict(live_window_stats), "live_aligned"
    if arm == "placebo_telemetry":
        if placebo_bank is None:
            raise ValueError("placebo_bank required for placebo_telemetry arm")
        entries = placebo_bank["sources"][placebo_source]
        return dict(entries[tick_idx]["window_stats"]), f"placebo:{placebo_source}"
    raise ValueError(f"Unsupported arm: {arm!r}")


VOLATILE_PREREG_KEYS = {"frozen_at", "config_sha256", "git_sha"}


def canonical_config_sha256(prereg: dict[str, Any]) -> str:
    """Canonical SHA-256 of a preregistration dict excluding volatile timestamps."""
    filtered = {k: v for k, v in prereg.items() if k not in VOLATILE_PREREG_KEYS}
    blob = json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_attempt_seed(base_seed: int, attempt_idx: int) -> tuple[int, int]:
    """Worker-independent deterministic RNG seeds derived strictly from (base_seed, attempt_idx)."""
    return (base_seed * 10000 + attempt_idx * 17, base_seed + attempt_idx * 31)


def delete_tracked_staging_repos(
    tracked_repos: set[str],
    delete_fn: Any = safe_delete_hf_repo,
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
    reset_fn: Any,
    delete_fn: Any = safe_delete_hf_repo,
) -> tuple[bool, list[str], dict[str, str], str]:
    """Reset active route before deleting staging repos; retain active repo if reset fails."""
    protected: set[str] = set()
    rollback_ok = True
    reset_err = ""
    if current_uri.startswith(f"hf://{staging_prefix}"):
        active_repo = current_uri[len("hf://") :]
        try:
            reset_fn(starting_uri)
        except Exception as exc:  # noqa: BLE001
            rollback_ok = False
            reset_err = f"{type(exc).__name__}: {exc}"
            protected.add(active_repo)
    deleted, errors = delete_tracked_staging_repos(tracked_repos, delete_fn=delete_fn, protected_repos=protected)
    return rollback_ok, deleted, errors, reset_err


def worker_can_dispatch(
    expired: bool,
    pause_event: threading.Event,
    abort_event: threading.Event,
) -> bool:
    """Return False when budget expired, rollback aborted the block, or workers are paused."""
    return (not expired) and (not abort_event.is_set()) and pause_event.is_set()


def validate_prereg_file(prereg_path: Path, expected_prereg: dict[str, Any]) -> str:
    """Recompute and verify stored config_sha256 on disk; fail closed on tampering or mismatch."""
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


def _run_single_block(
    *,
    entry: dict[str, Any],
    task_name: str,
    init_code: str,
    eval_src: str,
    parent_score: float,
    prereg: dict[str, Any],
    placebo_bank: dict[str, Any],
    out_dir: Path,
    proxy_url: str,
    admin_url: str,
    atespace: str,
    staging_prefix: str | None = None,
) -> dict[str, Any]:
    block_id = str(entry["block_id"])
    arm = str(entry["arm"])
    pair_idx = int(entry["pair_idx"])
    placebo_source = str(entry["placebo_source"])
    wall_budget_s = float(prereg["block_wall_s"])
    cadence_s = [float(x) for x in prereg["cadence_s"]]
    canary_max_tokens = int(prereg["canary_max_tokens"])
    max_tokens = int(prereg["max_tokens"])
    enable_thinking = bool(prereg.get("enable_thinking", True))
    worker_count = int(prereg.get("worker_count", 3))
    base_seed = int(prereg["pair_base_seeds"][pair_idx])
    bounds = SimpleBounds()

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

    # Strict boundary reset: clear adapters, verify served models, scope staging repos to this run.
    run_id = f"r{int(time.time())}-{secrets.token_hex(3)}"
    created_staging_repos: set[str] = set()
    print(
        f"\n=== BLOCK {block_id} | arm={arm} | pair={pair_idx} (order={entry['pair_order']} pos={entry['within_pair_pos']}) "
        f"| placebo_src={placebo_source} | seed={base_seed} | budget={wall_budget_s:.0f}s | run_id={run_id} ===",
        flush=True,
    )
    _admin_post(admin_url, {"route": "role/coding", "uri": STARTING_CODING_URI})
    _admin_post(admin_url, {"route": "role/orch", "uri": STARTING_ORCH_URI})
    staging_prefix = staging_prefix or f"{os.environ.get('WSP_HF_OWNER', 'btdeviant')}/wsp-stage-m42-"
    served = _served_model_ids()
    print(f"[BLOCK {block_id}] Reset OK; served={served}; staging_prefix={staging_prefix}{run_id}-", flush=True)

    budget = BudgetLedger(wall_budget_s=wall_budget_s)
    state_lock = threading.Lock()
    pause_event = threading.Event()
    pause_event.set()
    abort_event = threading.Event()
    inflight_cond = threading.Condition()
    inflight_count = 0

    best_code = init_code
    best_score = parent_score
    best_t = 0.0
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
    truncations = 0
    http_errors = 0
    last_error = ""
    current_recipe = starting_recipe_dict()
    current_uri = STARTING_CODING_URI
    current_sha = "gguk2on-math-r16"
    incumbent_cache = IncumbentCanaryCache()
    swaps_attempted = 0
    swaps_accepted = 0
    swaps_rejected = 0
    swap_errors = 0
    swap_records: list[dict[str, Any]] = []
    block_best_path.write_text(best_code, encoding="utf-8")

    # Preserve `hf://...` URI string verbatim (never wrap in `Path()`).
    def _raw_swap(route: str, uri_str: str) -> dict[str, Any]:
        return _admin_post(admin_url, {"route": route, "uri": str(uri_str)})

    guarded_swap = make_arm_swap_guard("evolving", _raw_swap)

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
                inflight_cond.wait(timeout=1.0)

    def _resume_workers() -> None:
        pause_event.set()

    def _worker(wid: int) -> None:
        nonlocal best_code, best_score, best_t, last_improve_t, attempt_counter, top_archive
        nonlocal valid_subs, eval_failures, truncations, http_errors, last_error, inflight_count
        while not budget.expired() and not abort_event.is_set():
            if not pause_event.wait(timeout=1.0):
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
                    pick_seed, llm_seed = compute_attempt_seed(base_seed, my_idx)
                    pick_rng = random.Random(pick_seed)
                    cur_score, cur_code = select_archive_parent(top_archive, pick_rng, best_prob=0.70)
                    cur_err = last_error
                    cur_ledger = list(ledger_lines)
                up = build_opt_prompt(
                    task_name=task_name,
                    best_code=cur_code,
                    best_score=cur_score,
                    turn_idx=my_idx,
                    max_turns=None,
                    last_error=cur_err,
                    ledger_lines=cur_ledger,
                )
                msg, usage, fin, llm_s, http_err = call_openai_chat(
                    base_url=proxy_url,
                    model="role/coding",
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=up,
                    max_tokens=max_tokens,
                    tools=[SUBMIT_PY_TOOL],
                    temperature=0.65,
                    seed=llm_seed,
                    enable_thinking=enable_thinking,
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
                    append_jsonl(block_events_path, {
                        "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx,
                        "worker": wid, "adapter_sha": current_sha, "fin": fin, "llm_s": llm_s,
                        "ptok": ptok, "ctok": ctok, "http_error": http_err,
                    })
                    continue

                pargs, terr = extract_tool_args(msg, "submit_python_program")
                if terr or not pargs:
                    with state_lock:
                        recent_window.append({"truncated": is_trunc, "failed": True})
                        last_error = terr
                        ledger_lines.append(f"- #{my_idx}: tool error {terr[:50]}")
                    append_jsonl(block_events_path, {
                        "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx,
                        "worker": wid, "adapter_sha": current_sha, "fin": fin, "llm_s": llm_s,
                        "ptok": ptok, "ctok": ctok, "tool_error": terr,
                    })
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
                    append_jsonl(block_events_path, {
                        "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx,
                        "worker": wid, "adapter_sha": current_sha, "fin": fin, "llm_s": llm_s,
                        "ptok": ptok, "ctok": ctok, "duplicate": True,
                    })
                    continue

                sc, _metrics, eval_s, failed, eerr = eval_python_in_substrate(eval_src, code, atespace=atespace)
                t_eval = round(budget.elapsed_s, 3)
                nov = diff_novelty(cur_code, code)
                improved = False
                with state_lock:
                    valid_subs += 1
                    budget.eval_s += eval_s
                    if failed:
                        eval_failures += 1
                        last_error = eerr
                    else:
                        if sc > 0.0:
                            top_archive = update_top_archive(top_archive, sc, code, nsha, max_size=3)
                        if sc > best_score + 1e-9:
                            best_score = sc
                            best_code = code
                            best_t = t_eval
                            last_improve_t = t_eval
                            last_error = ""
                            improved = True
                            block_best_path.write_text(best_code, encoding="utf-8")
                    score_events.append((t_eval, best_score))
                    recent_window.append({"truncated": is_trunc, "failed": failed})
                    ledger_lines.append(f"- #{my_idx}: score={sc:.5f} fail={failed} best={improved} hyp={hyp[:55]}")
                append_jsonl(block_events_path, {
                    "t_s": t_eval, "block": block_id, "arm": arm, "attempt": my_idx,
                    "worker": wid, "adapter_sha": current_sha, "fin": fin, "llm_s": llm_s,
                    "eval_s": eval_s, "ptok": ptok, "ctok": ctok, "score": sc,
                    "best_score": best_score, "improved": improved, "failed": failed,
                    "diff_novelty": nov, "hypothesis": hyp, "error": eerr[:200],
                    "sha16": nsha[:16],
                })
                print(
                    f"  [{block_id} {arm[:7]} #{my_idx} t={t_eval:5.0f}s] score={sc:.5f} best={best_score:.5f} "
                    f"imp={improved} fail={failed} trunc={is_trunc} adp={current_sha[:8]}",
                    flush=True,
                )
            finally:
                with inflight_cond:
                    inflight_count -= 1
                    inflight_cond.notify_all()

    def _run_steward_tick(tick_idx: int, tick_s: float) -> None:
        nonlocal current_recipe, current_uri, current_sha
        nonlocal swaps_attempted, swaps_accepted, swaps_rejected, swap_errors
        live_stats = _live_window_stats()
        stats_used, tel_source = select_tick_window_stats(arm, live_stats, placebo_bank, placebo_source, tick_idx)
        panel_id = (pair_idx + tick_idx) % 6
        swaps_attempted += 1
        t_tick0 = time.monotonic()
        staging_repo = f"{staging_prefix}{run_id}-{block_id.lower()}-t{tick_idx}"
        staging_created = False
        _wait_workers_idle()
        try:
            t_prop = time.monotonic()
            cand_recipe, prov = propose_telemetry_guided_mutation(current_recipe, stats_used, tick_idx, bounds)
            prov["telemetry_source"] = tel_source
            budget.steward_proposal_s += round(time.monotonic() - t_prop, 3)

            inc_scores, inc_wall = measure_incumbent_panel_live(
                panel_id=panel_id,
                proxy_url=proxy_url,
                route_model="role/coding",
                adapter_sha=current_sha,
                incumbent_cache=incumbent_cache,
                max_tokens=canary_max_tokens,
                atespace=atespace,
                budget=budget,
            )

            def _mark_created(repo_id: str) -> None:
                created_staging_repos.add(repo_id)

            compile_s, upload_s, cand_sha = compile_and_upload_recipe(
                cand_recipe, staging_repo, on_repo_created=_mark_created
            )
            staging_created = staging_repo in created_staging_repos
            budget.steward_compile_s += compile_s + upload_s

            t_sw = time.monotonic()
            swap_res = guarded_swap("role/coding", f"hf://{staging_repo}")
            swap_s = round(time.monotonic() - t_sw, 3)
            budget.steward_swap_s += swap_s
            mid_models = _served_model_ids()

            outcome, chal_wall = run_canary_panel_live(
                panel_id=panel_id,
                proxy_url=proxy_url,
                route_model="role/coding",
                adapter_sha=cand_sha,
                incumbent_sha=current_sha,
                incumbent_cache=incumbent_cache,
                max_tokens=canary_max_tokens,
                atespace=atespace,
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
                incumbent_cache.put(panel_id, current_sha, [CanaryTaskScore(**d) for d in outcome.challenger_tasks])
                decision = "accepted"
                if prev_uri.startswith(f"hf://{staging_prefix}"):
                    prev_repo = prev_uri[len("hf://") :]
                    if prev_repo in created_staging_repos:
                        if safe_delete_hf_repo(prev_repo):
                            created_staging_repos.discard(prev_repo)
                        else:
                            print(f"  [{block_id} WARN] Failed to delete superseded staging repo {prev_repo}", flush=True)
            else:
                swaps_rejected += 1
                t_rb = time.monotonic()
                guarded_swap("role/coding", prev_uri)
                rb_s = round(time.monotonic() - t_rb, 3)
                budget.steward_rollback_s += rb_s
                if staging_created:
                    if safe_delete_hf_repo(staging_repo):
                        created_staging_repos.discard(staging_repo)
                    else:
                        print(f"  [{block_id} WARN] Failed to delete rejected staging repo {staging_repo}", flush=True)
                    staging_created = False
                decision = "rejected_rolled_back"

            rec = {
                "t_s": round(budget.elapsed_s, 2),
                "scheduled_s": tick_s,
                "tick_idx": tick_idx,
                "block_id": block_id,
                "pair_idx": pair_idx,
                "arm": arm,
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
                "served_after": _served_model_ids(),
                "swap_res": swap_res,
                "provenance": prov,
            }
            swap_records.append(rec)
            append_jsonl(block_swaps_path, rec)
            post_board_alert(
                BOARD_TELEMETRY_URL,
                f"[M4.2 {block_id} {arm} t={tick_idx}] {decision} ({outcome.reason}) "
                f"src={tel_source} panel={panel_id} {outcome.incumbent_total}->{outcome.challenger_total} "
                f"branch={prov['branch_taken']} tick={rec['total_tick_s']}s",
                tags=["telemetry", "m4-2-swap", arm],
            )
            print(
                f"  [{block_id} STEWARD t={tick_idx}] {decision} ({outcome.reason}) "
                f"src={tel_source} branch={prov['branch_taken']} wall={rec['total_tick_s']}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            swap_errors += 1
            print(f"  [{block_id} STEWARD t={tick_idx}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            rollback_ok = True
            rollback_err = ""
            try:
                _admin_post(admin_url, {"route": "role/coding", "uri": current_uri})
            except Exception as rb_exc:  # noqa: BLE001
                rollback_ok = False
                rollback_err = f"{type(rb_exc).__name__}: {rb_exc}"
            if not rollback_ok:
                abort_event.set()
                rec = {
                    "t_s": round(budget.elapsed_s, 2),
                    "tick_idx": tick_idx,
                    "arm": arm,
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
                if safe_delete_hf_repo(staging_repo):
                    created_staging_repos.discard(staging_repo)
                else:
                    print(f"  [{block_id} WARN] Failed to delete errored staging repo {staging_repo}", flush=True)
            rec = {
                "t_s": round(budget.elapsed_s, 2),
                "tick_idx": tick_idx,
                "arm": arm,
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

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futs = [pool.submit(_worker, i) for i in range(worker_count)]
        for tick_idx, tick_s in enumerate(cadence_s):
            while not budget.expired() and budget.elapsed_s < tick_s:
                time.sleep(min(2.0, max(0.1, tick_s - budget.elapsed_s)))
            if budget.expired():
                break
            _run_steward_tick(tick_idx, tick_s)
        for fut in futs:
            fut.result()

    rollback_ok, cleaned_repos, cleanup_errors, reset_err = finalize_block_repos(
        current_uri=current_uri,
        starting_uri=STARTING_CODING_URI,
        staging_prefix=staging_prefix,
        tracked_repos=created_staging_repos,
        reset_fn=lambda uri: _admin_post(admin_url, {"route": "role/coding", "uri": uri}),
    )
    if not rollback_ok:
        raise RuntimeError(
            f"Block {block_id} final route reset to {STARTING_CODING_URI} failed ({reset_err}); "
            f"retained active repo(s): {cleanup_errors}"
        )
    if cleanup_errors:
        print(f"[BLOCK {block_id} WARN] Staging repo cleanup errors: {cleanup_errors}", flush=True)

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
        "arm": arm,
        "pair_idx": pair_idx,
        "within_pair_pos": int(entry["within_pair_pos"]),
        "pair_order": str(entry["pair_order"]),
        "placebo_source": placebo_source,
        "pair_base_seed": base_seed,
        "task_name": task_name,
        "parent_score": parent_score,
        "best_score": best_score,
        "delta_vs_parent": round(best_score - parent_score, 6),
        "curve": curve,
        "attempts": attempt_counter,
        "valid_subs": valid_subs,
        "eval_failures": eval_failures,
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
        f"=== BLOCK {block_id} DONE | best={best_score:.5f} (Δ={best_score-parent_score:+.5f}) "
        f"AUC={curve['incumbent_score_auc']:.5f} subs={valid_subs} swaps={swaps_accepted}/{swaps_attempted} ===",
        flush=True,
    )
    return summary


def cmd_build_bank(args: argparse.Namespace) -> int:
    bank = extract_placebo_bank(Path(args.m3_campaign_dir))
    out_path = Path(args.out_json)
    raw = (json.dumps(bank, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"PLACEBO_BANK_READY path={out_path} sha256={sha}")
    for bid, ticks in sorted(bank["sources"].items()):
        parts = []
        for tk in ticks:
            ws = tk["window_stats"]
            if ws["truncation_rate"] >= 0.15:
                br = "trunc"
            elif ws["error_rate"] >= 0.35:
                br = "err"
            elif ws["stagnant"]:
                br = "stag"
            else:
                br = "hlth"
            parts.append(f"t{tk['tick_idx']}:{br}(e={ws['error_rate']:.2f},s={int(ws['stagnant'])})")
        print(f"  {bid}: " + " | ".join(parts))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    prereg_path = Path(args.prereg)
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    bank_path = Path(prereg["placebo_bank_path"])
    bank_bytes = bank_path.read_bytes()
    actual_bank_sha = hashlib.sha256(bank_bytes).hexdigest()
    assert actual_bank_sha == prereg["placebo_bank_sha256"], "placebo_telemetry_bank.json SHA mismatch!"
    placebo_bank = json.loads(bank_bytes.decode("utf-8"))

    task_name = str(prereg["task_name"])
    spec = TASK_SPECS[task_name]
    task_dir = Path(os.environ.get("WSP_TASK_DIR", str(HERE / "upstream" / "openevolve" / spec["rel_dir"])))
    init_code = (task_dir / "initial_program.py").read_text(encoding="utf-8")
    eval_src = (task_dir / "evaluator.py").read_text(encoding="utf-8")
    assert hashlib.sha256(init_code.encode("utf-8")).hexdigest() == prereg["initial_program_sha256"]
    assert hashlib.sha256(eval_src.encode("utf-8")).hexdigest() == prereg["evaluator_sha256"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = CampaignSession.open(
        out_dir=out_dir,
        config=prereg,
        repo_dir=getattr(args, "repo_dir", HERE.parent),
        model_revision=getattr(args, "model_revision", "unspecified"),
        image_digest=getattr(args, "image_digest", "unspecified"),
        seed=int(prereg.get("order_seed", ORDER_SEED)),
        allow_dirty=bool(getattr(args, "allow_dirty", False)),
    )
    parent_score = float(prereg["stock_baseline_score"])
    blocks = []
    for entry in prereg["schedule"]:
        rec = _run_single_block(
            entry=entry,
            task_name=task_name,
            init_code=init_code,
            eval_src=eval_src,
            parent_score=parent_score,
            prereg=prereg,
            placebo_bank=placebo_bank,
            out_dir=session.out_dir,
            proxy_url=args.proxy_url,
            admin_url=args.admin_url,
            atespace=args.atespace,
        )
        blocks.append(rec)

    session.write_json("campaign_raw_summary.json", {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_path": str(session.manifest_path.name),
        "prereg": prereg,
        "blocks": blocks,
    })
    print("[M4.2 CAMPAIGN COMPLETE] All 12 blocks finished.", flush=True)
    return 0


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    bb = sub.add_parser("build-bank")
    bb.add_argument("--m3-campaign-dir", default=os.environ.get("WSP_M3_CAMPAIGN_DIR", str(HERE / "campaign")))
    bb.add_argument("--out-json", default=str(HERE / "placebo_telemetry_bank.json"))

    rn = sub.add_parser("run")
    rn.add_argument("--prereg", required=True)
    rn.add_argument("--out-dir", required=True)
    rn.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    rn.add_argument("--admin-url", default="http://127.0.0.1:18081/admin/swap")
    rn.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    rn.add_argument("--repo-dir", default=str(HERE.parent))
    rn.add_argument("--model-revision", default="unspecified")
    rn.add_argument("--image-digest", default="unspecified")
    rn.add_argument("--allow-dirty", action="store_true")
    return p


if __name__ == "__main__":
    cli = build_cli()
    ns = cli.parse_args()
    if ns.cmd == "build-bank":
        raise SystemExit(cmd_build_bank(ns))
    if ns.cmd == "run":
        raise SystemExit(cmd_run(ns))
    raise SystemExit(2)
