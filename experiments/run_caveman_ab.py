#!/usr/bin/env python3
"""Track 3A: Single-variable Caveman CoT Compression A/B on `circle_packing` (n=26).

Fixed across both arms:
  - Model & adapter: Qwen/Qwen3-8B + static `hf://btdeviant/qwen3-8b-wsp-gguk2on-math-r16`
  - Decoding: enable_thinking=True, max_tokens=8192, temperature=0.65, worker_count=3
  - Budget: 1800s (30m) per block, N=3 matched pairs (6 blocks, independent fair-coin SV/VS)
  - Evaluator: unmodified upstream `circle_packing` in isolated `py-eval-v1` gVisor actor

Single manipulated variable:
  - Arm S (`standard`): unmodified `poh.SYSTEM_PROMPT`
  - Arm V (`caveman`):  `poh.SYSTEM_PROMPT` + `CAVEMAN_SUFFIX`
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import statistics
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
_WSP_EXP_DIR = os.environ.get("WSP_EXPERIMENTS_DIR", str(HERE))
for _p in (str(HERE), _WSP_EXP_DIR):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from campaign_core import CampaignSession  # noqa: E402

try:
    import m3_harness as mh
    import py_opt_harness as poh
except ImportError:
    mh = None  # type: ignore[assignment]
    poh = None  # type: ignore[assignment]

STANDARD_SYSTEM_PROMPT = (
    poh.SYSTEM_PROMPT
    if poh is not None
    else """You are an expert mathematical optimization & numerical Python engineer.
Improve the given Python program to maximize `combined_score` strictly inside the evaluator's exact constraints.

Call `submit_python_program` with a brief hypothesis and the COMPLETE self-contained Python source file."""
)

STOCK_BASELINE = 0.37182703
PAIR_BASE_SEEDS: tuple[int, ...] = (311000, 322000, 333000)
ORDER_SEED = 202612305
VOLATILE_PREREG_KEYS = {"frozen_at", "config_sha256", "git_sha"}


def canonical_config_sha256(cfg: dict[str, Any]) -> str:
    filtered = {k: v for k, v in cfg.items() if k not in VOLATILE_PREREG_KEYS}
    blob = json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_attempt_seed(base_seed: int, attempt_idx: int) -> tuple[int, int]:
    """Worker-independent deterministic RNG seeds derived strictly from (base_seed, attempt_idx)."""
    return (base_seed * 10000 + attempt_idx * 17, base_seed + attempt_idx * 31)


def _require_external_helpers() -> None:
    if mh is None or poh is None:
        raise RuntimeError(
            "run_caveman_ab.py requires external helper modules (m3_harness, py_opt_harness). "
            "Set WSP_EXPERIMENTS_DIR to the directory containing them (e.g., wsp-evolve/hack/experiments)."
        )

CAVEMAN_SUFFIX = (
    '\n\nTHINKING STYLE (MANDATORY): Keep internal reasoning ultra-terse ("caveman style"): '
    "<= 10 short bullet fragments, max ~150 reasoning tokens, zero filler prose or restated code. "
    "Pick one concrete algorithmic improvement and emit the submit_python_program tool call immediately."
)


def build_system_prompt(arm: str) -> str:
    if arm == "standard":
        return STANDARD_SYSTEM_PROMPT
    if arm == "caveman":
        return STANDARD_SYSTEM_PROMPT + CAVEMAN_SUFFIX
    raise ValueError(f"Unknown arm: {arm!r}")


def build_schedule(
    order_seed: int = ORDER_SEED,
    n_pairs: int = 3,
    pair_base_seeds: tuple[int, ...] = PAIR_BASE_SEEDS,
) -> list[dict[str, Any]]:
    if len(pair_base_seeds) != n_pairs:
        raise ValueError("pair_base_seeds length must equal n_pairs")
    rng = random.Random(order_seed)
    orders = [rng.choice(("SV", "VS")) for _ in range(n_pairs)]
    pair_order = list(range(n_pairs))
    rng.shuffle(pair_order)
    schedule: list[dict[str, Any]] = []
    for pair_idx in pair_order:
        pat = orders[pair_idx]
        seq = [("S", "standard"), ("V", "caveman")] if pat == "SV" else [("V", "caveman"), ("S", "standard")]
        for pos, (prefix, arm) in enumerate(seq):
            schedule.append({
                "block_id": f"{prefix}{pair_idx + 1}",
                "arm": arm,
                "pair_idx": pair_idx,
                "within_pair_pos": pos,
                "pair_order": pat,
                "base_seed": int(pair_base_seeds[pair_idx]),
            })
    return schedule


def exact_paired_sign_flip_p(diffs: list[float]) -> dict[str, Any]:
    n = len(diffs)
    if n == 0:
        return {"n": 0, "observed_mean": 0.0, "extreme_count": 0, "total_flips": 1, "exact_p": 1.0, "conservative_p_plus1": 1.0}
    obs_abs = abs(sum(diffs) / float(n))
    total = 1 << n
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(sum(s * d for s, d in zip(signs, diffs)) / float(n)) >= obs_abs - 1e-12:
            extreme += 1
    return {
        "n": n,
        "observed_mean": round(sum(diffs) / float(n), 6),
        "extreme_count": extreme,
        "total_flips": total,
        "exact_p": round(extreme / float(total), 6),
        "conservative_p_plus1": round((extreme + 1) / float(total + 1), 6),
    }


def summarize_block_events(
    events: list[dict[str, Any]],
    *,
    parent_score: float,
    wall_budget_s: float,
    threshold_score: float = 0.75,
) -> dict[str, Any]:
    ctoks = [int(e["ctok"]) for e in events if e.get("ctok") is not None and not e.get("http_error")]
    llm_ss = [float(e["llm_s"]) for e in events if e.get("llm_s") is not None and not e.get("http_error")]
    valid_events = [e for e in events if e.get("is_valid_sub")]
    truncations = sum(1 for e in events if e.get("fin") == "length")
    http_errors = sum(1 for e in events if e.get("http_error"))
    tool_errors = sum(1 for e in events if e.get("tool_error"))
    duplicates = sum(1 for e in events if e.get("duplicate"))
    eval_failures = sum(1 for e in valid_events if e.get("failed"))

    score_events: list[tuple[float, float]] = [(0.0, parent_score)]
    best_score = parent_score
    time_to_0_75: float | None = None
    for e in sorted(events, key=lambda x: float(x.get("t_s", 0.0))):
        if e.get("is_valid_sub") and not e.get("failed"):
            sc = float(e.get("score", 0.0))
            if sc > best_score + 1e-9:
                best_score = sc
            t_s = float(e.get("t_s", 0.0))
            score_events.append((t_s, best_score))
            if time_to_0_75 is None and best_score >= threshold_score:
                time_to_0_75 = round(t_s, 3)

    if mh is not None:
        curve = mh.compute_incumbent_curve_metrics(score_events, parent_score=parent_score, wall_budget_s=wall_budget_s)
    else:
        area = 0.0
        prev_t, prev_s = 0.0, parent_score
        for t_pt, s_pt in sorted(score_events):
            t_clamped = min(max(float(t_pt), prev_t), wall_budget_s)
            area += (t_clamped - prev_t) * max(0.0, prev_s - parent_score)
            prev_t = t_clamped
            prev_s = max(prev_s, float(s_pt))
        area += max(0.0, wall_budget_s - prev_t) * max(0.0, prev_s - parent_score)
        curve = {"incumbent_score_auc": area / max(1e-9, wall_budget_s)}
    return {
        "total_calls": len(events),
        "valid_subs": len(valid_events),
        "eval_failures": eval_failures,
        "truncations": truncations,
        "http_errors": http_errors,
        "tool_errors": tool_errors,
        "duplicates": duplicates,
        "best_score": round(best_score, 6),
        "score_gain": round(best_score - parent_score, 6),
        "median_ctok": round(float(statistics.median(ctoks)), 2) if ctoks else 0.0,
        "mean_ctok": round(float(statistics.mean(ctoks)), 2) if ctoks else 0.0,
        "median_llm_s": round(float(statistics.median(llm_ss)), 3) if llm_ss else 0.0,
        "mean_llm_s": round(float(statistics.mean(llm_ss)), 3) if llm_ss else 0.0,
        "total_ctok": sum(ctoks),
        "time_to_0_75": time_to_0_75,
        "auc_norm": round(float(curve.get("incumbent_score_auc") or 0.0), 6),
    }


def _run_block(
    *,
    entry: dict[str, Any],
    init_code: str,
    eval_src: str,
    parent_score: float,
    wall_budget_s: float,
    worker_count: int,
    max_tokens: int,
    temperature: float,
    proxy_url: str,
    admin_url: str,
    vllm_models_url: str,
    out_dir: Path,
    atespace: str,
    config_sha256: str = "",
) -> dict[str, Any]:
    _require_external_helpers()
    block_id = str(entry["block_id"])
    arm = str(entry["arm"])
    base_seed = int(entry["base_seed"])
    sys_prompt = build_system_prompt(arm)

    ev_path = out_dir / f"block_{block_id}_events.jsonl"
    best_path = out_dir / f"block_{block_id}_best.py"
    sum_path = out_dir / f"block_{block_id}_summary.json"
    if sum_path.exists():
        existing = json.loads(sum_path.read_text(encoding="utf-8"))
        prev_sha = str(existing.get("config_sha256") or "")
        if config_sha256 and prev_sha != config_sha256:
            raise RuntimeError(
                f"Refusing to resume {block_id}: config_sha256 mismatch "
                f"(summary={prev_sha!r}, expected={config_sha256!r})"
            )
        print(f"[CAVEMAN {block_id}] Already completed (hash verified) — skipping.", flush=True)
        return existing

    print(
        f"\n=== CAVEMAN BLOCK {block_id} | arm={arm} | pair={entry['pair_idx']} "
        f"(order={entry['pair_order']} pos={entry['within_pair_pos']}) | seed={base_seed} | budget={wall_budget_s:.0f}s ===",
        flush=True,
    )
    poh._admin_post(admin_url, {"route": "role/coding", "uri": poh.STARTING_CODING_URI})
    poh._admin_post(admin_url, {"route": "role/orch", "uri": poh.STARTING_ORCH_URI})
    models_data = poh._get_json(vllm_models_url, timeout=20.0).get("data") or []
    served = sorted(str(x.get("id")) for x in models_data)
    print(f"[CAVEMAN {block_id}] Reset OK; served={served}", flush=True)

    budget = mh.BudgetLedger(wall_budget_s=wall_budget_s)
    lock = threading.Lock()
    best_code = init_code
    best_score = parent_score
    init_nsha = poh.normalized_py_sha256(init_code)
    seen_norm = {init_nsha}
    top_archive: list[tuple[float, str, str]] = [(parent_score, init_code, init_nsha)]
    ledger_lines: deque[str] = deque(maxlen=12)
    events: list[dict[str, Any]] = []
    attempt_counter = 0
    last_error = ""
    best_path.write_text(best_code, encoding="utf-8")

    def _worker(wid: int) -> None:
        nonlocal best_code, best_score, attempt_counter, top_archive, last_error
        while not budget.expired():
            with lock:
                attempt_counter += 1
                my_idx = attempt_counter
                pick_seed, llm_seed = compute_attempt_seed(base_seed, my_idx)
                pick_rng = random.Random(pick_seed)
                cur_score, cur_code = poh.select_archive_parent(top_archive, pick_rng, best_prob=0.70)
                cur_err = last_error
                cur_ledger = list(ledger_lines)
            up = poh.build_opt_prompt(
                task_name="circle_packing",
                best_code=cur_code,
                best_score=cur_score,
                turn_idx=my_idx,
                max_turns=None,
                last_error=cur_err,
                ledger_lines=cur_ledger,
            )
            msg, usage, fin, llm_s, http_err = mh.call_openai_chat(
                base_url=proxy_url,
                model="role/coding",
                system_prompt=sys_prompt,
                user_prompt=up,
                max_tokens=max_tokens,
                tools=[poh.SUBMIT_PY_TOOL],
                temperature=temperature,
                seed=llm_seed,
                enable_thinking=True,
                timeout_s=240.0,
            )
            t_now = round(budget.elapsed_s, 3)
            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            if http_err:
                rec = {
                    "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx, "worker": wid,
                    "fin": fin, "llm_s": llm_s, "ptok": ptok, "ctok": ctok,
                    "is_valid_sub": False, "http_error": http_err,
                }
                with lock:
                    budget.generation_s += llm_s
                    budget.prompt_tokens += ptok
                    budget.completion_tokens += ctok
                    last_error = http_err
                    events.append(rec)
                mh.append_jsonl(ev_path, rec)
                continue

            pargs, terr = mh.extract_tool_args(msg, "submit_python_program")
            if terr or not pargs:
                rec = {
                    "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx, "worker": wid,
                    "fin": fin, "llm_s": llm_s, "ptok": ptok, "ctok": ctok,
                    "is_valid_sub": False, "tool_error": terr,
                }
                with lock:
                    budget.generation_s += llm_s
                    budget.prompt_tokens += ptok
                    budget.completion_tokens += ctok
                    last_error = terr
                    ledger_lines.append(f"- #{my_idx}: tool error {terr[:50]}")
                    events.append(rec)
                mh.append_jsonl(ev_path, rec)
                print(
                    f"  [{block_id} {arm[:7]} #{my_idx} t={t_now:5.0f}s] TOOL_ERR ctok={ctok} llm_s={llm_s:.1f} fin={fin}",
                    flush=True,
                )
                continue

            code = str(pargs.get("code") or "")
            hyp = str(pargs.get("hypothesis") or "")[:200]
            nsha = poh.normalized_py_sha256(code)
            with lock:
                is_dup = (not code.strip()) or (nsha in seen_norm)
                if not is_dup:
                    seen_norm.add(nsha)
            if is_dup:
                rec = {
                    "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx, "worker": wid,
                    "fin": fin, "llm_s": llm_s, "ptok": ptok, "ctok": ctok,
                    "is_valid_sub": False, "duplicate": True,
                }
                with lock:
                    budget.generation_s += llm_s
                    budget.prompt_tokens += ptok
                    budget.completion_tokens += ctok
                    ledger_lines.append(f"- #{my_idx}: skipped duplicate/empty")
                    events.append(rec)
                mh.append_jsonl(ev_path, rec)
                continue

            sc, _metrics, eval_s, failed, eerr = poh.eval_python_in_substrate(eval_src, code, atespace=atespace)
            t_eval = round(budget.elapsed_s, 3)
            improved = False
            with lock:
                budget.generation_s += llm_s
                budget.eval_s += eval_s
                budget.prompt_tokens += ptok
                budget.completion_tokens += ctok
                if failed:
                    last_error = eerr
                else:
                    if sc > 0.0:
                        top_archive = poh.update_top_archive(top_archive, sc, code, nsha, max_size=3)
                    if sc > best_score + 1e-9:
                        best_score = sc
                        best_code = code
                        last_error = ""
                        improved = True
                        best_path.write_text(best_code, encoding="utf-8")
                ledger_lines.append(f"- #{my_idx}: score={sc:.5f} fail={failed} best={improved} hyp={hyp[:55]}")
                rec = {
                    "t_s": t_eval, "block": block_id, "arm": arm, "attempt": my_idx, "worker": wid,
                    "fin": fin, "llm_s": llm_s, "eval_s": eval_s, "ptok": ptok, "ctok": ctok,
                    "is_valid_sub": True, "score": sc, "best_score": best_score,
                    "improved": improved, "failed": failed, "hypothesis": hyp,
                    "error": eerr[:200], "sha16": nsha[:16],
                }
                events.append(rec)
            mh.append_jsonl(ev_path, rec)
            print(
                f"  [{block_id} {arm[:7]} #{my_idx} t={t_eval:5.0f}s] score={sc:.5f} best={best_score:.5f} "
                f"ctok={ctok} llm_s={llm_s:.1f} imp={improved} fail={failed} fin={fin}",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=worker_count) as ex:
        futs = [ex.submit(_worker, wid) for wid in range(worker_count)]
        for f in futs:
            f.result()

    stats = summarize_block_events(events, parent_score=parent_score, wall_budget_s=wall_budget_s)
    summary = {
        **entry,
        "config_sha256": config_sha256,
        "parent_score": parent_score,
        "wall_budget_s": wall_budget_s,
        "elapsed_s": round(budget.elapsed_s, 3),
        "generation_s": round(budget.generation_s, 3),
        "eval_s": round(budget.eval_s, 3),
        "prompt_tokens": budget.prompt_tokens,
        "completion_tokens": budget.completion_tokens,
        "served_models": served,
        **stats,
    }
    mh.atomic_write_json(sum_path, summary)
    print(
        f"=== CAVEMAN {block_id} ({arm}) DONE | best={summary['best_score']:.5f} "
        f"AUC={summary['auc_norm']:.5f} subs={summary['valid_subs']} "
        f"med_ctok={summary['median_ctok']:.0f} med_llm_s={summary['median_llm_s']:.1f}s "
        f"trunc={summary['truncations']} ===",
        flush=True,
    )
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--proxy-url", required=True)
    p.add_argument("--admin-url", required=True)
    p.add_argument("--vllm-models-url", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    p.add_argument("--n-pairs", type=int, default=3)
    p.add_argument("--block-wall-s", type=float, default=1800.0)
    p.add_argument("--worker-count", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.65)
    p.add_argument("--order-seed", type=int, default=ORDER_SEED)
    p.add_argument("--repo-dir", default=str(HERE.parent))
    p.add_argument("--model-revision", default="unspecified")
    p.add_argument("--image-digest", default="unspecified")
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args()

    _require_external_helpers()
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_dir = Path(os.environ.get("EVOSWARM_TASK_DIR", str(HERE / "circle_packing")))
    init_code = (task_dir / "initial_program.py").read_text(encoding="utf-8")
    eval_src = (task_dir / "evaluator.py").read_text(encoding="utf-8")

    init_sha = hashlib.sha256(init_code.encode("utf-8")).hexdigest()
    eval_sha = hashlib.sha256(eval_src.encode("utf-8")).hexdigest()
    std_prompt_sha = hashlib.sha256(build_system_prompt("standard").encode("utf-8")).hexdigest()
    schedule = build_schedule(order_seed=args.order_seed, n_pairs=args.n_pairs, pair_base_seeds=PAIR_BASE_SEEDS[: args.n_pairs])
    prereg = {
        "schema": "wsp-caveman-cot-ab/v1",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_name": "circle_packing",
        "initial_program_sha256": init_sha,
        "evaluator_sha256": eval_sha,
        "standard_prompt_sha256": std_prompt_sha,
        "stock_baseline_score": STOCK_BASELINE,
        "adapter_uri": poh.STARTING_CODING_URI,
        "enable_thinking": True,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "worker_count": args.worker_count,
        "block_wall_s": args.block_wall_s,
        "order_seed": args.order_seed,
        "caveman_suffix": CAVEMAN_SUFFIX,
        "schedule": schedule,
    }
    cfg_sha = canonical_config_sha256(prereg)
    prereg["config_sha256"] = cfg_sha
    session = CampaignSession.open(
        out_dir=out_dir,
        config=prereg,
        repo_dir=args.repo_dir,
        model_revision=args.model_revision,
        image_digest=args.image_digest,
        seed=int(args.order_seed),
        wall_budget_s=float(args.block_wall_s),
        allow_dirty=bool(args.allow_dirty),
    )
    prereg_path = session.path("prereg_caveman.json")
    if prereg_path.exists():
        existing = json.loads(prereg_path.read_text(encoding="utf-8"))
        recomp_sha = canonical_config_sha256(existing)
        prev_sha = str(existing.get("config_sha256") or "")
        if prev_sha and prev_sha != recomp_sha:
            raise RuntimeError(f"Stored prereg config_sha256 invalid in {prereg_path}: {prev_sha} != {recomp_sha}")
        if recomp_sha != cfg_sha:
            raise RuntimeError(f"Refusing to overwrite {prereg_path}: config_sha256 {recomp_sha} != {cfg_sha}")
    else:
        session.write_json("prereg_caveman.json", prereg)
    print(f"[CAVEMAN A/B] config_sha256={cfg_sha} schedule={[(e['block_id'], e['pair_order'], e['base_seed']) for e in schedule]}", flush=True)

    summaries = []
    for entry in schedule:
        s = _run_block(
            entry=entry,
            init_code=init_code,
            eval_src=eval_src,
            parent_score=STOCK_BASELINE,
            wall_budget_s=args.block_wall_s,
            worker_count=args.worker_count,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            proxy_url=args.proxy_url,
            admin_url=args.admin_url,
            vllm_models_url=args.vllm_models_url,
            out_dir=out_dir,
            atespace=args.atespace,
            config_sha256=cfg_sha,
        )
        summaries.append(s)

    by_pair: dict[int, dict[str, dict[str, Any]]] = {}
    for s in summaries:
        by_pair.setdefault(int(s["pair_idx"]), {})[str(s["arm"])] = s
    pairs = []
    for pid in sorted(by_pair):
        p_s = by_pair[pid]["standard"]
        p_v = by_pair[pid]["caveman"]
        pairs.append({
            "pair_idx": pid,
            "order": p_s["pair_order"],
            "S_best": p_s["best_score"],
            "V_best": p_v["best_score"],
            "d_best_V_minus_S": round(p_v["best_score"] - p_s["best_score"], 6),
            "S_med_ctok": p_s["median_ctok"],
            "V_med_ctok": p_v["median_ctok"],
            "d_med_ctok": round(p_v["median_ctok"] - p_s["median_ctok"], 2),
            "S_valid_subs": p_s["valid_subs"],
            "V_valid_subs": p_v["valid_subs"],
            "d_valid_subs": p_v["valid_subs"] - p_s["valid_subs"],
            "d_auc_norm": round(p_v["auc_norm"] - p_s["auc_norm"], 6),
        })
    mh.atomic_write_json(out_dir / "campaign_summary.json", {
        "pairs": pairs,
        "best_sign_flip": exact_paired_sign_flip_p([x["d_best_V_minus_S"] for x in pairs]),
        "ctok_sign_flip": exact_paired_sign_flip_p([x["d_med_ctok"] for x in pairs]),
        "subs_sign_flip": exact_paired_sign_flip_p([float(x["d_valid_subs"]) for x in pairs]),
    })
    print("[CAVEMAN A/B DONE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
