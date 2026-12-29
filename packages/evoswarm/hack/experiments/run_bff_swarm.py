#!/usr/bin/env python3
"""Track 2: Parallel C99 `binary_fuse_filter` Optimization Swarm (Interleaved Paired Profiling).

Runs against any OpenAI-compatible inference endpoint (configurable concurrency).
OR any other OpenAI-compatible model endpoint (e.g. `muse-glimmer-1-5-30b` head-to-head!).

Key upgrade over M3 Stage-2 pilot:
  1. Systems solver model via OpenAI-compatible chat completions API.
  2. **Interleaved side-by-side paired profiling** inside ONE `c-sandbox-v1` `exec_raw` call:
     runs `p0, c0, c1, p1, p2, c2` back-to-back in the exact same actor and computes
     `median_ratio = median([c0/p0, c1/p1, c2/p2])`, killing gVisor ±10% cross-actor jitter!
  3. Immediate official `binary-fuse-eval-v1` `train` grading whenever a candidate passes full
     `M4_READY_FOR_JUDGE` (`ASan/UBSan/LSan` + `./query`) AND beats current best by >= 3%.
  4. Top-4 diverse verified archive (`70%` #1 best, `30%` distinct #2..#4 parent).
"""
from __future__ import annotations

import argparse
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

HERE = Path(__file__).resolve().parent
REPO_SRC = HERE.parent.parent / "src"
HELPER_DIR = os.environ.get("EVOSWARM_BFF_HELPER_DIR", "")
PROBES_DIR = Path(HELPER_DIR) if HELPER_DIR else HERE
BFF_REPO = Path(os.environ.get("EVOSWARM_BFF_REPO", str(HERE / "binary_fuse_filter" / "repo")))

for _p in (str(HERE), str(REPO_SRC), *([HELPER_DIR] if HELPER_DIR else [])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

def evaluate_two_pass_promotion(
    first_res: Any,
    confirm_res: Any,
    current_best: float,
    min_gain: float = 0.05,
) -> tuple[bool, float | None, str]:
    """Require BOTH initial and confirmation official grades to pass before promoting."""
    if getattr(first_res, "eval_failed", True) or not getattr(first_res, "correctness_passed", False):
        return False, None, "first_eval_failed"
    s1 = getattr(first_res, "raw_score", None)
    if s1 is None:
        return False, None, "first_score_missing"
    if confirm_res is None:
        return False, None, "confirm_missing"
    if getattr(confirm_res, "eval_failed", True) or not getattr(confirm_res, "correctness_passed", False):
        return False, None, "confirm_eval_failed"
    s2 = getattr(confirm_res, "raw_score", None)
    if s2 is None:
        return False, None, "confirm_score_missing"
    mean_score = 0.5 * (float(s1) + float(s2))
    if mean_score > current_best + min_gain:
        return True, mean_score, "promoted"
    return False, mean_score, "insufficient_gain"


def summarize_two_pass_outcome(
    first_res: Any,
    confirm_res: Any,
    current_best: float,
    min_gain: float = 0.05,
) -> tuple[bool, float | None, str, bool, dict[str, Any] | None]:
    """Safe confirmation serialization + promotion + archive eligibility/ranking policy.

    Returns (promoted, archive_rank_score, reason, archive_eligible, confirm_dict).
    """
    confirm_dict: dict[str, Any] | None = None
    if confirm_res is not None:
        confirm_dict = {
            "raw_score": getattr(confirm_res, "raw_score", None),
            "correctness_passed": getattr(confirm_res, "correctness_passed", False),
            "eval_failed": getattr(confirm_res, "eval_failed", True),
        }
    promoted, mean_score, reason = evaluate_two_pass_promotion(
        first_res, confirm_res, current_best, min_gain=min_gain
    )
    archive_eligible = reason in ("promoted", "insufficient_gain")
    rank_score = mean_score if archive_eligible else None
    return promoted, rank_score, reason, archive_eligible, confirm_dict


def _require_bff_helpers() -> None:
    if CSandboxSession is None:
        raise RuntimeError(
            "run_bff_swarm.py requires external helper modules (m3_harness, sandbox_client, section_patcher) "
            "plus micro_test.c / micro_profile.c. Set EVOSWARM_BFF_HELPER_DIR to the directory containing them."
        )
    for req in ("micro_test.c", "micro_profile.c"):
        if not (PROBES_DIR / req).is_file():
            raise RuntimeError(f"Missing required C probe {PROBES_DIR / req}; set EVOSWARM_BFF_HELPER_DIR.")
    if not (BFF_REPO / "include" / "xorfilter.h").is_file():
        raise RuntimeError(f"Missing {BFF_REPO / 'include' / 'xorfilter.h'}; set EVOSWARM_BFF_REPO.")


try:
    from m3_harness import (
        append_jsonl,
        atomic_write_json,
        call_openai_chat,
        extract_tool_args,
        parse_local_profile,
    )
    from sandbox_client import CSandboxSession
    from section_patcher import (
        SUBMIT_PATCH_TOOL,
        apply_partial_patch,
        load_parent_header,
        normalized_code_sha256,
        sha256_text,
    )
except ImportError:
    append_jsonl = atomic_write_json = call_openai_chat = extract_tool_args = parse_local_profile = None  # type: ignore[assignment]
    CSandboxSession = SUBMIT_PATCH_TOOL = apply_partial_patch = load_parent_header = normalized_code_sha256 = sha256_text = None  # type: ignore[assignment]

BFF_SYSTEM_PROMPT = """You are a principal C99 systems performance engineer optimizing Graf & Lemire's static 3-wise Binary Fuse Filter (`binary_fuse8_populate` and `binary_fuse16_populate`).

Goal: maximize the FrontierCS-2 composite score (pushing `build_ns` sharply lower — from ~40.5 toward 50.0+ reference speed — while keeping `lookup_ns` fast and `resident_bytes` unchanged).

High-leverage structural optimizations (don't just tweak hash constants!):
1. **Eliminate or flatten scratch structures:** Replace linked lists/hash tables/per-key dynamic allocations with flat contiguous arrays (`uint8_t *t2count`, `uint64_t *t2hash`, `uint32_t *alone` stack, compact reverse-order stack).
2. **Cut allocation & zeroing cost:** Fewer `malloc`/`calloc`/`free` calls (or single arena slab split with pointer offsets, zeroing only `t2count` — NOT `t2hash` when `t2count` tracks XOR!).
3. **Cache locality & branchless peeling:** XOR-based peeling (store `t2hash[h] ^= hash` and `t2count[h]++`; decrement during peeling so degree-1 slots push directly to `alone` queue with zero bucket scans!).
4. **Compact integer widths:** Use `uint8_t` for counts (or `uint8_t t2count` + `uint64_t t2hash` XOR pair — standard Graf-Lemire trick cuts working-set memory & page faults dramatically!), avoid redundant 64-bit divisions (use fast `fastrange` / multiply-shift `(uint32_t)(((__uint128_t)h * segment_length) >> 64)` or 64-bit high-mul).
5. **Fast reverse assignment:** Store `(hash, index)` or reconstruct hashes via `binary_fuse{8,16}_hash` / `binary_fuse_murmur64` directly with a compact `reverse_order` + `reverse_h` array, avoiding re-scanning keys.
6. **Batch/cache-friendly passes:** Compute the 3 segment slots `h0, h1, h2` once; keep `binary_fuse8` and `binary_fuse16` equally fast!

Strict contract:
- Call `submit_filter_patch` with a surgical or full replacement of `helpers8`, `binary_fuse8_populate`, `helpers16`, `binary_fuse16_populate`.
- Do NOT write `#define`, `#undef`, `#include`, `#pragma`, or stdio calls.
- Caller ALREADY called `binary_fuse{8,16}_allocate(size, filter)`. Never call `allocate` inside `populate`.
- Use ONLY `malloc`, `calloc`, `realloc`, `free`. Free ALL temporary buffers on every return path (zero leaks, zero mutable globals).
- Must pass strict C99 `-Wall -Wextra -Wshadow -Wcast-qual -Wconversion -Wsign-conversion` + ASan/UBSan/LSan AND `-O3 -fno-lto -DNDEBUG` + `./query`.
- Note: `resident_bytes` is measured AFTER `populate` returns; shrinking freed scratch speeds up `build_ns` via L1/L2/L3 cache locality and fewer page faults."""


def run_paired_profile(
    sb: CSandboxSession,
    *,
    parent_header: str,
    cand_header: str,
    xor_header: str,
    micro_profile_c: str,
) -> dict[str, Any]:
    """Compile parent & candidate separately and run 3 interleaved pairs inside ONE sandbox."""
    files = {
        "inc_parent/binaryfusefilter.h": parent_header,
        "inc_parent/xorfilter.h": xor_header,
        "inc_cand/binaryfusefilter.h": cand_header,
        "inc_cand/xorfilter.h": xor_header,
        "micro_profile.c": micro_profile_c,
    }
    steps = [
        {"name": "cc_p", "argv": ["cc", "-std=c99", "-O3", "-fno-lto", "-DNDEBUG", "-Iinc_parent", "micro_profile.c", "-lm", "-o", "prof_p"], "timeout_s": 25, "cpu_s": 20, "memory_bytes": None},
        {"name": "cc_c", "argv": ["cc", "-std=c99", "-O3", "-fno-lto", "-DNDEBUG", "-Iinc_cand", "micro_profile.c", "-lm", "-o", "prof_c"], "timeout_s": 25, "cpu_s": 20, "memory_bytes": None},
        # Interleaved ABBAAB order cancels drift / thermal ramp
        {"name": "p0", "argv": ["./prof_p"], "timeout_s": 20, "cpu_s": 15, "memory_bytes": None},
        {"name": "c0", "argv": ["./prof_c"], "timeout_s": 20, "cpu_s": 15, "memory_bytes": None},
        {"name": "c1", "argv": ["./prof_c"], "timeout_s": 20, "cpu_s": 15, "memory_bytes": None},
        {"name": "p1", "argv": ["./prof_p"], "timeout_s": 20, "cpu_s": 15, "memory_bytes": None},
        {"name": "p2", "argv": ["./prof_p"], "timeout_s": 20, "cpu_s": 15, "memory_bytes": None},
        {"name": "c2", "argv": ["./prof_c"], "timeout_s": 20, "cpu_s": 15, "memory_bytes": None},
    ]
    resp = sb.exec_raw(files, steps, stop_on_fail=True, timeout=120.0)
    by_name = {r["name"]: r for r in resp.get("results", [])}
    ratios = []
    p_vals = []
    c_vals = []
    for k in range(3):
        rp = by_name.get(f"p{k}", {})
        rc = by_name.get(f"c{k}", {})
        if rp.get("returncode") != 0 or rc.get("returncode") != 0:
            err = (rp.get("stderr") or rc.get("stderr") or "paired_profile_failed")[:300]
            return {"ok": False, "error": err, "median_ratio": 1.0}
        pp = parse_local_profile(rp.get("stdout", ""))
        cp = parse_local_profile(rc.get("stdout", ""))
        if pp is None or cp is None:
            return {"ok": False, "error": "parse_failed", "median_ratio": 1.0}
        p_vals.append(pp.combined_build_ns)
        c_vals.append(cp.combined_build_ns)
        ratios.append(cp.combined_build_ns / max(1.0, pp.combined_build_ns))
    return {
        "ok": True,
        "parent_build_ns": round(statistics.median(p_vals), 1),
        "cand_build_ns": round(statistics.median(c_vals), 1),
        "pair_ratios": [round(r, 4) for r in ratios],
        "median_ratio": round(statistics.median(ratios), 4),
    }


def cmd_calibrate(args: argparse.Namespace) -> int:
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    parent_text, _ = load_parent_header(args.parent_header)
    xor_header = (BFF_REPO / "include" / "xorfilter.h").read_text(encoding="utf-8")
    micro_profile_c = (PROBES_DIR / "micro_profile.c").read_text(encoding="utf-8")
    with CSandboxSession(name_prefix="bff-pcal", atespace=args.atespace, template="c-sandbox-v1") as sb:
        res = run_paired_profile(
            sb,
            parent_header=parent_text,
            cand_header=parent_text,
            xor_header=xor_header,
            micro_profile_c=micro_profile_c,
        )
    print("PAIRED_CALIBRATION:", json.dumps(res))
    ok = bool(res.get("ok")) and (0.95 <= float(res["median_ratio"]) <= 1.05)
    return 0 if ok else 1


def cmd_swarm(args: argparse.Namespace) -> int:
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "events.jsonl"
    summary_path = out_dir / "swarm_summary.json"
    best_official_path = out_dir / "best_official.h"
    best_local_path = out_dir / "best_local.h"

    parent_text, parent_sections = load_parent_header(args.parent_header)
    parent_sha = sha256_text(parent_text)
    xor_header = (BFF_REPO / "include" / "xorfilter.h").read_text(encoding="utf-8")
    micro_test_c = (PROBES_DIR / "micro_test.c").read_text(encoding="utf-8")
    micro_profile_c = (PROBES_DIR / "micro_profile.c").read_text(encoding="utf-8")
    query_c = (BFF_REPO / "benchmarks" / "query.c").read_text(encoding="utf-8")

    from evoswarm.evaluators.binary_fuse import BinaryFuseEvaluator

    evaluator = BinaryFuseEvaluator(
        atespace=args.atespace,
        template="binary-fuse-eval-v1",
        split="train",
        include_raw=False,
        max_workers=1,
        timeout_s=300.0,
        run_id=f"bff-{args.tag}",
    )

    state_lock = threading.Lock()
    t0 = time.monotonic()
    wall_s = float(args.wall_s)

    best_official_score = float(args.parent_official_score)
    best_official_header = parent_text
    best_official_sha = parent_sha
    best_official_path.write_text(parent_text, encoding="utf-8")
    best_local_path.write_text(parent_text, encoding="utf-8")

    # Archive entries: (rank_score, header_text, sections, sha, norm_sha, official_score_or_None)
    init_nsha = normalized_code_sha256(parent_text)
    seen_norm = {init_nsha}
    archive: list[tuple[float, str, Any, str, str, float | None]] = [
        (best_official_score, parent_text, parent_sections, parent_sha, init_nsha, best_official_score)
    ]
    recent_notes: deque[str] = deque(maxlen=12)
    counters = {
        "attempts": 0,
        "valid_patches": 0,
        "m4_passes": 0,
        "paired_wins": 0,
        "official_evals": 0,
        "official_wins": 0,
        "truncations": 0,
        "http_errors": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    official_history: list[dict[str, Any]] = []

    def _build_prompt(sections: Any, sha: str, turn_idx: int, last_ms: str, last_err: str, notes: list[str]) -> str:
        parts = [
            f"Attempt #{turn_idx} | Parent sha16={sha[:16]} | Current best official train score: {best_official_score:.4f} (reference=50.0)",
            "\n### Editable Sections of Current Parent Header",
        ]
        if sections.helpers8:
            parts.append(f"#### `helpers8`\n```c\n{sections.helpers8}\n```")
        parts.append(f"#### `binary_fuse8_populate`\n```c\n{sections.pop8}\n```")
        if sections.helpers16:
            parts.append(f"#### `helpers16`\n```c\n{sections.helpers16}\n```")
        parts.append(f"#### `binary_fuse16_populate`\n```c\n{sections.pop16}\n```")
        if last_ms or last_err:
            parts.append(f"\nLAST ATTEMPT: {last_ms}\n{last_err[:1000]}")
        if notes:
            parts.append("\nRECENT SWARM OUTCOMES:")
            parts.extend(notes[-8:])
        parts.append(
            "\nPropose ONE high-impact structural C99 optimization (or fix the failure) via `submit_filter_patch`. "
            "Prioritize faster `build_ns` (XOR-peeling flat arrays, `uint8_t t2count`, fewer allocations, branchless high-mul indexing) "
            "across BOTH 8-bit and 16-bit filters."
        )
        return "\n".join(parts)

    def _worker(wid: int) -> None:
        nonlocal best_official_score, best_official_header, best_official_sha
        last_ms = ""
        last_err = ""
        with CSandboxSession(name_prefix=f"bff-{args.tag[:6]}-w{wid}", atespace=args.atespace, template="c-sandbox-v1") as sb:
            while (time.monotonic() - t0) < wall_s:
                with state_lock:
                    counters["attempts"] += 1
                    my_idx = counters["attempts"]
                    rng = random.Random(args.seed * 1000 + my_idx * 19 + wid)
                    if len(archive) <= 1 or rng.random() < 0.70:
                        _cur_rank, cur_hdr, cur_sec, cur_sha, _, _cur_off = archive[0]
                    else:
                        _cur_rank, cur_hdr, cur_sec, cur_sha, _, _cur_off = archive[rng.randrange(1, len(archive))]
                    notes_snap = list(recent_notes)

                up = _build_prompt(cur_sec, cur_sha, my_idx, last_ms, last_err, notes_snap)
                msg, usage, fin, llm_s, http_err = call_openai_chat(
                    base_url=args.base_url,
                    model=args.model,
                    system_prompt=BFF_SYSTEM_PROMPT,
                    user_prompt=up,
                    max_tokens=args.max_tokens,
                    tools=[SUBMIT_PATCH_TOOL],
                    temperature=args.temperature,
                    seed=args.seed + my_idx * 37 + wid,
                    enable_thinking=args.enable_thinking,
                    timeout_s=240.0,
                )
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                t_now = round(time.monotonic() - t0, 1)
                with state_lock:
                    counters["prompt_tokens"] += ptok
                    counters["completion_tokens"] += ctok
                    if fin == "length":
                        counters["truncations"] += 1
                    if http_err:
                        counters["http_errors"] += 1

                if http_err:
                    last_ms, last_err = "HTTP_ERROR", http_err
                    append_jsonl(events_path, {"t_s": t_now, "w": wid, "idx": my_idx, "http_error": http_err, "llm_s": llm_s})
                    continue

                pargs, terr = extract_tool_args(msg, "submit_filter_patch")
                if terr or pargs is None:
                    last_ms, last_err = "TOOL_ERROR", terr
                    append_jsonl(events_path, {"t_s": t_now, "w": wid, "idx": my_idx, "fin": fin, "tool_error": terr, "llm_s": llm_s})
                    continue

                pr = apply_partial_patch(cur_hdr, pargs, expected_parent_sha256=cur_sha)
                if not pr.ok or pr.header_text is None or pr.sections is None:
                    last_ms, last_err = "PATCH_REJECTED", pr.error
                    append_jsonl(events_path, {"t_s": t_now, "w": wid, "idx": my_idx, "patch_error": pr.error, "llm_s": llm_s})
                    continue

                nsha = normalized_code_sha256(pr.header_text)
                with state_lock:
                    if nsha in seen_norm:
                        last_ms, last_err = "DUPLICATE", "identical normalized AST/code already tried"
                        continue
                    seen_norm.add(nsha)
                    counters["valid_patches"] += 1

                sr = sb.run_staircase(
                    binary_fuse_header=pr.header_text,
                    xor_header=xor_header,
                    micro_test_c=micro_test_c,
                    query_c=query_c,
                )
                last_ms = sr.milestone_name
                last_err = sr.first_error
                rec: dict[str, Any] = {
                    "t_s": round(time.monotonic() - t0, 1),
                    "w": wid,
                    "idx": my_idx,
                    "parent_sha": cur_sha[:12],
                    "cand_sha": pr.header_sha256[:12],
                    "milestone": sr.milestone_name,
                    "rank": sr.milestone_rank,
                    "hypothesis": pr.hypothesis[:180],
                    "llm_s": llm_s,
                    "sandbox_s": sr.wall_s,
                    "ptok": ptok,
                    "ctok": ctok,
                    "fin": fin,
                }

                if sr.milestone_rank >= 7:
                    with state_lock:
                        counters["m4_passes"] += 1
                    # Interleaved side-by-side paired timing against CURRENT best official header!
                    with state_lock:
                        cmp_hdr = best_official_header
                    pp = run_paired_profile(
                        sb,
                        parent_header=cmp_hdr,
                        cand_header=pr.header_text,
                        xor_header=xor_header,
                        micro_profile_c=micro_profile_c,
                    )
                    rec["paired"] = pp
                    ratio = float(pp.get("median_ratio", 1.0)) if pp.get("ok") else 1.0
                    # Promote to official judge if paired speedup >= 3% (ratio <= 0.97)
                    if pp.get("ok") and ratio <= 0.97:
                        with state_lock:
                            counters["paired_wins"] += 1
                            counters["official_evals"] += 1
                        off = evaluator.evaluate_files(
                            files={"binaryfusefilter.h": pr.header_text, "xorfilter.h": xor_header},
                            candidate_id=f"{args.tag}-{my_idx}",
                        )
                        rec["official"] = {
                            "raw_score": off.raw_score,
                            "correctness_passed": off.correctness_passed,
                            "eval_failed": off.eval_failed,
                            "wall_s": off.wall_s,
                            "error": off.error,
                        }
                        if (not off.eval_failed) and off.correctness_passed:
                            est_rank = float(off.raw_score)
                            is_new_best = False
                            archive_eligible = True
                            with state_lock:
                                if est_rank > best_official_score + 0.05:
                                    # Confirm once more against current best official on fresh official eval
                                    off2 = evaluator.evaluate_files(
                                        files={"binaryfusefilter.h": pr.header_text, "xorfilter.h": xor_header},
                                        candidate_id=f"{args.tag}-{my_idx}-cf",
                                    )
                                    promoted, med_sc, promo_reason, archive_eligible, confirm_dict = summarize_two_pass_outcome(
                                        off, off2, best_official_score, min_gain=0.05
                                    )
                                    if confirm_dict is not None:
                                        rec["official_confirm"] = confirm_dict
                                    rec["promotion_reason"] = promo_reason
                                    if archive_eligible and med_sc is not None:
                                        est_rank = med_sc
                                    if promoted and med_sc is not None:
                                        best_official_score = med_sc
                                        best_official_header = pr.header_text
                                        best_official_sha = pr.header_sha256
                                        best_official_path.write_text(pr.header_text, encoding="utf-8")
                                        best_local_path.write_text(pr.header_text, encoding="utf-8")
                                        counters["official_wins"] += 1
                                        is_new_best = True
                                official_history.append({"t_s": rec["t_s"], "idx": my_idx, "score": off.raw_score, "ratio": ratio, "new_best": is_new_best, "archive_eligible": archive_eligible, "hyp": pr.hypothesis[:120]})
                                if archive_eligible:
                                    archive.append((est_rank, pr.header_text, pr.sections, pr.header_sha256, nsha, est_rank))
                                    archive.sort(key=lambda x: x[0], reverse=True)
                                    del archive[4:]
                                    recent_notes.append(f"- #{my_idx}: OFFICIAL={off.raw_score:.3f} ratio={ratio:.3f} new_best={is_new_best} hyp={pr.hypothesis[:55]}")
                                    last_err = ""
                                else:
                                    recent_notes.append(f"- #{my_idx}: OFFICIAL_CONFIRM_FAIL ratio={ratio:.3f} hyp={pr.hypothesis[:55]}")
                        else:
                            with state_lock:
                                recent_notes.append(f"- #{my_idx}: official FAIL ({str(off.error)[:60]}) ratio={ratio:.3f}")
                    elif pp.get("ok") and ratio <= 1.02:
                        # Keep modestly competitive distinct M4 candidate in archive if slots remain
                        est_rank = best_official_score / max(0.5, ratio) * 0.99
                        with state_lock:
                            archive.append((est_rank, pr.header_text, pr.sections, pr.header_sha256, nsha, None))
                            archive.sort(key=lambda x: x[0], reverse=True)
                            del archive[4:]
                            recent_notes.append(f"- #{my_idx}: M4_PASS paired_ratio={ratio:.3f} hyp={pr.hypothesis[:55]}")
                    else:
                        with state_lock:
                            recent_notes.append(f"- #{my_idx}: M4_PASS slower ratio={ratio:.3f} hyp={pr.hypothesis[:50]}")
                else:
                    with state_lock:
                        recent_notes.append(f"- #{my_idx}: {sr.milestone_name} err={(sr.first_error.splitlines()[0] if sr.first_error else '')[:55]}")

                append_jsonl(events_path, rec)
                extra = f" off={rec['official']['raw_score']:.3f}" if "official" in rec else ""
                rat_s = f" ratio={rec['paired']['median_ratio']:.3f}" if ("paired" in rec and rec["paired"].get("ok")) else ""
                print(
                    f"  [BFF {args.tag} #{my_idx} w={wid} t={rec['t_s']:5.0f}s] {sr.milestone_name}{rat_s}{extra} "
                    f"best={best_official_score:.3f} | {pr.hypothesis[:55]}",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [pool.submit(_worker, i) for i in range(max(1, args.concurrency))]
        for fut in futs:
            fut.result()

    summary = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": args.tag,
        "model": args.model,
        "wall_s": round(time.monotonic() - t0, 2),
        "parent_official_score": float(args.parent_official_score),
        "best_official_score": round(best_official_score, 4),
        "best_official_sha": best_official_sha,
        "delta_vs_parent": round(best_official_score - float(args.parent_official_score), 4),
        "counters": counters,
        "official_history": official_history,
    }
    atomic_write_json(summary_path, summary)
    print(f"[BFF SWARM {args.tag} DONE] best={best_official_score:.4f} (Δ={summary['delta_vs_parent']:+.4f}) counters={counters}", flush=True)
    return 0


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--parent-header", required=True)
    cal.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))

    sw = sub.add_parser("swarm")
    sw.add_argument("--tag", required=True)
    sw.add_argument("--model", required=True)
    sw.add_argument("--base-url", required=True)
    sw.add_argument("--parent-header", required=True)
    sw.add_argument("--parent-official-score", type=float, default=40.5066)
    sw.add_argument("--out-dir", required=True)
    sw.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    sw.add_argument("--concurrency", type=int, default=3)
    sw.add_argument("--wall-s", type=float, default=5400.0)
    sw.add_argument("--max-tokens", type=int, default=8192)
    sw.add_argument("--temperature", type=float, default=0.65)
    sw.add_argument("--seed", type=int, default=77001)
    sw.add_argument("--enable-thinking", action="store_true")
    return p


if __name__ == "__main__":
    ns = build_cli().parse_args()
    _require_bff_helpers()
    if ns.cmd == "calibrate":
        raise SystemExit(cmd_calibrate(ns))
    if ns.cmd == "swarm":
        raise SystemExit(cmd_swarm(ns))
    raise SystemExit(2)
