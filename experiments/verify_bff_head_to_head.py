#!/usr/bin/env python3
"""Sequential head-to-head BinaryFuseEvaluator re-verification CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

from wsp_workbench.evolution.evaluators.binary_fuse import BinaryFuseEvaluator


def _run_split(
    headers: dict[str, str],
    *,
    split: str,
    repeats: int,
    atespace: str,
    template: str,
    timeout_s: float,
) -> dict:
    ev = BinaryFuseEvaluator(
        atespace=atespace,
        template=template,
        split=split,
        include_raw=False,
        max_workers=1,
        timeout_s=timeout_s,
        run_id=f"bff-ver-{split}",
    )
    rows = []
    by_name: dict[str, list[float]] = {k: [] for k in headers}
    for r in range(repeats):
        for name, src in headers.items():
            t0 = time.monotonic()
            res = ev.evaluate_header(src, candidate_id=f"{name}-r{r}", iteration=r)
            dt = round(time.monotonic() - t0, 2)
            rows.append({
                "repeat": r,
                "name": name,
                "split": split,
                "raw_score": res.raw_score,
                "c_vs_r_ratio": res.c_vs_r_ratio,
                "correctness_passed": res.correctness_passed,
                "calibration_verified": res.calibration_verified,
                "failed": res.eval_failed,
                "error_class": res.error_class,
                "beats_reference": res.beats_reference,
                "wall_s": dt,
            })
            if not res.eval_failed and res.raw_score is not None:
                by_name[name].append(float(res.raw_score))
            print(
                f"[{split} r={r} {name}] score={res.raw_score} ratio={res.c_vs_r_ratio} "
                f"corr={res.correctness_passed} fail={res.eval_failed} err={res.error_class} wall={dt}s",
                flush=True,
            )
    summary = {
        k: {
            "n": len(v),
            "scores": v,
            "median": round(statistics.median(v), 6) if v else None,
            "mean": round(statistics.mean(v), 6) if v else None,
        }
        for k, v in by_name.items()
    }
    return {"rows": rows, "summary": summary}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--header", action="append", required=True, help="LABEL=PATH pair (repeatable)")
    p.add_argument("--out", required=True, help="Output JSON path")
    p.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    p.add_argument("--template", default="binary-fuse-eval-v1")
    p.add_argument("--train-repeats", type=int, default=3)
    p.add_argument("--include-final", action="store_true")
    p.add_argument("--timeout-s", type=float, default=360.0)
    args = p.parse_args()

    headers: dict[str, str] = {}
    for spec in args.header:
        label, path_str = spec.split("=", 1)
        headers[label] = Path(path_str).read_text(encoding="utf-8")
    shas = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in headers.items()}

    payload = {
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shas": shas,
        "train": _run_split(
            headers,
            split="train",
            repeats=args.train_repeats,
            atespace=args.atespace,
            template=args.template,
            timeout_s=args.timeout_s,
        ),
    }
    if args.include_final:
        payload["final"] = _run_split(
            headers,
            split="final",
            repeats=1,
            atespace=args.atespace,
            template=args.template,
            timeout_s=max(args.timeout_s, 600.0),
        )
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
