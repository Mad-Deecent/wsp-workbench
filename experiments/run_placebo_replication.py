#!/usr/bin/env python3
"""M4.2 Confirmatory Paired Replication: State-Aligned Telemetry (B) vs. Placebo (P).

Thin campaign builder delegating all block execution, pause-barrier stewardship,
rollback safety, and resume guards to `py_campaign_runner`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from campaign_core import CampaignSession  # noqa: E402
from py_campaign_runner import (  # noqa: E402
    VOLATILE_PREREG_KEYS,
    ArmPolicy,
    BlockSpec,
    CampaignSpec,
    PromptTreatment,
    canonical_config_sha256,
    compute_attempt_seed,
    delete_tracked_staging_repos,
    exact_paired_sign_flip_p,
    finalize_block_repos,
    make_default_ports,
    run_block,
    run_campaign,
    select_telemetry_source,
    validate_prereg_file,
    worker_can_dispatch,
)
from py_opt_harness import (  # noqa: E402
    TASK_SPECS,
    propose_telemetry_guided_mutation,
    starting_recipe_dict,
)

PLACEBO_SOURCE_BLOCKS: tuple[str, ...] = ("A1", "A2", "A3", "C1", "C2", "C3")
PAIR_BASE_SEEDS: tuple[int, ...] = (41000, 52000, 63000, 74000, 85000, 96000)
CADENCE_S: tuple[float, ...] = (360.0, 720.0, 1080.0, 1440.0)
ORDER_SEED = 202612292
STOCK_BASELINE = 0.37182703

# Retained solely for backwards-compatible monkeypatching in `test_campaign_core.py`.
_run_single_block = run_block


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
        events = [
            json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        events.sort(key=lambda e: float(e.get("t_s", 0.0)))

        ticks: list[dict[str, Any]] = []
        for tick_idx, tick_s in enumerate(cadence_s):
            prior = [e for e in events if float(e.get("t_s", 0.0)) <= float(tick_s)]
            win = prior[-20:]
            n = len(win)
            tr = sum(1 for e in win if e.get("fin") == "length") / max(1, n)
            er = sum(
                1
                for e in win
                if e.get("failed") or e.get("http_error") or e.get("tool_error") or e.get("duplicate")
            ) / max(1, n)
            best_vals = [
                float(e.get("best_score", parent_score)) for e in prior if e.get("best_score") is not None
            ]
            best_sc = max([parent_score, *best_vals]) if best_vals else parent_score
            imp_ts = [float(e["t_s"]) for e in prior if e.get("improved")]
            last_imp = imp_ts[-1] if imp_ts else 0.0
            stagnant = (float(tick_s) - last_imp) >= 300.0
            ticks.append(
                {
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
                }
            )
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
    """Build an independent fair-coin 12-block schedule + 1-to-1 placebo map."""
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
        arm_seq = (
            [("B", "aligned_telemetry"), ("P", "placebo_telemetry")]
            if pat == "BP"
            else [("P", "placebo_telemetry"), ("B", "aligned_telemetry")]
        )
        for pos, (prefix, arm) in enumerate(arm_seq):
            schedule.append(
                {
                    "block_id": f"{prefix}{pair_idx + 1}",
                    "arm": arm,
                    "pair_idx": pair_idx,
                    "within_pair_pos": pos,
                    "pair_order": pat,
                    "placebo_source": placebo_map[str(pair_idx)],
                }
            )
    return schedule, placebo_map


def select_tick_window_stats(
    arm: str,
    live_window_stats: dict[str, Any],
    placebo_bank: dict[str, Any] | None,
    placebo_source: str,
    tick_idx: int,
) -> tuple[dict[str, Any], str]:
    """Select window stats for a tick; Arm B and Arm P share the exact same proposer."""
    if arm not in ("aligned_telemetry", "placebo_telemetry"):
        raise ValueError(f"Unsupported arm: {arm!r}")
    return select_telemetry_source(arm, live_window_stats, placebo_bank, placebo_source, tick_idx)


def build_campaign_spec_from_prereg(prereg: dict[str, Any]) -> CampaignSpec:
    """Convert a legacy M4.2 preregistration dict into a validated `CampaignSpec`."""
    cadence = tuple(float(x) for x in prereg.get("cadence_s", CADENCE_S))
    canary_max_tokens = int(prereg.get("canary_max_tokens", 512))
    treatment = PromptTreatment(
        name="standard",
        max_tokens=int(prereg.get("max_tokens", 8192)),
        enable_thinking=bool(prereg.get("enable_thinking", True)),
        temperature=0.65,
    )
    arms = {
        "aligned_telemetry": ArmPolicy(
            arm_id="aligned_telemetry",
            mode="aligned_telemetry",
            treatment=treatment,
            cadence_s=cadence,
            canary_max_tokens=canary_max_tokens,
        ),
        "placebo_telemetry": ArmPolicy(
            arm_id="placebo_telemetry",
            mode="placebo_telemetry",
            treatment=treatment,
            cadence_s=cadence,
            canary_max_tokens=canary_max_tokens,
        ),
    }
    pair_seeds = [int(s) for s in prereg.get("pair_base_seeds", PAIR_BASE_SEEDS)]
    schedule: list[BlockSpec] = []
    for entry in prereg["schedule"]:
        pair_idx = int(entry["pair_idx"])
        arm_id = str(entry.get("arm_id") or entry["arm"])
        schedule.append(
            BlockSpec(
                block_id=str(entry["block_id"]),
                arm_id=arm_id,
                pair_idx=pair_idx,
                within_pair_pos=int(entry["within_pair_pos"]),
                pair_order=str(entry["pair_order"]),
                base_seed=int(entry.get("base_seed", pair_seeds[pair_idx])),
                placebo_source=entry.get("placebo_source"),
            )
        )
    return CampaignSpec(
        schema=str(prereg.get("schema", "wsp-m42-placebo-replication/v1")),
        campaign_name="m42",
        task_name=str(prereg["task_name"]),
        block_wall_s=float(prereg.get("block_wall_s", 1800.0)),
        worker_count=int(prereg.get("worker_count", 3)),
        arms=arms,
        schedule=tuple(schedule),
        stock_baseline_score=float(prereg["stock_baseline_score"]),
        note=str(prereg.get("note", "")),
    )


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
    spec_meta = TASK_SPECS[task_name]
    task_dir = Path(os.environ.get("WSP_TASK_DIR", str(HERE / "upstream" / "openevolve" / spec_meta["rel_dir"])))
    init_code = (task_dir / "initial_program.py").read_text(encoding="utf-8")
    eval_src = (task_dir / "evaluator.py").read_text(encoding="utf-8")
    assert hashlib.sha256(init_code.encode("utf-8")).hexdigest() == prereg["initial_program_sha256"]
    assert hashlib.sha256(eval_src.encode("utf-8")).hexdigest() == prereg["evaluator_sha256"]

    session = CampaignSession.open(
        out_dir=Path(args.out_dir),
        config=prereg,
        repo_dir=getattr(args, "repo_dir", HERE.parent),
        model_revision=getattr(args, "model_revision", ""),
        image_digest=getattr(args, "image_digest", ""),
        seed=int(prereg.get("order_seed", ORDER_SEED)),
        allow_dirty=bool(getattr(args, "allow_dirty", False)),
    )
    campaign_spec = build_campaign_spec_from_prereg(prereg)
    ports = make_default_ports(
        proxy_url=args.proxy_url,
        admin_url=args.admin_url,
        vllm_models_url=getattr(args, "vllm_models_url", "http://127.0.0.1:8000/v1/models"),
        atespace=args.atespace,
    )
    run_campaign(
        spec=campaign_spec,
        session=session,
        init_code=init_code,
        eval_src=eval_src,
        ports=ports,
        prereg=prereg,
        placebo_bank=placebo_bank,
        placebo_bank_sha256=actual_bank_sha,
        staging_prefix=getattr(args, "staging_prefix", None),
    )
    print(f"[M4.2 CAMPAIGN COMPLETE] All {len(campaign_spec.schedule)} blocks finished.", flush=True)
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
    rn.add_argument("--vllm-models-url", default="http://127.0.0.1:8000/v1/models")
    rn.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    rn.add_argument("--staging-prefix", default=None)
    rn.add_argument("--repo-dir", default=str(HERE.parent))
    rn.add_argument("--model-revision", required=True)
    rn.add_argument("--image-digest", required=True)
    rn.add_argument("--allow-dirty", action="store_true")
    return p


__all__ = [
    "CADENCE_S",
    "ORDER_SEED",
    "PAIR_BASE_SEEDS",
    "PLACEBO_SOURCE_BLOCKS",
    "STOCK_BASELINE",
    "VOLATILE_PREREG_KEYS",
    "build_balanced_schedule",
    "build_campaign_spec_from_prereg",
    "build_cli",
    "canonical_config_sha256",
    "cmd_build_bank",
    "cmd_run",
    "compute_attempt_seed",
    "delete_tracked_staging_repos",
    "exact_paired_sign_flip_p",
    "extract_placebo_bank",
    "finalize_block_repos",
    "propose_telemetry_guided_mutation",
    "select_tick_window_stats",
    "starting_recipe_dict",
    "validate_prereg_file",
    "worker_can_dispatch",
]


if __name__ == "__main__":
    cli = build_cli()
    ns = cli.parse_args()
    if ns.cmd == "build-bank":
        raise SystemExit(cmd_build_bank(ns))
    if ns.cmd == "run":
        raise SystemExit(cmd_run(ns))
    raise SystemExit(2)
