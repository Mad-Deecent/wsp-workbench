#!/usr/bin/env python3
"""Track 3C: Fresh-seed M4.2b extension pairs on `circle_packing` (strictly isolated from M4.2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parent
REPO_SRC = HERE.parent.parent / "src"
for _p in (str(HERE), str(REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import py_opt_harness as poh  # noqa: E402
import run_placebo_replication as rpr  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--proxy-url", required=True)
    p.add_argument("--admin-url", required=True)
    p.add_argument("--vllm-models-url", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pair-idx-start", type=int, default=0)
    p.add_argument("--seed-base", type=int, default=241000)
    p.add_argument("--order-seed", type=int, default=202612299)
    p.add_argument("--staging-prefix", default=None, help="HF repo prefix for run-scoped staging repos")
    p.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    args = p.parse_args()

    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_dir = Path(os.environ.get("WSP_TASK_DIR", str(HERE / "upstream" / "openevolve" / "circle_packing")))
    init_code = (task_dir / "initial_program.py").read_text(encoding="utf-8")
    eval_src = (task_dir / "evaluator.py").read_text(encoding="utf-8")
    bank_bytes = Path(os.environ.get("WSP_PLACEBO_BANK", str(HERE / "placebo_telemetry_bank.json"))).read_bytes()
    bank = json.loads(bank_bytes.decode("utf-8"))
    init_sha = hashlib.sha256(init_code.encode("utf-8")).hexdigest()
    eval_sha = hashlib.sha256(eval_src.encode("utf-8")).hexdigest()
    bank_sha = hashlib.sha256(bank_bytes).hexdigest()

    # Isolate served-model check & HF repo prefix strictly to THIS release/invocation.
    vllm_url = args.vllm_models_url
    def _slice_models(models_url=vllm_url):
        data = poh._get_json(models_url, timeout=20.0).get("data") or []
        return sorted(str(x.get("id")) for x in data)
    poh._served_model_ids = _slice_models
    rpr._served_model_ids = _slice_models
    owner = os.environ.get("WSP_HF_OWNER", "btdeviant")
    staging_prefix = args.staging_prefix or f"{owner}/wsp-stage-ext-{args.tag}-"

    rng = random.Random(args.order_seed)
    sources = ["A1", "A2", "A3", "C1", "C2", "C3"]
    rng.shuffle(sources)
    schedule = []
    pair_seeds = {}
    for k in range(2):
        pid = args.pair_idx_start + k
        pat = rng.choice(("BP", "PB"))
        src = sources[k]
        # Derive seeds from absolute pair index so disjoint invocations never collide.
        pair_seeds[pid] = args.seed_base + pid * 11000
        seq = [("B", "aligned_telemetry"), ("P", "placebo_telemetry")] if pat == "BP" else [("P", "placebo_telemetry"), ("B", "aligned_telemetry")]
        for pos, (pfx, arm) in enumerate(seq):
            schedule.append({
                "block_id": f"{args.tag}{pfx}{pid + 1}",
                "arm": arm,
                "pair_idx": pid,
                "within_pair_pos": pos,
                "pair_order": pat,
                "placebo_source": src,
            })

    prereg = {
        "schema": "wsp-m42b-extension/v1",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_name": "circle_packing",
        "initial_program_sha256": init_sha,
        "evaluator_sha256": eval_sha,
        "placebo_bank_sha256": bank_sha,
        "stock_baseline_score": rpr.STOCK_BASELINE,
        "note": "Strictly separate fresh-seed extension cohort; never mixed silently into frozen M4.2 N=6.",
        "block_wall_s": 1800.0,
        "cadence_s": [360.0, 720.0, 1080.0, 1440.0],
        "canary_max_tokens": 512,
        "max_tokens": 8192,
        "enable_thinking": True,
        "worker_count": 3,
        "pair_base_seeds": [pair_seeds.get(i, args.seed_base + i * 11000) for i in range(max(pair_seeds) + 1)],
        "schedule": schedule,
    }
    prereg["config_sha256"] = rpr.canonical_config_sha256(prereg)
    prereg_path = out_dir / f"prereg_{args.tag}.json"
    if prereg_path.exists():
        rpr.validate_prereg_file(prereg_path, prereg)
    else:
        poh.atomic_write_json(prereg_path, prereg)
    print(f"[M4.2b {args.tag}] schedule={[(e['block_id'], e['pair_order'], e['placebo_source']) for e in schedule]}", flush=True)

    for entry in schedule:
        rpr._run_single_block(
            entry=entry,
            task_name="circle_packing",
            init_code=init_code,
            eval_src=eval_src,
            parent_score=rpr.STOCK_BASELINE,
            prereg=prereg,
            placebo_bank=bank,
            out_dir=out_dir,
            proxy_url=args.proxy_url,
            admin_url=args.admin_url,
            atespace=args.atespace,
            staging_prefix=staging_prefix,
        )
    print(f"[M4.2b {args.tag} DONE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
