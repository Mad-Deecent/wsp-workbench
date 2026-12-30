#!/usr/bin/env python3
"""Track 3C: Fresh-seed M4.2b extension pairs on `circle_packing` (isolated from M4.2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from campaign_core import CampaignSession  # noqa: E402
from py_campaign_runner import (  # noqa: E402
    ArmPolicy,
    BlockSpec,
    CampaignPorts,
    CampaignSpec,
    PromptTreatment,
    make_default_ports,
    run_campaign,
)
from run_placebo_replication import CADENCE_S, PLACEBO_SOURCE_BLOCKS, STOCK_BASELINE  # noqa: E402


def build_extension_spec(
    *,
    tag: str,
    pair_idx_start: int = 0,
    seed_base: int = 241000,
    order_seed: int = 202612299,
) -> CampaignSpec:
    """Build a validated 2-pair fresh-seed extension `CampaignSpec`."""
    rng = random.Random(order_seed)
    sources = list(PLACEBO_SOURCE_BLOCKS)
    rng.shuffle(sources)
    treatment = PromptTreatment(name="standard", max_tokens=8192, enable_thinking=True, temperature=0.65)
    arms = {
        "aligned_telemetry": ArmPolicy(
            arm_id="aligned_telemetry",
            mode="aligned_telemetry",
            treatment=treatment,
            cadence_s=CADENCE_S,
            canary_max_tokens=512,
        ),
        "placebo_telemetry": ArmPolicy(
            arm_id="placebo_telemetry",
            mode="placebo_telemetry",
            treatment=treatment,
            cadence_s=CADENCE_S,
            canary_max_tokens=512,
        ),
    }
    schedule: list[BlockSpec] = []
    for k in range(2):
        pid = pair_idx_start + k
        pat = rng.choice(("BP", "PB"))
        src = sources[k]
        base_seed = seed_base + pid * 11000
        seq = (
            [("B", "aligned_telemetry"), ("P", "placebo_telemetry")]
            if pat == "BP"
            else [("P", "placebo_telemetry"), ("B", "aligned_telemetry")]
        )
        for pos, (pfx, arm_id) in enumerate(seq):
            schedule.append(
                BlockSpec(
                    block_id=f"{tag}{pfx}{pid + 1}",
                    arm_id=arm_id,
                    pair_idx=pid,
                    within_pair_pos=pos,
                    pair_order=pat,
                    base_seed=base_seed,
                    placebo_source=src,
                )
            )
    return CampaignSpec(
        schema="wsp-m42b-extension/v1",
        campaign_name=f"ext-{tag}",
        task_name="circle_packing",
        block_wall_s=1800.0,
        worker_count=3,
        arms=arms,
        schedule=tuple(schedule),
        stock_baseline_score=STOCK_BASELINE,
        note="Strictly separate fresh-seed extension cohort; never mixed silently into frozen M4.2 N=6.",
    )


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--proxy-url", required=True)
    p.add_argument("--admin-url", required=True)
    p.add_argument("--vllm-models-url", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--image-digest", required=True)
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--repo-dir", default=str(HERE.parent))
    p.add_argument("--pair-idx-start", type=int, default=0)
    p.add_argument("--seed-base", type=int, default=241000)
    p.add_argument("--order-seed", type=int, default=202612299)
    p.add_argument("--staging-prefix", default=None, help="HF repo prefix for run-scoped staging repos")
    p.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    return p


def main(
    argv: list[str] | None = None,
    *,
    ports_override: CampaignPorts | None = None,
) -> int:
    args = build_cli().parse_args(argv)
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")

    task_dir = Path(os.environ.get("WSP_TASK_DIR", str(HERE / "upstream" / "openevolve" / "circle_packing")))
    init_code = (task_dir / "initial_program.py").read_text(encoding="utf-8")
    eval_src = (task_dir / "evaluator.py").read_text(encoding="utf-8")
    bank_bytes = Path(os.environ.get("WSP_PLACEBO_BANK", str(HERE / "placebo_telemetry_bank.json"))).read_bytes()
    bank = json.loads(bank_bytes.decode("utf-8"))
    bank_sha = hashlib.sha256(bank_bytes).hexdigest()

    spec = build_extension_spec(
        tag=args.tag,
        pair_idx_start=args.pair_idx_start,
        seed_base=args.seed_base,
        order_seed=args.order_seed,
    )
    prereg = spec.to_prereg_dict(
        initial_program_sha256=hashlib.sha256(init_code.encode("utf-8")).hexdigest(),
        evaluator_sha256=hashlib.sha256(eval_src.encode("utf-8")).hexdigest(),
        placebo_bank_sha256=bank_sha,
    )
    session = CampaignSession.open(
        out_dir=Path(args.out_dir),
        config=prereg,
        repo_dir=Path(args.repo_dir),
        model_revision=args.model_revision,
        image_digest=args.image_digest,
        seed=args.order_seed,
        wall_budget_s=spec.block_wall_s,
        allow_dirty=args.allow_dirty,
    )
    ports = (
        ports_override
        if ports_override is not None
        else make_default_ports(
            proxy_url=args.proxy_url,
            admin_url=args.admin_url,
            vllm_models_url=args.vllm_models_url,
            atespace=args.atespace,
        )
    )
    owner = os.environ.get("WSP_HF_OWNER", "btdeviant")
    staging_prefix = args.staging_prefix or f"{owner}/wsp-stage-ext-{args.tag}-"
    print(
        f"[M4.2b {args.tag}] schedule={[(b.block_id, b.pair_order, b.placebo_source) for b in spec.schedule]}",
        flush=True,
    )
    run_campaign(
        spec=spec,
        session=session,
        init_code=init_code,
        eval_src=eval_src,
        ports=ports,
        prereg=prereg,
        placebo_bank=bank,
        placebo_bank_sha256=bank_sha,
        staging_prefix=staging_prefix,
        summary_filename=f"campaign_raw_summary_{args.tag}.json",
    )
    print(f"[M4.2b {args.tag} DONE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
