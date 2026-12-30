#!/usr/bin/env python3
"""Generic CLI for running declarative `CampaignSpec` JSON configs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from campaign_core import CampaignSession  # noqa: E402
from py_campaign_runner import (  # noqa: E402
    CampaignSpec,
    make_default_ports,
    run_campaign,
)


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a declarative Python optimization campaign.")
    p.add_argument("--config", required=True, help="Path to CampaignSpec JSON file.")
    p.add_argument("--task-dir", required=True, help="Directory with initial_program.py and evaluator.py.")
    p.add_argument("--out-dir", required=True, help="Campaign output directory.")
    p.add_argument("--model-revision", required=True, help="Immutable model revision recorded in manifest.")
    p.add_argument("--image-digest", required=True, help="Immutable container image digest recorded in manifest.")
    p.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    p.add_argument("--admin-url", default="http://127.0.0.1:18081")
    p.add_argument("--vllm-models-url", default="http://127.0.0.1:8000/v1/models")
    p.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--placebo-bank", default=None, help="Optional placebo telemetry bank JSON path.")
    p.add_argument("--staging-prefix", default=None, help="Optional HF staging repository prefix.")
    p.add_argument("--repo-dir", default=str(HERE.parent), help="Git repository root for provenance manifest.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_cli().parse_args(argv)
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")

    spec = CampaignSpec.from_json(args.config)
    task_dir = Path(args.task_dir)
    init_code = (task_dir / "initial_program.py").read_text(encoding="utf-8")
    eval_src = (task_dir / "evaluator.py").read_text(encoding="utf-8")
    init_sha = hashlib.sha256(init_code.encode("utf-8")).hexdigest()
    eval_sha = hashlib.sha256(eval_src.encode("utf-8")).hexdigest()

    placebo_bank = None
    bank_sha = ""
    if args.placebo_bank:
        bank_bytes = Path(args.placebo_bank).read_bytes()
        bank_sha = hashlib.sha256(bank_bytes).hexdigest()
        placebo_bank = json.loads(bank_bytes.decode("utf-8"))

    prereg = spec.to_prereg_dict(
        initial_program_sha256=init_sha,
        evaluator_sha256=eval_sha,
        placebo_bank_sha256=bank_sha,
    )
    session = CampaignSession.open(
        out_dir=Path(args.out_dir),
        config=prereg,
        repo_dir=Path(args.repo_dir),
        model_revision=args.model_revision,
        image_digest=args.image_digest,
        seed=spec.schedule[0].base_seed,
        wall_budget_s=spec.block_wall_s,
        allow_dirty=args.allow_dirty,
    )
    ports = make_default_ports(
        proxy_url=args.proxy_url,
        admin_url=args.admin_url,
        vllm_models_url=args.vllm_models_url,
        atespace=args.atespace,
    )
    run_campaign(
        spec=spec,
        session=session,
        init_code=init_code,
        eval_src=eval_src,
        ports=ports,
        prereg=prereg,
        placebo_bank=placebo_bank,
        placebo_bank_sha256=bank_sha,
        staging_prefix=args.staging_prefix,
    )
    print(f"[{spec.campaign_name} COMPLETE] {len(spec.schedule)} blocks finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
