#!/usr/bin/env python3
"""Reusable multi-task benchmark runner for pinned upstream OpenEvolve tasks.

Example:
    uv run python scripts/run_battery.py \
      --tasks k_module_problem,alphaevolve_math_problems/heilbronn_triangle \
      --arms vllm-small:vllm:smolswarm-9b \
      --arms swarm-synth:swarm:smolswarm-9b:qwen4-35b-a3b \
      --base-url http://localhost:8000/v1 \
      --sandbox substrate --eval-sandbox substrate \
      --max-token-budget 100000 --out-dir runs/battery
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any

import yaml

# Allow importing sibling script metadata when executed directly.
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from upstream_battery import CATALOG


def parse_arm_spec(raw: str) -> dict[str, Any]:
    """Parse an arm spec given as JSON or `name:mode:model[:synthesizer_model]`."""
    stripped = raw.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        if not isinstance(data, dict) or not {"name", "mode", "model"} <= set(data):
            raise ValueError(f"JSON arm spec requires name, mode, model: {raw!r}")
        return data
    parts = [p.strip() for p in stripped.split(":")]
    if len(parts) not in (3, 4) or not all(parts[:3]):
        raise ValueError(
            f"Invalid arm spec {raw!r}: expected 'name:mode:model[:synthesizer_model]' or JSON."
        )
    arm: dict[str, Any] = {"name": parts[0], "mode": parts[1], "model": parts[2]}
    if len(parts) == 4 and parts[3]:
        arm["synthesizer_model"] = parts[3]
    return arm


def compute_delta_metrics(
    baseline_score: float,
    best_score: float,
    total_tokens: int,
) -> dict[str, float | None]:
    """Compute improvement over baseline and improvement per 100k tokens."""
    delta = float(best_score) - float(baseline_score)
    if total_tokens > 0:
        delta_per_100k: float | None = round(delta / (float(total_tokens) / 100000.0), 6)
    else:
        delta_per_100k = None
    return {
        "delta": round(delta, 6),
        "delta_per_100k": delta_per_100k,
    }


def _task_slug(task: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", task).strip("_").lower()


def _parse_task_list(raw_items: list[str]) -> list[str]:
    tasks: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            t = part.strip()
            if t and t not in tasks:
                tasks.append(t)
    return tasks


def _build_normalized_config(
    src_cfg: Path | None,
    dest_cfg: Path,
    *,
    num_islands: int,
    max_token_budget: int | None,
    timeout_s: int = 180,
) -> Path:
    data: dict[str, Any] = {}
    if src_cfg is not None and src_cfg.exists():
        loaded = yaml.safe_load(src_cfg.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    data["diff_based_evolution"] = False
    data["allow_full_rewrites"] = True
    data.setdefault("random_seed", 42)
    if max_token_budget is not None:
        data["max_total_tokens"] = int(max_token_budget)
    db = data.setdefault("database", {})
    if isinstance(db, dict):
        db["num_islands"] = int(num_islands)
    llm = data.setdefault("llm", {})
    if isinstance(llm, dict):
        llm["timeout"] = max(int(llm.get("timeout", 0) or 0), timeout_s)
    ev = data.setdefault("evaluator", {})
    if isinstance(ev, dict):
        ev["parallel_evaluations"] = 1
        ev["cascade_evaluation"] = False
    dest_cfg.parent.mkdir(parents=True, exist_ok=True)
    dest_cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return dest_cfg


def render_markdown_report(manifest: dict[str, Any]) -> str:
    """Render a clean Markdown report from a battery manifest dictionary."""
    lines = [
        "# EvoSwarm Multi-Task Upstream Battery Report",
        "",
        f"- **Max token budget / arm:** `{manifest.get('max_token_budget')}`",
        f"- **Controls:** `num_islands={manifest.get('num_islands')}`, `diff_based_evolution=false`, `allow_full_rewrites=true`, `parallel_evaluations=1`",
        f"- **Evaluator sandbox:** `{manifest.get('eval_sandbox')}`",
        "",
        "| Task | Arm | Mode | Baseline | Best Score | Delta | Total Tokens | Delta/100k | Wall s | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in manifest.get("runs", []):
        dp100k = row.get("delta_per_100k")
        dp_str = f"{dp100k:+.4f}" if isinstance(dp100k, (int, float)) else "n/a"
        delta = row.get("delta")
        d_str = f"{delta:+.4f}" if isinstance(delta, (int, float)) else "n/a"
        best = row.get("best_score")
        b_str = f"{best:.4f}" if isinstance(best, (int, float)) else "n/a"
        base = row.get("baseline_score")
        base_str = f"{base:.4f}" if isinstance(base, (int, float)) else "n/a"
        toks = row.get("total_tokens", 0)
        wall = row.get("wall_seconds", 0.0)
        lines.append(
            f"| `{row['task']}` | `{row['arm']}` | `{row['mode']}` | {base_str} | {b_str} | "
            f"{d_str} | {toks:,} | {dp_str} | {wall:.1f} | `{row['status']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    from wsp_workbench.evolution.evaluators.sandboxed import check_evaluator_parity, run_evaluator_local
    from wsp_workbench.evolution.runner import (
        GeneratorSpec,
        RunSpec,
        SandboxSpec,
        TelemetrySpec,
        run_evolve,
    )
    from wsp_workbench.runtime.sandboxes import DEFAULT_ACTOR_ROUTER_HOST, DEFAULT_ATESPACE, DEFAULT_TEMPLATE

    parser = argparse.ArgumentParser(description="Run a resumable multi-task OpenEvolve battery.")
    parser.add_argument("--tasks", action="append", required=True, help="Comma-separated or repeatable task names.")
    parser.add_argument(
        "--arms",
        action="append",
        required=True,
        help="Repeatable arm spec: 'name:mode:model[:synthesizer_model]' or JSON.",
    )
    parser.add_argument("--cache-dir", default=".cache/upstream")
    parser.add_argument("--out-dir", default="runs/battery")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--sandbox", choices=["local", "docker", "substrate"], default="local")
    parser.add_argument("--eval-sandbox", choices=["auto", "none", "docker", "substrate"], default="auto")
    parser.add_argument("--sandbox-template", default=DEFAULT_TEMPLATE)
    parser.add_argument("--atespace", default=DEFAULT_ATESPACE)
    parser.add_argument("--actor-router-host", default=DEFAULT_ACTOR_ROUTER_HOST)
    parser.add_argument("--max-token-budget", type=int, default=100000)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--swarm-iterations", type=int, default=2)
    parser.add_argument("--pi-max-turns", type=int, default=8)
    parser.add_argument("--pi-slot-timeout", type=float, default=180.0)
    parser.add_argument("--num-islands", type=int, default=1)
    parser.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=False)
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--no-parity-check", action="store_true", default=False)
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    tasks = _parse_task_list(args.tasks)
    arms = [parse_arm_spec(a) for a in args.arms]
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oe_catalog = CATALOG["openevolve"]["items"]
    manifest: dict[str, Any] = {
        "tasks": tasks,
        "arms": arms,
        "max_token_budget": args.max_token_budget,
        "num_islands": args.num_islands,
        "sandbox": args.sandbox,
        "eval_sandbox": args.eval_sandbox,
        "enable_thinking": args.enable_thinking,
        "baselines": {},
        "runs": [],
    }

    for task in tasks:
        meta = oe_catalog.get(
            task,
            {"program": "initial_program.py", "evaluator": "evaluator.py", "config": "config.yaml"},
        )
        task_dir = cache_dir / "openevolve" / task
        prog = task_dir / meta["program"]
        ev = task_dir / meta["evaluator"]
        cfg = task_dir / meta["config"]
        slug = _task_slug(task)

        if not prog.exists() or not ev.exists():
            print(f"[SKIP] {task}: missing files under {task_dir}", flush=True)
            for arm in arms:
                manifest["runs"].append(
                    {
                        "task": task,
                        "arm": arm["name"],
                        "mode": arm["mode"],
                        "status": "missing_task",
                    }
                )
            continue

        # Baseline evaluation & optional parity gate.
        base_res = run_evaluator_local(ev, prog)
        base_failed = base_res.artifacts.get("eval_failed") == "true"
        baseline_score = float(base_res.metrics.get("combined_score", 0.0))
        parity_info: dict[str, Any] = {"passed": not base_failed, "baseline_score": baseline_score}
        eff_eval_sb = args.sandbox if args.eval_sandbox == "auto" else args.eval_sandbox
        if not base_failed and not args.no_parity_check and eff_eval_sb in ("docker", "substrate"):
            parity_info = check_evaluator_parity(
                prog, ev, backend=eff_eval_sb, atespace=args.atespace
            )
            parity_info["baseline_score"] = baseline_score
        manifest["baselines"][task] = parity_info
        if not parity_info["passed"]:
            print(f"[FAIL] parity/baseline failed for {task}: {parity_info}", flush=True)
            for arm in arms:
                manifest["runs"].append(
                    {
                        "task": task,
                        "arm": arm["name"],
                        "mode": arm["mode"],
                        "baseline_score": baseline_score,
                        "status": "parity_failed",
                    }
                )
            continue

        norm_cfg = _build_normalized_config(
            cfg if cfg.exists() else None,
            out_dir / "_configs" / f"{slug}.yaml",
            num_islands=args.num_islands,
            max_token_budget=args.max_token_budget,
        )

        for arm in arms:
            arm_name = str(arm["name"])
            mode = str(arm["mode"])
            model = str(arm["model"])
            synth_model = str(arm.get("synthesizer_model") or "")
            role_models = dict(arm.get("role_models") or {}) or None
            arm_sandbox = str(arm.get("sandbox") or (args.sandbox if mode in ("pi", "swarm") else "local"))
            arm_eval_sandbox = str(arm.get("eval_sandbox") or args.eval_sandbox)
            arm_iters = int(
                arm.get("iterations")
                or (args.swarm_iterations if mode == "swarm" else args.iterations)
            )
            arm_out = out_dir / slug / arm_name
            summary_path = arm_out / "summary.json"

            if summary_path.exists() and not args.overwrite:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                status = "cached"
                print(f"[CACHE] {task} / {arm_name}: score={summary.get('best_score')}", flush=True)
            else:
                run_id = f"bat-{slug[:10]}-{_task_slug(arm_name)[:10]}"
                print(
                    f"[RUN] {task} / {arm_name} (mode={mode}, model={model}, synth={synth_model or '-'}, "
                    f"sandbox={arm_sandbox}, iters={arm_iters})",
                    flush=True,
                )
                try:
                    summary = run_evolve(
                        RunSpec(
                            initial_program=prog,
                            evaluator=ev,
                            config_path=norm_cfg,
                            iterations=arm_iters,
                            out_dir=arm_out,
                            sandbox=SandboxSpec(
                                backend=arm_sandbox,  # type: ignore[arg-type]
                                eval_sandbox=arm_eval_sandbox,  # type: ignore[arg-type]
                                atespace=args.atespace,
                                template=args.sandbox_template,
                                actor_router_host=args.actor_router_host,
                            ),
                            generator=GeneratorSpec(
                                mode=mode,  # type: ignore[arg-type]
                                model=model,
                                base_url=args.base_url,
                                api_key=args.api_key,
                                enable_thinking=args.enable_thinking,
                                pi_max_turns=args.pi_max_turns,
                                pi_slot_timeout=args.pi_slot_timeout,
                                synthesizer_model=synth_model,
                                role_models=role_models,
                                select_best=bool(arm.get("select_best", True)),
                                max_token_budget=args.max_token_budget,
                            ),
                            telemetry=TelemetrySpec(run_id=run_id),
                        )
                    )
                    status = "ok"
                except Exception as exc:  # noqa: BLE001 - keep running remaining arms
                    status = "error"
                    summary = {
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-1000:],
                    }
                    print(f"[ERROR] {task} / {arm_name}: {summary['error']}", flush=True)

            best_score = summary.get("best_score")
            total_tokens = int(summary.get("total_tokens", 0) or 0)
            row: dict[str, Any] = {
                "task": task,
                "arm": arm_name,
                "mode": mode,
                "model": model,
                "synthesizer_model": synth_model,
                "baseline_score": baseline_score,
                "best_score": best_score,
                "total_tokens": total_tokens,
                "wall_seconds": float(summary.get("wall_seconds", 0.0) or 0.0),
                "status": status,
                "out_dir": str(arm_out),
            }
            if isinstance(best_score, (int, float)):
                row.update(compute_delta_metrics(baseline_score, float(best_score), total_tokens))
            if "error" in summary:
                row["error"] = summary["error"]
            manifest["runs"].append(row)

            # Persist after every arm so long batteries stay resumable.
            (out_dir / "battery_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            (out_dir / "battery_report.md").write_text(
                render_markdown_report(manifest), encoding="utf-8"
            )

    print(render_markdown_report(manifest), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
