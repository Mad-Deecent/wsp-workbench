#!/usr/bin/env python3
"""Fetch and verify pinned upstream OpenEvolve examples and Legion experiments.

Keeps upstream benchmark code completely outside `src/evoswarm/`.
Usage:
    python scripts/upstream_battery.py list --pure-numpy
    python scripts/upstream_battery.py fetch openevolve k_module_problem
    python scripts/upstream_battery.py fetch openevolve all --pure-numpy
    python scripts/upstream_battery.py fetch legion all
    python scripts/upstream_battery.py verify --dest .cache/upstream --sandbox none
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

OPENEVOLVE_REF = "d306198106d450d1c334c87ac303eb7751d65835"
LEGION_REF = "0a195b7c72e176e56b66aad9544192f91da046db"

_BASH_DEFAULT_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}")

CATALOG: dict[str, dict[str, Any]] = {
    "openevolve": {
        "repo": "algorithmicsuperintelligence/openevolve",
        "ref": OPENEVOLVE_REF,
        "prefix": "examples",
        "items": {
            "function_minimization": {
                "domain": "continuous-opt",
                "deps": ["numpy"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "circle_packing": {
                "domain": "geometry",
                "deps": ["numpy"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "k_module_problem": {
                "domain": "combinatorial-deceptive",
                "deps": [],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "alphaevolve_math_problems/heilbronn_triangle": {
                "domain": "geometry",
                "deps": ["numpy"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "alphaevolve_math_problems/circle_packing_rect": {
                "domain": "geometry",
                "deps": ["numpy"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "alphaevolve_math_problems/kissing_number": {
                "domain": "geometry-11d",
                "deps": ["numpy"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "alphaevolve_math_problems/matmul": {
                "domain": "algebra-tensor",
                "deps": ["numpy"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "alphaevolve_math_problems/sums_diffs_finite_sets": {
                "domain": "combinatorics",
                "deps": ["numpy"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "alphaevolve_math_problems/third_autocorr_ineq": {
                "domain": "harmonic-analysis",
                "deps": ["numpy", "jax", "optax"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "signal_processing": {
                "domain": "dsp",
                "deps": ["numpy", "scipy"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "algotune/lu_factorization": {
                "domain": "numerical-speedup",
                "deps": ["numpy", "algotune"],
                "program": "initial_program.py",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
            "rust_adaptive_sort": {
                "domain": "systems-rust",
                "deps": ["rustc"],
                "program": "src/main.rs",
                "evaluator": "evaluator.py",
                "config": "config.yaml",
            },
        },
    },
    "legion": {
        "repo": "huggingface/legion",
        "ref": LEGION_REF,
        "prefix": "experiments",
        "items": {
            "smallmath": {"domain": "math-reasoning", "spec_file": "team.yaml", "has_board": True},
            "s3-maze": {"domain": "spatial-exploration", "spec_file": "team.yaml", "has_board": True},
            "s3-aggregation": {
                "domain": "distributed-aggregation",
                "spec_file": "team.yaml",
                "has_board": True,
            },
            "escape-room": {
                "domain": "multi-agent-puzzle",
                "spec_file": "team.yaml",
                "has_board": True,
            },
            "programbench": {
                "domain": "software-engineering",
                "spec_file": "team.yaml",
                "has_board": True,
            },
            "aops-math": {"domain": "competition-math", "spec_file": "team.yaml", "has_board": True},
            "mini-swarm": {"domain": "heterogeneous-team", "spec_file": "team.yaml", "has_board": True},
        },
    },
}


def filter_items(
    source: str,
    *,
    pure_numpy: bool = False,
) -> dict[str, dict[str, Any]]:
    items: dict[str, dict[str, Any]] = CATALOG[source]["items"]
    if source == "openevolve" and pure_numpy:
        return {k: v for k, v in items.items() if set(v.get("deps", [])) <= {"numpy"}}
    return dict(items)


def expand_bash_defaults(text: str) -> str:
    """Expand `${VAR:-default}` shell placeholders for offline YAML/spec validation."""
    return _BASH_DEFAULT_RE.sub(lambda m: os.environ.get(m.group(1)) or m.group(2), text)


def _github_token() -> str:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if tok:
        return tok.strip()
    try:
        proc = subprocess.run(
            ["gh", "auth", "token"], capture_output=True, text=True, check=False, timeout=5
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _github_headers(token: str) -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _urlopen_with_retry(
    req: urllib.request.Request, *, timeout: float, retries: int = 3
) -> bytes:
    """Read URL bytes with short backoff on transient 429/5xx or network errors."""
    retry_statuses = {429, 500, 502, 503, 504}
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in retry_statuses or attempt == retries:
                raise
            time.sleep(float(2**attempt))
        except urllib.error.URLError:
            if attempt == retries:
                raise
            time.sleep(float(2**attempt))
    raise RuntimeError("unreachable")


def _fetch_dir(repo: str, ref: str, remote_path: str, dest: Path, *, token: str = "") -> None:
    url = f"https://api.github.com/repos/{repo}/contents/{remote_path}?ref={ref}"
    req = urllib.request.Request(url, headers=_github_headers(token))
    entries = json.loads(_urlopen_with_retry(req, timeout=30).decode("utf-8"))
    dest.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        target = dest / entry["name"]
        if entry["type"] == "dir":
            _fetch_dir(repo, ref, entry["path"], target, token=token)
        elif entry["type"] == "file" and entry.get("download_url"):
            f_req = urllib.request.Request(entry["download_url"], headers=_github_headers(token))
            target.write_bytes(_urlopen_with_retry(f_req, timeout=60))
            print(f"fetched {target}")


def verify_fetched(
    dest: Path,
    *,
    sandbox: str = "none",
    atespace: str = "default",
    template: str = "py-eval-v1",
    image: str = "python:3.12-slim",
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Verify baseline evaluation (plus optional parity) for fetched tasks and Legion specs."""
    from wsp_workbench.evolution.evaluators.sandboxed import check_evaluator_parity, run_evaluator_local

    results: dict[str, Any] = {"openevolve": [], "legion": [], "all_passed": True}

    oe_root = dest / "openevolve"
    if oe_root.exists():
        for name, meta in CATALOG["openevolve"]["items"].items():
            task_dir = oe_root / name
            if not task_dir.exists():
                continue
            prog = task_dir / meta["program"]
            ev = task_dir / meta["evaluator"]
            entry: dict[str, Any] = {
                "task": name,
                "domain": meta["domain"],
                "deps": meta["deps"],
                "sandbox": sandbox,
            }
            if not prog.exists() or not ev.exists():
                entry.update(passed=False, error=f"missing {meta['program']} or {meta['evaluator']}")
                results["all_passed"] = False
                results["openevolve"].append(entry)
                continue
            local_res = run_evaluator_local(ev, prog)
            local_failed = local_res.artifacts.get("eval_failed") == "true"
            entry["baseline_score"] = float(local_res.metrics.get("combined_score", 0.0))
            entry["local_failed"] = local_failed
            if local_failed:
                entry["passed"] = False
                entry["error"] = local_res.artifacts.get("error", "local evaluation failed")
            elif sandbox in ("docker", "substrate"):
                parity = check_evaluator_parity(
                    prog,
                    ev,
                    backend=sandbox,  # type: ignore[arg-type]
                    image=image,
                    template=template,
                    atespace=atespace,
                    tol=tol,
                )
                entry["remote_score"] = parity["remote_score"]
                entry["delta"] = parity["delta"]
                entry["remote_failed"] = parity["remote_failed"]
                entry["passed"] = bool(parity["passed"])
                if not parity["passed"]:
                    entry["error"] = f"parity check failed (delta={parity['delta']})"
            else:
                entry["passed"] = True
            if not entry["passed"]:
                results["all_passed"] = False
            results["openevolve"].append(entry)

    leg_root = dest / "legion"
    if leg_root.exists():
        for name, meta in CATALOG["legion"]["items"].items():
            exp_dir = leg_root / name
            if not exp_dir.exists():
                continue
            spec_path = exp_dir / meta["spec_file"]
            entry = {
                "experiment": name,
                "domain": meta["domain"],
                "spec_file": meta["spec_file"],
            }
            if not spec_path.exists():
                entry.update(passed=False, error=f"missing {meta['spec_file']}")
                results["all_passed"] = False
                results["legion"].append(entry)
                continue
            try:
                raw_text = spec_path.read_text(encoding="utf-8")
                expanded = expand_bash_defaults(raw_text)
                doc = yaml.safe_load(expanded) or {}
                task_meta = doc.get("task") if isinstance(doc.get("task"), dict) else {}
                resources = doc.get("resources") if isinstance(doc.get("resources"), dict) else {}
                entry.update(
                    name=doc.get("name"),
                    mode=doc.get("mode"),
                    has_board="message_board" in resources,
                    task_repo=task_meta.get("repo"),
                    task_selector=task_meta.get("selector"),
                    yaml_ok=isinstance(doc, dict) and bool(doc.get("name")),
                )
                spec_load_ok: bool | None = None
                spec_load_note = ""
                try:
                    from wsp_workbench.evolution.legion import validate_legion_spec

                    with tempfile.TemporaryDirectory(prefix="evoswarm-legion-check-") as td:
                        tmp_spec = Path(td) / meta["spec_file"]
                        tmp_spec.write_text(expanded, encoding="utf-8")
                        validate_legion_spec(tmp_spec)
                    spec_load_ok = True
                except ImportError:
                    spec_load_note = "legion extra not installed"
                except Exception as exc:  # noqa: BLE001 - upstream schema drift check
                    spec_load_ok = False
                    spec_load_note = f"{type(exc).__name__}: {exc}"
                entry["spec_load_ok"] = spec_load_ok
                if spec_load_note:
                    entry["spec_load_note"] = spec_load_note
                entry["passed"] = bool(entry["yaml_ok"])
            except Exception as exc:  # noqa: BLE001
                entry.update(passed=False, yaml_ok=False, error=str(exc))
            if not entry["passed"]:
                results["all_passed"] = False
            results["legion"].append(entry)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify pinned upstream benchmarks.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    lp = sub.add_parser("list", help="List pinned upstream benchmarks.")
    lp.add_argument("--source", choices=sorted(CATALOG), default=None)
    lp.add_argument(
        "--pure-numpy",
        action="store_true",
        help="Show only OpenEvolve tasks requiring stdlib and/or numpy.",
    )

    fp = sub.add_parser("fetch", help="Fetch one task or 'all' from a pinned upstream source.")
    fp.add_argument("source", choices=sorted(CATALOG))
    fp.add_argument("item", help="Benchmark name or 'all'")
    fp.add_argument("--dest", default=".cache/upstream")
    fp.add_argument(
        "--pure-numpy",
        action="store_true",
        help="When fetching 'all' openevolve tasks, keep only stdlib/numpy tasks.",
    )

    vp = sub.add_parser("verify", help="Baseline-evaluate and optionally parity-check fetched items.")
    vp.add_argument("--dest", default=".cache/upstream")
    vp.add_argument("--sandbox", choices=["none", "docker", "substrate"], default="none")
    vp.add_argument("--atespace", default=os.environ.get("EVOSWARM_ATESPACE", "default"))
    vp.add_argument("--template", default="py-eval-v1")
    vp.add_argument("--image", default="python:3.12-slim")
    vp.add_argument("--tol", type=float, default=1e-9)

    args = parser.parse_args()

    if args.cmd == "list":
        sources = [args.source] if args.source else list(CATALOG)
        for src in sources:
            meta = CATALOG[src]
            items = filter_items(src, pure_numpy=args.pure_numpy)
            print(f"{src} ({meta['repo']}@{meta['ref'][:8]}, {len(items)} tasks):")
            for name, info in items.items():
                if src == "openevolve":
                    deps = ",".join(info["deps"]) if info["deps"] else "stdlib"
                    print(f"  - {name} [{info['domain']}; deps: {deps}]")
                else:
                    print(f"  - {name} [{info['domain']}; spec: {info['spec_file']}]")
        return 0

    if args.cmd == "fetch":
        meta = CATALOG[args.source]
        token = _github_token()
        if args.item == "all":
            targets = list(filter_items(args.source, pure_numpy=args.pure_numpy).keys())
        else:
            targets = [args.item]
        for item in targets:
            remote_path = f"{meta['prefix']}/{item}"
            dest = Path(args.dest) / args.source / item
            _fetch_dir(meta["repo"], meta["ref"], remote_path, dest, token=token)
            print(f"done -> {dest}")
        return 0

    summary = verify_fetched(
        Path(args.dest),
        sandbox=args.sandbox,
        atespace=args.atespace,
        template=args.template,
        image=args.image,
        tol=args.tol,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
