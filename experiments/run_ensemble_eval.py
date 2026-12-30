#!/usr/bin/env python3
"""Thin developer benchmark driver consuming `wsp_workbench.evolution.runner.run_evolve`.

Preserves `experiments/py_campaign_runner.py` and `experiments/run_campaign.py`
intact for historical replication while providing a single shared execution path
for `wsp-ensemble/v1` evaluations (ADR-0003 & ADR-0005).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from campaign_core import CampaignSession  # noqa: E402


def verify_parity_fixtures(
    *,
    evaluator_path: Path,
    valid_program: Path,
    invalid_program: Path | None = None,
    backend: str = "docker",
    image: str = "python:3.12-slim",
    atespace: str = "default",
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Verify local-reference vs. remote sandbox parity on valid (and optional invalid) fixtures."""
    from wsp_workbench.evolution.evaluators.sandboxed import check_evaluator_parity

    valid_res = check_evaluator_parity(
        valid_program,
        evaluator_path,
        backend=backend,  # type: ignore[arg-type]
        image=image,
        atespace=atespace,
        tol=tol,
    )
    out: dict[str, Any] = {"valid": valid_res, "invalid": None, "passed": bool(valid_res["passed"])}
    if invalid_program is not None:
        inv_res = check_evaluator_parity(
            invalid_program,
            evaluator_path,
            backend=backend,  # type: ignore[arg-type]
            image=image,
            atespace=atespace,
            tol=tol,
        )
        # For an invalid fixture, parity passes only when local and remote agree on
        # failure status AND agree within tolerance on the returned score.
        inv_ok = (inv_res["local_failed"] == inv_res["remote_failed"]) and (
            abs(inv_res["delta"]) <= tol
        )
        out["invalid"] = {**inv_res, "agreement_ok": bool(inv_ok)}
        out["passed"] = bool(valid_res["passed"] and inv_ok)
    return out


def _sanitize_backend_endpoint(url: str) -> str:
    """Validate and normalize an http(s) backend endpoint without credentials, queries, or fragments.

    Fails closed on malformed or non-HTTP(S) URLs without echoing raw input.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Invalid backend URL: empty endpoint (expected an http(s):// URL).")
    try:
        parts = urlsplit(raw)
        scheme = parts.scheme.lower()
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        raise ValueError("Invalid backend URL: malformed endpoint.") from None
    if scheme not in ("http", "https") or not hostname:
        raise ValueError("Invalid backend URL: expected an http(s):// URL with a hostname.")
    host = hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, "", ""))


def _resolve_effective_backend_url(
    base_url: str | None, config_path: Path | str | None
) -> str:
    if base_url and base_url.strip():
        return base_url.strip()
    if config_path is not None:
        try:
            import yaml

            raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
            cfg_base = str(((raw.get("llm") or {}).get("api_base")) or "").strip()
            if cfg_base:
                return cfg_base
        except (OSError, Exception):  # noqa: BLE001 - fall back to env/default
            pass
    return os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1").strip()


def run_ensemble_eval(
    *,
    ensemble_path: Path | str,
    initial_program: Path | str,
    evaluator: Path | str,
    out_dir: Path | str,
    model_revision: str,
    image_digest: str,
    seed: int = 42,
    mode: str = "swarm",
    sandbox: str = "local",
    eval_sandbox: str = "auto",
    base_url: str | None = None,
    api_key: str | None = None,
    config_path: Path | str | None = None,
    iterations: int | None = None,
    swarm_agents: int | None = None,
    role_counts: dict[str, int] | None = None,
    synthesizer_role: str = "",
    manage_proxy: bool = False,
    proxy_cache_dir: Path | str | None = None,
    proxy_remote_hf_passthrough: bool = False,
    max_token_budget: int | None = None,
    msgboard: bool = False,
    allow_dirty: bool = False,
    repo_dir: Path | str | None = None,
    invalid_fixture: Path | str | None = None,
    require_remote_parity: bool = False,
    eval_image: str = "python:3.12-slim",
    atespace: str = "default",
    run_id: str = "",
) -> dict[str, Any]:
    """Run one reproducible `wsp-ensemble/v1` evaluation through `run_evolve`."""
    from wsp_workbench.evolution.runner import (
        GeneratorSpec,
        RunSpec,
        SandboxSpec,
        TelemetrySpec,
        resolve_eval_sandbox,
        run_evolve,
    )
    from wsp_workbench.serving.ensemble import load_ensemble

    ens_p = Path(ensemble_path)
    prog_p = Path(initial_program)
    eval_p = Path(evaluator)
    out_p = Path(out_dir)

    ens = load_ensemble(ens_p)
    eff_eval_sb = resolve_eval_sandbox(sandbox, eval_sandbox)  # type: ignore[arg-type]
    eff_swarm_agents = (
        int(swarm_agents)
        if swarm_agents is not None
        else (sum(role_counts.values()) if role_counts else len(ens.roles))
    )

    cfg_sha = (
        hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
        if config_path is not None
        else ""
    )
    inv_sha = (
        hashlib.sha256(Path(invalid_fixture).read_bytes()).hexdigest()
        if invalid_fixture is not None
        else ""
    )
    effective_backend_url = _resolve_effective_backend_url(base_url, config_path)
    sanitized_backend = _sanitize_backend_endpoint(effective_backend_url)
    prereg_cfg = {
        "schema": "wsp-ensemble-eval/v1",
        "ensemble_name": ens.name,
        "ensemble_sha256": ens.canonical_sha256(),
        "initial_program_sha256": hashlib.sha256(prog_p.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(eval_p.read_bytes()).hexdigest(),
        "config_file_sha256": cfg_sha,
        "invalid_fixture_sha256": inv_sha,
        "backend_endpoint": sanitized_backend,
        "mode": mode,
        "sandbox": sandbox,
        "eval_sandbox": eff_eval_sb,
        "eval_image": eval_image,
        "atespace": atespace,
        "iterations": iterations,
        "swarm_agents": eff_swarm_agents,
        "role_counts": role_counts,
        "synthesizer_role": synthesizer_role,
        "manage_proxy": bool(manage_proxy),
        "proxy_remote_hf_passthrough": bool(proxy_remote_hf_passthrough),
        "msgboard": bool(msgboard),
        "max_token_budget": max_token_budget,
        "seed": int(seed),
    }
    session = CampaignSession.open(
        out_dir=out_p,
        config=prereg_cfg,
        repo_dir=Path(repo_dir) if repo_dir is not None else HERE.parent,
        model_revision=model_revision,
        image_digest=image_digest,
        seed=int(seed),
        allow_dirty=allow_dirty,
    )

    parity_result: dict[str, Any] | None = None
    if require_remote_parity and eff_eval_sb not in ("docker", "substrate"):
        raise ValueError(
            f"require_remote_parity=True requires an isolating remote eval_sandbox, got {eff_eval_sb!r}."
        )
    if eff_eval_sb in ("docker", "substrate"):
        # Per CHARTER.md, remote developer benchmarks always verify valid-fixture parity;
        # invalid-fixture parity runs additionally when supplied.
        parity_result = verify_parity_fixtures(
            evaluator_path=eval_p,
            valid_program=prog_p,
            invalid_program=Path(invalid_fixture) if invalid_fixture is not None else None,
            backend=eff_eval_sb,
            image=eval_image,
            atespace=atespace,
        )
        session.write_json("parity_report.json", parity_result)
        if not parity_result["passed"]:
            raise RuntimeError(f"Remote evaluator parity check failed: {parity_result}")

    run_summary = run_evolve(
        RunSpec(
            initial_program=prog_p,
            evaluator=eval_p,
            config_path=config_path,
            iterations=iterations,
            seed=int(seed),
            out_dir=out_p / "run",
            sandbox=SandboxSpec(
                backend=sandbox,  # type: ignore[arg-type]
                eval_sandbox=eval_sandbox,  # type: ignore[arg-type]
                eval_image=eval_image,
                atespace=atespace,
            ),
            generator=GeneratorSpec(
                mode=mode,  # type: ignore[arg-type]
                base_url=effective_backend_url,
                api_key=api_key,
                swarm_agents=eff_swarm_agents,
                role_counts=role_counts,
                synthesizer_role=synthesizer_role,
                ensemble_path=ens_p,
                manage_proxy=manage_proxy,
                proxy_cache_dir=proxy_cache_dir,
                proxy_remote_hf_passthrough=proxy_remote_hf_passthrough,
                max_token_budget=max_token_budget,
                msgboard=msgboard,
                preflight_evaluator=True,
            ),
            telemetry=TelemetrySpec(run_id=run_id),
        )
    )
    record = {
        "schema": "wsp-ensemble-eval-result/v1",
        "manifest": session.manifest,
        "parity_report": parity_result,
        "run_summary": run_summary,
    }
    session.write_json("eval_result.json", record)
    return record


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run a reproducible wsp-ensemble/v1 developer benchmark via run_evolve."
    )
    p.add_argument("--ensemble", required=True)
    p.add_argument("--initial-program", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--image-digest", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", choices=("vllm", "pi", "swarm"), default="swarm")
    p.add_argument("--sandbox", choices=("local", "docker", "substrate"), default="local")
    p.add_argument("--eval-sandbox", choices=("auto", "none", "docker", "substrate"), default="auto")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--swarm-agents", type=int, default=None)
    p.add_argument("--synthesizer-role", default="")
    p.add_argument("--manage-proxy", action="store_true")
    p.add_argument("--proxy-remote-hf-passthrough", action="store_true")
    p.add_argument("--max-token-budget", type=int, default=None)
    p.add_argument("--msgboard", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--invalid-fixture", default=None)
    p.add_argument("--require-remote-parity", action="store_true")
    p.add_argument("--eval-image", default="python:3.12-slim")
    p.add_argument("--atespace", default="default")
    p.add_argument("--run-id", default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_cli().parse_args(argv)
    res = run_ensemble_eval(
        ensemble_path=args.ensemble,
        initial_program=args.initial_program,
        evaluator=args.evaluator,
        out_dir=args.out_dir,
        model_revision=args.model_revision,
        image_digest=args.image_digest,
        seed=args.seed,
        mode=args.mode,
        sandbox=args.sandbox,
        eval_sandbox=args.eval_sandbox,
        base_url=args.base_url,
        api_key=args.api_key,
        config_path=args.config,
        iterations=args.iterations,
        swarm_agents=args.swarm_agents,
        synthesizer_role=args.synthesizer_role,
        manage_proxy=args.manage_proxy,
        proxy_remote_hf_passthrough=args.proxy_remote_hf_passthrough,
        max_token_budget=args.max_token_budget,
        msgboard=args.msgboard,
        allow_dirty=args.allow_dirty,
        invalid_fixture=args.invalid_fixture,
        require_remote_parity=args.require_remote_parity,
        eval_image=args.eval_image,
        atespace=args.atespace,
        run_id=args.run_id,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
