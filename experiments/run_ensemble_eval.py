#!/usr/bin/env python3
"""Thin developer benchmark driver consuming `wsp_workbench.evolution.runner.run_evolve`.

Supports mutually exclusive `--ensemble PATH` (static/random-control Ensemble
manifest) and `--base-model ID` (explicitly binding every worker and synthesizer
to the untouched base checkpoint with identical prompts/roles/decoding/budget).

Preserves `experiments/py_campaign_runner.py` and `experiments/run_campaign.py`
intact for historical replication while providing a single shared execution path
for `wsp-ensemble/v1` evaluations (ADR-0003 & ADR-0005).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import uuid
from collections import Counter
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
        # An invalid fixture MUST fail on BOTH graders AND agree within tolerance on score;
        # unexpected dual success must fail closed.
        inv_ok = (
            bool(inv_res["local_failed"])
            and bool(inv_res["remote_failed"])
            and (abs(inv_res["delta"]) <= tol)
        )
        out["invalid"] = {**inv_res, "agreement_ok": bool(inv_ok)}
        out["passed"] = bool(valid_res["passed"] and inv_ok)
    return out


def expected_cartridge_names(
    ens: Any,
    *,
    remote_hf_passthrough: bool = False,
) -> tuple[dict[str, str], dict[str, str]]:
    """Compute exact expected `lora_name` (when deterministic offline) and slug prefix per route.

    Accepts either a `SwarmSpec` (`wsp-swarm/v1`) or an `EnsembleSpec`
    (`wsp-ensemble/v1`, wrapped internally via `SwarmSpec.from_ensemble`).
    Returns `(exact_lora_by_route, slug_prefix_by_route)`.
    """
    from wsp_workbench.serving.cartridge_id import (
        derive_cartridge_identity,
        format_lora_name,
        safe_slug,
    )
    from wsp_workbench.serving.routes import derive_hf_passthrough_identity
    from wsp_workbench.serving.swarm import SwarmSpec

    swarm = ens if isinstance(ens, SwarmSpec) else SwarmSpec.from_ensemble(ens)
    exact: dict[str, str] = {}
    prefixes: dict[str, str] = {}
    for route, spec in swarm.to_route_specs().items():
        prefixes[route] = f"{safe_slug(route)}-"
        if remote_hf_passthrough and spec.uri:
            _repo_id, _digest, lora_name = derive_hf_passthrough_identity(route, spec.uri)
            exact[route] = lora_name
        elif spec.path:
            p = Path(spec.path)
            if p.is_dir():
                exact[route] = derive_cartridge_identity(route, p).lora_name
        elif spec.recipe:
            from wsp_workbench.weights.catalog import resolve_recipe_ref

            digest = resolve_recipe_ref(spec.recipe).recipe.canonical_sha256()
            exact[route] = format_lora_name(route, digest)
    return exact, prefixes


def verify_trace_model_ids(
    *,
    arm_kind: str,
    events_path: Path,
    cartridge_events_path: Path | None,
    expected_base_model: str | None = None,
    expected_routes: set[str] | None = None,
    expected_exact_cartridges: dict[str, str] | None = None,
    expected_cartridge_prefixes: dict[str, str] | None = None,
    mutable_routes: set[str] | None = None,
    authorized_cartridges: dict[str, set[str]] | None = None,
    manage_proxy: bool = False,
    proxy_requests: int = 0,
    run_id: str = "",
    require: bool = True,
) -> dict[str, Any]:
    """Assert observed LLM trace model IDs, cartridge identities, and counts match the declared arm."""
    auth_models: list[str] = []
    auth_run_ids: set[str] = set()
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("name") == "wsp.auth_proxy.request":
                rec_run = str(rec.get("wsp.run_id") or rec.get("evoswarm.run_id") or "")
                if run_id and rec_run and rec_run != run_id:
                    continue
                auth_models.append(str(rec.get("model") or ""))
                if rec_run:
                    auth_run_ids.add(rec_run)

    cp_pairs: list[tuple[str, str]] = []
    if cartridge_events_path is not None and cartridge_events_path.is_file():
        for line in cartridge_events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("name") in ("wsp.chat.completions", "wsp.completions"):
                cp_pairs.append(
                    (
                        str(rec.get("gen_ai.request.model") or ""),
                        str(rec.get("wsp.cartridge") or ""),
                    )
                )

    cp_models = [m for m, _ in cp_pairs]
    cp_cartridges = [c for _, c in cp_pairs]
    exact_map = dict(expected_exact_cartridges or {})
    prefix_map = dict(expected_cartridge_prefixes or {})

    failures: list[str] = []
    if run_id and auth_run_ids and auth_run_ids != {run_id}:
        failures.append(
            f"Observed unexpected run_ids in auth_proxy traces: {sorted(auth_run_ids)} (expected {run_id!r})."
        )

    if arm_kind == "base_model":
        assert expected_base_model is not None
        if cp_pairs:
            failures.append(
                f"Base-model arm unexpectedly routed {len(cp_pairs)} calls through CartridgeProxy."
            )
        bad_models = sorted({m for m in auth_models if m != expected_base_model})
        if bad_models:
            failures.append(
                f"Base-model arm observed non-base models in auth_proxy traces: {bad_models} "
                f"(expected {expected_base_model!r})."
            )
        if require and not auth_models:
            failures.append(
                f"Base-model arm missing auth_proxy request spans in {events_path} "
                f"(proxy_requests={proxy_requests})."
            )
        if require and len(auth_models) != int(proxy_requests):
            failures.append(
                f"Base-model arm trace count mismatch: auth_proxy_spans={len(auth_models)} "
                f"vs proxy_stats.requests={int(proxy_requests)}."
            )
    else:
        allowed = set(expected_routes or ())
        bad_auth = sorted({m for m in auth_models if m not in allowed})
        if bad_auth:
            failures.append(
                f"Ensemble arm observed unexpected models in auth_proxy traces: {bad_auth} "
                f"(allowed={sorted(allowed)})."
            )
        if manage_proxy:
            bad_cp_models = sorted({m for m in cp_models if m not in allowed})
            if bad_cp_models:
                failures.append(
                    f"Ensemble arm observed unexpected routes in CartridgeProxy traces: {bad_cp_models} "
                    f"(allowed={sorted(allowed)})."
                )
            for route, cart in cp_pairs:
                if not cart or cart == "base":
                    failures.append(
                        f"Ensemble route {route!r} served missing/base cartridge {cart!r}."
                    )
                    continue
                if route in exact_map:
                    if route in set(mutable_routes or ()):
                        allowed_for_route = {exact_map[route]} | set(
                            (authorized_cartridges or {}).get(route, ())
                        )
                        if cart not in allowed_for_route:
                            failures.append(
                                f"Mutable route {route!r} served unauthorized cartridge {cart!r} "
                                f"(allowed={sorted(allowed_for_route)})."
                            )
                    elif cart != exact_map[route]:
                        failures.append(
                            f"Ensemble route {route!r} served cartridge {cart!r} "
                            f"instead of expected {exact_map[route]!r}."
                        )
                elif route in prefix_map:
                    expected_re = re.compile(rf"^{re.escape(prefix_map[route])}[0-9a-f]{{8}}$")
                    if not expected_re.fullmatch(cart):
                        failures.append(
                            f"Ensemble route {route!r} served unexpected cartridge identity {cart!r} "
                            f"(expected exact {prefix_map[route]}<8-hex>)."
                        )
            # Reject identical cartridge served across two distinct routes (swapped/collapsed adapter)
            # AND reject multiple distinct cartridges served under any frozen/static route.
            mut_set = set(mutable_routes or ())
            carts_by_route: dict[str, set[str]] = {}
            for route, cart in cp_pairs:
                if route in allowed and cart and cart != "base":
                    carts_by_route.setdefault(route, set()).add(cart)
            for route in sorted(carts_by_route):
                if route not in mut_set and len(carts_by_route[route]) > 1:
                    failures.append(
                        f"Frozen/static Ensemble route {route!r} served multiple distinct cartridges: "
                        f"{sorted(carts_by_route[route])}."
                    )
            seen_cart_owner: dict[str, str] = {}
            for route in sorted(carts_by_route):
                for cart in sorted(carts_by_route[route]):
                    if cart in seen_cart_owner and seen_cart_owner[cart] != route:
                        failures.append(
                            f"Cartridge {cart!r} shared across distinct routes "
                            f"{seen_cart_owner[cart]!r} and {route!r}."
                        )
                    seen_cart_owner[cart] = route
            if require and not cp_pairs:
                failures.append(
                    f"Ensemble arm with manage_proxy=True missing CartridgeProxy spans in {cartridge_events_path}."
                )
            if require and len(cp_pairs) != int(proxy_requests):
                failures.append(
                    f"Ensemble arm CartridgeProxy count mismatch: cartridge_spans={len(cp_pairs)} "
                    f"vs proxy_stats.requests={int(proxy_requests)}."
                )
            if Counter(auth_models) != Counter(cp_models):
                failures.append(
                    f"Cross-proxy route mismatch: auth_proxy={dict(Counter(auth_models))} "
                    f"vs cartridge_proxy={dict(Counter(cp_models))}."
                )
        if require and not auth_models:
            failures.append(
                f"Ensemble arm missing auth_proxy request spans in {events_path} "
                f"(proxy_requests={proxy_requests})."
            )
        if require and len(auth_models) != int(proxy_requests):
            failures.append(
                f"Ensemble arm auth_proxy count mismatch: auth_proxy_spans={len(auth_models)} "
                f"vs proxy_stats.requests={int(proxy_requests)}."
            )

    return {
        "passed": not failures,
        "required": bool(require),
        "run_id": run_id,
        "arm_kind": arm_kind,
        "proxy_stats_requests": int(proxy_requests),
        "auth_proxy_requests_seen": len(auth_models),
        "observed_auth_models": sorted(set(auth_models)),
        "cartridge_proxy_requests_seen": len(cp_pairs),
        "observed_cartridge_routes": sorted(set(cp_models)),
        "observed_cartridges": sorted(set(cp_cartridges)),
        "expected_exact_cartridges": exact_map,
        "failures": failures,
    }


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


def _parse_role_counts(items: list[str] | None) -> dict[str, int] | None:
    if not items:
        return None
    out: dict[str, int] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected --role-count entry role=count, got {raw!r}.")
        k, v = raw.split("=", 1)
        role = k.strip()
        if not role:
            raise ValueError(f"Empty role name in --role-count {raw!r}.")
        out[role] = int(v.strip())
    return out


def run_ensemble_eval(
    *,
    swarm_path: Path | str | None = None,
    ensemble_path: Path | str | None = None,
    base_model: str | None = None,
    prompt_template_ensemble: Path | str | None = None,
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
    enable_thinking: bool | None = None,
    adaptation_arm: str = "static",
    adaptation_schedule_ticks: list[int] | None = None,
    manage_proxy: bool = False,
    proxy_cache_dir: Path | str | None = None,
    proxy_remote_hf_passthrough: bool = False,
    max_token_budget: int | None = None,
    msgboard: bool = False,
    allow_dirty: bool = False,
    repo_dir: Path | str | None = None,
    invalid_fixture: Path | str | None = None,
    require_remote_parity: bool = False,
    require_trace_verification: bool = True,
    eval_image: str = "python:3.12-slim",
    atespace: str = "default",
    run_id: str = "",
) -> dict[str, Any]:
    """Run one reproducible Ensemble or untouched-base evaluation through `run_evolve`."""
    from wsp_workbench.evolution.runner import (
        GeneratorSpec,
        RunSpec,
        SandboxSpec,
        TelemetrySpec,
        resolve_eval_sandbox,
        run_evolve,
    )
    from wsp_workbench.serving.ensemble import EnsembleSpec, load_ensemble
    from wsp_workbench.serving.swarm import (
        DEFAULT_ROLES,
        KNOWN_ROLE_PROMPTS,
        SwarmSpec,
        load_swarm_input,
        resolve_role_roster,
        save_swarm,
    )

    clean_base_model = (base_model or "").strip()
    has_swarm = swarm_path is not None
    has_ensemble = ensemble_path is not None
    has_base = bool(clean_base_model)
    if sum((has_swarm, has_ensemble, has_base)) != 1:
        raise ValueError(
            "Provide exactly one of swarm_path (--swarm), ensemble_path (--ensemble), "
            "or base_model (--base-model)."
        )

    prog_p = Path(initial_program)
    eval_p = Path(evaluator)
    out_p = Path(out_dir)
    eff_eval_sb = resolve_eval_sandbox(sandbox, eval_sandbox)  # type: ignore[arg-type]

    swarm: SwarmSpec | None = None
    ens: EnsembleSpec | None = None
    tmpl_ens: EnsembleSpec | None = None
    tmpl_swarm: SwarmSpec | None = None
    gen_swarm_path: Path | None = None
    gen_ensemble_path: Path | None = None
    gen_model: str | None = None
    gen_synth_model = ""
    gen_role_models: dict[str, str] | None = None
    expected_routes: set[str] | None = None

    if adaptation_arm not in ("static", "guided", "placebo"):
        raise ValueError(
            f"Unsupported adaptation_arm {adaptation_arm!r}; choose 'static', 'guided', or 'placebo'."
        )
    if adaptation_arm != "static":
        if not (has_swarm or has_ensemble):
            raise ValueError(f"adaptation_arm={adaptation_arm!r} requires ensemble_path or swarm_path.")
        if not manage_proxy:
            raise ValueError(f"adaptation_arm={adaptation_arm!r} requires manage_proxy=True.")
        raise NotImplementedError(
            f"Online adaptation execution for adaptation_arm={adaptation_arm!r} is not yet "
            "wired into run_ensemble_eval; use adaptation_arm='static' until the steward "
            "execution loop and authorized swap-transition ledger land."
        )

    if has_swarm or has_ensemble:
        if prompt_template_ensemble is not None:
            raise ValueError(
                "prompt_template_ensemble is only valid with base_model (--base-model)."
            )
        swarm, input_kind = load_swarm_input(
            swarm_path=swarm_path,
            ensemble_path=ensemble_path,
        )
        assert swarm is not None
        if input_kind == "swarm":
            gen_swarm_path = Path(swarm_path)  # type: ignore[arg-type]
        else:
            gen_ensemble_path = Path(ensemble_path)  # type: ignore[arg-type]
        if swarm.is_single_ensemble:
            ens = swarm.single_ensemble
            arm_kind = "ensemble"
        else:
            arm_kind = "swarm"
        if adaptation_arm != "static" and not swarm.mutable_roles():
            raise ValueError(
                f"adaptation_arm={adaptation_arm!r} requires at least one mutable role in "
                f"{'ensemble ' + repr(ens.name) if ens is not None else 'swarm ' + repr(swarm.name)}."
            )
        roster = resolve_role_roster(
            swarm=swarm,
            role_counts=role_counts,
            swarm_agents=swarm_agents,
            synthesizer_role=synthesizer_role,
        )
        expected_routes = set(swarm.role_route_map().values())
        eff_swarm_agents = roster.agent_count
    else:
        if manage_proxy or proxy_remote_hf_passthrough:
            raise ValueError(
                "base_model arm cannot enable manage_proxy or proxy_remote_hf_passthrough."
            )
        arm_kind = "base_model"
        gen_model = clean_base_model
        gen_synth_model = clean_base_model
        if prompt_template_ensemble is not None:
            gen_ensemble_path = Path(prompt_template_ensemble)
            tmpl_ens = load_ensemble(gen_ensemble_path)
            tmpl_swarm = SwarmSpec.from_ensemble(tmpl_ens)
            roster = resolve_role_roster(
                swarm=tmpl_swarm,
                role_counts=role_counts,
                swarm_agents=swarm_agents,
                default_model=clean_base_model,
                synthesizer_role=synthesizer_role,
                synthesizer_model=clean_base_model,
            )
            gen_role_models = roster.role_models
            eff_swarm_agents = roster.agent_count
        else:
            if synthesizer_role.strip():
                raise ValueError(
                    "synthesizer_role with base_model requires prompt_template_ensemble."
                )
            if mode == "swarm":
                base_roles = (
                    [(name, KNOWN_ROLE_PROMPTS[name]) for name in sorted(role_counts)]
                    if role_counts and all(name in KNOWN_ROLE_PROMPTS for name in role_counts)
                    else DEFAULT_ROLES
                )
                roster = resolve_role_roster(
                    roles=base_roles,
                    role_counts=role_counts,
                    swarm_agents=swarm_agents,
                    default_model=clean_base_model,
                )
                gen_role_models = roster.role_models
                eff_swarm_agents = roster.agent_count
            else:
                eff_swarm_agents = int(swarm_agents) if swarm_agents is not None else 1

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
        "arm_kind": arm_kind,
        "base_model": clean_base_model if arm_kind == "base_model" else "",
        "ensemble_name": ens.name if ens is not None else "",
        "ensemble_sha256": ens.canonical_sha256() if ens is not None else "",
        "prompt_template_ensemble_sha256": tmpl_ens.canonical_sha256() if tmpl_ens is not None else "",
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
        "enable_thinking": enable_thinking,
        "adaptation_arm": adaptation_arm,
        "adaptation_schedule_ticks": list(adaptation_schedule_ticks)
        if adaptation_schedule_ticks is not None
        else None,
        "manage_proxy": bool(manage_proxy),
        "proxy_remote_hf_passthrough": bool(proxy_remote_hf_passthrough),
        "msgboard": bool(msgboard),
        "max_token_budget": max_token_budget,
        "seed": int(seed),
    }
    if has_swarm and swarm is not None:
        prereg_cfg["swarm_name"] = swarm.name
        prereg_cfg["swarm_sha256"] = swarm.canonical_sha256()
        prereg_cfg["ensemble_count"] = len(swarm.ensembles)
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

    # Isolate trace JSONL files per invocation so stale files from a previous
    # matching-manifest resume can never satisfy current-run trace verification.
    effective_run_id = run_id.strip() or uuid.uuid4().hex[:8]
    inv_trace_dir = out_p / "traces" / f"{effective_run_id}-{uuid.uuid4().hex[:8]}"
    inv_trace_dir.mkdir(parents=True, exist_ok=True)
    events_path = inv_trace_dir / "events.jsonl"
    cartridge_events_path = inv_trace_dir / "cartridge_proxy_events.jsonl"

    exact_carts: dict[str, str] = {}
    prefix_carts: dict[str, str] = {}
    if swarm is not None and manage_proxy:
        exact_carts, prefix_carts = expected_cartridge_names(
            swarm, remote_hf_passthrough=bool(proxy_remote_hf_passthrough)
        )

    # Freeze the exact preregistered SwarmSpec snapshot (and persist an auditable copy
    # inside this invocation's directory) so edits to external YAML files after
    # CampaignSession.open() cannot diverge from executed prompts/routes.
    active_swarm: SwarmSpec | None = swarm if swarm is not None else tmpl_swarm
    if active_swarm is not None:
        save_swarm(active_swarm, inv_trace_dir / "preregistered_swarm.yaml")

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
                model=gen_model,
                base_url=effective_backend_url,
                api_key=api_key,
                enable_thinking=enable_thinking,
                swarm_agents=eff_swarm_agents,
                role_models=gen_role_models,
                role_counts=role_counts,
                synthesizer_model=gen_synth_model,
                synthesizer_role=synthesizer_role,
                swarm_path=gen_swarm_path,
                ensemble_path=gen_ensemble_path,
                resolved_swarm=active_swarm,
                manage_proxy=manage_proxy,
                proxy_cache_dir=proxy_cache_dir,
                proxy_remote_hf_passthrough=proxy_remote_hf_passthrough,
                max_token_budget=max_token_budget,
                msgboard=msgboard,
                preflight_evaluator=True,
            ),
            telemetry=TelemetrySpec(run_id=effective_run_id, events_jsonl=events_path),
            preserve_zero_candidate_outcome=True,
        )
    )
    if (
        active_swarm is not None
        and "swarm_sha256" in run_summary
        and run_summary["swarm_sha256"] != active_swarm.canonical_sha256()
    ):
        raise RuntimeError(
            "Executed swarm_sha256 diverged from preregistered SwarmSpec: "
            f"executed={str(run_summary['swarm_sha256'])[:12]!r} "
            f"vs preregistered={active_swarm.canonical_sha256()[:12]!r}."
        )
    mutable_route_set = (
        {swarm.role_route_map()[r] for r in swarm.mutable_roles()}
        if (swarm is not None and adaptation_arm != "static")
        else set()
    )
    proxy_stats = run_summary.get("proxy_stats") or {}
    trace_assertion = verify_trace_model_ids(
        arm_kind=arm_kind,
        events_path=events_path,
        cartridge_events_path=cartridge_events_path,
        expected_base_model=clean_base_model if arm_kind == "base_model" else None,
        expected_routes=expected_routes,
        expected_exact_cartridges=exact_carts,
        expected_cartridge_prefixes=prefix_carts,
        mutable_routes=mutable_route_set,
        manage_proxy=manage_proxy,
        proxy_requests=int(proxy_stats.get("requests", 0) or 0),
        run_id=effective_run_id,
        require=bool(require_trace_verification),
    )
    session.write_json("trace_model_assertion.json", trace_assertion)
    if not trace_assertion["passed"]:
        raise RuntimeError(f"Trace model-ID assertion failed: {trace_assertion['failures']}")

    record = {
        "schema": "wsp-ensemble-eval-result/v1",
        "manifest": session.manifest,
        "parity_report": parity_result,
        "trace_model_assertion": trace_assertion,
        "run_summary": run_summary,
    }
    session.write_json("eval_result.json", record)
    return record


_EQUIVALENCE_CONFIG_KEYS = (
    "config_file_sha256",
    "evaluator_sha256",
    "initial_program_sha256",
    "iterations",
    "enable_thinking",
    "mode",
    "sandbox",
    "eval_sandbox",
    "eval_image",
    "max_token_budget",
    "msgboard",
    "synthesizer_role",
    "swarm_agents",
    "role_counts",
    "adaptation_arm",
)
_EQUIVALENCE_REQUIRED_NONEMPTY_CONFIG_KEYS = (
    "arm_kind",
    "config_file_sha256",
    "evaluator_sha256",
    "initial_program_sha256",
    "mode",
    "sandbox",
    "eval_sandbox",
    "eval_image",
    "adaptation_arm",
)
_EQUIVALENCE_REQUIRED_NONNONE_CONFIG_KEYS = (
    "iterations",
    "enable_thinking",
    "msgboard",
    "swarm_agents",
)
_EQUIVALENCE_MANIFEST_KEYS = ("model_revision", "image_digest")


def verify_control_equivalence(
    records_or_manifests: list[dict[str, Any]],
    *,
    ensemble_specs: list[Any] | None = None,
    swarm_specs: list[Any] | None = None,
    require_same_seed: bool = True,
) -> dict[str, Any]:
    """Enforce matched, present control parameters across paired experimental arms.

    Accepts either `eval_result` dicts (containing `"manifest"`) or raw `manifest` dicts.
    Raises `ValueError` on any missing required field or mismatch so asymmetric comparisons
    fail closed. Supports `arm_kind` values `"base_model"`, `"ensemble"`, and `"swarm"`.
    """
    from wsp_workbench.serving.swarm import SwarmSpec

    if ensemble_specs is not None and swarm_specs is not None:
        raise ValueError("Provide at most one of ensemble_specs or swarm_specs.")
    provided_specs = swarm_specs if swarm_specs is not None else ensemble_specs

    if len(records_or_manifests) < 2:
        raise ValueError("verify_control_equivalence requires at least two arm records.")
    manifests = [
        r["manifest"] if isinstance(r.get("manifest"), dict) else r
        for r in records_or_manifests
    ]
    missing: list[str] = []
    for idx, m in enumerate(manifests):
        cfg = m.get("config")
        if not isinstance(cfg, dict):
            missing.append(f"arm[{idx}].config")
            continue
        for key in _EQUIVALENCE_CONFIG_KEYS:
            if key not in cfg:
                missing.append(f"arm[{idx}].config.{key}")
        for key in _EQUIVALENCE_REQUIRED_NONEMPTY_CONFIG_KEYS:
            val = cfg.get(key)
            if not isinstance(val, str) or not val.strip():
                missing.append(f"arm[{idx}].config.{key}(non-empty)")
        for key in _EQUIVALENCE_REQUIRED_NONNONE_CONFIG_KEYS:
            if cfg.get(key) is None:
                missing.append(f"arm[{idx}].config.{key}(non-None)")
        for key in _EQUIVALENCE_MANIFEST_KEYS:
            val = m.get(key)
            if not isinstance(val, str) or not val.strip():
                missing.append(f"arm[{idx}].{key}(non-empty)")
        arm_kind = cfg.get("arm_kind")
        if arm_kind not in ("base_model", "ensemble", "swarm"):
            missing.append(f"arm[{idx}].config.arm_kind(invalid={arm_kind!r})")
        elif arm_kind == "base_model":
            bm = cfg.get("base_model")
            if not isinstance(bm, str) or not bm.strip():
                missing.append(f"arm[{idx}].config.base_model(non-empty)")
        elif arm_kind == "swarm":
            sw_sha = cfg.get("swarm_sha256")
            if not isinstance(sw_sha, str) or not sw_sha.strip():
                missing.append(f"arm[{idx}].config.swarm_sha256(non-empty)")
        if require_same_seed and m.get("seed") is None:
            missing.append(f"arm[{idx}].seed")
    if missing:
        raise ValueError(f"Control equivalence check missing required fields: {missing}")

    mismatches: dict[str, list[Any]] = {}
    for key in _EQUIVALENCE_CONFIG_KEYS:
        vals = [(m.get("config") or {}).get(key) for m in manifests]
        if len({json.dumps(v, sort_keys=True) for v in vals}) > 1:
            mismatches[f"config.{key}"] = vals
    for key in _EQUIVALENCE_MANIFEST_KEYS:
        vals = [m.get(key) for m in manifests]
        if len({json.dumps(v, sort_keys=True) for v in vals}) > 1:
            mismatches[key] = vals
    if require_same_seed:
        vals = [m.get("seed") for m in manifests]
        if len({json.dumps(v, sort_keys=True) for v in vals}) > 1:
            mismatches["seed"] = vals
    base_models = [
        str((m.get("config") or {}).get("base_model") or "").strip()
        for m in manifests
        if (m.get("config") or {}).get("arm_kind") == "base_model"
    ]
    if len(set(base_models)) > 1:
        mismatches["config.base_model"] = base_models
    if provided_specs is None:
        if any((m.get("config") or {}).get("arm_kind") in ("ensemble", "swarm") for m in manifests):
            raise ValueError(
                "Control equivalence check requires ensemble_specs or swarm_specs when comparing "
                "ensemble/swarm arms so role prompts and base model specs are verified."
            )
    else:
        if len(provided_specs) != len(manifests):
            raise ValueError(
                f"ensemble_specs length ({len(provided_specs)}) must match arm count ({len(manifests)})."
            )
        norm_swarms: list[SwarmSpec] = []
        for idx, (m, spec) in enumerate(zip(manifests, provided_specs, strict=True)):
            cfg = m.get("config") or {}
            arm_kind = cfg.get("arm_kind")
            sw = spec if isinstance(spec, SwarmSpec) else SwarmSpec.from_ensemble(spec)
            norm_swarms.append(sw)
            if arm_kind == "swarm":
                recorded_sha = str(cfg.get("swarm_sha256") or "")
                sw_sha = sw.canonical_sha256()
                if not recorded_sha or sw_sha != recorded_sha:
                    raise ValueError(
                        f"arm[{idx}] swarm_specs SHA mismatch: spec={sw_sha[:12]} "
                        f"vs manifest swarm_sha256={recorded_sha[:12]!r}."
                    )
            elif arm_kind == "ensemble":
                if not sw.is_single_ensemble:
                    raise ValueError(
                        f"arm[{idx}] has arm_kind='ensemble' but spec {sw.name!r} "
                        f"owns {len(sw.ensembles)} ensembles."
                    )
                recorded_sha = str(cfg.get("ensemble_sha256") or "")
                ens_sha = sw.single_ensemble.canonical_sha256()
                if not recorded_sha or ens_sha != recorded_sha:
                    raise ValueError(
                        f"arm[{idx}] ensemble_specs SHA mismatch: spec={ens_sha[:12]} "
                        f"vs manifest ensemble_sha256={recorded_sha[:12]!r}."
                    )
                if cfg.get("swarm_sha256"):
                    recorded_sw_sha = str(cfg.get("swarm_sha256") or "")
                    sw_sha = sw.canonical_sha256()
                    if sw_sha != recorded_sw_sha:
                        raise ValueError(
                            f"arm[{idx}] swarm_sha256 mismatch: spec={sw_sha[:12]} "
                            f"vs manifest swarm_sha256={recorded_sw_sha[:12]!r}."
                        )
            else:
                if not sw.is_single_ensemble:
                    raise ValueError(
                        f"arm[{idx}] base_model prompt template must be a single Ensemble."
                    )
                recorded_sha = str(cfg.get("prompt_template_ensemble_sha256") or "")
                ens_sha = sw.single_ensemble.canonical_sha256()
                if not recorded_sha or ens_sha != recorded_sha:
                    raise ValueError(
                        f"arm[{idx}] base_model prompt_template_ensemble_sha256 mismatch: "
                        f"spec={ens_sha[:12]} vs manifest={recorded_sha[:12]!r}."
                    )
                recorded_base = str(cfg.get("base_model") or "").strip()
                expected_base = str(sw.single_ensemble.base_model.model_id or "").strip()
                if recorded_base != expected_base:
                    raise ValueError(
                        f"arm[{idx}] base_model mismatch: manifest config.base_model={recorded_base!r} "
                        f"vs ensemble_specs base_model.model_id={expected_base!r}."
                    )
        prompts = [sw.compile_role_prompts() for sw in norm_swarms]
        if len({json.dumps(p, sort_keys=True) for p in prompts}) > 1:
            mismatches["ensemble.role_prompts"] = [
                sorted(name for name, _prompt in p) for p in prompts
            ]
        # Verify consistent base_model (including revision) across all ensembles and arms.
        arm_bases: list[list[dict[str, Any]]] = []
        for idx, sw in enumerate(norm_swarms):
            sw.resolve_single_base_model_id()
            ens_bases = [e.base_model.model_dump() for e in sw.ensembles]
            unique_ens_bases = {json.dumps(b, sort_keys=True) for b in ens_bases}
            if len(unique_ens_bases) > 1:
                raise ValueError(
                    f"arm[{idx}] swarm {sw.name!r} has inconsistent base_model specs across ensembles: {ens_bases}."
                )
            arm_bases.append([ens_bases[0]])
        if len({json.dumps(b, sort_keys=True) for b in arm_bases}) > 1:
            mismatches["ensemble.base_model"] = [b[0] for b in arm_bases]
    if mismatches:
        raise ValueError(f"Control equivalence check failed across arms: {mismatches}")
    return {
        "passed": True,
        "arms_checked": len(manifests),
        "require_same_seed": bool(require_same_seed),
        "checked_config_keys": list(_EQUIVALENCE_CONFIG_KEYS),
        "checked_manifest_keys": list(_EQUIVALENCE_MANIFEST_KEYS),
        "checked_ensemble_prompts": provided_specs is not None,
    }


def recover_zero_candidate_eval_result(
    out_dir: Path | str,
    *,
    swarm_path: Path | str | None = None,
    ensemble_path: Path | str | None = None,
    base_model: str | None = None,
    require_remote_parity: bool = True,
) -> dict[str, Any]:
    """Verify and record a completed `0/N` valid-candidate run from existing artifacts.

    Fails closed if the run is dirty, parity failed, any HTTP/timeout error occurred,
    fewer than `N` HTTP-200 requests completed, trace model assertions fail, or the
    OpenEvolve log does not explicitly confirm `None of the N iterations produced a candidate program`.
    Preserves the original `manifest.json` untouched.
    """
    from wsp_workbench.evolution.runner import (
        _is_allowed_generation_failure,
        _strip_token_metadata,
        _summarize_proxy_trace,
        _validate_zero_candidate_log,
        extract_usage_totals,
    )
    from wsp_workbench.serving.ensemble import load_ensemble
    from wsp_workbench.serving.swarm import load_swarm

    if swarm_path is not None and ensemble_path is not None:
        raise ValueError("Provide at most one of swarm_path or ensemble_path.")

    out_p = Path(out_dir)
    manifest_path = out_p / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {out_p}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dirty") is not False:
        raise RuntimeError(f"Refusing to recover dirty run manifest in {out_p}")

    cfg = manifest.get("config") or {}
    arm_kind = str(cfg.get("arm_kind") or "")
    iterations = int(cfg.get("iterations") or 0)
    if iterations <= 0:
        raise RuntimeError(f"Invalid iterations={iterations} in {manifest_path}")

    parity_path = out_p / "parity_report.json"
    parity_result: dict[str, Any] | None = None
    if parity_path.is_file():
        parity_result = json.loads(parity_path.read_text(encoding="utf-8"))
    if require_remote_parity and (parity_result is None or not parity_result.get("passed")):
        raise RuntimeError(f"Parity check missing or failed in {out_p}")

    trace_files = sorted((out_p / "traces").glob("*/events.jsonl"))
    if len(trace_files) != 1:
        raise RuntimeError(
            f"Expected exactly 1 isolated traces/*/events.jsonl in {out_p}, "
            f"found {len(trace_files)} (refusing ambiguous recovery)."
        )
    events_path = trace_files[0]
    cartridge_events_path = events_path.with_name("cartridge_proxy_events.jsonl")

    seen_run_ids: set[str] = set()
    preflights: list[dict[str, Any]] = []
    prompt_toks = 0
    comp_toks = 0
    total_toks = 0
    for line_idx, line in enumerate(events_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Malformed JSON line {line_idx} in {events_path}: {exc}"
            ) from exc
        if not isinstance(rec, dict):
            raise RuntimeError(f"Non-object JSON line {line_idx} in {events_path}")
        span_rids: list[str] = []
        for rid_key in ("evoswarm.run_id", "wsp.run_id"):
            if rid_key in rec and rec.get(rid_key) is not None:
                raw_rid = rec.get(rid_key)
                if not isinstance(raw_rid, str) or not raw_rid or raw_rid != raw_rid.strip():
                    raise RuntimeError(
                        f"Non-canonical {rid_key}={raw_rid!r} on line {line_idx} of {events_path}"
                    )
                span_rids.append(raw_rid)
                seen_run_ids.add(raw_rid)
        if len(set(span_rids)) > 1:
            raise RuntimeError(
                f"Conflicting run_id fields on line {line_idx} of {events_path}: {span_rids}"
            )
        if rec.get("name") == "evoswarm.eval.candidate" and rec.get("evoswarm.eval_phase") == "preflight":
            if not span_rids:
                raise RuntimeError(f"Unattributed preflight span on line {line_idx} of {events_path}")
            if rec.get("eval_failed"):
                raise RuntimeError(f"Preflight evaluator failed in {events_path}")
            preflights.append(rec)
        elif rec.get("name") == "wsp.auth_proxy.request":
            if not span_rids:
                raise RuntimeError(
                    f"Unattributed auth_proxy request span on line {line_idx} of {events_path}"
                )
            prompt_toks += int(rec.get("prompt_tokens") or 0)
            comp_toks += int(rec.get("completion_tokens") or 0)
            total_toks += int(rec.get("total_tokens") or 0)
    if len(seen_run_ids) != 1:
        raise RuntimeError(
            f"Refusing to recover mixed or missing run_ids in {events_path}: {sorted(seen_run_ids)}"
        )
    run_id = next(iter(seen_run_ids))
    if len(preflights) != 1:
        raise RuntimeError(
            f"Expected exactly 1 preflight baseline span in {events_path}, found {len(preflights)}"
        )
    raw_score = preflights[0].get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise RuntimeError(
            f"Preflight baseline score must be numeric in {events_path}, got {raw_score!r}"
        )
    baseline_score = float(raw_score)
    if not math.isfinite(baseline_score):
        raise RuntimeError(
            f"Preflight baseline score must be finite in {events_path}, got {raw_score!r}"
        )

    trace_stats = _summarize_proxy_trace(str(events_path), run_id)
    if trace_stats["bad_lines"] > 0:
        raise RuntimeError(
            f"Refusing to recover run with malformed trace lines in {events_path}: {trace_stats}"
        )
    if trace_stats["http_errors"] > 0:
        raise RuntimeError(
            f"Refusing to recover run with infrastructure/HTTP errors in {events_path}: {trace_stats}"
        )
    if trace_stats["ok_requests"] != iterations:
        raise RuntimeError(
            f"Expected {iterations} ok proxy requests in {events_path}, got {trace_stats['ok_requests']}"
        )

    logs = sorted((out_p / "run" / "logs").glob("openevolve_*.log"))
    if len(logs) != 1:
        raise RuntimeError(
            f"Expected exactly 1 openevolve_*.log in {out_p / 'run' / 'logs'}, "
            f"found {len(logs)} (refusing ambiguous recovery)."
        )
    log_text = logs[0].read_text(encoding="utf-8")
    m = re.search(
        r"None of the\s+(\d+)\s+iterations produced a candidate program\.\s*Last error:\s*(.+)",
        log_text,
    )
    if not m:
        raise RuntimeError(f"Log {logs[0]} does not confirm completed zero-candidate search.")
    log_iters = int(m.group(1))
    last_error = _strip_token_metadata(m.group(2))
    if log_iters != iterations:
        raise RuntimeError(f"Log iteration count {log_iters} != manifest iterations {iterations}.")
    if not _is_allowed_generation_failure(last_error):
        raise RuntimeError(f"Refusing to recover disallowed failure reason: {last_error!r}")
    log_rejection = _validate_zero_candidate_log(log_text, iterations)
    if log_rejection is not None:
        raise RuntimeError(
            f"Refusing to recover run from {logs[0]}: {log_rejection}"
        )

    manage_proxy = bool(cfg.get("manage_proxy"))
    remote_hf = bool(cfg.get("proxy_remote_hf_passthrough"))
    expected_routes: set[str] | None = None
    exact_carts: dict[str, str] = {}
    prefix_carts: dict[str, str] = {}
    expected_base: str | None = None
    if arm_kind == "base_model":
        manifest_base = str(cfg.get("base_model") or "").strip()
        if not manifest_base:
            raise RuntimeError(f"Missing config.base_model in base_model manifest {manifest_path}")
        if base_model is not None and base_model.strip() and base_model.strip() != manifest_base:
            raise ValueError(
                f"Conflicting base_model override: caller passed {base_model.strip()!r}, "
                f"manifest recorded {manifest_base!r}."
            )
        expected_base = manifest_base
    elif arm_kind == "ensemble":
        if ensemble_path is None:
            raise ValueError("ensemble_path is required to recover an ensemble arm.")
        manifest_ens_sha = str(cfg.get("ensemble_sha256") or "").strip()
        if not manifest_ens_sha:
            raise RuntimeError(f"Missing config.ensemble_sha256 in ensemble manifest {manifest_path}")
        ens = load_ensemble(ensemble_path)
        actual_ens_sha = ens.canonical_sha256()
        if actual_ens_sha != manifest_ens_sha:
            raise ValueError(
                f"Ensemble SHA mismatch during recovery: loaded={actual_ens_sha[:12]} "
                f"vs manifest ensemble_sha256={manifest_ens_sha[:12]}."
            )
        expected_routes = set(ens.role_route_map().values())
        if manage_proxy:
            exact_carts, prefix_carts = expected_cartridge_names(
                ens, remote_hf_passthrough=remote_hf
            )
    elif arm_kind == "swarm":
        if swarm_path is None:
            raise ValueError("swarm_path is required to recover a swarm arm.")
        manifest_swarm_sha = str(cfg.get("swarm_sha256") or "").strip()
        if not manifest_swarm_sha:
            raise RuntimeError(f"Missing config.swarm_sha256 in swarm manifest {manifest_path}")
        sw = load_swarm(swarm_path)
        actual_swarm_sha = sw.canonical_sha256()
        if actual_swarm_sha != manifest_swarm_sha:
            raise ValueError(
                f"Swarm SHA mismatch during recovery: loaded={actual_swarm_sha[:12]} "
                f"vs manifest swarm_sha256={manifest_swarm_sha[:12]}."
            )
        expected_routes = set(sw.role_route_map().values())
        if manage_proxy:
            exact_carts, prefix_carts = expected_cartridge_names(
                sw, remote_hf_passthrough=remote_hf
            )
    else:
        raise RuntimeError(f"Unsupported arm_kind={arm_kind!r} in {manifest_path}")

    trace_assertion = verify_trace_model_ids(
        arm_kind=arm_kind,
        events_path=events_path,
        cartridge_events_path=cartridge_events_path if manage_proxy else None,
        expected_base_model=expected_base if arm_kind == "base_model" else None,
        expected_routes=expected_routes,
        expected_exact_cartridges=exact_carts,
        expected_cartridge_prefixes=prefix_carts,
        manage_proxy=manage_proxy,
        proxy_requests=trace_stats["requests"],
        run_id=run_id,
        require=True,
    )
    (out_p / "trace_model_assertion.json").write_text(
        json.dumps(trace_assertion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not trace_assertion["passed"]:
        raise RuntimeError(f"Trace model-ID assertion failed: {trace_assertion['failures']}")

    oe_totals = extract_usage_totals(out_p / "run")
    proxy_stats = {
        "requests": trace_stats["requests"],
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
        "blocked": 0,
        "estimated_usage_requests": 0,
    }
    run_summary: dict[str, Any] = {
        "run_id": run_id,
        "mode": cfg.get("mode"),
        "sandbox": cfg.get("sandbox"),
        "eval_sandbox": cfg.get("eval_sandbox"),
        "iterations": iterations,
        "iterations_completed": log_iters,
        "managed_proxy": manage_proxy,
        "outcome_status": "completed_zero_valid_candidates",
        "zero_valid_candidates": True,
        "valid_candidates": 0,
        "search_failure_reason": last_error,
        "truncations": trace_stats["truncations"],
        "baseline_score": baseline_score,
        "best_score": baseline_score,
        "best_generated_score": None,
        "improvement_over_baseline": 0.0,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
        "proxy_stats": proxy_stats,
        "token_accounting": {
            "source": "recovered_proxy_trace",
            "proxy_complete": total_toks > 0,
            "proxy_tokens": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": total_toks,
            },
            "openevolve_tokens": {
                "prompt_tokens": int(oe_totals.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(oe_totals.get("completion_tokens", 0) or 0),
                "total_tokens": int(oe_totals.get("total_tokens", 0) or 0),
            },
        },
        "recovered_from_artifacts": True,
        "seed": int(manifest["seed"]),
    }
    record = {
        "schema": "wsp-ensemble-eval-result/v1",
        "manifest": manifest,
        "parity_report": parity_result,
        "trace_model_assertion": trace_assertion,
        "run_summary": run_summary,
        "recovered_from_artifacts": True,
    }
    (out_p / "eval_result.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return record


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run a reproducible wsp-ensemble/v1 or untouched-base benchmark via run_evolve."
    )
    arm_group = p.add_mutually_exclusive_group(required=True)
    arm_group.add_argument("--swarm", default=None, help="Path to wsp-swarm/v1 manifest.")
    arm_group.add_argument(
        "--ensemble",
        default=None,
        help="Path to wsp-ensemble/v1 manifest (wrapped internally as a 1-Ensemble Swarm).",
    )
    arm_group.add_argument(
        "--base-model",
        default=None,
        help="Served base checkpoint ID for the untouched base control arm.",
    )
    p.add_argument(
        "--prompt-template-ensemble",
        default=None,
        help="Optional wsp-ensemble/v1 manifest used solely for matched role prompts in --base-model arm.",
    )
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
    p.add_argument("--role-count", action="append", default=None, help="Repeatable role=count.")
    p.add_argument("--synthesizer-role", default="")
    thinking_group = p.add_mutually_exclusive_group()
    thinking_group.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=None,
        help="Explicitly enable thinking mode (forwarded to GeneratorSpec.enable_thinking).",
    )
    thinking_group.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="Explicitly disable thinking mode (forwarded to GeneratorSpec.enable_thinking).",
    )
    p.add_argument(
        "--adaptation-arm",
        choices=("static", "guided", "placebo"),
        default="static",
        help="Adaptation control arm: static (default), guided, or placebo.",
    )
    p.add_argument("--manage-proxy", action="store_true")
    p.add_argument("--proxy-remote-hf-passthrough", action="store_true")
    p.add_argument("--max-token-budget", type=int, default=None)
    p.add_argument("--msgboard", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--invalid-fixture", default=None)
    p.add_argument("--require-remote-parity", action="store_true")
    p.add_argument("--skip-trace-verification", action="store_true")
    p.add_argument("--eval-image", default="python:3.12-slim")
    p.add_argument("--atespace", default="default")
    p.add_argument("--run-id", default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_cli().parse_args(argv)
    res = run_ensemble_eval(
        swarm_path=args.swarm,
        ensemble_path=args.ensemble,
        base_model=args.base_model,
        prompt_template_ensemble=args.prompt_template_ensemble,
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
        role_counts=_parse_role_counts(args.role_count),
        synthesizer_role=args.synthesizer_role,
        enable_thinking=args.enable_thinking,
        adaptation_arm=args.adaptation_arm,
        manage_proxy=args.manage_proxy,
        proxy_remote_hf_passthrough=args.proxy_remote_hf_passthrough,
        max_token_budget=args.max_token_budget,
        msgboard=args.msgboard,
        allow_dirty=args.allow_dirty,
        invalid_fixture=args.invalid_fixture,
        require_remote_parity=args.require_remote_parity,
        require_trace_verification=not args.skip_trace_verification,
        eval_image=args.eval_image,
        atespace=args.atespace,
        run_id=args.run_id,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
