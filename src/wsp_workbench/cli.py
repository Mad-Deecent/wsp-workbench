"""Unified thin CLI (`wsp`) for wsp-workbench.

Keep module import time strictly free of heavy optional dependencies (`torch`,
`numpy`, `openevolve`, `legion`, `mcp`). Each command imports its backend lazily
and reports an actionable install hint when an optional extra is missing.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

app = typer.Typer(
    name="wsp",
    help=(
        "Unified CLI for zero-training weight-space LoRA cartridges, "
        "multi-LoRA serving, and sandboxed evolutionary swarms."
    ),
    no_args_is_help=True,
)
weights_app = typer.Typer(
    help="Inspect, validate, compile, and publish weight-space LoRA cartridges.",
    no_args_is_help=True,
)
serve_app = typer.Typer(
    help="Serve and hot-swap LoRA cartridges behind a decoupled routing proxy.",
    no_args_is_help=True,
)
swarm_app = typer.Typer(
    help="Validate, run, and recommend 1:1 Legion spec.yaml and OpenEvolve configs.",
    no_args_is_help=True,
)
sandbox_app = typer.Typer(
    help="Manage sandbox lifecycle and garbage collection.",
    no_args_is_help=True,
)
app.add_typer(weights_app, name="weights")
app.add_typer(serve_app, name="serve")
app.add_typer(swarm_app, name="swarm")
app.add_typer(sandbox_app, name="sandbox")

_CATALOG_HELP = (
    "Catalog source: bundled default, local dir/catalog.json, "
    "github:owner/repo[@ref][:subdir], or http(s):// URL (env: WSP_CATALOG)."
)

_QUICKSTART_INITIAL = """\
# EVOLVE-BLOCK-START
def search_minimum(func, bounds=(-5.0, 5.0), steps=200):
    \"\"\"Return (x, y) minimizing func(x, y) within bounds.\"\"\"
    lo, hi = bounds
    best_x, best_y = 0.0, 0.0
    best_val = func(best_x, best_y)
    span = hi - lo
    side = max(2, int(steps ** 0.5))
    for i in range(side):
        for j in range(side):
            x = lo + span * i / (side - 1)
            y = lo + span * j / (side - 1)
            val = func(x, y)
            if val < best_val:
                best_x, best_y, best_val = x, y, val
    return best_x, best_y
# EVOLVE-BLOCK-END
"""

_QUICKSTART_EVALUATOR = """\
import importlib.util
import math


def _objective(x: float, y: float) -> float:
    return math.sin(x) * math.cos(y) + math.sin(x * y) + (x * x + y * y) / 20.0


def evaluate(program_path: str) -> dict:
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        x, y = mod.search_minimum(_objective, bounds=(-5.0, 5.0), steps=200)
        x = max(-5.0, min(5.0, float(x)))
        y = max(-5.0, min(5.0, float(y)))
        val = _objective(x, y)
        return {"combined_score": -val, "objective_value": val}
    except Exception as exc:
        return {"combined_score": -100.0, "error": str(exc)}
"""


def _fail(exc: BaseException, *, code: int = 1) -> None:
    typer.echo(f"wsp error: {exc}", err=True)
    raise typer.Exit(code=code) from exc


def _resolve_catalog(catalog: str) -> str | None:
    raw = (catalog or os.environ.get("WSP_CATALOG", "")).strip()
    return raw or None


def _parse_kv_list(items: list[str] | None, *, flag: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in items or []:
        if "=" not in raw:
            raise typer.BadParameter(f"Invalid {flag} {raw!r}: expected 'key=value' format.")
        k, v = raw.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise typer.BadParameter(
                f"Invalid {flag} {raw!r}: both key and value must be non-empty."
            )
        parsed[k] = v
    return parsed


def _require_compile_weights():
    try:
        from wsp_workbench.weights import core as weights_core
        from wsp_workbench.weights import exporters as weights_exporters
    except ImportError as exc:
        raise ImportError(
            "Weight compilation requires optional extra 'compile': "
            "install 'wsp-workbench[compile]'"
        ) from exc
    return weights_core, weights_exporters


# ---------------------------------------------------------------------------
# wsp weights
# ---------------------------------------------------------------------------


@weights_app.command("check")
def weights_check_cmd(
    base: Annotated[str, typer.Argument(help="Base model path or Hugging Face repo ID.")],
    donors: Annotated[
        list[str],
        typer.Argument(help="One or more donor checkpoint paths or HF repo IDs."),
    ],
    topk: Annotated[int, typer.Option()] = 64,
    device: Annotated[str, typer.Option()] = "auto",
    json_out: Annotated[str, typer.Option("--json", help="Optional output JSON report path.")] = "",
) -> None:
    """Run streaming ABI and spectral compatibility gate."""
    try:
        weights_core, _ = _require_compile_weights()
        report = weights_core.check_compatibility(base, donors, topk=topk, device=device)
    except Exception as exc:
        _fail(exc)

    base_mt = f", model_type={report.base_model_type}" if report.base_model_type else ""
    base_src = (
        f", arch_source={report.base_arch_source}"
        if report.base_arch_source != "exact_model_type"
        else ""
    )
    typer.echo(
        f"Base: {report.base_id} (arch_family={report.arch_family}{base_mt}{base_src}, "
        f"auto_lora_dtype={report.recommended_lora_dtype})"
    )
    for d in report.donors:
        tag = d.verdict.upper()
        d_mt = f", model_type={d.model_type}" if d.model_type else ""
        d_src = f", source={d.arch_source}" if d.arch_source != "exact_model_type" else ""
        typer.echo(
            f"  [{tag:6s}] {d.donor_id} (arch_family={d.arch_family}{d_mt}{d_src}): "
            f"rel_fro={d.mean_rel_fro*100:.4f}% "
            f"embed={d.embed_mean_rel_fro*100:.4f}% lm_head={d.lm_head_mean_rel_fro*100:.4f}% "
            f"stable_rank={d.mean_stable_rank:.2f} top16={d.mean_top16_energy*100:.1f}%"
        )
        for r in d.reasons:
            typer.echo(f"           - {r}")
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        typer.echo(f"Saved report -> {out_p}")
    if report.overall_verdict == "red":
        raise typer.Exit(code=2)


@weights_app.command("cache-basis")
def weights_cache_basis_cmd(
    base: Annotated[str, typer.Option("--base", help="Base model path or HF repo ID.")],
    donor: Annotated[str, typer.Option("--donor", help="Donor model path or HF repo ID.")],
    out: Annotated[str, typer.Option("--out", help="Output directory for cached SVD basis.")],
    rank: Annotated[int, typer.Option("--rank")] = 64,
    device: Annotated[str, typer.Option("--device")] = "auto",
    force: Annotated[bool, typer.Option("--force")] = False,
) -> None:
    """Cache top-k SVD basis for a base->donor pair."""
    try:
        weights_core, _ = _require_compile_weights()
        res = weights_core.cache_donor_basis(
            base_model=base,
            donor_model=donor,
            out_dir=out,
            rank=rank,
            device=device,
            force=force,
        )
    except Exception as exc:
        _fail(exc)
    typer.echo(f"Cached top-{rank} SVD basis -> {res}")


@weights_app.command("list-recipes")
def weights_list_recipes_cmd(
    catalog: Annotated[str, typer.Option("--catalog", help=_CATALOG_HELP)] = "",
) -> None:
    """List recipes from a catalog (defaults to bundled recipes/)."""
    from wsp_workbench.weights.catalog import list_catalog_recipes

    try:
        entries = list_catalog_recipes(catalog=_resolve_catalog(catalog))
    except Exception as exc:
        _fail(exc)
    if not entries:
        typer.echo("No bundled recipes found.")
        return
    typer.echo(f"{'SLUG':44s} {'RANK':>4s} {'DONORS':>6s} {'GATE':>10s}")
    typer.echo("-" * 68)
    for e in entries:
        if e.scorecard is None:
            gate = "unscored"
        else:
            fails = e.scorecard.verify_scorecard_gates(e.recipe)
            gate = "PASS" if not fails else "PRESET"
        typer.echo(f"{e.slug:44s} {e.recipe.max_rank:4d} {len(e.recipe.donors):6d} {gate:>10s}")


@weights_app.command("validate-recipe")
def weights_validate_recipe_cmd(
    recipe: Annotated[str, typer.Argument(help="Recipe slug, local path, or http(s):// URL.")],
    catalog: Annotated[str, typer.Option("--catalog", help=_CATALOG_HELP)] = "",
    scorecard: Annotated[str | None, typer.Option("--scorecard")] = None,
    require_scorecard_gates: Annotated[
        bool,
        typer.Option(
            "--require-scorecard-gates",
            help="Fail unless scorecard.json passes all catalog scorecard gates.",
        ),
    ] = False,
    require_metadata: Annotated[
        bool,
        typer.Option(
            "--require-metadata",
            help="Require base_model_id and arch_family metadata on scorecard.json.",
        ),
    ] = False,
) -> None:
    """Validate recipe YAML and optional scorecard JSON."""
    from wsp_workbench.weights.catalog import validate_recipe_bundle

    try:
        spec, sc, failures = validate_recipe_bundle(
            recipe,
            scorecard_path=scorecard,
            require_scorecard_gates=require_scorecard_gates,
            catalog=_resolve_catalog(catalog),
        )
        if require_metadata:
            if sc is None:
                raise ValueError("Scorecard is required when --require-metadata is set.")
            meta_fails = sc.verify_scorecard_gates(spec, require_metadata=True)
            if meta_fails:
                raise ValueError(f"Scorecard metadata check failed: {'; '.join(meta_fails)}")
    except Exception as exc:
        _fail(exc)
    typer.echo(
        f"Schema OK: {spec.slug} (sha256={spec.canonical_sha256()[:12]}, "
        f"donors={len(spec.donors)}, max_rank={spec.max_rank})"
    )
    if sc is not None:
        if failures:
            typer.echo(f"Scorecard gates: NOT MET ({'; '.join(failures)})")
        else:
            typer.echo("Scorecard gates: PASS")


@weights_app.command("build")
def weights_build_cmd(
    recipe: Annotated[str, typer.Argument(help="Recipe slug, local path, or http(s):// URL.")],
    out: Annotated[str, typer.Option("--out", help="Output cartridge directory or file.")],
    catalog: Annotated[str, typer.Option("--catalog", help=_CATALOG_HELP)] = "",
    donor_basis: Annotated[
        list[str] | None,
        typer.Option("--donor-basis", help="Mapping name=basis_dir (repeatable)."),
    ] = None,
    bases_dir: Annotated[
        str,
        typer.Option("--bases-dir", help="Directory to auto-match donor basis subdirectories."),
    ] = "",
    fmt: Annotated[
        Literal["peft", "merged", "gguf"],
        typer.Option("--format", help="Output export format."),
    ] = "peft",
    base_dir: Annotated[
        str,
        typer.Option(
            "--base-dir",
            help=(
                "Base model directory (required for --format merged if not local, "
                "and for --format gguf on llama-family RoPE permutation)."
            ),
        ),
    ] = "",
    gguf_arch: Annotated[
        str,
        typer.Option(
            "--gguf-arch",
            help="Optional llama.cpp architecture override for --format gguf.",
        ),
    ] = "",
    lora_dtype: Annotated[
        Literal["auto", "fp16", "bf16", "fp32"],
        typer.Option("--lora-dtype"),
    ] = "auto",
    device: Annotated[str, typer.Option("--device")] = "auto",
    randctrl_seed: Annotated[int | None, typer.Option("--randctrl-seed")] = None,
    allow_ulp_loss: Annotated[bool, typer.Option("--allow-ulp-loss")] = False,
) -> None:
    """Compile a recipe into a PEFT LoRA, GGUF LoRA, or merged checkpoint."""
    from wsp_workbench.weights.catalog import resolve_recipe_ref

    try:
        weights_core, weights_exporters = _require_compile_weights()
        entry = resolve_recipe_ref(recipe, catalog=_resolve_catalog(catalog))
        spec = entry.recipe
        parsed_bases = {
            k: Path(v) for k, v in _parse_kv_list(donor_basis, flag="--donor-basis").items()
        }
        if bases_dir:
            parsed_bases = weights_core.resolve_donor_bases(
                spec, bases_dir, explicit=parsed_bases
            )
        delta = weights_core.compile_delta(spec, parsed_bases, device=device)
        if randctrl_seed is not None:
            delta = weights_core.generate_spectrum_matched_randctrl(delta, seed=randctrl_seed)

        exporter = weights_exporters.get_exporter(fmt)
        export_kwargs: dict[str, object] = {}
        if fmt == "peft":
            export_dtype = lora_dtype if lora_dtype != "auto" else delta.lora_dtype
            export_kwargs["lora_dtype"] = export_dtype
        elif fmt == "merged":
            resolved_base = weights_core.resolve_model_dir(base_dir or spec.base_model.model_id)
            export_dtype = lora_dtype if lora_dtype != "auto" else "fp32"
            export_kwargs["base_dir"] = resolved_base
            export_kwargs["out_dtype"] = export_dtype
            export_kwargs["allow_ulp_loss"] = allow_ulp_loss
        elif fmt == "gguf":
            export_dtype = lora_dtype if lora_dtype != "auto" else delta.lora_dtype
            export_kwargs["lora_dtype"] = export_dtype
            if gguf_arch:
                export_kwargs["arch_name"] = gguf_arch
            if base_dir:
                export_kwargs["base_dir"] = weights_core.resolve_model_dir(base_dir)
        else:
            export_dtype = delta.lora_dtype
        out_path = exporter.export(delta, out, **export_kwargs)
    except Exception as exc:
        _fail(exc)
    typer.echo(
        f"Exported {fmt} cartridge ({delta.name}, r={delta.effective_rank}, "
        f"dtype={export_dtype}) -> {out_path}"
    )


@weights_app.command("publish")
def weights_publish_cmd(
    cartridge: Annotated[
        str, typer.Argument(help="Path to a cartridge directory or single .gguf file.")
    ],
    target: Annotated[
        str,
        typer.Argument(
            help="Destination URI (hf://owner/repo, github://owner/repo[@tag], s3://bucket/prefix) "
            "or bare path with --to."
        ),
    ],
    to: Annotated[Literal["", "hf", "github", "s3"], typer.Option("--to")] = "",
    tag: Annotated[str, typer.Option("--tag", help="Release tag override for GitHub Releases.")] = "",
    private: Annotated[
        bool,
        typer.Option("--private", help="Create private repo (HF) or draft release (GitHub)."),
    ] = False,
    endpoint_url: Annotated[
        str,
        typer.Option("--endpoint-url", help="Custom S3 endpoint URL (MinIO, R2, Garage, Ceph)."),
    ] = "",
    region: Annotated[str, typer.Option("--region", help="AWS/S3 region override.")] = "",
    revision: Annotated[
        str, typer.Option("--revision", help="Target branch/revision for Hugging Face uploads.")
    ] = "",
    commit_message: Annotated[
        str, typer.Option("--commit-message", help="Commit message for Hugging Face uploads.")
    ] = "",
    scorecard: Annotated[
        str,
        typer.Option("--scorecard", help="Optional scorecard.json path for model card."),
    ] = "",
    recipe: Annotated[
        str, typer.Option("--recipe", help="Optional recipe slug/path for model card provenance.")
    ] = "",
    catalog: Annotated[str, typer.Option("--catalog", help=_CATALOG_HELP)] = "",
    no_card: Annotated[
        bool, typer.Option("--no-card", help="Skip auto-generating README.md model card.")
    ] = False,
    token: Annotated[
        str,
        typer.Option("--token", help="Explicit auth token (defaults to env vars)."),
    ] = "",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate and list files without uploading.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON result.")] = False,
) -> None:
    """Publish a compiled cartridge to Hugging Face, GitHub Releases, or S3."""
    from wsp_workbench.weights.catalog import resolve_recipe_ref
    from wsp_workbench.weights.publishers import publish_cartridge
    from wsp_workbench.weights.schema import load_scorecard

    try:
        spec = None
        sc = None
        if recipe:
            entry = resolve_recipe_ref(recipe, catalog=_resolve_catalog(catalog))
            spec = entry.recipe
            sc = entry.scorecard
        if scorecard:
            sc = load_scorecard(scorecard)
        res = publish_cartridge(
            cartridge,
            target,
            provider=to,
            tag=tag,
            private=private,
            token=token,
            revision=revision,
            commit_message=commit_message,
            endpoint_url=endpoint_url,
            region=region,
            scorecard=sc,
            recipe=spec,
            generate_card=not no_card,
            dry_run=dry_run,
        )
    except Exception as exc:
        _fail(exc)
    if json_out:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        prefix = "[dry-run] " if res.dry_run else ""
        typer.echo(f"{prefix}Published via {res.provider} -> {res.url} ({len(res.files)} files)")


# ---------------------------------------------------------------------------
# wsp serve
# ---------------------------------------------------------------------------


@serve_app.command("proxy")
def serve_proxy_cmd(
    config: Annotated[str, typer.Option("--config", help="Path to routes.yaml configuration.")],
    cache_dir: Annotated[
        str,
        typer.Option("--cache-dir", help="Shared cache dir visible to vLLM replicas."),
    ] = "./work/lora-cache",
    bases_dir: Annotated[
        str,
        typer.Option(
            "--bases-dir",
            help="Optional cached donor SVD bases dir for on-demand recipe builds.",
        ),
    ] = "",
    catalog: Annotated[str, typer.Option("--catalog", help=_CATALOG_HELP)] = "",
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8081,
    admin_host: Annotated[
        str,
        typer.Option(
            "--admin-host",
            help="Loopback-only admin bind host (/admin/slots, /admin/swap).",
        ),
    ] = "127.0.0.1",
    admin_port: Annotated[int, typer.Option("--admin-port")] = 8082,
    admin_token: Annotated[
        str,
        typer.Option(
            "--admin-token",
            help="Bearer token for admin endpoints (env: WSP_PROXY_ADMIN_TOKEN).",
        ),
    ] = "",
    allow_remote_admin: Annotated[
        bool,
        typer.Option(
            "--allow-remote-admin",
            help="Allow non-loopback --admin-host inside isolated networks (requires --admin-token).",
        ),
    ] = False,
    require_admin_token: Annotated[
        bool,
        typer.Option(
            "--require-admin-token",
            help="Require a non-empty admin bearer token even when bound to loopback.",
        ),
    ] = False,
    ready_file: Annotated[
        str,
        typer.Option(
            "--ready-file",
            help="Optional path to atomically write bound listener URLs JSON once serving.",
        ),
    ] = "",
    parent_pid: Annotated[
        int,
        typer.Option(
            "--parent-pid",
            help="Optional parent PID to monitor; exits cleanly if parent dies or stdin closes.",
        ),
    ] = 0,
    allow_local_root: Annotated[
        list[str] | None,
        typer.Option(
            "--allow-local-root",
            help="Optional directory confining local cartridge/recipe paths (repeatable).",
        ),
    ] = None,
    max_cartridge_mb: Annotated[
        int, typer.Option("--max-cartridge-mb", help="Per-file cartridge size cap in MiB.")
    ] = 512,
    events_jsonl: Annotated[
        str,
        typer.Option("--events-jsonl", help="Optional path to mirror flat JSONL telemetry events."),
    ] = "",
    otel_endpoint: Annotated[
        str,
        typer.Option(
            "--otel-endpoint",
            help="Optional OTLP/HTTP endpoint overriding OTEL_EXPORTER_OTLP_ENDPOINT.",
        ),
    ] = "",
    device: Annotated[str, typer.Option("--device")] = "cpu",
) -> None:
    """Run a decoupled lazy-loading LoRA cartridge routing proxy in front of vLLM."""
    import signal
    import threading

    from wsp_workbench.serving.proxy import (
        CartridgeProxyServer,
        CartridgeResolver,
        load_proxy_config,
    )

    try:
        cfg = load_proxy_config(config)
        if max_cartridge_mb <= 0:
            raise ValueError(f"--max-cartridge-mb must be > 0, got {max_cartridge_mb}.")
        max_bytes = int(max_cartridge_mb * 1024 * 1024)
        token = (admin_token or os.environ.get("WSP_PROXY_ADMIN_TOKEN", "")).strip()
        allowed_roots = tuple(Path(p).resolve() for p in (allow_local_root or []))
        resolver = CartridgeResolver(
            cache_dir,
            bases_dir=bases_dir or None,
            catalog=_resolve_catalog(catalog),
            max_cartridge_bytes=max_bytes,
            device=device,
            allowed_local_roots=allowed_roots,
        )
        stop_event = threading.Event()

        def _handle_stop(_signum: int, _frame: object) -> None:
            stop_event.set()

        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)

        def _start_parent_watchdog(expected_pid: int) -> None:
            def _pid_alive(pid: int) -> bool:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return False
                except PermissionError:
                    return True
                return True

            def _watch_pid() -> None:
                while not stop_event.is_set():
                    if os.getppid() != expected_pid or not _pid_alive(expected_pid):
                        stop_event.set()
                        return
                    stop_event.wait(0.2)

            def _watch_stdin() -> None:
                try:
                    while not stop_event.is_set():
                        chunk = sys.stdin.buffer.read(1)
                        if not chunk:
                            stop_event.set()
                            return
                except (OSError, ValueError):
                    stop_event.set()

            threading.Thread(
                target=_watch_pid, name="wsp-proxy-parent-watchdog", daemon=True
            ).start()
            if not sys.stdin.closed and not sys.stdin.isatty():
                threading.Thread(
                    target=_watch_stdin, name="wsp-proxy-stdin-watchdog", daemon=True
                ).start()

        if parent_pid > 0:
            _start_parent_watchdog(int(parent_pid))

        with CartridgeProxyServer(
            cfg,
            resolver,
            host=host,
            port=port,
            admin_host=admin_host,
            admin_port=admin_port,
            admin_token=token,
            allow_remote_admin=allow_remote_admin,
            require_admin_token=require_admin_token,
            events_jsonl=events_jsonl.strip() or None,
            otel_endpoint=otel_endpoint.strip() or None,
        ) as srv:
            if ready_file.strip():
                rf = Path(ready_file.strip())
                rf.parent.mkdir(parents=True, exist_ok=True)
                tmp_rf = rf.with_name(f".{rf.name}.{os.getpid()}.tmp")
                tmp_rf.write_text(
                    json.dumps(
                        {
                            "proxy_url": srv.url,
                            "admin_url": srv.admin_url,
                            "pid": os.getpid(),
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                os.replace(tmp_rf, rf)
            typer.echo(f"wsp serve proxy listening on {srv.url} (admin: {srv.admin_url})")
            stop_event.wait()
    except Exception as exc:
        _fail(exc)


# ---------------------------------------------------------------------------
# wsp evolve
# ---------------------------------------------------------------------------


@app.command("evolve")
def evolve_cmd(
    initial_program: Annotated[Path, typer.Argument(help="Path to initial program file")],
    evaluator: Annotated[Path, typer.Argument(help="Path to OpenEvolve evaluator.py")],
    config: Annotated[
        Path | None, typer.Option("-c", "--config", help="Upstream OpenEvolve config.yaml")
    ] = None,
    mode: Annotated[
        Literal["vllm", "pi", "swarm"],
        typer.Option(help="Generator mode: vllm, pi, or swarm"),
    ] = "vllm",
    sandbox: Annotated[
        Literal["local", "docker", "substrate"],
        typer.Option(help="Agent sandbox: local (trusted code only), docker, or substrate"),
    ] = "local",
    eval_sandbox: Annotated[
        Literal["auto", "none", "docker", "substrate"],
        typer.Option(
            help="Evaluator isolation: auto (mirrors --sandbox), none, docker, or substrate"
        ),
    ] = "auto",
    docker_image: Annotated[str, typer.Option()] = "",
    eval_image: Annotated[str, typer.Option()] = "python:3.12-slim",
    atespace: Annotated[str, typer.Option()] = "",
    sandbox_template: Annotated[str, typer.Option()] = "",
    actor_router_host: Annotated[str, typer.Option()] = "",
    model: Annotated[str | None, typer.Option()] = None,
    base_url: Annotated[str | None, typer.Option()] = None,
    api_key: Annotated[str | None, typer.Option()] = None,
    enable_thinking: Annotated[
        bool | None, typer.Option("--enable-thinking/--no-thinking")
    ] = None,
    iterations: Annotated[int | None, typer.Option()] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Optional deterministic random seed forwarded to OpenEvolve."),
    ] = None,
    parallel_evaluations: Annotated[int | None, typer.Option("--parallel")] = None,
    pi_max_turns: Annotated[int, typer.Option()] = 8,
    pi_slot_timeout: Annotated[float, typer.Option()] = 150.0,
    swarm_agents: Annotated[
        int | None,
        typer.Option(
            help="Number of swarm specialist agents (defaults to declared role count, or 3 without a spec)."
        ),
    ] = None,
    synthesizer_model: Annotated[
        str,
        typer.Option(help="Optional separate model name for swarm synthesis (defaults to --model)"),
    ] = "",
    synthesizer_base_url: Annotated[
        str,
        typer.Option(
            help="Optional separate OpenAI-compatible base URL for swarm synthesis"
        ),
    ] = "",
    synthesizer_api_key: Annotated[
        str,
        typer.Option(
            help="Optional API key for --synthesizer-base-url"
        ),
    ] = "",
    role_model: Annotated[
        list[str] | None,
        typer.Option(
            "--role-model",
            help="Per-role model override `role=model` (repeatable).",
        ),
    ] = None,
    role_count: Annotated[
        list[str] | None,
        typer.Option(
            "--role-count",
            help="Explicit role replication `role=count` (repeatable; total must equal --swarm-agents).",
        ),
    ] = None,
    swarm: Annotated[
        Path | None,
        typer.Option(
            "--swarm",
            help="Optional wsp-swarm/v1 YAML/JSON top-level spec (1..M Ensembles).",
        ),
    ] = None,
    ensemble: Annotated[
        Path | None,
        typer.Option(
            "--ensemble",
            help="Optional wsp-ensemble/v1 YAML/JSON squad manifest (wrapped internally as a 1-Ensemble Swarm).",
        ),
    ] = None,
    manage_proxy: Annotated[
        bool,
        typer.Option(
            "--manage-proxy/--no-manage-proxy",
            help="Spawn a managed separate wsp serve proxy child subprocess (ADR-0002).",
        ),
    ] = False,
    proxy_remote_hf_passthrough: Annotated[
        bool,
        typer.Option(
            "--proxy-remote-hf-passthrough/--no-proxy-remote-hf-passthrough",
            help="Pass hf:// adapter URIs directly to remote vLLM backends in managed proxy mode.",
        ),
    ] = False,
    synthesizer_role: Annotated[
        str,
        typer.Option(
            "--synthesizer-role",
            help="Optional Ensemble role name designated as OpenEvolve synthesizer.",
        ),
    ] = "",
    preflight_evaluator: Annotated[
        bool,
        typer.Option(
            "--preflight-evaluator/--no-preflight-evaluator",
            help="Run untouched initial_program once on target backend before evolution.",
        ),
    ] = True,
    select_best: Annotated[
        bool,
        typer.Option(
            "--select-best/--no-select-best",
            help="Evaluate swarm specialists + synthesizer and return the best valid candidate",
        ),
    ] = True,
    verify_cmd: Annotated[
        str, typer.Option(help="Optional command Pi runs inside sandbox to verify edits")
    ] = "",
    msgboard: Annotated[bool, typer.Option("--msgboard/--no-msgboard")] = False,
    board_advertise_host: Annotated[
        str,
        typer.Option(
            help="Optional cluster/DNS hostname for live Msgboard egress from Substrate actors"
        ),
    ] = "",
    board_port: Annotated[
        int,
        typer.Option(help="Optional fixed TCP port for Msgboard (0 = auto-pick in 8765-8799)"),
    ] = 0,
    proxy_advertise_host: Annotated[
        str,
        typer.Option(
            help="Optional cluster/DNS hostname for routing Substrate LLM calls via HostLLMProxy"
        ),
    ] = "",
    proxy_port: Annotated[
        int,
        typer.Option(help="Optional fixed TCP port for HostLLMProxy (0 = auto-pick in 8765-8799)"),
    ] = 0,
    max_token_budget: Annotated[
        int | None, typer.Option(help="Optional hard token cap enforced by the host LLM proxy")
    ] = None,
    run_id: Annotated[
        str, typer.Option(help="Optional run identifier used to scope Substrate actor names")
    ] = "",
    resume: Annotated[
        Path | None,
        typer.Option(
            "--resume",
            help="Resume an interrupted Run Session from <session-dir>/session.json.",
        ),
    ] = None,
    strict_resume: Annotated[
        bool,
        typer.Option(
            "--strict-resume",
            help="Require exact clean git_sha/dirty provenance when resuming a Run Session.",
        ),
    ] = False,
    out_dir: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Run OpenEvolve on any `initial_program` + `evaluator.py` (requires `[evolve]`)."""
    try:
        from wsp_workbench.evolution.runner import (
            GeneratorSpec,
            RunSpec,
            SandboxSpec,
            TelemetrySpec,
            run_evolve,
        )
        from wsp_workbench.runtime.sandboxes import (
            DEFAULT_ACTOR_ROUTER_HOST,
            DEFAULT_ATESPACE,
            DEFAULT_TEMPLATE,
        )
        from wsp_workbench.runtime.sandboxes.docker import DEFAULT_DOCKER_IMAGE

        if strict_resume and resume is None:
            raise ValueError("--strict-resume requires --resume <session-dir>.")
        if resume is not None:
            if out_dir is not None and out_dir.resolve() != resume.resolve():
                raise ValueError("--out-dir must match --resume when resuming a Run Session.")
            eff_out_dir = resume
        else:
            eff_out_dir = out_dir if out_dir is not None else Path("runs/evolve")

        spec = RunSpec(
            initial_program=initial_program,
            evaluator=evaluator,
            config_path=config,
            iterations=iterations,
            seed=seed,
            parallel_evaluations=parallel_evaluations,
            out_dir=eff_out_dir,
            session_dir=eff_out_dir,
            resume_from=resume,
            strict_resume=strict_resume,
            sandbox=SandboxSpec(
                backend=sandbox,
                eval_sandbox=eval_sandbox,
                docker_image=docker_image or DEFAULT_DOCKER_IMAGE,
                eval_image=eval_image,
                atespace=atespace or DEFAULT_ATESPACE,
                template=sandbox_template or DEFAULT_TEMPLATE,
                actor_router_host=actor_router_host or DEFAULT_ACTOR_ROUTER_HOST,
                board_advertise_host=board_advertise_host,
                board_port=board_port,
                proxy_advertise_host=proxy_advertise_host,
                proxy_port=proxy_port,
            ),
            generator=GeneratorSpec(
                mode=mode,
                model=model,
                base_url=base_url,
                api_key=api_key,
                enable_thinking=enable_thinking,
                pi_max_turns=pi_max_turns,
                pi_slot_timeout=pi_slot_timeout,
                swarm_agents=swarm_agents,
                synthesizer_model=synthesizer_model,
                synthesizer_base_url=synthesizer_base_url,
                synthesizer_api_key=synthesizer_api_key,
                role_models=_parse_kv_list(role_model, flag="--role-model"),
                role_counts=(
                    {k: int(v) for k, v in _parse_kv_list(role_count, flag="--role-count").items()}
                    if role_count
                    else None
                ),
                select_best=select_best,
                verify_cmd=verify_cmd,
                msgboard=msgboard,
                max_token_budget=max_token_budget,
                swarm_path=swarm,
                ensemble_path=ensemble,
                manage_proxy=manage_proxy,
                proxy_remote_hf_passthrough=proxy_remote_hf_passthrough,
                synthesizer_role=synthesizer_role,
                preflight_evaluator=preflight_evaluator,
            ),
            telemetry=TelemetrySpec(run_id=run_id),
        )
        summary = run_evolve(spec)
    except Exception as exc:
        _fail(exc)
    typer.echo(json.dumps(summary, indent=2, sort_keys=True))


# ---------------------------------------------------------------------------
# wsp scaffold
# ---------------------------------------------------------------------------


@app.command("scaffold")
def scaffold_cmd(
    dest: Annotated[Path, typer.Argument(help="Destination directory")] = Path("my-workspace"),
    template: Annotated[
        Literal["evolve-quickstart", "legion-docker", "legion-substrate"],
        typer.Option(help="Starter template to scaffold (ignored when --recipe is provided)."),
    ] = "evolve-quickstart",
    recipe: Annotated[
        str,
        typer.Option(
            "--recipe",
            help="Optional recipe slug/path/URL to scaffold a multi-cartridge evolution workspace.",
        ),
    ] = "",
    catalog: Annotated[str, typer.Option("--catalog", help=_CATALOG_HELP)] = "",
    vllm_url: Annotated[str, typer.Option("--vllm-url")] = "http://localhost:8000/v1",
    force: bool = typer.Option(False, "--force", help="Overwrite existing files"),
) -> None:
    """Scaffold a starter workspace (evolution quickstart, Legion spec, or recipe project)."""
    try:
        if recipe:
            from wsp_workbench.evolution.scaffold import scaffold_project
            from wsp_workbench.weights.catalog import resolve_recipe_ref

            entry = resolve_recipe_ref(recipe, catalog=_resolve_catalog(catalog))
            out = scaffold_project(dest, entry.recipe, vllm_url=vllm_url, force=force)
            typer.echo(f"Scaffolded recipe evolution workspace -> {out}")
            return

        from wsp_workbench.evolution.legion import recommend_evolve_config, recommend_legion_spec

        files: dict[str, str] = {}
        if template == "evolve-quickstart":
            files["initial_program.py"] = _QUICKSTART_INITIAL
            files["evaluator.py"] = _QUICKSTART_EVALUATOR
            files["config.yaml"] = recommend_evolve_config(
                task="minimize a smooth 2D multimodal function within [-5, 5]^2",
                tier="quick",
            )
        elif template == "legion-docker":
            files["spec.yaml"] = recommend_legion_spec(
                task="collaborate on a problem and verify every answer with code",
                backend="docker",
                tier="quick",
            )
        else:
            files["spec.yaml"] = recommend_legion_spec(
                task="collaborate on a problem inside Agent Substrate gVisor sandboxes",
                backend="substrate",
                model="your-model",
                base_url=vllm_url,
                api_key_env="OPENAI_API_KEY",
                tier="quick",
            )

        from wsp_workbench.evolution.scaffold import (
            open_scaffold_dir,
            preflight_scaffold_paths,
            write_scaffold_file,
        )

        with open_scaffold_dir(dest) as dir_fd:
            preflight_scaffold_paths(dest, list(files), force=force, dir_fd=dir_fd)
            for rel, content in files.items():
                path = dest / rel
                write_scaffold_file(path, content, force=force, dir_fd=dir_fd)
                typer.echo(f"Wrote {path}")
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(exc)


# ---------------------------------------------------------------------------
# wsp swarm
# ---------------------------------------------------------------------------


@swarm_app.command("validate")
def swarm_validate_cmd(
    spec_path: Annotated[Path, typer.Argument(help="Path to a Legion spec.yaml")],
) -> None:
    """Validate a 1:1 Legion `spec.yaml` (requires `[legion]`)."""
    from wsp_workbench.evolution.legion import validate_legion_spec

    try:
        info = validate_legion_spec(spec_path)
    except Exception as exc:
        _fail(exc)
    typer.echo(json.dumps(info, indent=2))


@swarm_app.command("run")
def swarm_run_cmd(
    spec_path: Annotated[Path, typer.Argument(help="Path to a Legion spec.yaml")],
    prompt: Annotated[str | None, typer.Option(help="Initial prompt sent to agents")] = None,
    until: Annotated[str, typer.Option(help="Stop condition (e.g. idle, 10m)")] = "idle",
    env_file: Annotated[
        Path | None, typer.Option("--env", help="Optional .env file for variables/keys")
    ] = None,
) -> None:
    """Run a 1:1 Legion `spec.yaml` locally (requires `[legion]`)."""
    from wsp_workbench.evolution.legion import run_legion_spec

    try:
        proc = run_legion_spec(spec_path, prompt=prompt, until=until, env_file=env_file)
    except Exception as exc:
        _fail(exc)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@swarm_app.command("recommend")
def swarm_recommend_cmd(
    task: Annotated[str, typer.Argument(help="Short description of the task you want to run")],
    kind: Annotated[Literal["legion", "evolve"], typer.Option()] = "legion",
    backend: Annotated[Literal["local", "docker", "substrate"], typer.Option()] = "docker",
    tier: Annotated[Literal["quick", "standard", "deep"], typer.Option()] = "standard",
    model: Annotated[str, typer.Option()] = "gpt-4o-mini",
    base_url: Annotated[str, typer.Option()] = "https://api.openai.com/v1",
    api_key_env: Annotated[str, typer.Option()] = "OPENAI_API_KEY",
    thinking: Annotated[bool, typer.Option("--thinking/--no-thinking")] = False,
) -> None:
    """Print a recommended 1:1 Legion `spec.yaml` or OpenEvolve `config.yaml`."""
    from wsp_workbench.evolution.legion import recommend_evolve_config, recommend_legion_spec

    try:
        if kind == "evolve":
            typer.echo(
                recommend_evolve_config(task=task, model=model, base_url=base_url, tier=tier),
                nl=False,
            )
            return
        typer.echo(
            recommend_legion_spec(
                task=task,
                backend=backend,
                model=model,
                base_url=base_url,
                api_key_env=api_key_env,
                tier=tier,
                thinking=thinking,
            ),
            nl=False,
        )
    except Exception as exc:
        _fail(exc)


# ---------------------------------------------------------------------------
# wsp sandbox
# ---------------------------------------------------------------------------


@sandbox_app.command("gc")
def sandbox_gc_cmd(
    atespace: Annotated[str, typer.Option(help="Agent Substrate atespace")] = "",
    prefix: Annotated[
        str, typer.Option(help="Actor name prefix to sweep (safety guard)")
    ] = "evoswarm-",
    max_age_minutes: Annotated[
        float | None,
        typer.Option(help="Only delete actors older than this many minutes (default: 30)"),
    ] = 30.0,
    dry_run: Annotated[
        bool, typer.Option("--dry-run/--no-dry-run", help="Report matches without deleting")
    ] = False,
) -> None:
    """Reap stale ephemeral Agent Substrate actors left behind by crashed runs."""
    from wsp_workbench.runtime.sandboxes import DEFAULT_ATESPACE, sweep_substrate_actors

    try:
        max_age_s = (max_age_minutes * 60.0) if max_age_minutes is not None else None
        result = sweep_substrate_actors(
            atespace=atespace or DEFAULT_ATESPACE,
            prefix=prefix,
            max_age_seconds=max_age_s,
            dry_run=dry_run,
        )
    except Exception as exc:
        _fail(exc)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


# ---------------------------------------------------------------------------
# Top-level helpers
# ---------------------------------------------------------------------------


@app.command("check-parity")
def check_parity_cmd(
    program: Annotated[Path, typer.Argument(help="Program file to evaluate")],
    evaluator: Annotated[Path, typer.Argument(help="OpenEvolve evaluator.py")],
    sandbox: Annotated[Literal["docker", "substrate"], typer.Option(help="Evaluator sandbox")] = "docker",
    image: Annotated[str, typer.Option()] = "python:3.12-slim",
    atespace: Annotated[str, typer.Option()] = "",
    tol: Annotated[float, typer.Option()] = 1e-9,
) -> None:
    """Verify local vs sandboxed evaluator parity (requires `[evolve]`)."""
    try:
        from wsp_workbench.evolution.evaluators.sandboxed import check_evaluator_parity
        from wsp_workbench.runtime.sandboxes import DEFAULT_ATESPACE

        res = check_evaluator_parity(
            program,
            evaluator,
            backend=sandbox,
            image=image,
            atespace=atespace or DEFAULT_ATESPACE,
            tol=tol,
        )
    except Exception as exc:
        _fail(exc)
    typer.echo(json.dumps(res, indent=2))
    if not res["passed"]:
        raise typer.Exit(code=1)


@app.command("mcp")
def mcp_cmd() -> None:
    """Start the stdio MCP server (requires `[mcp]`)."""
    try:
        from wsp_workbench.evolution.mcp import run_stdio_server

        run_stdio_server()
    except Exception as exc:
        _fail(exc)


def main(argv: list[str] | None = None) -> int:
    try:
        ret = app(args=argv, prog_name="wsp", standalone_mode=False)
        return int(ret) if isinstance(ret, int) else 0
    except typer.Exit as exc:
        return int(exc.exit_code)
    except Exception as exc:
        print(f"wsp error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
