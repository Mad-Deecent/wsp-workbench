"""Thin CLI entryway for Legion swarms, OpenEvolve evolution, and MCP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from evoswarm.evaluators.sandboxed import EvalSandboxKind, check_evaluator_parity
from evoswarm.evolve_bridge import (
    EvalSandboxMode,
    EvolveMode,
    GeneratorSpec,
    RunSpec,
    SandboxSpec,
    TelemetrySpec,
    run_evolve,
)
from evoswarm.legion_bridge import (
    LegionBackend,
    Tier,
    recommend_evolve_config,
    recommend_legion_spec,
    run_legion_spec,
    validate_legion_spec,
)
from evoswarm.sandboxes import (
    DEFAULT_ACTOR_ROUTER_HOST,
    DEFAULT_ATESPACE,
    DEFAULT_TEMPLATE,
    SandboxKind,
    sweep_substrate_actors,
)
from evoswarm.sandboxes.docker import DEFAULT_DOCKER_IMAGE

app = typer.Typer(
    name="evoswarm",
    help="Declarative entryway to Legion, Msgboard, and sandboxed agent swarms with OpenEvolve.",
    no_args_is_help=True,
)
swarm_app = typer.Typer(help="Validate and run 1:1 Legion spec.yaml files.", no_args_is_help=True)
sandbox_app = typer.Typer(
    help="Manage sandbox lifecycle and garbage collection.", no_args_is_help=True
)
app.add_typer(swarm_app, name="swarm")
app.add_typer(sandbox_app, name="sandbox")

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


@app.command("init")
def init_cmd(
    dest: Annotated[Path, typer.Argument(help="Destination directory")] = Path("my-swarm"),
    template: Annotated[
        Literal["evolve-quickstart", "legion-docker", "legion-substrate"],
        typer.Option(help="Starter template to scaffold"),
    ] = "evolve-quickstart",
    force: bool = typer.Option(False, "--force", help="Overwrite existing files"),
) -> None:
    """Scaffold a clean starter project (OpenEvolve quickstart or 1:1 Legion spec.yaml)."""
    dest.mkdir(parents=True, exist_ok=True)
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
            base_url="http://localhost:8000/v1",
            api_key_env="OPENAI_API_KEY",
            tier="quick",
        )

    for rel, content in files.items():
        path = dest / rel
        if path.exists() and not force:
            typer.echo(f"{path} already exists (pass --force to overwrite)", err=True)
            raise typer.Exit(code=1)
        path.write_text(content, encoding="utf-8")
        typer.echo(f"Wrote {path}")


@app.command("recommend")
def recommend_cmd(
    task: Annotated[str, typer.Argument(help="Short description of the task you want to run")],
    kind: Annotated[Literal["legion", "evolve"], typer.Option()] = "legion",
    backend: Annotated[LegionBackend, typer.Option()] = "docker",
    tier: Annotated[Tier, typer.Option()] = "standard",
    model: Annotated[str, typer.Option()] = "gpt-4o-mini",
    base_url: Annotated[str, typer.Option()] = "https://api.openai.com/v1",
    api_key_env: Annotated[str, typer.Option()] = "OPENAI_API_KEY",
    thinking: Annotated[bool, typer.Option("--thinking/--no-thinking")] = False,
) -> None:
    """Print a recommended 1:1 Legion `spec.yaml` or OpenEvolve `config.yaml`."""
    if kind == "evolve":
        typer.echo(
            recommend_evolve_config(task=task, model=model, base_url=base_url, tier=tier), nl=False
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


@swarm_app.command("validate")
def swarm_validate_cmd(
    spec_path: Annotated[Path, typer.Argument(help="Path to a Legion spec.yaml")],
) -> None:
    """Validate a 1:1 Legion `spec.yaml` using upstream `legion.harbor.spec.Spec.load`."""
    info = validate_legion_spec(spec_path)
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
    """Run a 1:1 Legion `spec.yaml` locally via `legion.controller.localrun`."""
    proc = run_legion_spec(spec_path, prompt=prompt, until=until, env_file=env_file)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


def _parse_role_models(items: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in items or []:
        if "=" not in raw:
            raise typer.BadParameter(
                f"Invalid --role-model {raw!r}: expected 'role=model' format."
            )
        role, model = raw.split("=", 1)
        role = role.strip()
        model = model.strip()
        if not role or not model:
            raise typer.BadParameter(
                f"Invalid --role-model {raw!r}: both role and model must be non-empty."
            )
        parsed[role] = model
    return parsed


@app.command("evolve")
def evolve_cmd(
    initial_program: Annotated[Path, typer.Argument(help="Path to initial program file")],
    evaluator: Annotated[Path, typer.Argument(help="Path to OpenEvolve evaluator.py")],
    config: Annotated[
        Path | None, typer.Option("-c", "--config", help="Upstream OpenEvolve config.yaml")
    ] = None,
    mode: Annotated[
        EvolveMode, typer.Option(help="Generator mode: vllm, pi, or swarm")
    ] = "vllm",
    sandbox: Annotated[
        SandboxKind,
        typer.Option(help="Agent sandbox: local (trusted code only), docker, or substrate"),
    ] = "local",
    eval_sandbox: Annotated[
        EvalSandboxMode,
        typer.Option(
            help="Evaluator isolation: auto (mirrors --sandbox), none, docker, or substrate"
        ),
    ] = "auto",
    docker_image: Annotated[
        str, typer.Option()
    ] = DEFAULT_DOCKER_IMAGE,
    eval_image: Annotated[str, typer.Option()] = "python:3.12-slim",
    atespace: Annotated[str, typer.Option()] = DEFAULT_ATESPACE,
    sandbox_template: Annotated[str, typer.Option()] = DEFAULT_TEMPLATE,
    actor_router_host: Annotated[str, typer.Option()] = DEFAULT_ACTOR_ROUTER_HOST,
    model: Annotated[str | None, typer.Option()] = None,
    base_url: Annotated[str | None, typer.Option()] = None,
    api_key: Annotated[str | None, typer.Option()] = None,
    enable_thinking: Annotated[
        bool | None, typer.Option("--enable-thinking/--no-thinking")
    ] = None,
    iterations: Annotated[int | None, typer.Option()] = None,
    parallel_evaluations: Annotated[int | None, typer.Option("--parallel")] = None,
    pi_max_turns: Annotated[int, typer.Option()] = 8,
    pi_slot_timeout: Annotated[float, typer.Option()] = 150.0,
    swarm_agents: Annotated[int, typer.Option()] = 3,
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
            help="Optional API key for --synthesizer-base-url (or set EVOSWARM_SYNTHESIZER_API_KEY)"
        ),
    ] = "",
    role_model: Annotated[
        list[str] | None,
        typer.Option(
            "--role-model",
            help="Per-role model override `role=model` (repeatable, e.g. --role-model planner=cartridge-seed-r4)",
        ),
    ] = None,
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
    out_dir: Annotated[Path, typer.Option()] = Path("runs/evolve"),
) -> None:
    """Run upstream OpenEvolve on any `initial_program` + `evaluator.py`."""
    spec = RunSpec(
        initial_program=initial_program,
        evaluator=evaluator,
        config_path=config,
        iterations=iterations,
        parallel_evaluations=parallel_evaluations,
        out_dir=out_dir,
        sandbox=SandboxSpec(
            backend=sandbox,
            eval_sandbox=eval_sandbox,
            docker_image=docker_image,
            eval_image=eval_image,
            atespace=atespace,
            template=sandbox_template,
            actor_router_host=actor_router_host,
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
            role_models=_parse_role_models(role_model),
            select_best=select_best,
            verify_cmd=verify_cmd,
            msgboard=msgboard,
            max_token_budget=max_token_budget,
        ),
        telemetry=TelemetrySpec(run_id=run_id),
    )
    summary = run_evolve(spec)
    typer.echo(json.dumps(summary, indent=2, sort_keys=True))


@sandbox_app.command("gc")
def sandbox_gc_cmd(
    atespace: Annotated[str, typer.Option(help="Agent Substrate atespace")] = DEFAULT_ATESPACE,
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
    """Reap stale ephemeral `evoswarm-*` Agent Substrate actors left behind by crashed runs."""
    max_age_s = (max_age_minutes * 60.0) if max_age_minutes is not None else None
    result = sweep_substrate_actors(
        atespace=atespace,
        prefix=prefix,
        max_age_seconds=max_age_s,
        dry_run=dry_run,
    )
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command("parity-check")
def parity_check_cmd(
    program: Annotated[Path, typer.Argument(help="Program file to evaluate")],
    evaluator: Annotated[Path, typer.Argument(help="OpenEvolve evaluator.py")],
    sandbox: Annotated[
        EvalSandboxKind, typer.Option(help="Evaluator sandbox: docker or substrate")
    ] = "docker",
    image: Annotated[str, typer.Option()] = "python:3.12-slim",
    atespace: Annotated[str, typer.Option()] = DEFAULT_ATESPACE,
    tol: Annotated[float, typer.Option()] = 1e-9,
) -> None:
    """Verify local vs sandboxed evaluator parity on any program + evaluator."""
    res = check_evaluator_parity(
        program, evaluator, backend=sandbox, image=image, atespace=atespace, tol=tol
    )
    typer.echo(json.dumps(res, indent=2))
    if not res["passed"]:
        raise typer.Exit(code=1)


@app.command("mcp")
def mcp_cmd() -> None:
    """Start the stdio MCP server (`evoswarm[mcp]`)."""
    from evoswarm.mcp_server import run_stdio_server

    run_stdio_server()


if __name__ == "__main__":
    app()
