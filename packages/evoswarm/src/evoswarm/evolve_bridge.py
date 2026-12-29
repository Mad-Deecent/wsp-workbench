"""OpenEvolve bolt-on: runs any standard `initial_program + evaluator.py + config.yaml`."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import socket
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from openevolve.api import run_evolution
from openevolve.config import Config as OpenEvolveConfig
from openevolve.config import LLMModelConfig

from evoswarm.board import BoardEndpoint, EvoSwarmBoard
from evoswarm.evaluators.sandboxed import EvalSandboxKind, SandboxedEvaluator, run_evaluator_local
from evoswarm.generators.pi_agent import PiAgentFactory
from evoswarm.generators.swarm import SwarmFactory
from evoswarm.generators.vllm_openai import VLLMOpenAIFactory
from evoswarm.proxy import HostLLMProxy
from evoswarm.sandboxes import (
    DEFAULT_ACTOR_ROUTER_HOST,
    DEFAULT_ATESPACE,
    DEFAULT_TEMPLATE,
    SandboxKind,
    run_prefix,
    sweep_substrate_actors,
)
from evoswarm.sandboxes.docker import DEFAULT_DOCKER_IMAGE
from evoswarm.telemetry import TelemetryEmitter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LocalTelemetryEvaluator:
    """Picklable wrapper emitting telemetry for local (`eval_sandbox='none'`) evaluations."""

    evaluator_path: str
    timeout_s: float
    run_id: str
    events_jsonl: str
    otlp_endpoint: str
    service_name: str

    def __call__(self, program_path: str) -> Any:
        return run_evaluator_local(
            Path(self.evaluator_path),
            Path(program_path),
            timeout_s=self.timeout_s,
            run_id=self.run_id,
            events_jsonl=self.events_jsonl or None,
            otlp_endpoint=self.otlp_endpoint or None,
            service_name=self.service_name or None,
        )

EvolveMode = Literal["vllm", "pi", "swarm"]
EvalSandboxMode = Literal["auto", "none", "docker", "substrate"]


def resolve_eval_sandbox(
    sandbox: SandboxKind, eval_sandbox: EvalSandboxMode
) -> Literal["none", "docker", "substrate"]:
    """Resolve `eval_sandbox='auto'` to mirror the agent sandbox backend."""
    if eval_sandbox == "auto":
        if sandbox == "docker":
            return "docker"
        if sandbox == "substrate":
            return "substrate"
        return "none"
    return eval_sandbox

_LOG_TOKEN_RE = re.compile(
    r"Total LLM Token Usage \((\d+) calls\): "
    r"total_tokens=(\d+) \(prompt_tokens=(\d+), completion_tokens=(\d+)\)"
)


def _pick_free_port(
    start: int = 8765, end: int = 8799, exclude: set[int] | None = None
) -> int:
    blocked = exclude or set()
    for port in range(start, end + 1):
        if port in blocked:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free TCP port found in range {start}-{end}")
def _checkpoint_sort_key(path: Path) -> tuple[int, str]:
    suffix = path.name.rsplit("_", 1)[-1]
    return (int(suffix), path.name) if suffix.isdigit() else (-1, path.name)


def _decode_artifacts(best_program: Any) -> dict[str, str]:
    if best_program is None:
        return {}
    raw = getattr(best_program, "artifacts_json", None)
    parsed: Any = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v)[:1000] for k, v in parsed.items()}


def extract_usage_totals(output_dir: Path) -> dict[str, int]:
    """Read end-of-run token totals from OpenEvolve's log, falling back to latest checkpoint."""
    ckpts = sorted(output_dir.glob("checkpoints/checkpoint_*"), key=_checkpoint_sort_key)
    programs = 0
    meta_path: Path | None = None
    if ckpts:
        programs_dir = ckpts[-1] / "programs"
        programs = len(list(programs_dir.glob("*.json"))) if programs_dir.exists() else 0
        meta_path = ckpts[-1] / "metadata.json"

    logs = sorted(output_dir.glob("logs/openevolve_*.log"))
    if logs:
        try:
            log_text = logs[-1].read_text(encoding="utf-8", errors="replace")
        except OSError:
            log_text = ""
        matches = _LOG_TOKEN_RE.findall(log_text)
        if matches:
            _calls, total_s, prompt_s, completion_s = matches[-1]
            return {
                "prompt_tokens": int(prompt_s),
                "completion_tokens": int(completion_s),
                "total_tokens": int(total_s),
                "programs": programs,
            }

    if meta_path is None or not meta_path.exists():
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "programs": programs}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "programs": programs}
    usage = meta.get("token_usage") or meta.get("total_token_usage") or {}
    p = int(usage.get("prompt_tokens", 0) or 0)
    c = int(usage.get("completion_tokens", 0) or 0)
    t = int(usage.get("total_tokens", p + c) or (p + c))
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t, "programs": programs}


def _make_factory(
    mode: EvolveMode,
    *,
    program_path: Path,
    evaluator_source: str,
    sandbox: SandboxKind,
    sandbox_kwargs: dict[str, Any],
    enable_thinking: bool | None,
    max_tokens: int,
    temperature: float,
    pi_max_turns: int,
    pi_slot_timeout: float,
    swarm_agents: int,
    synthesizer_model: str,
    synthesizer_base_url: str,
    synthesizer_api_key: str,
    role_models: dict[str, str] | None,
    select_best: bool,
    resolved_eval_sandbox: str,
    eval_image: str,
    atespace: str,
    verify_cmd: str,
    board: BoardEndpoint | None,
    sandbox_llm_base_url: str = "",
) -> Any:
    seed_code = program_path.read_text(encoding="utf-8")
    if mode == "vllm":
        return VLLMOpenAIFactory(
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=120.0,
            board=board,
        )
    if mode == "pi":
        return PiAgentFactory(
            program_filename=program_path.name,
            seed_code=seed_code,
            sandbox_backend=sandbox,
            sandbox_kwargs=sandbox_kwargs,
            verify_cmd=verify_cmd,
            evaluator_source=evaluator_source,
            max_tokens=max_tokens,
            max_turns=pi_max_turns,
            slot_timeout_s=pi_slot_timeout,
            enable_thinking=enable_thinking,
            board=board,
            sandbox_llm_base_url=sandbox_llm_base_url,
        )
    if mode == "swarm":
        return SwarmFactory(
            program_filename=program_path.name,
            seed_code=seed_code,
            sandbox_backend=sandbox,
            sandbox_kwargs=sandbox_kwargs,
            verify_cmd=verify_cmd,
            evaluator_source=evaluator_source,
            eval_sandbox=resolved_eval_sandbox,
            eval_image=eval_image,
            atespace=atespace,
            select_best=select_best,
            synthesizer_model=synthesizer_model,
            synthesizer_base_url=synthesizer_base_url,
            synthesizer_api_key=synthesizer_api_key,
            role_models=role_models,
            swarm_agents=swarm_agents,
            max_tokens=max_tokens,
            max_turns=min(pi_max_turns, 8),
            slot_timeout_s=pi_slot_timeout,
            enable_thinking=enable_thinking,
            board=board,
            sandbox_llm_base_url=sandbox_llm_base_url,
        )
    raise ValueError(f"Unsupported evolve mode: {mode!r} (choose vllm, pi, or swarm)")


def build_openevolve_config(
    initial_program: Path,
    evaluator: Path,
    *,
    config_path: Path | None = None,
    mode: EvolveMode = "vllm",
    sandbox: SandboxKind = "local",
    sandbox_kwargs: dict[str, Any] | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    enable_thinking: bool | None = None,
    iterations: int | None = None,
    parallel_evaluations: int | None = None,
    pi_max_turns: int = 8,
    pi_slot_timeout: float = 150.0,
    swarm_agents: int = 3,
    synthesizer_model: str = "",
    synthesizer_base_url: str = "",
    synthesizer_api_key: str = "",
    role_models: dict[str, str] | None = None,
    select_best: bool = True,
    resolved_eval_sandbox: str = "none",
    eval_image: str = "python:3.12-slim",
    atespace: str = DEFAULT_ATESPACE,
    verify_cmd: str = "",
    board: BoardEndpoint | None = None,
    sandbox_llm_base_url: str = "",
) -> OpenEvolveConfig:
    """Load an upstream OpenEvolve `config.yaml` (or defaults) and attach our generator."""
    oe = (
        OpenEvolveConfig.from_yaml(config_path)
        if config_path is not None
        else OpenEvolveConfig()
    )
    if iterations is not None:
        oe.max_iterations = int(iterations)
    if parallel_evaluations is not None:
        oe.evaluator.parallel_evaluations = int(parallel_evaluations)

    resolved_base = (
        base_url
        or oe.llm.api_base
        or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
    )
    resolved_key = api_key or oe.llm.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    oe.llm.api_base = resolved_base
    oe.llm.api_key = resolved_key

    if not oe.llm.models:
        oe.llm.models = [
            LLMModelConfig(
                name=model or os.environ.get("EVOSWARM_MODEL", "gpt-4o-mini"),
                api_base=resolved_base,
                api_key=resolved_key,
                weight=1.0,
                temperature=oe.llm.temperature,
                max_tokens=oe.llm.max_tokens,
            )
        ]

    eval_src = evaluator.read_text(encoding="utf-8") if evaluator.exists() else ""
    for m_cfg in oe.llm.models:
        if model:
            m_cfg.name = model
        if base_url or not m_cfg.api_base:
            m_cfg.api_base = resolved_base
        if api_key or not m_cfg.api_key:
            m_cfg.api_key = resolved_key
        if sandbox_llm_base_url and mode == "vllm":
            m_cfg.api_base = sandbox_llm_base_url
            m_cfg.api_key = "EMPTY"
        m_cfg.init_client = _make_factory(  # type: ignore[assignment]
            mode,
            program_path=initial_program,
            evaluator_source=eval_src,
            sandbox=sandbox,
            sandbox_kwargs=dict(sandbox_kwargs or {}),
            enable_thinking=enable_thinking,
            max_tokens=int(m_cfg.max_tokens or oe.llm.max_tokens or 4096),
            temperature=float(m_cfg.temperature if m_cfg.temperature is not None else oe.llm.temperature),
            pi_max_turns=pi_max_turns,
            pi_slot_timeout=pi_slot_timeout,
            swarm_agents=swarm_agents,
            synthesizer_model=synthesizer_model,
            synthesizer_base_url=synthesizer_base_url,
            synthesizer_api_key=synthesizer_api_key,
            role_models=role_models,
            select_best=select_best,
            resolved_eval_sandbox=resolved_eval_sandbox,
            eval_image=eval_image,
            atespace=atespace,
            verify_cmd=verify_cmd,
            board=board,
            sandbox_llm_base_url=sandbox_llm_base_url,
        )
        if mode in ("pi", "swarm"):
            m_cfg.timeout = max(int(m_cfg.timeout or 0), int(pi_slot_timeout) + 90)
            oe.evaluator.timeout = max(int(oe.evaluator.timeout or 0), 120)

    return oe


def run_evolve(
    initial_program: Path | str,
    evaluator: Path | str,
    *,
    config_path: Path | str | None = None,
    mode: EvolveMode = "vllm",
    sandbox: SandboxKind = "local",
    eval_sandbox: EvalSandboxMode = "auto",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    eval_image: str = "python:3.12-slim",
    atespace: str = DEFAULT_ATESPACE,
    sandbox_template: str = DEFAULT_TEMPLATE,
    actor_router_host: str = DEFAULT_ACTOR_ROUTER_HOST,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    enable_thinking: bool | None = None,
    iterations: int | None = None,
    parallel_evaluations: int | None = None,
    pi_max_turns: int = 8,
    pi_slot_timeout: float = 150.0,
    swarm_agents: int = 3,
    synthesizer_model: str = "",
    synthesizer_base_url: str = "",
    synthesizer_api_key: str = "",
    role_models: dict[str, str] | None = None,
    select_best: bool = True,
    verify_cmd: str = "",
    msgboard: bool = False,
    board_advertise_host: str = "",
    board_port: int = 0,
    proxy_advertise_host: str = "",
    proxy_port: int = 0,
    max_token_budget: int | None = None,
    run_id: str = "",
    events_jsonl: str | Path | None = None,
    otlp_endpoint: str | None = None,
    service_name: str | None = None,
    out_dir: Path | str = "runs/evolve",
) -> dict[str, Any]:
    """Run upstream OpenEvolve on any user `initial_program` + `evaluator.py`."""
    prog_path = Path(initial_program).resolve()
    eval_path = Path(evaluator).resolve()
    cfg_path = Path(config_path).resolve() if config_path else None
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    effective_eval_sandbox = resolve_eval_sandbox(sandbox, eval_sandbox)
    resolved_run_id = run_id.strip() or uuid.uuid4().hex[:8]
    resolved_events = str(events_jsonl) if events_jsonl else os.environ.get("EVOSWARM_EVENTS_JSONL", "").strip()
    resolved_otlp = (otlp_endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")).strip()
    resolved_service = (service_name or os.environ.get("OTEL_SERVICE_NAME", "evoswarm")).strip() or "evoswarm"

    sandbox_kwargs: dict[str, Any] = {}
    if sandbox == "docker":
        sandbox_kwargs = {"image": docker_image}
    elif sandbox == "substrate":
        sandbox_kwargs = {
            "atespace": atespace,
            "template": sandbox_template,
            "actor_router_host": actor_router_host,
            "run_id": resolved_run_id,
        }

    def _run_with_services(
        board: BoardEndpoint | None,
        sandbox_llm_base_url: str = "",
        eff_synth_base_url: str = "",
        eff_synth_api_key: str = "",
    ) -> Any:
        oe_cfg = build_openevolve_config(
            prog_path,
            eval_path,
            config_path=cfg_path,
            mode=mode,
            sandbox=sandbox,
            sandbox_kwargs=sandbox_kwargs,
            model=model,
            base_url=base_url,
            api_key=api_key,
            enable_thinking=enable_thinking,
            iterations=iterations,
            parallel_evaluations=parallel_evaluations,
            pi_max_turns=pi_max_turns,
            pi_slot_timeout=pi_slot_timeout,
            swarm_agents=swarm_agents,
            synthesizer_model=synthesizer_model,
            synthesizer_base_url=eff_synth_base_url,
            synthesizer_api_key=eff_synth_api_key,
            role_models=role_models,
            select_best=select_best,
            resolved_eval_sandbox=effective_eval_sandbox,
            eval_image=eval_image,
            atespace=atespace,
            verify_cmd=verify_cmd,
            board=board,
            sandbox_llm_base_url=sandbox_llm_base_url,
        )
        oe_eval: Any = str(eval_path)
        if effective_eval_sandbox in ("docker", "substrate"):
            kind: EvalSandboxKind = effective_eval_sandbox
            oe_eval = SandboxedEvaluator(
                evaluator_path=str(eval_path),
                backend=kind,
                program_filename=prog_path.name,
                image=eval_image,
                atespace=atespace,
                timeout_s=float(oe_cfg.evaluator.timeout or 60),
                feature_dimensions=tuple(oe_cfg.database.feature_dimensions or ()),
                run_id=resolved_run_id,
                events_jsonl=resolved_events,
                otlp_endpoint=resolved_otlp,
                service_name=resolved_service,
            )
        elif resolved_events or resolved_otlp:
            oe_eval = _LocalTelemetryEvaluator(
                evaluator_path=str(eval_path),
                timeout_s=float(oe_cfg.evaluator.timeout or 60),
                run_id=resolved_run_id,
                events_jsonl=resolved_events,
                otlp_endpoint=resolved_otlp,
                service_name=resolved_service,
            )
        return oe_cfg, run_evolution(
            initial_program=str(prog_path),
            evaluator=oe_eval,
            config=oe_cfg,
            iterations=oe_cfg.max_iterations,
            output_dir=str(out_path),
            cleanup=False,
        )

    clean_board_host = board_advertise_host.strip().lower().rstrip(".")
    clean_proxy_host = proxy_advertise_host.strip().lower().rstrip(".")
    use_proxy = (
        (mode in ("pi", "swarm") and sandbox in ("local", "docker"))
        or (sandbox == "substrate" and bool(clean_proxy_host))
        or (max_token_budget is not None)
    )
    board_bind_host = (
        "0.0.0.0" if (sandbox == "docker" or (msgboard and clean_board_host)) else "127.0.0.1"
    )
    proxy_bind_host = (
        "0.0.0.0"
        if (sandbox == "docker" or (sandbox == "substrate" and bool(clean_proxy_host)))
        else "127.0.0.1"
    )
    used_ports: set[int] = set()
    desired_board_port = int(board_port or 0)
    if msgboard and sandbox == "substrate" and clean_board_host and desired_board_port == 0:
        desired_board_port = _pick_free_port(exclude=used_ports)
        used_ports.add(desired_board_port)
    probe_cfg = OpenEvolveConfig.from_yaml(cfg_path) if cfg_path is not None else OpenEvolveConfig()
    proxy_upstream = (
        base_url
        or probe_cfg.llm.api_base
        or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
    )
    proxy_key = api_key or probe_cfg.llm.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    clean_synth_url = synthesizer_base_url.strip()
    effective_synth_key = (
        synthesizer_api_key or os.environ.get("EVOSWARM_SYNTHESIZER_API_KEY", "") or proxy_key
    )

    board_stats: dict[str, int] | None = None
    proxy_stats: dict[str, int] | None = None
    t0 = time.monotonic()
    with contextlib.ExitStack() as stack:
        if sandbox == "substrate":
            def _sweep_run() -> None:
                try:
                    sweep_substrate_actors(
                        atespace=atespace, prefix=run_prefix(resolved_run_id)
                    )
                except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                    logger.debug("substrate cleanup sweep failed: %s", exc)

            stack.callback(_sweep_run)
        endpoint: BoardEndpoint | None = None
        if msgboard:
            endpoint = stack.enter_context(
                EvoSwarmBoard(
                    out_path / "msgboard",
                    host=board_bind_host,
                    port=desired_board_port,
                )
            )
            if sandbox == "substrate" and clean_board_host:
                actual_port = int(urlsplit(endpoint.url).port or desired_board_port)
                used_ports.add(actual_port)
                sandbox_kwargs["board_advertise_host"] = clean_board_host
                sandbox_kwargs["board_port"] = actual_port
        proxy_url = ""
        eff_synth_base_url = clean_synth_url
        eff_synth_api_key = effective_synth_key if clean_synth_url else ""
        proxy_obj: HostLLMProxy | None = None
        run_telemetry: TelemetryEmitter | None = TelemetryEmitter.from_env(
            otlp_endpoint=resolved_otlp or None,
            service_name=resolved_service,
            events_jsonl=resolved_events or None,
            run_id=resolved_run_id,
        )
        if run_telemetry is not None:
            stack.enter_context(run_telemetry)
        if use_proxy:
            desired_proxy_port = int(proxy_port or 0)
            if sandbox == "substrate" and clean_proxy_host and desired_proxy_port == 0:
                desired_proxy_port = _pick_free_port(exclude=used_ports)
            route_upstreams = (
                {"synthesizer": (clean_synth_url, effective_synth_key)} if clean_synth_url else None
            )
            proxy_obj = stack.enter_context(
                HostLLMProxy(
                    upstream_base_url=proxy_upstream,
                    api_key=proxy_key,
                    host=proxy_bind_host,
                    port=desired_proxy_port,
                    max_tokens_budget=max_token_budget,
                    route_upstreams=route_upstreams,
                    telemetry=run_telemetry,
                    run_id=resolved_run_id,
                )
            )
            proxy_url = proxy_obj.url
            if sandbox == "substrate" and clean_proxy_host:
                actual_proxy_port = int(urlsplit(proxy_obj.url).port or desired_proxy_port)
                sandbox_kwargs["proxy_advertise_host"] = clean_proxy_host
                sandbox_kwargs["proxy_port"] = actual_proxy_port
            if clean_synth_url:
                eff_synth_base_url = proxy_obj.url_for("synthesizer")
                eff_synth_api_key = "EMPTY"
        oe_cfg, result = _run_with_services(
            endpoint, proxy_url, eff_synth_base_url, eff_synth_api_key
        )
        if endpoint is not None:
            board_stats = endpoint.stats()
        if proxy_obj is not None:
            proxy_stats = proxy_obj.stats()
    wall_s = round(time.monotonic() - t0, 2)

    totals = extract_usage_totals(out_path)
    summary: dict[str, Any] = {
        "program": str(prog_path),
        "evaluator": str(eval_path),
        "mode": mode,
        "sandbox": sandbox,
        "eval_sandbox": effective_eval_sandbox,
        "model": oe_cfg.llm.models[0].name if oe_cfg.llm.models else "",
        "iterations": oe_cfg.max_iterations,
        "msgboard": bool(msgboard),
        "best_score": float(result.best_score),
        "best_metrics": dict(result.metrics or {}),
        "best_artifacts": _decode_artifacts(result.best_program),
        "wall_seconds": wall_s,
        "out_dir": str(out_path),
        **totals,
    }
    if board_stats is not None:
        summary["msgboard_stats"] = board_stats
    if proxy_stats is not None:
        summary["proxy_stats"] = proxy_stats
    if role_models:
        summary["role_models"] = dict(role_models)
    if synthesizer_model:
        summary["synthesizer_model"] = synthesizer_model
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary
