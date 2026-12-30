"""OpenEvolve bolt-on: runs any standard `initial_program + evaluator.py + config.yaml`."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import socket
import tempfile
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml

try:
    from openevolve.api import run_evolution
    from openevolve.config import Config as OpenEvolveConfig
    from openevolve.config import LLMModelConfig
    from openevolve.controller import EvolutionFailedError
except ModuleNotFoundError as exc:
    raise ImportError(
        "Evolution runner requires optional extra 'evolve': install 'wsp-workbench[evolve]'"
    ) from exc

from wsp_workbench.evolution.auth_proxy import HostLLMProxy
from wsp_workbench.evolution.board import BoardEndpoint, EvoSwarmBoard
from wsp_workbench.evolution.evaluators.sandboxed import (
    EvalSandboxKind,
    SandboxedEvaluator,
    run_evaluator_local,
)
from wsp_workbench.evolution.generators.pi_agent import PiAgentLLM
from wsp_workbench.evolution.generators.swarm import SwarmLLM
from wsp_workbench.evolution.generators.vllm_openai import (
    DEFAULT_RETRIES as DEFAULT_SYNTH_RETRIES,
)
from wsp_workbench.evolution.generators.vllm_openai import (
    DEFAULT_RETRY_DELAY_S as DEFAULT_SYNTH_RETRY_DELAY_S,
)
from wsp_workbench.evolution.generators.vllm_openai import (
    DEFAULT_TIMEOUT_S as DEFAULT_SYNTH_TIMEOUT_S,
)
from wsp_workbench.evolution.generators.vllm_openai import VLLMOpenAILLM
from wsp_workbench.evolution.session import (
    SESSION_LEDGER_FILENAME,
    TOKEN_SOURCE_FALLBACK,
    TOKEN_SOURCE_PROXY,
    RunSession,
    SessionError,
    SessionLock,
    SessionPathError,
    canonical_json_sha256,
    compute_segment_usage_delta,
    find_latest_checkpoint_rel,
    git_provenance,
    sha256_file,
    validate_checkpoint_dir,
)
from wsp_workbench.runtime.sandboxes import (
    DEFAULT_ACTOR_ROUTER_HOST,
    DEFAULT_ATESPACE,
    DEFAULT_TEMPLATE,
    SandboxKind,
    run_prefix,
    sweep_substrate_actors,
)
from wsp_workbench.runtime.sandboxes.docker import DEFAULT_DOCKER_IMAGE
from wsp_workbench.serving.managed_proxy import ManagedCartridgeProxy
from wsp_workbench.serving.proxy import BackendConfig
from wsp_workbench.serving.swarm import (
    ResolvedRoleRoster,
    SwarmSpec,
    load_swarm_input,
    normalize_role_counts,
    normalize_role_models,
    resolve_role_roster,
)
from wsp_workbench.telemetry import TelemetryExporter

logger = logging.getLogger(__name__)

EvolveMode = Literal["vllm", "pi", "swarm"]
EvalSandboxMode = Literal["auto", "none", "docker", "substrate"]


def _has_separate_evaluator_models(
    oe_cfg: OpenEvolveConfig, *, proxy_url: str = ""
) -> bool:
    """Return True when evaluator LLM models are distinct from `llm.models` or bypass the proxy."""
    eval_models = list(getattr(oe_cfg.llm, "evaluator_models", None) or ())
    if not eval_models:
        return False
    gen_model_ids = {id(m) for m in (getattr(oe_cfg.llm, "models", None) or ())}
    if any(id(m) not in gen_model_ids for m in eval_models):
        return True
    if bool(getattr(oe_cfg.evaluator, "use_llm_feedback", False)) and proxy_url:
        norm_proxy = proxy_url.rstrip("/")
        return any(
            (getattr(m, "api_base", "") or "").rstrip("/") != norm_proxy
            for m in eval_models
        )
    return False


def _resolve_proxy_timeout_s(llm_cfg: Any, *, floor_s: float = 180.0) -> float:
    """Resolve proxy HTTP timeout from OpenEvolve LLM config with a safety floor."""
    candidates: list[float] = [float(floor_s)]
    raw_values = [getattr(llm_cfg, "timeout", None)]
    for model_cfg in getattr(llm_cfg, "models", None) or ():
        raw_values.append(getattr(model_cfg, "timeout", None))
    for raw in raw_values:
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and val > 0:
            candidates.append(val)
    return max(candidates)


def synthesizer_timeout_budget_s(
    *,
    timeout_s: float = DEFAULT_SYNTH_TIMEOUT_S,
    retries: int = DEFAULT_SYNTH_RETRIES,
    retry_delay_s: float = DEFAULT_SYNTH_RETRY_DELAY_S,
) -> float:
    """Upper-bound wall budget for `VLLMOpenAILLM` synthesis including retries and sleep."""
    eff_retries = max(0, int(retries))
    return float(eff_retries + 1) * float(timeout_s) + float(eff_retries) * float(retry_delay_s)


def swarm_selection_budget_s(
    *,
    swarm_agents: int,
    role_models: tuple[tuple[str, str], ...] | dict[str, str] | None,
    eval_timeout_s: float,
    select_best: bool,
) -> float:
    """Upper-bound wall budget for sequential `SwarmLLM._select_best_candidate` grading."""
    if not select_best:
        return 0.0
    n_specialists = max(2, int(swarm_agents), len(normalize_role_models(role_models)))
    return float(n_specialists + 1) * float(eval_timeout_s)


@dataclass(frozen=True)
class SandboxSpec:
    """Sandbox and network-advertisement configuration for an evolution run."""

    backend: SandboxKind = "local"
    eval_sandbox: EvalSandboxMode = "auto"
    docker_image: str = DEFAULT_DOCKER_IMAGE
    eval_image: str = "python:3.12-slim"
    atespace: str = DEFAULT_ATESPACE
    template: str = DEFAULT_TEMPLATE
    actor_router_host: str = DEFAULT_ACTOR_ROUTER_HOST
    board_advertise_host: str = ""
    board_port: int = 0
    proxy_advertise_host: str = ""
    proxy_port: int = 0


@dataclass(frozen=True)
class GeneratorSpec:
    """Generator mode, endpoint, agent-budget, and swarm-routing configuration."""

    mode: EvolveMode = "vllm"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    enable_thinking: bool | None = None
    pi_max_turns: int = 8
    pi_slot_timeout: float = 150.0
    swarm_agents: int | None = None
    synthesizer_model: str = ""
    synthesizer_base_url: str = ""
    synthesizer_api_key: str = ""
    role_models: tuple[tuple[str, str], ...] | dict[str, str] | None = None
    role_counts: tuple[tuple[str, int], ...] | dict[str, int] | None = None
    select_best: bool = True
    verify_cmd: str = ""
    msgboard: bool = False
    max_token_budget: int | None = None
    swarm_path: Path | str | None = None
    ensemble_path: Path | str | None = None
    resolved_swarm: SwarmSpec | None = None
    manage_proxy: bool = False
    synthesizer_role: str = ""
    preflight_evaluator: bool = True
    proxy_cache_dir: Path | str | None = None
    proxy_bases_dir: Path | str | None = None
    proxy_catalog: str = ""
    proxy_remote_hf_passthrough: bool = False
    proxy_max_loras: int = 8
    proxy_startup_timeout_s: float = 15.0


@dataclass(frozen=True)
class TelemetrySpec:
    """Run identity and telemetry export configuration."""

    run_id: str = ""
    events_jsonl: str | Path | None = None
    otlp_endpoint: str | None = None
    service_name: str | None = None


@dataclass(frozen=True)
class RunSpec:
    """Complete specification for `build_openevolve_config` and `run_evolve`."""

    initial_program: Path | str
    evaluator: Path | str
    config_path: Path | str | None = None
    iterations: int | None = None
    parallel_evaluations: int | None = None
    seed: int | None = None
    out_dir: Path | str = "runs/evolve"
    sandbox: SandboxSpec = field(default_factory=SandboxSpec)
    generator: GeneratorSpec = field(default_factory=GeneratorSpec)
    telemetry: TelemetrySpec = field(default_factory=TelemetrySpec)
    preserve_zero_candidate_outcome: bool = False
    session_dir: Path | str | None = None
    resume_from: Path | str | None = None
    strict_resume: bool = False


@dataclass(frozen=True)
class _LocalTelemetryEvaluator:
    """Picklable wrapper emitting telemetry for local (`eval_sandbox='none'`) evaluations."""

    evaluator_path: str
    timeout_s: float
    run_id: str
    events_jsonl: str
    otlp_endpoint: str
    service_name: str
    program_filename: str = "solution.py"
    eval_phase: str = ""

    def evaluate_source(self, program_source: str) -> Any:
        with tempfile.TemporaryDirectory(prefix="evoswarm-local-eval-") as tmp:
            prog_path = Path(tmp) / self.program_filename
            prog_path.write_text(program_source, encoding="utf-8")
            return self(str(prog_path))

    def __call__(self, program_path: str) -> Any:
        return run_evaluator_local(
            Path(self.evaluator_path),
            Path(program_path),
            timeout_s=self.timeout_s,
            run_id=self.run_id,
            eval_phase=self.eval_phase,
            events_jsonl=self.events_jsonl or None,
            otlp_endpoint=self.otlp_endpoint or None,
            service_name=self.service_name or None,
        )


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


class OpenEvolveClientFactory:
    """Picklable factory for OpenEvolve `LLMModelConfig.init_client`.

    Intentionally a plain class (not a dataclass) so `dataclasses.asdict()`
    inside OpenEvolve's `ProcessParallelController` keeps it callable.
    """

    def __init__(
        self,
        *,
        mode: EvolveMode = "vllm",
        program_filename: str = "solution.py",
        seed_code: str = "",
        evaluator_source: str = "",
        sandbox_backend: SandboxKind = "local",
        sandbox_kwargs: dict[str, Any] | None = None,
        enable_thinking: bool | None = None,
        max_tokens: int = 16384,
        context_window: int = 32768,
        temperature: float = 0.7,
        timeout: float = 120.0,
        max_turns: int = 8,
        output_budget: int | None = None,
        command_timeout_s: float = 15.0,
        slot_timeout_s: float = 150.0,
        swarm_agents: int = 3,
        synthesizer_model: str = "",
        synthesizer_base_url: str = "",
        synthesizer_api_key: str = "",
        role_models: tuple[tuple[str, str], ...] | dict[str, str] | None = None,
        role_counts: tuple[tuple[str, int], ...] | dict[str, int] | None = None,
        select_best: bool = True,
        roles: list[tuple[str, str]] | None = None,
        resolved_eval_sandbox: str = "none",
        eval_image: str = "python:3.12-slim",
        atespace: str = DEFAULT_ATESPACE,
        eval_timeout_s: float = 60.0,
        verify_cmd: str = "",
        board: BoardEndpoint | None = None,
        sandbox_llm_base_url: str = "",
        eff_synth_base_url: str = "",
        eff_synth_api_key: str = "",
        candidate_evaluator: Any = None,
    ) -> None:
        if mode not in ("vllm", "pi", "swarm"):
            raise ValueError(f"Unsupported evolve mode: {mode!r} (choose vllm, pi, or swarm)")
        self.mode: EvolveMode = mode
        self.program_filename = program_filename
        self.seed_code = seed_code
        self.evaluator_source = evaluator_source
        self.sandbox_backend: SandboxKind = sandbox_backend
        self.sandbox_kwargs = dict(sandbox_kwargs or {})
        self.enable_thinking = enable_thinking
        self.max_tokens = int(max_tokens)
        self.context_window = int(context_window)
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.max_turns = int(max_turns)
        self.output_budget = int(output_budget) if output_budget is not None else 0
        self.command_timeout_s = float(command_timeout_s)
        self.slot_timeout_s = float(slot_timeout_s)
        self.swarm_agents = int(swarm_agents)
        self.synthesizer_model = synthesizer_model
        self.synthesizer_base_url = synthesizer_base_url
        self.synthesizer_api_key = synthesizer_api_key
        self.role_models = normalize_role_models(role_models)
        self.role_counts = normalize_role_counts(role_counts)
        self.select_best = bool(select_best)
        self.roles = roles
        self.resolved_eval_sandbox = resolved_eval_sandbox
        self.eval_image = eval_image
        self.atespace = atespace
        self.eval_timeout_s = float(eval_timeout_s)
        self.verify_cmd = verify_cmd
        self.board = board
        self.sandbox_llm_base_url = sandbox_llm_base_url
        self.eff_synth_base_url = eff_synth_base_url or synthesizer_base_url
        self.eff_synth_api_key = (
            eff_synth_api_key if eff_synth_base_url else synthesizer_api_key
        )
        self.candidate_evaluator = candidate_evaluator
        self.synthesis_budget_s = (
            synthesizer_timeout_budget_s() if self.mode == "swarm" else 0.0
        )
        self.selection_budget_s = (
            swarm_selection_budget_s(
                swarm_agents=self.swarm_agents,
                role_models=self.role_models,
                eval_timeout_s=self.eval_timeout_s,
                select_best=self.select_best,
            )
            if self.mode == "swarm"
            else 0.0
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, OpenEvolveClientFactory) and self.__dict__ == other.__dict__

    def __call__(self, model_cfg: Any) -> Any:
        if self.mode == "vllm":
            return VLLMOpenAILLM(
                model=model_cfg.name,
                api_base=model_cfg.api_base,
                api_key=getattr(model_cfg, "api_key", None) or "EMPTY",
                temperature=(
                    model_cfg.temperature
                    if getattr(model_cfg, "temperature", None) is not None
                    else self.temperature
                ),
                max_tokens=getattr(model_cfg, "max_tokens", None) or self.max_tokens,
                timeout=float(getattr(model_cfg, "timeout", None) or self.timeout),
                retries=int(getattr(model_cfg, "retries", None) or 2),
                retry_delay=float(getattr(model_cfg, "retry_delay", None) or 2.0),
                enable_thinking=self.enable_thinking,
                board=self.board,
            )
        if self.mode == "pi":
            return PiAgentLLM(
                model=model_cfg.name,
                program_filename=self.program_filename,
                seed_code=self.seed_code,
                sandbox_backend=self.sandbox_backend,
                sandbox_kwargs=self.sandbox_kwargs,
                api_base=getattr(model_cfg, "api_base", None) or "",
                api_key=getattr(model_cfg, "api_key", None) or "EMPTY",
                sandbox_llm_base_url=self.sandbox_llm_base_url,
                verify_cmd=self.verify_cmd,
                evaluator_source=self.evaluator_source,
                max_tokens=self.max_tokens,
                max_turns=self.max_turns,
                output_budget=self.output_budget,
                command_timeout_s=self.command_timeout_s,
                slot_timeout_s=self.slot_timeout_s,
                enable_thinking=self.enable_thinking,
                context_window=self.context_window,
                board=self.board,
            )
        return SwarmLLM(
            model=model_cfg.name,
            api_base=model_cfg.api_base,
            api_key=getattr(model_cfg, "api_key", None) or "EMPTY",
            sandbox_llm_base_url=self.sandbox_llm_base_url,
            synthesizer_model=self.synthesizer_model,
            synthesizer_base_url=self.eff_synth_base_url,
            synthesizer_api_key=self.eff_synth_api_key,
            role_models=self.role_models,
            role_counts=self.role_counts,
            program_filename=self.program_filename,
            seed_code=self.seed_code,
            sandbox_backend=self.sandbox_backend,
            sandbox_kwargs=self.sandbox_kwargs,
            verify_cmd=self.verify_cmd,
            evaluator_source=self.evaluator_source,
            eval_sandbox=self.resolved_eval_sandbox,
            eval_image=self.eval_image,
            atespace=self.atespace,
            select_best=self.select_best,
            swarm_agents=self.swarm_agents,
            roles=self.roles,
            max_tokens=self.max_tokens,
            max_turns=self.max_turns,
            output_budget=self.output_budget,
            command_timeout_s=self.command_timeout_s,
            slot_timeout_s=self.slot_timeout_s,
            enable_thinking=self.enable_thinking,
            context_window=self.context_window,
            board=self.board,
            candidate_evaluator=self.candidate_evaluator,
            timeout_s=self.eval_timeout_s,
        )


def run_baseline_preflight(
    evaluator: Any,
    program_path: Path,
) -> dict[str, Any]:
    """Evaluate untouched `initial_program` once through the effective backend.

    Rejects execution crashes, `eval_failed=true`, malformed results, and
    missing or non-finite `combined_score`. Legitimate low finite scores pass.
    """
    t0 = time.monotonic()
    try:
        if isinstance(evaluator, (str, Path)):
            res = run_evaluator_local(Path(evaluator), program_path, timeout_s=120.0)
        else:
            res = evaluator(str(program_path))
    except Exception as exc:  # noqa: BLE001 - fail fast with diagnostic before LLM spend
        raise RuntimeError(
            f"Baseline evaluator preflight crashed on {program_path}: {exc}"
        ) from exc
    elapsed_s = round(time.monotonic() - t0, 3)

    if hasattr(res, "metrics"):
        metrics = getattr(res, "metrics", None)
        artifacts = getattr(res, "artifacts", None) or {}
    elif isinstance(res, dict):
        if "metrics" in res and isinstance(res["metrics"], dict):
            metrics = res["metrics"]
            artifacts = res.get("artifacts") or {}
        else:
            metrics = res
            artifacts = {}
    else:
        raise RuntimeError(
            f"Baseline evaluator preflight returned malformed result type {type(res).__name__}."
        )

    if not isinstance(metrics, dict):
        raise RuntimeError(
            f"Baseline evaluator preflight returned non-dict metrics: {type(metrics).__name__}."
        )
    if str(artifacts.get("eval_failed", "")).lower() == "true":
        detail = artifacts.get("error") or artifacts.get("stderr") or "eval_failed=true"
        raise RuntimeError(
            f"Baseline evaluator preflight failed on {program_path}: {detail}"
        )
    if "combined_score" not in metrics:
        raise RuntimeError(
            f"Baseline evaluator preflight missing 'combined_score' in metrics: {sorted(metrics.keys())}."
        )
    raw_score = metrics["combined_score"]
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise RuntimeError(
            f"Baseline evaluator preflight returned non-numeric combined_score: {raw_score!r}."
        )
    score = float(raw_score)
    if not math.isfinite(score):
        raise RuntimeError(
            f"Baseline evaluator preflight returned non-finite combined_score: {raw_score!r}."
        )
    return {
        "passed": True,
        "score": score,
        "wall_seconds": elapsed_s,
    }


def _resolve_swarm_overrides(
    gen: GeneratorSpec,
) -> tuple[SwarmSpec | None, ResolvedRoleRoster | None, dict[str, str], str, str]:
    """Resolve optional `wsp-swarm/v1` or `wsp-ensemble/v1` via one unified roster path."""
    if gen.resolved_swarm is not None:
        if gen.swarm_path is not None and gen.ensemble_path is not None:
            raise ValueError(
                "Provide at most one of swarm_path (--swarm) or ensemble_path (--ensemble)."
            )
        swarm: SwarmSpec | None = gen.resolved_swarm
    else:
        swarm, _input_kind = load_swarm_input(
            swarm_path=gen.swarm_path,
            ensemble_path=gen.ensemble_path,
        )
    if swarm is None:
        if gen.synthesizer_role.strip():
            raise ValueError(
                "synthesizer_role requires swarm_path or ensemble_path to validate against declared roles."
            )
        return None, None, normalize_role_models(gen.role_models), gen.synthesizer_model, ""
    roster = resolve_role_roster(
        swarm=swarm,
        role_models=gen.role_models,
        role_counts=gen.role_counts,
        swarm_agents=gen.swarm_agents,
        synthesizer_role=gen.synthesizer_role,
        synthesizer_model=gen.synthesizer_model,
    )
    return (
        swarm,
        roster,
        roster.role_models,
        roster.synthesizer_model,
        roster.synthesizer_role,
    )


_ZERO_CAND_RE = re.compile(
    r"0/(\d+)\s+iterations\s+produced\s+a\s+candidate\s+program",
    re.IGNORECASE,
)
_LAST_ERR_RE = re.compile(r"Last error:\s*(.+)$", re.IGNORECASE | re.DOTALL)
_ALLOWED_GENERATION_FAILURE_RE = re.compile(
    r"^(?:"
    r"No valid code found in response|"
    r"No valid code extracted|"
    r"No valid diffs? found in response|"
    r"None of the \d+ SEARCH block\(s\) matched.*|"
    r"Diff did not change the parent program|"
    r"Rewrite is identical to the parent program|"
    r"All edits were outside the EVOLVE-BLOCK regions|"
    r"EVOLVE-BLOCK markers were changed or removed; expected \d+ evolve block\(s\)|"
    r"Malformed SEARCH/REPLACE delimiter sequence|"
    r"Unmatched SEARCH/REPLACE delimiter outside a diff block|"
    r"changes_description was not updated or empty, program is discarded|"
    r"Generated code exceeds maximum length.*|"
    r"Failed to apply diff|"
    r"Invalid diff|"
    r"Syntax error|"
    r"Empty response"
    r")(?:\s*[:\(].*)?$",
    re.IGNORECASE,
)
_ITER_WARN_RE = re.compile(
    r"WARNING\s*-\s*Iteration\s+(\d+)\s+error(?:\s*\[[^\]]+\])?:\s*(.+)$"
)
_ZERO_CAND_SUMMARY_LOG_RE = re.compile(
    r"ERROR\s*-\s*(?:❌\s*)?None of the\s+(\d+)\s+iterations produced a candidate program\.\s*"
    r"Last error:\s*(.+)$"
)


def _strip_token_metadata(raw_reason: str) -> str:
    """Strip trailing `| tokens: ...` usage metadata before classifying a failure reason."""
    return raw_reason.split("| tokens:", 1)[0].strip()


def _is_allowed_generation_failure(raw_reason: str) -> bool:
    reason = _strip_token_metadata(raw_reason)
    return bool(reason and _ALLOWED_GENERATION_FAILURE_RE.fullmatch(reason))


def _extract_zero_candidate_info(exc: BaseException) -> tuple[int, str]:
    msg = str(exc).strip()
    m_iter = _ZERO_CAND_RE.search(msg)
    completed = int(m_iter.group(1)) if m_iter else 0
    m_err = _LAST_ERR_RE.search(msg)
    last_error = _strip_token_metadata(m_err.group(1)) if m_err else _strip_token_metadata(msg)
    return completed, last_error


def _validate_zero_candidate_log(log_text: str, expected_iters: int) -> str | None:
    """Validate that a zero-candidate log covers every iteration with allowlisted failures only.

    Returns `None` when strictly valid; otherwise returns a short rejection reason.
    """
    if expected_iters <= 0:
        return f"invalid expected_iters={expected_iters}"
    if not log_text.strip():
        return "empty OpenEvolve log"
    seen_iters: dict[int, str] = {}
    for line in log_text.splitlines():
        low = line.lower()
        if "timed out" in low or "worker timeout" in low:
            return f"timeout line in log: {line.strip()}"
        if " - ERROR - " in line:
            m_sum = _ZERO_CAND_SUMMARY_LOG_RE.search(line)
            if not m_sum:
                return f"unexpected ERROR line in log: {line.strip()}"
            if int(m_sum.group(1)) != expected_iters:
                return f"summary count {m_sum.group(1)} != expected {expected_iters}"
            if not _is_allowed_generation_failure(m_sum.group(2)):
                return f"disallowed summary failure reason: {_strip_token_metadata(m_sum.group(2))!r}"
            continue
        m_warn = _ITER_WARN_RE.search(line)
        if m_warn:
            iter_idx = int(m_warn.group(1))
            reason = _strip_token_metadata(m_warn.group(2))
            if not _is_allowed_generation_failure(reason):
                return f"disallowed iteration {iter_idx} failure reason: {reason!r}"
            if iter_idx in seen_iters:
                return f"duplicate iteration {iter_idx} failure record"
            seen_iters[iter_idx] = reason
    expected_set = set(range(1, expected_iters + 1))
    if set(seen_iters.keys()) != expected_set:
        return (
            f"log failure coverage {sorted(seen_iters.keys())} != "
            f"expected {sorted(expected_set)}"
        )
    return None


def _summarize_proxy_trace(events_path: str, run_id: str) -> dict[str, int]:
    counts = {
        "requests": 0,
        "ok_requests": 0,
        "http_errors": 0,
        "truncations": 0,
        "bad_lines": 0,
    }
    if not events_path:
        return counts
    p = Path(events_path)
    if not p.is_file():
        return counts
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            counts["bad_lines"] += 1
            continue
        if not isinstance(rec, dict):
            counts["bad_lines"] += 1
            continue
        if rec.get("name") != "wsp.auth_proxy.request":
            continue
        rec_run = str(rec.get("wsp.run_id") or rec.get("evoswarm.run_id") or "")
        if run_id and rec_run and rec_run != run_id:
            continue
        counts["requests"] += 1
        status_code = int(rec.get("status_code") or 0)
        error_class = str(rec.get("error_class") or "")
        if error_class or status_code >= 400 or status_code == 0:
            counts["http_errors"] += 1
        elif 200 <= status_code < 300:
            counts["ok_requests"] += 1
        if str(rec.get("finish_reason") or "") == "length":
            counts["truncations"] += 1
    return counts


def _extract_parent_lineage(out_path: Path) -> list[dict[str, Any]]:
    """Extract ordered program parent IDs and scores from OpenEvolve checkpoints if present."""
    programs_dir = out_path / "checkpoints"
    if not programs_dir.is_dir():
        return []
    ckpts = sorted(programs_dir.glob("checkpoint_*"))
    if not ckpts:
        return []
    prog_dir = ckpts[-1] / "programs"
    if not prog_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for p in sorted(prog_dir.glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        metrics = doc.get("metrics") or {}
        entries.append(
            {
                "id": doc.get("id", p.stem),
                "parent_id": doc.get("parent_id"),
                "iteration_found": doc.get("iteration_found"),
                "timestamp": doc.get("timestamp"),
                "score": metrics.get("combined_score"),
            }
        )
    entries.sort(key=lambda e: (e.get("timestamp") or 0, str(e.get("id") or "")))
    return entries


def build_openevolve_config(
    spec: RunSpec,
    *,
    board: BoardEndpoint | None = None,
    sandbox_kwargs: dict[str, Any] | None = None,
    sandbox_llm_base_url: str = "",
    eff_synth_base_url: str = "",
    eff_synth_api_key: str = "",
    resolved_eval_sandbox: str | None = None,
    candidate_evaluator: Any = None,
    resolved_swarm_snapshot: tuple[
        SwarmSpec | None,
        ResolvedRoleRoster | None,
        dict[str, str],
        str,
        str,
    ] | None = None,
) -> OpenEvolveConfig:
    """Load an upstream OpenEvolve `config.yaml` (or defaults) and attach our generator."""
    prog_path = Path(spec.initial_program)
    eval_path = Path(spec.evaluator)
    cfg_path = Path(spec.config_path) if spec.config_path is not None else None
    gen = spec.generator
    sb = spec.sandbox

    eff_eval_sandbox = (
        resolved_eval_sandbox
        if resolved_eval_sandbox is not None
        else resolve_eval_sandbox(sb.backend, sb.eval_sandbox)
    )

    raw_yaml: dict[str, Any] = {}
    if cfg_path is not None:
        loaded_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded_yaml, dict):
            raw_yaml = loaded_yaml
    raw_llm = raw_yaml.get("llm") if isinstance(raw_yaml.get("llm"), dict) else {}
    explicit_llm_max_tokens = raw_llm.get("max_tokens") is not None
    raw_models = raw_llm.get("models") if isinstance(raw_llm.get("models"), list) else []
    explicit_model_max_tokens = [
        isinstance(entry, dict) and entry.get("max_tokens") is not None
        for entry in raw_models
    ]
    raw_eval_models = (
        raw_llm.get("evaluator_models")
        if isinstance(raw_llm.get("evaluator_models"), list)
        else []
    )
    explicit_eval_model_max_tokens = [
        isinstance(entry, dict) and entry.get("max_tokens") is not None
        for entry in raw_eval_models
    ]

    oe = (
        OpenEvolveConfig.from_yaml(cfg_path)
        if cfg_path is not None
        else OpenEvolveConfig()
    )
    if not explicit_llm_max_tokens:
        # Override OpenEvolve's inherited LLMConfig.max_tokens=4096 when omitted in YAML.
        oe.llm.max_tokens = 16384
        for idx, m_cfg in enumerate(oe.llm.models):
            has_explicit = (
                idx < len(explicit_model_max_tokens) and explicit_model_max_tokens[idx]
            )
            if not has_explicit:
                m_cfg.max_tokens = 16384
        for idx, m_cfg in enumerate(oe.llm.evaluator_models):
            if raw_eval_models:
                has_explicit = (
                    idx < len(explicit_eval_model_max_tokens)
                    and explicit_eval_model_max_tokens[idx]
                )
            else:
                has_explicit = (
                    idx < len(explicit_model_max_tokens) and explicit_model_max_tokens[idx]
                )
            if not has_explicit:
                m_cfg.max_tokens = 16384
    if spec.iterations is not None:
        oe.max_iterations = int(spec.iterations)
    if spec.parallel_evaluations is not None:
        oe.evaluator.parallel_evaluations = int(spec.parallel_evaluations)
    if spec.seed is not None:
        oe.random_seed = int(spec.seed)

    resolved_base = (
        gen.base_url
        or oe.llm.api_base
        or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
    )
    resolved_key = gen.api_key or oe.llm.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    oe.llm.api_base = resolved_base
    oe.llm.api_key = resolved_key

    if resolved_swarm_snapshot is not None:
        (
            resolved_swarm,
            resolved_roster,
            resolved_role_models,
            resolved_synth_model,
            _resolved_synth_role,
        ) = resolved_swarm_snapshot
    else:
        (
            resolved_swarm,
            resolved_roster,
            resolved_role_models,
            resolved_synth_model,
            _resolved_synth_role,
        ) = _resolve_swarm_overrides(gen)
    if resolved_swarm is not None and resolved_roster is not None:
        eff_role_models: tuple[tuple[str, str], ...] | dict[str, str] | None = resolved_roster.role_models
        eff_roles: list[tuple[str, str]] | None = list(resolved_roster.roles)
        default_model_name = gen.model or (
            resolved_synth_model or next(iter(resolved_roster.role_models.values()))
        )
        eff_swarm_agents = resolved_roster.agent_count
        eff_role_counts: tuple[tuple[str, int], ...] | dict[str, int] | None = resolved_roster.role_counts
    else:
        eff_role_models = gen.role_models
        eff_roles = None
        default_model_name = gen.model or os.environ.get("EVOSWARM_MODEL", "gpt-4o-mini")
        eff_swarm_agents = int(gen.swarm_agents) if gen.swarm_agents is not None else 3
        eff_role_counts = gen.role_counts

    if not oe.llm.models:
        oe.llm.models = [
            LLMModelConfig(
                name=default_model_name,
                api_base=resolved_base,
                api_key=resolved_key,
                weight=1.0,
                temperature=oe.llm.temperature,
                max_tokens=oe.llm.max_tokens,
            )
        ]

    if gen.mode in ("pi", "swarm"):
        oe.evaluator.timeout = max(int(oe.evaluator.timeout or 0), 120)

    seed_code = prog_path.read_text(encoding="utf-8")
    eval_src = eval_path.read_text(encoding="utf-8") if eval_path.exists() else ""
    max_turns = gen.pi_max_turns
    eval_timeout_s = float(oe.evaluator.timeout or 60)

    for m_cfg in oe.llm.models:
        if gen.model:
            m_cfg.name = gen.model
        elif resolved_swarm is not None and not gen.model:
            m_cfg.name = default_model_name
        if gen.base_url or not m_cfg.api_base:
            m_cfg.api_base = resolved_base
        if gen.api_key or not m_cfg.api_key:
            m_cfg.api_key = resolved_key
        if sandbox_llm_base_url and (gen.mode == "vllm" or gen.manage_proxy):
            m_cfg.api_base = sandbox_llm_base_url
            m_cfg.api_key = "EMPTY"
        m_cfg.init_client = OpenEvolveClientFactory(  # type: ignore[assignment]
            mode=gen.mode,
            program_filename=prog_path.name,
            seed_code=seed_code,
            evaluator_source=eval_src,
            sandbox_backend=sb.backend,
            sandbox_kwargs=dict(sandbox_kwargs or {}),
            enable_thinking=gen.enable_thinking,
            max_tokens=int(m_cfg.max_tokens or oe.llm.max_tokens or 16384),
            temperature=float(
                m_cfg.temperature if m_cfg.temperature is not None else oe.llm.temperature
            ),
            timeout=float(oe.llm.timeout or 120.0),
            max_turns=max_turns,
            slot_timeout_s=gen.pi_slot_timeout,
            swarm_agents=eff_swarm_agents,
            synthesizer_model=resolved_synth_model,
            synthesizer_base_url=gen.synthesizer_base_url,
            synthesizer_api_key=gen.synthesizer_api_key,
            role_models=eff_role_models,
            role_counts=eff_role_counts,
            roles=eff_roles,
            select_best=gen.select_best,
            resolved_eval_sandbox=eff_eval_sandbox,
            eval_image=sb.eval_image,
            atespace=sb.atespace,
            eval_timeout_s=eval_timeout_s,
            verify_cmd=gen.verify_cmd,
            board=board,
            sandbox_llm_base_url=sandbox_llm_base_url,
            eff_synth_base_url=eff_synth_base_url,
            eff_synth_api_key=eff_synth_api_key,
            candidate_evaluator=candidate_evaluator,
        )
        if gen.mode in ("pi", "swarm"):
            synthesis_s = synthesizer_timeout_budget_s() if gen.mode == "swarm" else 0.0
            selection_s = (
                swarm_selection_budget_s(
                    swarm_agents=eff_swarm_agents,
                    role_models=eff_role_models,
                    eval_timeout_s=eval_timeout_s,
                    select_best=gen.select_best,
                )
                if gen.mode == "swarm"
                else 0.0
            )
            m_cfg.timeout = max(
                int(m_cfg.timeout or 0),
                int(gen.pi_slot_timeout) + 90 + math.ceil(synthesis_s) + math.ceil(selection_s),
            )

    return oe


def _resolve_session_config_inputs(
    *,
    spec: RunSpec,
    prog_path: Path,
    eval_path: Path,
    cfg_path: Path | None,
    probe_cfg: OpenEvolveConfig,
    effective_eval_sandbox: str,
    resolved_swarm: SwarmSpec | None,
    resolved_roster: ResolvedRoleRoster | None,
    resolved_role_models: dict[str, str],
    resolved_synth_model: str,
    resolved_synth_role: str,
    backend_upstream: str,
) -> tuple[str, dict[str, Any]]:
    """Compute canonical `config_sha256` over resolved, credential-free run inputs."""
    gen = spec.generator
    sb = spec.sandbox
    eff_iterations = int(
        spec.iterations if spec.iterations is not None else probe_cfg.max_iterations
    )
    eff_parallel = int(
        spec.parallel_evaluations
        if spec.parallel_evaluations is not None
        else probe_cfg.evaluator.parallel_evaluations
    )
    eff_seed = int(spec.seed) if spec.seed is not None else probe_cfg.random_seed
    norm_role_counts = normalize_role_counts(gen.role_counts)
    eff_swarm_agents = (
        resolved_roster.agent_count
        if resolved_roster is not None
        else (int(gen.swarm_agents) if gen.swarm_agents is not None else 3)
    )
    resolved_inputs: dict[str, Any] = {
        "initial_program": {
            "filename": prog_path.name,
            "sha256": sha256_file(prog_path),
        },
        "evaluator": {
            "filename": eval_path.name,
            "sha256": sha256_file(eval_path),
        },
        "config_yaml_sha256": sha256_file(cfg_path) if cfg_path is not None else None,
        "swarm_name": resolved_swarm.name if resolved_swarm is not None else None,
        "swarm_sha256": (
            resolved_swarm.canonical_sha256() if resolved_swarm is not None else None
        ),
        "swarm_ensemble_count": (
            len(resolved_swarm.ensembles) if resolved_swarm is not None else None
        ),
        "ensemble_sha256": (
            resolved_swarm.single_ensemble.canonical_sha256()
            if (resolved_swarm is not None and resolved_swarm.is_single_ensemble)
            else None
        ),
        "iterations": eff_iterations,
        "parallel_evaluations": eff_parallel,
        "seed": eff_seed,
        "preserve_zero_candidate_outcome": bool(spec.preserve_zero_candidate_outcome),
        "sandbox": {
            "backend": sb.backend,
            "eval_sandbox": effective_eval_sandbox,
            "docker_image": sb.docker_image,
            "eval_image": sb.eval_image,
            "atespace": sb.atespace,
            "template": sb.template,
            "actor_router_host": sb.actor_router_host,
        },
        "generator": {
            "mode": gen.mode,
            "model": gen.model,
            "base_url": backend_upstream,
            "enable_thinking": gen.enable_thinking,
            "pi_max_turns": int(gen.pi_max_turns),
            "pi_slot_timeout": float(gen.pi_slot_timeout),
            "swarm_agents": eff_swarm_agents,
            "synthesizer_model": resolved_synth_model,
            "synthesizer_base_url": gen.synthesizer_base_url.strip(),
            "synthesizer_role": resolved_synth_role,
            "role_models": dict(sorted(resolved_role_models.items())),
            "role_counts": (
                dict(sorted(norm_role_counts.items()))
                if norm_role_counts is not None
                else None
            ),
            "select_best": bool(gen.select_best),
            "verify_cmd": gen.verify_cmd,
            "msgboard": bool(gen.msgboard),
            "max_token_budget": gen.max_token_budget,
            "manage_proxy": bool(gen.manage_proxy),
            "proxy_remote_hf_passthrough": bool(gen.proxy_remote_hf_passthrough),
            "preflight_evaluator": bool(gen.preflight_evaluator),
            "proxy_max_loras": int(gen.proxy_max_loras),
        },
    }
    return canonical_json_sha256(resolved_inputs), resolved_inputs


def _extract_segment_openevolve_totals(
    output_dir: Path,
    *,
    prior_logs: set[Path] | None = None,
) -> dict[str, int]:
    """Read token totals for this segment, ignoring stale pre-resume OpenEvolve log files."""
    if prior_logs is None:
        return extract_usage_totals(output_dir)
    ckpts = sorted(output_dir.glob("checkpoints/checkpoint_*"), key=_checkpoint_sort_key)
    programs = 0
    meta_path: Path | None = None
    if ckpts:
        programs_dir = ckpts[-1] / "programs"
        programs = len(list(programs_dir.glob("*.json"))) if programs_dir.exists() else 0
        meta_path = ckpts[-1] / "metadata.json"

    new_logs = [
        p
        for p in sorted(output_dir.glob("logs/openevolve_*.log"))
        if p not in prior_logs
    ]
    if new_logs:
        try:
            log_text = new_logs[-1].read_text(encoding="utf-8", errors="replace")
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


def run_evolve(spec: RunSpec) -> dict[str, Any]:
    """Run upstream OpenEvolve on any user `initial_program` + `evaluator.py`."""
    if spec.strict_resume and spec.resume_from is None:
        raise ValueError("strict_resume=True requires resume_from to be set.")
    if (
        spec.resume_from is not None
        and spec.session_dir is not None
        and Path(spec.resume_from).resolve() != Path(spec.session_dir).resolve()
    ):
        raise ValueError("session_dir must match resume_from when resuming a Run Session.")

    use_session = spec.session_dir is not None or spec.resume_from is not None
    session_root: Path | None = None
    if spec.resume_from is not None:
        session_root = Path(spec.resume_from).resolve()
        if not session_root.is_dir():
            raise SessionError(f"Resume session directory not found: {session_root}")
        out_path = session_root
    elif spec.session_dir is not None:
        session_root = Path(spec.session_dir).resolve()
        out_path = session_root
    else:
        out_path = Path(spec.out_dir)

    prog_path = Path(spec.initial_program).resolve()
    eval_path = Path(spec.evaluator).resolve()
    cfg_path = Path(spec.config_path).resolve() if spec.config_path else None
    out_path.mkdir(parents=True, exist_ok=True)
    gen = spec.generator
    sb = spec.sandbox
    tel = spec.telemetry

    effective_eval_sandbox = resolve_eval_sandbox(sb.backend, sb.eval_sandbox)
    resolved_run_id = tel.run_id.strip() or uuid.uuid4().hex[:8]
    resolved_events = (
        str(tel.events_jsonl)
        if tel.events_jsonl
        else (
            os.environ.get("WSP_EVENTS_JSONL", "").strip()
            or os.environ.get("EVOSWARM_EVENTS_JSONL", "").strip()
        )
    )
    resolved_otlp = (
        tel.otlp_endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    ).strip()
    resolved_service = (
        tel.service_name or os.environ.get("OTEL_SERVICE_NAME", "wsp-workbench")
    ).strip() or "wsp-workbench"

    sandbox_kwargs: dict[str, Any] = {}
    if sb.backend == "docker":
        sandbox_kwargs = {"image": sb.docker_image}
    elif sb.backend == "substrate":
        sandbox_kwargs = {
            "atespace": sb.atespace,
            "template": sb.template,
            "actor_router_host": sb.actor_router_host,
            "run_id": resolved_run_id,
        }

    probe_cfg = (
        OpenEvolveConfig.from_yaml(cfg_path) if cfg_path is not None else OpenEvolveConfig()
    )
    eval_timeout_s = float(probe_cfg.evaluator.timeout or 60)
    if gen.mode in ("pi", "swarm"):
        eval_timeout_s = float(max(int(eval_timeout_s), 120))

    resolved_swarm, resolved_roster, resolved_role_models, resolved_synth_model, resolved_synth_role = (
        _resolve_swarm_overrides(gen)
    )
    if gen.manage_proxy and resolved_swarm is None:
        raise ValueError(
            "manage_proxy=True requires swarm_path (wsp-swarm/v1) or ensemble_path (wsp-ensemble/v1)."
        )

    backend_upstream = (
        gen.base_url
        or probe_cfg.llm.api_base
        or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
    )
    backend_key = gen.api_key or probe_cfg.llm.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    clean_synth_url = gen.synthesizer_base_url.strip()
    effective_synth_key = (
        gen.synthesizer_api_key or os.environ.get("EVOSWARM_SYNTHESIZER_API_KEY", "") or backend_key
    )

    session: RunSession | None = None
    seg_trace = None
    oe_output_dir: Path = out_path
    resume_ckpt_path: Path | None = None
    prior_ckpt_rel: str | None = None
    baseline_oe_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prior_logs: set[Path] | None = None
    effective_proxy_budget: int | None = gen.max_token_budget
    cur_git = git_provenance(Path.cwd()) if use_session else None
    seg_started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def _run_with_services(
        board: BoardEndpoint | None,
        sandbox_llm_base_url: str = "",
        eff_synth_base_url: str = "",
        eff_synth_api_key: str = "",
    ) -> Any:
        oe_eval: Any = str(eval_path)
        if effective_eval_sandbox in ("docker", "substrate"):
            kind: EvalSandboxKind = effective_eval_sandbox
            oe_eval = SandboxedEvaluator(
                evaluator_path=str(eval_path),
                backend=kind,
                program_filename=prog_path.name,
                image=sb.eval_image,
                atespace=sb.atespace,
                timeout_s=eval_timeout_s,
                feature_dimensions=tuple(probe_cfg.database.feature_dimensions or ()),
                run_id=resolved_run_id,
                events_jsonl=resolved_events,
                otlp_endpoint=resolved_otlp,
                service_name=resolved_service,
                eval_phase="final",
            )
        elif resolved_events or resolved_otlp:
            oe_eval = _LocalTelemetryEvaluator(
                evaluator_path=str(eval_path),
                timeout_s=eval_timeout_s,
                run_id=resolved_run_id,
                events_jsonl=resolved_events,
                otlp_endpoint=resolved_otlp,
                service_name=resolved_service,
                program_filename=prog_path.name,
                eval_phase="final",
            )
        candidate_evaluator = (
            replace(oe_eval, eval_phase="selection") if not isinstance(oe_eval, str) else None
        )
        oe_cfg = build_openevolve_config(
            spec,
            board=board,
            sandbox_kwargs=sandbox_kwargs,
            sandbox_llm_base_url=sandbox_llm_base_url,
            eff_synth_base_url=eff_synth_base_url,
            eff_synth_api_key=eff_synth_api_key,
            resolved_eval_sandbox=effective_eval_sandbox,
            candidate_evaluator=candidate_evaluator,
            resolved_swarm_snapshot=(
                resolved_swarm,
                resolved_roster,
                resolved_role_models,
                resolved_synth_model,
                resolved_synth_role,
            ),
        )
        run_kwargs: dict[str, Any] = {
            "initial_program": str(prog_path),
            "evaluator": oe_eval,
            "config": oe_cfg,
            "iterations": oe_cfg.max_iterations,
            "output_dir": str(oe_output_dir),
            "cleanup": False,
        }
        if resume_ckpt_path is not None:
            run_kwargs["checkpoint_path"] = str(resume_ckpt_path)
        return oe_cfg, run_evolution(**run_kwargs)

    clean_board_host = sb.board_advertise_host.strip().lower().rstrip(".")
    clean_proxy_host = sb.proxy_advertise_host.strip().lower().rstrip(".")
    use_proxy = (
        bool(gen.manage_proxy)
        or bool(resolved_events or resolved_otlp)
        or (gen.mode in ("pi", "swarm") and sb.backend in ("local", "docker"))
        or (sb.backend == "substrate" and bool(clean_proxy_host))
        or (gen.max_token_budget is not None)
    )
    board_bind_host = (
        "0.0.0.0" if (sb.backend == "docker" or (gen.msgboard and clean_board_host)) else "127.0.0.1"
    )
    proxy_bind_host = (
        "0.0.0.0"
        if (sb.backend == "docker" or (sb.backend == "substrate" and bool(clean_proxy_host)))
        else "127.0.0.1"
    )
    used_ports: set[int] = set()
    desired_board_port = int(sb.board_port or 0)
    if gen.msgboard and sb.backend == "substrate" and clean_board_host and desired_board_port == 0:
        desired_board_port = _pick_free_port(exclude=used_ports)
        used_ports.add(desired_board_port)

    proxy_timeout_s = _resolve_proxy_timeout_s(probe_cfg.llm, floor_s=180.0)
    board_stats: dict[str, int] | None = None
    proxy_stats: dict[str, int] | None = None
    proxy_obj: HostLLMProxy | None = None
    baseline_preflight: dict[str, Any] | None = None
    managed_proxy_pid: int | None = None
    t0 = time.monotonic()
    with contextlib.ExitStack() as stack:
        if use_session:
            assert session_root is not None
            assert cur_git is not None
            stack.enter_context(SessionLock(session_root))
            config_sha, resolved_inputs = _resolve_session_config_inputs(
                spec=spec,
                prog_path=prog_path,
                eval_path=eval_path,
                cfg_path=cfg_path,
                probe_cfg=probe_cfg,
                effective_eval_sandbox=effective_eval_sandbox,
                resolved_swarm=resolved_swarm,
                resolved_roster=resolved_roster,
                resolved_role_models=resolved_role_models,
                resolved_synth_model=resolved_synth_model,
                resolved_synth_role=resolved_synth_role,
                backend_upstream=backend_upstream,
            )
            if spec.resume_from is not None:
                session = RunSession.open_for_resume(
                    session_root,
                    config_sha256=config_sha,
                    current_git=cur_git,
                    strict=bool(spec.strict_resume),
                    require_checkpoint=True,
                )
                resume_ckpt_path = session.resolved_checkpoint_path()
                prior_ckpt_rel = session.checkpoint_path
                baseline_oe_usage = session.baseline_checkpoint_usage()
                if gen.max_token_budget is not None:
                    spent = int(session.budget_spent_tokens)
                    remaining = int(gen.max_token_budget) - spent
                    if remaining <= 0:
                        raise SessionError(
                            f"Run session {session.session_dir} has exhausted max_token_budget "
                            f"(spent={spent} >= budget={int(gen.max_token_budget)}); refusing to resume."
                        )
                    effective_proxy_budget = remaining
            else:
                if (session_root / SESSION_LEDGER_FILENAME).exists():
                    raise SessionError(
                        f"Run session ledger already exists at "
                        f"{session_root / SESSION_LEDGER_FILENAME}; pass resume_from/--resume "
                        "to resume it or pick a new session directory."
                    )
                if gen.max_token_budget is not None and int(gen.max_token_budget) <= 0:
                    raise SessionError(
                        f"max_token_budget must be > 0, got {int(gen.max_token_budget)}."
                    )
                session = RunSession.create(
                    session_root,
                    config_sha256=config_sha,
                    git_sha=cur_git.git_sha,
                    dirty=cur_git.dirty,
                    resolved_inputs=resolved_inputs,
                )
            seg_trace = session.allocate_segment_trace(resolved_run_id)
            oe_output_dir = seg_trace.trace_dir
            if tel.events_jsonl and Path(tel.events_jsonl).resolve() != seg_trace.events_jsonl:
                raise SessionPathError(
                    "Per-segment traces are managed inside <session-dir>/segments/; "
                    "omit telemetry.events_jsonl when running under a Run Session."
                )
            resolved_events = str(seg_trace.events_jsonl)
            use_proxy = True
            prior_logs = set()

        # Run managed services in an inner ExitStack so HostLLMProxy and TelemetryExporter
        # fully stop and flush to JSONL BEFORE `_summarize_proxy_trace` reads `events_jsonl`,
        # while the outer `stack` keeps `SessionLock` held through `commit_segment`.
        service_stack = contextlib.ExitStack()
        try:
            service_stack.__enter__()
            # Enter ManagedCartridgeProxy FIRST so LIFO ExitStack stops dependents
            # (HostLLMProxy, board, sandboxes) BEFORE shutting down the cartridge proxy.
            proxy_upstream = backend_upstream
            proxy_key = backend_key
            if gen.manage_proxy:
                assert resolved_swarm is not None
                compiled_proxy_cfg = resolved_swarm.compile_proxy_config(
                    backends=[
                        BackendConfig(
                            url=backend_upstream,
                            api_key="" if backend_key == "EMPTY" else backend_key,
                            max_loras=int(gen.proxy_max_loras),
                            timeout_s=proxy_timeout_s,
                            remote_hf_passthrough=bool(gen.proxy_remote_hf_passthrough),
                        )
                    ],
                    max_loras_per_backend=int(gen.proxy_max_loras),
                    served_base_model=gen.model or resolved_swarm.resolve_single_base_model_id(),
                )
                managed_proxy = service_stack.enter_context(
                    ManagedCartridgeProxy(
                        compiled_proxy_cfg,
                        cache_dir=gen.proxy_cache_dir,
                        bases_dir=gen.proxy_bases_dir,
                        catalog=gen.proxy_catalog,
                        events_jsonl=str(Path(resolved_events).with_name("cartridge_proxy_events.jsonl"))
                        if resolved_events
                        else None,
                        otel_endpoint=resolved_otlp or None,
                        startup_timeout_s=float(gen.proxy_startup_timeout_s),
                    )
                )
                managed_proxy_pid = managed_proxy.pid
                # Chain HostLLMProxy -> ManagedCartridgeProxy -> backend; never expose admin creds.
                proxy_upstream = managed_proxy.proxy_url
                proxy_key = "EMPTY"

            if sb.backend == "substrate":

                def _sweep_run() -> None:
                    try:
                        sweep_substrate_actors(
                            atespace=sb.atespace, prefix=run_prefix(resolved_run_id)
                        )
                    except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                        logger.debug("substrate cleanup sweep failed: %s", exc)

                service_stack.callback(_sweep_run)
            endpoint: BoardEndpoint | None = None
            if gen.msgboard:
                endpoint = service_stack.enter_context(
                    EvoSwarmBoard(
                        out_path / "msgboard",
                        host=board_bind_host,
                        port=desired_board_port,
                    )
                )
                if sb.backend == "substrate" and clean_board_host:
                    actual_port = int(urlsplit(endpoint.url).port or desired_board_port)
                    used_ports.add(actual_port)
                    sandbox_kwargs["board_advertise_host"] = clean_board_host
                    sandbox_kwargs["board_port"] = actual_port
            proxy_url = ""
            eff_synth_base_url = clean_synth_url
            eff_synth_api_key = effective_synth_key if clean_synth_url else ""
            _env_tel = TelemetryExporter.from_env(
                otel_endpoint=resolved_otlp or None,
                service_name=resolved_service,
                events_jsonl=resolved_events or None,
                run_id=resolved_run_id,
            )
            run_telemetry: TelemetryExporter | None = _env_tel if _env_tel.enabled else None
            if run_telemetry is not None:
                service_stack.enter_context(run_telemetry)
            if use_proxy:
                desired_proxy_port = int(sb.proxy_port or 0)
                if sb.backend == "substrate" and clean_proxy_host and desired_proxy_port == 0:
                    desired_proxy_port = _pick_free_port(exclude=used_ports)
                route_upstreams = (
                    {"synthesizer": (clean_synth_url, effective_synth_key)} if clean_synth_url else None
                )
                proxy_obj = service_stack.enter_context(
                    HostLLMProxy(
                        upstream_base_url=proxy_upstream,
                        api_key=proxy_key,
                        host=proxy_bind_host,
                        port=desired_proxy_port,
                        timeout_s=(proxy_timeout_s + 5.0 if gen.manage_proxy else proxy_timeout_s),
                        max_tokens_budget=effective_proxy_budget,
                        route_upstreams=route_upstreams,
                        telemetry=run_telemetry,
                        run_id=resolved_run_id,
                    )
                )
                proxy_url = proxy_obj.url
                if sb.backend == "substrate" and clean_proxy_host:
                    actual_proxy_port = int(urlsplit(proxy_obj.url).port or desired_proxy_port)
                    sandbox_kwargs["proxy_advertise_host"] = clean_proxy_host
                    sandbox_kwargs["proxy_port"] = actual_proxy_port
                if clean_synth_url:
                    eff_synth_base_url = proxy_obj.url_for("synthesizer")
                    eff_synth_api_key = "EMPTY"
            if gen.preflight_evaluator:
                pf_eval: Any = str(eval_path)
                if effective_eval_sandbox in ("docker", "substrate"):
                    pf_eval = SandboxedEvaluator(
                        evaluator_path=str(eval_path),
                        backend=effective_eval_sandbox,
                        program_filename=prog_path.name,
                        image=sb.eval_image,
                        atespace=sb.atespace,
                        timeout_s=eval_timeout_s,
                        feature_dimensions=tuple(probe_cfg.database.feature_dimensions or ()),
                        run_id=resolved_run_id,
                        events_jsonl=resolved_events,
                        otlp_endpoint=resolved_otlp,
                        service_name=resolved_service,
                        eval_phase="preflight",
                    )
                elif resolved_events or resolved_otlp:
                    pf_eval = _LocalTelemetryEvaluator(
                        evaluator_path=str(eval_path),
                        timeout_s=eval_timeout_s,
                        run_id=resolved_run_id,
                        events_jsonl=resolved_events,
                        otlp_endpoint=resolved_otlp,
                        service_name=resolved_service,
                        program_filename=prog_path.name,
                        eval_phase="preflight",
                    )
                baseline_preflight = run_baseline_preflight(pf_eval, prog_path)
            zero_cand_exc: EvolutionFailedError | None = None
            oe_cfg: Any = probe_cfg
            result: Any = None
            try:
                oe_cfg, result = _run_with_services(
                    endpoint, proxy_url, eff_synth_base_url, eff_synth_api_key
                )
            except EvolutionFailedError as exc:
                if not spec.preserve_zero_candidate_outcome:
                    raise
                zero_cand_exc = exc
            if endpoint is not None:
                # BoardEndpoint.stats() queries the live HTTP server, so snapshot before close().
                board_stats = endpoint.stats()
        finally:
            service_stack.close()
        # HostLLMProxy.stats() only reads lock-protected counters; snapshot strictly after
        # service_stack.close() finishes draining in-flight handlers (and raises TimeoutError
        # without committing a segment if drain expires).
        if proxy_obj is not None:
            proxy_stats = proxy_obj.stats()
        wall_s = round(time.monotonic() - t0, 2)
        trace_stats = _summarize_proxy_trace(resolved_events, resolved_run_id)
        if zero_cand_exc is not None:
            completed_iters, last_error = _extract_zero_candidate_info(zero_cand_exc)
            has_trace_file = bool(resolved_events and Path(resolved_events).is_file())
            log_candidates = (
                [
                    p
                    for p in sorted((oe_output_dir / "logs").glob("openevolve_*.log"))
                    if prior_logs is None or p not in prior_logs
                ]
                if (oe_output_dir / "logs").is_dir()
                else []
            )
            log_rejection: str | None
            if len(log_candidates) != 1:
                log_rejection = f"expected exactly 1 OpenEvolve log, found {len(log_candidates)}"
            else:
                log_rejection = _validate_zero_candidate_log(
                    log_candidates[0].read_text(encoding="utf-8"), completed_iters
                )
            is_infra = (
                completed_iters <= 0
                or baseline_preflight is None
                or not has_trace_file
                or trace_stats["bad_lines"] > 0
                or trace_stats["http_errors"] > 0
                or trace_stats["ok_requests"] < completed_iters
                or not _is_allowed_generation_failure(last_error)
                or log_rejection is not None
            )
            if is_infra:
                raise zero_cand_exc
            assert baseline_preflight is not None
            baseline_score = float(baseline_preflight["score"])
            best_score = baseline_score
            best_generated_score: float | None = None
            improvement_over_baseline: float | None = 0.0
            outcome_status = "completed_zero_valid_candidates"
            zero_valid_candidates = True
            valid_candidates: int | None = 0
            iterations_completed = completed_iters
            search_failure_reason: str | None = last_error
            best_metrics: dict[str, Any] = {}
            best_artifacts: dict[str, Any] = {}
            eff_iterations = int(
                spec.iterations if spec.iterations is not None else probe_cfg.max_iterations
            )
            model_label = (
                resolved_synth_model
                or gen.model
                or (
                    resolved_swarm.resolve_single_base_model_id()
                    if (resolved_swarm is not None and len(resolved_swarm.base_model_ids()) == 1)
                    else ""
                )
            )
        else:
            assert result is not None
            baseline_score = (
                float(baseline_preflight["score"]) if baseline_preflight is not None else None
            )
            best_score = float(result.best_score)
            best_generated_score = best_score
            improvement_over_baseline = (
                best_score - baseline_score if baseline_score is not None else None
            )
            outcome_status = "completed"
            zero_valid_candidates = False
            valid_candidates = None
            iterations_completed = int(oe_cfg.max_iterations)
            search_failure_reason = None
            best_metrics = dict(result.metrics or {})
            best_artifacts = _decode_artifacts(result.best_program)
            eff_iterations = int(oe_cfg.max_iterations)
            model_label = oe_cfg.llm.models[0].name if oe_cfg.llm.models else ""

        candidate_ckpt_rel: str | None = None
        if session is not None and seg_trace is not None:
            # Restrict checkpoint discovery strictly to THIS segment/attempt's isolated directory
            # so orphaned/sibling checkpoints from failed retries can never be promoted.
            candidate_ckpt_rel = find_latest_checkpoint_rel(
                session.session_dir, within_rel=seg_trace.trace_dir_rel
            )
            if candidate_ckpt_rel is not None:
                validate_checkpoint_dir(session.session_dir, candidate_ckpt_rel)

        openevolve_totals = _extract_segment_openevolve_totals(oe_output_dir, prior_logs=prior_logs)
        if (
            session is not None
            and candidate_ckpt_rel is None
            and resume_ckpt_path is not None
            and not any(
                _LOG_TOKEN_RE.search(p.read_text(encoding="utf-8", errors="replace"))
                for p in (
                    sorted((oe_output_dir / "logs").glob("openevolve_*.log"))
                    if (oe_output_dir / "logs").is_dir()
                    else ()
                )
            )
        ):
            # No new checkpoint and no new log usage in this resumed attempt: preserve
            # baseline cumulative counters so the fallback delta evaluates to 0.
            openevolve_totals = {**openevolve_totals, **baseline_oe_usage}
        openevolve_tokens = {
            "prompt_tokens": int(openevolve_totals.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(openevolve_totals.get("completion_tokens", 0) or 0),
            "total_tokens": int(openevolve_totals.get("total_tokens", 0) or 0),
        }
        proxy_tokens = (
            {
                "prompt_tokens": int(proxy_stats.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(proxy_stats.get("completion_tokens", 0) or 0),
                "total_tokens": int(proxy_stats.get("total_tokens", 0) or 0),
            }
            if proxy_stats is not None
            else None
        )
        proxy_estimated_usage = bool(
            proxy_stats is not None
            and int(proxy_stats.get("estimated_usage_requests", 0) or 0) > 0
        )
        has_separate_evaluator_models = _has_separate_evaluator_models(
            oe_cfg, proxy_url=proxy_url
        )
        proxy_complete = bool(
            proxy_stats is not None
            and int(proxy_stats.get("total_tokens", 0) or 0) > 0
            and not proxy_estimated_usage
            and not has_separate_evaluator_models
        )
        if proxy_complete:
            assert proxy_tokens is not None
            totals = {
                **openevolve_totals,
                **proxy_tokens,
            }
            token_source = TOKEN_SOURCE_PROXY
        else:
            totals = openevolve_totals
            token_source = TOKEN_SOURCE_FALLBACK
        token_accounting: dict[str, Any] = {
            "source": token_source,
            "proxy_complete": proxy_complete,
            "proxy_estimated_usage": proxy_estimated_usage,
            "has_separate_evaluator_models": has_separate_evaluator_models,
            "proxy_tokens": proxy_tokens,
            "openevolve_tokens": openevolve_tokens,
        }

        session_fields: dict[str, Any] = {}
        if session is not None and seg_trace is not None:
            assert cur_git is not None
            prior_ckpt_num = (
                _checkpoint_sort_key(Path(prior_ckpt_rel))[0]
                if prior_ckpt_rel is not None
                else -1
            )
            candidate_ckpt_num = (
                _checkpoint_sort_key(Path(candidate_ckpt_rel))[0]
                if candidate_ckpt_rel is not None
                else -1
            )
            new_ckpt_rel = (
                candidate_ckpt_rel
                if candidate_ckpt_rel is not None
                and candidate_ckpt_rel != prior_ckpt_rel
                and (prior_ckpt_rel is None or candidate_ckpt_num > prior_ckpt_num)
                else None
            )
            seg_reported = proxy_tokens if proxy_complete else openevolve_tokens
            assert seg_reported is not None
            usage_delta = compute_segment_usage_delta(
                reported_totals=seg_reported,
                token_source=token_source,
                baseline_checkpoint_totals=baseline_oe_usage,
            )
            oe_delta_total = max(
                0,
                int(openevolve_tokens["total_tokens"]) - int(baseline_oe_usage.get("total_tokens", 0) or 0),
            )
            proxy_total_with_estimates = int(proxy_tokens["total_tokens"]) if proxy_tokens is not None else 0
            segment_budget_spent = max(proxy_total_with_estimates, oe_delta_total, int(usage_delta["total_tokens"]))
            budget_estimated = bool(
                proxy_estimated_usage and proxy_total_with_estimates >= oe_delta_total
            )
            seg_record = session.commit_segment(
                run_id=resolved_run_id,
                trace=seg_trace,
                iterations_delta=iterations_completed,
                checkpoint_path=new_ckpt_rel,
                token_source=token_source,
                usage_delta=usage_delta,
                budget_spent_tokens=segment_budget_spent,
                budget_estimated=budget_estimated,
                raw_openevolve_totals=openevolve_tokens,
                git_sha=cur_git.git_sha,
                dirty=cur_git.dirty,
                started_at=seg_started_at,
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                status=outcome_status,
                proxy_complete=proxy_complete,
            )
            session_totals = session.usage_totals
            session_budget_spent = session.budget_spent_tokens
            totals = {**totals, **session_totals}
            token_accounting["segment_usage_delta"] = usage_delta
            token_accounting["session_totals"] = session_totals
            token_accounting["budget_spent_tokens"] = segment_budget_spent
            token_accounting["budget_estimated"] = budget_estimated
            token_accounting["session_budget_spent_tokens"] = session_budget_spent
            if effective_proxy_budget is not None:
                token_accounting["effective_proxy_budget"] = effective_proxy_budget
            session_fields = {
                "session_id": session.session_id,
                "session_path": str(session.ledger_path),
                "session_iterations_completed": session.iterations_completed,
                "checkpoint_path": session.checkpoint_path,
                "segment_index": seg_record["segment_index"],
                "segment_usage_delta": usage_delta,
                "session_totals": session_totals,
                "budget_spent_tokens": segment_budget_spent,
                "budget_estimated": budget_estimated,
                "session_budget_spent_tokens": session_budget_spent,
                "trace_dir": seg_trace.trace_dir_rel,
                "events_jsonl": seg_trace.events_jsonl_rel,
                "resumed": spec.resume_from is not None,
            }

    norm_role_models = resolved_role_models
    parent_lineage = _extract_parent_lineage(oe_output_dir)
    if not parent_lineage and resume_ckpt_path is not None:
        parent_lineage = _extract_parent_lineage(resume_ckpt_path.parent.parent)
    summary: dict[str, Any] = {
        "program": str(prog_path),
        "evaluator": str(eval_path),
        "run_id": resolved_run_id,
        "mode": gen.mode,
        "sandbox": sb.backend,
        "eval_sandbox": effective_eval_sandbox,
        "model": model_label,
        "iterations": eff_iterations,
        "iterations_completed": iterations_completed,
        "msgboard": bool(gen.msgboard),
        "managed_proxy": bool(gen.manage_proxy),
        "outcome_status": outcome_status,
        "zero_valid_candidates": zero_valid_candidates,
        "search_failure_reason": search_failure_reason,
        "truncations": trace_stats["truncations"],
        "best_score": best_score,
        "best_generated_score": best_generated_score,
        "best_metrics": best_metrics,
        "best_artifacts": best_artifacts,
        "wall_seconds": wall_s,
        "out_dir": str(out_path),
        "token_accounting": token_accounting,
        "parent_lineage": parent_lineage,
        **session_fields,
        **totals,
    }
    if baseline_score is not None:
        summary["baseline_score"] = baseline_score
    if improvement_over_baseline is not None:
        summary["improvement_over_baseline"] = improvement_over_baseline
    if valid_candidates is not None:
        summary["valid_candidates"] = valid_candidates
    if managed_proxy_pid is not None:
        summary["managed_proxy_pid"] = managed_proxy_pid
    if baseline_preflight is not None:
        summary["baseline_preflight"] = baseline_preflight
    if resolved_swarm is not None:
        summary["swarm_name"] = resolved_swarm.name
        summary["swarm_sha256"] = resolved_swarm.canonical_sha256()
        summary["swarm_ensemble_count"] = len(resolved_swarm.ensembles)
        summary["swarm_frozen_roles"] = resolved_swarm.frozen_roles()
        summary["swarm_mutable_roles"] = resolved_swarm.mutable_roles()
        if resolved_swarm.is_single_ensemble:
            single_ens = resolved_swarm.single_ensemble
            summary["ensemble_name"] = single_ens.name
            summary["ensemble_sha256"] = single_ens.canonical_sha256()
            summary["ensemble_frozen_roles"] = single_ens.frozen_roles()
            summary["ensemble_mutable_roles"] = single_ens.mutable_roles()
    if spec.seed is not None:
        summary["seed"] = int(spec.seed)
    if resolved_synth_role:
        summary["synthesizer_role"] = resolved_synth_role
    if board_stats is not None:
        summary["msgboard_stats"] = board_stats
    if proxy_stats is not None:
        summary["proxy_stats"] = proxy_stats
    if norm_role_models:
        summary["role_models"] = norm_role_models
    if resolved_synth_model:
        summary["synthesizer_model"] = resolved_synth_model
    summary_json = json.dumps(summary, indent=2, sort_keys=True)
    (out_path / "summary.json").write_text(summary_json, encoding="utf-8")
    (out_path / "run_summary.json").write_text(summary_json, encoding="utf-8")
    return summary


__all__ = [
    "EvalSandboxMode",
    "EvolveMode",
    "GeneratorSpec",
    "OpenEvolveClientFactory",
    "RunSpec",
    "SandboxSpec",
    "TelemetrySpec",
    "build_openevolve_config",
    "extract_usage_totals",
    "resolve_eval_sandbox",
    "run_baseline_preflight",
    "run_evolve",
    "swarm_selection_budget_s",
    "synthesizer_timeout_budget_s",
]
