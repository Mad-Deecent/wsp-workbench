"""Language-agnostic collaborating micro-swarm `LLMInterface` with peer Msgboard."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openevolve.evaluation_result import EvaluationResult
from openevolve.llm.base import LLMInterface

from evoswarm.board import BoardEndpoint
from evoswarm.evaluators.sandboxed import (
    DEFAULT_FAILURE_SCORE,
    SandboxedEvaluator,
    run_evaluator_local,
)
from evoswarm.generators.pi_agent import (
    SandboxRunResult,
    build_agent_task_prompt,
    extract_parent_code,
    language_for_filename,
    run_pi_sandbox_once,
)
from evoswarm.generators.vllm_openai import VLLMOpenAILLM
from evoswarm.sandboxes import DEFAULT_ATESPACE, SandboxKind

logger = logging.getLogger(__name__)

DEFAULT_ROLES: list[tuple[str, str]] = [
    (
        "refiner",
        "Role: REFINER. Make focused, measurable improvements to `{program}` while preserving correctness.",
    ),
    (
        "explorer",
        "Role: EXPLORER. Try a qualitatively different algorithm or structure in `{program}`.",
    ),
    (
        "critic",
        "Role: CRITIC. Spot bottlenecks, loose constraints, or edge cases in `{program}` and fix them cleanly.",
    ),
]

KNOWN_ROLE_PROMPTS: dict[str, str] = {
    **dict(DEFAULT_ROLES),
    "planner": (
        "Role: PLANNER. Design a clear algorithmic plan and implement a clean baseline improvement in `{program}`."
    ),
    "solver": (
        "Role: SOLVER. Implement and verify the strongest concrete solution in `{program}`."
    ),
    "verifier": (
        "Role: VERIFIER. Stress-test `{program}`, catch edge cases or bugs, and tighten numerical/logical accuracy."
    ),
}


def resolve_swarm_roles(
    roles: list[tuple[str, str]] | None,
    role_models: dict[str, str] | None,
) -> list[tuple[str, str]]:
    """Resolve specialist role list from explicit roles or custom `role_models` keys."""
    if roles:
        return list(roles)
    default_names = {r for r, _ in DEFAULT_ROLES}
    if role_models and any(name not in default_names for name in role_models):
        return [
            (
                name,
                KNOWN_ROLE_PROMPTS.get(
                    name,
                    f"Role: {name.upper()}. Make focused, verified improvements to `{{program}}`.",
                ),
            )
            for name in role_models
        ]
    return list(DEFAULT_ROLES)


class SwarmLLM(LLMInterface):
    """Parallel Pi specialists collaborating over `msgboard`, synthesized for OpenEvolve."""

    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str = "EMPTY",
        sandbox_llm_base_url: str = "",
        synthesizer_model: str = "",
        synthesizer_base_url: str = "",
        synthesizer_api_key: str = "",
        role_models: dict[str, str] | None = None,
        program_filename: str = "solution.py",
        seed_code: str = "",
        sandbox_backend: SandboxKind = "local",
        sandbox_kwargs: dict[str, Any] | None = None,
        verify_cmd: str = "",
        evaluator_source: str = "",
        eval_sandbox: str = "none",
        eval_image: str = "python:3.12-slim",
        atespace: str = DEFAULT_ATESPACE,
        select_best: bool = True,
        swarm_agents: int = 3,
        roles: list[tuple[str, str]] | None = None,
        max_tokens: int = 4096,
        max_turns: int = 8,
        output_budget: int = 4500,
        command_timeout_s: float = 15.0,
        slot_timeout_s: float = 150.0,
        enable_thinking: bool | None = False,
        board: BoardEndpoint | None = None,
        sandbox_factory: Callable[[str], Any] | None = None,
        synthesizer: LLMInterface | None = None,
        candidate_evaluator: Callable[[str], EvaluationResult] | None = None,
    ) -> None:
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.sandbox_llm_base_url = sandbox_llm_base_url
        self.synthesizer_model = synthesizer_model
        self.synthesizer_base_url = synthesizer_base_url
        self.synthesizer_api_key = synthesizer_api_key
        self.role_models: dict[str, str] = {
            k.strip(): v.strip()
            for k, v in (role_models or {}).items()
            if k.strip() and v.strip()
        }
        self.program_filename = program_filename
        self.seed_code = seed_code
        self.sandbox_backend: SandboxKind = sandbox_backend
        self.sandbox_kwargs = dict(sandbox_kwargs or {})
        self.verify_cmd = verify_cmd
        self.evaluator_source = evaluator_source
        self.eval_sandbox = eval_sandbox
        self.eval_image = eval_image
        self.atespace = atespace
        self.select_best = bool(select_best)
        self.swarm_agents = max(2, int(swarm_agents))
        self.roles = resolve_swarm_roles(roles, self.role_models)
        self.max_tokens = int(max_tokens)
        self.max_turns = int(max_turns)
        self.output_budget = int(output_budget)
        self.command_timeout_s = float(command_timeout_s)
        self.slot_timeout_s = float(slot_timeout_s)
        self.enable_thinking = enable_thinking
        self.board = board
        self.sandbox_factory = sandbox_factory
        self.candidate_evaluator = candidate_evaluator
        synth_base = synthesizer_base_url or sandbox_llm_base_url or api_base
        synth_key = (
            synthesizer_api_key
            if synthesizer_base_url
            else ("EMPTY" if sandbox_llm_base_url else api_key)
        )
        if "/route/" in synth_base or (sandbox_llm_base_url and synth_base == sandbox_llm_base_url):
            synth_key = "EMPTY"
        self._synthesizer = synthesizer or VLLMOpenAILLM(
            model=self.synthesizer_model or model,
            api_base=synth_base,
            api_key=synth_key,
            temperature=0.4,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )
        self.last_usage: dict[str, int] | None = None
        self.last_selection: dict[str, Any] | None = None

    def _evaluate_candidate_sync(self, code: str) -> EvaluationResult:
        if self.candidate_evaluator is not None:
            return self.candidate_evaluator(code)
        with tempfile.TemporaryDirectory(prefix="evoswarm-select-") as tmp:
            tmp_path = Path(tmp)
            eval_path = tmp_path / "evaluator.py"
            prog_path = tmp_path / self.program_filename
            eval_path.write_text(self.evaluator_source, encoding="utf-8")
            prog_path.write_text(code, encoding="utf-8")
            if self.eval_sandbox in ("docker", "substrate"):
                ev = SandboxedEvaluator(
                    evaluator_path=str(eval_path),
                    backend=self.eval_sandbox,  # type: ignore[arg-type]
                    program_filename=self.program_filename,
                    image=self.eval_image,
                    atespace=self.atespace,
                )
                return ev(str(prog_path))
            return run_evaluator_local(eval_path, prog_path)

    async def _select_best_candidate(
        self, candidates: list[tuple[str, str]], lang: str
    ) -> str | None:
        scores: dict[str, float] = {}
        valid: list[tuple[float, str, str]] = []
        for name, code in candidates:
            try:
                res = await asyncio.to_thread(self._evaluate_candidate_sync, code)
            except Exception as exc:  # noqa: BLE001 - treat evaluator crash as invalid
                logger.warning("Swarm candidate %r evaluation failed: %s", name, exc)
                continue
            if res.artifacts.get("eval_failed") == "true":
                continue
            score = float(res.metrics.get("combined_score", DEFAULT_FAILURE_SCORE))
            scores[name] = score
            valid.append((score, name, code))

        if not valid:
            self.last_selection = {
                "winner": None,
                "scores": scores,
                "synth_beat_best_individual": False,
            }
            return None

        best_indiv = [item for item in valid if item[1] != "synthesizer"]
        synth_entry = next((item for item in valid if item[1] == "synthesizer"), None)
        synth_beat = False
        if synth_entry is not None and best_indiv:
            synth_beat = synth_entry[0] > max(item[0] for item in best_indiv)
        elif synth_entry is not None and not best_indiv:
            synth_beat = True

        # Prefer higher score; on exact tie keep insertion order (or synthesizer if listed first).
        winner_score, winner_name, winner_code = max(valid, key=lambda x: x[0])
        self.last_selection = {
            "winner": winner_name,
            "winner_score": winner_score,
            "scores": scores,
            "synth_beat_best_individual": synth_beat,
        }
        if self.role_models:
            self.last_selection["role_models"] = dict(self.role_models)
        if self.board is not None:
            self.board.post_finding(
                "swarm-select",
                f"winner={winner_name} score={winner_score:.4g}",
            )
        return f"```{lang}\n{winner_code.strip()}\n```"

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        sys_msg = str(kwargs.pop("system_message", "") or "")
        return await self.generate_with_context(
            system_message=sys_msg,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def _run_specialist(
        self,
        batch_id: str,
        role_name: str,
        role_template: str,
        start_code: str,
        oe_context: str,
        effective_verify: str,
        has_live_board: bool,
        board_digest: str = "",
    ) -> SandboxRunResult | None:
        prompt = build_agent_task_prompt(
            role_instruction=role_template.format(program=self.program_filename),
            program_path=self.program_filename,
            oe_context=oe_context,
            max_turns=self.max_turns,
            verify_cmd=effective_verify,
            has_live_board=has_live_board,
            board_digest=board_digest,
        )
        specialist_model = self.role_models.get(role_name) or self.model
        try:
            return await run_pi_sandbox_once(
                session_id=f"sw-{batch_id}-{role_name}",
                start_code=start_code,
                task_prompt=prompt,
                model=specialist_model,
                program_filename=self.program_filename,
                sandbox_backend=self.sandbox_backend,
                sandbox_kwargs=self.sandbox_kwargs,
                llm_base_url=self.sandbox_llm_base_url or self.api_base,
                llm_api_key="EMPTY" if self.sandbox_llm_base_url else self.api_key,
                verify_cmd=effective_verify,
                evaluator_source=self.evaluator_source,
                board=self.board,
                agent_name=f"{role_name}-{batch_id}",
                max_tokens=self.max_tokens,
                max_turns=self.max_turns,
                output_budget=self.output_budget,
                command_timeout_s=self.command_timeout_s,
                slot_timeout_s=self.slot_timeout_s,
                enable_thinking=self.enable_thinking,
                sandbox_factory=self.sandbox_factory,
            )
        except Exception:  # noqa: BLE001 - isolate individual specialist sandbox failures
            return None

    async def generate_with_context(
        self, system_message: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> str:
        del kwargs
        user_text = "\n\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        combined = f"{system_message}\n\n{user_text}".strip()
        board_digest = self.board.read_findings() if self.board is not None else ""

        start_code = extract_parent_code(user_text, self.seed_code)
        effective_verify = self.verify_cmd
        if not effective_verify and self.evaluator_source:
            effective_verify = f"python3 .evoswarm/run_eval.py {self.program_filename}"
        has_live_board = self.board is not None and (
            self.sandbox_backend in ("local", "docker")
            or bool(self.sandbox_kwargs.get("board_advertise_host"))
        )

        batch_id = uuid.uuid4().hex[:8]
        picked_roles = [self.roles[i % len(self.roles)] for i in range(self.swarm_agents)]

        raw_results = await asyncio.gather(
            *(
                self._run_specialist(
                    batch_id,
                    role_name,
                    role_tmpl,
                    start_code,
                    combined,
                    effective_verify,
                    has_live_board,
                    board_digest=board_digest,
                )
                for role_name, role_tmpl in picked_roles
            )
        )

        lang = language_for_filename(self.program_filename)
        p_total = 0
        c_total = 0
        sections: list[str] = []
        indiv_candidates: list[tuple[str, str]] = []
        for idx, ((role_name, _), res) in enumerate(zip(picked_roles, raw_results, strict=True)):
            if res is None:
                continue
            p_total += res.prompt_tokens
            c_total += res.completion_tokens
            changed = res.code.strip() != start_code.strip()
            if self.board is not None and res.note and changed:
                self.board.post_finding(f"swarm-{role_name}", res.note)
            if changed and res.code.strip():
                cand_name = role_name if sum(1 for r, _ in picked_roles if r == role_name) == 1 else f"{role_name}-{idx}"
                indiv_candidates.append((cand_name, res.code))
            note_line = f"Note: {res.note}\n" if res.note else ""
            specialist_model = self.role_models.get(role_name) or self.model
            sections.append(
                f"### Specialist `{role_name}` (`{specialist_model}`, {res.turns} turns)\n"
                f"{note_line}"
                f"```{lang}\n{res.code}\n```"
            )

        if not sections:
            self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            self.last_selection = None
            return f"```{lang}\n{start_code.strip()}\n```"

        synth_prompt = (
            f"You are synthesizing the work of parallel specialists who edited and tested "
            f"`{self.program_filename}` in isolated sandboxes. Combine their strongest ideas "
            f"into ONE clean, valid standalone file. Respond with a single fenced ```{lang}``` "
            f"block.\n\n" + "\n\n".join(sections)
        )
        synthesized = await self._synthesizer.generate_with_context(
            system_message=system_message,
            messages=[{"role": "user", "content": synth_prompt}],
        )
        s_usage = getattr(self._synthesizer, "last_usage", None) or {}
        p_total += int(s_usage.get("prompt_tokens", 0) or 0)
        c_total += int(s_usage.get("completion_tokens", 0) or 0)
        self.last_usage = {
            "prompt_tokens": p_total,
            "completion_tokens": c_total,
            "total_tokens": p_total + c_total,
        }

        if self.select_best and (self.candidate_evaluator is not None or self.evaluator_source):
            synth_code = extract_parent_code(synthesized, "").strip()
            candidates: list[tuple[str, str]] = list(indiv_candidates)
            if synth_code:
                candidates.append(("synthesizer", synth_code))
            if candidates:
                selected = await self._select_best_candidate(candidates, lang)
                if selected is not None:
                    return selected
        else:
            self.last_selection = None

        return synthesized


class SwarmFactory:
    """Picklable factory for OpenEvolve `LLMModelConfig.init_client`.

    Plain class (not a dataclass) so `dataclasses.asdict()` keeps it callable.
    """

    def __init__(
        self,
        *,
        program_filename: str = "solution.py",
        seed_code: str = "",
        sandbox_backend: SandboxKind = "local",
        sandbox_kwargs: dict[str, Any] | None = None,
        verify_cmd: str = "",
        evaluator_source: str = "",
        eval_sandbox: str = "none",
        eval_image: str = "python:3.12-slim",
        atespace: str = DEFAULT_ATESPACE,
        select_best: bool = True,
        synthesizer_model: str = "",
        synthesizer_base_url: str = "",
        synthesizer_api_key: str = "",
        role_models: dict[str, str] | None = None,
        swarm_agents: int = 3,
        roles: list[tuple[str, str]] | None = None,
        max_tokens: int = 4096,
        max_turns: int = 8,
        output_budget: int = 4500,
        command_timeout_s: float = 15.0,
        slot_timeout_s: float = 150.0,
        enable_thinking: bool | None = False,
        board: BoardEndpoint | None = None,
        sandbox_llm_base_url: str = "",
    ) -> None:
        self.program_filename = program_filename
        self.seed_code = seed_code
        self.sandbox_backend: SandboxKind = sandbox_backend
        self.sandbox_kwargs = dict(sandbox_kwargs or {})
        self.verify_cmd = verify_cmd
        self.evaluator_source = evaluator_source
        self.eval_sandbox = eval_sandbox
        self.eval_image = eval_image
        self.atespace = atespace
        self.select_best = bool(select_best)
        self.synthesizer_model = synthesizer_model
        self.synthesizer_base_url = synthesizer_base_url
        self.synthesizer_api_key = synthesizer_api_key
        self.role_models = dict(role_models) if role_models else {}
        self.swarm_agents = swarm_agents
        self.roles = roles
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        self.output_budget = output_budget
        self.command_timeout_s = command_timeout_s
        self.slot_timeout_s = slot_timeout_s
        self.enable_thinking = enable_thinking
        self.board = board
        self.sandbox_llm_base_url = sandbox_llm_base_url

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SwarmFactory) and self.__dict__ == other.__dict__

    def __call__(self, model_cfg: Any) -> SwarmLLM:
        return SwarmLLM(
            model=model_cfg.name,
            api_base=model_cfg.api_base,
            api_key=getattr(model_cfg, "api_key", None) or "EMPTY",
            sandbox_llm_base_url=self.sandbox_llm_base_url,
            synthesizer_model=self.synthesizer_model,
            synthesizer_base_url=self.synthesizer_base_url,
            synthesizer_api_key=self.synthesizer_api_key,
            role_models=self.role_models,
            program_filename=self.program_filename,
            seed_code=self.seed_code,
            sandbox_backend=self.sandbox_backend,
            sandbox_kwargs=self.sandbox_kwargs,
            verify_cmd=self.verify_cmd,
            evaluator_source=self.evaluator_source,
            eval_sandbox=self.eval_sandbox,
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
            board=self.board,
        )
