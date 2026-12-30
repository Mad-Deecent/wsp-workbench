"""Unit tests for language-agnostic generators (vllm, pi, swarm) and factories."""

from __future__ import annotations

import dataclasses
import json
import pickle
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from openevolve.llm.base import LLMInterface

from wsp_workbench.evolution.board import BoardEndpoint
from wsp_workbench.evolution.evaluators.sandboxed import SandboxedEvaluator
from wsp_workbench.evolution.generators.pi_agent import (
    PiAgentLLM,
    build_models_json,
    extract_parent_code,
    language_for_filename,
    parse_pi_jsonl_usage,
    parse_terse_note,
    prepare_sandbox_session,
)
from wsp_workbench.evolution.generators.swarm import SwarmLLM
from wsp_workbench.evolution.generators.vllm_openai import VLLMOpenAILLM
from wsp_workbench.evolution.runner import OpenEvolveClientFactory, _LocalTelemetryEvaluator
from wsp_workbench.runtime.sandboxes import SandboxExecResult


class _FakeBoard:
    url = "http://127.0.0.1:9999"
    general_channel_id = 1

    def __init__(self) -> None:
        self.findings: list[tuple[str, str]] = []

    def mint_agent_token(self, agent_name: str) -> str:
        return f"tok-{agent_name}"

    def post_finding(self, label: str, text: str) -> bool:
        self.findings.append((label, text))
        return True

    def read_findings(self, limit: int = 8, max_chars: int = 1200) -> str:
        del max_chars
        return "\n".join(f"- [{k}] {v}" for k, v in self.findings[-limit:])


class _FakeSandbox:
    supports_host_loopback = True

    def __init__(self, final_code: str, note: str = "") -> None:
        self.workdir = "/workspace"
        self.final_code = final_code
        self.note = note
        self.stopped = False
        self.commands: list[str] = []

    def host_url(self, url: str) -> str:
        return url

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        self.stopped = True

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> SandboxExecResult:
        del cwd, env, timeout_sec
        self.commands.append(command)
        if "PI_OFFLINE=1" in command:
            out = json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {"input": 100, "output": 25},
                        "stopReason": "stop",
                    },
                }
            )
            return SandboxExecResult(0, out + "\n", "")
        if command.startswith("cat ") and "note.txt" not in command:
            return SandboxExecResult(0, self.final_code, "")
        if "note.txt" in command:
            return SandboxExecResult(0, self.note, "")
        return SandboxExecResult(0, "", "")


class _StubLLM(LLMInterface):
    def __init__(self, response: str, p: int = 40, c: int = 15) -> None:
        self.response = response
        self.calls: list[str] = []
        self.last_usage = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        del kwargs
        self.calls.append(prompt)
        return self.response

    async def generate_with_context(
        self, system_message: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> str:
        del system_message, kwargs
        self.calls.append(messages[-1]["content"])
        return self.response


def test_factories_are_picklable_and_survive_asdict() -> None:
    @dataclasses.dataclass
    class _Holder:
        f: object

    ep = BoardEndpoint("http://127.0.0.1:9000", "tok", 1)
    bound_eval = SandboxedEvaluator(
        evaluator_path="ev.py",
        backend="docker",
        program_filename="sort.rs",
        timeout_s=120.0,
        run_id="r-pkl",
        events_jsonl="events.jsonl",
    )
    local_eval = _LocalTelemetryEvaluator(
        evaluator_path="ev.py",
        timeout_s=90.0,
        run_id="r-local",
        events_jsonl="events.jsonl",
        otlp_endpoint="",
        service_name="evoswarm",
        program_filename="sort.rs",
    )
    for fac in (
        OpenEvolveClientFactory(mode="vllm", enable_thinking=False, board=ep),
        OpenEvolveClientFactory(
            mode="pi", program_filename="sort.rs", sandbox_backend="local", board=ep
        ),
        OpenEvolveClientFactory(
            mode="swarm",
            program_filename="sort.rs",
            sandbox_backend="docker",
            board=ep,
            role_models=(("planner", "m-plan"), ("solver", "m-solve")),
            candidate_evaluator=bound_eval,
        ),
        OpenEvolveClientFactory(
            mode="swarm",
            program_filename="sort.rs",
            sandbox_backend="local",
            candidate_evaluator=local_eval,
        ),
    ):
        assert callable(dataclasses.asdict(_Holder(f=fac))["f"])
        assert pickle.loads(pickle.dumps(fac)) == fac

    with pytest.raises(ValueError, match="Unsupported evolve mode"):
        OpenEvolveClientFactory(mode="bogus")  # type: ignore[arg-type]


def test_prepare_sandbox_session_strips_key_and_resolves_board_and_verify() -> None:
    board = _FakeBoard()
    board.post_finding("critic", "watch edge cases")

    prep_proxy = prepare_sandbox_session(
        user_text="```python\ndef f():\n    return 9\n```",
        seed_code="def f():\n    return 1\n",
        program_filename="sol.py",
        verify_cmd="",
        evaluator_source="def evaluate(p): return {'combined_score': 1.0}",
        sandbox_backend="docker",
        sandbox_kwargs={},
        api_base="http://real.upstream/v1",
        api_key="sk-secret",
        sandbox_llm_base_url="http://127.0.0.1:4321/v1",
        board=board,  # type: ignore[arg-type]
    )
    assert "return 9" in prep_proxy.start_code
    assert prep_proxy.effective_verify == "python3 .evoswarm/run_eval.py sol.py"
    assert prep_proxy.has_live_board is True
    assert prep_proxy.llm_base_url == "http://127.0.0.1:4321/v1"
    assert prep_proxy.llm_api_key == "EMPTY"
    assert "watch edge cases" in prep_proxy.board_digest

    prep_sub_no_adv = prepare_sandbox_session(
        user_text="no code fence here",
        seed_code="def f():\n    return 1\n",
        program_filename="sol.py",
        verify_cmd="pytest -q",
        evaluator_source="def evaluate(p): return {'combined_score': 1.0}",
        sandbox_backend="substrate",
        sandbox_kwargs={"actor_router_host": "router.internal"},
        api_base="http://real.upstream/v1",
        api_key="sk-direct",
        sandbox_llm_base_url="",
        board=board,  # type: ignore[arg-type]
    )
    assert prep_sub_no_adv.start_code == "def f():\n    return 1\n"
    assert prep_sub_no_adv.effective_verify == "pytest -q"
    assert prep_sub_no_adv.has_live_board is False
    assert prep_sub_no_adv.llm_base_url == "http://real.upstream/v1"
    assert prep_sub_no_adv.llm_api_key == "sk-direct"

    prep_sub_adv = prepare_sandbox_session(
        user_text="",
        seed_code="x = 1\n",
        program_filename="sol.py",
        verify_cmd="",
        evaluator_source="",
        sandbox_backend="substrate",
        sandbox_kwargs={"board_advertise_host": "board.internal"},
        api_base="http://real.upstream/v1",
        api_key="sk-direct",
        sandbox_llm_base_url="",
        board=board,  # type: ignore[arg-type]
    )
    assert prep_sub_adv.effective_verify == ""
    assert prep_sub_adv.has_live_board is True


def test_swarm_evaluate_candidate_uses_evaluate_source_and_emits_telemetry(
    tmp_path: Path,
) -> None:
    ev_path = tmp_path / "evaluator.py"
    ev_path.write_text(
        "def evaluate(p):\n    return {'combined_score': 7.25}\n",
        encoding="utf-8",
    )
    events_path = tmp_path / "events.jsonl"
    bound = _LocalTelemetryEvaluator(
        evaluator_path=str(ev_path),
        timeout_s=30.0,
        run_id="run-swarm-tel",
        events_jsonl=str(events_path),
        otlp_endpoint="",
        service_name="evoswarm-test",
        program_filename="sol.py",
    )
    swarm = SwarmLLM(
        model="m",
        api_base="http://router.local/v1",
        program_filename="sol.py",
        candidate_evaluator=bound,
    )
    res = swarm._evaluate_candidate_sync("def f():\n    return 1\n")
    assert res.metrics["combined_score"] == 7.25
    assert events_path.exists()
    records = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        r.get("name") == "evoswarm.eval.candidate"
        and r.get("evoswarm.run_id") == "run-swarm-tel"
        for r in records
    )


@pytest.mark.asyncio
async def test_swarm_slow_candidate_evaluator_completes_under_derived_budget() -> None:
    import asyncio
    import time

    from openevolve.evaluation_result import EvaluationResult

    from wsp_workbench.evolution.runner import swarm_selection_budget_s

    per_eval_timeout_s = 0.5
    selection_budget = swarm_selection_budget_s(
        swarm_agents=3,
        role_models=None,
        eval_timeout_s=per_eval_timeout_s,
        select_best=True,
    )
    assert selection_budget == 4 * per_eval_timeout_s

    seed = "def score():\n    return 0\n"

    def _sb_factory(sid: str) -> _FakeSandbox:
        val = 10 if "explorer" in sid else 2
        return _FakeSandbox(f"def score():\n    return {val}\n", f"HYPOTHESIS: {sid}\nCHANGE: ok")

    def _slow_eval(code: str) -> EvaluationResult:
        # Exceeds a single eval_timeout_s * 1 budget sequentially (4 * 0.2s = 0.8s > 0.5s),
        # but completes comfortably under the derived (n_specialists + 1) * eval_timeout_s budget.
        time.sleep(0.2)
        score = 10.0 if "return 10" in code else 2.0
        return EvaluationResult(metrics={"combined_score": score}, artifacts={})

    swarm = SwarmLLM(
        model="m",
        api_base="http://router.local/v1",
        program_filename="sol.py",
        seed_code=seed,
        sandbox_backend="local",
        sandbox_factory=_sb_factory,
        synthesizer=_StubLLM("```python\ndef score():\n    return 3\n```"),
        candidate_evaluator=_slow_eval,
        timeout_s=per_eval_timeout_s,
    )
    out = await asyncio.wait_for(
        swarm.generate("improve sol.py"),
        timeout=selection_budget + 2.0,
    )
    assert "return 10" in out
    assert swarm.last_selection is not None
    assert swarm.last_selection["winner"] == "explorer"


@pytest.mark.asyncio
async def test_vllm_openai_llm_thinking_and_usage() -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://router.local/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
            )
        )
        llm = VLLMOpenAILLM(
            model="test-model", api_base="http://router.local/v1", enable_thinking=False
        )
        assert await llm.generate("hi") == "ok"
        assert llm.last_usage == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_pi_helpers_language_agnostic() -> None:
    assert language_for_filename("sort.rs") == "rust"
    assert language_for_filename("algo.py") == "python"
    cfg = build_models_json("test-model", "http://localhost:8000", enable_thinking=False)
    assert cfg["providers"]["local"]["baseUrl"] == "http://localhost:8000/v1"
    p, c, turns, text, stop = parse_pi_jsonl_usage(
        json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hi"}],
                    "usage": {"input": 10, "cacheRead": 5, "output": 7},
                    "stopReason": "stop",
                },
            }
        )
    )
    assert (p, c, turns, text, stop) == (15, 7, 1, "hi", "stop")
    assert "fn sort" in extract_parent_code("```rust\nfn sort() {\n}\n```", "")
    assert "HYPOTHESIS:" in parse_terse_note("HYPOTHESIS: try heap\nCHANGE: swapped loop")

    from wsp_workbench.evolution.generators.pi_agent import build_agent_task_prompt

    prompt = build_agent_task_prompt(
        role_instruction="Role: REFINER.",
        program_path="sol.py",
        oe_context="x" * 5000,
        max_turns=6,
        board_digest="- [critic] avoid NaN on boundary",
    )
    assert "## Shared Msgboard — Recent Notes" in prompt
    assert "- [critic] avoid NaN on boundary" in prompt
    assert ("x" * 5000) in prompt


@pytest.mark.asyncio
async def test_pi_fallback_and_swarm_peer_board_injection() -> None:
    board = _FakeBoard()
    seed = "fn solve() -> i32 {\n    1\n}\n"

    # Unchanged Pi exit triggers single-shot fallback and sums token usage.
    fb = _StubLLM("```rust\nfn solve() -> i32 {\n    42\n}\n```", p=40, c=15)
    pi_llm = PiAgentLLM(
        model="test-model",
        program_filename="solve.rs",
        seed_code=seed,
        sandbox_backend="local",
        board=board,  # type: ignore[arg-type]
        sandbox_factory=lambda _sid: _FakeSandbox(seed, "HYPOTHESIS: tried loop\nCHANGE: none"),
        fallback_llm=fb,
    )
    out = await pi_llm.generate("improve solve.rs")
    assert "42" in out
    assert len(fb.calls) == 1
    assert pi_llm.last_used_fallback is True
    assert pi_llm.fallback_calls == 1
    assert pi_llm.last_usage == {"prompt_tokens": 140, "completion_tokens": 40, "total_tokens": 180}

    # Swarm runs 3 default specialists (refiner, explorer, critic) with board CLI injected.
    synth = _StubLLM("```rust\nfn solve() -> i32 {\n    99\n}\n```")
    created: list[_FakeSandbox] = []

    def _sb_factory(sid: str) -> _FakeSandbox:
        val = 2 if "refiner" in sid else (3 if "explorer" in sid else 4)
        sb = _FakeSandbox(
            f"fn solve() -> i32 {{\n    {val}\n}}\n",
            f"HYPOTHESIS: {sid}\nCHANGE: updated value",
        )
        created.append(sb)
        return sb

    swarm = SwarmLLM(
        model="test-model",
        api_base="http://router.local/v1",
        sandbox_llm_base_url="http://127.0.0.1:4321/v1",
        synthesizer_model="strong-synth-model",
        program_filename="solve.rs",
        seed_code=seed,
        sandbox_backend="local",
        board=board,  # type: ignore[arg-type]
        sandbox_factory=_sb_factory,
        synthesizer=synth,
    )
    out2 = await swarm.generate("improve solve.rs")
    assert "99" in out2
    assert len(created) == 3
    assert all(sb.stopped for sb in created)
    assert all("board.py" in "\n".join(sb.commands) for sb in created)

    # Default synthesizer uses synthesizer_model and sandbox_llm_base_url proxy.
    default_swarm = SwarmLLM(
        model="small-model",
        api_base="http://real.upstream/v1",
        api_key="sk-secret",
        sandbox_llm_base_url="http://127.0.0.1:4321/v1",
        synthesizer_model="synth-model",
        program_filename="solve.rs",
        seed_code=seed,
    )
    assert default_swarm._synthesizer.model == "synth-model"  # type: ignore[attr-defined]
    assert default_swarm._synthesizer.api_base == "http://127.0.0.1:4321/v1"  # type: ignore[attr-defined]
    assert default_swarm._synthesizer.api_key == "EMPTY"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_swarm_competitive_selection_beats_bad_synthesis() -> None:
    from openevolve.evaluation_result import EvaluationResult

    seed = "def score():\n    return 0\n"

    def _sb_factory(sid: str) -> _FakeSandbox:
        val = 10 if "explorer" in sid else 2
        return _FakeSandbox(f"def score():\n    return {val}\n", f"HYPOTHESIS: {sid}\nCHANGE: ok")

    def _eval(code: str) -> EvaluationResult:
        if "return 10" in code:
            return EvaluationResult(metrics={"combined_score": 10.0}, artifacts={})
        if "return 2" in code:
            return EvaluationResult(metrics={"combined_score": 2.0}, artifacts={})
        if "return 1" in code:
            return EvaluationResult(metrics={"combined_score": 1.0}, artifacts={})
        if "return 50" in code:
            return EvaluationResult(metrics={"combined_score": 50.0}, artifacts={})
        return EvaluationResult(metrics={"combined_score": -1e9}, artifacts={"eval_failed": "true"})

    # Synthesizer degrades explorer's 10 -> 1; selection must return explorer's 10.
    bad_synth = _StubLLM("```python\ndef score():\n    return 1\n```")
    swarm = SwarmLLM(
        model="m",
        api_base="http://router.local/v1",
        program_filename="sol.py",
        seed_code=seed,
        sandbox_backend="local",
        sandbox_factory=_sb_factory,
        synthesizer=bad_synth,
        candidate_evaluator=_eval,
    )
    out = await swarm.generate("improve sol.py")
    assert "return 10" in out
    assert swarm.last_selection is not None
    assert swarm.last_selection["winner"] == "explorer"
    assert swarm.last_selection["synth_beat_best_individual"] is False

    # When synthesizer wins (50 > 10), return synthesizer.
    good_synth = _StubLLM("```python\ndef score():\n    return 50\n```")
    swarm2 = SwarmLLM(
        model="m",
        api_base="http://router.local/v1",
        program_filename="sol.py",
        seed_code=seed,
        sandbox_backend="local",
        sandbox_factory=_sb_factory,
        synthesizer=good_synth,
        candidate_evaluator=_eval,
    )
    out2 = await swarm2.generate("improve sol.py")
    assert "return 50" in out2
    assert swarm2.last_selection is not None
    assert swarm2.last_selection["winner"] == "synthesizer"
    assert swarm2.last_selection["synth_beat_best_individual"] is True


@pytest.mark.asyncio
async def test_substrate_pi_always_routes_to_actor_router_host() -> None:
    from wsp_workbench.evolution.generators.pi_agent import run_pi_sandbox_once

    sb = _FakeSandbox("x = 2\n")
    await run_pi_sandbox_once(
        session_id="sub-route-test",
        start_code="x = 1\n",
        task_prompt="improve",
        model="test-model",
        program_filename="sol.py",
        sandbox_backend="substrate",
        sandbox_kwargs={"actor_router_host": "router.internal"},
        llm_base_url="http://127.0.0.1:12345/v1",
        sandbox_factory=lambda _sid: sb,
    )
    setup_cmd = sb.commands[0]
    assert "http://router.internal/v1" in setup_cmd
    assert "127.0.0.1:12345" not in setup_cmd


def test_eval_shim_accepts_one_or_two_args_and_stubs_openevolve(tmp_path: Path) -> None:
    import subprocess
    import sys

    from wsp_workbench.evolution.generators.pi_agent import _EVAL_SHIM_SCRIPT

    ev_dir = tmp_path / ".evoswarm"
    ev_dir.mkdir()
    shim = ev_dir / "run_eval.py"
    shim.write_text(_EVAL_SHIM_SCRIPT, encoding="utf-8")
    (ev_dir / "evaluator.py").write_text(
        "from openevolve.evaluation_result import EvaluationResult\n"
        "def evaluate(p):\n"
        "    return EvaluationResult(metrics={'combined_score': 3.5})\n",
        encoding="utf-8",
    )
    prog = tmp_path / "sol.py"
    prog.write_text("x = 1\n", encoding="utf-8")

    # Test 1-arg invocation (defaulting evaluator to .evoswarm/evaluator.py) in isolated mode.
    r1 = subprocess.run(
        [sys.executable, "-I", "-B", str(shim), str(prog)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r1.stdout)["metrics"]["combined_score"] == 3.5

    # Test explicit 2-arg invocation.
    r2 = subprocess.run(
        [sys.executable, "-I", "-B", str(shim), str(ev_dir / "evaluator.py"), str(prog)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r2.stdout)["metrics"]["combined_score"] == 3.5


@pytest.mark.asyncio
async def test_swarm_substrate_live_board_gated_by_advertise_host() -> None:
    board = _FakeBoard()
    seed = "def f():\n    return 1\n"
    synth = _StubLLM("```python\ndef f():\n    return 2\n```")

    def _sb_factory(_sid: str) -> _FakeSandbox:
        return _FakeSandbox("def f():\n    return 3\n", "HYPOTHESIS: h\nCHANGE: c")

    # Without board_advertise_host, Substrate swarm does NOT claim live board.
    s_off = SwarmLLM(
        model="m",
        api_base="http://router.local/v1",
        program_filename="sol.py",
        seed_code=seed,
        sandbox_backend="substrate",
        sandbox_kwargs={"actor_router_host": "router.internal"},
        board=board,  # type: ignore[arg-type]
        sandbox_factory=_sb_factory,
        synthesizer=synth,
        select_best=False,
    )
    await s_off.generate("improve sol.py")

    # With board_advertise_host, live board.py instructions ARE injected.
    seen_prompts: list[str] = []

    def _capture_factory(_sid: str) -> _FakeSandbox:
        sb = _FakeSandbox("def f():\n    return 3\n", "HYPOTHESIS: h\nCHANGE: c")
        seen_prompts.append("captured")
        return sb

    s_on = SwarmLLM(
        model="m",
        api_base="http://router.local/v1",
        program_filename="sol.py",
        seed_code=seed,
        sandbox_backend="substrate",
        sandbox_kwargs={
            "actor_router_host": "router.internal",
            "board_advertise_host": "board.internal",
            "board_port": 8765,
        },
        board=board,  # type: ignore[arg-type]
        sandbox_factory=_capture_factory,
        synthesizer=synth,
        select_best=False,
    )
    # Also spy on build_agent_task_prompt directly via monkeypatch-free inspection of commands:
    cmds_off: list[str] = []
    cmds_on: list[str] = []

    def _rec(bag: list[str]) -> Any:
        def _mk(_sid: str) -> _FakeSandbox:
            class _RecSB(_FakeSandbox):
                async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None, timeout_sec: int | None = None) -> SandboxExecResult:
                    bag.append(command)
                    return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec)

            return _RecSB("def f():\n    return 3\n", "HYPOTHESIS: h\nCHANGE: c")

        return _mk

    s_off.sandbox_factory = _rec(cmds_off)
    s_on.sandbox_factory = _rec(cmds_on)
    await s_off.generate("improve sol.py")
    await s_on.generate("improve sol.py")
    assert all("board.py read --unread" not in c for c in cmds_off)
    assert any("board.py read --unread" in c for c in cmds_on)


@pytest.mark.asyncio
async def test_vllm_openai_llm_fails_fast_on_budget_429() -> None:
    from wsp_workbench.evolution.generators.vllm_openai import BudgetExceededError

    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://router.local/v1/chat/completions").mock(
            return_value=httpx.Response(
                429,
                json={"error": {"message": "evoswarm token budget exceeded", "type": "budget_exceeded"}},
            )
        )
        llm = VLLMOpenAILLM(
            model="test-model", api_base="http://router.local/v1", retries=3, retry_delay=1.0
        )
        with pytest.raises(BudgetExceededError):
            await llm.generate("hi")
        assert len(route.calls) == 1


@pytest.mark.asyncio
async def test_vllm_openai_llm_enforces_wall_clock_attempt_timeout_on_slow_drip() -> None:
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    body_prefix = b'{"choices":[{"message":{"content":"'
    body_suffix = b'"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}'
    chunks = [body_prefix, b"a", b"b", b"c", b"d", body_suffix]
    total_len = sum(len(c) for c in chunks)

    class _SlowDripHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(total_len))
            self.end_headers()
            try:
                for idx, chunk in enumerate(chunks):
                    if idx > 0:
                        time.sleep(0.08)
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowDripHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        llm = VLLMOpenAILLM(
            model="test-model",
            api_base=f"http://127.0.0.1:{port}/v1",
            timeout=0.12,
            retries=0,
        )
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            await llm.generate("hi")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.35
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_build_agent_task_prompt_requires_live_board_post() -> None:
    from wsp_workbench.evolution.generators.pi_agent import build_agent_task_prompt

    p = build_agent_task_prompt(
        role_instruction="Role: EXPLORER.",
        program_path="sol.py",
        oe_context="ctx",
        max_turns=8,
        verify_cmd="python3 .evoswarm/run_eval.py sol.py",
        has_live_board=True,
    )
    assert "REQUIRED after your first verification" in p
    assert "board.py post" in p


@pytest.mark.asyncio
async def test_swarm_role_models_and_custom_cartridge_roles() -> None:
    seed = "def f():\n    return 1\n"
    seen_models: dict[str, str] = {}

    def _sb_factory(sid: str) -> _FakeSandbox:
        class _CapSB(_FakeSandbox):
            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
            ) -> SandboxExecResult:
                if "models.json" in command:
                    for name in ("m-ref", "m-exp", "m-crit", "c-plan", "c-solve", "c-ver"):
                        if name in command:
                            seen_models[sid] = name
                return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec)

        return _CapSB("def f():\n    return 2\n", "HYPOTHESIS: h\nCHANGE: c")

    # 1. Default roles with per-role model overrides.
    s1 = SwarmLLM(
        model="default-m",
        api_base="http://router.local/v1",
        program_filename="sol.py",
        seed_code=seed,
        sandbox_backend="local",
        role_models={"refiner": "m-ref", "explorer": "m-exp", "critic": "m-crit"},
        sandbox_factory=_sb_factory,
        synthesizer=_StubLLM("```python\ndef f():\n    return 9\n```"),
        select_best=False,
    )
    await s1.generate("improve sol.py")
    assert any("refiner" in k and v == "m-ref" for k, v in seen_models.items())
    assert any("explorer" in k and v == "m-exp" for k, v in seen_models.items())
    assert any("critic" in k and v == "m-crit" for k, v in seen_models.items())

    # 2. Custom wsp-evolve/Legion roles (planner/solver/verifier) + separate synth endpoint.
    seen_models.clear()
    s2 = SwarmLLM(
        model="default-m",
        api_base="http://lora.local/v1",
        api_key="lora-key",
        synthesizer_model="synth-strong",
        synthesizer_base_url="http://127.0.0.1:4321/route/synthesizer/v1",
        synthesizer_api_key="should-stay-empty-on-route",
        program_filename="sol.py",
        seed_code=seed,
        sandbox_backend="local",
        role_models={"planner": "c-plan", "solver": "c-solve", "verifier": "c-ver"},
        sandbox_factory=_sb_factory,
        select_best=False,
    )
    assert [r for r, _ in s2.roles] == ["planner", "solver", "verifier"]
    assert s2._synthesizer.model == "synth-strong"  # type: ignore[attr-defined]
    assert s2._synthesizer.api_base == "http://127.0.0.1:4321/route/synthesizer/v1"  # type: ignore[attr-defined]
    assert s2._synthesizer.api_key == "EMPTY"  # type: ignore[attr-defined]
    s2._synthesizer = _StubLLM("```python\ndef f():\n    return 10\n```")
    await s2.generate("improve sol.py")
    assert any("planner" in k and v == "c-plan" for k, v in seen_models.items())
    assert any("solver" in k and v == "c-solve" for k, v in seen_models.items())
    assert any("verifier" in k and v == "c-ver" for k, v in seen_models.items())


def test_swarm_rejects_unknown_role_model_typo_and_implicit_cycling() -> None:
    from wsp_workbench.evolution.generators.swarm import expand_swarm_roster, resolve_swarm_roles

    # Single typo in role_models must fail closed instead of clobbering DEFAULT_ROLES.
    with pytest.raises(ValueError, match="Unknown role_models keys"):
        SwarmLLM(
            model="default-m",
            api_base="http://router.local/v1",
            role_models={"refinr": "m-ref"},
        )

    # Unknown role_models key against explicit roles must also fail closed.
    with pytest.raises(ValueError, match="Unknown role_models keys"):
        resolve_swarm_roles(
            roles=[("alpha", "a"), ("beta", "b")],
            role_models={"typo": "m-x"},
        )

    # Mismatched swarm_agents without explicit role_counts must fail closed (no silent cycling).
    with pytest.raises(ValueError, match="implicit cycling"):
        SwarmLLM(
            model="default-m",
            api_base="http://router.local/v1",
            swarm_agents=4,
        )

    # Explicit role_counts expands deterministically and matches swarm_agents.
    expanded = expand_swarm_roster(
        roles=[("refiner", "r"), ("explorer", "e")],
        swarm_agents=4,
        role_counts={"refiner": 1, "explorer": 3},
    )
    assert [name for name, _ in expanded] == ["refiner", "explorer", "explorer", "explorer"]

    with pytest.raises(ValueError, match="must equal swarm_agents"):
        expand_swarm_roster(
            roles=[("refiner", "r"), ("explorer", "e")],
            swarm_agents=4,
            role_counts={"refiner": 1, "explorer": 1},
        )


@pytest.mark.asyncio
async def test_runner_threads_role_counts_for_four_agents_across_three_roles() -> None:
    from types import SimpleNamespace

    from wsp_workbench.evolution.runner import OpenEvolveClientFactory

    fac = OpenEvolveClientFactory(
        mode="swarm",
        swarm_agents=4,
        role_models={"refiner": "m-ref", "explorer": "m-exp", "critic": "m-crit"},
        role_counts={"refiner": 2, "explorer": 1, "critic": 1},
        select_best=False,
    )
    assert fac.role_counts == {"refiner": 2, "explorer": 1, "critic": 1}
    assert pickle.loads(pickle.dumps(fac)) == fac
    client = fac(SimpleNamespace(name="default-m", api_base="http://router.local/v1", api_key="EMPTY"))
    assert [name for name, _ in client._roster] == ["refiner", "refiner", "explorer", "critic"]

    # Dispatch and verify 4 unique session IDs, 4 unique board agent names, and role-based models.
    session_ids: list[str] = []
    minted_agents: list[str] = []
    models_seen: dict[str, str] = {}

    class _RecordingBoard(_FakeBoard):
        def mint_agent_token(self, agent_name: str) -> str:
            minted_agents.append(agent_name)
            return f"tok-{agent_name}"

    def _sb_factory(sid: str) -> _FakeSandbox:
        session_ids.append(sid)

        class _CapSB(_FakeSandbox):
            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
            ) -> SandboxExecResult:
                if "models.json" in command:
                    for m in ("m-ref", "m-exp", "m-crit"):
                        if m in command:
                            models_seen[sid] = m
                return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec)

        return _CapSB("def f():\n    return 2\n", "HYPOTHESIS: h\nCHANGE: c")

    client.board = _RecordingBoard()
    client.sandbox_factory = _sb_factory
    client._synthesizer = _StubLLM("```python\ndef f():\n    return 3\n```")
    await client.generate("improve sol.py")

    assert len(session_ids) == 4
    assert len(set(session_ids)) == 4
    assert len(minted_agents) == 4
    assert len(set(minted_agents)) == 4
    ref_sids = [s for s in session_ids if "refiner" in s]
    assert len(ref_sids) == 2
    assert all(models_seen[s] == "m-ref" for s in ref_sids)
    assert any("explorer" in s and models_seen[s] == "m-exp" for s in session_ids)
    assert any("critic" in s and models_seen[s] == "m-crit" for s in session_ids)


@pytest.mark.asyncio
async def test_run_pi_sandbox_once_substrate_proxy_vs_actor_router() -> None:
    from wsp_workbench.evolution.generators.pi_agent import run_pi_sandbox_once
    from wsp_workbench.runtime.sandboxes.substrate import SubstrateSandbox

    captured_cmds: list[str] = []

    def _sb_factory(proxy_host: str, proxy_port: int) -> Any:
        sb = SubstrateSandbox(
            session_id="sub-proxy-test",
            actor_router_host="router.internal",
            proxy_advertise_host=proxy_host,
            proxy_port=proxy_port,
        )

        class _CapSub:
            workdir = "/workspace"
            supports_host_loopback = sb.supports_host_loopback

            def host_url(self, url: str) -> str:
                return sb.host_url(url)

            async def start(self) -> None:
                return None

            async def stop(self) -> None:
                return None

            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
            ) -> SandboxExecResult:
                del cwd, env, timeout_sec
                captured_cmds.append(command)
                if "cat " in command:
                    return SandboxExecResult(0, "def f():\n    return 2\n", "")
                return SandboxExecResult(0, "", "")

        return _CapSub()

    # With proxy_advertise_host, models.json points at the rewritten HostLLMProxy URL with apiKey EMPTY.
    await run_pi_sandbox_once(
        session_id="s-with-proxy",
        start_code="def f():\n    return 1\n",
        task_prompt="improve f",
        model="m-test",
        sandbox_backend="substrate",
        sandbox_kwargs={
            "actor_router_host": "router.internal",
            "proxy_advertise_host": "proxy.internal",
            "proxy_port": 8766,
        },
        llm_base_url="http://127.0.0.1:8766/v1",
        llm_api_key="sk-must-not-leak",
        sandbox_factory=lambda _sid: _sb_factory("proxy.internal", 8766),
    )
    setup_with_proxy = captured_cmds[0]
    assert '"baseUrl": "http://proxy.internal:8766/v1"' in setup_with_proxy
    assert '"apiKey": "EMPTY"' in setup_with_proxy
    assert "sk-must-not-leak" not in setup_with_proxy

    # Without proxy_advertise_host, models.json falls back to actor_router_host.
    captured_cmds.clear()
    await run_pi_sandbox_once(
        session_id="s-no-proxy",
        start_code="def f():\n    return 1\n",
        task_prompt="improve f",
        model="m-test",
        sandbox_backend="substrate",
        sandbox_kwargs={"actor_router_host": "router.internal"},
        llm_base_url="http://127.0.0.1:8766/v1",
        llm_api_key="sk-must-not-leak",
        sandbox_factory=lambda _sid: _sb_factory("", 0),
    )
    setup_no_proxy = captured_cmds[0]
    assert '"baseUrl": "http://router.internal/v1"' in setup_no_proxy
    assert '"apiKey": "EMPTY"' in setup_no_proxy
    assert "sk-must-not-leak" not in setup_no_proxy


def test_unchoked_defaults_and_output_budget_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from wsp_workbench.evolution.generators.pi_agent import extension_files

    cfg = build_models_json("test-model", "http://localhost:8000")
    model_entry = cfg["providers"]["local"]["models"][0]
    assert model_entry["maxTokens"] == 16384
    assert model_entry["contextWindow"] == 32768
    assert model_entry["reasoning"] is False
    assert "chatTemplateKwargs" not in model_entry["compat"]

    # Stub legion.harbor.harnesses.pi deterministically so output_budget toggling is always tested.
    legion_mod = types.ModuleType("legion")
    harbor_mod = types.ModuleType("legion.harbor")
    harnesses_mod = types.ModuleType("legion.harbor.harnesses")
    pi_mod = types.ModuleType("legion.harbor.harnesses.pi")
    pi_mod.build_output_budget_extension = lambda n: f"// budget={n}\n"  # type: ignore[attr-defined]
    pi_mod.build_command_timeout_extension = lambda s: f"// timeout={s}\n"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "legion", legion_mod)
    monkeypatch.setitem(sys.modules, "legion.harbor", harbor_mod)
    monkeypatch.setitem(sys.modules, "legion.harbor.harnesses", harnesses_mod)
    monkeypatch.setitem(sys.modules, "legion.harbor.harnesses.pi", pi_mod)

    disabled = dict(
        extension_files(max_turns=8, output_budget=0, command_timeout_s=15.0, ext_root="/ext")
    )
    assert "/ext/legion-max-turns.js" in disabled
    assert "/ext/legion-output-budget.js" not in disabled
    assert "/ext/legion-command-timeout.js" in disabled

    no_cmd_timeout = dict(
        extension_files(max_turns=8, output_budget=0, command_timeout_s=0.0, ext_root="/ext")
    )
    assert "/ext/legion-command-timeout.js" not in no_cmd_timeout

    enabled = dict(
        extension_files(max_turns=8, output_budget=8000, command_timeout_s=15.0, ext_root="/ext")
    )
    assert enabled["/ext/legion-output-budget.js"] == "// budget=8000\n"

    pi_llm = PiAgentLLM(model="test-model")
    assert pi_llm.max_tokens == 16384
    assert pi_llm.output_budget == 0
    assert pi_llm.enable_thinking is None
    assert pi_llm.context_window == 32768

    swarm_llm = SwarmLLM(model="test-model", api_base="http://router.local/v1")
    assert swarm_llm.max_tokens == 16384
    assert swarm_llm.output_budget == 0
    assert swarm_llm.enable_thinking is None
    assert swarm_llm.context_window == 32768

    vllm_llm = VLLMOpenAILLM(model="test-model", api_base="http://router.local/v1")
    assert vllm_llm.max_tokens == 16384
    assert vllm_llm.enable_thinking is None

    factory = OpenEvolveClientFactory(mode="swarm")
    assert factory.max_tokens == 16384
    assert factory.output_budget == 0
    assert factory.enable_thinking is None
    assert factory.context_window == 32768


@pytest.mark.asyncio
async def test_swarm_forwards_context_window_to_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    import wsp_workbench.evolution.generators.swarm as swarm_mod

    seen_context_windows: list[int] = []

    async def _fake_run(**kwargs: Any) -> Any:
        seen_context_windows.append(kwargs["context_window"])
        return swarm_mod.SandboxRunResult(
            code="def f():\n    return 2\n",
            note="",
            prompt_tokens=1,
            completion_tokens=1,
            turns=1,
            stop_reason="stop",
            elapsed_s=0.01,
        )

    monkeypatch.setattr(swarm_mod, "run_pi_sandbox_once", _fake_run)
    swarm_llm = SwarmLLM(
        model="test-model",
        api_base="http://router.local/v1",
        seed_code="def f():\n    return 1\n",
        context_window=65536,
        select_best=False,
        synthesizer=_StubLLM("```python\ndef f():\n    return 2\n```"),
    )
    await swarm_llm.generate("improve f")
    assert seen_context_windows == [65536, 65536, 65536]


@pytest.mark.asyncio
async def test_pi_large_prompt_over_128kib_avoids_e2big(tmp_path: Path) -> None:
    import stat

    from wsp_workbench.evolution.generators.pi_agent import run_pi_sandbox_once
    from wsp_workbench.runtime.sandboxes.local import LocalSandbox

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pi_script = fake_bin / "pi"
    received_path = tmp_path / "received_prompt.txt"
    pi_script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "data = sys.stdin.read()\n"
        f"open({str(received_path)!r}, 'w', encoding='utf-8').write(data)\n"
        "print(json.dumps({'type': 'message_end', 'message': {\n"
        "    'role': 'assistant',\n"
        "    'content': [{'type': 'text', 'text': '```python\\ndef f():\\n    return 2\\n```'}],\n"
        "    'usage': {'input': 10, 'output': 5},\n"
        "    'stopReason': 'stop',\n"
        "}}))\n",
        encoding="utf-8",
    )
    pi_script.chmod(pi_script.stat().st_mode | stat.S_IEXEC)

    # >128 KiB UTF-8 prompt (200 KiB + multi-byte chars + single quotes).
    large_prompt = "BEGIN\n" + ("'αβγ' " * 30000) + "\nEND"
    assert len(large_prompt.encode("utf-8")) > 190_000

    class _PatchedLocalSandbox(LocalSandbox):
        async def exec(
            self,
            command: str,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int | None = None,
        ) -> Any:
            import os

            merged_env = dict(env or {})
            merged_env["PATH"] = f"{fake_bin}:{os.environ.get('PATH', '')}"
            return await super().exec(
                command, cwd=cwd, env=merged_env, timeout_sec=timeout_sec
            )

    res = await run_pi_sandbox_once(
        session_id="large-prompt-test",
        start_code="def f():\n    return 1\n",
        task_prompt=large_prompt,
        model="m-test",
        sandbox_backend="local",
        llm_base_url="http://127.0.0.1:8000/v1",
        sandbox_factory=lambda sid: _PatchedLocalSandbox(session_id=sid),
    )
    assert res.turns == 1
    assert received_path.read_text(encoding="utf-8") == large_prompt
    assert "return 2" in res.code
