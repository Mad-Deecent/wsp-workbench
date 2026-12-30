"""Tests for the thin CLI and optional stdio MCP server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from wsp_workbench.cli import app
from wsp_workbench.evolution.evaluators.sandboxed import run_evaluator_local
from wsp_workbench.evolution.runner import extract_usage_totals

runner = CliRunner()


def test_cli_init_and_recommend(tmp_path: Path) -> None:
    for tpl, expected in (
        ("evolve-quickstart", "initial_program.py"),
        ("legion-docker", "spec.yaml"),
        ("legion-substrate", "spec.yaml"),
    ):
        dest = tmp_path / tpl
        res = runner.invoke(app, ["scaffold", str(dest), "--template", tpl])
        assert res.exit_code == 0, res.output
        assert (dest / expected).exists()

    rec = runner.invoke(app, ["swarm", "recommend", "optimize cache", "--kind", "evolve", "--tier", "quick"])
    assert rec.exit_code == 0
    assert "max_iterations:" in rec.output

    # Verify quickstart evaluator runs cleanly locally.
    qs = tmp_path / "evolve-quickstart"
    ev_res = run_evaluator_local(qs / "evaluator.py", qs / "initial_program.py")
    assert "combined_score" in ev_res.metrics


def test_extract_usage_totals_prefers_log_and_numeric_checkpoints(tmp_path: Path) -> None:
    ckpt5 = tmp_path / "checkpoints" / "checkpoint_5"
    ckpt10 = tmp_path / "checkpoints" / "checkpoint_10"
    (ckpt5 / "programs").mkdir(parents=True)
    (ckpt10 / "programs").mkdir(parents=True)
    (ckpt10 / "programs" / "a.json").write_text("{}", encoding="utf-8")
    (ckpt5 / "metadata.json").write_text(
        '{"token_usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}',
        encoding="utf-8",
    )
    (ckpt10 / "metadata.json").write_text(
        '{"token_usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}',
        encoding="utf-8",
    )
    assert extract_usage_totals(tmp_path)["total_tokens"] == 120

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "openevolve_x.log").write_text(
        "INFO - Total LLM Token Usage (4 calls): total_tokens=500 (prompt_tokens=400, completion_tokens=100)\n",
        encoding="utf-8",
    )
    assert extract_usage_totals(tmp_path)["total_tokens"] == 500


@pytest.mark.asyncio
async def test_mcp_server_registers_tools_and_recommends(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    from wsp_workbench.evolution.mcp import build_mcp_server

    server = build_mcp_server(registry_dir=tmp_path / "reg")
    tools = await server.list_tools()
    names = {t.name for t in tools}
    assert {
        "recommend_config",
        "validate_legion_spec",
        "start_swarm",
        "start_evolve",
        "read_board",
        "run_status",
        "stop_run",
    } <= names

    res = await server.call_tool("run_status", {"run_id": "missing"})
    assert "unknown run_id" in json.dumps(res, default=str)


def test_evaluator_failure_sentinel_and_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from openevolve.evaluation_result import EvaluationResult

    from wsp_workbench.evolution.evaluators.sandboxed import (
        DEFAULT_FAILURE_SCORE,
        check_evaluator_parity,
    )

    prog = tmp_path / "prog.py"
    ev = tmp_path / "ev.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev.write_text(
        "def evaluate(p):\n    raise RuntimeError('boom')\n",
        encoding="utf-8",
    )
    res = run_evaluator_local(ev, prog)
    assert res.artifacts.get("eval_failed") == "true"
    assert res.metrics["combined_score"] == DEFAULT_FAILURE_SCORE
    assert res.metrics["combined_score"] < -5.0

    # Parity must fail when either side reports eval_failed.
    monkeypatch.setattr(
        "wsp_workbench.evolution.evaluators.sandboxed.SandboxedEvaluator.__call__",
        lambda self, p: EvaluationResult(
            metrics={"combined_score": DEFAULT_FAILURE_SCORE},
            artifacts={"eval_failed": "true"},
        ),
    )
    parity = check_evaluator_parity(prog, ev, backend="docker")
    assert parity["passed"] is False
    assert parity["local_failed"] is True
    assert parity["remote_failed"] is True


def test_evaluator_preserves_non_numeric_string_metrics_as_artifacts(tmp_path: Path) -> None:
    from wsp_workbench.evolution.evaluators.sandboxed import DEFAULT_FAILURE_SCORE

    prog = tmp_path / "prog.py"
    ev = tmp_path / "ev.py"
    prog.write_text("x = 1\n", encoding="utf-8")

    # Mixed numeric, string, invalid, and reserved keys with explicit artifact precedence.
    ev.write_text(
        "from openevolve.evaluation_result import EvaluationResult\n"
        "def evaluate(p):\n"
        "    return EvaluationResult(\n"
        "        metrics={\n"
        "            'combined_score': 0.0,\n"
        "            'error': \"No module named 'scipy'\",\n"
        "            'feedback': 'missing dependency',\n"
        "            'traceback': 'x' * 2000,\n"
        "            'message': '   ',\n"
        "            'empty': '',\n"
        "            'flag': True,\n"
        "            'nested': {'a': 1},\n"
        "            'bad_num': float('nan'),\n"
        "        },\n"
        "        artifacts={'feedback': 'explicit artifact wins'},\n"
        "    )\n",
        encoding="utf-8",
    )
    res = run_evaluator_local(ev, prog)
    assert res.metrics == {"combined_score": 0.0}
    assert res.artifacts["error"] == "No module named 'scipy'"
    assert res.artifacts["feedback"] == "explicit artifact wins"
    assert res.artifacts["traceback"] == "x" * 1500
    assert "message" not in res.artifacts
    assert "empty" not in res.artifacts
    assert "flag" not in res.artifacts
    assert "nested" not in res.artifacts
    assert "bad_num" not in res.artifacts

    # Even when no numeric metrics exist, string diagnostics remain in artifacts.
    ev.write_text(
        "def evaluate(p):\n    return {'error': \"No module named 'scipy'\"}\n",
        encoding="utf-8",
    )
    err_only = run_evaluator_local(ev, prog)
    assert err_only.metrics == {"combined_score": DEFAULT_FAILURE_SCORE}
    assert err_only.artifacts["eval_failed"] == "true"
    assert err_only.artifacts["error"] == "No module named 'scipy'"

    # Reserved eval_failed key in raw metrics must not override failure semantics.
    ev.write_text(
        "def evaluate(p):\n    return {'error': 'bad', 'eval_failed': 'false'}\n",
        encoding="utf-8",
    )
    spoof_false = run_evaluator_local(ev, prog)
    assert spoof_false.metrics == {"combined_score": DEFAULT_FAILURE_SCORE}
    assert spoof_false.artifacts["eval_failed"] == "true"
    assert spoof_false.artifacts["error"] == "bad"

    ev.write_text(
        "def evaluate(p):\n    return {'combined_score': 1.0, 'eval_failed': 'true'}\n",
        encoding="utf-8",
    )
    spoof_true = run_evaluator_local(ev, prog)
    assert spoof_true.metrics == {"combined_score": 1.0}
    assert "eval_failed" not in spoof_true.artifacts

    # Explicit artifact eval_failed remains preserved unchanged.
    ev.write_text(
        "from openevolve.evaluation_result import EvaluationResult\n"
        "def evaluate(p):\n"
        "    return EvaluationResult(\n"
        "        metrics={'combined_score': 1.0, 'eval_failed': 'false'},\n"
        "        artifacts={'eval_failed': 'true'},\n"
        "    )\n",
        encoding="utf-8",
    )
    explicit_artifact = run_evaluator_local(ev, prog)
    assert explicit_artifact.metrics == {"combined_score": 1.0}
    assert explicit_artifact.artifacts["eval_failed"] == "true"

    ev.write_text(
        'def evaluate(p):\n    return {"combined_score": 0.0, "error": "No module named \'scipy\'"}\n',
        encoding="utf-8",
    )
    local_res = run_evaluator_local(ev, prog)
    assert local_res.metrics == {"combined_score": 0.0}
    assert local_res.artifacts["error"] == "No module named 'scipy'"


def test_build_openevolve_config_forwards_proxy_url_and_eval_auto(tmp_path: Path) -> None:
    from wsp_workbench.evolution.runner import (
        GeneratorSpec,
        OpenEvolveClientFactory,
        RunSpec,
        SandboxSpec,
        build_openevolve_config,
        resolve_eval_sandbox,
    )

    assert resolve_eval_sandbox("local", "auto") == "none"
    assert resolve_eval_sandbox("docker", "auto") == "docker"
    assert resolve_eval_sandbox("substrate", "auto") == "substrate"
    assert resolve_eval_sandbox("docker", "none") == "none"

    prog = tmp_path / "prog.py"
    ev = tmp_path / "ev.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")

    proxy_url = "http://127.0.0.1:45678/v1"
    for mode in ("vllm", "pi", "swarm"):
        cfg = build_openevolve_config(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                sandbox=SandboxSpec(backend="docker"),
                generator=GeneratorSpec(
                    mode=mode,  # type: ignore[arg-type]
                    base_url="http://real.upstream/v1",
                    api_key="sk-secret",
                    synthesizer_model="synth-x",
                ),
            ),
            sandbox_llm_base_url=proxy_url,
        )
        m_cfg = cfg.llm.models[0]
        assert isinstance(m_cfg.init_client, OpenEvolveClientFactory)
        if mode == "vllm":
            assert m_cfg.api_base == proxy_url
            assert m_cfg.api_key == "EMPTY"
        else:
            assert m_cfg.init_client.sandbox_llm_base_url == proxy_url
            if mode == "swarm":
                assert m_cfg.init_client.swarm_agents == 3
                assert m_cfg.init_client.synthesizer_model == "synth-x"


@pytest.mark.asyncio
async def test_mcp_persistence_and_real_stop_run(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    import os

    from wsp_workbench.evolution.mcp import _pid_alive, build_mcp_server

    reg_dir = tmp_path / "reg"
    prog = tmp_path / "prog.py"
    ev = tmp_path / "ev.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev.write_text(
        "import time\ndef evaluate(p):\n    time.sleep(30)\n    return {'combined_score': 1.0}\n",
        encoding="utf-8",
    )

    server1 = build_mcp_server(registry_dir=reg_dir)
    started_raw = await server1.call_tool(
        "start_evolve",
        {
            "initial_program": str(prog),
            "evaluator": str(ev),
            "mode": "vllm",
            "sandbox": "local",
            "eval_sandbox": "none",
            "iterations": 2,
            "out_dir": str(tmp_path / "out"),
        },
    )
    payload = json.loads(started_raw.content[0].text)
    run_id = payload["run_id"]
    pid = int(payload["pid"])
    try:
        # Simulate MCP server restart with a brand-new server instance reading the same registry_dir.
        server2 = build_mcp_server(registry_dir=reg_dir)
        status_raw = await server2.call_tool("run_status", {"run_id": run_id})
        status_payload = json.loads(status_raw.content[0].text)
        assert status_payload["run_id"] == run_id
        assert status_payload["status"] == "running"

        stop_raw = await server2.call_tool("stop_run", {"run_id": run_id})
        stop_payload = json.loads(stop_raw.content[0].text)
        assert stop_payload["status"] == "cancelled"
        assert stop_payload["confirmed_stopped"] is True
        assert not _pid_alive(pid)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if _pid_alive(pid):
            import signal

            os.killpg(pid, signal.SIGKILL)


def test_cli_sandbox_gc_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _fake_sweep(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "atespace": kwargs["atespace"],
            "prefix": kwargs["prefix"],
            "dry_run": kwargs["dry_run"],
            "matched": ["evoswarm-old-1"],
            "deleted": [],
        }

    monkeypatch.setattr("wsp_workbench.runtime.sandboxes.sweep_substrate_actors", _fake_sweep)
    res = runner.invoke(
        app,
        ["sandbox", "gc", "--atespace", "demo", "--max-age-minutes", "15", "--dry-run"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["matched"] == ["evoswarm-old-1"]
    assert captured["max_age_seconds"] == 900.0
    assert captured["dry_run"] is True


def test_parse_role_models_and_mcp_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import typer

    from wsp_workbench.cli import _parse_kv_list

    assert _parse_kv_list(["planner=c-plan", "solver = c-solve"], flag="--role-model") == {
        "planner": "c-plan",
        "solver": "c-solve",
    }
    assert _parse_kv_list(None, flag="--role-model") == {}
    for bad in (["missing_eq"], ["=no-role"], ["no-model="]):
        with pytest.raises(typer.BadParameter):
            _parse_kv_list(bad, flag="--role-model")

    pytest.importorskip("mcp")
    from wsp_workbench.evolution.mcp import build_mcp_server

    captured_cmds: list[list[str]] = []

    class _FakeProc:
        pid = 999999
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def _fake_exec(*cmd: str, **kwargs: object) -> _FakeProc:
        del kwargs
        captured_cmds.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    server = build_mcp_server(registry_dir=tmp_path / "reg")
    asyncio.run(
        server.call_tool(
            "start_evolve",
            {
                "initial_program": "a.py",
                "evaluator": "ev.py",
                "mode": "swarm",
                "role_models": {"planner": "c-plan", "solver": "c-solve"},
                "synthesizer_base_url": "http://synth.local/v1",
                "out_dir": str(tmp_path / "out"),
            },
        )
    )
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--synthesizer-base-url" in cmd
    assert "http://synth.local/v1" in cmd
    assert "planner=c-plan" in cmd
    assert "solver=c-solve" in cmd


def test_cli_evolve_help_includes_proxy_flags() -> None:
    import re

    res = runner.invoke(
        app, ["evolve", "--help"], env={"COLUMNS": "200", "NO_COLOR": "1"}
    )
    assert res.exit_code == 0, res.output
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    for flag in (
        "--config",
        "--mode",
        "--sandbox",
        "--eval-sandbox",
        "--role-model",
        "--select-best",
        "--msgboard",
        "--max-token-budget",
        "--run-id",
        "--proxy-advertise-host",
        "--proxy-port",
    ):
        assert flag in plain, f"missing CLI flag {flag}"


def test_run_evolve_propagates_bound_evaluator_into_swarm_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from wsp_workbench.evolution.evaluators.sandboxed import SandboxedEvaluator
    from wsp_workbench.evolution.generators.swarm import SwarmLLM
    from wsp_workbench.evolution.runner import (
        GeneratorSpec,
        RunSpec,
        SandboxSpec,
        TelemetrySpec,
        run_evolve,
    )

    prog = tmp_path / "prog.py"
    ev = tmp_path / "ev.py"
    events_path = tmp_path / "events.jsonl"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev.write_text("def evaluate(p):\n    return {'combined_score': 2.5}\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def _fake_run_evolution(*, evaluator: object, config: object, **kwargs: object) -> object:
        del kwargs
        captured["evaluator"] = evaluator
        captured["config"] = config
        return SimpleNamespace(best_score=2.5, metrics={"combined_score": 2.5}, best_program=None)

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolution", _fake_run_evolution)

    # 1. Sandboxed backend propagates SandboxedEvaluator with telemetry + timeout_s.
    run_evolve(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            out_dir=tmp_path / "out-docker",
            sandbox=SandboxSpec(backend="docker", eval_sandbox="docker"),
            generator=GeneratorSpec(
                mode="swarm",
                model="m-test",
                base_url="http://127.0.0.1:9/v1",
                preflight_evaluator=False,
            ),
            telemetry=TelemetrySpec(
                run_id="r-docker-tel",
                events_jsonl=events_path,
                otlp_endpoint="http://127.0.0.1:4318",
                service_name="svc-docker",
            ),
        )
    )
    cfg = captured["config"]
    m_cfg = cfg.llm.models[0]  # type: ignore[attr-defined]
    swarm_llm = m_cfg.init_client(m_cfg)
    assert isinstance(swarm_llm, SwarmLLM)
    assert isinstance(swarm_llm.candidate_evaluator, SandboxedEvaluator)
    assert isinstance(captured["evaluator"], SandboxedEvaluator)
    assert captured["evaluator"].eval_phase == "final"
    assert swarm_llm.candidate_evaluator.eval_phase == "selection"
    assert swarm_llm.candidate_evaluator.run_id == "r-docker-tel"
    assert swarm_llm.candidate_evaluator.events_jsonl == str(events_path)
    assert swarm_llm.candidate_evaluator.otlp_endpoint == "http://127.0.0.1:4318"
    assert swarm_llm.candidate_evaluator.service_name == "svc-docker"
    assert swarm_llm.candidate_evaluator.timeout_s == float(cfg.evaluator.timeout)  # type: ignore[attr-defined]

    # 2. Local telemetry backend propagates _LocalTelemetryEvaluator and writes JSONL via evaluate_source.
    run_evolve(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            out_dir=tmp_path / "out-local",
            sandbox=SandboxSpec(backend="local", eval_sandbox="none"),
            generator=GeneratorSpec(
                mode="swarm",
                model="m-test",
                base_url="http://127.0.0.1:9/v1",
                preflight_evaluator=False,
            ),
            telemetry=TelemetrySpec(
                run_id="r-local-tel",
                events_jsonl=events_path,
                service_name="svc-local",
            ),
        )
    )
    cfg2 = captured["config"]
    m_cfg2 = cfg2.llm.models[0]  # type: ignore[attr-defined]
    swarm_llm2 = m_cfg2.init_client(m_cfg2)
    assert isinstance(swarm_llm2, SwarmLLM)
    assert captured["evaluator"].eval_phase == "final"  # type: ignore[attr-defined]
    assert swarm_llm2.candidate_evaluator.eval_phase == "selection"
    assert callable(getattr(swarm_llm2.candidate_evaluator, "evaluate_source", None))
    eval_res = swarm_llm2._evaluate_candidate_sync("x = 2\n")
    assert eval_res.metrics["combined_score"] == 2.5
    lines = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        r.get("name") == "evoswarm.eval.candidate"
        and r.get("evoswarm.run_id") == "r-local-tel"
        and r.get("evoswarm.eval_phase") == "selection"
        for r in lines
    )


def test_swarm_selection_timeout_budget_scales_with_candidates(tmp_path: Path) -> None:
    from wsp_workbench.evolution.runner import (
        GeneratorSpec,
        OpenEvolveClientFactory,
        RunSpec,
        SandboxSpec,
        build_openevolve_config,
    )

    prog = tmp_path / "prog.py"
    ev = tmp_path / "ev.py"
    cfg_yaml = tmp_path / "cfg_60.yaml"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")
    cfg_yaml.write_text("evaluator:\n  timeout: 60\n", encoding="utf-8")

    cfg_on = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg_yaml,
            sandbox=SandboxSpec(backend="local", eval_sandbox="none"),
            generator=GeneratorSpec(
                mode="swarm",
                model="m-test",
                swarm_agents=3,
                pi_slot_timeout=150.0,
                select_best=True,
            ),
        )
    )
    m_on = cfg_on.llm.models[0]
    assert isinstance(m_on.init_client, OpenEvolveClientFactory)
    assert cfg_on.evaluator.timeout == 120
    assert m_on.init_client.synthesis_budget_s == 3 * 120.0 + 2 * 2.0
    assert m_on.init_client.selection_budget_s == 4 * 120.0
    assert m_on.timeout >= 150 + 90 + (3 * 120 + 2 * 2) + 4 * 120
    # Exceeds worst-case 140s specialists + 3*110s synthesis w/ backoff + 4*110s grades (= 914s).
    assert m_on.timeout >= 914

    cfg_off = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg_yaml,
            sandbox=SandboxSpec(backend="local", eval_sandbox="none"),
            generator=GeneratorSpec(
                mode="swarm",
                model="m-test",
                swarm_agents=3,
                pi_slot_timeout=150.0,
                select_best=False,
            ),
        )
    )
    m_off = cfg_off.llm.models[0]
    assert isinstance(m_off.init_client, OpenEvolveClientFactory)
    assert m_off.init_client.synthesis_budget_s == 3 * 120.0 + 2 * 2.0
    assert m_off.init_client.selection_budget_s == 0.0
    assert m_off.timeout >= 150 + 90 + (3 * 120 + 2 * 2)
    assert m_off.timeout < m_on.timeout

    cfg_roles = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg_yaml,
            sandbox=SandboxSpec(backend="local", eval_sandbox="none"),
            generator=GeneratorSpec(
                mode="swarm",
                model="m-test",
                swarm_agents=2,
                role_models={"a": "m1", "b": "m2", "c": "m3", "d": "m4"},
                pi_slot_timeout=100.0,
                select_best=True,
            ),
        )
    )
    m_roles = cfg_roles.llm.models[0]
    assert isinstance(m_roles.init_client, OpenEvolveClientFactory)
    assert m_roles.init_client.synthesis_budget_s == 3 * 120.0 + 2 * 2.0
    assert m_roles.init_client.selection_budget_s == 5 * 120.0
    assert m_roles.timeout >= 100 + 90 + (3 * 120 + 2 * 2) + 5 * 120


def test_swarm_mode_does_not_clamp_pi_max_turns(tmp_path: Path) -> None:
    from wsp_workbench.evolution.runner import (
        GeneratorSpec,
        OpenEvolveClientFactory,
        RunSpec,
        SandboxSpec,
        build_openevolve_config,
    )

    prog = tmp_path / "prog.py"
    ev = tmp_path / "ev.py"
    cfg_yaml = tmp_path / "cfg.yaml"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")
    cfg_yaml.write_text("evaluator:\n  timeout: 60\n", encoding="utf-8")

    cfg = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=cfg_yaml,
            sandbox=SandboxSpec(backend="local", eval_sandbox="none"),
            generator=GeneratorSpec(
                mode="swarm",
                model="m-test",
                swarm_agents=3,
                pi_max_turns=16,
            ),
        )
    )
    m_cfg = cfg.llm.models[0]
    assert isinstance(m_cfg.init_client, OpenEvolveClientFactory)
    assert m_cfg.init_client.max_turns == 16
    assert m_cfg.init_client.max_tokens == 16384
    assert m_cfg.init_client.output_budget == 0
    assert m_cfg.init_client.enable_thinking is None
    assert m_cfg.init_client.context_window == 32768

    # Explicit llm.max_tokens override in YAML is preserved.
    explicit_cfg_yaml = tmp_path / "cfg_explicit.yaml"
    explicit_cfg_yaml.write_text(
        "evaluator:\n  timeout: 60\nllm:\n  max_tokens: 4096\n", encoding="utf-8"
    )
    explicit_cfg = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=explicit_cfg_yaml,
            sandbox=SandboxSpec(backend="local", eval_sandbox="none"),
            generator=GeneratorSpec(mode="vllm", model="m-test"),
        )
    )
    assert explicit_cfg.llm.models[0].init_client.max_tokens == 4096

    # Per-model explicit max_tokens is preserved while siblings without one get 16384.
    mixed_cfg_yaml = tmp_path / "cfg_mixed.yaml"
    mixed_cfg_yaml.write_text(
        "evaluator:\n  timeout: 60\nllm:\n  models:\n"
        "    - name: m-default\n"
        "    - name: m-explicit\n      max_tokens: 2048\n",
        encoding="utf-8",
    )
    mixed_cfg = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            config_path=mixed_cfg_yaml,
            sandbox=SandboxSpec(backend="local", eval_sandbox="none"),
            generator=GeneratorSpec(mode="vllm"),
        )
    )
    assert mixed_cfg.llm.models[0].init_client.max_tokens == 16384
    assert mixed_cfg.llm.models[1].init_client.max_tokens == 2048

    # Missing config_path also defaults to 16384 instead of OpenEvolve's 4096.
    no_yaml_cfg = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            sandbox=SandboxSpec(backend="local", eval_sandbox="none"),
            generator=GeneratorSpec(mode="vllm", model="m-test"),
        )
    )
    assert no_yaml_cfg.llm.models[0].init_client.max_tokens == 16384


def test_eval_phase_separates_selection_and_final_telemetry_cursors(
    tmp_path: Path,
) -> None:
    import uuid

    prog = tmp_path / "prog.py"
    ev_high = tmp_path / "ev_high.py"
    ev_final = tmp_path / "ev_final.py"
    events_path = tmp_path / "events.jsonl"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev_high.write_text("def evaluate(p):\n    return {'combined_score': 100.0}\n", encoding="utf-8")
    ev_final.write_text("def evaluate(p):\n    return {'combined_score': 10.0}\n", encoding="utf-8")
    run_id = f"phase-{uuid.uuid4().hex[:8]}"

    # Rejected/selection candidate with huge score must NOT shift the final cursor or best-so-far.
    run_evaluator_local(
        ev_high,
        prog,
        run_id=run_id,
        eval_phase="selection",
        events_jsonl=events_path,
    )
    run_evaluator_local(
        ev_final,
        prog,
        run_id=run_id,
        eval_phase="final",
        events_jsonl=events_path,
    )
    run_evaluator_local(
        ev_high,
        prog,
        run_id=run_id,
        eval_phase="final",
        events_jsonl=events_path,
    )

    records = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sel = [r for r in records if r.get("evoswarm.eval_phase") == "selection"]
    fin = [r for r in records if r.get("evoswarm.eval_phase") == "final"]
    assert len(sel) == 1
    assert sel[0]["evoswarm.iter"] == 1
    assert sel[0]["score_delta"] == 0.0
    assert len(fin) == 2
    assert fin[0]["evoswarm.iter"] == 1
    assert fin[0]["score"] == 10.0
    assert fin[0]["score_delta"] == 0.0
    assert fin[1]["evoswarm.iter"] == 2
    assert fin[1]["score"] == 100.0
    assert fin[1]["score_delta"] == 90.0


def test_cli_evolve_forwards_seed_to_runspec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prog = tmp_path / "prog.py"
    ev = tmp_path / "ev.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev.write_text("def evaluate(p):\n    return {'combined_score': 1.0}\n", encoding="utf-8")

    captured: list[object] = []

    def _fake_run_evolve(spec: object) -> dict[str, object]:
        captured.append(spec)
        return {"best_score": 1.0, "seed": getattr(spec, "seed", None)}

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolve", _fake_run_evolve)
    res = runner.invoke(
        app,
        ["evolve", str(prog), str(ev), "--seed", "123", "--out-dir", str(tmp_path / "out")],
    )
    assert res.exit_code == 0, res.output
    assert len(captured) == 1
    assert getattr(captured[0], "seed") == 123
