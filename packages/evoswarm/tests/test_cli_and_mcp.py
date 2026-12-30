"""Tests for the thin CLI and optional stdio MCP server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evoswarm.cli import app
from evoswarm.evaluators.sandboxed import run_evaluator_local
from evoswarm.evolve_bridge import extract_usage_totals

runner = CliRunner()


def test_cli_init_and_recommend(tmp_path: Path) -> None:
    for tpl, expected in (
        ("evolve-quickstart", "initial_program.py"),
        ("legion-docker", "spec.yaml"),
        ("legion-substrate", "spec.yaml"),
    ):
        dest = tmp_path / tpl
        res = runner.invoke(app, ["init", str(dest), "--template", tpl])
        assert res.exit_code == 0, res.output
        assert (dest / expected).exists()

    rec = runner.invoke(app, ["recommend", "optimize cache", "--kind", "evolve", "--tier", "quick"])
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
    from evoswarm.mcp_server import build_mcp_server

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

    from evoswarm.evaluators.sandboxed import DEFAULT_FAILURE_SCORE, check_evaluator_parity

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
        "evoswarm.evaluators.sandboxed.SandboxedEvaluator.__call__",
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
    from evoswarm.evaluators.sandboxed import DEFAULT_FAILURE_SCORE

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
    from evoswarm.evolve_bridge import build_openevolve_config, resolve_eval_sandbox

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
            prog,
            ev,
            mode=mode,  # type: ignore[arg-type]
            sandbox="docker",
            base_url="http://real.upstream/v1",
            api_key="sk-secret",
            sandbox_llm_base_url=proxy_url,
            synthesizer_model="synth-x",
        )
        m_cfg = cfg.llm.models[0]
        if mode == "vllm":
            assert m_cfg.api_base == proxy_url
            assert m_cfg.api_key == "EMPTY"
        else:
            assert m_cfg.init_client.sandbox_llm_base_url == proxy_url  # type: ignore[attr-defined]
            if mode == "swarm":
                assert m_cfg.init_client.swarm_agents == 3  # type: ignore[attr-defined]
                assert m_cfg.init_client.synthesizer_model == "synth-x"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_mcp_persistence_and_real_stop_run(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    import os

    from evoswarm.mcp_server import _pid_alive, build_mcp_server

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

    monkeypatch.setattr("evoswarm.cli.sweep_substrate_actors", _fake_sweep)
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

    from evoswarm.cli import _parse_role_models

    assert _parse_role_models(["planner=c-plan", "solver = c-solve"]) == {
        "planner": "c-plan",
        "solver": "c-solve",
    }
    assert _parse_role_models(None) == {}
    for bad in (["missing_eq"], ["=no-role"], ["no-model="]):
        with pytest.raises(typer.BadParameter):
            _parse_role_models(bad)

    pytest.importorskip("mcp")
    from evoswarm.mcp_server import build_mcp_server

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
    assert "--proxy-advertise-host" in plain
    assert "--proxy-port" in plain
