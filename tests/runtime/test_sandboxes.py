"""Unit tests for pluggable sandboxes (local, Docker/Podman, Agent Substrate)."""

from __future__ import annotations

from pathlib import Path

import pytest

from wsp_workbench.runtime.sandboxes import (
    DockerSandbox,
    LocalSandbox,
    SubstrateSandbox,
    actor_name_for_session,
    build_router_egress_policy,
    make_sandbox,
    write_file_command,
)
from wsp_workbench.runtime.sandboxes.docker import rewrite_loopback_for_container


@pytest.mark.asyncio
async def test_local_sandbox_lifecycle_exec_timeout_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("EVOSWARM_TEST_SECRET", "top-secret")
    sb = LocalSandbox(session_id="local-test")
    await sb.start()
    workdir = Path(sb.workdir)
    assert workdir.exists()
    try:
        env_check = await sb.exec('echo "K=${OPENAI_API_KEY:-NONE}|S=${EVOSWARM_TEST_SECRET:-NONE}|E=${EXTRA_VAR:-NONE}"', env={"EXTRA_VAR": "ok"})
        assert env_check.stdout.strip() == "K=NONE|S=NONE|E=ok"
        r = await sb.exec(write_file_command(str(workdir / "hi.txt"), "hello world"))
        assert r.return_code == 0
        r2 = await sb.exec("cat hi.txt")
        assert r2.stdout.strip() == "hello world"
        r3 = await sb.exec("sleep 5", timeout_sec=1)
        assert r3.return_code == 124
        assert sb.host_url("http://127.0.0.1:9000") == "http://127.0.0.1:9000"
    finally:
        await sb.stop()
    assert not workdir.exists()


def test_docker_sandbox_commands_and_host_translation() -> None:
    sb = DockerSandbox(
        session_id="docker-test",
        image="python:3.12-slim",
        memory="1g",
        cpus="1",
        network="none",
        readonly_workspace=True,
        engine="docker",
    )
    cmd = sb.build_run_command("evoswarm-test")
    assert "docker" == cmd[0]
    assert "--rm" in cmd
    assert "--network" in cmd and "none" in cmd
    assert "--read-only" in cmd
    assert sb.host_url("http://127.0.0.1:8080/v1") == "http://host.docker.internal:8080/v1"
    assert sb.host_url("https://api.openai.com/v1") == "https://api.openai.com/v1"
    assert rewrite_loopback_for_container("http://localhost:5000") == "http://host.docker.internal:5000"


def test_substrate_helpers_and_factory() -> None:
    name = actor_name_for_session("Round_1/Slot_0_Very_Long_Session_Name_1234567890")
    assert name.startswith("evoswarm-")
    assert name == name.lower()
    assert len(name) <= 48

    policy = build_router_egress_policy(
        "router.example.internal",
        jwt_expiration_seconds=600,
        extra_http_endpoints=(("board.internal", 8765),),
    )
    assert len(policy["rules"]) == 2
    rule = policy["rules"][0]["http"]
    assert rule["hostnames"] == ["router.example.internal"]
    assert rule["effects"]["replaceHeaders"][0]["actorJwt"]["expirationSeconds"] == 600
    board_rule = policy["rules"][1]["http"]
    assert board_rule["hostnames"] == ["board.internal"]
    assert board_rule["ports"] == {"numbers": [8765]}
    assert "effects" not in board_rule

    sb_no_board = SubstrateSandbox(session_id="s-no-board")
    assert sb_no_board.supports_host_loopback is False
    sb_board = SubstrateSandbox(
        session_id="s-board", board_advertise_host="board.internal", board_port=8765
    )
    assert sb_board.supports_host_loopback is True
    assert sb_board.host_url("http://127.0.0.1:8765") == "http://board.internal:8765"
    assert sb_board.host_url("http://0.0.0.0:8765") == "http://board.internal:8765"

    cmd = write_file_command("/workspace/a.py", "line = '__EVOSWARM_EOF__'\n")
    assert "__EVOSWARM_EOF___X" in cmd

    assert isinstance(make_sandbox("local", "s1"), LocalSandbox)
    assert isinstance(make_sandbox("docker", "s2"), DockerSandbox)
    assert isinstance(make_sandbox("substrate", "s3"), SubstrateSandbox)


def test_substrate_run_scoped_naming_and_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import subprocess
    from datetime import UTC, datetime, timedelta

    from wsp_workbench.runtime.sandboxes.substrate import (
        parse_rfc3339,
        run_prefix,
        sweep_substrate_actors,
    )

    assert run_prefix("Run_42") == "evoswarm-run-42-"
    a1 = actor_name_for_session("slot-1", run_id="Run_42", deterministic=True)
    a2 = actor_name_for_session("slot-1", run_id="Run_42", deterministic=True)
    assert a1 == a2
    assert a1.startswith("evoswarm-run-42-")
    assert len(a1) <= 48

    dt = parse_rfc3339("2026-12-26T06:48:40.900208952Z")
    assert dt.year == 2026 and dt.microsecond == 900208

    now = datetime.now(UTC)
    old_ts = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
    fresh_ts = (now - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
    actors_json = json.dumps(
        {
            "actors": [
                {"metadata": {"name": "steady-actor", "createTime": old_ts}},
                {"metadata": {"name": "evoswarm-old-slot-1", "createTime": old_ts}},
                {"metadata": {"name": "evoswarm-fresh-slot-2", "createTime": fresh_ts}},
            ]
        }
    )

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "get" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=actors_json, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    dry = sweep_substrate_actors(
        atespace="demo", prefix="evoswarm-", max_age_seconds=1800, dry_run=True
    )
    assert dry["matched"] == ["evoswarm-old-slot-1"]
    assert dry["deleted"] == []
    assert len(calls) == 1

    real = sweep_substrate_actors(
        atespace="demo", prefix="evoswarm-", max_age_seconds=1800, dry_run=False
    )
    assert real["deleted"] == ["evoswarm-old-slot-1"]
    flat = [" ".join(c) for c in calls]
    assert any("delete actor evoswarm-old-slot-1" in s for s in flat)
    assert not any("steady-actor" in s for s in flat)
    assert not any("evoswarm-fresh-slot-2" in s for s in flat)


def test_substrate_proxy_and_board_port_aware_urls_and_egress() -> None:
    sb_proxy_only = SubstrateSandbox(
        session_id="s-proxy",
        proxy_advertise_host="proxy.internal",
        proxy_port=8766,
    )
    assert sb_proxy_only.supports_host_loopback is False
    assert sb_proxy_only.host_url("http://127.0.0.1:8766/v1") == "http://proxy.internal:8766/v1"
    assert sb_proxy_only.host_url("http://0.0.0.0:8766/route/synthesizer/v1") == (
        "http://proxy.internal:8766/route/synthesizer/v1"
    )
    assert sb_proxy_only.host_url("https://api.openai.com/v1") == "https://api.openai.com/v1"

    sb_both = SubstrateSandbox(
        session_id="s-both",
        board_advertise_host="board.internal",
        board_port=8765,
        proxy_advertise_host="proxy.internal",
        proxy_port=8766,
    )
    assert sb_both.supports_host_loopback is True
    assert sb_both.host_url("http://127.0.0.1:8765") == "http://board.internal:8765"
    assert sb_both.host_url("http://127.0.0.1:8766/v1") == "http://proxy.internal:8766/v1"

    policy = build_router_egress_policy(
        "router.example.internal",
        extra_http_endpoints=(("board.internal", 8765), ("proxy.internal", 8766)),
    )
    assert len(policy["rules"]) == 3
    assert policy["rules"][1]["http"] == {
        "hostnames": ["board.internal"],
        "ports": {"numbers": [8765]},
    }
    assert policy["rules"][2]["http"] == {
        "hostnames": ["proxy.internal"],
        "ports": {"numbers": [8766]},
    }

    sb_from_factory = make_sandbox(
        "substrate",
        "s-fac-proxy",
        board_advertise_host="board.internal",
        board_port=8765,
        proxy_advertise_host="proxy.internal",
        proxy_port=8766,
    )
    assert isinstance(sb_from_factory, SubstrateSandbox)
    assert sb_from_factory.board_advertise_host == "board.internal"
    assert sb_from_factory.board_port == 8765
    assert sb_from_factory.proxy_advertise_host == "proxy.internal"
    assert sb_from_factory.proxy_port == 8766
    assert sb_from_factory.host_url("http://127.0.0.1:8766/v1") == "http://proxy.internal:8766/v1"
