"""Thin stdio MCP server exposing evoswarm's Legion & OpenEvolve functions.

Imports `mcp` lazily so base installs without `evoswarm[mcp]` stay lightweight.
Spawns background runs as real process-group subprocesses and persists run
records as JSON files so status, logs, board reads, and cancellation survive
MCP server restarts.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from wsp_workbench.evolution.legion import (
    LegionBackend,
    Tier,
    recommend_evolve_config,
    recommend_legion_spec,
)
from wsp_workbench.evolution.legion import validate_legion_spec as _validate_legion_spec
from wsp_workbench.runtime.sandboxes import DEFAULT_ATESPACE, run_prefix, sweep_substrate_actors

DEFAULT_REGISTRY_DIR = Path("runs") / ".evoswarm_runs"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Treat zombie processes as exited on Linux if /proc is available.
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            fields = stat_path.read_text(encoding="utf-8").split()
            if len(fields) >= 3 and fields[2] == "Z":
                return False
        except OSError:
            pass
    return True


def _record_path(registry_dir: Path, run_id: str) -> Path:
    return registry_dir / f"{run_id}.json"


def _save_record(registry_dir: Path, rec: dict[str, Any]) -> None:
    registry_dir.mkdir(parents=True, exist_ok=True)
    target = _record_path(registry_dir, rec["run_id"])
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(target)


def _load_record(registry_dir: Path, run_id: str) -> dict[str, Any] | None:
    path = _record_path(registry_dir, run_id)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _load_summary_if_exists(out_dir: str) -> dict[str, Any]:
    if not out_dir:
        return {}
    summary_path = Path(out_dir) / "summary.json"
    if not summary_path.exists():
        return {}
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_board_messages(out_dir: str, limit: int = 20) -> list[dict[str, Any]]:
    board_dir = Path(out_dir) / "msgboard"
    if not board_dir.exists():
        return []
    from wsp_workbench.evolution.board import EvoSwarmBoard

    with EvoSwarmBoard(board_dir) as endpoint:
        return endpoint.read_messages(limit=limit)


async def _terminate_process_group(
    pid: int,
    proc: asyncio.subprocess.Process | None,
    *,
    grace_s: float = 5.0,
) -> bool:
    """Send SIGTERM then SIGKILL to a process group and confirm exit."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGTERM)

    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc is not None and proc.returncode is not None:
            return True
        if not _pid_alive(pid):
            return True
        await asyncio.sleep(0.1)

    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)

    if proc is not None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(proc.wait(), timeout=2.0)

    kill_deadline = time.monotonic() + 2.0
    while time.monotonic() < kill_deadline:
        if proc is not None and proc.returncode is not None:
            return True
        if not _pid_alive(pid):
            return True
        await asyncio.sleep(0.05)

    return not _pid_alive(pid)


def build_mcp_server(registry_dir: Path | str | None = None) -> Any:
    """Build the `MCPServer` instance with all evoswarm tools registered."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:
        raise ImportError(
            "Install 'wsp-workbench[mcp]' to run `wsp mcp` (missing `mcp>=1.0`)."
        ) from exc

    reg_dir = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    reg_dir.mkdir(parents=True, exist_ok=True)
    live_procs: dict[str, asyncio.subprocess.Process] = {}
    watchers: dict[str, asyncio.Task[None]] = {}
    server = MCPServer("evoswarm")

    def _reconcile(rec: dict[str, Any]) -> dict[str, Any]:
        run_id = str(rec.get("run_id", ""))
        proc = live_procs.get(run_id)
        if rec.get("status") in ("running", "cancelling"):
            still_alive = (
                (proc is not None and proc.returncode is None)
                if proc is not None
                else _pid_alive(rec.get("pid"))
            )
            if not still_alive:
                summary = _load_summary_if_exists(str(rec.get("out_dir", "")))
                if summary:
                    rec["summary"] = summary
                if rec.get("status") == "cancelling":
                    rec["status"] = "cancelled"
                elif proc is not None and proc.returncode is not None:
                    rec["status"] = "completed" if proc.returncode == 0 else "failed"
                    rec["returncode"] = proc.returncode
                else:
                    rec["status"] = "completed" if summary else "exited"
                rec.setdefault("finished_at", _utc_now())
                _save_record(reg_dir, rec)
        return rec

    async def _launch_subprocess(
        *,
        run_id: str,
        kind: str,
        out_dir: str,
        cmd: list[str],
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        log_path = reg_dir / f"{run_id}.log"
        log_file = log_path.open("wb")
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_file.close()

        rec: dict[str, Any] = {
            "run_id": run_id,
            "kind": kind,
            "status": "running",
            "pid": proc.pid,
            "out_dir": out_dir,
            "log_path": str(log_path),
            "created_at": _utc_now(),
            "finished_at": None,
            "returncode": None,
            "summary": {},
            "error": "",
            **(extra_meta or {}),
        }
        live_procs[run_id] = proc
        _save_record(reg_dir, rec)

        async def _watch() -> None:
            rc = await proc.wait()
            current = _load_record(reg_dir, run_id) or rec
            current["returncode"] = rc
            current["finished_at"] = _utc_now()
            summary = _load_summary_if_exists(str(current.get("out_dir", "")))
            if summary:
                current["summary"] = summary
            if current.get("status") not in ("cancelled", "cancelling"):
                current["status"] = "completed" if rc == 0 else "failed"
            elif current.get("status") == "cancelling":
                current["status"] = "cancelled"
            _save_record(reg_dir, current)

        watchers[run_id] = asyncio.create_task(_watch())
        return rec

    @server.tool()
    def recommend_config(
        task: str,
        kind: str = "legion",
        backend: str = "docker",
        tier: str = "standard",
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        thinking: bool = False,
    ) -> str:
        """Recommend a ready-to-run 1:1 Legion `spec.yaml` or OpenEvolve `config.yaml`."""
        resolved_tier: Tier = tier if tier in ("quick", "standard", "deep") else "standard"  # type: ignore[assignment]
        if kind == "evolve":
            return recommend_evolve_config(
                task=task, model=model, base_url=base_url, tier=resolved_tier
            )
        resolved_backend: LegionBackend = (
            backend if backend in ("docker", "podman", "substrate") else "docker"  # type: ignore[assignment]
        )
        return recommend_legion_spec(
            task=task,
            backend=resolved_backend,
            model=model,
            base_url=base_url,
            tier=resolved_tier,
            thinking=thinking,
        )

    @server.tool()
    def validate_legion_spec(spec_path: str) -> str:
        """Validate a 1:1 Legion `spec.yaml` and return a concise summary."""
        return json.dumps(_validate_legion_spec(spec_path), indent=2)

    @server.tool()
    async def start_swarm(spec_path: str, prompt: str = "", until: str = "idle") -> str:
        """Launch a Legion `spec.yaml` swarm as a managed subprocess and return its `run_id`."""
        run_id = f"swarm-{uuid.uuid4().hex[:8]}"
        cmd = [sys.executable, "-m", "wsp_workbench.cli", "swarm", "run", spec_path, "--until", until]
        if prompt:
            cmd.extend(["--prompt", prompt])
        rec = await _launch_subprocess(
            run_id=run_id,
            kind="swarm",
            out_dir=str(Path(spec_path).parent),
            cmd=cmd,
        )
        return json.dumps({"run_id": run_id, "status": rec["status"], "pid": rec["pid"]})

    @server.tool()
    async def start_evolve(
        initial_program: str,
        evaluator: str,
        config_path: str = "",
        mode: str = "vllm",
        sandbox: str = "local",
        eval_sandbox: str = "auto",
        iterations: int = 10,
        swarm_agents: int = 3,
        synthesizer_model: str = "",
        synthesizer_base_url: str = "",
        role_models: dict[str, str] | None = None,
        role_counts: dict[str, int] | None = None,
        max_token_budget: int | None = None,
        msgboard: bool = False,
        proxy_advertise_host: str = "",
        atespace: str = DEFAULT_ATESPACE,
        out_dir: str = "",
    ) -> str:
        """Launch an OpenEvolve run as a managed subprocess and return its `run_id`."""
        run_id = f"evolve-{uuid.uuid4().hex[:8]}"
        target_out = out_dir or str(Path("runs") / run_id)
        cmd = [
            sys.executable,
            "-m",
            "wsp_workbench.cli",
            "evolve",
            initial_program,
            evaluator,
            "--mode",
            mode,
            "--sandbox",
            sandbox,
            "--eval-sandbox",
            eval_sandbox,
            "--atespace",
            atespace,
            "--iterations",
            str(iterations),
            "--swarm-agents",
            str(swarm_agents),
            "--run-id",
            run_id,
            "--out-dir",
            target_out,
        ]
        if config_path:
            cmd.extend(["--config", config_path])
        if synthesizer_model:
            cmd.extend(["--synthesizer-model", synthesizer_model])
        if synthesizer_base_url:
            cmd.extend(["--synthesizer-base-url", synthesizer_base_url])
        for role, role_m in (role_models or {}).items():
            cmd.extend(["--role-model", f"{role}={role_m}"])
        for role, count in (role_counts or {}).items():
            cmd.extend(["--role-count", f"{role}={count}"])
        if max_token_budget is not None:
            cmd.extend(["--max-token-budget", str(max_token_budget)])
        if msgboard:
            cmd.append("--msgboard")
        if proxy_advertise_host:
            cmd.extend(["--proxy-advertise-host", proxy_advertise_host])
        rec = await _launch_subprocess(
            run_id=run_id,
            kind="evolve",
            out_dir=target_out,
            cmd=cmd,
            extra_meta={"sandbox": sandbox, "atespace": atespace},
        )
        return json.dumps(
            {
                "run_id": run_id,
                "status": rec["status"],
                "pid": rec["pid"],
                "out_dir": target_out,
            }
        )

    @server.tool()
    def read_board(run_id: str, limit: int = 20) -> str:
        """Read recent Msgboard messages from a run's shared channel."""
        rec = _load_record(reg_dir, run_id)
        if rec is None:
            return json.dumps({"error": f"unknown run_id: {run_id}"})
        msgs = _read_board_messages(str(rec.get("out_dir", "")), limit=limit)
        return json.dumps({"run_id": run_id, "messages": msgs}, indent=2)

    @server.tool()
    def run_status(run_id: str) -> str:
        """Return persisted status and summary for a background run."""
        rec = _load_record(reg_dir, run_id)
        if rec is None:
            return json.dumps({"error": f"unknown run_id: {run_id}"})
        rec = _reconcile(rec)
        return json.dumps(rec, indent=2)

    @server.tool()
    async def stop_run(run_id: str) -> str:
        """Terminate a running subprocess group cleanly and confirm exit."""
        rec = _load_record(reg_dir, run_id)
        if rec is None:
            return json.dumps({"error": f"unknown run_id: {run_id}"})
        pid = rec.get("pid")
        proc = live_procs.get(run_id)
        confirmed = True
        if pid is not None and _pid_alive(int(pid)):
            rec["status"] = "cancelling"
            _save_record(reg_dir, rec)
            confirmed = await _terminate_process_group(int(pid), proc)
            rec["status"] = "cancelled" if confirmed else "stop_failed"
            rec["finished_at"] = _utc_now()
            _save_record(reg_dir, rec)
        elif rec.get("status") in ("running", "cancelling"):
            rec["status"] = "cancelled"
            rec["finished_at"] = _utc_now()
            _save_record(reg_dir, rec)
        if rec.get("sandbox") == "substrate":
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    sweep_substrate_actors,
                    atespace=str(rec.get("atespace") or DEFAULT_ATESPACE),
                    prefix=run_prefix(run_id),
                )
        return json.dumps(
            {
                "run_id": run_id,
                "status": rec["status"],
                "confirmed_stopped": confirmed,
            }
        )

    return server


def run_stdio_server() -> None:
    """Run the evoswarm MCP server over stdio."""
    server = build_mcp_server()
    server.run()
