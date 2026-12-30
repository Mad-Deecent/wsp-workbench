"""Collaborative division-of-labor runner for FrontierCS-2 `lwe_structured_recovery`.

Reuses `wsp_workbench` core primitives (`SwarmSpec`, `HostLLMProxy`, `SubstrateSandbox`,
`build_models_json`, `extension_files`, `parse_pi_jsonl_usage`) with experimental
multi-channel `msgboard` and shared witness/snippet ledger glue under `hack/`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import logging
import os
import posixpath
import secrets
import shlex
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from ledger_server import LEDGER_CLI_SCRIPT, LWELedgerServer
from multi_channel_board import MULTI_BOARD_CLI_SCRIPT, MultiChannelBoard
from task_bundle import (
    EXPECTED_CATALOG_SHA256,
    build_repo_tarball_bytes,
    ensure_task_cache,
    evaluate_with_upstream_judge,
)

from wsp_workbench.evolution.auth_proxy import HostLLMProxy
from wsp_workbench.evolution.generators.pi_agent import (
    build_models_json,
    extension_files,
    parse_pi_jsonl_usage,
)
from wsp_workbench.runtime.sandboxes.base import write_file_command
from wsp_workbench.runtime.sandboxes.substrate import (
    SubstrateSandbox,
    run_prefix,
    sweep_substrate_actors,
)
from wsp_workbench.serving.swarm import SwarmSpec, load_swarm

logger = logging.getLogger("lwe_collab_swarm")

_SWARM_ROSTER_LIMIT = 24


def _expand_agents(swarm: SwarmSpec) -> list[dict[str, str]]:
    """Expand a `SwarmSpec` into concrete agent descriptors `(name, ensemble, role, channel)`."""
    agents: list[dict[str, str]] = []
    single = swarm.is_single_ensemble
    for ens in sorted(swarm.ensembles, key=lambda e: e.name):
        squad_channel = "coord" if single else ens.name
        for role_name in sorted(ens.roles):
            role = ens.roles[role_name]
            short_ens = ens.name.replace("-squad", "")
            agent_name = f"{role_name}-1" if single else f"{short_ens}-{role_name}"
            agents.append(
                {
                    "agent_name": agent_name,
                    "ensemble": ens.name,
                    "role": role_name,
                    "channel": squad_channel,
                    "summary": role.summary,
                    "use_for": "; ".join(role.use_for),
                    "avoid_for": "; ".join(role.avoid_for),
                }
            )
    if len(agents) > _SWARM_ROSTER_LIMIT:
        raise ValueError(f"Too many agents ({len(agents)} > {_SWARM_ROSTER_LIMIT})")
    return agents


def _build_prompt(
    *,
    agent: dict[str, str],
    total_agents: int,
    channels: list[str],
    wall_clock_s: int,
    max_turns: int,
) -> str:
    is_solo = total_agents == 1
    collab_block = (
        "You are working solo on this benchmark. Track your own progress with `lwe-ledger status`."
        if is_solo
        else (
            f"You are `{agent['agent_name']}` in Ensemble `{agent['ensemble']}` "
            f"(role: `{agent['role']}`) inside a {total_agents}-agent collaborative swarm.\n"
            f"- Available board channels: {', '.join('#' + c for c in channels)}\n"
            f"- Your primary working channel: `#{agent['channel']}` (cross-team channel: `#coord`)\n"
            "- Board CLI: `/workspace/.swarm/swarm-board {channels,post,read,wait} ...`\n"
            "  Example: `swarm-board read coord --unread`, "
            f"`swarm-board post {agent['channel']} \"claimed lwe_0001..lwe_0010\"`\n"
            "- Coordinate actively: READ `#coord` and your squad channel early, CLAIM instances "
            "before solving so teammates do not duplicate work, SHARE working reusable Python "
            "solver scripts with `lwe-ledger share <name.py> <path> --summary \"...\"`, and FETCH "
            "teammates' scripts with `lwe-ledger list-snippets` / `lwe-ledger get-snippet <name> --out <path>`."
        )
    )
    return (
        "Task: FrontierCS-2 `lwe_structured_recovery` — recover valid secret vectors `s` for as "
        "many of the 200 public structured-LWE instances (`b = A s + e (mod q)`) as possible.\n\n"
        f"{collab_block}\n\n"
        f"Role contract ({agent['role']}):\n"
        f"- Summary: {agent['summary']}\n"
        f"- Focus on: {agent['use_for']}\n"
        f"- Avoid: {agent['avoid_for']}\n\n"
        "Environment & tools (in `/workspace`):\n"
        "- Task repo is at `/workspace/repo` (`catalog.jsonl`, `lwe_instance.py`, `README.md`).\n"
        "- Python 3 with `numpy` and `scipy` (including `scipy.optimize.milp`) is installed. "
        "There is no `gcc` or `fplll` binary in this sandbox; write fast vectorized Python/NumPy/SciPy.\n"
        "- Load the catalog in Python:\n"
        "  `import sys; sys.path.insert(0, '/workspace/repo'); from lwe_instance import Catalog; "
        "cat = Catalog.load('/workspace/repo/catalog.jsonl')`\n"
        "- Inspect each instance's exact acceptance predicates (`matrix_kind`, `n`, `m`, `q`, "
        "`secret_predicate_kind`, `secret_alphabet`, `secret_min_nonzero`, `secret_max_nonzero`, "
        "`error_max_abs`, `error_max_l1`, `error_max_l2_squared`, `error_max_nonzero`) and verify "
        "with `inst.validate_secret(candidate)` before submitting.\n"
        "- Shared witness ledger CLI (already on PATH at `/workspace/.swarm/lwe-ledger`):\n"
        "  - `lwe-ledger status [--matrix-kind K] [--family F] [--limit 20]`\n"
        "  - `lwe-ledger claim <instance_id> [--ttl 300]`\n"
        "  - `lwe-ledger submit <instance_id> '1,0,-1,...'`\n"
        "  - `lwe-ledger submit-file results.json` (list of `{\"instance_id\": ..., \"secret\": [...]}`)\n"
        "  - `lwe-ledger share <name.py> <file> --summary \"...\"`\n"
        "  - `lwe-ledger list-snippets`\n"
        "  - `lwe-ledger get-snippet <name> --out <file>`\n\n"
        "Strategy tips:\n"
        "- Keep tool outputs compact (do not dump full source files or the whole catalog); "
        "run `lwe-ledger status` first, post a 1-line plan on your channel in turn 1-2, and "
        "start solving low-`n` instances immediately.\n"
        "- Check `lwe-ledger status` first and attack the easiest instances (smallest `n`, sparse "
        "matrices, small `error_bound`, or `mod_q` secrets with clean linear algebra) first to bank "
        "verified witnesses immediately.\n"
        "- Submit EVERY valid witness immediately as you find it; do not hoard results until the end.\n"
        "- Keep shell commands bounded (e.g., use short timeouts / restarts inside Python) so one "
        "hard instance never consumes your entire session.\n"
        f"- Time/turn budget: ~{wall_clock_s // 60} min wall clock, up to {max_turns} turns. "
        "Keep working until time expires or all 200 instances are solved."
    )


async def _upload_tarball(sandbox: SubstrateSandbox, tar_bytes: bytes, dest_dir: str) -> None:
    """Upload a small `.tar.gz` into the sandbox in safe base64 chunks."""
    b64 = base64.b64encode(tar_bytes).decode("ascii")
    tmp_b64 = "/tmp/lwe_repo.tar.gz.b64"
    tmp_tgz = "/tmp/lwe_repo.tar.gz"
    chunk_size = 48_000
    res = await sandbox.exec(f": > {tmp_b64}", timeout_sec=30)
    if res.return_code != 0:
        raise RuntimeError(f"Failed to init tarball upload: {res.stderr}")
    for i in range(0, len(b64), chunk_size):
        chunk = b64[i : i + chunk_size]
        res = await sandbox.exec(f"printf '%s' '{chunk}' >> {tmp_b64}", timeout_sec=30)
        if res.return_code != 0:
            raise RuntimeError(f"Failed tarball chunk upload at {i}: {res.stderr}")
    unpack_cmd = (
        f"base64 -d {tmp_b64} > {tmp_tgz} && "
        f"rm -f {tmp_b64} && "
        f"mkdir -p {shlex.quote(dest_dir)} && "
        f"tar --no-same-owner --no-same-permissions -xzf {tmp_tgz} -C {shlex.quote(dest_dir)} && "
        f"rm -f {tmp_tgz} && "
        f"sha256sum {shlex.quote(posixpath.join(dest_dir, 'repo/catalog.jsonl'))}"
    )
    res = await sandbox.exec(unpack_cmd, timeout_sec=60)
    if res.return_code != 0 or EXPECTED_CATALOG_SHA256 not in (res.stdout or ""):
        raise RuntimeError(
            f"Sandbox tarball unpack/SHA mismatch (rc={res.return_code}): {res.stdout} {res.stderr}"
        )


async def _run_one_agent(
    *,
    agent: dict[str, str],
    total_agents: int,
    channels: list[str],
    run_id: str,
    model_id: str,
    atespace: str,
    template: str,
    actor_router_host: str,
    advertise_host: str,
    proxy_url: str,
    proxy_port: int,
    board: MultiChannelBoard | None,
    board_port: int,
    ledger_url: str,
    ledger_port: int,
    ledger_token: str,
    tar_bytes: bytes,
    max_tokens: int,
    context_window: int,
    max_turns: int,
    output_budget: int,
    command_timeout_s: float,
    wall_clock_s: int,
    enable_thinking: bool | None,
    preserve_thinking: bool = False,
    transcripts_dir: Path,
) -> dict[str, Any]:
    name = agent["agent_name"]
    t0 = time.monotonic()
    sandbox = SubstrateSandbox(
        session_id=f"lwe-{name}",
        atespace=atespace,
        template=template,
        actor_router_host=actor_router_host,
        workdir="/workspace",
        run_id=run_id,
        board_advertise_host=advertise_host if board_port > 0 else "",
        board_port=board_port,
        proxy_advertise_host=advertise_host,
        proxy_port=proxy_port,
        extra_http_endpoints=((advertise_host, ledger_port),),
    )
    raw_stdout = ""
    raw_stderr = ""
    rc = -1
    error_str = ""
    try:
        await sandbox.start()
        workdir = "/workspace"
        await _upload_tarball(sandbox, tar_bytes, workdir)

        prompt_text = _build_prompt(
            agent=agent,
            total_agents=total_agents,
            channels=channels,
            wall_clock_s=wall_clock_s,
            max_turns=max_turns,
        )
        translated_llm = sandbox.host_url(proxy_url)
        models_doc = build_models_json(
            model_id,
            translated_llm,
            api_key="EMPTY",
            max_tokens=max_tokens,
            context_window=context_window,
            enable_thinking=enable_thinking,
        )
        # Keep server-side reasoning active in auto mode without forcing Qwen-only kwargs.
        model_entry = models_doc["providers"]["local"]["models"][0]
        if enable_thinking is None:
            model_entry["reasoning"] = True
        if preserve_thinking:
            compat = model_entry.setdefault("compat", {"supportsDeveloperRole": False})
            kwargs_map = dict(compat.get("chatTemplateKwargs") or {})
            kwargs_map["preserve_thinking"] = True
            compat["chatTemplateKwargs"] = kwargs_map
            compat.setdefault("thinkingFormat", "chat-template")
        models_json = json.dumps(models_doc)

        setup_cmds = [
            write_file_command("/root/.pi/agent/models.json", models_json),
            write_file_command(f"{workdir}/.swarm/_prompt.txt", prompt_text),
            write_file_command(f"{workdir}/.swarm/lwe-ledger", LEDGER_CLI_SCRIPT),
            f"chmod +x {workdir}/.swarm/lwe-ledger",
        ]
        for ext_path, ext_src in extension_files(
            max_turns=max_turns,
            output_budget=output_budget,
            command_timeout_s=command_timeout_s,
            ext_root="/root/.pi/agent/extensions",
        ):
            setup_cmds.append(write_file_command(ext_path, ext_src))

        exec_env: dict[str, str] = {
            "PI_OFFLINE": "1",
            "PATH": f"{workdir}/.swarm:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "SWARM_AGENT_NAME": name,
            "SWARM_LEDGER_URL": f"http://{advertise_host}:{ledger_port}",
            "SWARM_LEDGER_TOKEN": ledger_token,
        }
        if board is not None and board_port > 0:
            setup_cmds.append(
                write_file_command(f"{workdir}/.swarm/swarm-board", MULTI_BOARD_CLI_SCRIPT)
            )
            setup_cmds.append(f"chmod +x {workdir}/.swarm/swarm-board")
            btok = board.mint_agent_token(name)
            exec_env["SWARM_BOARD_URL"] = f"http://{advertise_host}:{board_port}"
            exec_env["SWARM_BOARD_TOKEN"] = btok
            exec_env["SWARM_BOARD_CHANNELS_JSON"] = json.dumps(board.channels)

        setup_res = await sandbox.exec("\n".join(setup_cmds), cwd=workdir, timeout_sec=60)
        if setup_res.return_code != 0:
            raise RuntimeError(f"Setup failed (rc={setup_res.return_code}): {setup_res.stderr}")

        # Launch Pi detached via Python Popen(start_new_session=True, close_fds=True) so
        # sandbox /exec returns immediately without holding stdout/stderr pipes open.
        pi_inner = (
            f"PI_OFFLINE=1 pi --print --mode json --no-session "
            f"--provider local --model {shlex.quote(model_id)} "
            f'"$(cat {workdir}/.swarm/_prompt.txt)" '
            f"> /tmp/pi.jsonl 2> /tmp/pi.stderr; echo $? > /tmp/pi.rc"
        )
        py_launcher = (
            "import pathlib, subprocess; "
            "p = subprocess.Popen("
            f"['sh', '-c', {pi_inner!r}], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
            "start_new_session=True, close_fds=True"
            "); "
            "pathlib.Path('/tmp/pi.pid').write_text(str(p.pid)); "
            "print(p.pid)"
        )
        launch_cmd = (
            "rm -f /tmp/pi.jsonl /tmp/pi.stderr /tmp/pi.rc /tmp/pi.pid && "
            f"python3 -c {shlex.quote(py_launcher)}"
        )
        launch_res = await sandbox.exec(launch_cmd, cwd=workdir, env=exec_env, timeout_sec=30)
        if launch_res.return_code != 0:
            raise RuntimeError(
                f"Failed to launch detached pi (rc={launch_res.return_code}): {launch_res.stderr}"
            )

        deadline = time.monotonic() + float(wall_clock_s)
        timed_out = False
        while True:
            poll = await sandbox.exec(
                "if [ -f /tmp/pi.rc ]; then echo DONE:$(cat /tmp/pi.rc); else echo RUNNING; fi",
                cwd=workdir,
                timeout_sec=15,
            )
            out_txt = (poll.stdout or "").strip()
            if out_txt.startswith("DONE:"):
                rc_str = out_txt.split(":", 1)[1].strip()
                rc = int(rc_str) if rc_str.lstrip("-").isdigit() else 1
                break
            if time.monotonic() >= deadline:
                timed_out = True
                await sandbox.exec(
                    "if [ -f /tmp/pi.pid ]; then "
                    "PID=$(cat /tmp/pi.pid); kill -TERM -- -\"$PID\" 2>/dev/null || kill -TERM \"$PID\" 2>/dev/null || true; "
                    "sleep 2; kill -KILL -- -\"$PID\" 2>/dev/null || kill -KILL \"$PID\" 2>/dev/null || true; fi",
                    cwd=workdir,
                    timeout_sec=20,
                )
                rc = 124
                break
            await asyncio.sleep(15.0)

        # Read /tmp/pi.jsonl in fast bounded byte slices (base64-framed to avoid split UTF-8).
        size_res = await sandbox.exec(
            "wc -c < /tmp/pi.jsonl 2>/dev/null || echo 0", cwd=workdir, timeout_sec=15
        )
        total_bytes = int((size_res.stdout or "0").strip() or 0)
        chunk_bytes = 300_000
        raw_bytes = bytearray()
        max_read_bytes = min(total_bytes, 16_000_000)
        offset = 0
        while offset < max_read_bytes:
            count = min(chunk_bytes, max_read_bytes - offset)
            ch_res = await sandbox.exec(
                f"python3 -c \"import base64,sys; f=open('/tmp/pi.jsonl','rb'); "
                f"f.seek({offset}); sys.stdout.write(base64.b64encode(f.read({count})).decode('ascii'))\"",
                cwd=workdir,
                timeout_sec=30,
            )
            if ch_res.return_code != 0 or not ch_res.stdout:
                break
            raw_bytes.extend(base64.b64decode(ch_res.stdout))
            offset += count
        raw_stdout = raw_bytes.decode("utf-8", errors="replace")
        err_res = await sandbox.exec(
            "head -c 200000 /tmp/pi.stderr 2>/dev/null || true", cwd=workdir, timeout_sec=15
        )
        raw_stderr = err_res.stdout or ""
        if timed_out:
            error_str = f"wall_clock_timeout_{wall_clock_s}s"
    except Exception as exc:  # noqa: BLE001 - isolate per-agent failures & record honestly
        error_str = f"{type(exc).__name__}: {exc}"
        logger.warning("Agent %s failed: %s", name, error_str)
    finally:
        await sandbox.stop()

    elapsed_s = round(time.monotonic() - t0, 2)
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    (transcripts_dir / f"{name}.jsonl").write_text(raw_stdout, encoding="utf-8")
    if raw_stderr:
        (transcripts_dir / f"{name}.stderr.txt").write_text(raw_stderr, encoding="utf-8")

    p_tok, c_tok, turns, final_text, stop_reason = parse_pi_jsonl_usage(raw_stdout)
    return {
        "agent_name": name,
        "ensemble": agent["ensemble"],
        "role": agent["role"],
        "channel": agent["channel"],
        "return_code": rc,
        "elapsed_s": elapsed_s,
        "turns": turns,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "stop_reason": stop_reason,
        "error": error_str,
        "final_excerpt": (final_text or "")[:500],
    }


def _parse_thinking_mode(raw: str) -> bool | None:
    val = raw.strip().lower()
    if val == "true":
        return True
    if val == "false":
        return False
    return None


def _pick_free_port(port_range: str, *, used: set[int]) -> int:
    if not port_range or "-" not in port_range:
        return 0
    lo_s, hi_s = port_range.split("-", 1)
    lo, hi = int(lo_s.strip()), int(hi_s.strip())
    for port in range(lo, hi + 1):
        if port in used:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", port))
            except OSError:
                continue
        used.add(port)
        return port
    raise RuntimeError(f"No free TCP port available in range {port_range!r}")


async def _progress_poller(
    ledger: LWELedgerServer,
    out_path: Path,
    stop_event: asyncio.Event,
    interval_s: float = 30.0,
) -> None:
    while not stop_event.is_set():
        snap = ledger.status_snapshot(limit=1)
        row = {
            "elapsed_s": snap["elapsed_s"],
            "solved_count": snap["solved_count"],
            "active_claims": snap["active_claims"],
            "snippet_count": snap["snippet_count"],
            "by_matrix_kind": snap["by_matrix_kind"],
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
        except TimeoutError:
            continue


async def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    swarm = load_swarm(args.swarm)
    agents = _expand_agents(swarm)
    total_agents = len(agents)
    run_id = args.run_id or f"{swarm.name}-{uuid.uuid4().hex[:6]}"
    out_dir = Path(args.out_dir).resolve() / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    cache_dir = ensure_task_cache(Path(args.cache_dir).resolve())
    tar_bytes = build_repo_tarball_bytes(cache_dir)

    enable_thinking = _parse_thinking_mode(args.thinking_mode)
    extra_channels = [] if swarm.is_single_ensemble else sorted({a["channel"] for a in agents})
    all_channels = ["coord", *extra_channels]
    ledger_token = secrets.token_hex(24)

    prefix = run_prefix(run_id)
    summary: dict[str, Any] = {}
    t_start = time.monotonic()

    used_ports: set[int] = set()
    board_listen_port = _pick_free_port(args.host_port_range, used=used_ports)
    ledger_listen_port = _pick_free_port(args.host_port_range, used=used_ports)
    proxy_listen_port = _pick_free_port(args.host_port_range, used=used_ports)

    with (
        MultiChannelBoard(
            out_dir / "msgboard",
            channel_names=extra_channels,
            host="0.0.0.0",
            port=board_listen_port,
        ) as board,
    ):
        def _on_solve(ev: dict[str, Any]) -> None:
            board.post(
                "coord",
                f"[SOLVED #{ev['solved_count']}/200] {ev['instance_id']} ({ev['family']}) "
                f"by {ev['agent']} ({ev['elapsed_s']:.0f}s)",
            )

        def _on_snippet(ev: dict[str, Any]) -> None:
            board.post(
                "coord",
                f"[SNIPPET] {ev['name']} by {ev['by']}: {ev.get('summary', '')}",
            )

        ledger = LWELedgerServer(
            cache_dir=cache_dir,
            out_dir=out_dir,
            auth_token=ledger_token,
            host="0.0.0.0",
            port=ledger_listen_port,
            on_solve=_on_solve if total_agents > 1 else None,
            on_snippet=_on_snippet if total_agents > 1 else None,
        )
        for ag in agents:
            ledger.register_agent(ag["agent_name"], role=ag["role"], ensemble=ag["ensemble"])

        proxy = HostLLMProxy(
            upstream_base_url=args.base_url,
            api_key=os.environ.get(args.api_key_env, ""),
            host="0.0.0.0",
            port=proxy_listen_port,
            max_tokens_budget=None,
            timeout_s=float(args.proxy_timeout_s),
            drain_timeout_s=15.0,
        )
        proxy_stats: dict[str, int] = {}
        proxy_drain_error = ""
        board_dump: dict[str, list[dict[str, Any]]] = {}
        ledger_stats: dict[str, Any] = {}
        swept: dict[str, Any] = {}
        agent_results: list[dict[str, Any]] = []
        config_record: dict[str, Any] = {}
        proxy.__enter__()
        try:
            ledger_port = ledger.start()
            board_port = board.bound_port
            proxy_port = int(proxy.url.rsplit(":", 1)[1].split("/", 1)[0])
            progress_path = out_dir / "progress.jsonl"
            stop_poll = asyncio.Event()
            poller = asyncio.create_task(_progress_poller(ledger, progress_path, stop_poll, 30.0))

            try:
                config_record = {
                    "run_id": run_id,
                    "swarm_path": str(Path(args.swarm).resolve()),
                    "swarm_name": swarm.name,
                    "swarm_sha256": swarm.canonical_sha256(),
                    "agent_count": total_agents,
                    "model_id": args.model_id,
                    "base_url": args.base_url,
                    "context_window": args.context_window,
                    "max_tokens": args.max_tokens,
                    "max_turns": args.max_turns,
                    "output_budget": args.output_budget,
                    "command_timeout_s": args.command_timeout_s,
                    "wall_clock_s": args.wall_clock_s,
                    "thinking_mode": args.thinking_mode,
                    "preserve_thinking": bool(args.preserve_thinking),
                    "template": args.template,
                    "catalog_sha256": EXPECTED_CATALOG_SHA256,
                }
                (out_dir / "config.json").write_text(
                    json.dumps(config_record, indent=2, sort_keys=True), encoding="utf-8"
                )

                logger.info(
                    "Starting run_id=%s swarm=%s agents=%d model=%s wall_clock_s=%d",
                    run_id,
                    swarm.name,
                    total_agents,
                    args.model_id,
                    args.wall_clock_s,
                )
                results = await asyncio.gather(
                    *(
                        _run_one_agent(
                            agent=ag,
                            total_agents=total_agents,
                            channels=all_channels,
                            run_id=run_id,
                            model_id=args.model_id,
                            atespace=args.atespace,
                            template=args.template,
                            actor_router_host=args.actor_router_host,
                            advertise_host=args.advertise_host,
                            proxy_url=proxy.url,
                            proxy_port=proxy_port,
                            board=board if total_agents > 1 else None,
                            board_port=board_port if total_agents > 1 else 0,
                            ledger_url=ledger.url,
                            ledger_port=ledger_port,
                            ledger_token=ledger_token,
                            tar_bytes=tar_bytes,
                            max_tokens=args.max_tokens,
                            context_window=args.context_window,
                            max_turns=args.max_turns,
                            output_budget=args.output_budget,
                            command_timeout_s=args.command_timeout_s,
                            wall_clock_s=args.wall_clock_s,
                            enable_thinking=enable_thinking,
                            preserve_thinking=bool(args.preserve_thinking),
                            transcripts_dir=transcripts_dir,
                        )
                        for ag in agents
                    )
                )
                agent_results = list(results)
            finally:
                stop_poll.set()
                await poller
                final_snap = ledger.status_snapshot(limit=1)
                with progress_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "elapsed_s": final_snap["elapsed_s"],
                                "solved_count": final_snap["solved_count"],
                                "active_claims": final_snap["active_claims"],
                                "snippet_count": final_snap["snippet_count"],
                                "by_matrix_kind": final_snap["by_matrix_kind"],
                                "final": True,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                board_dump = board.dump_all()
                (out_dir / "board_dump.json").write_text(
                    json.dumps(board_dump, indent=2), encoding="utf-8"
                )
                ledger_stats = ledger.telemetry_summary()
                ledger.stop()
                try:
                    swept = sweep_substrate_actors(atespace=args.atespace, prefix=prefix)
                except Exception as exc:  # noqa: BLE001
                    swept = {"error": str(exc)}
        finally:
            try:
                proxy.__exit__(None, None, None)
            except TimeoutError as exc:
                proxy_drain_error = str(exc)
                logger.warning("Proxy drain timed out cleanly (continuing to summary): %s", exc)
        # Read proxy stats post-drain so all completed requests are accounted for.
        proxy_stats = proxy.stats()
        if proxy_drain_error:
            proxy_stats["drain_timeout"] = 1  # type: ignore[assignment]

        judge_result = evaluate_with_upstream_judge(cache_dir, out_dir / "solution.json")
        parity_ok = int(judge_result["metrics"]["solved_count"]) == int(
            ledger_stats["solved_count"]
        )
        summary = {
            "config": config_record,
            "wall_elapsed_s": round(time.monotonic() - t_start, 2),
            "judge": {
                "score": judge_result["score"],
                "solved_count": judge_result["metrics"]["solved_count"],
                "instance_count": judge_result["metrics"]["instance_count"],
                "invalid_count": judge_result["metrics"]["invalid_count"],
                "duplicate_count": judge_result["metrics"]["duplicate_count"],
                "conflict_count": judge_result["metrics"]["conflict_count"],
                "message": judge_result["message"],
                "parity_with_live_ledger": parity_ok,
            },
            "ledger_stats": ledger_stats,
            "proxy_stats": proxy_stats,
            "board_message_counts": {ch: len(msgs) for ch, msgs in board_dump.items()},
            "agents": agent_results,
            "actor_sweep": swept,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        logger.info(
            "Finished run_id=%s solved=%d/200 score=%.2f parity=%s proxy_tokens=%d",
            run_id,
            judge_result["metrics"]["solved_count"],
            judge_result["score"],
            parity_ok,
            proxy_stats.get("total_tokens", 0),
        )
    return summary


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    p = argparse.ArgumentParser(description="Collaborative LWE swarm runner (Test D)")
    p.add_argument("--swarm", required=True, help="Path to wsp-swarm/v1 YAML")
    p.add_argument("--model-id", required=True, help="Served OpenAI model ID")
    p.add_argument("--base-url", required=True, help="Upstream OpenAI-compatible /v1 URL")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--atespace", default=os.environ.get("EVOSWARM_ATESPACE", "default"))
    p.add_argument("--template", default=os.environ.get("EVOSWARM_SANDBOX_TEMPLATE", "legion-sandbox-py-v1"))
    p.add_argument("--actor-router-host", default=os.environ.get("EVOSWARM_ACTOR_ROUTER_HOST", "llm-router.example.internal"))
    p.add_argument("--advertise-host", required=True, help="DNS name actors use to reach this runner host")
    p.add_argument("--cache-dir", required=True, help="Task cache directory for FrontierCS-2 LWE files")
    p.add_argument("--out-dir", required=True, help="Output root directory (use scratch/)")
    p.add_argument("--run-id", default="")
    p.add_argument("--context-window", type=int, default=32768)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--output-budget", type=int, default=98304)
    p.add_argument("--command-timeout-s", type=float, default=180.0)
    p.add_argument("--proxy-timeout-s", type=float, default=600.0)
    p.add_argument("--wall-clock-s", type=int, default=1800)
    p.add_argument("--thinking-mode", choices=("auto", "true", "false"), default="auto")
    p.add_argument(
        "--host-port-range",
        default="",
        help="Optional inclusive port range LO-HI for host proxy/board/ledger listeners (empty = ephemeral)",
    )
    p.add_argument(
        "--preserve-thinking",
        action="store_true",
        help="Include preserve_thinking=true in chatTemplateKwargs for multi-turn tool loops",
    )
    args = p.parse_args()
    summary = asyncio.run(run_experiment(args))
    print(json.dumps(summary["judge"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
