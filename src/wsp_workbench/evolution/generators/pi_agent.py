"""Language-agnostic multi-turn Pi `LLMInterface` over any `SandboxBackend`.

Works with `local`, `docker`, and optional `substrate` sandboxes. When a live
`BoardEndpoint` is reachable from the sandbox, injects the pure-stdlib `board`
CLI with a per-agent token so agents collaborate peer-to-peer mid-run.
"""

from __future__ import annotations

import base64
import json
import logging
import posixpath
import re
import shlex
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from openevolve.llm.base import LLMInterface
except ModuleNotFoundError as exc:
    raise ImportError(
        "Evolution runner requires optional extra 'evolve': install 'wsp-workbench[evolve]'"
    ) from exc

from wsp_workbench.evolution.board import BOARD_CLI_SCRIPT, BoardEndpoint
from wsp_workbench.evolution.generators.vllm_openai import VLLMOpenAILLM
from wsp_workbench.runtime.sandboxes import (
    DEFAULT_ACTOR_ROUTER_HOST,
    SandboxKind,
    make_sandbox,
    write_file_command,
)

logger = logging.getLogger(__name__)

_EVAL_SHIM_SCRIPT = """#!/usr/bin/env python3
import importlib.util, json, sys, types

if "openevolve" not in sys.modules:
    try:
        import openevolve.evaluation_result  # noqa: F401
    except ImportError:
        oe_mod = types.ModuleType("openevolve")
        er_mod = types.ModuleType("openevolve.evaluation_result")

        class _EvaluationResult:
            def __init__(self, metrics, artifacts=None):
                self.metrics = dict(metrics)
                self.artifacts = dict(artifacts or {})

        er_mod.EvaluationResult = _EvaluationResult
        oe_mod.evaluation_result = er_mod
        sys.modules["openevolve"] = oe_mod
        sys.modules["openevolve.evaluation_result"] = er_mod

if len(sys.argv) == 2:
    eval_path, prog_path = ".evoswarm/evaluator.py", sys.argv[1]
elif len(sys.argv) >= 3:
    eval_path, prog_path = sys.argv[1], sys.argv[2]
else:
    raise SystemExit("usage: run_eval.py [evaluator.py] <program>")

spec = importlib.util.spec_from_file_location("evoswarm_user_eval", eval_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
result = mod.evaluate(prog_path)
if hasattr(result, "metrics"):
    out = {"metrics": result.metrics, "artifacts": getattr(result, "artifacts", {})}
else:
    out = result
print(json.dumps(out, indent=2, default=str))
"""

_OUTPUT_BUDGET_EXT = "/root/.pi/agent/extensions/legion-output-budget.js"
_COMMAND_TIMEOUT_EXT = "/root/.pi/agent/extensions/legion-command-timeout.js"
_MAX_TURNS_EXT = "/root/.pi/agent/extensions/legion-max-turns.js"
_FENCE_RE = re.compile(r"```[A-Za-z0-9_+-]*\s*\n(.*?)```", re.DOTALL)
_HYPOTHESIS_RE = re.compile(r"^\s*HYPOTHESIS\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_CHANGE_RE = re.compile(r"^\s*CHANGE\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".rs": "rust",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".c": "c",
    ".js": "javascript",
    ".ts": "typescript",
    ".r": "r",
    ".lean": "lean4",
}


def language_for_filename(filename: str) -> str:
    return _EXT_TO_LANG.get(Path(filename).suffix.lower(), "")


def build_models_json(
    model: str,
    base_url: str,
    *,
    api_key: str = "EMPTY",
    max_tokens: int = 16384,
    context_window: int = 32768,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Build Pi's `models.json` targeting any OpenAI-compatible endpoint."""
    normalized = base_url.rstrip("/")
    if not normalized.startswith(("http://", "https://")):
        normalized = f"http://{normalized}"
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    compat: dict[str, Any] = {"supportsDeveloperRole": False}
    if enable_thinking is not None:
        compat["thinkingFormat"] = "chat-template"
        compat["chatTemplateKwargs"] = {"enable_thinking": enable_thinking}
    return {
        "providers": {
            "local": {
                "baseUrl": normalized,
                "api": "openai-completions",
                "apiKey": api_key or "EMPTY",
                "models": [
                    {
                        "id": model,
                        "name": model,
                        "reasoning": enable_thinking is not None,
                        "input": ["text"],
                        "contextWindow": int(context_window),
                        "maxTokens": int(max_tokens),
                        "compat": compat,
                    }
                ],
            }
        }
    }


def build_max_turns_extension(max_turns: int) -> str:
    """Pi extension that aborts cleanly once `max_turns` assistant turns finish."""
    limit = max(1, int(max_turns))
    return (
        "export default function (pi) {\n"
        f"  const limit = {limit};\n"
        "  let turns = 0;\n"
        '  pi.on("turn_end", (_event, ctx) => {\n'
        "    turns += 1;\n"
        "    if (turns >= limit) ctx?.abort?.();\n"
        "  });\n"
        "}\n"
    )


def _event_tokens(usage: Any) -> tuple[int, int]:
    if not isinstance(usage, dict):
        return 0, 0
    if "input" in usage or "output" in usage:
        p = (
            int(usage.get("input", 0) or 0)
            + int(usage.get("cacheRead", 0) or 0)
            + int(usage.get("cacheWrite", 0) or 0)
        )
        c = int(usage.get("output", 0) or 0)
        return max(0, p), max(0, c)
    return max(0, int(usage.get("prompt_tokens", 0) or 0)), max(
        0, int(usage.get("completion_tokens", 0) or 0)
    )


def _assistant_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def parse_pi_jsonl_usage(stdout: str) -> tuple[int, int, int, str, str]:
    """Parse Pi `--mode json` output into `(prompt, completion, turns, text, stop_reason)`."""
    prompt_tokens = 0
    completion_tokens = 0
    turns = 0
    final_text = ""
    last_stop = ""
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw.startswith("{"):
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "compaction_end":
            p, c = _event_tokens((event.get("result") or {}).get("usage"))
            prompt_tokens += p
            completion_tokens += c
            continue
        if kind != "message_end":
            continue
        msg = event.get("message")
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role in ("assistant", "toolResult"):
            p, c = _event_tokens(msg.get("usage"))
            prompt_tokens += p
            completion_tokens += c
        if role == "assistant":
            turns += 1
            text = _assistant_text(msg).strip()
            if text:
                final_text = text
            sr = msg.get("rawStopReason") or msg.get("stopReason")
            if sr:
                last_stop = str(sr)
    return prompt_tokens, completion_tokens, turns, final_text, last_stop


def extract_parent_code(prompt: str, fallback: str) -> str:
    """Extract the most likely current parent program block from an OpenEvolve prompt."""
    matches = _FENCE_RE.findall(prompt)
    for block in reversed(matches):
        stripped = block.strip()
        if stripped and len(stripped.splitlines()) >= 2:
            return stripped + "\n"
    return fallback


def parse_terse_note(raw: str) -> str:
    """Extract a concise <=60-word `HYPOTHESIS` / `CHANGE` note."""
    hyp = _HYPOTHESIS_RE.search(raw or "")
    chg = _CHANGE_RE.search(raw or "")
    parts: list[str] = []
    if hyp:
        parts.append("HYPOTHESIS: " + " ".join(hyp.group(1).split()[:25]))
    if chg:
        parts.append("CHANGE: " + " ".join(chg.group(1).split()[:25]))
    return " | ".join(parts)


def extension_files(
    *, max_turns: int, output_budget: int, command_timeout_s: float, ext_root: str
) -> list[tuple[str, str]]:
    """Build Pi extension files (uses upstream HF Legion helpers when installed)."""
    files: list[tuple[str, str]] = []
    if max_turns > 0:
        files.append((posixpath.join(ext_root, "legion-max-turns.js"), build_max_turns_extension(max_turns)))
    try:
        from legion.harbor.harnesses.pi import (
            build_command_timeout_extension,
            build_output_budget_extension,
        )
    except ImportError:
        return files
    if output_budget > 0:
        files.append(
            (
                posixpath.join(ext_root, "legion-output-budget.js"),
                build_output_budget_extension(output_budget),
            )
        )
    if command_timeout_s > 0:
        files.append(
            (
                posixpath.join(ext_root, "legion-command-timeout.js"),
                build_command_timeout_extension(command_timeout_s),
            )
        )
    return files


@dataclass(frozen=True)
class PreparedSandboxSession:
    """Resolved per-call sandbox prompt inputs shared by Pi and Swarm generators."""

    start_code: str
    effective_verify: str
    has_live_board: bool
    llm_base_url: str
    llm_api_key: str
    board_digest: str


def prepare_sandbox_session(
    *,
    user_text: str,
    seed_code: str,
    program_filename: str,
    verify_cmd: str,
    evaluator_source: str,
    sandbox_backend: SandboxKind,
    sandbox_kwargs: dict[str, Any],
    api_base: str,
    api_key: str,
    sandbox_llm_base_url: str,
    board: BoardEndpoint | None,
) -> PreparedSandboxSession:
    """Resolve parent code, verify command, live-board flag, and proxy credentials."""
    board_digest = board.read_findings() if board is not None else ""
    start_code = extract_parent_code(user_text, seed_code)
    effective_verify = verify_cmd
    if not effective_verify and evaluator_source:
        effective_verify = f"python3 .evoswarm/run_eval.py {program_filename}"
    has_live_board = board is not None and (
        sandbox_backend in ("local", "docker")
        or bool(sandbox_kwargs.get("board_advertise_host"))
    )
    return PreparedSandboxSession(
        start_code=start_code,
        effective_verify=effective_verify,
        has_live_board=has_live_board,
        llm_base_url=sandbox_llm_base_url or api_base,
        llm_api_key="EMPTY" if sandbox_llm_base_url else api_key,
        board_digest=board_digest,
    )


@dataclass(frozen=True)
class SandboxRunResult:
    """Output returned by one multi-turn Pi sandbox execution."""

    code: str
    note: str
    prompt_tokens: int
    completion_tokens: int
    turns: int
    stop_reason: str
    elapsed_s: float


def build_agent_task_prompt(
    *,
    role_instruction: str,
    program_path: str,
    oe_context: str,
    max_turns: int,
    verify_cmd: str = "",
    has_live_board: bool = False,
    board_digest: str = "",
) -> str:
    """Concise language-agnostic task prompt for a Pi coding agent."""
    verify_line = (
        f"3. Run `{verify_cmd}` after each edit and inspect the real score/errors.\n"
        if verify_cmd
        else "3. Test your edits with the appropriate compiler/runtime command.\n"
    )
    board_and_note_block = (
        "4. REQUIRED after your first verification (turn 2-3): share your score/finding "
        "and read teammates' notes BEFORE your next edit:\n"
        '   - `python3 .evoswarm/board.py post "<role>: score=<val> <concise finding or dead end>"`\n'
        "   - `python3 .evoswarm/board.py read --unread`\n"
        "5. After every verified improvement, write a short note to `note.txt`:\n"
        "HYPOTHESIS: <one concise sentence (<=25 words)>\n"
        "CHANGE: <one concise sentence (<=25 words)>\n"
        if has_live_board
        else (
            "4. After every verified improvement, write a short note to `note.txt`:\n"
            "HYPOTHESIS: <one concise sentence (<=25 words)>\n"
            "CHANGE: <one concise sentence (<=25 words)>\n"
        )
    )
    digest_section = (
        f"\n## Shared Msgboard — Recent Notes\n{board_digest.strip()}\n"
        if board_digest.strip()
        else ""
    )
    return (
        f"{role_instruction}\n\n"
        f"Budget: You have at most {max_turns} turns.\n"
        "Workflow:\n"
        f"1. Read `{program_path}`.\n"
        f"2. Edit `{program_path}` to make a concrete improvement and verify by turn 2 — "
        "do NOT spend all turns exploring without editing.\n"
        f"{verify_line}"
        f"{board_and_note_block}"
        f"{digest_section}\n"
        f"Context:\n{oe_context}"
    )


_FILE_INLINE_MAX_BYTES = 32768
_FILE_CHUNK_RAW_BYTES = 24576  # multiple of 3 for clean base64 chunks (<33 KiB cmd)
_SETUP_BATCH_MAX_BYTES = 65536


def _file_write_commands(path: str, content: str) -> tuple[str | None, list[str]]:
    """Return `(inline_cmd, chunked_cmds)` keeping every shell command well below `E2BIG`."""
    raw = content.encode("utf-8")
    if len(raw) <= _FILE_INLINE_MAX_BYTES:
        return write_file_command(path, content), []
    parent = posixpath.dirname(path) or "."
    cmds = [f"mkdir -p {shlex.quote(parent)} && : > {shlex.quote(path)}"]
    qpath = shlex.quote(path)
    for offset in range(0, len(raw), _FILE_CHUNK_RAW_BYTES):
        chunk_b64 = base64.b64encode(raw[offset : offset + _FILE_CHUNK_RAW_BYTES]).decode(
            "ascii"
        )
        cmds.append(f"printf %s '{chunk_b64}' | base64 -d >> {qpath}")
    return None, cmds


async def run_pi_sandbox_once(
    *,
    session_id: str,
    start_code: str,
    task_prompt: str,
    model: str,
    program_filename: str = "solution.py",
    sandbox_backend: SandboxKind = "local",
    sandbox_kwargs: dict[str, Any] | None = None,
    llm_base_url: str = "",
    llm_api_key: str = "EMPTY",
    verify_cmd: str = "",
    evaluator_source: str = "",
    board: BoardEndpoint | None = None,
    agent_name: str = "",
    max_tokens: int = 16384,
    max_turns: int = 8,
    output_budget: int = 0,
    command_timeout_s: float = 15.0,
    slot_timeout_s: float = 150.0,
    enable_thinking: bool | None = None,
    context_window: int = 32768,
    sandbox_factory: Callable[[str], Any] | None = None,
) -> SandboxRunResult:
    """Run one multi-turn `pi` session in any `SandboxBackend` and always clean up."""
    kwargs = dict(sandbox_kwargs or {})
    sandbox = (
        sandbox_factory(session_id)
        if sandbox_factory is not None
        else make_sandbox(sandbox_backend, session_id, **kwargs)
    )
    t0 = time.monotonic()
    await sandbox.start()
    try:
        workdir = sandbox.workdir or "/workspace"
        prog_path = posixpath.join(workdir, program_filename)
        prompt_path = posixpath.join(workdir, ".evoswarm", "_prompt.txt")
        note_path = posixpath.join(workdir, "note.txt")

        # Local sandboxes keep Pi config isolated inside the temp workspace.
        pi_home = workdir if sandbox_backend == "local" else "/root"
        models_path = posixpath.join(pi_home, ".pi", "agent", "models.json")
        ext_root = posixpath.join(pi_home, ".pi", "agent", "extensions")

        if sandbox_backend == "substrate":
            if kwargs.get("proxy_advertise_host") and llm_base_url:
                target_url = llm_base_url
            else:
                target_url = str(kwargs.get("actor_router_host") or DEFAULT_ACTOR_ROUTER_HOST)
        else:
            target_url = llm_base_url or (
                kwargs.get("actor_router_host") or DEFAULT_ACTOR_ROUTER_HOST
            )
        translated_llm = sandbox.host_url(target_url)
        models_json = json.dumps(
            build_models_json(
                model,
                translated_llm,
                api_key="EMPTY" if sandbox_backend == "substrate" else llm_api_key,
                max_tokens=max_tokens,
                context_window=context_window,
                enable_thinking=enable_thinking,
            )
        )

        chunked_cmds: list[str] = []
        setup_cmds: list[str] = []
        for target_path, target_content in (
            (prog_path, start_code),
            (prompt_path, task_prompt),
            (models_path, models_json),
        ):
            inline_cmd, extra_cmds = _file_write_commands(target_path, target_content)
            if inline_cmd is not None:
                setup_cmds.append(inline_cmd)
            chunked_cmds.extend(extra_cmds)
        if evaluator_source:
            ev_inline, ev_extra = _file_write_commands(
                posixpath.join(workdir, ".evoswarm", "evaluator.py"), evaluator_source
            )
            if ev_inline is not None:
                setup_cmds.append(ev_inline)
            chunked_cmds.extend(ev_extra)
            setup_cmds.append(
                write_file_command(
                    posixpath.join(workdir, ".evoswarm", "run_eval.py"), _EVAL_SHIM_SCRIPT
                )
            )
        for ext_path, ext_src in extension_files(
            max_turns=max_turns,
            output_budget=output_budget,
            command_timeout_s=command_timeout_s,
            ext_root=ext_root,
        ):
            setup_cmds.append(write_file_command(ext_path, ext_src))

        exec_env: dict[str, str] = {"PI_OFFLINE": "1"}
        if sandbox_backend == "local":
            exec_env["HOME"] = pi_home
        if board is not None and getattr(sandbox, "supports_host_loopback", False):
            setup_cmds.append(
                write_file_command(
                    posixpath.join(workdir, ".evoswarm", "board.py"), BOARD_CLI_SCRIPT
                )
            )
            tok = await _safe_mint_token(board, agent_name or session_id)
            if tok:
                exec_env["MSGBOARD_URL"] = sandbox.host_url(board.url)
                exec_env["MSGBOARD_TOKEN"] = tok
                exec_env["MSGBOARD_CHANNEL_ID"] = str(board.general_channel_id)

        batched_setup = "\n".join(setup_cmds)
        if len(batched_setup.encode("utf-8")) <= _SETUP_BATCH_MAX_BYTES:
            await sandbox.exec(batched_setup, cwd=workdir, timeout_sec=60)
        else:
            for setup_cmd in setup_cmds:
                setup_res = await sandbox.exec(setup_cmd, cwd=workdir, timeout_sec=60)
                if setup_res.return_code != 0:
                    raise RuntimeError(
                        f"sandbox setup command failed (rc={setup_res.return_code}): "
                        f"{(setup_res.stderr or '').strip()}"
                    )
        for chunk_idx, chunk_cmd in enumerate(chunked_cmds):
            chunk_res = await sandbox.exec(chunk_cmd, cwd=workdir, timeout_sec=60)
            if chunk_res.return_code != 0:
                raise RuntimeError(
                    f"chunked sandbox file write failed at chunk {chunk_idx} "
                    f"(rc={chunk_res.return_code}): {(chunk_res.stderr or '').strip()}"
                )

        pi_cmd = (
            f"PI_OFFLINE=1 pi --print --mode json --no-session "
            f"--provider local --model {shlex.quote(model)} "
            f"< {shlex.quote(prompt_path)}"
        )
        res = await sandbox.exec(
            pi_cmd, cwd=workdir, env=exec_env, timeout_sec=int(slot_timeout_s)
        )
        p_tok, c_tok, turns, final_text, stop_reason = parse_pi_jsonl_usage(res.stdout or "")

        sol_res = await sandbox.exec(
            f"cat {shlex.quote(prog_path)}", cwd=workdir, timeout_sec=30
        )
        sol_code = (sol_res.stdout or "").strip() if sol_res.return_code == 0 else ""
        note_res = await sandbox.exec(
            f"cat {shlex.quote(note_path)} 2>/dev/null || true", cwd=workdir, timeout_sec=30
        )
        note = parse_terse_note((note_res.stdout or "").strip() or final_text)
    finally:
        await sandbox.stop()

    final_code = sol_code
    if (not final_code or final_code == start_code.strip()) and final_text:
        m = _FENCE_RE.search(final_text)
        if m:
            final_code = m.group(1).strip()

    return SandboxRunResult(
        code=final_code or start_code.strip(),
        note=note,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        turns=turns,
        stop_reason=stop_reason,
        elapsed_s=time.monotonic() - t0,
    )


async def _safe_mint_token(board: BoardEndpoint, agent_name: str) -> str:
    try:
        return board.mint_agent_token(agent_name)
    except Exception:  # noqa: BLE001 - keep sandbox running even if invite fails
        return ""


class PiAgentLLM(LLMInterface):
    """OpenEvolve `LLMInterface` running one multi-turn Pi agent in any `SandboxBackend`."""

    def __init__(
        self,
        *,
        model: str,
        program_filename: str = "solution.py",
        seed_code: str = "",
        sandbox_backend: SandboxKind = "local",
        sandbox_kwargs: dict[str, Any] | None = None,
        api_base: str = "",
        api_key: str = "EMPTY",
        sandbox_llm_base_url: str = "",
        verify_cmd: str = "",
        evaluator_source: str = "",
        max_tokens: int = 16384,
        max_turns: int = 8,
        output_budget: int = 0,
        command_timeout_s: float = 15.0,
        slot_timeout_s: float = 150.0,
        enable_thinking: bool | None = None,
        context_window: int = 32768,
        board: BoardEndpoint | None = None,
        sandbox_factory: Callable[[str], Any] | None = None,
        fallback_llm: LLMInterface | None = None,
    ) -> None:
        self.model = model
        self.program_filename = program_filename
        self.seed_code = seed_code
        self.sandbox_backend: SandboxKind = sandbox_backend
        self.sandbox_kwargs = dict(sandbox_kwargs or {})
        self.api_base = api_base
        self.api_key = api_key
        self.sandbox_llm_base_url = sandbox_llm_base_url
        self.verify_cmd = verify_cmd
        self.evaluator_source = evaluator_source
        self.max_tokens = int(max_tokens)
        self.max_turns = int(max_turns)
        self.output_budget = int(output_budget)
        self.command_timeout_s = float(command_timeout_s)
        self.slot_timeout_s = float(slot_timeout_s)
        self.enable_thinking = enable_thinking
        self.context_window = int(context_window)
        self.board = board
        self.sandbox_factory = sandbox_factory
        self._fallback_llm = fallback_llm
        self.last_usage: dict[str, int] | None = None
        self.last_used_fallback: bool = False
        self.fallback_calls: int = 0

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        sys_msg = str(kwargs.pop("system_message", "") or "")
        return await self.generate_with_context(
            system_message=sys_msg,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def generate_with_context(
        self, system_message: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> str:
        del kwargs
        user_text = "\n\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        combined = f"{system_message}\n\n{user_text}".strip()
        prep = prepare_sandbox_session(
            user_text=user_text,
            seed_code=self.seed_code,
            program_filename=self.program_filename,
            verify_cmd=self.verify_cmd,
            evaluator_source=self.evaluator_source,
            sandbox_backend=self.sandbox_backend,
            sandbox_kwargs=self.sandbox_kwargs,
            api_base=self.api_base,
            api_key=self.api_key,
            sandbox_llm_base_url=self.sandbox_llm_base_url,
            board=self.board,
        )
        prompt = build_agent_task_prompt(
            role_instruction=f"You are an autonomous coding agent evolving `{self.program_filename}`.",
            program_path=self.program_filename,
            oe_context=combined,
            max_turns=self.max_turns,
            verify_cmd=prep.effective_verify,
            has_live_board=prep.has_live_board,
            board_digest=prep.board_digest,
        )
        session_id = f"pi-{uuid.uuid4().hex[:10]}"
        res = await run_pi_sandbox_once(
            session_id=session_id,
            start_code=prep.start_code,
            task_prompt=prompt,
            model=self.model,
            program_filename=self.program_filename,
            sandbox_backend=self.sandbox_backend,
            sandbox_kwargs=self.sandbox_kwargs,
            llm_base_url=prep.llm_base_url,
            llm_api_key=prep.llm_api_key,
            verify_cmd=prep.effective_verify,
            evaluator_source=self.evaluator_source,
            board=self.board,
            agent_name=session_id,
            max_tokens=self.max_tokens,
            max_turns=self.max_turns,
            output_budget=self.output_budget,
            command_timeout_s=self.command_timeout_s,
            slot_timeout_s=self.slot_timeout_s,
            enable_thinking=self.enable_thinking,
            context_window=self.context_window,
            sandbox_factory=self.sandbox_factory,
        )
        lang = language_for_filename(self.program_filename)
        p_tok, c_tok = res.prompt_tokens, res.completion_tokens
        if res.code.strip() != prep.start_code.strip():
            self.last_used_fallback = False
            if self.board is not None and res.note and not prep.has_live_board:
                self.board.post_finding("pi", res.note)
            self.last_usage = {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            }
            return f"```{lang}\n{res.code}\n```"

        fallback = self._fallback_llm
        if fallback is None and prep.llm_base_url:
            fallback = VLLMOpenAILLM(
                model=self.model,
                api_base=prep.llm_base_url,
                api_key=prep.llm_api_key,
                max_tokens=self.max_tokens,
                enable_thinking=self.enable_thinking,
            )
        if fallback is not None:
            self.last_used_fallback = True
            self.fallback_calls += 1
            logger.warning(
                "PiAgentLLM session %s exited without edits (turns=%d, stop=%s); "
                "falling back to single-shot LLM (fallback_calls=%d)",
                session_id,
                res.turns,
                res.stop_reason,
                self.fallback_calls,
            )
            fb_msgs = [dict(m) for m in messages]
            hint = (
                f"\n\nNOTE: A sandboxed agent inspected `{self.program_filename}` without "
                f"committing changes. Produce a concrete, valid improvement in a single "
                f"fenced ```{lang}``` block."
            )
            if res.note:
                hint += f"\nAgent observations: {res.note}"
            if fb_msgs:
                fb_msgs[-1]["content"] = fb_msgs[-1].get("content", "") + hint
            else:
                fb_msgs = [{"role": "user", "content": hint.strip()}]
            fb_out = await fallback.generate_with_context(
                system_message=system_message, messages=fb_msgs
            )
            fb_usage = getattr(fallback, "last_usage", None) or {}
            p_tok += int(fb_usage.get("prompt_tokens", 0) or 0)
            c_tok += int(fb_usage.get("completion_tokens", 0) or 0)
            self.last_usage = {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            }
            return fb_out

        self.last_usage = {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        }
        return f"```{lang}\n{res.code}\n```"
