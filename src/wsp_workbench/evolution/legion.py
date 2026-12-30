"""1:1 entryway to upstream Legion (`legion.harbor.spec.Spec`) and OpenEvolve configs.

Adopts Legion's native `spec.yaml` schema directly instead of inventing a parallel
swarm config format. All `legion` imports are lazy so base installs stay lean.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import yaml

Tier = Literal["quick", "standard", "deep"]
LegionBackend = Literal["docker", "podman", "substrate"]

_TIER_PRESETS: dict[Tier, dict[str, Any]] = {
    "quick": {
        "count": 2,
        "until": "10m",
        "turn_timeout": "5m",
        "run_timeout_seconds": 900,
        "agent_max_turns": 15,
        "agent_output_tokens": 16384,
        "evolve_iterations": 10,
        "evolve_islands": 2,
        "evolve_parallel": 2,
    },
    "standard": {
        "count": 4,
        "until": "30m",
        "turn_timeout": "10m",
        "run_timeout_seconds": 2400,
        "agent_max_turns": 40,
        "agent_output_tokens": 49152,
        "evolve_iterations": 30,
        "evolve_islands": 3,
        "evolve_parallel": 4,
    },
    "deep": {
        "count": 4,
        "until": "2h",
        "turn_timeout": "20m",
        "run_timeout_seconds": 7800,
        "agent_max_turns": 80,
        "agent_output_tokens": 98304,
        "evolve_iterations": 100,
        "evolve_islands": 4,
        "evolve_parallel": 4,
    },
}


def _slug(text: str, fallback: str = "my-swarm") -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-")[:40]
    return s or fallback


def validate_legion_spec(spec_path: Path | str) -> dict[str, Any]:
    """Validate a 1:1 Legion `spec.yaml` via upstream `legion.harbor.spec.Spec.load`."""
    try:
        from legion.harbor.spec import Spec
    except ImportError as exc:
        raise ImportError(
            "Install 'wsp-workbench[legion]' to validate or run Legion specs."
        ) from exc

    path = Path(spec_path)
    spec = Spec.load(path)
    roles = list(spec.agents.roles.keys()) if getattr(spec.agents, "roles", None) else []
    agent_count = (
        sum(r.count for r in spec.agents.roles.values())
        if roles
        else int(getattr(spec.agents, "count", 1))
    )
    return {
        "name": spec.name,
        "model": spec.model,
        "backend": spec.environment.backend,
        "agent_count": agent_count,
        "roles": roles,
        "has_board": "message_board" in (spec.resources or {}),
        "limits": {
            "run_timeout_seconds": spec.limits.run_timeout_seconds,
            "agent_max_turns": spec.limits.agent_max_turns,
        },
        "path": str(path),
    }


def recommend_legion_spec(
    *,
    task: str,
    backend: LegionBackend = "docker",
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
    api_key_env: str = "OPENAI_API_KEY",
    tier: Tier = "standard",
    thinking: bool = False,
    task_repo: str = "HuggingFaceSwarms/smallmath",
    task_selector: str = "example-task",
) -> str:
    """Return a ready-to-edit 1:1 Legion `spec.yaml` tuned for `task` and `tier`."""
    preset = _TIER_PRESETS[tier]
    name = _slug(task, fallback="my-swarm")
    inference: dict[str, Any] = {
        "urls": base_url,
        "api_key_env": api_key_env,
        "reasoning_effort": "medium" if thinking else "off",
    }
    if tier == "deep":
        agents_block: dict[str, Any] = {
            "roles": {
                "architect": {"count": 1},
                "builder": {"count": 2},
                "reviewer": {"count": 1},
            }
        }
    else:
        agents_block = {"count": preset["count"]}

    task_block: dict[str, Any] = {
        "repo": task_repo,
        "selector": task_selector or "example-task",
    }

    doc: dict[str, Any] = {
        "name": name,
        "compute": {"kind": "local"},
        "harness": "pi",
        "model": model,
        "naming": "consecutive-id",
        "inference": inference,
        "task": task_block,
        "agents": agents_block,
        "resources": {
            "message_board": {
                "channels": ["general"],
                "wake": ["mention", "thread", "channel"],
                "rules": {
                    "max_len": 4000,
                    "min_post_gap": "5s",
                    "max_posts": 60,
                    "max_channels": 1,
                },
            }
        },
        "tools": ["message_board.post", "message_board.read", "message_board.wait"],
        "environment": {"backend": backend},
        "workers": {
            "agents_per_worker": preset["count"],
            "turn_timeout": preset["turn_timeout"],
        },
        "loop": {
            "prompt": (
                f"Goal: {task}. Read the board first, post a one-line plan, "
                "verify every claim with code, and stop when done."
            ),
            "every": "24h",
            "notices": True,
            "on": ["message_board.channel", "message_board.mention", "message_board.thread"],
            "while": {
                "until": preset["until"],
                "until_from": "first_turn",
                "quiet": "45s",
                "max_rounds": 100,
                "agent_output_tokens": preset["agent_output_tokens"],
            },
        },
        "limits": {
            "run_timeout_seconds": preset["run_timeout_seconds"],
            "agent_max_turns": preset["agent_max_turns"],
        },
    }
    header = (
        f"# Generated by wsp-workbench (1:1 Legion spec.yaml, tier={tier}, backend={backend}).\n"
        "# Run locally with: wsp swarm run <this-file>\n"
    )
    return header + yaml.safe_dump(doc, sort_keys=False)


def recommend_evolve_config(
    *,
    task: str,
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
    tier: Tier = "standard",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """Return a valid 1:1 upstream OpenEvolve `config.yaml` tuned for `task` and `tier`."""
    preset = _TIER_PRESETS[tier]
    doc: dict[str, Any] = {
        "max_iterations": preset["evolve_iterations"],
        "checkpoint_interval": max(1, min(10, preset["evolve_iterations"] // 2)),
        "diff_based_evolution": True,
        "max_code_length": 40000,
        "log_level": "INFO",
        "llm": {
            "api_base": base_url,
            "models": [{"name": model, "weight": 1.0}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": 120,
            "retries": 2,
            "retry_delay": 2,
        },
        "prompt": {
            "system_message": (
                f"You are an expert software engineer optimizing code for: {task}. "
                "Keep edits clean, correct, and fast."
            ),
            "include_artifacts": True,
            "num_top_programs": 3,
            "num_diverse_programs": 2,
        },
        "database": {
            "population_size": 40,
            "archive_size": 20,
            "num_islands": preset["evolve_islands"],
        },
        "evaluator": {
            "timeout": 60,
            "parallel_evaluations": preset["evolve_parallel"],
            "cascade_evaluation": False,
        },
    }
    header = (
        f"# Generated by wsp-workbench (1:1 upstream OpenEvolve config.yaml, tier={tier}).\n"
        "# Run with: wsp evolve initial_program.py evaluator.py -c <this-file>\n"
    )
    return header + yaml.safe_dump(doc, sort_keys=False)


def run_legion_spec(
    spec_path: Path | str,
    *,
    prompt: str | None = None,
    until: str = "idle",
    env_file: Path | None = None,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a Legion `spec.yaml` in the foreground via `legion.controller.localrun`."""
    validate_legion_spec(spec_path)
    cmd = [
        sys.executable,
        "-m",
        "legion.controller.localrun",
        str(spec_path),
        "--until",
        until,
    ]
    if prompt:
        cmd.extend(["--prompt", prompt])
    if env_file is not None:
        cmd.extend(["--env", str(env_file)])
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(cmd, check=False, text=True)


def read_legion_results(output_dir: Path | str) -> dict[str, Any]:
    """Read summary JSON files from a Legion output directory if present."""
    root = Path(output_dir)
    if not root.exists():
        return {"exists": False, "path": str(root)}
    summary: dict[str, Any] = {"exists": True, "path": str(root), "files": []}
    for name in ("summary.json", "result.json", "status.json"):
        p = root / name
        if p.exists():
            try:
                summary[name] = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    summary["files"] = sorted(str(p.relative_to(root)) for p in root.iterdir())[:30]
    return summary


def compile_swarm_to_legion_spec(
    swarm: Any,
    *,
    task: str,
    proxy_url: str,
    backend: LegionBackend = "docker",
    tier: Tier = "standard",
    api_key_env: str = "OPENAI_API_KEY",
    thinking: bool = False,
    task_repo: str = "HuggingFaceSwarms/smallmath",
    task_selector: str = "example-task",
    role_counts: dict[str, int] | None = None,
) -> str:
    """Compile a `wsp-swarm/v1` spec (`1..M` Ensembles) to a peer-only Legion `spec.yaml`.

    Preserves Legion's peer-only collaboration (zero `synthesizer` injected) and
    routes each role through the collision-free routes served by `wsp serve proxy`.
    """
    from wsp_workbench.serving.swarm import resolve_role_roster

    preset = _TIER_PRESETS[tier]
    roster = resolve_role_roster(swarm=swarm, role_counts=role_counts)
    effective_counts = roster.role_counts if roster.role_counts is not None else roster.role_counts_map
    roles_block: dict[str, dict[str, Any]] = {}
    for role_name, count in effective_counts.items():
        roles_block[role_name] = {
            "count": count,
            "model": roster.role_models[role_name],
        }
    first_route = next(iter(roster.role_models.values()))
    doc: dict[str, Any] = {
        "name": _slug(f"{swarm.name}-{task}", fallback=swarm.name),
        "compute": {"kind": "local"},
        "harness": "pi",
        "model": first_route,
        "naming": "consecutive-id",
        "inference": {
            "urls": proxy_url.rstrip("/"),
            "api_key_env": api_key_env,
            "reasoning_effort": "medium" if thinking else "off",
        },
        "task": {"repo": task_repo, "selector": task_selector or "example-task"},
        "agents": {"roles": roles_block},
        "resources": {
            "message_board": {
                "channels": ["general"],
                "wake": ["mention", "thread", "channel"],
                "rules": {
                    "max_len": 4000,
                    "min_post_gap": "5s",
                    "max_posts": 60,
                    "max_channels": 1,
                },
            }
        },
        "tools": ["message_board.post", "message_board.read", "message_board.wait"],
        "environment": {"backend": backend},
        "workers": {
            "agents_per_worker": max(1, roster.agent_count),
            "turn_timeout": preset["turn_timeout"],
        },
        "loop": {
            "prompt": (
                f"Goal: {task}. Read the board first, collaborate according to your role "
                "contract, verify every claim with code, and stop when done."
            ),
            "every": "24h",
            "notices": True,
            "on": ["message_board.channel", "message_board.mention", "message_board.thread"],
            "while": {
                "until": preset["until"],
                "until_from": "first_turn",
                "quiet": "45s",
                "max_rounds": 100,
                "agent_output_tokens": preset["agent_output_tokens"],
            },
        },
        "limits": {
            "run_timeout_seconds": preset["run_timeout_seconds"],
            "agent_max_turns": preset["agent_max_turns"],
        },
    }
    schema_label = (
        f"wsp-ensemble/v1 '{swarm.single_ensemble.name}' (sha256={swarm.single_ensemble.canonical_sha256()[:12]})"
        if swarm.is_single_ensemble
        else f"wsp-swarm/v1 '{swarm.name}' (sha256={swarm.canonical_sha256()[:12]})"
    )
    header = (
        f"# Compiled from {schema_label}.\n"
        "# Peer-only collaboration (no synthesizer injected).\n"
    )
    return header + yaml.safe_dump(doc, sort_keys=False)


def compile_ensemble_to_legion_spec(
    ensemble: Any,
    *,
    task: str,
    proxy_url: str,
    backend: LegionBackend = "docker",
    tier: Tier = "standard",
    api_key_env: str = "OPENAI_API_KEY",
    thinking: bool = False,
    task_repo: str = "HuggingFaceSwarms/smallmath",
    task_selector: str = "example-task",
    role_counts: dict[str, int] | None = None,
) -> str:
    """Compile a `wsp-ensemble/v1` squad manifest to a peer-only Legion `spec.yaml`.

    Wraps the Ensemble into a 1-Ensemble `SwarmSpec` per ADR-0006.
    """
    from wsp_workbench.serving.swarm import SwarmSpec

    return compile_swarm_to_legion_spec(
        SwarmSpec.from_ensemble(ensemble),
        task=task,
        proxy_url=proxy_url,
        backend=backend,
        tier=tier,
        api_key_env=api_key_env,
        thinking=thinking,
        task_repo=task_repo,
        task_selector=task_selector,
        role_counts=role_counts,
    )
