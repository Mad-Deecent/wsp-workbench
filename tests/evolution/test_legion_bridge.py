"""Tests validating 1:1 Legion `spec.yaml` and OpenEvolve `config.yaml` generation."""

from __future__ import annotations

from pathlib import Path

import pytest
from openevolve.config import Config as OpenEvolveConfig

from wsp_workbench.evolution.legion import (
    recommend_evolve_config,
    recommend_legion_spec,
    validate_legion_spec,
)


def test_recommend_evolve_config_loads_in_upstream_openevolve(tmp_path: Path) -> None:
    for tier in ("quick", "standard", "deep"):
        text = recommend_evolve_config(task="optimize sorting", tier=tier)  # type: ignore[arg-type]
        cfg_file = tmp_path / f"oe-{tier}.yaml"
        cfg_file.write_text(text, encoding="utf-8")
        oe = OpenEvolveConfig.from_yaml(cfg_file)
        assert oe.max_iterations > 0
        assert len(oe.llm.models) == 1


def test_recommend_legion_spec_and_example_load_in_upstream_legion(tmp_path: Path) -> None:
    pytest.importorskip("legion")
    for tier in ("quick", "standard", "deep"):
        text = recommend_legion_spec(task="solve math problems", backend="docker", tier=tier)  # type: ignore[arg-type]
        spec_file = tmp_path / f"legion-{tier}.yaml"
        spec_file.write_text(text, encoding="utf-8")
        info = validate_legion_spec(spec_file)
        assert info["backend"] == "docker"
        assert info["has_board"] is True
        assert info["agent_count"] >= 2

    starter = Path(__file__).resolve().parents[2] / "examples" / "legion-starter" / "spec.yaml"
    info = validate_legion_spec(starter)
    assert info["name"] == "starter-team"
    assert info["roles"] == ["planner", "solver"]
    assert info["agent_count"] == 3


def test_wsp_evolve_multi_cartridge_spec_loads_in_upstream_legion(tmp_path: Path) -> None:
    pytest.importorskip("legion")
    import yaml

    spec = {
        "name": "wsp-multi-cartridge-swarm",
        "compute": {"kind": "local"},
        "harness": "pi",
        "model": "cartridge-solver",
        "naming": "consecutive-id",
        "inference": {"urls": "http://localhost:8000/v1", "reasoning_effort": "off"},
        "task": {"repo": "HuggingFaceSwarms/smallmath", "selector": "example-task"},
        "agents": {
            "roles": {
                "planner": {"count": 1, "model": "cartridge-planner"},
                "solver": {"count": 2, "model": "cartridge-solver"},
                "verifier": {"count": 1, "model": "cartridge-verifier"},
            }
        },
        "resources": {
            "message_board": {
                "channels": ["general"],
                "wake": ["mention", "thread", "channel"],
                "rules": {"max_len": 4000, "min_post_gap": "5s", "max_posts": 40, "max_channels": 1},
            }
        },
        "tools": ["message_board.post", "message_board.read", "message_board.wait"],
        "environment": {"backend": "docker"},
        "workers": {"agents_per_worker": 4, "turn_timeout": "10m"},
        "loop": {
            "prompt": "Collaborate on #general.",
            "every": "24h",
            "notices": True,
            "on": ["message_board.channel", "message_board.mention", "message_board.thread"],
            "while": {"until": "20m", "until_from": "first_turn", "quiet": "45s", "max_rounds": 50},
        },
        "limits": {"run_timeout_seconds": 1500, "agent_max_turns": 30},
    }
    spec_file = tmp_path / "legion_multi_cartridge.yaml"
    spec_file.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    info = validate_legion_spec(spec_file)
    assert info["roles"] == ["planner", "solver", "verifier"]
    assert info["agent_count"] == 4
    assert info["has_board"] is True
