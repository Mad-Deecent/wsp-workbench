"""Boundary checks for the bare core wheel (zero torch, zero numpy, zero openevolve)."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


def test_core_modules_import_without_heavy_extras() -> None:
    """Core modules must import cleanly without optional heavy dependencies."""
    modules = (
        "wsp_workbench",
        "wsp_workbench.telemetry",
        "wsp_workbench.wire_usage",
        "wsp_workbench.weights.schema",
        "wsp_workbench.weights.catalog",
        "wsp_workbench.weights.arch",
        "wsp_workbench.serving.cartridge_id",
        "wsp_workbench.serving.backends",
        "wsp_workbench.serving.admin_client",
        "wsp_workbench.serving.proxy",
        "wsp_workbench.serving.steward",
        "wsp_workbench.serving.swarm",
        "wsp_workbench.evolution.auth_proxy",
        "wsp_workbench.evolution.board",
        "wsp_workbench.evolution.legion",
        "wsp_workbench.evolution.mcp",
        "wsp_workbench.evolution.scaffold",
        "wsp_workbench.evolution.session",
        "wsp_workbench.runtime.sandboxes",
    )
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None

    # Default TelemetryWatcher must work in bare core wheel without numpy/[drift].
    from wsp_workbench.serving.steward import TelemetryWatcher

    watcher = TelemetryWatcher()
    assert watcher.gmm is None
    drift_ev, gmm_res, decision = watcher.ingest_event(
        {"gen_ai.request.model": "role/coding", "gen_ai.usage.output_tokens": 100}
    )
    assert drift_ev.triggered is False
    assert gmm_res.ready is False
    assert gmm_res.is_outlier is False
    assert decision is None


def test_core_cli_help_commands_succeed() -> None:
    """Unified `wsp` CLI and every subcommand group help must succeed in core."""
    commands = (
        ["--help"],
        ["weights", "--help"],
        ["serve", "--help"],
        ["evolve", "--help"],
        ["scaffold", "--help"],
        ["swarm", "--help"],
        ["sandbox", "--help"],
        ["check-parity", "--help"],
        ["mcp", "--help"],
    )
    for args in commands:
        proc = subprocess.run(
            [sys.executable, "-m", "wsp_workbench.cli", *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"wsp {' '.join(args)} failed: {proc.stderr}"


def test_bundled_recipes_discoverable_and_valid() -> None:
    """Bundled recipes must resolve whether running from a wheel or repo checkout."""
    from wsp_workbench.weights.catalog import list_catalog_recipes, validate_recipe_bundle

    entries = list_catalog_recipes()
    slugs = {e.slug for e in entries}
    assert "r1-distill-qwen-1.5b/oe-tapered-safe-r16" in slugs
    assert "qwen2.5-1.5b/simplerl-band0-4" in slugs
    assert "r1-distill-qwen-1.5b/balanced-seed-r4" in slugs

    spec, sc, failures = validate_recipe_bundle(
        "r1-distill-qwen-1.5b/oe-tapered-safe-r16",
        require_scorecard_gates=True,
    )
    assert spec.slug == "r1-distill-qwen-1.5b/oe-tapered-safe-r16"
    assert sc is not None
    assert failures == []


def test_generated_scaffold_uses_unified_package_only(tmp_path: Path) -> None:
    """Scaffolded files, Legion specs, and evolve configs must use unified wsp commands only."""
    import re

    from wsp_workbench.evolution.legion import recommend_evolve_config, recommend_legion_spec
    from wsp_workbench.evolution.scaffold import scaffold_project
    from wsp_workbench.weights.catalog import resolve_recipe_ref

    retired_re = re.compile(
        r"wsp_evolve|wsp-evolve\[|\bwsp build\b|\bevoswarm (?:evolve|swarm|sandbox|mcp)\b"
    )

    entry = resolve_recipe_ref("r1-distill-qwen-1.5b/oe-tapered-safe-r16")
    out_dir = scaffold_project(tmp_path / "proj", entry.recipe)
    for p in out_dir.iterdir():
        if p.suffix in {".py", ".yaml", ".yml"}:
            text = p.read_text(encoding="utf-8")
            assert not retired_re.search(text), f"Retired ref in {p.name}: {text}"
            assert "evoswarm" not in text, f"Legacy evoswarm ref in {p.name}"
            assert "wsp_workbench" in text or p.name in {
                "base_recipe.yaml",
                "config.yaml",
                "initial_program.py",
                "legion_multi_cartridge.yaml",
            }

    legion_yaml = recommend_legion_spec(task="solve math", backend="docker", tier="quick")
    assert not retired_re.search(legion_yaml)
    assert "wsp swarm run" in legion_yaml

    evolve_yaml = recommend_evolve_config(task="optimize loop", tier="quick")
    assert not retired_re.search(evolve_yaml)
    assert "wsp evolve " in evolve_yaml


def test_missing_optional_extras_raise_actionable_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify missing [drift], [compile], and [evolve] raise clear actionable ImportError."""
    from wsp_workbench.serving import proxy as serving_proxy
    from wsp_workbench.serving import steward as serving_steward

    if importlib.util.find_spec("numpy") is None:
        with pytest.raises(ImportError, match=r"wsp-workbench\[drift\]"):
            serving_steward.GMMOutlierDetector()

    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ImportError, match=r"wsp-workbench\[compile\]"):
            serving_proxy._require_compile()
        with pytest.raises(ImportError, match=r"wsp-workbench\[compile\]"):
            serving_steward._require_compile()

    if importlib.util.find_spec("openevolve") is None:
        with pytest.raises(ImportError, match=r"wsp-workbench\[evolve\]"):
            importlib.import_module("wsp_workbench.evolution.runner")
