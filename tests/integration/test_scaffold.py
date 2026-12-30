"""Scaffold contract test: execute generated recipe workspace."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from wsp_workbench.evolution.scaffold import scaffold_project
from wsp_workbench.weights.schema import RecipeSpec


def test_scaffold_executes_with_nullable_layer_profile(tmp_path: Path) -> None:
    """Ensure generated initial_program.py emits valid Python literals (None, not JSON null)."""
    recipe = RecipeSpec.model_validate(
        {
            "schema_version": "wsp-recipe/v1",
            "slug": "test/nullable-profile",
            "title": "Nullable Layer Profile Test",
            "description": "Regression test for JSON null -> Python NameError.",
            "base_model": {"model_id": "Qwen/Qwen3-8B", "arch": "qwen3", "num_layers": 36},
            "max_rank": 16,
            "global_alpha": 1.0,
            "lora_dtype": "fp16",
            "donors": [
                {
                    "name": "donor-a",
                    "model_id": "org/donor-a",
                    "weight": 1.0,
                    "band_weights": {"0:16": 1.0},
                    "layer_profile": {"kind": "linear", "start": 0.5, "end": 1.0},
                    "module_weights": {"attn": 1.0, "mlp": 1.0},
                }
            ],
        }
    )

    out_dir = scaffold_project(tmp_path / "proj", recipe)
    init_py = out_dir / "initial_program.py"
    eval_py = out_dir / "evaluator.py"
    legion_yaml = out_dir / "legion_multi_cartridge.yaml"

    src = init_py.read_text(encoding="utf-8")
    assert ": null" not in src and ": true" not in src and ": false" not in src, (
        "Generated Python must emit Python literals (None/True/False), not raw JSON"
    )
    assert "wsp_workbench" in eval_py.read_text(encoding="utf-8")
    assert "wsp_evolve" not in eval_py.read_text(encoding="utf-8")
    assert "evoswarm" not in eval_py.read_text(encoding="utf-8")
    assert "wsp swarm validate" in legion_yaml.read_text(encoding="utf-8")

    # Execute in a fresh isolated subprocess (`python -I -B`) with no sys.modules leaks.
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(init_py)],
        cwd=str(out_dir),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(proc.stdout)
    round_tripped = RecipeSpec.model_validate(payload)
    assert round_tripped.slug == "test/nullable-profile-evolved"
    assert len(round_tripped.donors) == 1
    assert Path(out_dir / "base_recipe.yaml").is_file()
