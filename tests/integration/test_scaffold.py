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


def test_scaffold_preflights_existing_files_without_partial_writes(tmp_path: Path) -> None:
    """Existing evaluator.py must remain untouched and no sibling files written without force."""
    import pytest
    from typer.testing import CliRunner

    from wsp_workbench.cli import app

    recipe = RecipeSpec.model_validate(
        {
            "schema_version": "wsp-recipe/v1",
            "slug": "test/preflight",
            "title": "Preflight Test",
            "description": "Ensure scaffold refuses to clobber existing files.",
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
                    "module_weights": {"attn": 1.0, "mlp": 1.0},
                }
            ],
        }
    )

    proj = tmp_path / "existing-proj"
    proj.mkdir()
    eval_py = proj / "evaluator.py"
    sentinel = "# DO NOT OVERWRITE\ndef evaluate(path): return {'combined_score': 1.0}\n"
    eval_py.write_text(sentinel, encoding="utf-8")

    # Direct API call fails closed before writing any sibling file.
    with pytest.raises(FileExistsError, match="evaluator.py"):
        scaffold_project(proj, recipe)
    assert eval_py.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in proj.iterdir()) == ["evaluator.py"]

    # CLI recipe scaffold also refuses without --force and leaves directory untouched.
    runner = CliRunner()
    res_fail = runner.invoke(
        app,
        ["scaffold", str(proj), "--recipe", "r1-distill-qwen-1.5b/oe-tapered-safe-r16"],
    )
    assert res_fail.exit_code != 0
    assert "evaluator.py" in res_fail.output
    assert "--force" in res_fail.output
    assert eval_py.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in proj.iterdir()) == ["evaluator.py"]

    # Template scaffold also refuses without --force and leaves directory untouched.
    res_tpl_fail = runner.invoke(
        app,
        ["scaffold", str(proj), "--template", "evolve-quickstart"],
    )
    assert res_tpl_fail.exit_code != 0
    assert eval_py.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in proj.iterdir()) == ["evaluator.py"]

    # Passing --force succeeds and overwrites cleanly.
    res_ok = runner.invoke(
        app,
        ["scaffold", str(proj), "--recipe", "r1-distill-qwen-1.5b/oe-tapered-safe-r16", "--force"],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert eval_py.read_text(encoding="utf-8") != sentinel
    assert "wsp_workbench" in eval_py.read_text(encoding="utf-8")
    assert (proj / "base_recipe.yaml").is_file()


def _minimal_recipe() -> RecipeSpec:
    return RecipeSpec.model_validate(
        {
            "schema_version": "wsp-recipe/v1",
            "slug": "test/symlink-safety",
            "title": "Symlink Safety Test",
            "description": "Ensure scaffold never follows destination symlinks.",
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
                    "module_weights": {"attn": 1.0, "mlp": 1.0},
                }
            ],
        }
    )


def test_scaffold_blocks_dangling_symlink_without_force(tmp_path: Path) -> None:
    """Dangling symlink evaluator.py -> initial_program.py must fail closed without --force."""
    import pytest
    from typer.testing import CliRunner

    from wsp_workbench.cli import app

    proj = tmp_path / "dangling-proj"
    proj.mkdir()
    eval_py = proj / "evaluator.py"
    eval_py.symlink_to("initial_program.py")
    assert not eval_py.exists()
    assert eval_py.is_symlink()

    with pytest.raises(FileExistsError, match="evaluator.py"):
        scaffold_project(proj, _minimal_recipe())
    assert eval_py.is_symlink()
    assert not (proj / "initial_program.py").exists()

    runner = CliRunner()
    res_recipe = runner.invoke(
        app,
        ["scaffold", str(proj), "--recipe", "r1-distill-qwen-1.5b/oe-tapered-safe-r16"],
    )
    assert res_recipe.exit_code != 0
    assert eval_py.is_symlink()
    assert not (proj / "initial_program.py").exists()

    res_tpl = runner.invoke(
        app,
        ["scaffold", str(proj), "--template", "evolve-quickstart"],
    )
    assert res_tpl.exit_code != 0
    assert eval_py.is_symlink()
    assert not (proj / "initial_program.py").exists()


def test_scaffold_force_replaces_dangling_symlink_safely(tmp_path: Path) -> None:
    """With --force, dangling symlink is replaced with a regular file; initial_program.py stays intact."""
    proj = tmp_path / "dangling-force"
    proj.mkdir()
    eval_py = proj / "evaluator.py"
    eval_py.symlink_to("initial_program.py")

    scaffold_project(proj, _minimal_recipe(), force=True)
    assert not eval_py.is_symlink()
    assert eval_py.is_file()
    init_py = proj / "initial_program.py"
    assert not init_py.is_symlink()
    assert init_py.is_file()
    assert "def build_recipe()" in init_py.read_text(encoding="utf-8")
    assert "def evaluate(" in eval_py.read_text(encoding="utf-8")


def test_scaffold_force_does_not_overwrite_external_symlink_target(tmp_path: Path) -> None:
    """Even with --force, writing through a symlink to an external file must never mutate the target."""
    from typer.testing import CliRunner

    from wsp_workbench.cli import app

    external = tmp_path / "external_sentinel.py"
    sentinel = "# EXTERNAL SENTINEL - MUST NEVER CHANGE\n"
    external.write_text(sentinel, encoding="utf-8")

    # Recipe scaffold path
    recipe_proj = tmp_path / "recipe-ext-link"
    recipe_proj.mkdir()
    link_r = recipe_proj / "evaluator.py"
    link_r.symlink_to(external)
    scaffold_project(recipe_proj, _minimal_recipe(), force=True)
    assert not link_r.is_symlink()
    assert link_r.is_file()
    assert external.read_text(encoding="utf-8") == sentinel

    # Template scaffold path via CLI
    tpl_proj = tmp_path / "tpl-ext-link"
    tpl_proj.mkdir()
    link_t = tpl_proj / "evaluator.py"
    link_t.symlink_to(external)
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["scaffold", str(tpl_proj), "--template", "evolve-quickstart", "--force"],
    )
    assert res.exit_code == 0, res.output
    assert not link_t.is_symlink()
    assert link_t.is_file()
    assert external.read_text(encoding="utf-8") == sentinel

    # Symlinked destination directory pointing at a real directory is refused even with --force.
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir()
    real_sentinel = real_dir / "keep.txt"
    real_sentinel.write_text("KEEP", encoding="utf-8")
    dir_link = tmp_path / "symlink-dir"
    dir_link.symlink_to(real_dir)
    res_dir = runner.invoke(
        app,
        ["scaffold", str(dir_link), "--template", "evolve-quickstart", "--force"],
    )
    assert res_dir.exit_code != 0
    assert "symlink directory" in res_dir.output.lower()
    assert sorted(p.name for p in real_dir.iterdir()) == ["keep.txt"]
    assert real_sentinel.read_text(encoding="utf-8") == "KEEP"


def test_scaffold_force_does_not_overwrite_hard_link_target(tmp_path: Path) -> None:
    """With --force, atomic os.replace must break hard links without mutating the external inode."""
    import os

    external = tmp_path / "external_hardlink.py"
    sentinel = "# EXTERNAL HARDLINK SENTINEL\n"
    external.write_text(sentinel, encoding="utf-8")

    proj = tmp_path / "hardlink-proj"
    proj.mkdir()
    eval_py = proj / "evaluator.py"
    os.link(external, eval_py)
    assert os.stat(external).st_ino == os.stat(eval_py).st_ino

    scaffold_project(proj, _minimal_recipe(), force=True)
    assert os.stat(external).st_ino != os.stat(eval_py).st_ino
    assert external.read_text(encoding="utf-8") == sentinel
    assert "def evaluate(" in eval_py.read_text(encoding="utf-8")


def test_write_scaffold_file_no_force_uses_o_excl(tmp_path: Path) -> None:
    """write_scaffold_file(..., force=False) must fail atomically if target already exists."""
    import pytest

    from wsp_workbench.evolution.scaffold import write_scaffold_file

    target = tmp_path / "race.py"
    target.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_scaffold_file(target, "overwrite", force=False)
    assert target.read_text(encoding="utf-8") == "original"

    dangling = tmp_path / "dangling.py"
    dangling.symlink_to(tmp_path / "missing.py")
    with pytest.raises(FileExistsError):
        write_scaffold_file(dangling, "overwrite", force=False)
    assert dangling.is_symlink()
    assert not (tmp_path / "missing.py").exists()


def test_write_scaffold_file_preserves_caller_umask(tmp_path: Path) -> None:
    """Both force=False and force=True must respect the caller's umask (e.g. 0o077 -> 0o600)."""
    import os
    import stat

    from wsp_workbench.evolution.scaffold import write_scaffold_file

    old_umask = os.umask(0o077)
    try:
        p_create = tmp_path / "created.py"
        write_scaffold_file(p_create, "hello", force=False)
        assert stat.S_IMODE(p_create.stat().st_mode) == 0o600

        p_force = tmp_path / "forced.py"
        write_scaffold_file(p_force, "world", force=True)
        assert stat.S_IMODE(p_force.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)


def test_open_scaffold_dir_pins_dir_fd_against_directory_swap(tmp_path: Path) -> None:
    """Swapping dest with a symlink after opening dir_fd must never redirect writes."""
    import os

    from wsp_workbench.evolution.scaffold import (
        open_scaffold_dir,
        preflight_scaffold_paths,
        write_scaffold_file,
    )

    dest = tmp_path / "dest"
    dest_real = tmp_path / "dest-real"
    evil_dir = tmp_path / "evil-dir"
    evil_dir.mkdir()

    with open_scaffold_dir(dest) as dir_fd:
        preflight_scaffold_paths(dest, ["evaluator.py"], force=False, dir_fd=dir_fd)
        # Swap dest for a symlink pointing at evil_dir after preflight.
        os.rename(dest, dest_real)
        dest.symlink_to(evil_dir)
        write_scaffold_file(dest / "evaluator.py", "# pinned\n", force=False, dir_fd=dir_fd)

    assert (dest_real / "evaluator.py").read_text(encoding="utf-8") == "# pinned\n"
    assert list(evil_dir.iterdir()) == []




