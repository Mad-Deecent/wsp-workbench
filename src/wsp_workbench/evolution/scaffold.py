"""Multi-cartridge evolution & Hugging Face Legion project scaffolder."""
from __future__ import annotations

import os
import pprint
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

import yaml

from wsp_workbench.weights.schema import RecipeSpec


def preflight_scaffold_paths(root: Path, names: Sequence[str], *, force: bool = False) -> None:
    """Fail closed before creating directories or writing any scaffold file.

    Uses ``exists() or is_symlink()`` so dangling symlinks are detected alongside
    existing regular files, and refuses to write into a symlinked target directory.
    """
    if root.is_symlink():
        raise FileExistsError(f"Refusing to scaffold into symlink directory: {root}")
    existing = [
        str(root / name)
        for name in names
        if (root / name).exists() or (root / name).is_symlink()
    ]
    if existing and not force:
        joined = ", ".join(existing)
        raise FileExistsError(
            f"Refusing to overwrite existing scaffold file(s): {joined}. "
            "Pass --force (or force=True) to overwrite."
        )


def write_scaffold_file(path: Path, text: str, *, force: bool = False) -> None:
    """Write ``text`` atomically as a regular file without mutating symlinks or hard links.

    - ``force=False`` uses ``O_CREAT | O_EXCL | O_NOFOLLOW`` so concurrent file creation
      fails closed with ``FileExistsError`` instead of truncating or following a link.
    - ``force=True`` writes to a fresh temp file in ``path.parent``, fsyncs, and replaces
      the directory entry atomically via ``os.replace`` so neither symlinks nor hard links
      can overwrite an external target.
    """
    payload = text.encode("utf-8")
    if not force:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o644)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        return

    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        with suppress(OSError):
            os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_name)
        raise


def scaffold_project(
    out_dir: Path | str,
    recipe: RecipeSpec,
    donor_bases: Mapping[str, str] | None = None,
    vllm_url: str = "http://localhost:8000/v1",
    *,
    force: bool = False,
) -> Path:
    """Write a 1:1 OpenEvolve + Legion multi-cartridge starter workspace.

    Preflights every destination file (including dangling symlinks) before creating
    directories or writing any file, and never follows destination symlinks even when
    ``force=True``.
    """
    root = Path(out_dir)
    target_names = (
        "base_recipe.yaml",
        "initial_program.py",
        "evaluator.py",
        "config.yaml",
        "rerank_mirage_filter.py",
        "legion_multi_cartridge.yaml",
    )
    preflight_scaffold_paths(root, target_names, force=force)

    root.mkdir(parents=True, exist_ok=True)
    recipe_yaml = yaml.safe_dump(recipe.model_dump(mode="json", exclude_none=True), sort_keys=False)
    write_scaffold_file(root / "base_recipe.yaml", recipe_yaml, force=force)

    bases_map = dict(donor_bases) if donor_bases else {d.name: f"./work/bases/{d.name}_r64" for d in recipe.donors}
    bases_py = pprint.pformat(bases_map, sort_dicts=False, width=100)
    donors_py = pprint.pformat(
        [
            {
                "name": d.name,
                "model_id": d.model_id,
                "weight": d.weight,
                "band_weights": d.band_weights,
                "layer_profile": d.layer_profile.model_dump(mode="json")
                if hasattr(d.layer_profile, "model_dump")
                else d.layer_profile,
                "module_weights": d.module_weights,
            }
            for d in recipe.donors
        ],
        sort_dicts=False,
        width=100,
    )

    write_scaffold_file(
        root / "initial_program.py",
        f'''"""Seed WSP cartridge recipe for EvoSwarm / OpenEvolve."""
from __future__ import annotations

import json

BASE_MODEL_ID = {recipe.base_model.model_id!r}
NUM_LAYERS = {recipe.base_model.num_layers}
DONOR_BASES = {bases_py}


# EVOLVE-BLOCK-START
def build_recipe() -> dict:
    return {{
        "schema_version": "wsp-recipe/v1",
        "slug": "{recipe.slug}-evolved",
        "title": "Evolved WSP Cartridge",
        "description": "Candidate mutated by EvoSwarm / OpenEvolve.",
        "base_model": {{"model_id": BASE_MODEL_ID, "num_layers": NUM_LAYERS}},
        "max_rank": {recipe.max_rank},
        "global_alpha": {recipe.global_alpha},
        "lora_dtype": "auto",
        "donors": {donors_py},
    }}
# EVOLVE-BLOCK-END


if __name__ == "__main__":
    print(json.dumps(build_recipe(), indent=2))
''',
        force=force,
    )

    write_scaffold_file(
        root / "evaluator.py",
        f'''"""EvoSwarm / OpenEvolve evaluator template (solved-only token bonus + guardrail cliffs).

Set DEV_SUITE_JSONL to your task JSONL. Never point this evaluator at your locked holdout!
"""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import tempfile
from pathlib import Path

from wsp_workbench.serving.backends import VLLMHotSwapBackend
from wsp_workbench.weights.core import compile_delta
from wsp_workbench.weights.exporters import get_exporter
from wsp_workbench.weights.schema import RecipeSpec
from wsp_workbench.weights.scoring import format_user_content, score_any_item

VLLM_URL = os.environ.get("VLLM_BASE_URL", {vllm_url!r})
BASE_MODEL = os.environ.get("VLLM_SERVED_MODEL", {recipe.base_model.model_id!r})
DEV_SUITE = Path(os.environ.get("WSP_DEV_SUITE", "./dev_suite.jsonl"))


def _load_candidate(program_path: str) -> tuple[RecipeSpec, dict[str, str]]:
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    recipe = RecipeSpec.model_validate(mod.build_recipe())
    return recipe, dict(mod.DONOR_BASES)


def evaluate(program_path: str) -> dict:
    recipe, donor_bases = _load_candidate(program_path)
    if not DEV_SUITE.exists():
        return {{"combined_score": 0.0, "error": f"Set WSP_DEV_SUITE (missing {{DEV_SUITE}})"}}

    items = [json.loads(line) for line in DEV_SUITE.read_text(encoding="utf-8").splitlines() if line.strip()]
    backend = VLLMHotSwapBackend(base_url=VLLM_URL, base_model=BASE_MODEL)
    with tempfile.TemporaryDirectory() as tmp:
        delta = compile_delta(recipe, donor_bases, device="auto")
        lora_dir = get_exporter("peft").export(delta, Path(tmp) / recipe.slug)
        backend.load_cartridge(recipe.slug, lora_dir)

        stem_hits, ood_hits, solved_toks = [], [], []
        for item in items:
            out = backend.generate(format_user_content(item), cartridge=recipe.slug, temperature=0.0, max_tokens=4096)
            sc = score_any_item(item, out["text"])
            if item.get("source") in ("MATH-500", "UGPhysics-QM", "GPQA-Diamond"):
                stem_hits.append(1.0 if sc["passed"] else 0.0)
                if sc["passed"]:
                    solved_toks.append(out["completion_tokens"])
            else:
                ood_hits.append(1.0 if sc["passed"] else 0.0)

    stem_acc = sum(stem_hits) / max(len(stem_hits), 1)
    ood_acc = sum(ood_hits) / max(len(ood_hits), 1)
    med_tok = float(statistics.median(solved_toks)) if solved_toks else 4096.0
    tok_bonus = max(0.0, (3000.0 - med_tok) / 3000.0)
    combined = 0.70 * stem_acc + 0.22 * ood_acc + 0.08 * tok_bonus
    return {{
        "combined_score": round(combined, 6),
        "stem_acc": round(stem_acc, 4),
        "ood_acc": round(ood_acc, 4),
        "solved_stem_med_tokens": med_tok,
    }}
''',
        force=force,
    )

    oe_cfg = {
        "max_iterations": 20,
        "checkpoint_interval": 5,
        "llm": {
            "api_base": vllm_url,
            "api_key": "none",
            "timeout": 240,
            "models": [{"name": recipe.base_model.model_id, "weight": 1.0, "temperature": 0.7}],
        },
        "evaluator": {"timeout": 600, "parallel_evaluations": 1},
        "diff_based_evolution": True,
    }
    write_scaffold_file(root / "config.yaml", yaml.safe_dump(oe_cfg, sort_keys=False), force=force)

    write_scaffold_file(
        root / "rerank_mirage_filter.py",
        '''"""Stage-2 T=0.6 k=4 mirage filter: rerank top-3 greedy candidates before touching holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wsp_workbench.weights.scoring import paired_problem_permutation_test


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare greedy vs sampled T=0.6 k=4 JSONL candidate logs.")
    ap.add_argument("--seed-jsonl", required=True)
    ap.add_argument("--candidate-jsonl", required=True)
    ap.add_argument("--n-perm", type=int, default=20000)
    args = ap.parse_args()

    s_rows = [json.loads(line) for line in Path(args.seed_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    c_rows = [json.loads(line) for line in Path(args.candidate_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    res = paired_problem_permutation_test(s_rows, c_rows, n_perm=args.n_perm)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
''',
        force=force,
    )

    legion_spec = {
        "name": "wsp-multi-cartridge-swarm",
        "compute": {"kind": "local"},
        "harness": "pi",
        "model": "cartridge-solver",
        "naming": "consecutive-id",
        "inference": {"urls": vllm_url, "reasoning_effort": "off"},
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
            "prompt": (
                "Collaborate on #general: planner breaks down the task, solvers run independent attempts, "
                "and verifier checks every result with code/tests before stopping."
            ),
            "every": "24h",
            "notices": True,
            "on": ["message_board.channel", "message_board.mention", "message_board.thread"],
            "while": {"until": "20m", "until_from": "first_turn", "quiet": "45s", "max_rounds": 50},
        },
        "limits": {"run_timeout_seconds": 1500, "agent_max_turns": 30},
    }
    write_scaffold_file(
        root / "legion_multi_cartridge.yaml",
        "# 1:1 Hugging Face Legion spec.yaml mapping 3 roles to hot-swapped WSP LoRA cartridges\n"
        "# on ONE shared vLLM --enable-lora base model.\n"
        "# Validate: wsp swarm validate legion_multi_cartridge.yaml\n"
        "# Run:      wsp swarm run legion_multi_cartridge.yaml\n"
        + yaml.safe_dump(legion_spec, sort_keys=False),
        force=force,
    )
    return root
