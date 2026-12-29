#!/usr/bin/env python3
"""M3 Option-2 Harness: Qualification Pilot & Fixed N=3 Latin-Square 3-Arm Campaign.

Strictly zero task modification:
  - Evaluates candidates inside zero-egress `py-eval-v1` gVisor actors using a
    fresh isolated `python -I -B` subprocess and unmodified upstream `evaluator.py`.
  - Zero-regex native tool calling (`submit_python_program(hypothesis, code)`).
  - AST-normalized no-op/duplicate rejection (`normalized_py_sha256`).
  - Three-arm causal design (sequential on 1x GPU slice, exact trigger parity):
      * Arm A (`static`)          — frozen adapters, fail-closed `StaticArmSwapError`,
                                    shadow telemetry watcher & `#telemetry` alerts.
      * Arm B (`evolving`)        — fixed-cadence telemetry-guided bounded Level A
                                    mutations over 3 GREEN Qwen3-8B SVD bases + sealed
                                    24-task Python/NumPy canary gate.
      * Arm C (`random_mutation`) — IDENTICAL fixed-cadence schedule, 3-basis catalog,
                                    bounds, canary gate, and `BudgetLedger` overhead
                                    charging, with telemetry-blind random proposer.
  - Worker pause barrier during every Level A compile/upload/swap/canary/rollback
    guarantees 0 dropped turns and exact adapter attribution.

Zero hard-coded internal paths/hostnames in outputs or public artifacts.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_SRC = SCRIPT_DIR.parent.parent / "src"
for _p in (str(SCRIPT_DIR), str(REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m3_harness import (  # noqa: E402
    THREE_ARM_LATIN_SQUARE,
    BudgetLedger,
    append_jsonl,
    atomic_write_json,
    call_openai_chat,
    compute_incumbent_curve_metrics,
    extract_tool_args,
    make_arm_swap_guard,
    propose_random_bounded_mutation,
)
from py_canary_bank import (  # noqa: E402
    CANARY_MAX_TOKENS,
    CANARY_SYSTEM_PROMPT,
    CANARY_TOOL,
    CanaryPanelOutcome,
    CanaryTaskScore,
    IncumbentCanaryCache,
    evaluate_canary_promotion,
    get_panel_tasks,
    grade_canary_batch_in_substrate,
)

BASE_MODEL_ID = "Qwen/Qwen3-8B"
STARTING_CODING_URI = "hf://btdeviant/qwen3-8b-wsp-gguk2on-math-r16"
STARTING_ORCH_URI = "hf://btdeviant/qwen3-8b-wsp-nemotron-orch-r16"
BASES_DIR = Path(os.environ.get("WSP_BASES_DIR", str(SCRIPT_DIR / "bases")))
BOARD_TELEMETRY_URL = os.environ.get("WSP_TELEMETRY_BOARD_URL", "")
VLLM_MODELS_URL = os.environ.get("WSP_VLLM_MODELS_URL", "http://127.0.0.1:8000/v1/models")
QUAL_SEEDS: tuple[int, ...] = (901, 902, 903)

TASK_SPECS: dict[str, dict[str, Any]] = {
    "circle_packing": {
        "rel_dir": "circle_packing",
        "entrypoint": "run_packing() -> (centers (26,2), radii (26,), sum_radii)",
        "goal": "Place 26 non-overlapping circles strictly inside the unit square [0, 1]^2 maximizing sum(radii). `combined_score = sum_radii / 2.635` (higher is better; alphaevolve ref = 1.0).",
        "constraints": (
            "1. Keep `run_packing()` calling `construct_packing()` returning `(centers, radii, sum_radii)`.\n"
            "2. `centers.shape == (26, 2)`, `radii.shape == (26,)`, all finite, `radii >= 0`.\n"
            "3. Every circle inside `[0, 1]^2` (`x - r >= -1e-6`, `x + r <= 1+1e-6`, same for `y`).\n"
            "4. Pairwise distance `>= r_i + r_j - 1e-6`. Keep runtime well under 15 seconds (deterministic seed)."
        ),
    },
    "circle_packing_rect": {
        "rel_dir": "alphaevolve_math_problems/circle_packing_rect",
        "entrypoint": "circle_packing21() -> np.ndarray of shape (21, 3) with rows (x, y, r)",
        "goal": "Place 21 non-overlapping circles inside a rectangle of perimeter 4 (`width + height <= 2.0`) maximizing `sum(radii)`. `combined_score = sum_radii / 2.3658321334167627` (higher is better).",
        "constraints": (
            "1. Define `circle_packing21() -> np.ndarray` returning shape `(21, 3)` with `(x, y, r)` rows.\n"
            "2. All finite, `r >= 0`, pairwise distance `>= r_i + r_j - 1e-6`.\n"
            "3. Circumscribing rectangle satisfies `(max_x - min_x) + (max_y - min_y) <= 2.0 + 1e-6` (where x extents are `x_i ± r_i`, y extents `y_i ± r_i`).\n"
            "4. Keep runtime well under 15 seconds (deterministic seed)."
        ),
    },
    "heilbronn_triangle": {
        "rel_dir": "alphaevolve_math_problems/heilbronn_triangle",
        "entrypoint": "heilbronn_triangle11() -> np.ndarray of shape (11, 2) with rows (x, y)",
        "goal": "Place 11 points inside the unit-side equilateral triangle `(0,0), (1,0), (0.5, sqrt(3)/2)` maximizing the area of the smallest triangle formed by any 3 points. `combined_score = min_area_normalized / 0.036529889880030156` (higher is better).",
        "constraints": (
            "1. Define `heilbronn_triangle11() -> np.ndarray` returning shape `(11, 2)`.\n"
            "2. All finite and inside equilateral triangle: `y >= -1e-6`, `sqrt(3)*x <= sqrt(3)-y+1e-6`, `y <= sqrt(3)*x+1e-6`.\n"
            "3. Keep runtime well under 15 seconds (deterministic seed)."
        ),
    },
}

SYSTEM_PROMPT = """You are an expert mathematical optimization & numerical Python engineer.
Improve the given Python program to maximize `combined_score` strictly inside the evaluator's exact constraints.

Environment facts:
- Available packages: Python 3.12 stdlib, `numpy` (2.2.3), `sympy` (1.13.3). **`scipy` is NOT installed.**
- Execution is strictly isolated with zero network egress.
- Every submitted program should finish in well under 15 seconds (use fixed RNG seeds if using randomized search/simulated annealing/local polish).
- Think deeply about algorithmic breakthroughs (e.g., hexagonal/staggered lattices, multi-start force relaxation, simulated annealing + contact-graph projection, aspect-ratio search, LP/active-set-style greedy radius inflation, Nelder-Mead/coordinate polish implemented in pure NumPy).

Call `submit_python_program` with a brief hypothesis and the COMPLETE self-contained Python source file. Do NOT merely reformat or alter comments; make a meaningful algorithmic or numerical improvement."""

SUBMIT_PY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_python_program",
        "description": "Submit a complete, self-contained Python candidate program for sandboxed evaluation.",
        "parameters": {
            "type": "object",
            "properties": {
                "hypothesis": {
                    "type": "string",
                    "description": "One-sentence algorithmic/numerical hypothesis for this candidate.",
                },
                "code": {
                    "type": "string",
                    "description": "Complete self-contained Python source file.",
                },
            },
            "required": ["hypothesis", "code"],
        },
    },
}

_EVAL_RUNNER = """import importlib.util, json, sys, traceback, types
if "openevolve" not in sys.modules:
    try:
        import openevolve.evaluation_result  # noqa: F401
    except ImportError:
        oe_mod = types.ModuleType("openevolve")
        er_mod = types.ModuleType("openevolve.evaluation_result")
        class _ER:
            def __init__(self, metrics, artifacts=None):
                self.metrics = dict(metrics)
                self.artifacts = dict(artifacts or {})
        er_mod.EvaluationResult = _ER
        oe_mod.evaluation_result = er_mod
        sys.modules["openevolve"] = oe_mod
        sys.modules["openevolve.evaluation_result"] = er_mod

eval_path, prog_path = sys.argv[1], sys.argv[2]
try:
    spec = importlib.util.spec_from_file_location("evoswarm_eval_mod", eval_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.evaluate(prog_path)
    if hasattr(out, "metrics"):
        payload = {"metrics": dict(out.metrics), "artifacts": dict(getattr(out, "artifacts", {}) or {})}
    else:
        payload = {"metrics": dict(out), "artifacts": {}}
except Exception:
    payload = {"metrics": {"combined_score": 0.0}, "artifacts": {"error": traceback.format_exc()[-1200:], "eval_failed": "true"}, "failed": True}
print("EVOSWARM_EVAL:" + json.dumps(payload, default=str))
"""


def normalized_py_sha256(code: str) -> str:
    """Canonical AST hash ignoring whitespace, comments, and docstrings."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:] or [ast.Pass()]
        canonical = ast.dump(tree, include_attributes=False)
    except SyntaxError:
        canonical = "\n".join(ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def diff_novelty(parent_code: str, cand_code: str) -> float:
    """Fast token-set Jaccard distance in [0, 1]."""
    a = set(parent_code.split())
    b = set(cand_code.split())
    if not a and not b:
        return 0.0
    return round(1.0 - (len(a & b) / max(1, len(a | b))), 4)


def starting_recipe_dict() -> dict[str, Any]:
    """Exact rank-16 recipe matching `hf://btdeviant/qwen3-8b-wsp-gguk2on-math-r16`."""
    return {
        "schema_version": "wsp-recipe/v1",
        "slug": "qwen3-8b/m3-opt2-live",
        "title": "M3 Option-2 Live 3-Donor Cartridge (r=16)",
        "description": "Bounded Level A recipe evolved over three frozen Qwen/Qwen3-8B rank-64 SVD bases.",
        "base_model": {"model_id": BASE_MODEL_ID, "arch": "qwen3", "num_layers": 36},
        "max_rank": 16,
        "global_alpha": 1.0,
        "lora_dtype": "fp16",
        "donors": [
            {
                "name": "gguk2on-rlvr-math-8b",
                "model_id": "gguk2on/qwen3-8B-rlvr_g8_b384_math",
                "weight": 1.0,
                "band_weights": {"0:16": 1.0},
                "layer_profile": "uniform",
                "module_weights": {"attn": 1.0, "mlp": 1.0},
            },
            {
                "name": "code-contests-20k-8b",
                "model_id": "DCAgent/code_contests_10k_OG_10k_New_Questions_GPT5-mini_Qwen3-8B",
                "weight": 0.0,
                "band_weights": {"0:16": 1.0},
                "layer_profile": "uniform",
                "module_weights": {"attn": 1.0, "mlp": 1.0},
            },
            {
                "name": "nemotron-orchestrator-8b",
                "model_id": "nvidia/Nemotron-Orchestrator-8B",
                "weight": 0.0,
                "band_weights": {"0:16": 1.0},
                "layer_profile": "uniform",
                "module_weights": {"attn": 1.0, "mlp": 1.0},
            },
        ],
    }


@dataclass(frozen=True)
class SimpleBounds:
    weight_min: float = 0.0
    weight_max: float = 2.0
    max_weight_step: float = 0.25
    alpha_min: float = 0.5
    alpha_max: float = 1.5
    max_alpha_step: float = 0.20


def propose_non_noop_random_mutation(
    current_recipe: dict[str, Any],
    rng: random.Random,
    bounds: Any | None = None,
) -> dict[str, Any]:
    """Telemetry-blind bounded random mutation guaranteed to differ from `current_recipe`."""
    cand = current_recipe
    for _ in range(16):
        cand = propose_random_bounded_mutation(current_recipe, rng, bounds)
        if cand != current_recipe:
            return cand
    # Deterministic non-noop fallback inside bounds if all random draws hit a boundary.
    out = copy.deepcopy(current_recipe)
    d = out["donors"][0]
    w_min = float(getattr(bounds, "weight_min", 0.0)) if bounds is not None else 0.0
    w_max = float(getattr(bounds, "weight_max", 2.0)) if bounds is not None else 2.0
    cur_w = float(d["weight"])
    d["weight"] = round(min(w_max, cur_w + 0.10) if cur_w + 0.10 <= w_max else max(w_min, cur_w - 0.10), 4)
    return out


def propose_telemetry_guided_mutation(
    current_recipe: dict[str, Any],
    window_stats: dict[str, Any],
    tick_idx: int,
    bounds: SimpleBounds | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bounded single-knob Level A telemetry-conditioned proposer for Arm B.

    Implements peer-reviewed bounded telemetry priors with explicit provenance
    (no hidden fallback to uniform drift).
    """
    b = bounds or SimpleBounds()
    out = copy.deepcopy(current_recipe)
    by_name = {d["name"]: d for d in out["donors"]}

    def _clamp(val: float, lo: float, hi: float, base: float, max_step: float) -> float:
        delta = max(-max_step, min(max_step, val - base))
        return round(min(hi, max(lo, base + delta)), 4)

    trunc_rate = float(window_stats.get("truncation_rate", 0.0))
    err_rate = float(window_stats.get("error_rate", 0.0))
    stagnant = bool(window_stats.get("stagnant", False))
    gmm_outlier = bool(window_stats.get("gmm_outlier", False))

    branch = ""
    changes: dict[str, Any] = {}
    if trunc_rate >= 0.15:
        branch = "truncation_spike"
        d = by_name["gguk2on-rlvr-math-8b"]
        old_w = float(d["weight"])
        d["weight"] = _clamp(old_w - 0.15, b.weight_min, b.weight_max, old_w, b.max_weight_step)
        old_a = float(out["global_alpha"])
        out["global_alpha"] = _clamp(old_a - 0.10, b.alpha_min, b.alpha_max, old_a, b.max_alpha_step)
        changes = {"gguk2on-rlvr-math-8b": [old_w, d["weight"]], "global_alpha": [old_a, out["global_alpha"]]}
    elif err_rate >= 0.35:
        branch = "error_loop"
        d = by_name["code-contests-20k-8b"]
        old_w = float(d["weight"])
        step = 0.20 if old_w < 1.8 else -0.15
        d["weight"] = _clamp(old_w + step, b.weight_min, b.weight_max, old_w, b.max_weight_step)
        changes = {"code-contests-20k-8b": [old_w, d["weight"]]}
    elif stagnant or gmm_outlier:
        branch = "stagnation_or_outlier"
        if tick_idx % 2 == 0:
            d = by_name["nemotron-orchestrator-8b"]
            old_w = float(d["weight"])
            step = 0.12 if old_w < 1.88 else -0.12
            d["weight"] = _clamp(old_w + step, b.weight_min, b.weight_max, old_w, b.max_weight_step)
            changes = {"nemotron-orchestrator-8b": [old_w, d["weight"]]}
        else:
            d = by_name["code-contests-20k-8b"]
            old_w = float(d["weight"])
            step = 0.15 if old_w < 1.85 else -0.15
            d["weight"] = _clamp(old_w + step, b.weight_min, b.weight_max, old_w, b.max_weight_step)
            old_a = float(out["global_alpha"])
            astep = 0.05 if old_a < 1.45 else -0.05
            out["global_alpha"] = _clamp(old_a + astep, b.alpha_min, b.alpha_max, old_a, b.max_alpha_step)
            changes = {"code-contests-20k-8b": [old_w, d["weight"]], "global_alpha": [old_a, out["global_alpha"]]}
    else:
        branch = "healthy_explore"
        if tick_idx % 2 == 0:
            d = by_name["code-contests-20k-8b"]
            old_w = float(d["weight"])
            step = 0.10 if old_w < 1.9 else -0.10
            d["weight"] = _clamp(old_w + step, b.weight_min, b.weight_max, old_w, b.max_weight_step)
            changes = {"code-contests-20k-8b": [old_w, d["weight"]]}
        else:
            old_a = float(out["global_alpha"])
            astep = 0.06 if old_a < 1.44 else -0.06
            out["global_alpha"] = _clamp(old_a + astep, b.alpha_min, b.alpha_max, old_a, b.max_alpha_step)
            changes = {"global_alpha": [old_a, out["global_alpha"]]}

    prov = {
        "policy_name": "bounded_telemetry_v1",
        "branch_taken": branch,
        "tick_idx": tick_idx,
        "window_stats": dict(window_stats),
        "changes": changes,
        "before_weights": {d["name"]: float(d["weight"]) for d in current_recipe["donors"]},
        "after_weights": {d["name"]: float(d["weight"]) for d in out["donors"]},
        "before_alpha": float(current_recipe["global_alpha"]),
        "after_alpha": float(out["global_alpha"]),
    }
    return out, prov


_NOISY_STDOUT_PREFIXES = (
    "Running in subprocess",
    "Program path:",
    "Calling run_packing",
    "Results saved",
    "Error saved",
    "EVOSWARM_EVAL:",
    "Subprocess stdout:",
    "Subprocess stderr:",
    "run_packing() returned",
)


def extract_stdout_diagnostic(stdout: str, stderr: str = "") -> str:
    """Extract informative constraint/runtime diagnostics from evaluator stdout/stderr."""
    lines: list[str] = []
    for raw in (stdout or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        if any(s.startswith(pfx) for pfx in _NOISY_STDOUT_PREFIXES):
            continue
        lines.append(s)
    if not lines and (stderr or "").strip():
        lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return " | ".join(lines[-4:])[:400]


def update_top_archive(
    archive: list[tuple[float, str, str]],
    score: float,
    code: str,
    nsha: str,
    *,
    max_size: int = 3,
) -> list[tuple[float, str, str]]:
    """Keep top-K distinct verified programs sorted by score descending."""
    if not code.strip() or not math.isfinite(score):
        return archive
    filtered = [entry for entry in archive if entry[2] != nsha]
    filtered.append((float(score), code, nsha))
    filtered.sort(key=lambda x: x[0], reverse=True)
    return filtered[:max_size]


def select_archive_parent(
    archive: list[tuple[float, str, str]],
    rng: random.Random,
    *,
    best_prob: float = 0.70,
) -> tuple[float, str]:
    """Sample #1 best with probability `best_prob`, else a distinct #2/#3 archive parent."""
    if len(archive) <= 1 or rng.random() < best_prob:
        return archive[0][0], archive[0][1]
    pick = archive[rng.randrange(1, len(archive))]
    return pick[0], pick[1]


def eval_python_in_substrate(
    evaluator_src: str,
    program_src: str,
    *,
    atespace: str | None = None,
    template: str = "py-eval-v1",
    timeout_s: float = 45.0,
) -> tuple[float, dict[str, Any], float, bool, str]:
    """Run one candidate inside a fresh isolated `python -I -B` subprocess on `py-eval-v1`."""
    t0 = time.monotonic()
    remote_code = (
        "import subprocess, sys, tempfile\n"
        "from pathlib import Path\n"
        "d = Path(tempfile.mkdtemp())\n"
        f"(d / 'evaluator.py').write_text({evaluator_src!r}, encoding='utf-8')\n"
        f"(d / 'solution.py').write_text({program_src!r}, encoding='utf-8')\n"
        f"(d / '_runner.py').write_text({_EVAL_RUNNER!r}, encoding='utf-8')\n"
        f"p = subprocess.run([sys.executable, '-I', '-B', str(d / '_runner.py'), str(d / 'evaluator.py'), str(d / 'solution.py')], capture_output=True, text=True, timeout={int(timeout_s)})\n"
        "sys.stdout.write(p.stdout)\n"
        "sys.stderr.write(p.stderr)\n"
    )
    payload = json.dumps({"id": "eval", "code": remote_code, "timeout": timeout_s + 10.0}, ensure_ascii=True)
    proc = subprocess.run(
        [
            "substrate-fanout",
            "--template",
            template,
            "--atespace",
            atespace,
            "--path",
            "/exec",
            "--concurrency",
            "1",
            "--timeout",
            str(timeout_s + 35.0),
            "--input",
            "-",
            "--output",
            "-",
        ],
        input=payload + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    wall_s = round(time.monotonic() - t0, 3)
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return 0.0, {}, wall_s, True, f"substrate_error:{(proc.stderr or proc.stdout).strip()[:200]}"
    try:
        rec = json.loads(proc.stdout.splitlines()[0])
    except json.JSONDecodeError as exc:
        return 0.0, {}, wall_s, True, f"fanout_json_error:{exc}"
    stdout = str(rec.get("stdout") or "")
    stderr = str(rec.get("stderr") or "")
    for ln in reversed(stdout.splitlines()):
        if ln.startswith("EVOSWARM_EVAL:"):
            try:
                data = json.loads(ln[len("EVOSWARM_EVAL:") :])
                metrics = data.get("metrics") or {}
                artifacts = data.get("artifacts") or {}
                raw_score = metrics.get("combined_score", 0.0)
                score = float(raw_score) if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score)) else 0.0
                err = str(metrics.get("error") or artifacts.get("error") or "")
                validity = metrics.get("validity")
                failed = bool(data.get("failed")) or artifacts.get("eval_failed") == "true" or bool(err)
                if not err and (score <= 0.0 or validity == 0.0):
                    diag = extract_stdout_diagnostic(stdout, stderr)
                    if diag:
                        err = diag
                        failed = True
                return score, metrics, wall_s, failed, err[:400]
            except (ValueError, TypeError):
                break
    return 0.0, {}, wall_s, True, f"no_eval_marker:{(stderr or stdout).strip()[:200]}"


def post_board_alert(channel_url: str, body: str, tags: list[str]) -> bool:
    if not channel_url:
        return False
    sender = os.environ.get("WSP_TELEMETRY_SENDER", "wsp-experiment")
    payload = json.dumps({"sender": sender, "body": body, "reply_to": None, "tags": tags}).encode("utf-8")
    req = urllib.request.Request(channel_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= resp.status < 300
    except Exception:  # noqa: BLE001
        return False


def _admin_post(url: str, body: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        raise urllib.error.HTTPError(exc.url, exc.code, f"{exc.msg}: {err_body}", exc.hdrs, None) from exc


def _get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _served_model_ids(models_url: str = VLLM_MODELS_URL) -> list[str]:
    try:
        d = _get_json(models_url, timeout=20.0)
        return sorted(str(x.get("id")) for x in (d.get("data") or []))
    except Exception:  # noqa: BLE001
        return []


def compile_and_upload_recipe(
    recipe_dict: dict[str, Any],
    repo_id: str,
    *,
    on_repo_created: Any = None,
) -> tuple[float, float, str]:
    """Compile fp16 PEFT delta on CPU (OMP=4), inject base_model_name_or_path, upload private HF repo."""
    from huggingface_hub import HfApi
    from wsp_evolve.core import compile_delta
    from wsp_evolve.exporters import get_exporter
    from wsp_evolve.schema import RecipeSpec

    recipe = RecipeSpec.model_validate(recipe_dict)
    donor_bases = {
        "gguk2on-rlvr-math-8b": BASES_DIR / "gguk2on-rlvr-math-8b",
        "code-contests-20k-8b": BASES_DIR / "code-contests-20k-8b",
        "nemotron-orchestrator-8b": BASES_DIR / "nemotron-orchestrator-8b",
    }
    tmp_dir = Path(tempfile.mkdtemp(prefix="m3_opt2_comp_"))
    try:
        t0 = time.monotonic()
        delta = compile_delta(recipe, donor_bases, device="cpu")
        out_dir = Path(get_exporter("peft").export(delta, tmp_dir / "adapter", lora_dtype="fp16"))
        cfg_path = out_dir / "adapter_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = BASE_MODEL_ID
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        compile_s = round(time.monotonic() - t0, 3)

        # Hash exported safetensors/bin for exact provenance
        h = hashlib.sha256()
        for f in sorted(out_dir.iterdir()):
            if f.is_file():
                h.update(f.name.encode("utf-8"))
                h.update(f.read_bytes())
        adapter_sha = h.hexdigest()[:16]

        t1 = time.monotonic()
        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=False)
        if on_repo_created is not None:
            on_repo_created(repo_id)
        api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(out_dir))
        upload_s = round(time.monotonic() - t1, 3)
        return compile_s, upload_s, adapter_sha
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def safe_delete_hf_repo(repo_id: str) -> bool:
    try:
        from huggingface_hub import HfApi

        HfApi().delete_repo(repo_id=repo_id, repo_type="model")
        return True
    except Exception:  # noqa: BLE001
        return False


def build_opt_prompt(
    *,
    task_name: str,
    best_code: str,
    best_score: float,
    turn_idx: int,
    max_turns: int | None,
    last_error: str,
    ledger_lines: list[str],
    orch_hint: str = "",
) -> str:
    spec = TASK_SPECS[task_name]
    hdr = f"Task: `{task_name}` | Best verified `combined_score`: {best_score:.6f}"
    if max_turns is not None:
        hdr = f"Turn {turn_idx}/{max_turns} | " + hdr
    else:
        hdr = f"Attempt {turn_idx} | " + hdr
    parts = [
        hdr,
        f"Goal: {spec['goal']}",
        f"Entrypoint: `{spec['entrypoint']}`",
        f"Constraints:\n{spec['constraints']}",
    ]
    if orch_hint:
        parts.append(f"\nORCHESTRATOR STRATEGY HINT:\n{orch_hint.strip()}")
    parts.append(f"\n### Current Best Program\n```python\n{best_code.strip()}\n```")
    if last_error:
        parts.append(f"\nLAST ATTEMPT ERROR / REJECTION:\n{last_error[:800]}")
    if ledger_lines:
        parts.append("\nRECENT ATTEMPTS:")
        parts.extend(ledger_lines[-8:])
    parts.append(
        "\nProduce a meaningfully improved, fast (<15s), deterministic Python program via `submit_python_program`."
    )
    return "\n".join(parts)


def run_canary_panel_live(
    *,
    panel_id: int,
    proxy_url: str,
    route_model: str,
    adapter_sha: str,
    incumbent_sha: str,
    incumbent_cache: IncumbentCanaryCache,
    max_tokens: int,
    atespace: str,
    budget: BudgetLedger | None = None,
) -> tuple[CanaryPanelOutcome, float]:
    """Generate & grade one 4-task sealed Python canary panel in `py-eval-v1`."""
    t_start = time.monotonic()
    tasks = get_panel_tasks(panel_id)

    def _generate_and_grade() -> list[CanaryTaskScore]:
        batch_items = []
        for task in tasks:
            up = (
                f"Task: {task.prompt}\n\n"
                f"Starter code:\n```python\n{task.starter_code}```\n\n"
                f"Call `submit_python_function` with the complete `{task.fn_name}` definition."
            )
            msg, usage, fin, _llm_s, http_err = call_openai_chat(
                base_url=proxy_url,
                model=route_model,
                system_prompt=CANARY_SYSTEM_PROMPT,
                user_prompt=up,
                max_tokens=max_tokens,
                tools=[CANARY_TOOL],
                temperature=0.0,
                enable_thinking=False,
                timeout_s=120.0,
            )
            if budget is not None:
                budget.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                budget.completion_tokens += int(usage.get("completion_tokens") or 0)
            truncated = fin == "length"
            if http_err:
                batch_items.append((task.task_id, task, "", truncated))
                continue
            args, terr = extract_tool_args(msg, "submit_python_function")
            code = str(args.get("code") or "") if (not terr and args) else ""
            batch_items.append((task.task_id, task, code, truncated))
        graded = grade_canary_batch_in_substrate(batch_items, atespace=atespace, template="py-eval-v1", concurrency=4)
        return [graded[t.task_id] for t in tasks]

    inc_scores = incumbent_cache.get(panel_id, incumbent_sha)
    if inc_scores is None:
        # Caller is responsible for ensuring incumbent adapter is loaded before first uncached panel!
        raise RuntimeError(f"Incumbent canary cache missing for panel={panel_id}, sha={incumbent_sha}")
    chal_scores = _generate_and_grade()
    outcome = evaluate_canary_promotion(panel_id, inc_scores, chal_scores)
    wall = round(time.monotonic() - t_start, 3)
    if budget is not None:
        budget.steward_canary_s += wall
    return outcome, wall


def measure_incumbent_panel_live(
    *,
    panel_id: int,
    proxy_url: str,
    route_model: str,
    adapter_sha: str,
    incumbent_cache: IncumbentCanaryCache,
    max_tokens: int,
    atespace: str,
    budget: BudgetLedger | None = None,
) -> tuple[list[CanaryTaskScore], float]:
    cached = incumbent_cache.get(panel_id, adapter_sha)
    if cached is not None:
        return cached, 0.0
    t_start = time.monotonic()
    tasks = get_panel_tasks(panel_id)
    batch_items = []
    for task in tasks:
        up = (
            f"Task: {task.prompt}\n\n"
            f"Starter code:\n```python\n{task.starter_code}```\n\n"
            f"Call `submit_python_function` with the complete `{task.fn_name}` definition."
        )
        msg, usage, fin, _llm_s, http_err = call_openai_chat(
            base_url=proxy_url,
            model=route_model,
            system_prompt=CANARY_SYSTEM_PROMPT,
            user_prompt=up,
            max_tokens=max_tokens,
            tools=[CANARY_TOOL],
            temperature=0.0,
            enable_thinking=False,
            timeout_s=120.0,
        )
        if budget is not None:
            budget.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            budget.completion_tokens += int(usage.get("completion_tokens") or 0)
        truncated = fin == "length"
        args, terr = extract_tool_args(msg, "submit_python_function") if not http_err else (None, http_err)
        code = str(args.get("code") or "") if (not terr and args) else ""
        batch_items.append((task.task_id, task, code, truncated))
    graded = grade_canary_batch_in_substrate(batch_items, atespace=atespace, template="py-eval-v1", concurrency=4)
    scores = [graded[t.task_id] for t in tasks]
    incumbent_cache.put(panel_id, adapter_sha, scores)
    wall = round(time.monotonic() - t_start, 3)
    if budget is not None:
        budget.steward_canary_s += wall
    return scores, wall


def run_calibrate_canary(args: argparse.Namespace) -> int:
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    panel_id = 0
    for mt in (CANARY_MAX_TOKENS, 768):
        cache1 = IncumbentCanaryCache()
        scores1, wall1 = measure_incumbent_panel_live(
            panel_id=panel_id,
            proxy_url=args.proxy_url,
            route_model="role/coding",
            adapter_sha="gguk2on-math-r16-run1",
            incumbent_cache=cache1,
            max_tokens=mt,
            atespace=args.atespace,
        )
        # Repeat-stability check on identical unchanged adapter
        cache2 = IncumbentCanaryCache()
        scores2, wall2 = measure_incumbent_panel_live(
            panel_id=panel_id,
            proxy_url=args.proxy_url,
            route_model="role/coding",
            adapter_sha="gguk2on-math-r16-run2",
            incumbent_cache=cache2,
            max_tokens=mt,
            atespace=args.atespace,
        )
        self_cmp = evaluate_canary_promotion(panel_id, scores1, scores2)
        truncs = sum(1 for s in scores1 if s.truncated)
        total = sum(s.score for s in scores1)
        total2 = sum(s.score for s in scores2)
        report = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "panel_id": panel_id,
            "max_tokens": mt,
            "total_score": total,
            "repeat_total_score": total2,
            "repeat_false_promote": self_cmp.promoted,
            "repeat_reason": self_cmp.reason,
            "max_possible": len(scores1) * 2,
            "truncations": truncs,
            "wall_s": wall1,
            "repeat_wall_s": wall2,
            "tasks": [asdict(s) for s in scores1],
            "repeat_tasks": [asdict(s) for s in scores2],
        }
        print(
            f"[CANARY CAL mt={mt}] total={total}/{len(scores1)*2} repeat={total2}/{len(scores2)*2} "
            f"false_promote={self_cmp.promoted} ({self_cmp.reason}) truncs={truncs} wall={wall1:.2f}s/{wall2:.2f}s",
            flush=True,
        )
        for s in scores1:
            print(f"  {s.task_id}: score={s.score} trunc={s.truncated} ({s.reason})", flush=True)
        if truncs == 0 or mt == 768:
            atomic_write_json(Path(args.out_json), report)
            return 0
    return 0


def run_qualify(args: argparse.Namespace) -> int:
    """Screen all 3 unmodified shortlisted tasks under static `gguk2on-math-r16`."""
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    upstream = SCRIPT_DIR / "upstream" / "openevolve"
    tasks_to_run = [t.strip() for t in args.tasks.split(",") if t.strip()]
    qual_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if getattr(args, "seeds", "") else list(QUAL_SEEDS)
    results: dict[str, Any] = {}
    t_all = time.monotonic()

    for task_name in tasks_to_run:
        spec = TASK_SPECS[task_name]
        task_dir = upstream / spec["rel_dir"]
        init_code = (task_dir / "initial_program.py").read_text(encoding="utf-8")
        eval_src = (task_dir / "evaluator.py").read_text(encoding="utf-8")
        base_score, _, base_wall, base_fail, base_err = eval_python_in_substrate(eval_src, init_code, atespace=args.atespace)
        print(f"[QUAL {task_name}] stock baseline={base_score:.6f} ({base_wall:.2f}s fail={base_fail})", flush=True)

        def _run_seed(seed: int) -> dict[str, Any]:
            best_code = init_code
            best_score = base_score
            best_hyp = ""
            seen_norm = {normalized_py_sha256(init_code)}
            last_err = ""
            ledger: list[str] = []
            turns_log: list[dict[str, Any]] = []
            valid_subs = 0
            truncs = 0
            ptok_t = 0
            ctok_t = 0
            for turn in range(1, args.max_turns + 1):
                up = build_opt_prompt(
                    task_name=task_name,
                    best_code=best_code,
                    best_score=best_score,
                    turn_idx=turn,
                    max_turns=args.max_turns,
                    last_error=last_err,
                    ledger_lines=ledger,
                )
                msg, usage, fin, llm_s, http_err = call_openai_chat(
                    base_url=args.proxy_url,
                    model="role/coding",
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=up,
                    max_tokens=args.max_tokens,
                    tools=[SUBMIT_PY_TOOL],
                    temperature=0.6,
                    seed=seed * 100 + turn,
                    enable_thinking=True,
                    timeout_s=240.0,
                )
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                ptok_t += ptok
                ctok_t += ctok
                if fin == "length":
                    truncs += 1
                if http_err:
                    last_err = http_err
                    ledger.append(f"- T{turn}: HTTP error {http_err[:60]}")
                    turns_log.append({"turn": turn, "fin": fin, "llm_s": llm_s, "error": http_err})
                    continue
                pargs, terr = extract_tool_args(msg, "submit_python_program")
                if terr or not pargs:
                    last_err = terr
                    ledger.append(f"- T{turn}: tool error {terr[:60]}")
                    turns_log.append({"turn": turn, "fin": fin, "llm_s": llm_s, "error": terr})
                    continue
                code = str(pargs.get("code") or "")
                hyp = str(pargs.get("hypothesis") or "")[:200]
                nsha = normalized_py_sha256(code)
                if not code.strip() or nsha in seen_norm:
                    last_err = "duplicate or empty program"
                    ledger.append(f"- T{turn}: rejected duplicate/empty")
                    turns_log.append({"turn": turn, "fin": fin, "llm_s": llm_s, "error": "duplicate"})
                    continue
                seen_norm.add(nsha)
                valid_subs += 1
                sc, _metrics, ew, failed, eerr = eval_python_in_substrate(eval_src, code, atespace=args.atespace)
                improved = (not failed) and (sc > best_score + 1e-9)
                if improved:
                    best_score = sc
                    best_code = code
                    best_hyp = hyp
                    last_err = ""
                else:
                    last_err = eerr or f"score {sc:.6f} did not beat {best_score:.6f}"
                ledger.append(f"- T{turn}: score={sc:.6f} failed={failed} improved={improved} hyp={hyp[:60]}")
                turns_log.append({
                    "turn": turn,
                    "fin": fin,
                    "llm_s": llm_s,
                    "eval_s": ew,
                    "score": sc,
                    "failed": failed,
                    "improved": improved,
                    "hypothesis": hyp,
                    "error": eerr,
                })
                print(
                    f"  [QUAL {task_name} s={seed} {turn}/{args.max_turns}] score={sc:.6f} best={best_score:.6f} fin={fin} fail={failed}",
                    flush=True,
                )

            # Independent fresh re-verification of seed winner
            re_sc, _, re_w, re_fail, re_err = eval_python_in_substrate(eval_src, best_code, atespace=args.atespace)
            # Track first positive valid score and subsequent improvement (zero-stock confound guard)
            first_pos = None
            max_after_pos = None
            for tr in turns_log:
                if not tr.get("failed") and float(tr.get("score", 0.0)) > 0.0:
                    sc_val = float(tr["score"])
                    if first_pos is None:
                        first_pos = sc_val
                        max_after_pos = sc_val
                    elif sc_val > max_after_pos:
                        max_after_pos = sc_val
            if first_pos is not None and re_sc > 0.0 and not re_fail:
                max_after_pos = max(max_after_pos or first_pos, re_sc)
            delta_after_pos = round((max_after_pos - first_pos), 6) if (first_pos is not None and max_after_pos is not None) else 0.0
            cand_path = out_dir / f"{task_name}_s{seed}_best.py"
            cand_path.write_text(best_code, encoding="utf-8")
            return {
                "seed": seed,
                "best_score": best_score,
                "reverified_score": re_sc,
                "reverified_failed": re_fail,
                "delta_vs_stock": round(re_sc - base_score, 6),
                "first_positive_score": first_pos,
                "delta_after_first_positive": delta_after_pos,
                "valid_subs": valid_subs,
                "truncations": truncs,
                "prompt_tokens": ptok_t,
                "completion_tokens": ctok_t,
                "best_hypothesis": best_hyp,
                "best_file": cand_path.name,
                "turns": turns_log,
            }

        seed_recs = []
        with ThreadPoolExecutor(max_workers=len(qual_seeds)) as pool:
            futs = [pool.submit(_run_seed, s) for s in qual_seeds]
            for fut in as_completed(futs):
                seed_recs.append(fut.result())
        seed_recs.sort(key=lambda r: r["seed"])
        is_zero_stock = base_score <= 1e-9
        if is_zero_stock:
            improving_seeds = [
                r["seed"] for r in seed_recs
                if (not r["reverified_failed"]) and r["first_positive_score"] is not None and r["delta_after_first_positive"] >= 0.05
            ]
        else:
            improving_seeds = [r["seed"] for r in seed_recs if (not r["reverified_failed"]) and r["delta_vs_stock"] >= 0.05]
        med_best = float(statistics.median([r["reverified_score"] for r in seed_recs]))
        max_best = max(r["reverified_score"] for r in seed_recs)
        in_sweet_spot = 0.45 <= med_best <= 0.95
        passed = (len(improving_seeds) >= 2) and in_sweet_spot and (max_best <= 0.96)
        results[task_name] = {
            "stock_baseline": base_score,
            "is_zero_stock": is_zero_stock,
            "median_best": round(med_best, 6),
            "max_best": round(max_best, 6),
            "improving_seeds": improving_seeds,
            "passed": passed,
            "in_sweet_spot": in_sweet_spot,
            "seeds": seed_recs,
        }
        print(
            f"[QUAL {task_name} DONE] base={base_score:.4f} med={med_best:.4f} max={max_best:.4f} "
            f"improving={improving_seeds} passed={passed} sweet={in_sweet_spot}",
            flush=True,
        )

    # Frozen winner selection rule:
    #   1) passed == True
    #   2) in_sweet_spot ([0.45, 0.95]) preferred
    #   3) tie-break: circle_packing > circle_packing_rect > heilbronn_triangle
    tie_order = {"circle_packing": 0, "circle_packing_rect": 1, "heilbronn_triangle": 2}
    qualified = [name for name, r in results.items() if r["passed"]]
    qualified.sort(key=lambda n: (0 if results[n]["in_sweet_spot"] else 1, tie_order.get(n, 99)))
    winner = qualified[0] if qualified else None

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.monotonic() - t_all, 2),
        "model": "gguk2on-math-r16",
        "seeds": qual_seeds,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "qualified_tasks": qualified,
        "winner": winner,
        "tasks": results,
    }
    atomic_write_json(out_dir / "qualification_summary.json", summary)
    print(f"[QUALIFICATION COMPLETE] winner={winner} qualified={qualified}", flush=True)
    return 0 if winner else 1


def _run_single_block(
    *,
    block_id: str,
    arm: str,
    triplet: int,
    task_name: str,
    init_code: str,
    eval_src: str,
    parent_score: float,
    prereg: dict[str, Any],
    out_dir: Path,
    proxy_url: str,
    admin_url: str,
    atespace: str,
    worker_count: int,
) -> dict[str, Any]:
    wall_budget_s = float(prereg["block_wall_s"])
    cadence_s = [float(x) for x in prereg["cadence_s"]]
    canary_max_tokens = int(prereg["canary_max_tokens"])
    max_tokens = int(prereg["max_tokens"])
    enable_thinking = bool(prereg.get("enable_thinking", True))
    base_seed = int(prereg["triplet_base_seeds"][triplet])
    bounds = SimpleBounds()

    block_events_path = out_dir / f"block_{block_id}_events.jsonl"
    block_swaps_path = out_dir / f"block_{block_id}_swaps.jsonl"
    block_best_path = out_dir / f"block_{block_id}_best.py"
    block_summary_path = out_dir / f"block_{block_id}_summary.json"
    if block_summary_path.exists():
        print(f"[BLOCK {block_id}] Already completed — skipping (resume safe).", flush=True)
        return json.loads(block_summary_path.read_text(encoding="utf-8"))

    # Block boundary hygiene: reset coding + orch to exact frozen starting adapters.
    print(f"\n=== BLOCK {block_id} | arm={arm} | triplet={triplet} | task={task_name} | budget={wall_budget_s:.0f}s ===", flush=True)
    _admin_post(admin_url, {"route": "role/coding", "uri": STARTING_CODING_URI})
    _admin_post(admin_url, {"route": "role/orch", "uri": STARTING_ORCH_URI})
    served = _served_model_ids()
    print(f"[BLOCK {block_id}] Reset adapters OK; served={served}", flush=True)

    budget = BudgetLedger(wall_budget_s=wall_budget_s)
    state_lock = threading.Lock()
    pause_event = threading.Event()
    pause_event.set()
    inflight_cond = threading.Condition()
    inflight_count = 0

    best_code = init_code
    best_score = parent_score
    best_t = 0.0
    last_improve_t = 0.0
    init_nsha = normalized_py_sha256(init_code)
    seen_norm = {init_nsha}
    top_archive: list[tuple[float, str, str]] = [(parent_score, init_code, init_nsha)]
    score_events: list[tuple[float, float]] = [(0.0, parent_score)]
    recent_window: deque[dict[str, Any]] = deque(maxlen=20)
    ledger_lines: deque[str] = deque(maxlen=12)
    attempt_counter = 0
    valid_subs = 0
    eval_failures = 0
    truncations = 0
    http_errors = 0
    last_error = ""
    current_recipe = starting_recipe_dict()
    current_uri = STARTING_CODING_URI
    current_sha = "gguk2on-math-r16"
    incumbent_cache = IncumbentCanaryCache()
    swaps_attempted = 0
    swaps_accepted = 0
    swaps_rejected = 0
    swap_errors = 0
    swap_records: list[dict[str, Any]] = []
    block_best_path.write_text(best_code, encoding="utf-8")

    # Arm A fail-closed guard ensures static arm can NEVER swap adapters.
    def _raw_swap(route: str, path_or_uri: str | Path) -> dict[str, Any]:
        # Pass URI strings verbatim (never wrap `hf://...` in `Path()`, which collapses `//` -> `/`).
        return _admin_post(admin_url, {"route": route, "uri": str(path_or_uri)})

    guarded_swap = make_arm_swap_guard(arm, _raw_swap)

    def _window_stats() -> dict[str, Any]:
        with state_lock:
            n = len(recent_window)
            tr = sum(1 for r in recent_window if r.get("truncated")) / max(1, n)
            er = sum(1 for r in recent_window if r.get("failed")) / max(1, n)
            stagnant = (budget.elapsed_s - last_improve_t) >= 300.0
            sd = (best_score - parent_score)
            return {
                "window_n": n,
                "truncation_rate": round(tr, 4),
                "error_rate": round(er, 4),
                "stagnant": stagnant,
                "gmm_outlier": False,
                "best_score": round(best_score, 6),
                "score_delta": round(sd, 6),
            }

    def _wait_workers_idle() -> None:
        pause_event.clear()
        with inflight_cond:
            while inflight_count > 0:
                inflight_cond.wait(timeout=1.0)

    def _resume_workers() -> None:
        pause_event.set()

    def _worker(wid: int) -> None:
        nonlocal best_code, best_score, best_t, last_improve_t, attempt_counter, top_archive
        nonlocal valid_subs, eval_failures, truncations, http_errors, last_error, inflight_count
        while not budget.expired():
            if not pause_event.wait(timeout=1.0):
                continue
            if budget.expired():
                break
            with inflight_cond:
                if not pause_event.is_set() or budget.expired():
                    continue
                inflight_count += 1
            try:
                with state_lock:
                    attempt_counter += 1
                    my_idx = attempt_counter
                    pick_rng = random.Random(base_seed * 10000 + my_idx * 17 + wid)
                    cur_score, cur_code = select_archive_parent(top_archive, pick_rng, best_prob=0.70)
                    cur_err = last_error
                    cur_ledger = list(ledger_lines)
                up = build_opt_prompt(
                    task_name=task_name,
                    best_code=cur_code,
                    best_score=cur_score,
                    turn_idx=my_idx,
                    max_turns=None,
                    last_error=cur_err,
                    ledger_lines=cur_ledger,
                )
                msg, usage, fin, llm_s, http_err = call_openai_chat(
                    base_url=proxy_url,
                    model="role/coding",
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=up,
                    max_tokens=max_tokens,
                    tools=[SUBMIT_PY_TOOL],
                    temperature=0.65,
                    seed=base_seed + my_idx * 31 + wid,
                    enable_thinking=enable_thinking,
                    timeout_s=240.0,
                )
                t_now = round(budget.elapsed_s, 3)
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                is_trunc = fin == "length"
                with state_lock:
                    budget.generation_s += llm_s
                    budget.prompt_tokens += ptok
                    budget.completion_tokens += ctok
                    if is_trunc:
                        truncations += 1
                    if http_err:
                        http_errors += 1

                if http_err:
                    with state_lock:
                        recent_window.append({"truncated": is_trunc, "failed": True})
                        last_error = http_err
                    append_jsonl(block_events_path, {
                        "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx,
                        "worker": wid, "adapter_sha": current_sha, "fin": fin, "llm_s": llm_s,
                        "ptok": ptok, "ctok": ctok, "http_error": http_err,
                    })
                    continue

                pargs, terr = extract_tool_args(msg, "submit_python_program")
                if terr or not pargs:
                    with state_lock:
                        recent_window.append({"truncated": is_trunc, "failed": True})
                        last_error = terr
                        ledger_lines.append(f"- #{my_idx}: tool error {terr[:50]}")
                    append_jsonl(block_events_path, {
                        "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx,
                        "worker": wid, "adapter_sha": current_sha, "fin": fin, "llm_s": llm_s,
                        "ptok": ptok, "ctok": ctok, "tool_error": terr,
                    })
                    continue

                code = str(pargs.get("code") or "")
                hyp = str(pargs.get("hypothesis") or "")[:200]
                nsha = normalized_py_sha256(code)
                with state_lock:
                    is_dup = (not code.strip()) or (nsha in seen_norm)
                    if not is_dup:
                        seen_norm.add(nsha)
                if is_dup:
                    with state_lock:
                        recent_window.append({"truncated": is_trunc, "failed": True})
                        ledger_lines.append(f"- #{my_idx}: skipped duplicate/empty")
                    append_jsonl(block_events_path, {
                        "t_s": t_now, "block": block_id, "arm": arm, "attempt": my_idx,
                        "worker": wid, "adapter_sha": current_sha, "fin": fin, "llm_s": llm_s,
                        "ptok": ptok, "ctok": ctok, "duplicate": True,
                    })
                    continue

                sc, metrics, eval_s, failed, eerr = eval_python_in_substrate(eval_src, code, atespace=atespace)
                t_eval = round(budget.elapsed_s, 3)
                nov = diff_novelty(cur_code, code)
                improved = False
                with state_lock:
                    valid_subs += 1
                    budget.eval_s += eval_s
                    if failed:
                        eval_failures += 1
                        last_error = eerr
                    else:
                        if sc > 0.0:
                            top_archive = update_top_archive(top_archive, sc, code, nsha, max_size=3)
                        if sc > best_score + 1e-9:
                            best_score = sc
                            best_code = code
                            best_t = t_eval
                            last_improve_t = t_eval
                            last_error = ""
                            improved = True
                            block_best_path.write_text(best_code, encoding="utf-8")
                    score_events.append((t_eval, best_score))
                    recent_window.append({"truncated": is_trunc, "failed": failed})
                    ledger_lines.append(f"- #{my_idx}: score={sc:.5f} fail={failed} best={improved} hyp={hyp[:55]}")
                append_jsonl(block_events_path, {
                    "t_s": t_eval, "block": block_id, "arm": arm, "attempt": my_idx,
                    "worker": wid, "adapter_sha": current_sha, "fin": fin, "llm_s": llm_s,
                    "eval_s": eval_s, "ptok": ptok, "ctok": ctok, "score": sc,
                    "best_score": best_score, "improved": improved, "failed": failed,
                    "diff_novelty": nov, "hypothesis": hyp, "error": eerr[:200],
                    "sha16": nsha[:16],
                })
                print(
                    f"  [{block_id} {arm} #{my_idx} t={t_eval:5.0f}s] score={sc:.5f} best={best_score:.5f} "
                    f"imp={improved} fail={failed} trunc={is_trunc} adp={current_sha[:8]}",
                    flush=True,
                )
            finally:
                with inflight_cond:
                    inflight_count -= 1
                    inflight_cond.notify_all()

    def _run_steward_tick(tick_idx: int, tick_s: float) -> None:
        nonlocal current_recipe, current_uri, current_sha
        nonlocal swaps_attempted, swaps_accepted, swaps_rejected, swap_errors
        wstats = _window_stats()
        panel_id = (triplet * 2 + tick_idx) % 6
        if arm == "static":
            # Shadow logging only; verify fail-closed StaticArmSwapError works if invoked.
            rec = {
                "t_s": round(budget.elapsed_s, 2),
                "scheduled_s": tick_s,
                "tick_idx": tick_idx,
                "arm": arm,
                "panel_id": panel_id,
                "decision": "shadow_only",
                "window_stats": wstats,
            }
            swap_records.append(rec)
            append_jsonl(block_swaps_path, rec)
            print(f"  [{block_id} STEWARD t={tick_idx}] shadow_only (Arm A static) stats={wstats}", flush=True)
            return

        swaps_attempted += 1
        t_tick0 = time.monotonic()
        hf_owner = os.environ.get("WSP_HF_OWNER", "btdeviant")
        staging_repo = f"{hf_owner}/wsp-stage-m3-{block_id.lower()}-t{tick_idx}"
        staging_created = False
        _wait_workers_idle()
        try:
            # 1. Propose bounded mutation (Arm B telemetry-guided vs Arm C telemetry-blind).
            t_prop = time.monotonic()
            if arm == "evolving":
                cand_recipe, prov = propose_telemetry_guided_mutation(current_recipe, wstats, tick_idx, bounds)
            elif arm == "random_mutation":
                tick_rng = random.Random(base_seed * 1000 + tick_idx * 97 + 13)
                cand_recipe = propose_non_noop_random_mutation(current_recipe, tick_rng, bounds)
                prov = {
                    "policy_name": "telemetry_blind_random_bounded_v1",
                    "branch_taken": "random_blind",
                    "tick_idx": tick_idx,
                    "before_weights": {d["name"]: float(d["weight"]) for d in current_recipe["donors"]},
                    "after_weights": {d["name"]: float(d["weight"]) for d in cand_recipe["donors"]},
                    "before_alpha": float(current_recipe["global_alpha"]),
                    "after_alpha": float(cand_recipe["global_alpha"]),
                }
            else:
                raise ValueError(f"Unsupported arm {arm!r}")
            budget.steward_proposal_s += round(time.monotonic() - t_prop, 3)

            # 2. Measure incumbent canary on this panel BEFORE swapping (cached per (panel_id, sha)).
            inc_scores, inc_wall = measure_incumbent_panel_live(
                panel_id=panel_id,
                proxy_url=proxy_url,
                route_model="role/coding",
                adapter_sha=current_sha,
                incumbent_cache=incumbent_cache,
                max_tokens=canary_max_tokens,
                atespace=atespace,
                budget=budget,
            )

            # 3. Compile fp16 PEFT on CPU (OMP=4) + upload private HF staging repo.
            compile_s, upload_s, cand_sha = compile_and_upload_recipe(cand_recipe, staging_repo)
            staging_created = True
            budget.steward_compile_s += compile_s + upload_s

            # 4. Hot-swap role/coding via guarded swap function (keep `hf://` string intact!).
            t_sw = time.monotonic()
            swap_res = guarded_swap("role/coding", f"hf://{staging_repo}")
            swap_s = round(time.monotonic() - t_sw, 3)
            budget.steward_swap_s += swap_s
            mid_models = _served_model_ids()

            # 5. Evaluate challenger on identical sealed Python canary panel.
            outcome, chal_wall = run_canary_panel_live(
                panel_id=panel_id,
                proxy_url=proxy_url,
                route_model="role/coding",
                adapter_sha=cand_sha,
                incumbent_sha=current_sha,
                incumbent_cache=incumbent_cache,
                max_tokens=canary_max_tokens,
                atespace=atespace,
                budget=budget,
            )

            prev_uri = current_uri
            prev_sha = current_sha
            rb_s = 0.0
            if outcome.promoted:
                swaps_accepted += 1
                current_recipe = cand_recipe
                current_uri = f"hf://{staging_repo}"
                current_sha = cand_sha
                # Cache challenger scores under its new incumbent hash
                from py_canary_bank import CanaryTaskScore as _CTS
                incumbent_cache.put(panel_id, current_sha, [_CTS(**d) for d in outcome.challenger_tasks])
                decision = "accepted"
                # Delete previous staging repo if it wasn't the base published repo
                if "/wsp-stage-" in prev_uri or "-exp-" in prev_uri:
                    safe_delete_hf_repo(prev_uri[len("hf://") :])
            else:
                swaps_rejected += 1
                t_rb = time.monotonic()
                guarded_swap("role/coding", prev_uri)
                rb_s = round(time.monotonic() - t_rb, 3)
                budget.steward_rollback_s += rb_s
                if staging_created:
                    safe_delete_hf_repo(staging_repo)
                    staging_created = False
                decision = "rejected_rolled_back"

            rec = {
                "t_s": round(budget.elapsed_s, 2),
                "scheduled_s": tick_s,
                "tick_idx": tick_idx,
                "arm": arm,
                "panel_id": panel_id,
                "decision": decision,
                "reason": outcome.reason,
                "incumbent_sha": prev_sha,
                "challenger_sha": cand_sha,
                "incumbent_total": outcome.incumbent_total,
                "challenger_total": outcome.challenger_total,
                "regressions": outcome.regressions,
                "compile_s": compile_s,
                "upload_s": upload_s,
                "swap_s": swap_s,
                "rollback_s": rb_s,
                "inc_canary_s": inc_wall,
                "chal_canary_s": chal_wall,
                "total_tick_s": round(time.monotonic() - t_tick0, 2),
                "served_mid": mid_models,
                "served_after": _served_model_ids(),
                "swap_res": swap_res,
                "provenance": prov,
            }
            swap_records.append(rec)
            append_jsonl(block_swaps_path, rec)
            post_board_alert(
                BOARD_TELEMETRY_URL,
                f"[M3 {block_id} {arm} t={tick_idx}] {decision} ({outcome.reason}) "
                f"panel={panel_id} {outcome.incumbent_total}->{outcome.challenger_total} "
                f"branch={prov['branch_taken']} tick={rec['total_tick_s']}s",
                tags=["telemetry", "m3-swap", arm],
            )
            print(
                f"  [{block_id} STEWARD t={tick_idx}] {decision} ({outcome.reason}) "
                f"branch={prov['branch_taken']} wall={rec['total_tick_s']}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            swap_errors += 1
            print(f"  [{block_id} STEWARD t={tick_idx}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            try:
                _admin_post(admin_url, {"route": "role/coding", "uri": current_uri})
            except Exception:  # noqa: BLE001
                pass
            if staging_created and f"hf://{staging_repo}" != current_uri:
                safe_delete_hf_repo(staging_repo)
            rec = {
                "t_s": round(budget.elapsed_s, 2),
                "tick_idx": tick_idx,
                "arm": arm,
                "panel_id": panel_id,
                "decision": "error_recovered",
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }
            swap_records.append(rec)
            append_jsonl(block_swaps_path, rec)
        finally:
            _resume_workers()

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futs = [pool.submit(_worker, i) for i in range(worker_count)]
        for tick_idx, tick_s in enumerate(cadence_s):
            while not budget.expired() and budget.elapsed_s < tick_s:
                time.sleep(min(2.0, max(0.1, tick_s - budget.elapsed_s)))
            if budget.expired():
                break
            _run_steward_tick(tick_idx, tick_s)
        for fut in futs:
            fut.result()

    # Clean up final staging repo if block ended on an evolved adapter
    if "/wsp-stage-" in current_uri or "-exp-" in current_uri:
        _admin_post(admin_url, {"route": "role/coding", "uri": STARTING_CODING_URI})
        safe_delete_hf_repo(current_uri[len("hf://") :])

    curve = compute_incumbent_curve_metrics(
        score_events,
        parent_score=parent_score,
        wall_budget_s=wall_budget_s,
        improvement_delta=0.05,
    )
    summary = {
        "block_id": block_id,
        "arm": arm,
        "triplet": triplet,
        "task_name": task_name,
        "parent_score": parent_score,
        "best_score": best_score,
        "delta_vs_parent": round(best_score - parent_score, 6),
        "curve": curve,
        "attempts": attempt_counter,
        "valid_subs": valid_subs,
        "eval_failures": eval_failures,
        "truncations": truncations,
        "http_errors": http_errors,
        "swaps_attempted": swaps_attempted,
        "swaps_accepted": swaps_accepted,
        "swaps_rejected": swaps_rejected,
        "swap_errors": swap_errors,
        "budget": budget.to_dict(),
        "score_events": score_events,
        "swaps": swap_records,
    }
    atomic_write_json(block_summary_path, summary)
    print(
        f"=== BLOCK {block_id} DONE | best={best_score:.5f} (Δ={best_score-parent_score:+.5f}) "
        f"AUC={curve['incumbent_score_auc']:.5f} subs={valid_subs} swaps={swaps_accepted}/{swaps_attempted} ===",
        flush=True,
    )
    return summary


def run_campaign(args: argparse.Namespace) -> int:
    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    prereg = json.loads(Path(args.prereg).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_name = str(prereg["task_name"])
    spec = TASK_SPECS[task_name]
    task_dir = SCRIPT_DIR / "upstream" / "openevolve" / spec["rel_dir"]
    init_code = (task_dir / "initial_program.py").read_text(encoding="utf-8")
    eval_src = (task_dir / "evaluator.py").read_text(encoding="utf-8")

    # Verify immutable task SHA256s match preregistration
    init_sha = hashlib.sha256(init_code.encode("utf-8")).hexdigest()
    eval_sha = hashlib.sha256(eval_src.encode("utf-8")).hexdigest()
    assert init_sha == prereg["initial_program_sha256"], "initial_program.py SHA mismatch!"
    assert eval_sha == prereg["evaluator_sha256"], "evaluator.py SHA mismatch!"

    parent_score = float(prereg["stock_baseline_score"])
    schedule = [tuple(x) for x in prereg.get("latin_square_schedule", THREE_ARM_LATIN_SQUARE)]
    blocks = []
    for block_id, arm, triplet in schedule:
        rec = _run_single_block(
            block_id=block_id,
            arm=arm,
            triplet=triplet,
            task_name=task_name,
            init_code=init_code,
            eval_src=eval_src,
            parent_score=parent_score,
            prereg=prereg,
            out_dir=out_dir,
            proxy_url=args.proxy_url,
            admin_url=args.admin_url,
            atespace=args.atespace,
            worker_count=int(prereg.get("worker_count", 3)),
        )
        blocks.append(rec)

    atomic_write_json(out_dir / "campaign_raw_summary.json", {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prereg": prereg,
        "blocks": blocks,
    })
    print("[CAMPAIGN COMPLETE] All 9 blocks finished.", flush=True)
    return 0


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)

    cal = sub.add_parser("calibrate-canary")
    cal.add_argument("--proxy-url", required=True)
    cal.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    cal.add_argument("--out-json", required=True)

    q = sub.add_parser("qualify")
    q.add_argument("--proxy-url", required=True)
    q.add_argument("--tasks", default="circle_packing,circle_packing_rect,heilbronn_triangle")
    q.add_argument("--seeds", default="901,902,903")
    q.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    q.add_argument("--max-turns", type=int, default=6)
    q.add_argument("--max-tokens", type=int, default=8192)
    q.add_argument("--out-dir", required=True)

    c = sub.add_parser("campaign")
    c.add_argument("--prereg", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--proxy-url", required=True)
    c.add_argument("--admin-url", default="http://127.0.0.1:18081/admin/swap")
    c.add_argument("--atespace", default=os.environ.get("ATE_ATESPACE", "default"))
    return p


if __name__ == "__main__":
    cli = build_cli()
    ns = cli.parse_args()
    if ns.mode == "calibrate-canary":
        raise SystemExit(run_calibrate_canary(ns))
    if ns.mode == "qualify":
        raise SystemExit(run_qualify(ns))
    if ns.mode == "campaign":
        raise SystemExit(run_campaign(ns))
    raise SystemExit(2)
