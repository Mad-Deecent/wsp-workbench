"""Unit tests for expanded upstream_battery.py and reusable run_battery.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    path = _SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"evoswarm_script_{name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_upstream_catalog_coverage_and_pure_numpy_filter() -> None:
    ub = _load_script("upstream_battery")
    assert len(ub.CATALOG["openevolve"]["items"]) >= 12
    assert len(ub.CATALOG["legion"]["items"]) >= 7

    pure = ub.filter_items("openevolve", pure_numpy=True)
    assert "k_module_problem" in pure
    assert "alphaevolve_math_problems/heilbronn_triangle" in pure
    assert "alphaevolve_math_problems/kissing_number" in pure
    assert "alphaevolve_math_problems/circle_packing_rect" in pure
    assert "alphaevolve_math_problems/third_autocorr_ineq" not in pure
    assert "rust_adaptive_sort" not in pure
    assert "signal_processing" not in pure
    assert "algotune/lu_factorization" not in pure
    assert all(set(v["deps"]) <= {"numpy"} for v in pure.values())


def test_upstream_verify_handles_synthetic_oe_and_legion(tmp_path: Path) -> None:
    ub = _load_script("upstream_battery")

    # Synthetic OpenEvolve k_module_problem
    oe_dir = tmp_path / "openevolve" / "k_module_problem"
    oe_dir.mkdir(parents=True)
    (oe_dir / "initial_program.py").write_text("VALUE = 0.25\n", encoding="utf-8")
    (oe_dir / "evaluator.py").write_text(
        "import importlib.util\n"
        "def evaluate(p):\n"
        "    s = importlib.util.spec_from_file_location('m', p)\n"
        "    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)\n"
        "    return {'combined_score': m.VALUE}\n",
        encoding="utf-8",
    )

    # Synthetic Legion experiment with ${VAR:-default} bash placeholders
    leg_dir = tmp_path / "legion" / "smallmath"
    leg_dir.mkdir(parents=True)
    (leg_dir / "team.yaml").write_text(
        "name: team-${N:-4}\n"
        "mode: team\n"
        "task:\n"
        "  repo: HuggingFaceSwarms/SmallMath\n"
        "  selector: smallmath-${TASK_ID:-0015}\n"
        "resources:\n"
        "  message_board:\n"
        "    channels: [general]\n",
        encoding="utf-8",
    )

    res = ub.verify_fetched(tmp_path, sandbox="none")
    assert res["all_passed"] is True
    assert res["openevolve"][0]["baseline_score"] == 0.25
    assert res["openevolve"][0]["passed"] is True
    assert res["legion"][0]["name"] == "team-4"
    assert res["legion"][0]["task_selector"] == "smallmath-0015"
    assert res["legion"][0]["has_board"] is True
    assert res["legion"][0]["passed"] is True


def test_run_battery_parsers_deltas_and_markdown() -> None:
    rb = _load_script("run_battery")

    assert rb.parse_arm_spec("vllm-small:vllm:m-small") == {
        "name": "vllm-small",
        "mode": "vllm",
        "model": "m-small",
    }
    assert rb.parse_arm_spec("swarm-h:swarm:m-small:m-strong") == {
        "name": "swarm-h",
        "mode": "swarm",
        "model": "m-small",
        "synthesizer_model": "m-strong",
    }
    assert rb.parse_arm_spec('{"name":"x","mode":"swarm","model":"m","role_models":{"a":"b"}}')["role_models"] == {
        "a": "b"
    }
    with pytest.raises(ValueError):
        rb.parse_arm_spec("bad:spec")

    m = rb.compute_delta_metrics(0.25, 0.75, 200000)
    assert m == {"delta": 0.5, "delta_per_100k": 0.25}
    assert rb.compute_delta_metrics(0.25, 0.75, 0)["delta_per_100k"] is None

    md = rb.render_markdown_report(
        {
            "max_token_budget": 100000,
            "num_islands": 1,
            "eval_sandbox": "substrate",
            "runs": [
                {
                    "task": "k_module_problem",
                    "arm": "vllm-small",
                    "mode": "vllm",
                    "baseline_score": 0.25,
                    "best_score": 0.75,
                    "delta": 0.5,
                    "total_tokens": 50000,
                    "delta_per_100k": 1.0,
                    "wall_seconds": 12.3,
                    "status": "ok",
                }
            ],
        }
    )
    assert "| `k_module_problem` | `vllm-small` | `vllm` |" in md
    assert "+1.0000" in md
