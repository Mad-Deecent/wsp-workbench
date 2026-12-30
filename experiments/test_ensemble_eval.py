"""Offline unit tests for `experiments/run_ensemble_eval.py`."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_ensemble_eval as ree  # noqa: E402


def test_verify_parity_fixtures_enforces_invalid_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev = tmp_path / "evaluator.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")
    valid = tmp_path / "valid.py"
    valid.write_text("x = 1\n", encoding="utf-8")
    invalid = tmp_path / "invalid.py"
    invalid.write_text("def bad(:\n", encoding="utf-8")

    # 1. Both pass valid + both fail invalid with equal penalty -> PASS
    def _agree(program_path: Path, evaluator_path: Path, **kw: Any) -> dict[str, Any]:
        del evaluator_path, kw
        if "invalid" in program_path.name:
            return {
                "local_score": -1e9,
                "remote_score": -1e9,
                "local_failed": True,
                "remote_failed": True,
                "delta": 0.0,
                "passed": False,
            }
        return {
            "local_score": 1.0,
            "remote_score": 1.0,
            "local_failed": False,
            "remote_failed": False,
            "delta": 0.0,
            "passed": True,
        }

    monkeypatch.setattr("wsp_workbench.evolution.evaluators.sandboxed.check_evaluator_parity", _agree)
    res_ok = ree.verify_parity_fixtures(
        evaluator_path=ev, valid_program=valid, invalid_program=invalid, backend="docker"
    )
    assert res_ok["passed"] is True
    assert res_ok["invalid"]["agreement_ok"] is True

    # 2. Invalid disagrees (local failed, remote did NOT fail) -> FAIL
    def _disagree_flag(program_path: Path, evaluator_path: Path, **kw: Any) -> dict[str, Any]:
        del evaluator_path, kw
        if "invalid" in program_path.name:
            return {
                "local_score": 0.0,
                "remote_score": 0.0,
                "local_failed": True,
                "remote_failed": False,
                "delta": 0.0,
                "passed": False,
            }
        return {
            "local_score": 1.0,
            "remote_score": 1.0,
            "local_failed": False,
            "remote_failed": False,
            "delta": 0.0,
            "passed": True,
        }

    monkeypatch.setattr(
        "wsp_workbench.evolution.evaluators.sandboxed.check_evaluator_parity", _disagree_flag
    )
    res_bad = ree.verify_parity_fixtures(
        evaluator_path=ev, valid_program=valid, invalid_program=invalid, backend="docker"
    )
    assert res_bad["passed"] is False
    assert res_bad["invalid"]["agreement_ok"] is False

    # 3. Invalid both fail but score delta exceeds tolerance -> FAIL
    def _disagree_score(program_path: Path, evaluator_path: Path, **kw: Any) -> dict[str, Any]:
        del evaluator_path, kw
        if "invalid" in program_path.name:
            return {
                "local_score": -1e9,
                "remote_score": 0.0,
                "local_failed": True,
                "remote_failed": True,
                "delta": 1e9,
                "passed": False,
            }
        return {
            "local_score": 1.0,
            "remote_score": 1.0,
            "local_failed": False,
            "remote_failed": False,
            "delta": 0.0,
            "passed": True,
        }

    monkeypatch.setattr(
        "wsp_workbench.evolution.evaluators.sandboxed.check_evaluator_parity", _disagree_score
    )
    res_bad2 = ree.verify_parity_fixtures(
        evaluator_path=ev, valid_program=valid, invalid_program=invalid, backend="docker"
    )
    assert res_bad2["passed"] is False
    assert res_bad2["invalid"]["agreement_ok"] is False


def test_run_ensemble_eval_rejects_local_backend_when_remote_parity_required(
    tmp_path: Path,
) -> None:
    from wsp_workbench.serving.ensemble import EnsembleRoleSpec, EnsembleSpec, save_ensemble
    from wsp_workbench.weights.schema import BaseModelSpec

    ens_path = tmp_path / "ensemble.yaml"
    save_ensemble(
        EnsembleSpec(
            name="tiny",
            base_model=BaseModelSpec(model_id="base-m", arch="qwen3", num_layers=2),
            roles={
                "orch": EnsembleRoleSpec(
                    adapter_id="hf://org/orch",
                    summary="o",
                    use_for=["plan"],
                    avoid_for=["code"],
                    budget_share=1.0,
                )
            },
        ),
        ens_path,
    )
    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="require_remote_parity=True"):
        ree.run_ensemble_eval(
            ensemble_path=ens_path,
            initial_program=prog,
            evaluator=ev,
            out_dir=tmp_path / "out",
            model_revision="rev-1",
            image_digest="sha256:x",
            sandbox="local",
            eval_sandbox="none",
            require_remote_parity=True,
            allow_dirty=True,
        )
