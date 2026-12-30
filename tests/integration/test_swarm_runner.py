"""Integration tests for `wsp-swarm/v1` routing through `runner.py` and `run_ensemble_eval.py`."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from wsp_workbench.evolution.runner import (
    GeneratorSpec,
    RunSpec,
    build_openevolve_config,
)
from wsp_workbench.serving.ensemble import (
    EnsembleRoleSpec,
    EnsembleSpec,
    save_ensemble,
)
from wsp_workbench.serving.swarm import SwarmSpec, save_swarm
from wsp_workbench.weights.schema import BaseModelSpec


def _make_ensemble(name: str, *, model_id: str = "Qwen/Qwen3-8B") -> EnsembleSpec:
    return EnsembleSpec(
        name=name,
        description=f"Ensemble {name}",
        base_model=BaseModelSpec(model_id=model_id, arch="qwen3", num_layers=36, revision="rev-1"),
        roles={
            "coding": EnsembleRoleSpec(
                adapter_id=f"hf://org/{name}-coding-r16",
                summary=f"Coding for {name}",
                use_for=["implementation"],
                avoid_for=["gating"],
                budget_share=0.7,
            ),
            "critic": EnsembleRoleSpec(
                adapter_id=f"hf://org/{name}-critic-r16",
                summary=f"Critique for {name}",
                use_for=["review"],
                avoid_for=["bulk edits"],
                budget_share=0.3,
            ),
        },
    )


def test_runner_swarm_and_ensemble_equivalence(tmp_path: Path) -> None:
    ens = _make_ensemble("alpha")
    ens_path = tmp_path / "ens.yaml"
    swarm_path = tmp_path / "swarm.yaml"
    save_ensemble(ens, ens_path)
    save_swarm(SwarmSpec.from_ensemble(ens), swarm_path)

    prog = tmp_path / "sol.py"
    prog.write_text("def solve(): return 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")

    cfg_ens = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            generator=GeneratorSpec(
                mode="swarm",
                base_url="http://127.0.0.1:8000/v1",
                ensemble_path=ens_path,
                synthesizer_role="critic",
            ),
        )
    )
    cfg_sw = build_openevolve_config(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            generator=GeneratorSpec(
                mode="swarm",
                base_url="http://127.0.0.1:8000/v1",
                swarm_path=swarm_path,
                synthesizer_role="critic",
            ),
        )
    )
    f_ens = cfg_ens.llm.models[0].init_client
    f_sw = cfg_sw.llm.models[0].init_client
    assert f_ens == f_sw
    assert f_ens.swarm_agents == 2  # type: ignore[union-attr]
    assert f_ens.role_models == {"coding": "role/coding", "critic": "role/critic"}  # type: ignore[union-attr]
    assert f_ens.synthesizer_model == "role/critic"  # type: ignore[union-attr]

    # Passing explicit swarm_agents=3 with a 2-role Ensemble must now fail closed (no `!= 3` sentinel).
    with pytest.raises(ValueError, match="does not match swarm_agents=3"):
        build_openevolve_config(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                generator=GeneratorSpec(
                    mode="swarm",
                    base_url="http://127.0.0.1:8000/v1",
                    swarm_path=swarm_path,
                    swarm_agents=3,
                ),
            )
        )


def test_run_ensemble_eval_swarm_and_ensemble_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    import run_ensemble_eval as ree

    ens_a = _make_ensemble("alpha")
    ens_b = _make_ensemble("beta")
    ens_path = tmp_path / "ens.yaml"
    swarm_single_path = tmp_path / "swarm_single.yaml"
    swarm_dual_path = tmp_path / "swarm_dual.yaml"
    save_ensemble(ens_a, ens_path)
    save_swarm(SwarmSpec.from_ensemble(ens_a), swarm_single_path)
    dual = SwarmSpec(name="dual", ensembles=[ens_a, ens_b])
    save_swarm(dual, swarm_dual_path)

    # expected_cartridge_names handles both EnsembleSpec and multi-Ensemble SwarmSpec.
    exact_ens, _ = ree.expected_cartridge_names(ens_a, remote_hf_passthrough=True)
    exact_sw1, _ = ree.expected_cartridge_names(
        SwarmSpec.from_ensemble(ens_a), remote_hf_passthrough=True
    )
    assert exact_ens == exact_sw1
    exact_dual, _ = ree.expected_cartridge_names(dual, remote_hf_passthrough=True)
    assert sorted(exact_dual.keys()) == [
        "ensemble/alpha/role/coding",
        "ensemble/alpha/role/critic",
        "ensemble/beta/role/coding",
        "ensemble/beta/role/critic",
    ]
    assert len(set(exact_dual.values())) == 4

    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")
    common: dict[str, Any] = {
        "initial_program": prog,
        "evaluator": ev,
        "model_revision": "rev-1",
        "image_digest": "sha256:x",
        "sandbox": "local",
        "eval_sandbox": "none",
        "allow_dirty": True,
        "require_trace_verification": False,
    }

    with pytest.raises(ValueError, match="exactly one"):
        ree.run_ensemble_eval(
            **common,
            out_dir=tmp_path / "both_sw_ens",
            swarm_path=swarm_single_path,
            ensemble_path=ens_path,
        )

    captured: list[Any] = []

    def _fake_run(spec: Any) -> dict[str, Any]:
        captured.append(spec)
        return {"best_score": 1.0, "proxy_stats": {"requests": 0}}

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolve", _fake_run)

    res_ens = ree.run_ensemble_eval(
        **common,
        out_dir=tmp_path / "out_ens",
        ensemble_path=ens_path,
        synthesizer_role="critic",
    )
    res_sw = ree.run_ensemble_eval(
        **common,
        out_dir=tmp_path / "out_sw",
        swarm_path=swarm_single_path,
        synthesizer_role="critic",
    )
    assert res_ens["manifest"]["config"]["arm_kind"] == res_sw["manifest"]["config"]["arm_kind"] == "ensemble"
    assert res_ens["manifest"]["config"]["ensemble_sha256"] == res_sw["manifest"]["config"]["ensemble_sha256"]
    assert res_ens["manifest"]["config"]["swarm_agents"] == res_sw["manifest"]["config"]["swarm_agents"] == 2
    assert captured[0].generator.ensemble_path == ens_path
    assert captured[0].generator.swarm_path is None
    assert captured[1].generator.swarm_path == swarm_single_path
    assert captured[1].generator.ensemble_path is None

    res_dual = ree.run_ensemble_eval(
        **common,
        out_dir=tmp_path / "out_dual",
        swarm_path=swarm_dual_path,
        synthesizer_role="beta/critic",
    )
    assert res_dual["manifest"]["config"]["arm_kind"] == "swarm"
    assert res_dual["manifest"]["config"]["swarm_sha256"] == dual.canonical_sha256()
    assert res_dual["manifest"]["config"]["swarm_agents"] == 4
