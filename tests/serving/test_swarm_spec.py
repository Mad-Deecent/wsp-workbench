"""Unit and integration tests for `wsp-swarm/v1` (`SwarmSpec`) and `ResolvedRoleRoster`."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from wsp_workbench.evolution.legion import (
    compile_ensemble_to_legion_spec,
    compile_swarm_to_legion_spec,
)
from wsp_workbench.evolution.runner import (
    GeneratorSpec,
    RunSpec,
    build_openevolve_config,
)
from wsp_workbench.serving.ensemble import (
    CanaryGateSpec,
    EnsembleRoleSpec,
    EnsembleSpec,
    LevelABoundsSpec,
    RoleAdaptationSpec,
    save_ensemble,
)
from wsp_workbench.serving.proxy import BackendConfig
from wsp_workbench.serving.swarm import (
    SWARM_SCHEMA_VERSION,
    SwarmSpec,
    load_swarm,
    load_swarm_input,
    resolve_role_roster,
    save_swarm,
)
from wsp_workbench.weights.schema import BaseModelSpec


def _make_ensemble(
    name: str,
    *,
    model_id: str = "Qwen/Qwen3-8B",
    include_mutable: bool = False,
) -> EnsembleSpec:
    coding_adapt = (
        RoleAdaptationSpec(
            mode="mutable",
            level_a=LevelABoundsSpec(enabled=True, weight_min=0.1, weight_max=1.8, max_weight_step=0.2),
            canary=CanaryGateSpec(suite_ref="canaries/coding.jsonl", max_truncations=0, min_pass_rate=0.75),
        )
        if include_mutable
        else RoleAdaptationSpec(mode="frozen")
    )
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
                adaptation=coding_adapt,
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


def test_single_ensemble_swarm_roundtrip_and_strict_schema(tmp_path: Path) -> None:
    ens = _make_ensemble("alpha", include_mutable=True)
    swarm = SwarmSpec.from_ensemble(ens)
    assert swarm.schema_version == SWARM_SCHEMA_VERSION
    assert swarm.is_single_ensemble is True
    assert swarm.single_ensemble == ens
    assert swarm.role_route_map() == ens.role_route_map()
    assert list(swarm.role_route_map().items()) == [
        ("coding", "role/coding"),
        ("critic", "role/critic"),
    ]
    assert swarm.compile_role_prompts() == ens.compile_role_prompts()
    assert swarm.frozen_roles() == ["critic"]
    assert swarm.mutable_roles() == ["coding"]

    yaml_path = tmp_path / "swarm.yaml"
    json_path = tmp_path / "swarm.json"
    save_swarm(swarm, yaml_path)
    save_swarm(swarm, json_path)
    assert load_swarm(yaml_path).canonical_sha256() == swarm.canonical_sha256()
    assert load_swarm(json_path).canonical_sha256() == swarm.canonical_sha256()

    # Runner-specific fields MUST be rejected on both SwarmSpec and EnsembleSpec.
    for bad_key, bad_val in (
        ("synthesizer", "coding"),
        ("synthesizer_role", "coding"),
        ("until", "10m"),
        ("iterations", 5),
    ):
        raw_swarm = swarm.model_dump(mode="json")
        raw_swarm[bad_key] = bad_val
        with pytest.raises(ValidationError):
            SwarmSpec.model_validate(raw_swarm)

        raw_ens = ens.model_dump(mode="json")
        raw_ens[bad_key] = bad_val
        with pytest.raises(ValidationError):
            EnsembleSpec.model_validate(raw_ens)


def test_multi_ensemble_swarm_namespaces_colliding_roles_and_is_order_invariant() -> None:
    ens_a = _make_ensemble("alpha", include_mutable=True)
    ens_b = _make_ensemble("beta", include_mutable=False)
    s1 = SwarmSpec(name="dual-swarm", ensembles=[ens_a, ens_b])
    s2 = SwarmSpec(name="dual-swarm", ensembles=[ens_b, ens_a])

    assert s1.is_single_ensemble is False
    with pytest.raises(ValueError, match="expected exactly 1"):
        _ = s1.single_ensemble

    assert s1.canonical_sha256() == s2.canonical_sha256()
    assert s1.role_route_map() == {
        "alpha/coding": "ensemble/alpha/role/coding",
        "alpha/critic": "ensemble/alpha/role/critic",
        "beta/coding": "ensemble/beta/role/coding",
        "beta/critic": "ensemble/beta/role/critic",
    }
    assert s1.frozen_roles() == ["alpha/critic", "beta/coding", "beta/critic"]
    assert s1.mutable_roles() == ["alpha/coding"]

    prompts = dict(s1.compile_role_prompts())
    assert sorted(prompts.keys()) == [
        "alpha/coding",
        "alpha/critic",
        "beta/coding",
        "beta/critic",
    ]
    assert "[Ensemble: alpha]" in prompts["alpha/coding"]
    assert "{program}" in prompts["alpha/coding"]
    assert "sol.py" in prompts["alpha/coding"].format(program="sol.py")

    pcfg = s1.compile_proxy_config(
        backends=[BackendConfig(url="http://127.0.0.1:8000/v1", remote_hf_passthrough=True)],
        max_loras_per_backend=4,
    )
    assert pcfg.base_model == "Qwen/Qwen3-8B"
    assert sorted(pcfg.routes.keys()) == [
        "ensemble/alpha/role/coding",
        "ensemble/alpha/role/critic",
        "ensemble/beta/role/coding",
        "ensemble/beta/role/critic",
    ]
    assert pcfg.routes["ensemble/alpha/role/coding"].mutable is True
    assert pcfg.routes["ensemble/beta/role/coding"].mutable is False

    # Duplicate ensemble names must fail closed.
    with pytest.raises(ValidationError, match="Duplicate ensemble name"):
        SwarmSpec(name="dup-swarm", ensembles=[ens_a, _make_ensemble("alpha")])

    # Mismatched base_model IDs must fail closed when compiling to one Cartridge Proxy.
    ens_other_base = _make_ensemble("gamma", model_id="meta-llama/Llama-3-8B")
    s_mixed = SwarmSpec(name="mixed-base", ensembles=[ens_a, ens_other_base])
    with pytest.raises(ValueError, match="multiple base_model IDs"):
        s_mixed.compile_proxy_config(
            backends=[BackendConfig(url="http://127.0.0.1:8000/v1")]
        )


def test_load_swarm_input_and_unified_roster_resolution(tmp_path: Path) -> None:
    ens = _make_ensemble("alpha")
    ens_path = tmp_path / "ens.yaml"
    swarm_path = tmp_path / "swarm.yaml"
    save_ensemble(ens, ens_path)
    save_swarm(SwarmSpec.from_ensemble(ens), swarm_path)

    with pytest.raises(ValueError, match="at most one"):
        load_swarm_input(swarm_path=swarm_path, ensemble_path=ens_path)

    s_from_ens, kind_ens = load_swarm_input(ensemble_path=ens_path)
    s_from_sw, kind_sw = load_swarm_input(swarm_path=swarm_path)
    assert kind_ens == "ensemble"
    assert kind_sw == "swarm"
    assert s_from_ens is not None and s_from_sw is not None
    assert s_from_ens.canonical_sha256() == s_from_sw.canonical_sha256()
    assert load_swarm_input() == (None, None)

    # Hardcoded `3` sentinel is gone: explicit swarm_agents=3 with a 2-role Ensemble fails closed.
    with pytest.raises(ValueError, match="does not match swarm_agents=3"):
        resolve_role_roster(swarm=s_from_sw, swarm_agents=3)

    # Explicit role_counts expands deterministically and sizes agent_count.
    r_exp = resolve_role_roster(
        swarm=s_from_sw,
        role_counts={"coding": 2, "critic": 1},
        synthesizer_role="critic",
    )
    assert r_exp.agent_count == 3
    assert r_exp.expanded_names == ["coding", "coding", "critic"]
    assert r_exp.synthesizer_role == "critic"
    assert r_exp.synthesizer_model == "role/critic"

    # Unknown keys fail closed with clear messages.
    with pytest.raises(ValueError, match="not declared in ensemble"):
        resolve_role_roster(swarm=s_from_sw, synthesizer_role="ghost")
    with pytest.raises(ValueError, match="Unknown role_counts keys"):
        resolve_role_roster(swarm=s_from_sw, role_counts={"ghost": 1})
    with pytest.raises(ValueError, match="not declared in ensemble"):
        resolve_role_roster(swarm=s_from_sw, role_models={"ghost": "m-x"})
    with pytest.raises(ValueError, match="requires swarm_path or ensemble_path"):
        resolve_role_roster(synthesizer_role="coding")

    # Multi-ensemble roster uses namespaced role keys.
    dual = SwarmSpec(name="dual", ensembles=[_make_ensemble("alpha"), _make_ensemble("beta")])
    r_dual = resolve_role_roster(
        swarm=dual,
        role_counts={"alpha/coding": 2, "beta/critic": 1},
        synthesizer_role="beta/critic",
    )
    assert r_dual.agent_count == 3
    assert r_dual.expanded_names == ["alpha/coding", "alpha/coding", "beta/critic"]
    assert r_dual.synthesizer_model == "ensemble/beta/role/critic"


def test_compile_swarm_to_legion_spec_single_and_multi() -> None:
    ens_a = _make_ensemble("alpha")
    ens_b = _make_ensemble("beta")
    from_ens = yaml.safe_load(
        compile_ensemble_to_legion_spec(
            ens_a,
            task="verify proofs",
            proxy_url="http://127.0.0.1:18080/v1",
            tier="quick",
            role_counts={"coding": 2, "critic": 1},
        )
    )
    from_swarm = yaml.safe_load(
        compile_swarm_to_legion_spec(
            SwarmSpec.from_ensemble(ens_a),
            task="verify proofs",
            proxy_url="http://127.0.0.1:18080/v1",
            tier="quick",
            role_counts={"coding": 2, "critic": 1},
        )
    )
    assert from_ens == from_swarm
    assert "synthesizer" not in json.dumps(from_swarm)

    dual = SwarmSpec(name="dual", ensembles=[ens_a, ens_b])
    dual_doc = yaml.safe_load(
        compile_swarm_to_legion_spec(
            dual,
            task="multi team",
            proxy_url="http://127.0.0.1:18080/v1",
            tier="quick",
        )
    )
    assert "synthesizer" not in json.dumps(dual_doc)
    assert dual_doc["agents"]["roles"]["alpha/coding"] == {
        "count": 1,
        "model": "ensemble/alpha/role/coding",
    }
    assert dual_doc["agents"]["roles"]["beta/critic"] == {
        "count": 1,
        "model": "ensemble/beta/role/critic",
    }
    assert dual_doc["workers"]["agents_per_worker"] == 4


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
