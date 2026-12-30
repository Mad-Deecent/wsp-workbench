"""Integration tests for `wsp-swarm/v1` routing through `runner.py` and `run_ensemble_eval.py`."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from openevolve.config import Config as OpenEvolveConfig

from wsp_workbench.evolution.runner import (
    GeneratorSpec,
    RunSpec,
    _resolve_session_config_inputs,
    build_openevolve_config,
    run_evolve,
)
from wsp_workbench.evolution.session import (
    RunSession,
    SessionDriftError,
    git_provenance,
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


def test_run_session_config_sha256_detects_swarm_spec_drift_on_resume(tmp_path: Path) -> None:
    ens_a = _make_ensemble("alpha")
    ens_b = _make_ensemble("beta")
    ens_path = tmp_path / "ens.yaml"
    swarm_v1_path = tmp_path / "swarm_v1.yaml"
    swarm_renamed_path = tmp_path / "swarm_renamed.yaml"
    swarm_dual_path = tmp_path / "swarm_dual.yaml"
    save_ensemble(ens_a, ens_path)
    sw_v1 = SwarmSpec.from_ensemble(ens_a)
    sw_renamed = SwarmSpec.from_ensemble(ens_a, name="alpha-renamed")
    sw_dual = SwarmSpec(name="dual", ensembles=[ens_a, ens_b])
    save_swarm(sw_v1, swarm_v1_path)
    save_swarm(sw_renamed, swarm_renamed_path)
    save_swarm(sw_dual, swarm_dual_path)

    prog = tmp_path / "sol.py"
    prog.write_text("def solve(): return 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")
    probe_cfg = OpenEvolveConfig()

    def _sha_for(swarm: SwarmSpec, *, swarm_p: Path | None = None, ens_p: Path | None = None) -> tuple[str, dict[str, Any]]:
        spec = RunSpec(
            initial_program=prog,
            evaluator=ev,
            generator=GeneratorSpec(
                mode="swarm",
                base_url="http://127.0.0.1:8000/v1",
                swarm_path=swarm_p,
                ensemble_path=ens_p,
            ),
        )
        return _resolve_session_config_inputs(
            spec=spec,
            prog_path=prog,
            eval_path=ev,
            cfg_path=None,
            probe_cfg=probe_cfg,
            effective_eval_sandbox="none",
            resolved_swarm=swarm,
            resolved_roster=None,
            resolved_role_models=swarm.role_route_map(),
            resolved_synth_model="",
            resolved_synth_role="",
            backend_upstream="http://127.0.0.1:8000/v1",
        )

    sha_ens, inputs_ens = _sha_for(sw_v1, ens_p=ens_path)
    sha_v1, inputs_v1 = _sha_for(sw_v1, swarm_p=swarm_v1_path)
    sha_renamed, _ = _sha_for(sw_renamed, swarm_p=swarm_renamed_path)
    sha_dual, _ = _sha_for(sw_dual, swarm_p=swarm_dual_path)

    # Wrapping the same EnsembleSpec produces identical config_sha256 regardless of --ensemble vs --swarm.
    assert sha_ens == sha_v1
    assert inputs_v1["swarm_sha256"] == sw_v1.canonical_sha256()
    assert inputs_v1["ensemble_sha256"] == ens_a.canonical_sha256()
    assert inputs_ens["swarm_sha256"] == sw_v1.canonical_sha256()

    # Renaming the Swarm or adding a second Ensemble must alter config_sha256.
    assert sha_renamed != sha_v1
    assert sha_dual != sha_v1

    # Full fail-closed resume check through run_evolve: changing swarm_path content raises SessionDriftError.
    session_dir = tmp_path / "session"
    cur_git = git_provenance(Path.cwd())
    ckpt_rel = "checkpoints/checkpoint_1"
    prog_dir = session_dir / ckpt_rel / "programs"
    prog_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / ckpt_rel / "metadata.json").write_text(
        '{"last_iteration": 1, "token_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}\n',
        encoding="utf-8",
    )
    (prog_dir / "p1.json").write_text('{"id": "p1", "code": "x = 1\\n"}\n', encoding="utf-8")
    spec_v1 = RunSpec(
        initial_program=prog,
        evaluator=ev,
        out_dir=tmp_path / "out",
        generator=GeneratorSpec(
            mode="swarm",
            base_url="http://127.0.0.1:8000/v1",
            swarm_path=swarm_v1_path,
        ),
    )
    sha_live, inputs_live = _resolve_session_config_inputs(
        spec=spec_v1,
        prog_path=prog.resolve(),
        eval_path=ev.resolve(),
        cfg_path=None,
        probe_cfg=probe_cfg,
        effective_eval_sandbox="none",
        resolved_swarm=sw_v1,
        resolved_roster=None,
        resolved_role_models=sw_v1.role_route_map(),
        resolved_synth_model="",
        resolved_synth_role="",
        backend_upstream="http://127.0.0.1:8000/v1",
    )
    sess = RunSession.create(
        session_dir,
        config_sha256=sha_live,
        git_sha=cur_git.git_sha,
        dirty=cur_git.dirty,
        resolved_inputs=inputs_live,
    )
    seg_trace = sess.allocate_segment_trace("seg-1")
    seg_trace.events_jsonl.write_text("", encoding="utf-8")
    sess.commit_segment(
        run_id="seg-1",
        trace=seg_trace,
        iterations_delta=1,
        checkpoint_path=ckpt_rel,
        token_source="proxy",
        usage_delta={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        raw_openevolve_totals={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        started_at="2026-12-30T00:00:00Z",
        finished_at="2026-12-30T00:01:00Z",
        status="completed",
        proxy_complete=True,
    )

    with pytest.raises(SessionDriftError):
        run_evolve(
            RunSpec(
                initial_program=prog,
                evaluator=ev,
                out_dir=tmp_path / "out_resume",
                resume_from=session_dir,
                strict_resume=False,
                generator=GeneratorSpec(
                    mode="swarm",
                    base_url="http://127.0.0.1:8000/v1",
                    swarm_path=swarm_dual_path,
                ),
            )
        )
