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


def _make_ensemble(
    name: str,
    *,
    model_id: str = "Qwen/Qwen3-8B",
    revision: str | None = "rev-1",
) -> EnsembleSpec:
    return EnsembleSpec(
        name=name,
        description=f"Ensemble {name}",
        base_model=BaseModelSpec(model_id=model_id, arch="qwen3", num_layers=36, revision=revision),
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


def test_swarm_arm_control_equivalence_and_zero_candidate_recovery(tmp_path: Path) -> None:
    import json

    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    import run_ensemble_eval as ree

    ens_a = _make_ensemble("alpha")
    ens_b = _make_ensemble("beta")
    dual = SwarmSpec(name="dual", ensembles=[ens_a, ens_b])
    dual_other_rev = SwarmSpec(
        name="dual",
        ensembles=[_make_ensemble("alpha", revision="rev-2"), _make_ensemble("beta", revision="rev-2")],
    )
    ens_c = _make_ensemble("gamma")
    dual_other_prompts = SwarmSpec(name="dual-other", ensembles=[ens_a, ens_c])

    def _manifest_for(sw: SwarmSpec) -> dict[str, Any]:
        return {
            "seed": 42,
            "model_revision": "rev-1",
            "image_digest": "sha256:img",
            "config": {
                "arm_kind": "swarm",
                "swarm_name": sw.name,
                "swarm_sha256": sw.canonical_sha256(),
                "config_file_sha256": "c" * 64,
                "evaluator_sha256": "e" * 64,
                "initial_program_sha256": "p" * 64,
                "iterations": 2,
                "enable_thinking": False,
                "mode": "swarm",
                "sandbox": "local",
                "eval_sandbox": "none",
                "eval_image": "python:3.12-slim",
                "max_token_budget": 1000,
                "msgboard": False,
                "synthesizer_role": "",
                "swarm_agents": 4,
                "role_counts": None,
                "adaptation_arm": "static",
            },
        }

    m1 = _manifest_for(dual)
    m2 = _manifest_for(dual)
    res_eq = ree.verify_control_equivalence([m1, m2], swarm_specs=[dual, dual])
    assert res_eq["passed"] is True
    assert res_eq["arms_checked"] == 2

    # Missing swarm_specs fails closed for arm_kind='swarm'.
    with pytest.raises(ValueError, match="requires ensemble_specs or swarm_specs"):
        ree.verify_control_equivalence([m1, m2])

    # Tampered swarm_sha256 fails closed.
    m_bad_sha = json.loads(json.dumps(m2))
    m_bad_sha["config"]["swarm_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="swarm_specs SHA mismatch"):
        ree.verify_control_equivalence([m1, m_bad_sha], swarm_specs=[dual, dual])

    # Differing compiled role prompts fail closed.
    with pytest.raises(ValueError, match="ensemble.role_prompts"):
        ree.verify_control_equivalence(
            [m1, _manifest_for(dual_other_prompts)],
            swarm_specs=[dual, dual_other_prompts],
        )

    # Differing base_model revisions across arms fail closed.
    with pytest.raises(ValueError, match="ensemble.base_model"):
        ree.verify_control_equivalence(
            [m1, _manifest_for(dual_other_rev)],
            swarm_specs=[dual, dual_other_rev],
        )

    # Zero-candidate recovery supports arm_kind='swarm' and rejects SHA mismatch.
    swarm_path = tmp_path / "dual_swarm.yaml"
    other_swarm_path = tmp_path / "other_swarm.yaml"
    save_swarm(dual, swarm_path)
    save_swarm(dual_other_prompts, other_swarm_path)

    rec_dir = tmp_path / "rec_swarm"
    tdir = rec_dir / "traces" / "run1"
    ldir = rec_dir / "run" / "logs"
    tdir.mkdir(parents=True)
    ldir.mkdir(parents=True)
    (rec_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dirty": False,
                "seed": 42,
                "git_sha": "abc1234",
                "config": {
                    "arm_kind": "swarm",
                    "swarm_sha256": dual.canonical_sha256(),
                    "iterations": 2,
                    "manage_proxy": False,
                    "proxy_remote_hf_passthrough": False,
                    "mode": "swarm",
                    "sandbox": "local",
                    "eval_sandbox": "none",
                },
            }
        ),
        encoding="utf-8",
    )
    spans = [
        {
            "name": "evoswarm.eval.candidate",
            "evoswarm.eval_phase": "preflight",
            "evoswarm.run_id": "r1",
            "wsp.run_id": "r1",
            "score": 1.0,
            "eval_failed": False,
        },
        {
            "name": "wsp.auth_proxy.request",
            "wsp.run_id": "r1",
            "model": "ensemble/alpha/role/coding",
            "status_code": 200,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
        {
            "name": "wsp.auth_proxy.request",
            "wsp.run_id": "r1",
            "model": "ensemble/beta/role/critic",
            "status_code": 200,
            "prompt_tokens": 12,
            "completion_tokens": 6,
            "total_tokens": 18,
        },
    ]
    (tdir / "events.jsonl").write_text(
        "\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8"
    )
    (ldir / "openevolve_1.log").write_text(
        "WARNING - Iteration 1 error [full_rewrite]: No valid code found in response | tokens: 15\n"
        "WARNING - Iteration 2 error [full_rewrite]: No valid code found in response | tokens: 18\n"
        "ERROR - None of the 2 iterations produced a candidate program. Last error: No valid code found in response\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="swarm_path is required"):
        ree.recover_zero_candidate_eval_result(rec_dir, require_remote_parity=False)

    with pytest.raises(ValueError, match="Swarm SHA mismatch"):
        ree.recover_zero_candidate_eval_result(
            rec_dir, swarm_path=other_swarm_path, require_remote_parity=False
        )

    rec = ree.recover_zero_candidate_eval_result(
        rec_dir, swarm_path=swarm_path, require_remote_parity=False
    )
    assert rec["run_summary"]["outcome_status"] == "completed_zero_valid_candidates"
    assert rec["trace_model_assertion"]["passed"] is True
    assert rec["trace_model_assertion"]["arm_kind"] == "swarm"


def test_run_evolve_uses_single_swarm_snapshot_across_hashing_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    ens_orig = _make_ensemble("alpha")
    sw_orig = SwarmSpec.from_ensemble(ens_orig)
    ens_mutated = _make_ensemble("mutated")
    sw_mutated = SwarmSpec.from_ensemble(ens_mutated)
    swarm_path = tmp_path / "swarm.yaml"
    save_swarm(sw_orig, swarm_path)

    prog = tmp_path / "sol.py"
    prog.write_text("def solve(): return 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")

    # Mutate swarm.yaml on disk immediately after config_sha256 hashing occurs.
    from wsp_workbench.evolution import runner as runner_mod

    orig_resolve_session = runner_mod._resolve_session_config_inputs
    recorded_shas: list[str] = []

    def _mutating_resolve_session(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        sha, inputs = orig_resolve_session(**kwargs)
        recorded_shas.append(inputs["swarm_sha256"])
        save_swarm(sw_mutated, swarm_path)
        return sha, inputs

    captured_cfg: list[Any] = []

    def _fake_run_evolution(**kwargs: Any) -> Any:
        captured_cfg.append(kwargs["config"])
        return SimpleNamespace(best_score=2.0, metrics={"combined_score": 2.0}, best_program=None)

    monkeypatch.setattr(runner_mod, "_resolve_session_config_inputs", _mutating_resolve_session)
    monkeypatch.setattr(runner_mod, "run_evolution", _fake_run_evolution)

    session_dir = tmp_path / "session"
    summary = run_evolve(
        RunSpec(
            initial_program=prog,
            evaluator=ev,
            iterations=1,
            out_dir=tmp_path / "out",
            session_dir=session_dir,
            generator=GeneratorSpec(
                mode="swarm",
                base_url="http://127.0.0.1:8000/v1",
                swarm_path=swarm_path,
                preflight_evaluator=False,
            ),
        )
    )

    assert recorded_shas == [sw_orig.canonical_sha256()]
    assert summary["swarm_sha256"] == sw_orig.canonical_sha256()
    assert summary["swarm_name"] == "alpha"
    fac = captured_cfg[0].llm.models[0].init_client
    assert fac.roles == sw_orig.compile_role_prompts()
    assert fac.role_models == sw_orig.role_route_map()
    assert "mutated" not in str(fac.roles)


def test_run_ensemble_eval_freezes_swarm_snapshot_across_campaign_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    import run_ensemble_eval as ree

    from wsp_workbench.evolution import runner as runner_mod
    from wsp_workbench.serving.swarm import load_swarm

    ens_a = _make_ensemble("alpha")
    ens_b = _make_ensemble("beta")
    sw_orig = SwarmSpec(name="dual", ensembles=[ens_a, ens_b])

    # Mutate only a role prompt summary (same names, same routes, different SHA).
    ens_a_mut = ens_a.model_copy(
        update={
            "roles": {
                **ens_a.roles,
                "coding": ens_a.roles["coding"].model_copy(
                    update={"summary": "POST-OPEN MUTATED PROMPT"}
                ),
            }
        }
    )
    sw_mutated = SwarmSpec(name="dual", ensembles=[ens_a_mut, ens_b])
    assert sw_mutated.canonical_sha256() != sw_orig.canonical_sha256()

    swarm_path = tmp_path / "dual_swarm.yaml"
    save_swarm(sw_orig, swarm_path)
    prog = tmp_path / "sol.py"
    prog.write_text("def solve(): return 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")

    # Mutate swarm.yaml on disk immediately after CampaignSession.open() writes manifest.json.
    orig_open = ree.CampaignSession.open

    def _mutating_open(**kwargs: Any) -> Any:
        session = orig_open(**kwargs)
        save_swarm(sw_mutated, swarm_path)
        return session

    captured_cfg: list[Any] = []

    def _fake_run_evolution(**kwargs: Any) -> Any:
        captured_cfg.append(kwargs["config"])
        return SimpleNamespace(best_score=2.0, metrics={"combined_score": 2.0}, best_program=None)

    monkeypatch.setattr(ree.CampaignSession, "open", _mutating_open)
    monkeypatch.setattr(runner_mod, "run_evolution", _fake_run_evolution)

    out_dir = tmp_path / "campaign_out"
    rec = ree.run_ensemble_eval(
        swarm_path=swarm_path,
        initial_program=prog,
        evaluator=ev,
        out_dir=out_dir,
        model_revision="rev-1",
        image_digest="sha256:x",
        sandbox="local",
        eval_sandbox="none",
        iterations=1,
        allow_dirty=True,
        require_trace_verification=False,
    )

    assert rec["manifest"]["config"]["swarm_sha256"] == sw_orig.canonical_sha256()
    assert rec["run_summary"]["swarm_sha256"] == sw_orig.canonical_sha256()
    assert rec["run_summary"]["swarm_sha256"] != sw_mutated.canonical_sha256()
    fac = captured_cfg[0].llm.models[0].init_client
    assert fac.roles == sw_orig.compile_role_prompts()
    assert "POST-OPEN MUTATED PROMPT" not in str(fac.roles)

    # Auditable frozen snapshot persisted under traces/*/preregistered_swarm.yaml matches preregistered SHA.
    frozen_files = list((out_dir / "traces").glob("*/preregistered_swarm.yaml"))
    assert len(frozen_files) == 1
    assert load_swarm(frozen_files[0]).canonical_sha256() == sw_orig.canonical_sha256()
