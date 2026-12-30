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

    # 4. Unexpected DUAL SUCCESS on invalid fixture MUST fail closed!
    def _dual_success_invalid(program_path: Path, evaluator_path: Path, **kw: Any) -> dict[str, Any]:
        del program_path, evaluator_path, kw
        return {
            "local_score": 1.0,
            "remote_score": 1.0,
            "local_failed": False,
            "remote_failed": False,
            "delta": 0.0,
            "passed": True,
        }

    monkeypatch.setattr(
        "wsp_workbench.evolution.evaluators.sandboxed.check_evaluator_parity", _dual_success_invalid
    )
    res_bad3 = ree.verify_parity_fixtures(
        evaluator_path=ev, valid_program=valid, invalid_program=invalid, backend="docker"
    )
    assert res_bad3["passed"] is False
    assert res_bad3["invalid"]["agreement_ok"] is False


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


def test_remote_benchmark_auto_runs_valid_parity_and_tracks_provenance_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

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
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"max_iterations": 1}), encoding="utf-8")

    # 1. Remote eval_sandbox="docker" MUST automatically run valid-fixture parity (even without flag).
    parity_calls: list[str] = []

    def _fail_parity(program_path: Path, evaluator_path: Path, **kw: Any) -> dict[str, Any]:
        del evaluator_path, kw
        parity_calls.append(program_path.name)
        return {
            "local_score": 1.0,
            "remote_score": 0.0,
            "local_failed": False,
            "remote_failed": False,
            "delta": 1.0,
            "passed": False,
        }

    monkeypatch.setattr(
        "wsp_workbench.evolution.evaluators.sandboxed.check_evaluator_parity", _fail_parity
    )
    with pytest.raises(RuntimeError, match="Remote evaluator parity check failed"):
        ree.run_ensemble_eval(
            ensemble_path=ens_path,
            initial_program=prog,
            evaluator=ev,
            config_path=cfg,
            out_dir=tmp_path / "remote_out",
            model_revision="rev-1",
            image_digest="sha256:x",
            sandbox="docker",
            eval_sandbox="docker",
            allow_dirty=True,
        )
    assert parity_calls == ["p.py"]

    # 2. Seed is forwarded into run_evolve and EVERY material config drift fails resume.
    seen_seeds: list[int | None] = []

    def _fake_run_evolve(spec: Any) -> dict[str, Any]:
        seen_seeds.append(spec.seed)
        return {"best_score": 1.0, "seed": spec.seed}

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolve", _fake_run_evolve)
    out_dir = tmp_path / "drift_out"
    base_kwargs: dict[str, Any] = {
        "ensemble_path": ens_path,
        "initial_program": prog,
        "evaluator": ev,
        "config_path": cfg,
        "out_dir": out_dir,
        "model_revision": "rev-1",
        "image_digest": "sha256:x",
        "seed": 77,
        "sandbox": "local",
        "eval_sandbox": "none",
        "msgboard": False,
        "proxy_remote_hf_passthrough": False,
        "eval_image": "python:3.12-slim",
        "enable_thinking": None,
        "require_trace_verification": False,
        "allow_dirty": True,
    }
    res = ree.run_ensemble_eval(**base_kwargs)
    assert seen_seeds == [77]
    assert res["run_summary"]["seed"] == 77

    # Resume rejection for msgboard, proxy_remote_hf_passthrough, eval_image, enable_thinking, seed, base_url, and config file content.
    for key, val in (
        ("msgboard", True),
        ("proxy_remote_hf_passthrough", True),
        ("eval_image", "python:3.13-slim"),
        ("enable_thinking", False),
        ("seed", 88),
        ("base_url", "http://other-backend.local:8000/v1"),
    ):
        with pytest.raises((RuntimeError, ValueError)):
            ree.run_ensemble_eval(**{**base_kwargs, key: val})

    # Malformed or non-HTTP(S) endpoints MUST fail closed before creating manifest.json (no echo or traceback leak).
    import traceback

    with pytest.raises(ValueError, match="Invalid backend URL"):
        ree._sanitize_backend_endpoint("")
    for idx, bad_url in enumerate(
        (
            "//user:dummy@example.invalid/v1",
            "user:dummy@example.invalid/v1",
            "ftp://user:dummy@example.invalid/v1",
            "http://user:dummy@example.invalid:badport/v1",
            "https://user:dummy@example.invalid\uff1a443/v1",
        )
    ):
        bad_out = tmp_path / f"bad_url_{idx}"
        with pytest.raises(ValueError, match="Invalid backend URL") as exc_info:
            ree.run_ensemble_eval(**{**base_kwargs, "out_dir": bad_out, "base_url": bad_url})
        formatted_tb = "".join(
            traceback.format_exception(exc_info.type, exc_info.value, exc_info.tb)
        )
        assert "dummy" not in str(exc_info.value)
        assert "dummy" not in formatted_tb
        assert not (bad_out / "manifest.json").exists()

    # Sanitized backend endpoint strips credentials/query/fragment before recording in manifest.
    cred_out = tmp_path / "cred_out"
    cred_res = ree.run_ensemble_eval(
        **{
            **base_kwargs,
            "out_dir": cred_out,
            "base_url": "https://user:supersecret@api.example.com:8443/v1?token=leak#frag",
        }
    )
    manifest_text = (cred_out / "manifest.json").read_text(encoding="utf-8")
    assert "supersecret" not in manifest_text
    assert "token=leak" not in manifest_text
    assert "frag" not in manifest_text
    assert cred_res["manifest"]["config"]["backend_endpoint"] == "https://api.example.com:8443/v1"

    cfg.write_text(yaml.safe_dump({"max_iterations": 2}), encoding="utf-8")
    with pytest.raises((RuntimeError, ValueError)):
        ree.run_ensemble_eval(**base_kwargs)


def test_mutually_exclusive_arms_and_base_model_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wsp_workbench.serving.ensemble import EnsembleRoleSpec, EnsembleSpec, save_ensemble
    from wsp_workbench.weights.schema import BaseModelSpec

    ens_path = tmp_path / "ensemble.yaml"
    save_ensemble(
        EnsembleSpec(
            name="squad",
            base_model=BaseModelSpec(model_id="org/base-8b", arch="qwen3", num_layers=2),
            roles={
                "coding": EnsembleRoleSpec(
                    adapter_id="hf://org/coding",
                    summary="c",
                    use_for=["code"],
                    avoid_for=["chat"],
                    budget_share=0.6,
                ),
                "orch": EnsembleRoleSpec(
                    adapter_id="hf://org/orch",
                    summary="o",
                    use_for=["plan"],
                    avoid_for=["code"],
                    budget_share=0.4,
                ),
            },
        ),
        ens_path,
    )
    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")
    common: dict[str, Any] = {
        "initial_program": prog,
        "evaluator": ev,
        "model_revision": "main",
        "image_digest": "sha256:x",
        "sandbox": "local",
        "eval_sandbox": "none",
        "allow_dirty": True,
    }

    with pytest.raises(ValueError, match="exactly one"):
        ree.run_ensemble_eval(**common, out_dir=tmp_path / "neither")
    with pytest.raises(ValueError, match="exactly one"):
        ree.run_ensemble_eval(
            **common, out_dir=tmp_path / "both", ensemble_path=ens_path, base_model="org/base-8b"
        )
    with pytest.raises(ValueError, match="cannot enable manage_proxy"):
        ree.run_ensemble_eval(
            **common, out_dir=tmp_path / "bm_proxy", base_model="org/base-8b", manage_proxy=True
        )
    with pytest.raises(ValueError, match="only valid with base_model"):
        ree.run_ensemble_eval(
            **common,
            out_dir=tmp_path / "ens_tmpl",
            ensemble_path=ens_path,
            prompt_template_ensemble=ens_path,
        )

    captured_specs: list[Any] = []

    def _fake_run(spec: Any) -> dict[str, Any]:
        captured_specs.append(spec)
        return {"best_score": 1.0, "proxy_stats": {"requests": 0}}

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolve", _fake_run)
    ree.run_ensemble_eval(
        **common,
        out_dir=tmp_path / "base_matched",
        base_model="org/base-8b",
        prompt_template_ensemble=ens_path,
        synthesizer_role="coding",
        enable_thinking=False,
        require_trace_verification=False,
    )
    gen = captured_specs[0].generator
    assert gen.model == "org/base-8b"
    assert gen.synthesizer_model == "org/base-8b"
    assert gen.role_models == {"coding": "org/base-8b", "orch": "org/base-8b"}
    assert gen.enable_thinking is False
    assert gen.manage_proxy is False
    assert gen.ensemble_path == ens_path


def test_verify_trace_model_ids_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from wsp_workbench.serving.ensemble import EnsembleRoleSpec, EnsembleSpec, save_ensemble
    from wsp_workbench.weights.schema import BaseModelSpec

    ev_path = tmp_path / "events.jsonl"
    cp_path = tmp_path / "cartridge_proxy_events.jsonl"

    # Base model happy path (with exact request count reconciliation)
    ev_path.write_text(
        json.dumps({"name": "wsp.auth_proxy.request", "model": "org/base-8b", "wsp.run_id": "r1"})
        + "\n",
        encoding="utf-8",
    )
    ok_base = ree.verify_trace_model_ids(
        arm_kind="base_model",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_base_model="org/base-8b",
        proxy_requests=1,
        run_id="r1",
    )
    assert ok_base["passed"] is True

    # Base model with leaked role/* route fails
    ev_path.write_text(
        json.dumps({"name": "wsp.auth_proxy.request", "model": "role/coding", "wsp.run_id": "r1"})
        + "\n",
        encoding="utf-8",
    )
    bad_base = ree.verify_trace_model_ids(
        arm_kind="base_model",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_base_model="org/base-8b",
        proxy_requests=1,
        run_id="r1",
    )
    assert bad_base["passed"] is False

    # Base model missing traces when required fails
    missing_base = ree.verify_trace_model_ids(
        arm_kind="base_model",
        events_path=tmp_path / "missing.jsonl",
        cartridge_events_path=cp_path,
        expected_base_model="org/base-8b",
        proxy_requests=1,
        run_id="r1",
        require=True,
    )
    assert missing_base["passed"] is False

    # Partial trace count mismatch fails closed
    ev_path.write_text(
        json.dumps({"name": "wsp.auth_proxy.request", "model": "org/base-8b", "wsp.run_id": "r1"})
        + "\n",
        encoding="utf-8",
    )
    partial_base = ree.verify_trace_model_ids(
        arm_kind="base_model",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_base_model="org/base-8b",
        proxy_requests=2,
        run_id="r1",
    )
    assert partial_base["passed"] is False
    assert any("count mismatch" in f for f in partial_base["failures"])

    # Ensemble exact cartridge identity + swapped adapter regression
    ens = EnsembleSpec(
        name="squad",
        base_model=BaseModelSpec(model_id="org/base-8b", arch="qwen3", num_layers=2),
        roles={
            "coding": EnsembleRoleSpec(
                adapter_id="hf://org/coding",
                summary="c",
                use_for=["code"],
                avoid_for=["chat"],
                budget_share=0.6,
            ),
            "orch": EnsembleRoleSpec(
                adapter_id="hf://org/orch",
                summary="o",
                use_for=["plan"],
                avoid_for=["code"],
                budget_share=0.4,
            ),
        },
    )
    exact, prefixes = ree.expected_cartridge_names(ens, remote_hf_passthrough=True)
    coding_lora = exact["role/coding"]
    orch_lora = exact["role/orch"]
    assert coding_lora != orch_lora

    ev_path.write_text(
        json.dumps({"name": "wsp.auth_proxy.request", "model": "role/coding", "wsp.run_id": "r2"})
        + "\n",
        encoding="utf-8",
    )
    cp_path.write_text(
        json.dumps(
            {
                "name": "wsp.chat.completions",
                "gen_ai.request.model": "role/coding",
                "wsp.cartridge": coding_lora,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ok_ens = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_routes={"role/coding", "role/orch"},
        expected_exact_cartridges=exact,
        expected_cartridge_prefixes=prefixes,
        manage_proxy=True,
        proxy_requests=1,
        run_id="r2",
    )
    assert ok_ens["passed"] is True

    # Swapped cartridge identity (orch adapter served under role/coding) MUST fail closed
    cp_path.write_text(
        json.dumps(
            {
                "name": "wsp.chat.completions",
                "gen_ai.request.model": "role/coding",
                "wsp.cartridge": orch_lora,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    swapped_ens = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_routes={"role/coding", "role/orch"},
        expected_exact_cartridges=exact,
        expected_cartridge_prefixes=prefixes,
        manage_proxy=True,
        proxy_requests=1,
        run_id="r2",
    )
    assert swapped_ens["passed"] is False
    assert any("instead of expected" in f for f in swapped_ens["failures"])

    # Ensemble routing to base cartridge fails
    cp_path.write_text(
        json.dumps(
            {
                "name": "wsp.chat.completions",
                "gen_ai.request.model": "role/coding",
                "wsp.cartridge": "base",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bad_ens = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_routes={"role/coding", "role/orch"},
        expected_exact_cartridges=exact,
        expected_cartridge_prefixes=prefixes,
        manage_proxy=True,
        proxy_requests=1,
        run_id="r2",
    )
    assert bad_ens["passed"] is False

    # Equal-count cross-proxy route mismatch (auth=role/coding vs cp=role/orch) MUST fail closed
    cp_path.write_text(
        json.dumps(
            {
                "name": "wsp.chat.completions",
                "gen_ai.request.model": "role/orch",
                "wsp.cartridge": orch_lora,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cross_mismatch = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_routes={"role/coding", "role/orch"},
        expected_exact_cartridges=exact,
        expected_cartridge_prefixes=prefixes,
        manage_proxy=True,
        proxy_requests=1,
        run_id="r2",
    )
    assert cross_mismatch["passed"] is False
    assert any("Cross-proxy route mismatch" in f for f in cross_mismatch["failures"])

    # Fallback regex MUST reject extra slug segments like role-coding-extra-12345678
    cp_path.write_text(
        json.dumps(
            {
                "name": "wsp.chat.completions",
                "gen_ai.request.model": "role/coding",
                "wsp.cartridge": "role-coding-extra-12345678",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    extra_slug = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_routes={"role/coding", "role/orch"},
        expected_exact_cartridges={},
        expected_cartridge_prefixes=prefixes,
        manage_proxy=True,
        proxy_requests=1,
        run_id="r2",
    )
    assert extra_slug["passed"] is False
    assert any("unexpected cartridge identity" in f for f in extra_slug["failures"])

    # Multiple distinct cartridges under one static route MUST fail closed
    ev2_path = tmp_path / "events2.jsonl"
    ev2_path.write_text(
        (json.dumps({"name": "wsp.auth_proxy.request", "model": "role/coding", "wsp.run_id": "r2"}) + "\n") * 2,
        encoding="utf-8",
    )
    cp_path.write_text(
        json.dumps({"name": "wsp.chat.completions", "gen_ai.request.model": "role/coding", "wsp.cartridge": "role-coding-11111111"})
        + "\n"
        + json.dumps({"name": "wsp.chat.completions", "gen_ai.request.model": "role/coding", "wsp.cartridge": "role-coding-22222222"})
        + "\n",
        encoding="utf-8",
    )
    multi_cart = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev2_path,
        cartridge_events_path=cp_path,
        expected_routes={"role/coding", "role/orch"},
        expected_exact_cartridges={},
        expected_cartridge_prefixes=prefixes,
        manage_proxy=True,
        proxy_requests=2,
        run_id="r2",
    )
    assert multi_cart["passed"] is False
    assert any("multiple distinct cartridges" in f for f in multi_cart["failures"])

    # Bundled recipe route resolves to exact deterministic lora_name
    recipe_ens = EnsembleSpec(
        name="recipe-squad",
        base_model=BaseModelSpec(model_id="Qwen/Qwen3-8B", arch="qwen3", num_layers=36),
        roles={
            "coding": EnsembleRoleSpec(
                adapter_id="qwen3-8b/gguk2on-math-r16",
                summary="c",
                use_for=["code"],
                avoid_for=["chat"],
                budget_share=1.0,
            ),
        },
    )
    # Bundled recipe route resolves to exact canonical recipe hash AND fails closed on resolver errors
    from wsp_workbench.serving.cartridge_id import format_lora_name
    from wsp_workbench.weights.catalog import resolve_recipe_ref

    expected_recipe_digest = resolve_recipe_ref("qwen3-8b/gguk2on-math-r16").recipe.canonical_sha256()
    r_exact, _ = ree.expected_cartridge_names(recipe_ens, remote_hf_passthrough=False)
    assert r_exact == {"role/coding": format_lora_name("role/coding", expected_recipe_digest)}

    def _boom_resolver(ref: str, **kw: Any) -> Any:
        del ref, kw
        raise OSError("catalog unreadable")

    monkeypatch.setattr("wsp_workbench.weights.catalog.resolve_recipe_ref", _boom_resolver)
    with pytest.raises(OSError, match="catalog unreadable"):
        ree.expected_cartridge_names(recipe_ens, remote_hf_passthrough=False)

    # Stale prepopulated traces on matching-manifest resume MUST NOT satisfy zero fresh requests
    out_dir = tmp_path / "stale_resume"
    ens_path = tmp_path / "ens.yaml"
    save_ensemble(ens, ens_path)
    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")

    # Invocation 1 creates a valid manifest and emits valid spans with matching run_id.
    def _valid_run(spec: Any) -> dict[str, Any]:
        ev_file = Path(spec.telemetry.events_jsonl)
        cp_file = ev_file.with_name("cartridge_proxy_events.jsonl")
        ev_file.write_text(
            json.dumps(
                {
                    "name": "wsp.auth_proxy.request",
                    "model": "role/coding",
                    "wsp.run_id": spec.telemetry.run_id,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        cp_file.write_text(
            json.dumps(
                {
                    "name": "wsp.chat.completions",
                    "gen_ai.request.model": "role/coding",
                    "wsp.cartridge": coding_lora,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return {"best_score": 1.0, "proxy_stats": {"requests": 1}}

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolve", _valid_run)
    first = ree.run_ensemble_eval(
        ensemble_path=ens_path,
        initial_program=prog,
        evaluator=ev,
        out_dir=out_dir,
        model_revision="main",
        image_digest="sha256:x",
        sandbox="local",
        eval_sandbox="none",
        manage_proxy=True,
        proxy_remote_hf_passthrough=True,
        require_trace_verification=True,
        run_id="same-run-id",
        allow_dirty=True,
    )
    assert first["trace_model_assertion"]["passed"] is True

    # Also prepopulate legacy top-level events.jsonl & cartridge_proxy_events.jsonl with valid records.
    (out_dir / "events.jsonl").write_text(
        json.dumps({"name": "wsp.auth_proxy.request", "model": "role/coding", "wsp.run_id": "same-run-id"})
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "cartridge_proxy_events.jsonl").write_text(
        json.dumps(
            {
                "name": "wsp.chat.completions",
                "gen_ai.request.model": "role/coding",
                "wsp.cartridge": coding_lora,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Invocation 2 resumes with the exact same manifest and run_id but emits zero fresh requests -> FAIL.
    def _no_traffic_run(spec: Any) -> dict[str, Any]:
        del spec
        return {"best_score": 1.0, "proxy_stats": {"requests": 0}}

    monkeypatch.setattr("wsp_workbench.evolution.runner.run_evolve", _no_traffic_run)
    with pytest.raises(RuntimeError, match="Trace model-ID assertion failed"):
        ree.run_ensemble_eval(
            ensemble_path=ens_path,
            initial_program=prog,
            evaluator=ev,
            out_dir=out_dir,
            model_revision="main",
            image_digest="sha256:x",
            sandbox="local",
            eval_sandbox="none",
            manage_proxy=True,
            proxy_remote_hf_passthrough=True,
            require_trace_verification=True,
            run_id="same-run-id",
            allow_dirty=True,
        )

    # CLI flags: both --enable-thinking and --no-thinking parse cleanly
    cli = ree.build_cli()
    base_args = [
        "--base-model", "org/base-8b",
        "--initial-program", str(prog),
        "--evaluator", str(ev),
        "--out-dir", str(tmp_path / "cli"),
        "--model-revision", "main",
        "--image-digest", "sha256:x",
    ]
    assert cli.parse_args(base_args).enable_thinking is None
    assert cli.parse_args([*base_args, "--enable-thinking"]).enable_thinking is True
    assert cli.parse_args([*base_args, "--no-thinking"]).enable_thinking is False


def test_adaptation_arm_prereg_and_mutable_vs_frozen_trace_checks(tmp_path: Path) -> None:
    import json

    from wsp_workbench.serving.ensemble import (
        CanaryGateSpec,
        EnsembleRoleSpec,
        EnsembleSpec,
        LevelABoundsSpec,
        RoleAdaptationSpec,
        save_ensemble,
    )
    from wsp_workbench.weights.schema import BaseModelSpec

    ens = EnsembleSpec(
        name="adapt-squad",
        base_model=BaseModelSpec(model_id="org/base-8b", arch="qwen3", num_layers=2),
        roles={
            "orch": EnsembleRoleSpec(
                adapter_id="hf://org/orch",
                summary="o",
                use_for=["plan"],
                avoid_for=["code"],
                budget_share=0.5,
                adaptation=RoleAdaptationSpec(mode="frozen"),
            ),
            "coding": EnsembleRoleSpec(
                adapter_id="hf://org/coding",
                summary="c",
                use_for=["code"],
                avoid_for=["plan"],
                budget_share=0.5,
                adaptation=RoleAdaptationSpec(
                    mode="mutable",
                    level_a=LevelABoundsSpec(enabled=True),
                    canary=CanaryGateSpec(suite_ref="s1"),
                ),
            ),
        },
    )
    exact, prefixes = ree.expected_cartridge_names(ens, remote_hf_passthrough=True)
    ev_path = tmp_path / "events.jsonl"
    cp_path = tmp_path / "cartridge_proxy_events.jsonl"
    ev_path.write_text(
        (json.dumps({"name": "wsp.auth_proxy.request", "model": "role/coding", "wsp.run_id": "ra"}) + "\n") * 2,
        encoding="utf-8",
    )
    # Mutable role swapping between initial + authorized cartridge PASSES when listed in authorized_cartridges
    cp_path.write_text(
        json.dumps({"name": "wsp.chat.completions", "gen_ai.request.model": "role/coding", "wsp.cartridge": exact["role/coding"]})
        + "\n"
        + json.dumps({"name": "wsp.chat.completions", "gen_ai.request.model": "role/coding", "wsp.cartridge": "role-coding-22222222"})
        + "\n",
        encoding="utf-8",
    )
    ok_mut = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_routes={"role/orch", "role/coding"},
        expected_exact_cartridges=exact,
        expected_cartridge_prefixes=prefixes,
        mutable_routes={"role/coding"},
        authorized_cartridges={"role/coding": {"role-coding-22222222"}},
        manage_proxy=True,
        proxy_requests=2,
        run_id="ra",
    )
    assert ok_mut["passed"] is True

    # Mutable role serving an UNEXPECTED unauthorized cartridge without swap evidence MUST fail closed!
    cp_path.write_text(
        json.dumps({"name": "wsp.chat.completions", "gen_ai.request.model": "role/coding", "wsp.cartridge": "role-coding-deadbeef"})
        + "\n"
        + json.dumps({"name": "wsp.chat.completions", "gen_ai.request.model": "role/coding", "wsp.cartridge": "role-coding-deadbeef"})
        + "\n",
        encoding="utf-8",
    )
    bad_unauth = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev_path,
        cartridge_events_path=cp_path,
        expected_routes={"role/orch", "role/coding"},
        expected_exact_cartridges=exact,
        expected_cartridge_prefixes=prefixes,
        mutable_routes={"role/coding"},
        manage_proxy=True,
        proxy_requests=2,
        run_id="ra",
    )
    assert bad_unauth["passed"] is False
    assert any("unauthorized cartridge" in f for f in bad_unauth["failures"])

    # Frozen role swapping MUST still fail closed even when another role is mutable!
    ev_f = tmp_path / "events_f.jsonl"
    ev_f.write_text(
        (json.dumps({"name": "wsp.auth_proxy.request", "model": "role/orch", "wsp.run_id": "rb"}) + "\n") * 2,
        encoding="utf-8",
    )
    cp_path.write_text(
        json.dumps({"name": "wsp.chat.completions", "gen_ai.request.model": "role/orch", "wsp.cartridge": exact["role/orch"]})
        + "\n"
        + json.dumps({"name": "wsp.chat.completions", "gen_ai.request.model": "role/orch", "wsp.cartridge": "role-orch-99999999"})
        + "\n",
        encoding="utf-8",
    )
    bad_frozen = ree.verify_trace_model_ids(
        arm_kind="ensemble",
        events_path=ev_f,
        cartridge_events_path=cp_path,
        expected_routes={"role/orch", "role/coding"},
        expected_exact_cartridges=exact,
        expected_cartridge_prefixes=prefixes,
        mutable_routes={"role/coding"},
        manage_proxy=True,
        proxy_requests=2,
        run_id="rb",
    )
    assert bad_frozen["passed"] is False
    assert any("multiple distinct cartridges" in f for f in bad_frozen["failures"])

    # Invalid/unwired adaptation_arm combinations fail closed
    ens_path = tmp_path / "ens_adapt.yaml"
    save_ensemble(ens, ens_path)
    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n", encoding="utf-8")
    ev = tmp_path / "ev.py"
    ev.write_text("def evaluate(p): return {'combined_score': 1.0}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires ensemble_path"):
        ree.run_ensemble_eval(
            base_model="org/base-8b",
            adaptation_arm="guided",
            initial_program=prog,
            evaluator=ev,
            out_dir=tmp_path / "bad_adapt_1",
            model_revision="main",
            image_digest="sha256:x",
            allow_dirty=True,
        )
    with pytest.raises(ValueError, match="requires manage_proxy=True"):
        ree.run_ensemble_eval(
            ensemble_path=ens_path,
            adaptation_arm="placebo",
            manage_proxy=False,
            initial_program=prog,
            evaluator=ev,
            out_dir=tmp_path / "bad_adapt_2",
            model_revision="main",
            image_digest="sha256:x",
            allow_dirty=True,
        )
    with pytest.raises(NotImplementedError, match="not yet wired"):
        ree.run_ensemble_eval(
            ensemble_path=ens_path,
            adaptation_arm="guided",
            manage_proxy=True,
            initial_program=prog,
            evaluator=ev,
            out_dir=tmp_path / "bad_adapt_3",
            model_revision="main",
            image_digest="sha256:x",
            allow_dirty=True,
        )


def test_run_evolve_preserves_completed_zero_candidate_search_not_infra_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from openevolve.controller import EvolutionFailedError

    import wsp_workbench.evolution.runner as runner_mod
    from wsp_workbench.evolution.runner import GeneratorSpec, RunSpec, TelemetrySpec, run_evolve

    qs = Path(__file__).resolve().parents[1] / "examples" / "quickstart"

    class _TruncatingHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": "still thinking..."},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _TruncatingHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1) Legitimate completed 0/2 search with HTTP 200 & length truncations -> PRESERVED.
        events_ok = tmp_path / "events_ok.jsonl"

        def _fake_zero_cand(**kwargs: Any) -> Any:
            import httpx

            out_d = Path(kwargs["output_dir"])
            logs_d = out_d / "logs"
            logs_d.mkdir(parents=True, exist_ok=True)
            # Includes `tokens: 502` to prove numeric usage metadata is NOT misclassified as HTTP 502.
            (logs_d / "openevolve_ok.log").write_text(
                "WARNING - Iteration 1 error [full_rewrite]: No valid code found in response | tokens: 502 (prompt: 100, completion: 402)\n"
                "WARNING - Iteration 2 error [full_rewrite]: No valid code found in response | tokens: 502 (prompt: 100, completion: 402)\n"
                "ERROR - None of the 2 iterations produced a candidate program. Last error: No valid code found in response\n",
                encoding="utf-8",
            )
            cfg = kwargs["config"]
            base_url = cfg.llm.models[0].api_base
            for _ in range(2):
                httpx.post(
                    f"{base_url}/chat/completions",
                    json={"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=5,
                )
            raise EvolutionFailedError(
                "Evolution failed: 0/2 iterations produced a candidate program. "
                "Last error: No valid code found in response"
            )

        monkeypatch.setattr(runner_mod, "run_evolution", _fake_zero_cand)
        summary = run_evolve(
            RunSpec(
                initial_program=qs / "initial_program.py",
                evaluator=qs / "evaluator.py",
                config_path=qs / "config.yaml",
                iterations=2,
                out_dir=tmp_path / "run_ok",
                generator=GeneratorSpec(
                    mode="vllm",
                    model="stub",
                    base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                    api_key="EMPTY",
                    preflight_evaluator=True,
                ),
                telemetry=TelemetrySpec(run_id="r-ok", events_jsonl=events_ok),
                preserve_zero_candidate_outcome=True,
            )
        )
        assert summary["outcome_status"] == "completed_zero_valid_candidates"
        assert summary["zero_valid_candidates"] is True
        assert summary["valid_candidates"] == 0
        assert summary["iterations_completed"] == 2
        assert summary["truncations"] == 2
        assert summary["best_generated_score"] is None
        assert summary["improvement_over_baseline"] == 0.0
        assert summary["best_score"] == summary["baseline_score"]
        assert summary["search_failure_reason"] == "No valid code found in response"
        assert summary["total_tokens"] == 600
        assert summary["proxy_stats"]["requests"] == 2

        # 2) Infrastructure error string -> MUST RE-RAISE.
        def _fake_infra_msg(**kwargs: Any) -> Any:
            raise EvolutionFailedError(
                "Evolution failed: 0/2 iterations produced a candidate program. "
                "Last error: Server error '502 Bad Gateway'"
            )

        monkeypatch.setattr(runner_mod, "run_evolution", _fake_infra_msg)
        with pytest.raises(EvolutionFailedError, match="502 Bad Gateway"):
            run_evolve(
                RunSpec(
                    initial_program=qs / "initial_program.py",
                    evaluator=qs / "evaluator.py",
                    config_path=qs / "config.yaml",
                    iterations=2,
                    out_dir=tmp_path / "run_infra_msg",
                    generator=GeneratorSpec(
                        mode="vllm",
                        model="stub",
                        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                        api_key="EMPTY",
                        preflight_evaluator=True,
                    ),
                    telemetry=TelemetrySpec(run_id="r-bad", events_jsonl=tmp_path / "events_bad.jsonl"),
                    preserve_zero_candidate_outcome=True,
                )
            )

        # 3) Missing HTTP 200 requests in trace -> MUST RE-RAISE even with benign message.
        events_short = tmp_path / "events_short.jsonl"

        def _fake_short(**kwargs: Any) -> Any:
            raise EvolutionFailedError(
                "Evolution failed: 0/2 iterations produced a candidate program. "
                "Last error: No valid code found in response"
            )

        monkeypatch.setattr(runner_mod, "run_evolution", _fake_short)
        with pytest.raises(EvolutionFailedError):
            run_evolve(
                RunSpec(
                    initial_program=qs / "initial_program.py",
                    evaluator=qs / "evaluator.py",
                    config_path=qs / "config.yaml",
                    iterations=2,
                    out_dir=tmp_path / "run_short",
                    generator=GeneratorSpec(
                        mode="vllm",
                        model="stub",
                        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                        api_key="EMPTY",
                        preflight_evaluator=True,
                    ),
                    telemetry=TelemetrySpec(run_id="r-short", events_jsonl=events_short),
                    preserve_zero_candidate_outcome=True,
                )
            )

        # 5) Missing trace file unconditionally fails closed (re-raises).
        def _fake_no_trace(**kwargs: Any) -> Any:
            raise EvolutionFailedError(
                "Evolution failed: 0/2 iterations produced a candidate program. "
                "Last error: No valid code found in response"
            )

        monkeypatch.setattr(runner_mod, "run_evolution", _fake_no_trace)
        with pytest.raises(EvolutionFailedError):
            run_evolve(
                RunSpec(
                    initial_program=qs / "initial_program.py",
                    evaluator=qs / "evaluator.py",
                    config_path=qs / "config.yaml",
                    iterations=2,
                    out_dir=tmp_path / "run_no_trace",
                    generator=GeneratorSpec(
                        mode="vllm",
                        model="stub",
                        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                        api_key="EMPTY",
                        preflight_evaluator=True,
                    ),
                    telemetry=TelemetrySpec(run_id="r-missing"),
                    preserve_zero_candidate_outcome=True,
                )
            )

        # 6) Earlier timeout in log followed by benign Last error MUST re-raise even with 200 traces.
        events_mixed = tmp_path / "events_mixed.jsonl"

        def _fake_mixed(**kwargs: Any) -> Any:
            import httpx

            out_d = Path(kwargs["output_dir"])
            logs_d = out_d / "logs"
            logs_d.mkdir(parents=True, exist_ok=True)
            (logs_d / "openevolve_mixed.log").write_text(
                "WARNING - Iteration 1 error [full_rewrite]: request timed out\n"
                "WARNING - Iteration 2 error [full_rewrite]: No valid code found in response\n",
                encoding="utf-8",
            )
            cfg = kwargs["config"]
            base_url = cfg.llm.models[0].api_base
            for _ in range(2):
                httpx.post(
                    f"{base_url}/chat/completions",
                    json={"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=5,
                )
            raise EvolutionFailedError(
                "Evolution failed: 0/2 iterations produced a candidate program. "
                "Last error: No valid code found in response"
            )

        monkeypatch.setattr(runner_mod, "run_evolution", _fake_mixed)
        with pytest.raises(EvolutionFailedError):
            run_evolve(
                RunSpec(
                    initial_program=qs / "initial_program.py",
                    evaluator=qs / "evaluator.py",
                    config_path=qs / "config.yaml",
                    iterations=2,
                    out_dir=tmp_path / "run_mixed",
                    generator=GeneratorSpec(
                        mode="vllm",
                        model="stub",
                        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                        api_key="EMPTY",
                        preflight_evaluator=True,
                    ),
                    telemetry=TelemetrySpec(run_id="r-mixed", events_jsonl=events_mixed),
                    preserve_zero_candidate_outcome=True,
                )
            )

        # 7) Unknown OS/disk exception (`[Errno 28] No space left on device`) MUST re-raise.
        def _fake_errno(**kwargs: Any) -> Any:
            import httpx

            out_d = Path(kwargs["output_dir"])
            logs_d = out_d / "logs"
            logs_d.mkdir(parents=True, exist_ok=True)
            (logs_d / "openevolve_errno.log").write_text(
                "WARNING - Iteration 1 error [full_rewrite]: [Errno 28] No space left on device\n"
                "WARNING - Iteration 2 error [full_rewrite]: No valid code found in response | tokens: 300\n",
                encoding="utf-8",
            )
            cfg = kwargs["config"]
            base_url = cfg.llm.models[0].api_base
            for _ in range(2):
                httpx.post(
                    f"{base_url}/chat/completions",
                    json={"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=5,
                )
            raise EvolutionFailedError(
                "Evolution failed: 0/2 iterations produced a candidate program. "
                "Last error: No valid code found in response"
            )

        monkeypatch.setattr(runner_mod, "run_evolution", _fake_errno)
        with pytest.raises(EvolutionFailedError):
            run_evolve(
                RunSpec(
                    initial_program=qs / "initial_program.py",
                    evaluator=qs / "evaluator.py",
                    config_path=qs / "config.yaml",
                    iterations=2,
                    out_dir=tmp_path / "run_errno",
                    generator=GeneratorSpec(
                        mode="vllm",
                        model="stub",
                        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                        api_key="EMPTY",
                        preflight_evaluator=True,
                    ),
                    telemetry=TelemetrySpec(run_id="r-errno", events_jsonl=tmp_path / "events_errno.jsonl"),
                    preserve_zero_candidate_outcome=True,
                )
            )

        # 8) Missing log file with valid HTTP 200 traces MUST still re-raise.
        def _fake_no_log(**kwargs: Any) -> Any:
            import httpx

            cfg = kwargs["config"]
            base_url = cfg.llm.models[0].api_base
            for _ in range(2):
                httpx.post(
                    f"{base_url}/chat/completions",
                    json={"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=5,
                )
            raise EvolutionFailedError(
                "Evolution failed: 0/2 iterations produced a candidate program. "
                "Last error: No valid code found in response"
            )

        monkeypatch.setattr(runner_mod, "run_evolution", _fake_no_log)
        with pytest.raises(EvolutionFailedError):
            run_evolve(
                RunSpec(
                    initial_program=qs / "initial_program.py",
                    evaluator=qs / "evaluator.py",
                    config_path=qs / "config.yaml",
                    iterations=2,
                    out_dir=tmp_path / "run_no_log",
                    generator=GeneratorSpec(
                        mode="vllm",
                        model="stub",
                        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                        api_key="EMPTY",
                        preflight_evaluator=True,
                    ),
                    telemetry=TelemetrySpec(run_id="r-nolog", events_jsonl=tmp_path / "events_nolog.jsonl"),
                    preserve_zero_candidate_outcome=True,
                )
            )

        # 4) Default preserve_zero_candidate_outcome=False keeps raising EvolutionFailedError.
        monkeypatch.setattr(runner_mod, "run_evolution", _fake_zero_cand)
        with pytest.raises(EvolutionFailedError):
            run_evolve(
                RunSpec(
                    initial_program=qs / "initial_program.py",
                    evaluator=qs / "evaluator.py",
                    config_path=qs / "config.yaml",
                    iterations=2,
                    out_dir=tmp_path / "run_default",
                    generator=GeneratorSpec(
                        mode="vllm",
                        model="stub",
                        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                        api_key="EMPTY",
                        preflight_evaluator=True,
                    ),
                    telemetry=TelemetrySpec(run_id="r-def", events_jsonl=tmp_path / "events_def.jsonl"),
                )
            )
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def test_verify_control_equivalence_enforces_matched_parameters(tmp_path: Path) -> None:
    import yaml

    from wsp_workbench.serving.ensemble import load_ensemble

    base_manifest = {
        "model_revision": "main",
        "image_digest": "img:v1",
        "seed": 101,
        "config": {
            "config_file_sha256": "aaa",
            "evaluator_sha256": "bbb",
            "initial_program_sha256": "ccc",
            "iterations": 12,
            "enable_thinking": True,
            "mode": "vllm",
            "sandbox": "local",
            "eval_sandbox": "substrate",
            "eval_image": "python:3.12-slim",
            "max_token_budget": None,
            "msgboard": False,
            "synthesizer_role": "coding",
            "swarm_agents": 1,
            "role_counts": None,
            "adaptation_arm": "static",
            "arm_kind": "base_model",
            "base_model": "Qwen/Qwen3-8B",
        },
    }
    arm2 = {**base_manifest, "config": {**base_manifest["config"], "arm_kind": "ensemble"}}
    ens_doc = {
        "schema_version": "wsp-ensemble/v1",
        "name": "eq-a",
        "description": "A",
        "base_model": {"model_id": "Qwen/Qwen3-8B", "arch_family": "qwen2", "model_type": "qwen3"},
        "roles": {
            "coding": {
                "adapter_id": "hf://org/a",
                "summary": "Coder.",
                "use_for": ["solve"],
                "avoid_for": ["break"],
                "budget_share": 1.0,
            }
        },
    }
    pa = tmp_path / "a.yaml"
    pb = tmp_path / "b.yaml"
    pa.write_text(yaml.safe_dump(ens_doc), encoding="utf-8")
    pb.write_text(
        yaml.safe_dump({**ens_doc, "name": "eq-b", "roles": {"coding": {**ens_doc["roles"]["coding"], "adapter_id": "hf://org/b"}}}),
        encoding="utf-8",
    )
    spec_a = load_ensemble(pa)
    spec_b = load_ensemble(pb)
    base_manifest["config"]["prompt_template_ensemble_sha256"] = spec_a.canonical_sha256()
    arm2["config"]["ensemble_sha256"] = spec_b.canonical_sha256()
    res = ree.verify_control_equivalence(
        [base_manifest, arm2], ensemble_specs=[spec_a, spec_b]
    )
    assert res["passed"] is True

    # Missing arm_kind fails closed.
    no_kind_a = {**base_manifest, "config": {k: v for k, v in base_manifest["config"].items() if k != "arm_kind"}}
    no_kind_b = {**arm2, "config": {k: v for k, v in arm2["config"].items() if k != "arm_kind"}}
    with pytest.raises(ValueError, match="arm_kind"):
        ree.verify_control_equivalence([no_kind_a, no_kind_b], ensemble_specs=[spec_a, spec_b])

    # Unbound ensemble_specs SHA fails closed.
    with pytest.raises(ValueError, match="SHA mismatch"):
        ree.verify_control_equivalence([base_manifest, arm2], ensemble_specs=[spec_a, spec_a])

    # Base arm serving a different model ID than the matched template fails closed.
    wrong_base = {**base_manifest, "config": {**base_manifest["config"], "base_model": "Other/Model-8B"}}
    with pytest.raises(ValueError, match="base_model mismatch"):
        ree.verify_control_equivalence([wrong_base, arm2], ensemble_specs=[spec_a, spec_b])

    # Base arm missing config.base_model fails closed.
    missing_base = {**base_manifest, "config": {k: v for k, v in base_manifest["config"].items() if k != "base_model"}}
    with pytest.raises(ValueError, match="config.base_model"):
        ree.verify_control_equivalence([missing_base, arm2], ensemble_specs=[spec_a, spec_b])

    # Mismatched decoding flag fails closed.
    arm_bad = {**base_manifest, "config": {**base_manifest["config"], "enable_thinking": False}}
    with pytest.raises(ValueError, match="enable_thinking"):
        ree.verify_control_equivalence([base_manifest, arm_bad])

    # Mismatched role prompt fails closed.
    pc = tmp_path / "c.yaml"
    pc.write_text(
        yaml.safe_dump({**ens_doc, "name": "eq-c", "roles": {"coding": {**ens_doc["roles"]["coding"], "summary": "Different."}}}),
        encoding="utf-8",
    )
    spec_c = load_ensemble(pc)
    arm_c = {**arm2, "config": {**arm2["config"], "ensemble_sha256": spec_c.canonical_sha256()}}
    with pytest.raises(ValueError, match="role_prompts"):
        ree.verify_control_equivalence(
            [base_manifest, arm_c], ensemble_specs=[spec_a, spec_c]
        )

    # Missing required field fails closed even if mutually missing.
    m_missing_a = {**base_manifest, "config": {k: v for k, v in base_manifest["config"].items() if k != "msgboard"}}
    m_missing_b = {**arm2, "config": {k: v for k, v in arm2["config"].items() if k != "msgboard"}}
    with pytest.raises(ValueError, match="missing required fields"):
        ree.verify_control_equivalence(
            [m_missing_a, m_missing_b], ensemble_specs=[load_ensemble(pa), load_ensemble(pb)]
        )

    # Comparing ensemble arms without ensemble_specs fails closed.
    with pytest.raises(ValueError, match="requires ensemble_specs"):
        ree.verify_control_equivalence([base_manifest, arm2])


def test_recover_zero_candidate_eval_result_verifies_and_fails_closed(tmp_path: Path) -> None:
    import json

    out_dir = tmp_path / "recovered"
    tdir = out_dir / "traces" / "run1-abc"
    ldir = out_dir / "run" / "logs"
    tdir.mkdir(parents=True)
    ldir.mkdir(parents=True)
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dirty": False,
                "seed": 202,
                "git_sha": "f00a4ff",
                "config": {
                    "arm_kind": "base_model",
                    "base_model": "Qwen/Qwen3-8B",
                    "iterations": 2,
                    "manage_proxy": False,
                    "proxy_remote_hf_passthrough": False,
                    "mode": "vllm",
                    "sandbox": "local",
                    "eval_sandbox": "substrate",
                },
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "parity_report.json").write_text(
        json.dumps({"passed": True, "valid": {"delta": 0.0}}), encoding="utf-8"
    )
    spans = [
        {"name": "evoswarm.eval.candidate", "evoswarm.eval_phase": "preflight", "evoswarm.run_id": "run1", "eval_failed": False, "score": 0.3718},
        {"name": "wsp.auth_proxy.request", "wsp.run_id": "run1", "model": "Qwen/Qwen3-8B", "status_code": 200, "error_class": "", "finish_reason": "length", "prompt_tokens": 100, "completion_tokens": 6144, "total_tokens": 6244},
        {"name": "wsp.auth_proxy.request", "wsp.run_id": "run1", "model": "Qwen/Qwen3-8B", "status_code": 200, "error_class": "", "finish_reason": "length", "prompt_tokens": 100, "completion_tokens": 6144, "total_tokens": 6244},
    ]
    (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8")
    (ldir / "openevolve_1.log").write_text(
        "WARNING - Iteration 1 error [full_rewrite]: No valid code found in response | tokens: 6244 (prompt: 100, completion: 6144)\n"
        "WARNING - Iteration 2 error [full_rewrite]: No valid code found in response | tokens: 6244 (prompt: 100, completion: 6144)\n"
        "ERROR - None of the 2 iterations produced a candidate program. Last error: No valid code found in response\n",
        encoding="utf-8",
    )
    rec = ree.recover_zero_candidate_eval_result(out_dir)
    assert rec["recovered_from_artifacts"] is True
    assert rec["trace_model_assertion"]["passed"] is True
    rs = rec["run_summary"]
    assert rs["best_score"] == 0.3718
    assert rs["best_generated_score"] is None
    assert rs["improvement_over_baseline"] == 0.0
    assert rs["valid_candidates"] == 0
    assert rs["truncations"] == 2
    assert rs["total_tokens"] == 12488

    # Corrupt one span with HTTP 502 -> recovery MUST fail closed.
    spans[-1]["status_code"] = 502
    spans[-1]["error_class"] = "timeout"
    (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="infrastructure/HTTP errors"):
        ree.recover_zero_candidate_eval_result(out_dir)

    # Restore clean trace, add earlier worker timeout before benign Last error -> MUST fail closed.
    spans[-1]["status_code"] = 200
    spans[-1]["error_class"] = ""
    (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8")
    (ldir / "openevolve_1.log").write_text(
        "WARNING - Iteration 1 error [full_rewrite]: worker timeout after 120s\n"
        "WARNING - Iteration 2 error [full_rewrite]: No valid code found in response | tokens: 502\n"
        "ERROR - None of the 2 iterations produced a candidate program. Last error: No valid code found in response\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="timeout line in log|disallowed"):
        ree.recover_zero_candidate_eval_result(out_dir)

    # Restore clean log, test conflicting base_model override, then add second trace dir -> ambiguous recovery.
    (ldir / "openevolve_1.log").write_text(
        "WARNING - Iteration 1 error [full_rewrite]: No valid code found in response | tokens: 6244\n"
        "WARNING - Iteration 2 error [full_rewrite]: No valid code found in response | tokens: 6244\n"
        "ERROR - None of the 2 iterations produced a candidate program. Last error: No valid code found in response\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting base_model override"):
        ree.recover_zero_candidate_eval_result(out_dir, base_model="Other/Model-8B")

    # Appending a second run's preflight and wrong-model request MUST fail closed (mixed run_ids).
    mixed_spans = [
        *spans,
        {"name": "evoswarm.eval.candidate", "evoswarm.eval_phase": "preflight", "evoswarm.run_id": "run2", "eval_failed": False, "score": 99.0},
        {"name": "wsp.auth_proxy.request", "wsp.run_id": "run2", "model": "Other/Model-8B", "status_code": 200, "error_class": "", "finish_reason": "length", "prompt_tokens": 100, "completion_tokens": 6144, "total_tokens": 6244},
    ]
    (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in mixed_spans) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="mixed or missing run_ids"):
        ree.recover_zero_candidate_eval_result(out_dir)

    # Duplicate preflight within the same run_id MUST also fail closed.
    dup_preflight = [
        *spans,
        {"name": "evoswarm.eval.candidate", "evoswarm.eval_phase": "preflight", "evoswarm.run_id": "run1", "eval_failed": False, "score": 99.0},
    ]
    (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in dup_preflight) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected exactly 1 preflight"):
        ree.recover_zero_candidate_eval_result(out_dir)

    # Unattributed preflight span (no run_id) MUST fail closed.
    unattrib_pf = [
        {"name": "evoswarm.eval.candidate", "evoswarm.eval_phase": "preflight", "eval_failed": False, "score": 99.0},
        *spans[1:],
    ]
    (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in unattrib_pf) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unattributed preflight"):
        ree.recover_zero_candidate_eval_result(out_dir)

    # Whitespace-padded run_id (" run1 ") on HTTP 502 request MUST fail closed.
    padded_spans = [
        *spans,
        {"name": "wsp.auth_proxy.request", "wsp.run_id": " run1 ", "model": "Other/Model-8B", "status_code": 502, "error_class": "timeout", "finish_reason": "", "prompt_tokens": 100, "completion_tokens": 6144, "total_tokens": 6244},
    ]
    (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in padded_spans) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Non-canonical"):
        ree.recover_zero_candidate_eval_result(out_dir)

    # Invalid preflight baseline scores (bool, "NaN", "Infinity") MUST fail closed.
    for bad_score in (True, "NaN", "Infinity", float("nan"), float("inf")):
        bad_pf = [{**spans[0], "score": bad_score}, *spans[1:]]
        (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in bad_pf) + "\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="must be (numeric|finite)"):
            ree.recover_zero_candidate_eval_result(out_dir)

    (tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8")
    extra_tdir = out_dir / "traces" / "run2-zzz"
    extra_tdir.mkdir(parents=True)
    (extra_tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ambiguous recovery"):
        ree.recover_zero_candidate_eval_result(out_dir)

    # Ensemble SHA substitution during recovery MUST fail closed.
    import yaml

    ens_dir = tmp_path / "rec_ens"
    ens_tdir = ens_dir / "traces" / "r2-abc"
    ens_ldir = ens_dir / "run" / "logs"
    ens_tdir.mkdir(parents=True)
    ens_ldir.mkdir(parents=True)
    ens_path = tmp_path / "rec_ens.yaml"
    ens_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "wsp-ensemble/v1",
                "name": "rec-a",
                "description": "A",
                "base_model": {"model_id": "Qwen/Qwen3-8B", "arch_family": "qwen2", "model_type": "qwen3"},
                "roles": {
                    "coding": {
                        "adapter_id": "hf://org/a",
                        "summary": "Coder.",
                        "use_for": ["solve"],
                        "avoid_for": ["break"],
                        "budget_share": 1.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (ens_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dirty": False,
                "seed": 202,
                "git_sha": "f00a4ff",
                "config": {
                    "arm_kind": "ensemble",
                    "ensemble_sha256": "0" * 64,
                    "iterations": 2,
                    "manage_proxy": True,
                    "proxy_remote_hf_passthrough": True,
                    "mode": "vllm",
                    "sandbox": "local",
                    "eval_sandbox": "substrate",
                },
            }
        ),
        encoding="utf-8",
    )
    (ens_dir / "parity_report.json").write_text(
        json.dumps({"passed": True, "valid": {"delta": 0.0}}), encoding="utf-8"
    )
    (ens_tdir / "events.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8")
    (ens_ldir / "openevolve_1.log").write_text(
        "WARNING - Iteration 1 error [full_rewrite]: No valid code found in response | tokens: 6244\n"
        "WARNING - Iteration 2 error [full_rewrite]: No valid code found in response | tokens: 6244\n"
        "ERROR - None of the 2 iterations produced a candidate program. Last error: No valid code found in response\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Ensemble SHA mismatch during recovery"):
        ree.recover_zero_candidate_eval_result(ens_dir, ensemble_path=ens_path)


def test_validate_zero_candidate_log_accepts_openevolve_diff_and_rewrite_messages() -> None:
    from wsp_workbench.evolution.runner import _validate_zero_candidate_log

    diff_log = (
        "WARNING - Iteration 1 error [diff]: No valid diffs found in response | tokens: 502\n"
        "WARNING - Iteration 2 error [diff]: Diff did not change the parent program | tokens: 410\n"
        "WARNING - Iteration 3 error [full_rewrite]: Rewrite is identical to the parent program | tokens: 390\n"
        "WARNING - Iteration 4 error [full_rewrite]: All edits were outside the EVOLVE-BLOCK regions | tokens: 350\n"
        "WARNING - Iteration 5 error [diff]: None of the 2 SEARCH block(s) matched the parent code | tokens: 420\n"
        "WARNING - Iteration 6 error [full_rewrite]: Generated code exceeds maximum length (99999 > 65536) | tokens: 1200\n"
        "WARNING - Iteration 7 error [full_rewrite]: EVOLVE-BLOCK markers were changed or removed; expected 1 evolve block(s) | tokens: 800\n"
        "WARNING - Iteration 8 error [diff]: Malformed SEARCH/REPLACE delimiter sequence | tokens: 450\n"
        "WARNING - Iteration 9 error [diff]: Unmatched SEARCH/REPLACE delimiter outside a diff block | tokens: 460\n"
        "ERROR - None of the 9 iterations produced a candidate program. Last error: Unmatched SEARCH/REPLACE delimiter outside a diff block\n"
    )
    assert _validate_zero_candidate_log(diff_log, 9) is None

    errno_log = (
        "WARNING - Iteration 1 error [full_rewrite]: [Errno 28] No space left on device | tokens: 300\n"
        "ERROR - None of the 1 iterations produced a candidate program. Last error: [Errno 28] No space left on device\n"
    )
    assert _validate_zero_candidate_log(errno_log, 1) is not None
