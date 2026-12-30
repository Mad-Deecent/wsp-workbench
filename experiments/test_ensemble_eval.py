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
