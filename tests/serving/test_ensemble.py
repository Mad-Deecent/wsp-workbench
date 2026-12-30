"""Unit tests for `wsp-ensemble/v1` squad manifest, proxy compilation, and Legion compilation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml
from pydantic import ValidationError

from wsp_workbench.evolution.legion import compile_ensemble_to_legion_spec
from wsp_workbench.serving.ensemble import (
    CanaryGateSpec,
    EnsembleRoleSpec,
    EnsembleScorecardSpec,
    EnsembleSpec,
    LevelABoundsSpec,
    RoleAdaptationSpec,
    load_ensemble,
    save_ensemble,
)
from wsp_workbench.serving.proxy import BackendConfig
from wsp_workbench.weights.schema import BaseModelSpec


def _sample_ensemble(*, include_mutable: bool = False) -> EnsembleSpec:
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
        name="demo-squad",
        description="Complementary 3-role squad on one frozen base checkpoint.",
        base_model=BaseModelSpec(model_id="Qwen/Qwen3-8B", arch="qwen3", num_layers=36, revision="abc123"),
        roles={
            "orch": EnsembleRoleSpec(
                adapter_id="hf://org/orch-r16",
                summary="Planning and tool orchestration",
                use_for=["planning", "delegation"],
                avoid_for=["low-level C99 optimization"],
                delegates_to=["coding", "critic"],
                budget_share=0.15,
            ),
            "coding": EnsembleRoleSpec(
                adapter_id="hf://org/coding-r16",
                summary="Code generation and repair",
                use_for=["implementation", "refactoring"],
                avoid_for=["abstention gating"],
                fallback_to="orch",
                budget_share=0.70,
                adaptation=coding_adapt,
            ),
            "critic": EnsembleRoleSpec(
                adapter_id="hf://org/orch-r16",
                summary="Concise review and safety gate",
                use_for=["static review", "edge-case critique"],
                avoid_for=["writing full implementations"],
                fallback_to="orch",
                budget_share=0.15,
            ),
        },
    )


class TestEnsembleSpec(unittest.TestCase):
    def test_roundtrip_sha_roles_and_no_synthesizer_field(self):
        ens = _sample_ensemble(include_mutable=True)
        self.assertEqual(ens.frozen_roles(), ["orch", "critic"])
        self.assertEqual(ens.mutable_roles(), ["coding"])
        # Canonically sorted role route map ensures reordered manifests execute identically.
        self.assertEqual(
            list(ens.role_route_map().items()),
            [("coding", "role/coding"), ("critic", "role/critic"), ("orch", "role/orch")],
        )
        reordered_roles = {k: ens.roles[k] for k in ("critic", "orch", "coding")}
        ens_reordered = EnsembleSpec(
            name=ens.name,
            description=ens.description,
            base_model=ens.base_model,
            roles=reordered_roles,
        )
        self.assertEqual(ens.canonical_sha256(), ens_reordered.canonical_sha256())
        self.assertEqual(
            list(ens.role_route_map().items()), list(ens_reordered.role_route_map().items())
        )
        self.assertEqual(ens.compile_role_prompts(), ens_reordered.compile_role_prompts())
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ensemble.yaml"
            save_ensemble(ens, p)
            loaded = load_ensemble(p)
            self.assertEqual(ens.canonical_sha256(), loaded.canonical_sha256())

        # Extra runner-specific field like `synthesizer` MUST be rejected.
        raw = ens.model_dump(mode="json")
        raw["synthesizer"] = "orch"
        with self.assertRaises(ValidationError):
            EnsembleSpec.model_validate(raw)

    def test_validation_rules_reject_invalid_squads(self):
        # Self-delegation rejected
        raw = _sample_ensemble().model_dump(mode="json")
        raw["roles"]["orch"]["delegates_to"] = ["orch"]
        with self.assertRaises(ValidationError):
            EnsembleSpec.model_validate(raw)

        # Unknown fallback target rejected
        raw2 = _sample_ensemble().model_dump(mode="json")
        raw2["roles"]["coding"]["fallback_to"] = "ghost"
        with self.assertRaises(ValidationError):
            EnsembleSpec.model_validate(raw2)

        # Budget shares not summing to ~1.0 rejected
        raw3 = _sample_ensemble().model_dump(mode="json")
        raw3["roles"]["coding"]["budget_share"] = 0.2
        with self.assertRaises(ValidationError):
            EnsembleSpec.model_validate(raw3)

        # Frozen role cannot enable level_a
        with self.assertRaises(ValidationError):
            RoleAdaptationSpec(
                mode="frozen",
                level_a=LevelABoundsSpec(enabled=True),
            )

        # Mutable role requires canary gate
        with self.assertRaises(ValidationError):
            RoleAdaptationSpec(
                mode="mutable",
                level_a=LevelABoundsSpec(enabled=True),
                canary=None,
            )

    def test_compile_proxy_and_legion_specs(self):
        ens = _sample_ensemble()
        pcfg = ens.compile_proxy_config(
            backends=[BackendConfig(url="http://127.0.0.1:8000/v1", remote_hf_passthrough=True)],
            max_loras_per_backend=4,
            served_base_model="qwen3-8b",
        )
        self.assertEqual(pcfg.base_model, "qwen3-8b")
        self.assertEqual(sorted(pcfg.routes.keys()), ["role/coding", "role/critic", "role/orch"])
        self.assertEqual(pcfg.routes["role/coding"].uri, "hf://org/coding-r16")

        legion_yaml = compile_ensemble_to_legion_spec(
            ens,
            task="verify proofs",
            proxy_url="http://127.0.0.1:18080/v1",
            backend="docker",
            tier="quick",
            role_counts={"orch": 1, "coding": 2, "critic": 1},
        )
        doc = yaml.safe_load(legion_yaml)
        self.assertNotIn("synthesizer", json.dumps(doc))
        self.assertEqual(doc["agents"]["roles"]["coding"], {"count": 2, "model": "role/coding"})
        self.assertEqual(doc["agents"]["roles"]["orch"], {"count": 1, "model": "role/orch"})
        self.assertEqual(doc["inference"]["urls"], "http://127.0.0.1:18080/v1")

    def test_ensemble_scorecard_binding(self):
        ens = _sample_ensemble()
        exec_sha = "a" * 64
        other_sha = "b" * 64
        sc = EnsembleScorecardSpec(
            ensemble_name=ens.name,
            ensemble_sha256=ens.canonical_sha256(),
            execution_config_sha256=exec_sha,
            base_model_id=ens.base_model.model_id,
            arch_family="qwen2",
            model_type="qwen3",
            metrics={"score": 60.5},
            guardrails_passed=True,
        )
        self.assertEqual(sc.verify_binding(ens, execution_config_sha256=exec_sha), [])
        # Missing, whitespace, or malformed non-SHA256 hashes MUST fail at construction
        for bad_hash in ("", "   ", "bogus", "z" * 64, "a" * 63):
            with self.assertRaises(ValidationError):
                EnsembleScorecardSpec(
                    ensemble_name=ens.name,
                    ensemble_sha256=bad_hash,
                    execution_config_sha256=exec_sha,
                    base_model_id=ens.base_model.model_id,
                    arch_family="qwen2",
                    guardrails_passed=True,
                )
            with self.assertRaises(ValidationError):
                EnsembleScorecardSpec(
                    ensemble_name=ens.name,
                    ensemble_sha256=ens.canonical_sha256(),
                    execution_config_sha256=bad_hash,
                    base_model_id=ens.base_model.model_id,
                    arch_family="qwen2",
                    guardrails_passed=True,
                )
        # Malformed expected execution_config_sha256 fails verify_binding even if bogus
        self.assertTrue(
            any("64" in f for f in sc.verify_binding(ens, execution_config_sha256="bogus"))
        )
        # Wrong execution hash, wrong ensemble name, wrong arch_family/model_type all fail
        self.assertTrue(
            any("execution_config_sha256 mismatch" in f for f in sc.verify_binding(ens, execution_config_sha256=other_sha))
        )
        self.assertTrue(
            any("ensemble_name mismatch" in f for f in sc.model_copy(update={"ensemble_name": "other"}).verify_binding(ens, execution_config_sha256=exec_sha))
        )
        self.assertTrue(
            any("arch_family mismatch" in f for f in sc.model_copy(update={"arch_family": "llama", "model_type": "llama"}).verify_binding(ens, execution_config_sha256=exec_sha))
        )
        self.assertTrue(
            any("model_type mismatch" in f for f in sc.model_copy(update={"model_type": "qwen2"}).verify_binding(ens, execution_config_sha256=exec_sha))
        )
        # Uppercase hex normalizes cleanly and guardrails_passed=False fails binding.
        sc_upper = EnsembleScorecardSpec(
            ensemble_name=ens.name,
            ensemble_sha256=ens.canonical_sha256().upper(),
            execution_config_sha256=exec_sha.upper(),
            base_model_id=ens.base_model.model_id,
            arch_family="qwen2",
            model_type="qwen3",
            guardrails_passed=True,
        )
        self.assertEqual(sc_upper.verify_binding(ens, execution_config_sha256=exec_sha), [])
        self.assertTrue(
            any("guardrails_passed" in f for f in sc.model_copy(update={"guardrails_passed": False}).verify_binding(ens, execution_config_sha256=exec_sha))
        )

    def test_compile_role_prompts_uses_manifest_contracts(self):
        ens = _sample_ensemble()
        prompts = dict(ens.compile_role_prompts())
        self.assertEqual(sorted(prompts.keys()), ["coding", "critic", "orch"])
        self.assertIn("implementation", prompts["coding"])
        self.assertIn("abstention gating", prompts["coding"])
        self.assertIn("{program}", prompts["coding"])

        # Literal braces in summary/use_for/avoid_for must format cleanly with {program}.
        ens_braces = EnsembleSpec(
            name="brace-test",
            base_model=BaseModelSpec(model_id="base-m", arch="qwen3", num_layers=36),
            roles={
                "json_role": EnsembleRoleSpec(
                    adapter_id="hf://org/json",
                    summary='Emit {"k": "v"} cleanly.',
                    use_for=['valid {"ok": true} payloads'],
                    avoid_for=["broken {syntax}"],
                    budget_share=1.0,
                )
            },
        )
        tmpl = dict(ens_braces.compile_role_prompts())["json_role"]
        rendered = tmpl.format(program="sol.py")
        self.assertIn('{"k": "v"}', rendered)
        self.assertIn("sol.py", rendered)


    def test_adapter_id_hf_uri_whitespace_rejected_consistently(self):
        from wsp_workbench.serving.routes import (
            CartridgeSecurityError,
            normalize_route_uri,
            parse_hf_passthrough_repo_id,
        )

        # hf:// / huggingface:// URIs with leading, trailing, or embedded whitespace/control
        # chars must fail validation in EnsembleRoleSpec just like routes.py rejects them.
        for bad_uri in (
            "hf://org/repo ",
            " hf://org/repo",
            "  HF://org/repo\t",
            "huggingface://org/repo\n",
            "hf://org/re po",
            "\x01hf://org/repo",
            "\x7fhf://org/repo",
        ):
            with self.assertRaises(ValidationError, msg=f"Ensemble accepted {bad_uri!r}"):
                EnsembleRoleSpec(
                    adapter_id=bad_uri,
                    summary="Test role",
                    use_for=["testing"],
                    avoid_for=["none"],
                    budget_share=1.0,
                )
            with self.assertRaises(CartridgeSecurityError, msg=f"routes.py accepted {bad_uri!r}"):
                parse_hf_passthrough_repo_id(normalize_route_uri(bad_uri))

        for bad_ref in ("\x01recipe", "recipe\x7fname", "recipe\nname"):
            with self.assertRaises(ValidationError, msg=f"Ensemble accepted {bad_ref!r}"):
                EnsembleRoleSpec(
                    adapter_id=bad_ref,
                    summary="Test role",
                    use_for=["testing"],
                    avoid_for=["none"],
                    budget_share=1.0,
                )

        # Valid hf:// URIs (including @revision for local download mode) remain accepted.
        role_rev = EnsembleRoleSpec(
            adapter_id="hf://org/repo@main",
            summary="Pinned revision role",
            use_for=["testing"],
            avoid_for=["none"],
            budget_share=1.0,
        )
        self.assertEqual(role_rev.adapter_id, "hf://org/repo@main")
        self.assertEqual(role_rev.to_route_spec("solver").uri, "hf://org/repo@main")

        # Non-hf recipe/path refs still trim harmless surrounding whitespace.
        role_recipe = EnsembleRoleSpec(
            adapter_id="  qwen3-8b/nemotron-orch-r16  ",
            summary="Recipe role",
            use_for=["testing"],
            avoid_for=["none"],
            budget_share=1.0,
        )
        self.assertEqual(role_recipe.adapter_id, "qwen3-8b/nemotron-orch-r16")


if __name__ == "__main__":
    unittest.main()
