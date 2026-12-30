"""Unit tests for data-driven architecture taxonomy (Seam 1)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from wsp_workbench.weights.arch import (
    ArchFamily,
    ArchSpec,
    ModelType,
    classify_tensor,
    discover_checkpoint_arch,
    list_registered_archs,
    list_registered_model_types,
    register_arch,
    resolve_arch,
    resolve_declared_arch,
)


class TestArchTaxonomy(unittest.TestCase):
    def test_builtin_families_registered(self):
        fams = list_registered_archs()
        for expected in ("qwen2", "llama", "gemma2", "phi3", "generic_decoder"):
            self.assertIn(expected, fams)

    def test_resolve_from_config_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
            self.assertEqual(resolve_arch(p).family, "qwen2")
            (p / "config.json").write_text(json.dumps({"model_type": "phi3"}))
            spec = resolve_arch(p)
            self.assertEqual(spec.family, "phi3")
            self.assertIn("qkv_proj", spec.attn_modules)
            (p / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
            self.assertEqual(resolve_arch(p).family, "llama")
            (p / "config.json").write_text(json.dumps({"model_type": "unknown_xyz"}))
            self.assertEqual(resolve_arch(p).family, "generic_decoder")

    def test_custom_arch_registration(self):
        spec = register_arch(
            ArchSpec(
                family="custom_test_arch",
                model_types=("custom_test_mt",),
                attn_modules=("wqkv", "wo"),
                mlp_modules=("w1", "w2"),
            )
        )
        self.assertEqual(resolve_arch("custom_test_mt").family, spec.family)
        info = classify_tensor("model.layers.3.self_attn.wqkv.weight", spec)
        self.assertEqual(info.role, "attn")
        self.assertEqual(info.layer_idx, 3)
        self.assertEqual(info.module_name, "wqkv")

    def test_classify_tensor_roles(self):
        spec = resolve_arch("qwen2")
        self.assertEqual(classify_tensor("model.embed_tokens.weight", spec).role, "embed")
        self.assertEqual(classify_tensor("lm_head.weight", spec).role, "lm_head")
        self.assertEqual(classify_tensor("model.layers.5.input_layernorm.weight", spec).role, "norm")
        attn = classify_tensor("model.layers.7.self_attn.q_proj.weight", spec)
        self.assertEqual((attn.role, attn.layer_idx, attn.module_name), ("attn", 7, "q_proj"))
        mlp = classify_tensor("model.layers.12.mlp.down_proj.weight", spec)
        self.assertEqual((mlp.role, mlp.layer_idx, mlp.module_name), ("mlp", 12, "down_proj"))

    def test_conflicting_registration_rejected(self):
        with self.assertRaises(ValueError):
            register_arch(
                ArchSpec(family="qwen2", model_types=("qwen2",), attn_modules=("bad",))
            )
        with self.assertRaises(ValueError):
            register_arch(
                ArchSpec(family="new_conflicting_family", model_types=("qwen3",))
            )

    def test_declared_and_discovered_arch_separation(self):
        # Registry-validated string wrappers accept known values and reject typos.
        self.assertEqual(str(ArchFamily("qwen2")), "qwen2")
        self.assertEqual(str(ModelType("qwen3")), "qwen3")
        self.assertIn("qwen3", list_registered_model_types())
        with self.assertRaises(ValueError):
            ArchFamily("banana")
        with self.assertRaises(ValueError):
            ModelType("not_a_real_model_type")

        # Legacy arch alias preserved.
        decl = resolve_declared_arch(arch="qwen3")
        self.assertEqual(decl.arch_family, "qwen2")
        self.assertEqual(decl.model_type, "qwen3")

        # Family name + compatible model_type accepted.
        decl2 = resolve_declared_arch(arch="qwen2", model_type="qwen3")
        self.assertEqual(decl2.arch_family, "qwen2")
        self.assertEqual(decl2.model_type, "qwen3")

        # Contradictory explicit fields fail closed.
        with self.assertRaises(ValueError):
            resolve_declared_arch(arch_family="llama", model_type="qwen3")
        with self.assertRaises(ValueError):
            resolve_declared_arch(arch="llama", model_type="qwen3")
        with self.assertRaises(ValueError):
            resolve_declared_arch(arch="qwen3", arch_family="llama")
        with self.assertRaises(ValueError):
            resolve_declared_arch(arch="banana")

        # Replacing a family removes obsolete model_type aliases consistently.
        old_spec = ArchSpec(family="temp_replace_fam", model_types=("temp_old_mt", "temp_keep_mt"))
        register_arch(old_spec)
        new_spec = ArchSpec(family="temp_replace_fam", model_types=("temp_keep_mt", "temp_new_mt"))
        register_arch(new_spec, replace=True)
        self.assertNotIn("temp_old_mt", list_registered_model_types())
        self.assertEqual(discover_checkpoint_arch("temp_old_mt").source, "unknown")
        with self.assertRaises(ValueError):
            resolve_declared_arch(model_type="temp_old_mt")
        self.assertEqual(discover_checkpoint_arch("temp_new_mt").arch_family, "temp_replace_fam")
        self.assertEqual(resolve_declared_arch(model_type="temp_new_mt").arch_family, "temp_replace_fam")

        # Checkpoint discovery surfaces exact, heuristic (including Gemma2!), and unknown provenance.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
            d1 = discover_checkpoint_arch(p)
            self.assertEqual((d1.arch_family, d1.model_type, d1.source), ("qwen2", "qwen3", "exact_model_type"))

            (p / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
            d2 = discover_checkpoint_arch(p)
            self.assertEqual((d2.arch_family, d2.model_type, d2.source), ("llama", None, "heuristic_architectures"))

            (p / "config.json").write_text(json.dumps({"architectures": ["Gemma2ForCausalLM"]}))
            dg = discover_checkpoint_arch(p)
            self.assertEqual((dg.arch_family, dg.model_type, dg.source), ("gemma2", None, "heuristic_architectures"))

            (p / "config.json").write_text(json.dumps({"model_type": "mystery_net"}))
            d3 = discover_checkpoint_arch(p)
            self.assertEqual((d3.arch_family, d3.model_type, d3.source), ("generic_decoder", "mystery_net", "unknown"))

    def test_arch_name_hints_owned_by_registry(self):
        # Built-in families resolve via registry-owned heuristic hints.
        cases = (
            ("Qwen3ForCausalLM", "qwen2"),
            ("LlamaForCausalLM", "llama"),
            ("MistralForCausalLM", "llama"),
            ("NanbeigeForCausalLM", "llama"),
            ("Gemma2ForCausalLM", "gemma2"),
            ("Phi3ForCausalLM", "phi3"),
        )
        for arch_cls, expected_family in cases:
            disc = discover_checkpoint_arch({"architectures": [arch_cls]})
            self.assertEqual(
                (disc.arch_family, disc.source),
                (expected_family, "heuristic_architectures"),
                msg=arch_cls,
            )

        # Custom registration with arch_name_hints participates automatically.
        register_arch(
            ArchSpec(
                family="hint_test_fam",
                model_types=("hint_test_mt",),
                arch_name_hints=("hintold",),
            ),
            replace=True,
        )
        d_custom = discover_checkpoint_arch({"architectures": ["HintOldForCausalLM"]})
        self.assertEqual((d_custom.arch_family, d_custom.source), ("hint_test_fam", "heuristic_architectures"))

        # Conflicting arch_name_hint registration fails closed.
        with self.assertRaises(ValueError):
            register_arch(
                ArchSpec(
                    family="hint_conflict_fam",
                    model_types=("hint_conflict_mt",),
                    arch_name_hints=("hintold",),
                )
            )

        # Replacing a family removes stale arch_name_hints cleanly.
        register_arch(
            ArchSpec(
                family="hint_test_fam",
                model_types=("hint_test_mt",),
                arch_name_hints=("hintnew",),
            ),
            replace=True,
        )
        self.assertEqual(
            discover_checkpoint_arch({"architectures": ["HintOldForCausalLM"]}).source,
            "unknown",
        )
        d_new = discover_checkpoint_arch({"architectures": ["HintNewForCausalLM"]})
        self.assertEqual((d_new.arch_family, d_new.source), ("hint_test_fam", "heuristic_architectures"))


if __name__ == "__main__":
    unittest.main()
