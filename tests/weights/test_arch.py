"""Unit tests for data-driven architecture taxonomy (Seam 1)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from wsp_workbench.weights.arch import (
    ArchSpec,
    classify_tensor,
    list_registered_archs,
    register_arch,
    resolve_arch,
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


if __name__ == "__main__":
    unittest.main()
