"""Unit tests for scoring, cluster-level stats, CLI, EvoSwarm scaffolder, and notebooks."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from wsp_workbench.cli import main as wsp_main
from wsp_workbench.weights.core import cache_donor_basis
from wsp_workbench.weights.exporters import read_gguf_metadata
from wsp_workbench.weights.schema import BaseModelSpec, DonorSpec, RecipeSpec, save_recipe
from wsp_workbench.weights.scoring import (
    mcnemar_exact,
    paired_problem_permutation_test,
    score_any_item,
    score_json_tool,
    score_mcq,
    score_numeric,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestScoringAndCLI(unittest.TestCase):
    def test_scorers_core(self):
        self.assertEqual(score_mcq({"answer": "B"}, "The answer is B.")[0], "correct")
        self.assertEqual(score_numeric({"answer": "42"}, r"\boxed{42}")[0], "correct")
        ok, _ = score_json_tool(
            {"tool": "sql_query", "required_keys": ["table"]},
            '{"tool": "sql_query", "arguments": {"table": "users"}}',
        )
        self.assertTrue(ok)
        res = score_any_item({"id": "1", "kind": "mcq", "answer": "A"}, "<think>hmm</think>\nThe answer is A.")
        self.assertTrue(res["passed"])
        self.assertTrue(res["closed_think"])

    def test_cluster_stats(self):
        m = mcnemar_exact(
            [{"id": f"p{i}", "passed": False} for i in range(10)],
            [{"id": f"p{i}", "passed": True} for i in range(10)],
        )
        self.assertEqual(m["rescues"], 10)
        self.assertLess(m["mcnemar_p"], 0.01)
        a_rows = [{"id": f"p{i}", "passed": i % 2 == 0} for i in range(20) for _ in range(2)]
        b_rows = [{"id": f"p{i}", "passed": True} for i in range(20) for _ in range(2)]
        pt = paired_problem_permutation_test(a_rows, b_rows, n_perm=1000)
        self.assertGreater(pt["delta_avg"], 0.4)
        self.assertLess(pt["perm_p"], 0.01)

    def test_cli_list_validate_and_scaffold(self):
        self.assertEqual(wsp_main(["weights", "list-recipes"]), 0)
        self.assertEqual(
            wsp_main(["weights", "validate-recipe", "r1-distill-qwen-1.5b/oe-tapered-safe-r16", "--require-scorecard-gates"]),
            0,
        )
        self.assertEqual(
            wsp_main(["weights", "validate-recipe", "r1-distill-qwen-1.5b/balanced-seed-r4", "--require-scorecard-gates"]),
            1,
        )
        # --require-metadata must fail when no scorecard.json exists
        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "recipe.yaml"
            save_recipe(
                RecipeSpec(
                    slug="unit/no-sc",
                    title="No Scorecard",
                    description="Verify --require-metadata rejects missing scorecard.",
                    base_model=BaseModelSpec(model_id="org/base", arch="qwen2", num_layers=2),
                    max_rank=2,
                    donors=[DonorSpec(name="d1", model_id="org/d1", band_weights={"0:2": 1.0})],
                ),
                rp,
            )
            self.assertEqual(wsp_main(["weights", "validate-recipe", str(rp), "--require-metadata"]), 1)
        # Verify --catalog local dir & WSP_CATALOG env var routing
        recipes_dir = REPO_ROOT / "recipes"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_cat = wsp_main(["weights", "list-recipes", "--catalog", str(recipes_dir)])
        self.assertEqual(rc_cat, 0)
        self.assertIn("r1-distill-qwen-1.5b/oe-tapered-safe-r16", buf.getvalue())
        with mock.patch.dict(os.environ, {"WSP_CATALOG": str(recipes_dir)}):
            self.assertEqual(
                wsp_main(["weights", "validate-recipe", "qwen2.5-1.5b/simplerl-band0-4", "--require-scorecard-gates"]),
                0,
            )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ws"
            rc = wsp_main(["scaffold", str(out), "--recipe", "r1-distill-qwen-1.5b/oe-tapered-safe-r16"])
            self.assertEqual(rc, 0)
            for fn in (
                "base_recipe.yaml",
                "initial_program.py",
                "evaluator.py",
                "config.yaml",
                "rerank_mirage_filter.py",
                "legion_multi_cartridge.yaml",
            ):
                self.assertTrue((out / fn).exists(), msg=f"Missing {fn}")

    def test_cli_build_reports_exported_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = torch.Generator().manual_seed(3)
            bw = {
                "model.embed_tokens.weight": torch.randn((16, 16), generator=g) * 0.1,
                "model.layers.0.self_attn.q_proj.weight": torch.randn((16, 16), generator=g) * 0.1,
            }
            dw = {k: v.clone() for k, v in bw.items()}
            dw["model.layers.0.self_attn.q_proj.weight"] += 0.01 * torch.randn((16, 16), generator=g)
            for name, weights in (("base", bw), ("donor", dw)):
                d = root / name
                d.mkdir()
                save_file(weights, str(d / "model.safetensors"))
                (d / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": 1}), encoding="utf-8")
            bdir = cache_donor_basis(root / "base", root / "donor", root / "basis", rank=2, device="cpu")
            rp = root / "recipe.yaml"
            save_recipe(
                RecipeSpec(
                    slug="unit/dtype-log",
                    title="Dtype log test",
                    description="Verify CLI logs actual exported dtype",
                    base_model=BaseModelSpec(model_id=str(root / "base"), arch="qwen2", num_layers=1),
                    max_rank=2,
                    donors=[DonorSpec(name="d1", model_id=str(root / "donor"), band_weights={"0:2": 1.0})],
                ),
                rp,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = wsp_main([
                    "weights", "build", str(rp),
                    "--donor-basis", f"d1={bdir}",
                    "--format", "peft",
                    "--lora-dtype", "bf16",
                    "--device", "cpu",
                    "--out", str(root / "out"),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("dtype=bf16", buf.getvalue())

    def test_colab_notebooks_valid_nbformat_v4(self):
        nb_dir = REPO_ROOT / "notebooks"
        nbs = sorted(nb_dir.glob("*.ipynb"))
        self.assertEqual(len(nbs), 2)
        for p in nbs:
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(data["nbformat"], 4)
            self.assertGreaterEqual(len(data["cells"]), 4)
            for cell in data["cells"]:
                self.assertIn(cell["cell_type"], ("markdown", "code"))
                self.assertIsInstance(cell["source"], list)

    def test_cli_build_gguf_and_readme_colab_badges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = torch.Generator().manual_seed(11)
            bw = {
                "model.embed_tokens.weight": torch.randn((16, 16), generator=g) * 0.1,
                "model.layers.0.self_attn.q_proj.weight": torch.randn((16, 16), generator=g) * 0.1,
            }
            dw = {k: v.clone() for k, v in bw.items()}
            dw["model.layers.0.self_attn.q_proj.weight"] += 0.01 * torch.randn((16, 16), generator=g)
            for name, weights in (("base", bw), ("donor", dw)):
                d = root / name
                d.mkdir()
                save_file(weights, str(d / "model.safetensors"))
                (d / "config.json").write_text(
                    json.dumps({"model_type": "qwen2", "num_hidden_layers": 1}), encoding="utf-8"
                )
            bdir = cache_donor_basis(root / "base", root / "donor", root / "basis", rank=2, device="cpu")
            rp = root / "recipe.yaml"
            save_recipe(
                RecipeSpec(
                    slug="unit/gguf-cli",
                    title="GGUF CLI test",
                    description="Verify CLI --format gguf export",
                    base_model=BaseModelSpec(model_id=str(root / "base"), arch="qwen2", num_layers=1),
                    max_rank=2,
                    donors=[DonorSpec(name="d1", model_id=str(root / "donor"), band_weights={"0:2": 1.0})],
                ),
                rp,
            )
            out_gguf = root / "cartridge.gguf"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = wsp_main([
                    "weights", "build", str(rp),
                    "--donor-basis", f"d1={bdir}",
                    "--base-dir", str(root / "base"),
                    "--format", "gguf",
                    "--lora-dtype", "fp16",
                    "--device", "cpu",
                    "--out", str(out_gguf),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_gguf.exists())
            out_txt = buf.getvalue()
            self.assertIn("Exported gguf cartridge", out_txt)
            self.assertIn("dtype=fp16", out_txt)
            meta = read_gguf_metadata(out_gguf)
            self.assertEqual(meta["kv"]["general.type"], "adapter")
            self.assertEqual(meta["kv"]["general.architecture"], "qwen2")
            self.assertEqual(meta["kv"]["adapter.type"], "lora")

        for nb_name in ("01_colab_t4_quickstart.ipynb", "02_custom_recipe_and_evolution.ipynb"):
            self.assertTrue((REPO_ROOT / "notebooks" / nb_name).is_file())

    def test_svg_assets_valid_xml(self):
        import xml.etree.ElementTree as ET

        for rel in (
            "docs/assets/how_wsp_works.svg",
            "docs/assets/architecture_multi_cartridge.svg",
        ):
            svg_path = REPO_ROOT / rel
            self.assertTrue(svg_path.exists(), msg=f"Missing SVG asset {svg_path}")
            raw = svg_path.read_text(encoding="utf-8")
            self.assertNotIn("<script", raw.lower())
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertTrue(root.attrib.get("viewBox"))


if __name__ == "__main__":
    unittest.main()
