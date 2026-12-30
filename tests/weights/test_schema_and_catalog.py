"""Unit tests for Pydantic v2 recipe/scorecard schemas and bundled catalog."""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path

import yaml
from pydantic import ValidationError

from wsp_workbench.weights.catalog import (
    CatalogSource,
    find_recipes_root,
    list_catalog_recipes,
    parse_catalog_url_or_shorthand,
    validate_recipe_bundle,
)
from wsp_workbench.weights.schema import (
    BaseModelSpec,
    ContrastStats,
    DonorSpec,
    LayerProfileSpec,
    RecipeSpec,
    ScorecardSpec,
    load_recipe,
    save_recipe,
)


class TestSchemaAndCatalog(unittest.TestCase):
    def test_overlapping_bands_rejected(self):
        with self.assertRaises(ValidationError):
            DonorSpec(
                name="bad",
                model_id="org/bad",
                band_weights={"0:8": 1.0, "4:16": 0.5},
            )

    def test_out_of_range_band_rejected(self):
        with self.assertRaises(ValidationError):
            DonorSpec(name="bad", model_id="org/bad", band_weights={"0:65": 1.0})

    def test_ramp_and_three_zone_expansion(self):
        ramp = LayerProfileSpec(kind="ramp", start=1.0, end=0.0, lo=0, hi=4).expand(5)
        self.assertEqual(ramp["L0"], 1.0)
        self.assertEqual(ramp["L2"], 0.5)
        self.assertEqual(ramp["L4"], 0.0)
        tz = LayerProfileSpec(kind="three_zone", early=0.5, middle=1.0, late=1.5, early_end=2, mid_end=4).expand(6)
        self.assertEqual(tz["L0"], 0.5)
        self.assertEqual(tz["L2"], 1.0)
        self.assertEqual(tz["L5"], 1.5)

    def test_recipe_roundtrip_and_sha(self):
        r = RecipeSpec(
            slug="test/roundtrip",
            title="Test",
            description="Roundtrip test",
            base_model=BaseModelSpec(model_id="org/base", arch="qwen2", num_layers=4),
            max_rank=8,
            donors=[DonorSpec(name="d1", model_id="org/d1", band_weights={"0:4": 1.0})],
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "recipe.yaml"
            save_recipe(r, p)
            r2 = load_recipe(p)
            self.assertEqual(r.canonical_sha256(), r2.canonical_sha256())

    def test_bundled_catalog_valid(self):
        entries = list_catalog_recipes()
        slugs = {e.slug for e in entries}
        self.assertIn("r1-distill-qwen-1.5b/oe-tapered-safe-r16", slugs)
        self.assertIn("r1-distill-qwen-1.5b/balanced-seed-r4", slugs)
        self.assertIn("qwen2.5-1.5b/simplerl-band0-4", slugs)

        # Strict catalog scorecard gates pass for the two guardrail-safe winners
        _, sc_oe, fails_oe = validate_recipe_bundle(
            "r1-distill-qwen-1.5b/oe-tapered-safe-r16", require_scorecard_gates=True
        )
        self.assertIsNotNone(sc_oe)
        self.assertEqual(fails_oe, [])

        _, sc_srl, fails_srl = validate_recipe_bundle(
            "qwen2.5-1.5b/simplerl-band0-4", require_scorecard_gates=True
        )
        self.assertIsNotNone(sc_srl)
        self.assertEqual(fails_srl, [])

        # Compact seed honestly fails guardrails_passed=False under strict scorecard gates
        with self.assertRaises(ValueError):
            validate_recipe_bundle(
                "r1-distill-qwen-1.5b/balanced-seed-r4", require_scorecard_gates=True
            )

    def test_scorecard_gate_checks(self):
        sc = ScorecardSpec(
            recipe_slug="x/y",
            dataset_name="d",
            dataset_n=10,
            dataset_md5="abc",
            n_errors=1,
            vs_base=ContrastStats(delta=0.1, ci95=(0.01, 0.2), perm_p=0.01),
            vs_spectrum_matched_randctrl=ContrastStats(delta=0.01, ci95=(-0.05, 0.08), perm_p=0.4),
            guardrails_passed=False,
        )
        fails = sc.verify_scorecard_gates()
        self.assertEqual(len(fails), 3)

    def test_bundled_catalog_index_matches_recipes(self):
        root = find_recipes_root()
        idx_path = root / "catalog.json"
        self.assertTrue(idx_path.exists())
        doc = json.loads(idx_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], "wsp-catalog/v1")
        indexed = sorted(item["slug"] for item in doc["recipes"])
        discovered = sorted(e.slug for e in list_catalog_recipes(root))
        self.assertEqual(indexed, discovered)
        via_index = sorted(e.slug for e in list_catalog_recipes(catalog=idx_path))
        self.assertEqual(via_index, discovered)

    def test_catalog_source_parsing_and_mocked_remote(self):
        self.assertEqual(
            parse_catalog_url_or_shorthand("github:Mad-Deecent/wsp-evolve"),
            ("remote_base", "https://raw.githubusercontent.com/Mad-Deecent/wsp-evolve/main/recipes"),
        )
        self.assertEqual(
            parse_catalog_url_or_shorthand("github:org/repo@v0.2.0:custom/dir"),
            ("remote_base", "https://raw.githubusercontent.com/org/repo/v0.2.0/custom/dir"),
        )
        self.assertEqual(
            parse_catalog_url_or_shorthand("https://github.com/org/repo/tree/dev/recs"),
            ("remote_base", "https://raw.githubusercontent.com/org/repo/dev/recs"),
        )
        self.assertEqual(
            parse_catalog_url_or_shorthand("https://example.org/catalog.json"),
            ("remote_index", "https://example.org/catalog.json"),
        )
        self.assertEqual(
            parse_catalog_url_or_shorthand("https://example.org/a/recipe.yaml"),
            ("remote_recipe", "https://example.org/a/recipe.yaml"),
        )
        with self.assertRaises(ValueError):
            parse_catalog_url_or_shorthand("ftp://example.org/catalog.json")

        recipe_obj = RecipeSpec(
            slug="remote/demo-r4",
            title="Remote Demo",
            description="Test remote catalog resolution.",
            base_model=BaseModelSpec(model_id="org/base", num_layers=2),
            max_rank=4,
            donors=[DonorSpec(name="d1", model_id="org/donor", band_weights={"0:4": 1.0})],
        )
        recipe_yaml = yaml.safe_dump(recipe_obj.model_dump(mode="json"))
        sc_obj = ScorecardSpec(
            recipe_slug="remote/demo-r4",
            recipe_sha256=recipe_obj.canonical_sha256(),
            dataset_name="d",
            dataset_n=10,
            dataset_md5="abc",
            n_errors=0,
            vs_base=ContrastStats(delta=0.1, ci95=(0.02, 0.2), perm_p=0.01),
            vs_spectrum_matched_randctrl=ContrastStats(delta=0.08, ci95=(0.01, 0.15), perm_p=0.02),
            guardrails_passed=True,
        )
        sc_json = json.dumps(sc_obj.model_dump(mode="json"))
        base = "https://raw.githubusercontent.com/org/repo/main/recipes"
        idx_json = json.dumps(
            {
                "schema_version": "wsp-catalog/v1",
                "recipes": [
                    {
                        "slug": "remote/demo-r4",
                        "recipe": "remote/demo-r4/recipe.yaml",
                        "scorecard": "remote/demo-r4/scorecard.json",
                    }
                ],
            }
        )
        store = {
            f"{base}/catalog.json": idx_json,
            f"{base}/remote/demo-r4/recipe.yaml": recipe_yaml,
            f"{base}/remote/demo-r4/scorecard.json": sc_json,
            "https://example.org/only/recipe.yaml": recipe_yaml,
        }

        def _fake_fetch(url: str) -> str:
            if url in store:
                return store[url]
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

        src = CatalogSource.from_spec("github:org/repo", fetcher=_fake_fetch)
        entries = src.list_entries()
        self.assertEqual([e.slug for e in entries], ["remote/demo-r4"])
        self.assertIsNotNone(entries[0].scorecard)

        # Direct resolution works even without catalog.json
        no_idx_src = CatalogSource.from_spec(
            "github:org/repo",
            fetcher=lambda u: _fake_fetch(u) if not u.endswith("catalog.json") else (_ for _ in ()).throw(FileNotFoundError(u)),
        )
        resolved = no_idx_src.resolve("remote/demo-r4")
        self.assertEqual(resolved.slug, "remote/demo-r4")
        self.assertEqual(resolved.scorecard.verify_scorecard_gates(resolved.recipe), [])  # type: ignore[union-attr]

        # Direct HTTPS recipe URL with 404 sibling scorecard
        single = src.resolve("https://example.org/only/recipe.yaml")
        self.assertEqual(single.slug, "remote/demo-r4")
        self.assertIsNone(single.scorecard)


if __name__ == "__main__":
    unittest.main()
