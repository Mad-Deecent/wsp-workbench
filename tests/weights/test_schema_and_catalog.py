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

    def test_all_five_checked_in_golden_hashes_invariant(self):
        expected = {
            "qwen2.5-1.5b/simplerl-band0-4": "e0041f32ca8da4567c5d21015a464d39e35fc7ca1062e4b9d22017c72d22685f",
            "qwen3-8b/gguk2on-math-r16": "57d6b69a2bb9a9bf9397e5a74b6b88fdf34ac1f44985dc6ffabba3180c3f68dc",
            "qwen3-8b/nemotron-orch-r16": "80deb9f227cc3aafb15bf289c860aaee456f3a29e7913288f2c72ca76dc4e6a1",
            "r1-distill-qwen-1.5b/balanced-seed-r4": "5852ef46a55767f40e270f7db890bb669f407990b48655d7f6a9cb62bdcb1d3e",
            "r1-distill-qwen-1.5b/oe-tapered-safe-r16": "49358e4dc99b537ee96eac9ddc7d4ca9efbeb7b415ad4c0735b0296316b6f59a",
        }
        recipes_root = find_recipes_root()
        for slug, gold_sha in expected.items():
            rpath = recipes_root / slug / "recipe.yaml"
            scpath = recipes_root / slug / "scorecard.json"
            recipe = load_recipe(rpath)
            sc = ScorecardSpec.model_validate(json.loads(scpath.read_text(encoding="utf-8")))
            self.assertEqual(recipe.canonical_sha256(), gold_sha, msg=f"hash drift for {slug}")
            self.assertEqual(sc.recipe_sha256, gold_sha, msg=f"scorecard drift for {slug}")
        # Legacy qwen3 alias resolves to family qwen2 + model_type qwen3
        q3 = load_recipe(recipes_root / "qwen3-8b/gguk2on-math-r16/recipe.yaml")
        self.assertEqual(q3.base_model.resolved_arch_family, "qwen2")
        self.assertEqual(q3.base_model.resolved_model_type, "qwen3")

    def test_empty_scorecard_sha_bypass_closed_and_metadata_gates(self):
        recipe = RecipeSpec(
            slug="unit/sha-gate",
            title="SHA Gate",
            description="Ensure empty recipe_sha256 cannot bypass gates.",
            base_model=BaseModelSpec(model_id="org/base", arch="qwen3", num_layers=2),
            max_rank=4,
            donors=[DonorSpec(name="d1", model_id="org/d1", band_weights={"0:4": 1.0})],
        )
        sc_empty = ScorecardSpec(
            recipe_slug="unit/sha-gate",
            recipe_sha256="",
            dataset_name="d",
            dataset_n=10,
            dataset_md5="abc",
            n_errors=0,
            vs_base=ContrastStats(delta=0.1, ci95=(0.01, 0.2), perm_p=0.01),
            vs_spectrum_matched_randctrl=ContrastStats(delta=0.1, ci95=(0.01, 0.2), perm_p=0.01),
            guardrails_passed=True,
        )
        fails_empty = sc_empty.verify_scorecard_gates(recipe)
        self.assertTrue(any("recipe_sha256 is required" in f for f in fails_empty))

        # require_metadata catches missing base_model_id / arch_family
        sc_valid_sha = sc_empty.model_copy(update={"recipe_sha256": recipe.canonical_sha256()})
        self.assertEqual(sc_valid_sha.verify_scorecard_gates(recipe), [])
        meta_fails = sc_valid_sha.verify_scorecard_gates(recipe, require_metadata=True)
        self.assertTrue(any("base_model_id" in f for f in meta_fails))
        self.assertTrue(any("arch_family" in f for f in meta_fails))

        # Complete matching metadata passes; mismatched model_type against legacy arch: qwen3 fails
        sc_meta = sc_valid_sha.model_copy(
            update={"base_model_id": "org/base", "arch_family": "qwen2", "model_type": "qwen3"}
        )
        self.assertEqual(sc_meta.verify_scorecard_gates(recipe, require_metadata=True), [])
        sc_bad_mt = sc_valid_sha.model_copy(
            update={"base_model_id": "org/base", "arch_family": "qwen2", "model_type": "qwen2"}
        )
        self.assertTrue(
            any("model_type mismatch" in f for f in sc_bad_mt.verify_scorecard_gates(recipe, require_metadata=True))
        )

        # Contradictory BaseModelSpec / ScorecardSpec metadata fails validation
        with self.assertRaises(ValidationError):
            BaseModelSpec(model_id="org/base", arch_family="llama", model_type="qwen3")
        with self.assertRaises(ValidationError):
            BaseModelSpec(model_id="org/base", arch="banana")
        with self.assertRaises(ValidationError):
            ScorecardSpec(
                recipe_slug="x/y",
                arch_family="llama",
                model_type="qwen3",
                dataset_name="d",
                dataset_n=10,
                dataset_md5="abc",
                n_errors=0,
                vs_base=ContrastStats(delta=0.1, ci95=(0.01, 0.2), perm_p=0.01),
                vs_spectrum_matched_randctrl=ContrastStats(delta=0.1, ci95=(0.01, 0.2), perm_p=0.01),
                guardrails_passed=True,
            )

    def test_unified_scorecard_binding_hex_and_metadata_checks(self):
        recipe = RecipeSpec(
            slug="unit/unified-binding",
            title="Unified Binding",
            description="Ensure recipe scorecard shares hex-digest and metadata checks.",
            base_model=BaseModelSpec(model_id="org/base", arch="qwen3", num_layers=2),
            max_rank=4,
            donors=[DonorSpec(name="d1", model_id="org/d1", band_weights={"0:4": 1.0})],
        )
        self.assertIsNotNone(recipe.base_model.resolved_arch)
        self.assertEqual(recipe.base_model.resolved_arch.spec.family, "qwen2")  # type: ignore[union-attr]
        self.assertIsNone(BaseModelSpec(model_id="org/plain", num_layers=2).resolved_arch)

        base_sc = ScorecardSpec(
            recipe_slug="unit/unified-binding",
            recipe_sha256=recipe.canonical_sha256(),
            dataset_name="d",
            dataset_n=10,
            dataset_md5="abc",
            n_errors=0,
            vs_base=ContrastStats(delta=0.1, ci95=(0.01, 0.2), perm_p=0.01),
            vs_spectrum_matched_randctrl=ContrastStats(delta=0.1, ci95=(0.01, 0.2), perm_p=0.01),
            guardrails_passed=True,
        )

        # Malformed non-SHA256 recipe_sha256 is rejected consistently with EnsembleScorecardSpec.
        sc_bad_hex = base_sc.model_copy(update={"recipe_sha256": "not-a-sha256"})
        self.assertTrue(
            any("64 lowercase hexadecimal" in f for f in sc_bad_hex.verify_scorecard_gates(recipe))
        )

        # Uppercase hex normalizes and matches canonical digest.
        sc_upper = base_sc.model_copy(update={"recipe_sha256": recipe.canonical_sha256().upper()})
        self.assertEqual(sc_upper.verify_scorecard_gates(recipe), [])

        # Present-but-mismatched metadata fails even when require_metadata=False.
        sc_wrong_base = base_sc.model_copy(update={"base_model_id": "org/other-base"})
        self.assertTrue(
            any("base_model_id mismatch" in f for f in sc_wrong_base.verify_scorecard_gates(recipe))
        )
        sc_wrong_fam = base_sc.model_copy(update={"arch_family": "llama"})
        self.assertTrue(
            any("arch_family mismatch" in f for f in sc_wrong_fam.verify_scorecard_gates(recipe))
        )
        sc_wrong_mt = base_sc.model_copy(update={"model_type": "qwen2"})
        self.assertTrue(
            any("model_type mismatch" in f for f in sc_wrong_mt.verify_scorecard_gates(recipe))
        )

        # Model-type-only Scorecard metadata resolves its implied family against family-only Recipes.
        qwen2_recipe = RecipeSpec(
            slug="unit/family-only",
            title="Family Only",
            description="Ensure model_type-only scorecard metadata checks implied arch family.",
            base_model=BaseModelSpec(model_id="org/base", arch="qwen2", num_layers=2),
            max_rank=4,
            donors=[DonorSpec(name="d1", model_id="org/d1", band_weights={"0:4": 1.0})],
        )
        sc_fam_only = base_sc.model_copy(
            update={"recipe_slug": qwen2_recipe.slug, "recipe_sha256": qwen2_recipe.canonical_sha256()}
        )
        # Legacy Scorecard with no architecture metadata stays accepted when require_metadata=False.
        self.assertEqual(sc_fam_only.verify_scorecard_gates(qwen2_recipe), [])
        # Compatible model_type-only metadata (qwen3 belongs to qwen2 family) passes.
        self.assertEqual(
            sc_fam_only.model_copy(update={"model_type": "qwen3"}).verify_scorecard_gates(qwen2_recipe),
            [],
        )
        # Incompatible model_type-only metadata (phi3 belongs to phi3 family != qwen2) fails.
        self.assertTrue(
            any(
                "arch_family mismatch" in f
                for f in sc_fam_only.model_copy(update={"model_type": "phi3"}).verify_scorecard_gates(qwen2_recipe)
            )
        )


if __name__ == "__main__":
    unittest.main()
