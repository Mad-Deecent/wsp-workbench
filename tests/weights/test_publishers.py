"""Offline unit tests for pluggable cartridge publishers (`hf`, `github`, `s3`) and `wsp push`."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Self
from unittest import mock

import torch
from safetensors.torch import save_file

from wsp_workbench.cli import main as wsp_main
from wsp_workbench.weights.core import cache_donor_basis, compile_delta
from wsp_workbench.weights.exporters import get_exporter
from wsp_workbench.weights.publishers import (
    GitHubReleasePublisher,
    HuggingFacePublisher,
    S3Publisher,
    collect_cartridge_files,
    parse_publish_target,
    publish_cartridge,
    render_model_card,
)
from wsp_workbench.weights.schema import (
    BaseModelSpec,
    DonorSpec,
    RecipeSpec,
    ScorecardSpec,
    save_recipe,
)


def _make_sample_peft_and_gguf(root: Path) -> tuple[Path, Path, RecipeSpec]:
    g = torch.Generator().manual_seed(7)
    bw = {
        "model.embed_tokens.weight": torch.randn((16, 16), generator=g) * 0.1,
        "model.layers.0.self_attn.q_proj.weight": torch.randn((16, 16), generator=g) * 0.1,
    }
    dw = {k: v.clone() for k, v in bw.items()}
    dw["model.layers.0.self_attn.q_proj.weight"] += 0.02 * torch.randn((16, 16), generator=g)
    for name, weights in (("base", bw), ("donor", dw)):
        d = root / name
        d.mkdir(exist_ok=True)
        save_file(weights, str(d / "model.safetensors"))
        (d / "config.json").write_text(
            json.dumps({"model_type": "qwen2", "num_hidden_layers": 1}), encoding="utf-8"
        )
    bdir = cache_donor_basis(root / "base", root / "donor", root / "basis", rank=2, device="cpu")
    recipe = RecipeSpec(
        slug="unit/test-cart",
        title="Unit test cartridge",
        description="Test cartridge for publishers",
        base_model=BaseModelSpec(model_id="org/base-model", arch="qwen2", num_layers=1),
        max_rank=2,
        donors=[DonorSpec(name="d1", model_id="org/donor-model", band_weights={"0:2": 1.0})],
    )
    save_recipe(recipe, root / "recipe.yaml")
    delta = compile_delta(recipe, {"d1": bdir}, device="cpu")
    peft_dir = get_exporter("peft").export(delta, root / "peft_cart", lora_dtype="fp16")
    gguf_file = get_exporter("gguf").export(delta, root / "cart.gguf", lora_dtype="fp16", base_dir=root / "base")
    return peft_dir, gguf_file, recipe


class _FakeHTTPResponse:
    def __init__(self, body: dict | bytes = b"{}") -> None:
        self._raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None


class TestPublishers(unittest.TestCase):
    def test_parse_publish_target_variants_and_errors(self):
        self.assertEqual(parse_publish_target("hf://alice/my-lora"), ("hf", "alice/my-lora"))
        self.assertEqual(
            parse_publish_target("github://alice/my-repo@v1.0"), ("github", "alice/my-repo@v1.0")
        )
        self.assertEqual(parse_publish_target("gh://alice/my-repo"), ("github", "alice/my-repo"))
        self.assertEqual(
            parse_publish_target("s3://my-bucket/path/to/cart/"), ("s3", "my-bucket/path/to/cart")
        )
        self.assertEqual(
            parse_publish_target("alice/my-lora", explicit_provider="hf"), ("hf", "alice/my-lora")
        )
        for bad_target, bad_prov in (
            ("", ""),
            ("alice/my-lora", ""),
            ("ftp://alice/my-lora", ""),
            ("hf://only-one-part", ""),
            ("hf://alice/repo", "s3"),
            ("s3://", ""),
            ("github://only-owner", ""),
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {(bad_target, bad_prov)}"):
                parse_publish_target(bad_target, explicit_provider=bad_prov)

    def test_collect_and_render_model_card_peft_and_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            peft_dir, gguf_file, recipe = _make_sample_peft_and_gguf(root)

            c_root, c_files = collect_cartridge_files(peft_dir)
            self.assertEqual(c_root, peft_dir.resolve())
            names = {f.name for f in c_files}
            self.assertTrue({"adapter_model.safetensors", "adapter_config.json", "wsp_metadata.json"} <= names)

            empty_dir = root / "empty"
            empty_dir.mkdir()
            (empty_dir / "notes.txt").write_text("hi", encoding="utf-8")
            with self.assertRaises(ValueError):
                collect_cartridge_files(empty_dir)

            sc = ScorecardSpec.model_validate(
                {
                    "schema_version": "wsp-scorecard/v1",
                    "recipe_slug": recipe.slug,
                    "recipe_sha256": recipe.canonical_sha256(),
                    "dataset_name": "unit_holdout.jsonl",
                    "dataset_n": 100,
                    "dataset_md5": "0" * 32,
                    "metrics": {"micro_stem_acc": 0.42},
                    "n_errors": 0,
                    "vs_base": {"delta": 0.17, "ci95": [0.10, 0.24], "perm_p": 0.001},
                    "vs_spectrum_matched_randctrl": {
                        "delta": 0.16,
                        "ci95": [0.09, 0.23],
                        "perm_p": 0.002,
                    },
                    "guardrails_passed": True,
                }
            )
            peft_card = render_model_card(
                peft_dir, destination="alice/test-peft", scorecard=sc, recipe=recipe
            )
            self.assertIn("library_name: peft", peft_card)
            self.assertIn("base_model: org/base-model", peft_card)
            self.assertIn("license_name: mitnc-1.0", peft_card)
            self.assertIn("## At a Glance", peft_card)
            self.assertIn("## Quick Start", peft_card)
            self.assertIn("PeftModel.from_pretrained", peft_card)
            self.assertIn("vllm serve org/base-model --enable-lora", peft_card)
            self.assertIn("## Scorecard", peft_card)
            self.assertIn("Gate status: **PASS**", peft_card)
            self.assertIn("unit_holdout.jsonl", peft_card)
            self.assertIn("## How It Was Built (Donor Recipe)", peft_card)
            self.assertIn("org/donor-model", peft_card)
            self.assertIn("## What This Will (and Won't) Do", peft_card)
            self.assertIn("## Technical Provenance", peft_card)

            gguf_card = render_model_card(
                gguf_file, destination="alice/repo@v0.1", recipe=recipe
            )
            self.assertIn("llama-server -m <base-model.gguf> --lora cart.gguf", gguf_card)
            self.assertIn("Ollama `Modelfile`", gguf_card)
            self.assertIn("- gguf", gguf_card)

            # Dict layer_profile (raw dict via model_construct + explicit profile), pipe escaping, gate consistency, and non-HF destination fallback.
            dict_donor = DonorSpec.model_construct(
                name="d1",
                model_id="./local/donor",
                weight=1.0,
                band_weights={"0:16": 1.0},
                layer_profile={"L0": 0.5, "L1": 1.0},
                module_weights={"attn": 1.0, "mlp": 1.0},
                overrides={},
            )
            dict_recipe = RecipeSpec(
                slug="unit/dict-prof",
                title="Dict Profile Test",
                description="Tests dict layer profile and table escaping.",
                base_model=BaseModelSpec(model_id="./local/base", arch="qwen2", num_layers=2),
                max_rank=2,
                donors=[dict_donor],
            )
            bad_sc = ScorecardSpec.model_validate(
                {
                    "schema_version": "wsp-scorecard/v1",
                    "recipe_slug": dict_recipe.slug,
                    "recipe_sha256": "0" * 64,
                    "dataset_name": "unit_holdout.jsonl",
                    "dataset_n": 100,
                    "dataset_md5": "0" * 32,
                    "metrics": {"a|b": 0.5},
                    "n_errors": 1,
                    "vs_base": {"delta": 0.1, "ci95": [0.0, 0.2], "perm_p": 0.001},
                    "vs_spectrum_matched_randctrl": {"delta": 0.1, "ci95": [0.0, 0.2], "perm_p": 0.001},
                    "guardrails_passed": True,
                }
            )
            edge_card = render_model_card(peft_dir, destination="alice/repo@v0.1", scorecard=bad_sc, recipe=dict_recipe)
            self.assertIn("per-layer dict (`2` entries)", edge_card)
            self.assertIn(r"`a\|b`", edge_card)
            self.assertIn("`PRESET (see scorecard)`", edge_card)
            self.assertIn('adapter_id = "<local-path-or-hf-repo>"', edge_card)
            self.assertNotIn("https://huggingface.co/./local/", edge_card)
            self.assertIn("dtype=torch.bfloat16", edge_card)

            # Merged format omits `lora` tag and uses standalone checkpoint wording.
            merged_dir = root / "merged_cart"
            merged_dir.mkdir()
            save_file({"w": torch.zeros((2, 2))}, str(merged_dir / "model.safetensors"))
            merged_card = render_model_card(merged_dir, destination="alice/merged-demo")
            self.assertNotIn("- lora\n", merged_card)
            self.assertIn("run standalone", merged_card)
            self.assertNotIn("LoRA dtype", merged_card)

    def test_huggingface_publisher_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            peft_dir, _gguf, recipe = _make_sample_peft_and_gguf(root)

            # Dry run makes no API calls and never mutates source dir.
            pub = HuggingFacePublisher()
            dry = pub.publish(peft_dir, "alice/demo-lora", private=True, recipe=recipe, dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertEqual(dry.url, "https://huggingface.co/alice/demo-lora")
            self.assertIn("README.md", dry.files)
            self.assertFalse((peft_dir / "README.md").exists())

            # Real upload via fake HfApi.
            calls: list[tuple[str, dict]] = []
            seen_staged: list[str] = []

            class _FakeHfApi:
                def create_repo(self, **kwargs):
                    calls.append(("create_repo", kwargs))

                def upload_folder(self, **kwargs):
                    seen_staged.extend(sorted(p.name for p in Path(kwargs["folder_path"]).iterdir()))
                    calls.append(("upload_folder", kwargs))

            res = pub.publish(
                peft_dir,
                "alice/demo-lora",
                private=True,
                revision="main",
                commit_message="test upload",
                recipe=recipe,
                api=_FakeHfApi(),
            )
            self.assertFalse(res.dry_run)
            self.assertEqual(calls[0][0], "create_repo")
            self.assertTrue(calls[0][1]["private"])
            self.assertEqual(calls[1][0], "upload_folder")
            self.assertEqual(calls[1][1]["commit_message"], "test upload")
            self.assertIn("adapter_model.safetensors", seen_staged)
            self.assertIn("README.md", seen_staged)

    def test_github_release_publisher_create_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _peft, gguf_file, recipe = _make_sample_peft_and_gguf(root)
            pub = GitHubReleasePublisher()

            dry = pub.publish(gguf_file, "alice/carts@v0.2", recipe=recipe, dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertEqual(dry.url, "https://github.com/alice/carts/releases/tag/v0.2")
            self.assertIn("cart.gguf", dry.files)

            with (
                mock.patch.dict(os.environ, {}, clear=True),
                self.assertRaises(ValueError),
            ):
                pub.publish(gguf_file, "alice/carts@v0.2", token="")

            # Case 1: tag returns 404 -> creates release and uploads assets.
            seen_reqs: list[tuple[str, str]] = []

            def _opener_create(req, timeout=60):
                del timeout
                seen_reqs.append((req.get_method(), req.full_url))
                if req.get_method() == "GET":
                    raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
                if req.get_method() == "POST" and req.full_url.endswith("/releases"):
                    return _FakeHTTPResponse(
                        {
                            "html_url": "https://github.com/alice/carts/releases/tag/v0.2",
                            "upload_url": "https://uploads.github.com/repos/alice/carts/releases/1/assets{?name,label}",
                            "assets": [],
                            "draft": True,
                        }
                    )
                return _FakeHTTPResponse({})

            res = pub.publish(
                gguf_file,
                "alice/carts@v0.2",
                private=True,
                token="ghp_unit_test",
                recipe=recipe,
                opener=_opener_create,
            )
            self.assertFalse(res.dry_run)
            self.assertTrue(res.metadata["draft"])
            self.assertEqual(seen_reqs[0][0], "GET")
            self.assertEqual(seen_reqs[1][0], "POST")
            self.assertTrue(any("?name=cart.gguf" in u for m, u in seen_reqs if m == "POST"))

            # Case 2: existing release with same asset -> deletes old asset, re-uploads.
            seen_reqs.clear()

            def _opener_reuse(req, timeout=60):
                del timeout
                seen_reqs.append((req.get_method(), req.full_url))
                if req.get_method() == "GET":
                    return _FakeHTTPResponse(
                        {
                            "html_url": "https://github.com/alice/carts/releases/tag/v0.2",
                            "upload_url": "https://uploads.github.com/repos/alice/carts/releases/1/assets{?name,label}",
                            "assets": [
                                {
                                    "name": "cart.gguf",
                                    "url": "https://api.github.com/repos/alice/carts/releases/assets/99",
                                }
                            ],
                            "draft": False,
                        }
                    )
                return _FakeHTTPResponse({})

            pub.publish(
                gguf_file,
                "alice/carts@v0.2",
                token="ghp_unit_test",
                recipe=recipe,
                opener=_opener_reuse,
            )
            self.assertTrue(any(m == "DELETE" and u.endswith("/assets/99") for m, u in seen_reqs))
            self.assertTrue(any(m == "POST" and "?name=cart.gguf" in u for m, u in seen_reqs))

    def test_s3_publisher_and_cli_dry_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            peft_dir, gguf_file, recipe = _make_sample_peft_and_gguf(root)

            uploads: list[tuple[str, str, str, dict]] = []

            class _FakeS3:
                def upload_fileobj(self, fileobj, bucket, key, ExtraArgs=None):
                    uploads.append((len(fileobj.read()), bucket, key, ExtraArgs or {}))

            pub = S3Publisher()
            res = pub.publish(
                peft_dir,
                "s3://my-bucket/carts/v1",
                endpoint_url="http://minio.local:9000",
                region="us-east-1",
                recipe=recipe,
                client=_FakeS3(),
            )
            self.assertEqual(res.url, "s3://my-bucket/carts/v1/")
            self.assertIn("carts/v1/adapter_model.safetensors", res.files)
            self.assertIn("carts/v1/README.md", res.files)
            self.assertTrue(any(k == "carts/v1/adapter_config.json" and ea.get("ContentType") == "application/json" for _, _, k, ea in uploads))

            # publish_cartridge convenience entrypoint + CLI --dry-run --json across all 3 schemes.
            via_helper = publish_cartridge(peft_dir, "hf://alice/helper-lora", dry_run=True)
            self.assertEqual(via_helper.provider, "hf")

            for target, artifact, expected_prov in (
                ("hf://alice/cli-lora", peft_dir, "hf"),
                ("github://alice/cli-carts@v1", gguf_file, "github"),
                ("s3://cli-bucket/prefix", peft_dir, "s3"),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = wsp_main(["weights", "publish", str(artifact), target, "--dry-run", "--json"])
                self.assertEqual(rc, 0)
                data = json.loads(buf.getvalue())
                self.assertEqual(data["provider"], expected_prov)
                self.assertTrue(data["dry_run"])

            # Generated HF model card must reference unified package & CLI commands only.
            from wsp_workbench.weights.publishers import render_model_card

            card = render_model_card(
                peft_dir,
                destination="alice/demo-cartridge",
                recipe=recipe,
            )
            self.assertIn("wsp weights build", card)
            self.assertIn("wsp evolve", card)
            self.assertIn("Mad-Deecent/wsp-workbench", card)
            self.assertNotIn("wsp-evolve", card)
            self.assertNotIn("wsp build ", card)
            self.assertNotIn("evoswarm evolve", card)


if __name__ == "__main__":
    unittest.main()
