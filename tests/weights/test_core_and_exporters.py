"""Unit tests for streaming SVD core, compatibility gates, randctrl, and exporters (Seam 2)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from wsp_workbench.weights.arch import GENERIC_DECODER_SPEC, LLAMA_SPEC
from wsp_workbench.weights.core import (
    CompiledDelta,
    cache_donor_basis,
    check_compatibility,
    check_tokenizer_parity,
    compile_delta,
    fast_topk_svd,
    generate_spectrum_matched_randctrl,
    resolve_lora_dtype,
)
from wsp_workbench.weights.exporters import get_exporter, read_gguf_metadata
from wsp_workbench.weights.schema import BaseModelSpec, DonorSpec, RecipeSpec


def _make_synthetic_ckpt(
    directory: Path,
    weights: dict[str, torch.Tensor],
    model_type: str = "qwen2",
    vocab_size: int = 32,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(directory / "model.safetensors"))
    cfg = {
        "model_type": model_type,
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": vocab_size,
    }
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}), encoding="utf-8")
    return directory


def _base_weights(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "model.embed_tokens.weight": torch.randn((32, 32), generator=g, dtype=torch.float32) * 0.1,
        "lm_head.weight": torch.randn((32, 32), generator=g, dtype=torch.float32) * 0.1,
        "model.layers.0.input_layernorm.weight": torch.ones(32, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((32, 32), generator=g, dtype=torch.float32) * 0.1,
        "model.layers.0.self_attn.k_proj.weight": torch.randn((32, 32), generator=g, dtype=torch.float32) * 0.1,
        "model.layers.0.self_attn.v_proj.weight": torch.randn((32, 32), generator=g, dtype=torch.float32) * 0.1,
        "model.layers.0.mlp.down_proj.weight": torch.randn((32, 48), generator=g, dtype=torch.float32) * 0.1,
    }


class TestCoreAndExporters(unittest.TestCase):
    def test_no_load_file_used_in_src(self):
        src_root = Path(__file__).resolve().parents[2] / "src" / "wsp_workbench" / "weights"
        for p in src_root.rglob("*.py"):
            self.assertNotIn("load_file(", p.read_text(encoding="utf-8"), msg=f"Found load_file in {p}")

    def test_auto_lora_dtype_t4_vs_ampere(self):
        self.assertEqual(resolve_lora_dtype("auto", torch.device("cpu")), "fp16")
        with mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            self.assertEqual(resolve_lora_dtype("auto", torch.device("cuda", 0)), "fp16")
        with mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            self.assertEqual(resolve_lora_dtype("auto", torch.device("cuda", 0)), "bf16")

    def test_fast_topk_svd_tall_and_wide(self):
        g = torch.Generator().manual_seed(7)
        for shape in ((48, 32), (32, 48)):
            M = torch.randn(shape, generator=g, dtype=torch.float32)
            Uk, Sk, Vhk, s2 = fast_topk_svd(M, 8)
            _, S_ref, _ = torch.linalg.svd(M.double(), full_matrices=False)
            self.assertTrue(torch.allclose(Sk, S_ref[:8].float(), atol=1e-4, rtol=1e-4))
            recon = (Uk * Sk.unsqueeze(0)) @ Vhk
            self.assertEqual(recon.shape, shape)
            self.assertAlmostEqual(float(s2.sum().item()), float((S_ref**2).sum().item()), places=3)

    def test_check_green_and_red_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bw = _base_weights(1)
            base_dir = _make_synthetic_ckpt(root / "base", bw)

            # Green donor: tiny rank-2 shift on projections only (frozen embeddings)
            gw = {k: v.clone() for k, v in bw.items()}
            g = torch.Generator().manual_seed(2)
            u = torch.randn((32, 2), generator=g)
            v = torch.randn((32, 2), generator=g)
            gw["model.layers.0.self_attn.q_proj.weight"] += 1e-4 * (u @ v.T)
            green_dir = _make_synthetic_ckpt(root / "green", gw)

            rep_g = check_compatibility(base_dir, [green_dir], device="cpu")
            self.assertEqual(rep_g.overall_verdict, "green")
            self.assertTrue(rep_g.donors[0].ulp_bf16_merge_risk)

            # Red donor: shifted embedding ABI + broad noise
            rw = {k: v.clone() for k, v in bw.items()}
            rw["model.embed_tokens.weight"] += 0.05 * torch.randn_like(rw["model.embed_tokens.weight"])
            rw["model.layers.0.self_attn.q_proj.weight"] += 0.05 * torch.randn_like(rw["model.layers.0.self_attn.q_proj.weight"])
            red_dir = _make_synthetic_ckpt(root / "red", rw)

            rep_r = check_compatibility(base_dir, [red_dir], device="cpu")
            self.assertEqual(rep_r.overall_verdict, "red")

    def test_check_reports_independent_donor_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bw = _base_weights(3)
            base_dir = _make_synthetic_ckpt(root / "base", bw, model_type="qwen2")
            donor_dir = _make_synthetic_ckpt(root / "donor", bw, model_type="llama")
            # Override architectures so donor genuinely discovers as llama
            cfg_p = donor_dir / "config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["architectures"] = ["LlamaForCausalLM"]
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")

            rep = check_compatibility(base_dir, [donor_dir], device="cpu")
            self.assertEqual(rep.arch_family, "qwen2")
            self.assertEqual(rep.base_model_type, "qwen2")
            self.assertEqual(rep.donors[0].arch_family, "llama")
            self.assertEqual(rep.donors[0].model_type, "llama")
            self.assertEqual(rep.donors[0].arch_source, "exact_model_type")
            self.assertTrue(any("differs from base" in r for r in rep.donors[0].reasons))

    def test_cache_compile_randctrl_peft_and_merged_ulp_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bw = _base_weights(10)
            base_dir = _make_synthetic_ckpt(root / "base", bw)

            dw = {k: v.clone() for k, v in bw.items()}
            g = torch.Generator().manual_seed(20)
            # Tiny 0.05% rank-2 shift on q_proj only (triggers packed qkv sibling padding & bf16 ULP guard)
            d_q = torch.randn((32, 2), generator=g) @ torch.randn((2, 32), generator=g)
            d_q = d_q / torch.linalg.vector_norm(d_q) * (0.0005 * torch.linalg.vector_norm(bw["model.layers.0.self_attn.q_proj.weight"]))
            dw["model.layers.0.self_attn.q_proj.weight"] += d_q
            donor_dir = _make_synthetic_ckpt(root / "donor", dw)

            basis_dir = cache_donor_basis(base_dir, donor_dir, root / "basis", rank=4, device="cpu")
            self.assertTrue((basis_dir / "svd_basis.safetensors").exists())

            recipe = RecipeSpec(
                slug="unit/test-q",
                title="Test Q",
                description="Unit test",
                base_model=BaseModelSpec(model_id=str(base_dir), arch="qwen2", num_layers=2),
                max_rank=4,
                donors=[DonorSpec(name="d1", model_id=str(donor_dir), band_weights={"0:2": 1.0})],
            )
            delta = compile_delta(recipe, {"d1": basis_dir}, device="cpu")
            peft_dir = get_exporter("peft").export(delta, root / "peft_out", lora_dtype="fp16")
            cfg = json.loads((peft_dir / "adapter_config.json").read_text())
            self.assertEqual(cfg["r"], 2)
            # Packed-group sibling padding emits k_proj & v_proj zero-padded LoRAs alongside q_proj
            self.assertTrue({"q_proj", "k_proj", "v_proj"}.issubset(set(cfg["target_modules"])))

            # Exact spectrum-matched random control
            rc = generate_spectrum_matched_randctrl(delta, seed=3407)
            for k, (B_ref, A_ref) in delta.factors.items():
                B_r, A_r = rc.factors[k]
                s_ref = torch.linalg.svdvals(B_ref @ A_ref)
                s_rc = torch.linalg.svdvals(B_r @ A_r)
                self.assertTrue(torch.allclose(s_ref, s_rc, atol=1e-4, rtol=1e-3))

            # MergedExporter MUST refuse bf16 when relative displacement < 0.2%
            with self.assertRaises(ValueError):
                get_exporter("merged").export(delta, root / "merged_bf16", base_dir=base_dir, out_dtype="bf16")

            # MergedExporter succeeds cleanly in fp32 and reconstructs donor shift
            merged_dir = get_exporter("merged").export(delta, root / "merged_fp32", base_dir=base_dir, out_dtype="fp32")
            with safe_open(str(merged_dir / "model.safetensors"), framework="pt", device="cpu") as f:
                wq_m = f.get_tensor("model.layers.0.self_attn.q_proj.weight")
            self.assertTrue(torch.allclose(wq_m, dw["model.layers.0.self_attn.q_proj.weight"], atol=1e-5))

    def test_gguf_exporter_qwen2_dtypes_and_binary_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bw = _base_weights(10)
            base_dir = _make_synthetic_ckpt(root / "base", bw)

            dw = {k: v.clone() for k, v in bw.items()}
            g = torch.Generator().manual_seed(33)
            dq = torch.randn((32, 2), generator=g) @ torch.randn((2, 32), generator=g) * 0.01
            dd = torch.randn((32, 2), generator=g) @ torch.randn((2, 48), generator=g) * 0.01
            dw["model.layers.0.self_attn.q_proj.weight"] += dq
            dw["model.layers.0.mlp.down_proj.weight"] += dd
            donor_dir = _make_synthetic_ckpt(root / "donor", dw)

            basis_dir = cache_donor_basis(base_dir, donor_dir, root / "basis", rank=4, device="cpu")
            recipe = RecipeSpec(
                slug="unit/test-gguf",
                title="Test GGUF",
                description="Unit test GGUF LoRA roundtrip",
                base_model=BaseModelSpec(model_id=str(base_dir), arch="qwen2", num_layers=2),
                max_rank=4,
                donors=[DonorSpec(name="d1", model_id=str(donor_dir), band_weights={"0:2": 1.0})],
            )
            delta = compile_delta(recipe, {"d1": basis_dir}, device="cpu")
            r_pad = delta.effective_rank

            def _read_tensor(path: Path, meta: dict, tname: str) -> torch.Tensor:
                tinfo = next(t for t in meta["tensors"] if t["name"] == tname)
                ne0, ne1 = tinfo["dims"]
                gt = tinfo["ggml_type"]
                n_elems = ne0 * ne1
                with path.open("rb") as fh:
                    fh.seek(meta["data_offset"] + tinfo["offset"])
                    if gt == 0:
                        arr = np.frombuffer(fh.read(n_elems * 4), dtype="<f4").copy()
                        return torch.from_numpy(arr).reshape(ne1, ne0).float()
                    if gt == 1:
                        arr = np.frombuffer(fh.read(n_elems * 2), dtype="<f2").copy()
                        return torch.from_numpy(arr).reshape(ne1, ne0).float()
                    if gt == 30:
                        arr = np.frombuffer(fh.read(n_elems * 2), dtype="<u2").copy()
                        return torch.from_numpy(arr).view(torch.bfloat16).reshape(ne1, ne0).float()
                raise AssertionError(f"Unexpected ggml_type {gt}")

            cases = [
                ("fp32", 0, 0, 1e-5, root / "out_fp32"),  # directory target
                ("fp16", 1, 1, 1e-3, root / "cartridge_fp16.gguf"),  # explicit .gguf file target
                ("bf16", 30, 32, 2e-3, root / "cartridge_bf16.gguf"),
            ]
            for dt_name, exp_ggml_type, exp_file_type, atol, out_target in cases:
                gguf_path = get_exporter("gguf").export(delta, out_target, lora_dtype=dt_name, base_dir=base_dir)
                self.assertTrue(gguf_path.exists())
                if out_target.suffix == ".gguf":
                    self.assertEqual(gguf_path, out_target)
                else:
                    self.assertEqual(gguf_path, out_target / "adapter_model.gguf")
                    self.assertTrue((out_target / "wsp_metadata.json").exists())

                meta = read_gguf_metadata(gguf_path)
                self.assertEqual(meta["magic"], "GGUF")
                self.assertEqual(meta["version"], 3)
                self.assertEqual(meta["data_offset"] % 32, 0)
                kv = meta["kv"]
                self.assertEqual(kv["general.type"], "adapter")
                self.assertEqual(kv["general.architecture"], "qwen2")
                self.assertEqual(kv["adapter.type"], "lora")
                self.assertEqual(kv["adapter.lora.alpha"], float(r_pad))
                self.assertEqual(kv["general.file_type"], exp_file_type)

                by_name = {t["name"]: t for t in meta["tensors"]}
                # No zero-padded packed siblings for GGUF
                self.assertEqual(
                    sorted(by_name),
                    [
                        "blk.0.attn_q.weight.lora_a",
                        "blk.0.attn_q.weight.lora_b",
                        "blk.0.ffn_down.weight.lora_a",
                        "blk.0.ffn_down.weight.lora_b",
                    ],
                )
                for base_name, ref_delta in (
                    ("blk.0.attn_q.weight", dq),
                    ("blk.0.ffn_down.weight", dd),
                ):
                    ta = by_name[f"{base_name}.lora_a"]
                    tb = by_name[f"{base_name}.lora_b"]
                    self.assertEqual(ta["ggml_type"], exp_ggml_type)
                    self.assertEqual(tb["ggml_type"], exp_ggml_type)
                    self.assertEqual(ta["offset"] % 32, 0)
                    self.assertEqual(tb["offset"] % 32, 0)
                    out_f, in_f = ref_delta.shape
                    self.assertEqual(ta["dims"], [in_f, r_pad])
                    self.assertEqual(tb["dims"], [r_pad, out_f])
                    self.assertEqual(ta["dims"][1], tb["dims"][0])
                    a_mat = _read_tensor(gguf_path, meta, f"{base_name}.lora_a")
                    b_mat = _read_tensor(gguf_path, meta, f"{base_name}.lora_b")
                    self.assertTrue(torch.allclose(b_mat @ a_mat, ref_delta, atol=atol), msg=f"Mismatch for {dt_name} {base_name}")

    def test_gguf_exporter_llama_rope_permute_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = torch.Generator().manual_seed(99)
            r = 2
            # n_head=4 (head_dim=8 => q_proj out=32), n_head_kv=2 (head_dim=8 => k/v_proj out=16)
            factors = {
                "model.layers.0.self_attn.q_proj.weight": (torch.randn((32, r), generator=g), torch.randn((r, 32), generator=g)),
                "model.layers.0.self_attn.k_proj.weight": (torch.randn((16, r), generator=g), torch.randn((r, 32), generator=g)),
                "model.layers.0.self_attn.v_proj.weight": (torch.randn((16, r), generator=g), torch.randn((r, 32), generator=g)),
                "model.layers.0.mlp.down_proj.weight": (torch.randn((32, r), generator=g), torch.randn((r, 48), generator=g)),
            }
            llama_delta = CompiledDelta(
                name="llama-test",
                arch=LLAMA_SPEC,
                base_config_sha256="",
                lora_dtype="fp32",
                effective_rank=r,
                factors=factors,
                per_tensor_norms={},
                metadata={},
            )

            # Must refuse llama with q_proj/k_proj when base_dir/arch_name is omitted (ambiguous)
            # or when arch_name='llama' is given without head counts.
            with self.assertRaises(ValueError):
                get_exporter("gguf").export(llama_delta, root / "no_heads.gguf", lora_dtype="fp32")
            with self.assertRaises(ValueError):
                get_exporter("gguf").export(
                    llama_delta, root / "no_heads_explicit.gguf", lora_dtype="fp32", arch_name="llama"
                )

            llama_base = root / "llama_base"
            llama_base.mkdir()
            (llama_base / "config.json").write_text(
                json.dumps({"model_type": "llama", "num_attention_heads": 4, "num_key_value_heads": 2}),
                encoding="utf-8",
            )
            gguf_path = get_exporter("gguf").export(
                llama_delta, root / "llama_ok.gguf", lora_dtype="fp32", base_dir=llama_base
            )
            meta = read_gguf_metadata(gguf_path)
            self.assertEqual(meta["kv"]["general.architecture"], "llama")

            def _read_f32(tname: str) -> torch.Tensor:
                tinfo = next(t for t in meta["tensors"] if t["name"] == tname)
                ne0, ne1 = tinfo["dims"]
                with gguf_path.open("rb") as fh:
                    fh.seek(meta["data_offset"] + tinfo["offset"])
                    arr = np.frombuffer(fh.read(ne0 * ne1 * 4), dtype="<f4").copy()
                return torch.from_numpy(arr).reshape(ne1, ne0).float()

            def _ref_permute(b: torch.Tensor, n_heads: int) -> torch.Tensor:
                return b.reshape(n_heads, 2, b.shape[0] // n_heads // 2, b.shape[1]).swapaxes(1, 2).reshape(b.shape)

            self.assertTrue(
                torch.allclose(
                    _read_f32("blk.0.attn_q.weight.lora_b"),
                    _ref_permute(factors["model.layers.0.self_attn.q_proj.weight"][0], 4),
                    atol=1e-6,
                )
            )
            self.assertTrue(
                torch.allclose(
                    _read_f32("blk.0.attn_k.weight.lora_b"),
                    _ref_permute(factors["model.layers.0.self_attn.k_proj.weight"][0], 2),
                    atol=1e-6,
                )
            )
            self.assertTrue(
                torch.allclose(
                    _read_f32("blk.0.attn_v.weight.lora_b"),
                    factors["model.layers.0.self_attn.v_proj.weight"][0],
                    atol=1e-6,
                )
            )
            self.assertTrue(
                torch.allclose(
                    _read_f32("blk.0.ffn_down.weight.lora_b"),
                    factors["model.layers.0.mlp.down_proj.weight"][0],
                    atol=1e-6,
                )
            )

            # generic_decoder must require explicit arch_name
            generic_delta = CompiledDelta(
                name="generic-test",
                arch=GENERIC_DECODER_SPEC,
                base_config_sha256="",
                lora_dtype="fp32",
                effective_rank=r,
                factors={"model.layers.0.mlp.down_proj.weight": factors["model.layers.0.mlp.down_proj.weight"]},
                per_tensor_norms={},
                metadata={},
            )
            with self.assertRaises(ValueError):
                get_exporter("gguf").export(generic_delta, root / "gen_fail.gguf", lora_dtype="fp32")
            gen_ok = get_exporter("gguf").export(
                generic_delta, root / "gen_ok.gguf", lora_dtype="fp32", arch_name="qwen2"
            )
            self.assertEqual(read_gguf_metadata(gen_ok)["kv"]["general.architecture"], "qwen2")

    def test_gguf_exporter_qwen3_arch_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bw = _base_weights(11)
            qwen3_base = _make_synthetic_ckpt(root / "qwen3_base", bw, model_type="qwen3")

            dw = {k: v.clone() for k, v in bw.items()}
            g = torch.Generator().manual_seed(44)
            dw["model.layers.0.self_attn.q_proj.weight"] += (
                torch.randn((32, 2), generator=g) @ torch.randn((2, 32), generator=g) * 0.01
            )
            qwen3_donor = _make_synthetic_ckpt(root / "qwen3_donor", dw, model_type="qwen3")

            basis_dir = cache_donor_basis(qwen3_base, qwen3_donor, root / "qwen3_basis", rank=2, device="cpu")
            recipe = RecipeSpec(
                slug="unit/test-gguf-qwen3",
                title="Test GGUF Qwen3",
                description="Verify qwen3 model_type emits general.architecture=qwen3",
                base_model=BaseModelSpec(model_id=str(qwen3_base), arch="qwen2", num_layers=2),
                max_rank=2,
                donors=[DonorSpec(name="d1", model_id=str(qwen3_donor), band_weights={"0:2": 1.0})],
            )
            delta = compile_delta(recipe, {"d1": basis_dir}, device="cpu")
            # Even though QWEN2_SPEC groups qwen3 under family="qwen2", base_dir config.json wins.
            self.assertEqual(delta.arch.family, "qwen2")
            qwen3_out = get_exporter("gguf").export(
                delta, root / "qwen3.gguf", lora_dtype="fp16", base_dir=qwen3_base
            )
            self.assertEqual(read_gguf_metadata(qwen3_out)["kv"]["general.architecture"], "qwen3")

            # Also works for generic_decoder deltas when base_dir config.json has model_type="qwen3".
            generic_delta = CompiledDelta(
                name="generic-qwen3",
                arch=GENERIC_DECODER_SPEC,
                base_config_sha256="",
                lora_dtype="fp16",
                effective_rank=delta.effective_rank,
                factors=delta.factors,
                per_tensor_norms={},
                metadata={},
            )
            gen_qwen3_out = get_exporter("gguf").export(
                generic_delta, root / "gen_qwen3.gguf", lora_dtype="fp16", base_dir=qwen3_base
            )
            self.assertEqual(read_gguf_metadata(gen_qwen3_out)["kv"]["general.architecture"], "qwen3")

            # Preserves qwen2 emission when base_dir config.json has model_type="qwen2".
            qwen2_base = _make_synthetic_ckpt(root / "qwen2_base", bw, model_type="qwen2")
            qwen2_generic = CompiledDelta(
                name="generic-qwen2",
                arch=GENERIC_DECODER_SPEC,
                base_config_sha256="",
                lora_dtype="fp16",
                effective_rank=delta.effective_rank,
                factors=delta.factors,
                per_tensor_norms={},
                metadata={},
            )
            qwen2_out = get_exporter("gguf").export(
                qwen2_generic, root / "qwen2.gguf", lora_dtype="fp16", base_dir=qwen2_base
            )
            self.assertEqual(read_gguf_metadata(qwen2_out)["kv"]["general.architecture"], "qwen2")

    def test_gguf_exporter_ambiguous_and_contradictory_arch_guards(self):
        from wsp_workbench.weights.arch import QWEN2_SPEC

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = torch.Generator().manual_seed(77)
            factors = {
                "model.layers.0.mlp.down_proj.weight": (
                    torch.randn((32, 2), generator=g),
                    torch.randn((2, 48), generator=g),
                ),
            }
            qwen_family_delta = CompiledDelta(
                name="ambig-qwen",
                arch=QWEN2_SPEC,
                base_config_sha256="",
                lora_dtype="fp16",
                effective_rank=2,
                factors=factors,
                per_tensor_norms={},
                metadata={},
            )

            # Missing base_dir/config.json without explicit arch_name must raise (no silent qwen2 fallback).
            with self.assertRaises(ValueError):
                get_exporter("gguf").export(qwen_family_delta, root / "missing_cfg.gguf", lora_dtype="fp16")

            # Unrecognized model_type in config.json without explicit arch_name must raise.
            unrec_dir = root / "unrec"
            unrec_dir.mkdir()
            (unrec_dir / "config.json").write_text(json.dumps({"model_type": "qwen2_moe"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                get_exporter("gguf").export(
                    qwen_family_delta, root / "unrec.gguf", lora_dtype="fp16", base_dir=unrec_dir
                )

            # Contradictory explicit arch_name vs known config.json model_type must raise by default.
            qwen3_dir = root / "qwen3"
            qwen3_dir.mkdir()
            (qwen3_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                get_exporter("gguf").export(
                    qwen_family_delta,
                    root / "contradict.gguf",
                    lora_dtype="fp16",
                    base_dir=qwen3_dir,
                    arch_name="qwen2",
                )

            # Explicit override succeeds only when allow_arch_override=True.
            overridden = get_exporter("gguf").export(
                qwen_family_delta,
                root / "override.gguf",
                lora_dtype="fp16",
                base_dir=qwen3_dir,
                arch_name="qwen2",
                allow_arch_override=True,
            )
            self.assertEqual(read_gguf_metadata(overridden)["kv"]["general.architecture"], "qwen2")

    def test_tokenizer_parity_chat_template_jinja_local_match_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            donor_dir = root / "donor"
            base_dir.mkdir()
            donor_dir.mkdir()
            tok_cfg = json.dumps({"bos_token": "<s>", "eos_token": "</s>"})
            (base_dir / "tokenizer_config.json").write_text(tok_cfg, encoding="utf-8")
            (donor_dir / "tokenizer_config.json").write_text(tok_cfg, encoding="utf-8")

            # (1) Matching chat_template.jinja files (whitespace-normalized)
            (base_dir / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}\n", encoding="utf-8")
            (donor_dir / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}", encoding="utf-8")
            res = check_tokenizer_parity(base_dir, donor_dir)
            self.assertTrue(res["checked"])
            self.assertTrue(res["chat_template_match"])

            # Cross-source match: inline tokenizer_config.json vs chat_template.jinja
            (base_dir / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "bos_token": "<s>",
                        "eos_token": "</s>",
                        "chat_template": "  {% for m in messages %}{{ m.content }}{% endfor %}\n",
                    }
                ),
                encoding="utf-8",
            )
            (base_dir / "chat_template.jinja").unlink()
            self.assertTrue(check_tokenizer_parity(base_dir, donor_dir)["chat_template_match"])

            # (2) Mismatching chat_template.jinja files
            (base_dir / "tokenizer_config.json").write_text(tok_cfg, encoding="utf-8")
            (base_dir / "chat_template.jinja").write_text("TEMPLATE_A\n", encoding="utf-8")
            (donor_dir / "chat_template.jinja").write_text("TEMPLATE_B\n", encoding="utf-8")
            res_mismatch = check_tokenizer_parity(base_dir, donor_dir)
            self.assertTrue(res_mismatch["checked"])
            self.assertFalse(res_mismatch["chat_template_match"])

            # One-sided chat_template.jinja vs absent must mismatch
            (donor_dir / "chat_template.jinja").unlink()
            self.assertFalse(check_tokenizer_parity(base_dir, donor_dir)["chat_template_match"])

            # Empty/whitespace chat_template.jinja treated as absent
            (base_dir / "chat_template.jinja").write_text("   \n", encoding="utf-8")
            self.assertTrue(check_tokenizer_parity(base_dir, donor_dir)["chat_template_match"])

            # Standalone chat_template.jinja takes precedence over inline tokenizer_config.json
            # Direction 1: identical inline templates, different standalone files -> mismatch
            (base_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": "INLINE_SAME"}),
                encoding="utf-8",
            )
            (donor_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": "INLINE_SAME"}),
                encoding="utf-8",
            )
            (base_dir / "chat_template.jinja").write_text("FILE_A\n", encoding="utf-8")
            (donor_dir / "chat_template.jinja").write_text("FILE_B\n", encoding="utf-8")
            self.assertFalse(check_tokenizer_parity(base_dir, donor_dir)["chat_template_match"])

            # Direction 2: different inline templates, identical standalone files -> match
            (base_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": "INLINE_A"}),
                encoding="utf-8",
            )
            (donor_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": "INLINE_B"}),
                encoding="utf-8",
            )
            (base_dir / "chat_template.jinja").write_text("FILE_SHARED\n", encoding="utf-8")
            (donor_dir / "chat_template.jinja").write_text("FILE_SHARED", encoding="utf-8")
            self.assertTrue(check_tokenizer_parity(base_dir, donor_dir)["chat_template_match"])

            # One-sided standalone override vs matching inline template -> mismatch
            (base_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": "SHARED"}),
                encoding="utf-8",
            )
            (donor_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": "SHARED"}),
                encoding="utf-8",
            )
            (base_dir / "chat_template.jinja").write_text("OVERRIDE\n", encoding="utf-8")
            (donor_dir / "chat_template.jinja").unlink()
            self.assertFalse(check_tokenizer_parity(base_dir, donor_dir)["chat_template_match"])

            # Blank standalone chat_template.jinja overrides inline template unconditionally -> mismatch
            (base_dir / "chat_template.jinja").write_text("   \n", encoding="utf-8")
            self.assertFalse(check_tokenizer_parity(base_dir, donor_dir)["chat_template_match"])

            # List-format chat_template preserved unchanged
            (base_dir / "chat_template.jinja").unlink()
            list_tpl = [{"name": "default", "template": "{{ content }}"}]
            (base_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": list_tpl}),
                encoding="utf-8",
            )
            (donor_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": list_tpl}),
                encoding="utf-8",
            )
            self.assertTrue(check_tokenizer_parity(base_dir, donor_dir)["chat_template_match"])

    def test_tokenizer_parity_chat_template_jinja_hf_hub_mocked(self):
        import types

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bw = _base_weights(3)
            base_dir = _make_synthetic_ckpt(root / "hf_base", bw)
            donor_match = _make_synthetic_ckpt(root / "hf_donor_match", bw)
            donor_diff = _make_synthetic_ckpt(root / "hf_donor_diff", bw)
            (base_dir / "chat_template.jinja").write_text("TPL_SHARED\n", encoding="utf-8")
            (donor_match / "chat_template.jinja").write_text("TPL_SHARED", encoding="utf-8")
            (donor_diff / "chat_template.jinja").write_text("TPL_OTHER\n", encoding="utf-8")

            repo_map = {
                "org/base-model": str(base_dir),
                "org/donor-match": str(donor_match),
                "org/donor-diff": str(donor_diff),
            }
            calls: list[dict[str, object]] = []

            def _fake_snapshot_download(repo_id, revision=None, cache_dir=None, allow_patterns=None, ignore_patterns=None):
                calls.append({"repo_id": repo_id, "allow_patterns": list(allow_patterns or [])})
                return repo_map[repo_id]

            fake_hub = types.ModuleType("huggingface_hub")
            fake_hub.snapshot_download = _fake_snapshot_download
            with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hub}):
                report = check_compatibility(
                    "org/base-model",
                    ["org/donor-match", "org/donor-diff"],
                    device="cpu",
                )

            self.assertEqual(len(calls), 3)
            for call in calls:
                self.assertIn("chat_template.jinja", call["allow_patterns"])
            self.assertTrue(report.donors[0].tokenizer_check["chat_template_match"])
            self.assertFalse(report.donors[1].tokenizer_check["chat_template_match"])

    def test_compile_delta_uses_resolved_arch_family_and_model_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            basis_dir = root / "phi3_basis"
            basis_dir.mkdir()
            g = torch.Generator().manual_seed(77)
            u_qkv, _ = torch.linalg.qr(torch.randn((24, 2), generator=g), mode="reduced")
            vh_qkv, _ = torch.linalg.qr(torch.randn((16, 2), generator=g), mode="reduced")
            u_gu, _ = torch.linalg.qr(torch.randn((32, 2), generator=g), mode="reduced")
            vh_gu, _ = torch.linalg.qr(torch.randn((16, 2), generator=g), mode="reduced")
            s = torch.tensor([1.5, 0.5], dtype=torch.float32)
            save_file(
                {
                    "model.layers.0.self_attn.qkv_proj.weight::U": u_qkv.contiguous(),
                    "model.layers.0.self_attn.qkv_proj.weight::S": s.clone(),
                    "model.layers.0.self_attn.qkv_proj.weight::Vh": vh_qkv.T.contiguous(),
                    "model.layers.0.mlp.gate_up_proj.weight::U": u_gu.contiguous(),
                    "model.layers.0.mlp.gate_up_proj.weight::S": s.clone(),
                    "model.layers.0.mlp.gate_up_proj.weight::Vh": vh_gu.T.contiguous(),
                },
                str(basis_dir / "svd_basis.safetensors"),
            )
            # Manifest intentionally omits arch_family to verify compile_delta
            # resolves recipe.base_model.arch_family rather than falling back to generic_decoder.
            (basis_dir / "manifest.json").write_text(
                json.dumps({"schema_version": "2.0", "config_check": {"base_config_sha256": "deadbeef"}}),
                encoding="utf-8",
            )

            recipe_phi3 = RecipeSpec(
                slug="unit/phi3-arch-family",
                title="Phi3 arch_family without legacy arch",
                description="Ensure arch=None with arch_family=phi3 resolves PHI3_SPEC.",
                base_model=BaseModelSpec(model_id="org/phi3-base", arch_family="phi3", num_layers=1),
                max_rank=2,
                donors=[
                    DonorSpec(
                        name="d1",
                        model_id="org/phi3-donor",
                        band_weights={"0:2": 1.0},
                        module_weights={"attn": 0.0, "mlp": 1.0},
                    )
                ],
            )
            delta_phi3 = compile_delta(recipe_phi3, {"d1": basis_dir}, device="cpu")
            self.assertEqual(delta_phi3.arch.family, "phi3")
            # Because PHI3_SPEC classifies qkv_proj as attn (weight=0.0) and gate_up_proj as mlp (weight=1.0),
            # only gate_up_proj survives. Under the old generic_decoder bug both survived at weight=1.0.
            self.assertEqual(list(delta_phi3.factors.keys()), ["model.layers.0.mlp.gate_up_proj.weight"])

            # Explicit arch_family is also not silently overwritten by a mismatched manifest arch_family.
            (basis_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "arch_family": "qwen2",
                        "config_check": {"base_config_sha256": "deadbeef"},
                    }
                ),
                encoding="utf-8",
            )
            delta_phi3_no_override = compile_delta(recipe_phi3, {"d1": basis_dir}, device="cpu")
            self.assertEqual(delta_phi3_no_override.arch.family, "phi3")
            self.assertEqual(
                list(delta_phi3_no_override.factors.keys()),
                ["model.layers.0.mlp.gate_up_proj.weight"],
            )

            # model_type alone (arch=None, arch_family=None) resolves through the registry too.
            (basis_dir / "manifest.json").write_text(
                json.dumps({"schema_version": "2.0", "config_check": {"base_config_sha256": "deadbeef"}}),
                encoding="utf-8",
            )
            recipe_q3 = RecipeSpec(
                slug="unit/qwen3-model-type",
                title="Qwen3 model_type without legacy arch",
                description="Ensure arch=None with model_type=qwen3 resolves qwen2 family.",
                base_model=BaseModelSpec(model_id="org/qwen3-base", model_type="qwen3", num_layers=1),
                max_rank=2,
                donors=[DonorSpec(name="d1", model_id="org/qwen3-donor", band_weights={"0:2": 1.0})],
            )
            delta_q3 = compile_delta(recipe_q3, {"d1": basis_dir}, device="cpu")
            self.assertEqual(delta_q3.arch.family, "qwen2")

            # Explicit generic_decoder declaration stays authoritative over manifest arch_family.
            (basis_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "arch_family": "qwen2",
                        "config_check": {"base_config_sha256": "deadbeef"},
                    }
                ),
                encoding="utf-8",
            )
            recipe_explicit_generic = RecipeSpec(
                slug="unit/explicit-generic",
                title="Explicit generic_decoder",
                description="Explicit generic_decoder must not be overwritten by donor manifest.",
                base_model=BaseModelSpec(
                    model_id="org/generic-base",
                    arch_family="generic_decoder",
                    num_layers=1,
                ),
                max_rank=2,
                donors=[DonorSpec(name="d1", model_id="org/generic-donor", band_weights={"0:2": 1.0})],
            )
            delta_generic = compile_delta(recipe_explicit_generic, {"d1": basis_dir}, device="cpu")
            self.assertEqual(delta_generic.arch.family, "generic_decoder")

            # Omitted arch metadata still infers from donor manifest arch_family.
            recipe_undeclared = RecipeSpec(
                slug="unit/undeclared-arch",
                title="Undeclared arch",
                description="Omitted arch fields should still infer from donor manifest.",
                base_model=BaseModelSpec(model_id="org/undeclared-base", num_layers=1),
                max_rank=2,
                donors=[DonorSpec(name="d1", model_id="org/undeclared-donor", band_weights={"0:2": 1.0})],
            )
            delta_inferred = compile_delta(recipe_undeclared, {"d1": basis_dir}, device="cpu")
            self.assertEqual(delta_inferred.arch.family, "qwen2")


if __name__ == "__main__":
    unittest.main()
