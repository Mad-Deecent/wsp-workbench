"""Streaming SVD engine, hardware-aware dtype selection, parity gates, and basis compiler."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from wsp_workbench.weights.arch import (
    ArchSpec,
    DiscoveredArch,
    classify_tensor,
    discover_checkpoint_arch,
    resolve_arch,
)
from wsp_workbench.weights.schema import RecipeSpec, parse_band_slice

_CRITICAL_CONFIG_KEYS = (
    "architectures",
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "rope_theta",
    "rope_scaling",
    "tie_word_embeddings",
)

_TORCH_DTYPE_MAP = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def torch_dtype(name: str) -> torch.dtype:
    key = name.lower()
    if key not in _TORCH_DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {sorted(_TORCH_DTYPE_MAP)}.")
    return _TORCH_DTYPE_MAP[key]


def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {spec!r} but CUDA is not available.")
    return torch.device(spec)


def resolve_lora_dtype(spec: str = "auto", device: torch.device | str = "auto") -> str:
    """Choose LoRA dtype cleanly across hardware generations.

    On Turing GPUs (`sm_75`, e.g. free Google Colab T4), `bfloat16` lacks native
    TensorCore support and only has 7 mantissa bits; `fp16` (10 mantissa bits) is
    both faster and 8x finer in relative precision. On Ampere/Hopper/Blackwell
    (`sm_80+`), default to `bf16`.
    """
    if spec != "auto":
        key = spec.lower()
        if key in ("fp16", "float16"):
            return "fp16"
        if key in ("bf16", "bfloat16"):
            return "bf16"
        if key in ("fp32", "float32"):
            return "fp32"
        raise ValueError(f"Unsupported lora_dtype {spec!r}.")
    dev = resolve_device(device) if isinstance(device, str) else device
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        return "bf16" if major >= 8 else "fp16"
    return "fp16"


def resolve_model_dir(
    model_id_or_path: str | Path,
    revision: str | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Return local checkpoint directory or fetch safetensors/config files from Hugging Face Hub."""
    p = Path(model_id_or_path)
    if p.exists():
        return p.resolve()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            f"Model path {model_id_or_path!r} does not exist locally and 'huggingface_hub' is not "
            "installed. Install with: pip install 'wsp-workbench[hub]'"
        ) from exc
    local = snapshot_download(
        repo_id=str(model_id_or_path),
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir else None,
        allow_patterns=[
            "*.safetensors",
            "*.json",
            "tokenizer*",
            "*.model",
            "*.txt",
            "chat_template.jinja",
        ],
        ignore_patterns=["*.bin", "*.gguf", "*.pt", "*.pth", "*.msgpack"],
    )
    return Path(local).resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SafeTensorReader:
    """Streaming reader over single-file or sharded safetensors checkpoints (never uses load_file)."""

    def __init__(self, path: Path | str):
        self.root = Path(path)
        if self.root.is_file():
            self._key_to_file = self._index_single(self.root)
            self.weight_map: dict[str, str] | None = None
        else:
            idx_path = self.root / "model.safetensors.index.json"
            single_path = self.root / "model.safetensors"
            if idx_path.exists():
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                self.weight_map = dict(idx["weight_map"])
                self._key_to_file = {k: self.root / fn for k, fn in self.weight_map.items()}
            elif single_path.exists():
                self._key_to_file = self._index_single(single_path)
                self.weight_map = None
            else:
                shards = sorted(self.root.glob("*.safetensors"))
                if not shards:
                    raise FileNotFoundError(f"No .safetensors files found in {self.root}")
                self._key_to_file = {}
                for sh in shards:
                    with safe_open(str(sh), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            self._key_to_file[k] = sh
                self.weight_map = None
        self._handles: dict[Path, Any] = {}

    @staticmethod
    def _index_single(file_path: Path) -> dict[str, Path]:
        with safe_open(str(file_path), framework="pt", device="cpu") as f:
            return {k: file_path for k in f.keys()}

    def keys(self) -> list[str]:
        return sorted(self._key_to_file.keys())

    def has_key(self, key: str) -> bool:
        return key in self._key_to_file

    def file_for(self, key: str) -> Path:
        return self._key_to_file[key]

    def _open(self, file_path: Path) -> Any:
        h = self._handles.get(file_path)
        if h is None:
            h = safe_open(str(file_path), framework="pt", device="cpu")
            self._handles[file_path] = h
        return h

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._open(self._key_to_file[key]).get_tensor(key)

    def get_shape(self, key: str) -> tuple[int, ...]:
        return tuple(self._open(self._key_to_file[key]).get_slice(key).get_shape())

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> SafeTensorReader:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def check_config_parity(base_dir: Path, donor_dir: Path) -> dict[str, Any]:
    bp, rp = base_dir / "config.json", donor_dir / "config.json"
    if not bp.exists() or not rp.exists():
        return {
            "checked": False,
            "critical_mismatches": {},
            "framing_mismatches": {},
            "base_config_sha256": sha256_file(bp) if bp.exists() else None,
            "ref_config_sha256": sha256_file(rp) if rp.exists() else None,
        }
    bc = json.loads(bp.read_text(encoding="utf-8"))
    rc = json.loads(rp.read_text(encoding="utf-8"))
    critical: dict[str, list[Any]] = {}
    framing: dict[str, list[Any]] = {}
    for k in _CRITICAL_CONFIG_KEYS:
        if bc.get(k) != rc.get(k):
            critical[k] = [bc.get(k), rc.get(k)]
    for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if bc.get(k) != rc.get(k):
            framing[k] = [bc.get(k), rc.get(k)]
    return {
        "checked": True,
        "critical_mismatches": critical,
        "framing_mismatches": framing,
        "base_config_sha256": sha256_file(bp),
        "ref_config_sha256": sha256_file(rp),
    }


def _read_chat_template(model_dir: Path, tokenizer_cfg: Mapping[str, Any]) -> Any:
    """Return standalone chat_template.jinja (transformers 4.52+ precedence) or tokenizer_config.json chat_template."""
    jinja_path = model_dir / "chat_template.jinja"
    if jinja_path.is_file():
        return jinja_path.read_text(encoding="utf-8").strip() or None
    ct = tokenizer_cfg.get("chat_template")
    if isinstance(ct, str):
        return ct.strip() or None
    return ct


def check_tokenizer_parity(base_dir: Path, donor_dir: Path) -> dict[str, Any]:
    bt, rt = base_dir / "tokenizer_config.json", donor_dir / "tokenizer_config.json"
    if not bt.exists() or not rt.exists():
        return {"checked": False, "chat_template_match": None, "mismatches": {}}
    bc = json.loads(bt.read_text(encoding="utf-8"))
    rc = json.loads(rt.read_text(encoding="utf-8"))
    mismatches: dict[str, list[Any]] = {}
    for k in ("bos_token", "eos_token", "pad_token"):
        if bc.get(k) != rc.get(k):
            mismatches[k] = [bc.get(k), rc.get(k)]
    bct = _read_chat_template(base_dir, bc)
    rct = _read_chat_template(donor_dir, rc)
    ct_match = (bct == rct) if (bct is not None or rct is not None) else True
    return {"checked": True, "chat_template_match": ct_match, "mismatches": mismatches}


def check_tensor_parity(base_reader: SafeTensorReader, donor_reader: SafeTensorReader) -> dict[str, Any]:
    bk, dk = set(base_reader.keys()), set(donor_reader.keys())
    only_base = sorted(bk - dk)
    only_donor = sorted(dk - bk)
    shape_mismatches: dict[str, list[list[int]]] = {}
    for k in sorted(bk & dk):
        bs = base_reader.get_shape(k)
        ds = donor_reader.get_shape(k)
        if bs != ds:
            shape_mismatches[k] = [list(bs), list(ds)]
    return {
        "only_in_base": only_base,
        "only_in_donor": only_donor,
        "shape_mismatches": shape_mismatches,
        "ok": not only_base and not only_donor and not shape_mismatches,
    }


def fast_svd_s2(delta: torch.Tensor) -> torch.Tensor:
    """Exact squared singular values via float64 symmetric Gram eigvalsh."""
    m, n = delta.shape
    df = delta.to(torch.float64)
    gram = (df @ df.T) if m <= n else (df.T @ df)
    eig = torch.linalg.eigvalsh(gram)
    return torch.clamp(eig, min=0.0).flip(0)


def fast_topk_svd(
    delta: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-k SVD via float64 Gram eigh + orthogonal projection.

    Returns (U_k, S_k, Vh_k, s2_all) in float32 (s2_all in float64).
    """
    m, n = delta.shape
    rmax = min(m, n)
    ke = min(k, rmax)
    df = delta.to(torch.float64)
    if m <= n:
        gram = df @ df.T
        eigvals, eigvecs = torch.linalg.eigh(gram)
        s2_all = torch.clamp(eigvals, min=0.0).flip(0)
        Uk = eigvecs[:, -ke:].flip(1)
        Sk = torch.sqrt(s2_all[:ke])
        safe_s = torch.where(Sk > 1e-12, Sk, torch.ones_like(Sk))
        Vhk = (Uk.T @ df) / safe_s.unsqueeze(1)
        Vhk = torch.where((Sk > 1e-12).unsqueeze(1), Vhk, torch.zeros_like(Vhk))
    else:
        gram = df.T @ df
        eigvals, eigvecs = torch.linalg.eigh(gram)
        s2_all = torch.clamp(eigvals, min=0.0).flip(0)
        Vk = eigvecs[:, -ke:].flip(1)
        Sk = torch.sqrt(s2_all[:ke])
        safe_s = torch.where(Sk > 1e-12, Sk, torch.ones_like(Sk))
        Uk = (df @ Vk) / safe_s.unsqueeze(0)
        Uk = torch.where((Sk > 1e-12).unsqueeze(0), Uk, torch.zeros_like(Uk))
        Vhk = Vk.T
    return Uk.to(torch.float32), Sk.to(torch.float32), Vhk.to(torch.float32), s2_all


@dataclass
class DonorCheckResult:
    donor_id: str
    arch_family: str
    verdict: str  # "green" | "yellow" | "red"
    reasons: list[str]
    n_proj2d: int
    mean_rel_fro: float
    embed_mean_rel_fro: float
    lm_head_mean_rel_fro: float
    norm_mean_rel_fro: float
    mean_stable_rank: float
    mean_top4_energy: float
    mean_top16_energy: float
    mean_top64_energy: float
    ulp_bf16_merge_risk: bool
    parity_ok: bool
    config_check: dict[str, Any]
    tokenizer_check: dict[str, Any]
    tensor_parity: dict[str, Any]
    model_type: str | None = None
    arch_source: str = "exact_model_type"

    def to_dict(self) -> dict[str, Any]:
        return {
            "donor_id": self.donor_id,
            "arch_family": self.arch_family,
            "model_type": self.model_type,
            "arch_source": self.arch_source,
            "verdict": self.verdict,
            "reasons": self.reasons,
            "n_proj2d": self.n_proj2d,
            "mean_rel_fro": round(self.mean_rel_fro, 6),
            "embed_mean_rel_fro": round(self.embed_mean_rel_fro, 6),
            "lm_head_mean_rel_fro": round(self.lm_head_mean_rel_fro, 6),
            "norm_mean_rel_fro": round(self.norm_mean_rel_fro, 6),
            "mean_stable_rank": round(self.mean_stable_rank, 2),
            "mean_top4_energy": round(self.mean_top4_energy, 4),
            "mean_top16_energy": round(self.mean_top16_energy, 4),
            "mean_top64_energy": round(self.mean_top64_energy, 4),
            "ulp_bf16_merge_risk": self.ulp_bf16_merge_risk,
            "parity_ok": self.parity_ok,
            "config_check": self.config_check,
            "tokenizer_check": self.tokenizer_check,
            "tensor_parity": self.tensor_parity,
        }


@dataclass
class CompatibilityReport:
    base_id: str
    arch_family: str
    recommended_lora_dtype: str
    donors: list[DonorCheckResult]
    base_model_type: str | None = None
    base_arch_source: str = "exact_model_type"

    @property
    def overall_verdict(self) -> str:
        verdicts = {d.verdict for d in self.donors}
        if "red" in verdicts:
            return "red"
        if "yellow" in verdicts:
            return "yellow"
        return "green"

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_id": self.base_id,
            "arch_family": self.arch_family,
            "base_model_type": self.base_model_type,
            "base_arch_source": self.base_arch_source,
            "recommended_lora_dtype": self.recommended_lora_dtype,
            "overall_verdict": self.overall_verdict,
            "donors": [d.to_dict() for d in self.donors],
        }


def _check_single_donor(
    base_dir: Path,
    donor_dir: Path,
    arch: ArchSpec,
    device: torch.device,
    topk: int = 64,
    donor_label: str | None = None,
    donor_arch: DiscoveredArch | None = None,
) -> DonorCheckResult:
    cfg_chk = check_config_parity(base_dir, donor_dir)
    tok_chk = check_tokenizer_parity(base_dir, donor_dir)
    d_disc = donor_arch if donor_arch is not None else discover_checkpoint_arch(donor_dir)

    with SafeTensorReader(base_dir) as br, SafeTensorReader(donor_dir) as dr:
        tpar = check_tensor_parity(br, dr)
        proj_rel: list[float] = []
        embed_rel: list[float] = []
        lm_head_rel: list[float] = []
        norm_rel: list[float] = []
        sranks: list[float] = []
        e4: list[float] = []
        e16: list[float] = []
        e64: list[float] = []

        common = sorted(set(br.keys()) & set(dr.keys()))
        for key in common:
            if br.get_shape(key) != dr.get_shape(key):
                continue
            info = classify_tensor(key, arch)
            wb = br.get_tensor(key).to(device=device, dtype=torch.float32)
            wd = dr.get_tensor(key).to(device=device, dtype=torch.float32)
            d = wd - wb
            bnorm = float(torch.linalg.vector_norm(wb).item())
            dnorm = float(torch.linalg.vector_norm(d).item())
            rf = (dnorm / bnorm) if bnorm > 0 else 0.0

            if info.role == "embed":
                embed_rel.append(rf)
            elif info.role == "lm_head":
                lm_head_rel.append(rf)
            elif info.role == "norm":
                norm_rel.append(rf)
            elif info.role in ("attn", "mlp") and d.ndim == 2:
                proj_rel.append(rf)
                s2 = fast_svd_s2(d)
                tot = float(s2.sum().item())
                if tot > 0:
                    s2_max = float(s2[0].item())
                    sranks.append(tot / s2_max if s2_max > 0 else 0.0)
                    e4.append(float(s2[: min(4, s2.numel())].sum().item()) / tot)
                    e16.append(float(s2[: min(16, s2.numel())].sum().item()) / tot)
                    e64.append(float(s2[: min(min(64, topk), s2.numel())].sum().item()) / tot)
            del wb, wd, d

    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    m_proj = _mean(proj_rel)
    m_emb = _mean(embed_rel)
    m_lmh = _mean(lm_head_rel)
    m_norm = _mean(norm_rel)
    m_sr = _mean(sranks)
    parity_ok = bool(tpar["ok"]) and not cfg_chk["critical_mismatches"]
    ulp_risk = 0.0 < m_proj < 0.002

    reasons: list[str] = []
    verdict = "green"
    if not parity_ok:
        verdict = "red"
        if not tpar["ok"]:
            reasons.append(
                f"tensor parity mismatch (only_base={len(tpar['only_in_base'])}, "
                f"only_donor={len(tpar['only_in_donor'])}, shape_mismatch={len(tpar['shape_mismatches'])})"
            )
        if cfg_chk["critical_mismatches"]:
            reasons.append(f"critical config mismatches: {sorted(cfg_chk['critical_mismatches'].keys())}")
    if m_emb >= 0.05 or m_lmh >= 0.05:
        verdict = "red"
        reasons.append(
            f"embedding/lm_head interface shifted substantially (embed={m_emb*100:.2f}%, lm_head={m_lmh*100:.2f}%)"
        )
    if m_sr >= 100.0:
        verdict = "red"
        reasons.append(
            f"broad spectral spread (mean_stable_rank={m_sr:.1f} >= 100; typical of distillation/retraining)"
        )
    if verdict == "green" and (m_emb >= 0.01 or m_lmh >= 0.01 or m_sr >= 35.0):
        verdict = "yellow"
        reasons.append(
            f"moderate shift/spread (embed={m_emb*100:.2f}%, mean_stable_rank={m_sr:.1f}); test higher rank & guardrails"
        )
    if ulp_risk:
        reasons.append(
            f"mean_rel_fro={m_proj*100:.4f}% is below bf16 ULP (~0.78%): use unmerged LoRA or fp32/fp16 merge"
        )
    if d_disc.arch_family != arch.family:
        reasons.append(
            f"donor architecture family {d_disc.arch_family!r} differs from base {arch.family!r}"
        )
    if d_disc.source == "unknown":
        reasons.append(
            f"donor architecture unknown (model_type={d_disc.model_type!r}); verify tensor/ABI parity carefully"
        )
    if verdict == "green" and not reasons:
        reasons.append("compatible ABI and concentrated spectrum suitable for low-rank cartridge extraction")

    return DonorCheckResult(
        donor_id=donor_label or str(donor_dir),
        arch_family=d_disc.arch_family,
        model_type=d_disc.model_type,
        arch_source=d_disc.source,
        verdict=verdict,
        reasons=reasons,
        n_proj2d=len(proj_rel),
        mean_rel_fro=m_proj,
        embed_mean_rel_fro=m_emb,
        lm_head_mean_rel_fro=m_lmh,
        norm_mean_rel_fro=m_norm,
        mean_stable_rank=m_sr,
        mean_top4_energy=_mean(e4),
        mean_top16_energy=_mean(e16),
        mean_top64_energy=_mean(e64),
        ulp_bf16_merge_risk=ulp_risk,
        parity_ok=parity_ok,
        config_check=cfg_chk,
        tokenizer_check=tok_chk,
        tensor_parity=tpar,
    )


def check_compatibility(
    base_model: str | Path,
    donors: list[str | Path],
    topk: int = 64,
    device: str = "auto",
) -> CompatibilityReport:
    """Run streaming pre-flight ABI and spectral-concentration checks across 1+ donors."""
    dev = resolve_device(device)
    base_dir = resolve_model_dir(base_model)
    base_disc = discover_checkpoint_arch(base_dir)
    rec_dtype = resolve_lora_dtype("auto", dev)
    results = []
    for d_ref in donors:
        d_dir = resolve_model_dir(d_ref)
        donor_disc = discover_checkpoint_arch(d_dir)
        results.append(
            _check_single_donor(
                base_dir,
                d_dir,
                base_disc.spec,
                dev,
                topk=topk,
                donor_label=str(d_ref),
                donor_arch=donor_disc,
            )
        )
    return CompatibilityReport(
        base_id=str(base_model),
        arch_family=base_disc.arch_family,
        base_model_type=base_disc.model_type,
        base_arch_source=base_disc.source,
        recommended_lora_dtype=rec_dtype,
        donors=results,
    )


def cache_donor_basis(
    base_model: str | Path,
    donor_model: str | Path,
    out_dir: str | Path,
    rank: int = 64,
    device: str = "auto",
    force: bool = False,
) -> Path:
    """Stream base & donor checkpoints and cache top-k SVD factors as svd_basis.safetensors."""
    dev = resolve_device(device)
    base_dir = resolve_model_dir(base_model)
    donor_dir = resolve_model_dir(donor_model)
    arch = resolve_arch(base_dir)
    cfg_chk = check_config_parity(base_dir, donor_dir)
    if cfg_chk["critical_mismatches"] and not force:
        raise ValueError(
            f"Critical config mismatches between base and donor: {cfg_chk['critical_mismatches']}. Pass force=True to override."
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tensors_out: dict[str, torch.Tensor] = {}
    per_key_meta: dict[str, dict[str, Any]] = {}

    with SafeTensorReader(base_dir) as br, SafeTensorReader(donor_dir) as dr:
        tpar = check_tensor_parity(br, dr)
        if not tpar["ok"] and not force:
            raise ValueError(
                f"Tensor parity check failed (only_base={len(tpar['only_in_base'])}, "
                f"only_donor={len(tpar['only_in_donor'])}, shape_mismatch={len(tpar['shape_mismatches'])})."
            )
        for key in sorted(set(br.keys()) & set(dr.keys())):
            info = classify_tensor(key, arch)
            if info.role not in ("attn", "mlp") or len(br.get_shape(key)) != 2:
                continue
            wb = br.get_tensor(key).to(device=dev, dtype=torch.float32)
            wd = dr.get_tensor(key).to(device=dev, dtype=torch.float32)
            d = wd - wb
            Uk, Sk, Vhk, s2_all = fast_topk_svd(d, rank)
            tot = float(s2_all.sum().item())
            kept = float(s2_all[: Sk.numel()].sum().item())
            tensors_out[f"{key}::U"] = Uk.detach().cpu().contiguous()
            tensors_out[f"{key}::S"] = Sk.detach().cpu().contiguous()
            tensors_out[f"{key}::Vh"] = Vhk.detach().cpu().contiguous()
            per_key_meta[key] = {
                "shape": list(d.shape),
                "rank": int(Sk.numel()),
                "energy_captured": (kept / tot) if tot > 0 else 0.0,
                "delta_fro": math.sqrt(tot),
            }
            del wb, wd, d, Uk, Sk, Vhk, s2_all

    save_file(tensors_out, str(out_path / "svd_basis.safetensors"))
    manifest = {
        "schema_version": "2.0",
        "arch_family": arch.family,
        "base_id": str(base_model),
        "ref_id": str(donor_model),
        "max_rank": rank,
        "basis_dtype": "fp32",
        "config_check": cfg_chk,
        "keys": sorted(per_key_meta.keys()),
        "per_key": per_key_meta,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path


def resolve_donor_bases(
    recipe: RecipeSpec,
    bases_dir: Path | str,
    *,
    explicit: Mapping[str, Path | str] | None = None,
) -> dict[str, Path]:
    """Resolve donor SVD basis directories for `recipe` from explicit overrides and `bases_dir`.

    Copies any `explicit` overrides first. For each remaining donor in `recipe.donors`,
    checks the direct directory `<bases_dir>/<donor.name>` and then sorted glob matches
    `<bases_dir>/*<donor.name>*`, requiring every match to be a directory containing
    `svd_basis.safetensors` as a regular file.
    """
    out: dict[str, Path] = {k: Path(v) for k, v in (explicit or {}).items()}
    unresolved = [d for d in recipe.donors if d.name not in out]
    if not unresolved:
        return out

    broot = Path(bases_dir)
    if not broot.exists():
        raise FileNotFoundError(
            f"Cannot resolve donor bases for recipe {recipe.slug!r}: bases_dir {broot} does not exist."
        )
    if not broot.is_dir():
        raise NotADirectoryError(
            f"Cannot resolve donor bases for recipe {recipe.slug!r}: bases_dir {broot} is not a directory."
        )
    for donor in unresolved:
        direct = broot / donor.name
        if direct.is_dir() and (direct / "svd_basis.safetensors").is_file():
            out[donor.name] = direct
            continue
        matches = sorted(
            p
            for p in broot.glob(f"*{donor.name}*")
            if p.is_dir() and (p / "svd_basis.safetensors").is_file()
        )
        if not matches:
            raise FileNotFoundError(
                f"No cached SVD basis matching donor {donor.name!r} in {broot}."
            )
        out[donor.name] = matches[0]
    return out


@dataclass
class CompiledDelta:
    """Format-agnostic low-rank delta ready for any CartridgeExporter adapter."""

    name: str
    arch: ArchSpec
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]  # weight_key -> (B[out,r], A[r,in]) in fp32 CPU
    effective_rank: int
    lora_dtype: str
    base_config_sha256: str | None = None
    per_tensor_norms: dict[str, dict[str, Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def mean_rel_fro_hint(self) -> float | None:
        return self.metadata.get("mean_rel_fro_hint")


def _band_weight_vector(r: int, band_weights: Mapping[str, float], device: torch.device) -> torch.Tensor:
    vec = torch.zeros(r, dtype=torch.float32, device=device)
    for spec, val in band_weights.items():
        lo, hi = parse_band_slice(spec)
        if lo < r:
            vec[lo : min(hi, r)] = float(val)
    return vec


def _compress_ba_factors(
    b_list: list[torch.Tensor], a_list: list[torch.Tensor], max_rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(b_list) == 1 and b_list[0].shape[1] <= max_rank:
        return b_list[0], a_list[0]
    B_cat = torch.cat(b_list, dim=1)
    A_cat = torch.cat(a_list, dim=0)
    if B_cat.shape[1] <= max_rank:
        return B_cat, A_cat
    Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
    Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
    U_s, S_s, Vh_s = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    k = min(max_rank, S_s.numel())
    sqrt_s = torch.sqrt(torch.clamp(S_s[:k], min=0.0))
    B_out = (Qb @ U_s[:, :k]) * sqrt_s.unsqueeze(0)
    A_out = sqrt_s.unsqueeze(1) * (Vh_s[:k, :] @ Qa.T)
    return B_out, A_out


def _lookup_override(overrides: Mapping[str, float], layer_idx: int | None, mod: str | None) -> float | None:
    if layer_idx is None or mod is None or not overrides:
        return None
    for pat in (f"L{layer_idx}.{mod}", f"L{layer_idx}.self_attn.{mod}", f"L{layer_idx}.mlp.{mod}"):
        if pat in overrides:
            return float(overrides[pat])
    return None


def compile_delta(
    recipe: RecipeSpec,
    donor_bases: Mapping[str, Path | str],
    device: str = "auto",
) -> CompiledDelta:
    """Compile 1..N cached SVD donor bases using a RecipeSpec into a CompiledDelta."""
    dev = resolve_device(device)
    lora_dtype = resolve_lora_dtype(recipe.lora_dtype, dev)
    declared = recipe.base_model.resolved_arch
    arch = declared.spec if declared is not None else resolve_arch(None)

    readers: dict[str, Any] = {}
    manifests: dict[str, dict[str, Any]] = {}
    all_keys: set[str] = set()
    base_sha: str | None = None

    try:
        for d in recipe.donors:
            if d.name not in donor_bases:
                raise KeyError(f"Missing cached basis directory for donor {d.name!r}.")
            bdir = Path(donor_bases[d.name])
            manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
            manifests[d.name] = manifest
            if base_sha is None:
                base_sha = (manifest.get("config_check") or {}).get("base_config_sha256")
            if declared is None and arch.family == "generic_decoder" and manifest.get("arch_family"):
                arch = resolve_arch(manifest["arch_family"])
            sf_path = bdir / "svd_basis.safetensors"
            if not sf_path.exists():
                raise FileNotFoundError(f"Missing {sf_path}")
            f = safe_open(str(sf_path), framework="pt", device="cpu")
            readers[d.name] = f
            for k in f.keys():
                if k.endswith("::U"):
                    all_keys.add(k[:-3])

        factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        per_norms: dict[str, dict[str, Any]] = {}
        max_eff_rank = 0

        layer_w = {d.name: d.expanded_layer_weights(recipe.base_model.num_layers) for d in recipe.donors}
        mod_w = {d.name: d.expanded_module_weights(arch) for d in recipe.donors}

        for key in sorted(all_keys):
            info = classify_tensor(key, arch)
            b_list: list[torch.Tensor] = []
            a_list: list[torch.Tensor] = []
            for d in recipe.donors:
                if abs(d.weight) == 0.0:
                    continue
                rdr = readers[d.name]
                if f"{key}::U" not in rdr.keys():
                    continue
                lw = layer_w[d.name].get(f"L{info.layer_idx}", 1.0) if info.layer_idx is not None else 1.0
                mw = mod_w[d.name].get(info.module_name or "", 1.0)
                ov = _lookup_override(d.overrides, info.layer_idx, info.module_name)
                scale = recipe.global_alpha * d.weight * (ov if ov is not None else lw * mw)
                if abs(scale) == 0.0:
                    continue
                U = rdr.get_tensor(f"{key}::U").to(device=dev, dtype=torch.float32)
                S = rdr.get_tensor(f"{key}::S").to(device=dev, dtype=torch.float32)
                Vh = rdr.get_tensor(f"{key}::Vh").to(device=dev, dtype=torch.float32)
                bw = _band_weight_vector(S.numel(), d.band_weights, dev)
                s_eff = S * bw * scale
                nz = s_eff.abs() > 0
                if not bool(nz.any()):
                    continue
                U = U[:, nz]
                s_eff = s_eff[nz]
                Vh = Vh[nz, :]
                sign = torch.where(s_eff >= 0, torch.ones_like(s_eff), -torch.ones_like(s_eff))
                sqrt_abs = torch.sqrt(s_eff.abs())
                b_list.append(U * (sign * sqrt_abs).unsqueeze(0))
                a_list.append(sqrt_abs.unsqueeze(1) * Vh)

            if not b_list:
                continue
            B_f, A_f = _compress_ba_factors(b_list, a_list, recipe.max_rank)
            max_eff_rank = max(max_eff_rank, int(B_f.shape[1]))
            factors[key] = (B_f.detach().cpu().contiguous(), A_f.detach().cpu().contiguous())
            per_norms[key] = {
                "rank": int(B_f.shape[1]),
                "out_features": int(B_f.shape[0]),
                "in_features": int(A_f.shape[1]),
                "delta_fro": float(torch.linalg.vector_norm(B_f @ A_f).item()),
            }
    finally:
        readers.clear()

    if not factors:
        raise ValueError(f"Recipe {recipe.slug!r} produced zero non-zero tensors.")

    return CompiledDelta(
        name=recipe.slug,
        arch=arch,
        factors=factors,
        effective_rank=max_eff_rank,
        lora_dtype=lora_dtype,
        base_config_sha256=base_sha,
        per_tensor_norms=per_norms,
        metadata={
            "recipe_slug": recipe.slug,
            "recipe_sha256": recipe.canonical_sha256(),
            "global_alpha": recipe.global_alpha,
            "max_rank": recipe.max_rank,
            "donors": [
                {"name": d.name, "model_id": d.model_id, "weight": d.weight, "band_weights": d.band_weights}
                for d in recipe.donors
            ],
        },
    )


def generate_spectrum_matched_randctrl(delta: CompiledDelta, seed: int = 3407) -> CompiledDelta:
    """Create an orthogonal random control matching every tensor's exact singular spectrum."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    out_norms: dict[str, dict[str, Any]] = {}
    for key, (B_ref, A_ref) in delta.factors.items():
        out_f, r_eff = B_ref.shape
        _, in_f = A_ref.shape
        Qb, Rb = torch.linalg.qr(B_ref.float(), mode="reduced")
        Qa, Ra = torch.linalg.qr(A_ref.float().T, mode="reduced")
        s_ref = torch.linalg.svdvals(Rb @ Ra.T)[:r_eff]
        del Qb, Qa, Rb, Ra
        sqrt_s = torch.sqrt(torch.clamp(s_ref, min=0.0))
        U_rand, _ = torch.linalg.qr(torch.randn((out_f, r_eff), generator=gen, dtype=torch.float32), mode="reduced")
        V_rand, _ = torch.linalg.qr(torch.randn((in_f, r_eff), generator=gen, dtype=torch.float32), mode="reduced")
        B_rand = (U_rand * sqrt_s.unsqueeze(0)).contiguous()
        A_rand = (sqrt_s.unsqueeze(1) * V_rand.T).contiguous()
        out_factors[key] = (B_rand, A_rand)
        out_norms[key] = dict(delta.per_tensor_norms.get(key, {}))

    meta = dict(delta.metadata)
    meta["randctrl_seed"] = seed
    meta["randctrl_match"] = "qr_svd_spectrum"
    return CompiledDelta(
        name=f"{delta.name}_randctrl_s{seed}",
        arch=delta.arch,
        factors=out_factors,
        effective_rank=delta.effective_rank,
        lora_dtype=delta.lora_dtype,
        base_config_sha256=delta.base_config_sha256,
        per_tensor_norms=out_norms,
        metadata=meta,
    )
