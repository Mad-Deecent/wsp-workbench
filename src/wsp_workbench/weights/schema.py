"""Declarative Pydantic v2 schemas for WSP recipes and catalog scorecards."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from wsp_workbench.weights.arch import ArchSpec, DeclaredArch, resolve_declared_arch

_SLICE_RE = re.compile(r"^(\d+):(\d+)$")
_OVERRIDE_RE = re.compile(r"^L(\d+)\.(?:(self_attn|mlp)\.)?([a-z0-9_]+)$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_sha256_hex(value: str, *, label: str = "Scorecard digest") -> str:
    """Validate and normalize a SHA-256 hex digest (64 lowercase hex characters)."""
    s = value.strip().lower()
    if not _SHA256_HEX_RE.match(s):
        raise ValueError(
            f"{label} must be exactly 64 lowercase hexadecimal characters, got {value!r}."
        )
    return s


def verify_digest_binding(
    *,
    label: str,
    digest: str,
    expected_digest: str,
    expected_label: str = "expected",
) -> list[str]:
    """Validate that both `digest` and `expected_digest` are SHA-256 hex strings and match."""
    raw_digest = digest.strip().lower()
    exp_digest = expected_digest.strip().lower()
    if not raw_digest:
        return [f"{label} is required and cannot be empty"]
    if not _SHA256_HEX_RE.match(raw_digest):
        return [f"{label} must be exactly 64 lowercase hexadecimal characters"]
    if not _SHA256_HEX_RE.match(exp_digest):
        return [f"expected {label} must be exactly 64 lowercase hexadecimal characters"]
    if raw_digest != exp_digest:
        return [
            f"{label} mismatch: scorecard={raw_digest[:12]} vs {expected_label}={exp_digest[:12]}"
        ]
    return []


def verify_scorecard_binding(
    *,
    base_model: BaseModelSpec,
    target_label: str,
    digest_label: str,
    digest: str,
    expected_digest: str,
    base_model_id: str | None = None,
    arch_family: str | None = None,
    model_type: str | None = None,
    require_metadata: bool = False,
) -> list[str]:
    """Verify SHA-256 digest and base-model/architecture metadata consistency.

    Shared by both `ScorecardSpec.verify_scorecard_gates` (Recipes) and
    `EnsembleScorecardSpec.verify_binding` (Ensembles).
    """
    failures = verify_digest_binding(
        label=digest_label,
        digest=digest,
        expected_digest=expected_digest,
        expected_label=target_label,
    )
    sc_base_id = (base_model_id or "").strip()
    sc_arch_fam = (arch_family or "").strip()
    sc_model_type = (model_type or "").strip()

    if require_metadata:
        if not sc_base_id:
            failures.append("base_model_id metadata is required for new scorecard publications")
        if not sc_arch_fam:
            failures.append("arch_family metadata is required for new scorecard publications")

    if sc_base_id and sc_base_id != base_model.model_id:
        failures.append(
            f"base_model_id mismatch: scorecard={sc_base_id!r} vs {target_label}={base_model.model_id!r}"
        )
    sc_decl: DeclaredArch | None = None
    if sc_arch_fam or sc_model_type:
        try:
            sc_decl = resolve_declared_arch(
                arch_family=sc_arch_fam or None,
                model_type=sc_model_type or None,
            )
        except ValueError as exc:
            failures.append(f"invalid scorecard architecture metadata: {exc}")

    target_decl = base_model.resolved_arch
    if sc_decl is not None and target_decl is not None:
        if sc_decl.arch_family.lower() != target_decl.arch_family.lower():
            failures.append(
                f"arch_family mismatch: scorecard={sc_decl.arch_family!r} vs {target_label}={target_decl.arch_family!r}"
            )
        if (
            sc_decl.model_type is not None
            and target_decl.model_type is not None
            and sc_decl.model_type.lower() != target_decl.model_type.lower()
        ):
            failures.append(
                f"model_type mismatch: scorecard={sc_decl.model_type!r} vs {target_label}={target_decl.model_type!r}"
            )
    return failures


def parse_band_slice(spec: str) -> tuple[int, int]:
    m = _SLICE_RE.match(spec.strip())
    if not m:
        raise ValueError(f"Invalid spectral band slice {spec!r}; expected 'lo:hi' (e.g. '0:4').")
    lo, hi = int(m.group(1)), int(m.group(2))
    if lo < 0 or hi <= lo or hi > 64:
        raise ValueError(f"Spectral band slice {spec!r} must satisfy 0 <= lo < hi <= 64.")
    return lo, hi


def validate_non_overlapping_bands(band_weights: dict[str, float]) -> dict[str, float]:
    if not band_weights:
        raise ValueError("band_weights must contain at least one disjoint slice (e.g. {'0:4': 1.0}).")
    intervals: list[tuple[int, int, str]] = []
    for k, v in band_weights.items():
        lo, hi = parse_band_slice(k)
        if not (-10.0 <= float(v) <= 10.0):
            raise ValueError(f"Band weight for {k!r} out of [-10, 10] bounds: {v}")
        intervals.append((lo, hi, k))
    intervals.sort()
    for i in range(1, len(intervals)):
        prev_lo, prev_hi, prev_k = intervals[i - 1]
        cur_lo, _, cur_k = intervals[i]
        if cur_lo < prev_hi:
            raise ValueError(f"Overlapping spectral bands rejected: {prev_k!r} overlaps {cur_k!r}.")
    return {k: float(v) for k, v in band_weights.items()}


class LayerProfileSpec(BaseModel):
    """Per-layer weight multiplier profile expandable to any decoder layer count."""

    kind: Literal["uniform", "ramp", "three_zone", "explicit"] = "uniform"
    value: float = 1.0
    start: float | None = None
    end: float | None = None
    lo: int = 0
    hi: int | None = None
    early: float | None = None
    middle: float | None = None
    late: float | None = None
    early_end: int = 9
    mid_end: int = 20
    weights: dict[str, float] | None = None

    @model_validator(mode="after")
    def _validate_fields(self) -> LayerProfileSpec:
        if self.kind == "ramp":
            if self.start is None or self.end is None:
                raise ValueError("ramp layer_profile requires 'start' and 'end'.")
        elif self.kind == "three_zone":
            if self.early is None or self.middle is None or self.late is None:
                raise ValueError("three_zone layer_profile requires 'early', 'middle', and 'late'.")
        elif self.kind == "explicit":
            if not self.weights:
                raise ValueError("explicit layer_profile requires non-empty 'weights'.")
        return self

    def expand(self, num_layers: int) -> dict[str, float]:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if self.kind == "uniform":
            return {f"L{i}": float(self.value) for i in range(num_layers)}
        if self.kind == "ramp":
            hi = (num_layers - 1) if self.hi is None else self.hi
            span = max(hi - self.lo, 1)
            assert self.start is not None and self.end is not None
            out: dict[str, float] = {}
            for i in range(num_layers):
                if i <= self.lo:
                    val = self.start
                elif i >= hi:
                    val = self.end
                else:
                    val = self.start + (self.end - self.start) * ((i - self.lo) / span)
                out[f"L{i}"] = round(float(val), 4)
            return out
        if self.kind == "three_zone":
            assert self.early is not None and self.middle is not None and self.late is not None
            out = {}
            for i in range(num_layers):
                if i < self.early_end:
                    out[f"L{i}"] = float(self.early)
                elif i < self.mid_end:
                    out[f"L{i}"] = float(self.middle)
                else:
                    out[f"L{i}"] = float(self.late)
            return out
        assert self.weights is not None
        return {k: float(v) for k, v in self.weights.items()}


class BaseModelSpec(BaseModel):
    model_id: str
    revision: str | None = None
    arch: str | None = None
    arch_family: str | None = None
    model_type: str | None = None
    num_layers: int = Field(default=28, ge=1)

    @model_validator(mode="after")
    def _validate_arch_fields(self) -> BaseModelSpec:
        if self.arch is not None or self.arch_family is not None or self.model_type is not None:
            resolve_declared_arch(
                arch=self.arch,
                arch_family=self.arch_family,
                model_type=self.model_type,
            )
        return self

    @property
    def resolved_arch(self) -> DeclaredArch | None:
        if self.arch is None and self.arch_family is None and self.model_type is None:
            return None
        return resolve_declared_arch(
            arch=self.arch,
            arch_family=self.arch_family,
            model_type=self.model_type,
        )

    @property
    def resolved_arch_family(self) -> str | None:
        decl = self.resolved_arch
        return None if decl is None else decl.arch_family

    @property
    def resolved_model_type(self) -> str | None:
        decl = self.resolved_arch
        return None if decl is None else decl.model_type


class DonorSpec(BaseModel):
    name: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    model_id: str
    revision: str | None = None
    weight: float = Field(default=1.0, ge=-3.0, le=3.0)
    band_weights: dict[str, float] = Field(default_factory=lambda: {"0:16": 1.0})
    layer_profile: LayerProfileSpec | Literal["uniform"] | dict[str, Any] = "uniform"
    module_weights: dict[str, float] = Field(default_factory=lambda: {"attn": 1.0, "mlp": 1.0})
    overrides: dict[str, float] = Field(default_factory=dict)

    @field_validator("band_weights")
    @classmethod
    def _check_bands(cls, v: dict[str, float]) -> dict[str, float]:
        return validate_non_overlapping_bands(v)

    @field_validator("overrides")
    @classmethod
    def _check_overrides(cls, v: dict[str, float]) -> dict[str, float]:
        for k in v:
            if not _OVERRIDE_RE.match(k):
                raise ValueError(f"Invalid override key {k!r}; expected 'L<idx>.<module>'.")
        return {k: float(val) for k, val in v.items()}

    def expanded_layer_weights(self, num_layers: int) -> dict[str, float]:
        if isinstance(self.layer_profile, LayerProfileSpec):
            return self.layer_profile.expand(num_layers)
        if self.layer_profile == "uniform":
            return {f"L{i}": 1.0 for i in range(num_layers)}
        if "kind" in self.layer_profile:
            return LayerProfileSpec.model_validate(self.layer_profile).expand(num_layers)
        return {str(k): float(v) for k, v in self.layer_profile.items()}

    def expanded_module_weights(self, arch: ArchSpec) -> dict[str, float]:
        out: dict[str, float] = {}
        attn_default = self.module_weights.get("attn")
        mlp_default = self.module_weights.get("mlp")
        for m in arch.attn_modules:
            out[m] = float(self.module_weights.get(m, attn_default if attn_default is not None else 1.0))
        for m in arch.mlp_modules:
            out[m] = float(self.module_weights.get(m, mlp_default if mlp_default is not None else 1.0))
        for k, v in self.module_weights.items():
            if k not in ("attn", "mlp"):
                out[k] = float(v)
        return out


class RecipeSpec(BaseModel):
    schema_version: Literal["wsp-recipe/v1"] = "wsp-recipe/v1"
    slug: str = Field(min_length=3)
    title: str
    description: str
    authors: list[str] = Field(default_factory=lambda: ["Mad-Deecent"])
    tags: list[str] = Field(default_factory=list)
    base_model: BaseModelSpec
    max_rank: int = Field(default=16, ge=1, le=64)
    global_alpha: float = Field(default=1.0, ge=-3.0, le=3.0)
    lora_dtype: Literal["auto", "fp16", "bf16", "fp32"] = "auto"
    donors: list[DonorSpec] = Field(min_length=1)

    @field_validator("donors")
    @classmethod
    def _unique_donor_names(cls, v: list[DonorSpec]) -> list[DonorSpec]:
        names = [d.name for d in v]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate donor names in recipe: {names}")
        return v

    def canonical_sha256(self) -> str:
        """Stable SHA-256 over the mathematically active fields of the recipe.

        Preserves exact `wsp-recipe/v1` base_model hashing when `arch_family` /
        `model_type` are omitted so historical scorecard hashes remain invariant.
        """
        base_payload: dict[str, Any] = {
            "model_id": self.base_model.model_id,
            "revision": self.base_model.revision,
            "arch": self.base_model.arch,
            "num_layers": self.base_model.num_layers,
        }
        if self.base_model.arch_family is not None:
            base_payload["arch_family"] = self.base_model.arch_family
        if self.base_model.model_type is not None:
            base_payload["model_type"] = self.base_model.model_type
        payload = {
            "schema_version": self.schema_version,
            "base_model": base_payload,
            "max_rank": self.max_rank,
            "global_alpha": self.global_alpha,
            "donors": [d.model_dump(mode="json") for d in self.donors],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class ContrastStats(BaseModel):
    delta: float
    ci95: tuple[float, float]
    perm_p: float = Field(ge=0.0, le=1.0)


class ScorecardSpec(BaseModel):
    schema_version: Literal["wsp-scorecard/v1"] = "wsp-scorecard/v1"
    recipe_slug: str
    recipe_sha256: str = ""
    base_model_id: str | None = None
    arch_family: str | None = None
    model_type: str | None = None
    dataset_name: str
    dataset_n: int = Field(ge=1)
    dataset_md5: str
    sampling: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    n_errors: int = Field(ge=0)
    vs_base: ContrastStats
    vs_spectrum_matched_randctrl: ContrastStats
    guardrails_passed: bool
    notes: str = ""

    @model_validator(mode="after")
    def _validate_arch_metadata(self) -> ScorecardSpec:
        if self.arch_family is not None or self.model_type is not None:
            resolve_declared_arch(arch_family=self.arch_family, model_type=self.model_type)
        return self

    def verify_scorecard_gates(
        self,
        recipe: RecipeSpec | None = None,
        *,
        require_metadata: bool = False,
    ) -> list[str]:
        """Return list of failed scorecard gates (empty list = PASS)."""
        failures: list[str] = []
        if self.n_errors != 0:
            failures.append(f"n_errors={self.n_errors} (must be 0)")
        if not (self.vs_base.delta > 0 and self.vs_base.perm_p < 0.05):
            failures.append(
                f"vs_base failed (delta={self.vs_base.delta:+.4f}, perm_p={self.vs_base.perm_p:.4g}; need delta>0 and p<0.05)"
            )
        if not (
            self.vs_spectrum_matched_randctrl.delta > 0
            and self.vs_spectrum_matched_randctrl.perm_p < 0.05
        ):
            failures.append(
                f"vs_spectrum_matched_randctrl failed (delta={self.vs_spectrum_matched_randctrl.delta:+.4f}, "
                f"perm_p={self.vs_spectrum_matched_randctrl.perm_p:.4g}; need delta>0 and p<0.05)"
            )
        if not self.guardrails_passed:
            failures.append("guardrails_passed is False")
        if recipe is not None:
            failures.extend(
                verify_scorecard_binding(
                    base_model=recipe.base_model,
                    target_label="recipe",
                    digest_label="recipe_sha256",
                    digest=self.recipe_sha256,
                    expected_digest=recipe.canonical_sha256(),
                    base_model_id=self.base_model_id,
                    arch_family=self.arch_family,
                    model_type=self.model_type,
                    require_metadata=require_metadata,
                )
            )
        elif require_metadata:
            if not (self.base_model_id or "").strip():
                failures.append("base_model_id metadata is required for new scorecard publications")
            if not (self.arch_family or "").strip():
                failures.append("arch_family metadata is required for new scorecard publications")
        return failures


def load_recipe(path: Path | str) -> RecipeSpec:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in (".yaml", ".yml") else json.loads(p.read_text(encoding="utf-8"))
    return RecipeSpec.model_validate(raw)


def save_recipe(recipe: RecipeSpec, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = recipe.model_dump(mode="json", exclude_none=True)
    if p.suffix in (".yaml", ".yml"):
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    else:
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_scorecard(path: Path | str) -> ScorecardSpec:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return ScorecardSpec.model_validate(raw)
