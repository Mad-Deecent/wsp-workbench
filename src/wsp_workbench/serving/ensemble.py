"""Declarative `wsp-ensemble/v1` squad manifest and compilation helpers.

Models an **Ensemble** as a collection of complementary specialist agents
sharing one frozen **Base Checkpoint** — each assigned a **Role** with explicit
`use_for`/`avoid_for` contracts, delegation targets, budget shares, pinned
**Cartridge** references, and frozen-vs-mutable adaptation rules.

Execution-strategy concerns (such as OpenEvolve `synthesizer` selection) are
deliberately excluded from this schema per ADR-0005.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from wsp_workbench.serving.routes import (
    BackendConfig,
    ProxyConfig,
    RouteSpec,
    is_hf_uri,
    is_local_path,
)
from wsp_workbench.weights.arch import resolve_declared_arch
from wsp_workbench.weights.schema import (
    BaseModelSpec,
    validate_sha256_hex,
    verify_digest_binding,
    verify_scorecard_binding,
)

ENSEMBLE_SCHEMA_VERSION = "wsp-ensemble/v1"
ENSEMBLE_SCORECARD_SCHEMA_VERSION = "wsp-ensemble-scorecard/v1"
_ROLE_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")


class LevelABoundsSpec(BaseModel):
    """Bounded parameter limits for zero-gradient Level A recipe mutations."""

    enabled: bool = False
    weight_min: float = 0.0
    weight_max: float = 2.0
    max_weight_step: float = 0.25
    alpha_min: float = 0.1
    alpha_max: float = 2.0
    max_alpha_step: float = 0.2

    @model_validator(mode="after")
    def _check_bounds(self) -> LevelABoundsSpec:
        if self.weight_min > self.weight_max:
            raise ValueError(
                f"level_a weight_min ({self.weight_min}) must be <= weight_max ({self.weight_max})."
            )
        if self.alpha_min > self.alpha_max:
            raise ValueError(
                f"level_a alpha_min ({self.alpha_min}) must be <= alpha_max ({self.alpha_max})."
            )
        if self.enabled:
            if self.max_weight_step <= 0:
                raise ValueError("level_a max_weight_step must be > 0 when enabled.")
            if self.max_alpha_step <= 0:
                raise ValueError("level_a max_alpha_step must be > 0 when enabled.")
        return self


class LevelBConfigSpec(BaseModel):
    """Configuration hook for gradient-based Level B online distillation."""

    enabled: bool = False
    max_rank: int = Field(default=16, ge=1, le=64)
    blend_alpha: float = Field(default=0.25, gt=0.0, le=1.0)


class CanaryGateSpec(BaseModel):
    """Explicit Canary Gate requirements for a mutable role."""

    suite_ref: str = Field(min_length=1)
    max_truncations: int = Field(default=0, ge=0)
    min_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    min_abstention_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    require_strict_win: bool = True


class RoleAdaptationSpec(BaseModel):
    """Frozen vs. mutable online adaptation policy for one Ensemble Role."""

    mode: Literal["frozen", "mutable"] = "frozen"
    level_a: LevelABoundsSpec | None = None
    level_b: LevelBConfigSpec | None = None
    canary: CanaryGateSpec | None = None

    @model_validator(mode="after")
    def _check_adaptation_policy(self) -> RoleAdaptationSpec:
        la_on = bool(self.level_a and self.level_a.enabled)
        lb_on = bool(self.level_b and self.level_b.enabled)
        if self.mode == "frozen":
            if la_on or lb_on:
                raise ValueError(
                    "Frozen role cannot enable level_a or level_b adaptation."
                )
        else:
            if not (la_on or lb_on):
                raise ValueError(
                    "Mutable role must enable level_a and/or level_b adaptation."
                )
            if self.canary is None:
                raise ValueError(
                    "Mutable role must define an explicit canary gate configuration."
                )
        return self


class EnsembleRoleSpec(BaseModel):
    """Declarative behavioral contract for one agent Role inside an Ensemble."""

    adapter_id: str = Field(min_length=1)
    adapter_kind: Literal["uri", "recipe", "path"] | None = None
    summary: str = Field(min_length=1)
    use_for: list[str] = Field(min_length=1)
    avoid_for: list[str] = Field(min_length=1)
    delegates_to: list[str] = Field(default_factory=list)
    fallback_to: str | None = None
    budget_share: float = Field(gt=0.0, le=1.0)
    guardrails: dict[str, Any] = Field(default_factory=dict)
    adaptation: RoleAdaptationSpec = Field(default_factory=RoleAdaptationSpec)

    @field_validator("use_for", "avoid_for")
    @classmethod
    def _non_empty_entries(cls, v: list[str]) -> list[str]:
        cleaned = [s.strip() for s in v if isinstance(s, str) and s.strip()]
        if not cleaned:
            raise ValueError("use_for and avoid_for must contain at least one non-empty string.")
        return cleaned

    @field_validator("adapter_id")
    @classmethod
    def _valid_adapter_id(cls, v: str) -> str:
        if not v or not v.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in v):
            raise ValueError(f"Invalid adapter_id {v!r}.")
        if is_hf_uri(v.lstrip()):
            if v != v.strip() or any(ch.isspace() for ch in v):
                raise ValueError(
                    f"Invalid hf:// adapter_id {v!r}: contains whitespace or control chars."
                )
            return v
        return v.strip()

    def to_route_spec(
        self, role_name: str, *, route_name: str | None = None
    ) -> RouteSpec:
        """Compile this role's cartridge reference into a `CartridgeProxyServer` `RouteSpec`."""
        resolved_route = route_name if route_name is not None else f"role/{role_name}"
        is_mutable = self.adaptation.mode == "mutable"
        ref = self.adapter_id
        kind = self.adapter_kind
        if kind is None:
            if is_hf_uri(ref):
                kind = "uri"
            elif is_local_path(ref):
                kind = "path"
            else:
                kind = "recipe"
        if kind == "uri":
            return RouteSpec(name=resolved_route, uri=ref, mutable=is_mutable)
        if kind == "path":
            return RouteSpec(name=resolved_route, path=ref, mutable=is_mutable)
        return RouteSpec(name=resolved_route, recipe=ref, mutable=is_mutable)


class EnsembleSpec(BaseModel):
    """Portable `wsp-ensemble/v1` squad manifest (zero runner-specific fields)."""

    model_config = {"extra": "forbid"}

    schema_version: Literal["wsp-ensemble/v1"] = ENSEMBLE_SCHEMA_VERSION
    name: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    description: str = ""
    base_model: BaseModelSpec
    roles: dict[str, EnsembleRoleSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_roles_graph_and_budgets(self) -> EnsembleSpec:
        role_names = set(self.roles.keys())
        for name, role in self.roles.items():
            if not _ROLE_NAME_RE.match(name):
                raise ValueError(
                    f"Invalid role name {name!r}; expected lowercase identifier matching {_ROLE_NAME_RE.pattern}."
                )
            for target in role.delegates_to:
                if target == name:
                    raise ValueError(f"Role {name!r} cannot delegate to itself.")
                if target not in role_names:
                    raise ValueError(
                        f"Role {name!r} delegates_to unknown role {target!r}; declared roles={sorted(role_names)}."
                    )
            if role.fallback_to is not None:
                if role.fallback_to == name:
                    raise ValueError(f"Role {name!r} cannot set fallback_to itself.")
                if role.fallback_to not in role_names:
                    raise ValueError(
                        f"Role {name!r} fallback_to unknown role {role.fallback_to!r}; "
                        f"declared roles={sorted(role_names)}."
                    )
        total_share = sum(r.budget_share for r in self.roles.values())
        if not (0.98 <= total_share <= 1.02):
            raise ValueError(
                f"Ensemble budget_share values must sum to 1.0 ± 0.02, got {total_share:.4f}."
            )
        return self

    def role_route_map(self) -> dict[str, str]:
        """Return canonically sorted mapping from role name to `Cartridge Proxy` route name."""
        return {name: f"role/{name}" for name in sorted(self.roles)}

    def compile_role_prompts(self) -> list[tuple[str, str]]:
        """Compile explicit `(role_name, prompt_template)` pairs in canonical sorted order.

        Uses each Role's `summary`, `use_for`, and `avoid_for` declarations so
        custom role names dispatch cleanly without hardcoded prompt lists.
        Escapes literal braces so `.format(program=...)` stays safe on JSON examples.
        """
        prompts: list[tuple[str, str]] = []
        for name in sorted(self.roles):
            role = self.roles[name]
            esc = lambda s: s.replace("{", "{{").replace("}", "}}")  # noqa: E731
            summary_txt = esc(role.summary)
            use_txt = esc("; ".join(role.use_for))
            avoid_txt = esc("; ".join(role.avoid_for))
            tmpl = (
                f"Role: {name.upper()}. {summary_txt} "
                f"Focus on: {use_txt}. Avoid: {avoid_txt}. "
                "Apply verified improvements to `{program}`."
            )
            prompts.append((name, tmpl))
        return prompts

    def frozen_roles(self) -> list[str]:
        return [name for name, r in self.roles.items() if r.adaptation.mode == "frozen"]

    def mutable_roles(self) -> list[str]:
        return [name for name, r in self.roles.items() if r.adaptation.mode == "mutable"]

    def canonical_sha256(self) -> str:
        """Stable SHA-256 over the active fields of the Ensemble manifest."""
        payload = self.model_dump(mode="json", exclude_none=True)
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def compile_proxy_config(
        self,
        *,
        backends: list[BackendConfig] | tuple[BackendConfig, ...],
        max_loras_per_backend: int = 8,
        served_base_model: str | None = None,
    ) -> ProxyConfig:
        """Compile this Ensemble into a `ProxyConfig` routed as `role/<name>`."""
        if not backends:
            raise ValueError("At least one BackendConfig is required to compile ProxyConfig.")
        base_name = (served_base_model or self.base_model.model_id).strip()
        routes = {
            f"role/{name}": self.roles[name].to_route_spec(name)
            for name in sorted(self.roles)
        }
        return ProxyConfig(
            base_model=base_name,
            backends=tuple(backends),
            routes=routes,
            max_loras_per_backend=int(max_loras_per_backend),
            enforce_declared_routes=True,
        )


class EnsembleScorecardSpec(BaseModel):
    """Published benchmark record bound to both an Ensemble and its execution config."""

    schema_version: Literal["wsp-ensemble-scorecard/v1"] = ENSEMBLE_SCORECARD_SCHEMA_VERSION
    ensemble_name: str = Field(min_length=1)
    ensemble_sha256: str = Field(min_length=1)
    execution_config_sha256: str = Field(min_length=1)
    base_model_id: str = Field(min_length=1)
    arch_family: str = Field(min_length=1)
    model_type: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    vs_base_delta: float | None = None
    vs_randctrl_delta: float | None = None
    guardrails_passed: bool = False
    notes: str = ""

    @field_validator("ensemble_name", "base_model_id")
    @classmethod
    def _non_blank_required(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Required scorecard binding field cannot be empty or whitespace.")
        return s

    @field_validator("ensemble_sha256", "execution_config_sha256")
    @classmethod
    def _valid_sha256_hex(cls, v: str) -> str:
        return validate_sha256_hex(v)

    @model_validator(mode="after")
    def _validate_arch_metadata(self) -> EnsembleScorecardSpec:
        resolve_declared_arch(arch_family=self.arch_family, model_type=self.model_type)
        return self

    def verify_binding(
        self,
        ensemble: EnsembleSpec,
        *,
        execution_config_sha256: str,
    ) -> list[str]:
        failures: list[str] = []
        if self.ensemble_name != ensemble.name:
            failures.append(
                f"ensemble_name mismatch: scorecard={self.ensemble_name!r} vs ensemble={ensemble.name!r}"
            )
        failures.extend(
            verify_scorecard_binding(
                base_model=ensemble.base_model,
                target_label="ensemble",
                digest_label="ensemble_sha256",
                digest=self.ensemble_sha256,
                expected_digest=ensemble.canonical_sha256(),
                base_model_id=self.base_model_id,
                arch_family=self.arch_family,
                model_type=self.model_type,
                require_metadata=True,
            )
        )
        failures.extend(
            verify_digest_binding(
                label="execution_config_sha256",
                digest=self.execution_config_sha256,
                expected_digest=execution_config_sha256,
                expected_label="expected",
            )
        )
        if not self.guardrails_passed:
            failures.append("guardrails_passed is False")
        return failures


def load_ensemble(path: Path | str) -> EnsembleSpec:
    p = Path(path)
    raw = (
        yaml.safe_load(p.read_text(encoding="utf-8"))
        if p.suffix.lower() in (".yaml", ".yml")
        else json.loads(p.read_text(encoding="utf-8"))
    )
    return EnsembleSpec.model_validate(raw)


def save_ensemble(spec: EnsembleSpec, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = spec.model_dump(mode="json", exclude_none=True)
    if p.suffix.lower() in (".yaml", ".yml"):
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    else:
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


__all__ = [
    "ENSEMBLE_SCHEMA_VERSION",
    "ENSEMBLE_SCORECARD_SCHEMA_VERSION",
    "CanaryGateSpec",
    "EnsembleRoleSpec",
    "EnsembleScorecardSpec",
    "EnsembleSpec",
    "LevelABoundsSpec",
    "LevelBConfigSpec",
    "RoleAdaptationSpec",
    "load_ensemble",
    "save_ensemble",
]
