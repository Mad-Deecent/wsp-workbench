"""Declarative `wsp-swarm/v1` top-level spec and unified role-roster resolution.

Models a **Swarm** as owning `1..M` **Ensembles** (`wsp-ensemble/v1`) so every
single-**Ensemble** or multi-**Ensemble** run traverses one internal composition
path (ADR-0006).

Also concentrates role-roster validation, prompt/route binding, agent-count
sizing, and runner-side `synthesizer_role` validation in one core-wheel-safe
module (`ResolvedRoleRoster` / `resolve_role_roster`) so callers across
`serving`, `evolution`, and `experiments` cannot drift.

Execution-strategy concerns (such as OpenEvolve `synthesizer` /
`synthesizer_role` or Legion `until`) are deliberately excluded from both
`EnsembleSpec` and `SwarmSpec` per ADR-0005 and ADR-0006.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from wsp_workbench.serving.ensemble import EnsembleSpec, load_ensemble
from wsp_workbench.serving.routes import BackendConfig, ProxyConfig, RouteSpec

SWARM_SCHEMA_VERSION = "wsp-swarm/v1"

DEFAULT_ROLES: list[tuple[str, str]] = [
    (
        "refiner",
        "Role: REFINER. Make focused, measurable improvements to `{program}` while preserving correctness.",
    ),
    (
        "explorer",
        "Role: EXPLORER. Try a qualitatively different algorithm or structure in `{program}`.",
    ),
    (
        "critic",
        "Role: CRITIC. Spot bottlenecks, loose constraints, or edge cases in `{program}` and fix them cleanly.",
    ),
]

KNOWN_ROLE_PROMPTS: dict[str, str] = {
    **dict(DEFAULT_ROLES),
    "planner": (
        "Role: PLANNER. Design a clear algorithmic plan and implement a clean baseline improvement in `{program}`."
    ),
    "solver": (
        "Role: SOLVER. Implement and verify the strongest concrete solution in `{program}`."
    ),
    "verifier": (
        "Role: VERIFIER. Stress-test `{program}`, catch edge cases or bugs, and tighten numerical/logical accuracy."
    ),
}


def normalize_role_models(
    role_models: tuple[tuple[str, str], ...] | dict[str, str] | None,
) -> dict[str, str]:
    """Normalize `role -> model/route` overrides, dropping blank pairs."""
    if not role_models:
        return {}
    items = role_models.items() if isinstance(role_models, dict) else role_models
    out: dict[str, str] = {}
    for k, v in items:
        name = str(k).strip()
        model = str(v).strip()
        if name and model:
            out[name] = model
    return out


def normalize_role_counts(
    role_counts: tuple[tuple[str, int], ...] | dict[str, int] | None,
) -> dict[str, int] | None:
    """Normalize explicit `role -> count` mappings, enforcing positive counts."""
    if role_counts is None:
        return None
    items = role_counts.items() if isinstance(role_counts, dict) else role_counts
    out: dict[str, int] = {}
    for k, v in items:
        name = str(k).strip()
        if not name:
            raise ValueError("Role name in role_counts cannot be empty.")
        count = int(v)
        if count < 1:
            raise ValueError(f"role_counts[{name!r}] must be >= 1, got {count}.")
        out[name] = count
    return out


class SwarmSpec(BaseModel):
    """Portable `wsp-swarm/v1` top-level spec owning `1..M` Ensembles."""

    model_config = {"extra": "forbid"}

    schema_version: Literal["wsp-swarm/v1"] = SWARM_SCHEMA_VERSION
    name: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    description: str = ""
    ensembles: list[EnsembleSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ensembles_and_routes(self) -> SwarmSpec:
        seen_names: set[str] = set()
        for ens in self.ensembles:
            if ens.name in seen_names:
                raise ValueError(
                    f"Duplicate ensemble name {ens.name!r} in swarm {self.name!r}; "
                    "ensemble names must be unique for collision-free route compilation."
                )
            seen_names.add(ens.name)
        route_owners: dict[str, str] = {}
        for role_key, route_name in self.role_route_map().items():
            if route_name in route_owners:
                raise ValueError(
                    f"Route collision {route_name!r} between {route_owners[route_name]!r} "
                    f"and {role_key!r} in swarm {self.name!r}."
                )
            route_owners[route_name] = role_key
        return self

    @classmethod
    def from_ensemble(
        cls,
        ensemble: EnsembleSpec,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> SwarmSpec:
        """Wrap a single `EnsembleSpec` into a 1-Ensemble `SwarmSpec`."""
        return cls(
            name=name if name is not None else ensemble.name,
            description=description if description is not None else ensemble.description,
            ensembles=[ensemble],
        )

    @property
    def is_single_ensemble(self) -> bool:
        return len(self.ensembles) == 1

    @property
    def single_ensemble(self) -> EnsembleSpec:
        if len(self.ensembles) != 1:
            raise ValueError(
                f"Swarm {self.name!r} owns {len(self.ensembles)} ensembles; "
                "expected exactly 1."
            )
        return self.ensembles[0]

    def _sorted_ensembles(self) -> list[EnsembleSpec]:
        return sorted(self.ensembles, key=lambda e: e.name)

    def _role_key_and_route(self, ens: EnsembleSpec, role_name: str) -> tuple[str, str]:
        if self.is_single_ensemble:
            return role_name, f"role/{role_name}"
        return f"{ens.name}/{role_name}", f"ensemble/{ens.name}/role/{role_name}"

    def role_route_map(self) -> dict[str, str]:
        """Return canonically sorted mapping from roster role key to proxy route name.

        Preserves `role/<name>` for single-Ensemble swarms (`M == 1`) and
        namespaces unambiguously as `ensemble/<ens_name>/role/<role_name>` when
        `M > 1` so role names can never collide across Ensembles.
        """
        if self.is_single_ensemble:
            return self.ensembles[0].role_route_map()
        out: dict[str, str] = {}
        for ens in self._sorted_ensembles():
            for role_name in sorted(ens.roles):
                role_key, route_name = self._role_key_and_route(ens, role_name)
                out[role_key] = route_name
        return out

    def to_route_specs(self) -> dict[str, RouteSpec]:
        """Compile all Ensembles' roles into a collision-free `{route_name: RouteSpec}` map."""
        out: dict[str, RouteSpec] = {}
        for ens in self._sorted_ensembles():
            for role_name in sorted(ens.roles):
                _role_key, route_name = self._role_key_and_route(ens, role_name)
                out[route_name] = ens.roles[role_name].to_route_spec(
                    role_name, route_name=route_name
                )
        return out

    def compile_role_prompts(self) -> list[tuple[str, str]]:
        """Compile explicit `(role_key, prompt_template)` pairs in canonical sorted order.

        Single-Ensemble swarms return byte-for-byte identical output to
        `EnsembleSpec.compile_role_prompts()`.
        """
        if self.is_single_ensemble:
            return self.ensembles[0].compile_role_prompts()
        prompts: list[tuple[str, str]] = []
        for ens in self._sorted_ensembles():
            for role_name, tmpl in ens.compile_role_prompts():
                role_key, _route_name = self._role_key_and_route(ens, role_name)
                prompts.append((role_key, f"[Ensemble: {ens.name}] {tmpl}"))
        return prompts

    def frozen_roles(self) -> list[str]:
        if self.is_single_ensemble:
            return self.ensembles[0].frozen_roles()
        return [
            self._role_key_and_route(ens, role_name)[0]
            for ens in self._sorted_ensembles()
            for role_name in ens.frozen_roles()
        ]

    def mutable_roles(self) -> list[str]:
        if self.is_single_ensemble:
            return self.ensembles[0].mutable_roles()
        return [
            self._role_key_and_route(ens, role_name)[0]
            for ens in self._sorted_ensembles()
            for role_name in ens.mutable_roles()
        ]

    def base_model_ids(self) -> list[str]:
        """Return unique `base_model.model_id` values across all Ensembles."""
        return sorted({ens.base_model.model_id for ens in self.ensembles})

    def base_model_revisions(self) -> list[str]:
        """Return unique normalized `base_model.revision` values across all Ensembles."""
        return sorted({(ens.base_model.revision or "").strip() for ens in self.ensembles})

    def resolve_single_base_model_id(self, served_base_model: str | None = None) -> str:
        """Resolve the single frozen Base Checkpoint served by one Cartridge Proxy.

        Fails closed when Ensembles declare differing `model_id` values or
        incompatible `revision` pins (including pinned vs. unpinned mismatches).
        """
        ids = self.base_model_ids()
        if len(ids) > 1:
            raise ValueError(
                f"Swarm {self.name!r} spans multiple base_model IDs {ids}; "
                "a single Cartridge Proxy can only serve one frozen Base Checkpoint."
            )
        revs = self.base_model_revisions()
        if len(revs) > 1:
            display_revs = [r if r else "<unpinned>" for r in revs]
            raise ValueError(
                f"Swarm {self.name!r} spans incompatible base_model revisions {display_revs} "
                f"for model_id {ids[0]!r}; a single Cartridge Proxy can only serve one "
                "frozen Base Checkpoint revision."
            )
        return (served_base_model or ids[0]).strip()

    def canonical_sha256(self) -> str:
        """Stable SHA-256 over the active fields of the Swarm manifest (ensemble-order invariant)."""
        payload = self.model_dump(mode="json", exclude_none=True)
        payload["ensembles"] = sorted(payload["ensembles"], key=lambda e: e["name"])
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def compile_proxy_config(
        self,
        *,
        backends: list[BackendConfig] | tuple[BackendConfig, ...],
        max_loras_per_backend: int = 8,
        served_base_model: str | None = None,
    ) -> ProxyConfig:
        """Compile all Ensembles in this Swarm into one collision-free `ProxyConfig`."""
        if not backends:
            raise ValueError("At least one BackendConfig is required to compile ProxyConfig.")
        base_name = self.resolve_single_base_model_id(served_base_model)
        return ProxyConfig(
            base_model=base_name,
            backends=tuple(backends),
            routes=self.to_route_specs(),
            max_loras_per_backend=int(max_loras_per_backend),
            enforce_declared_routes=True,
        )


def load_swarm(path: Path | str) -> SwarmSpec:
    """Load and validate a `wsp-swarm/v1` YAML/JSON manifest."""
    p = Path(path)
    raw = (
        yaml.safe_load(p.read_text(encoding="utf-8"))
        if p.suffix.lower() in (".yaml", ".yml")
        else json.loads(p.read_text(encoding="utf-8"))
    )
    return SwarmSpec.model_validate(raw)


def save_swarm(spec: SwarmSpec, path: Path | str) -> None:
    """Serialize a `wsp-swarm/v1` manifest to YAML or JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = spec.model_dump(mode="json", exclude_none=True)
    if p.suffix.lower() in (".yaml", ".yml"):
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    else:
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_swarm_input(
    *,
    swarm_path: Path | str | None = None,
    ensemble_path: Path | str | None = None,
) -> tuple[SwarmSpec | None, Literal["swarm", "ensemble"] | None]:
    """Load mutually exclusive `--swarm` or `--ensemble`, wrapping ensembles into 1-Ensemble Swarms."""
    if swarm_path is not None and ensemble_path is not None:
        raise ValueError("Provide at most one of swarm_path (--swarm) or ensemble_path (--ensemble).")
    if swarm_path is not None:
        return load_swarm(swarm_path), "swarm"
    if ensemble_path is not None:
        return SwarmSpec.from_ensemble(load_ensemble(ensemble_path)), "ensemble"
    return None, None


@dataclass(frozen=True)
class ResolvedRoleRoster:
    """Validated, expanded, and sized role roster shared across all callers."""

    roles: tuple[tuple[str, str], ...]
    expanded_roster: tuple[tuple[str, str], ...]
    role_models: dict[str, str]
    role_counts: dict[str, int] | None
    agent_count: int
    synthesizer_role: str = ""
    synthesizer_model: str = ""

    @property
    def role_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.roles)

    @property
    def expanded_names(self) -> list[str]:
        return [name for name, _ in self.expanded_roster]

    @property
    def role_counts_map(self) -> dict[str, int]:
        counts = Counter(name for name, _ in self.expanded_roster)
        return dict(counts)


def _scope_label(swarm: SwarmSpec) -> str:
    if swarm.is_single_ensemble:
        return f"ensemble {swarm.single_ensemble.name!r}"
    return f"swarm {swarm.name!r}"


def resolve_role_roster(
    *,
    swarm: SwarmSpec | None = None,
    roles: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None = None,
    role_models: tuple[tuple[str, str], ...] | dict[str, str] | None = None,
    role_counts: tuple[tuple[str, int], ...] | dict[str, int] | None = None,
    swarm_agents: int | None = None,
    default_model: str = "",
    synthesizer_role: str = "",
    synthesizer_model: str = "",
    min_agents: int = 1,
) -> ResolvedRoleRoster:
    """Validate, resolve, size, and expand a Role roster without implicit cycling.

    Concentrates all role-roster invariants in one place:
    - rejects unknown `role_models`, `role_counts`, and `synthesizer_role` keys;
    - supports `SwarmSpec` (`M == 1` and `M > 1`), explicit `(name, prompt)`
      lists, or default/known role prompts;
    - enforces exact `sum(role_counts) == swarm_agents` when both are provided;
    - rejects mismatched `len(roles) != swarm_agents` instead of cycling roles.
    """
    if swarm is not None and roles is not None:
        raise ValueError("Provide at most one of 'swarm' or explicit 'roles'.")

    norm_models = normalize_role_models(role_models)
    norm_counts = normalize_role_counts(role_counts)
    clean_default_model = default_model.strip()

    if swarm is not None:
        declared_roles = list(swarm.compile_role_prompts())
        declared_names = [name for name, _ in declared_roles]
        declared_set = set(declared_names)
        scope = _scope_label(swarm)
        if norm_models:
            unknown = sorted(name for name in norm_models if name not in declared_set)
            if unknown:
                raise ValueError(
                    f"role_models keys {unknown} not declared in {scope} "
                    f"({sorted(declared_set)})."
                )
        if clean_default_model:
            eff_models = {name: clean_default_model for name in declared_names}
            eff_models.update(norm_models)
        else:
            eff_models = dict(swarm.role_route_map())
            eff_models.update(norm_models)
    elif roles:
        declared_roles = list(roles)
        declared_names = [name for name, _ in declared_roles]
        declared_set = set(declared_names)
        scope = f"declared roles {sorted(declared_set)}"
        if norm_models:
            unknown = sorted(name for name in norm_models if name not in declared_set)
            if unknown:
                raise ValueError(
                    f"Unknown role_models keys {unknown} not in {scope}."
                )
        if clean_default_model:
            eff_models = {name: clean_default_model for name in declared_names}
            eff_models.update(norm_models)
        else:
            eff_models = dict(norm_models)
    elif norm_models:
        unknown = sorted(name for name in norm_models if name not in KNOWN_ROLE_PROMPTS)
        if unknown:
            raise ValueError(
                f"Unknown role_models keys {unknown}; expected known roles "
                f"{sorted(KNOWN_ROLE_PROMPTS)} or pass explicit 'roles'."
            )
        default_names = {name for name, _ in DEFAULT_ROLES}
        if any(name not in default_names for name in norm_models):
            declared_roles = [(name, KNOWN_ROLE_PROMPTS[name]) for name in norm_models]
        else:
            declared_roles = list(DEFAULT_ROLES)
        declared_names = [name for name, _ in declared_roles]
        declared_set = set(declared_names)
        scope = f"resolved roles {sorted(declared_set)}"
        eff_models = dict(norm_models)
    else:
        declared_roles = list(DEFAULT_ROLES)
        declared_names = [name for name, _ in declared_roles]
        declared_set = set(declared_names)
        scope = f"resolved roles {sorted(declared_set)}"
        if clean_default_model:
            eff_models = {name: clean_default_model for name in declared_names}
        else:
            eff_models = {}

    if not declared_roles:
        raise ValueError("Swarm roster must contain at least one role.")

    clean_synth_role = synthesizer_role.strip()
    clean_synth_model = synthesizer_model
    if clean_synth_role:
        if swarm is None and not roles:
            raise ValueError(
                "synthesizer_role requires swarm_path or ensemble_path to validate against declared roles."
            )
        if clean_synth_role not in declared_set:
            raise ValueError(
                f"synthesizer_role {clean_synth_role!r} is not declared in {scope}; "
                f"declared roles={sorted(declared_set)}."
            )
        clean_synth_model = clean_synth_model or eff_models.get(clean_synth_role, clean_default_model)

    role_map = dict(declared_roles)
    if swarm_agents is not None:
        raw_agents = int(swarm_agents)
        if raw_agents < 1:
            raise ValueError(f"swarm_agents must be >= 1, got {raw_agents}.")
        eff_target: int | None = (
            raw_agents if (roles or swarm is not None) else max(int(min_agents), raw_agents)
        )
    else:
        eff_target = None

    if norm_counts is not None:
        unknown = sorted(name for name in norm_counts if name not in role_map)
        if unknown:
            target_desc = _scope_label(swarm) if swarm is not None else f"resolved roles {sorted(role_map)}"
            raise ValueError(
                f"Unknown role_counts keys {unknown} not in {target_desc}."
            )
        expanded: list[tuple[str, str]] = []
        for name, count in norm_counts.items():
            expanded.extend([(name, role_map[name])] * count)
        if eff_target is not None and len(expanded) != eff_target:
            raise ValueError(
                f"role_counts total ({len(expanded)}) must equal swarm_agents ({eff_target})."
            )
    else:
        if eff_target is not None and len(declared_roles) != eff_target:
            raise ValueError(
                f"Resolved swarm roster has {len(declared_roles)} roles ({declared_names}), "
                f"which does not match swarm_agents={eff_target}. Pass explicit role_counts "
                "or roles to replicate roles instead of implicit cycling."
            )
        expanded = list(declared_roles)

    return ResolvedRoleRoster(
        roles=tuple(declared_roles),
        expanded_roster=tuple(expanded),
        role_models=eff_models,
        role_counts=norm_counts,
        agent_count=len(expanded),
        synthesizer_role=clean_synth_role,
        synthesizer_model=clean_synth_model,
    )


__all__ = [
    "DEFAULT_ROLES",
    "KNOWN_ROLE_PROMPTS",
    "SWARM_SCHEMA_VERSION",
    "ResolvedRoleRoster",
    "SwarmSpec",
    "load_swarm",
    "load_swarm_input",
    "normalize_role_counts",
    "normalize_role_models",
    "resolve_role_roster",
    "save_swarm",
]
