"""Data-driven transformer architecture taxonomy (Seam 1)."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class ArchSpec:
    """Declarative specification describing a decoder Transformer weight layout."""

    family: str
    model_types: tuple[str, ...]
    layer_regex: str = r"(?:^|\.)layers\.(\d+)\."
    attn_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp_modules: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
    embed_patterns: tuple[str, ...] = ("embed_tokens", "wte", "token_embeddings")
    lm_head_patterns: tuple[str, ...] = ("lm_head",)
    norm_patterns: tuple[str, ...] = ("layernorm", "rms_norm", ".norm.")
    packed_groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    arch_name_hints: tuple[str, ...] = ()

    @property
    def all_proj_modules(self) -> tuple[str, ...]:
        return self.attn_modules + self.mlp_modules


@dataclass(frozen=True)
class TensorInfo:
    """Parsed role, layer index, and projection name for a checkpoint tensor key."""

    key: str
    role: str  # "attn" | "mlp" | "embed" | "lm_head" | "norm" | "other"
    layer_idx: int | None
    module_name: str | None


ArchDiscoverySource = Literal["exact_model_type", "heuristic_architectures", "unknown"]


@dataclass(frozen=True)
class DeclaredArch:
    """Validated architecture declaration resolved from recipe/scorecard metadata."""

    spec: ArchSpec
    arch_family: str
    model_type: str | None


@dataclass(frozen=True)
class DiscoveredArch:
    """Checkpoint architecture discovery result with explicit provenance."""

    spec: ArchSpec
    arch_family: str
    model_type: str | None
    source: ArchDiscoverySource


_STANDARD_PACKED = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}

_FAMILY_REGISTRY: dict[str, ArchSpec] = {}
_MODEL_TYPE_REGISTRY: dict[str, ArchSpec] = {}
_ARCH_HINT_REGISTRY: dict[str, ArchSpec] = {}


def register_arch(spec: ArchSpec, *, replace: bool = False) -> ArchSpec:
    """Register an architecture spec into family, model_type, and heuristic-hint registries.

    Raises `ValueError` on conflicting registrations unless `replace=True`.
    """
    fam_key = spec.family.strip().lower()
    if not fam_key:
        raise ValueError("ArchSpec.family must be non-empty.")
    existing_fam = _FAMILY_REGISTRY.get(fam_key)
    if existing_fam is not None and existing_fam != spec and not replace:
        raise ValueError(
            f"Conflicting architecture family registration for {fam_key!r}: "
            f"already registered to {existing_fam!r}."
        )
    mt_keys: list[str] = []
    for mt in spec.model_types:
        mt_key = mt.strip().lower()
        if not mt_key:
            raise ValueError(f"Empty model_type alias in ArchSpec {spec.family!r}.")
        existing_mt = _MODEL_TYPE_REGISTRY.get(mt_key)
        if existing_mt is not None and existing_mt != spec and not replace:
            raise ValueError(
                f"Conflicting model_type alias registration for {mt_key!r}: "
                f"already registered to family {existing_mt.family!r}."
            )
        mt_keys.append(mt_key)
    hint_keys: list[str] = []
    for hint in spec.arch_name_hints:
        hint_key = hint.strip().lower()
        if not hint_key:
            raise ValueError(f"Empty arch_name_hint in ArchSpec {spec.family!r}.")
        existing_hint = _ARCH_HINT_REGISTRY.get(hint_key)
        if existing_hint is not None and existing_hint != spec and not replace:
            raise ValueError(
                f"Conflicting arch_name_hint registration for {hint_key!r}: "
                f"already registered to family {existing_hint.family!r}."
            )
        hint_keys.append(hint_key)
    # Remove obsolete aliases previously owned by the replaced family spec.
    if replace and existing_fam is not None:
        stale_mts = [
            k for k, v in _MODEL_TYPE_REGISTRY.items()
            if v == existing_fam and k not in mt_keys
        ]
        for k in stale_mts:
            del _MODEL_TYPE_REGISTRY[k]
        stale_hints = [
            k for k, v in _ARCH_HINT_REGISTRY.items()
            if v == existing_fam and k not in hint_keys
        ]
        for k in stale_hints:
            del _ARCH_HINT_REGISTRY[k]
    _FAMILY_REGISTRY[fam_key] = spec
    for mt_key in mt_keys:
        _MODEL_TYPE_REGISTRY[mt_key] = spec
    for hint_key in hint_keys:
        _ARCH_HINT_REGISTRY[hint_key] = spec
    return spec


QWEN2_SPEC = register_arch(
    ArchSpec(
        family="qwen2",
        model_types=("qwen2", "qwen2_moe", "qwen3"),
        packed_groups=_STANDARD_PACKED,
        arch_name_hints=("qwen",),
    )
)

LLAMA_SPEC = register_arch(
    ArchSpec(
        family="llama",
        model_types=("llama", "mistral", "mixtral", "deepseek", "nanbeige", "nanbeige_loop"),
        packed_groups=_STANDARD_PACKED,
        arch_name_hints=("llama", "mistral", "nanbeige"),
    )
)

GEMMA2_SPEC = register_arch(
    ArchSpec(
        family="gemma2",
        model_types=("gemma", "gemma2"),
        packed_groups=_STANDARD_PACKED,
        arch_name_hints=("gemma",),
    )
)

PHI3_SPEC = register_arch(
    ArchSpec(
        family="phi3",
        model_types=("phi3", "phi"),
        attn_modules=("qkv_proj", "o_proj"),
        mlp_modules=("gate_up_proj", "down_proj"),
        packed_groups={},
        arch_name_hints=("phi3",),
    )
)

GENERIC_DECODER_SPEC = ArchSpec(
    family="generic_decoder",
    model_types=(),
    packed_groups=_STANDARD_PACKED,
)


def list_registered_archs() -> list[str]:
    """Return sorted unique architecture family names."""
    return sorted(set(_FAMILY_REGISTRY.keys()) | {GENERIC_DECODER_SPEC.family})


def list_registered_model_types() -> list[str]:
    """Return sorted registered Hugging Face `model_type` identifiers."""
    return sorted(_MODEL_TYPE_REGISTRY.keys())


def validate_arch_family(value: str) -> str:
    """Validate an architecture family against the live registry (fails closed on typos)."""
    key = value.strip().lower()
    if key == GENERIC_DECODER_SPEC.family or key in _FAMILY_REGISTRY:
        return key
    raise ValueError(
        f"Unknown architecture family {value!r}; expected one of {list_registered_archs()}."
    )


def validate_model_type(value: str) -> str:
    """Validate a Hugging Face `model_type` against the live registry (fails closed on typos)."""
    key = value.strip().lower()
    if key in _MODEL_TYPE_REGISTRY:
        return key
    raise ValueError(
        f"Unknown model_type {value!r}; expected one of {list_registered_model_types()}."
    )


class ArchFamily(str):
    """Registry-validated architecture family string (preserves `register_arch` extensibility)."""

    def __new__(cls, value: str) -> ArchFamily:
        return super().__new__(cls, validate_arch_family(value))


class ModelType(str):
    """Registry-validated checkpoint `model_type` string."""

    def __new__(cls, value: str) -> ModelType:
        return super().__new__(cls, validate_model_type(value))


def _spec_for_family(family: str) -> ArchSpec:
    if family == GENERIC_DECODER_SPEC.family:
        return GENERIC_DECODER_SPEC
    return _FAMILY_REGISTRY[family]


def resolve_declared_arch(
    *,
    arch: str | None = None,
    arch_family: str | None = None,
    model_type: str | None = None,
) -> DeclaredArch:
    """Strictly validate declared `arch` (legacy alias), `arch_family`, and `model_type`.

    Preserves legacy `arch: qwen3` -> `(arch_family="qwen2", model_type="qwen3")`
    resolution while failing closed on unknown values or contradictory pairs.
    """
    norm_arch = arch.strip().lower() if isinstance(arch, str) and arch.strip() else None
    norm_fam = (
        validate_arch_family(arch_family)
        if isinstance(arch_family, str) and arch_family.strip()
        else None
    )
    norm_mt = (
        validate_model_type(model_type)
        if isinstance(model_type, str) and model_type.strip()
        else None
    )

    if arch is not None and norm_arch is None:
        raise ValueError("Declared 'arch' cannot be empty or whitespace.")
    if arch_family is not None and norm_fam is None:
        raise ValueError("Declared 'arch_family' cannot be empty or whitespace.")
    if model_type is not None and norm_mt is None:
        raise ValueError("Declared 'model_type' cannot be empty or whitespace.")

    if norm_arch is None and norm_fam is None and norm_mt is None:
        raise ValueError("At least one of 'arch', 'arch_family', or 'model_type' must be provided.")

    legacy_fam: str | None = None
    legacy_mt: str | None = None
    if norm_arch is not None:
        if norm_arch == GENERIC_DECODER_SPEC.family:
            legacy_fam = GENERIC_DECODER_SPEC.family
        elif norm_arch in _FAMILY_REGISTRY:
            legacy_fam = norm_arch
        elif norm_arch in _MODEL_TYPE_REGISTRY:
            legacy_fam = _MODEL_TYPE_REGISTRY[norm_arch].family
            legacy_mt = norm_arch
        else:
            raise ValueError(
                f"Unknown declared arch {arch!r}; expected an architecture family "
                f"({list_registered_archs()}) or model_type ({list_registered_model_types()})."
            )

    if legacy_fam is not None and norm_mt is not None:
        mt_fam = _MODEL_TYPE_REGISTRY[norm_mt].family
        if mt_fam != legacy_fam:
            raise ValueError(
                f"Contradictory architecture declaration: arch={arch!r} (family {legacy_fam!r}) "
                f"conflicts with model_type={norm_mt!r} (belongs to family {mt_fam!r})."
            )
    if norm_fam is not None and norm_mt is not None:
        mt_fam = _MODEL_TYPE_REGISTRY[norm_mt].family
        if mt_fam != norm_fam:
            raise ValueError(
                f"Contradictory architecture declaration: arch_family={norm_fam!r} "
                f"does not match model_type={norm_mt!r} (belongs to family {mt_fam!r})."
            )
    if legacy_fam is not None and norm_fam is not None and legacy_fam != norm_fam:
        raise ValueError(
            f"Contradictory architecture declaration: arch={arch!r} (family {legacy_fam!r}) "
            f"conflicts with arch_family={norm_fam!r}."
        )
    if legacy_mt is not None and norm_mt is not None and legacy_mt != norm_mt:
        raise ValueError(
            f"Contradictory architecture declaration: arch={arch!r} (model_type {legacy_mt!r}) "
            f"conflicts with model_type={norm_mt!r}."
        )

    eff_mt = norm_mt if norm_mt is not None else legacy_mt
    if norm_fam is not None:
        eff_fam = norm_fam
    elif eff_mt is not None:
        eff_fam = _MODEL_TYPE_REGISTRY[eff_mt].family
    else:
        assert legacy_fam is not None
        eff_fam = legacy_fam

    # If model_type was inferred from a family-only alias like arch="qwen2", keep model_type explicit
    # only when distinct or explicitly provided; for legacy arch="qwen3", eff_mt="qwen3".
    if norm_mt is None and norm_arch is not None and norm_arch in _FAMILY_REGISTRY and norm_arch == eff_fam:
        eff_mt = None

    return DeclaredArch(
        spec=_spec_for_family(eff_fam),
        arch_family=eff_fam,
        model_type=eff_mt,
    )


def discover_checkpoint_arch(config_or_dir: Mapping[str, Any] | Path | str | None) -> DiscoveredArch:
    """Discover a checkpoint's architecture family, model_type, and detection source.

    Unlike `resolve_declared_arch`, unknown checkpoints are surfaced explicitly with
    `source="unknown"` (preserving any raw `model_type` string) rather than silently
     masquerading as a known family.
    """
    if config_or_dir is None:
        return DiscoveredArch(GENERIC_DECODER_SPEC, GENERIC_DECODER_SPEC.family, None, "unknown")
    if isinstance(config_or_dir, str):
        key = config_or_dir.strip().lower()
        if key in _MODEL_TYPE_REGISTRY:
            spec = _MODEL_TYPE_REGISTRY[key]
            return DiscoveredArch(spec, spec.family, key, "exact_model_type")
        if key in _FAMILY_REGISTRY:
            spec = _FAMILY_REGISTRY[key]
            return DiscoveredArch(spec, spec.family, None, "exact_model_type")
        if key == GENERIC_DECODER_SPEC.family:
            return DiscoveredArch(GENERIC_DECODER_SPEC, GENERIC_DECODER_SPEC.family, None, "unknown")
        maybe_path = Path(config_or_dir)
        if maybe_path.exists():
            config_or_dir = maybe_path
        else:
            return DiscoveredArch(GENERIC_DECODER_SPEC, GENERIC_DECODER_SPEC.family, key or None, "unknown")
    if isinstance(config_or_dir, Path):
        cfg_path = config_or_dir / "config.json" if config_or_dir.is_dir() else config_or_dir
        if not cfg_path.exists():
            return DiscoveredArch(GENERIC_DECODER_SPEC, GENERIC_DECODER_SPEC.family, None, "unknown")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = config_or_dir

    raw_mt = str(cfg.get("model_type") or "").strip().lower() or None
    if raw_mt is not None and raw_mt in _MODEL_TYPE_REGISTRY:
        spec = _MODEL_TYPE_REGISTRY[raw_mt]
        return DiscoveredArch(spec, spec.family, raw_mt, "exact_model_type")

    # Heuristic fallback from architectures list using registered ArchSpec hints.
    archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
    for hint, spec in _ARCH_HINT_REGISTRY.items():
        if hint in archs:
            return DiscoveredArch(spec, spec.family, raw_mt, "heuristic_architectures")
    return DiscoveredArch(GENERIC_DECODER_SPEC, GENERIC_DECODER_SPEC.family, raw_mt, "unknown")


def resolve_arch(config_or_dir: Mapping[str, Any] | Path | str | None) -> ArchSpec:
    """Resolve an ArchSpec from a family name, model_type, config.json mapping, or directory."""
    return discover_checkpoint_arch(config_or_dir).spec


def extract_module_name(key: str) -> str | None:
    parts = key.split(".")
    if len(parts) >= 2 and parts[-1] in ("weight", "bias"):
        return parts[-2]
    return parts[-1] if parts else None


def classify_tensor(key: str, arch: ArchSpec | None = None) -> TensorInfo:
    """Classify a state-dict tensor key into its architectural role and layer index."""
    spec = arch or GENERIC_DECODER_SPEC
    m = re.search(spec.layer_regex, key)
    layer_idx = int(m.group(1)) if m else None
    mod = extract_module_name(key)
    kl = key.lower()

    if any(p in kl for p in spec.embed_patterns):
        role = "embed"
    elif any(p in kl for p in spec.lm_head_patterns):
        role = "lm_head"
    elif any(p in kl for p in spec.norm_patterns) or kl.endswith(".norm.weight") or kl.endswith(".norm.bias"):
        role = "norm"
    elif mod in spec.attn_modules:
        role = "attn"
    elif mod in spec.mlp_modules:
        role = "mlp"
    else:
        role = "other"
    return TensorInfo(key=key, role=role, layer_idx=layer_idx, module_name=mod)
