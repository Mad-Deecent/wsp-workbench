"""Data-driven transformer architecture taxonomy (Seam 1)."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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


_STANDARD_PACKED = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}

_REGISTRY: dict[str, ArchSpec] = {}


def register_arch(spec: ArchSpec) -> ArchSpec:
    """Register (or replace) an architecture specification by family and model_types."""
    _REGISTRY[spec.family.lower()] = spec
    for mt in spec.model_types:
        _REGISTRY[mt.lower()] = spec
    return spec


QWEN2_SPEC = register_arch(
    ArchSpec(
        family="qwen2",
        model_types=("qwen2", "qwen2_moe", "qwen3"),
        packed_groups=_STANDARD_PACKED,
    )
)

LLAMA_SPEC = register_arch(
    ArchSpec(
        family="llama",
        model_types=("llama", "mistral", "mixtral", "deepseek", "nanbeige", "nanbeige_loop"),
        packed_groups=_STANDARD_PACKED,
    )
)

GEMMA2_SPEC = register_arch(
    ArchSpec(
        family="gemma2",
        model_types=("gemma", "gemma2"),
        packed_groups=_STANDARD_PACKED,
    )
)

PHI3_SPEC = register_arch(
    ArchSpec(
        family="phi3",
        model_types=("phi3", "phi"),
        attn_modules=("qkv_proj", "o_proj"),
        mlp_modules=("gate_up_proj", "down_proj"),
        packed_groups={},
    )
)

GENERIC_DECODER_SPEC = ArchSpec(
    family="generic_decoder",
    model_types=(),
    packed_groups=_STANDARD_PACKED,
)


def list_registered_archs() -> list[str]:
    """Return sorted unique architecture family names."""
    return sorted({spec.family for spec in _REGISTRY.values()} | {GENERIC_DECODER_SPEC.family})


def resolve_arch(config_or_dir: Mapping[str, Any] | Path | str | None) -> ArchSpec:
    """Resolve an ArchSpec from a family name, config.json mapping, or model directory."""
    if config_or_dir is None:
        return GENERIC_DECODER_SPEC
    if isinstance(config_or_dir, str):
        key = config_or_dir.lower()
        if key in _REGISTRY:
            return _REGISTRY[key]
        if key == GENERIC_DECODER_SPEC.family:
            return GENERIC_DECODER_SPEC
        maybe_path = Path(config_or_dir)
        if maybe_path.exists():
            config_or_dir = maybe_path
        else:
            return GENERIC_DECODER_SPEC
    if isinstance(config_or_dir, Path):
        cfg_path = config_or_dir / "config.json" if config_or_dir.is_dir() else config_or_dir
        if not cfg_path.exists():
            return GENERIC_DECODER_SPEC
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = config_or_dir

    mt = str(cfg.get("model_type") or "").lower()
    if mt in _REGISTRY:
        return _REGISTRY[mt]
    # Heuristic fallback from architectures list
    archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
    for candidate in ("qwen", "llama", "mistral", "gemma", "phi3", "nanbeige"):
        if candidate in archs:
            return _REGISTRY.get(
                "qwen2" if candidate == "qwen" else ("llama" if candidate in ("mistral", "nanbeige") else candidate),
                GENERIC_DECODER_SPEC,
            )
    return GENERIC_DECODER_SPEC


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
