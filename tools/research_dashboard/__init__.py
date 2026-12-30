"""Portable Research Observability & Experiment Dashboard compiler."""

from __future__ import annotations

from typing import Any

__all__ = [
    "SNAPSHOT_SCHEMA",
    "compile_snapshot",
    "evaluate_exceptions",
    "merge_telemetry_and_exceptions",
    "sanitize_path",
    "validate_lineage_manifest",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import compiler

        return getattr(compiler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
