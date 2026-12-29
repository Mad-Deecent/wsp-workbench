#!/usr/bin/env python3
"""Task-agnostic campaign interface for Wave 2+ reproducible runs.

Owns shared provenance enforcement (`CampaignSession`), atomic JSON/JSONL writes,
wall-clock/token accounting (`BudgetLedger`), and fail-closed static-arm swap
guards. Task-specific prompts, archives, and evaluators stay outside this module.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from manifest import build_manifest, write_or_verify_manifest

ALLOWED_ARMS = frozenset({"static", "evolving", "random_mutation"})


class StaticArmSwapError(RuntimeError):
    """Raised fail-closed if a static arm ever attempts to apply an adapter swap."""


def atomic_write_json(path: Path | str, data: Any) -> Path:
    """Atomically write formatted JSON via mkstemp + fsync + os.replace."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return out


def append_jsonl(path: Path | str, record: dict[str, Any]) -> None:
    """Append one deterministic JSON line and flush immediately."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()


@dataclass
class BudgetLedger:
    """Strict wall-clock & token accounting (charging adaptive overhead to adaptive arms)."""

    wall_budget_s: float
    started_monotonic: float = field(default_factory=time.monotonic)
    generation_s: float = 0.0
    sandbox_s: float = 0.0
    eval_s: float = 0.0
    steward_proposal_s: float = 0.0
    steward_compile_s: float = 0.0
    steward_canary_s: float = 0.0
    steward_swap_s: float = 0.0
    steward_rollback_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.started_monotonic)

    @property
    def remaining_s(self) -> float:
        return max(0.0, self.wall_budget_s - self.elapsed_s)

    @property
    def total_steward_overhead_s(self) -> float:
        return (
            self.steward_proposal_s
            + self.steward_compile_s
            + self.steward_canary_s
            + self.steward_swap_s
            + self.steward_rollback_s
        )

    def expired(self) -> bool:
        return self.elapsed_s >= self.wall_budget_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_budget_s": round(self.wall_budget_s, 3),
            "elapsed_s": round(self.elapsed_s, 3),
            "generation_s": round(self.generation_s, 3),
            "sandbox_s": round(self.sandbox_s, 3),
            "eval_s": round(self.eval_s, 3),
            "steward_proposal_s": round(self.steward_proposal_s, 3),
            "steward_compile_s": round(self.steward_compile_s, 3),
            "steward_canary_s": round(self.steward_canary_s, 3),
            "steward_swap_s": round(self.steward_swap_s, 3),
            "steward_rollback_s": round(self.steward_rollback_s, 3),
            "total_steward_overhead_s": round(self.total_steward_overhead_s, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


def make_arm_swap_guard(
    arm: str, swap_fn: Callable[[str, Path], dict[str, Any]]
) -> Callable[[str, Path], dict[str, Any]]:
    """Fail-closed wrapper ensuring Arm A (`static`) can never mutate adapters."""
    if arm not in ALLOWED_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ALLOWED_ARMS)}")

    def _guarded(route_name: str, cartridge_path: Path) -> dict[str, Any]:
        if arm == "static":
            raise StaticArmSwapError(
                f"Arm A (static) attempted forbidden swap on {route_name!r} -> {cartridge_path}"
            )
        return swap_fn(route_name, cartridge_path)

    return _guarded


@dataclass
class CampaignSession:
    """Verified, fail-closed workspace handle for one Wave 2+ campaign run."""

    out_dir: Path
    manifest: dict[str, Any]
    manifest_path: Path
    budget: BudgetLedger

    @classmethod
    def open(
        cls,
        *,
        out_dir: Path | str,
        config: dict[str, Any],
        repo_dir: Path | str,
        model_revision: str,
        image_digest: str,
        seed: int,
        wall_budget_s: float = 0.0,
        allow_dirty: bool = False,
        manifest_filename: str = "manifest.json",
    ) -> CampaignSession:
        """Build and atomically persist/verify the campaign manifest before work starts."""
        resolved_out = Path(out_dir).resolve()
        manifest_rel = Path(manifest_filename)
        if manifest_rel.is_absolute() or ".." in manifest_rel.parts:
            raise ValueError(f"manifest_filename must stay inside out_dir: {manifest_filename!r}")
        manifest = build_manifest(
            config=config,
            repo_dir=repo_dir,
            model_revision=model_revision,
            image_digest=image_digest,
            seed=seed,
            allow_dirty=allow_dirty,
        )
        resolved_out.mkdir(parents=True, exist_ok=True)
        manifest_path = (resolved_out / manifest_rel).resolve()
        manifest_path.relative_to(resolved_out)
        if not manifest_path.exists():
            # Refuse to recreate a missing manifest over existing campaign artifacts.
            existing_artifacts = [
                p.name
                for p in resolved_out.iterdir()
                if p.name != manifest_path.name and not p.name.startswith(f".{manifest_path.name}.")
            ]
            # Recheck existence in case a concurrent opener published the manifest mid-scan.
            if existing_artifacts and not manifest_path.exists():
                raise RuntimeError(
                    f"Refusing to create missing manifest {manifest_path} in non-empty directory "
                    f"containing existing campaign artifacts: {sorted(existing_artifacts)[:5]}"
                )
        write_or_verify_manifest(manifest_path, manifest)
        return cls(
            out_dir=resolved_out,
            manifest=manifest,
            manifest_path=manifest_path,
            budget=BudgetLedger(wall_budget_s=max(0.0, float(wall_budget_s))),
        )

    def path(self, rel_path: Path | str) -> Path:
        """Resolve a relative path strictly inside `self.out_dir` (blocks traversal)."""
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise ValueError(f"Campaign path must be relative to out_dir: {rel_path!r}")
        resolved = (self.out_dir / candidate).resolve()
        try:
            resolved.relative_to(self.out_dir)
        except ValueError as exc:
            raise ValueError(f"Campaign path escapes out_dir: {rel_path!r}") from exc
        return resolved

    def write_json(self, rel_path: Path | str, data: Any) -> Path:
        """Atomically write JSON strictly inside `self.out_dir`."""
        return atomic_write_json(self.path(rel_path), data)

    def append_event(self, rel_path: Path | str, record: dict[str, Any]) -> None:
        """Append one JSONL record strictly inside `self.out_dir`."""
        append_jsonl(self.path(rel_path), record)
