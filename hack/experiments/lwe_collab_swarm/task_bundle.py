"""Fetch, SHA-256-verify, cache, and package FrontierCS-2 `lwe_structured_recovery`."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

TASK_BASE_URL = (
    "https://raw.githubusercontent.com/FrontierCS/FrontierCS-2/main/tasks/lwe_structured_recovery"
)
EXPECTED_CATALOG_SHA256 = "318f32b68e8a30c6bcd5867c89eb10d87a5472614401f4e6df0f55356cdc98a6"

REPO_FILES: tuple[str, ...] = (
    "repo/README.md",
    "repo/catalog.jsonl",
    "repo/catalog.sha256",
    "repo/lwe_instance.py",
    "repo/solution.json",
    "repo/tools/add_solution.py",
    "repo/lwe_challenge/__init__.py",
    "repo/lwe_challenge/evaluator_core.py",
    "repo/lwe_challenge/ledger.py",
    "repo/lwe_challenge/matrix.py",
    "repo/lwe_challenge/schema.py",
    "repo/lwe_challenge/shake.py",
    "repo/lwe_challenge/strict_json.py",
    "repo/lwe_challenge/submission.py",
    "repo/lwe_challenge/verification.py",
)

JUDGE_FILES: tuple[str, ...] = (
    "judge/evaluator.py",
    "judge/reference.json",
)


def verify_catalog_sha256(catalog_path: Path) -> str:
    digest = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    if digest != EXPECTED_CATALOG_SHA256:
        raise ValueError(
            f"catalog.jsonl SHA-256 mismatch: got {digest}, expected {EXPECTED_CATALOG_SHA256}"
        )
    return digest


def ensure_task_cache(cache_dir: Path, *, base_url: str = TASK_BASE_URL) -> Path:
    """Download missing task files into `cache_dir` and verify catalog integrity."""
    cache_dir = Path(cache_dir)
    for rel in (*REPO_FILES, *JUDGE_FILES):
        dest = cache_dir / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/{rel}", timeout=60) as resp:
            dest.write_bytes(resp.read())

    verify_catalog_sha256(cache_dir / "repo" / "catalog.jsonl")
    return cache_dir


def classify_family(rec: dict[str, Any]) -> str:
    """Group catalog instance into a readable structural family label."""
    mat = str((rec.get("matrix") or {}).get("kind") or "unknown")
    sdist = str((rec.get("secret_distribution") or {}).get("kind") or "unknown")
    return f"{mat}:{sdist}"


def squad_for_matrix_kind(matrix_kind: str) -> str:
    """Map matrix structure to the matching specialist squad name for multi-Ensemble runs."""
    if matrix_kind in ("sparse_uniform", "sparse_small_alphabet"):
        return "sparse-squad"
    if matrix_kind == "uniform":
        return "dense-lattice-squad"
    return "small-matrix-squad"


def load_catalog_metadata(cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Return `{instance_id: {n, m, q, matrix_kind, secret_kind, family, squad}}`."""
    cat_path = Path(cache_dir) / "repo" / "catalog.jsonl"
    verify_catalog_sha256(cat_path)
    meta: dict[str, dict[str, Any]] = {}
    for line in cat_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        iid = str(rec["instance_id"])
        mk = str((rec.get("matrix") or {}).get("kind") or "unknown")
        sk = str((rec.get("secret_distribution") or {}).get("kind") or "unknown")
        meta[iid] = {
            "instance_id": iid,
            "n": int(rec["n"]),
            "m": int(rec["m"]),
            "q": int(rec["q"]),
            "matrix_kind": mk,
            "secret_kind": sk,
            "family": classify_family(rec),
            "squad": squad_for_matrix_kind(mk),
        }
    return meta


def load_reference_catalog(cache_dir: Path) -> Any:
    """Import upstream `lwe_instance.Catalog` from `cache_dir/repo` cleanly."""
    repo_dir = str((Path(cache_dir) / "repo").resolve())
    inserted = False
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
        inserted = True
    try:
        from lwe_instance import Catalog

        return Catalog.load(Path(repo_dir) / "catalog.jsonl")
    finally:
        if inserted and repo_dir in sys.path:
            sys.path.remove(repo_dir)


def evaluate_with_upstream_judge(cache_dir: Path, solution_json_path: Path) -> dict[str, Any]:
    """Grade `solution_json_path` using upstream `lwe_challenge.evaluator_core.evaluate_path`.

    Mirrors `judge/evaluator.py` strictly without modifying the cached pristine tree.
    """
    repo_dir = str((Path(cache_dir) / "repo").resolve())
    inserted = False
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
        inserted = True
    try:
        from lwe_challenge.evaluator_core import evaluate_path
        from lwe_challenge.schema import Catalog as SchemaCatalog

        catalog = SchemaCatalog.load(Path(repo_dir) / "catalog.jsonl")
        evaluated = evaluate_path(Path(solution_json_path), catalog=catalog)
        ref_path = Path(cache_dir) / "judge" / "reference.json"
        ref = evaluate_path(ref_path, catalog=catalog) if ref_path.exists() else None
        metrics = dict(evaluated.metrics)
        # Convert tuples to plain JSON lists for serialization parity.
        plain_metrics: dict[str, Any] = {}
        for k, v in metrics.items():
            if isinstance(v, tuple):
                plain_metrics[k] = list(v)
            else:
                plain_metrics[k] = v
        return {
            "score": float(evaluated.score),
            "score_unbounded": float(evaluated.score_unbounded),
            "message": str(evaluated.message),
            "reference_score": float(ref.score) if ref is not None else 0.0,
            "margin": float(evaluated.score) - (float(ref.score) if ref is not None else 0.0),
            "metrics": plain_metrics,
        }
    finally:
        if inserted and repo_dir in sys.path:
            sys.path.remove(repo_dir)


def build_repo_tarball_bytes(cache_dir: Path) -> bytes:
    """Build a compact `.tar.gz` of the read-only task repo files to unpack in `/workspace/repo`."""
    buf = io.BytesIO()
    cache_dir = Path(cache_dir)
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in REPO_FILES:
            src = cache_dir / rel
            if not src.exists():
                raise FileNotFoundError(f"Missing cached task file: {src}")
            tf.add(str(src), arcname=rel)
    return buf.getvalue()
