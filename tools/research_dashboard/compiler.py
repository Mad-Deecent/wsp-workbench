#!/usr/bin/env python3
"""Stdlib-only Research Observability & Experiment Dashboard snapshot compiler.

Reads repository sources of truth (`docs/research/lineage.json`,
`docs/EXPERIMENT_TRACKER.md`, `CHARTER.md`, `docs/benchmarks/*.json`,
`docs/findings/*.json`, `docs/adr/*.md`) plus optional read-only SQLite
DoE ledgers (`wsp-doe-ledger/v3` and `v4`), `RunSession` (`wsp-run-session/v1`)
directories, and compute telemetry snapshots to emit a deterministic,
leak-sanitized `wsp-research-snapshot/v1` JSON artifact.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SNAPSHOT_SCHEMA = "wsp-research-snapshot/v1"
LINEAGE_SCHEMA = "wsp-research-lineage/v1"
SESSION_SCHEMA = "wsp-run-session/v1"

EVIDENCE_STATES = frozenset(
    {
        "Untested",
        "In Progress",
        "Directionally Supported",
        "Supported",
        "Inconclusive",
        "Contradicted",
        "Parked",
    }
)

NODE_KINDS = frozenset({"hypothesis", "experiment", "finding", "open_question"})

NODE_STATUSES = frozenset(
    {
        "proposed",
        "queued",
        "running",
        "completed",
        "blocked",
        "inconclusive",
        "falsified",
        "parked",
    }
)

VARIANT_CLASSES = frozenset(
    {
        "replication",
        "confound_elimination",
        "ablation",
        "statistical_expansion",
        "parameter_sensitivity",
        "generalization",
        "regression_verification",
        "new_hypothesis",
    }
)

BRANCH_TYPES = frozenset(
    {
        "control",
        "replication",
        "confound_elimination",
        "ablation",
        "follow_up",
        "alternative_explanation",
        "converging_evidence",
    }
)

PROVENANCE_STATUSES = frozenset({"preregistered", "reconstructed", "inferred", "unknown"})

RESEARCH_CLASSIFICATIONS = frozenset(
    {
        "replication",
        "engineering_validation",
        "extension",
        "potentially_novel",
        "redundant",
    }
)

BRANCH_RECOMMENDATIONS = frozenset({"continue", "consolidate", "defer", "retire"})

CHANGE_CATEGORIES = frozenset(
    {
        "finding",
        "hypothesis_shift",
        "uncertainty",
        "branch",
        "autonomous_decision",
        "human_decision",
        "run_completed",
    }
)

EXCEPTION_TYPES = frozenset(
    {
        "human_decision_required",
        "blocked_or_stalled",
        "broken_evaluator_or_unusable",
        "budget_overrun",
        "contradicted_finding",
        "idle_capacity_with_queued_work",
        "undocumented_repeat",
    }
)

_REPO_RELATIVE_PREFIXES = (
    "docs/",
    "recipes/",
    "src/",
    "experiments/",
    "hack/",
    "tests/",
    "tools/",
    "CHARTER.md",
    "GLOSSARY.md",
    "META_NOTES.md",
    "README.md",
)

_WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_URL_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
_URL_KEY_HINTS = frozenset({"base_url", "endpoint_url", "endpoint", "url", "upstream_url"})
_PATH_KEY_HINTS = frozenset(
    {
        "summary_file",
        "parent_artifact",
        "out_dir",
        "cache_dir",
        "path",
        "file",
        "log_path",
        "trace_dir",
    }
)
_EVALUATOR_ERROR_RE = re.compile(
    r"(evaluator|verifier|parity|sanitizer|crash|unusable|infra.?error)", re.IGNORECASE
)
_GENERIC_FILENAMES = frozenset(
    {"summary.json", "metrics.json", "result.json", "results.json", "report.json", "session.json"}
)

DEFAULT_STALE_HEARTBEAT_S = 1800.0
DEFAULT_BUDGET_OVERRUN_RATIO = 1.25


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = f"{raw}T00:00:00+00:00"
    elif raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_timestamp(ts: str | None, fallback: str) -> str:
    dt = _parse_iso(ts)
    if dt is None:
        return fallback
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    """Compute SHA-256 over canonical sorted-keys JSON excluding `snapshot_sha256`."""
    cleaned = {k: v for k, v in payload.items() if k != "snapshot_sha256"}
    blob = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return _sha256_bytes(blob)


def sanitize_path(
    raw_path: str | None,
    *,
    repo_root: Path | None = None,
    enabled: bool = True,
) -> str | None:
    """Convert absolute host paths to repo-relative paths or `artifact:<name>` tokens."""
    if raw_path is None:
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    if not enabled:
        return text

    norm = text.replace("\\", "/")

    # Check direct containment inside repo_root first.
    if repo_root is not None:
        try:
            root_resolved = repo_root.resolve()
            cand = Path(text)
            if cand.is_absolute():
                rel = cand.resolve(strict=False).relative_to(root_resolved)
                rel_posix = rel.as_posix()
                if any(
                    rel_posix == pref or rel_posix.startswith(pref)
                    for pref in _REPO_RELATIVE_PREFIXES
                ):
                    return rel_posix
        except ValueError:
            pass

    # Look for a known repo-relative anchor inside any host checkout path.
    for prefix in _REPO_RELATIVE_PREFIXES:
        marker = f"/{prefix}"
        idx = norm.find(marker)
        if idx != -1:
            candidate = norm[idx + 1 :]
            if ".." not in candidate.split("/"):
                return candidate
        if norm == prefix or norm.startswith(prefix):
            return norm

    # Any remaining absolute path (or scratch path) becomes a safe artifact label.
    is_abs = norm.startswith("/") or bool(_WINDOWS_ABS_RE.match(norm))
    if is_abs or "/scratch/" in norm or norm.startswith("scratch/"):
        parts = [p for p in norm.split("/") if p and p not in (".", "..")]
        if not parts:
            return "artifact:unknown"
        base = parts[-1]
        if base in _GENERIC_FILENAMES and len(parts) >= 2:
            parent = parts[-2]
            if re.fullmatch(r"[A-Za-z0-9._-]+", parent):
                return f"artifact:{parent}/{base}"
        return f"artifact:{base}"

    return norm


def sanitize_endpoint_url(raw_url: str | None, *, enabled: bool = True) -> str | None:
    """Redact internal cluster/private hostnames from recorded endpoint URLs."""
    if raw_url is None:
        return None
    text = str(raw_url).strip()
    if not text:
        return None
    if not enabled:
        return text
    parsed = urlparse(text)
    host = (parsed.hostname or "").lower()
    if not host:
        return "endpoint:configured"
    if host in {"localhost", "127.0.0.1", "::1"}:
        return f"endpoint:local:{parsed.port}" if parsed.port else "endpoint:local"
    if host.endswith(".internal") or host.endswith(".local") or ".svc." in host:
        return "endpoint:cluster-internal"
    return "endpoint:remote"


def _sanitize_nested(
    value: Any,
    *,
    repo_root: Path | None = None,
    enabled: bool = True,
    key_hint: str | None = None,
) -> Any:
    """Recursively sanitize nested dicts/lists for host paths and endpoint URLs."""
    if not enabled or value is None:
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            k_str = str(k)
            k_lower = k_str.lower()
            # Propagate endpoint/path key hints into nested diff objects like {from: ..., to: ...}.
            child_hint = key_hint if k_lower in {"from", "to", "old", "new", "value"} else k_lower
            out[k_str] = _sanitize_nested(
                v, repo_root=repo_root, enabled=enabled, key_hint=child_hint
            )
        return out
    if isinstance(value, list):
        return [
            _sanitize_nested(item, repo_root=repo_root, enabled=enabled, key_hint=key_hint)
            for item in value
        ]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return value
        if (key_hint in _URL_KEY_HINTS) or _URL_SCHEME_RE.match(text):
            return sanitize_endpoint_url(text, enabled=True)
        if (
            (key_hint in _PATH_KEY_HINTS)
            or text.startswith("/")
            or bool(_WINDOWS_ABS_RE.match(text))
            or "/scratch/" in text
            or text.startswith("scratch/")
        ):
            return sanitize_path(text, repo_root=repo_root, enabled=True)
    return value


def _derive_provenance_status(
    *,
    is_historical: bool,
    research_meta: dict[str, Any] | None = None,
    explicit: str | None = None,
) -> str:
    """Return explicit provenance status without fabricating preregistration claims."""
    if explicit in PROVENANCE_STATUSES:
        return explicit
    if is_historical:
        return "reconstructed"
    meta = research_meta if isinstance(research_meta, dict) else {}
    if meta.get("reconstructed_context") is True:
        return "reconstructed"
    prereg_sha = meta.get("preregistration_sha256")
    has_valid_sha = isinstance(prereg_sha, str) and bool(_HEX64_RE.fullmatch(prereg_sha.strip()))
    if meta.get("preregistered") is True or has_valid_sha:
        return "preregistered"
    return "inferred"


def _matches_placeholder(
    pm: dict[str, Any],
    record: dict[str, Any],
) -> bool:
    """Match a manifest queued placeholder against a run or proposal across lifecycle states."""
    if not isinstance(pm, dict):
        return False
    if pm.get("proposal_id") and record.get("proposal_id") != pm["proposal_id"]:
        return False
    if pm.get("track") and record.get("track") != pm["track"]:
        return False
    if pm.get("benchmark") and record.get("benchmark") != pm["benchmark"]:
        return False
    if pm.get("design_type") and record.get("design_type") != pm["design_type"]:
        return False
    dials_match = pm.get("dials_match")
    if isinstance(dials_match, dict):
        dials = record.get("dials") if isinstance(record.get("dials"), dict) else {}
        changed_dials = (
            record.get("changed_dials") if isinstance(record.get("changed_dials"), dict) else {}
        )
        for k, expected in dials_match.items():
            if k in dials:
                if dials[k] != expected:
                    return False
            elif isinstance(changed_dials.get(k), dict) and "to" in changed_dials[k]:
                if changed_dials[k]["to"] != expected:
                    return False
            else:
                return False
    return True


def _default_telemetry() -> dict[str, Any]:
    return {
        "available": False,
        "collected_at": None,
        "slices": [],
        "nodes": [],
        "workloads": [],
        "queued_jobs": [],
    }


def _normalize_telemetry(
    raw: dict[str, Any] | None,
    *,
    repo_root: Path | None = None,
    sanitize_paths: bool = True,
) -> dict[str, Any]:
    if not raw or not isinstance(raw, dict):
        return _default_telemetry()
    out = _default_telemetry()
    out["available"] = bool(raw.get("available", False))
    out["collected_at"] = raw.get("collected_at")
    out["slices"] = [
        _sanitize_nested(dict(s), repo_root=repo_root, enabled=sanitize_paths)
        for s in raw.get("slices", [])
        if isinstance(s, dict)
    ]
    out["nodes"] = [
        _sanitize_nested(dict(n), repo_root=repo_root, enabled=sanitize_paths)
        for n in raw.get("nodes", [])
        if isinstance(n, dict)
    ]
    out["workloads"] = [
        _sanitize_nested(dict(w), repo_root=repo_root, enabled=sanitize_paths)
        for w in raw.get("workloads", [])
        if isinstance(w, dict)
    ]
    out["queued_jobs"] = [
        _sanitize_nested(dict(q), repo_root=repo_root, enabled=sanitize_paths)
        for q in raw.get("queued_jobs", [])
        if isinstance(q, dict)
    ]
    return out


def _validate_prior_art_fields(
    obj: dict[str, Any], *, label: str, errors: list[str]
) -> None:
    """Validate optional prior-art, classification, and recommendation metadata."""
    rc = obj.get("research_classification")
    if rc is not None and (not isinstance(rc, str) or rc not in RESEARCH_CLASSIFICATIONS):
        errors.append(f"{label} invalid research_classification: {rc!r}")
    br = obj.get("branch_recommendation")
    if br is not None and (not isinstance(br, str) or br not in BRANCH_RECOMMENDATIONS):
        errors.append(f"{label} invalid branch_recommendation: {br!r}")
    for opt_text in ("differentiation", "recommendation_rationale"):
        val = obj.get(opt_text)
        if val is not None and (not isinstance(val, str) or not val.strip()):
            errors.append(f"{label} {opt_text} must be a non-empty string when present")
    pa = obj.get("prior_art")
    if pa is not None:
        if not isinstance(pa, list):
            errors.append(f"{label} prior_art must be a list")
        else:
            for p_idx, item in enumerate(pa):
                if not isinstance(item, dict):
                    errors.append(f"{label} prior_art[{p_idx}] must be an object")
                    continue
                for req in ("citation", "ref", "overlap"):
                    if not isinstance(item.get(req), str) or not item[req].strip():
                        errors.append(f"{label} prior_art[{p_idx}] missing non-empty {req}")


def validate_lineage_manifest(manifest: dict[str, Any]) -> list[str]:
    """Validate `docs/research/lineage.json` invariants and return a list of errors."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["lineage manifest must be a JSON object"]
    if manifest.get("schema") != LINEAGE_SCHEMA:
        errors.append(
            f"manifest schema must be {LINEAGE_SCHEMA!r}, got {manifest.get('schema')!r}"
        )

    questions = manifest.get("questions")
    if not isinstance(questions, list) or not questions:
        errors.append("manifest.questions must be a non-empty list")
        questions = []
    question_ids: set[str] = set()
    for idx, q in enumerate(questions):
        if not isinstance(q, dict):
            errors.append(f"questions[{idx}] must be an object")
            continue
        qid = q.get("id")
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"questions[{idx}].id must be a non-empty string")
        elif qid in question_ids:
            errors.append(f"duplicate question id: {qid!r}")
        else:
            question_ids.add(qid)
        ev = q.get("evidence_state")
        if ev not in EVIDENCE_STATES:
            errors.append(f"questions[{idx}] ({qid}) invalid evidence_state: {ev!r}")
        for req in ("title", "plain_english_question", "summary"):
            if not isinstance(q.get(req), str) or not q[req].strip():
                errors.append(f"questions[{idx}] ({qid}) missing non-empty {req}")
        _validate_prior_art_fields(q, label=f"questions[{idx}] ({qid})", errors=errors)

    nodes = manifest.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        errors.append("manifest.nodes must be a non-empty list")
        nodes = []
    node_ids: set[str] = set()
    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            errors.append(f"nodes[{idx}] must be an object")
            continue
        nid = node.get("id")
        if not isinstance(nid, str) or not nid.strip():
            errors.append(f"nodes[{idx}].id must be a non-empty string")
        elif nid in node_ids:
            errors.append(f"duplicate node id: {nid!r}")
        else:
            node_ids.add(nid)

        kind = node.get("kind")
        if kind not in NODE_KINDS:
            errors.append(f"nodes[{idx}] ({nid}) invalid kind: {kind!r}")
        status = node.get("status")
        if status not in NODE_STATUSES:
            errors.append(f"nodes[{idx}] ({nid}) invalid status: {status!r}")
        qid = node.get("question_id")
        if qid not in question_ids:
            errors.append(f"nodes[{idx}] ({nid}) references unknown question_id: {qid!r}")
        vc = node.get("variant_class")
        if vc is not None and vc not in VARIANT_CLASSES:
            errors.append(f"nodes[{idx}] ({nid}) invalid variant_class: {vc!r}")
        if type(node.get("reconstructed_context")) is not bool:
            errors.append(f"nodes[{idx}] ({nid}) reconstructed_context must be boolean")
        pstat = node.get("provenance_status")
        if pstat is not None and pstat not in PROVENANCE_STATUSES:
            errors.append(f"nodes[{idx}] ({nid}) invalid provenance_status: {pstat!r}")
        if type(node.get("unexplored")) is not bool:
            errors.append(f"nodes[{idx}] ({nid}) unexplored must be boolean")
        if isinstance(nid, str) and nid.startswith("hist-") and node.get("reconstructed_context") is not True:
            errors.append(f"historical node {nid!r} must have reconstructed_context=true")
        dc = node.get("decision_criteria")
        if not isinstance(dc, dict) or not {"continue", "reconsider", "stop"}.issubset(dc.keys()):
            errors.append(f"nodes[{idx}] ({nid}) decision_criteria must have continue/reconsider/stop")
        for req in ("title", "plain_english_summary"):
            if not isinstance(node.get(req), str) or not node[req].strip():
                errors.append(f"nodes[{idx}] ({nid}) missing non-empty {req}")
        _validate_prior_art_fields(node, label=f"nodes[{idx}] ({nid})", errors=errors)

    edges = manifest.get("edges")
    if not isinstance(edges, list):
        errors.append("manifest.edges must be a list")
        edges = []
    edge_ids: set[str] = set()
    for idx, edge in enumerate(edges):
        if not isinstance(edge, dict):
            errors.append(f"edges[{idx}] must be an object")
            continue
        eid = edge.get("id")
        if not isinstance(eid, str) or not eid.strip():
            errors.append(f"edges[{idx}].id must be a non-empty string")
        elif eid in edge_ids:
            errors.append(f"duplicate edge id: {eid!r}")
        else:
            edge_ids.add(eid)
        src = edge.get("source")
        dst = edge.get("target")
        if src not in node_ids:
            errors.append(f"edges[{idx}] ({eid}) orphan source: {src!r}")
        if dst not in node_ids:
            errors.append(f"edges[{idx}] ({eid}) orphan target: {dst!r}")
        if src == dst:
            errors.append(f"edges[{idx}] ({eid}) self-loop on {src!r}")
        if edge.get("branch_type") not in BRANCH_TYPES:
            errors.append(f"edges[{idx}] ({eid}) invalid branch_type: {edge.get('branch_type')!r}")
        for req in (
            "label",
            "preceding_evidence",
            "remaining_uncertainty",
            "experimental_delta",
            "expected_learning",
        ):
            if not isinstance(edge.get(req), str) or not edge[req].strip():
                errors.append(f"edges[{idx}] ({eid}) missing non-empty {req}")
        if type(edge.get("reconstructed_context")) is not bool:
            errors.append(f"edges[{idx}] ({eid}) reconstructed_context must be boolean")
        epstat = edge.get("provenance_status")
        if epstat is not None and epstat not in PROVENANCE_STATUSES:
            errors.append(f"edges[{idx}] ({eid}) invalid provenance_status: {epstat!r}")

    return errors


def _read_json_safe(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_doe_ledger_readonly(
    db_path: Path, *, repo_root: Path, sanitize_paths: bool
) -> dict[str, Any]:
    """Read a DoE SQLite ledger strictly in read-only mode (supports v3 and v4)."""
    resolved = db_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"DoE ledger not found: {resolved}")

    uri = f"file:{resolved}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        # Execute all ledger reads inside one consistent MVCC read transaction (WAL-safe).
        conn.execute("BEGIN DEFERRED")
        meta = {
            row["key"]: row["value"]
            for row in conn.execute("SELECT key, value FROM meta ORDER BY key ASC").fetchall()
        }
        run_cols = {row["name"] for row in conn.execute("PRAGMA table_info(runs)").fetchall()}
        prop_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(proposals)").fetchall()
        }

        def _parse_json(raw: Any, default: Any) -> Any:
            if raw is None or raw == "":
                return copy.deepcopy(default)
            if isinstance(raw, (dict, list)):
                return raw
            try:
                return json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                return copy.deepcopy(default)

        runs: list[dict[str, Any]] = []
        for row in conn.execute("SELECT * FROM runs ORDER BY recorded_at ASC, run_id ASC"):
            r = dict(row)
            dials = _sanitize_nested(
                _parse_json(r.get("dials_json"), {}), repo_root=repo_root, enabled=sanitize_paths
            )
            changed_dials = _sanitize_nested(
                _parse_json(r.get("changed_dials_json"), {}),
                repo_root=repo_root,
                enabled=sanitize_paths,
            )
            metrics = _sanitize_nested(
                _parse_json(r.get("metrics_json"), {}), repo_root=repo_root, enabled=sanitize_paths
            )
            research_meta = _sanitize_nested(
                _parse_json(r.get("research_meta_json"), {})
                if "research_meta_json" in run_cols
                else {},
                repo_root=repo_root,
                enabled=sanitize_paths,
            )
            run_rec: dict[str, Any] = {
                "run_id": r["run_id"],
                "proposal_id": r.get("proposal_id"),
                "track": r["track"],
                "benchmark": r["benchmark"],
                "catalog_sha256": r.get("catalog_sha256"),
                "endpoint_url": sanitize_endpoint_url(r.get("endpoint_url"), enabled=sanitize_paths),
                "git_sha": r.get("git_sha"),
                "run_hash": r.get("run_hash"),
                "parent_run_id": r.get("parent_run_id"),
                "design_id": r.get("design_id"),
                "design_type": r.get("design_type"),
                "provenance_kind": r.get("provenance_kind", "live"),
                "dials": dials,
                "changed_factors": _parse_json(r.get("changed_factors_json"), {}),
                "changed_axes": _parse_json(r.get("changed_axes_json"), {}),
                "changed_dials": changed_dials,
                "metrics": metrics,
                "primary_metric_name": r.get("primary_metric_name"),
                "primary_score": r.get("primary_score"),
                "total_tokens": r.get("total_tokens"),
                "wall_s": r.get("wall_s"),
                "parity_ok": bool(r.get("parity_ok", 1)),
                "verifier_ref": r.get("verifier_ref"),
                "diagnosis": r.get("diagnosis") or "",
                "summary_file": sanitize_path(
                    r.get("summary_file"), repo_root=repo_root, enabled=sanitize_paths
                ),
                "summary_sha256": r.get("summary_sha256"),
                "recorded_at": r.get("recorded_at"),
                "question_id": r.get("question_id") if "question_id" in run_cols else None,
                "variant_class": r.get("variant_class") if "variant_class" in run_cols else None,
                "secondary_parents": (
                    _parse_json(r.get("secondary_parents_json"), [])
                    if "secondary_parents_json" in run_cols
                    else []
                ),
                "research_meta": research_meta,
            }
            runs.append(run_rec)

        proposals: list[dict[str, Any]] = []
        for row in conn.execute("SELECT * FROM proposals ORDER BY started_at ASC, proposal_id ASC"):
            p = dict(row)
            dials = _sanitize_nested(
                _parse_json(p.get("dials_json"), {}), repo_root=repo_root, enabled=sanitize_paths
            )
            changed_dials = _sanitize_nested(
                _parse_json(p.get("changed_dials_json"), {}),
                repo_root=repo_root,
                enabled=sanitize_paths,
            )
            research_meta = _sanitize_nested(
                _parse_json(p.get("research_meta_json"), {})
                if "research_meta_json" in prop_cols
                else {},
                repo_root=repo_root,
                enabled=sanitize_paths,
            )
            prop_rec: dict[str, Any] = {
                "proposal_id": p["proposal_id"],
                "track": p["track"],
                "benchmark": p["benchmark"],
                "catalog_sha256": p.get("catalog_sha256"),
                "status": p["status"],
                "owner": p.get("owner"),
                "fence_token": p.get("fence_token"),
                "heartbeat_at": p.get("heartbeat_at"),
                "endpoint_url": sanitize_endpoint_url(p.get("endpoint_url"), enabled=sanitize_paths),
                "git_sha": p.get("git_sha"),
                "run_hash": p.get("run_hash"),
                "parent_run_id": p.get("parent_run_id"),
                "design_id": p.get("design_id"),
                "design_type": p.get("design_type"),
                "changed_factors": _parse_json(p.get("changed_factors_json"), {}),
                "changed_axes": _parse_json(p.get("changed_axes_json"), {}),
                "changed_dials": changed_dials,
                "hypothesis": p.get("hypothesis") or "",
                "parent_diagnosis": p.get("parent_diagnosis") or "",
                "parent_artifact": sanitize_path(
                    p.get("parent_artifact"), repo_root=repo_root, enabled=sanitize_paths
                ),
                "override_reason": p.get("override_reason") or "",
                "dials": dials,
                "started_at": p.get("started_at"),
                "closed_at": p.get("closed_at"),
                "abort_reason": p.get("abort_reason"),
                "question_id": p.get("question_id") if "question_id" in prop_cols else None,
                "variant_class": p.get("variant_class") if "variant_class" in prop_cols else None,
                "secondary_parents": (
                    _parse_json(p.get("secondary_parents_json"), [])
                    if "secondary_parents_json" in prop_cols
                    else []
                ),
                "research_meta": research_meta,
            }
            proposals.append(prop_rec)

        conn.execute("COMMIT")

        schema_version = meta.get("schema_version", "wsp-doe-ledger/v3")
        parked_benchmarks = sorted(_parse_json(meta.get("parked_benchmarks"), []))
        # Hash the logical consistent transaction snapshot so WAL-committed updates always alter SHA-256.
        logical_sha256 = canonical_payload_sha256(
            {
                "schema_version": schema_version,
                "parked_benchmarks": parked_benchmarks,
                "meta": meta,
                "runs": runs,
                "proposals": proposals,
            }
        )
        return {
            "schema_version": schema_version,
            "parked_benchmarks": parked_benchmarks,
            "runs": runs,
            "proposals": proposals,
            "db_sha256": logical_sha256,
        }
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()


def _load_sessions(
    sessions_dir: Path, *, repo_root: Path, sanitize_paths: bool
) -> list[dict[str, Any]]:
    """Scan a directory recursively for `wsp-run-session/v1` `session.json` ledgers."""
    root = sessions_dir.resolve()
    if not root.exists():
        return []
    sessions: list[dict[str, Any]] = []
    for ledger_path in sorted(root.rglob("session.json")):
        if not ledger_path.is_file():
            continue
        try:
            doc = _read_json_safe(ledger_path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict) or doc.get("schema") != SESSION_SCHEMA:
            continue
        segments = doc.get("segments") if isinstance(doc.get("segments"), list) else []
        usage_totals = doc.get("usage_totals")
        if not isinstance(usage_totals, dict):
            usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            for seg in segments:
                delta = seg.get("usage_delta") if isinstance(seg, dict) else {}
                if isinstance(delta, dict):
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        usage_totals[key] += int(delta.get(key, 0) or 0)
        budget_spent = doc.get("budget_spent_tokens")
        if budget_spent is None:
            budget_spent = sum(
                int(
                    (
                        s.get("budget_spent_tokens")
                        if s.get("budget_spent_tokens") is not None
                        else (s.get("usage_delta") or {}).get("total_tokens", 0)
                    )
                    or 0
                )
                for s in segments
                if isinstance(s, dict)
            )
        sessions.append(
            {
                "session_id": str(doc.get("session_id") or ledger_path.parent.name),
                "current_run_id": doc.get("current_run_id"),
                "config_sha256": doc.get("config_sha256"),
                "git_sha": doc.get("git_sha"),
                "dirty": doc.get("dirty"),
                "iterations_completed": int(doc.get("iterations_completed") or 0),
                "target_iterations": doc.get("target_iterations"),
                "segment_count": len(segments),
                "usage_totals": usage_totals,
                "budget_spent_tokens": int(budget_spent or 0),
                "token_budget": doc.get("token_budget"),
                "checkpoint_path": sanitize_path(
                    doc.get("checkpoint_path"), repo_root=repo_root, enabled=sanitize_paths
                ),
                "updated_at": doc.get("updated_at") or doc.get("created_at"),
                "source_path": sanitize_path(
                    str(ledger_path), repo_root=repo_root, enabled=sanitize_paths
                ),
            }
        )
    sessions.sort(key=lambda s: (str(s.get("session_id") or ""), str(s.get("source_path") or "")))
    return sessions


def _infer_question_id(benchmark: str, track: str, default: str = "Q5") -> str:
    b = (benchmark or "").lower()
    t = (track or "").lower()
    if "track1" in b or "track1" in t:
        return "Q1"
    if "smallmath" in b or "arm-i" in t or "arm-j" in t or "smolswarm" in t or "test-a" in t:
        return "Q2"
    if "circle_packing" in b or "heilbronn" in b or "kissing" in b:
        return "Q3"
    if "steward" in b or "online" in b or "test-b" in t:
        return "Q4"
    return default


def _map_design_to_variant_class(design_type: str | None) -> str:
    mapping = {
        "seed": "new_hypothesis",
        "ablation": "ablation",
        "factorial": "ablation",
        "fixed-budget-ablation": "confound_elimination",
        "replication": "replication",
    }
    return mapping.get(design_type or "", "ablation")


def _build_node_from_run(
    run: dict[str, Any], *, generated_at: str, proposal_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    is_hist = run.get("provenance_kind") == "historical"
    meta = run.get("research_meta") if isinstance(run.get("research_meta"), dict) else {}
    prop = proposal_by_id.get(run.get("proposal_id") or "")
    qid = run.get("question_id") or _infer_question_id(run["benchmark"], run["track"])
    vc = run.get("variant_class") or _map_design_to_variant_class(run.get("design_type"))
    score = run.get("primary_score")
    metric_name = run.get("primary_metric_name") or "score"
    score_txt = f"{metric_name}={score:.4g}" if isinstance(score, (int, float)) else str(score)
    tokens_txt = (
        f", tokens={int(run['total_tokens']):,}"
        if isinstance(run.get("total_tokens"), (int, float))
        else ""
    )
    wall_txt = (
        f", wall={run['wall_s']:.1f}s" if isinstance(run.get("wall_s"), (int, float)) else ""
    )
    summary_file = run.get("summary_file")
    artifacts = [summary_file] if summary_file else []

    status = "completed"
    ev_impact = meta.get("evidence_impact")
    if ev_impact == "falsified":
        status = "falsified"
    elif ev_impact == "inconclusive":
        status = "inconclusive"

    dc = meta.get("decision_criteria")
    if not isinstance(dc, dict):
        dc = {
            "continue": "Advance to next planned arm when primary metric beats parent control.",
            "reconsider": "Audit telemetry and confounds if result is flat or noisy.",
            "stop": "Retire branch if falsified or blocked by evaluator failure.",
        }

    return {
        "id": run["run_id"],
        "kind": "experiment",
        "status": status,
        "question_id": qid,
        "variant_class": vc,
        "title": f"{run['benchmark']} — {run['run_id']}",
        "plain_english_summary": (
            meta.get("why_running")
            or (prop.get("hypothesis") if prop else None)
            or run.get("diagnosis")
            or f"Recorded {run['design_type']} run on {run['benchmark']} ({score_txt})."
        ),
        "hypothesis": (prop.get("hypothesis") if prop else None)
        or run.get("diagnosis")
        or f"Evaluate {run['benchmark']} ({run['design_type']}).",
        "prior_evidence": meta.get("prior_evidence")
        or (prop.get("parent_diagnosis") if prop else "")
        or "Recorded in DoE experiment ledger.",
        "remaining_uncertainty": meta.get("remaining_uncertainty") or "See follow-up arms.",
        "why_running": meta.get("why_running")
        or (prop.get("hypothesis") if prop else f"Run on track {run['track']}."),
        "what_changed_plain": meta.get("what_changed_plain")
        or (
            ", ".join(sorted(run.get("changed_factors", {}).keys()))
            if run.get("changed_factors")
            else "Seed baseline configuration."
        ),
        "expected_learning": meta.get("expected_learning")
        or f"Measure {metric_name} on {run['benchmark']}.",
        "decision_criteria": {
            "continue": str(dc.get("continue", "")),
            "reconsider": str(dc.get("reconsider", "")),
            "stop": str(dc.get("stop", "")),
        },
        "results": f"{score_txt}{tokens_txt}{wall_txt}",
        "interpretation": meta.get("interpretation") or run.get("diagnosis") or "",
        "limitations": meta.get("limitations") or "",
        "next_action": meta.get("next_action") or "",
        "termination_reason": None,
        "reconstructed_context": bool(meta.get("reconstructed_context", is_hist)),
        "provenance_status": _derive_provenance_status(
            is_historical=is_hist, research_meta=meta
        ),
        "reconstructed_from": artifacts,
        "artifact_links": artifacts,
        "doe_run_id": run["run_id"],
        "updated_at": _normalize_timestamp(run.get("recorded_at"), generated_at),
        "unexplored": False,
        "compute": {
            "wall_s": run.get("wall_s"),
            "total_tokens": run.get("total_tokens"),
            "primary_metric_name": metric_name,
            "primary_score": score,
            "git_sha": run.get("git_sha"),
            "run_hash": run.get("run_hash"),
            "dials": run.get("dials", {}),
        },
    }


def _enrich_node_with_run(
    node: dict[str, Any], run: dict[str, Any], *, generated_at: str
) -> None:
    meta = run.get("research_meta") if isinstance(run.get("research_meta"), dict) else {}
    if run.get("question_id"):
        node["question_id"] = run["question_id"]
    if run.get("variant_class") in VARIANT_CLASSES:
        node["variant_class"] = run["variant_class"]
    for field in (
        "prior_evidence",
        "remaining_uncertainty",
        "why_running",
        "what_changed_plain",
        "expected_learning",
        "interpretation",
        "limitations",
        "next_action",
    ):
        if meta.get(field):
            node[field] = meta[field]
    if isinstance(meta.get("decision_criteria"), dict):
        node["decision_criteria"] = {
            "continue": str(meta["decision_criteria"].get("continue", "")),
            "reconsider": str(meta["decision_criteria"].get("reconsider", "")),
            "stop": str(meta["decision_criteria"].get("stop", "")),
        }
    if meta.get("evidence_impact") == "falsified":
        node["status"] = "falsified"
    elif node.get("status") in {"queued", "running", "proposed"}:
        node["status"] = "completed"
    node["unexplored"] = False
    node["updated_at"] = _normalize_timestamp(run.get("recorded_at"), node.get("updated_at") or generated_at)
    summary_file = run.get("summary_file")
    if summary_file and summary_file not in node.get("artifact_links", []):
        node.setdefault("artifact_links", []).append(summary_file)
    node["compute"] = {
        "wall_s": run.get("wall_s"),
        "total_tokens": run.get("total_tokens"),
        "primary_metric_name": run.get("primary_metric_name"),
        "primary_score": run.get("primary_score"),
        "git_sha": run.get("git_sha"),
        "run_hash": run.get("run_hash"),
        "dials": run.get("dials", {}),
    }


def evaluate_exceptions(
    snapshot: dict[str, Any],
    telemetry: dict[str, Any],
    *,
    now_iso: str | None = None,
    stale_heartbeat_s: float = DEFAULT_STALE_HEARTBEAT_S,
    budget_overrun_ratio: float = DEFAULT_BUDGET_OVERRUN_RATIO,
) -> list[dict[str, Any]]:
    """Run all 7 deterministic exception detectors over snapshot + telemetry."""
    now_dt = _parse_iso(now_iso or snapshot.get("generated_at")) or datetime.now(timezone.utc)
    exceptions: list[dict[str, Any]] = []

    # 1. human_decision_required
    for dec in snapshot.get("human_decisions", []):
        if isinstance(dec, dict) and dec.get("status") == "open":
            raw_opts = dec.get("options")
            options = [str(o).strip() for o in raw_opts if str(o).strip()] if isinstance(raw_opts, list) else []
            exceptions.append(
                {
                    "id": f"exc-human-{dec['id']}",
                    "type": "human_decision_required",
                    "severity": dec.get("severity") or "warning",
                    "title": dec.get("title") or "Open human decision",
                    "reason": dec.get("summary") or "Decision requires human input.",
                    "options": options,
                    "recommended_action": dec.get("recommended_action")
                    or "Review options and record decision.",
                    "question_id": dec.get("question_id"),
                    "node_id": None,
                    "ref_id": dec["id"],
                }
            )

    # 2. blocked_or_stalled
    seen_blocked: set[str] = set()
    for exp in snapshot.get("active_experiments", []):
        exp_id = str(exp.get("id") or exp.get("proposal_id") or "")
        if exp.get("status") == "blocked":
            seen_blocked.add(exp_id)
            exceptions.append(
                {
                    "id": f"exc-blocked-{exp_id}",
                    "type": "blocked_or_stalled",
                    "severity": "critical",
                    "title": f"Blocked experiment: {exp.get('title') or exp_id}",
                    "reason": exp.get("blocked_reason") or "Experiment reported blocked status.",
                    "recommended_action": "Inspect logs/evaluator diagnostics and unblock or abort cleanly.",
                    "question_id": exp.get("question_id"),
                    "node_id": exp.get("node_id"),
                    "ref_id": exp_id,
                }
            )
            continue
        hb_dt = _parse_iso(exp.get("heartbeat_at"))
        if hb_dt is not None:
            age_s = (now_dt - hb_dt).total_seconds()
            if age_s > stale_heartbeat_s:
                seen_blocked.add(exp_id)
                exceptions.append(
                    {
                        "id": f"exc-stalled-{exp_id}",
                        "type": "blocked_or_stalled",
                        "severity": "critical",
                        "title": f"Stalled heartbeat: {exp.get('title') or exp_id}",
                        "reason": f"Last heartbeat was {int(age_s)}s ago (threshold {int(stale_heartbeat_s)}s).",
                        "recommended_action": "Check runner pod/process liveness; renew heartbeat or abort stale proposal.",
                        "question_id": exp.get("question_id"),
                        "node_id": exp.get("node_id"),
                        "ref_id": exp_id,
                    }
                )
    for node in snapshot.get("nodes", []):
        if node.get("status") == "blocked" and node.get("id") not in seen_blocked:
            exceptions.append(
                {
                    "id": f"exc-node-blocked-{node['id']}",
                    "type": "blocked_or_stalled",
                    "severity": "warning",
                    "title": f"Blocked node: {node.get('title') or node['id']}",
                    "reason": node.get("termination_reason")
                    or node.get("interpretation")
                    or "Node marked blocked.",
                    "recommended_action": "Resolve blocking dependency or park branch explicitly.",
                    "question_id": node.get("question_id"),
                    "node_id": node["id"],
                    "ref_id": node["id"],
                }
            )
    for wl in telemetry.get("workloads", []):
        if wl.get("stalled") is True:
            wl_id = str(wl.get("id") or wl.get("name") or "workload")
            exceptions.append(
                {
                    "id": f"exc-wl-stalled-{wl_id}",
                    "type": "blocked_or_stalled",
                    "severity": "critical",
                    "title": f"Stalled workload: {wl.get('name') or wl_id}",
                    "reason": wl.get("stall_reason") or "Compute telemetry flagged workload as stalled.",
                    "recommended_action": "Inspect workload logs and verify GPU/sandbox progress.",
                    "question_id": None,
                    "node_id": None,
                    "ref_id": wl_id,
                }
            )

    # 3. broken_evaluator_or_unusable
    for prop in snapshot.get("aborted_proposals", []):
        reason = str(prop.get("abort_reason") or "")
        if _EVALUATOR_ERROR_RE.search(reason):
            pid = prop.get("proposal_id") or "aborted"
            exceptions.append(
                {
                    "id": f"exc-eval-abort-{pid}",
                    "type": "broken_evaluator_or_unusable",
                    "severity": "critical",
                    "title": f"Aborted on evaluator/infra error: {prop.get('benchmark')}",
                    "reason": reason,
                    "recommended_action": "Fix evaluator/parity failure and pass parity gate before relaunching.",
                    "question_id": prop.get("question_id"),
                    "node_id": pid,
                    "ref_id": pid,
                }
            )
    for run in snapshot.get("runs", []):
        metrics = run.get("metrics") if isinstance(run.get("metrics"), dict) else {}
        eval_errs = int(metrics.get("evaluator_errors", 0) or 0) + int(
            metrics.get("infra_errors", 0) or 0
        )
        if run.get("parity_ok") is False or eval_errs > 0:
            rid = run["run_id"]
            exceptions.append(
                {
                    "id": f"exc-eval-run-{rid}",
                    "type": "broken_evaluator_or_unusable",
                    "severity": "critical",
                    "title": f"Unusable evaluator telemetry on {rid}",
                    "reason": f"parity_ok={run.get('parity_ok')}, evaluator/infra errors={eval_errs}.",
                    "recommended_action": "Quarantine run results and repair evaluator before drawing conclusions.",
                    "question_id": run.get("question_id"),
                    "node_id": rid,
                    "ref_id": rid,
                }
            )

    # 4. budget_overrun
    for exp in snapshot.get("active_experiments", []):
        exp_id = str(exp.get("id") or exp.get("proposal_id") or "")
        dials = exp.get("dials") if isinstance(exp.get("dials"), dict) else {}
        budget_wall = dials.get("wall_clock_s")
        elapsed = exp.get("elapsed_s")
        if (
            isinstance(budget_wall, (int, float))
            and budget_wall > 0
            and isinstance(elapsed, (int, float))
            and elapsed > budget_wall * budget_overrun_ratio
        ):
            exceptions.append(
                {
                    "id": f"exc-budget-wall-{exp_id}",
                    "type": "budget_overrun",
                    "severity": "warning",
                    "title": f"Wall-clock budget overrun: {exp.get('title') or exp_id}",
                    "reason": f"Elapsed {int(elapsed)}s exceeds {int(budget_wall)}s cap by >{int((budget_overrun_ratio - 1) * 100)}%.",
                    "recommended_action": "Check whether run is stuck in teardown or needs clean termination.",
                    "question_id": exp.get("question_id"),
                    "node_id": exp.get("node_id"),
                    "ref_id": exp_id,
                }
            )
        token_budget = exp.get("token_budget") or dials.get("token_budget")
        spent_tokens = exp.get("budget_spent_tokens") or exp.get("total_tokens")
        if (
            isinstance(token_budget, (int, float))
            and token_budget > 0
            and isinstance(spent_tokens, (int, float))
            and spent_tokens > token_budget * budget_overrun_ratio
        ):
            exceptions.append(
                {
                    "id": f"exc-budget-tok-{exp_id}",
                    "type": "budget_overrun",
                    "severity": "warning",
                    "title": f"Token budget overrun: {exp.get('title') or exp_id}",
                    "reason": f"Spent {int(spent_tokens):,} tokens vs {int(token_budget):,} token budget.",
                    "recommended_action": "Audit token accounting and tighten max_turns / budget guardrails.",
                    "question_id": exp.get("question_id"),
                    "node_id": exp.get("node_id"),
                    "ref_id": exp_id,
                }
            )
    for run in snapshot.get("runs", []):
        dials = run.get("dials") if isinstance(run.get("dials"), dict) else {}
        budget_wall = dials.get("wall_clock_s")
        wall_s = run.get("wall_s")
        if (
            run.get("provenance_kind") == "live"
            and isinstance(budget_wall, (int, float))
            and budget_wall > 0
            and isinstance(wall_s, (int, float))
            and wall_s > budget_wall * budget_overrun_ratio
        ):
            rid = run["run_id"]
            exceptions.append(
                {
                    "id": f"exc-budget-run-{rid}",
                    "type": "budget_overrun",
                    "severity": "warning",
                    "title": f"Completed run exceeded wall-clock budget: {rid}",
                    "reason": f"wall_s={wall_s:.1f}s exceeded configured wall_clock_s={budget_wall}s.",
                    "recommended_action": "Verify whether excess wall time affected fairness against paired arms.",
                    "question_id": run.get("question_id"),
                    "node_id": rid,
                    "ref_id": rid,
                }
            )

    # 5. contradicted_finding
    for q in snapshot.get("questions", []):
        if q.get("evidence_state") == "Contradicted":
            exceptions.append(
                {
                    "id": f"exc-contradicted-q-{q['id']}",
                    "type": "contradicted_finding",
                    "severity": "warning",
                    "title": f"Contradicted research question: {q['id']}",
                    "reason": q.get("summary") or "Evidence state moved to Contradicted.",
                    "recommended_action": "Review falsifying evidence and revise roadmap or park dependent branches.",
                    "question_id": q["id"],
                    "node_id": None,
                    "ref_id": q["id"],
                }
            )
    for node in snapshot.get("nodes", []):
        if node.get("status") == "falsified":
            exceptions.append(
                {
                    "id": f"exc-falsified-{node['id']}",
                    "type": "contradicted_finding",
                    "severity": "warning",
                    "title": f"Falsified hypothesis/experiment: {node.get('title') or node['id']}",
                    "reason": node.get("termination_reason")
                    or node.get("interpretation")
                    or "Node status is falsified.",
                    "recommended_action": "Confirm dependent open branches are updated or retired.",
                    "question_id": node.get("question_id"),
                    "node_id": node["id"],
                    "ref_id": node["id"],
                }
            )

    # 6. idle_capacity_with_queued_work
    # STRICT invariant: ONLY fire on slices with status == "available" (NEVER "idle_reserved" or "active").
    if telemetry.get("available") is True:
        available_slices = [
            s
            for s in telemetry.get("slices", [])
            if str(s.get("status", "")).lower() == "available"
        ]
        queued_jobs = list(telemetry.get("queued_jobs", []))
        queued_nodes = [n for n in snapshot.get("nodes", []) if n.get("status") == "queued"]
        if available_slices and (queued_jobs or queued_nodes):
            slice_names = ", ".join(
                str(s.get("name") or s.get("id") or "slice") for s in available_slices
            )
            q_count = len(queued_jobs) + len(queued_nodes)
            exceptions.append(
                {
                    "id": "exc-idle-capacity-queued-work",
                    "type": "idle_capacity_with_queued_work",
                    "severity": "warning",
                    "title": f"Available compute idle with {q_count} queued item(s)",
                    "reason": f"{len(available_slices)} available slice(s) ({slice_names}) sitting idle while queued work awaits dispatch.",
                    "recommended_action": "Dispatch the next eligible preregistered run onto available capacity or confirm why it is held.",
                    "question_id": queued_nodes[0].get("question_id") if queued_nodes else None,
                    "node_id": queued_nodes[0].get("id") if queued_nodes else None,
                    "ref_id": "idle-capacity",
                }
            )

    # 7. undocumented_repeat
    runs_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in snapshot.get("runs", []):
        key = (str(run.get("benchmark") or ""), str(run.get("run_hash") or ""))
        if key[0] and key[1]:
            runs_by_key.setdefault(key, []).append(run)
    for (benchmark, run_hash), group in sorted(runs_by_key.items()):
        if len(group) < 2:
            continue
        for dup in group[1:]:
            vc = dup.get("variant_class")
            dt = dup.get("design_type")
            meta = dup.get("research_meta") if isinstance(dup.get("research_meta"), dict) else {}
            if vc in {"replication", "regression_verification"} or dt == "replication" or meta.get(
                "repeat_justification"
            ):
                continue
            rid = dup["run_id"]
            exceptions.append(
                {
                    "id": f"exc-repeat-{rid}",
                    "type": "undocumented_repeat",
                    "severity": "warning",
                    "title": f"Undocumented duplicate run: {rid}",
                    "reason": f"Run {rid} repeats benchmark={benchmark!r} hash={run_hash[:10]} without replication/regression_verification classification.",
                    "recommended_action": "Annotate run with variant_class='replication' or audit why identical config ran twice.",
                    "question_id": dup.get("question_id"),
                    "node_id": rid,
                    "ref_id": rid,
                }
            )

    severity_rank = {"critical": 0, "warning": 1, "info": 2}
    exceptions.sort(key=lambda e: (severity_rank.get(e.get("severity", "info"), 9), e["type"], e["id"]))
    return exceptions


def merge_telemetry_and_exceptions(
    snapshot: dict[str, Any],
    telemetry: dict[str, Any] | None,
    *,
    now_iso: str | None = None,
    sanitize_paths: bool = True,
) -> dict[str, Any]:
    """Attach telemetry to a snapshot, re-evaluate all 7 exception detectors, and refresh SHA-256."""
    merged = copy.deepcopy(snapshot)
    norm_tel = _normalize_telemetry(telemetry, sanitize_paths=sanitize_paths)
    merged["telemetry"] = norm_tel
    merged["exceptions"] = evaluate_exceptions(merged, norm_tel, now_iso=now_iso)
    merged["snapshot_sha256"] = canonical_payload_sha256(merged)
    return merged


def compile_snapshot(
    *,
    repo_root: Path,
    doe_ledger_path: Path | None = None,
    sessions_dir: Path | None = None,
    telemetry_path: Path | None = None,
    generated_at: str | None = None,
    sanitize_paths: bool = True,
) -> dict[str, Any]:
    """Compile all sources of truth into a canonical `wsp-research-snapshot/v1` dict."""
    root = Path(repo_root).resolve()
    gen_at = _normalize_timestamp(generated_at, _utc_now_iso()) if generated_at else _utc_now_iso()

    lineage_path = root / "docs" / "research" / "lineage.json"
    if not lineage_path.is_file():
        raise FileNotFoundError(f"Lineage manifest not found: {lineage_path}")
    manifest = _read_json_safe(lineage_path)
    manifest_errors = validate_lineage_manifest(manifest)
    if manifest_errors:
        raise ValueError("Invalid docs/research/lineage.json:\n- " + "\n- ".join(manifest_errors))

    # Track source hashes for reproducibility & auditability.
    sources: dict[str, Any] = {
        "lineage_manifest": {
            "path": "docs/research/lineage.json",
            "sha256": _sha256_file(lineage_path),
        },
        "docs": {},
        "benchmarks": [],
        "findings": [],
        "adrs": [],
        "doe_ledger": None,
    }
    for rel_doc in ("CHARTER.md", "docs/EXPERIMENT_TRACKER.md"):
        p = root / rel_doc
        if p.is_file():
            sources["docs"][rel_doc] = _sha256_file(p)

    bench_dir = root / "docs" / "benchmarks"
    if bench_dir.is_dir():
        for p in sorted(bench_dir.glob("*.json")):
            sources["benchmarks"].append({"path": f"docs/benchmarks/{p.name}", "sha256": _sha256_file(p)})

    findings_docs: list[dict[str, Any]] = []
    findings_dir = root / "docs" / "findings"
    if findings_dir.is_dir():
        for p in sorted(findings_dir.glob("*.json")):
            sources["findings"].append({"path": f"docs/findings/{p.name}", "sha256": _sha256_file(p)})
            try:
                fdoc = _read_json_safe(p)
                if isinstance(fdoc, dict):
                    fdoc = dict(fdoc)
                    fdoc["_path"] = f"docs/findings/{p.name}"
                    findings_docs.append(fdoc)
            except (OSError, json.JSONDecodeError):
                pass

    adr_dir = root / "docs" / "adr"
    if adr_dir.is_dir():
        for p in sorted(adr_dir.glob("*.md")):
            sources["adrs"].append({"path": f"docs/adr/{p.name}", "sha256": _sha256_file(p)})

    questions = [copy.deepcopy(q) for q in manifest["questions"]]
    nodes = [copy.deepcopy(n) for n in manifest["nodes"]]
    edges = [copy.deepcopy(e) for e in manifest["edges"]]
    human_decisions = [copy.deepcopy(d) for d in manifest.get("human_decisions", [])]

    node_by_id: dict[str, dict[str, Any]] = {n["id"]: n for n in nodes}
    node_by_doe_run: dict[str, dict[str, Any]] = {
        n["doe_run_id"]: n for n in nodes if n.get("doe_run_id")
    }
    edge_keys: set[tuple[str, str]] = {(e["source"], e["target"]) for e in edges}

    runs: list[dict[str, Any]] = []
    active_experiments: list[dict[str, Any]] = []
    aborted_proposals: list[dict[str, Any]] = []
    parked_benchmarks: list[str] = []

    if doe_ledger_path is not None:
        ledger_data = _load_doe_ledger_readonly(
            doe_ledger_path, repo_root=root, sanitize_paths=sanitize_paths
        )
        sources["doe_ledger"] = {
            "path": sanitize_path(str(doe_ledger_path), repo_root=root, enabled=sanitize_paths),
            "schema_version": ledger_data["schema_version"],
            "sha256": ledger_data["db_sha256"],
            "run_count": len(ledger_data["runs"]),
            "proposal_count": len(ledger_data["proposals"]),
        }
        parked_benchmarks = ledger_data["parked_benchmarks"]
        runs = ledger_data["runs"]
        proposal_by_id = {p["proposal_id"]: p for p in ledger_data["proposals"]}

        # Merge recorded runs into nodes (reconciling queued placeholders by stable match).
        for run in runs:
            rid = run["run_id"]
            existing = node_by_doe_run.get(rid) or node_by_id.get(rid)
            if existing is None:
                for cand in nodes:
                    pm = cand.get("proposal_match")
                    if (
                        isinstance(pm, dict)
                        and cand.get("status") in {"queued", "running"}
                        and not cand.get("doe_run_id")
                        and _matches_placeholder(pm, run)
                    ):
                        existing = cand
                        break
            if existing is not None:
                _enrich_node_with_run(existing, run, generated_at=gen_at)
                existing["doe_run_id"] = rid
                if run.get("proposal_id"):
                    existing["proposal_id"] = run["proposal_id"]
                score = run.get("primary_score")
                mname = run.get("primary_metric_name") or "score"
                if isinstance(score, (int, float)):
                    existing["results"] = f"{mname}={score:.4g}" + (
                        f", tokens={int(run['total_tokens']):,}"
                        if isinstance(run.get("total_tokens"), (int, float))
                        else ""
                    )
                node_by_doe_run[rid] = existing
            else:
                new_node = _build_node_from_run(
                    run, generated_at=gen_at, proposal_by_id=proposal_by_id
                )
                nodes.append(new_node)
                node_by_id[new_node["id"]] = new_node
                node_by_doe_run[rid] = new_node

        # Ensure edges exist for every run's parent_run_id and v4 secondary_parents.
        for run in runs:
            target_node = node_by_doe_run.get(run["run_id"])
            if target_node is None:
                continue
            target_id = target_node["id"]
            parent_ids: list[tuple[str, str]] = []
            if run.get("parent_run_id"):
                parent_ids.append(
                    (
                        run["parent_run_id"],
                        "replication" if run.get("design_type") == "replication" else "ablation",
                    )
                )
            for sp in run.get("secondary_parents", []):
                parent_ids.append((sp, "converging_evidence"))
            for parent_rid, btype in parent_ids:
                src_node = node_by_doe_run.get(parent_rid) or node_by_id.get(parent_rid)
                if src_node is None:
                    continue
                src_id = src_node["id"]
                if src_id == target_id or (src_id, target_id) in edge_keys:
                    continue
                meta = run.get("research_meta") if isinstance(run.get("research_meta"), dict) else {}
                prop = proposal_by_id.get(run.get("proposal_id") or "")
                changed_txt = (
                    ", ".join(sorted(run.get("changed_factors", {}).keys()))
                    if run.get("changed_factors")
                    else run.get("design_type") or "follow_up"
                )
                is_hist_edge = run.get("provenance_kind") == "historical"
                edges.append(
                    {
                        "id": f"edge-ledger-{src_id}-to-{target_id}",
                        "source": src_id,
                        "target": target_id,
                        "branch_type": btype,
                        "label": meta.get("branch_reason") or f"{run.get('design_type')}: {changed_txt}",
                        "preceding_evidence": meta.get("prior_evidence")
                        or (prop.get("parent_diagnosis") if prop else "")
                        or f"Parent run {parent_rid} recorded in DoE ledger.",
                        "remaining_uncertainty": meta.get("remaining_uncertainty")
                        or "Evaluate single-factor delta against parent.",
                        "experimental_delta": meta.get("what_changed_plain") or changed_txt,
                        "expected_learning": meta.get("expected_learning")
                        or (prop.get("hypothesis") if prop else f"Measure {run.get('primary_metric_name')} delta."),
                        "reconstructed_context": is_hist_edge,
                        "provenance_status": _derive_provenance_status(
                            is_historical=is_hist_edge, research_meta=meta
                        ),
                        "reconstructed_from": [run["summary_file"]] if run.get("summary_file") else [],
                    }
                )
                edge_keys.add((src_id, target_id))

        # Merge RUNNING and ABORTED proposals.
        gen_dt = _parse_iso(gen_at) or datetime.now(timezone.utc)
        for prop in ledger_data["proposals"]:
            if prop["status"] == "RUNNING":
                meta = prop.get("research_meta") if isinstance(prop.get("research_meta"), dict) else {}
                started_dt = _parse_iso(prop.get("started_at"))
                elapsed_s = (
                    max(0.0, (gen_dt - started_dt).total_seconds())
                    if started_dt is not None
                    else None
                )
                budget_wall = (
                    prop["dials"].get("wall_clock_s")
                    if isinstance(prop.get("dials"), dict)
                    else None
                )
                eta_s = (
                    max(0.0, float(budget_wall) - elapsed_s)
                    if isinstance(budget_wall, (int, float)) and elapsed_s is not None
                    else None
                )
                progress_pct = (
                    min(99.0, round((elapsed_s / float(budget_wall)) * 100.0, 1))
                    if isinstance(budget_wall, (int, float)) and budget_wall > 0 and elapsed_s is not None
                    else None
                )
                qid = prop.get("question_id") or _infer_question_id(prop["benchmark"], prop["track"])
                vc = prop.get("variant_class") or _map_design_to_variant_class(prop.get("design_type"))

                # Check if a queued manifest placeholder explicitly matches this proposal.
                matched_node: dict[str, Any] | None = None
                for n in nodes:
                    pm = n.get("proposal_match")
                    if (
                        isinstance(pm, dict)
                        and n.get("status") == "queued"
                        and _matches_placeholder(pm, prop)
                    ):
                        matched_node = n
                        break

                if matched_node is not None:
                    matched_node["status"] = "running"
                    matched_node["proposal_id"] = prop["proposal_id"]
                    matched_node["updated_at"] = _normalize_timestamp(prop.get("heartbeat_at") or prop.get("started_at"), gen_at)
                    matched_node["results"] = f"Running (proposal {prop['proposal_id']})"
                    if prop.get("hypothesis"):
                        matched_node["hypothesis"] = prop["hypothesis"]
                    if meta.get("why_running"):
                        matched_node["why_running"] = meta["why_running"]
                    if meta.get("what_changed_plain"):
                        matched_node["what_changed_plain"] = meta["what_changed_plain"]
                    if meta.get("expected_learning"):
                        matched_node["expected_learning"] = meta["expected_learning"]
                    node_id = matched_node["id"]
                    node_title = matched_node["title"]
                else:
                    node_id = prop["proposal_id"]
                    node_title = f"Active: {prop['benchmark']} ({prop['track']})"
                    dc = meta.get("decision_criteria") if isinstance(meta.get("decision_criteria"), dict) else {}
                    prop_prov = _derive_provenance_status(is_historical=False, research_meta=meta)
                    new_active_node = {
                        "id": node_id,
                        "kind": "experiment",
                        "status": "running",
                        "question_id": qid,
                        "variant_class": vc,
                        "title": node_title,
                        "plain_english_summary": prop.get("hypothesis") or f"Active run on {prop['benchmark']}.",
                        "hypothesis": prop.get("hypothesis") or "",
                        "prior_evidence": meta.get("prior_evidence") or prop.get("parent_diagnosis") or "",
                        "remaining_uncertainty": meta.get("remaining_uncertainty") or "Pending run completion.",
                        "why_running": meta.get("why_running") or prop.get("hypothesis") or "",
                        "what_changed_plain": meta.get("what_changed_plain")
                        or ", ".join(sorted(prop.get("changed_factors", {}).keys()))
                        or "Active configuration.",
                        "expected_learning": meta.get("expected_learning") or prop.get("hypothesis") or "",
                        "decision_criteria": {
                            "continue": str(dc.get("continue", "Record result and advance if metric improves.")),
                            "reconsider": str(dc.get("reconsider", "Inspect telemetry if flat.")),
                            "stop": str(dc.get("stop", "Abort cleanly on harness/evaluator failure.")),
                        },
                        "results": "In progress",
                        "interpretation": "",
                        "limitations": "",
                        "next_action": "Await completion and record into DoE ledger.",
                        "termination_reason": None,
                        "reconstructed_context": False,
                        "provenance_status": prop_prov,
                        "reconstructed_from": [],
                        "artifact_links": [prop["parent_artifact"]] if prop.get("parent_artifact") else [],
                        "doe_run_id": None,
                        "proposal_id": prop["proposal_id"],
                        "updated_at": _normalize_timestamp(prop.get("heartbeat_at") or prop.get("started_at"), gen_at),
                        "unexplored": False,
                    }
                    nodes.append(new_active_node)
                    node_by_id[node_id] = new_active_node
                    if prop.get("parent_run_id"):
                        src_node = node_by_doe_run.get(prop["parent_run_id"]) or node_by_id.get(prop["parent_run_id"])
                        if src_node and (src_node["id"], node_id) not in edge_keys:
                            edges.append(
                                {
                                    "id": f"edge-prop-{src_node['id']}-to-{node_id}",
                                    "source": src_node["id"],
                                    "target": node_id,
                                    "branch_type": "ablation",
                                    "label": meta.get("branch_reason") or f"Active {prop['design_type']}",
                                    "preceding_evidence": prop.get("parent_diagnosis") or "Parent run recorded.",
                                    "remaining_uncertainty": meta.get("remaining_uncertainty") or "Testing candidate arm.",
                                    "experimental_delta": meta.get("what_changed_plain")
                                    or ", ".join(sorted(prop.get("changed_factors", {}).keys()))
                                    or prop["design_type"],
                                    "expected_learning": meta.get("expected_learning") or prop.get("hypothesis") or "",
                                    "reconstructed_context": False,
                                    "provenance_status": prop_prov,
                                    "reconstructed_from": [],
                                }
                            )
                            edge_keys.add((src_node["id"], node_id))

                dc_card = meta.get("decision_criteria") if isinstance(meta.get("decision_criteria"), dict) else (
                    matched_node.get("decision_criteria") if matched_node else {}
                )
                active_experiments.append(
                    {
                        "id": prop["proposal_id"],
                        "proposal_id": prop["proposal_id"],
                        "node_id": node_id,
                        "question_id": qid,
                        "track": prop["track"],
                        "benchmark": prop["benchmark"],
                        "title": node_title,
                        "status": "running",
                        "variant_class": vc,
                        "design_type": prop["design_type"],
                        "started_at": prop.get("started_at"),
                        "heartbeat_at": prop.get("heartbeat_at"),
                        "elapsed_s": round(elapsed_s, 1) if elapsed_s is not None else None,
                        "eta_s": round(eta_s, 1) if eta_s is not None else None,
                        "progress_pct": progress_pct,
                        "assigned_resources": meta.get("assigned_resources")
                        or f"track:{prop['track']} ({prop.get('endpoint_url') or 'configured'})",
                        "why_running": meta.get("why_running") or prop.get("hypothesis") or "",
                        "what_changed_plain": meta.get("what_changed_plain")
                        or ", ".join(sorted(prop.get("changed_factors", {}).keys()))
                        or "Active treatment arm",
                        "expected_learning": meta.get("expected_learning") or prop.get("hypothesis") or "",
                        "next_decision_criterion": str(
                            (dc_card or {}).get("continue")
                            or "Compare verified primary metric against parent baseline."
                        ),
                        "decision_criteria": dc_card or {},
                        "git_sha": prop.get("git_sha"),
                        "run_hash": prop.get("run_hash"),
                        "dials": prop.get("dials", {}),
                        "artifact_links": [prop["parent_artifact"]] if prop.get("parent_artifact") else [],
                        "session": None,
                    }
                )
            elif prop["status"] == "ABORTED":
                aborted_proposals.append(prop)

        # Reconcile any still-queued placeholder against matching ABORTED proposals.
        for prop in aborted_proposals:
            for n in nodes:
                pm = n.get("proposal_match")
                if (
                    isinstance(pm, dict)
                    and n.get("status") == "queued"
                    and _matches_placeholder(pm, prop)
                ):
                    reason = str(prop.get("abort_reason") or "Aborted in DoE ledger.")
                    n["status"] = "blocked" if _EVALUATOR_ERROR_RE.search(reason) else "parked"
                    n["proposal_id"] = prop["proposal_id"]
                    n["termination_reason"] = reason
                    n["updated_at"] = _normalize_timestamp(
                        prop.get("closed_at") or prop.get("started_at"), gen_at
                    )
                    break

    # Scan RunSession directories if provided.
    sessions: list[dict[str, Any]] = []
    if sessions_dir is not None:
        sessions = _load_sessions(sessions_dir, repo_root=root, sanitize_paths=sanitize_paths)
        session_by_run_id = {
            s["current_run_id"]: s for s in sessions if s.get("current_run_id")
        }
        session_by_id = {s["session_id"]: s for s in sessions}
        for exp in active_experiments:
            matched_sess = (
                session_by_run_id.get(exp["proposal_id"])
                or session_by_id.get(exp["proposal_id"])
                or session_by_id.get(exp["track"])
            )
            if matched_sess is not None:
                exp["session"] = matched_sess
                exp["budget_spent_tokens"] = matched_sess.get("budget_spent_tokens")
                exp["token_budget"] = matched_sess.get("token_budget")
                if (
                    isinstance(matched_sess.get("target_iterations"), int)
                    and matched_sess["target_iterations"] > 0
                ):
                    exp["progress_pct"] = min(
                        100.0,
                        round(
                            (matched_sess["iterations_completed"] / matched_sess["target_iterations"])
                            * 100.0,
                            1,
                        ),
                    )

    # Synthesize deterministic change events.
    change_events: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()

    def _add_event(ev: dict[str, Any]) -> None:
        if ev["id"] in seen_event_ids:
            return
        seen_event_ids.add(ev["id"])
        change_events.append(ev)

    # Finding JSON docs in docs/findings/
    for fdoc in findings_docs:
        fname = Path(fdoc["_path"]).stem
        qid = "Q3" if "circle-packing" in fname else ("Q1" if "qwen3" in fname else "Q5")
        _add_event(
            {
                "id": f"ev-doc-{fname}",
                "timestamp": _normalize_timestamp(fdoc.get("date"), gen_at),
                "category": "finding",
                "material_change": True,
                "summary": fdoc.get("title") or fname,
                "significance": fdoc.get("result") or "",
                "limitations": fdoc.get("limit") or "",
                "node_id": None,
                "question_id": qid,
                "run_id": None,
            }
        )

    # Finding, parked/retired, and open_question nodes from lineage.
    for node in nodes:
        nid = node["id"]
        ts = _normalize_timestamp(node.get("updated_at"), gen_at)
        if node["kind"] == "finding":
            cat = "branch" if node["status"] == "parked" else "finding"
            _add_event(
                {
                    "id": f"ev-node-{nid}",
                    "timestamp": ts,
                    "category": cat,
                    "material_change": True,
                    "summary": node["title"],
                    "significance": node["plain_english_summary"],
                    "limitations": node.get("limitations") or "",
                    "node_id": nid,
                    "question_id": node["question_id"],
                    "run_id": node.get("doe_run_id"),
                }
            )
        elif node["kind"] == "open_question" and node.get("unexplored"):
            _add_event(
                {
                    "id": f"ev-branch-{nid}",
                    "timestamp": ts,
                    "category": "branch",
                    "material_change": True,
                    "summary": f"Open branch tracked: {node['title']}",
                    "significance": node["plain_english_summary"],
                    "limitations": node.get("limitations") or "",
                    "node_id": nid,
                    "question_id": node["question_id"],
                    "run_id": None,
                }
            )
        elif node["status"] == "falsified":
            _add_event(
                {
                    "id": f"ev-falsified-{nid}",
                    "timestamp": ts,
                    "category": "hypothesis_shift",
                    "material_change": True,
                    "summary": f"Falsified: {node['title']}",
                    "significance": node.get("interpretation") or node["plain_english_summary"],
                    "limitations": node.get("limitations") or "",
                    "node_id": nid,
                    "question_id": node["question_id"],
                    "run_id": node.get("doe_run_id"),
                }
            )

    # Completed runs from DoE ledger (live runs explicitly track whether they caused material change).
    for run in runs:
        rid = run["run_id"]
        meta = run.get("research_meta") if isinstance(run.get("research_meta"), dict) else {}
        ev_impact = meta.get("evidence_impact")
        is_material = bool(
            meta.get("material_change") is True
            or ev_impact in {"strengthened", "weakened", "falsified"}
        )
        node_ref = node_by_doe_run.get(rid)
        qid = (node_ref or {}).get("question_id") or run.get("question_id") or _infer_question_id(
            run["benchmark"], run["track"]
        )
        score = run.get("primary_score")
        mname = run.get("primary_metric_name") or "score"
        score_str = f"{mname}={score:.4g}" if isinstance(score, (int, float)) else str(score)
        _add_event(
            {
                "id": f"ev-run-{rid}",
                "timestamp": _normalize_timestamp(run.get("recorded_at"), gen_at),
                "category": "run_completed",
                "material_change": is_material,
                "summary": f"Completed {run['benchmark']} ({rid}): {score_str}",
                "significance": run.get("diagnosis") or (node_ref or {}).get("interpretation") or "",
                "limitations": meta.get("limitations") or "",
                "node_id": (node_ref or {}).get("id"),
                "question_id": qid,
                "run_id": rid,
            }
        )

    # Open human decisions as events.
    for dec in human_decisions:
        if dec.get("status") == "open":
            raw_opts = dec.get("options")
            options = [str(o).strip() for o in raw_opts if str(o).strip()] if isinstance(raw_opts, list) else []
            _add_event(
                {
                    "id": f"ev-decision-{dec['id']}",
                    "timestamp": _normalize_timestamp(dec.get("created_at"), gen_at),
                    "category": "human_decision",
                    "material_change": True,
                    "summary": dec["title"],
                    "significance": dec.get("summary") or "",
                    "options": options,
                    "recommended_action": dec.get("recommended_action") or "",
                    "limitations": "",
                    "node_id": None,
                    "question_id": dec.get("question_id"),
                    "run_id": None,
                }
            )

    # Aborted proposals as autonomous_decision events.
    for prop in aborted_proposals:
        pid = prop["proposal_id"]
        _add_event(
            {
                "id": f"ev-abort-{pid}",
                "timestamp": _normalize_timestamp(prop.get("closed_at") or prop.get("started_at"), gen_at),
                "category": "autonomous_decision",
                "material_change": True,
                "summary": f"Aborted {prop['benchmark']} ({pid})",
                "significance": prop.get("abort_reason") or "Aborted before recording.",
                "limitations": "",
                "node_id": None,
                "question_id": prop.get("question_id") or _infer_question_id(prop["benchmark"], prop["track"]),
                "run_id": None,
            }
        )

    change_events.sort(key=lambda e: (e["timestamp"], e["id"]), reverse=True)

    # Compute summary (wall-hours, tokens, completed runs vs material changes).
    total_wall_s = sum(float(r["wall_s"]) for r in runs if isinstance(r.get("wall_s"), (int, float)))
    total_tokens = sum(
        int(r["total_tokens"]) for r in runs if isinstance(r.get("total_tokens"), (int, float))
    )
    # Include session tokens if not already represented by runs.
    session_tokens = sum(int(s.get("usage_totals", {}).get("total_tokens", 0) or 0) for s in sessions)
    if total_tokens == 0 and session_tokens > 0:
        total_tokens = session_tokens

    live_runs = [r for r in runs if r.get("provenance_kind") == "live"]
    hist_runs = [r for r in runs if r.get("provenance_kind") == "historical"]
    material_events = [e for e in change_events if e.get("material_change")]
    run_events = [e for e in change_events if e.get("category") == "run_completed"]
    runs_without_material = sum(1 for e in run_events if not e.get("material_change"))

    # Attach per-question run completion counts explicitly separated from evidence_state.
    for q in questions:
        qid = q["id"]
        q_nodes = [n for n in nodes if n.get("question_id") == qid and n.get("kind") == "experiment"]
        q["completed_experiment_count"] = sum(1 for n in q_nodes if n.get("status") == "completed")
        q["active_experiment_count"] = sum(1 for n in q_nodes if n.get("status") == "running")
        q["total_experiment_count"] = len(q_nodes)

    # Sort collections deterministically.
    nodes.sort(key=lambda n: n["id"])
    edges.sort(key=lambda e: e["id"])
    runs.sort(key=lambda r: (str(r.get("recorded_at") or ""), r["run_id"]))
    active_experiments.sort(key=lambda a: (str(a.get("started_at") or ""), a["id"]))
    human_decisions.sort(key=lambda d: d["id"])

    # Clean internal matching helper before emitting.
    for n in nodes:
        n.pop("proposal_match", None)

    telemetry_raw = _read_json_safe(telemetry_path) if telemetry_path is not None else None
    telemetry = _normalize_telemetry(telemetry_raw, repo_root=root, sanitize_paths=sanitize_paths)

    snapshot: dict[str, Any] = {
        "schema": SNAPSHOT_SCHEMA,
        "generated_at": gen_at,
        "questions": questions,
        "active_experiments": active_experiments,
        "nodes": nodes,
        "edges": edges,
        "runs": runs,
        "aborted_proposals": aborted_proposals,
        "sessions": sessions,
        "human_decisions": human_decisions,
        "parked_benchmarks": parked_benchmarks,
        "change_events": change_events,
        "exceptions": [],
        "compute_summary": {
            "wall_hours": round(total_wall_s / 3600.0, 3),
            "wall_seconds": round(total_wall_s, 1),
            "total_tokens": int(total_tokens),
            "completed_runs": len(runs),
            "live_completed_runs": len(live_runs),
            "historical_completed_runs": len(hist_runs),
            "active_experiments_count": len(active_experiments),
            "material_change_events": len(material_events),
            "runs_without_material_change": runs_without_material,
        },
        "telemetry": telemetry,
        "sources": sources,
    }

    snapshot["exceptions"] = evaluate_exceptions(snapshot, telemetry, now_iso=gen_at)
    snapshot["snapshot_sha256"] = canonical_payload_sha256(snapshot)
    return snapshot


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compile wsp-workbench research observability dashboard snapshot JSON."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root path.")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination path for compiled snapshot JSON (use '-' for stdout).",
    )
    parser.add_argument(
        "--doe-ledger",
        type=Path,
        default=None,
        help="Optional path to read-only experiments.sqlite (v3 or v4).",
    )
    parser.add_argument(
        "--sessions-dir",
        type=Path,
        default=None,
        help="Optional directory to scan recursively for wsp-run-session/v1 session.json files.",
    )
    parser.add_argument(
        "--telemetry-json",
        type=Path,
        default=None,
        help="Optional compute telemetry JSON snapshot to embed.",
    )
    parser.add_argument(
        "--generated-at",
        type=str,
        default=None,
        help="Pin generated_at ISO-8601 UTC timestamp for deterministic output.",
    )
    parser.add_argument(
        "--sanitize-paths",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sanitize absolute host paths and internal endpoint URLs (default: true).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    snapshot = compile_snapshot(
        repo_root=args.repo_root,
        doe_ledger_path=args.doe_ledger,
        sessions_dir=args.sessions_dir,
        telemetry_path=args.telemetry_json,
        generated_at=args.generated_at,
        sanitize_paths=args.sanitize_paths,
    )
    rendered = json.dumps(snapshot, indent=2, sort_keys=True) + "\n"
    if str(args.out) == "-":
        sys.stdout.write(rendered)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
