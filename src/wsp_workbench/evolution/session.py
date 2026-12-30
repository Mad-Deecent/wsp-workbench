"""Stdlib-only durable Run Session ledger and fail-closed checkpoint resume (ADR-0007).

Keep this module strictly standard-library only so core wheel installs can
inspect, lock, validate, and recover Run Sessions without optional extras
(`torch`, `numpy`, `openevolve`, `legion`, `mcp`).
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

SESSION_SCHEMA = "wsp-run-session/v1"
SESSION_LEDGER_FILENAME = "session.json"
SESSION_LOCK_FILENAME = ".session.lock"
SEGMENTS_DIRNAME = "segments"
CHECKPOINTS_DIRNAME = "checkpoints"

TOKEN_SOURCE_PROXY = "proxy"
TOKEN_SOURCE_FALLBACK = "openevolve_log_or_checkpoint"
_VALID_TOKEN_SOURCES = (TOKEN_SOURCE_PROXY, TOKEN_SOURCE_FALLBACK)
_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class SessionError(RuntimeError):
    """Base error for Run Session ledger and resume failures."""


class SessionLockError(SessionError):
    """Raised when another writer already holds the Run Session lock."""


class SessionPathError(SessionError):
    """Raised when a session checkpoint or trace path violates relative/containment rules."""


class SessionDriftError(SessionError):
    """Raised when resolved run inputs do not match the session's `config_sha256`."""


class SessionProvenanceError(SessionError):
    """Raised when strict provenance checks fail (`git_sha`, `dirty`, or missing git metadata)."""


class SessionCheckpointError(SessionError):
    """Raised when an OpenEvolve checkpoint directory is missing, incomplete, or unreadable."""


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_nonneg_int(val: Any) -> bool:
    return type(val) is int and val >= 0


def _fsync_fd(fd: int) -> None:
    os.fsync(fd)


def _fsync_file(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        _fsync_fd(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(str(path), flags)
    try:
        _fsync_fd(fd)
    finally:
        os.close(fd)


def _atomic_replace(src: Path, dst: Path) -> None:
    os.replace(src, dst)


def sha256_file(path: Path | str) -> str:
    """Return lowercase hex SHA-256 of a file's raw bytes."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(payload: dict[str, Any]) -> str:
    """Return lowercase hex SHA-256 over canonical sorted-keys ASCII JSON."""
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class GitProvenance:
    """Best-effort git commit and dirty-tree status for provenance recording/verification."""

    git_sha: str | None
    dirty: bool | None


def git_provenance(repo_dir: Path | str | None = None) -> GitProvenance:
    """Inspect git HEAD SHA and dirty status; returns `(None, None)` when unverifiable."""
    target = Path(repo_dir) if repo_dir is not None else Path.cwd()
    if target.is_file():
        target = target.parent
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(target), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return GitProvenance(git_sha=None, dirty=None)
    if not sha or not re.fullmatch(r"[0-9a-fA-F]{7,64}", sha):
        return GitProvenance(git_sha=None, dirty=None)
    return GitProvenance(git_sha=sha.lower(), dirty=bool(status.strip()))


def _assert_inside_session(session_root: Path, rel_parts: tuple[str, ...]) -> Path:
    cur = session_root
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            target = cur.resolve(strict=False)
            if not target.is_relative_to(session_root):
                raise SessionPathError(
                    f"Symlink escapes session directory {session_root}: {cur} -> {target}"
                )
        elif cur.exists():
            resolved = cur.resolve(strict=False)
            if not resolved.is_relative_to(session_root):
                raise SessionPathError(
                    f"Path resolves outside session directory {session_root}: {cur} -> {resolved}"
                )
    final_resolved = cur.resolve(strict=False)
    if not final_resolved.is_relative_to(session_root) or final_resolved == session_root:
        raise SessionPathError(
            f"Path escapes or equals session directory root {session_root}: {cur}"
        )
    return cur


def validate_relative_session_path(
    session_dir: Path | str,
    rel_path: str,
    *,
    must_exist: bool = False,
    expected_kind: str | None = None,
    label: str = "path",
) -> tuple[str, Path]:
    """Validate that `rel_path` is strictly relative and contained inside `session_dir`.

    Rejects:
    - empty strings, NUL bytes, backslashes, or Windows drive prefixes;
    - absolute paths (even when lexically inside `session_dir`);
    - `..` traversal segments;
    - `.` or root-equivalent paths;
    - symlinks resolving outside `session_dir`;
    - missing or wrong-kind targets when `must_exist=True`.

    Returns `(normalized_posix_rel, absolute_path_under_resolved_session_root)`.
    """
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise SessionPathError(f"Invalid {label}: expected non-empty relative path string.")
    raw = rel_path.strip()
    if "\x00" in raw:
        raise SessionPathError(f"Invalid {label}: NUL byte forbidden in path {raw!r}.")
    if "\\" in raw:
        raise SessionPathError(
            f"Invalid {label}: backslash separators forbidden in path {raw!r}."
        )
    if _WIN_DRIVE_RE.match(raw):
        raise SessionPathError(f"Invalid {label}: drive-qualified path forbidden: {raw!r}.")
    if raw.startswith("/") or os.path.isabs(raw) or PurePosixPath(raw).is_absolute():
        raise SessionPathError(
            f"Invalid {label}: absolute path forbidden (must be relative to session dir): {raw!r}."
        )

    pure = PurePosixPath(raw)
    raw_parts = raw.split("/")
    if any(part == ".." for part in raw_parts) or any(part == ".." for part in pure.parts):
        raise SessionPathError(f"Invalid {label}: '..' traversal forbidden in {raw!r}.")
    clean_parts = tuple(part for part in pure.parts if part not in ("", "."))
    if not clean_parts:
        raise SessionPathError(f"Invalid {label}: path cannot refer to session root: {raw!r}.")

    session_root = Path(session_dir).resolve()
    target = _assert_inside_session(session_root, clean_parts)
    if must_exist:
        if not target.exists():
            raise SessionPathError(f"Missing {label} target inside session dir: {raw!r}.")
        if expected_kind == "dir" and not target.is_dir():
            raise SessionPathError(f"Expected {label} to be a directory: {raw!r}.")
        if expected_kind == "file" and not target.is_file():
            raise SessionPathError(f"Expected {label} to be a file: {raw!r}.")
    return "/".join(clean_parts), target


def _validate_tree_containment(session_root: Path, root_dir: Path) -> None:
    """Reject any symlink inside `root_dir` whose resolved target escapes `session_root`."""
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dp = Path(dirpath)
        for name in (*dirnames, *filenames):
            entry = dp / name
            if entry.is_symlink():
                target = entry.resolve(strict=False)
                if not target.is_relative_to(session_root):
                    raise SessionPathError(
                        f"Symlink inside checkpoint escapes session directory "
                        f"{session_root}: {entry} -> {target}"
                    )


def _read_json_dict(path: Path, *, label: str) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionCheckpointError(f"Corrupt or unreadable {label} ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise SessionCheckpointError(
            f"Invalid {label} ({path}): expected JSON object, got {type(data).__name__}."
        )
    return data


def _validate_token_usage_dict(raw: Any, *, label: str) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise SessionCheckpointError(f"Invalid {label}: expected dict, got {type(raw).__name__}.")
    out: dict[str, int] = {}
    for key in _USAGE_KEYS:
        val = raw.get(key, 0)
        if not _is_nonneg_int(val):
            raise SessionCheckpointError(
                f"Invalid {label}.{key}: expected non-negative int, got {val!r}."
            )
        out[key] = val
    return out


def _is_valid_checkpoint_rel_parts(parts: list[str]) -> bool:
    """Allow `<session>/checkpoints/checkpoint_*` or `<session>/segments/<seg>/checkpoints/checkpoint_*`."""
    if len(parts) == 2:
        return parts[0] == CHECKPOINTS_DIRNAME and parts[1].startswith("checkpoint_")
    if len(parts) == 4:
        return (
            parts[0] == SEGMENTS_DIRNAME
            and bool(parts[1])
            and parts[1] not in (".", "..")
            and parts[2] == CHECKPOINTS_DIRNAME
            and parts[3].startswith("checkpoint_")
        )
    return False


def validate_checkpoint_dir(
    session_dir: Path | str,
    rel_checkpoint_path: str,
) -> tuple[str, Path, dict[str, Any]]:
    """Validate relative checkpoint path, containment, completeness, and parseability.

    Matches OpenEvolve's on-disk layout under either:
    - `<session-dir>/checkpoints/checkpoint_*`, or
    - `<session-dir>/segments/<seg-dir>/checkpoints/checkpoint_*`.

    - `metadata.json` must exist and parse as a JSON object (with valid optional
      `last_iteration` and `token_usage` fields).
    - `programs/` must exist, contain at least one `*.json` file, and every
      `*.json` file inside `programs/` must be readable and parse as a JSON object.
    - If `best_program_info.json` exists, it must parse as a JSON object.
    """
    norm_rel, ckpt_dir = validate_relative_session_path(
        session_dir,
        rel_checkpoint_path,
        must_exist=True,
        expected_kind="dir",
        label="checkpoint_path",
    )
    parts = norm_rel.split("/")
    if not _is_valid_checkpoint_rel_parts(parts):
        raise SessionPathError(
            f"Invalid checkpoint_path {norm_rel!r}: expected "
            f"'{CHECKPOINTS_DIRNAME}/checkpoint_*' or "
            f"'{SEGMENTS_DIRNAME}/<seg>/{CHECKPOINTS_DIRNAME}/checkpoint_*' relative to session dir."
        )

    session_root = Path(session_dir).resolve()
    _validate_tree_containment(session_root, ckpt_dir)

    meta_path = ckpt_dir / "metadata.json"
    if not meta_path.is_file():
        raise SessionCheckpointError(
            f"Incomplete checkpoint {norm_rel!r}: missing metadata.json."
        )
    metadata = _read_json_dict(meta_path, label="checkpoint metadata.json")
    if "last_iteration" not in metadata or not _is_nonneg_int(metadata["last_iteration"]):
        raise SessionCheckpointError(
            f"Incomplete or invalid checkpoint metadata.json last_iteration: "
            f"{metadata.get('last_iteration')!r} (expected non-negative int)."
        )
    if "token_usage" in metadata:
        _validate_token_usage_dict(metadata["token_usage"], label="checkpoint metadata.token_usage")

    programs_dir = ckpt_dir / "programs"
    if not programs_dir.is_dir():
        raise SessionCheckpointError(
            f"Incomplete checkpoint {norm_rel!r}: missing programs/ directory."
        )
    program_files = sorted(programs_dir.glob("*.json"))
    if not program_files:
        raise SessionCheckpointError(
            f"Incomplete checkpoint {norm_rel!r}: programs/ contains no *.json archive files."
        )
    for pf in program_files:
        if not pf.is_file():
            raise SessionCheckpointError(
                f"Incomplete checkpoint {norm_rel!r}: program archive entry is not a file: {pf.name}."
            )
        _read_json_dict(pf, label=f"checkpoint program {pf.name}")

    best_info = ckpt_dir / "best_program_info.json"
    if best_info.exists():
        if not best_info.is_file():
            raise SessionCheckpointError(
                f"Incomplete checkpoint {norm_rel!r}: best_program_info.json is not a regular file."
            )
        _read_json_dict(best_info, label="checkpoint best_program_info.json")

    return norm_rel, ckpt_dir, metadata


def fsync_checkpoint_dir(session_dir: Path | str, rel_checkpoint_path: str) -> tuple[str, Path, dict[str, Any]]:
    """Validate checkpoint completeness and fsync all files, subdirs, and `checkpoints/` parent."""
    norm_rel, ckpt_dir, metadata = validate_checkpoint_dir(session_dir, rel_checkpoint_path)

    # Fsync regular files and subdirectories bottom-up before parent directory entries.
    for dirpath, _dirnames, filenames in os.walk(ckpt_dir, topdown=False, followlinks=False):
        dp = Path(dirpath)
        for fname in filenames:
            fpath = dp / fname
            if fpath.is_symlink():
                continue
            _fsync_file(fpath)
        _fsync_dir(dp)

    # Ensure the parent `checkpoints/` directory entry (and enclosing segment dir if any) is durable.
    _fsync_dir(ckpt_dir.parent)
    session_root = Path(session_dir).resolve()
    if ckpt_dir.parent.parent != session_root:
        _fsync_dir(ckpt_dir.parent.parent)
    return norm_rel, ckpt_dir, metadata


def extract_checkpoint_usage(metadata: dict[str, Any] | None) -> dict[str, int]:
    """Return normalized `{prompt_tokens, completion_tokens, total_tokens}` from checkpoint metadata."""
    if not metadata:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    raw = metadata.get("token_usage") or metadata.get("total_token_usage") or {}
    if not isinstance(raw, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    p = int(raw.get("prompt_tokens", 0) or 0)
    c = int(raw.get("completion_tokens", 0) or 0)
    t = int(raw.get("total_tokens", p + c) or (p + c))
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}


def compute_segment_usage_delta(
    *,
    reported_totals: dict[str, int],
    token_source: str,
    baseline_checkpoint_totals: dict[str, int] | None = None,
) -> dict[str, int]:
    """Compute a segment's non-double-counted usage delta.

    - Proxy-authoritative segments (`token_source == "proxy"`) run against a fresh
      `HostLLMProxy` starting at zero, so `reported_totals` is already the delta.
    - Log/checkpoint fallback segments (`token_source == "openevolve_log_or_checkpoint"`)
      are cumulative across restored checkpoints in OpenEvolve, so we subtract
      `baseline_checkpoint_totals` captured before resume.
    """
    if token_source not in _VALID_TOKEN_SOURCES:
        raise ValueError(f"Unsupported token_source {token_source!r}; expected {_VALID_TOKEN_SOURCES}.")
    cur = {k: int(reported_totals.get(k, 0) or 0) for k in _USAGE_KEYS}
    if any(v < 0 for v in cur.values()):
        raise ValueError(f"Segment reported_totals must be non-negative, got {cur}.")
    if token_source == TOKEN_SOURCE_PROXY:
        return cur

    base = {k: int((baseline_checkpoint_totals or {}).get(k, 0) or 0) for k in _USAGE_KEYS}
    delta: dict[str, int] = {}
    for k in _USAGE_KEYS:
        diff = cur[k] - base[k]
        if diff < 0:
            raise ValueError(
                f"Non-monotonic cumulative {k} on fallback segment: "
                f"reported={cur[k]} < checkpoint_baseline={base[k]}."
            )
        delta[k] = diff
    return delta


def sum_segment_usage_deltas(segments: list[dict[str, Any]]) -> dict[str, int]:
    """Sum committed per-segment usage deltas into cumulative Run Session totals."""
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for seg in segments:
        delta = seg.get("usage_delta") or {}
        for k in _USAGE_KEYS:
            totals[k] += int(delta.get(k, 0) or 0)
    return totals


def sum_segment_budget_spent(segments: list[dict[str, Any]]) -> int:
    """Sum conservative per-segment budget debits (including estimated proxy usage)."""
    total = 0
    for seg in segments:
        raw = seg.get("budget_spent_tokens")
        if raw is None:
            raw = (seg.get("usage_delta") or {}).get("total_tokens", 0)
        total += int(raw or 0)
    return total


def _verify_provenance(
    *,
    recorded_git_sha: str | None,
    recorded_dirty: bool | None,
    current: GitProvenance,
    strict: bool,
    segments: list[dict[str, Any]] | None = None,
) -> None:
    if not strict:
        return
    if not recorded_git_sha or not isinstance(recorded_dirty, bool):
        raise SessionProvenanceError(
            "Strict resume requires verifiable recorded git provenance "
            f"(got git_sha={recorded_git_sha!r}, dirty={recorded_dirty!r})."
        )
    if not current.git_sha or not isinstance(current.dirty, bool):
        raise SessionProvenanceError(
            "Strict resume requires verifiable current git provenance "
            f"(got git_sha={current.git_sha!r}, dirty={current.dirty!r})."
        )
    if recorded_dirty or current.dirty:
        raise SessionProvenanceError(
            "Strict resume rejects dirty git trees "
            f"(recorded_dirty={recorded_dirty!r}, current_dirty={current.dirty!r})."
        )
    if recorded_git_sha.lower() != current.git_sha.lower():
        raise SessionProvenanceError(
            "Strict resume git_sha mismatch: "
            f"session={recorded_git_sha!r} != current={current.git_sha!r}."
        )
    for seg in segments or ():
        idx = seg.get("segment_index")
        seg_sha = seg.get("git_sha")
        seg_dirty = seg.get("dirty")
        if not isinstance(seg_sha, str) or not seg_sha.strip() or not isinstance(seg_dirty, bool):
            raise SessionProvenanceError(
                f"Strict resume requires verifiable git provenance on segment[{idx}] "
                f"(got git_sha={seg_sha!r}, dirty={seg_dirty!r})."
            )
        if seg_dirty:
            raise SessionProvenanceError(
                f"Strict resume rejects dirty git provenance on committed segment[{idx}] "
                f"(git_sha={seg_sha!r}, dirty=True)."
            )
        if seg_sha.lower() != current.git_sha.lower():
            raise SessionProvenanceError(
                f"Strict resume git_sha mismatch on committed segment[{idx}]: "
                f"segment={seg_sha!r} != current={current.git_sha!r}."
            )


def _validate_ledger_dict(session_dir: Path, doc: dict[str, Any]) -> dict[str, Any]:
    """Validate structure, path containment, and checkpoint integrity of a loaded ledger."""
    if not isinstance(doc, dict):
        raise SessionError(f"Session ledger must be a JSON object, got {type(doc).__name__}.")
    if doc.get("schema") != SESSION_SCHEMA:
        raise SessionError(
            f"Unsupported session schema {doc.get('schema')!r}; expected {SESSION_SCHEMA!r}."
        )
    session_id = doc.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise SessionError(f"Invalid session_id: {session_id!r}.")
    config_sha = doc.get("config_sha256")
    if not isinstance(config_sha, str) or not _HEX64_RE.fullmatch(config_sha):
        raise SessionError(f"Invalid config_sha256: {config_sha!r}.")

    git_sha = doc.get("git_sha")
    if git_sha is not None and (not isinstance(git_sha, str) or not git_sha.strip()):
        raise SessionError(f"Invalid git_sha: {git_sha!r}.")
    dirty = doc.get("dirty")
    if dirty is not None and type(dirty) is not bool:
        raise SessionError(f"Invalid dirty flag: {dirty!r}.")

    iters = doc.get("iterations_completed")
    if not _is_nonneg_int(iters):
        raise SessionError(f"Invalid iterations_completed: {iters!r}.")

    ckpt_rel = doc.get("checkpoint_path")
    if ckpt_rel is not None:
        if not isinstance(ckpt_rel, str):
            raise SessionPathError(f"Invalid checkpoint_path type: {type(ckpt_rel).__name__}.")
        norm_ckpt, _ckpt_dir, _meta = validate_checkpoint_dir(session_dir, ckpt_rel)
        doc["checkpoint_path"] = norm_ckpt

    segments = doc.get("segments")
    if not isinstance(segments, list):
        raise SessionError(f"Invalid segments list: expected list, got {type(segments).__name__}.")
    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            raise SessionError(f"Invalid segment[{idx}]: expected object.")
        if not isinstance(seg.get("run_id"), str) or not seg["run_id"].strip():
            raise SessionError(f"Invalid segment[{idx}].run_id: {seg.get('run_id')!r}.")
        if seg.get("segment_index") != idx:
            raise SessionError(
                f"Invalid segment[{idx}].segment_index: expected {idx}, got {seg.get('segment_index')!r}."
            )
        token_source = seg.get("token_source")
        if token_source not in _VALID_TOKEN_SOURCES:
            raise SessionError(
                f"Invalid segment[{idx}].token_source: {token_source!r}."
            )
        seg["usage_delta"] = _validate_token_usage_dict(
            seg.get("usage_delta"), label=f"segment[{idx}].usage_delta"
        )
        if "budget_spent_tokens" in seg and not _is_nonneg_int(seg["budget_spent_tokens"]):
            raise SessionError(
                f"Invalid segment[{idx}].budget_spent_tokens: {seg['budget_spent_tokens']!r}."
            )
        if "budget_estimated" in seg and type(seg["budget_estimated"]) is not bool:
            raise SessionError(
                f"Invalid segment[{idx}].budget_estimated: {seg['budget_estimated']!r}."
            )
        trace_dir = seg.get("trace_dir")
        if not isinstance(trace_dir, str):
            raise SessionPathError(f"Invalid segment[{idx}].trace_dir type.")
        norm_trace_dir, _ = validate_relative_session_path(
            session_dir,
            trace_dir,
            must_exist=False,
            label=f"segment[{idx}].trace_dir",
        )
        seg["trace_dir"] = norm_trace_dir

        events_jsonl = seg.get("events_jsonl")
        if not isinstance(events_jsonl, str):
            raise SessionPathError(f"Invalid segment[{idx}].events_jsonl type.")
        norm_events, _ = validate_relative_session_path(
            session_dir,
            events_jsonl,
            must_exist=False,
            label=f"segment[{idx}].events_jsonl",
        )
        seg["events_jsonl"] = norm_events

        seg_ckpt = seg.get("checkpoint_path")
        if seg_ckpt is not None:
            if not isinstance(seg_ckpt, str):
                raise SessionPathError(f"Invalid segment[{idx}].checkpoint_path type.")
            norm_seg_ckpt, _, _ = validate_checkpoint_dir(session_dir, seg_ckpt)
            seg["checkpoint_path"] = norm_seg_ckpt

    return doc


def write_ledger_atomic(session_dir: Path | str, payload: dict[str, Any]) -> Path:
    """Atomically write `session.json` via temp file + flush + fsync + replace + parent dir fsync."""
    root = Path(session_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    ledger_path = root / SESSION_LEDGER_FILENAME
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{SESSION_LEDGER_FILENAME}.",
        suffix=".tmp",
        dir=str(root),
    )
    tmp_path = Path(tmp_name)
    replaced = False
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            _fsync_fd(fh.fileno())
        _atomic_replace(tmp_path, ledger_path)
        replaced = True
        _fsync_dir(root)
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
    return ledger_path


def find_latest_checkpoint_rel(
    session_dir: Path | str,
    *,
    within_rel: str | None = None,
) -> str | None:
    """Return relative `checkpoints/checkpoint_*` (optionally scoped under `within_rel`) with highest numeric iteration."""
    root = Path(session_dir).resolve()
    if within_rel is not None:
        norm_base, base_dir = validate_relative_session_path(
            root, within_rel, must_exist=True, expected_kind="dir", label="within_rel"
        )
        ckpt_root = base_dir / CHECKPOINTS_DIRNAME
        prefix = f"{norm_base}/{CHECKPOINTS_DIRNAME}"
    else:
        ckpt_root = root / CHECKPOINTS_DIRNAME
        prefix = CHECKPOINTS_DIRNAME
    if not ckpt_root.is_dir():
        return None
    candidates = [p for p in ckpt_root.glob("checkpoint_*") if p.is_dir() or p.is_symlink()]
    if not candidates:
        return None

    def _sort_key(path: Path) -> tuple[int, str]:
        suffix = path.name.rsplit("_", 1)[-1]
        return (int(suffix), path.name) if suffix.isdigit() else (-1, path.name)

    latest = max(candidates, key=_sort_key)
    return f"{prefix}/{latest.name}"


class SessionLock:
    """Non-blocking single-writer `fcntl.flock` lock scoped to `<session-dir>`."""

    def __init__(self, session_dir: Path | str) -> None:
        self.session_dir = Path(session_dir).resolve()
        self.lock_path = self.session_dir / SESSION_LOCK_FILENAME
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        self.session_dir.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(str(self.lock_path), flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise SessionLockError(
                f"Run session {self.session_dir} is already locked by another active writer."
            ) from exc
        except OSError:
            os.close(fd)
            raise
        self._fd = fd

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> "SessionLock":
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


@dataclass(frozen=True)
class SegmentTracePaths:
    """Isolated relative and resolved trace paths allocated for one execution segment."""

    segment_index: int
    run_id: str
    trace_dir_rel: str
    events_jsonl_rel: str
    trace_dir: Path
    events_jsonl: Path


class RunSession:
    """Durable Run Session ledger (`session.json`) supporting fail-closed checkpoint resume."""

    def __init__(self, session_dir: Path | str, state: dict[str, Any]) -> None:
        self.session_dir = Path(session_dir).resolve()
        self.ledger_path = self.session_dir / SESSION_LEDGER_FILENAME
        self._state = state
        self._lock = SessionLock(self.session_dir)

    @property
    def session_id(self) -> str:
        return str(self._state["session_id"])

    @property
    def config_sha256(self) -> str:
        return str(self._state["config_sha256"])

    @property
    def git_sha(self) -> str | None:
        return self._state.get("git_sha")

    @property
    def dirty(self) -> bool | None:
        return self._state.get("dirty")

    @property
    def iterations_completed(self) -> int:
        return int(self._state["iterations_completed"])

    @property
    def checkpoint_path(self) -> str | None:
        return self._state.get("checkpoint_path")

    @property
    def current_run_id(self) -> str | None:
        return self._state.get("current_run_id")

    @property
    def segments(self) -> list[dict[str, Any]]:
        return [dict(seg) for seg in self._state["segments"]]

    @property
    def usage_totals(self) -> dict[str, int]:
        return sum_segment_usage_deltas(self._state["segments"])

    @property
    def budget_spent_tokens(self) -> int:
        return sum_segment_budget_spent(self._state["segments"])

    @property
    def next_segment_index(self) -> int:
        return len(self._state["segments"])

    def to_dict(self) -> dict[str, Any]:
        out = dict(self._state)
        out["segments"] = [dict(s) for s in self._state["segments"]]
        out["usage_totals"] = self.usage_totals
        out["budget_spent_tokens"] = self.budget_spent_tokens
        return out

    def lock(self) -> SessionLock:
        """Return the single-writer advisory lock context manager for this session."""
        return self._lock

    @classmethod
    def load(cls, session_dir: Path | str) -> "RunSession":
        """Load and validate an existing `session.json` ledger without mutating it."""
        root = Path(session_dir).resolve()
        ledger_path = root / SESSION_LEDGER_FILENAME
        if not ledger_path.is_file():
            raise SessionError(f"Run session ledger not found: {ledger_path}")
        try:
            raw = json.loads(ledger_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SessionError(f"Run session ledger unreadable or corrupt ({ledger_path}): {exc}") from exc
        validated = _validate_ledger_dict(root, raw)
        return cls(root, validated)

    @classmethod
    def create(
        cls,
        session_dir: Path | str,
        *,
        config_sha256: str,
        git_sha: str | None,
        dirty: bool | None,
        session_id: str | None = None,
        resolved_inputs: dict[str, Any] | None = None,
    ) -> "RunSession":
        """Create and atomically persist a new `session.json` ledger (caller should hold lock or call `open_or_create`)."""
        if not _HEX64_RE.fullmatch(config_sha256):
            raise ValueError(f"config_sha256 must be 64 lowercase hex chars, got {config_sha256!r}.")
        root = Path(session_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        now = _utc_now_iso()
        state: dict[str, Any] = {
            "schema": SESSION_SCHEMA,
            "session_id": (session_id or uuid.uuid4().hex),
            "created_at": now,
            "updated_at": now,
            "current_run_id": None,
            "git_sha": git_sha.lower() if isinstance(git_sha, str) and git_sha.strip() else None,
            "dirty": bool(dirty) if isinstance(dirty, bool) else None,
            "config_sha256": config_sha256,
            "iterations_completed": 0,
            "checkpoint_path": None,
            "usage_totals": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "budget_spent_tokens": 0,
            "segments": [],
        }
        if resolved_inputs is not None:
            state["resolved_inputs"] = resolved_inputs
        write_ledger_atomic(root, state)
        return cls(root, state)

    @classmethod
    def open_for_resume(
        cls,
        session_dir: Path | str,
        *,
        config_sha256: str,
        current_git: GitProvenance,
        strict: bool = False,
        require_checkpoint: bool = True,
    ) -> "RunSession":
        """Open an existing session for resume with fail-closed drift and provenance checks."""
        session = cls.load(session_dir)
        if session.config_sha256 != config_sha256:
            raise SessionDriftError(
                f"Config drift detected for session {session.session_dir}: "
                f"session={session.config_sha256} != current={config_sha256}."
            )
        _verify_provenance(
            recorded_git_sha=session.git_sha,
            recorded_dirty=session.dirty,
            current=current_git,
            strict=strict,
            segments=session._state["segments"],
        )
        if require_checkpoint and session.checkpoint_path is None:
            raise SessionCheckpointError(
                f"Run session {session.session_dir} has no committed checkpoint_path to resume from."
            )
        return session

    def resolved_checkpoint_path(self) -> Path | None:
        """Return validated absolute path to the currently committed checkpoint directory."""
        if self.checkpoint_path is None:
            return None
        _norm, ckpt_dir, _meta = validate_checkpoint_dir(self.session_dir, self.checkpoint_path)
        return ckpt_dir

    def baseline_checkpoint_usage(self) -> dict[str, int]:
        """Return `{prompt_tokens, completion_tokens, total_tokens}` from the committed checkpoint."""
        if self.checkpoint_path is None:
            return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        _norm, _ckpt_dir, meta = validate_checkpoint_dir(self.session_dir, self.checkpoint_path)
        return extract_checkpoint_usage(meta)

    def allocate_segment_trace(self, run_id: str) -> SegmentTracePaths:
        """Create a fresh, isolated per-segment trace directory inside `<session-dir>/segments/`."""
        clean_run_id = run_id.strip()
        if not clean_run_id or "/" in clean_run_id or "\\" in clean_run_id or ".." in clean_run_id:
            raise ValueError(f"Invalid run_id for segment trace directory: {run_id!r}.")
        idx = self.next_segment_index
        seg_dir_rel = f"{SEGMENTS_DIRNAME}/seg-{idx:04d}-{clean_run_id}"
        events_rel = f"{seg_dir_rel}/events.jsonl"
        norm_dir_rel, abs_dir = validate_relative_session_path(
            self.session_dir, seg_dir_rel, must_exist=False, label="trace_dir"
        )
        norm_events_rel, abs_events = validate_relative_session_path(
            self.session_dir, events_rel, must_exist=False, label="events_jsonl"
        )
        prior_events = {seg["events_jsonl"] for seg in self._state["segments"]}
        if norm_events_rel in prior_events or abs_events.exists():
            raise SessionPathError(
                f"Refusing to reuse or truncate existing trace file: {norm_events_rel!r}."
            )
        abs_dir.mkdir(parents=True, exist_ok=False)
        _fsync_dir(abs_dir.parent)
        return SegmentTracePaths(
            segment_index=idx,
            run_id=clean_run_id,
            trace_dir_rel=norm_dir_rel,
            events_jsonl_rel=norm_events_rel,
            trace_dir=abs_dir,
            events_jsonl=abs_events,
        )

    def commit_segment(
        self,
        *,
        run_id: str,
        trace: SegmentTracePaths,
        iterations_delta: int,
        checkpoint_path: str | None,
        token_source: str,
        usage_delta: dict[str, int],
        budget_spent_tokens: int | None = None,
        budget_estimated: bool = False,
        raw_openevolve_totals: dict[str, int] | None = None,
        git_sha: str | None = None,
        dirty: bool | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        status: str = "completed",
        proxy_complete: bool = False,
    ) -> dict[str, Any]:
        """Durably validate/fsync checkpoint (if given) and atomically commit one segment.

        Publication order (ADR-0007):
        1. Validate checkpoint completeness & parseability, and fsync all checkpoint
           files, subdirectories, and the parent `checkpoints/` directory entry.
           Any failure leaves `self._state` and `session.json` completely untouched.
        2. Build the complete next ledger snapshot (`iterations_completed`,
           `checkpoint_path`, new segment record with `usage_delta`, and summed
           `usage_totals`) and publish it in one atomic write:
           same-dir temp file + flush + fsync + `os.replace` + parent-dir fsync.
        """
        if not _is_nonneg_int(iterations_delta):
            raise ValueError(f"iterations_delta must be non-negative int, got {iterations_delta!r}.")
        norm_delta = _validate_token_usage_dict(usage_delta, label="usage_delta")
        eff_budget_spent = (
            norm_delta["total_tokens"]
            if budget_spent_tokens is None
            else budget_spent_tokens
        )
        if not _is_nonneg_int(eff_budget_spent):
            raise ValueError(
                f"budget_spent_tokens must be non-negative int, got {eff_budget_spent!r}."
            )
        if token_source not in _VALID_TOKEN_SOURCES:
            raise ValueError(f"Unsupported token_source {token_source!r}.")

        norm_trace_dir, _ = validate_relative_session_path(
            self.session_dir, trace.trace_dir_rel, must_exist=True, expected_kind="dir", label="trace_dir"
        )
        norm_events_rel, _ = validate_relative_session_path(
            self.session_dir, trace.events_jsonl_rel, must_exist=False, label="events_jsonl"
        )
        if norm_events_rel in {seg["events_jsonl"] for seg in self._state["segments"]}:
            raise SessionPathError(
                f"Segment events_jsonl collides with prior segment: {norm_events_rel!r}."
            )

        # Step 1: Validate & durably fsync checkpoint BEFORE touching ledger.
        norm_ckpt: str | None = None
        ckpt_meta: dict[str, Any] | None = None
        if checkpoint_path is not None:
            norm_ckpt, _ckpt_dir, ckpt_meta = fsync_checkpoint_dir(self.session_dir, checkpoint_path)

        # Step 2: Advance `iterations_completed` ONLY to the committed checkpoint's
        # recoverable `last_iteration`, never past what can actually be restored.
        next_segments = list(self._state["segments"])
        seg_index = len(next_segments)
        prev_iters = int(self._state["iterations_completed"])
        if norm_ckpt is not None:
            assert ckpt_meta is not None
            if "last_iteration" not in ckpt_meta or not _is_nonneg_int(ckpt_meta["last_iteration"]):
                raise SessionCheckpointError(
                    f"Checkpoint {norm_ckpt!r} missing valid non-negative int last_iteration."
                )
            ckpt_last_iter = int(ckpt_meta["last_iteration"])
            if ckpt_last_iter < prev_iters:
                raise SessionCheckpointError(
                    f"Checkpoint {norm_ckpt!r} regresses last_iteration ({ckpt_last_iter}) "
                    f"below committed iterations_completed ({prev_iters})."
                )
            next_iters = ckpt_last_iter
        else:
            next_iters = prev_iters
        committed_iters_delta = next_iters - prev_iters
        now = _utc_now_iso()
        seg_record: dict[str, Any] = {
            "segment_index": seg_index,
            "run_id": run_id,
            "started_at": started_at or now,
            "finished_at": finished_at or now,
            "status": status,
            "iterations_start": prev_iters,
            "iterations_completed": next_iters,
            "iterations_delta": committed_iters_delta,
            "reported_iterations": iterations_delta,
            "checkpoint_path": norm_ckpt,
            "trace_dir": norm_trace_dir,
            "events_jsonl": norm_events_rel,
            "git_sha": git_sha.lower() if isinstance(git_sha, str) and git_sha.strip() else None,
            "dirty": bool(dirty) if isinstance(dirty, bool) else None,
            "token_source": token_source,
            "proxy_complete": bool(proxy_complete),
            "usage_delta": norm_delta,
            "budget_spent_tokens": eff_budget_spent,
            "budget_estimated": bool(budget_estimated),
        }
        if raw_openevolve_totals is not None:
            seg_record["raw_openevolve_totals"] = _validate_token_usage_dict(
                raw_openevolve_totals, label="raw_openevolve_totals"
            )
        next_segments.append(seg_record)

        next_ckpt = norm_ckpt if norm_ckpt is not None else self._state.get("checkpoint_path")
        next_state = dict(self._state)
        next_state.update(
            {
                "updated_at": now,
                "current_run_id": run_id,
                "iterations_completed": next_iters,
                "checkpoint_path": next_ckpt,
                "segments": next_segments,
                "usage_totals": sum_segment_usage_deltas(next_segments),
                "budget_spent_tokens": sum_segment_budget_spent(next_segments),
            }
        )
        write_ledger_atomic(self.session_dir, next_state)
        self._state = next_state
        return seg_record


__all__ = [
    "CHECKPOINTS_DIRNAME",
    "SEGMENTS_DIRNAME",
    "SESSION_LEDGER_FILENAME",
    "SESSION_LOCK_FILENAME",
    "SESSION_SCHEMA",
    "TOKEN_SOURCE_FALLBACK",
    "TOKEN_SOURCE_PROXY",
    "GitProvenance",
    "RunSession",
    "SegmentTracePaths",
    "SessionCheckpointError",
    "SessionDriftError",
    "SessionError",
    "SessionLock",
    "SessionLockError",
    "SessionPathError",
    "SessionProvenanceError",
    "canonical_json_sha256",
    "compute_segment_usage_delta",
    "extract_checkpoint_usage",
    "find_latest_checkpoint_rel",
    "fsync_checkpoint_dir",
    "git_provenance",
    "sha256_file",
    "sum_segment_budget_spent",
    "sum_segment_usage_deltas",
    "validate_checkpoint_dir",
    "validate_relative_session_path",
    "write_ledger_atomic",
]
