"""Official AtCoder Heuristic Contest (AHC) CPU-only scorers and isolated evaluator for Test E.

Covers:
- ``ahc044`` (Cleaning Up, 2025-03-16, ALE-Bench — calibration only)
- ``ahc071`` (Brick Cover, 2026-09-13, AHC-derived)
- ``ahc073`` (Circles of Inversion, 2026-10-17, AHC-derived; reserved confirmation task)

All scoring rules are audited 1:1 against each contest's official Rust ``tools/src/lib.rs``
from AtCoder's published tool archives, using strict Rust-compatible ASCII token parsing
(rejecting Python-only numeric syntax such as ``0_0``, leading ``+``, non-ASCII digits, and
integer overflows). Official test inputs (``tools/in/0000.txt`` .. ``0099.txt``) are fetched
from AtCoder, SHA-256-verified, and split into frozen ``public`` (0..9), ``held_out``
(10..39), and reserved ``confirmation`` (40..99) seed lists.

Isolation model:
- Every seed case runs inside its own fresh temporary working directory (created and removed
  per case) against a read-only ``solve.py`` directory, preventing cross-seed file leakage.
- Each candidate runs in a new POSIX session (``start_new_session=True``) with resource limits
  (``RLIMIT_CPU``, ``RLIMIT_AS``, ``RLIMIT_FSIZE``, ``RLIMIT_NOFILE``, ``RLIMIT_CORE=0``),
  stripped environment, bounded stdout/stderr pipe caps (fail-closed on overflow), and full
  process-group termination (``os.killpg(..., SIGKILL)``) on timeout, overflow, or error.
- Subprocess guards alone do not create Linux mount/network namespaces. For untrusted live
  candidate execution, layer an OS/container sandbox via ``sandbox_cmd`` (e.g. Docker or a
  gVisor-isolated container with ``--network=none``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PUBLIC_SEEDS: tuple[int, ...] = tuple(range(0, 10))
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(10, 40))
CONFIRMATION_SEEDS: tuple[int, ...] = tuple(range(40, 100))

DEFAULT_MAX_STDOUT_BYTES = 4 * 1024 * 1024  # 4 MiB
DEFAULT_MAX_STDERR_BYTES = 256 * 1024  # 256 KiB
DEFAULT_RLIMIT_AS_BYTES = 1024 * 1024 * 1024  # 1 GiB
DEFAULT_RLIMIT_FSIZE_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_RLIMIT_NOFILE = 64

_ASCII_UINT_RE = re.compile(r"^[0-9]+$")
_U64_MAX = (1 << 64) - 1
_I32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    title: str
    contest_date: str
    contamination_class: str
    task_url: str
    tool_zip_url: str
    tool_zip_sha256: str
    expected_catalog_sha256: str
    default_timeout_s: float
    problem_statement: str


_AHC044_STATEMENT = """\
Task: AtCoder Heuristic Contest 044 — A: Cleaning Up

There are N = 100 employees numbered 0 to N-1. For each employee i, output two integers
a_i and b_i (0 <= a_i, b_i <= N-1; a_i and b_i may be equal).

Simulation over L = 500,000 weeks:
- Week 1: employee 0 cleans.
- After employee x cleans, let t be the total number of weeks x has cleaned so far (including
  this week). Next week's cleaner is a_x if t is odd, else b_x.

Let t_i be the total number of weeks employee i cleans over the L weeks, and T_i be the given
target count (0 <= T_i <= 10,000, sum(T_i) = L).

Scoring:
- Error E = sum_{i=0}^{N-1} |t_i - T_i|.
- Score = 1,000,000 - E = 2*L - E (higher is better; maximum is 1,000,000).
- Invalid output or timeout on any test case scores 0.

Input (stdin):
Line 1: N L
Line 2: T_0 T_1 ... T_{N-1}

Output (stdout):
N lines, the i-th line containing two integers: a_i b_i
"""

_AHC071_STATEMENT = """\
Task: AtCoder Heuristic Contest 071 — A: Brick Cover

There is a wall of width W = 60 and height H = 40. Cell (0, 0) is bottom-left; (x, y) is x
cells right and y cells up (0 <= x < W, 0 <= y < H). There is a floor below y = 0.
K = 120 distinct cells (a_j, b_j) contain holes.

You place bricks of height 1 and width l in {1, 3, 5, 7, 9} with costs c_1, c_3, c_5, c_7, c_9
(c_1 = 5; 2*l - 1 <= c_l <= 2*l + 4). A brick at bottom-left (x, y) of width l covers cells
(x, y), ..., (x + l - 1, y).

Constraints:
1. Every brick fits in the wall: 0 <= x, x + l <= W, 0 <= y < H.
2. No two bricks cover the same cell.
3. Central support: for every brick with y > 0, cell (x + (l - 1)//2, y - 1) must be covered
   by another brick.
4. Every hole (a_j, b_j) must be covered by a brick.

Scoring:
- Cost C = sum of c_{l_i} over all placed bricks.
- Score = max(0, W * H * c_1 - C + 1) = max(0, 12000 - C + 1) (higher is better).
- Invalid output or timeout on any test case scores 0.

Input (stdin):
Line 1: W H K
Line 2: c_1 c_3 c_5 c_7 c_9
Next K lines: a_j b_j

Output (stdout):
Line 1: M (0 <= M <= W*H)
Next M lines: x_i y_i l_i
(If multiple complete solutions are output, only the last one is scored.)
"""

_AHC073_STATEMENT = """\
Task: AtCoder Heuristic Contest 073 — A: Circles of Inversion

On an N x N grid (N = 128; (0, 0) is top-left, (i, j) is row i down, col j right), start at
s = (s_i, s_j) and visit M = 150 distinct destinations g_0, ..., g_{M-1} in strict order.

First place K = 3 magic circles at integer cells (a_k, b_k) (0 <= a_k, b_k < N). Multiple
circles or the player may share a cell.

Then output A <= T operations (T is the walk-only Manhattan tour length):
- Walk: U (i-1, j), D (i+1, j), L (i, j-1), or R (i, j+1). Must stay inside [0, N)^2.
- Teleport: "J a b" where a magic circle currently exists at (a, b). Moves from current (i, j)
  to (2*a - i, 2*b - j) (must stay inside [0, N)^2), removes one magic circle from (a, b),
  and places a new magic circle at the departure cell (i, j).

Immediately after each operation, if current position equals g_V (the next unvisited goal),
V increments by 1.

Scoring:
- If V == M: Score = M + T - A + 1 (higher is better).
- If V < M:  Score = V + 1.
- Invalid output, > T operations, missing magic circle, out-of-bounds move, or timeout scores 0.

Input (stdin):
Line 1: N M K T
Line 2: s_i s_j
Next M lines: g_{r,i} g_{r,j}

Output (stdout):
First K lines: a_k b_k
Following A lines (0 <= A <= T): U, D, L, R, or "J a b"
"""

TASKS: dict[str, TaskSpec] = {
    "ahc044": TaskSpec(
        task_id="ahc044",
        title="Cleaning Up",
        contest_date="2025-03-16",
        contamination_class="calibration_only_ale_bench",
        task_url="https://atcoder.jp/contests/ahc044/tasks/ahc044_a",
        tool_zip_url="https://img.atcoder.jp/ahc044/PnJFT8lu.zip",
        tool_zip_sha256="1d63fb96b1b76ebb383fdc083cff4e9b1864a58dcd580d44e16928fbc9a5962d",
        expected_catalog_sha256="7ff27c436a4e902ab2d185c203659d49f693318e7f4f49ed034d25eec25b6e97",
        default_timeout_s=2.0,
        problem_statement=_AHC044_STATEMENT,
    ),
    "ahc071": TaskSpec(
        task_id="ahc071",
        title="Brick Cover",
        contest_date="2026-09-13",
        contamination_class="ahc_derived_post_cutoff",
        task_url="https://atcoder.jp/contests/ahc071/tasks/ahc071_a",
        tool_zip_url="https://img.atcoder.jp/ahc071/Wfu7FwbO.zip",
        tool_zip_sha256="0fa200cf130466de2614753983d521ab09721ed415cb78c8490a2de3d475a6bf",
        expected_catalog_sha256="b5ae5b3efe36370570dfbf193053b0a62651e7bc9b3a6f1eeb5ceeeeceaac1f6",
        default_timeout_s=2.0,
        problem_statement=_AHC071_STATEMENT,
    ),
    "ahc073": TaskSpec(
        task_id="ahc073",
        title="Circles of Inversion",
        contest_date="2026-10-17",
        contamination_class="ahc_derived_post_cutoff",
        task_url="https://atcoder.jp/contests/ahc073/tasks/ahc073_a",
        tool_zip_url="https://img.atcoder.jp/ahc073/A21qfZSs.zip",
        tool_zip_sha256="648e1d0f4ea79ad596244c62160fa29be4c8f764b9a3888aa5ce7d1000146590",
        expected_catalog_sha256="76687bc9ac8138b37682870ee176b155cfedeb2408c1a2412fb27ec43ca1ccc7",
        default_timeout_s=2.0,
        problem_statement=_AHC073_STATEMENT,
    ),
}


def get_task_spec(task_id: str) -> TaskSpec:
    if task_id not in TASKS:
        raise ValueError(f"Unknown task_id {task_id!r}; expected one of {sorted(TASKS)}")
    return TASKS[task_id]


def scorer_source_sha256() -> str:
    """Return SHA-256 of this ``scorers.py`` module for fail-closed resume/provenance pinning."""
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def compute_catalog_sha256(
    task_id: str,
    inputs_by_seed: dict[int, bytes],
    *,
    public_seeds: tuple[int, ...] = PUBLIC_SEEDS,
    held_out_seeds: tuple[int, ...] = HELD_OUT_SEEDS,
) -> str:
    """Compute immutable SHA-256 over task spec, seed splits, and exact input bytes."""
    spec = get_task_spec(task_id)
    h = hashlib.sha256()
    h.update(
        json.dumps(
            {
                "task_id": task_id,
                "official_zip_sha256": spec.tool_zip_sha256,
                "public_seeds": list(public_seeds),
                "held_out_seeds": list(held_out_seeds),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    for seed in (*public_seeds, *held_out_seeds):
        if seed not in inputs_by_seed:
            raise FileNotFoundError(f"Missing official input for {task_id} seed {seed}")
        h.update(f"\n---{seed:04d}---\n".encode("utf-8"))
        h.update(inputs_by_seed[seed])
    return h.hexdigest()


def ensure_task_cache(task_id: str, cache_dir: Path) -> tuple[Path, str]:
    """Download, SHA-256-verify, and extract official AtCoder tool inputs for ``task_id``.

    Returns ``(inputs_dir, catalog_sha256)``.
    """
    spec = get_task_spec(task_id)
    task_dir = Path(cache_dir) / task_id
    zip_path = task_dir / "tools.zip"
    in_dir = task_dir / "tools" / "in"

    all_required = (*PUBLIC_SEEDS, *HELD_OUT_SEEDS)
    if not all((in_dir / f"{s:04d}.txt").is_file() for s in all_required):
        task_dir.mkdir(parents=True, exist_ok=True)
        if not zip_path.is_file():
            req = urllib.request.Request(
                spec.tool_zip_url,
                headers={"User-Agent": "wsp-workbench-ahc-test-e/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            actual_zip_sha = hashlib.sha256(data).hexdigest()
            if actual_zip_sha != spec.tool_zip_sha256:
                raise ValueError(
                    f"Official tool zip SHA-256 mismatch for {task_id}: "
                    f"got {actual_zip_sha}, expected {spec.tool_zip_sha256}"
                )
            tmp_zip = zip_path.with_suffix(".zip.tmp")
            tmp_zip.write_bytes(data)
            os.replace(tmp_zip, zip_path)
        else:
            actual_zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
            if actual_zip_sha != spec.tool_zip_sha256:
                raise ValueError(
                    f"Cached tool zip SHA-256 mismatch for {task_id}: "
                    f"got {actual_zip_sha}, expected {spec.tool_zip_sha256}"
                )

        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if not member.startswith("tools/in/") or not member.endswith(".txt"):
                    continue
                target = (task_dir / member).resolve()
                if not str(target).startswith(str(task_dir.resolve())):
                    raise ValueError(f"Unsafe zip member path: {member}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))

    inputs_bytes = {s: (in_dir / f"{s:04d}.txt").read_bytes() for s in all_required}
    cat_sha = compute_catalog_sha256(task_id, inputs_bytes)
    if cat_sha != spec.expected_catalog_sha256:
        raise ValueError(
            f"Catalog SHA-256 mismatch for {task_id}: "
            f"got {cat_sha}, expected {spec.expected_catalog_sha256}"
        )
    return in_dir, cat_sha


def load_split_inputs(in_dir: Path, seeds: tuple[int, ...]) -> list[tuple[int, str]]:
    """Load ``(seed, input_text)`` pairs from an extracted ``tools/in`` directory."""
    pairs: list[tuple[int, str]] = []
    for s in seeds:
        path = Path(in_dir) / f"{s:04d}.txt"
        pairs.append((s, path.read_text(encoding="utf-8")))
    return pairs


# ---------------------------------------------------------------------------
# Strict Rust-compatible token parsing & official lib.rs-audited scorers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseScore:
    valid: bool
    score: int
    error: str = ""


def _abbreviate(token: str, limit: int = 40) -> str:
    return token if len(token) <= limit else (token[:limit] + "...")


def _parse_rust_uint_in_range(
    token: str | None,
    lo: int,
    hi_inclusive: int,
    *,
    max_type_val: int = _U64_MAX,
) -> tuple[int | None, str]:
    """Parse a strict ASCII decimal integer matching Rust ``usize``/non-negative ``i32`` tokens.

    Rejects Python-only extensions accepted by ``int()``:
    - numeric underscores (e.g. ``0_0``)
    - leading ``+`` or ``-`` signs
    - non-ASCII Unicode digits (e.g. Arabic-Indic ``٠``, ``١``)
    - overflows exceeding ``max_type_val`` (``u64::MAX`` / ``i32::MAX``)
    """
    if token is None:
        return None, "Unexpected EOF"
    if not _ASCII_UINT_RE.fullmatch(token):
        return None, f"Parse error: {_abbreviate(token)}"
    if len(token.lstrip("0") or "0") > 20:
        return None, f"Parse error (overflow): {_abbreviate(token)}"
    val = int(token, 10)
    if val > max_type_val:
        return None, f"Parse error (overflow): {_abbreviate(token)}"
    if val < lo or val > hi_inclusive:
        return None, f"Out of range: {val}"
    return val, ""


def score_ahc044(input_text: str, output_text: str) -> CaseScore:
    """Exact port of AHC044 ``parse_output`` + ``compute_score`` from official ``lib.rs``."""
    in_toks = input_text.split()
    n = int(in_toks[0])
    total_weeks = int(in_toks[1])
    targets = [int(x) for x in in_toks[2 : 2 + n]]

    out_toks = output_text.split()
    a = [0] * n
    b = [0] * n
    idx = 0
    count_pairs = 0
    while idx < len(out_toks):
        av, err = _parse_rust_uint_in_range(out_toks[idx], 0, n - 1, max_type_val=_U64_MAX)
        if err:
            return CaseScore(False, 0, err)
        idx += 1
        bv, err = _parse_rust_uint_in_range(
            out_toks[idx] if idx < len(out_toks) else None, 0, n - 1, max_type_val=_U64_MAX
        )
        if err:
            return CaseScore(False, 0, err)
        idx += 1
        if count_pairs < n:
            assert av is not None and bv is not None
            a[count_pairs] = av
            b[count_pairs] = bv
        count_pairs += 1

    if count_pairs != n:
        return CaseScore(
            False, 0, f"Number of lines in output is not N (got {count_pairs}, expected {n})"
        )

    counts = [0] * n
    pos = 0
    for _ in range(total_weeks):
        c = counts[pos] + 1
        counts[pos] = c
        pos = a[pos] if (c & 1) else b[pos]

    score = 2 * total_weeks
    for i in range(n):
        score -= abs(counts[i] - targets[i])
    return CaseScore(True, score, "")


def score_ahc071(input_text: str, output_text: str) -> CaseScore:
    """Exact port of AHC071 ``parse_output`` + ``evaluate`` from official ``lib.rs``."""
    in_toks = input_text.split()
    w_wall = int(in_toks[0])
    h_wall = int(in_toks[1])
    k_holes = int(in_toks[2])
    costs = [int(in_toks[3 + i]) for i in range(5)]
    holes = [(int(in_toks[8 + 2 * i]), int(in_toks[9 + 2 * i])) for i in range(k_holes)]

    out_toks = output_text.split()
    pos = 0
    last_bricks: list[tuple[int, int, int]] | None = None
    max_bricks = w_wall * h_wall
    while pos < len(out_toks):
        m, err = _parse_rust_uint_in_range(out_toks[pos], 0, max_bricks, max_type_val=_U64_MAX)
        if err:
            return CaseScore(False, 0, err)
        assert m is not None
        pos += 1
        bricks: list[tuple[int, int, int]] = []
        for _ in range(m):
            bx, err = _parse_rust_uint_in_range(
                out_toks[pos] if pos < len(out_toks) else None, 0, w_wall - 1, max_type_val=_U64_MAX
            )
            if err:
                return CaseScore(False, 0, err)
            pos += 1
            by, err = _parse_rust_uint_in_range(
                out_toks[pos] if pos < len(out_toks) else None, 0, h_wall - 1, max_type_val=_U64_MAX
            )
            if err:
                return CaseScore(False, 0, err)
            pos += 1
            bw, err = _parse_rust_uint_in_range(
                out_toks[pos] if pos < len(out_toks) else None, 1, 9, max_type_val=_U64_MAX
            )
            if err:
                return CaseScore(False, 0, err)
            pos += 1
            assert bx is not None and by is not None and bw is not None
            if bw % 2 == 0:
                return CaseScore(False, 0, f"Invalid brick width: {bw}")
            bricks.append((bx, by, bw))
        last_bricks = bricks

    if last_bricks is None:
        return CaseScore(False, 0, "No solution was output")

    cells: list[int | None] = [None] * (w_wall * h_wall)
    total_cost = 0
    for i, (bx, by, bw) in enumerate(last_bricks):
        total_cost += costs[(bw - 1) // 2]
        if bx + bw > w_wall or by >= h_wall:
            return CaseScore(False, 0, f"Brick {i} is outside the wall")
        row_off = by * w_wall
        for cx in range(bx, bx + bw):
            if cells[row_off + cx] is not None:
                return CaseScore(False, 0, f"Bricks overlap at ({cx}, {by})")
            cells[row_off + cx] = i

    for i, (bx, by, bw) in enumerate(last_bricks):
        if by > 0:
            center = bx + bw // 2
            if cells[(by - 1) * w_wall + center] is None:
                return CaseScore(False, 0, f"Brick {i} has no central support")

    for hx, hy in holes:
        if cells[hy * w_wall + hx] is None:
            return CaseScore(False, 0, f"Hole ({hx}, {hy}) is not covered")

    score = max(0, w_wall * h_wall * costs[0] - total_cost + 1)
    return CaseScore(True, score, "")


def score_ahc073(input_text: str, output_text: str) -> CaseScore:
    """Exact port of AHC073 ``parse_output`` + ``evaluate`` from official ``lib.rs``."""
    in_toks = input_text.split()
    n = int(in_toks[0])
    m = int(in_toks[1])
    k = int(in_toks[2])
    t_limit = int(in_toks[3])
    si, sj = int(in_toks[4]), int(in_toks[5])
    goals = [(int(in_toks[6 + 2 * i]), int(in_toks[7 + 2 * i])) for i in range(m)]

    out_toks = output_text.split()
    pos = 0
    circles: list[tuple[int, int]] = []
    for _ in range(k):
        ai, err = _parse_rust_uint_in_range(
            out_toks[pos] if pos < len(out_toks) else None, 0, n - 1, max_type_val=_I32_MAX
        )
        if err:
            return CaseScore(False, 0, err)
        pos += 1
        aj, err = _parse_rust_uint_in_range(
            out_toks[pos] if pos < len(out_toks) else None, 0, n - 1, max_type_val=_I32_MAX
        )
        if err:
            return CaseScore(False, 0, err)
        pos += 1
        assert ai is not None and aj is not None
        circles.append((ai, aj))

    actions: list[tuple[str, int, int]] = []
    while pos < len(out_toks):
        if len(actions) == t_limit:
            return CaseScore(False, 0, f"Too many operations (limit {t_limit})")
        tok = out_toks[pos]
        pos += 1
        if tok in ("U", "D", "L", "R"):
            actions.append((tok, 0, 0))
        elif tok == "J":
            ai, err = _parse_rust_uint_in_range(
                out_toks[pos] if pos < len(out_toks) else None, 0, n - 1, max_type_val=_I32_MAX
            )
            if err:
                return CaseScore(False, 0, err)
            pos += 1
            aj, err = _parse_rust_uint_in_range(
                out_toks[pos] if pos < len(out_toks) else None, 0, n - 1, max_type_val=_I32_MAX
            )
            if err:
                return CaseScore(False, 0, err)
            pos += 1
            assert ai is not None and aj is not None
            actions.append(("J", ai, aj))
        else:
            return CaseScore(False, 0, f"Unknown operation: {_abbreviate(tok)}")

    ci, cj = si, sj
    visited = 0
    steps = 0
    for op, ai, aj in actions:
        circle_idx: int | None = None
        if op == "J":
            for c_idx, c_pos in enumerate(circles):
                if c_pos == (ai, aj):
                    circle_idx = c_idx
                    break
            if circle_idx is None:
                return CaseScore(
                    False, 0, f"Operation {steps + 1}: no magic circle at ({ai}, {aj})"
                )
            ni, nj = 2 * ai - ci, 2 * aj - cj
        elif op == "U":
            ni, nj = ci - 1, cj
        elif op == "D":
            ni, nj = ci + 1, cj
        elif op == "L":
            ni, nj = ci, cj - 1
        else:
            ni, nj = ci, cj + 1

        if ni < 0 or ni >= n or nj < 0 or nj >= n:
            return CaseScore(
                False, 0, f"Operation {steps + 1}: landing outside board ({ni}, {nj})"
            )
        if circle_idx is not None:
            circles[circle_idx] = (ci, cj)
        ci, cj = ni, nj
        steps += 1
        if visited < m and ci == goals[visited][0] and cj == goals[visited][1]:
            visited += 1

    score = (m + t_limit - steps + 1) if visited == m else (visited + 1)
    return CaseScore(True, score, "")


def score_output(task_id: str, input_text: str, output_text: str) -> CaseScore:
    if task_id == "ahc044":
        return score_ahc044(input_text, output_text)
    if task_id == "ahc071":
        return score_ahc071(input_text, output_text)
    if task_id == "ahc073":
        return score_ahc073(input_text, output_text)
    raise ValueError(f"Unsupported task_id: {task_id!r}")


# ---------------------------------------------------------------------------
# Frozen trivial & strong reference implementations (stdlib-only Python)
# ---------------------------------------------------------------------------

TRIVIAL_SOLVER_SOURCES: dict[str, str] = {
    "ahc044": """\
import sys


def main() -> None:
    toks = sys.stdin.read().split()
    n = int(toks[0])
    out = [f"{(i + 1) % n} {(i + 1) % n}" for i in range(n)]
    sys.stdout.write("\\n".join(out) + "\\n")


if __name__ == "__main__":
    main()
""",
    "ahc071": """\
import sys


def main() -> None:
    toks = sys.stdin.read().split()
    w, h, k = int(toks[0]), int(toks[1]), int(toks[2])
    max_y = [-1] * w
    for i in range(k):
        x = int(toks[8 + 2 * i])
        y = int(toks[9 + 2 * i])
        if y > max_y[x]:
            max_y[x] = y
    bricks = []
    for x in range(w):
        for y in range(max_y[x] + 1):
            bricks.append(f"{x} {y} 1")
    sys.stdout.write(f"{len(bricks)}\\n" + "\\n".join(bricks) + "\\n")


if __name__ == "__main__":
    main()
""",
    "ahc073": """\
import sys


def main() -> None:
    toks = sys.stdin.read().split()
    n, m, k, t_lim = int(toks[0]), int(toks[1]), int(toks[2]), int(toks[3])
    ci, cj = int(toks[4]), int(toks[5])
    lines = [f"0 {idx}" for idx in range(k)]
    for idx in range(m):
        gi = int(toks[6 + 2 * idx])
        gj = int(toks[7 + 2 * idx])
        if gi < ci:
            lines.extend(["U"] * (ci - gi))
        elif gi > ci:
            lines.extend(["D"] * (gi - ci))
        if gj < cj:
            lines.extend(["L"] * (cj - gj))
        elif gj > cj:
            lines.extend(["R"] * (gj - cj))
        ci, cj = gi, gj
    sys.stdout.write("\\n".join(lines) + "\\n")


if __name__ == "__main__":
    main()
""",
}

STRONG_SOLVER_SOURCES: dict[str, str] = {
    "ahc044": """\
import sys


def main() -> None:
    toks = sys.stdin.read().split()
    n = int(toks[0])
    total_weeks = int(toks[1])
    targets = [int(x) for x in toks[2 : 2 + n]]

    edges = []
    for i in range(n):
        edges.append(((targets[i] + 1) // 2, i, 0))
        edges.append((targets[i] // 2, i, 1))
    edges.sort(key=lambda x: -x[0])

    rem = list(targets)
    a = [0] * n
    b = [0] * n
    for w, i, slot in edges:
        best_j = max(range(n), key=lambda j: rem[j])
        rem[best_j] -= w
        if slot == 0:
            a[i] = best_j
        else:
            b[i] = best_j

    def sim(aa: list[int], bb: list[int]) -> tuple[int, list[int]]:
        counts = [0] * n
        pos = 0
        for _ in range(total_weeks):
            c = counts[pos] + 1
            counts[pos] = c
            pos = aa[pos] if (c & 1) else bb[pos]
        err = sum(abs(counts[i] - targets[i]) for i in range(n))
        return err, counts

    best_err, counts = sim(a, b)
    for _ in range(12):
        over = max(range(n), key=lambda i: counts[i] - targets[i])
        under = max(range(n), key=lambda i: targets[i] - counts[i])
        if counts[over] - targets[over] < 100:
            break
        target_w = min(counts[over] - targets[over], targets[under] - counts[under])
        best_cand = None
        for i in range(n):
            if a[i] == over:
                w = (counts[i] + 1) // 2
                d = abs(w - target_w)
                if best_cand is None or d < best_cand[0]:
                    best_cand = (d, i, 0)
            if b[i] == over:
                w = counts[i] // 2
                d = abs(w - target_w)
                if best_cand is None or d < best_cand[0]:
                    best_cand = (d, i, 1)
        if best_cand is None:
            break
        _, idx, slot = best_cand
        old_val = a[idx] if slot == 0 else b[idx]
        if slot == 0:
            a[idx] = under
        else:
            b[idx] = under
        new_err, new_counts = sim(a, b)
        if new_err < best_err:
            best_err, counts = new_err, new_counts
        else:
            if slot == 0:
                a[idx] = old_val
            else:
                b[idx] = old_val
            break

    sys.stdout.write("\\n".join(f"{a[i]} {b[i]}" for i in range(n)) + "\\n")


if __name__ == "__main__":
    main()
""",
    "ahc071": """\
import sys


def main() -> None:
    toks = sys.stdin.read().split()
    w_wall, h_wall, k = int(toks[0]), int(toks[1]), int(toks[2])
    costs = [int(toks[3 + i]) for i in range(5)]
    row_holes = [set() for _ in range(h_wall)]
    for i in range(k):
        hx = int(toks[8 + 2 * i])
        hy = int(toks[9 + 2 * i])
        row_holes[hy].add(hx)

    inf = 10**12

    def solve_params(
        pillar_bonus: float, shift_weight: float, merge_bonus: float
    ) -> tuple[int, list[tuple[int, int, int]]]:
        req_below: set[int] = set()
        all_bricks: list[tuple[int, int, int]] = []
        total_cost = 0
        for y in range(h_wall - 1, -1, -1):
            req_set = row_holes[y] | req_below
            if not req_set:
                req_below = set()
                continue
            near_below: set[int] = set()
            if y > 0:
                near_below |= row_holes[y - 1]
            if y > 1:
                near_below |= row_holes[y - 2]

            dp = [float(inf)] * (w_wall + 1)
            prev: list[tuple[int, tuple[int, int, int] | None] | None] = [None] * (w_wall + 1)
            dp[0] = 0.0
            for x in range(w_wall):
                cur_val = dp[x]
                if cur_val >= inf:
                    continue
                if x not in req_set and cur_val < dp[x + 1]:
                    dp[x + 1] = cur_val
                    prev[x + 1] = (x, None)
                for wi, bw in enumerate((1, 3, 5, 7, 9)):
                    nx = x + bw
                    if nx > w_wall:
                        break
                    has_req = False
                    for cx in range(x, nx):
                        if cx in req_set:
                            has_req = True
                            break
                    if not has_req:
                        continue
                    center = x + bw // 2
                    eff = float(costs[wi])
                    if y > 0:
                        eff += merge_bonus
                        if center in near_below:
                            eff -= pillar_bonus
                        elif near_below:
                            d = min(abs(center - hx) for hx in near_below)
                            eff += shift_weight * (d if d < 6 else 6)
                    cand = cur_val + eff
                    if cand < dp[nx]:
                        dp[nx] = cand
                        prev[nx] = (x, (x, y, bw))

            cur = w_wall
            next_req: set[int] = set()
            while cur > 0:
                step = prev[cur]
                assert step is not None
                px, brick = step
                if brick is not None:
                    bx, by, bw = brick
                    all_bricks.append(brick)
                    total_cost += costs[(bw - 1) // 2]
                    if y > 0:
                        next_req.add(bx + bw // 2)
                cur = px
            req_below = next_req
        return total_cost, all_bricks

    best_cost = inf
    best_bricks: list[tuple[int, int, int]] = []
    for pb in (0.0, 3.0, 6.0):
        for sw in (0.0, 0.4):
            for mb in (6.0, 12.0, 20.0):
                c, br = solve_params(pb, sw, mb)
                if c < best_cost:
                    best_cost, best_bricks = c, br

    lines = [str(len(best_bricks))] + [f"{x} {y} {w}" for x, y, w in best_bricks]
    sys.stdout.write("\\n".join(lines) + "\\n")


if __name__ == "__main__":
    main()
""",
    "ahc073": """\
import sys


def walk_ops(ci: int, cj: int, ti: int, tj: int) -> list[str]:
    ops: list[str] = []
    if ti < ci:
        ops.extend(["U"] * (ci - ti))
    elif ti > ci:
        ops.extend(["D"] * (ti - ci))
    if tj < cj:
        ops.extend(["L"] * (cj - tj))
    elif tj > cj:
        ops.extend(["R"] * (tj - cj))
    return ops


def best_p_in_box(c_coord: int, q_coord: int, want: int, lo: int, hi: int) -> int:
    blo, bhi = (c_coord, q_coord) if c_coord <= q_coord else (q_coord, c_coord)
    p = want
    if p < blo:
        p = blo
    elif p > bhi:
        p = bhi
    if p < lo:
        p = lo
    elif p > hi:
        p = hi
    return p


def main() -> None:
    toks = sys.stdin.read().split()
    n, m, k, t_lim = int(toks[0]), int(toks[1]), int(toks[2]), int(toks[3])
    si, sj = int(toks[4]), int(toks[5])
    goals = [(int(toks[6 + 2 * i]), int(toks[7 + 2 * i])) for i in range(m)]
    half = n // 2

    init_list = []
    for idx in range(k):
        if idx == 0 and m >= 1:
            init_list.append(((si + goals[0][0]) // 2, (sj + goals[0][1]) // 2))
        elif idx < m:
            init_list.append(
                (
                    (goals[idx - 1][0] + goals[idx][0]) // 2,
                    (goals[idx - 1][1] + goals[idx][1]) // 2,
                )
            )
        else:
            init_list.append((half, half))
    init_circles = tuple(init_list)

    def min_1leg_cost(
        ci: int, cj: int, gi: int, gj: int, circles: tuple[tuple[int, int], ...]
    ) -> int:
        best = abs(gi - ci) + abs(gj - cj)
        for ai, aj in circles:
            qi, qj = 2 * ai - gi, 2 * aj - gj
            lo_i, hi_i = max(0, 2 * ai - (n - 1)), min(n - 1, 2 * ai)
            lo_j, hi_j = max(0, 2 * aj - (n - 1)), min(n - 1, 2 * aj)
            if lo_i <= hi_i and lo_j <= hi_j:
                pi = best_p_in_box(ci, qi, ci, lo_i, hi_i)
                pj = best_p_in_box(cj, qj, cj, lo_j, hi_j)
                c = (
                    abs(pi - ci)
                    + abs(pj - cj)
                    + 1
                    + abs(gi - (2 * ai - pi))
                    + abs(gj - (2 * aj - pj))
                )
                if c < best:
                    best = c
        return best

    nodes: list[tuple[int, tuple | None]] = [(-1, None)]
    beam: list[tuple[float, int, tuple[tuple[int, int], ...], int]] = [(0.0, 0, init_circles, 0)]
    beam_w = 12
    ci, cj = si, sj

    for idx, (gi, gj) in enumerate(goals):
        ng = goals[idx + 1] if idx + 1 < m else None
        wants = []
        if ng is not None:
            wants.append(((gi + ng[0]) // 2, (gj + ng[1]) // 2))
        if idx + 2 < m:
            wants.append(
                (
                    (goals[idx + 1][0] + goals[idx + 2][0]) // 2,
                    (goals[idx + 1][1] + goals[idx + 2][1]) // 2,
                )
            )
        wants.append((half, half))

        next_beam = []
        seen_states = set()
        d = abs(gi - ci) + abs(gj - cj)
        for _, steps, circles, node_id in beam:
            h_next = min_1leg_cost(gi, gj, ng[0], ng[1], circles) if ng else 0
            cpen = sum(abs(a - half) + abs(b - half) for a, b in circles) * 0.08
            next_beam.append((steps + d + h_next + cpen, steps + d, circles, node_id, ("w",)))

            for kk in range(k):
                ai, aj = circles[kk]
                qi, qj = 2 * ai - gi, 2 * aj - gj
                lo_i, hi_i = max(0, 2 * ai - (n - 1)), min(n - 1, 2 * ai)
                lo_j, hi_j = max(0, 2 * aj - (n - 1)), min(n - 1, 2 * aj)
                if lo_i > hi_i or lo_j > hi_j:
                    continue
                tried_p = set()
                for wi, wj in wants:
                    pi = best_p_in_box(ci, qi, wi, lo_i, hi_i)
                    pj = best_p_in_box(cj, qj, wj, lo_j, hi_j)
                    if (pi, pj) in tried_p:
                        continue
                    tried_p.add((pi, pj))
                    li, lj = 2 * ai - pi, 2 * aj - pj
                    cost = abs(pi - ci) + abs(pj - cj) + 1 + abs(gi - li) + abs(gj - lj)
                    if cost > d + 20:
                        continue
                    ncs = list(circles)
                    ncs[kk] = (pi, pj)
                    ncs_t = tuple(ncs)
                    hn = min_1leg_cost(gi, gj, ng[0], ng[1], ncs_t) if ng else 0
                    cp = sum(abs(a - half) + abs(b - half) for a, b in ncs_t) * 0.08
                    next_beam.append(
                        (
                            steps + cost + hn + cp,
                            steps + cost,
                            ncs_t,
                            node_id,
                            ("j1", pi, pj, ai, aj, li, lj),
                        )
                    )

            for k1 in range(k):
                for k2 in range(k):
                    if k1 == k2:
                        continue
                    a1, b1 = circles[k1]
                    a2, b2 = circles[k2]
                    qi, qj = gi - 2 * (a2 - a1), gj - 2 * (b2 - b1)
                    lo_i = max(0, 2 * a1 - (n - 1), -2 * (a2 - a1))
                    hi_i = min(n - 1, 2 * a1, (n - 1) - 2 * (a2 - a1))
                    lo_j = max(0, 2 * b1 - (n - 1), -2 * (b2 - b1))
                    hi_j = min(n - 1, 2 * b1, (n - 1) - 2 * (b2 - b1))
                    if lo_i > hi_i or lo_j > hi_j:
                        continue
                    wi, wj = wants[0]
                    pi = best_p_in_box(ci, qi, wi, lo_i, hi_i)
                    pj = best_p_in_box(cj, qj, wj, lo_j, hi_j)
                    m1i, m1j = 2 * a1 - pi, 2 * b1 - pj
                    li, lj = 2 * a2 - m1i, 2 * b2 - m1j
                    cost = abs(pi - ci) + abs(pj - cj) + 2 + abs(gi - li) + abs(gj - lj)
                    if cost > d + 20:
                        continue
                    ncs = list(circles)
                    ncs[k1] = (pi, pj)
                    ncs[k2] = (m1i, m1j)
                    ncs_t = tuple(ncs)
                    hn = min_1leg_cost(gi, gj, ng[0], ng[1], ncs_t) if ng else 0
                    cp = sum(abs(a - half) + abs(b - half) for a, b in ncs_t) * 0.08
                    next_beam.append(
                        (
                            steps + cost + hn + cp,
                            steps + cost,
                            ncs_t,
                            node_id,
                            ("j2", pi, pj, a1, b1, a2, b2, li, lj),
                        )
                    )

            for k1 in range(k):
                a1, b1 = circles[k1]
                m1i, m1j = 2 * a1 - ci, 2 * b1 - cj
                if not (0 <= m1i < n and 0 <= m1j < n):
                    continue
                cs1 = list(circles)
                cs1[k1] = (ci, cj)
                for k2 in range(k):
                    a2, b2 = cs1[k2]
                    qi, qj = 2 * a2 - gi, 2 * b2 - gj
                    lo_i, hi_i = max(0, 2 * a2 - (n - 1)), min(n - 1, 2 * a2)
                    lo_j, hi_j = max(0, 2 * b2 - (n - 1)), min(n - 1, 2 * b2)
                    if lo_i > hi_i or lo_j > hi_j:
                        continue
                    wi, wj = wants[0]
                    p2i = best_p_in_box(m1i, qi, wi, lo_i, hi_i)
                    p2j = best_p_in_box(m1j, qj, wj, lo_j, hi_j)
                    li, lj = 2 * a2 - p2i, 2 * b2 - p2j
                    cost = (
                        1
                        + abs(p2i - m1i)
                        + abs(p2j - m1j)
                        + 1
                        + abs(gi - li)
                        + abs(gj - lj)
                    )
                    if cost > d + 20:
                        continue
                    ncs = list(cs1)
                    ncs[k2] = (p2i, p2j)
                    ncs_t = tuple(ncs)
                    hn = min_1leg_cost(gi, gj, ng[0], ng[1], ncs_t) if ng else 0
                    cp = sum(abs(a - half) + abs(b - half) for a, b in ncs_t) * 0.08
                    next_beam.append(
                        (
                            steps + cost + hn + cp,
                            steps + cost,
                            ncs_t,
                            node_id,
                            ("jwj", a1, b1, m1i, m1j, p2i, p2j, a2, b2, li, lj),
                        )
                    )

        next_beam.sort(key=lambda x: x[0])
        new_beam = []
        for h_val, st, cs_t, pid, spec in next_beam:
            key = tuple(sorted(cs_t))
            if key in seen_states:
                continue
            seen_states.add(key)
            nid = len(nodes)
            nodes.append((pid, (ci, cj, gi, gj, spec)))
            new_beam.append((h_val, st, cs_t, nid))
            if len(new_beam) >= beam_w:
                break
        beam = new_beam
        ci, cj = gi, gj

    best_entry = min(beam, key=lambda x: x[1])
    chain = []
    cur_nid = best_entry[3]
    while cur_nid > 0:
        pid, rec = nodes[cur_nid]
        assert rec is not None
        chain.append(rec)
        cur_nid = pid
    chain.reverse()

    ops: list[str] = []
    for x0, y0, gx, gy, spec in chain:
        kind = spec[0]
        if kind == "w":
            ops.extend(walk_ops(x0, y0, gx, gy))
        elif kind == "j1":
            _, pi, pj, ai, aj, li, lj = spec
            ops.extend(walk_ops(x0, y0, pi, pj))
            ops.append(f"J {ai} {aj}")
            ops.extend(walk_ops(li, lj, gx, gy))
        elif kind == "j2":
            _, pi, pj, a1, b1, a2, b2, li, lj = spec
            ops.extend(walk_ops(x0, y0, pi, pj))
            ops.append(f"J {a1} {b1}")
            ops.append(f"J {a2} {b2}")
            ops.extend(walk_ops(li, lj, gx, gy))
        elif kind == "jwj":
            _, a1, b1, m1i, m1j, p2i, p2j, a2, b2, li, lj = spec
            ops.append(f"J {a1} {b1}")
            ops.extend(walk_ops(m1i, m1j, p2i, p2j))
            ops.append(f"J {a2} {b2}")
            ops.extend(walk_ops(li, lj, gx, gy))

    if len(ops) > t_lim:
        ci, cj = si, sj
        ops = []
        for gi, gj in goals:
            ops.extend(walk_ops(ci, cj, gi, gj))
            ci, cj = gi, gj

    out_lines = [f"{a} {b}" for a, b in init_circles] + ops
    sys.stdout.write("\\n".join(out_lines) + "\\n")


if __name__ == "__main__":
    main()
""",
}


def reference_code_sha256(task_id: str) -> dict[str, str]:
    get_task_spec(task_id)
    return {
        "trivial": hashlib.sha256(TRIVIAL_SOLVER_SOURCES[task_id].encode("utf-8")).hexdigest(),
        "strong": hashlib.sha256(STRONG_SOLVER_SOURCES[task_id].encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Hardened isolated candidate grading (per-case cwd, rlimits, pgkill, capped pipes)
# ---------------------------------------------------------------------------


@dataclass
class CaseEvalResult:
    seed: int
    valid: bool
    score: int
    elapsed_s: float
    status: str  # ok | invalid_output | runtime_error | timeout | output_limit_exceeded | infra_error
    error: str = ""


@dataclass
class ProgramEvalResult:
    task_id: str
    valid: bool
    mean_score: float
    total_score: int
    valid_cases: int
    total_cases: int
    elapsed_s: float
    infra_error: bool
    status: str
    error: str
    cases: list[CaseEvalResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "valid": self.valid,
            "mean_score": self.mean_score,
            "total_score": self.total_score,
            "valid_cases": self.valid_cases,
            "total_cases": self.total_cases,
            "elapsed_s": round(self.elapsed_s, 4),
            "infra_error": self.infra_error,
            "status": self.status,
            "error": self.error,
            "cases": [asdict(c) for c in self.cases],
        }


def _scrubbed_env(case_dir: str) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": case_dir,
        "TMPDIR": case_dir,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
    }


def _make_rlimit_preexec(
    *,
    timeout_s: float,
    rlimit_as_bytes: int = DEFAULT_RLIMIT_AS_BYTES,
    rlimit_fsize_bytes: int = DEFAULT_RLIMIT_FSIZE_BYTES,
    rlimit_nofile: int = DEFAULT_RLIMIT_NOFILE,
):
    cpu_limit = max(2, math.ceil(timeout_s) + 1)

    def _apply() -> None:
        def _clamp_set(rl: int, limit: int) -> None:
            soft, hard = resource.getrlimit(rl)
            if hard != resource.RLIM_INFINITY:
                limit = min(limit, hard)
            new_hard = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
            try:
                resource.setrlimit(rl, (limit, new_hard))
            except (ValueError, OSError):
                # Never raise past soft cap if host container enforces tighter policy.
                if soft != resource.RLIM_INFINITY and limit > soft:
                    resource.setrlimit(rl, (soft, hard))

        _clamp_set(resource.RLIMIT_CPU, cpu_limit)
        _clamp_set(resource.RLIMIT_FSIZE, rlimit_fsize_bytes)
        _clamp_set(resource.RLIMIT_NOFILE, rlimit_nofile)
        _clamp_set(resource.RLIMIT_CORE, 0)
        if rlimit_as_bytes > 0:
            _clamp_set(resource.RLIMIT_AS, rlimit_as_bytes)

    return _apply


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def _run_isolated_subprocess(
    cmd: list[str],
    *,
    input_bytes: bytes,
    cwd: str,
    env: dict[str, str],
    timeout_s: float,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
    apply_rlimits: bool = True,
) -> tuple[str, int | None, bytes, bytes, str]:
    """Run ``cmd`` in a new process group with rlimits, bounded pipes, and strict timeout.

    Returns ``(outcome, returncode, stdout_bytes, stderr_bytes, error_detail)`` where
    ``outcome`` is one of ``"ok"``, ``"timeout"``, ``"output_limit_exceeded"``.
    """
    preexec = _make_rlimit_preexec(timeout_s=timeout_s) if apply_rlimits else None
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=preexec,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    def _feed_stdin() -> None:
        try:
            if input_bytes:
                proc.stdin.write(input_bytes)
                proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    writer = threading.Thread(target=_feed_stdin, daemon=True)
    writer.start()

    os.set_blocking(proc.stdout.fileno(), False)
    os.set_blocking(proc.stderr.fileno(), False)

    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
    sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

    out_buf = bytearray()
    err_buf = bytearray()
    deadline = time.monotonic() + timeout_s
    outcome = "ok"
    detail = ""

    try:
        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                outcome = "timeout"
                detail = f"Exceeded per-case timeout ({timeout_s:.2f}s)"
                _kill_process_group(proc)
                break

            events = sel.select(timeout=min(remaining, 0.05))
            for key, _ in events:
                stream_name = key.data
                fd = key.fileobj.fileno()
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                if stream_name == "stdout":
                    out_buf.extend(chunk)
                    if len(out_buf) > max_stdout_bytes:
                        outcome = "output_limit_exceeded"
                        detail = f"stdout exceeded limit ({max_stdout_bytes} bytes)"
                        _kill_process_group(proc)
                        break
                else:
                    err_buf.extend(chunk)
                    if len(err_buf) > max_stderr_bytes:
                        outcome = "output_limit_exceeded"
                        detail = f"stderr exceeded limit ({max_stderr_bytes} bytes)"
                        _kill_process_group(proc)
                        break
            if outcome != "ok":
                break

        if outcome == "ok":
            remaining = max(0.01, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                outcome = "timeout"
                detail = f"Exceeded per-case timeout ({timeout_s:.2f}s)"
                _kill_process_group(proc)
    finally:
        sel.close()
        try:
            proc.stdout.close()
        except OSError:
            pass
        try:
            proc.stderr.close()
        except OSError:
            pass
        if proc.poll() is None:
            _kill_process_group(proc)
        writer.join(timeout=1.0)

    return outcome, proc.returncode, bytes(out_buf), bytes(err_buf), detail


def evaluate_program_isolated(
    task_id: str,
    code: str,
    inputs: list[tuple[int, str]],
    *,
    timeout_s: float = 2.0,
    stop_on_first_invalid: bool = False,
    max_stdout_bytes: int = DEFAULT_MAX_STDOUT_BYTES,
    max_stderr_bytes: int = DEFAULT_MAX_STDERR_BYTES,
    sandbox_cmd: tuple[str, ...] = (),
) -> ProgramEvalResult:
    """Execute candidate Python code with per-case temp dirs, rlimits, pgkill, and output caps.

    Follows AtCoder's strict scoring rule: if any test case fails (syntax error, runtime error,
    timeout, output cap overflow, or invalid output), overall ``valid`` is ``False`` and overall
    ``mean_score`` / ``total_score`` are ``0``.
    """
    get_task_spec(task_id)
    if not inputs:
        return ProgramEvalResult(
            task_id=task_id,
            valid=False,
            mean_score=0.0,
            total_score=0,
            valid_cases=0,
            total_cases=0,
            elapsed_s=0.0,
            infra_error=True,
            status="infra_error",
            error="No evaluation inputs provided",
            cases=[],
        )

    t0 = time.monotonic()
    cases: list[CaseEvalResult] = []
    infra_error = False
    first_error = ""
    first_status = "ok"
    apply_rlimits = not bool(sandbox_cmd)

    try:
        with tempfile.TemporaryDirectory(prefix=f"ahc_{task_id}_src_") as script_dir:
            solve_path = Path(script_dir) / "solve.py"
            solve_path.write_text(code, encoding="utf-8")
            # Make script file and directory read-only so candidates cannot mutate solve.py
            # or use script_dir as a cross-seed side-channel.
            os.chmod(solve_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            os.chmod(
                script_dir,
                stat.S_IRUSR
                | stat.S_IXUSR
                | stat.S_IRGRP
                | stat.S_IXGRP
                | stat.S_IROTH
                | stat.S_IXOTH,
            )

            try:
                # Syntax pre-check in isolated subprocess (pure in-memory ast.parse; no __pycache__ write).
                with tempfile.TemporaryDirectory(prefix=f"ahc_{task_id}_chk_") as chk_dir:
                    chk_cmd = [
                        *sandbox_cmd,
                        sys.executable,
                        "-I",
                        "-B",
                        "-c",
                        (
                            "import ast, pathlib, sys; "
                            "src = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'); "
                            "compile(src, sys.argv[1], 'exec'); "
                            "ast.parse(src, filename=sys.argv[1])"
                        ),
                        str(solve_path),
                    ]
                    chk_outcome, chk_rc, chk_out, chk_err, chk_detail = _run_isolated_subprocess(
                        chk_cmd,
                        input_bytes=b"",
                        cwd=chk_dir,
                        env=_scrubbed_env(chk_dir),
                        timeout_s=min(max(timeout_s, 1.0), 5.0),
                        max_stdout_bytes=max_stderr_bytes,
                        max_stderr_bytes=max_stderr_bytes,
                        apply_rlimits=apply_rlimits,
                    )
                if chk_outcome != "ok":
                    return ProgramEvalResult(
                        task_id=task_id,
                        valid=False,
                        mean_score=0.0,
                        total_score=0,
                        valid_cases=0,
                        total_cases=len(inputs),
                        elapsed_s=time.monotonic() - t0,
                        infra_error=False,
                        status=chk_outcome,
                        error=f"Syntax check failed: {chk_detail}",
                        cases=[],
                    )
                if chk_rc != 0:
                    err_text = (chk_err or chk_out).decode("utf-8", errors="replace").strip()
                    return ProgramEvalResult(
                        task_id=task_id,
                        valid=False,
                        mean_score=0.0,
                        total_score=0,
                        valid_cases=0,
                        total_cases=len(inputs),
                        elapsed_s=time.monotonic() - t0,
                        infra_error=False,
                        status="syntax_error",
                        error=(err_text or "SyntaxError")[:500],
                        cases=[],
                    )

                # Execute each seed inside its OWN fresh temporary working directory.
                for seed, input_text in inputs:
                    ct0 = time.monotonic()
                    with tempfile.TemporaryDirectory(
                        prefix=f"ahc_{task_id}_s{seed}_"
                    ) as case_dir:
                        run_cmd = [*sandbox_cmd, sys.executable, "-I", "-B", str(solve_path)]
                        outcome, rc, out_bytes, err_bytes, detail = _run_isolated_subprocess(
                            run_cmd,
                            input_bytes=input_text.encode("utf-8"),
                            cwd=case_dir,
                            env=_scrubbed_env(case_dir),
                            timeout_s=timeout_s,
                            max_stdout_bytes=max_stdout_bytes,
                            max_stderr_bytes=max_stderr_bytes,
                            apply_rlimits=apply_rlimits,
                        )
                    dt = round(time.monotonic() - ct0, 4)

                    if outcome != "ok":
                        res = CaseEvalResult(
                            seed=seed,
                            valid=False,
                            score=0,
                            elapsed_s=dt,
                            status=outcome,
                            error=detail,
                        )
                        cases.append(res)
                        if not first_error:
                            first_error = f"seed {seed}: {detail}"
                            first_status = outcome
                        if stop_on_first_invalid:
                            break
                        continue

                    if rc != 0:
                        err_tail = (
                            (err_bytes or out_bytes)
                            .decode("utf-8", errors="replace")
                            .strip()
                        )
                        res = CaseEvalResult(
                            seed=seed,
                            valid=False,
                            score=0,
                            elapsed_s=dt,
                            status="runtime_error",
                            error=(err_tail or f"exit {rc}")[:400],
                        )
                        cases.append(res)
                        if not first_error:
                            first_error = f"seed {seed}: runtime_error: {res.error}"
                            first_status = "runtime_error"
                        if stop_on_first_invalid:
                            break
                        continue

                    try:
                        stdout_text = out_bytes.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        res = CaseEvalResult(
                            seed=seed,
                            valid=False,
                            score=0,
                            elapsed_s=dt,
                            status="invalid_output",
                            error=f"Non-UTF-8 stdout: {exc}",
                        )
                        cases.append(res)
                        if not first_error:
                            first_error = f"seed {seed}: invalid_output: {res.error}"
                            first_status = "invalid_output"
                        if stop_on_first_invalid:
                            break
                        continue

                    scored = score_output(task_id, input_text, stdout_text)
                    if not scored.valid:
                        res = CaseEvalResult(
                            seed=seed,
                            valid=False,
                            score=0,
                            elapsed_s=dt,
                            status="invalid_output",
                            error=scored.error,
                        )
                        cases.append(res)
                        if not first_error:
                            first_error = f"seed {seed}: invalid_output: {scored.error}"
                            first_status = "invalid_output"
                        if stop_on_first_invalid:
                            break
                        continue

                    cases.append(
                        CaseEvalResult(
                            seed=seed,
                            valid=True,
                            score=scored.score,
                            elapsed_s=dt,
                            status="ok",
                            error="",
                        )
                    )
            finally:
                # Restore write permission on script_dir so TemporaryDirectory cleanup succeeds.
                try:
                    os.chmod(script_dir, stat.S_IRWXU)
                    os.chmod(solve_path, stat.S_IRUSR | stat.S_IWUSR)
                except OSError:
                    pass
    except OSError as exc:
        infra_error = True
        first_status = "infra_error"
        first_error = f"Evaluator subprocess infrastructure error: {exc}"

    valid_cases = sum(1 for c in cases if c.valid)
    all_valid = (not infra_error) and (len(cases) == len(inputs)) and (valid_cases == len(inputs))
    raw_total = sum(c.score for c in cases) if all_valid else 0
    mean_score = (raw_total / len(inputs)) if all_valid else 0.0
    return ProgramEvalResult(
        task_id=task_id,
        valid=all_valid,
        mean_score=mean_score,
        total_score=raw_total,
        valid_cases=valid_cases,
        total_cases=len(inputs),
        elapsed_s=time.monotonic() - t0,
        infra_error=infra_error,
        status="ok" if all_valid else first_status,
        error="" if all_valid else first_error,
        cases=cases,
    )


# ---------------------------------------------------------------------------
# Invalid fixture battery, optional Rust golden verification & parity report
# ---------------------------------------------------------------------------


def invalid_fixture_sources(task_id: str) -> dict[str, str]:
    """Return candidate scripts that MUST be rejected by ``evaluate_program_isolated``."""
    common: dict[str, str] = {
        "syntax_error": "def broken(:\n    pass\n",
        "runtime_error": "raise RuntimeError('intentional failure')\n",
        "timeout": "import time\ntime.sleep(5)\n",
        "empty_output": "import sys\n_ = sys.stdin.read()\n",
        "oversized_stdout": "import sys\nsys.stdout.write('0 ' * (3 * 1024 * 1024))\n",
    }
    if task_id == "ahc044":
        common.update(
            {
                "underscore_int": "print('0_0 0')\nprint('0 0\\n' * 99, end='')\n",
                "plus_sign_int": "print('+0 0')\nprint('0 0\\n' * 99, end='')\n",
                "non_ascii_digit": "print('٠ 0')\nprint('0 0\\n' * 99, end='')\n",
                "negative_int": "print('-1 0')\nprint('0 0\\n' * 99, end='')\n",
                "int_overflow": "print('99999999999999999999999999999 0')\nprint('0 0\\n' * 99, end='')\n",
                "extra_tokens": "print('0 0\\n' * 101, end='')\n",
                "trailing_junk": "print('0 0\\n' * 100 + 'junk')\n",
                "out_of_range": "print('100 0\\n' * 100, end='')\n",
                "wrong_line_count": "print('0 0\\n' * 50, end='')\n",
            }
        )
    elif task_id == "ahc071":
        common.update(
            {
                "underscore_int": "print('1_0')\n",
                "plus_sign_int": "print('+1\\n0 0 1')\n",
                "non_ascii_digit": "print('١\\n0 0 1')\n",
                "negative_int": "print('1\\n-1 0 1')\n",
                "int_overflow": "print('99999999999999999999999999999')\n",
                "trailing_junk": "print('0\\njunk')\n",
                "uncovered_holes": "print('0')\n",
                "even_brick_width": "print('1\\n0 0 2')\n",
                "unsupported_brick": "print('1\\n0 1 1')\n",
                "overlapping_bricks": "print('2\\n0 0 3\\n2 0 3')\n",
                "out_of_bounds_brick": "print('1\\n58 0 5')\n",
            }
        )
    elif task_id == "ahc073":
        common.update(
            {
                "underscore_int": "print('0_0 0\\n0 1\\n0 2')\n",
                "plus_sign_int": "print('+0 0\\n0 1\\n0 2')\n",
                "non_ascii_digit": "print('٠ 0\\n0 1\\n0 2')\n",
                "negative_int": "print('-1 0\\n0 1\\n0 2')\n",
                "int_overflow": "print('99999999999999999999999999999 0\\n0 1\\n0 2')\n",
                "trailing_junk": "print('0 0\\n0 1\\n0 2\\nJ 0 0 extra')\n",
                "missing_circle": "print('0 0\\n0 1\\n0 2\\nJ 5 5')\n",
                "out_of_bounds_walk": (
                    "import sys\ntoks = sys.stdin.read().split()\n"
                    "n = int(toks[0])\nprint('0 0\\n0 1\\n0 2')\n"
                    "print('\\n'.join(['U'] * (n + 5)))\n"
                ),
                "unknown_op": "print('0 0\\n0 1\\n0 2\\nX')\n",
                "too_many_ops": (
                    "import sys\ntoks = sys.stdin.read().split()\n"
                    "t = int(toks[3])\nprint('0 0\\n0 1\\n0 2')\n"
                    "print('\\n'.join(['U', 'D'] * (t // 2 + 5)))\n"
                ),
            }
        )
    else:
        raise ValueError(f"Unsupported task_id: {task_id!r}")
    return common


def verify_golden_rust_verdicts(
    task_id: str,
    golden_path: Path,
    inputs_by_seed: dict[int, str],
) -> tuple[bool, int, list[str]]:
    """Verify exact verdict and score match against a golden JSON emitted by official Rust tools.

    Expected JSON schema:
    ``{"task_id": "ahc044", "cases": [{"seed": 0, "output": "...", "expected_valid": true, "expected_score": 12345}]}``
    """
    doc = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    if doc.get("task_id") != task_id:
        return False, 0, [f"golden task_id {doc.get('task_id')!r} != {task_id!r}"]
    cases = doc.get("cases")
    if not isinstance(cases, list) or not cases:
        return False, 0, ["golden JSON has no cases"]
    mismatches: list[str] = []
    for idx, rec in enumerate(cases):
        seed = int(rec["seed"])
        if seed not in inputs_by_seed:
            mismatches.append(f"case {idx}: seed {seed} not in provided inputs")
            continue
        scored = score_output(task_id, inputs_by_seed[seed], str(rec["output"]))
        exp_valid = bool(rec["expected_valid"])
        exp_score = int(rec.get("expected_score", 0))
        if scored.valid != exp_valid or (exp_valid and scored.score != exp_score):
            mismatches.append(
                f"case {idx} (seed={seed}): got (valid={scored.valid}, score={scored.score}, err={scored.error!r}) "
                f"!= expected (valid={exp_valid}, score={exp_score})"
            )
    return len(mismatches) == 0, len(cases), mismatches


def _detect_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def run_parity_check(
    task_id: str,
    *,
    public_inputs: list[tuple[int, str]],
    held_out_inputs: list[tuple[int, str]],
    catalog_sha256: str,
    timeout_s: float = 2.0,
    invalid_timeout_s: float = 0.4,
    git_sha: str | None = None,
    golden_rust_verdicts_path: Path | None = None,
    sandbox_cmd: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Run full parity verification and return a ``doe-experiment-ledger``-compatible report.

    Honesty note:
    - ``strict_parser_audit_passed`` confirms all Rust-token-format edge cases (``0_0``, ``+0``,
      non-ASCII digits, overflows, extra tokens) and domain-invalid fixtures are rejected.
    - ``rust_golden_verified`` is ``True`` ONLY when an external golden JSON generated by the
      official Rust ``tools`` binary is supplied via ``golden_rust_verdicts_path`` and matches
      100% of verdicts and scores; otherwise it is explicitly reported as ``False``.
    """
    spec = get_task_spec(task_id)
    sha = git_sha or _detect_git_sha()
    verifier_ref = f"hack/experiments/ahc_test_e/scorers.py@{sha}:{task_id}"

    triv_pub = evaluate_program_isolated(
        task_id,
        TRIVIAL_SOLVER_SOURCES[task_id],
        public_inputs,
        timeout_s=timeout_s,
        sandbox_cmd=sandbox_cmd,
    )
    triv_ho = evaluate_program_isolated(
        task_id,
        TRIVIAL_SOLVER_SOURCES[task_id],
        held_out_inputs,
        timeout_s=timeout_s,
        sandbox_cmd=sandbox_cmd,
    )
    str_pub = evaluate_program_isolated(
        task_id,
        STRONG_SOLVER_SOURCES[task_id],
        public_inputs,
        timeout_s=timeout_s,
        sandbox_cmd=sandbox_cmd,
    )
    str_ho = evaluate_program_isolated(
        task_id,
        STRONG_SOLVER_SOURCES[task_id],
        held_out_inputs,
        timeout_s=timeout_s,
        sandbox_cmd=sandbox_cmd,
    )

    sample_input = [public_inputs[0]]
    invalid_results: dict[str, dict[str, Any]] = {}
    all_invalid_rejected = True
    infra_errors = sum(int(r.infra_error) for r in (triv_pub, triv_ho, str_pub, str_ho))

    for name, src in invalid_fixture_sources(task_id).items():
        res = evaluate_program_isolated(
            task_id,
            src,
            sample_input,
            timeout_s=invalid_timeout_s if name == "timeout" else timeout_s,
            stop_on_first_invalid=True,
            sandbox_cmd=sandbox_cmd,
        )
        rejected = (not res.valid) and (res.mean_score == 0.0) and (not res.infra_error)
        if not rejected:
            all_invalid_rejected = False
        if res.infra_error:
            infra_errors += 1
        invalid_results[name] = {
            "rejected": rejected,
            "status": res.status,
            "score": res.mean_score,
            "error": res.error,
        }

    rust_golden_verified = False
    rust_golden_checked_cases = 0
    rust_golden_errors: list[str] = []
    rust_golden_path_str = ""
    if golden_rust_verdicts_path is not None:
        rust_golden_path_str = str(golden_rust_verdicts_path)
        all_inputs_map = {s: txt for s, txt in (*public_inputs, *held_out_inputs)}
        rust_golden_verified, rust_golden_checked_cases, rust_golden_errors = (
            verify_golden_rust_verdicts(task_id, golden_rust_verdicts_path, all_inputs_map)
        )

    refs_valid = all(r.valid for r in (triv_pub, triv_ho, str_pub, str_ho))
    ordering_ok = (str_pub.mean_score > triv_pub.mean_score) and (
        str_ho.mean_score > triv_ho.mean_score
    )
    golden_ok = True if golden_rust_verdicts_path is None else rust_golden_verified
    passed = refs_valid and ordering_ok and all_invalid_rejected and (infra_errors == 0) and golden_ok

    return {
        "schema_version": "ahc-test-e-parity/v2",
        "passed": passed,
        "invalid_fixtures_rejected": all_invalid_rejected,
        "strict_parser_audit_passed": all_invalid_rejected,
        "rust_golden_verified": rust_golden_verified,
        "rust_golden_path": rust_golden_path_str,
        "rust_golden_checked_cases": rust_golden_checked_cases,
        "rust_golden_errors": rust_golden_errors,
        "verifier_ref": verifier_ref,
        "scorer_sha256": scorer_source_sha256(),
        "catalog_sha256": catalog_sha256,
        "task_id": task_id,
        "title": spec.title,
        "contest_date": spec.contest_date,
        "contamination_class": spec.contamination_class,
        "task_url": spec.task_url,
        "official_zip_url": spec.tool_zip_url,
        "official_zip_sha256": spec.tool_zip_sha256,
        "public_seeds": [s for s, _ in public_inputs],
        "held_out_seeds": [s for s, _ in held_out_inputs],
        "reference_code_sha256": reference_code_sha256(task_id),
        "trivial_ref_public": round(triv_pub.mean_score, 4),
        "strong_ref_public": round(str_pub.mean_score, 4),
        "trivial_ref_held_out": round(triv_ho.mean_score, 4),
        "strong_ref_held_out": round(str_ho.mean_score, 4),
        "refs_valid": refs_valid,
        "ordering_ok": ordering_ok,
        "infra_error_count": infra_errors,
        "invalid_fixture_results": invalid_results,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AHC Test E official scorer & parity CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_par = sub.add_parser("parity", help="Fetch official inputs and run parity check.")
    p_par.add_argument("--task", required=True, choices=sorted(TASKS))
    p_par.add_argument("--cache-dir", default="scratch/ahc_test_e/cache")
    p_par.add_argument("--timeout-s", type=float, default=2.0)
    p_par.add_argument("--golden-rust-verdicts", default="")
    p_par.add_argument("--out", default="")

    args = parser.parse_args(argv)
    if args.cmd == "parity":
        in_dir, cat_sha = ensure_task_cache(args.task, Path(args.cache_dir))
        pub = load_split_inputs(in_dir, PUBLIC_SEEDS)
        ho = load_split_inputs(in_dir, HELD_OUT_SEEDS)
        golden = Path(args.golden_rust_verdicts) if args.golden_rust_verdicts else None
        report = run_parity_check(
            args.task,
            public_inputs=pub,
            held_out_inputs=ho,
            catalog_sha256=cat_sha,
            timeout_s=args.timeout_s,
            golden_rust_verdicts_path=golden,
        )
        if args.out:
            _atomic_write_json(Path(args.out), report)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
