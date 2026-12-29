"""Persistent-per-trajectory c-sandbox-v1 client and fail-closed staircase grader."""
from __future__ import annotations

import json
import os
import re
import select
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

DEFAULT_ATESPACE = os.environ.get("EVOSWARM_ATESPACE", os.environ.get("ATE_ATESPACE", "default"))
DEFAULT_TEMPLATE = os.environ.get("C_SANDBOX_TEMPLATE", "c-sandbox-v1")
_PROXY_READY_RE = re.compile(rb"Proxying 127\.0\.0\.1:(\d+) ->")
_FIRST_FN_RE = re.compile(r"^FIRST_FN .+$", re.MULTILINE)
_FAIL_RE = re.compile(r"^FAIL .+$", re.MULTILINE)
_COMPILER_ERR_RE = re.compile(
    r"^[^:\n]+:\d+:\d+:\s*(?:fatal\s+)?error:.*$|^[^:\n]+:\s*error:.*$|\bundefined reference to\b|\bmultiple definition of\b|\bld:\s",
    re.MULTILINE,
)
_SUMMARY_RE = re.compile(
    r"^SUMMARY\s+any_pop8=([01])\s+any_pop16=([01])\s+m1=([01])\s+m2=([01])\s+m3=([01])\s+m4=([01])\s*$",
    re.MULTILINE,
)
_ASAN_CRASH_RE = re.compile(
    r"ERROR: AddressSanitizer:|ERROR: UndefinedBehaviorSanitizer:|runtime error:"
)
_LSAN_RE = re.compile(r"ERROR: LeakSanitizer:|detected memory leaks|byte\(s\) leaked in \d+ allocation")


def _kubectl_ate_bin() -> str:
    return os.environ.get("KUBECTL_ATE_BIN") or shutil.which("kubectl-ate") or "kubectl-ate"


def _ate_cmd(*args: str) -> list[str]:
    ctx = os.environ.get("SUBSTRATE_KUBE_CONTEXT", "")
    prefix = [_kubectl_ate_bin(), f"--context={ctx}"] if ctx else [_kubectl_ate_bin()]
    return [*prefix, *args]


@dataclass
class StaircaseResult:
    # Verified rank (strictly gated on clean exit, no timeout, no sanitizer fault):
    # 0=compile_fail, 1=compiles, 2=any_pop, 3=M1, 4=M2_or_M3, 5=M2+M3, 6=M4_asan_clean, 7=M4_rel+query_clean
    milestone_rank: int
    milestone_name: str
    milestone_bitset: int = 0  # bit0=m1, bit1=m2, bit2=m3, bit3=m4, bit4=rel+query
    compiled_asan: bool = False
    compiled_release: bool = False
    any_pop8: bool = False
    any_pop16: bool = False
    m1: bool = False
    m2: bool = False
    m3: bool = False
    m4: bool = False
    query_ok: bool = False
    infra_error: bool = False
    first_error: str = ""
    first_fn: str = ""
    stage_failed: str = ""
    wall_s: float = 0.0
    raw_steps: list[dict] = field(default_factory=list)


def extract_first_compiler_error(stderr: str, max_chars: int = 1200) -> str:
    """Return the first actionable compiler/linker error with context, skipping warning spam."""
    lines = (stderr or "").splitlines()
    collect2_fallback = ""
    for i, line in enumerate(lines):
        if "collect2: error:" in line:
            if not collect2_fallback:
                collect2_fallback = "\n".join(lines[max(0, i - 1) : i + 2]).strip()
            continue
        if _COMPILER_ERR_RE.search(line):
            return "\n".join(lines[i : i + 4]).strip()[:max_chars]
    if collect2_fallback:
        return collect2_fallback[:max_chars]
    return "\n".join(lines[:10]).strip()[:max_chars]


def _classify_sanitizer_stderr(stderr: str) -> tuple[str, str]:
    """Classify full stderr before truncation.

    Returns (kind, trace) where kind is '', 'asan_ubsan', or 'leak'.
    Preserves allocation/stack frames by matching ERROR: LeakSanitizer: before SUMMARY:.
    """
    text = (stderr or "").strip()
    if not text:
        return "", ""
    lines = text.splitlines()
    if _ASAN_CRASH_RE.search(text):
        for i, line in enumerate(lines):
            if _ASAN_CRASH_RE.search(line):
                return "asan_ubsan", "\n".join(lines[i : i + 16]).strip()[:1600]
    if _LSAN_RE.search(text):
        for i, line in enumerate(lines):
            if "ERROR: LeakSanitizer:" in line:
                return "leak", "\n".join(lines[i : i + 16]).strip()[:1600]
        for i, line in enumerate(lines):
            if _LSAN_RE.search(line):
                return "leak", "\n".join(lines[i : i + 12]).strip()[:1600]
    return "", ""


def _validate_steps_unique(steps: list[dict]) -> tuple[dict[str, dict] | None, str]:
    by_name: dict[str, dict] = {}
    for s in steps:
        if not isinstance(s, dict):
            return None, "malformed step entry"
        name = str(s.get("name") or "")
        if not name:
            return None, "step entry missing name"
        if name in by_name:
            return None, f"duplicate step name: {name!r}"
        by_name[name] = s
    return by_name, ""


def _check_summary(stdout: str) -> tuple[tuple[bool, bool, bool, bool, bool, bool] | None, str]:
    matches = list(_SUMMARY_RE.finditer(stdout or ""))
    if len(matches) != 1:
        return None, f"expected exactly 1 SUMMARY line, found {len(matches)}"
    g = [matches[0].group(i) == "1" for i in range(1, 7)]
    any_pop8, any_pop16, m1, m2, m3, m4 = g
    # Validate milestone consistency invariants.
    if m1 and not any_pop8:
        return None, "inconsistent SUMMARY: m1=1 with any_pop8=0"
    if m2 and not m1:
        return None, "inconsistent SUMMARY: m2=1 with m1=0"
    if m3 and not any_pop16:
        return None, "inconsistent SUMMARY: m3=1 with any_pop16=0"
    if m4 and not (m2 and m3):
        return None, "inconsistent SUMMARY: m4=1 without m2=1 and m3=1"
    return (any_pop8, any_pop16, m1, m2, m3, m4), ""


def _compute_functional_progress(any_pop8: bool, any_pop16: bool, m1: bool, m2: bool, m3: bool) -> tuple[int, str, int]:
    bitset = (1 if m1 else 0) | (2 if m2 else 0) | (4 if m3 else 0)
    if m2 and m3:
        return 5, "M2_M3_PASS_DUAL_FAIL", bitset
    if m2:
        return 4, "M2_PASS_FUSE8", bitset
    if m3:
        return 4, "M3_PASS_FUSE16", bitset
    if m1:
        return 3, "M1_PASS_SMALL8", bitset
    if any_pop8 or any_pop16:
        return 2, "POPULATE_OK_FN_FAIL", bitset
    return 1, "M0_COMPILES", bitset


def parse_staircase_response(resp: dict, *, wall_s: float, expect_stage2: bool = True) -> StaircaseResult:
    """Strictly parse batched c-sandbox-v1 response into verified milestone rank + diagnostic."""
    steps = list(resp.get("results") or [])
    by_name, dup_err = _validate_steps_unique(steps)
    if by_name is None:
        return StaircaseResult(
            milestone_rank=0,
            milestone_name="INFRA_ERROR",
            infra_error=True,
            stage_failed="infra_bad_steps",
            first_error=dup_err,
            wall_s=round(wall_s, 3),
            raw_steps=steps,
        )

    out = StaircaseResult(milestone_rank=0, milestone_name="M0_COMPILE_FAIL", wall_s=round(wall_s, 3), raw_steps=steps)
    b_asan = by_name.get("build_asan")
    if b_asan is None:
        out.infra_error = True
        out.milestone_name = "INFRA_ERROR"
        out.stage_failed = "infra_missing_build_asan"
        out.first_error = "sandbox returned no build_asan result"
        return out
    if b_asan.get("timed_out") or b_asan.get("returncode") != 0:
        out.stage_failed = "build_asan"
        out.first_error = (
            "build_asan timed out"
            if b_asan.get("timed_out")
            else extract_first_compiler_error(b_asan.get("stderr", ""))
        )
        return out

    out.compiled_asan = True
    out.milestone_rank = 1
    out.milestone_name = "M0_COMPILES"

    r_asan = by_name.get("run_asan")
    if r_asan is None:
        out.infra_error = True
        out.milestone_name = "INFRA_ERROR"
        out.stage_failed = "infra_missing_run_asan"
        out.first_error = "sandbox returned no run_asan result"
        return out

    stdout = r_asan.get("stdout", "") or ""
    stderr = r_asan.get("stderr", "") or ""
    fn_m = _FIRST_FN_RE.search(stdout)
    if fn_m:
        out.first_fn = fn_m.group(0).strip()
    fail_lines = [m.group(0).strip() for m in _FAIL_RE.finditer(stdout)]
    san_kind, san_trace = _classify_sanitizer_stderr(stderr)

    # Check timeout FIRST — never award passing milestones on timeout.
    if r_asan.get("timed_out"):
        out.stage_failed = "run_asan_timeout"
        parts = ["micro_test (ASan) timed out (possible infinite peeling loop)."]
        if out.first_fn:
            parts.append(out.first_fn)
        if fail_lines:
            parts.append(fail_lines[0])
        elif stdout:
            parts.append(f"stdout_tail={stdout[-300:]}")
        out.first_error = "\n".join(parts)[:1800]
        return out

    # Record functional summary if present and valid (even if leak occurred at exit).
    parsed_sum, sum_err = _check_summary(stdout)
    if parsed_sum is not None:
        out.any_pop8, out.any_pop16, out.m1, out.m2, out.m3, out.m4 = parsed_sum

    # Check ASan/UBSan crash INDEPENDENTLY of returncode (UBSan can exit 0 if misconfigured).
    if san_kind == "asan_ubsan":
        out.stage_failed = "run_asan_sanitizer"
        parts = [f"ASan/UBSan error:\n{san_trace}"]
        if out.first_fn:
            parts.append(out.first_fn)
        if fail_lines:
            parts.append(fail_lines[0])
        out.first_error = "\n".join(parts)[:1800]
        return out

    # Leak check or non-zero exit blocks M4 advancement cleanly.
    if san_kind == "leak" or r_asan.get("returncode") != 0:
        if parsed_sum is not None and not out.m4:
            rank, name, bitset = _compute_functional_progress(out.any_pop8, out.any_pop16, out.m1, out.m2, out.m3)
            out.milestone_rank = rank
            out.milestone_name = name
            out.milestone_bitset = bitset
        elif parsed_sum is not None and out.m4:
            # Functional tests passed, but exit-time leak/nonzero failed ASan gate -> cap below 6!
            out.milestone_rank = 5
            out.milestone_name = "M4_FUNC_PASS_ASAN_FAIL"
            out.milestone_bitset = 7
        if san_kind == "leak":
            out.stage_failed = "run_asan_leak" if (out.first_fn or fail_lines) else "run_asan_sanitizer"
            parts = []
            if out.first_fn:
                parts.append(out.first_fn)
            if fail_lines:
                parts.extend(fail_lines[:2])
            parts.append(f"Memory leak (LSan):\n{san_trace}")
            out.first_error = "\n".join(parts)[:1800]
            return out
        out.stage_failed = "run_asan_assert"
        parts = []
        if out.first_fn:
            parts.append(out.first_fn)
        if fail_lines:
            parts.extend(fail_lines[:2])
        if sum_err and not parts:
            parts.append(sum_err)
        if not parts:
            parts.append(f"exit rc={r_asan.get('returncode')}\n{stdout[-600:]}\n{stderr[-600:]}")
        out.first_error = "\n".join(parts)[:1800]
        return out

    # returncode == 0, not timed_out, no sanitizer diagnostic: require exact valid SUMMARY with m4=1!
    if parsed_sum is None:
        out.stage_failed = "run_asan_bad_summary"
        out.first_error = f"invalid micro_test output: {sum_err}"
        return out
    if not out.m4:
        rank, name, bitset = _compute_functional_progress(out.any_pop8, out.any_pop16, out.m1, out.m2, out.m3)
        out.milestone_rank = rank
        out.milestone_name = name
        out.milestone_bitset = bitset
        out.stage_failed = "run_asan_incomplete"
        out.first_error = "\n".join(fail_lines[:2]) or "exit 0 without M4_PASS"
        return out

    # Strictly verified clean ASan/UBSan/LSan M4 pass!
    out.milestone_rank = 6
    out.milestone_name = "M4_ASAN_PASS"
    out.milestone_bitset = 15

    if not expect_stage2:
        out.stage_failed = "stage2_skipped"
        return out

    # Stage 2 (release + upstream ./query): ALL 4 steps must be present, rc==0, non-timeout.
    for req_step in ("build_release", "run_release", "build_query", "run_query"):
        st = by_name.get(req_step)
        if st is None:
            out.infra_error = True
            out.stage_failed = f"infra_missing_{req_step}"
            out.first_error = f"missing required stage-2 step {req_step!r}"
            return out
        if st.get("timed_out") or st.get("returncode") != 0:
            out.stage_failed = req_step
            if st.get("timed_out"):
                out.first_error = f"{req_step} timed out"
            elif req_step.startswith("build_"):
                out.first_error = extract_first_compiler_error(st.get("stderr", ""))
            else:
                out.first_error = (
                    f"{req_step} failed (rc={st.get('returncode')}):\n"
                    f"{(st.get('stdout') or '')[-800:]}\n{(st.get('stderr') or '')[-400:]}"
                )[:1600]
            return out
        if req_step == "build_release":
            out.compiled_release = True
        if req_step == "run_release":
            rel_sum, rel_err = _check_summary(st.get("stdout", "") or "")
            if rel_sum is None or not rel_sum[5]:
                out.stage_failed = "run_release"
                out.first_error = f"release micro_test missing valid m4=1 summary: {rel_err}"
                return out
        if req_step == "run_query":
            q_out = st.get("stdout", "") or ""
            if "binary_fuse8:" not in q_out or "binary_fuse16:" not in q_out:
                out.stage_failed = "run_query"
                out.first_error = f"upstream ./query missing required sections:\n{q_out[-800:]}"
                return out

    out.query_ok = True
    out.milestone_rank = 7
    out.milestone_name = "M4_READY_FOR_JUDGE"
    out.milestone_bitset = 31
    return out


class CSandboxSession:
    """Manages one ephemeral c-sandbox-v1 actor across a multi-turn trajectory."""

    def __init__(
        self,
        *,
        name_prefix: str,
        atespace: str = DEFAULT_ATESPACE,
        template: str = DEFAULT_TEMPLATE,
        asan_options: str = "halt_on_error=1:abort_on_error=0:detect_leaks=1:print_summary=1",
    ) -> None:
        self.atespace = atespace
        self.template = template
        self.asan_options = asan_options
        slug = re.sub(r"[^a-z0-9-]+", "-", name_prefix.lower()).strip("-")[:24] or "csb"
        self.actor_name = f"csb-{slug}-{uuid.uuid4().hex[:8]}"[:48].rstrip("-")
        self._proxy_proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._created = False

    def _run_ate(self, *args: str, check: bool = True, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
        res = subprocess.run(_ate_cmd(*args), capture_output=True, text=True, timeout=timeout, check=False)
        if check and res.returncode != 0:
            raise RuntimeError(f"kubectl-ate {' '.join(args)} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()}")
        return res

    def start(self) -> None:
        try:
            self._run_ate("create", "actor", self.actor_name, "-a", self.atespace, f"--template={self.template}")
            self._created = True
            self._run_ate("resume", "actor", self.actor_name, "-a", self.atespace)
            proc = subprocess.Popen(
                _ate_cmd("proxy", "actor", self.actor_name, "0:8080", "-a", self.atespace, "--address=127.0.0.1"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            self._proxy_proc = proc
            deadline = time.monotonic() + 30.0
            assert proc.stderr is not None
            while time.monotonic() < deadline:
                ready, _, _ = select.select([proc.stderr], [], [], max(0.1, deadline - time.monotonic()))
                if not ready:
                    break
                line = proc.stderr.readline()
                if not line:
                    break
                m = _PROXY_READY_RE.search(line)
                if m:
                    self._port = int(m.group(1))
                    break
            if self._port is None:
                raise RuntimeError(f"Timed out starting kubectl-ate proxy for {self.actor_name}")
            req_deadline = time.monotonic() + 30.0
            while time.monotonic() < req_deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self._port}/readyz", timeout=5) as resp:
                        if resp.status == 200:
                            return
                except Exception:
                    time.sleep(0.5)
            raise RuntimeError(f"c-sandbox actor {self.actor_name} failed /readyz")
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        if self._proxy_proc is not None:
            self._proxy_proc.terminate()
            try:
                self._proxy_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proxy_proc.kill()
            self._proxy_proc = None
        self._port = None
        if self._created:
            self._run_ate("suspend", "actor", self.actor_name, "-a", self.atespace, "--mode=sync", check=False)
            self._run_ate("delete", "actor", self.actor_name, "-a", self.atespace, check=False)
            self._created = False

    def __enter__(self) -> CSandboxSession:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def exec_raw(self, files: dict[str, str], commands: list[dict], *, stop_on_fail: bool = True, timeout: float = 120.0) -> dict:
        if self._port is None:
            raise RuntimeError("CSandboxSession is not started")
        payload = json.dumps({"files": files, "commands": commands, "stop_on_fail": stop_on_fail}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/exec",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def run_staircase(
        self,
        *,
        binary_fuse_header: str,
        xor_header: str,
        micro_test_c: str,
        query_c: str,
        extra_asan_flags: tuple[str, ...] = (),
    ) -> StaircaseResult:
        """Run ASan/UBSan/LSan micro_test first; if clean M4 passes, run release micro_test + upstream query.c."""
        t0 = time.monotonic()
        files = {
            "include/binaryfusefilter.h": binary_fuse_header,
            "include/xorfilter.h": xor_header,
            "micro_test.c": micro_test_c,
            "benchmarks/query.c": query_c,
        }
        ubsan_opts = "halt_on_error=1:print_stacktrace=1"
        asan_commands = [
            {
                "name": "build_asan",
                "argv": [
                    "cc", "-std=c99", "-g", "-O2", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=undefined",
                    "-Iinclude", "-Wall", "-Wextra", "-Wshadow", "-Wcast-qual",
                    "-Wconversion", "-Wsign-conversion",
                    *extra_asan_flags,
                    "micro_test.c", "-lm", "-o", "micro_asan",
                ],
                "timeout_s": 25,
                "cpu_s": 20,
                "memory_bytes": None,
            },
            {
                "name": "run_asan",
                "argv": ["./micro_asan"],
                "timeout_s": 20,
                "cpu_s": 15,
                "memory_bytes": None,
                "env": {"ASAN_OPTIONS": self.asan_options, "UBSAN_OPTIONS": ubsan_opts},
            },
        ]
        asan_resp = self.exec_raw(files, asan_commands, stop_on_fail=True, timeout=90.0)
        parsed = parse_staircase_response(asan_resp, wall_s=time.monotonic() - t0, expect_stage2=False)
        if parsed.milestone_rank < 6:
            return parsed

        rel_commands = [
            {
                "name": "build_release",
                "argv": ["cc", "-std=c99", "-O3", "-fno-lto", "-DNDEBUG", "-Iinclude", "micro_test.c", "-lm", "-o", "micro_rel"],
                "timeout_s": 25,
                "cpu_s": 20,
                "memory_bytes": None,
            },
            {
                "name": "run_release",
                "argv": ["./micro_rel"],
                "timeout_s": 25,
                "cpu_s": 20,
                "memory_bytes": None,
            },
            {
                "name": "build_query",
                "argv": ["cc", "-std=c99", "-O3", "-fno-lto", "-DNDEBUG", "-Iinclude", "benchmarks/query.c", "-lm", "-o", "query"],
                "timeout_s": 25,
                "cpu_s": 20,
                "memory_bytes": None,
            },
            {
                "name": "run_query",
                "argv": ["./query"],
                "timeout_s": 30,
                "cpu_s": 25,
                "memory_bytes": None,
            },
        ]
        rel_resp = self.exec_raw(files, rel_commands, stop_on_fail=True, timeout=130.0)
        merged = {"results": [*asan_resp.get("results", []), *rel_resp.get("results", [])]}
        return parse_staircase_response(merged, wall_s=time.monotonic() - t0, expect_stage2=True)
