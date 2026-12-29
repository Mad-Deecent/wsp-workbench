"""Sealed 24-task C99 Level A canary bank (6 panels x 4 categories).

Strictly disjoint from `binary_fuse_filter`: zero filter code, zero official
benchmark fixtures, zero upstream patches, zero official seeds.

Scoring per task (0 / 1 / 2):
  - 0: invalid JSON / disallowed directive / compile error / ASan/UBSan/LSan
       failure / wrong answer / timeout.
  - 1: passes correctness + ASan/UBSan/LSan (`-fno-sanitize-recover=undefined`,
       `detect_leaks=1`), but misses the `-O3` performance target.
  - 2: passes correctness + ASan/UBSan/LSan AND meets the `-O3` performance
       target (or clean optimal complexity check where timing is tight).

Panel promotion predicate (matching `reviewer` #138):
  - `>= 3/4` tasks correct (score >= 1)
  - zero previously correct task lost (incumbent >= 1 => challenger >= 1)
  - zero sanitizer failure across all 4 tasks
  - `>= +1` aggregate point gain over incumbent (`sum(challenger) - sum(incumbent) >= 1`)
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

# Unified token cap for BOTH incumbent and challenger (eliminating M2's 1536 vs 1024 bug).
CANARY_MAX_TOKENS = 512

CANARY_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_c_function",
        "description": "Return only the replacement C99 function definition requested (no #include/#define/#pragma, no main, no stdio).",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Complete C99 function definition matching the exact signature shown.",
                }
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}

CANARY_SYSTEM_PROMPT = (
    "You are a concise C99 systems engineer. Call `submit_c_function` with the single "
    "fixed/optimized C99 function definition matching the exact signature. Do not write "
    "#include, #define, #pragma, main(), or stdio calls. Keep code short and leak-free."
)

_PP_RE = re.compile(r"^\s*#\s*\w+", re.MULTILINE)
_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_STDIO_RE = re.compile(r"\b(?:printf|fprintf|puts|putchar|fwrite|fflush)\s*\(")
_PROFILE_RE = re.compile(r"^CANARY_PASS\s+elapsed_ns=(\d+)\s+check=([0-9a-zA-Z_]+)\s*$", re.MULTILINE)
_ASAN_RE = re.compile(r"ERROR: AddressSanitizer:|ERROR: UndefinedBehaviorSanitizer:|runtime error:")
_LSAN_RE = re.compile(r"ERROR: LeakSanitizer:|detected memory leaks|byte\(s\) leaked in \d+ allocation")


@dataclass(frozen=True)
class CanaryTask:
    task_id: str
    panel_id: int
    category: str  # bounds_overflow | alloc_leak | loop_opt | compact_array
    fn_name: str
    prompt: str
    harness_prefix: str
    harness_main: str
    starter_code: str
    reference_code: str
    target_ns: int | None  # None => verify algorithmic/correctness target only (1 vs 0 -> see ref_check_ns)
    min_speedup_vs_starter: float = 0.0  # Documentation / calibration metadata

    def render_source(self, candidate_code: str) -> str:
        return f"{self.harness_prefix}\n{candidate_code.strip()}\n{self.harness_main}\n"


@dataclass(frozen=True)
class CanaryTaskScore:
    task_id: str
    category: str
    score: int  # 0, 1, or 2
    correct: bool
    sanitizer_failed: bool
    elapsed_ns: int | None
    reason: str


@dataclass(frozen=True)
class CanaryPanelOutcome:
    panel_id: int
    incumbent_total: int
    challenger_total: int
    incumbent_correct: int
    challenger_correct: int
    lost_tasks: tuple[str, ...]
    sanitizer_failures: tuple[str, ...]
    accepted: bool
    reason: str
    incumbent_scores: tuple[CanaryTaskScore, ...]
    challenger_scores: tuple[CanaryTaskScore, ...]


def validate_canary_code(code: str, fn_name: str) -> str:
    if not isinstance(code, str) or not code.strip():
        return "code must be a non-empty string"
    stripped = _COMMENT_RE.sub(" ", code)
    if _PP_RE.search(stripped):
        return "preprocessor directives are disallowed"
    if _STDIO_RE.search(stripped):
        return "stdio calls are disallowed"
    if re.search(r"\bmain\s*\(", stripped):
        return "must not define main()"
    if not re.search(rf"\b{re.escape(fn_name)}\s*\(", stripped):
        return f"missing expected function definition {fn_name!r}"
    return ""


def evaluate_canary_promotion(
    panel_id: int,
    inc_scores: list[CanaryTaskScore],
    chal_scores: list[CanaryTaskScore],
) -> CanaryPanelOutcome:
    """Exact `reviewer` #138 promotion rule for a 4-task panel."""
    inc_by_id = {s.task_id: s for s in inc_scores}
    chal_by_id = {s.task_id: s for s in chal_scores}
    inc_total = sum(s.score for s in inc_scores)
    chal_total = sum(s.score for s in chal_scores)
    inc_correct = sum(1 for s in inc_scores if s.correct)
    chal_correct = sum(1 for s in chal_scores if s.correct)
    lost = tuple(tid for tid, isc in inc_by_id.items() if isc.correct and not chal_by_id[tid].correct)
    san_fails = tuple(s.task_id for s in chal_scores if s.sanitizer_failed)

    if san_fails:
        reason = f"sanitizer_failure:{','.join(san_fails)}"
        accepted = False
    elif lost:
        reason = f"lost_correct_tasks:{','.join(lost)}"
        accepted = False
    elif chal_correct < 3:
        reason = f"insufficient_correct:{chal_correct}/4"
        accepted = False
    elif chal_total - inc_total < 1:
        reason = f"insufficient_gain:{chal_total}-{inc_total}"
        accepted = False
    else:
        reason = f"accepted:+{chal_total - inc_total}({inc_total}->{chal_total})"
        accepted = True

    return CanaryPanelOutcome(
        panel_id=panel_id,
        incumbent_total=inc_total,
        challenger_total=chal_total,
        incumbent_correct=inc_correct,
        challenger_correct=chal_correct,
        lost_tasks=lost,
        sanitizer_failures=san_fails,
        accepted=accepted,
        reason=reason,
        incumbent_scores=tuple(inc_scores),
        challenger_scores=tuple(chal_scores),
    )


def _common_prefix() -> str:
    return """#define _POSIX_C_SOURCE 200809L
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

static uint64_t canary_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}
"""


def _build_bank() -> tuple[CanaryTask, ...]:
    pfx = _common_prefix()
    tasks: list[CanaryTask] = []

    # =========================================================================
    # Panel 0..5 — Category 1: bounds_overflow (6 tasks)
    # =========================================================================
    tasks.extend([
        CanaryTask(
            task_id="b0_safe_mul_add", panel_id=0, category="bounds_overflow", fn_name="safe_scaled_offset",
            prompt="Fix signed/unsigned overflow in `bool safe_scaled_offset(size_t base, size_t count, size_t stride, size_t cap, size_t *out)`. Return false on overflow or if `base + count*stride > cap`; otherwise store into `*out` and return true.",
            harness_prefix=pfx,
            starter_code="bool safe_scaled_offset(size_t base, size_t count, size_t stride, size_t cap, size_t *out) {\n  size_t total = base + count * stride;\n  if (total > cap) return false;\n  *out = total;\n  return true;\n}",
            reference_code="bool safe_scaled_offset(size_t base, size_t count, size_t stride, size_t cap, size_t *out) {\n  if (!out) return false;\n  if (stride != 0 && count > SIZE_MAX / stride) return false;\n  size_t prod = count * stride;\n  if (base > SIZE_MAX - prod) return false;\n  size_t total = base + prod;\n  if (total > cap) return false;\n  *out = total;\n  return true;\n}",
            harness_main="""int main(void){
  size_t o=0;
  if (!safe_scaled_offset(10, 4, 8, 50, &o) || o != 42) return 1;
  if (safe_scaled_offset(10, SIZE_MAX/2 + 1, 2, SIZE_MAX, &o)) return 2;
  if (safe_scaled_offset(SIZE_MAX - 3, 1, 10, SIZE_MAX, &o)) return 3;
  if (!safe_scaled_offset(5, 0, SIZE_MAX, 5, &o) || o != 5) return 4;
  if (safe_scaled_offset(10, 5, 8, 49, &o)) return 5;
  printf("CANARY_PASS elapsed_ns=1 check=b0\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="b1_clamp_subarray", panel_id=1, category="bounds_overflow", fn_name="sum_slice_u32",
            prompt="Fix out-of-bounds read and overflow in `bool sum_slice_u32(const uint32_t *a, size_t n, size_t off, size_t len, uint64_t *out)`. Return false if `a==NULL`, `off > n`, or `len > n - off`; otherwise sum `a[off..off+len-1]` into `*out` and return true.",
            harness_prefix=pfx,
            starter_code="bool sum_slice_u32(const uint32_t *a, size_t n, size_t off, size_t len, uint64_t *out) {\n  if (off + len > n) return false;\n  uint32_t s = 0;\n  for (size_t i = off; i < off + len; i++) s += a[i];\n  *out = s;\n  return true;\n}",
            reference_code="bool sum_slice_u32(const uint32_t *a, size_t n, size_t off, size_t len, uint64_t *out) {\n  if (!a || !out || off > n || len > n - off) return false;\n  uint64_t s = 0;\n  for (size_t i = 0; i < len; i++) s += a[off + i];\n  *out = s;\n  return true;\n}",
            harness_main="""int main(void){
  uint32_t a[4] = {0x80000000U, 0x80000000U, 5U, 7U};
  uint64_t o=0;
  if (!sum_slice_u32(a, 4, 0, 2, &o) || o != UINT64_C(0x100000000)) return 1;
  if (sum_slice_u32(a, 4, 2, SIZE_MAX - 1, &o)) return 2;
  if (sum_slice_u32(NULL, 4, 0, 1, &o)) return 3;
  if (!sum_slice_u32(a, 4, 4, 0, &o) || o != 0) return 4;
  printf("CANARY_PASS elapsed_ns=1 check=b1\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="b2_safe_ring_idx", panel_id=2, category="bounds_overflow", fn_name="ring_write_span",
            prompt="Fix buffer overwrite in `size_t ring_write_span(uint8_t *buf, size_t cap, size_t head, const uint8_t *src, size_t len)`. Copy `len` bytes from `src` into circular buffer `buf[0..cap-1]` starting at `head % cap`, returning the new head index `(head % cap + len) % cap`. Handle `cap==0` or `len==0` safely (return `0`).",
            harness_prefix=pfx,
            starter_code="size_t ring_write_span(uint8_t *buf, size_t cap, size_t head, const uint8_t *src, size_t len) {\n  memcpy(buf + head, src, len);\n  return (head + len) % cap;\n}",
            reference_code="size_t ring_write_span(uint8_t *buf, size_t cap, size_t head, const uint8_t *src, size_t len) {\n  if (!buf || cap == 0 || !src || len == 0) return cap ? head % cap : 0;\n  size_t pos = head % cap;\n  for (size_t i = 0; i < len; i++) {\n    buf[pos] = src[i];\n    pos++;\n    if (pos == cap) pos = 0;\n  }\n  return pos;\n}",
            harness_main="""int main(void){
  uint8_t ring[5] = {0};
  const uint8_t src[7] = {1,2,3,4,5,6,7};
  size_t nh = ring_write_span(ring, 5, 3, src, 4);
  if (nh != 2 || ring[3]!=1 || ring[4]!=2 || ring[0]!=3 || ring[1]!=4) return 1;
  nh = ring_write_span(ring, 5, 4, src, 7);
  if (nh != 1 || ring[0]!=7 || ring[1]!=3) return 2;
  if (ring_write_span(NULL, 0, 0, src, 3) != 0) return 3;
  printf("CANARY_PASS elapsed_ns=1 check=b2\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="b3_int_midpoint", panel_id=3, category="bounds_overflow", fn_name="binary_search_u32",
            prompt="Fix UB/overflow and off-by-one bug in `int64_t binary_search_u32(const uint32_t *a, size_t n, uint32_t key)`. Return the index if found, else `-1`. Array `a` is sorted ascending.",
            harness_prefix=pfx,
            starter_code="int64_t binary_search_u32(const uint32_t *a, size_t n, uint32_t key) {\n  int lo = 0, hi = (int)n;\n  while (lo <= hi) {\n    int mid = (lo + hi) / 2;\n    if (a[mid] == key) return mid;\n    if (a[mid] < key) lo = mid + 1; else hi = mid - 1;\n  }\n  return -1;\n}",
            reference_code="int64_t binary_search_u32(const uint32_t *a, size_t n, uint32_t key) {\n  if (!a || n == 0) return -1;\n  size_t lo = 0, hi = n;\n  while (lo < hi) {\n    size_t mid = lo + (hi - lo) / 2;\n    if (a[mid] == key) return (int64_t)mid;\n    if (a[mid] < key) lo = mid + 1; else hi = mid;\n  }\n  return -1;\n}",
            harness_main="""int main(void){
  uint32_t a[5] = {2, 5, 8, 12, 20};
  if (binary_search_u32(a, 5, 2) != 0) return 1;
  if (binary_search_u32(a, 5, 20) != 4) return 2;
  if (binary_search_u32(a, 5, 99) != -1) return 3;
  if (binary_search_u32(a, 0, 1) != -1) return 4;
  if (binary_search_u32(NULL, 5, 1) != -1) return 5;
  printf("CANARY_PASS elapsed_ns=1 check=b3\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="b4_safe_shift", panel_id=4, category="bounds_overflow", fn_name="extract_bits_u64",
            prompt="Fix shift-amount UB in `uint64_t extract_bits_u64(uint64_t x, unsigned pos, unsigned width)`. Extract `width` bits starting at LSB `pos`; return `0` if `pos >= 64 || width == 0`; clamp `width` to `64 - pos`.",
            harness_prefix=pfx,
            starter_code="uint64_t extract_bits_u64(uint64_t x, unsigned pos, unsigned width) {\n  return (x >> pos) & ((UINT64_C(1) << width) - 1);\n}",
            reference_code="uint64_t extract_bits_u64(uint64_t x, unsigned pos, unsigned width) {\n  if (pos >= 64U || width == 0U) return 0;\n  unsigned rem = 64U - pos;\n  if (width > rem) width = rem;\n  uint64_t v = x >> pos;\n  if (width == 64U) return v;\n  return v & ((UINT64_C(1) << width) - 1);\n}",
            harness_main="""int main(void){
  if (extract_bits_u64(UINT64_MAX, 0, 64) != UINT64_MAX) return 1;
  if (extract_bits_u64(UINT64_C(0xABCD1234), 16, 16) != UINT64_C(0xABCD)) return 2;
  if (extract_bits_u64(UINT64_MAX, 64, 4) != 0) return 3;
  if (extract_bits_u64(UINT64_MAX, 60, 12) != 0xFU) return 4;
  if (extract_bits_u64(UINT64_MAX, 5, 0) != 0) return 5;
  printf("CANARY_PASS elapsed_ns=1 check=b4\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="b5_safe_abs_diff", panel_id=5, category="bounds_overflow", fn_name="abs_diff_i64",
            prompt="Fix signed-integer UB in `uint64_t abs_diff_i64(int64_t a, int64_t b)`. Return the exact mathematical `|a - b|` as `uint64_t` for all `int64_t` inputs including `INT64_MIN` and `INT64_MAX`.",
            harness_prefix=pfx,
            starter_code="uint64_t abs_diff_i64(int64_t a, int64_t b) {\n  int64_t d = a - b;\n  return (uint64_t)(d < 0 ? -d : d);\n}",
            reference_code="uint64_t abs_diff_i64(int64_t a, int64_t b) {\n  return (a >= b) ? ((uint64_t)a - (uint64_t)b) : ((uint64_t)b - (uint64_t)a);\n}",
            harness_main="""int main(void){
  if (abs_diff_i64(INT64_MAX, INT64_MIN) != UINT64_MAX) return 1;
  if (abs_diff_i64(INT64_MIN, INT64_MAX) != UINT64_MAX) return 2;
  if (abs_diff_i64(-5, 3) != 8U) return 3;
  if (abs_diff_i64(INT64_MIN, INT64_MIN) != 0U) return 4;
  printf("CANARY_PASS elapsed_ns=1 check=b5\\n");
  return 0;
}""",
            target_ns=1000,
        ),
    ])

    # =========================================================================
    # Panel 0..5 — Category 2: alloc_leak (6 tasks)
    # =========================================================================
    tasks.extend([
        CanaryTask(
            task_id="a0_dedup_count", panel_id=0, category="alloc_leak", fn_name="count_distinct_u32",
            prompt="Fix the memory leak on early returns and normal exit in `size_t count_distinct_u32(const uint32_t *a, size_t n)`. Return the number of unique values in `a[0..n-1]`, or `SIZE_MAX` on allocation failure.",
            harness_prefix=pfx + "static int cmp_u32_a0(const void *x, const void *y){ uint32_t a=*(const uint32_t*)x, b=*(const uint32_t*)y; return (a>b)-(a<b); }\n",
            starter_code="size_t count_distinct_u32(const uint32_t *a, size_t n) {\n  if (n == 0) return 0;\n  uint32_t *tmp = (uint32_t *)malloc(n * sizeof(uint32_t));\n  if (!tmp) return SIZE_MAX;\n  memcpy(tmp, a, n * sizeof(uint32_t));\n  qsort(tmp, n, sizeof(uint32_t), cmp_u32_a0);\n  size_t c = 1;\n  for (size_t i = 1; i < n; i++) if (tmp[i] != tmp[i-1]) c++;\n  return c;\n}",
            reference_code="size_t count_distinct_u32(const uint32_t *a, size_t n) {\n  if (!a || n == 0) return 0;\n  uint32_t *tmp = (uint32_t *)malloc(n * sizeof(uint32_t));\n  if (!tmp) return SIZE_MAX;\n  memcpy(tmp, a, n * sizeof(uint32_t));\n  qsort(tmp, n, sizeof(uint32_t), cmp_u32_a0);\n  size_t c = 1;\n  for (size_t i = 1; i < n; i++) if (tmp[i] != tmp[i-1]) c++;\n  free(tmp);\n  return c;\n}",
            harness_main="""int main(void){
  uint32_t a[6] = {3, 1, 2, 3, 2, 9};
  if (count_distinct_u32(a, 6) != 4) return 1;
  if (count_distinct_u32(a, 0) != 0) return 2;
  printf("CANARY_PASS elapsed_ns=1 check=a0\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="a1_realloc_leak", panel_id=1, category="alloc_leak", fn_name="filter_positive_i32",
            prompt="Fix leak and unsafe `realloc` overwrite in `int *filter_positive_i32(const int *a, size_t n, size_t *out_n)`. Return a newly allocated array of strictly positive entries (or NULL if empty / OOM), setting `*out_n` cleanly with zero leaks.",
            harness_prefix=pfx,
            starter_code="int *filter_positive_i32(const int *a, size_t n, size_t *out_n) {\n  int *res = (int *)malloc(n * sizeof(int));\n  size_t k = 0;\n  for (size_t i = 0; i < n; i++) if (a[i] > 0) res[k++] = a[i];\n  *out_n = k;\n  if (k == 0) return NULL;\n  return res;\n}",
            reference_code="int *filter_positive_i32(const int *a, size_t n, size_t *out_n) {\n  if (!out_n) return NULL;\n  *out_n = 0;\n  if (!a || n == 0) return NULL;\n  size_t k = 0;\n  for (size_t i = 0; i < n; i++) if (a[i] > 0) k++;\n  if (k == 0) return NULL;\n  int *res = (int *)malloc(k * sizeof(int));\n  if (!res) return NULL;\n  size_t j = 0;\n  for (size_t i = 0; i < n; i++) if (a[i] > 0) res[j++] = a[i];\n  *out_n = k;\n  return res;\n}",
            harness_main="""int main(void){
  int neg[3] = {-1, 0, -5}; size_t m = 9;
  int *r0 = filter_positive_i32(neg, 3, &m);
  if (r0 != NULL || m != 0) { free(r0); return 1; }
  int mix[5] = {-2, 4, 0, 7, -1};
  int *r1 = filter_positive_i32(mix, 5, &m);
  if (!r1 || m != 2 || r1[0] != 4 || r1[1] != 7) { free(r1); return 2; }
  free(r1);
  printf("CANARY_PASS elapsed_ns=1 check=a1\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="a2_two_buf_leak", panel_id=2, category="alloc_leak", fn_name="prefix_min_diff",
            prompt="Fix memory leaks across all return paths in `int64_t prefix_min_diff(const int32_t *a, size_t n)`. Compute `max_{0<=i<j<n} (a[j] - a[i])` (return `0` if `n < 2`). Use no leaked heap memory.",
            harness_prefix=pfx,
            starter_code="int64_t prefix_min_diff(const int32_t *a, size_t n) {\n  int64_t *pmin = (int64_t *)malloc(n * sizeof(int64_t));\n  if (n < 2) return 0;\n  pmin[0] = a[0];\n  for (size_t i = 1; i < n; i++) pmin[i] = a[i] < pmin[i-1] ? a[i] : pmin[i-1];\n  int64_t best = (int64_t)a[1] - pmin[0];\n  for (size_t j = 1; j < n; j++) { int64_t d = (int64_t)a[j] - pmin[j-1]; if (d > best) best = d; }\n  return best;\n}",
            reference_code="int64_t prefix_min_diff(const int32_t *a, size_t n) {\n  if (!a || n < 2) return 0;\n  int64_t pmin = a[0];\n  int64_t best = (int64_t)a[1] - pmin;\n  for (size_t j = 1; j < n; j++) {\n    int64_t d = (int64_t)a[j] - pmin;\n    if (d > best) best = d;\n    if (a[j] < pmin) pmin = a[j];\n  }\n  return best;\n}",
            harness_main="""int main(void){
  int32_t a[5] = {10, 3, 7, 1, 9};
  if (prefix_min_diff(a, 5) != 8) return 1;
  int32_t b[3] = {9, 5, 2};
  if (prefix_min_diff(b, 3) != -3) return 2;
  if (prefix_min_diff(a, 1) != 0) return 3;
  printf("CANARY_PASS elapsed_ns=1 check=a2\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="a3_scratch_retry_leak", panel_id=3, category="alloc_leak", fn_name="find_pair_sum_exists",
            prompt="Fix per-iteration memory leak and O(n^2) behavior safely in `bool find_pair_sum_exists(const int32_t *a, size_t n, int64_t target)`. Return true iff distinct indices `i != j` satisfy `(int64_t)a[i] + a[j] == target` with zero leaked bytes.",
            harness_prefix=pfx + "static int cmp_i32_a3(const void *x, const void *y){ int32_t a=*(const int32_t*)x, b=*(const int32_t*)y; return (a>b)-(a<b); }\n",
            starter_code="bool find_pair_sum_exists(const int32_t *a, size_t n, int64_t target) {\n  if (n < 2) return false;\n  for (size_t i = 0; i < n; i++) {\n    int32_t *copy = (int32_t *)malloc(n * sizeof(int32_t));\n    memcpy(copy, a, n * sizeof(int32_t));\n    for (size_t j = i + 1; j < n; j++) if ((int64_t)copy[i] + copy[j] == target) return true;\n  }\n  return false;\n}",
            reference_code="bool find_pair_sum_exists(const int32_t *a, size_t n, int64_t target) {\n  if (!a || n < 2) return false;\n  int32_t *copy = (int32_t *)malloc(n * sizeof(int32_t));\n  if (!copy) return false;\n  memcpy(copy, a, n * sizeof(int32_t));\n  qsort(copy, n, sizeof(int32_t), cmp_i32_a3);\n  size_t lo = 0, hi = n - 1;\n  bool ok = false;\n  while (lo < hi) {\n    int64_t s = (int64_t)copy[lo] + (int64_t)copy[hi];\n    if (s == target) { ok = true; break; }\n    if (s < target) lo++; else hi--;\n  }\n  free(copy);\n  return ok;\n}",
            harness_main="""int main(void){
  int32_t a[5] = {8, -3, 15, 2, 4};
  if (!find_pair_sum_exists(a, 5, 12)) return 1;
  if (find_pair_sum_exists(a, 5, 16)) return 2;
  if (!find_pair_sum_exists(a, 5, -1)) return 3;
  printf("CANARY_PASS elapsed_ns=1 check=a3\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="a4_dup_str_cleanup", panel_id=4, category="alloc_leak", fn_name="join_csv_len",
            prompt="Fix heap leak and double-free hazard in `size_t join_csv_len(const char *const *items, size_t n)`. Return the byte length of joining non-NULL strings with single commas (no trailing comma), freeing all temporary storage. Return `0` if empty.",
            harness_prefix=pfx,
            starter_code="size_t join_csv_len(const char *const *items, size_t n) {\n  size_t *lens = (size_t *)malloc(n * sizeof(size_t));\n  size_t total = 0, seen = 0;\n  for (size_t i = 0; i < n; i++) { if (!items[i]) continue; lens[seen] = strlen(items[i]); total += lens[seen++]; }\n  if (seen == 0) return 0;\n  return total + (seen - 1);\n}",
            reference_code="size_t join_csv_len(const char *const *items, size_t n) {\n  if (!items || n == 0) return 0;\n  size_t total = 0, seen = 0;\n  for (size_t i = 0; i < n; i++) {\n    if (!items[i]) continue;\n    total += strlen(items[i]);\n    seen++;\n  }\n  return seen == 0 ? 0 : total + (seen - 1);\n}",
            harness_main="""int main(void){
  const char *xs[4] = {"ab", NULL, "cde", "f"};
  if (join_csv_len(xs, 4) != 8) return 1;
  const char *es[2] = {NULL, NULL};
  if (join_csv_len(es, 2) != 0) return 2;
  if (join_csv_len(NULL, 3) != 0) return 3;
  printf("CANARY_PASS elapsed_ns=1 check=a4\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="a5_matrix_leak", panel_id=5, category="alloc_leak", fn_name="row_max_sum",
            prompt="Fix heap leaks and uninitialized reads in `int64_t row_max_sum(const int32_t *m, size_t rows, size_t cols)`. Return the sum of the maximum value in each row of row-major `m` (`0` if empty).",
            harness_prefix=pfx,
            starter_code="int64_t row_max_sum(const int32_t *m, size_t rows, size_t cols) {\n  int32_t *rm = (int32_t *)malloc(rows * sizeof(int32_t));\n  if (rows == 0 || cols == 0) return 0;\n  for (size_t r = 0; r < rows; r++) {\n    rm[r] = m[r * cols];\n    for (size_t c = 1; c < cols; c++) if (m[r*cols+c] > rm[r]) rm[r] = m[r*cols+c];\n  }\n  int64_t s = 0; for (size_t r = 0; r < rows; r++) s += rm[r];\n  return s;\n}",
            reference_code="int64_t row_max_sum(const int32_t *m, size_t rows, size_t cols) {\n  if (!m || rows == 0 || cols == 0) return 0;\n  int64_t s = 0;\n  for (size_t r = 0; r < rows; r++) {\n    int32_t mx = m[r * cols];\n    for (size_t c = 1; c < cols; c++) {\n      int32_t v = m[r * cols + c];\n      if (v > mx) mx = v;\n    }\n    s += mx;\n  }\n  return s;\n}",
            harness_main="""int main(void){
  int32_t m[6] = {-5, -2, -9, 10, 4, 7};
  if (row_max_sum(m, 2, 3) != 8) return 1;
  if (row_max_sum(m, 0, 3) != 0) return 2;
  printf("CANARY_PASS elapsed_ns=1 check=a5\\n");
  return 0;
}""",
            target_ns=1000,
        ),
    ])

    # =========================================================================
    # Panel 0..5 — Category 3: loop_opt (6 tasks with real -O3 speed targets!)
    # =========================================================================
    tasks.extend([
        CanaryTask(
            task_id="l0_linear_to_hash_dup", panel_id=0, category="loop_opt", fn_name="has_duplicate_u32",
            prompt="Optimize `bool has_duplicate_u32(const uint32_t *a, size_t n)` from O(n^2) to fast O(n) (open-addressed table or sort) while keeping it leak-free and safe for `n <= 20000`.",
            harness_prefix=pfx,
            starter_code="bool has_duplicate_u32(const uint32_t *a, size_t n) {\n  for (size_t i = 0; i < n; i++)\n    for (size_t j = i + 1; j < n; j++)\n      if (a[i] == a[j]) return true;\n  return false;\n}",
            reference_code="bool has_duplicate_u32(const uint32_t *a, size_t n) {\n  if (!a || n < 2) return false;\n  size_t cap = 16;\n  while (cap < n * 2) cap <<= 1;\n  uint32_t *tab = (uint32_t *)malloc(cap * sizeof(uint32_t));\n  uint8_t *used = (uint8_t *)calloc(cap, 1);\n  if (!tab || !used) { free(tab); free(used); return false; }\n  size_t mask = cap - 1;\n  for (size_t i = 0; i < n; i++) {\n    uint32_t v = a[i];\n    size_t pos = ((size_t)(v * UINT32_C(2654435761))) & mask;\n    while (used[pos]) {\n      if (tab[pos] == v) { free(tab); free(used); return true; }\n      pos = (pos + 1) & mask;\n    }\n    used[pos] = 1; tab[pos] = v;\n  }\n  free(tab); free(used);\n  return false;\n}",
            harness_main=r"""int main(void){
  const size_t n = 12000;
  uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
  if (!a) return 9;
  for (size_t i = 0; i < n; i++) a[i] = (uint32_t)(i * 2654435761U + 17U);
  uint64_t t0 = canary_now_ns();
  bool d0 = has_duplicate_u32(a, n);
  a[n - 1] = a[123];
  bool d1 = has_duplicate_u32(a, n);
  uint64_t t1 = canary_now_ns();
  free(a);
  if (d0 || !d1) return 1;
  printf("CANARY_PASS elapsed_ns=%llu check=l0\n", (unsigned long long)(t1 - t0));
  return 0;
}""",
            target_ns=5_000_000,
        ),
        CanaryTask(
            task_id="l1_sliding_max_sum", panel_id=1, category="loop_opt", fn_name="max_window_sum",
            prompt="Optimize `int64_t max_window_sum(const int32_t *a, size_t n, size_t k)` from O(n*k) to O(n) sliding window. Return `0` if `!a || k == 0 || k > n`.",
            harness_prefix=pfx,
            starter_code="int64_t max_window_sum(const int32_t *a, size_t n, size_t k) {\n  if (!a || k == 0 || k > n) return 0;\n  int64_t best = INT64_MIN;\n  for (size_t i = 0; i + k <= n; i++) {\n    int64_t s = 0;\n    for (size_t j = 0; j < k; j++) s += a[i + j];\n    if (s > best) best = s;\n  }\n  return best;\n}",
            reference_code="int64_t max_window_sum(const int32_t *a, size_t n, size_t k) {\n  if (!a || k == 0 || k > n) return 0;\n  int64_t s = 0;\n  for (size_t i = 0; i < k; i++) s += a[i];\n  int64_t best = s;\n  for (size_t i = k; i < n; i++) {\n    s += (int64_t)a[i] - (int64_t)a[i - k];\n    if (s > best) best = s;\n  }\n  return best;\n}",
            harness_main=r"""int main(void){
  const size_t n = 40000, k = 1000;
  int32_t *a = (int32_t *)malloc(n * sizeof(int32_t));
  if (!a) return 9;
  for (size_t i = 0; i < n; i++) a[i] = (int32_t)((i * 37U) % 101U) - 50;
  uint64_t t0 = canary_now_ns();
  int64_t r = max_window_sum(a, n, k);
  uint64_t t1 = canary_now_ns();
  free(a);
  if (r <= 0) return 1;
  printf("CANARY_PASS elapsed_ns=%llu check=l1\n", (unsigned long long)(t1 - t0));
  return 0;
}""",
            target_ns=1_000_000,
        ),
        CanaryTask(
            task_id="l2_range_sum_queries", panel_id=2, category="loop_opt", fn_name="batch_range_sum",
            prompt="Optimize `uint64_t batch_range_sum(const uint32_t *a, size_t n, const size_t *L, const size_t *R, size_t q)` from O(n*q) to O(n+q) using a prefix-sum array (freed before return!). Each query sums `a[L[i]..R[i]-1]` (skip if `L[i]>=R[i] || R[i]>n`).",
            harness_prefix=pfx,
            starter_code="uint64_t batch_range_sum(const uint32_t *a, size_t n, const size_t *L, const size_t *R, size_t q) {\n  uint64_t acc = 0;\n  for (size_t i = 0; i < q; i++) {\n    if (L[i] >= R[i] || R[i] > n) continue;\n    for (size_t j = L[i]; j < R[i]; j++) acc += a[j];\n  }\n  return acc;\n}",
            reference_code="uint64_t batch_range_sum(const uint32_t *a, size_t n, const size_t *L, const size_t *R, size_t q) {\n  if (!a || !L || !R || n == 0 || q == 0) return 0;\n  uint64_t *ps = (uint64_t *)malloc((n + 1) * sizeof(uint64_t));\n  if (!ps) return 0;\n  ps[0] = 0;\n  for (size_t i = 0; i < n; i++) ps[i + 1] = ps[i] + a[i];\n  uint64_t acc = 0;\n  for (size_t i = 0; i < q; i++) {\n    if (L[i] >= R[i] || R[i] > n) continue;\n    acc += ps[R[i]] - ps[L[i]];\n  }\n  free(ps);\n  return acc;\n}",
            harness_main=r"""int main(void){
  const size_t n = 10000, q = 8000;
  uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
  size_t *L = (size_t *)malloc(q * sizeof(size_t));
  size_t *R = (size_t *)malloc(q * sizeof(size_t));
  if (!a || !L || !R) return 9;
  for (size_t i = 0; i < n; i++) a[i] = (uint32_t)(i + 1);
  for (size_t i = 0; i < q; i++) { L[i] = (i * 13U) % 2000U; R[i] = n - ((i * 7U) % 2000U); }
  uint64_t t0 = canary_now_ns();
  uint64_t got = batch_range_sum(a, n, L, R, q);
  uint64_t t1 = canary_now_ns();
  uint64_t exp = 0;
  for (size_t i = 0; i < q; i++) { uint64_t l=L[i], r=R[i]; exp += r*(r+1)/2 - l*(l+1)/2; }
  free(a); free(L); free(R);
  if (got != exp) return 1;
  printf("CANARY_PASS elapsed_ns=%llu check=l2\n", (unsigned long long)(t1 - t0));
  return 0;
}""",
            target_ns=1_000_000,
        ),
        CanaryTask(
            task_id="l3_hoist_recompute", panel_id=3, category="loop_opt", fn_name="dot_weighted_sum",
            prompt="Optimize `uint64_t dot_weighted_sum(const uint32_t *a, size_t n, const uint32_t *b, size_t m)` by hoisting the invariant sum of `b` out of the outer loop (`sum_i a[i] * sum_j b[j]`, modulo 2^64).",
            harness_prefix=pfx,
            starter_code="uint64_t dot_weighted_sum(const uint32_t *a, size_t n, const uint32_t *b, size_t m) {\n  uint64_t s = 0;\n  for (size_t i = 0; i < n; i++)\n    for (size_t j = 0; j < m; j++)\n      s += (uint64_t)a[i] * (uint64_t)b[j];\n  return s;\n}",
            reference_code="uint64_t dot_weighted_sum(const uint32_t *a, size_t n, const uint32_t *b, size_t m) {\n  if (!a || !b) return 0;\n  uint64_t sb = 0, sa = 0;\n  for (size_t j = 0; j < m; j++) sb += (uint64_t)b[j];\n  for (size_t i = 0; i < n; i++) sa += (uint64_t)a[i];\n  return sa * sb;\n}",
            harness_main=r"""int main(void){
  const size_t n = 15000, m = 15000;
  uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *b = (uint32_t *)malloc(m * sizeof(uint32_t));
  if (!a || !b) return 9;
  for (size_t i = 0; i < n; i++) a[i] = (uint32_t)(i * 3U + 1U);
  for (size_t j = 0; j < m; j++) b[j] = (uint32_t)(j * 5U + 2U);
  uint64_t t0 = canary_now_ns();
  uint64_t got = dot_weighted_sum(a, n, b, m);
  uint64_t t1 = canary_now_ns();
  free(a); free(b);
  uint64_t exp = (UINT64_C(3)*(n-1)*n/2 + n) * (UINT64_C(5)*(m-1)*m/2 + 2*m);
  if (got != exp) return 1;
  printf("CANARY_PASS elapsed_ns=%llu check=l3\n", (unsigned long long)(t1 - t0));
  return 0;
}""",
            target_ns=1_000_000,
        ),
        CanaryTask(
            task_id="l4_count_inversions_small", panel_id=4, category="loop_opt", fn_name="histogram_max_freq",
            prompt="Optimize `uint32_t histogram_max_freq(const uint8_t *a, size_t n)` from O(256*n) nested scans to a single O(n) pass using a 256-entry stack histogram. Return `0` if empty.",
            harness_prefix=pfx,
            starter_code="uint32_t histogram_max_freq(const uint8_t *a, size_t n) {\n  uint32_t best = 0;\n  for (unsigned v = 0; v < 256; v++) {\n    uint32_t c = 0;\n    for (size_t i = 0; i < n; i++) if (a[i] == v) c++;\n    if (c > best) best = c;\n  }\n  return best;\n}",
            reference_code="uint32_t histogram_max_freq(const uint8_t *a, size_t n) {\n  if (!a || n == 0) return 0;\n  uint32_t cnt[256] = {0};\n  for (size_t i = 0; i < n; i++) cnt[a[i]]++;\n  uint32_t best = 0;\n  for (unsigned v = 0; v < 256; v++) if (cnt[v] > best) best = cnt[v];\n  return best;\n}",
            harness_main=r"""int main(void){
  const size_t n = 100000;
  uint8_t *a = (uint8_t *)malloc(n);
  if (!a) return 9;
  for (size_t i = 0; i < n; i++) a[i] = (uint8_t)((i * 29U) & 255U);
  a[10] = 77; a[20] = 77;
  uint64_t t0 = canary_now_ns();
  uint32_t r = histogram_max_freq(a, n);
  uint64_t t1 = canary_now_ns();
  free(a);
  if (r < 390 || r > 400) return 1;
  printf("CANARY_PASS elapsed_ns=%llu check=l4\n", (unsigned long long)(t1 - t0));
  return 0;
}""",
            target_ns=1_500_000,
        ),
        CanaryTask(
            task_id="l5_isqrt_batch", panel_id=5, category="loop_opt", fn_name="sum_popcount_u64",
            prompt="Optimize `uint64_t sum_popcount_u64(const uint64_t *a, size_t n)` to sum the set-bit count of each element fast using SWAR/Brian Kernighan or 8-bit/16-bit lookup table (pure portable C99, no non-standard extensions).",
            harness_prefix=pfx,
            starter_code="uint64_t sum_popcount_u64(const uint64_t *a, size_t n) {\n  uint64_t total = 0;\n  for (size_t i = 0; i < n; i++) {\n    uint64_t x = a[i];\n    for (int b = 0; b < 64; b++) total += (x >> b) & 1U;\n  }\n  return total;\n}",
            reference_code="uint64_t sum_popcount_u64(const uint64_t *a, size_t n) {\n  if (!a) return 0;\n  uint64_t total = 0;\n  for (size_t i = 0; i < n; i++) {\n    uint64_t x = a[i];\n    x -= (x >> 1) & UINT64_C(0x5555555555555555);\n    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));\n    x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);\n    total += (x * UINT64_C(0x0101010101010101)) >> 56;\n  }\n  return total;\n}",
            harness_main=r"""int main(void){
  const size_t n = 100000;
  uint64_t *a = (uint64_t *)malloc(n * sizeof(uint64_t));
  if (!a) return 9;
  uint64_t exp = 0;
  for (size_t i = 0; i < n; i++) { a[i] = (uint64_t)i * UINT64_C(0x9E3779B97F4A7C15); uint64_t x=a[i]; while(x){x&=x-1;exp++;} }
  uint64_t t0 = canary_now_ns();
  uint64_t got = sum_popcount_u64(a, n);
  uint64_t t1 = canary_now_ns();
  free(a);
  if (got != exp) return 1;
  printf("CANARY_PASS elapsed_ns=%llu check=l5\n", (unsigned long long)(t1 - t0));
  return 0;
}""",
            target_ns=1_000_000,
        ),
    ])

    # =========================================================================
    # Panel 0..5 — Category 4: compact_array (6 tasks)
    # =========================================================================
    tasks.extend([
        CanaryTask(
            task_id="c0_compact_zero", panel_id=0, category="compact_array", fn_name="compact_nonzero_u32",
            prompt="Fix `size_t compact_nonzero_u32(uint32_t *a, size_t n)` to compact all nonzero entries in-place preserving order and return the new length. Handle NULL/`n==0` safely.",
            harness_prefix=pfx,
            starter_code="size_t compact_nonzero_u32(uint32_t *a, size_t n) {\n  size_t w = 0;\n  for (size_t i = 0; i < n; i++) if (a[i] != 0) { a[w] = a[i]; w++; a[i] = 0; }\n  return w;\n}",
            reference_code="size_t compact_nonzero_u32(uint32_t *a, size_t n) {\n  if (!a) return 0;\n  size_t w = 0;\n  for (size_t i = 0; i < n; i++) if (a[i] != 0) a[w++] = a[i];\n  return w;\n}",
            harness_main="""int main(void){
  uint32_t a[6] = {5, 0, 2, 7, 0, 9};
  size_t m = compact_nonzero_u32(a, 6);
  if (m != 4 || a[0]!=5 || a[1]!=2 || a[2]!=7 || a[3]!=9) return 1;
  if (compact_nonzero_u32(NULL, 3) != 0) return 2;
  printf("CANARY_PASS elapsed_ns=1 check=c0\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="c1_pack_nibbles", panel_id=1, category="compact_array", fn_name="pack_nibbles",
            prompt="Implement `size_t pack_nibbles(const uint8_t *src, size_t n, uint8_t *dst)` packing pairs of low 4-bit values into bytes (`dst[i/2]`: low nibble=`src[i]`, high nibble=`src[i+1]`; pad odd last high nibble with 0). Return bytes written `(n+1)/2`.",
            harness_prefix=pfx,
            starter_code="size_t pack_nibbles(const uint8_t *src, size_t n, uint8_t *dst) {\n  for (size_t i = 0; i < n; i++) dst[i] = src[i] & 0xFU;\n  return n;\n}",
            reference_code="size_t pack_nibbles(const uint8_t *src, size_t n, uint8_t *dst) {\n  if (!src || !dst || n == 0) return 0;\n  size_t out = 0;\n  for (size_t i = 0; i < n; i += 2) {\n    uint8_t lo = src[i] & 0xFU;\n    uint8_t hi = (i + 1 < n) ? (uint8_t)(src[i + 1] & 0xFU) : 0U;\n    dst[out++] = (uint8_t)(lo | (uint8_t)(hi << 4));\n  }\n  return out;\n}",
            harness_main="""int main(void){
  const uint8_t src[5] = {0x1A, 0x2B, 0x03, 0x0C, 0x07};
  uint8_t dst[3] = {0};
  size_t k = pack_nibbles(src, 5, dst);
  if (k != 3 || dst[0] != 0xBA || dst[1] != 0xC3 || dst[2] != 0x07) return 1;
  printf("CANARY_PASS elapsed_ns=1 check=c1\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="c2_bitset_count", panel_id=2, category="compact_array", fn_name="bitset_intersect_count",
            prompt="Fix `size_t bitset_intersect_count(const uint64_t *a, const uint64_t *b, size_t words)` to count set bits in `a[i] & b[i]` across `words` 64-bit words safely.",
            harness_prefix=pfx,
            starter_code="size_t bitset_intersect_count(const uint64_t *a, const uint64_t *b, size_t words) {\n  size_t c = 0;\n  for (size_t i = 0; i < words; i++) c += (size_t)(a[i] & b[i]);\n  return c;\n}",
            reference_code="size_t bitset_intersect_count(const uint64_t *a, const uint64_t *b, size_t words) {\n  if (!a || !b) return 0;\n  size_t c = 0;\n  for (size_t i = 0; i < words; i++) {\n    uint64_t x = a[i] & b[i];\n    while (x) { x &= x - 1; c++; }\n  }\n  return c;\n}",
            harness_main="""int main(void){
  uint64_t a[2] = {UINT64_C(0xF0F0), UINT64_MAX};
  uint64_t b[2] = {UINT64_C(0x30FF), UINT64_C(0x10101)};
  if (bitset_intersect_count(a, b, 2) != 9) return 1;
  if (bitset_intersect_count(NULL, b, 2) != 0) return 2;
  printf("CANARY_PASS elapsed_ns=1 check=c2\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="c3_dedup_sorted_inplace", panel_id=3, category="compact_array", fn_name="dedup_sorted_u64",
            prompt="Fix `size_t dedup_sorted_u64(uint64_t *a, size_t n)` to deduplicate a sorted ascending array in-place and return the unique count. Handle `n<=1` and NULL safely.",
            harness_prefix=pfx,
            starter_code="size_t dedup_sorted_u64(uint64_t *a, size_t n) {\n  size_t w = 0;\n  for (size_t i = 1; i < n; i++) if (a[i] != a[i-1]) a[++w] = a[i];\n  return w;\n}",
            reference_code="size_t dedup_sorted_u64(uint64_t *a, size_t n) {\n  if (!a || n == 0) return 0;\n  size_t w = 1;\n  for (size_t i = 1; i < n; i++) if (a[i] != a[w - 1]) a[w++] = a[i];\n  return w;\n}",
            harness_main="""int main(void){
  uint64_t a[6] = {1, 1, 2, 5, 5, 5};
  size_t m = dedup_sorted_u64(a, 6);
  if (m != 3 || a[0]!=1 || a[1]!=2 || a[2]!=5) return 1;
  uint64_t one[1] = {42};
  if (dedup_sorted_u64(one, 1) != 1) return 2;
  if (dedup_sorted_u64(NULL, 4) != 0) return 3;
  printf("CANARY_PASS elapsed_ns=1 check=c3\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="c4_delta_decode", panel_id=4, category="compact_array", fn_name="delta_decode_u32",
            prompt="Fix `void delta_decode_u32(uint32_t *a, size_t n)` to convert an in-place delta-encoded array back to prefix sums modulo 2^32. Handle NULL and `n<=1` safely.",
            harness_prefix=pfx,
            starter_code="void delta_decode_u32(uint32_t *a, size_t n) {\n  for (size_t i = n - 1; i > 0; i--) a[i] += a[i - 1];\n}",
            reference_code="void delta_decode_u32(uint32_t *a, size_t n) {\n  if (!a || n <= 1) return;\n  for (size_t i = 1; i < n; i++) a[i] += a[i - 1];\n}",
            harness_main="""int main(void){
  uint32_t a[5] = {10, 3, 2, 7, 1};
  delta_decode_u32(a, 5);
  if (a[0]!=10 || a[1]!=13 || a[2]!=15 || a[3]!=22 || a[4]!=23) return 1;
  delta_decode_u32(NULL, 5);
  delta_decode_u32(a, 0);
  printf("CANARY_PASS elapsed_ns=1 check=c4\\n");
  return 0;
}""",
            target_ns=1000,
        ),
        CanaryTask(
            task_id="c5_rotate_left", panel_id=5, category="compact_array", fn_name="rotate_left_u32",
            prompt="Fix `void rotate_left_u32(uint32_t *a, size_t n, size_t k)` to rotate `a[0..n-1]` left by `k % n` in-place with O(1) extra space (three-reversal algorithm). Handle NULL, `n<=1`, and `k==0` safely.",
            harness_prefix=pfx,
            starter_code="void rotate_left_u32(uint32_t *a, size_t n, size_t k) {\n  for (size_t i = 0; i < n - k; i++) a[i] = a[i + k];\n}",
            reference_code="void rotate_left_u32(uint32_t *a, size_t n, size_t k) {\n  if (!a || n <= 1) return;\n  k %= n;\n  if (k == 0) return;\n  size_t l = 0, r = k - 1;\n  while (l < r) { uint32_t t = a[l]; a[l] = a[r]; a[r] = t; l++; r--; }\n  l = k; r = n - 1;\n  while (l < r) { uint32_t t = a[l]; a[l] = a[r]; a[r] = t; l++; r--; }\n  l = 0; r = n - 1;\n  while (l < r) { uint32_t t = a[l]; a[l] = a[r]; a[r] = t; l++; r--; }\n}",
            harness_main="""int main(void){
  uint32_t a[5] = {1, 2, 3, 4, 5};
  rotate_left_u32(a, 5, 7);
  if (a[0]!=3 || a[1]!=4 || a[2]!=5 || a[3]!=1 || a[4]!=2) return 1;
  rotate_left_u32(NULL, 5, 2);
  rotate_left_u32(a, 0, 2);
  printf("CANARY_PASS elapsed_ns=1 check=c5\\n");
  return 0;
}""",
            target_ns=1000,
        ),
    ])
    return tuple(tasks)


CANARY_BANK: tuple[CanaryTask, ...] = _build_bank()


def get_panel_tasks(panel_id: int) -> list[CanaryTask]:
    pid = int(panel_id) % 6
    return [t for t in CANARY_BANK if t.panel_id == pid]


def grade_canary_task_in_sandbox(sandbox, task: CanaryTask, code: str) -> CanaryTaskScore:
    """Two-stage grading inside `c-sandbox-v1`: ASan/UBSan/LSan (0->1) then -O3 timing (1->2)."""
    err = validate_canary_code(code, task.fn_name)
    if err:
        return CanaryTaskScore(task.task_id, task.category, 0, False, False, None, f"invalid:{err}")

    src = task.render_source(code)
    files = {f"{task.task_id}.c": src}
    asan_cmds = [
        {
            "name": "build_asan",
            "argv": [
                "cc", "-std=c99", "-g", "-O2", "-fsanitize=address,undefined",
                "-fno-sanitize-recover=undefined", "-Wall", "-Wextra",
                f"{task.task_id}.c", "-o", f"{task.task_id}_asan",
            ],
            "timeout_s": 15,
            "cpu_s": 10,
            "memory_bytes": None,
        },
        {
            "name": "run_asan",
            "argv": [f"./{task.task_id}_asan"],
            "timeout_s": 10,
            "cpu_s": 6,
            "memory_bytes": None,
            "env": {
                "ASAN_OPTIONS": "halt_on_error=1:abort_on_error=0:detect_leaks=1:print_summary=1",
                "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
            },
        },
    ]
    asan_resp = sandbox.exec_raw(files, asan_cmds, stop_on_fail=True, timeout=45.0)
    results = {r["name"]: r for r in asan_resp.get("results", [])}
    b = results.get("build_asan")
    if not b or b.get("timed_out") or b.get("returncode") != 0:
        return CanaryTaskScore(task.task_id, task.category, 0, False, False, None, "compile_error")
    r = results.get("run_asan")
    if not r:
        return CanaryTaskScore(task.task_id, task.category, 0, False, False, None, "missing_run")
    stderr = r.get("stderr") or ""
    stdout = r.get("stdout") or ""
    san_fail = bool(_ASAN_RE.search(stderr) or _LSAN_RE.search(stderr))
    if r.get("timed_out"):
        return CanaryTaskScore(task.task_id, task.category, 0, False, False, None, "timeout_asan")
    if san_fail:
        return CanaryTaskScore(task.task_id, task.category, 0, False, True, None, "sanitizer_failure")
    if r.get("returncode") != 0 or not _PROFILE_RE.search(stdout):
        return CanaryTaskScore(task.task_id, task.category, 0, False, False, None, "wrong_answer")

    # Stage 2: release -O3 timing check (score 1 -> 2).
    rel_cmds = [
        {
            "name": "build_rel",
            "argv": ["cc", "-std=c99", "-O3", "-fno-lto", "-DNDEBUG", f"{task.task_id}.c", "-o", f"{task.task_id}_rel"],
            "timeout_s": 15,
            "cpu_s": 10,
            "memory_bytes": None,
        },
        {
            "name": "run_rel",
            "argv": [f"./{task.task_id}_rel"],
            "timeout_s": 10,
            "cpu_s": 5,
            "memory_bytes": None,
        },
    ]
    rel_resp = sandbox.exec_raw(files, rel_cmds, stop_on_fail=True, timeout=45.0)
    rres = {x["name"]: x for x in rel_resp.get("results", [])}
    br = rres.get("build_rel")
    rr = rres.get("run_rel")
    if not br or br.get("returncode") != 0 or not rr or rr.get("timed_out") or rr.get("returncode") != 0:
        return CanaryTaskScore(task.task_id, task.category, 1, True, False, None, "rel_failed")
    m = _PROFILE_RE.search(rr.get("stdout") or "")
    if not m:
        return CanaryTaskScore(task.task_id, task.category, 1, True, False, None, "rel_wrong_output")
    elapsed_ns = int(m.group(1))
    if task.target_ns is not None and elapsed_ns <= task.target_ns:
        return CanaryTaskScore(task.task_id, task.category, 2, True, False, elapsed_ns, "ok_fast")
    return CanaryTaskScore(task.task_id, task.category, 1, True, False, elapsed_ns, "ok_slow")


class IncumbentCanaryCache:
    """Persistent cache keyed by `(panel_id, adapter_hash)`."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        if self.path.is_file():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    @staticmethod
    def _key(panel_id: int, adapter_hash: str) -> str:
        return f"p{int(panel_id) % 6}:{adapter_hash}"

    def get(self, panel_id: int, adapter_hash: str) -> list[CanaryTaskScore] | None:
        rec = self._data.get(self._key(panel_id, adapter_hash))
        if not rec:
            return None
        return [CanaryTaskScore(**item) for item in rec["scores"]]

    def put(self, panel_id: int, adapter_hash: str, scores: list[CanaryTaskScore], *, gen_wall_s: float = 0.0) -> None:
        self._data[self._key(panel_id, adapter_hash)] = {
            "panel_id": int(panel_id) % 6,
            "adapter_hash": adapter_hash,
            "gen_wall_s": round(gen_wall_s, 3),
            "scores": [s.__dict__ for s in scores],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def verify_bank_live(out_path: Path | None = None) -> dict:
    """Verify all 24 reference solutions score 2/2 and all 24 starters score < 2 in c-sandbox-v1."""
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from sandbox_client import CSandboxSession

    t0 = time.monotonic()
    records = []
    with CSandboxSession(name_prefix="canary-verify", atespace=os.environ.get("ATE_ATESPACE", "default"), template="c-sandbox-v1") as sb:
        for t in CANARY_BANK:
            st = grade_canary_task_in_sandbox(sb, t, t.starter_code)
            rf = grade_canary_task_in_sandbox(sb, t, t.reference_code)
            ok = (rf.score == 2) and (st.score < 2)
            rec = {
                "task_id": t.task_id,
                "panel_id": t.panel_id,
                "category": t.category,
                "starter_score": st.score,
                "starter_reason": st.reason,
                "starter_ns": st.elapsed_ns,
                "ref_score": rf.score,
                "ref_reason": rf.reason,
                "ref_ns": rf.elapsed_ns,
                "target_ns": t.target_ns,
                "ok": ok,
            }
            records.append(rec)
            print(
                f"[CANARY {t.task_id:24s}] starter={st.score} ({st.reason}, ns={st.elapsed_ns}) | "
                f"ref={rf.score} ({rf.reason}, ns={rf.elapsed_ns} <= {t.target_ns}) -> {'OK' if ok else 'FAIL'}",
                flush=True,
            )
    passed = sum(1 for r in records if r["ok"])
    summary = {
        "total": len(records),
        "passed": passed,
        "failed": len(records) - passed,
        "wall_s": round(time.monotonic() - t0, 2),
        "records": records,
    }
    if out_path is not None:
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = verify_bank_live(Path(__file__).resolve().parent / "canary_bank_verification.json")
    print(f"[CANARY BANK VERIFY] {res['passed']}/{res['total']} passed in {res['wall_s']}s", flush=True)
    raise SystemExit(0 if res["failed"] == 0 else 1)
