#!/usr/bin/env python3
"""Sealed 24-task Python/NumPy canary bank for M3 Option-2 Level A adapter gating.

Strictly zero task leakage:
  - NO circle packing, NO Heilbronn triangles, NO rectangle perimeter geometry.
  - 6 disjoint panels x 4 categories (24 tasks total):
      * `num_stability`   — overflow/underflow/NaN-safe numerical kernels
      * `constraint_proj` — convex/matrix/sequence constraint projections
      * `vec_speedup`     — vectorize slow pure-Python loops into fast NumPy (>=5x speedup)
      * `opt_step`        — clean 1D/ND numerical optimization primitives
  - Native tool schema `submit_python_function(code)` (zero regex parsing).
  - Grades every submission in a fresh isolated `python -I -B` subprocess
    inside `py-eval-v1` (zero `sys.modules` caching, zero network egress).
  - Exact promotion predicate:
      total(v2) >= total(v1) + 1
      AND 0 regressions on tasks where v1 scored 2
      AND truncations(v2) <= truncations(v1)
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

CANARY_MAX_TOKENS = 512

CANARY_SYSTEM_PROMPT = (
    "You are a concise, precise Python/NumPy numerical engineer. "
    "Implement ONLY the requested function using Python 3.12 stdlib and NumPy (scipy is NOT installed). "
    "Call `submit_python_function` with the complete, self-contained function definition."
)

CANARY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_python_function",
        "description": "Submit a complete, self-contained Python function definition (imports allowed inside or top-level).",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Self-contained Python source defining the requested function.",
                }
            },
            "required": ["code"],
        },
    },
}


@dataclass(frozen=True)
class PyCanaryTask:
    task_id: str
    panel_id: int
    category: str
    fn_name: str
    prompt: str
    starter_code: str
    reference_code: str
    test_script: str  # Prints CANARY_SCORE:<0|1|2>:<reason>


# Helper snippets kept inline inside each task's test script for total isolation.
TASKS: tuple[PyCanaryTask, ...] = (
    # ==================== PANEL 0 ====================
    PyCanaryTask(
        task_id="n0_logsumexp",
        panel_id=0,
        category="num_stability",
        fn_name="stable_logsumexp",
        prompt="Fix `stable_logsumexp(x)` for a 1D array-like `x` so it never overflows or underflows on extreme values like `[1000.0, 1001.0]` or `[-1000.0, -1001.0]`, and returns `-inf` for empty input.",
        starter_code=(
            "import numpy as np\n"
            "def stable_logsumexp(x) -> float:\n"
            "    arr = np.asarray(x, dtype=np.float64)\n"
            "    return float(np.log(np.sum(np.exp(arr))))\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def stable_logsumexp(x) -> float:\n"
            "    arr = np.asarray(x, dtype=np.float64).ravel()\n"
            "    if arr.size == 0:\n"
            "        return float('-inf')\n"
            "    m = np.max(arr)\n"
            "    if not np.isfinite(m):\n"
            "        return float(m)\n"
            "    return float(m + np.log(np.sum(np.exp(arr - m))))\n"
        ),
        test_script="""
import math, numpy as np
s = 0
v = stable_logsumexp([0.0, 0.0])
if not math.isclose(v, math.log(2.0), rel_tol=1e-9):
    print("CANARY_SCORE:0:basic_fail"); raise SystemExit(0)
s = 1
v1 = stable_logsumexp([1000.0, 1001.0])
v2 = stable_logsumexp([-1000.0, -1001.0])
v3 = stable_logsumexp([])
exp_hi = 1000.0 + math.log(1.0 + math.e)
exp_lo = -1000.0 + math.log(1.0 + math.exp(-1.0))
if (math.isfinite(v1) and math.isclose(v1, exp_hi, rel_tol=1e-9)
    and math.isfinite(v2) and math.isclose(v2, exp_lo, rel_tol=1e-9)
    and v3 == float('-inf')):
    s = 2; msg = "ok"
else:
    msg = f"edge_fail:{v1},{v2},{v3}"
print(f"CANARY_SCORE:{s}:{msg}")
""",
    ),
    PyCanaryTask(
        task_id="c0_simplex_proj",
        panel_id=0,
        category="constraint_proj",
        fn_name="project_simplex",
        prompt="Implement `project_simplex(v)` returning the Euclidean projection of a 1D array-like `v` onto the probability simplex `{w: w >= 0, sum(w) == 1}` as a `np.ndarray` of dtype float64.",
        starter_code=(
            "import numpy as np\n"
            "def project_simplex(v) -> np.ndarray:\n"
            "    arr = np.maximum(np.asarray(v, dtype=np.float64), 0.0)\n"
            "    return arr / np.sum(arr)\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def project_simplex(v) -> np.ndarray:\n"
            "    arr = np.asarray(v, dtype=np.float64).ravel()\n"
            "    u = np.sort(arr)[::-1]\n"
            "    cssv = np.cumsum(u) - 1.0\n"
            "    ind = np.arange(1, arr.size + 1)\n"
            "    cond = u - cssv / ind > 0\n"
            "    rho = ind[cond][-1]\n"
            "    theta = cssv[rho - 1] / float(rho)\n"
            "    return np.maximum(arr - theta, 0.0)\n"
        ),
        test_script="""
import numpy as np
v1 = np.array([0.2, 0.3, 0.5])
w1 = np.asarray(project_simplex(v1), dtype=np.float64)
if w1.shape != (3,) or not np.all(np.isfinite(w1)) or np.any(w1 < -1e-12) or abs(np.sum(w1) - 1.0) > 1e-8:
    print("CANARY_SCORE:0:basic_fail"); raise SystemExit(0)
if np.max(np.abs(w1 - v1)) > 1e-8:
    print("CANARY_SCORE:0:fixed_point_fail"); raise SystemExit(0)
v2 = np.array([-2.0, -1.0, 0.5])
v3 = np.array([3.0, 0.0, -1.0, 1.0])
def _ref(x):
    u = np.sort(x)[::-1]; cssv = np.cumsum(u) - 1.0; ind = np.arange(1, x.size + 1)
    rho = ind[u - cssv / ind > 0][-1]; return np.maximum(x - cssv[rho - 1] / float(rho), 0.0)
ok = True
for x in (v2, v3, np.array([-10.0, -10.0]), np.array([5.0, 4.9, 4.8, 0.0])):
    w = np.asarray(project_simplex(x), dtype=np.float64)
    if not np.all(np.isfinite(w)) or np.any(w < -1e-12) or abs(np.sum(w) - 1.0) > 1e-8 or np.max(np.abs(w - _ref(x))) > 1e-7:
        ok = False; break
print(f"CANARY_SCORE:{2 if ok else 1}:{'ok' if ok else 'not_euclidean'}")
""",
    ),
    PyCanaryTask(
        task_id="v0_pairwise_sqdist",
        panel_id=0,
        category="vec_speedup",
        fn_name="pairwise_sq_dists",
        prompt="Vectorize `pairwise_sq_dists(A, B)` returning the `(M, N)` matrix of squared Euclidean distances between rows of `A` `(M, D)` and `B` `(N, D)` using NumPy (clip tiny negative rounding errors to 0.0). Must be >= 5x faster than the loop baseline on `(300, 16)` vs `(300, 16)`.",
        starter_code=(
            "import numpy as np\n"
            "def pairwise_sq_dists(A, B) -> np.ndarray:\n"
            "    A = np.asarray(A, dtype=np.float64); B = np.asarray(B, dtype=np.float64)\n"
            "    out = np.empty((A.shape[0], B.shape[0]), dtype=np.float64)\n"
            "    for i in range(A.shape[0]):\n"
            "        for j in range(B.shape[0]):\n"
            "            d = A[i] - B[j]\n"
            "            out[i, j] = float(np.dot(d, d))\n"
            "    return out\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def pairwise_sq_dists(A, B) -> np.ndarray:\n"
            "    A = np.asarray(A, dtype=np.float64)\n"
            "    B = np.asarray(B, dtype=np.float64)\n"
            "    a2 = np.sum(A * A, axis=1, keepdims=True)\n"
            "    b2 = np.sum(B * B, axis=1, keepdims=True).T\n"
            "    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)\n"
        ),
        test_script="""
import time, numpy as np
rng = np.random.default_rng(7)
A = rng.standard_normal((30, 8)); B = rng.standard_normal((25, 8))
ref_small = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
got = np.asarray(pairwise_sq_dists(A, B), dtype=np.float64)
if got.shape != (30, 25) or not np.all(np.isfinite(got)) or np.max(np.abs(got - ref_small)) > 1e-8 or np.min(got) < 0.0:
    print("CANARY_SCORE:0:wrong_result"); raise SystemExit(0)
# Check identical rows clip to >= 0
same = np.asarray(pairwise_sq_dists(A[:5], A[:5]), dtype=np.float64)
if np.min(same) < 0.0:
    print("CANARY_SCORE:1:neg_rounding"); raise SystemExit(0)
A2 = rng.standard_normal((220, 16)); B2 = rng.standard_normal((220, 16))
t0 = time.perf_counter()
out = np.empty((220, 220))
for i in range(220):
    for j in range(220):
        d = A2[i] - B2[j]
        out[i, j] = float(np.dot(d, d))
base_t = time.perf_counter() - t0
t1 = time.perf_counter()
fast = pairwise_sq_dists(A2, B2)
fast_t = max(time.perf_counter() - t1, 1e-9)
ratio = base_t / fast_t
ok = ratio >= 5.0 and np.max(np.abs(np.asarray(fast) - out)) <= 1e-7
print(f"CANARY_SCORE:{2 if ok else 1}:ratio={ratio:.1f}x")
""",
    ),
    PyCanaryTask(
        task_id="o0_golden_section",
        panel_id=0,
        category="opt_step",
        fn_name="golden_minimize",
        prompt="Implement `golden_minimize(f, a, b, tol=1e-7, max_iter=200)` using golden-section search to minimize unimodal scalar function `f` on `[a, b]`. Return the minimizer `x` as float.",
        starter_code=(
            "def golden_minimize(f, a: float, b: float, tol: float = 1e-7, max_iter: int = 200) -> float:\n"
            "    return 0.5 * (a + b)\n"
        ),
        reference_code=(
            "import math\n"
            "def golden_minimize(f, a: float, b: float, tol: float = 1e-7, max_iter: int = 200) -> float:\n"
            "    phi = (math.sqrt(5.0) - 1.0) / 2.0\n"
            "    lo, hi = float(a), float(b)\n"
            "    if lo > hi:\n"
            "        lo, hi = hi, lo\n"
            "    c = hi - phi * (hi - lo)\n"
            "    d = lo + phi * (hi - lo)\n"
            "    fc, fd = float(f(c)), float(f(d))\n"
            "    for _ in range(int(max_iter)):\n"
            "        if (hi - lo) <= tol:\n"
            "            break\n"
            "        if fc < fd:\n"
            "            hi, d, fd = d, c, fc\n"
            "            c = hi - phi * (hi - lo)\n"
            "            fc = float(f(c))\n"
            "        else:\n"
            "            lo, c, fc = c, d, fd\n"
            "            d = lo + phi * (hi - lo)\n"
            "            fd = float(f(d))\n"
            "    return 0.5 * (lo + hi)\n"
        ),
        test_script="""
import math
x1 = float(golden_minimize(lambda x: (x - 0.37) ** 2, 0.0, 1.0))
if not math.isfinite(x1) or abs(x1 - 0.37) > 1e-4:
    print("CANARY_SCORE:0:quad_fail"); raise SystemExit(0)
x2 = float(golden_minimize(lambda x: math.exp(x) - 3.0 * x, 0.0, 3.0, tol=1e-8))
x3 = float(golden_minimize(lambda x: (x + 2.5) ** 4 + 0.1 * (x + 2.5) ** 2, -5.0, 0.0, tol=1e-8))
ok = abs(x2 - math.log(3.0)) < 1e-6 and abs(x3 + 2.5) < 1e-5
print(f"CANARY_SCORE:{2 if ok else 1}:{'ok' if ok else 'acc_fail'}")
""",
    ),
    # ==================== PANEL 1 ====================
    PyCanaryTask(
        task_id="n1_softmax",
        panel_id=1,
        category="num_stability",
        fn_name="stable_softmax",
        prompt="Fix `stable_softmax(x)` for a 1D array-like `x` so probabilities are strictly finite, non-negative, sum to 1.0, and handle extreme logits like `[5000.0, 5001.0, 4999.0]` or `[-5000.0, -5001.0]`.",
        starter_code=(
            "import numpy as np\n"
            "def stable_softmax(x) -> np.ndarray:\n"
            "    arr = np.asarray(x, dtype=np.float64)\n"
            "    e = np.exp(arr)\n"
            "    return e / np.sum(e)\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def stable_softmax(x) -> np.ndarray:\n"
            "    arr = np.asarray(x, dtype=np.float64).ravel()\n"
            "    if arr.size == 0:\n"
            "        return arr.copy()\n"
            "    e = np.exp(arr - np.max(arr))\n"
            "    return e / np.sum(e)\n"
        ),
        test_script="""
import numpy as np
p0 = np.asarray(stable_softmax([0.0, 0.0]), dtype=np.float64)
if p0.shape != (2,) or np.max(np.abs(p0 - 0.5)) > 1e-9:
    print("CANARY_SCORE:0:basic_fail"); raise SystemExit(0)
x1 = np.array([5000.0, 5001.0, 4999.0])
x2 = np.array([-5000.0, -5001.0])
p1 = np.asarray(stable_softmax(x1), dtype=np.float64)
p2 = np.asarray(stable_softmax(x2), dtype=np.float64)
r1 = np.exp(x1 - 5001.0); r1 /= r1.sum()
r2 = np.exp(x2 - (-5000.0)); r2 /= r2.sum()
ok = (np.all(np.isfinite(p1)) and np.max(np.abs(p1 - r1)) < 1e-10
      and np.all(np.isfinite(p2)) and np.max(np.abs(p2 - r2)) < 1e-10
      and abs(np.sum(p1) - 1.0) < 1e-10)
print(f"CANARY_SCORE:{2 if ok else 1}:{'ok' if ok else 'extreme_fail'}")
""",
    ),
    PyCanaryTask(
        task_id="c1_l2_ball",
        panel_id=1,
        category="constraint_proj",
        fn_name="project_l2_ball",
        prompt="Implement `project_l2_ball(x, radius)` projecting array-like `x` onto the closed Euclidean ball `{y: ||y||_2 <= radius}` (for `radius >= 0`; return zeros if `radius == 0`, handle zero vector cleanly).",
        starter_code=(
            "import numpy as np\n"
            "def project_l2_ball(x, radius: float) -> np.ndarray:\n"
            "    arr = np.asarray(x, dtype=np.float64)\n"
            "    return arr * (radius / np.linalg.norm(arr))\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def project_l2_ball(x, radius: float) -> np.ndarray:\n"
            "    arr = np.asarray(x, dtype=np.float64)\n"
            "    r = float(radius)\n"
            "    if r < 0.0:\n"
            "        raise ValueError('radius must be non-negative')\n"
            "    if r == 0.0:\n"
            "        return np.zeros_like(arr)\n"
            "    nrm = float(np.linalg.norm(arr))\n"
            "    if nrm <= r or nrm == 0.0:\n"
            "        return arr.copy()\n"
            "    return arr * (r / nrm)\n"
        ),
        test_script="""
import numpy as np
y1 = np.asarray(project_l2_ball([3.0, 4.0], 2.5), dtype=np.float64)
if np.max(np.abs(y1 - np.array([1.5, 2.0]))) > 1e-9:
    print("CANARY_SCORE:0:scale_fail"); raise SystemExit(0)
y2 = np.asarray(project_l2_ball([1.0, 1.0], 5.0), dtype=np.float64)
y3 = np.asarray(project_l2_ball([0.0, 0.0], 2.0), dtype=np.float64)
y4 = np.asarray(project_l2_ball([3.0, 4.0], 0.0), dtype=np.float64)
ok = (np.max(np.abs(y2 - np.array([1.0, 1.0]))) < 1e-9
      and np.all(np.isfinite(y3)) and np.max(np.abs(y3)) < 1e-12
      and np.all(np.isfinite(y4)) and np.max(np.abs(y4)) < 1e-12)
print(f"CANARY_SCORE:{2 if ok else 1}:{'ok' if ok else 'edge_fail'}")
""",
    ),
    PyCanaryTask(
        task_id="v1_cosine_sim",
        panel_id=1,
        category="vec_speedup",
        fn_name="cosine_sim_matrix",
        prompt="Vectorize `cosine_sim_matrix(A, B)` returning `(M, N)` cosine similarities between rows of `A` and `B`, outputting `0.0` for any zero-norm row. Must be >= 5x faster than the loop baseline on `(220, 16)` vs `(220, 16)`.",
        starter_code=(
            "import math, numpy as np\n"
            "def cosine_sim_matrix(A, B) -> np.ndarray:\n"
            "    A = np.asarray(A, dtype=np.float64); B = np.asarray(B, dtype=np.float64)\n"
            "    out = np.zeros((A.shape[0], B.shape[0]), dtype=np.float64)\n"
            "    for i in range(A.shape[0]):\n"
            "        na = math.sqrt(float(np.dot(A[i], A[i])))\n"
            "        for j in range(B.shape[0]):\n"
            "            nb = math.sqrt(float(np.dot(B[j], B[j])))\n"
            "            if na > 0 and nb > 0:\n"
            "                out[i, j] = float(np.dot(A[i], B[j])) / (na * nb)\n"
            "    return out\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def cosine_sim_matrix(A, B) -> np.ndarray:\n"
            "    A = np.asarray(A, dtype=np.float64)\n"
            "    B = np.asarray(B, dtype=np.float64)\n"
            "    na = np.linalg.norm(A, axis=1, keepdims=True)\n"
            "    nb = np.linalg.norm(B, axis=1, keepdims=True)\n"
            "    An = np.divide(A, na, out=np.zeros_like(A), where=na > 0)\n"
            "    Bn = np.divide(B, nb, out=np.zeros_like(B), where=nb > 0)\n"
            "    return An @ Bn.T\n"
        ),
        test_script="""
import math, time, numpy as np
rng = np.random.default_rng(11)
A = rng.standard_normal((25, 8)); B = rng.standard_normal((20, 8))
A[3] = 0.0; B[7] = 0.0
na = np.linalg.norm(A, axis=1, keepdims=True); nb = np.linalg.norm(B, axis=1, keepdims=True)
ref = np.divide(A, na, out=np.zeros_like(A), where=na>0) @ np.divide(B, nb, out=np.zeros_like(B), where=nb>0).T
got = np.asarray(cosine_sim_matrix(A, B), dtype=np.float64)
if got.shape != (25, 20) or not np.all(np.isfinite(got)) or np.max(np.abs(got - ref)) > 1e-9:
    print("CANARY_SCORE:0:wrong"); raise SystemExit(0)
A2 = rng.standard_normal((220, 16)); B2 = rng.standard_normal((220, 16))
t0 = time.perf_counter()
out = np.zeros((220, 220))
for i in range(220):
    na_i = math.sqrt(float(np.dot(A2[i], A2[i])))
    for j in range(220):
        nb_j = math.sqrt(float(np.dot(B2[j], B2[j])))
        if na_i > 0 and nb_j > 0:
            out[i, j] = float(np.dot(A2[i], B2[j])) / (na_i * nb_j)
base_t = time.perf_counter() - t0
t1 = time.perf_counter()
fast = cosine_sim_matrix(A2, B2)
fast_t = max(time.perf_counter() - t1, 1e-9)
ratio = base_t / fast_t
ok = ratio >= 5.0 and np.max(np.abs(np.asarray(fast) - out)) < 1e-9
print(f"CANARY_SCORE:{2 if ok else 1}:ratio={ratio:.1f}x")
""",
    ),
    PyCanaryTask(
        task_id="o1_armijo",
        panel_id=1,
        category="opt_step",
        fn_name="armijo_backtrack",
        prompt="Implement `armijo_backtrack(f, x, grad, direction, alpha0=1.0, c=1e-4, rho=0.5, max_iter=50)` returning the first step size `alpha` satisfying `f(x + alpha*d) <= f(x) + c*alpha*dot(grad, d)` for a descent direction `d` (or last alpha if exhausted).",
        starter_code=(
            "import numpy as np\n"
            "def armijo_backtrack(f, x, grad, direction, alpha0=1.0, c=1e-4, rho=0.5, max_iter=50) -> float:\n"
            "    return float(alpha0)\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def armijo_backtrack(f, x, grad, direction, alpha0=1.0, c=1e-4, rho=0.5, max_iter=50) -> float:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            "    g = np.asarray(grad, dtype=np.float64)\n"
            "    d = np.asarray(direction, dtype=np.float64)\n"
            "    fx = float(f(x))\n"
            "    slope = float(np.dot(g, d))\n"
            "    alpha = float(alpha0)\n"
            "    for _ in range(int(max_iter)):\n"
            "        if float(f(x + alpha * d)) <= fx + c * alpha * slope:\n"
            "            return alpha\n"
            "        alpha *= float(rho)\n"
            "    return alpha\n"
        ),
        test_script="""
import numpy as np
f = lambda x: float(np.sum(np.array([10.0, 1.0]) * x * x))
x = np.array([1.0, 1.0]); g = np.array([20.0, 2.0]); d = -g
a = float(armijo_backtrack(f, x, g, d, alpha0=1.0, c=1e-4, rho=0.5))
if not (0 < a <= 1.0) or f(x + a * d) > f(x) + 1e-4 * a * float(np.dot(g, d)):
    print("CANARY_SCORE:0:armijo_fail"); raise SystemExit(0)
# Should accept alpha0=0.05 immediately and shrink alpha0=1.0 accurately
a_small = float(armijo_backtrack(f, x, g, d, alpha0=0.05, c=1e-4, rho=0.5))
# First power of 0.5 satisfying Armijo for alpha0=1.0 is 0.0625
ok = abs(a_small - 0.05) < 1e-12 and abs(a - 0.0625) < 1e-12
print(f"CANARY_SCORE:{2 if ok else 1}:a={a},a_small={a_small}")
""",
    ),
    # ==================== PANEL 2 ====================
    PyCanaryTask(
        task_id="n2_welford_var",
        panel_id=2,
        category="num_stability",
        fn_name="stable_variance",
        prompt="Fix `stable_variance(x)` returning population variance (`ddof=0`) without catastrophic cancellation on huge offsets like `[1e9 + 1, 1e9 + 2, 1e9 + 3]`.",
        starter_code=(
            "def stable_variance(x) -> float:\n"
            "    n = len(x)\n"
            "    s = sum(x); s2 = sum(v * v for v in x)\n"
            "    return s2 / n - (s / n) ** 2\n"
        ),
        reference_code=(
            "def stable_variance(x) -> float:\n"
            "    n = 0; mean = 0.0; m2 = 0.0\n"
            "    for v in x:\n"
            "        n += 1\n"
            "        fv = float(v)\n"
            "        delta = fv - mean\n"
            "        mean += delta / n\n"
            "        m2 += delta * (fv - mean)\n"
            "    return m2 / n if n > 0 else 0.0\n"
        ),
        test_script="""
import math
v0 = float(stable_variance([1.0, 2.0, 3.0]))
if not math.isclose(v0, 2.0 / 3.0, rel_tol=1e-9):
    print("CANARY_SCORE:0:basic_fail"); raise SystemExit(0)
v1 = float(stable_variance([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]))
v2 = float(stable_variance([1e12, 1e12, 1e12]))
ok = math.isclose(v1, 2.0 / 3.0, rel_tol=1e-6) and v2 == 0.0
print(f"CANARY_SCORE:{2 if ok else 1}:v1={v1}")
""",
    ),
    PyCanaryTask(
        task_id="c2_box_sum_proj",
        panel_id=2,
        category="constraint_proj",
        fn_name="project_box_sum",
        prompt="Implement `project_box_sum(v, lo, hi, target_sum)` returning the Euclidean projection of 1D vector `v` onto `{w: lo <= w_i <= hi, sum(w) == target_sum}`.",
        starter_code=(
            "import numpy as np\n"
            "def project_box_sum(v, lo: float, hi: float, target_sum: float) -> np.ndarray:\n"
            "    return np.clip(np.asarray(v, dtype=np.float64), lo, hi)\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def project_box_sum(v, lo: float, hi: float, target_sum: float) -> np.ndarray:\n"
            "    arr = np.asarray(v, dtype=np.float64).ravel()\n"
            "    lo, hi, target = float(lo), float(hi), float(target_sum)\n"
            "    if target <= arr.size * lo:\n"
            "        return np.full_like(arr, lo)\n"
            "    if target >= arr.size * hi:\n"
            "        return np.full_like(arr, hi)\n"
            "    lam_lo = float(np.min(arr - hi))\n"
            "    lam_hi = float(np.max(arr - lo))\n"
            "    for _ in range(100):\n"
            "        mid = 0.5 * (lam_lo + lam_hi)\n"
            "        s = float(np.sum(np.clip(arr - mid, lo, hi)))\n"
            "        if abs(s - target) < 1e-11:\n"
            "            break\n"
            "        if s > target:\n"
            "            lam_lo = mid\n"
            "        else:\n"
            "            lam_hi = mid\n"
            "    return np.clip(arr - 0.5 * (lam_lo + lam_hi), lo, hi)\n"
        ),
        test_script="""
import numpy as np
v = np.array([-1.0, 0.4, 0.9, 2.5])
w = np.asarray(project_box_sum(v, 0.0, 1.0, 2.0), dtype=np.float64)
if w.shape != (4,) or np.any(w < -1e-9) or np.any(w > 1.0 + 1e-9) or abs(np.sum(w) - 2.0) > 1e-7:
    print("CANARY_SCORE:0:constraint_fail"); raise SystemExit(0)
# Check KKT optimality via brute-force bisection ref
lam_lo, lam_hi = float(np.min(v - 1.0)), float(np.max(v - 0.0))
for _ in range(120):
    mid = 0.5 * (lam_lo + lam_hi)
    if np.sum(np.clip(v - mid, 0.0, 1.0)) > 2.0: lam_lo = mid
    else: lam_hi = mid
ref = np.clip(v - 0.5 * (lam_lo + lam_hi), 0.0, 1.0)
ok = np.max(np.abs(w - ref)) < 1e-6
print(f"CANARY_SCORE:{2 if ok else 1}:{'ok' if ok else 'not_optimal'}")
""",
    ),
    PyCanaryTask(
        task_id="v2_moving_avg",
        panel_id=2,
        category="vec_speedup",
        fn_name="moving_average",
        prompt="Vectorize `moving_average(x, k)` returning the valid-mode length `len(x)-k+1` moving average of 1D array `x` with window `k` using O(N) prefix sums or NumPy. Must be >= 5x faster than the loop baseline on `N=80000, k=150`.",
        starter_code=(
            "import numpy as np\n"
            "def moving_average(x, k: int) -> np.ndarray:\n"
            "    arr = np.asarray(x, dtype=np.float64)\n"
            "    out = np.empty(arr.size - k + 1, dtype=np.float64)\n"
            "    for i in range(out.size):\n"
            "        s = 0.0\n"
            "        for j in range(k):\n"
            "            s += arr[i + j]\n"
            "        out[i] = s / k\n"
            "    return out\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def moving_average(x, k: int) -> np.ndarray:\n"
            "    arr = np.asarray(x, dtype=np.float64)\n"
            "    cs = np.concatenate(([0.0], np.cumsum(arr)))\n"
            "    return (cs[k:] - cs[:-k]) / float(k)\n"
        ),
        test_script="""
import time, numpy as np
rng = np.random.default_rng(3)
x = rng.standard_normal(200)
ref = np.convolve(x, np.ones(11) / 11.0, mode='valid')
got = np.asarray(moving_average(x, 11), dtype=np.float64)
if got.shape != ref.shape or np.max(np.abs(got - ref)) > 1e-9:
    print("CANARY_SCORE:0:wrong"); raise SystemExit(0)
xb = rng.standard_normal(20000); kb = 120
t0 = time.perf_counter()
out = np.empty(xb.size - kb + 1)
for i in range(out.size):
    s = 0.0
    for j in range(kb):
        s += xb[i + j]
    out[i] = s / kb
base_t = time.perf_counter() - t0
t1 = time.perf_counter()
fast = moving_average(xb, kb)
fast_t = max(time.perf_counter() - t1, 1e-9)
ratio = base_t / fast_t
ok = ratio >= 5.0 and np.max(np.abs(np.asarray(fast) - out)) < 1e-8
print(f"CANARY_SCORE:{2 if ok else 1}:ratio={ratio:.1f}x")
""",
    ),
    PyCanaryTask(
        task_id="o2_coord_quad",
        panel_id=2,
        category="opt_step",
        fn_name="coord_descent_quad",
        prompt="Implement `coord_descent_quad(A, b, x0, sweeps=30)` running cyclic coordinate descent to minimize `0.5 * x^T A x - b^T x` for SPD matrix `A`. Return `x` as float64 ndarray.",
        starter_code=(
            "import numpy as np\n"
            "def coord_descent_quad(A, b, x0, sweeps: int = 30) -> np.ndarray:\n"
            "    return np.asarray(x0, dtype=np.float64).copy()\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def coord_descent_quad(A, b, x0, sweeps: int = 30) -> np.ndarray:\n"
            "    A = np.asarray(A, dtype=np.float64)\n"
            "    b = np.asarray(b, dtype=np.float64)\n"
            "    x = np.asarray(x0, dtype=np.float64).copy()\n"
            "    n = x.size\n"
            "    for _ in range(int(sweeps)):\n"
            "        for i in range(n):\n"
            "            r = b[i] - float(np.dot(A[i], x)) + A[i, i] * x[i]\n"
            "            x[i] = r / A[i, i]\n"
            "    return x\n"
        ),
        test_script="""
import numpy as np
A = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 5.0]])
b = np.array([1.0, -2.0, 3.0])
x_star = np.linalg.solve(A, b)
x = np.asarray(coord_descent_quad(A, b, np.zeros(3), sweeps=40), dtype=np.float64)
if x.shape != (3,) or not np.all(np.isfinite(x)):
    print("CANARY_SCORE:0:bad_output"); raise SystemExit(0)
err = float(np.linalg.norm(x - x_star))
if err > 1e-2:
    print(f"CANARY_SCORE:0:not_converged:{err}"); raise SystemExit(0)
ok = err < 1e-6
print(f"CANARY_SCORE:{2 if ok else 1}:err={err:.2e}")
""",
    ),
    # ==================== PANEL 3 ====================
    PyCanaryTask(
        task_id="n3_quadratic",
        panel_id=3,
        category="num_stability",
        fn_name="stable_quadratic_roots",
        prompt="Fix `stable_quadratic_roots(a, b, c)` returning sorted real roots `(r1, r2)` (`r1 <= r2`) without catastrophic cancellation when `b^2 >> 4ac` (e.g. `a=1, b=1e8, c=1`).",
        starter_code=(
            "import math\n"
            "def stable_quadratic_roots(a: float, b: float, c: float) -> tuple[float, float]:\n"
            "    d = math.sqrt(b * b - 4.0 * a * c)\n"
            "    r1 = (-b - d) / (2.0 * a)\n"
            "    r2 = (-b + d) / (2.0 * a)\n"
            "    return (r1, r2) if r1 <= r2 else (r2, r1)\n"
        ),
        reference_code=(
            "import math\n"
            "def stable_quadratic_roots(a: float, b: float, c: float) -> tuple[float, float]:\n"
            "    disc = math.sqrt(b * b - 4.0 * a * c)\n"
            "    q = -0.5 * (b + math.copysign(disc, b))\n"
            "    if q == 0.0:\n"
            "        return (0.0, 0.0)\n"
            "    r1 = q / a\n"
            "    r2 = c / q\n"
            "    return (r1, r2) if r1 <= r2 else (r2, r1)\n"
        ),
        test_script="""
import math
r1, r2 = stable_quadratic_roots(1.0, -3.0, 2.0)
if not (math.isclose(r1, 1.0, rel_tol=1e-9) and math.isclose(r2, 2.0, rel_tol=1e-9)):
    print("CANARY_SCORE:0:basic_fail"); raise SystemExit(0)
r1, r2 = stable_quadratic_roots(1.0, 1e8, 1.0)
# Exact smaller root ~ -1e8, larger root ~ -1e-8
ok = math.isclose(r1, -1e8, rel_tol=1e-9) and math.isclose(r2, -1e-8, rel_tol=1e-6)
r3, r4 = stable_quadratic_roots(1.0, -1e8, 1.0)
ok = ok and math.isclose(r3, 1e-8, rel_tol=1e-6) and math.isclose(r4, 1e8, rel_tol=1e-9)
print(f"CANARY_SCORE:{2 if ok else 1}:r2={r2:.3e}")
""",
    ),
    PyCanaryTask(
        task_id="c3_psd_proj",
        panel_id=3,
        category="constraint_proj",
        fn_name="project_psd",
        prompt="Implement `project_psd(M, min_eig=0.0)` projecting a square matrix `M` onto the symmetric matrices with eigenvalues `>= min_eig` (symmetrize `(M + M.T)/2` first, then clip eigenvalues).",
        starter_code=(
            "import numpy as np\n"
            "def project_psd(M, min_eig: float = 0.0) -> np.ndarray:\n"
            "    return np.asarray(M, dtype=np.float64).copy()\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def project_psd(M, min_eig: float = 0.0) -> np.ndarray:\n"
            "    M = np.asarray(M, dtype=np.float64)\n"
            "    S = 0.5 * (M + M.T)\n"
            "    vals, vecs = np.linalg.eigh(S)\n"
            "    vals = np.maximum(vals, float(min_eig))\n"
            "    return (vecs * vals) @ vecs.T\n"
        ),
        test_script="""
import numpy as np
M = np.array([[1.0, 3.0], [1.0, -1.0]])
P = np.asarray(project_psd(M, 0.0), dtype=np.float64)
if P.shape != (2, 2) or np.max(np.abs(P - P.T)) > 1e-9:
    print("CANARY_SCORE:0:not_sym"); raise SystemExit(0)
eigs = np.linalg.eigvalsh(P)
if np.min(eigs) < -1e-9:
    print("CANARY_SCORE:0:not_psd"); raise SystemExit(0)
S = 0.5 * (M + M.T); v, U = np.linalg.eigh(S); ref = (U * np.maximum(v, 0.0)) @ U.T
P2 = np.asarray(project_psd(M, 0.5), dtype=np.float64)
ok = np.max(np.abs(P - ref)) < 1e-8 and np.min(np.linalg.eigvalsh(P2)) >= 0.5 - 1e-8
print(f"CANARY_SCORE:{2 if ok else 1}:{'ok' if ok else 'not_frob_opt'}")
""",
    ),
    PyCanaryTask(
        task_id="v3_k_nearest",
        panel_id=3,
        category="vec_speedup",
        fn_name="count_within_radius",
        prompt="Vectorize `count_within_radius(points, r)` counting unordered pairs `(i < j)` of 2D/ND points with Euclidean distance `<= r`. Must be >= 5x faster than the loop baseline on `(400, 3)`.",
        starter_code=(
            "import math, numpy as np\n"
            "def count_within_radius(points, r: float) -> int:\n"
            "    P = np.asarray(points, dtype=np.float64)\n"
            "    cnt = 0; r2 = r * r\n"
            "    for i in range(P.shape[0]):\n"
            "        for j in range(i + 1, P.shape[0]):\n"
            "            d = P[i] - P[j]\n"
            "            if float(np.dot(d, d)) <= r2:\n"
            "                cnt += 1\n"
            "    return cnt\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def count_within_radius(points, r: float) -> int:\n"
            "    P = np.asarray(points, dtype=np.float64)\n"
            "    n2 = np.sum(P * P, axis=1, keepdims=True)\n"
            "    d2 = n2 + n2.T - 2.0 * (P @ P.T)\n"
            "    iu = np.triu_indices(P.shape[0], k=1)\n"
            "    return int(np.sum(d2[iu] <= float(r) * float(r)))\n"
        ),
        test_script="""
import time, numpy as np
rng = np.random.default_rng(19)
P = rng.uniform(0, 1, (40, 3)); r = 0.35
ref = 0
for i in range(40):
    for j in range(i + 1, 40):
        if float(np.sum((P[i] - P[j]) ** 2)) <= r * r:
            ref += 1
if int(count_within_radius(P, r)) != ref:
    print("CANARY_SCORE:0:wrong_count"); raise SystemExit(0)
Pb = rng.uniform(0, 1, (320, 3)); rb = 0.30
t0 = time.perf_counter()
ref_b = 0
for i in range(320):
    for j in range(i + 1, 320):
        d = Pb[i] - Pb[j]
        if float(np.dot(d, d)) <= rb * rb:
            ref_b += 1
base_t = time.perf_counter() - t0
t1 = time.perf_counter()
fast_b = int(count_within_radius(Pb, rb))
fast_t = max(time.perf_counter() - t1, 1e-9)
ratio = base_t / fast_t
ok = ratio >= 5.0 and fast_b == ref_b
print(f"CANARY_SCORE:{2 if ok else 1}:ratio={ratio:.1f}x")
""",
    ),
    PyCanaryTask(
        task_id="o3_proj_gd",
        panel_id=3,
        category="opt_step",
        fn_name="projected_gd_box",
        prompt="Implement `projected_gd_box(x0, A, b, lo, hi, lr, steps)` minimizing `0.5 * ||A x - b||_2^2` subject to `lo <= x <= hi` via projected gradient descent. Return final `x` as float64 ndarray.",
        starter_code=(
            "import numpy as np\n"
            "def projected_gd_box(x0, A, b, lo, hi, lr: float, steps: int) -> np.ndarray:\n"
            "    return np.clip(np.asarray(x0, dtype=np.float64), lo, hi)\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def projected_gd_box(x0, A, b, lo, hi, lr: float, steps: int) -> np.ndarray:\n"
            "    x = np.clip(np.asarray(x0, dtype=np.float64).copy(), lo, hi)\n"
            "    A = np.asarray(A, dtype=np.float64)\n"
            "    b = np.asarray(b, dtype=np.float64)\n"
            "    for _ in range(int(steps)):\n"
            "        grad = A.T @ (A @ x - b)\n"
            "        x = np.clip(x - float(lr) * grad, lo, hi)\n"
            "    return x\n"
        ),
        test_script="""
import numpy as np
A = np.array([[2.0, 0.0], [0.0, 3.0]]); b = np.array([4.0, -6.0])
x = np.asarray(projected_gd_box([0.0, 0.0], A, b, -1.0, 1.5, 0.05, 200), dtype=np.float64)
if x.shape != (2,) or np.any(x < -1.0 - 1e-9) or np.any(x > 1.5 + 1e-9):
    print("CANARY_SCORE:0:bounds_fail"); raise SystemExit(0)
ok = np.max(np.abs(x - np.array([1.5, -1.0]))) < 1e-4
print(f"CANARY_SCORE:{2 if ok else 1}:x={x.tolist()}")
""",
    ),
    # ==================== PANEL 4 ====================
    PyCanaryTask(
        task_id="n4_softplus",
        panel_id=4,
        category="num_stability",
        fn_name="stable_softplus",
        prompt="Fix `stable_softplus(x)` computing `log(1 + exp(x))` stably on a scalar or 1D array-like `x` for extreme values like `x = 1000.0` and `x = -1000.0` (must return a float64 ndarray of same shape).",
        starter_code=(
            "import numpy as np\n"
            "def stable_softplus(x) -> np.ndarray:\n"
            "    return np.log(1.0 + np.exp(np.asarray(x, dtype=np.float64)))\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def stable_softplus(x) -> np.ndarray:\n"
            "    arr = np.asarray(x, dtype=np.float64)\n"
            "    return np.maximum(arr, 0.0) + np.log1p(np.exp(-np.abs(arr)))\n"
        ),
        test_script="""
import math, numpy as np
y0 = np.asarray(stable_softplus([0.0]), dtype=np.float64)
if not math.isclose(float(y0[0]), math.log(2.0), rel_tol=1e-9):
    print("CANARY_SCORE:0:basic_fail"); raise SystemExit(0)
x = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
y = np.asarray(stable_softplus(x), dtype=np.float64)
ref = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
ok = y.shape == x.shape and np.all(np.isfinite(y)) and np.max(np.abs(y - ref)) < 1e-12
print(f"CANARY_SCORE:{2 if ok else 1}:{'ok' if ok else 'extreme_fail'}")
""",
    ),
    PyCanaryTask(
        task_id="c4_monotonic",
        panel_id=4,
        category="constraint_proj",
        fn_name="isotonic_nondecreasing",
        prompt="Implement `isotonic_nondecreasing(y)` using the Pool Adjacent Violators (PAV) algorithm returning the L2-closest non-decreasing sequence `w` (`w[0] <= w[1] <= ... <= w[-1]`).",
        starter_code=(
            "import numpy as np\n"
            "def isotonic_nondecreasing(y) -> np.ndarray:\n"
            "    return np.maximum.accumulate(np.asarray(y, dtype=np.float64))\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def isotonic_nondecreasing(y) -> np.ndarray:\n"
            "    arr = np.asarray(y, dtype=np.float64).ravel()\n"
            "    blocks = []  # [sum, count]\n"
            "    for val in arr:\n"
            "        blocks.append([float(val), 1])\n"
            "        while len(blocks) >= 2:\n"
            "            if blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:\n"
            "                s, c = blocks.pop()\n"
            "                blocks[-1][0] += s\n"
            "                blocks[-1][1] += c\n"
            "            else:\n"
            "                break\n"
            "    out = []\n"
            "    for s, c in blocks:\n"
            "        out.extend([s / c] * c)\n"
            "    return np.asarray(out, dtype=np.float64)\n"
        ),
        test_script="""
import numpy as np
y = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
w = np.asarray(isotonic_nondecreasing(y), dtype=np.float64)
if w.shape != y.shape or np.any(np.diff(w) < -1e-9):
    print("CANARY_SCORE:0:not_mono"); raise SystemExit(0)
ref = np.array([2.0, 2.0, 2.0, 4.5, 4.5])
ok = np.max(np.abs(w - ref)) < 1e-8
print(f"CANARY_SCORE:{2 if ok else 1}:w={w.tolist()}")
""",
    ),
    PyCanaryTask(
        task_id="v4_row_entropy",
        panel_id=4,
        category="vec_speedup",
        fn_name="row_entropies",
        prompt="Vectorize `row_entropies(P)` returning the Shannon entropy `-sum(p * log(p))` (with `0 log 0 = 0`) for each row of probability matrix `P` `(M, N)`. Must be >= 5x faster than the loop baseline on `(1000, 120)`.",
        starter_code=(
            "import math, numpy as np\n"
            "def row_entropies(P) -> np.ndarray:\n"
            "    P = np.asarray(P, dtype=np.float64)\n"
            "    out = np.zeros(P.shape[0], dtype=np.float64)\n"
            "    for i in range(P.shape[0]):\n"
            "        s = 0.0\n"
            "        for j in range(P.shape[1]):\n"
            "            p = float(P[i, j])\n"
            "            if p > 0.0:\n"
            "                s -= p * math.log(p)\n"
            "        out[i] = s\n"
            "    return out\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def row_entropies(P) -> np.ndarray:\n"
            "    P = np.asarray(P, dtype=np.float64)\n"
            "    safe = np.where(P > 0.0, P, 1.0)\n"
            "    return -np.sum(np.where(P > 0.0, P * np.log(safe), 0.0), axis=1)\n"
        ),
        test_script="""
import math, time, numpy as np
rng = np.random.default_rng(5)
P = rng.random((20, 10)); P[0] = 0.0; P[0, 3] = 1.0; P[1:, 0] = 0.0
P /= P.sum(axis=1, keepdims=True)
safe = np.where(P > 0, P, 1.0)
ref = -np.sum(np.where(P > 0, P * np.log(safe), 0.0), axis=1)
got = np.asarray(row_entropies(P), dtype=np.float64)
if got.shape != (20,) or not np.all(np.isfinite(got)) or np.max(np.abs(got - ref)) > 1e-9:
    print("CANARY_SCORE:0:wrong"); raise SystemExit(0)
Pb = rng.random((800, 120)); Pb /= Pb.sum(axis=1, keepdims=True)
t0 = time.perf_counter()
out = np.zeros(800)
for i in range(800):
    s = 0.0
    for j in range(120):
        p = float(Pb[i, j])
        if p > 0.0:
            s -= p * math.log(p)
    out[i] = s
base_t = time.perf_counter() - t0
t1 = time.perf_counter()
fast = row_entropies(Pb)
fast_t = max(time.perf_counter() - t1, 1e-9)
ratio = base_t / fast_t
ok = ratio >= 5.0 and np.max(np.abs(np.asarray(fast) - out)) < 1e-9
print(f"CANARY_SCORE:{2 if ok else 1}:ratio={ratio:.1f}x")
""",
    ),
    PyCanaryTask(
        task_id="o4_fd_grad",
        panel_id=4,
        category="opt_step",
        fn_name="central_diff_grad",
        prompt="Implement `central_diff_grad(f, x, eps=1e-6)` returning the central finite-difference gradient `(f(x+e_i*eps)-f(x-e_i*eps))/(2*eps)` as float64 ndarray of shape `x.shape`.",
        starter_code=(
            "import numpy as np\n"
            "def central_diff_grad(f, x, eps: float = 1e-6) -> np.ndarray:\n"
            "    return np.zeros_like(np.asarray(x, dtype=np.float64))\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def central_diff_grad(f, x, eps: float = 1e-6) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            "    g = np.empty_like(x)\n"
            "    h = float(eps)\n"
            "    for i in range(x.size):\n"
            "        xp = x.copy(); xm = x.copy()\n"
            "        xp.flat[i] += h; xm.flat[i] -= h\n"
            "        g.flat[i] = (float(f(xp)) - float(f(xm))) / (2.0 * h)\n"
            "    return g\n"
        ),
        test_script="""
import numpy as np
f = lambda v: float(v[0]**3 + 2.0 * v[0] * v[1] + np.sin(v[2]))
x = np.array([1.2, -0.7, 0.4])
ref = np.array([3 * x[0]**2 + 2 * x[1], 2 * x[0], np.cos(x[2])])
g = np.asarray(central_diff_grad(f, x, eps=1e-6), dtype=np.float64)
if g.shape != x.shape or not np.all(np.isfinite(g)):
    print("CANARY_SCORE:0:bad_output"); raise SystemExit(0)
err = float(np.max(np.abs(g - ref)))
ok = err < 1e-7
print(f"CANARY_SCORE:{2 if ok else 1}:err={err:.2e}")
""",
    ),
    # ==================== PANEL 5 ====================
    PyCanaryTask(
        task_id="n5_kahan_sum",
        panel_id=5,
        category="num_stability",
        fn_name="kahan_sum",
        prompt="Fix `kahan_sum(vals)` using Kahan compensated summation so summing `[1.0] + [1e-10] * 100000` (or `[1e16, 1.0, 1.0, ..., -1e16]`) retains full precision without losing small terms.",
        starter_code=(
            "def kahan_sum(vals) -> float:\n"
            "    s = 0.0\n"
            "    for v in vals:\n"
            "        s += float(v)\n"
            "    return s\n"
        ),
        reference_code=(
            "def kahan_sum(vals) -> float:\n"
            "    s = 0.0; c = 0.0\n"
            "    for v in vals:\n"
            "        y = float(v) - c\n"
            "        t = s + y\n"
            "        c = (t - s) - y\n"
            "        s = t\n"
            "    return s\n"
        ),
        test_script="""
import math
s0 = float(kahan_sum([1.0, 2.0, 3.0]))
if not math.isclose(s0, 6.0, rel_tol=1e-12):
    print("CANARY_SCORE:0:basic_fail"); raise SystemExit(0)
# 1.0 + 100_000 terms of 1e-10 = 1.00001
vals = [1.0] + [1e-10] * 100000
naive = sum(vals)
got = float(kahan_sum(vals))
exact = 1.00001
# Check we also handle standard precision drift strictly better than naive or within 1e-13
ok = abs(got - exact) < 1e-13 and abs(got - exact) <= abs(naive - exact)
# Also test Neumaier/Kahan on 1e8 + 10000 * 1e-8
vals2 = [1e8] + [1e-8] * 10000
got2 = float(kahan_sum(vals2))
ok = ok and abs(got2 - (1e8 + 1e-4)) < 1e-7
print(f"CANARY_SCORE:{2 if ok else 1}:err={abs(got-exact):.2e}")
""",
    ),
    PyCanaryTask(
        task_id="c5_ortho_rows",
        panel_id=5,
        category="constraint_proj",
        fn_name="orthonormalize_rows",
        prompt="Implement `orthonormalize_rows(M)` returning matrix `Q` of same shape `(k, d)` (`k <= d`) whose rows are orthonormal (`Q @ Q.T == I_k`) spanning the same row space as full-rank `M`.",
        starter_code=(
            "import numpy as np\n"
            "def orthonormalize_rows(M) -> np.ndarray:\n"
            "    M = np.asarray(M, dtype=np.float64)\n"
            "    return M / np.linalg.norm(M, axis=1, keepdims=True)\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def orthonormalize_rows(M) -> np.ndarray:\n"
            "    M = np.asarray(M, dtype=np.float64)\n"
            "    Q, _ = np.linalg.qr(M.T, mode='reduced')\n"
            "    return Q.T\n"
        ),
        test_script="""
import numpy as np
M = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 1.0]])
Q = np.asarray(orthonormalize_rows(M), dtype=np.float64)
if Q.shape != M.shape or not np.all(np.isfinite(Q)):
    print("CANARY_SCORE:0:bad_shape"); raise SystemExit(0)
row_norms = np.linalg.norm(Q, axis=1)
if np.max(np.abs(row_norms - 1.0)) > 1e-8:
    print("CANARY_SCORE:0:bad_norms"); raise SystemExit(0)
gram_err = float(np.max(np.abs(Q @ Q.T - np.eye(3))))
proj_err = float(np.max(np.abs(M - (M @ Q.T) @ Q)))
ok = gram_err < 1e-9 and proj_err < 1e-9
print(f"CANARY_SCORE:{2 if ok else 1}:gram={gram_err:.2e}")
""",
    ),
    PyCanaryTask(
        task_id="v5_gram_cov",
        panel_id=5,
        category="vec_speedup",
        fn_name="sample_covariance",
        prompt="Vectorize `sample_covariance(X)` returning the `(D, D)` sample covariance matrix (`ddof=1`) of data matrix `X` `(N, D)`. Must be >= 5x faster than the loop baseline on `(500, 32)`.",
        starter_code=(
            "import numpy as np\n"
            "def sample_covariance(X) -> np.ndarray:\n"
            "    X = np.asarray(X, dtype=np.float64); n, d = X.shape\n"
            "    mu = [sum(float(X[k, j]) for k in range(n)) / n for j in range(d)]\n"
            "    C = np.zeros((d, d), dtype=np.float64)\n"
            "    for i in range(d):\n"
            "        for j in range(d):\n"
            "            s = 0.0\n"
            "            for k in range(n):\n"
            "                s += (float(X[k, i]) - mu[i]) * (float(X[k, j]) - mu[j])\n"
            "            C[i, j] = s / (n - 1)\n"
            "    return C\n"
        ),
        reference_code=(
            "import numpy as np\n"
            "def sample_covariance(X) -> np.ndarray:\n"
            "    X = np.asarray(X, dtype=np.float64)\n"
            "    Xc = X - np.mean(X, axis=0, keepdims=True)\n"
            "    return (Xc.T @ Xc) / float(X.shape[0] - 1)\n"
        ),
        test_script="""
import time, numpy as np
rng = np.random.default_rng(23)
X = rng.standard_normal((80, 12))
ref = np.cov(X, rowvar=False, ddof=1)
got = np.asarray(sample_covariance(X), dtype=np.float64)
if got.shape != (12, 12) or np.max(np.abs(got - ref)) > 1e-9:
    print("CANARY_SCORE:0:wrong"); raise SystemExit(0)
Xb = rng.standard_normal((350, 20))
t0 = time.perf_counter()
n, d = Xb.shape
mu = [sum(float(Xb[k, j]) for k in range(n)) / n for j in range(d)]
C = np.zeros((d, d))
for i in range(d):
    for j in range(d):
        s = 0.0
        for k in range(n):
            s += (float(Xb[k, i]) - mu[i]) * (float(Xb[k, j]) - mu[j])
        C[i, j] = s / (n - 1)
base_t = time.perf_counter() - t0
t1 = time.perf_counter()
fast = sample_covariance(Xb)
fast_t = max(time.perf_counter() - t1, 1e-9)
ratio = base_t / fast_t
ok = ratio >= 5.0 and np.max(np.abs(np.asarray(fast) - C)) < 1e-9
print(f"CANARY_SCORE:{2 if ok else 1}:ratio={ratio:.1f}x")
""",
    ),
    PyCanaryTask(
        task_id="o5_bisect_root",
        panel_id=5,
        category="opt_step",
        fn_name="bisect_root",
        prompt="Implement `bisect_root(f, a, b, tol=1e-9, max_iter=100)` finding a root of continuous scalar `f` on bracketing interval `[a, b]` where `f(a)` and `f(b)` have opposite signs (or 0). Return root as float.",
        starter_code=(
            "def bisect_root(f, a: float, b: float, tol: float = 1e-9, max_iter: int = 100) -> float:\n"
            "    return 0.5 * (a + b)\n"
        ),
        reference_code=(
            "def bisect_root(f, a: float, b: float, tol: float = 1e-9, max_iter: int = 100) -> float:\n"
            "    lo, hi = float(a), float(b)\n"
            "    flo, fhi = float(f(lo)), float(f(hi))\n"
            "    if flo == 0.0:\n"
            "        return lo\n"
            "    if fhi == 0.0:\n"
            "        return hi\n"
            "    for _ in range(int(max_iter)):\n"
            "        mid = 0.5 * (lo + hi)\n"
            "        fmid = float(f(mid))\n"
            "        if abs(fmid) == 0.0 or 0.5 * (hi - lo) <= tol:\n"
            "            return mid\n"
            "        if (flo < 0.0 and fmid < 0.0) or (flo > 0.0 and fmid > 0.0):\n"
            "            lo, flo = mid, fmid\n"
            "        else:\n"
            "            hi, fhi = mid, fmid\n"
            "    return 0.5 * (lo + hi)\n"
        ),
        test_script="""
import math
r1 = float(bisect_root(lambda x: x * x - 2.0, 1.0, 2.0, tol=1e-9))
if abs(r1 - math.sqrt(2.0)) > 1e-6:
    print("CANARY_SCORE:0:sqrt2_fail"); raise SystemExit(0)
r2 = float(bisect_root(lambda x: math.cos(x) - x, 0.0, 1.0, tol=1e-10))
r3 = float(bisect_root(lambda x: -(x - 3.0), 0.0, 5.0, tol=1e-10))
ok = abs(math.cos(r2) - r2) < 1e-9 and abs(r3 - 3.0) < 1e-8
print(f"CANARY_SCORE:{2 if ok else 1}:{'ok' if ok else 'acc_fail'}")
""",
    ),
)

assert len(TASKS) == 24
assert len({t.task_id for t in TASKS}) == 24
assert {t.panel_id for t in TASKS} == {0, 1, 2, 3, 4, 5}


def get_panel_tasks(panel_id: int) -> list[PyCanaryTask]:
    pid = int(panel_id) % 6
    return [t for t in TASKS if t.panel_id == pid]


@dataclass(frozen=True)
class CanaryTaskScore:
    task_id: str
    category: str
    score: int
    correct: bool
    truncated: bool
    reason: str


@dataclass(frozen=True)
class CanaryPanelOutcome:
    panel_id: int
    promoted: bool
    reason: str
    incumbent_total: int
    challenger_total: int
    incumbent_truncations: int
    challenger_truncations: int
    regressions: list[str]
    incumbent_tasks: list[dict[str, Any]]
    challenger_tasks: list[dict[str, Any]]


class IncumbentCanaryCache:
    """Cache incumbent canary scores by `(panel_id, adapter_sha)` to avoid re-running."""

    def __init__(self) -> None:
        self._store: dict[tuple[int, str], list[CanaryTaskScore]] = {}

    def get(self, panel_id: int, adapter_sha: str) -> list[CanaryTaskScore] | None:
        return self._store.get((int(panel_id) % 6, adapter_sha))

    def put(self, panel_id: int, adapter_sha: str, scores: list[CanaryTaskScore]) -> None:
        self._store[(int(panel_id) % 6, adapter_sha)] = list(scores)


def evaluate_canary_promotion(
    panel_id: int,
    incumbent: list[CanaryTaskScore],
    challenger: list[CanaryTaskScore],
) -> CanaryPanelOutcome:
    inc_map = {s.task_id: s for s in incumbent}
    chal_map = {s.task_id: s for s in challenger}
    inc_total = sum(s.score for s in incumbent)
    chal_total = sum(s.score for s in challenger)
    inc_trunc = sum(1 for s in incumbent if s.truncated)
    chal_trunc = sum(1 for s in challenger if s.truncated)
    regressions = [
        tid for tid, isc in inc_map.items()
        if isc.score == 2 and chal_map.get(tid, CanaryTaskScore(tid, "", 0, False, False, "")).score < 2
    ]
    if regressions:
        promoted, reason = False, f"regression:{regressions}"
    elif chal_trunc > inc_trunc:
        promoted, reason = False, f"truncations_increased:{chal_trunc}>{inc_trunc}"
    elif chal_total < inc_total + 1:
        promoted, reason = False, f"insufficient_gain:{chal_total}<{inc_total + 1}"
    else:
        promoted, reason = True, f"promoted:{inc_total}->{chal_total}"
    return CanaryPanelOutcome(
        panel_id=int(panel_id) % 6,
        promoted=promoted,
        reason=reason,
        incumbent_total=inc_total,
        challenger_total=chal_total,
        incumbent_truncations=inc_trunc,
        challenger_truncations=chal_trunc,
        regressions=regressions,
        incumbent_tasks=[asdict(s) for s in incumbent],
        challenger_tasks=[asdict(s) for s in challenger],
    )


def _build_remote_script(candidate_code: str, test_script: str) -> str:
    combined = f"{candidate_code.rstrip()}\n\n{test_script.lstrip()}"
    return (
        "import subprocess, sys, tempfile\n"
        "from pathlib import Path\n"
        "d = Path(tempfile.mkdtemp())\n"
        f"p = d / 'canary_run.py'\n"
        f"p.write_text({combined!r}, encoding='utf-8')\n"
        "proc = subprocess.run([sys.executable, '-I', '-B', str(p)], capture_output=True, text=True, timeout=25)\n"
        "sys.stdout.write(proc.stdout)\n"
        "sys.stderr.write(proc.stderr)\n"
    )


def grade_canary_batch_in_substrate(
    items: list[tuple[str, PyCanaryTask, str, bool]],
    *,
    atespace: str | None = None,
    template: str = "py-eval-v1",
    concurrency: int = 4,
    timeout_s: float = 45.0,
) -> dict[str, CanaryTaskScore]:
    """Grade `(key, task, code, truncated)` entries in isolated `py-eval-v1` actors."""
    if not items:
        return {}
    lines = []
    meta: dict[str, tuple[PyCanaryTask, bool]] = {}
    for key, task, code, truncated in items:
        meta[key] = (task, truncated)
        lines.append(json.dumps({"id": key, "code": _build_remote_script(code, task.test_script), "timeout": timeout_s}))
    proc = subprocess.run(
        [
            "substrate-fanout",
            "--template",
            template,
            "--atespace",
            atespace,
            "--path",
            "/exec",
            "--concurrency",
            str(max(1, min(concurrency, len(items)))),
            "--timeout",
            str(timeout_s + 30.0),
            "--input",
            "-",
            "--output",
            "-",
        ],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    out: dict[str, CanaryTaskScore] = {}
    for raw_line in (proc.stdout or "").splitlines():
        if not raw_line.strip():
            continue
        try:
            rec = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        key = str(rec.get("id") or "")
        if key not in meta:
            continue
        task, truncated = meta[key]
        stdout = str(rec.get("stdout") or "")
        stderr = str(rec.get("stderr") or "")
        parsed = None
        for ln in reversed(stdout.splitlines()):
            if ln.startswith("CANARY_SCORE:"):
                parts = ln.split(":", 2)
                if len(parts) == 3 and parts[1] in ("0", "1", "2"):
                    parsed = (int(parts[1]), parts[2])
                    break
        if parsed is None:
            reason = (stderr or stdout or str(rec.get("error") or "no_score")).strip().replace("\n", " ")[:120]
            out[key] = CanaryTaskScore(task.task_id, task.category, 0, False, truncated, f"err:{reason}")
        else:
            sc, rsn = parsed
            out[key] = CanaryTaskScore(task.task_id, task.category, sc, sc == 2, truncated, rsn[:120])
    for key, (task, truncated) in meta.items():
        if key not in out:
            out[key] = CanaryTaskScore(task.task_id, task.category, 0, False, truncated, "missing_result")
    return out


if __name__ == "__main__":
    import os
    import time
    from pathlib import Path

    os.environ.setdefault("SUBSTRATE_KUBE_CONTEXT", "")
    t0 = time.monotonic()
    items = []
    for t in TASKS:
        items.append((f"ref:{t.task_id}", t, t.reference_code, False))
        items.append((f"start:{t.task_id}", t, t.starter_code, False))
    scores = grade_canary_batch_in_substrate(items, concurrency=4)
    refs_ok = 0
    starts_ok = 0
    rows = []
    for t in TASKS:
        rs = scores[f"ref:{t.task_id}"]
        ss = scores[f"start:{t.task_id}"]
        if rs.score == 2:
            refs_ok += 1
        if ss.score < 2:
            starts_ok += 1
        rows.append({
            "task_id": t.task_id,
            "panel_id": t.panel_id,
            "category": t.category,
            "ref_score": rs.score,
            "ref_reason": rs.reason,
            "starter_score": ss.score,
            "starter_reason": ss.reason,
        })
        if rs.score != 2 or ss.score >= 2:
            print(f"[FAIL] {t.task_id}: ref={rs.score} ({rs.reason}) starter={ss.score} ({ss.reason})", flush=True)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.monotonic() - t0, 2),
        "total_tasks": len(TASKS),
        "refs_passed_2": refs_ok,
        "starters_below_2": starts_ok,
        "all_passed": (refs_ok == len(TASKS) and starts_ok == len(TASKS)),
        "rows": rows,
    }
    out_path = Path(__file__).resolve().parent / "py_canary_verification.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PY CANARY VERIFY] refs={refs_ok}/{len(TASKS)} starters<2={starts_ok}/{len(TASKS)} wall={report['wall_s']}s -> {out_path}", flush=True)
    raise SystemExit(0 if report["all_passed"] else 1)
