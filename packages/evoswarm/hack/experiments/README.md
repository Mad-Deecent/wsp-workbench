# Experimental Harnesses (`hack/experiments/`)

This directory tracks the exact Python drivers used for our benchmark and optimization experiments under version control so every positive, negative, and null result is auditable and tied to a git commit.

## What Uses Core `evoswarm` vs. What Is Experimental Harness Glue

Transparency matters — do not confuse these scripts with the core `evoswarm` search loop:

- **Core `evoswarm` components actually exercised by these runs:**
  - `evoswarm.evaluators.binary_fuse.BinaryFuseEvaluator` (official `binary-fuse-eval-v1` sandbox grading)
- **Experimental glue living here in `hack/experiments/` (not yet consolidated into core):**
  - `run_bff_swarm.py` — parallel `ThreadPoolExecutor` C99 patch loop with interleaved paired profiling and a strict two-pass `BinaryFuseEvaluator` promotion gate (both initial and confirmation evals must pass correctness and evaluation).
  - `verify_bff_head_to_head.py` — sequential head-to-head `BinaryFuseEvaluator` re-verification CLI comparing reference, parent, and candidate headers on `train` (and optional `final` when enabled by the evaluator).
  - `run_caveman_ab.py` — single-variable prompt compression A/B runner (`standard` vs. terse `"caveman style"` thinking instructions) on unmodified `circle_packing`, with `config_sha256`-verified resume and worker-independent seeding. Note: this script is **not** standalone; it requires helper modules from `wsp-evolve/hack/experiments/` via `WSP_EXPERIMENTS_DIR` and fails fast with an actionable error when missing.
  - `test_bff_swarm.py` — offline regression tests for the two-pass promotion gate (verifies failed confirmation never promotes).
  - `test_caveman_ab.py` — offline unit tests for schedule reproducibility, single-variable prompt diff, summary math, exact paired sign-flip p-values, `config_sha256` drift detection, and worker-independent seeding.

## Runtime Dependencies & Environment Variables

These scripts do not hardcode cluster endpoints or local home paths. Supply required external directories explicitly:

| Variable | Required By | Default | Purpose |
| --- | --- | --- | --- |
| `WSP_EXPERIMENTS_DIR` | `run_caveman_ab.py` | `""` (fails fast if missing) | Path to `wsp-evolve/hack/experiments` (`m3_harness`, `py_opt_harness`) |
| `EVOSWARM_BFF_HELPER_DIR` | `run_bff_swarm.py` | `""` (fails fast if missing) | Path containing `m3_harness.py`, `sandbox_client.py`, `section_patcher.py`, `micro_test.c`, and `micro_profile.c` |
| `EVOSWARM_BFF_REPO` | `run_bff_swarm.py` | `./binary_fuse_filter/repo` | Unmodified benchmark repository (`include/xorfilter.h`, `benchmarks/query.c`) |
| `EVOSWARM_TASK_DIR` | `run_caveman_ab.py` | `./circle_packing` | Path to unmodified benchmark task (`initial_program.py`, `evaluator.py`) |
| `ATE_ATESPACE` | all live runners | `"default"` | Sandbox namespace passed to `kubectl-ate` |

## Offline Tests

```bash
uv run pytest hack/experiments/test_caveman_ab.py hack/experiments/test_bff_swarm.py -v
```
