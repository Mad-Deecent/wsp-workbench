# Unified Experimental Harnesses (`experiments/`)

This directory holds versioned experimental drivers, shared helpers, C99 microbenchmark probes, and campaign manifest tooling that compose `packages/wsp-evolve` and `packages/evoswarm` without cross-repo `sys.path` overrides.

## What Uses Core Packages vs. Experimental Harness Glue

- **Core package code exercised directly:**
  - `wsp_evolve`: `wsp proxy`, `compile_delta`, `get_exporter`, `RecipeSpec`
  - `evoswarm`: `evoswarm.evaluators.binary_fuse.BinaryFuseEvaluator`
- **Experimental glue tracked here (not yet consolidated into core):**
  - `manifest.py` / `test_manifest.py` — reproducible campaign manifest builder enforcing clean git tree (`allow_dirty=False` by default), fsynced atomic writes, corrupt/non-dict/missing-key rejection, and full provenance recording (`git_sha`, `dirty`, `config_sha256`, `model_revision`, `image_digest`, `seed`).
  - `campaign_core.py` / `test_campaign_core.py` — deep task-agnostic campaign interface (`CampaignSession`, `atomic_write_json`, `append_jsonl`, `BudgetLedger`, `StaticArmSwapError`, `make_arm_swap_guard`) enforcing `CampaignSession.open(...)` fail-closed before block execution in `run_placebo_replication.py` and `run_caveman_ab.py` (re-exported by `m3_harness.py` for legacy compatibility).
  - `m3_harness.py`, `canary_bank.py`, `section_patcher.py`, `sandbox_client.py` — shared HTTP client, C99 canary bank, section patcher, and sandbox session helpers.
  - `micro_test.c`, `micro_profile.c` — C99 ASan/UBSan/LSan auto-test staircase and interleaved paired profiler probes.
  - `py_canary_bank.py`, `py_opt_harness.py` — sealed 24-task Python/NumPy canary panel and optimization driver (note: does **not** invoke `wsp_evolve.live_steward` yet; consolidating onto `live_steward` is Wave 2 follow-up work).
  - `run_placebo_replication.py`, `run_m42b_ext.py`, `test_placebo_replication.py` — paired `B` vs. non-B placebo `P` driver, extension driver (`--staging-prefix`, absolute pair-index seeds), and offline tests.
  - `run_bff_swarm.py`, `verify_bff_head_to_head.py`, `test_bff_swarm.py` — C99 `binary_fuse_filter` search loop (strict two-pass official promotion, excludes failed confirmations from archive), sequential re-verification CLI, and offline tests.
  - `run_caveman_ab.py`, `test_caveman_ab.py` — single-variable prompt compression A/B driver and offline tests.

All sibling helper modules resolve directly from `experiments/` (`WSP_EXPERIMENTS_DIR` and `EVOSWARM_BFF_HELPER_DIR` are optional overrides only).

## Offline Tests

```bash
pytest -v experiments/test_*.py
```
