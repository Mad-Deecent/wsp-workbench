# Unified Experimental Harnesses (`experiments/`)

This directory holds versioned experimental drivers, shared helpers, C99 microbenchmark probes, and campaign manifest tooling that compose `wsp_workbench` cleanly without cross-repo `sys.path` overrides.

## What Uses Core Packages vs. Experimental Harness Glue

- **Core package code exercised directly:**
  - `wsp_workbench.weights` / `wsp_workbench.serving`: `wsp serve proxy`, `compile_delta`, `get_exporter`, `RecipeSpec`
  - `wsp_workbench.evolution`: `wsp_workbench.evolution.evaluators.binary_fuse.BinaryFuseEvaluator`
- **Experimental glue tracked here (not yet consolidated into core):**
  - `manifest.py` / `test_manifest.py` — reproducible campaign manifest builder enforcing clean git tree (`allow_dirty=False` by default), fsynced atomic writes, corrupt/non-dict/missing-key rejection, and full provenance recording (`git_sha`, `dirty`, `config_sha256`, `model_revision`, `image_digest`, `seed`).
  - `campaign_core.py` / `test_campaign_core.py` — deep task-agnostic campaign interface (`CampaignSession`, `atomic_write_json`, `append_jsonl`, `BudgetLedger`, `StaticArmSwapError`, `make_arm_swap_guard`) enforcing `CampaignSession.open(...)` fail-closed before block execution in `run_campaign.py`, `run_placebo_replication.py`, and `run_m42b_ext.py` (re-exported by `m3_harness.py` for legacy compatibility).
  - `py_campaign_runner.py` / `run_campaign.py` / `test_py_campaign_runner.py` — deep, contract/config-driven Python optimization campaign runner with declarative `CampaignSpec`, `ArmPolicy`, `BlockSpec`, and pluggable `PromptTreatment` JSON configs (replacing bespoke prompt-treatment scripts), explicit `CampaignPorts` backed by `wsp_workbench.evolution.evaluators.sandboxed` and `wsp_workbench.serving.admin_client`, canonical worker-independent seeding/archive/permutation helpers, and offline end-to-end tests.
  - `m3_harness.py`, `canary_bank.py`, `section_patcher.py`, `sandbox_client.py` — shared HTTP client, C99 canary bank, section patcher, and sandbox session helpers.
  - `micro_test.c`, `micro_profile.c` — C99 ASan/UBSan/LSan auto-test staircase and interleaved paired profiler probes.
  - `py_canary_bank.py`, `py_opt_harness.py` — sealed 24-task Python/NumPy canary panel and optimization helpers (delegating isolated fanout grading/evaluation to `wsp_workbench.evolution.evaluators.sandboxed`).
  - `run_placebo_replication.py`, `run_m42b_ext.py`, `test_placebo_replication.py` — thin campaign builders for paired `B` vs. non-B placebo `P` and fresh-seed extensions (`--staging-prefix`, `--model-revision`, `--image-digest`), delegating block/campaign execution to `py_campaign_runner.py`.
  - `run_bff_swarm.py`, `verify_bff_head_to_head.py`, `test_bff_swarm.py` — C99 `binary_fuse_filter` search loop (strict two-pass official promotion, excludes failed confirmations from archive), sequential re-verification CLI, and offline tests.

All sibling helper modules resolve directly from `experiments/` (`WSP_EXPERIMENTS_DIR` and `EVOSWARM_BFF_HELPER_DIR` are optional overrides only).

## Offline Tests

```bash
pytest -v experiments/test_*.py
```
