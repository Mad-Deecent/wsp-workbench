# Test E Phase 0 Qualification Gate — AHC Continuous Optimization Harness

This directory contains the CPU-only evaluation harness and Phase 0 qualification driver for
**Test E** in [`docs/EXPERIMENT_TRACKER.md`](../../../docs/EXPERIMENT_TRACKER.md).

## What This Harness Does (Plain English)

Before spending multi-arm GPU compute comparing Cartridges, Ensembles, and online adaptation on
continuous algorithmic optimization, we run a **Phase 0 Qualification Gate** on each model and
task:

- The untouched base model runs solo for **5 independent runs × 10 minutes** with unchoked
  reasoning (`context_window=32768`, `max_tokens=16384`, `thinking_mode=true`).
- On each turn, the model writes a complete standard-library Python 3 solver, which is graded
  in a hardened isolated subprocess (`python -I -B`, fresh per-case temp working directory,
  read-only script directory, POSIX `rlimit` caps, bounded stdout/stderr pipes, and full
  process-group termination on timeout/overflow) against **10 public feedback seeds (`0..9`)**.
- Any candidate whose LLM response returns after the run's wall-clock deadline is logged as
  `late_after_deadline` and rejected (never promoted into `best_code`).
- When the 10-minute timer finishes, the run's single best valid solver is verified once on
  **30 unseen held-out seeds (`10..39`)**.
- A `(model, task)` pair qualifies for Phases 1–2 (`gate.qualified = true`) ONLY if the
  configuration is a full qualifying run (`num_runs >= 5`, `wall_clock_s >= 600`,
  `context_window >= 32768`, `max_tokens >= 16384`, `thinking_mode=true`, not `--smoke`) AND
  all four checks pass:
  1. **Validity:** `≥ 4/5` runs produce a valid solver on all 30 held-out seeds.
  2. **Above trivial floor:** `≥ 2/5` runs strictly beat the frozen `trivial` reference.
  3. **Meaningful headroom:** `remaining_gap = (strong_ref − median_best) / (strong_ref − trivial_ref) ≥ 20%`
     (with invalid runs scored at `0` inside `median_best`).
  4. **Zero evaluator errors:** `0%` evaluator infrastructure errors.

## Task Catalog, Provenance & Contamination Classification

All three official AtCoder problem pages and official Rust tool archives (`tools/in/0000.txt` ..
`0099.txt` + `tools/src/lib.rs`) are publicly reachable over HTTPS without authentication or
anti-bot gates. Official scoring logic is ported 1:1 from each archive's `tools/src/lib.rs`
using strict Rust-compatible ASCII token parsing (rejecting Python-only numeric syntax such as
`0_0`, leading `+`, non-ASCII digits, and integer overflows).

| Task | Title | Contest Date | Temporal / Contamination Class | Phase 0 Allowed? | Official Archive & SHA-256 | Frozen `catalog_sha256` (`0..39`) | Held-Out `trivial_ref` | Held-Out `strong_ref` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `ahc044` | Cleaning Up | `2025-03-16` | **Calibration only** (`ALE-Bench`; predates target hosts — excluded from zero-contamination claims) | Yes | [`PnJFT8lu.zip`](https://img.atcoder.jp/ahc044/PnJFT8lu.zip) (`1d63fb96...5962d`) | `7ff27c436a4e902ab2d185c203659d49f693318e7f4f49ed034d25eec25b6e97` | `750,818.1` | `977,519.6` |
| `ahc071` | Brick Cover | `2026-09-13` | **AHC-derived** (post-dates Qwen3-8B Apr 2025 & Qwen3.5-9B Feb 2026) | Yes | [`Wfu7FwbO.zip`](https://img.atcoder.jp/ahc071/Wfu7FwbO.zip) (`0fa200cf...5a6bf`) | `b5ae5b3efe36370570dfbf193053b0a62651e7bc9b3a6f1eeb5ceeeeceaac1f6` | `4,931.7` | `10,532.7` |
| `ahc073` | Circles of Inversion | `2026-10-17` | **AHC-derived** (post-dates Qwen3-8B Apr 2025 & Qwen3.5-9B Feb 2026) | **Reserved** (confirmation only; blocked unless `--allow-confirmation-task`) | [`A21qfZSs.zip`](https://img.atcoder.jp/ahc073/A21qfZSs.zip) (`648e1d0f...46590`) | `76687bc9ac8138b37682870ee176b155cfedeb2408c1a2412fb27ec43ca1ccc7` | `151.0` | `3,395.9` |

*Seed splits:* `public` feedback = `0..9` (`10` seeds), `held_out` Phase 0 evaluation = `10..39`
(`30` seeds), and `confirmation` = `40..99` (`60` seeds reserved untouched).

## Isolation & Parity Scope (Honesty Notes)

- **Subprocess vs. container isolation:** `evaluate_program_isolated()` enforces per-seed fresh
  temporary working directories, a read-only script directory, stripped `env`, POSIX resource
  limits (`RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CORE=0`), bounded
  stdout/stderr pipes (fail-closed on overflow), and `start_new_session=True` +
  `os.killpg(..., SIGKILL)` process-tree cleanup. Because unprivileged subprocesses do not
  create Linux mount or network namespaces on their own, **untrusted live model runs should
  layer an OS/container sandbox** (for example via `--sandbox-cmd "docker run --rm -i --network=none ..."`
  or running the harness inside an isolated gVisor/container sandbox).
- **Parity honesty (`strict_parser_audit_passed` vs. `rust_golden_verified`):** `scorers.py`
  explicitly separates `strict_parser_audit_passed` (local verification of strict Rust-compatible
  token parsing, invalid fixture rejection, and reference ordering) from `rust_golden_verified`
  (cross-checking against an external JSON of verdicts produced by the official Rust `tools`
  binary). Without a local Rust toolchain, `rust_golden_verified` is reported honestly as
  `false`; supplying `--golden-rust-verdicts <path.json>` verifies exact verdict and score match
  and sets `rust_golden_verified: true`.

## Core Library Calls vs. Experimental Glue

- **Reused core `wsp_workbench` primitives:**
  - `wsp_workbench.wire_usage.{join_v1_path,extract_usage,extract_finish_reason}` — OpenAI `/v1`
    path handling, strict token usage extraction, and `finish_reason` tracking.
- **Experimental glue in this directory (stays in `hack/` until data earns graduation):**
  - `scorers.py` — SHA-256-verified official input fetcher, strict Rust-token-compatible 1:1
    ports of official `tools/src/lib.rs` scorers, frozen `trivial`/`strong` reference solvers,
    hardened per-case isolated subprocess grader, optional Rust golden verdict verifier, and
    parity checker.
  - `run_phase0.py` — Base-solo `5 × 10 min` iterative driver with strict deadline enforcement,
    canonical `effective_config_sha256` fail-closed `--resume`, non-qualifying `--smoke` guards,
    reserved confirmation task guard (`ahc073`), and ledger-compatible JSON outputs.
  - `test_ahc_harness.py` — Offline unit, isolation (cross-seed cwd, process-group kill,
    stdout cap), strict-parser parity, late-candidate, fail-closed resume, and gate tests.

## Commands

### 1. Run Offline Unit, Isolation & Parity Tests
```bash
pytest -v hack/experiments/ahc_test_e/test_ahc_harness.py
```

### 2. Run Official-Input Parity Check (Downloads & Verifies Official Tool Archive)
```bash
python3 hack/experiments/ahc_test_e/scorers.py parity \
  --task ahc071 \
  --cache-dir scratch/ahc_test_e/cache \
  --out scratch/ahc_test_e/parity_ahc071.json
```

### 3. Run Phase 0 Qualification Gate (`5 × 10 min`, Unchoked Reasoning)
```bash
python3 hack/experiments/ahc_test_e/run_phase0.py \
  --task ahc071 \
  --base-url http://127.0.0.1:8000/v1 \
  --model-id Qwen/Qwen3-8B \
  --out-dir scratch/ahc_test_e/phase0_ahc071_qwen3_8b \
  --cache-dir scratch/ahc_test_e/cache \
  --num-runs 5 \
  --wall-clock-s 600 \
  --context-window 32768 \
  --max-tokens 16384 \
  --thinking-mode true
```

Outputs written atomically to `--out-dir`:
- `manifest.json` — canonical `effective_config_sha256` pinning every effective dial, scorer/driver/reference/prompt hash, and catalog digest for fail-closed `--resume`
- `parity.json` — verified parity report (`passed: true`, `invalid_fixtures_rejected: true`, `strict_parser_audit_passed: true`, `rust_golden_verified`, `catalog_sha256`, `verifier_ref`)
- `doe_config.json` — explicit effective configuration ready for experiment ledger proposals
- `runs/run_00.json` .. `runs/run_04.json` + `best_code/run_00.py` .. `run_04.py` — per-run checkpoints bound to `effective_config_sha256`
- `summary.json` — Phase 0 gate verdict (`gate.qualified`, `gate.is_qualifying_config`) and ledger-ready `doe_metrics`
