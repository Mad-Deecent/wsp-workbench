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
  in a fresh isolated subprocess (`python -I -B` in a fresh temporary directory) against **10
  public feedback seeds (`0..9`)**.
- When the 10-minute timer finishes, the run's single best valid solver is verified once on
  **30 unseen held-out seeds (`10..39`)**.
- A `(model, task)` pair qualifies for Phases 1–2 only if all four checks pass:
  1. **Validity:** `≥ 4/5` runs produce a valid solver on all 30 held-out seeds.
  2. **Above trivial floor:** `≥ 2/5` runs strictly beat the frozen `trivial` reference.
  3. **Meaningful headroom:** `remaining_gap = (strong_ref − median_best) / (strong_ref − trivial_ref) ≥ 20%`
     (with invalid runs scored at `0` inside `median_best`).
  4. **Zero evaluator errors:** `0%` evaluator infrastructure errors.

## Task Catalog, Provenance & Contamination Classification

All three official AtCoder problem pages and official Rust tool archives (`tools/in/0000.txt` ..
`0099.txt` + `tools/src/lib.rs`) are publicly reachable over HTTPS without authentication or
anti-bot gates. Official scoring logic is ported 1:1 from each archive's `tools/src/lib.rs`.

| Task | Title | Contest Date | Temporal / Contamination Class | Official Archive & SHA-256 | Frozen `catalog_sha256` (`0..39`) | Held-Out `trivial_ref` | Held-Out `strong_ref` |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `ahc044` | Cleaning Up | `2025-03-16` | **Calibration only** (`ALE-Bench`; predates target hosts — excluded from zero-contamination claims) | [`PnJFT8lu.zip`](https://img.atcoder.jp/ahc044/PnJFT8lu.zip) (`1d63fb96...5962d`) | `7ff27c436a4e902ab2d185c203659d49f693318e7f4f49ed034d25eec25b6e97` | `750,818.1` | `977,519.6` |
| `ahc071` | Brick Cover | `2026-09-13` | **AHC-derived** (post-dates Qwen3-8B Apr 2025 & Qwen3.5-9B Feb 2026) | [`Wfu7FwbO.zip`](https://img.atcoder.jp/ahc071/Wfu7FwbO.zip) (`0fa200cf...5a6bf`) | `b5ae5b3efe36370570dfbf193053b0a62651e7bc9b3a6f1eeb5ceeeeceaac1f6` | `4,931.7` | `10,532.7` |
| `ahc073` | Circles of Inversion | `2026-10-17` | **AHC-derived** (post-dates Qwen3-8B Apr 2025 & Qwen3.5-9B Feb 2026) | [`A21qfZSs.zip`](https://img.atcoder.jp/ahc073/A21qfZSs.zip) (`648e1d0f...46590`) | `76687bc9ac8138b37682870ee176b155cfedeb2408c1a2412fb27ec43ca1ccc7` | `151.0` | `3,395.9` |

*Seed splits:* `public` feedback = `0..9` (`10` seeds), `held_out` Phase 0 evaluation = `10..39`
(`30` seeds), and `confirmation` = `40..99` (`60` seeds reserved untouched). Per Test E governance,
keep one untouched confirmation task (for example, holding `ahc073` back from Phase 0 tuning and
arm selection) frozen until final confirmation.

## Core Library Calls vs. Experimental Glue

- **Reused core `wsp_workbench` primitives:**
  - `wsp_workbench.wire_usage.{join_v1_path,extract_usage,extract_finish_reason}` — OpenAI `/v1`
    path handling, strict token usage extraction, and `finish_reason` tracking.
- **Experimental glue in this directory (stays in `hack/` until data earns graduation):**
  - `scorers.py` — SHA-256-verified official input fetcher, exact 1:1 Python ports of official
    `tools/src/lib.rs` scorers, frozen `trivial`/`strong` reference solvers, isolated
    `python -I -B` subprocess grader, and invalid-fixture parity checker.
  - `run_phase0.py` — Base-solo `5 × 10 min` iterative driver with atomic per-turn/per-run
    checkpointing, fail-closed `--resume`, Phase 0 gate math, and ledger-compatible JSON outputs.
  - `test_ahc_harness.py` — Offline unit, parity, gate-boundary, and mock-server end-to-end tests.

## Commands

### 1. Run Offline Unit & Parity Tests
```bash
pytest -v hack/experiments/ahc_test_e/test_ahc_harness.py
```

### 2. Run Official-Input Parity Check (Downloads & Verifies Official Tool Archive)
```bash
python3 hack/experiments/ahc_test_e/scorers.py parity \
  --task ahc044 \
  --cache-dir scratch/ahc_test_e/cache \
  --out scratch/ahc_test_e/parity_ahc044.json
```

### 3. Run Phase 0 Qualification Gate (`5 × 10 min`, Unchoked Reasoning)
```bash
python3 hack/experiments/ahc_test_e/run_phase0.py \
  --task ahc044 \
  --base-url http://127.0.0.1:8000/v1 \
  --model-id Qwen/Qwen3-8B \
  --out-dir scratch/ahc_test_e/phase0_ahc044_qwen3_8b \
  --cache-dir scratch/ahc_test_e/cache \
  --num-runs 5 \
  --wall-clock-s 600 \
  --context-window 32768 \
  --max-tokens 16384 \
  --thinking-mode true
```

Outputs written atomically to `--out-dir`:
- `parity.json` — verified parity report (`passed: true`, `invalid_fixtures_rejected: true`, `catalog_sha256`, `verifier_ref`)
- `doe_config.json` — explicit effective configuration ready for experiment ledger proposals
- `runs/run_00.json` .. `runs/run_04.json` + `best_code/run_00.py` .. `run_04.py` — per-run checkpoints
- `summary.json` — Phase 0 gate verdict (`gate.qualified`) and ledger-ready `doe_metrics`
