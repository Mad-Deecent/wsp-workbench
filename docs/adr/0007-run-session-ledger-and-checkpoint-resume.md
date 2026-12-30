# Persist Durable Run Session Ledgers and Fail-Closed Checkpoint Resume

`wsp-workbench` introduces a durable **Run Session** ledger (`session.json`, written atomically via same-directory temp file + `fsync` + `os.replace`) for evolutionary executions, paired with `wsp evolve --resume <session-dir>` to resume interrupted runs from OpenEvolve's on-disk `checkpoints/checkpoint_*` directories without losing completed work or corrupting provenance.

Previously, OpenEvolve periodically wrote `checkpoints/checkpoint_*` archives, but `wsp evolve` exposed neither a persistent session ledger nor a first-class `--resume` workflow. Without an explicit ledger, interrupted runs risked restarting from zero, drifting silently against edited configs, overwriting earlier trace files, or dropping cumulative token and budget totals across restarts.

## Ledger Contract

Each **Run Session** directory owns a `session.json` file (free of credentials, API keys, and proxy admin tokens) recording:

- **Identity and lineage:** stable `session_id` spanning the full **Run Session**, current/segment `run_id` identifying each execution segment, and per-segment entries preserving trace continuity across resumes.
- **Provenance and drift keys:** `git_sha`, `dirty`, and canonical `config_sha256` covering the run specification.
- **Progress and accounting:** `iterations_completed` and cumulative token/budget accounting across all segments (preserving whether usage is proxy-authoritative or log/checkpoint-derived, matching `token_accounting` in `wsp_workbench.evolution.runner`).
- **Checkpoint pointers:** validated `checkpoint_path` references pointing to OpenEvolve `checkpoints/checkpoint_*` directories strictly inside `<session-dir>`.

## Considered Options

- **Rely directly on OpenEvolve `checkpoints/checkpoint_*` with no wrapper ledger:** rejected because raw archive checkpoints do not enforce `config_sha256` drift detection, record `git_sha`/`dirty` provenance, isolate per-segment traces, or accumulate cross-segment token/budget totals.
- **Reuse `experiments/manifest.py` (`CampaignSession`) inside `src/wsp_workbench/`:** rejected because `experiments/` enforces stricter controlled-benchmark provenance (refusing dirty trees by default and requiring `model_revision` / `image_digest` per [ADR-0003](0003-experiments-provenance-and-dogfooding.md)) and core runtime code must not depend on `experiments/`.
- **Overwrite `summary.json` and trace JSONL files in place on resume:** rejected because overwriting destroys prior segment audit history, breaks cumulative accounting, and lets stale trace lines masquerade as fresh requests after a restart.

## Consequences

- **Atomic durability:** Every `session.json` update writes to a temp file in `<session-dir>`, flushes, calls `fsync`, and swaps via `os.replace`, preventing truncated or torn ledgers on crashes or signals.
- **Fail-closed resume guards:** `wsp evolve --resume <session-dir>` validates `session.json`, fails closed on `config_sha256` drift (and on `dirty` mismatch when strict provenance checking is enabled), and rejects missing, malformed, symlink-escaping, or out-of-directory `checkpoint_path` pointers.
- **Multi-segment trace continuity:** Each resumed segment runs with an isolated trace directory/file (never truncating or reusing prior segment JSONL files) and appends its segment metadata and updated cumulative usage totals to `session.json`, preserving an auditable end-to-end history.
- **Clean recovery boundary:** Resume restores committed OpenEvolve archive/checkpoint state and cumulative accounting; uncheckpointed in-flight generations and ephemeral **Sandbox** actors are not resumed mid-turn, and managed **Cartridge Proxy** / **Sandbox Auth Proxy** subprocesses start fresh per segment under [ADR-0002](0002-separate-proxy-trust-boundaries.md) and [ADR-0005](0005-ensemble-manifest-and-managed-proxy-lifecycle.md).
- **Clear separation from benchmark manifests:** Core **Run Session** helpers remain stdlib-only per [ADR-0004](0004-unified-single-package-optional-extras.md). Controlled developer benchmarks in `experiments/` continue to layer the stricter [ADR-0003](0003-experiments-provenance-and-dogfooding.md) `CampaignSession` fail-closed manifest contract on top of **Run Sessions** without weakening it.
- **Schema placement:** Detailed field shapes and CLI wiring remain in the implementation and versioned schema specification rather than this ADR.
