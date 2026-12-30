# Research Observability & Experiment Dashboard

A portable, zero-build dashboard that turns versioned repository research records (`docs/research/lineage.json`, `docs/EXPERIMENT_TRACKER.md`, `CHARTER.md`, `docs/benchmarks/`, `docs/findings/`, `docs/adr/`) and optional read-only experiment ledgers into a single deterministic `snapshot.json` and static web interface.

## What It Does

- **What's changed since your last visit:** Tracks your last caught-up snapshot in `localStorage` and highlights new findings, hypothesis shifts, branch changes, and open decisions — explicitly flagging when experiments finish without materially changing understanding.
- **Management by exception:** Surfaces only actionable items (`human_decision_required`, `blocked_or_stalled`, `broken_evaluator_or_unusable`, `budget_overrun`, `contradicted_finding`, `idle_capacity_with_queued_work`, `undocumented_repeat`) and stays quiet when nothing needs intervention.
- **Interactive Research Lineage DAG:** Pure-SVG layered graph with multi-parent converging edges, question/status/unexplored filters, and click-to-inspect panels explaining **why each branch was taken** and clearly marking **Reconstructed context** vs **Preregistered** provenance.
- **Research & Compute Overviews:** Separates research evidence state (`Untested` through `Supported` / `Contradicted` / `Parked`) from raw run completion counts, and renders optional compute telemetry distinguishing `Available`, `Reserved (Idle)`, and `Active` GPU/MIG slices.

## Compile a Snapshot

`compiler.py` uses only the Python 3.12 standard library (zero external dependencies):

```bash
python3 -m tools.research_dashboard.compiler \
  --repo-root . \
  --out ./tools/research_dashboard/web/snapshot.json
```

Optional inputs (all read-only):

- `--doe-ledger <path/to/experiments.sqlite>`: Reads `wsp-doe-ledger/v3` or `v4` strictly in SQLite `mode=ro` read-only mode.
- `--sessions-dir <path>`: Scans recursively for `wsp-run-session/v1` `session.json` ledgers.
- `--telemetry-json <path>`: Embeds a compute telemetry snapshot (`available`, `collected_at`, `slices`, `nodes`, `workloads`, `queued_jobs`).
- `--generated-at <ISO-8601>`: Pins the snapshot timestamp for byte-for-byte deterministic builds.
- `--sanitize-paths` / `--no-sanitize-paths`: Normalizes absolute host paths to repo-relative links or `artifact:<name>` labels (enabled by default).

## Local Preview

```bash
python3 -m tools.research_dashboard.compiler --repo-root . --out /tmp/preview/snapshot.json
cp tools/research_dashboard/web/* /tmp/preview/
python3 -m http.server 8080 --directory /tmp/preview
```

Open `http://127.0.0.1:8080/` in your browser. The frontend fetches `./api/snapshot.json` first and falls back to `./snapshot.json` for static previews. It runs cleanly under a strict Content-Security-Policy (`default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'`) with zero external CDNs or inline scripts/styles.

## Snapshot Schema (`wsp-research-snapshot/v1`)

Top-level keys:

| Key | Description |
| :--- | :--- |
| `schema` | `"wsp-research-snapshot/v1"` |
| `generated_at` | UTC ISO-8601 generation timestamp |
| `snapshot_sha256` | SHA-256 over canonical sorted-keys JSON excluding `snapshot_sha256` |
| `questions` | Research questions with 7-state `evidence_state` and separate run completion counts |
| `active_experiments` | Running proposals with progress, elapsed/ETA, decision criteria, and provenance |
| `nodes` / `edges` | Lineage DAG nodes and directed rationale edges (including multi-parent convergence) |
| `runs` / `aborted_proposals` / `sessions` | Ingested read-only ledger runs, aborted proposals, and `RunSession` records |
| `change_events` | Chronological events with explicit `material_change` flag |
| `exceptions` | Output of all 7 deterministic exception detectors |
| `compute_summary` | Aggregate wall-hours, tokens, completed runs, and material knowledge changes |
| `telemetry` | Compute telemetry snapshot (`available: false` when omitted) |
| `sources` | SHA-256 hashes of ingested repository docs, manifests, and ledgers |
