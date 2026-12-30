# AGENTS.md

Operating instructions for coding agents working in `wsp-workbench`. Keep this file strictly public-safe (no private paths, hostnames, credentials, or internal cluster details).

## Recurring Charter Check

> Read [`CHARTER.md`](CHARTER.md) at the start of development or review and after handoff or context loss. Identify the user outcome, applicable requirements (`FR-*` / `NFR-*`), and acceptance evidence. Revisit them at each consequential design decision, scope change, and milestone. Before closing, compare the delivered behavior with the charter and state what remains unverified. Resolve material conflicts with the owner; do not silently revise intent to fit code or tests.

## Required Context Before Editing

1. [`CHARTER.md`](CHARTER.md) — mission, requirements (`FR-01`–`FR-06`, `NFR-01`–`NFR-04`), non-goals, and falsification criteria.
2. [`GLOSSARY.md`](GLOSSARY.md) — canonical domain terminology (and [`experiments/GLOSSARY.md`](experiments/GLOSSARY.md) for benchmark/evaluation terms, when present).
3. [`docs/adr/`](docs/adr/) — settled architectural constraints (proxy boundaries, optional extras, ensemble manifests).
4. [`META_NOTES.md`](META_NOTES.md) — documented methodology lessons and candid experiment notes.
5. [`docs/EXPERIMENT_TRACKER.md`](docs/EXPERIMENT_TRACKER.md) — living benchmark ledger organized by research question (what is answered, parked, or open, with exact variants).

Do not rely on chat summaries alone when modifying schemas, CLI contracts, serving boundaries, or evaluation logic — re-read the relevant source files and ADRs.

## Core Invariants & Guardrails

- **Product priority hierarchy:** WSP Workbench is a hardware-agnostic, privately deployable platform for making advanced weight-space programming, collaborative agents, and adaptive optimization accessible, reproducible, and operationally practical; original research is secondary. Minimize the infrastructure required to get started without constraining the infrastructure available to scale. Treat established research as an implementation opportunity, keep replication and engineering validation as legitimate deliverables, and prefer simpler mechanisms whenever evidence shows equivalent or superior practical utility relative to compute cost and operational complexity.
- **Standing prior-art & decision-impact gate:** Before opening a new experimental branch or committing substantial compute, establish and record (a) what is already known from primary literature and prior ledger runs (distinguishing observation from interpretation), (b) what specifically remains unknown, (c) why the experiment is necessary (classified as `replication`, `engineering_validation`, `extension`, or `potentially_novel`), and (d) what result would materially change our engineering decisions or scientific understanding.
- **Stick to `GLOSSARY.md` vocabulary:** use exact canonical terms (`Base Checkpoint`, `Architecture Family`, `Model Type`, `Cartridge`, `Donor Basis`, `Recipe`, `Scorecard`, `Role`, `Ensemble`, `Swarm`, `Task`, `Sandbox`, `Cartridge Proxy`, `Live Steward`, `Canary Gate`, `Sandbox Auth Proxy`, `Message Board`, `Evaluator`). Do not invent ad-hoc terms in code, docs, or PR titles without agreeing on them with the maintainer and updating `GLOSSARY.md`.
- **Lean core wheel ([ADR-0004](docs/adr/0004-unified-single-package-optional-extras.md)):** keep `wsp_workbench.__init__`, `wsp_workbench.cli`, and core modules free of top-level imports of `torch`, `numpy`, `safetensors`, `transformers`, `peft`, `openevolve`, `legion`, and `mcp`. Import optional extras lazily inside commands/functions with actionable install hints.
- **Separate proxy trust boundaries ([ADR-0002](docs/adr/0002-separate-proxy-trust-boundaries.md), [ADR-0005](docs/adr/0005-ensemble-manifest-and-managed-proxy-lifecycle.md)):** never run `CartridgeProxyServer` in-process with `HostLLMProxy`. Managed `wsp serve proxy` subprocesses must bind to loopback with ephemeral ports, token-authenticated admin routes passed via environment (never argv or sandbox configs), and parent-death monitoring.
- **Sandbox safety:** untrusted candidate code and evaluators must execute only in isolating backends (`docker` or cluster sandboxes) with explicit timeouts. `local` is strictly trusted-code-only (no filesystem or network isolation).
- **No shadow runners:** developer benchmarks in `experiments/` must exercise the real `wsp_workbench` primitives rather than duplicating or bypassing them.
- **Active resource utilization, experiment tracking & reasoning-budget hygiene:** Actively leverage available compute within existing infrastructure permissions and operational safeguards; never artificially constrain GPU utilization, model size, parallelism, concurrency, or inference budgets without an explicit experimental or operational justification. Distinguish matched compute budgets (experimental controls) from product limitations, and treat resource limits as operator-configurable policies. Before launching benchmark compute, map the run to an open row in [`docs/EXPERIMENT_TRACKER.md`](docs/EXPERIMENT_TRACKER.md) and update that row when done; do not repeat settled or parked benchmarks without owner agreement. On reasoning benchmarks, measure token consumption as an observed metric near native context instead of imposing arbitrary low generation caps or disabling thinking solely for speed (unless explicitly testing a fixed-budget constraint).
- **Scientific honesty & provenance:** preserve negative, null, and completed zero-candidate outcomes distinctly from infrastructure failures. Record immutable provenance (`git_sha`, dirty flag, config hash, model revision, image digest, seed) and never silently alter preregistered parameters mid-experiment.
- **Docs hygiene:** `README.md` is strictly for human users. Put contributor setup in `CONTRIBUTING.md`, agent instructions here in `AGENTS.md`, and design rationale in `docs/adr/`. Do not treat `README.md` as a scratchpad.
- **Privacy & zero-leak hygiene:** never commit secrets, tokens, personal/employer details, local absolute paths, internal hostnames, or private cluster/node identifiers.

## Repository Map

```text
src/wsp_workbench/
├── __init__.py            # Lightweight version metadata only
├── cli.py                 # Thin Typer `wsp` CLI (lazy imports)
├── telemetry.py           # Stdlib-only W3C traceparent + OTLP/JSONL
├── weights/               # Schema, catalog, arch gates + optional [compile]
├── serving/               # Cartridge ID, backends, admin client, Cartridge Proxy, Live Steward
├── evolution/             # Auth proxy, Message Board, Legion, MCP, scaffold + optional [evolve]
└── runtime/sandboxes/     # Local, Docker, and cluster sandbox backends
recipes/                   # Bundled YAML recipes & verified scorecards
examples/                  # Starter task & spec configs
notebooks/                 # Walkthrough notebooks
experiments/               # Versioned benchmark harnesses & manifest helpers
docs/adr/                  # Architecture Decision Records
docs/EXPERIMENT_TRACKER.md # Living benchmark ledger by research question & open variants
docs/benchmarks/           # Recorded benchmark summaries
docs/findings/             # Structured experiment finding JSON records
tests/                     # weights/, serving/, evolution/, runtime/, integration/, boundary checks
```

## Pre-PR Verification Checklist

Run the checks relevant to your change (full CI definitions live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
# Lockfile & lint
uv lock --check
ruff check --select E,F,I --ignore E501 src tests experiments

# Core wheel boundaries & unit suites (match installed extras)
pytest -v tests/test_core_wheel_boundaries.py tests/runtime/ tests/serving/test_cartridge_id.py tests/serving/test_admin_client.py
pytest -v tests/weights/ tests/serving/
pytest -m "not live" -v tests/evolution/ tests/runtime/
pytest -v tests/integration/ experiments/test_*.py
```

Before opening a PR:
- Confirm `git status` and `git diff --stat` contain only intentional files.
- Verify any changed CLI flags, outputs, and relative Markdown links against the live repo.
- Run a private-deployment check verifying no accidental cloud endpoint defaults, unintended outbound network calls, or undeclared external dependencies in `src/`.
- Run a secret/path/hostname leak scan across all modified files.
- Note clearly in the PR description what was verified and what remains unverified (for example, live GPU or Docker tests skipped in offline environments).
