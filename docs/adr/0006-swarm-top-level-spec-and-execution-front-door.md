# Establish `wsp-swarm/v1` as the Single Top-Level Spec and Execution Front Door

`wsp-workbench` adopts `wsp-swarm/v1` (`SwarmSpec`) as the single top-level declarative specification owning `1..M` **Ensembles** (`ensembles: [...]`). Every multi-agent or single-**Ensemble** execution flows through a `SwarmSpec` internally, so a single-**Ensemble** run is represented as a 1-**Ensemble** **Swarm** rather than a bypassed parallel code path.

Today, entry points are split across `wsp evolve --ensemble` (consuming `wsp-ensemble/v1` directly for OpenEvolve), `wsp swarm` (`validate`, `run`, `recommend` wrapping 1:1 Legion `spec.yaml`), and `experiments/run_ensemble_eval.py` (`--ensemble` or untouched `--base-model`). Consolidating behind `SwarmSpec` gives the CLI, runner, and developer benchmarks one coherent composition model while keeping runner-specific execution details outside both `wsp-ensemble/v1` and `wsp-swarm/v1`, extending [ADR-0005](0005-ensemble-manifest-and-managed-proxy-lifecycle.md).

## Considered Options

- **Keep `wsp-ensemble/v1` as a separate top-level path alongside a new multi-Ensemble runner:** rejected because maintaining two parallel front doors duplicates routing, validation, proxy compilation, and telemetry wiring across `wsp evolve`, `wsp swarm`, and `experiments/`.
- **Embed runner-specific fields (such as OpenEvolve `synthesizer` / `synthesizer_role` or Legion stop conditions) inside `EnsembleSpec` or `SwarmSpec`:** rejected because it violates [ADR-0005](0005-ensemble-manifest-and-managed-proxy-lifecycle.md) and couples portable, runner-agnostic team definitions to a single upstream orchestrator.
- **Remove `--ensemble` flags immediately in a breaking cutover:** rejected because existing user workflows, walkthroughs, and benchmark tests rely on `--ensemble`; routing it internally through a 1-**Ensemble** `SwarmSpec` eliminates the parallel code path without forcing a flag-day migration.

## Consequences

- **One internal composition path:** `wsp swarm`, `wsp evolve`, and `experiments/` consume `SwarmSpec` (`wsp-swarm/v1`) internally. Existing `--ensemble` flags remain supported during migration by wrapping the loaded `EnsembleSpec` (`wsp-ensemble/v1`) into a 1-**Ensemble** `SwarmSpec`, and developer benchmark untouched-base control arms (`--base-model`) remain explicit rather than disguised as an **Ensemble**.
- **Strict runner-strategy separation:** Fields owned by an execution strategy — such as OpenEvolve `synthesizer` / `synthesizer_role`, iteration limits, or Legion run conditions (`until`) — live strictly in execution-strategy configuration, never inside `EnsembleSpec` or `SwarmSpec`.
- **Collision-free route compilation:** When a **Swarm** compiles `1..M` **Ensembles** onto a **Cartridge Proxy**, compiled routes must be collision-free across the full **Swarm** (preserving `role/<name>` for single-**Ensemble** runs during migration, and rejecting or unambiguously namespacing colliding role names when `M > 1`).
- **Unchanged trust and verification boundaries:** Separate **Cartridge Proxy** and **Sandbox Auth Proxy** processes ([ADR-0002](0002-separate-proxy-trust-boundaries.md), [ADR-0005](0005-ensemble-manifest-and-managed-proxy-lifecycle.md)), lean core optional extras ([ADR-0004](0004-unified-single-package-optional-extras.md)), and no-shadow-runner discipline in `experiments/` ([ADR-0003](0003-experiments-provenance-and-dogfooding.md)) remain unchanged.
- **Migration compatibility:** Existing `wsp swarm {validate,run,recommend}` commands for Legion `spec.yaml` remain intact while runner adapters converge behind `SwarmSpec`; detailed field definitions remain in the versioned `wsp-swarm/v1` schema specification rather than this ADR.
