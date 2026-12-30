# Evolutionary Search & Online Canary-Gated Adaptation

`wsp-workbench` operates two distinct feedback loops that work together when a **Task** provides a measurable **Evaluator**:

1. **Candidate Program Evolution** searches the space of *programs* (artifacts) against a fixed Evaluator.
2. **Online Weight-Space Adaptation** searches the space of *Recipes* (Cartridge weights) for mutable roles, gated by an isolated **Canary Gate** before serving live traffic.

```mermaid
flowchart TB
    subgraph Loop1["Loop 1: Candidate Program Evolution (wsp evolve)"]
        Archive["MAP-Elites / Archive\n(OpenEvolve controller)"] --> Gen["Generate Candidate\nvia Auth Proxy + Cartridge Proxy"]
        Gen --> Eval["Configured Evaluator Backend\n(docker: network=none, python -I -B)"]
        Eval -->|"metrics + validity"| Archive
    end

    subgraph Loop2["Loop 2: Online Level A Adaptation (Caller-Wired LiveRecipeSteward)"]
        Tele["JSONL Event Stream\n(proxy + enriched eval fields)"] --> Detect["DriftDetector (Page-Hinkley)\n+ optional GMMOutlierDetector"]
        Detect --> Propose["Bounded Level A Mutation\n(over cached Donor Bases)"]
        Propose --> Canary["Caller-Supplied\nCanary Gate"]
        Canary -->|"pass"| Swap["Serialized /admin/swap\n(mutable roles only)"]
        Canary -->|"fail"| Rollback["Keep Previous Cartridge"]
    end

    Gen -.->|"per-turn telemetry"| Tele
    Swap -.->|"active Cartridge"| Gen
```

## Loop 1: Candidate Program Evolution (`wsp evolve`)

The current evolutionary runner (`src/wsp_workbench/evolution/runner.py`) integrates OpenEvolve behind a replaceable seam ([`CHARTER.md`](../CHARTER.md)). On each iteration:

1. The controller selects a parent program from its archive (island/MAP-Elites population) and requests a candidate patch or rewrite through `HostLLMProxy` (and optionally `CartridgeProxyServer`).
2. Each candidate is scored by the configured **Evaluator** backend (`docker` or `substrate` for isolated execution; default CLI `--sandbox local --eval-sandbox auto` resolves to `none` — see [`security-and-isolation.md`](security-and-isolation.md)).
3. Valid scored candidates are inserted back into the archive, and periodic archive checkpoints are written to `checkpoints/checkpoint_*`.

### Reporting Completion Validity Independently of Score

Under a fixed token budget, a model or Cartridge can fail to produce executable code within the generation cap (for example, hitting length truncations on `12/12` iterations). That outcome is scientifically meaningful — **not** an infrastructure crash:

- Completion/validity (`valid_candidates`, `truncations`) is tracked independently of optimization quality (`baseline_score`, `best_score`, `best_generated_score`, `improvement_over_baseline`).
- Completed searches with `0/N` valid candidates can be preserved distinctly (`outcome_status = "completed_zero_valid_candidates"`, keeping `best_score = baseline_score`, `best_generated_score = null`, `improvement_over_baseline = 0.0`) only when trace and log checks confirm there were no infrastructure or HTTP errors.

### Current Status & Tracked Limitations

- **Resumable run sessions:** `wsp evolve` persists durable `wsp-run-session/v1` ledgers (`session.json`) and supports `--resume` / `--strict-resume` through the last committed `checkpoints/checkpoint_*` directory (see [`swarms-and-ensembles.md`](swarms-and-ensembles.md)).
- **Swarm runner convergence:** `wsp evolve` accepts both `--swarm` (`wsp-swarm/v1`) and `--ensemble` (`wsp-ensemble/v1`), documented in [`swarms-and-ensembles.md`](swarms-and-ensembles.md); `wsp swarm {validate,run}` still wraps 1:1 Legion `spec.yaml` (and `wsp swarm recommend` emits either Legion `spec.yaml` or OpenEvolve `config.yaml` via `--kind evolve`) while runner adapters converge behind `SwarmSpec`.

## Loop 2: Online Weight-Space Adaptation (`LiveRecipeSteward`)

Marking a role mutable in an **Ensemble** does **not** automatically start online adaptation during `wsp evolve`. Callers must explicitly instantiate and wire `LiveRecipeSteward` (including a caller-supplied canary evaluator), construct a `TelemetryWatcher` (optionally enabling `GMMOutlierDetector`), and poll a JSONL file via `poll_jsonl(path)` (OTLP export is a separate observability sink and is not ingested by `TelemetryWatcher`):

1. **Observe (`TurnObservation`):** `TelemetryWatcher.poll_jsonl()` tails JSONL records matching `route_name` (ignoring `wsp.admin.swap` events and other routes). Proxy inference records carry token counts, latency, finish reasons/truncations, and error classes; `score_delta` and `diff_novelty` originate in **evaluator telemetry** (`evoswarm.eval.candidate` spans in `src/wsp_workbench/evolution/evaluators/sandboxed.py`), not in `CartridgeProxyServer` request events. Any missing field defaults to `0.0` in `TurnObservation.from_event()`, so callers must enrich/join observations with evaluator features before relying on four-feature detection.
2. **Detect:**
   - `DriftDetector` runs Page-Hinkley change-point detection across monitored turn metrics.
   - `GMMOutlierDetector` (optional `[drift]` extra, pure NumPy) fits a diagonal-covariance 2–3 component 4D Gaussian Mixture Model via EM to flag anomalous turns.
3. **Propose (Level A Mutation):** Proposes bounded zero-gradient adjustments (`MutationBounds`) to **Recipe** weights, layer ramps, or module multipliers over already-cached **Donor Bases**. (**Level B Distillation**, which uses gradients or trajectory-derived updates, is reserved for regimes Level A cannot express.)
4. **Verify (`Canary Gate`):** Calls the caller-supplied canary evaluation for the newly compiled candidate **Cartridge** before any swap touches live traffic.
5. **Promote or roll back:** Only candidates that pass the **Canary Gate** are promoted via serialized `/admin/swap` calls on the Cartridge Proxy admin listener. Failed candidates are discarded and the previous verified Cartridge stays active. Frozen roles always reject swaps (`RouteFrozenError`).

## Evaluation & Falsification Discipline

Following [`CHARTER.md`](../CHARTER.md), `wsp-workbench` separates three independent empirical claims and reports positive, negative, and null outcomes honestly:

| Claim | Control(s) | Requirement |
| --- | --- | --- |
| **Static Cartridges / Ensembles** | Frozen **Base Checkpoint** AND spectrum-matched random control | Outperform both under matched compute budgets |
| **Online Hypothesis A** *(adaptation vs. static)* | Frozen **Ensemble** | Canary-gated adaptation outperforms the frozen Ensemble under equal **total** compute (including all Canary Gate overhead) |
| **Online Hypothesis B** *(guided vs. placebo)* | Matched-schedule random placebo | Telemetry-guided proposals outperform randomized proposals under identical proposal opportunities, candidate constraints, Canary Gate, and budget |

**Hypothesis A and Hypothesis B are evaluated independently.** If Hypothesis B is null while Hypothesis A succeeds, we report B honestly and retain canary-gated exploration (or improve the proposer) rather than discarding online adaptation. Only if Hypothesis A itself fails under matched budgets do we fall back to verified static Ensembles and harness improvements instead of forcing online mutation where data does not earn it.

## Related Documents

- [`CHARTER.md`](../CHARTER.md) — mission, falsification criteria, and open questions.
- [`docs/security-and-isolation.md`](security-and-isolation.md) — Evaluator sandbox isolation and frozen role locks.
- [`docs/weight-space-programming.md`](weight-space-programming.md) — Recipes, Donor Bases, and Scorecard gates.
- [`META_NOTES.md`](../META_NOTES.md) — candid methodology lessons and recorded experiment notes.
