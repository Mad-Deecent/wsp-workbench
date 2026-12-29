# Experimental Campaigns (`experiments`)

This context covers reproducible benchmarks comparing hypotheses across **Cartridges**, **Swarms**, and prompts while separating confirmatory evidence from exploratory follow-ups.

## Language

**Campaign**:
A versioned, preregistered experiment executing one or more paired arms under a fixed budget, explicit stopping rule, and immutable **Campaign Manifest**.
_Avoid_: Run, benchmark script, POC, scratch test

**Frozen Confirmatory Cohort**:
A preregistered set of paired blocks locked before inspecting results; no extension runs may be merged into it after observation.
_Avoid_: Final dataset, combined run, main results

**Extension Cohort**:
Additional paired blocks executed after inspecting a **Frozen Confirmatory Cohort**; reported strictly separately as exploratory or follow-up evidence.
_Avoid_: Extra seeds, backfill, rerun batch

**Campaign Manifest**:
The tamper-evident provenance record written before a **Campaign** begins, binding the commit revision, clean-tree flag, canonical configuration hash, model revision, runtime image digest, and seed.
_Avoid_: Run metadata, lockfile, summary JSON

**Placebo Arm**:
A control arm running the exact same proposer, mutation bounds, **Canary Gate**, and compute budget as the treatment arm, but fed state-decoupled historical telemetry instead of live run telemetry.
_Avoid_: Null baseline, dummy arm, static arm

**Trigger Parity**:
The experimental invariant guaranteeing that compared adaptive arms receive identical mutation-opportunity schedules, mutation bounds, and overhead accounting so differences reflect the effect of telemetry alignment across the adaptive loop rather than timing or compute.
_Avoid_: Fair schedule, equal iterations, selection-quality isolation (requires a separate identical-candidate-pool control; a **Placebo Arm** feeds different telemetry into candidate generation)

**Grader Parity**:
Verified exact score agreement between a remote isolated **Evaluator** and the local reference evaluator on an identical set of **Candidate Programs**.
_Avoid_: Smoke parity, spot check
