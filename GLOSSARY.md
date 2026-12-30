# wsp-workbench

This context covers zero-training behavioral **Cartridges**, multi-LoRA serving, canary-gated online adaptation, sandboxed **Swarm** and evolutionary orchestration, and reproducible experimental **Campaigns**.

## Language

### Weight-Space Artifacts & Compilation

**Cartridge**:
A compact, hot-swappable low-rank weight patch bound to a single frozen base checkpoint for a specific behavioral role.
_Avoid_: Adapter (too generic), plugin, fine-tune, merged model

**Donor Basis**:
A reusable spectral decomposition of the weight delta between a post-trained donor checkpoint and its base checkpoint.
_Avoid_: Checkpoint diff, SVD cache, base weights

**Recipe**:
A declarative specification listing the base checkpoint, **Donor Bases**, per-layer or per-module weights, rank, and export format needed to reproduce a **Cartridge** deterministically.
_Avoid_: Config, preset, blend script

**Scorecard**:
The recorded benchmark evaluation accompanying a **Recipe**, measuring task accuracy, efficiency, and regression guardrails against both the untouched base checkpoint and a spectrum-matched random control.
_Avoid_: Eval log, leaderboard entry, report card

**Ensemble**:
A coordinated set of complementary **Cartridges** paired with one frozen base checkpoint and assigned to distinct agent roles rather than collapsed into a single blended **Cartridge**.
_Avoid_: Merge, soup, multi-adapter bag

### Serving & Adaptation

**Cartridge Proxy**:
The serving front door that maps role routes to active **Cartridges**, manages live LoRA slot capacity, serializes zero-drop swaps, and records per-turn telemetry.
_Avoid_: Auth proxy, LLM router, gateway

**Live Steward**:
The control loop that consumes telemetry alerts, proposes bounded **Recipe** mutations, runs the **Canary Gate**, and promotes or rolls back **Cartridges** through the **Cartridge Proxy**.
_Avoid_: Watcher (only the detector), coordinator, optimizer agent

**Canary Gate**:
A fixed, isolated pre-promotion evaluation comparing a candidate **Cartridge** against the currently active **Cartridge** before any swap serves live traffic.
_Avoid_: Smoke test, unit test, holdout check

**Level A Mutation**:
A zero-gradient change to **Recipe** weights, layer ramps, or module multipliers over existing **Donor Bases**, verified by the **Canary Gate** before promotion.
_Avoid_: Online fine-tuning, gradient step, prompt mutation

**Level B Distillation**:
A gradient-based or trajectory-derived update producing a new **Cartridge** from collected run traces, reserved for regimes where **Level A Mutation** cannot express the required behavior.
_Avoid_: Zero-training merge, online swap

### Sandboxed Evolution & Swarms

**Swarm**:
A role-specialized group of agents collaborating on a task through a shared **Message Board** under an explicit role specification.
_Avoid_: Parallel worker loop (no peer collaboration), thread pool, batch run

**Parallel Worker Loop**:
Multiple independent single-agent workers sampling and submitting **Candidate Programs** against a shared archive without peer-to-peer **Message Board** coordination.
_Avoid_: Swarm, multi-agent team

**Sandbox Auth Proxy**:
The host-side trust boundary that injects upstream credentials on behalf of sandboxed agents and accounts for inference spend against a run's token allowance.
_Avoid_: Cartridge proxy, API wrapper, reverse proxy

**Message Board**:
The append-only channel store used by agents in a **Swarm** to share hypotheses, critiques, and alerts without sharing mutable filesystems.
_Avoid_: Blackboard cache, shared memory, chat log

**Candidate Program**:
A single proposed source artifact produced by an agent and scored by an **Evaluator** to compete for retention in the evolutionary archive.
_Avoid_: Submission script, solution file, patch blob

**Evaluator**:
An isolated, zero-egress execution boundary that scores a **Candidate Program** in a fresh environment and returns structured metrics and failure classifications.
_Avoid_: Grader helper, judge LLM, test runner

**Budget Clamp**:
A pre-request generation limit derived from estimated remaining allowance and reconciled against reported usage after each response completes.
_Avoid_: Hard cap, rate limit, timeout

### Experimental Campaigns

**Campaign**:
A versioned, preregistered experiment executing one or more paired arms under a fixed budget, explicit stopping rule, and immutable **Campaign Manifest**.
_Avoid_: Run, benchmark script, POC, scratch test

**Campaign Manifest**:
The tamper-evident provenance record written before a **Campaign** begins, binding the commit revision, clean-tree flag, canonical configuration hash, model revision, runtime image digest, and seed.
_Avoid_: Run metadata, lockfile, summary JSON

**Placebo Arm**:
A control arm running the exact same proposer, mutation bounds, **Canary Gate**, and compute budget as the treatment arm, fed state-decoupled historical telemetry instead of live run telemetry.
_Avoid_: Null baseline, dummy arm, static arm

**Trigger Parity**:
The invariant guaranteeing that compared adaptive arms receive identical mutation-opportunity schedules, mutation bounds, and overhead accounting.
_Avoid_: Fair schedule, equal iterations

**Grader Parity**:
Verified exact score agreement between a remote isolated **Evaluator** and the local reference evaluator on an identical set of **Candidate Programs**.
_Avoid_: Smoke parity, spot check
