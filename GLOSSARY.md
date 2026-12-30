# wsp-workbench

This context covers zero-training behavioral **Cartridges**, multi-agent **Ensembles**, multi-LoRA serving, canary-gated online adaptation, and sandboxed **Swarm** orchestration.

## Language

### Weight-Space Artifacts & Compilation

**Base Checkpoint**:
The pinned pretrained foundation model (`model_id` and revision) shared by a **Cartridge** or every agent in an **Ensemble**.
_Avoid_: Parent model, backbone, base weights

**Architecture Family**:
The decoder weight-layout contract telling the compiler how layers and projections are structured and packed (for example, `qwen2`, `llama`, `gemma2`, `phi3`).
_Avoid_: Model type, model family (when ambiguous)

**Model Type**:
The upstream checkpoint configuration's exact `model_type` identifier (for example, `qwen3`, `qwen2_moe`, `mistral`) mapped to an **Architecture Family**.
_Avoid_: Architecture family (conflated)

**Cartridge**:
A compact, hot-swappable low-rank weight adapter compiled from a **Recipe** and **Donor Bases** on a frozen **Base Checkpoint**, provisioned by the **Cartridge Proxy** to enhance an agent's capability.
_Avoid_: Adapter (too generic), plugin, fine-tune, merged model

**Donor Basis**:
A reusable spectral decomposition of the weight delta between a post-trained donor checkpoint and its **Base Checkpoint**.
_Avoid_: Checkpoint diff, SVD cache, base weights

**Recipe**:
A declarative specification describing how to compile a single **Cartridge** from a **Base Checkpoint** and **Donor Bases** (layer/module weights, rank, and export format).
_Avoid_: Config, preset, blend script, Ensemble recipe, Swarm recipe

**Scorecard**:
The published benchmark results accompanying a shared **Recipe** or **Ensemble**, measuring task accuracy, efficiency, and guardrail checks against the untouched **Base Checkpoint** and a matched control. Users consuming published artifacts do not need to author a **Scorecard**.
_Avoid_: Eval log, leaderboard entry, report card

### Roles, Ensembles & Swarms

**Role**:
A named behavioral slot inside an **Ensemble** defining what an agent should do (`use_for`), what it should avoid (`avoid_for`), its **Cartridge**, delegation targets, budget share, and whether its **Cartridge** is frozen or mutable.
_Avoid_: Worker type, prompt slot, model alias

**Ensemble**:
A collection (squad) of agents bundled together for their complementary behaviors — each assigned a **Role** and enhanced by a **Cartridge** provisioned by the **Cartridge Proxy** on one shared frozen **Base Checkpoint**.
_Avoid_: Merge, soup, multi-adapter bag, cartridge bundle

**Swarm**:
One or more **Ensembles** executing a **Task** under a shared execution strategy, optionally collaborating through a shared **Message Board** when enabled by that strategy.
_Avoid_: Parallel worker loop (no Ensemble structure), thread pool, single-agent batch

**Task**:
The domain problem supplied by the user: a goal, optional starting artifact and **Evaluator**, and target **Sandbox** environment.
_Avoid_: Benchmark (reserved for developer validation in `experiments/`), campaign

**Sandbox**:
An execution environment where agents and **Evaluators** run user-supplied toolchains and candidate artifacts. Isolating backends (`docker`, cluster sandboxes) confine untrusted candidates; the `local` backend is strictly trusted-code-only (no filesystem or network isolation).
_Avoid_: Container (implementation choice), worker node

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

### Sandboxed Evolution & Execution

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

**Run Session**:
A durable, provenance-pinned execution ledger tracking an evolutionary run across one or more resumed segments — linking configuration hashes, progress, cumulative budget accounting, isolated trace segments, and checkpoint pointers so interrupted runs recover through the last committed checkpoint.
_Avoid_: Campaign manifest (reserved for controlled benchmarks in `experiments/`), checkpoint file, log dump

### Developer Benchmarks & Evals

Controlled A/B comparisons, placebo controls, preregistration manifests, and parity terminology belong exclusively to the separate evaluation context in [`experiments/GLOSSARY.md`](experiments/GLOSSARY.md).
