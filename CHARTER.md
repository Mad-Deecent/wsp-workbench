# Product Charter — wsp-workbench

## Mission

**WSP Workbench is a hardware-agnostic, privately deployable platform for making advanced weight-space programming, collaborative agents, and adaptive optimization accessible, reproducible, and operationally practical. Original scientific research is a secondary objective.**

- **Accessibility** means reducing barriers to adoption, integration, and operation across teams and environments.
- **Private deployment** means retaining full control over infrastructure, data, models, and execution.

`wsp-workbench` is designed to run across illustrative deployment profiles — **not** architectural constraints:

1. **Individual workstations** running local models and isolated local or containerized toolchains.
2. **Multi-GPU research environments** scaling concurrent search, multi-model ensembles, and evaluation fan-out.
3. **Distributed enterprise infrastructure** with strict data governance, network isolation, and observability requirements.

**Guiding architectural principle:** *Minimize the infrastructure required to get started without constraining the infrastructure available to scale.*

We prioritize local execution, portability, computational efficiency, reproducibility, isolation, usability, and independence from external services. Established research is an implementation opportunity: replication, simplification, and engineering validation are legitimate deliverables, and **if a simpler mechanism (such as frozen specialists paired with evolving external memory) delivers equivalent or superior practical utility relative to its compute cost and operational complexity, we favor it** over heavier weight-adaptation machinery.

`wsp-workbench` builds this capability from the bottom up:

1. **Latent / weight-space foundation (current focus):** Compile zero-training behavioral **Cartridges** from compatible donor checkpoints, compose them inside role-specialized **Ensembles** on one frozen **Base Checkpoint**, serve them through the **Cartridge Proxy**, and adapt mutable agents online without gradients (**Live Steward** + **Canary Gate**) where evidence justifies the cost over simpler alternatives.
2. **Task-agnostic harness seam:** Dispatch **Swarms** (one or more **Ensembles**) or single-agent loops into isolated **Sandboxes** against whatever environment, tools, or **Evaluator** a team brings, with evolutionary search and optional evolving external memory when an **Evaluator** provides a feedback signal.
3. **Retrieval & episodic memory (future layer, out of scope for now):** Connecting cross-run retrieval into the harness and weight layer once Layers 1 and 2 are proven.

Even without any hosted demo, a user with a local GPU and a verifiable **Task** should be able to either pull a published **Recipe** / **Ensemble** or author and measure their own, run it through `wsp`, and inspect honest evidence of what worked, what did not, and what it cost.

## User Experience (Illustrative Example, Not Mandatory Sequence)

An engineer or researcher wants to optimize a C99 data structure (or verify a Lean proof, or tune a numerical kernel) on a local workstation, a multi-GPU research server, or private enterprise infrastructure where one base model struggles on its own:

1. They select a published **Ensemble** (or mix and match published **Cartridge** **Recipes**) whose published benchmark results fit their **Base Checkpoint** and **Task** class — or, if existing artifacts fall flat, they check donor compatibility (`wsp weights check`), author a new **Recipe** / **Ensemble**, and measure it against their task verifier and the untouched base model.
2. They supply their **Task** inputs, a target **Sandbox** image containing their toolchain, and an **Evaluator** that scores candidate outputs.
3. They run `wsp` against their local OpenAI-compatible/vLLM endpoint. The workbench manages a separate **Cartridge Proxy** process (per [ADR-0002](docs/adr/0002-separate-proxy-trust-boundaries.md)), dispatches specialist agents collaborating over a **Message Board** inside isolated **Sandboxes**, runs a baseline check once in the target **Sandbox**, and evolves candidates — optionally adapting mutable agents' **Cartridges** via **Live Steward** + **Canary Gate** while keeping anchor roles frozen.
4. When an **Evaluator** crashes or the **Sandbox** toolchain is broken, the baseline check fails immediately with diagnostics rather than burning compute. When online weight adaptation fails its **Canary Gate**, the proxy rolls back cleanly and retains the previous verified **Cartridge**.

## Functional Requirements

- **FR-01 — Deterministic Cartridge compilation & typed architecture gating:** Check base and donor **Architecture Family** / **Model Type** independently alongside tensor/ABI and spectral compatibility, cache reusable **Donor Bases**, compile reproducible **Cartridges** from declarative **Recipes**, and export standard LoRA artifacts.
- **FR-02 — Authoring & consuming declarative Ensembles and Recipes:** Support both pulling off-the-shelf artifacts and authoring/exporting custom **Recipes** and **Ensembles** (role contracts with `use_for`/`avoid_for`, delegation, budget shares, and frozen-vs-mutable adaptation rules) under `recipes/` and `examples/`.
- **FR-03 — Safe multi-LoRA serving & online adaptation:** Route agent traffic through a separate **Cartridge Proxy** process ([ADR-0002](docs/adr/0002-separate-proxy-trust-boundaries.md)) with serialized zero-drop swaps, bounded **Live Steward** proposals (**Level A Mutation**), and **Canary Gate** rollback.
- **FR-04 — Pluggable Sandbox, unified Swarm dispatch & resumable Run Sessions:** Dispatch single-agent loops or **Swarms** (`1..M` **Ensembles** under a single `wsp-swarm/v1` front door, per [ADR-0006](docs/adr/0006-swarm-top-level-spec-and-execution-front-door.md)) over pluggable **Sandbox** backends (`docker` or cluster sandboxes for untrusted candidates; `local` for trusted code only, with no filesystem or network isolation) with user-provided container images and **Evaluators**, running a target-**Sandbox** baseline check when an **Evaluator** is configured and persisting resumable **Run Sessions** ([ADR-0007](docs/adr/0007-run-session-ledger-and-checkpoint-resume.md)) for evolutionary runs so interrupted runs recover through the last committed checkpoint.
- **FR-05 — Separation of user tasks vs. developer benchmarks:** Keep user-facing task execution cleanly in `src/wsp_workbench/` (`wsp` CLI) and developer A/B/placebo evaluations strictly in `experiments/` — where developer benchmarks must exercise the real `wsp` primitives rather than bypassing them with shadow runners.
- **FR-06 — Bundled portable agent skills (deferred until FR-01–04 stabilize):** Ship thin, leak-free skills under `skills/` that operate `wsp` directly so users and agents follow platform contracts without ad-hoc workaround scripts.

## Quality Requirements

- **NFR-01 — Brutal honesty & reproducibility:** Every published **Recipe** / **Ensemble** benchmark record (`scorecard.json`) and evaluation finding retains positive, negative, and null results, records immutable provenance (commit SHA, config hash, model revision, sandbox image digest, seed) with fail-closed resume drift checks ([ADR-0007](docs/adr/0007-run-session-ledger-and-checkpoint-resume.md)), preserves historical canonical hashes, and gates static artifacts against both the frozen base model and a spectrum-matched random control (while evaluating online Hypothesis A — adaptation vs. frozen **Ensemble** — and online Hypothesis B — telemetry-guided vs. matched-schedule placebo — independently under matched compute budgets including **Canary Gate** overhead; failure of B does not invalidate A). *Challengeable by:* re-running the recorded `experiments/` spec from the pinned commit and verifying provenance hashes and raw logs.
- **NFR-02 — Lean core & clean optional boundaries:** Installing core `wsp-workbench` stays fast and free of heavy ML or orchestrator dependencies (`torch`, `numpy`, `openevolve`, `legion`), isolated behind explicit optional extras verified in non-editable wheel CI. *Challengeable by:* clean-venv wheel install and import boundary tests.
- **NFR-03 — Fail-closed safety & process isolation:** Untrusted candidate code executes only inside isolating **Sandbox** backends (`docker` or cluster sandboxes) with strict timeouts — never on `local`, which is strictly trusted-code-only with neither filesystem nor network isolation; **Cartridge Proxy** and **Sandbox Auth Proxy** remain separate processes ([ADR-0002](docs/adr/0002-separate-proxy-trust-boundaries.md)); static benchmark arms cannot invoke live weight swaps; failed proxy/steward operations roll back and never leak upstream credentials. *Challengeable by:* negative tests covering credential redaction, swap guards, timeouts, two-process `traceparent` propagation, and teardown on interrupt.
- **NFR-04 — Platform portability & verifiable private deployment:** Core package, **Recipes**, **Ensembles**, examples, and bundled skills contain zero private infrastructure, hostnames, or cluster-specific assumptions, and impose zero mandatory external APIs or telemetry egress. Defaults must point to local/loopback endpoints (never cloud APIs), and offline/air-gapped operation must be verifiable through actual dependency, network, and data-flow checks across representative deployment profiles (individual workstation, multi-GPU research environment, and distributed enterprise infrastructure). *Challengeable by:* automated leak checks, dependency/egress audits, offline execution tests, and running examples on stock Docker + any local OpenAI-compatible/vLLM server.
- **NFR-05 — Active resource utilization & operator-configurable policy:** Actively leverage available compute within existing infrastructure permissions and operational safeguards. Never artificially constrain GPU utilization, model size, parallelism, concurrency, or inference budgets without an explicit experimental or operational justification. Retain matched compute budgets strictly as experimental controls for fair scientific comparisons rather than product limitations, and treat resource limits as operator-configurable policies. *Challengeable by:* configuration reviews verifying default policies do not silently throttle hardware, context length, or concurrency.

## Non-Goals and Boundaries

- **Not a domain toolchain:** `wsp-workbench` does not bundle Lean, EDA/chip simulators, C compilers, or data-lake connectors. Users supply their own **Sandbox** image, **Evaluator**, or domain tools.
- **Not a hosted cluster manager or gateway:** Cluster deployment, GPU slicing, shared model routing, and node scheduling live outside `wsp-workbench`; the workbench only talks to an endpoint URL and a pluggable **Sandbox** backend.
- **Not a general enterprise agent platform (yet):** Open-ended non-verifiable workflows may use standalone collaborative **Swarms**, but online weight-space self-evolution requires a measurable feedback signal and is not promised where no **Evaluator** exists.
- **Not a clinical-trial CLI for end users:** Multi-arm schedules, paired seeds, placebo controls, and permutation tests belong in `experiments/` for developer validation and research verification — not in the everyday user workflow.
- **Not mandatory local-vs-sandbox parity for every user:** Everyday runs execute one baseline check inside the target **Sandbox** (so container-only toolchains like EDA or Lean work). Local-vs-sandbox **Grader Parity** (`wsp check-parity`) stays opt-in for users and mandatory for remote developer benchmark graders/proxies.
- **Replaceable choices (not hard constraints):** Specific upstream runners (OpenEvolve, Legion, Pi), specific base models, and specific example tasks (C99, Python numerical optimization, math/proofs) are interchangeable behind clean seams.

## Success and Open Questions

**Supporting evidence:**
- On at least 2–3 concrete example domains across representative deployment profiles, a base model equipped with a published **Cartridge** / **Ensemble** / **Swarm** configuration demonstrably outperforms the required controls under matched total compute (including inference, memory operations, proposal generation, weight composition, validation, **Canary Gate** overhead, rollback, and evaluation — allowing cheaper arms to reinvest saved compute into additional search), running strictly through `wsp` with zero workaround scripts:
  - *Static **Cartridge** / **Ensemble** claims:* outperform both the frozen **Base Checkpoint** and a spectrum-matched random control.
  - *Online adaptation claims (product engineering decision):* evaluate Online Hypothesis A (canary-gated adaptation vs. frozen **Ensemble**), Online Hypothesis B (telemetry-guided vs. matched-schedule randomized proposals, matching attempts never accepted swaps), and comparison against **frozen specialists + evolving external memory (Arm B)** independently under matched total compute; failure of B does not invalidate A.

**Falsifying evidence:**
- *Static **Cartridges** / **Ensembles**:* fail to beat the frozen **Base Checkpoint** or a spectrum-matched random control under matched budgets.
- *Online Hypothesis A (adaptation vs. static):* canary-gated online weight-space adaptation fails to beat a frozen **Ensemble** under equal total compute (charging all adaptation and **Canary Gate** overhead).
- *Online Hypothesis B (guided vs. placebo):* telemetry-guided proposals fail to beat a matched-schedule placebo under identical proposal opportunities, candidate constraints, **Canary Gate**, and budget (randomizing proposal choice only; matching attempts, never accepted swaps).
- *Weight adaptation vs. evolving external memory (product default rule):* Uses the exact fixed-budget, hardware-agnostic rule preregistered in [`docs/research/literature_audit.md`](docs/research/literature_audit.md) (scalar `A`, `B`, `C`, `D` = paired arithmetic mean across all `N` seeds of each arm-seed's single frozen winner evaluated once on unseen held-out inputs, with invalid candidates scored `0.0`). Let `gt(x, y, m)` denote `x > y` AND `x ≥ (1 + m) × y`. Define `M* = B` if `gt(B, A, 0.03)` else `A`, and `W* = D` if `D > C` else `C`. Adopt **`W*`** if and only if `gt(W*, A, 0.03)` AND `gt(W*, B, 0.05)`; otherwise adopt **`M*`** (`A=B=C=D=0 → A`). Peak VRAM/RAM, throughput, concurrency scaling, wall-clock time, and operational complexity are **non-gating operator-facing diagnostics**, not adoption gates or hardware eligibility caps.

If Online Hypothesis B is null while Hypothesis A succeeds, we report B honestly and retain canary-gated exploration (or improve the proposer) rather than discarding online adaptation. Only if Hypothesis A fails — or loses in practical utility to Arm A or Arm B — do we default to the stronger simpler workflow (Arm A or Arm B) plus Layer 2 harness improvements.

**Open questions:**
- Concrete execution-strategy adapter mappings from runner-agnostic `wsp-swarm/v1` and `wsp-ensemble/v1` role bindings ([ADR-0005](docs/adr/0005-ensemble-manifest-and-managed-proxy-lifecycle.md), [ADR-0006](docs/adr/0006-swarm-top-level-spec-and-execution-front-door.md)) to upstream runners (OpenEvolve, Legion).
- Which 2–3 showcase **Recipes** / **Ensembles** + benchmark results we prioritize proving end-to-end first.

## Recurring Check (For Development & Review Instructions)

> Read `CHARTER.md` at the start of development or review and after handoff or context loss. Identify the user outcome, applicable requirements (`FR-*` / `NFR-*`), and acceptance evidence. Revisit them at each consequential design decision, scope change, and milestone. Before closing, compare the delivered behavior with the charter and state what remains unverified. Resolve material conflicts with the owner; do not silently revise intent to fit code or tests.
