# Weight-Space Compilation & Serving (`wsp-evolve`)

This context covers zero-training extraction of behavioral directions from open checkpoints, declarative recipe validation, multi-specialist serving, and canary-gated online adaptation.

## Language

### Artifacts & Compilation

**Cartridge**:
A compact, hot-swappable low-rank weight patch bound to a single frozen base checkpoint and intended for a specific behavioral role.
_Avoid_: Adapter (too generic), plugin, fine-tune, merged model

**Donor Basis**:
A cached spectral decomposition of the weight delta between a post-trained donor checkpoint and its base checkpoint, reused across compilations without re-reading raw donor weights.
_Avoid_: Checkpoint diff, SVD cache, base weights

**Recipe**:
A declarative specification listing the base checkpoint, **Donor Bases**, per-layer or per-module weights, rank, and export format needed to reproduce a **Cartridge** deterministically.
_Avoid_: Config, preset, blend script

**Scorecard**:
The recorded benchmark evaluation accompanying a **Recipe**, measuring task accuracy, efficiency, and regression guardrails against both the untouched base checkpoint and a spectrum-matched random control.
_Avoid_: Eval log, leaderboard entry, report card

**Ensemble**:
A coordinated set of complementary **Cartridges** mounted on one frozen base checkpoint and assigned to distinct agent roles rather than collapsed into a single blended **Cartridge**.
_Avoid_: Merge, soup, multi-adapter bag

### Serving & Adaptation

**Cartridge Proxy**:
The HTTP serving front door that maps role routes to loaded **Cartridges**, manages GPU slot capacity, supports zero-drop hot swaps, and emits per-turn telemetry.
_Avoid_: Auth proxy, LLM router, gateway

**Live Steward**:
The control loop that consumes telemetry alerts, proposes bounded **Recipe** mutations, runs the **Canary Gate**, and promotes or rolls back **Cartridges** through the **Cartridge Proxy**.
_Avoid_: Watcher (only the detector), coordinator, optimizer agent

**Canary Gate**:
A fixed, isolated pre-promotion evaluation comparing a candidate **Cartridge** against the currently active **Cartridge** before any swap is allowed to serve live traffic.
_Avoid_: Smoke test, unit test, holdout check

**Level A Mutation**:
A zero-gradient change to **Recipe** weights, layer ramps, or module multipliers over cached **Donor Bases**, compiled quickly on CPU and verified by the **Canary Gate**.
_Avoid_: Online fine-tuning, gradient step, prompt mutation

**Level B Distillation**:
A gradient-based or trajectory-derived update producing a new **Cartridge** from collected run traces, reserved for regimes where **Level A Mutation** cannot express the required behavior.
_Avoid_: Zero-training merge, online swap
