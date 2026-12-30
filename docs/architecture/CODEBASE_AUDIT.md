# Codebase Architecture Audit (`wsp-workbench`)

This audit tracks deepening work using the `codebase-design` vocabulary (**module**, **interface**, **depth**, **seam**, **adapter**, **leverage**, **locality**) and `DEEPENING.md` dependency categories.

## Landed Deepenings

### 1. Cross-Proxy Telemetry Encoding Discrepancy (`#4`) — **Landed (Shared Fixtures); 3rd Package Deferred**
- **Files:** `packages/wsp-evolve/src/wsp_evolve/telemetry.py`, `packages/evoswarm/src/evoswarm/telemetry.py`, `tests/integration/test_telemetry_contract.py`.
- **Resolution:** Aligned OTLP `arrayValue` and JSONL list/nested-null parity across both proxies with shared contract fixtures and an in-process HTTP collector round-trip.
- **Deferred:** Keep a third shared stdlib package (`wsp-telemetry`) speculative until ongoing maintenance cost earns another distributable artifact.

### 2. Cartridge Identity, Donor-Basis Lookup, Admin Swap Seam & Live Steward (`#6`, `#9`) — **Landed; Internals Deferred**
- **Files:** `packages/wsp-evolve/src/wsp_evolve/cartridge_id.py`, `packages/wsp-evolve/src/wsp_evolve/core.py`, `packages/wsp-evolve/src/wsp_evolve/admin_client.py`, `packages/wsp-evolve/src/wsp_evolve/cli.py`, `packages/wsp-evolve/src/wsp_evolve/proxy.py`, `packages/wsp-evolve/src/wsp_evolve/live_steward.py`.
- **Resolution:**
  - `#6`: Extracted canonical `wsp_evolve.cartridge_id` and removed `live_steward.py`'s private imports from `proxy.py`.
  - `#9`: Added `wsp_evolve.core.resolve_donor_bases` (fixing `cli.py`'s unchecked glob decoy bug), stdlib-only `wsp_evolve.admin_client` (`CartridgeAdminClient`, `HttpCartridgeAdminClient`, `InMemoryCartridgeAdminClient`, `validate_swap_response`) with pre-dispatch identity checks and consistent route normalization, wired `LiveRecipeSteward(admin_client=...)` validating both `swap_fn` and injected clients, and collapsed `step()`'s 9 exit branches into `_finalize_decision(...)`.
- **Deferred:** Keep `proxy.py` internal splitting (`CartridgeResolver`, `LoraSlotPool`, `CartridgeProxyServer`) and `live_steward.py` detector extraction (`DriftDetector`, `GMMOutlierDetector`) deferred until a second independent caller earns separate modules.

### 3. Ephemeral Substrate Actor Session (`#8` + Closeout PR) — **Landed**
- **Files:** `packages/evoswarm/src/evoswarm/sandboxes/actor_session.py`, `substrate.py`, `packages/evoswarm/src/evoswarm/evaluators/binary_fuse.py`, `experiments/sandbox_client.py`.
- **Resolution:** Extracted `SubstrateActorSession` behind the `ProcessRunner` **seam** (`SubprocessProcessRunner` / in-memory fake **adapter**) with definitive `already exists` ownership checks, pre-dispatch deadline enforcement, nonblocking stderr chunk reading using `selectors.DefaultSelector` (safe for high-numbered descriptors >= 1024), and fault-isolated teardown. Delegated `SubstrateSandbox`, `BinaryFuseEvaluator` (removing private `_ate_prefix`), and `experiments/sandbox_client.py`.

### 4. Isolated Python Fanout Evaluator (`#7`) — **Landed**
- **Files:** `packages/evoswarm/src/evoswarm/evaluators/sandboxed.py`, `packages/evoswarm/src/evoswarm/evaluators/__init__.py`, `packages/evoswarm/tests/test_sandboxed_fanout.py`.
- **Resolution:** Added `FanoutTask`, `FanoutRecord`, `FanoutRunner`, `SubprocessFanoutRunner`, `run_substrate_fanout_batch`, and graduated `extract_stdout_diagnostic`, plus `SandboxedEvaluator.evaluate_source` / `evaluate_sources_batch` (frozen, picklable). Enforced inner timeouts with wrapper overhead, FIFO wave deadlines, partial `TimeoutExpired` stdout preservation, duplicate ID rejection, dict mapping validation, and `(ValueError, RecursionError)` per-line JSONL isolation. Replaced private `_parse_payload` peeks in `test_cli_and_mcp.py`.

### 5. Manifest Wiring & Declarative Python Campaign Runner (`#5`, `#10`) — **Landed**
- **Files:** `experiments/manifest.py`, `experiments/campaign_core.py`, `experiments/py_campaign_runner.py`, `experiments/run_campaign.py`, `experiments/py_opt_harness.py`, `experiments/py_canary_bank.py`, `experiments/run_placebo_replication.py`, `experiments/run_m42b_ext.py`, `experiments/test_py_campaign_runner.py`.
- **Resolution:**
  - `#5`: Hardened atomic no-clobber manifests and added `CampaignSession.open(...)`.
  - `#10`: Added declarative `CampaignSpec` / `ArmPolicy` / `BlockSpec` / `PromptTreatment` contract (experimental treatments bolt on via JSON config and rip out cleanly with zero runner edits), retired bespoke `run_caveman_ab.py` / `test_caveman_ab.py`, wired explicit ports (`ChatClient`, `CandidateEvaluatorPort` on `run_substrate_fanout_batch`, `ServedModelsPort` removing global monkeypatches, `CartridgeAdminClient` with `StaticArmSwapError` guard, `StagingRepoStore`, `CanaryPanelPort`), enforced pre-swap dirty tracking + `BaseException` restore/retain, excluded late post-budget completions, enforced fail-closed paired schedule validation, and verified full normalized contracts (including canonical legacy M4.2 defaults) against supplied preregistrations. Closed `run_m42b_ext.py`'s ADR-0003 `CampaignSession` bypass.
- **Live-campaign gate:** Isolated subprocess parity tests cover valid, invalid, timeout, and malformed outputs, but live deployed-substrate vs. local-reference **Grader Parity** must still be verified before trusting any live Wave 2+ campaign results.

### 6. `evoswarm` `RunSpec`, Single Client Factory & Swarm Telemetry (`#11`) — **Landed**
- **Files:** `packages/evoswarm/src/evoswarm/evolve_bridge.py`, `cli.py`, `proxy.py`, `evaluators/sandboxed.py`, `generators/{pi_agent,swarm,vllm_openai}.py`, `scripts/run_battery.py`.
- **Resolution:** Replaced the 37-parameter `run_evolve` **interface** and three shallow factory classes (`VLLMOpenAIFactory`, `PiAgentFactory`, `SwarmFactory`) with cohesive frozen specs (`RunSpec`, `SandboxSpec`, `GeneratorSpec`, `TelemetrySpec`) and one picklable `OpenEvolveClientFactory` while preserving all CLI flags unchanged. Propagated the bound **Evaluator** into `SwarmLLM`, isolated `eval_phase="selection"` vs. `"final"` telemetry cursors, added `synthesizer_timeout_budget_s` + `swarm_selection_budget_s` + `asyncio.wait_for` wall-clock HTTP attempt timeouts, unified `prepare_sandbox_session`, and enforced complete JSON/SSE usage validation before treating `HostLLMProxy` totals as authoritative.
