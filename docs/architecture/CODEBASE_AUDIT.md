# Codebase Architecture Audit (`wsp-workbench`)

This audit applies the `codebase-design` vocabulary (**module**, **interface**, **depth**, **seam**, **adapter**, **leverage**, **locality**) and `DEEPENING.md` dependency categories to the highest-churn areas of `wsp-workbench` after Wave 1 consolidation. Scope follows recent commit history and line-count concentration; no bulk rewrites are proposed or performed in this PR.

## Hot Spots Reviewed

| Path | Lines | Recent Churn / Role |
| --- | ---: | --- |
| `packages/wsp-evolve/src/wsp_evolve/proxy.py` | 2,309 | Cartridge Proxy: config, security validation, resolution, slot pool, HTTP serving |
| `experiments/py_opt_harness.py` | 1,562 | Python optimization driver, prompts, archive, board alerts, mutation proposer |
| `packages/wsp-evolve/src/wsp_evolve/live_steward.py` | 1,467 | Drift/GMM detectors, board client, mutation bounds, canary gate, steward loop |
| `experiments/py_canary_bank.py` | 1,321 | Python Canary Gate task bank and substrate grading |
| `experiments/m3_harness.py` | 1,029 | C99 optimization driver, `BudgetLedger`, OpenAI client, atomic JSONL helpers |
| `experiments/run_placebo_replication.py` | 931 | Paired B vs. Placebo harness importing 20+ symbols from `py_opt_harness.py` |
| `packages/evoswarm/src/evoswarm/evaluators/binary_fuse.py` | 867 | Remote `binary-fuse-eval-v1` actor lifecycle + scoring |
| `packages/evoswarm/src/evoswarm/telemetry.py` | 779 | OTLP/HTTP JSON exporter + W3C `traceparent` + JSONL mirror |
| `packages/evoswarm/src/evoswarm/evolve_bridge.py` | 606 | OpenEvolve integration, sandbox resolution, telemetry wrapper |
| `packages/evoswarm/src/evoswarm/proxy.py` | 608 | Sandbox Auth Proxy (`HostLLMProxy`) |
| `packages/wsp-evolve/src/wsp_evolve/telemetry.py` | 486 | Parallel OTLP/HTTP JSON exporter + W3C `traceparent` + JSONL mirror |
| `packages/evoswarm/src/evoswarm/sandboxes/substrate.py` | 424 | `kubectl-ate` actor lifecycle, egress policy, cleanup sweeper |

---

## Deepening Candidates

### 1. Duplicated `traceparent` & OTLP/JSONL Telemetry Modules — **Strong**
- **Files:** `packages/wsp-evolve/src/wsp_evolve/telemetry.py` (486 L) and `packages/evoswarm/src/evoswarm/telemetry.py` (779 L).
- **Problem:** Two separate zero-dependency telemetry implementations duplicate W3C `traceparent` parsing/formatting, `_encode_otlp_value`, `_encode_otlp_attributes`, `SpanRecord`, and bounded background OTLP/HTTP + JSONL writers (1,265 L combined). Subtle **interface** drift already bit consolidation PR #1: `wsp_evolve.telemetry.parse_traceparent` returns a `TraceContext(trace_id, span_id, flags)` object (`telemetry.py:35–76`), while `evoswarm.telemetry.parse_traceparent` returns a bare `tuple[str, str, str]` (`telemetry.py:102`) and uses `trace_flags` instead of `flags` (`telemetry.py:88`). Function names also diverge (`new_trace_id` vs. `generate_trace_id`; `resolve_otlp_traces_url` vs. `normalize_otlp_traces_endpoint`).
- **Dependency category:** *In-process* for W3C parsing/OTLP encoding; *True external (Mock)* for the HTTP collector transport.
- **Proposed deepening:** Either keep the two implementations strictly separated behind an expanded wire-contract test suite (if zero cross-package runtime dependency is paramount), **or** extract a tiny third workspace package `packages/wsp-telemetry` (stdlib-only, zero torch, zero `openevolve`) exposing one canonical `TraceContext`, `format_traceparent`/`parse_traceparent`, and `TelemetryEmitter` **interface**.
- **Leverage & locality:** Eliminates ~450 L of drift-prone duplicate encoding logic, fixes `traceparent` contract mismatches once for both proxies (preserving ADR-0002's separate proxy processes), and concentrates OTLP queue/retry tests at one **seam**.
- **ADR check:** Compatible with ADR-0001 and ADR-0002 provided the shared module stays stdlib-only and introduces no dependency between `wsp-evolve` and `evoswarm`.

### 2. Private Cross-Module Imports & Monolithic `live_steward.py` / `proxy.py` — **Strong**
- **Files:** `packages/wsp-evolve/src/wsp_evolve/proxy.py` (2,309 L) and `packages/wsp-evolve/src/wsp_evolve/live_steward.py` (1,467 L).
- **Problem:** `live_steward.py:27` reaches past `proxy.py`'s public **interface** to import private helpers (`_hash_cartridge_dir` at `proxy.py:565` and `_safe_slug` at `proxy.py:166`). Inside `proxy.py`, five distinct concerns share one 2,309 L **module** (`ProxyConfig` loading at `417`, `validate_cartridge_dir` at `510`, `CartridgeResolver` at `579`, `LoraSlotPool` at `989`, and `CartridgeProxyServer` at `1524`). Inside `live_steward.py`, stateless math/detection (`DriftDetector` at `201`, `GMMOutlierDetector` at `303`), mutation policy (`MutationBounds` at `580`, `clamp_recipe_mutation` at `649`), HTTP alert delivery (`BoardAlertClient` at `493`), and orchestration (`LiveRecipeSteward` at `782`, `TelemetryWatcher` at `1376`) all live together — plus a private copy of `_atomic_write_json` (`live_steward.py:66`) duplicated in `experiments/m3_harness.py:126`.
- **Dependency category:** *In-process* (slug/hash, drift/GMM, mutation clamping) vs. *Remote but owned* (`BoardAlertClient`, vLLM/proxy admin HTTP).
- **Proposed deepening:** Promote cartridge identity (`safe_slug`, `hash_cartridge_dir`) to a small cohesive **module** (`cartridge_id.py` or public functions on `wsp_evolve.proxy`) so `live_steward` stops importing underscore internals. Next, split `proxy.py` only along real **seams** with independent tests (`CartridgeResolver` and `LoraSlotPool`), keeping `CartridgeProxyServer` as the single thin HTTP adapter over them.
- **Leverage & locality:** Prevents silent breakage when internal hashing or slug rules change; callers and tests cross the same public **interface** instead of reaching past it.

### 3. Heavy Experiment Harness Coupling (`run_placebo_replication.py` → `py_opt_harness.py`) — **Strong**
- **Files:** `experiments/py_opt_harness.py` (1,562 L), `experiments/m3_harness.py` (1,029 L), `experiments/run_placebo_replication.py` (931 L), `experiments/run_m42b_ext.py` (131 L).
- **Problem:** `run_placebo_replication.py:50–74` imports 23 symbols from `py_opt_harness.py`, including private internals (`_admin_post`, `_served_model_ids`). `m3_harness.py` (1,029 L) mixes C99-specific prompts (`SYSTEM_PROMPT`) with reusable campaign primitives (`atomic_write_json:126`, `append_jsonl:145`, `extract_tool_args:554`, `call_openai_chat:574`, `BudgetLedger`, `make_arm_swap_guard`). Applying the **deletion test** to `m3_harness.py` shows that its generic primitives are already reused across Python and C99 harnesses while its C99 code is unrelated.
- **Dependency category:** *In-process* (ledger, guards, archive helpers, JSONL I/O) and *Remote but owned* (OpenAI chat client, substrate client).
- **Proposed deepening:** Extract one narrow `experiments/_campaign_core.py` (atomic JSON/JSONL, `BudgetLedger`, swap guard, OpenAI tool-call client, manifest check) so `m3_harness.py`, `py_opt_harness.py`, and `run_placebo_replication.py` depend only on task-agnostic **interfaces** — never on another task's driver script.
- **Leverage & locality:** Fixing a retry, timeout, or provenance bug fixes all future Wave 2 campaigns in one place instead of auditing 4,800 lines across four task scripts.

### 4. Duplicated `kubectl-ate` Actor Lifecycle in `evoswarm` — **Worth exploring**
- **Files:** `packages/evoswarm/src/evoswarm/sandboxes/substrate.py` (424 L) and `packages/evoswarm/src/evoswarm/evaluators/binary_fuse.py` (867 L).
- **Problem:** Both **modules** independently implement `kubectl-ate` binary lookup (`_default_ate_bin` at `substrate.py:40` vs. `_default_kubectl_ate_bin` at `binary_fuse.py:60`), subprocess invocation (`_ate_prefix` vs. `_run_ate:312`), actor naming (`actor_name_for_session:54` vs. `_make_actor_name:64`), and teardown/proxy lifecycle (`binary_fuse.py:365–391, 598–604`).
- **Dependency category:** *Remote but owned (Ports & Adapters)* — `kubectl-ate` CLI talking to the cluster substrate.
- **Proposed deepening:** Share one small internal `ActorSession` helper under `evoswarm/sandboxes/_ate_cli.py` (with an injectable command runner for unit tests). Note the **two-adapters rule** is already satisfied: `SubstrateSandbox` and `BinaryFuseEvaluator` both consume the same CLI lifecycle.
- **Leverage & locality:** Guarantees consistent actor naming, timeout handling, and leak-free teardown semantics across agent sandboxes and remote evaluators.

### 5. `evoswarm/evolve_bridge.py` Orchestration Surface — **Speculative**
- **Files:** `packages/evoswarm/src/evoswarm/evolve_bridge.py` (606 L).
- **Problem:** Combines config assembly (`build_openevolve_config:236`), free-port selection (`_pick_free_port:86`), generator factory routing (`_make_factory:160`), log-regex token scraping (`_LOG_TOKEN_RE:78`), and full run orchestration (`run_evolve:339`). However, it has only one production caller today (the CLI), so premature decomposition risks adding shallow pass-through wrappers.
- **Recommendation:** Hold off until a second caller needs `build_openevolve_config` or `HostLLMProxy` telemetry replaces `_LOG_TOKEN_RE` scraping.

---

## Top Recommendation

Tackle **Candidate #3 (`experiments/_campaign_core.py`)** and **Candidate #1 (shared `traceparent` / telemetry contract or stdlib package)** before launching Wave 2 campaigns:
- **Candidate #3** immediately removes the 23-symbol cross-driver coupling (`run_placebo_replication.py` → `py_opt_harness.py`) and gives Wave 2 harnesses one deep, manifest-aware **module** right where active experimental iteration happens.
- **Candidate #1** fixes the exact `TraceContext.flags` vs. `tuple[str, str, str]` drift that already caused a CI failure during consolidation PR #1 while preserving ADR-0002's separate proxy trust boundaries.
