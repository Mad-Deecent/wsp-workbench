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
| `experiments/run_placebo_replication.py` | 931 | Paired B vs. Placebo harness importing 22 symbols from `py_opt_harness.py` |
| `packages/evoswarm/src/evoswarm/evaluators/binary_fuse.py` | 867 | Remote `binary-fuse-eval-v1` actor lifecycle + scoring |
| `packages/evoswarm/src/evoswarm/telemetry.py` | 779 | OTLP/HTTP JSON exporter + W3C `traceparent` + JSONL mirror |
| `packages/evoswarm/src/evoswarm/evolve_bridge.py` | 606 | OpenEvolve integration, sandbox resolution, telemetry wrapper |
| `packages/evoswarm/src/evoswarm/proxy.py` | 608 | Sandbox Auth Proxy (`HostLLMProxy`) |
| `packages/wsp-evolve/src/wsp_evolve/telemetry.py` | 486 | Parallel OTLP/HTTP JSON exporter + W3C `traceparent` + JSONL mirror |
| `packages/evoswarm/src/evoswarm/sandboxes/substrate.py` | 424 | `kubectl-ate` actor lifecycle, egress policy, cleanup sweeper |

---

## Deepening Candidates

### 1. Cross-Proxy Telemetry Encoding Discrepancy — **Strong** (Shared Fixtures; 3rd Package **Speculative**)
- **Files:** `packages/wsp-evolve/src/wsp_evolve/telemetry.py` (486 L) and `packages/evoswarm/src/evoswarm/telemetry.py` (779 L).
- **Problem:** While the two packages' differing Python return types for `parse_traceparent` (`TraceContext(trace_id, span_id, flags)` at `wsp_evolve/telemetry.py:35–76` vs. `tuple[str, str, str]` at `evoswarm/telemetry.py:102`) interoperate cleanly over the wire, there is a concrete OTLP encoding discrepancy: `wsp_evolve/telemetry.py:120–123` encodes list/tuple values as `arrayValue`, whereas `evoswarm/telemetry.py:213–222` falls through to `stringValue`. Meanwhile, `tests/integration/test_telemetry_contract.py` covers `traceparent` header round-trips and rejection cases only—not OTLP/JSONL payload parity.
- **Dependency category:** *In-process* for W3C parsing and OTLP encoding; *True external (Mock)* for the HTTP collector transport.
- **Proposed deepening:** Add shared cross-package **contract fixtures** testing OTLP attribute encoding (including arrays, booleans, ints, floats, and nulls) and JSONL field parity across both exporters. Keep a third shared stdlib package (`wsp-telemetry`) **speculative** until ongoing maintenance cost justifies another distributable artifact.
- **Leverage & locality:** Catches real wire-level serialization drift immediately while preserving ADR-0001 and ADR-0002 with zero new packaging overhead.

### 2. Private Cross-Module Imports & Duplicated Cartridge Identity — **Strong**
- **Files:** `packages/wsp-evolve/src/wsp_evolve/proxy.py` (2,309 L) and `packages/wsp-evolve/src/wsp_evolve/live_steward.py` (1,467 L).
- **Problem:** `live_steward.py:27` reaches past `proxy.py`'s public **interface** to import private helpers (`_hash_cartridge_dir` at `proxy.py:565` and `_safe_slug` at `proxy.py:166`), and **both** modules duplicate the canonical LoRA name derivation including 8-char digest truncation (`live_steward.py:60–61`, `proxy.py:618–619`). Inside `proxy.py`, five concerns share one 2,309 L **module** (`load_proxy_config:417`, `validate_cartridge_dir:510`, `CartridgeResolver:579`, `LoraSlotPool:989`, `CartridgeProxyServer:1524`). Inside `live_steward.py`, stateful drift/outlier detectors (`DriftDetector:201` keeping trace/error windows at `:241–244`, `GMMOutlierDetector:303` keeping history/fit state at `:470–487`), mutation policy (`MutationBounds:580`, `clamp_recipe_mutation:649`), HTTP alert delivery (`BoardAlertClient:493`), and orchestration (`LiveRecipeSteward:782`, `TelemetryWatcher:1376`) all coexist—plus a private `_atomic_write_json` (`live_steward.py:66`) duplicated in `experiments/m3_harness.py:126`.
- **Dependency category:** *In-process* (identity derivation, stateful detectors, mutation clamping) vs. *Remote but owned* (`BoardAlertClient`, vLLM/proxy admin HTTP).
- **Proposed deepening:** Deepen cartridge identity behind one public **module** or function owning the **entire** canonical name derivation (`route_name + cartridge_dir -> (name, digest)`) rather than merely un-underscoring `_hash_cartridge_dir` and `_safe_slug`. Defer splitting `proxy.py` until targeted changes touch `CartridgeResolver` or `LoraSlotPool` independently.
- **Leverage & locality:** Centralizes slug, hashing, and truncation rules in one place so `proxy.py` and `live_steward.py` can never disagree on loaded cartridge names.

### 3. Manifest Wiring & Experiment Harness Layering — **Strong**
- **Files:** `experiments/manifest.py` (87 L), `experiments/py_opt_harness.py` (1,562 L), `experiments/m3_harness.py` (1,029 L), `experiments/run_placebo_replication.py` (931 L), `experiments/run_m42b_ext.py` (131 L).
- **Problem:** Only tests currently call `experiments.manifest.write_or_verify_manifest`. Legacy `m3_harness.py` still writes its own `wsp-m3-pilot/v1` manifest (`:708–722`) and retains an optional `EVOSWARM_SRC` `sys.path` shim (`:945–946`). Separately, `run_placebo_replication.py:50–73` pulls **22 imports** from `py_opt_harness.py`, mixing task-agnostic campaign primitives (`atomic_write_json`, `append_jsonl`, `BudgetLedger`, swap guards, OpenAI tool-call client in `m3_harness.py`) with Python-specific optimization code (prompts, archive, proposer, canary runner).
- **Dependency category:** *In-process* (ledger, guards, manifest verification, archive helpers) and *Remote but owned* (OpenAI chat client, substrate client).
- **Proposed deepening:** Separate two distinct layers rather than conflating them:
  1. A narrow task-agnostic campaign interface (wiring `write_or_verify_manifest` as a mandatory pre-flight gate for Wave 2+ runs alongside `BudgetLedger`, swap guards, and atomic JSON/JSONL helpers).
  2. A shared Python optimization module owning prompts, archive selection, proposer, and canary panel execution so `run_placebo_replication.py` and `run_m42b_ext.py` no longer reach into `py_opt_harness.py`'s internals.
  Leave legacy `m3_harness.py` grandfathered unless re-run in Wave 2.
- **Leverage & locality:** Guarantees Wave 2+ runners enforce the ADR-0003 provenance contract through one **interface**, while keeping Python-specific logic distinct from generic campaign plumbing.

### 4. `kubectl-ate` Timeout & Failure-Cleanup Consistency in `evoswarm` — **Worth exploring**
- **Files:** `packages/evoswarm/src/evoswarm/sandboxes/substrate.py` (424 L) and `packages/evoswarm/src/evoswarm/evaluators/binary_fuse.py` (867 L).
- **Problem:** `binary_fuse.py:35,302` already reuses `_ate_prefix` from `substrate.py`, so CLI command construction is partially shared. However, subprocess execution and lifecycle handling diverge: `substrate.py:257` and `binary_fuse.py:312` maintain separate `_run_ate` wrappers, and `binary_fuse.py` manages its own creation/resume (`:598–604`) and teardown (`:767`) error handling. (Note: two callers of the same CLI represent shared consumption, not two distinct **adapters**.)
- **Dependency category:** *Remote but owned* (`kubectl-ate` CLI talking to the cluster substrate).
- **Proposed deepening:** Focus any future seam strictly on consistent timeout, retry, and failure-cleanup semantics so leaked actors cannot slip through divergent teardown paths.
- **Leverage & locality:** Concentrates substrate failure-handling edge cases and cleanup regression tests in one place.

### 5. `evoswarm/evolve_bridge.py` Orchestration Surface — **Speculative**
- **Files:** `packages/evoswarm/src/evoswarm/evolve_bridge.py` (606 L).
- **Problem:** Combines config assembly (`build_openevolve_config:236`), free-port selection (`_pick_free_port:86`), generator factory routing (`_make_factory:160`), log-regex token scraping (`_LOG_TOKEN_RE:80`), and run orchestration (`run_evolve:339`). `run_evolve` already has two callers: `packages/evoswarm/src/evoswarm/cli.py:304` and `packages/evoswarm/scripts/run_battery.py:286`, though both enter through the same top-level orchestration **interface**.
- **Recommendation:** Defer decomposition until a caller needs `build_openevolve_config` independently or `HostLLMProxy` telemetry replaces `_LOG_TOKEN_RE` scraping.

---

## Top Recommendation

Before launching Wave 2 campaigns, prioritize in order:
1. **Fail-closed manifest enforcement via the campaign interface** (Candidate #3, layer 1) — closes the gap between ADR-0003 and live runner entry points.
2. **Shared OTLP / JSONL telemetry contract fixtures** (Candidate #1) — catches the real `arrayValue` vs. `stringValue` encoding discrepancy with zero new packaging overhead.

Keep a third `wsp-telemetry` package and `evolve_bridge.py` splitting **speculative** until concrete maintenance cost earns them.
