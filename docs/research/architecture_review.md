# Build vs. Adopt vs. Remove Architecture Review (v2 — Dependency-Verified)

**Review Date:** 2026-12-30  
**Scope:** Documentation-only architectural reassessment (zero code deleted, zero dependencies changed, zero settled ADRs modified). Re-evaluates `wsp-workbench` under the hardware-agnostic mission in [`CHARTER.md`](../../CHARTER.md), verifies every proposed removal against the actual runtime import graph, and applies the same build-vs-adopt-vs-defer scrutiny to every proposed new abstraction.

> **Mission Anchor:** **WSP Workbench is a hardware-agnostic, privately deployable platform for making advanced weight-space programming, collaborative agents, and adaptive optimization accessible, reproducible, and operationally practical.** Original scientific research is a secondary objective.
>
> **Guiding Architectural Principle:** *Minimize the infrastructure required to get started without constraining the infrastructure available to scale.*

---

## Executive Summary

Across **62,166 LOC** (`src/` **21,514**, `experiments/` + `hack/` + `tools/` **20,873**, `tests/` **19,779**), `wsp-workbench` already contains most of the seams it actually needs: `weights/core.py` (streaming SVD + ABI gate), `serving/backends.py` (`VLLMHotSwapBackend` + `PeftTransformersBackend`), `SandboxBackend`, `BoardEndpoint`, `RunSession`, and OpenEvolve's `LLMInterface`.

Re-auditing **actual runtime imports** and challenging **every proposed new abstraction** materially tightens the previous review:

1. **Stop proposing wrapper abstractions around code we already have.** `ArtifactResolver`, `StateStore`, `AgentHarness`, and a "new ~200 LOC native vLLM client" are all **rejected or deferred**. `serving/backends.py` *already implements* native `/v1/load_lora_adapter` (`load_inplace=True`) and `/v1/unload_lora_adapter`; OpenEvolve's `LLMInterface` + `SandboxBackend` *already form* the harness seam; `weights/catalog.py` + optional `[hub]`/`[s3]` *already handle* artifact loading.
2. **Respect actual runtime coupling in migration sequencing.** `[legion]` has **6 distinct coupling points** (including `pi_agent.py:262`, `.github/workflows/ci.yml:150,187–188`, `scripts/upstream_battery.py:325–340`, and 6 test files), and cluster sandbox code (`actor_session.py`, `substrate.py`) is wired into **7 `src/` modules** (not a trivial Phase 1 move — it belongs in Phase 2).
3. **Delete dead weight and misplaced code cleanly, without inventing replacements.** `binary_fuse.py` (0 `src/` callers), `serving/steward.py` (0 `src/`/`experiments/`/`hack/` callers), `weights/scoring.py` (1 template-string reference in `scaffold.py`), and `[legion]` (after migrating its 4 consumer sites) can leave `src/` with zero new frameworks.
4. **Preserve hardware independence and unrestricted operator-authorized compute.** Optional enterprise/scale integrations (`CartridgeProxyServer`, `[s3]`, opt-in stdlib OTLP/JSON, optional `[mcp]`, entry-point cluster sandboxes) remain available at zero cost to minimal workstation starts.

---

## 1. Verified Runtime Dependency Audit of Proposed Removals

Every target below was checked across `src/`, `experiments/`, `hack/`, `tools/`, `tests/`, `scripts/`, `.github/`, `examples/`, and `notebooks/`:

| Module (`wsp_workbench.*`) | LOC | `src/` Callers | `experiments/` / `hack/` / `scripts/` / `.github/` / `notebooks/` Callers | `tests/` Callers | True Removal / Move Blast Radius |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **`evolution.evaluators.binary_fuse`** | 733 | **0** | `experiments/{m3_harness,run_bff_swarm,verify_bff_head_to_head}.py` | `tests/evolution/test_telemetry_and_bff.py` | **Clean Phase 1 move** to `experiments/` (update 3 experiment imports + 1 test). |
| **`serving.steward`** | 1,510 | **0** | `.github/workflows/ci.yml:49` *(import check)* | `tests/serving/{test_admin_client,test_cartridge_id,test_telemetry_and_steward}.py`, `test_core_wheel_boundaries.py` | **Clean Phase 1 quarantine** to `experiments/` (update CI import check + boundary/unit tests). |
| **`serving.admin_client`** | 299 | `serving/steward.py` | `experiments/py_campaign_runner.py` | `tests/serving/test_admin_client.py`, `test_core_wheel_boundaries.py` | **Keep** while `CartridgeProxyServer` and `py_campaign_runner.py` exist (do not orphan). |
| **`weights.scoring`** | 586 | `evolution/scaffold.py:243,326` *(string templates only)* | **0** | `tests/weights/test_scoring_and_cli.py` | **Phase 1 move after updating 2 template strings** in `scaffold.py`. |
| **`evolution.legion`** + **`[legion]`** | 407 | `cli.py:953,1048` (+ `swarm_*_cmd`), `evolution/mcp.py:24–30`, `evolution/generators/pi_agent.py:262` *(2 JS helper imports from `legion.harbor.harnesses.pi`)* | **`.github/workflows/ci.yml:150,187–188`**, **`scripts/upstream_battery.py:325–340`** *(catches `ImportError` silently!)* | `test_legion_bridge.py`, **`test_cli_and_mcp.py:21–22,74`**, `test_ensemble.py:13`, `test_swarm_spec.py:12`, `test_ensemble_release_criterion.py:18`, `test_core_wheel_boundaries.py` | **6 coupling points (incl. CI + `upstream_battery.py`) must migrate BEFORE removal.** Also check `msgboard` transitive dependency (currently pulled via `[legion]`). |
| **`evolution.mcp`** | 422 | `cli.py` (`mcp_cmd`) | **0** | `tests/evolution/test_cli_and_mcp.py`, `test_core_wheel_boundaries.py` | **Decouple from `legion` in Phase 1**; keep `[mcp]` as thin optional adapter. |
| **`runtime.sandboxes.{actor_session,substrate}`** | 825 | **7 modules:** `runtime/sandboxes/__init__.py`, `evaluators/sandboxed.py` (`run_substrate_fanout_batch`), `cli.py` (`--sandbox`/`--eval-sandbox`/`--atespace`/`sandbox_gc_cmd`), `evolution/mcp.py`, `evolution/runner.py`, `generators/swarm.py`, `generators/pi_agent.py` | `experiments/sandbox_client.py`, `hack/experiments/lwe_collab_swarm/run_lwe_swarm.py`, `scripts/run_battery.py`, `scripts/upstream_battery.py` | `tests/evolution/test_generators.py`, `tests/runtime/test_sandboxes.py` | **NOT a trivial Phase 1 move — Phase 2 multi-module decoupling.** Requires removing hardcoded `Literal["local", "docker", "substrate"]` unions and `fanout` wiring cleanly. |
| **`evolution.board`** | 294 | **5 modules:** `pi_agent.py`, `swarm.py`, `vllm_openai.py`, `mcp.py`, `runner.py` *(lazy `msgboard` imports)* | **0** | `test_board.py`, `test_generators.py`, `test_core_wheel_boundaries.py` | **Keep existing `BoardEndpoint` contract.** Note `msgboard` is currently installed transitively via `[legion]`; declare it as its own tiny optional extra or swap `BoardEndpoint`'s local default backing in-place. |
| **`serving.backends`** | 235 | `scaffold.py`, `serving/proxy.py` | `notebooks/01_colab_t4_quickstart.ipynb` | `test_core_wheel_boundaries.py` | **Keep & reuse directly.** Already implements `VLLMHotSwapBackend` (`list_models`, `load_cartridge(load_inplace=True)`, `unload_cartridge`, safe redirects) and `PeftTransformersBackend`. |
| **`weights.catalog`** | 345 | `cli.py`, `serving/proxy.py`, `serving/steward.py` | `experiments/run_ensemble_eval.py` | `tests/weights/test_schema_and_catalog.py`, `test_core_wheel_boundaries.py` | **Keep.** Add `WSP_OFFLINE=1` fail-closed guard; do not wrap in a new resolver abstraction. |
| **`evolution.auth_proxy`** | 556 | `runner.py`, `wire_usage.py` | `hack/experiments/lwe_collab_swarm/run_lwe_swarm.py` | `test_auth_proxy.py`, `test_session_resume.py`, `test_telemetry_and_bff.py`, `test_telemetry_contract.py`, `test_managed_proxy.py`, `test_core_wheel_boundaries.py` | **Retain** until host-driven sandbox harness pilot proves reliable and `ADR-0002` is formally revisited. |
| **`telemetry`** | 895 | `auth_proxy.py`, `binary_fuse.py`, `sandboxed.py`, `runner.py`, `proxy.py` | **0** | 5 test suites incl. `test_telemetry_contract.py` | **Keep opt-in.** Already stdlib-only (zero extra deps), zero network egress unless configured, W3C `traceparent` + OTLP/JSON + JSONL. |

### Verified Private-Deployment & Dependency Findings

- Core `wsp-workbench` wheel has **only 4 runtime dependencies**: `httpx`, `pydantic`, `pyyaml`, `typer`.
- `[legion]` pins an unversioned `0.0.1` git commit with **`license=None`**, dragging in `harbor[e2b]==0.25.0` (**106 direct requirements** incl. `litellm>=1.92`, `podman-compose==1.5.0`, `fastapi`, `uvicorn`, `msgboard[hf]` git URL).
- `[evolve]` pins `openevolve 0.4.2` (**Apache-2.0**, 8 core deps) via `git+https://` in `pyproject.toml`; switching to a PyPI/wheelhouse-compatible spec enables clean air-gapped installs.
- Four verified `NFR-04` gaps remain to close in `P0`: cloud default in `cli.py:1042–1044` (`gpt-4o-mini` / `https://api.openai.com/v1`), git-URL optional pins in `pyproject.toml`, missing global `--offline` / `WSP_OFFLINE=1` fail-closed kill-switch, and `DockerSandbox` defaulting to `network="bridge"` (`docker.py:66`).

---

## 2. Build-vs-Adopt Scrutiny of Previously Proposed New Abstractions

Every new abstraction suggested in the previous draft must clear the **same** bar we apply to existing code. Most do **not**:

| Previously Proposed Abstraction | Verdict | Why It Fails Build-vs-Adopt Scrutiny | What We Use Instead |
| :--- | :--- | :--- | :--- |
| **`ArtifactResolver`** *(unified HF/S3/GH/local fetch layer)* | **Reject / Defer** | Building a custom multi-backend URI/storage abstraction reinvents `fsspec` / `huggingface_hub` / `boto3` for only 2 call sites (`weights/catalog.py`, `serving/proxy.py`). | Keep `weights/catalog.py` + optional `[hub]`/`[s3]`, add `WSP_OFFLINE=1` fail-closed guards at existing fetch boundaries. Evaluate `fsspec` only if real multi-backend storage pain emerges. |
| **`StateStore` / `MessageBoard` framework** *(SQLite + PG/HTTP)* | **Reject / Defer** | `RunSession` JSON ledgers (`session.py`), OpenEvolve checkpoints, and `BoardEndpoint` (`board.py`, 5 `src/` callers) already exist. Building a pluggable multi-DB abstraction before multi-host contention occurs is speculative engineering. | Keep `RunSession` and `BoardEndpoint` as-is. Implement `Q4` Arm B memory in `experiments/` first. If dropping `msgboard`, swap `BoardEndpoint`'s local default backing in-place with stdlib `sqlite3` (no new framework). |
| **`AgentHarness` seam** | **Reject** | **`openevolve.llm.base.LLMInterface` + `SandboxBackend` already form this seam.** Adding a third wrapper layer increases indirection with zero new capability. | Any host-driven Pi or `mini-swe-agent`/`SWE-ReX` pilot implements `LLMInterface` directly in `experiments/` against `SandboxBackend`. |
| **New ~200 LOC native vLLM LoRA client** | **Reject — Already Exists** | **`src/wsp_workbench/serving/backends.py` (`VLLMHotSwapBackend`) already implements** `list_models()`, `load_cartridge(..., load_inplace=True)`, `unload_cartridge()`, and safe redirects. | Reuse `VLLMHotSwapBackend` directly for zero-proxy runs; defer a `llama-server` backend until an actual `llama-server` serving workflow needs it. |
| **Entry-point sandbox discovery** | **Keep Minimal (~10 lines stdlib, Phase 2)** | Not a framework or plugin SDK — just `importlib.metadata.entry_points(group="wsp_workbench.sandboxes")` feeding the existing `SandboxBackend` protocol so cluster backends can live outside core. | Existing `SandboxBackend` protocol + ~10 lines of stdlib discovery when decoupling `substrate` in Phase 2. |

---

## 3. Three-Way Clarity: Delete vs. Already Provided vs. Defer

### A. Delete or Move Out of `src/` Without Replacement
- **`[legion]` extra, `evolution/legion.py`, `examples/legion-starter`** *(after migrating the 6 coupling points listed in Section 1)* — unversioned `license=None` git pin dragging 106 deps, zero experiment callers.
- **`evolution/evaluators/binary_fuse.py` → `experiments/`** — 0 `src/` callers; single C99 benchmark leaking into core (`CHARTER.md` Non-Goal #1).
- **`serving/steward.py` → `experiments/`** — 0 callers in `src/`, `experiments/`, `hack/`, `examples/`, or `notebooks/` (update `.github/workflows/ci.yml:49` import check + tests); speculative until `Q4` earns promotion back to `src/`.
- **`weights/scoring.py` → `experiments/`** *(after updating `scaffold.py:243,326` templates)* — benchmark scoring helper belonging in `experiments/` per `FR-05`.
- **Stale historical campaign scripts → `experiments/archive/`** *(tag commit first to preserve `NFR-01` reproducibility)* — `m3_harness.py`, `py_opt_harness.py`, `py_campaign_runner.py`, `run_m42b_ext.py`, `run_placebo_replication.py`.

### B. What Existing Code & Dependencies Already Provide (Reuse Instead of Rebuilding)
- **`serving/backends.py`:** `VLLMHotSwapBackend` (native `/v1/load_lora_adapter` with `load_inplace=True`, `/v1/unload_lora_adapter`, safe redirects) and `PeftTransformersBackend` (in-process Colab/local PEFT).
- **`OpenEvolve 0.4.2` (Apache-2.0, 8 deps):** `LLMInterface`, island evolution, MAP-Elites, `cascade_evaluation`, artifact side-channels, `evolution_trace.py` (716 LOC), `lexicase.py`, `novelty_judge.py`, `coevolution.py`, `evaluation_process.py` (`isolation="process"`), and checkpoint resume.
- **Native serving runtimes:** `vLLM` (`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, `load_inplace=True`) and `llama-server` (`--lora`, `POST /lora-adapters`).
- **Existing host-driven agent harnesses:** **Pi** (`@earendil-works/pi-coding-agent`, MIT — exposes `AgentTool` / `ToolAPI` / `BashOperations` for container-sandbox extensions keeping Node on the host, not in target containers) and **`mini-swe-agent` + `SWE-ReX`** (MIT — pure-Python host-driven loop across local/Docker/remote sandboxes).
- **Existing workbench seams:** `SandboxBackend`, `BoardEndpoint`, `RunSession`, `weights/catalog.py`, `telemetry.py` (stdlib-only opt-in OTLP/JSON + JSONL).
- **Python stdlib:** `sqlite3` (WAL + FTS5 for zero-dep single-node board/Arm B memory), `importlib.metadata.entry_points` (sandbox plugin discovery).
- **Optional existing extras:** `[hub]` (`huggingface_hub`), `[s3]` (`boto3`), `[compile]`, `[peft]`, `[mcp]`.

### C. Defer Until Demonstrated Necessary
- `ArtifactResolver` / `fsspec` multi-backend storage layer.
- `StateStore` framework / PostgreSQL or HTTP board backend (build only when multi-host SQLite contention actually happens).
- Any new `AgentHarness` abstraction layer.
- `LlamaServerBackend` runtime adapter (add only when an actual `llama-server` workflow requires runtime scaling).
- `ADR-0002` revision and `auth_proxy.py` removal (revisit only after host-driven harness pilot succeeds).
- `Optuna` (only if numeric Recipe hyperparameter tuning is later needed).
- `Inspect AI` (optional external dev evaluation reference only — never in `src/`).
- `libEnsemble` (external HPC wrapper only if Slurm/MPI supercomputer orchestration is ever requested).
- `mcp.py` feature expansion beyond staying cleanly decoupled from `[legion]`.
- `LiveRecipeSteward` promotion back to `src/` (only if `Q4` evidence earns it).

---

## 4. Established Alternatives Summary

| Framework | License & Maintenance | Offline & Scale Fit | Verdict |
| :--- | :--- | :--- | :--- |
| **OpenEvolve** (`0.4.2`) | Apache-2.0; active | Lean (8 deps); offline-capable | **Keep & adopt more natively** (switch `git+https://` pin to PyPI/wheelhouse). |
| **Optuna** | MIT; mature | Moderate deps; offline SQLite or RDBMS | **Defer** (numeric Recipe tuning only). |
| **libEnsemble** | BSD-3-Clause; mature (DOE) | Lean; HPC (Slurm/PBS/MPI) | **Do not adopt in core.** |
| **Inspect AI** | MIT; active | Heavy eval stack | **Do not adopt in `src/`** (borrow entry-point sandbox plugin pattern only). |
| **PyTerrier** | MPL-1.1; academic IR | Java 11+ JDK + Maven JAR downloads | **Reject** (use stdlib SQLite FTS5 or optional MIT `bm25s`). |
| **Legion + Harbor** | `legion` `license=None` (`0.0.1`); `harbor` Apache-2.0 | 106 direct deps (`litellm`, `e2b`, git URLs) | **Remove `[legion]`** after migrating 6 coupling points. |
| **Pi** (`pi-coding-agent`) | MIT; TS / Node ≥22.19 | Host-driven via `BashOperations` / Docker ext | **Pilot host-driven vs. `mini-swe-agent` before replacing.** |
| **`mini-swe-agent` + `SWE-ReX`** | MIT; pure Python | Zero Node; local/Docker/remote | **Pilot alongside host-driven Pi** implementing existing `LLMInterface`. |
| **OpenHands SDK** | MIT core / commercial enterprise | Action Execution Server image in container | **Do not adopt** (heavier than Pi / `mini-swe-agent`). |
| **MergeKit** | **BSL** (non-OSI commercial restrictions) | Heavy (`torch`, `transformers`, `accelerate`) | **Do not adopt** (`weights/core.py` already covers streaming SVD + ABI gate). |

---

## 5. Revised Component Decision Matrix

| Component & Files | LOC | Category | Decision | Rationale & Deployment Applicability | Migration Risk | Dependency Impact | Est. Effort |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Weight Compiler Core** (`weights/{core,arch,schema,exporters}.py`) | 2,296 | Core | **Keep** | Streaming SVD, ABI gate, basis cache, PEFT/GGUF export. All profiles. Add `WSP_OFFLINE=1` guard. | Low | Keeps `[compile]`/`[peft]` optional | 0.5–1d |
| **Publishers & Catalog** (`weights/{publishers,catalog}.py`) | 1,261 | Optional Infra | **Keep Optional** | Keep `[hub]` and `[s3]` (`boto3`) optional for enterprise/team distribution; add `WSP_OFFLINE=1` guard. **No** new `ArtifactResolver`. | Low | Zero core change | 0.5d |
| **Serving Backends** (`serving/backends.py`) | 235 | Core | **Keep & Reuse** | Already provides `VLLMHotSwapBackend` (`load_inplace=True`) + `PeftTransformersBackend`. Wire as direct zero-proxy serving path. | Low | None | 1d |
| **Cartridge Proxy & Process Manager** (`serving/{proxy,managed_proxy,admin_client,routes}.py`) | 3,037 | Optional Infra | **Keep Optional** | Direct `VLLMHotSwapBackend` for simple starts; `CartridgeProxyServer` optional for multi-GPU pooling, >`max_loras` LRU paging, zero-drop swaps, and enterprise admin isolation (`ADR-0002`). | Low–Medium | None | 1–2d |
| **Live Steward** (`serving/steward.py`) | 1,510 | Research Infra | **Quarantine to `experiments/`** | 0 callers in `src/`/`experiments/`/`hack/`. Re-promote only if `Q4` earns it over simpler alternatives. | Low | Removes `[drift]` pressure from core | 0.5–1d |
| **Weight Scoring** (`weights/scoring.py`) | 586 | Research Infra | **Move to `experiments/`** | Migrate `scaffold.py:243,326` templates first (`FR-05`). | Low | None | 0.5d |
| **Ensemble & Swarm Specs** (`serving/{ensemble,swarm,cartridge_id}.py`) | 956 | Core / Duplication | **Consolidate** | Unify behind canonical `SwarmSpec` (`ADR-0006`) with thin `wsp-ensemble/v1` compatibility loader. | Low–Medium | None | 1–2d |
| **Legion Bridge** (`evolution/legion.py`, `examples/legion-starter`) | 407 | Debt / Unused | **Remove (consumer-first)** | Migrate all 6 coupling points first (`pi_agent.py:262`, `cli.py:953,1048`, `mcp.py:24–30`, `.github/workflows/ci.yml:150,187–188`, `scripts/upstream_battery.py:325–340`, and 6 test files incl. `test_cli_and_mcp.py:21–22,74`). | Low (if consumer-first) | **Removes `[legion]` (106+ deps, `license=None`)** | 1–2d |
| **MCP Server** (`evolution/mcp.py`) | 422 | Optional Infra | **Decouple & Keep Optional** | Strip Legion imports in Phase 1; keep optional `[mcp]` adapter for IDE/enterprise integration. | Low | Decouples `[mcp]` from `[legion]` | 1d |
| **Agent Generators** (`evolution/generators/{pi_agent,swarm,vllm_openai}.py`) | 1,311 | Core | **Keep Seam; Pilot Host-Driven** | Keep `vllm_openai.py`. Inline 2 JS helper strings from `legion` in `pi_agent.py:262`. Pilot host-driven Pi vs. `mini-swe-agent`/`SWE-ReX` directly via OpenEvolve's `LLMInterface` in `experiments/`. | Medium | Potential removal of in-container Node 22 | Pilot + 2–4d |
| **Message Board** (`evolution/board.py`) | 294 | Core / Optional Infra | **Keep Interface** | Actively imported by 5 `src/` modules. Decouple `msgboard` from `[legion]` (standalone optional extra or in-place local SQLite backing). **No** new `StateStore`. | Low | Separates `msgboard` from `[legion]` | 0.5–1d |
| **Runner & Session** (`evolution/{runner,session}.py`) | 2,958 | Core / Duplication | **Simplify** | Adopt more of OpenEvolve's native cascade eval, artifacts, `evolution_trace`, and checkpointing. Pin `openevolve>=0.4.2` from PyPI/wheelhouse. | Medium | Replaces git URL pin | 3–5d |
| **Sandbox Backends & Evaluator** (`runtime/sandboxes/*.py`, `evaluators/sandboxed.py`) | 2,155 | Core + Optional Infra | **Keep Protocol; Pluginize Cluster in Phase 2** | Keep `local` (trusted-only) + `docker` (default `network="none"`). Decouple all 7 `src/` `substrate`/`atespace` touchpoints into an optional entry-point plugin using ~10 lines of stdlib `entry_points`. | Medium (7 touchpoints) | Moves cluster plumbing out of core wheel | 2–3d |
| **C99 Evaluator** (`evaluators/binary_fuse.py`) | 733 | Research Infra / Leak | **Move to `experiments/`** | 0 `src/` callers; single benchmark leaking into core. | Low | None | 0.5d |
| **Sandbox Auth Proxy** (`evolution/auth_proxy.py`, `wire_usage.py`) | 851 | Optional Infra | **Retain (Defer Review)** | Needed for networked in-sandbox HTTP agents (`ADR-0002`). Revisit only after Phase 3 host-driven pilot. | Low | None | Defer |
| **Telemetry / OTLP** (`telemetry.py`) | 895 | Optional Infra | **Keep Opt-In** | Already stdlib-only, zero egress unless configured, W3C `traceparent` + OTLP/JSON + JSONL. | Low | Zero (stdlib) | None |
| **CLI & Scaffolder** (`cli.py`, `scaffold.py`) | 1,562 | Core | **Simplify** | Fix `cli.py:1042–1044` cloud defaults → loopback, add `--offline`/`WSP_OFFLINE=1`, migrate `scaffold.py` off `weights.scoring`, move `recommend_evolve_config` out of `legion.py`. | Low | None | 1–2d |
| **Research Tooling** (`experiments/`, `hack/`, `tools/research_dashboard/`) | 19,249 | Research Infra | **Keep Outside Core Wheel** | Archive stale completed harnesses under `experiments/archive/`; keep dashboard read-only and optional. | Low | None | 1d |

---

## 6. What Changed Across Review Revisions

| Area | v1 (Single-GPU Bias) | v2 Draft (Pre-Audit) | v2 Final (Dependency-Verified) |
| :--- | :--- | :--- | :--- |
| **`ArtifactResolver`** | Not proposed | Proposed new unified abstraction | **Rejected / deferred** — `weights/catalog.py` + optional `[hub]`/`[s3]` already exist; add `WSP_OFFLINE=1` guards directly. |
| **`StateStore` / `MessageBoard`** | Hardcoded SQLite everywhere | Proposed pluggable SQLite + PG/HTTP seam | **Rejected / deferred** — keep `RunSession` and `BoardEndpoint` interfaces; don't build PG/HTTP abstraction before multi-host contention occurs. |
| **`AgentHarness` seam** | Bespoke ~180 LOC Python loop | Proposed new `AgentHarness` seam | **Rejected** — OpenEvolve `LLMInterface` + `SandboxBackend` already form the seam; pilot directly in `experiments/`. |
| **Native vLLM client** | Proposed new ~200 LOC client | Proposed new ~200 LOC client | **Rejected — already exists** (`serving/backends.py::VLLMHotSwapBackend`). |
| **`substrate` / `actor_session` extraction** | Phase 1 move | Phase 1 move | **Moved to Phase 2** — verified **7 `src/` module touchpoints** (`sandboxed.py`, `cli.py`, `mcp.py`, `runner.py`, `swarm.py`, `pi_agent.py`, `sandboxes/__init__.py`). |
| **`[legion]` removal** | Delete immediately | Delete after `mcp.py`/`cli.py` | **6 verified consumer sites** incl. `.github/workflows/ci.yml:150,187–188`, `scripts/upstream_battery.py:325–340`, `pi_agent.py:262` JS helpers, `test_cli_and_mcp.py:21–22,74`, 4 serving/integration tests, and transitive `msgboard` dep. |
| **`CartridgeProxy` / `[s3]` / OTLP / `[mcp]`** | Delete/replace | Keep optional / opt-in | **Unchanged (keep optional / opt-in)** — preserves scale-out & enterprise readiness at zero workstation cost. |

---

## 7. Current vs. Proposed Architecture Diagrams

### Current Architecture (Compounded Paths & Blurred Boundaries)

```mermaid
flowchart TD
    CLI["wsp CLI (15 cmds, cloud default in swarm recommend)"]
    CLI --> W["weights/ (core + arch + exporters + publishers + catalog + scoring)"]
    CLI --> P["serving/ (proxy + steward/GMM + backends + ensemble/swarm specs)"]
    CLI --> E["evolution/runner.py + session.py"]
    CLI --> L["evolution/legion.py + mcp.py"]

    E --> AP["HostLLMProxy (auth_proxy.py) + OTLP"]
    E --> OE["OpenEvolve (git+https pin)"]
    OE --> PI["PiAgentLLM / SwarmLLM (Node 22 + 2 legion JS helpers)"]
    PI --> MB["BoardEndpoint (msgboard via legion)"]
    PI --> SB["Sandboxes: local + docker(bridge) + substrate (7 src refs)"]
    OE --> EV["Evaluators: sandboxed + C99 binary_fuse"]
    L --> LH["Legion (license=None) + Harbor (106 deps)"]
    AP --> P
    P --> VLLM["vLLM / llama-server"]
```

### Proposed Architecture (Zero Speculative Abstractions — Reusing Existing Seams)

```mermaid
flowchart TD
    CLI["wsp CLI (local loopback defaults, WSP_OFFLINE=1)"]

    subgraph Core["1. Essential Core (Existing Seams, Zero New Frameworks)"]
        direction TB
        W["weights/ (core + arch + schema + exporters + catalog)"]
        SW["Canonical SwarmSpec (ADR-0006)"]
        EV["runner.py + RunSession + OpenEvolve LLMInterface"]
        BD["BoardEndpoint (existing contract; decoupled from legion)"]
        SB["SandboxBackend protocol (local trusted-only + docker --network none)"]
        BK["serving/backends.py (existing VLLMHotSwapBackend + PeftTransformersBackend)"]
    end

    subgraph ScaleOpt["2. Optional Integrations (Zero Cost When Unused)"]
        direction LR
        PRX["CartridgeProxyServer (multi-GPU pooling & zero-drop swaps)"]
        PUB["publishers.py ([hub], [s3], GH Releases)"]
        PLUG["Cluster Sandbox Plugin (~10-line stdlib entry_points)"]
        OBS["telemetry.py (opt-in stdlib OTLP/JSON) + optional [mcp]"]
    end

    subgraph Research["3. Research & Experimental Infra (Outside Core Wheel)"]
        direction LR
        EXP["experiments/<br/>binary_fuse.py, scoring.py,<br/>steward.py (quarantined),<br/>host-driven harness pilot, Q4"]
        DASH["doe_ledger + tools/research_dashboard"]
    end

    CLI --> W
    CLI --> SW
    SW --> EV
    EV --> BD
    EV --> SB
    EV --> BK
    EV -.->|"scale-out / ADR-0002"| PRX
    W -.-> PUB
    SB -.-> PLUG
    EV -.-> OBS
    BK --> VLLM["Any OpenAI-compatible / vLLM /<br/>llama-server (workstation -> enterprise)"]
    PRX --> VLLM
```

---

## 8. Verified Migration Sequencing Roadmap (Pending Approval — No Implementation Yet)

1. **Phase 0 — Private-Deployment Defaults & Offline Gate**
   - Fix `cli.py:1042–1044` cloud defaults → local loopback (`http://localhost:8000/v1`).
   - **Separate evaluator isolation from agent connectivity for Docker:** `runtime/sandboxes/__init__.py:54` explicitly passes `network=str(kwargs.get("network") or "bridge")`, overriding any `DockerSandbox` constructor default (`docker.py:66`). Changing both to `"none"` would **break** in-container Pi access to the host LLM and board (`pi_agent.py:468,522`; `docker.py:97–101`). Default **untrusted evaluator** containers to `network="none"` while keeping agent connectivity explicit and opt-in until the Phase 3 host-driven pilot removes the need for in-container HTTP calls. **Exit gate:** connectivity test (in-container agent reaches loopback/auth proxy when opted in) + denied-egress test (`network="none"` blocks outbound traffic).
   - Add `--offline` / `WSP_OFFLINE=1` fail-closed guards directly at existing fetch boundaries (`weights/core.py`, `weights/catalog.py`, `serving/proxy.py`).
   - Switch `[evolve]` (`openevolve>=0.4.2`) to a wheelhouse-compatible PyPI pin.
2. **Phase 1 — Zero-Risk Moves & Consumer-First `[legion]` Removal** *(Zero new abstractions)*
   - Move `evolution/evaluators/binary_fuse.py` → `experiments/` (update 3 experiment scripts + `test_telemetry_and_bff.py`).
   - Quarantine `serving/steward.py` → `experiments/` (update `.github/workflows/ci.yml:49` import check + tests; keep `admin_client.py` while `proxy.py` & `py_campaign_runner.py` use it).
   - Update `evolution/scaffold.py:243,326` templates off `weights.scoring`, then move `weights/scoring.py` → `experiments/`.
   - Migrate **all 6 `[legion]` coupling points BEFORE removing `[legion]`**:
     1. Move `recommend_evolve_config` out of `evolution/legion.py` and retire/replace `recommend_legion_spec` in **`.github/workflows/ci.yml:150,187–188`**.
     2. Inline the two ~15-line JS extension strings in `evolution/generators/pi_agent.py:262`.
     3. Decouple `evolution/mcp.py:24–30` and `cli.py:953,1048`.
     4. Update **`scripts/upstream_battery.py:325–340`** so it no longer silently swallows a missing `validate_legion_spec` and falsely reports success.
     5. Update/retire Legion-only assertions in **`test_cli_and_mcp.py:21–22,74`**, `test_ensemble.py`, `test_swarm_spec.py`, `test_ensemble_release_criterion.py`, `test_legion_bridge.py`, and `test_core_wheel_boundaries.py`.
     6. Decide `msgboard` packaging (keep as standalone tiny optional extra *or* swap `BoardEndpoint`'s local default backing in-place with stdlib `sqlite3`).
     7. Remove `[legion]`, `evolution/legion.py`, and `examples/legion-starter`.
   - **Phase 1 Exit Gate:** Installed-wheel smoke tests **run from outside the checkout** for core CLI (`wsp --help`, `wsp weights list-recipes`, **`wsp scaffold <dest> --template evolve-quickstart`** per `cli.py:924–931` — note `wsp init` does not exist), optional `[mcp]` import/startup, Colab notebook backend imports, and execution of the generated scaffold workspace.
3. **Phase 2 — Reuse Existing Serving Seams & Decouple Cluster Sandboxes**
   - Wire existing `serving/backends.py::VLLMHotSwapBackend` as the zero-proxy direct serving path for single-server runs while keeping `CartridgeProxyServer` optional for pooled multi-GPU/enterprise deployments.
   - Decouple all **7 `src/` `substrate`/`atespace` touchpoints** (`runtime/sandboxes/__init__.py`, `evaluators/sandboxed.py`, `cli.py`, `evolution/mcp.py`, `evolution/runner.py`, `generators/swarm.py`, `generators/pi_agent.py`) plus `scripts/run_battery.py` and `scripts/upstream_battery.py`, loading cluster sandboxes via ~10 lines of stdlib `importlib.metadata.entry_points`.
   - Consolidate `wsp-ensemble/v1` and `wsp-swarm/v1` YAML loading behind canonical `SwarmSpec` (pending any `ADR-0006` review).
4. **Phase 3 — Empirical Harness Pilot & OpenEvolve Native Simplification**
   - Pilot **host-driven Pi** (`BashOperations`/tool extension) vs. **`mini-swe-agent` + `SWE-ReX`** directly in `experiments/` implementing OpenEvolve's existing `LLMInterface` against `SandboxBackend`.
   - Only after pilot evidence justifies it, revisit `ADR-0002` and `auth_proxy.py` optionality.
   - Simplify `runner.py` / `session.py` by leveraging OpenEvolve's native cascade eval, artifacts, `evolution_trace`, and checkpointing.
