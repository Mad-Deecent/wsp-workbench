# Revised Build vs. Adopt vs. Remove Architecture Review

**Review Date:** 2026-12-30  
**Scope:** Documentation-only architectural reassessment (zero code deleted, zero dependencies changed, zero settled ADRs modified). Re-evaluates `wsp-workbench` under the corrected hardware-agnostic mission in [`CHARTER.md`](../../CHARTER.md).

> **Mission Anchor:** **WSP Workbench is a hardware-agnostic, privately deployable platform for making advanced weight-space programming, collaborative agents, and adaptive optimization accessible, reproducible, and operationally practical.** Original scientific research is a secondary objective.
>
> **Guiding Architectural Principle:** *Minimize the infrastructure required to get started without constraining the infrastructure available to scale.*

---

## Executive Summary

Across **62,166 LOC** (`src/` **21,514**, `experiments/` + `hack/` + `tools/` **20,873**, `tests/` **19,779**), `wsp-workbench` contains a strong, cohesive weight-space compiler core surrounded by competing execution paths, unleveraged upstream capabilities, and a mix of genuinely dead weight vs. legitimate scale-out/enterprise integrations.

Re-evaluating the earlier single-GPU-biased review against a **hardware-agnostic platform supporting individual workstations, multi-GPU research environments, and distributed enterprise infrastructure** changes several verdicts materially:

1. **Zero-config start, optional scale-out:** Capabilities that are unnecessary on a workstation (`CartridgeProxyServer`, `[s3]` publishing, opt-in OTLP tracing, distributed sandbox plugins, optional `[mcp]`) should **not** be discarded just because a single user does not need them. They should be **cleanly optional behind narrow seams** so starting takes minimal infrastructure while scaling never hits an architectural wall.
2. **Genuine dead weight and misplaced code still go:** `[legion]` (`0.0.1`, `license=None`, `harbor[e2b]==0.25.0` pulling 106 requirements, zero experiment callers), hardcoded benchmark evaluators (`binary_fuse.py`, 733 LOC), benchmark scoring helpers (`scoring.py`, 586 LOC), and unvalidated speculative online adaptation (`steward.py`, 1,510 LOC, zero experiment callers) do not belong in the core product package.
3. **Host-driven agent execution deserves a real harness check before building a bespoke loop:** Existing harnesses — **Pi** (`BashOperations` / `AgentTool` sandbox extensions), **`mini-swe-agent` + `SWE-ReX`** (pure-Python host execution), **OpenHands SDK** (`openhands.workspace`), and **Inspect AI** (`SandboxEnvironment` plugins) — already implement host-driven loops dispatching isolated commands into containers. Do not blindly delete Pi or rush into a custom Python loop; define a thin `AgentHarness` seam and validate the trade-offs empirically.
4. **Optimize total system complexity, not LOC count:** LOC reduction and dependency counts are diagnostic metrics, not success criteria. A smaller number of clean, composable seams with zero duplicate implementations beats both a bloated core and a pile of ad-hoc workarounds.

---

## 1. Verified Codebase Audit

### Inventory by Layer

| Layer | Key Modules (`src/wsp_workbench/` unless noted) | LOC | Audit Findings |
| :--- | :--- | ---: | :--- |
| **Weight-space core & export** | `weights/{core,arch,schema,exporters}.py` | 2,296 | Cohesive streaming SVD compiler, independent `arch_family` / `model_type` ABI gate, reusable donor basis cache, PEFT/GGUF/merged export. Clear platform differentiator. |
| **Publishing & catalog** | `weights/{publishers,catalog}.py` | 1,261 | `publishers.py` (916 LOC) has HF/GitHub Releases/S3 uploaders + 278-line model card renderer (0 callers outside CLI). Duplicates S3/GitHub/HF download logic inside `serving/proxy.py`. |
| **Benchmark scoring** | `weights/scoring.py` | 586 | Only caller in `src/` is `evolution/scaffold.py`. Belongs in `experiments/` per `FR-05`. |
| **Serving, proxy & specs** | `serving/{proxy,managed_proxy,admin_client,routes,backends,cartridge_id,ensemble,swarm}.py` | 4,228 | `proxy.py` (2,051 LOC) combines reverse proxying, LRU slot pooling, HF/S3/GitHub fetching, redirect guards, and admin HTTP API. `ensemble.py` (382) and `swarm.py` (512) define overlapping declarative YAML schemas. |
| **Online adaptation** | `serving/steward.py` | 1,510 | Page-Hinkley drift, custom numpy GMM, `BoardAlertClient`, `LiveRecipeSteward` — **0 callers** in `experiments/` or `hack/`. Speculative until `Q4` establishes value over frozen specialists + evolving memory (Arm B). |
| **Agent harnesses & orchestration** | `evolution/generators/{pi_agent,swarm,vllm_openai}.py`, `board.py`, `legion.py`, `mcp.py`, `scaffold.py` | 2,831 | **Four competing execution paths:** OpenEvolve (`vllm`), shell-injected Node.js Pi (`pi`/`swarm`), Legion/Harbor (`wsp swarm`), plus a standalone async Python loop in `hack/experiments/lwe_collab_swarm/`. `legion.py` (407) and `mcp.py` (422) have **0 callers** in `experiments/` or `hack/`. |
| **Search & run ledgers** | `evolution/{runner,session}.py` | 2,958 | Wraps `OpenEvolve 0.4.2`, which already provides islands, MAP-Elites, `cascade_evaluation`, `evolution_trace.py` (716 LOC), `lexicase.py`, `novelty_judge.py`, `coevolution.py`, `evaluation_process.py` (`isolation="process"`), and checkpoint resume. `runner.py` re-implements log-regex token scraping and config patching. |
| **Sandboxes, evaluators & auth proxy** | `runtime/sandboxes/*.py` (1,267), `evolution/evaluators/{sandboxed,binary_fuse}.py` (1,621), `evolution/auth_proxy.py` (556), `wire_usage.py` (295) | 3,739 | `binary_fuse.py` (733 LOC) hardcodes one C99 benchmark in `src/`. `actor_session.py` + `substrate.py` (825 LOC) embed cluster-specific CLI plumbing in core runtime. `docker.py:66` defaults to `network="bridge"` instead of `"none"`. |
| **Observability** | `telemetry.py` | 895 | Opt-in, zero-dependency W3C `traceparent` + async batched OTLP/HTTP JSON exporter + JSONL mirror. Emits zero egress when unconfigured; **0 callers** in `experiments/` or `hack/`. |
| **CLI** | `cli.py` | 1,165 | 15 commands across 4 paradigms; `cli.py:1042–1044` defaults to `gpt-4o-mini` / `https://api.openai.com/v1` (private-deployment gap). |
| **Research & tooling (outside `src/`)** | `experiments/` (13,551), `hack/` (1,957), `tools/research_dashboard/` (3,741) | 19,249 | Multiple standalone campaign/canary runners (`py_campaign_runner.py` 2,696 LOC, `py_opt_harness.py` 1,439 LOC, `py_canary_bank.py` 1,312 LOC, `run_ensemble_eval.py` 1,341 LOC) + dashboard & lineage metadata. |

### Verified Private-Deployment & Dependency Findings

- Core `wsp-workbench` wheel has **only 4 runtime dependencies**: `httpx`, `pydantic`, `pyyaml`, `typer`.
- `[legion]` pins an unversioned `0.0.1` git commit with **`license=None`**, dragging in `harbor[e2b]==0.25.0` (**106 direct requirements** incl. `litellm>=1.92`, `podman-compose==1.5.0`, `fastapi`, `uvicorn`, `msgboard[hf]` git URL).
- `[evolve]` pins `openevolve 0.4.2` (**Apache-2.0**, 8 core deps) via `git+https://` in `pyproject.toml`; switching to a PyPI/wheelhouse-compatible spec enables clean air-gapped installs.
- Four verified `NFR-04` gaps remain to close in `P0`: cloud default in `cli.py:1042–1044`, git-URL optional pins in `pyproject.toml`, missing global `--offline` / `WSP_OFFLINE=1` fail-closed kill-switch, and `DockerSandbox` defaulting to `network="bridge"`.

---

## 2. Host-Driven Agent Execution with Isolated Tool Sandboxes

Before proposing a bespoke Python agent loop or removing Pi, we investigated how established open-source harnesses separate the **agent control loop** (on the host, holding API credentials and budget accounting) from **isolated tool execution** (inside `docker --network none`, Kubernetes, Apptainer, or remote sandboxes):

| Harness | License & Stack | Host-Driven Isolated Execution Support | Dependency & Runtime Trade-offs | Fit for `wsp-workbench` |
| :--- | :--- | :--- | :--- | :--- |
| **Pi** (`@earendil-works/pi-coding-agent` / `pi-mono`) | **MIT**; TypeScript / Node.js ≥22.19 | **Yes — via extensions.** Exposes `AgentTool` / `ToolAPI` and `BashOperations` (`createLocalBashOperations()`), used by container-sandbox extensions (`pi-container-sandbox`, `pi-sandbox-docker`, Docker `sbx` microVM kits) to keep the Pi process and API keys on the host while routing tool execution into isolated, offline containers. | Eliminates Node.js *inside target tool containers* (any GCC/Rust/Lean/Python image works). Still requires **Node.js ≥22.19 on the host** (and an offline npm/Nix bundle for air-gapped hosts). | **Strong candidate to pilot host-driven before replacing.** Keep behind an `AgentHarness` seam rather than deleting blindly. |
| **`mini-swe-agent` + `SWE-ReX`** | **MIT**; pure Python | **Yes — native.** Host-driven loop (~100 LOC core) dispatching isolated commands across `local`, `Docker`, `AWS Fargate`, `Modal`, or remote servers via `SWE-ReX` with zero agent binary inside target containers. | Zero Node.js dependency anywhere; trivial air-gapped Python wheel install. Uses bash-block parsing rather than structured JSON tool-calling schemas (may vary in reliability across smaller models). | **Strong pure-Python comparator / minimal default.** Excellent zero-Node fallback for Python-only and air-gapped environments. |
| **OpenHands SDK** (`openhands-sdk`) | **MIT** core; commercial enterprise layer | **Yes — client/server.** `openhands.workspace` abstracts `LocalWorkspace`, `DockerWorkspace`, `ApptainerWorkspace`, and `APIRemoteWorkspace`. | Requires its Action Execution Server image inside containers; heavier runtime and image-build footprint than `mini-swe-agent` or host-driven Pi. | **Overkill for core.** Worth watching for HPC (`ApptainerWorkspace`) patterns, not needed as a dependency. |
| **Inspect AI** (`inspect_ai`, UK AISI) | **MIT**; Python | **Yes — entry-point plugins.** Clean `SandboxEnvironment` contract with Docker, Docker Compose, Kubernetes, and Proxmox plugins. | Large evaluation framework (provider SDKs, transcript DB, UI) designed for static benchmark suites, **not** evolutionary search. | **Borrow the entry-point plugin pattern only** for `SandboxBackend`; do not pull Inspect AI into `src/`. |

**Key architectural insight:** Running the agent loop on the **host** and executing only tool commands inside `--network none` sandboxes delivers stronger isolation (zero network egress inside untrusted containers, zero credentials ever entering containers, deterministic host-side token/budget accounting) across workstations, multi-GPU servers, and enterprise clusters alike. **Next step (not implemented yet):** define a thin `AgentHarness` seam and pilot **host-driven Pi** vs. **pure-Python `mini-swe-agent`/`SWE-ReX`-style execution** before deciding which becomes the default.

---

## 3. Established Alternatives Assessment

| Framework | License & Maintenance | Offline & Scale Fit | Coverage & Verdict |
| :--- | :--- | :--- | :--- |
| **OpenEvolve** (`0.4.2`) | Apache-2.0; active | Lean (8 deps); works offline with local OpenAI-compatible servers. | **Keep & adopt more natively.** Use built-in islands, MAP-Elites, `cascade_evaluation`, `evolution_trace`, and checkpointing; remove redundant glue in `runner.py`. |
| **Optuna** | MIT; mature | Moderate deps; offline SQLite + `ask()`/`tell()` or RDBMS scale-out (PostgreSQL/MySQL). | **Defer.** Great match *only* if adding numeric Recipe/hyperparameter tuning; does not evolve source code. |
| **libEnsemble** | BSD-3-Clause; mature (DOE/Argonne) | Lean; built for air-gapped HPC (Slurm/PBS/MPI). | **Do not adopt in core.** Wrong abstraction for workstation starts; could be wrapped externally on HPC sites if ever demanded, without baking MPI/NumPy arrays into `wsp`. |
| **Inspect AI** | MIT; active | Heavy eval stack; offline with pre-pulled containers. | **Do not adopt in `src/`.** Optional developer evaluation reference only; borrow its Python entry-point sandbox plugin pattern. |
| **PyTerrier** | MPL-1.1 (file copyleft); academic IR | Requires Java 11+ JDK, PyJnius, Maven JAR downloads on init. | **Reject.** Violates portability and air-gapped simplicity. Use zero-dep **SQLite FTS5** (Public Domain) or optional **`bm25s`** (MIT) behind a pluggable retrieval seam. |
| **Legion + Harbor** | `legion` `0.0.1` has `license=None`; `harbor` Apache-2.0 | 106 direct deps (`litellm`, `e2b`, `podman-compose`, git URLs). | **Remove `[legion]`.** High supply-chain/offline cost, zero active experiment callers, redundant with our own `SandboxBackend` + OpenEvolve loop. |
| **vLLM / `llama-server` native LoRA** | Apache-2.0 / MIT | Already deployed by operator; native runtime APIs (`POST /v1/load_lora_adapter`, `load_inplace=True`; `/lora-adapters`). | **Adopt directly for minimal-start serving** while keeping `CartridgeProxyServer` optional for multi-GPU/multi-backend/enterprise pools. |
| **MergeKit** | **BSL** (non-OSI commercial restrictions) | Heavy (`torch`, `transformers`, `accelerate`). | **Do not adopt.** BSL conflicts with permissive enterprise deployment; `weights/core.py` already handles streaming SVD + typed ABI checks + basis caching. |
| **ShinkaEvolve / DSPy GEPA** | Apache-2.0 / MIT | Adds Hydra / full LM programming stack. | **Do not adopt now.** OpenEvolve covers code evolution; TTME-style external memory (Arm B) is simpler than adopting DSPy. |
| **`opentelemetry-exporter-otlp-json-http`** | Apache-2.0 | Pure-Python JSON (avoids `protobuf` C extension), but pulls 6+ OTel SDK packages. | **Keep existing stdlib OTLP/JSON exporter (`telemetry.py`) as opt-in** — zero extra dependencies, zero egress when disabled, enterprise-ready W3C `traceparent` wire contract. |

---

## 4. Revised Decision Matrix

Categories:
- **Core** — Essential, deployment-independent product capability.
- **Optional Infra** — Legitimate scale-out, enterprise, or governance integration (zero-cost when unused).
- **Research Infra** — Developer benchmarking, hypothesis testing, or unvalidated prototype.
- **Duplication / Debt** — Overlapping implementation, dead weight, or domain leak.

| Component & Files | LOC | Category | Decision | Rationale & Evidence | Deployment Applicability | Migration Risk | Actual Dependency Impact | Est. Effort |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Weight Compiler Core** (`weights/{core,arch,schema,exporters}.py`) | 2,296 | Core | **Keep** | Streaming SVD, independent `arch_family` / `model_type` ABI gate, donor basis caching, PEFT/GGUF/merged export. MergeKit is BSL and lacks ABI gating. Add `WSP_OFFLINE=1` fail-closed guard. | All profiles (workstation → enterprise) | Low | Keeps `[compile]` / `[peft]` optional | Small (0.5–1d) |
| **Artifact Publishers & Resolver** (`weights/{publishers,catalog}.py` + fetchers in `proxy.py`) | 1,261 | Optional Infra / Duplication | **Consolidate & Keep Optional** | S3, HF Hub, and GitHub Releases are legitimate enterprise/team distribution backends, **but** download/auth/redirect logic is duplicated between `weights/` and `serving/proxy.py`. Extract one shared `ArtifactResolver` / publisher interface; keep `[hub]` and `[s3]` (`boto3`) strictly optional extras. | Workstation (local dir only); Multi-GPU / Enterprise (`[s3]`, `[hub]`, GH Releases) | Low | Zero change to core; `[s3]` (`boto3`) stays optional | Medium (2–3d) |
| **Weight Scoring Library** (`weights/scoring.py`) | 586 | Research Infra | **Remove from `src/`** (move to `experiments/`) | Only caller in `src/` is `scaffold.py`. Belongs with developer benchmarks per `FR-05`. | Research / CI only | Low | None | Small (0.5d) |
| **Cartridge Proxy & Process Manager** (`serving/{proxy,managed_proxy,admin_client,routes,backends}.py`) | 3,272 | Optional Infra | **Simplify & Make Optional** | **Dual path:** direct native `vLLM` / `llama-server` LoRA API client (~200 LOC) for zero-proxy startup; keep a lean, optional `CartridgeProxyServer` (sharing `ArtifactResolver`) for multi-backend pooling, concurrent zero-drop swaps, >`max_loras` LRU paging, and enterprise auth boundaries. Defer any `ADR-0002` change until host-driven harness evaluation completes. | Direct native: Workstation / single server; Proxy: Multi-GPU & Enterprise | Medium (preserve existing swap/auth guarantees) | Eliminates duplicated fetch logic; no new deps | Medium (3–5d) |
| **Live Steward & Drift/GMM Watcher** (`serving/steward.py`) | 1,510 | Research Infra | **Defer / Quarantine** (move to `experiments/` until `Q4` earns it) | 0 callers in `experiments/` or `hack/`. Per `CHARTER.md`, `Arm A`/`Arm B` remain defaults unless `Q4` proves canary-gated weight mutation earns its operational cost. | Research (`Q4` Arms C/D) until proven | Low | Removes `[drift]` pressure from product core | Small (1d) |
| **Ensemble & Swarm Specs** (`serving/{ensemble,swarm,cartridge_id}.py`) | 956 | Core / Duplication | **Consolidate** | Overlapping `wsp-ensemble/v1` and `wsp-swarm/v1` YAML schemas for the same role-binding concept. Unify behind one canonical schema (`SwarmSpec` per `ADR-0006`) with a thin compatibility loader for `wsp-ensemble/v1`. | All profiles | Low–Medium (keep YAML compat) | None | Small–Med (1–2d) |
| **Legion Integration** (`evolution/legion.py`, `examples/legion-starter`) | 407 | Duplication / Debt | **Remove** | Unversioned `0.0.1` git pin with `license=None`, drags in `harbor[e2b]==0.25.0` (106 requirements), **0 callers** in `experiments/` or `hack/`, redundant with our own `SandboxBackend` + OpenEvolve loop. | None (superseded) | Low | **Removes `[legion]` (106+ deps, `license=None` risk)** | Small (1d) |
| **MCP Server** (`evolution/mcp.py`) | 422 | Optional Infra | **Defer / Refactor** | Currently coupled to `legion` / `evoswarm` internals with 0 experiment callers. Keep `[mcp]` as a thin, optional external-agent adapter wrapping stable CLI/API commands **after** removing `[legion]`. | Workstation & Enterprise (IDE/agent integration) | Low | Decouples `[mcp]` from `[legion]` | Small (1–2d) |
| **Agent Harness** (`evolution/generators/{pi_agent,swarm,vllm_openai}.py`) | 1,311 | Core (replaceable seam) | **Evaluate Host-Driven Before Replacing** | Keep `vllm_openai.py` (137 LOC). Define a thin `AgentHarness` seam and pilot **host-driven Pi** (`BashOperations`/tool extension, keeping MIT Pi without Node inside target containers) vs. **pure-Python `mini-swe-agent`/`SWE-ReX`-style execution** before retiring current sandbox-injected `pi_agent.py`. | All profiles (host-driven works identically on Docker `--network none` & K8s) | Medium (behavioral parity check needed) | Potential removal of in-container Node.js 22.19 req | Medium (pilot + 3–5d) |
| **Message Board & State Storage** (`evolution/board.py`, `session.py` ledger) | 1,350 | Core + Optional Infra | **Consolidate Behind `StateStore` / `MessageBoard` Seam** | Replace FastAPI `msgboard` dependency (`board.py`, 294 LOC) with a pluggable interface: **stdlib SQLite WAL + FTS5** default for zero-config single-node starts (also powers `Arm B` evolving memory!), and **optional PostgreSQL/HTTP backend** for multi-node distributed enterprise runs. Do **not** force SQLite onto distributed multi-host deployments. | Default SQLite: Workstation / single node; Optional PG/HTTP: Distributed Enterprise | Low–Medium | Removes mandatory `msgboard` (`fastapi`/`uvicorn`) from default team runs; PG driver optional | Medium (2–4d) |
| **Evolution Runner & Session Resume** (`evolution/{runner,session}.py`) | 2,958 | Core / Duplication | **Simplify** (adopt more of OpenEvolve) | Stop scraping logs with regexes and patching OpenEvolve defaults piecemeal; lean directly on OpenEvolve's native cascade eval, artifacts, `evolution_trace`, and checkpointing. Pin `openevolve` from PyPI/wheelhouse rather than `git+https://`. | All profiles | Medium (preserve drift & token-accounting guarantees) | Replaces git URL pin with wheel-compatible `openevolve>=0.4.2` | Medium (4–5d) |
| **Sandbox Backends & Distributed Execution** (`runtime/sandboxes/*.py`, `evaluators/sandboxed.py`) | 2,155 | Core + Optional Infra | **Keep Protocol; Pluginize Cluster Backends** | Keep `SandboxBackend` protocol + `local` (trusted only) + `docker` (default `network="none"`). Extract cluster-specific CLI backends (`actor_session.py`, `substrate.py`, 825 LOC) out of core `src/` into a **Python entry-point plugin** (following Inspect AI's pattern). Same plugin seam cleanly supports Kubernetes, Slurm, Apptainer, or enterprise schedulers without polluting core or forcing `libEnsemble`. | Core: Workstation / Docker; Entry-point plugins: Multi-GPU / K8s / HPC / Enterprise | Low | Moves cluster plumbing out of core wheel (zero leaks, `NFR-04`) | Small–Med (2d) |
| **Domain Benchmark Evaluator** (`evolution/evaluators/binary_fuse.py`) | 733 | Research Infra / Debt | **Remove from `src/`** (move to `experiments/`) | Hardcodes one C99 benchmark inside the product package (violates `CHARTER.md` Non-Goal #1). | Research only | Low | None | Small (0.5d) |
| **Sandbox Auth Proxy** (`evolution/auth_proxy.py`, `wire_usage.py`) | 851 | Optional Infra | **Retain Until Host-Driven Harness Settles** | Necessary *whenever* sandboxed code makes HTTP LLM calls (`ADR-0002`). If host-driven execution becomes the default, `auth_proxy.py` shrinks to an **optional** component for in-sandbox HTTP agents while in-process host metering handles zero-network containers. | Optional (required only for networked in-sandbox agents or remote API secret injection) | Low (do not remove prematurely) | None | Defer until Phase 3 |
| **Telemetry & OTLP** (`telemetry.py`) | 895 | Optional Infra | **Keep Opt-In** | Already stdlib-only (zero extra dependencies), emits **zero** network egress unless `OTEL_EXPORTER_OTLP_ENDPOINT` is configured, and provides W3C `traceparent` + OTLP/HTTP JSON + local JSONL mirroring needed for enterprise observability. No reason to rip it out to save LOC; just ensure proxy/drain plumbing stays decoupled from core runs. | Local JSONL: all profiles; OTLP export: Enterprise / Multi-GPU observability stacks | Low | Zero (stdlib only) | None (keep as-is) |
| **CLI & Scaffolder** (`cli.py`, `scaffold.py`) | 1,562 | Core | **Simplify** | Fix `cli.py:1042–1044` cloud defaults → local loopback + global `--offline` / `WSP_OFFLINE=1` flag. Unify UX around `wsp solve`, `wsp weights`, `wsp serve`, `wsp check-parity`, `wsp init` (retaining aliases during migration). Trim `scaffold.py` to minimal starter templates. | All profiles | Low | None | Small (1–2d) |
| **Research Tooling** (`experiments/`, `hack/`, `tools/research_dashboard/`) | 19,249 | Research Infra | **Keep Outside Core Wheel; Archive Stale Scripts** | Strictly separate from `src/` and wheel builds. Tag & archive completed historical campaign harnesses (`m3_harness.py`, `py_opt_harness.py`, `py_campaign_runner.py`, etc.) while keeping `doe_ledger` + dashboard read-only and optional. | Research / developer validation | Low | None | Small (1d) |

---

## 5. What Changed vs. Previous Review

| Area | Previous Review Verdict | Revised Verdict (Hardware-Agnostic) | Why It Changed |
| :--- | :--- | :--- | :--- |
| **Mission & Hardware Policy** | Single-GPU `12–24 GB` consumer VRAM target + tier eligibility gates | Hardware-agnostic, privately deployable platform; **zero** arbitrary VRAM/single-GPU caps or eligibility gates | Corrected product mission: minimize infrastructure to start without constraining infrastructure to scale; actively utilize available compute. |
| **`CartridgeProxyServer` (`proxy.py`)** | Replace/delete ~2,700 LOC with direct native LoRA client | **Simplify & make optional** (direct native API for simple starts; optional `CartridgeProxy` for multi-GPU, multi-backend, >`max_loras` LRU paging, and enterprise pools) | Multi-GPU & enterprise deployments genuinely benefit from pooled routing, serialized zero-drop swaps, and separate admin trust boundaries. |
| **`[s3]` Publisher (`boto3`)** | Delete S3 publisher | **Keep `[s3]` optional**; consolidate duplicated fetch/upload code into one `ArtifactResolver` | Enterprise teams store private weights in S3/object storage (e.g., MinIO/Ceph/AWS); keeping it optional adds zero cost to workstation users. |
| **OTLP (`telemetry.py`)** | Replace 895 LOC with ~100 LOC JSONL writer | **Keep opt-in stdlib OTLP/JSON + JSONL exporter** | It is already zero-dependency, emits zero traffic when unconfigured, and gives enterprise/multi-GPU deployments standard W3C `traceparent` + OTLP observability without pulling `protobuf`. |
| **Pi Agent Harness (`pi_agent.py`)** | Replace immediately with bespoke ~180 LOC pure-Python bash loop | **Evaluate host-driven Pi (`BashOperations`/Docker ext) vs. pure-Python `mini-swe-agent`/`SWE-ReX`-style harness** behind an `AgentHarness` seam | Pi natively supports host-driven tool routing (eliminating Node inside target containers); test established harnesses before building a custom replacement. |
| **SQLite Convergence (`board.py` / `session.py`)** | Hardcode SQLite WAL + FTS5 everywhere | **Pluggable `StateStore` / `MessageBoard` seam** (SQLite WAL+FTS5 zero-config default; optional PostgreSQL/HTTP backend for distributed enterprise) | SQLite is ideal for single-node zero-config starts, but becomes a write-lock bottleneck across distributed multi-host clusters. |
| **Distributed Execution & Sandboxes** | Move `substrate` out; rely on local Docker | **Keep `SandboxBackend` protocol + extract cluster backends to Python entry-point plugins** (same seam supports K8s, Slurm, Apptainer, remote runners) | Avoids baking cluster-specific plumbing into core *and* preserves clean scale-out to enterprise/HPC schedulers without adopting `libEnsemble`. |
| **MCP Server (`mcp.py`)** | Remove `[mcp]` completely | **Defer / refactor as optional `[mcp]` CLI/API adapter** after removing `[legion]` | MCP is useful for integrating private `wsp` workflows into enterprise/IDE agent ecosystems once decoupled from `[legion]`. |
| **Unchanged Verdicts** | Remove `[legion]`, move `binary_fuse.py` & `scoring.py`, quarantine `steward.py`, reject `PyTerrier` / `libEnsemble` / `MergeKit` (BSL) | **Unchanged** | Evidence is independent of hardware scale: `license=None` + 106 deps, zero callers, domain leakage, BSL restrictions, JVM overhead, and unvalidated speculation are bad at *every* scale. |

---

## 6. Current vs. Proposed Architecture Diagrams

### Current Architecture (Compounded Paths & Blurred Boundaries)

```mermaid
flowchart TD
    CLI["wsp CLI (15 cmds, cloud default in swarm recommend)"]
    CLI --> W["weights/ (core + arch + exporters + publishers + scoring + catalog)"]
    CLI --> P["serving/ (CartridgeProxy + LiveSteward/GMM + Swarm/Ensemble specs)"]
    CLI --> E["evolution/runner.py + session.py"]
    CLI --> L["evolution/legion.py + mcp.py (0 exp callers)"]

    E --> AP["HostLLMProxy (auth_proxy.py) + OTLP"]
    E --> OE["OpenEvolve (git+https pin)"]
    OE --> PI["PiAgentLLM / SwarmLLM (Node 22 inside sandbox)"]
    PI --> MB["msgboard FastAPI"]
    PI --> SB["Sandboxes: local + docker(bridge) + hardcoded cluster CLI"]
    OE --> EV["Evaluators: sandboxed + C99 binary_fuse"]
    L --> LH["Legion (license=None) + Harbor (106 deps)"]
    AP --> P
    P --> VLLM["vLLM / llama-server"]
```

### Proposed Architecture (Minimal Start, Unconstrained Scale)

```mermaid
flowchart TD
    CLI["wsp CLI (local loopback defaults, WSP_OFFLINE=1)"]

    subgraph Core["1. Essential Deployment-Independent Core"]
        direction TB
        W["weights/<br/>Streaming SVD + typed ABI gate +<br/>PEFT/GGUF exporters + local recipes"]
        S["solve/<br/>Canonical SwarmSpec + OpenEvolve driver +<br/>AgentHarness seam"]
        AR["ArtifactResolver<br/>(local paths + pluggable backends)"]
        ST["StateStore / MessageBoard seam<br/>(default: SQLite WAL + FTS5)"]
        SB["SandboxBackend protocol<br/>(local trusted-only + docker --network none)"]
    end

    subgraph ScaleOpt["2. Optional Infrastructure Integrations (Zero Cost When Unused)"]
        direction LR
        DIR["Direct Native Client<br/>(vLLM / llama-server LoRA API)"]
        PRX["Optional CartridgeProxy<br/>(multi-GPU pooling & zero-drop swaps)"]
        STOR["Optional Backends<br/>([s3], [hub], GH Releases, PG/HTTP store)"]
        PLUG["Sandbox Entry-Point Plugins<br/>(K8s, Slurm, Apptainer, remote clusters)"]
        OBS["Opt-In OTLP/JSON +<br/>Optional [mcp] adapter"]
    end

    subgraph Research["3. Research & Experimental Infra (Outside Core Wheel)"]
        direction LR
        EXP["experiments/<br/>Q4 4-arm, LiveSteward (quarantined),<br/>scoring.py, binary_fuse.py"]
        DASH["doe_ledger +<br/>tools/research_dashboard"]
    end

    CLI --> W
    CLI --> S
    W --> AR
    S --> AR
    S --> ST
    S --> SB
    S --> DIR
    S -.->|"scale-out"| PRX
    AR -.-> STOR
    ST -.-> STOR
    SB -.-> PLUG
    S -.-> OBS
    DIR --> VLLM["Any OpenAI-compatible / vLLM /<br/>llama-server (1 GPU -> multi-node)"]
    PRX --> VLLM
```

---

## 7. Prioritized Simplification Roadmap (Pending Owner Review)

> **Status:** No implementation has started. Settled ADRs (`ADR-0001`–`ADR-0007`) remain untouched pending review of this revised plan.

1. **Phase 0 — Private-Deployment Defaults & Offline Gate** *(Zero breaking changes)*
   - Fix `cli.py:1042–1044` cloud defaults → local loopback (`http://localhost:8000/v1`).
   - Default `DockerSandbox` to `network="none"` (explicit opt-in where needed).
   - Add global `--offline` / `WSP_OFFLINE=1` fail-closed kill-switch across `weights/core.py`, `weights/catalog.py`, and `serving/proxy.py`.
   - Switch `[evolve]` (`openevolve>=0.4.2`) to a wheelhouse-compatible PyPI pin.
2. **Phase 1 — Migrate Consumers First, Then Remove Dead Weight & Domain/Cluster Leaks**
   - **Before removing `[legion]`:** decouple `src/wsp_workbench/evolution/mcp.py:24–30` (imports `legion` directly) and `src/wsp_workbench/cli.py:953,1048` (imports `legion.recommend_evolve_config` even for non-Legion `evolve` recommendations) by moving shared `evolve` config recommendation helpers into a standalone module. Then remove `[legion]` extra, `evolution/legion.py`, and `examples/legion-starter`.
   - **Before moving `weights/scoring.py`:** migrate generated scaffold templates in `src/wsp_workbench/evolution/scaffold.py:243,326` (which currently import `wsp_workbench.weights.scoring`) so generated projects stay self-contained without importing `weights.scoring`. Then move `weights/scoring.py` and `evolution/evaluators/binary_fuse.py` into `experiments/`.
   - Quarantine `serving/steward.py` to `experiments/` until `Q4` establishes value over `Arm A` / `Arm B`.
   - Extract cluster CLI sandbox backends (`actor_session.py`, `substrate.py`) into an optional Python entry-point plugin package.
   - **Phase 1 exit gate:** run **installed-wheel smoke tests** covering core CLI (`wsp --help`, `wsp weights list-recipes`, `wsp init`), optional `[mcp]` server import/startup, and generated scaffold project execution (ensuring zero broken imports after removals).
3. **Phase 2 — Consolidate Core Seams (Minimal Start, Clean Scale-Out)**
   - Consolidate duplicated fetch/upload logic into one `ArtifactResolver` (local default; optional `[hub]`, `[s3]`, GH Releases).
   - Introduce `StateStore` / `MessageBoard` seam (stdlib SQLite WAL + FTS5 default, supporting `Arm B` evolving memory; optional PostgreSQL/HTTP backend for distributed deployments).
   - Add direct native `vLLM` / `llama-server` LoRA adapter client (~200 LOC) as the zero-proxy startup path while keeping `CartridgeProxyServer` optional for pooled multi-GPU / enterprise deployments.
   - Consolidate `wsp-ensemble/v1` and `wsp-swarm/v1` behind canonical `SwarmSpec` (requires reviewing any `ADR-0006` amendment first).
4. **Phase 3 — Harness Pilot & Runner Simplification**
   - Pilot **host-driven Pi** (`BashOperations`/tool extension) vs. **pure-Python `mini-swe-agent`/`SWE-ReX`-style execution** over `docker --network none` and pluginized cluster sandboxes behind an `AgentHarness` seam.
   - Revisit `ADR-0002` and `auth_proxy.py` only *after* host-driven sandbox execution proves reliable in that pilot.
   - Simplify `runner.py` / `session.py` by leveraging OpenEvolve's native cascade evaluation, artifacts, trace, and checkpointing.
   - Refactor optional `[mcp]` (already decoupled from Legion in Phase 1) into a thin wrapper over the stabilized `wsp` CLI/API commands.
